"""Replace selected QG128 banks with directly consumable W8 plus exact residuals."""
from contextlib import contextmanager
import ctypes as ct
from statistics import median

import torch

from dense_gemm import I, P
from prefix_overlap import PrefixDense


class SingleBankDense(PrefixDense):
    def __init__(self, run):
        super().__init__(run)
        self.lib_bank = ct.CDLL(str(run/"libsingle_bank.so"))
        self.encode = self.lib_bank.thor_primary_residual_encode
        self.encode.argtypes = [P] * 5 + [I, I] + [P] * 5
        self.encode.restype = I
        self.decode = self.lib_bank.thor_primary_residual_decode
        self.decode.argtypes = [P] * 9 + [I] * 5 + [P]
        self.decode.restype = I
        # The last prefix layer projects QKV only; it never executes an MLP.
        self.eligible=set(range(17))
        self.bank_proof = []
        self.bank_state = None
        self.bank_tuning = {}
        self.bank_projections = []

    def prepare_weight(self, x, stage, layer, projection, widths, scope):
        widths = tuple(map(int, widths))
        w = super().prepare_weight(x, stage, layer, projection, widths, scope)
        if self.large(w) and layer in self.eligible:
            self.replace_bank(w, widths)
            self.bank_projections.append(w)
        return w

    def replace_bank(self, w, widths):
        if max(widths) != 8:
            raise ValueError("An FP8 primary bank requires an existing W8 branch")
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        stream = torch.cuda.current_stream()
        start.record()
        w.code_bits = max(b for b in widths if b != 8)
        original = w.words
        groups = w.k * w.n // 128
        w.words = torch.empty(w.k * w.n, device="cuda", dtype=torch.uint8)
        args = [v.data_ptr() for v in (original, w.scale, w.center, w.gains[8][0])]
        self.check(self.nk(*args, w.words.data_ptr(), w.k, w.n, 0, w.n, 8, 2, 0,
                           stream.cuda_stream), "Make the sole W8 primary bank")
        common = [v.data_ptr() for v in (original, w.words, w.scale, w.center, w.gains[8][0])]
        block_widths = torch.empty(groups, device="cuda", dtype=torch.uint8)
        w.minimum = torch.empty_like(block_widths, dtype=torch.int8)
        self.check(self.encode(*common, groups, w.code_bits, block_widths.data_ptr(),
                               w.minimum.data_ptr(), None, None, stream.cuda_stream),
                   "Measure exact residual widths")
        w.offsets = torch.empty(groups + 1, device="cuda", dtype=torch.int32)
        w.offsets[0] = 0
        torch.cumsum(block_widths, 0, dtype=torch.int32, out=w.offsets[1:])
        w.residue = torch.empty(int(w.offsets[-1].item()) * 4, device="cuda", dtype=torch.int32)
        self.check(self.encode(*common, groups, w.code_bits, block_widths.data_ptr(),
                               w.minimum.data_ptr(), w.offsets.data_ptr(), w.residue.data_ptr(),
                               stream.cuda_stream), "Encode exact group-local residuals")
        end.record()
        end.synchronize()
        encode_ms = start.elapsed_time(end)
        reference = torch.empty_like(w.words)
        decoded = torch.empty_like(reference)
        canonical = original.transpose(1, 2).contiguous()
        scale = w.scale.T.contiguous()
        center = w.center.T.contiguous()
        proof = {}
        for bits in widths:
            self.check(self.pack(canonical.data_ptr(), scale.data_ptr(), center.data_ptr(),
                                 w.gains[bits][0].data_ptr(), reference.data_ptr(),
                                 w.k, w.n, bits, stream.cuda_stream), "Prior canonical pack")
            if bits == 8:
                equal = torch.equal(reference, w.words)
            else:
                self.decode_window(w, bits, decoded, 0, w.n, stream.cuda_stream, 0)
                equal = torch.equal(reference, decoded)
            proof[bits] = bool(equal)
            if not equal:
                mismatches = int((reference != (w.words if bits == 8 else decoded)).sum().item())
                raise ValueError((w.layer, w.projection, bits, mismatches, "FP8 input mismatch"))
        self.bank_proof.append(dict(layer=w.layer, projection=w.projection, k=w.k, n=w.n,
                                    code_bits=w.code_bits, primary_bytes=w.words.nbytes,
                                    side_bytes=self.side_bytes(w), encode_ms=encode_ms,
                                    residual_width_histogram=torch.bincount(
                                        block_widths.int(), minlength=w.code_bits + 2).tolist(),
                                    bitwise=proof))

    @staticmethod
    def side_bytes(w):
        return w.offsets.nbytes + w.minimum.nbytes + w.residue.nbytes

    def compact_sidecar(self):
        from weight_arena import LoadArena

        fields = [(w, name) for w in self.bank_projections for name in ("offsets", "minimum", "residue")]
        capacity = sum((getattr(w, name).nbytes + 127) // 128 * 128 for w, name in fields)
        arena = LoadArena(capacity)
        for w, name in fields:
            setattr(w, name, arena.take(getattr(w, name)))
        torch.cuda.synchronize()
        self.sidecar_arena = arena
        return arena.metadata()

    def decode_window(self, w, bits, target, begin, width, stream, cap):
        args = [v.data_ptr() for v in (w.words, w.residue, w.offsets, w.minimum, w.scale, w.center,
                                      w.gains[8][0], w.gains[bits][0], target)]
        self.check(self.decode(*args, begin * w.k // 128, width * w.k // 128,
                               w.code_bits, bits, cap, stream), "Exact low-bit residual decode")

    def tune_prefix(self, banks, stream):
        normal = {key: w for key, w in banks.items() if not hasattr(w, "code_bits")}
        super().tune_prefix(normal, stream)
        for w in self.bank_projections:
            if w.projection == 2:
                self.validate_window(w, w.words, 8, next(m for m, n, k in self.config
                                                        if (n, k) == (w.n, w.k) and m != 10),
                                     w.n // self.bands, stream)
            for bits in w.gains:
                if bits >= 8 or bits > w.code_bits:
                    continue
                key = (w.n, w.k, w.code_bits, bits)
                if key in self.bank_tuning:
                    continue
                width = w.n // self.bands if w.projection == 2 else w.n
                target = torch.empty(width * w.k, device="cuda", dtype=torch.uint8)
                offset = w.n - width
                cap_choices = (0, self.cta_cap) if w.projection == 2 else (0,)
                times = {cap: self.time_kernel(
                    lambda: self.decode_window(w, bits, target, offset, width, stream.cuda_stream, cap),
                    stream) for cap in cap_choices}
                # A 20-CTA decode is retained only when the kernel itself sees a benefit.
                chosen = min(times, key=lambda cap: median(times[cap]))
                self.bank_tuning[key] = dict(chosen=chosen, us=times)

    def launch_nk(self, w, bits, dst, offset, width, stream, config=None):
        if not hasattr(w, "code_bits"):
            return super().launch_nk(w, bits, dst, offset, width, stream, config)
        key = (w.n, w.k, w.code_bits, bits)
        self.decode_window(w, bits, dst, offset, width, stream, self.bank_tuning[key]["chosen"])

    @contextmanager
    def group(self, weights, bits, stream):
        pool = getattr(self,"prefix_payloads",None)
        if pool is not None and weights[0].stage=="prefix":
            with pool.group(weights,bits,stream):
                yield
            return
        direct = (bits == 8 and len(weights) == 4 and weights[0].stage == "prefix"
                  and hasattr(weights[2], "code_bits"))
        if not direct:
            with super().group(weights, bits, stream):
                yield
            return
        main = torch.cuda.current_stream()
        if self.bank_state is not None or main.cuda_stream != stream:
            raise ValueError("Unexpected direct-W8 group")
        self.bank_state = [weights, main, 0]
        self.pack_minor.wait_stream(main)
        for i in range(2):
            self.pack_small(weights[i], bits, self.minor[i], self.pack_minor.cuda_stream)
            self.minor_ready[i].record(self.pack_minor)
        try:
            yield
            if self.bank_state[2] != 4:
                raise ValueError("Some direct-W8 projections did not run")
        finally:
            main.wait_stream(self.pack_minor)
            self.bank_state = None

    def project(self, w, bits, a, y, m, n, k, scale, stream, bias=None, epilogue=None):
        pool = getattr(self,"prefix_payloads",None)
        if pool is not None and pool.state is not None:
            return pool.project(w,bits,a,y,m,n,k,scale,stream,bias,epilogue)
        if self.bank_state is None:
            return super().project(w, bits, a, y, m, n, k, scale, stream, bias, epilogue)
        weights, main, index = self.bank_state
        if w is not weights[index] or bits != 8 or bias is not None or (w.n, w.k) != (n, k):
            raise ValueError("Unexpected direct-W8 projection")
        if index < 2:
            main.wait_event(self.minor_ready[index])
            operand = self.minor[index]
        else:
            operand = w.words
        self.check(self.gemm(a, operand.data_ptr(), y, m, n, k, float(scale * w.gains[bits][1]),
                             stream, self.config[m, n, k]), "Direct W8 from primary bank")
        self.bank_state[2] += 1

    def proof(self):
        return dict(eligible_layers=sorted(self.eligible), banks=self.bank_proof,
                    tuning=[dict(geometry=key, **value) for key, value in self.bank_tuning.items()],
                    total_side_bytes=sum(self.side_bytes(w) for w in self.bank_projections))

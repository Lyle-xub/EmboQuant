"""Opt-in GR00T VLM E4M3 Tensor Cores with one W8 primary and exact depth recovery."""

from collections import Counter
import ctypes as ct
from dataclasses import dataclass
import re

import torch


P, I = ct.c_void_p, ct.c_int
WIDTHS = (2, 4, 6, 8)
VISUAL_SLOT = re.compile(r"\.visual\.blocks\.(\d+)\.")
LANGUAGE_SLOT = re.compile(r"\.language_model\.layers\.(\d+)\.")


def slot_for_name(name):
    visual = VISUAL_SLOT.search(name)
    if visual:
        return int(visual[1])
    language = LANGUAGE_SLOT.search(name)
    if language:
        return 24 + int(language[1])
    return None


@dataclass
class PrefixWeight:
    name: str
    n: int
    k: int
    words: torch.Tensor
    scale: torch.Tensor
    center: torch.Tensor
    gains: dict
    offsets: torch.Tensor | None = None
    minima: torch.Tensor | None = None
    residual: torch.Tensor | None = None
    coarse_w2: torch.Tensor | None = None

    @property
    def in_features(self):
        return self.k

    @property
    def sidecar_bytes(self):
        return sum(t.nbytes for t in (self.offsets, self.minima, self.residual) if t is not None)

    @property
    def resident_bytes(self):
        return self.words.nbytes + self.scale.nbytes + self.center.nbytes + self.sidecar_bytes + self.coarse_w2_bytes + sum(
            g.nbytes for g in self.gains.values()
        )

    @property
    def coarse_w2_bytes(self):
        return 0 if self.coarse_w2 is None else self.coarse_w2.nbytes

    def prepare(self, widths=WIDTHS):
        if any(width not in self.gains for width in widths):
            raise ValueError("Missing requested GR00T precision")
        return self


def bind(library, symbol, args):
    launch = getattr(ct.CDLL(str(library)), symbol)
    launch.argtypes = args
    launch.restype = I
    return launch


def check(status, op):
    if status:
        raise RuntimeError(f"{op} returned {status:#x}")


class PrefixFP8:
    def __init__(self, build, scope="all", primary=True, coarse_w2_slots=()):
        self.scope = scope
        if scope not in ("vision", "language", "all"):
            raise ValueError(f"Unexpected GR00T FP8 backbone scope {scope}")
        self.primary = primary
        self.coarse_w2_slots = set(map(int, coarse_w2_slots))
        if self.coarse_w2_slots and (not primary or not self.coarse_w2_slots <= set(range(40))):
            raise ValueError("An optional W2 digit sidecar requires the primary representation and a ViT/LLM slot")
        pi = build
        self.nk = bind(pi / "libpack_nk_window.so", "thor_qg128_nk_window", [P] * 5 + [I] * 7 + [P])
        self.mm = bind(pi / "libdense_2sm.so", "thor_2sm_gemm",
                       [P] * 3 + [I] * 3 + [ct.c_float, P, P, ct.c_size_t, I, P])
        self.encode = self.repack = self.decode = None
        if primary:
            self.encode = bind(pi / "libsingle_bank.so", "thor_primary_residual_encode",
                               [P] * 5 + [I, I] + [P] * 5)
            self.repack = bind(pi / "libbank_fast.so", "thor_bank_repack_corrections", [P, P, I, P])
            self.decode = bind(pi / "libbank_fast.so", "thor_bank_fast_decode", [P] * 9 + [I] * 5 + [P])
        quant = build / "libgroot_prefix_quant.so"
        self.quantize = bind(quant, "groot_prefix_quantize", [P, P, I] + [P] * 5)
        self.reuse_a8 = bind(quant, "groot_prefix_reuse_a8", [P] * 4)
        self.weights = []
        self.proof = []
        self.record = Counter()
        self.shared = None
        self.shared_a8_ready = False
        self.fused_tail = None

    def target(self, name, n, k):
        if min(n,k) < 128 or n % 128 or k % 128:
            return False
        vision = ".visual." in name and name.startswith("backbone.")
        language = ".language_model." in name and name.startswith("backbone.")
        vlsa = name.startswith("action_head.vl_self_attention.")
        return (vision and self.scope in ("vision", "all") or language and self.scope in ("language", "all") or
                vlsa and self.scope == "all")

    def make_factory(self, original, on_weight=None):
        """Return a full-coverage factory, delegating unrelated shapes unchanged."""
        from planes import Planes

        def make(name, weight, widths):
            n, k = map(int, weight.shape)
            if not self.target(name, n, k):
                return original(name, weight, widths)
            rep = Planes.encode(weight)
            words = rep.words.transpose(1, 2).contiguous()
            scale = rep.scale.bfloat16().T.contiguous()
            center = ((2 - rep.zero) * rep.scale).bfloat16().T.contiguous()
            gains = {bits: (center.float().abs() + scale.float() * (2 - .5 / (4 ** (bits // 2 - 1))))
                             .amax().clamp_min_(1.e-9).div_(448.).reshape(1) for bits in WIDTHS}
            bank = PrefixWeight(name, n, k, words, scale, center, gains)
            if self.primary:
                self.build_primary(bank)
                if slot_for_name(name) in self.coarse_w2_slots:
                    self.attach_coarse_w2(bank, words)
            self.weights.append(bank)
            if on_weight is not None:
                on_weight(bank)
            return bank

        return make

    def raw_pack(self, words, bank, bits, out, stream):
        inputs = [x.data_ptr() for x in (words, bank.scale, bank.center, bank.gains[bits], out)]
        check(self.nk(*inputs, bank.k, bank.n, 0, bank.n, bits, 2, 0, stream), "Selected QG128 E4M3 pack")

    def unpack(self, bank, bits, out, stream):
        if not self.primary:
            self.raw_pack(bank.words, bank, bits, out, stream)
            return
        if bits == 2 and bank.coarse_w2 is not None:
            # The W2 specialization only reads its first digit plane and
            # applies the same BF16/gain formula as the full original pack.
            self.raw_pack(bank.coarse_w2, bank, 2, out, stream)
            return
        inputs = [x.data_ptr() for x in (bank.words, bank.residual, bank.offsets, bank.minima, bank.scale, bank.center,
                                       bank.gains[8], bank.gains[bits], out)]
        check(self.decode(*inputs, 0, bank.n * bank.k // 128, 6, bits, 0, stream), "Lower-depth lane residual decode")

    def build_primary(self, bank):
        current = torch.cuda.current_stream()
        stream = current.cuda_stream
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record()
        source = bank.words
        groups = bank.n * bank.k // 128
        bank.words = torch.empty(bank.n * bank.k, device="cuda", dtype=torch.uint8)
        self.raw_pack(source, bank, 8, bank.words, stream)
        widths = torch.empty(groups, dtype=torch.uint8, device="cuda")
        bank.minima = torch.empty_like(widths, dtype=torch.int8)
        args = [x.data_ptr() for x in (source, bank.words, bank.scale, bank.center, bank.gains[8])]
        check(self.encode(*args, groups, 6, widths.data_ptr(), bank.minima.data_ptr(), None, None, stream),
              "Measure code residual bits")
        bank.offsets = torch.empty(groups+1, dtype=torch.int32, device="cuda")
        bank.offsets[0] = 0
        torch.cumsum(widths, 0, dtype=torch.int32, out=bank.offsets[1:])
        bank.residual = torch.empty(int(bank.offsets[-1].item()) * 4, dtype=torch.int32, device="cuda")
        check(self.encode(*args, groups, 6, widths.data_ptr(), bank.minima.data_ptr(), bank.offsets.data_ptr(),
                          bank.residual.data_ptr(), stream), "Encode exact lower-depth code residuals")
        check(self.repack(bank.residual.data_ptr(), bank.offsets.data_ptr(), groups, stream), "Pack lane-local corrections")
        end.record()
        end.synchronize()
        initialized = begin.elapsed_time(end)
        reference = torch.empty_like(bank.words)
        recovered = torch.empty_like(reference)
        for bits in WIDTHS:
            self.raw_pack(source, bank, bits, reference, stream)
            actual = bank.words
            if bits != 8:
                self.unpack(bank, bits, recovered, stream)
                actual = recovered
            if not torch.equal(reference, actual):
                raise ValueError(f"Original BF16 affine E4M3 bytes differ for {bank.name}, W{bits}")
        self.proof.append({"name": bank.name, "n": bank.n, "k": bank.k, "depths_bitwise_to_raw_qg128": list(WIDTHS),
                           "setup_encode_ms": initialized, "primary_bytes": bank.words.nbytes,
                           "sidecar_bytes": bank.sidecar_bytes})

    def attach_coarse_w2(self, bank, original):
        stream = torch.cuda.current_stream().cuda_stream
        oracle = torch.empty_like(bank.words)
        self.unpack(bank, 2, oracle, stream)
        bank.coarse_w2 = original[0].clone()
        direct = torch.empty_like(oracle)
        self.unpack(bank, 2, direct, stream)
        if not torch.equal(oracle, direct):
            raise ValueError(f"W2 digits do not recover the original E4M3 bytes at {bank.name}")
        self.proof[-1].update(coarse_w2_bitwise=True, coarse_w2_bytes=bank.coarse_w2_bytes,
                              coarse_w2_slot=slot_for_name(bank.name))

    def prepare_scratch(self, runtime):
        if not self.weights:
            raise ValueError("No GR00T VLM projections selected for the FP8 replacement")
        m = max(int(runtime.Sv), int(runtime.S))
        self.act = torch.empty(m * max(w.k for w in self.weights), device="cuda", dtype=torch.uint8)
        self.weight = torch.empty(max(w.k * w.n for w in self.weights), device="cuda", dtype=torch.uint8)
        self.partials = torch.empty(80, device="cuda", dtype=torch.float32)
        self.gain = torch.empty(1, device="cuda", dtype=torch.float32)
        self.alpha = torch.empty_like(self.gain)
        self.workspace = torch.empty(4 * 1024**2, device="cuda", dtype=torch.uint8)

    def project(self, bank, a, out, bits, bias=None, tail=0, fvk=None):
        m = a.numel() // bank.k
        if (not a.is_contiguous() or not out.is_contiguous() or a.dtype != torch.float16 or out.dtype != torch.float16 or
                a.numel() != m * bank.k or out.numel() != m * bank.n or a.numel() > self.act.numel()):
            raise ValueError(f"Unexpected native GR00T FP8 projection ABI at {bank.name}")
        stream = torch.cuda.current_stream().cuda_stream
        gamma = bank.gains[bits].data_ptr()
        cached = self.shared == (a.data_ptr(), m, bank.k, stream)
        if cached and self.shared_a8_ready:
            check(self.reuse_a8(self.gain.data_ptr(), gamma, self.alpha.data_ptr(), stream), "Reuse identical normalized input")
            self.record["activation_reuses"] += 1
        else:
            check(self.quantize(a.data_ptr(), self.act.data_ptr(), a.numel(), self.partials.data_ptr(),
                                self.gain.data_ptr(), gamma, self.alpha.data_ptr(), stream), "Dynamic FP8 activation pack")
            self.shared_a8_ready = cached
        if self.primary and bits == 8:
            weight = bank.words.data_ptr()
            self.record["direct_w8"] += 1
        else:
            self.unpack(bank, bits, self.weight, stream)
            weight = self.weight.data_ptr()
            self.record["online_weight_pack"] += 1
            if bits == 2 and bank.coarse_w2 is not None:
                self.record["coarse_w2_online_pack"] += 1
        variant = 2 if m <= 192 else 0
        self.record["e4m3_matmul"] += 1

        def plain(dst):
            check(self.mm(self.act.data_ptr(), weight, dst, m, bank.n, bank.k, 1.0, self.alpha.data_ptr(),
                          self.workspace.data_ptr(), self.workspace.nbytes, variant, stream), "SM110a E4M3 2SM GEMM")

        if self.fused_tail is not None and bias is not None and self.fused_tail.offer(
            self, bank, plain, m, weight, out, bias, tail, fvk, stream
        ):
            self.record["fused_native_egress"] += 1
            return True
        plain(out.data_ptr())
        return False

    def install(self, runtime, projector=None):
        self.prepare_scratch(runtime)
        original = runtime.launch_exact if projector is None else projector.dispatch
        def native_bank(key):
            return isinstance(runtime.banks[key][1][1], PrefixWeight)

        def tag_last(key, count):
            if native_bank(key) and runtime.trace is not None and len(runtime.trace) == count + 1:
                runtime.trace[-1]["backend"] = "native_qg128_e4m3_primary" if self.primary else "native_qg128_e4m3_online"

        def launch(key, a, out, bits, bias=None, residual=None, tail=0, fvk=None):
            _, (_, bank), _ = runtime.banks[key]
            if not isinstance(bank, PrefixWeight):
                if projector is None:
                    return original(key, a, out, bits)
                if self.shared is not None and projector.cache is None:
                    base_begin(*self.shared)
                    self.record["unchanged_a16_group_ingress"] += 1
                return original(key,a,out,bits,bias,residual,tail,fvk)
            epilogue_done = self.project(bank, a, out, bits, bias, tail, fvk)
            if bias is not None and not epilogue_done:
                stream = torch.cuda.current_stream().cuda_stream
                fvk.add_bias_fp16(out.data_ptr(), bias, out.numel() // bank.n, bank.n, stream)
                if tail == 1:
                    fvk.gelu_inplace_fp16(out.data_ptr(), out.numel(), stream)
                elif tail == 2:
                    fvk.residual_add_fp16(residual, out.data_ptr(), out.numel(), stream)

        original_launch = runtime.launch

        def launch_recorded(key, a, out):
            count = len(runtime.trace) if runtime.trace is not None else 0
            original_launch(key,a,out)
            tag_last(key,count)

        runtime.launch_exact = launch
        runtime.launch = launch_recorded
        if projector is not None:
            base_begin, base_end = projector.begin, projector.end
            base_pointer = projector.pointer_projection

            def begin(data, rows, k, stream):
                if self.shared is not None or projector.cache is not None:
                    raise ValueError("An earlier GR00T projection group is still active")
                self.shared = (data, rows, k, stream)
                self.shared_a8_ready = False

            def end():
                if self.shared is None:
                    raise ValueError("Missing current GR00T projection group")
                if projector.cache is not None:
                    base_end()
                elif self.shared_a8_ready:
                    self.record["elided_a16_group_ingress"] += 1
                self.shared = None
                self.shared_a8_ready = False

            def pointer(x, w, *args, **kwargs):
                count = len(runtime.trace) if runtime.trace is not None else 0
                base_pointer(x, w, *args, **kwargs)
                tag_last(runtime.ptrs[w],count)

            projector.dispatch = launch
            runtime.groot_begin_inputs = begin
            runtime.groot_end_inputs = end
            runtime.fp16_nn = pointer
            runtime.groot_fused_projection = pointer

from pathlib import Path
"""Optional same-route-depth FP4 execution from one resident D weight bank."""
from contextlib import contextmanager
import ctypes as ct
from statistics import median
from unittest.mock import patch

import torch

from dense_gemm import I, P


class NVFP4Pack:
    def __init__(self, run, *, palette=False):
        name = "libprefix_qg128_nvfp4_palette.so" if palette else "libprefix_qg128_nvfp4.so"
        self.lib = ct.CDLL(str(run/ name))
        self.pack = self.lib.thor_qg128_to_nvfp4
        self.pack.argtypes = [P] * 6 + [I] * 5 + [P]
        self.pack.restype = I
        self.palette = palette

    def __call__(self, weight, bits, packed, sfb, stream, start=0, rows=None):
        if weight.words is None or weight.scale is None or weight.center is None:
            raise ValueError("FP4 must consume the selected depth of the shared QG128 bank")
        n, k = weight.n, weight.k
        rows = n if rows is None else rows
        words = weight.words
        if self.palette and bits == 2 and hasattr(weight, "w2_digits"):
            words = weight.w2_digits
            if words.dtype != torch.int32 or words.nbytes != n*k//4 or not words.is_contiguous():
                raise ValueError("W2 palette sidecar must contain one contiguous N-major digit plane")
        elif hasattr(weight, "code_bits"):
            raise ValueError("An E4M3 primary needs an exact W2 digit sidecar for NVFP4")
        args = [x.data_ptr() for x in (words, weight.scale, weight.center, weight.gains[bits][0])]
        code = self.pack(*args, packed, sfb, n, k, bits, start, rows, stream)
        if code:
            raise ValueError(f"Shared QG128 to NVFP4 ({bits} bits) failed with status {code}")


class LiveNVFP4Prefix:
    def __init__(self, run, dense, layers, depths=(2, 4, 6, 8), *, eligible_pairs=None, palette=False):
        from flash_rt import flash_rt_fp4, flash_rt_pi05_thor

        self.dense = dense
        self.layers = frozenset(layers)
        self.depths = frozenset(depths)
        if (not self.layers or not self.layers.issubset(range(17)) or not self.depths or
                not self.depths.issubset({2, 4, 6, 8})):
            raise ValueError("Invalid prefix MLP NVFP4 scope")
        static_scope = {(layer, bits) for layer in self.layers for bits in self.depths}
        self.eligible = static_scope if eligible_pairs is None else set(eligible_pairs)
        if not self.eligible.issubset(static_scope):
            raise ValueError("NVFP4 eligibility must remain inside the specified layer/depth scope")
        self.kernels = flash_rt_pi05_thor
        self.rows = flash_rt_fp4
        self.pack = NVFP4Pack(run, palette=palette)
        self.palette = palette
        self.active = None
        self.prepared = False
        self.launches = 0
        self.uses = []

    def uses_nvfp4(self, layer, bits):
        return (layer, bits) in self.eligible

    def prepare(self, frontend, banks=None):
        from flash_rt.executors.fp4_utils import FP4ActScratch

        dense = self.dense
        m, d, h = frontend.Se, frontend.De, frontend.He
        if (d, h) != (2048, 16384) or m <= 0 or len(dense.minor) != 2:
            raise ValueError("NVFP4 needs the native prefix shape and separate minor-projection scratch")
        shape = [(2*h, d), (d, h)]
        packed_sizes = [n*k//2 for n, k in shape]
        scale_sizes = [self.rows.sfa_size_bytes(n, k, True) for n, k in shape]
        gate, down, sf = dense.down_temp, dense.weight_scratch, dense.second
        if (min(gate.nbytes - packed_sizes[0], down.nbytes - packed_sizes[1],
                sf.nbytes - sum(scale_sizes)) < 0 or len({t.data_ptr() for t in (gate, down, sf, *dense.minor)}) != 5):
            raise ValueError("FP4 scratch aliases an active prefix buffer or is too short")
        self.gate_act = FP4ActScratch(m, d)
        self.down_act = FP4ActScratch(m, h)
        self.prepared = True
        if banks is not None:
            for layer, depth in self.eligible:
                for projection in (2, 3):
                    w = banks["prefix", layer, projection]
                    if w.special is not None or w.words is None or depth not in w.gains:
                        raise ValueError(("Missing actual shared bank depth", layer, projection, depth))

        self.retained = {}
        stream = torch.cuda.current_stream().cuda_stream
        for layer, width in sorted(self.eligible):
            if banks is None or width != 2:
                raise ValueError("Expected a real W2 checkpoint operand")
            pairs = []
            for part in (2, 3):
                w = banks["prefix", layer, part]
                packed = torch.empty(w.n*w.k//2, device="cuda", dtype=torch.uint8)
                sf = torch.zeros(self.rows.sfa_size_bytes(w.n,w.k,True), device="cuda", dtype=torch.uint8)
                self.pack(w,width,packed.data_ptr(),sf.data_ptr(),stream)
                pairs.append((packed,sf))
            self.retained[layer,width] = pairs
        torch.cuda.synchronize()
        act = sum(row.packed.nbytes + row.sfa.nbytes for row in (self.gate_act, self.down_act))
        return dict(scope=[list(pair) for pair in sorted(self.eligible)], routes_unchanged=True,
                    source="selected N-major QG128 D banks through the original selected E4M3 rounding",
                    operands="FlashRT NVFP4 E2M1/UE4M3 block16, extra quantization",
                    w2_palette=self.palette,
                    optional_weight_copy_bytes=0, additional_weight_scratch_bytes=0,
                    reused_weight_bytes=sum(packed_sizes)+sum(scale_sizes), additional_activation_bytes=act)

    @staticmethod
    def ptrs(act):
        return act.packed.data_ptr(), act.sfa.data_ptr()

    @contextmanager
    def capture(self, router):
        import native_router

        if not self.prepared:
            raise ValueError("Prepare NVFP4 scratch before capturing a graph")
        owner = self
        dense = self.dense
        wrap_route, project, group = native_router.route_wrap, dense.project, dense.group

        class Kernels:
            def __init__(self, original):
                self.original = original

            def __getattr__(self, name):
                return getattr(self.original, name)

            def residual_add_rms_norm_fp8_noweight_fp16(self, x, fg, out, m, k, scale, stream):
                if owner.active is None:
                    return self.original.residual_add_rms_norm_fp8_noweight_fp16(x, fg, out, m, k, scale, stream)
                weights, _, _, index = owner.active
                if index != 2 or m != owner.gate_act.max_M or k != owner.gate_act.K:
                    raise ValueError("Unexpected NVFP4 normalized Gate/Up input")
                packed, sfa = owner.ptrs(owner.gate_act)
                owner.rows.residual_add_rms_norm_fp4_sfa_fp16(x, fg, packed, sfa, m, k, stream)

        def install(function, stage, visit):
            original = wrap_route(function, stage, visit)
            if stage != "prefix":
                return original

            def run(gemm, kernels, *args, **kwargs):
                return original(gemm, Kernels(kernels), *args, **kwargs)

            return run

        @contextmanager
        def group_selected(weights, bits, stream):
            if len(weights) != 4 or weights[0].stage != "prefix" or not owner.uses_nvfp4(weights[0].layer, bits):
                with group(weights, bits, stream):
                    yield
                return
            main = torch.cuda.current_stream()
            if owner.active is not None or main.cuda_stream != stream:
                raise ValueError("NVFP4 branch tried to reuse an active weight scratch")
            owner.active = [weights, bits, main, 0]
            dense.pack_minor.wait_stream(main)
            for i in range(2):
                dense.pack_small(weights[i], bits, dense.minor[i], dense.pack_minor.cuda_stream)
                dense.minor_ready[i].record(dense.pack_minor)
            owner.weights = [tuple(t.data_ptr() for t in pair)
                             for pair in owner.retained[weights[0].layer,bits]]
            try:
                yield
                if owner.active[3] != 4:
                    raise ValueError("Incomplete four-projection NVFP4 branch")
            finally:
                main.wait_stream(dense.pack_minor)
                owner.active = None

        def project_selected(w, bits, a, y, m, n, k, scale, stream, bias=None, epilogue=None):
            if owner.active is None:
                return project(w, bits, a, y, m, n, k, scale, stream, bias, epilogue)
            weights, depth, main, index = owner.active
            if w is not weights[index] or depth != bits or bias is not None or (n, k) != (w.n, w.k):
                raise ValueError("NVFP4 projection order differed from native D")
            if index < 2:
                main.wait_event(dense.minor_ready[index])
                rc = dense.gemm(a, dense.minor[index].data_ptr(), y, m, n, k, float(scale*w.gains[bits][1]),
                                stream, dense.config[m, n, k])
                dense.check(rc, "Exact NVFP4 branch's QKV/O")
            else:
                pair = owner.weights[index-2]
                gate, hidden, width, act_scales = dense.compact_encoder
                ga, gs = owner.ptrs(owner.gate_act)
                ha, hs = owner.ptrs(owner.down_act)
                if index == 2:
                    if y != gate or width * 2 != n or dense.compact_pending is not None:
                        raise ValueError("NVFP4 Gate/Up differed from original compact boundary")
                    rc = owner.kernels.pi05_cutlass_fp4_gemm_geglu_il_hw_nod(
                        ga, gs, *pair, dense.compact_gate.dummy.data_ptr(), ha, hs, m, n, k, stream)
                    dense.check(rc, "Native Thor FP4 compact Gate/Up")
                    dense.compact_pending = (gate, hidden, m, width, act_scales + (4 * w.layer + 3) * 4, stream)
                else:
                    if a != hidden or k != width:
                        raise ValueError("NVFP4 Down differed from original compact boundary")
                    rc = owner.kernels.pi05_cutlass_fp4_gemm_variant(7, ha, hs, *pair, y, m, n, k, 1.0, 0.0, stream)
                    dense.check(rc, "Native Thor FP4 Down")
                    owner.uses.append([w.layer, bits])
                owner.launches += 1
            owner.active[3] += 1

        with patch.object(native_router, "route_wrap", install), patch.object(dense, "group", group_selected), \
             patch.object(dense, "project", project_selected):
            yield


def qualify_prefix(run, dense, frontend, banks, *, palette_w2=False):
    """Bind the measured W2 MLP choices; all other widths use their exact source operands."""
    import json
    pairs = [tuple(row) for row in json.loads((Path(__file__).resolve().parents[1]/"config/selection.json").read_bytes())["palette"]]
    if not palette_w2 or any(bit!=2 for _,bit in pairs) or len(pairs)!=17:
        raise ValueError("The selected PI0.5 W2 palette configuration changed")
    backend = LiveNVFP4Prefix(run, dense, [layer for layer,_ in pairs], (2,), eligible_pairs=pairs, palette=True)
    return backend, dict(selected=pairs, w2_palette=True, deployment=backend.prepare(frontend,banks))

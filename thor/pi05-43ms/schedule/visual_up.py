"""Store SigLIP FFN Up directly in Down's native E4M3 activation layout."""
from contextlib import contextmanager
import ctypes as ct
from unittest.mock import patch

import torch

import native_router
from visual_tail import VisualTail


SHAPE = (512, 4304, 1152)


class VisualCompactUp(VisualTail):
    def __init__(self, run):
        super().__init__(run)
        self.compact_library = ct.CDLL(str(run / "build/libvisual_up.so"))
        self.compact_launch = self.compact_library.thor_2sm_visual_up_fp8
        pointer = ct.c_void_p
        self.compact_launch.argtypes = [pointer] * 4 + [ct.c_float, pointer, ct.c_size_t, pointer]
        self.compact_launch.restype = ct.c_int
        self.compact_qualified = False
        self.hidden_token = torch.empty(64, dtype=torch.uint8, device="cuda")
        self.binding = None
        self.pending = None
        self.capture_launches = 0
        self.freed_hidden_bytes = 0

    def compact(self, a, b, out, bias, alpha, workspace, stream):
        return self.compact_launch(a, b, out, bias, alpha, workspace.data_ptr(), workspace.nbytes, stream)

    def project(self, a, b, y, m, n, k, alpha, stream, bias, epilogue, workspace):
        if self.binding is None or epilogue != 1:
            return super().project(a, b, y, m, n, k, alpha, stream, bias, epilogue, workspace)
        hidden, compact, descale = self.binding
        if (m, n, k) != SHAPE or y != hidden or self.pending is not None or not self.compact_qualified:
            raise ValueError("Unexpected SigLIP Up geometry or producer")
        code = self.compact(a, b, compact, bias, alpha, workspace, stream)
        if code == 0:
            self.pending = (hidden, compact, descale, m * n, stream)
            self.capture_launches += 1
        return code

    @contextmanager
    def capture(self, router):
        frontend = router.f
        if not self.compact_qualified or (*SHAPE, 1) not in self.qualified:
            raise ValueError("SigLIP FP8 epilogue qualification is required before capture")
        if frontend._unit_scale.item() != 1.0 or not torch.is_tensor(frontend._sig_hidden):
            raise ValueError("Expected an unchanged FlashRT unit scale and SigLIP hidden allocation")
        original_wrap = native_router.route_wrap
        original_hidden = frontend._sig_hidden
        original_pointer = frontend._sig_bufs["hidden"]
        token_pointer = self.hidden_token.data_ptr()
        owner = self

        class Kernels:
            def __init__(self, original):
                self.original = original

            def __getattr__(self, name):
                return getattr(self.original, name)

            def quantize_fp8_static_fp16(self, hidden, dest, descale, size, stream):
                if hidden != token_pointer:
                    return self.original.quantize_fp8_static_fp16(hidden, dest, descale, size, stream)
                if owner.pending != (hidden, dest, descale, size, stream):
                    raise ValueError("FlashRT SigLIP quantization did not match the fused producer")
                owner.pending = None

        def wrap(function, stage, visit):
            routed = original_wrap(function, stage, visit)
            if stage != "vision":
                return routed

            def run(gemm, kernels, buffers, weights, dims, *args, **kwargs):
                if buffers["hidden"] != token_pointer or weights["unit_scale"] != frontend._unit_scale.data_ptr():
                    raise ValueError("FlashRT SigLIP buffers changed")
                owner.binding = (buffers["hidden"], buffers["hid_fp8"], weights["unit_scale"])
                try:
                    return routed(gemm, Kernels(kernels), buffers, weights, dims, *args, **kwargs)
                finally:
                    owner.binding = None
                    if owner.pending is not None:
                        raise ValueError("Fused SigLIP producer did not meet its quantize consumer")

            return run

        frontend._sig_hidden = native_router.OpaqueAddress(token_pointer)
        frontend._sig_bufs["hidden"] = token_pointer
        try:
            with patch.object(native_router, "route_wrap", wrap):
                yield
            if not self.capture_launches:
                raise ValueError("No compact SigLIP Up GEMMs were captured")
        except BaseException:
            frontend._sig_hidden = original_hidden
            frontend._sig_bufs["hidden"] = original_pointer
            raise
        self.freed_hidden_bytes = original_hidden.nbytes - self.hidden_token.nbytes

    @torch.inference_mode()
    def qualify_compact(self, dense):
        """Compare all output bytes against qualified half GELU plus native quantize."""
        from flash_rt.frontends.torch.pi05_thor import fvk

        m, n, k = SHAPE
        if (*SHAPE, 1) not in self.qualified:
            raise ValueError("The existing SigLIP GELU producer must be bitwise qualified")
        stream = torch.cuda.Stream()
        s = stream.cuda_stream
        generator = torch.Generator(device="cuda").manual_seed(71571)
        a = torch.randn((m, k), generator=generator, device="cuda").to(torch.float8_e4m3fn)
        b = torch.randn((n, k), generator=generator, device="cuda").to(torch.float8_e4m3fn)
        bias = torch.randn(n, generator=generator, device="cuda", dtype=torch.float16)
        hidden = torch.empty((m, n), device="cuda", dtype=torch.float16)
        expected = torch.empty((m, n), device="cuda", dtype=torch.uint8)
        actual = torch.empty_like(expected)
        descale = torch.ones(1, device="cuda", dtype=torch.float32)
        stream.wait_stream(torch.cuda.current_stream())
        alpha = 0.0317

        def original():
            dense.check(super(VisualCompactUp, self).project(a.data_ptr(), b.data_ptr(), hidden.data_ptr(), m, n, k,
                                                           alpha, s, bias.data_ptr(), 1, dense.workspace),
                        "Reference FP16 SigLIP Up GEMM")
            fvk.quantize_fp8_static_fp16(hidden.data_ptr(), expected.data_ptr(), descale.data_ptr(), m * n, s)

        def fused():
            dense.check(self.compact(a.data_ptr(), b.data_ptr(), actual.data_ptr(), bias.data_ptr(), alpha,
                                     dense.workspace, s), "Fused FP8 SigLIP Up GEMM")

        records = []
        timing = {}
        with torch.cuda.stream(stream):
            for alpha in (0.00391, 0.0317, 0.75, 16.0):
                original()
                fused()
                differing = int(torch.count_nonzero(actual != expected).item())
                records.append(dict(alpha=alpha, differing_bytes=differing, count=m * n, bitwise=differing == 0))
            self.compact_qualified = all(row["bitwise"] for row in records)
            alpha = 0.0317
            if self.compact_qualified:
                for label, operation in (("gemm_gelu_then_fp8", original), ("gemm_gelu_fp8", fused)):
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        for _ in range(12):
                            operation()
                    start = torch.cuda.Event(enable_timing=True)
                    stop = torch.cuda.Event(enable_timing=True)
                    graph.replay()
                    samples = []
                    for _ in range(5):
                        start.record(stream)
                        graph.replay()
                        stop.record(stream)
                        stop.synchronize()
                        samples.append(start.elapsed_time(stop) * 1000 / 12)
                    timing[label] = samples
        return dict(shape=SHAPE, comparisons=records, graph_us_per_projection=timing,
                    output_fp8_bytes=m * n, omitted_fp16_intermediate_bytes=2 * m * n,
                    qualified=self.compact_qualified)

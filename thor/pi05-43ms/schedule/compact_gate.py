"""Pair each prefix Gate/Up row once at load and store only Down's packed A8 input."""
from contextlib import contextmanager
import ctypes as ct
import os
from unittest.mock import patch

import torch

from dense_gemm import I, P
import native_router


class CompactKernel:
    def __init__(self, run, dense):
        self.store = os.environ.get("THOR_COMPACT_STORE", "packed")
        library = {"packed": "libcompact_gate.so", "scalar": "libcompact_gate_scalar.so"}[self.store]
        self.library = ct.CDLL(str(run / "build" / library))
        self.launch = self.library.thor_2sm_compact_gate
        self.launch.argtypes = [P] * 5 + [I] * 4 + [ct.c_float, P, ct.c_size_t, P]
        self.launch.restype = I
        self.dense = dense
        self.dummy = torch.empty(64, dtype=torch.uint8, device="cuda")

    def __call__(self, a, b, out, descale, m, n, h, k, alpha, stream):
        workspace = self.dense.workspace
        self.dense.check(self.launch(a, b, out, self.dummy.data_ptr(), descale, m, n, h, k,
                                     alpha, workspace.data_ptr(), workspace.nbytes, stream),
                         "Two-SM compact Gate/Up GeGLU")


class CompactGateMixin:
    def __init__(self, run, *args, **kwargs):
        super().__init__(run, *args, **kwargs)
        self.compact_gate = CompactKernel(run, self)
        self.compact_encoder = None
        self.compact_projection = None
        self.compact_pending = None
        self.compact_launches = 0
        self.compact_freed_bytes = 0

    def prepare_weight(self, x, stage, layer, projection, widths, scope):
        if stage == "prefix" and projection == 2:
            n, k = x.shape
            if n != 32768 or k != 2048:
                raise ValueError(("Unexpected prefix Gate/Up weight dimensions", n, k))
            x = x.reshape(2, n // 2, k).transpose(0, 1).contiguous().reshape(n, k)
        return super().prepare_weight(x, stage, layer, projection, widths, scope)

    def project(self, w, bits, a, y, m, n, k, scale, stream, bias=None, epilogue=None):
        if w.stage != "prefix" or w.projection != 2:
            return super().project(w, bits, a, y, m, n, k, scale, stream, bias, epilogue)
        gate, hidden, width, act_scales = self.compact_encoder
        if y != gate or n != 2 * width or self.compact_pending is not None or bias is not None:
            raise ValueError("Expected the native prefix Gate/Up producer")
        descale = act_scales + (4 * w.layer + 3) * 4
        initial = self.compact_launches
        self.compact_projection = (gate, hidden, width, descale)
        try:
            super().project(w, bits, a, y, m, n, k, scale, stream, bias, epilogue)
        finally:
            self.compact_projection = None
        if self.compact_launches == initial:
            raise ValueError("The prefix Gate/Up GEMM bypassed the compact epilogue")
        self.compact_pending = (gate, hidden, m, width, descale, stream)

    def gemm(self, a, b, y, m, n, k, alpha, stream, variant):
        if self.compact_projection is None:
            return super().gemm(a, b, y, m, n, k, alpha, stream, variant)
        return self._launch_compact(a, b, y, m, n, k, 0, alpha, stream, variant)

    def launch_window(self, a, b, y, m, n, k, ld, begin, alpha, stream, variant):
        if self.compact_projection is None:
            return super().launch_window(a, b, y, m, n, k, ld, begin, alpha, stream, variant)
        if ld != 2 * self.compact_projection[2]:
            raise ValueError("Unexpected total Gate/Up width")
        return self._launch_compact(a, b, y, m, n, k, begin, alpha, stream, variant)

    def _launch_compact(self, a, b, y, m, n, k, begin, alpha, stream, variant):
        gate, hidden, width, descale = self.compact_projection
        if gate != y or variant != 1 or (n + begin) > 2 * width or begin % 256:
            raise ValueError("The compact Gate/Up epilogue requires the original variant-1 geometry")
        self.compact_gate(a, b, hidden + begin // 2, descale, m, n, width, k, alpha, stream)
        self.compact_launches += 1
        return 0

    @contextmanager
    def compact_capture(self, router):
        """Replace the native consumer only for an immediately matched compact producer."""
        frontend = router.f
        wrap = native_router.route_wrap
        owner = self

        class Kernels:
            def __init__(self, original):
                self.original = original

            def __getattr__(self, name):
                return getattr(self.original, name)

            def gate_geglu_merged_fp8_fp16(self, gate, out, rows, cols, scale, stream):
                if owner.compact_pending != (gate, out, rows, cols, scale, stream):
                    raise ValueError("Native GeGLU consumer did not match the compact Gate/Up producer")
                owner.compact_pending = None

        def install(function, stage, visit):
            native = wrap(function, stage, visit)
            if stage != "prefix":
                return native

            def run(gemm, kernels, buffers, weights, dims, *args, **kwargs):
                owner.compact_encoder = (buffers["gate"], buffers["hid_fp8"], dims["H"], weights["act_scales"])
                try:
                    return native(gemm, Kernels(kernels), buffers, weights, dims, *args, **kwargs)
                finally:
                    owner.compact_encoder = None
                    if owner.compact_pending is not None:
                        raise ValueError("The native GeGLU consumer was skipped outside its own boundary")
            return run

        if torch.is_tensor(frontend._enc_gate):
            torch.cuda.synchronize()
            full_gate = frontend._enc_gate
            self.compact_freed_bytes = full_gate.nbytes
            frontend._enc_gate = native_router.OpaqueAddress(self.compact_gate.dummy.data_ptr())
        else:
            full_gate = None
        try:
            with patch.object(native_router, "route_wrap", install):
                yield
        except Exception:
            if full_gate is not None:
                frontend._enc_gate = full_gate
            raise

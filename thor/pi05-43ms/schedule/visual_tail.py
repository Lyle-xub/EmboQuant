"""Thor SigLIP 2SM epilogue with the original two rounding boundaries."""
import ctypes as ct

import torch


VISION_OPERATIONS = {
    (512, 1152, 1152): 2,
    (512, 1152, 4304): 2,
    (512, 3456, 1152): 0,
    (512, 4304, 1152): 1,
}


class VisualTail:
    def __init__(self, run):
        self.library = ct.CDLL(str(run / "build/libvisual_tail.so"))
        self.launch = self.library.thor_2sm_visual_tail
        pointer = ct.c_void_p
        integer = ct.c_int
        self.launch.argtypes = (
            [pointer] * 4 + [integer] * 3
            + [ct.c_float, integer, pointer, ct.c_size_t, pointer]
        )
        self.launch.restype = integer
        self.qualified = set()

    def project(self, a, b, y, m, n, k, alpha, stream, bias, epilogue, workspace):
        return self.launch(
            a, b, y, bias, m, n, k, alpha, epilogue,
            workspace.data_ptr(), workspace.nbytes, stream,
        )

    @torch.inference_mode()
    def qualify(self, dense, shapes):
        """Compare the fused and original outputs, including FP16 sign bits."""
        stream = torch.cuda.current_stream().cuda_stream
        generator = torch.Generator(device="cuda").manual_seed(38123)
        self.qualified.clear()
        records = []
        available = set(shapes)
        for shape, epilogue in VISION_OPERATIONS.items():
            m, n, k = shape
            variant = dense.config.get(shape)
            if shape not in available or variant != 0:
                records.append(dict(shape=shape, epilogue=epilogue, variant=variant, status="unavailable"))
                continue
            a = torch.randn((m, k), device="cuda", generator=generator).to(torch.float8_e4m3fn)
            b = torch.randn((n, k), device="cuda", generator=generator).to(torch.float8_e4m3fn)
            bias = torch.randn(n, device="cuda", generator=generator, dtype=torch.float16)
            residual = torch.randn((m, n), device="cuda", generator=generator, dtype=torch.float16)
            materialized = torch.empty_like(residual)
            for alpha in (0.0317, 0.00391):
                expected = residual.clone()
                actual = residual.clone()
                rc = dense.gemm(a.data_ptr(), b.data_ptr(), materialized.data_ptr(), m, n, k, alpha, stream, variant)
                dense.check(rc, "Qualify materialized vision GEMM")
                rc = dense.epilogue(materialized.data_ptr(), expected.data_ptr(), bias.data_ptr(), m, n, epilogue, stream)
                dense.check(rc, "Qualify separate vision tail")
                rc = self.project(a.data_ptr(), b.data_ptr(), actual.data_ptr(), m, n, k, alpha,
                                  stream, bias.data_ptr(), epilogue, dense.workspace)
                if rc:
                    records.append(dict(shape=shape, epilogue=epilogue, variant=variant, alpha=alpha, status="error", code=rc))
                    continue
                count = int((actual.view(torch.int16) != expected.view(torch.int16)).sum().item())
                max_error = float((actual.float() - expected.float()).abs().max().item())
                records.append(dict(shape=shape, epilogue=epilogue, variant=variant, alpha=alpha,
                                    status="exact" if not count else "mismatch", differing_values=count,
                                    max_error=max_error))
            if all(row["status"] == "exact" for row in records[-2:]):
                self.qualified.add((*shape, epilogue))
        return records

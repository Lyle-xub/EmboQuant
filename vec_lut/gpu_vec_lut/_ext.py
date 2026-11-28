import importlib
import os
from functools import lru_cache


@lru_cache(None)
def extension():
    mode = os.getenv("GPU_VEC_LUT_BACKEND", "auto")
    if mode not in ("auto", "extension", "nvrtc"):
        raise ValueError("GPU_VEC_LUT_BACKEND must be auto, extension, or nvrtc")
    if mode != "nvrtc":
        try:
            return importlib.import_module("gpu_vec_lut._C")
        except ImportError as exc:
            if mode == "extension":
                raise RuntimeError("CUDAExtension unavailable. Build with a matching Toolkit/host compiler "
                                   "using pip install -e . --no-build-isolation") from exc
    return None


def backend_name():
    return "extension" if extension() is not None else "nvrtc"

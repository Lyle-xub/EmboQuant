"""Link the RTX GR00T FP8 compatibility and driver diagnostics."""

import os
from pathlib import Path

from qmq_bindings import extension


def fp8_tn(library):
    binary = str(Path(library).resolve(strict=True))
    return extension("_qmq_rtx_groot", "rtx_groot.cpp", (binary,), ("QMQ_RTX_GROOT_TN",))


def cublaslt_version():
    paths = {
        Path(line.split()[-1]).resolve(strict=True)
        for line in Path("/proc/self/maps").read_text().splitlines()
        if len(line.split()) > 5 and "/libcublasLt.so.12" in line.split()[-1]
    }
    if len(paths) > 1:
        raise RuntimeError(f"More than one cuBLASLt 12 library is loaded: {sorted(paths)}")
    if paths:
        binary = str(paths.pop())
    else:
        toolkit = Path(os.environ["CUDA_HOME"])
        binary = str((toolkit / "lib64/libcublasLt.so.12").resolve(strict=True))
    native = extension("_qmq_rtx_groot", "rtx_groot.cpp", (binary,), ("QMQ_RTX_GROOT_LT",))
    return native.cublasLtGetVersion()

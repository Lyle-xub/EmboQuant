"""Select the compiled QMQ Fragment driver, activation, and CUDA copy interfaces."""

import os
from pathlib import Path

from qmq_bindings import extension


def library(path, interface):
    return extension("_qmq_rtx_fragment", "rtx_fragment.cpp", (str(Path(path).resolve(strict=True)),),
                     (f"QMQ_FRAGMENT_{interface.upper()}",))


def cuda_copy():
    root = Path(os.environ.get("CUDA_HOME") or os.environ.get("VLA_CUDA_HOME") or "/usr/local/cuda")
    return library(root / "lib64/libcudart.so", "copy").copy_device

"""Linked RTX projection operators for the existing QG128 binaries."""

import os
from pathlib import Path

from qmq_bindings import extension


def library(path, *groups):
    binary = str(Path(path).resolve(strict=True))
    defines = tuple(f"QMQ_RTX_QG128_{group.upper()}" for group in groups)
    return extension("_qmq_rtx_qg128", "rtx_qg128.cpp", (binary,), defines)


def cuda_runtime():
    return library(Path(os.environ["CUDA_HOME"]) / "lib64/libcudart.so", "runtime")

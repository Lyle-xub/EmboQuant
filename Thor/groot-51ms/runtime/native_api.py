"""Linked GR00T CUDA operators for a single native build."""

from pathlib import Path

from bindings.qmq_bindings import extension


LIBRARIES = (
    "libpixels.so",
    "libgroot_fused_io.so",
    "libgroot_prefix_quant.so",
    "libpack_nk_window.so",
    "libsingle_bank.so",
    "libbank_fast.so",
    "libcross_cache.so",
    "libgroot_graph.so",
    "libdense_2sm.so",
    "libgroot_prefix_epilogue.so",
    "libqg128_action_chain.so",
)


def operators(build):
    root = Path(build).resolve(strict=True)
    libraries = tuple(str(root / name) for name in LIBRARIES)
    return extension("_qmq_groot", "groot.cpp", libraries)

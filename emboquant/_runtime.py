"""ctypes signatures and tensor validation for the Thor C ABI."""

import ctypes as C
from functools import lru_cache

import torch

from ._ops import lib

P = C.c_void_p
I = C.c_int
Z = C.c_size_t


class AttentionArgs(C.Structure):
    _fields_ = (
        [(name, P) for name in ("q", "k", "v", "out", "lse", "workspace")]
        + [("workspace_bytes", Z)]
        + [
            (name, I)
            for name in (
                "batch",
                "sq",
                "sk",
                "hq",
                "hk",
                "dim",
                "dtype",
                "causal",
                "q_stride",
                "k_stride",
                "q_batch_stride",
                "k_batch_stride",
                "device",
                "sms",
            )
        ]
    )


@lru_cache(maxsize=1)
def runtime():
    dll = lib()
    signatures = {
        "ms_reuse_store": [P] * 6 + [I] * 3 + [P],
        "ms_reuse_gated_residual": [P] * 8 + [I] * 4 + [P],
        "ms_rope_kv": [P] * 8 + [I] * 11 + [P],
        "ms_resize_normalize": [P] * 2 + [I] * 6 + [P],
        "ms_fmha": [C.POINTER(AttentionArgs), C.POINTER(Z), P],
        "ms_capture_id": [P, C.POINTER(C.c_uint64)],
        "ms_flat_graph_nodes": [P, C.POINTER(Z)],
        "ms_l2_setup": [Z, C.POINTER(Z), C.POINTER(Z)],
        "ms_l2_mark": [P, C.POINTER(P)],
        "ms_l2_set_nodes": [P, P, P, Z, C.c_float],
    }
    for symbol, signature in {
        "ms_graph_topology": [P, C.POINTER(Z), C.POINTER(Z), C.POINTER(Z)],
        "ms_qwen_qk_rope": [P] * 10 + [I] * 4 + [P],
        "ms_tail_rope_attention": [P] * 7 + [I] * 7 + [P],
        "ms_smolvla_attention": [P] * 9 + [I] * 4 + [P],
        "ms_smolvla_prefix_rope": [P] * 8 + [I] * 3 + [P],
        "ms_smolvla_prefix_rope_expand": [P] * 10 + [I] * 3 + [P],
        "ms_cogact_ddim": [P] * 3 + [C.c_float] * 4 + [P],
        "ms_bf16_scaled_residual": [P] * 4 + [I] * 2 + [P],
        "ms_cogact_pixels": [P] * 5,
        "ms_smolvla_patch": [P] * 6,
        "ms_smolvla_resize_channels_last": [P] * 3,
        "ms_smolvla_vision_shuffle": [P] * 5,
        "ms_smolvla_action_euler": [P] * 7,
        "ms_smolvla_action_embed": [P] * 6,
    }.items():
        if hasattr(dll, symbol):
            signatures[symbol] = signature
    for name, signature in signatures.items():
        fn = getattr(dll, name)
        fn.argtypes = signature
        fn.restype = I
    return dll


def require(t, shape, dtype, device, name):
    if (
        not isinstance(t, torch.Tensor)
        or t.device != device
        or t.dtype != dtype
        or tuple(t.shape) != tuple(shape)
        or not t.is_contiguous()
    ):
        raise ValueError(f"{name} must be contiguous {dtype} {tuple(shape)} on {device}")

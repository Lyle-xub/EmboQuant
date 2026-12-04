"""Allocate graph-lifetime buffers at preparation time."""

import torch


def buffer(shape, dtype, device, arena=None, *, zero=False):
    if arena is None:
        return (torch.zeros if zero else torch.empty)(shape, dtype=dtype, device=device)
    if arena.device != device:
        raise ValueError("workspace arena and tensors must share a device")
    result = arena.empty(shape, dtype=dtype)
    return result.zero_() if zero else result

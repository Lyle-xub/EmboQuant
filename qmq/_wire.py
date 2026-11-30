"""Portable arrays for the private local QMQ worker pipe."""

from dataclasses import dataclass
import sys


@dataclass(frozen=True)
class Array:
    shape: tuple
    dtype: str
    data: bytes


def pack(value):
    torch = sys.modules.get("torch")
    if torch is not None and isinstance(value, torch.Tensor):
        value = value.detach().cpu()
        if value.dtype == torch.bfloat16:
            value = value.float()
        value = value.numpy()
    np = sys.modules.get("numpy")
    if np is not None and isinstance(value, np.ndarray):
        if value.dtype.hasobject or value.dtype.fields is not None:
            raise TypeError("QMQ accepts ordinary NumPy arrays across model environments")
        return Array(value.shape, value.dtype.str, value.tobytes(order="C"))
    if np is not None and isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: pack(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(map(pack, value))
    if isinstance(value, list):
        return list(map(pack, value))
    return value


def unpack(value):
    if isinstance(value, Array):
        import numpy as np

        return np.frombuffer(value.data, dtype=value.dtype).reshape(value.shape).copy()
    if isinstance(value, dict):
        return {key: unpack(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(map(unpack, value))
    if isinstance(value, list):
        return list(map(unpack, value))
    return value

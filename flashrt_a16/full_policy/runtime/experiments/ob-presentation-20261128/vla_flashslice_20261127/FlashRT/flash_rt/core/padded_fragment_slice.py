"""Logical projection tails on a physically aligned single-bank FlashRT fragment."""

import ctypes
from functools import lru_cache, partial
import os
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .fragment_slice import FragmentSliceLinear, catalog
from .slice_aware import WIDTHS


@lru_cache(maxsize=1)
def _copy2d():
    copy = ctypes.CDLL("libcudart.so").cudaMemcpy2DAsync
    size = ctypes.c_size_t
    ptr = ctypes.c_void_p
    copy.argtypes = [ptr, size, ptr, size, size, size, ctypes.c_int, ptr]
    copy.restype = ctypes.c_int
    return copy


def _copy_rows(src, src_width, dst, dst_width, width, rows, stream):
    status = _copy2d()(
        dst, dst_width * 2, src, src_width * 2, width * 2, rows, 3, stream
    )
    if status:
        raise RuntimeError(
            f"FlashRT padded fragment cudaMemcpy2DAsync failed: {status}"
        )


class PaddedFragmentSliceLinear(nn.Module):
    """All widths share the same padded packed bank and per-stream BF16 workspace."""

    def __init__(self, bank, k, n):
        super().__init__()
        self.bank = bank
        self.in_features = k
        self.out_features = self.shape_n = n
        self.workspaces = {}

    def _apply(self, fn, recurse=True):
        self.workspaces.clear()
        return super()._apply(fn, recurse=recurse)

    @classmethod
    def from_packed_planes(
        cls, planes, scale, zero, in_features, bias=None, *, model, rows=None
    ):
        k = in_features
        n = planes.shape[-1]
        pk = (k + 127) // 128 * 128
        pn = (n + 63) // 64 * 64
        path = Path(
            os.environ.get(
                "FLASHRT_FRAGMENT_CATALOG",
                Path(__file__).resolve().parents[3]
                / "evidence/kernel/fragment/catalog.json",
            )
        )
        choices = catalog(path)[0].get((model, pk, pn, bias is not None), {})
        if (k, n) == (pk, pn) or set(choices) != set(WIDTHS):
            return FragmentSliceLinear.from_packed_planes(
                planes, scale, zero, k, bias, model=model, rows=rows
            )
        if (
            planes.shape != (4, (k + 15) // 16, n)
            or scale.shape != ((k + 127) // 128, n)
            or zero.shape != scale.shape
        ):
            raise ValueError(
                "Logical fragment plane or group shape differs from the projection."
            )
        padded = F.pad(planes, (0, pn - n, 0, pk // 16 - planes.shape[1]))
        params = [F.pad(p, (0, pn - n)) for p in (scale, zero)]
        b = None if bias is None else F.pad(bias, (0, pn - n))
        bank = FragmentSliceLinear.from_packed_planes(
            padded, *params, pk, bias=b, model=model, rows=rows
        )
        if not isinstance(bank, FragmentSliceLinear):
            raise ValueError("Padded catalog entry does not meet the fragment ABI.")
        return cls(bank, k, n)

    def prepare(self, widths=WIDTHS):
        self.bank.prepare(widths)
        _copy2d()
        return self

    def describe(self, x, bits):
        rows = x if isinstance(x, int) else x.numel() // self.in_features
        result = self.bank.describe(rows, bits)
        result.update(
            K=self.in_features,
            M=self.out_features,
            physical_k=self.bank.in_features,
            physical_n=self.bank.out_features,
            padded_fragment=True,
        )
        return result

    def _workspace(self, t, stream):
        key = t, stream
        if key not in self.workspaces:
            dtype_device = dict(dtype=torch.bfloat16, device=self.bank.words.device)
            # A stream owns the zero suffix of each K-padded row for its entire lifetime.
            # First use must occur with that stream current, so initialization precedes GEMM.
            current = torch.cuda.current_stream(self.bank.words.device)
            if current.cuda_stream != stream:
                current = (
                    torch.cuda.ExternalStream(stream, device=self.bank.words.device)
                    if stream
                    else torch.cuda.default_stream(self.bank.words.device)
                )
            with torch.cuda.stream(current):
                a = (
                    torch.zeros((t, self.bank.in_features), **dtype_device)
                    if self.in_features != self.bank.in_features
                    else None
                )
                y = (
                    torch.empty((t, self.bank.out_features), **dtype_device)
                    if self.out_features != self.bank.out_features
                    else None
                )
            self.workspaces[key] = a, y
        return self.workspaces[key]

    def launch_into(self, x_ptr, y_ptr, rows, bits, stream_ptr):
        a, out = self._workspace(rows, stream_ptr)
        if a is not None:
            _copy_rows(
                x_ptr,
                self.in_features,
                a.data_ptr(),
                self.bank.in_features,
                self.in_features,
                rows,
                stream_ptr,
            )
            x_ptr = a.data_ptr()
        self.bank.launch_into(
            x_ptr, y_ptr if out is None else out.data_ptr(), rows, bits, stream_ptr
        )
        if out is not None:
            _copy_rows(
                out.data_ptr(),
                self.bank.out_features,
                y_ptr,
                self.out_features,
                self.out_features,
                rows,
                stream_ptr,
            )

    def forward(self, x, bits=4):
        if (
            x.ndim < 1
            or not x.is_floating_point()
            or x.shape[-1] != self.in_features
            or x.device != self.bank.words.device
        ):
            raise ValueError("Wrong padded fragment input shape/device.")
        a = x.reshape(-1, self.in_features).to(torch.bfloat16).contiguous()
        out = torch.empty(
            (*x.shape[:-1], self.out_features), device=x.device, dtype=torch.bfloat16
        )
        if a.shape[0]:
            self.launch_into(
                a.data_ptr(),
                out.data_ptr(),
                a.shape[0],
                bits,
                torch.cuda.current_stream(a.device).cuda_stream,
            )
        return out.to(x.dtype)

    def bind(self, bits, *, prepared=True):
        self.prepare((bits,))
        return partial(self, bits=bits)

"""Prepared QG128 projections backed by verified historical SM120 Fragment images."""

import ctypes as ct
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import torch
from torch.nn import functional as F


class FragmentCoverageError(ValueError):
    """The archived image catalogue does not include the requested geometry."""


def _call(fn, *args):
    if status := fn(*args):
        raise RuntimeError(f"{fn.__name__} failed with CUDA status {status}")


@lru_cache(maxsize=None)
def _library(path):
    lib = ct.CDLL(str(path))
    p, i = ct.c_void_p, ct.c_int
    lib.flashrt_fragment_pack.argtypes = [p, p, i, i, i, i, p]
    lib.flashrt_fragment_open.argtypes = [ct.c_char_p, ct.c_char_p, ct.POINTER(i), ct.POINTER(p)]
    lib.flashrt_fragment_launch.argtypes = [p] * 8 + [i, p]
    for op in (lib.flashrt_fragment_pack, lib.flashrt_fragment_open, lib.flashrt_fragment_launch):
        op.restype = i
    return lib


@lru_cache(maxsize=1)
def _copy():
    op = ct.CDLL("libcudart.so").cudaMemcpy2DAsync
    p, z = ct.c_void_p, ct.c_size_t
    op.argtypes = [p, z, p, z, z, z, ct.c_int, p]
    op.restype = ct.c_int
    return op


@lru_cache(maxsize=None)
def _catalog(path):
    data = json.loads(path.read_bytes())
    routes = {}
    for row in data["routes"] + data.get("exact_overrides", []):
        key = row["model"], row["K"], row["M"], row["bias"], row["bits"]
        routes.setdefault(key, {})[row["T"]] = row["sha256"]
    return data["images"], routes


@lru_cache(maxsize=None)
def _open(catalog, library, sha, device):
    image = _catalog(catalog)[0][sha]
    path = catalog.parent / image.get("file", f"bin/{sha}.cubin")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != sha:
            raise ValueError(f"Historical Fragment CUBIN digest changed at {path}")
    params = (ct.c_int * 20)(*image["params"])
    handle = ct.c_void_p()
    with torch.cuda.device(device):
        _call(_library(library).flashrt_fragment_open, os.fsencode(path), image["symbol"].encode(),
              params, ct.byref(handle))
    return handle.value


def _layout(tensor, order):
    return tensor.reshape(-1, order.numel()).index_select(1, order).reshape(tensor.shape)


def _align(value, multiple):
    return (value + multiple - 1) // multiple * multiple


class FragmentProjection:
    """Pack canonical MoBiQuant planes once and launch historical kernels directly.

    The caller provides the canonical center `(2 - zero) * scale`. Widths in one bank
    share packed prefix planes, BF16 affine data, and any bias. An explicit physical
    shape can use a larger historical image with zeros in all added activation lanes.
    """

    def __init__(self, words, scale, center, k, *, model, widths=(2, 4), bias=None, rows=None,
                 strict_rows=False, physical_shape=None, image_shas=None, scratch=None, runtime_shape=None):
        self.catalog = Path(os.environ.get("QMQ_FRAGMENT_CATALOG_OVERRIDE") or os.environ["FLASHRT_FRAGMENT_CATALOG"])
        self.library = Path(os.environ["QMQ_FRAGMENT_LIBRARY"])
        self.strict_rows = strict_rows
        n = words.shape[-1]
        self.k, self.n = runtime_shape or (k, n)
        self.pk, self.pn = physical_shape or (_align(k, 128), _align(n, 64))
        self.device = words.device
        self.selected = {}
        self.opened = {}
        self.locks = {}
        self.scratch = {} if scratch is None else scratch
        widths = tuple(dict.fromkeys(widths))
        if not widths or any(bits not in (2, 4, 6, 8) for bits in widths):
            raise ValueError("Expected widths in {2, 4, 6, 8}")
        if (self.pk < k or self.pn < n or self.pk % 128 or self.pn % 64
                or self.k not in (k, self.pk) or self.n not in (n, self.pn)):
            raise ValueError(f"Invalid padded Fragment geometry {(k, n, self.pk, self.pn)}")
        if (words.shape != (4, _align(k, 16) // 16, n) or words.dtype != torch.int32
                or scale.shape != center.shape or scale.shape != (_align(k, 128) // 128, n)):
            raise ValueError("Expected canonical QG128 planes and affine parameters")
        if bias is not None and bias.shape != (n,):
            raise ValueError("Expected one bias value per logical output channel")
        images, routes = _catalog(self.catalog)
        for with_bias in ((True,) if bias is not None else (False, True)):
            self.routes = {bits: routes.get((model, self.pk, self.pn, with_bias, bits)) for bits in widths}
            if image_shas is None and all(self.routes.values()):
                break
            if image_shas is not None:
                if rows is None:
                    raise ValueError("Specify rows when pinning historical Fragment images")
                self.routes = {bits: {rows: image_shas[bits]} for bits in widths}
                with_bias = bool(images[image_shas[widths[0]]]["params"][3])
                break
        else:
            raise FragmentCoverageError(f"No {model} Fragment image for K={self.pk}, N={self.pn}, widths={widths}, bias={bias is not None}")
        self.images = images
        self.widths = widths
        if not words.is_cuda or torch.cuda.get_device_capability(words.device) != (12, 0):
            raise ValueError("Historical SM120 Fragment requires an SM120 CUDA device")
        if any(t.device != words.device for t in (scale, center) + (() if bias is None else (bias,))):
            raise ValueError("Fragment weight tensors must share a CUDA device")
        if bias is not None and not with_bias:
            raise ValueError("Historical image ABI cannot consume the supplied bias")

        with torch.cuda.device(self.device):
            words = words.contiguous()
            packed = words.new_empty((4, self.pk // 16, self.pn))
            stream = torch.cuda.current_stream(self.device).cuda_stream
            _call(_library(self.library).flashrt_fragment_pack, words.data_ptr(), packed.data_ptr(), n,
                  words.shape[1], self.pn, packed.shape[1], stream)
            self.words = packed if max(widths) == 8 else packed[:max(widths) // 2].clone()
            order = torch.arange(64, device=self.device).reshape(8, 8).T.contiguous().flatten()
            padding = (0, self.pn - n, 0, self.pk // 128 - scale.shape[0])
            self.scale = _layout(F.pad(scale.bfloat16(), padding), order)
            self.center = _layout(F.pad(center.bfloat16(), padding), order)
            self.bias = None
            if with_bias:
                if bias is None:
                    self.bias = self.scale.new_zeros(self.pn)
                else:
                    bias_order = torch.arange(32, device=self.device).reshape(4, 4, 2).transpose(0, 1).contiguous().flatten()
                    self.bias = _layout(F.pad(bias.bfloat16(), (0, self.pn - n)), bias_order)
            if rows is not None:
                self.prepare(rows, stream)

    def _entry(self, rows, bits):
        choices = self.routes[bits]
        if self.strict_rows and rows not in choices:
            raise FragmentCoverageError(f"No exact historical row count {rows} for K={self.pk}, N={self.pn}, width={bits}")
        origin = min(choices, key=lambda count: (abs(count - rows), count))
        sha = choices[origin]
        image = self.images[sha]
        if tuple(image["params"][:4]) != (self.pk, self.pn, bits, int(self.bias is not None)):
            raise ValueError(f"Historical Fragment ABI disagrees with the route for {sha}")
        return sha, origin, image

    def describe(self, rows, bits):
        sha, origin, image = self._entry(rows, bits)
        return dict(backend="flashrt_driver_fragment_sm120", k=self.k, n=self.n, rows=rows, bits=bits,
                    physical_k=self.pk, physical_n=self.pn, source_rows=origin, cubin_sha256=sha,
                    executable_sha256=image["executable_sha256"], mangled_name=image["symbol"])

    def preload(self):
        """Load every eligible historical kernel before building Graph branches."""
        for choices in self.routes.values():
            for sha in choices.values():
                if sha not in self.opened:
                    self.opened[sha] = _open(self.catalog, self.library, sha, self.device)

    def prepare_capture_stream(self, stream):
        self.preload()
        if stream not in self.locks:
            current = torch.cuda.current_stream(self.device)
            if current.cuda_stream != stream:
                current = (torch.cuda.ExternalStream(stream, device=self.device) if stream
                           else torch.cuda.default_stream(self.device))
            with torch.cuda.stream(current):
                self.locks[stream] = self.words.new_zeros(2048)

    def _bind(self, rows, bits, *, capturing=False):
        sha, _, _ = self._entry(rows, bits)
        if sha not in self.opened:
            if capturing:
                raise RuntimeError("Preload Fragment images before capturing this branch")
            self.opened[sha] = _open(self.catalog, self.library, sha, self.device)
        self.selected[rows, bits] = self.opened[sha]

    def _scratch(self, rows):
        a = self.scale.new_zeros((rows, self.pk)) if self.pk != self.k else None
        y = self.scale.new_empty((rows, self.pn)) if self.pn != self.n else None
        return a, y

    def prepare(self, rows, stream):
        if rows <= 0:
            raise ValueError("Historical Fragment expects a positive row count")
        for bits in self.widths:
            if (rows, bits) not in self.selected:
                self._bind(rows, bits)
        if stream not in self.locks:
            current = torch.cuda.current_stream(self.device)
            if current.cuda_stream != stream:
                current = (torch.cuda.ExternalStream(stream, device=self.device) if stream
                           else torch.cuda.default_stream(self.device))
            with torch.cuda.stream(current):
                self.locks[stream] = self.words.new_zeros(2048)
        token = self.device, stream, rows, self.k, self.n, self.pk, self.pn
        if token not in self.scratch:
            current = torch.cuda.current_stream(self.device)
            if current.cuda_stream != stream:
                current = (torch.cuda.ExternalStream(stream, device=self.device) if stream
                           else torch.cuda.default_stream(self.device))
            with torch.cuda.stream(current):
                self.scratch[token] = self._scratch(rows)

    def launch_into(self, input_ptr, output_ptr, rows, bits, stream):
        token = self.device, stream, rows, self.k, self.n, self.pk, self.pn
        if (rows, bits) in self.selected and stream in self.locks and token in self.scratch:
            a, y = self.scratch[token]
        elif torch.cuda.is_current_stream_capturing():
            if stream not in self.locks:
                raise RuntimeError("Prepare the Fragment stream outside Graph capture")
            if (rows, bits) not in self.selected:
                self._bind(rows, bits, capturing=True)
            # A buffer initialized inside one branch must never be shared with another.
            a, y = self._scratch(rows)
        else:
            self.prepare(rows, stream)
            a, y = self.scratch[token]
        if a is not None:
            _call(_copy(), a.data_ptr(), 2 * self.pk, input_ptr, 2 * self.k, 2 * self.k, rows, 3, stream)
            input_ptr = a.data_ptr()
        _call(_library(self.library).flashrt_fragment_launch, self.selected[rows, bits], input_ptr,
              self.words.data_ptr(), self.scale.data_ptr(), self.center.data_ptr(),
              None if self.bias is None else self.bias.data_ptr(), output_ptr if y is None else y.data_ptr(),
              self.locks[stream].data_ptr(), rows, stream)
        if y is not None:
            _call(_copy(), output_ptr, 2 * self.n, y.data_ptr(), 2 * self.pn, 2 * self.n, rows, 3, stream)

    def __call__(self, activation, bits):
        if (not activation.is_floating_point() or activation.device != self.device or activation.shape[-1] != self.k):
            raise ValueError("Unsupported activation for this Fragment projection")
        source = activation.bfloat16().contiguous()
        result = source.new_empty((*source.shape[:-1], self.n))
        rows = source.numel() // self.k
        if rows:
            self.launch_into(source.data_ptr(), result.data_ptr(), rows, bits,
                             torch.cuda.current_stream(self.device).cuda_stream)
        return result.to(activation.dtype)

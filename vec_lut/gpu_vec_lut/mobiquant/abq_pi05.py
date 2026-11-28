"""Opt-in ABQ-LLM integer GEMM with the MoBiQuant QG128 affine epilogue.

Build with python scripts/build_abq_pi05.py --arch 120 on SM120. The CUDA
driver loads that architecture-specific module on the current PyTorch stream.
"""
import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch

from gpu_vec_lut._nvrtc import check, libraries


@dataclass(frozen=True)
class Weight:
    planes: torch.Tensor    # [G, bits, N, 4], int32
    delta: torch.Tensor     # [G,N], FP32
    offset: torch.Tensor    # [G,N], FP32
    k: int
    bits: int


@dataclass(frozen=True)
class Activation:
    planes: torch.Tensor    # [G, 8, M, 4], int32
    sums: torch.Tensor      # [G,M], signed int32 sum within each K group
    scales: torch.Tensor    # [M], FP32
    k: int


@lru_cache(None)
def _module(index, context, tile_study):
    arch = "".join(map(str, torch.cuda.get_device_capability(index)))
    suffix = "_tiles" if tile_study else ""
    path = Path(__file__).resolve().parents[2] / ".cache" / "abq-pi05" / f"sm_{arch}{suffix}.cubin"
    if not path.is_file():
        raise RuntimeError(f"Run python scripts/build_abq_pi05.py --arch {arch}" + (" --tiles" if tile_study else ""))
    module = ct.c_void_p()
    check(libraries()[1].cuModuleLoadData(ct.byref(module), path.read_bytes()), "cuModuleLoadData(ABQ)")
    return module


@lru_cache(None)
def _function(index, context, name):
    function = ct.c_void_p()
    module = _module(index, context, name.startswith("abq_tile_"))
    check(libraries()[1].cuModuleGetFunction(ct.byref(function), module, name.encode()),
          "cuModuleGetFunction(" + name + ")")
    return function


def _launch(name, tensors, integers, grid, threads, shared=0):
    device = tensors[0].device
    with torch.cuda.device(device):
        driver = libraries()[1]
        context = ct.c_void_p()
        check(driver.cuCtxGetCurrent(ct.byref(context)), "cuCtxGetCurrent")
        function = _function(device.index, context.value, name)
        values = [ct.c_void_p(t.data_ptr() if t is not None else 0) for t in tensors]
        values.extend(ct.c_int(i) for i in integers)
        args = (ct.c_void_p * len(values))(*[ct.cast(ct.byref(v), ct.c_void_p) for v in values])
        stream = ct.c_void_p(torch.cuda.current_stream(device).cuda_stream)
        check(driver.cuLaunchKernel(function, *grid, threads, 1, 1, shared, stream, args, None), name)


def _validate_x(x):
    if x.ndim != 2 or min(x.shape) < 1 or not x.is_cuda or not x.is_contiguous() or x.dtype != torch.float16:
        raise ValueError("Expected contiguous CUDA FP16 [M,K] input with nonempty dimensions")


def prepare(codes, scale, zero, bits):
    """Offline pack of the requested unsigned prefix. scale and zero are original s0 and z0."""
    if bits not in (2, 4, 6, 8):
        raise ValueError("MoBiQuant prefix must have 2, 4, 6 or 8 bits")
    if codes.ndim != 2 or codes.dtype != torch.uint8 or not codes.is_cuda or min(codes.shape) < 1:
        raise ValueError("Expected CUDA uint8 prefix codes [out,K]")
    n, k = codes.shape
    groups = (k + 127) // 128
    if any(t.dtype != torch.float32 or t.device != codes.device or t.shape != (n, groups)
           for t in (scale, zero)):
        raise ValueError("Expected original CUDA FP32 s0 and z0 [out,ceil(K/128)] on the codes device")
    if bits < 8 and int(codes.max()) >= 1 << bits:
        raise ValueError("Codes exceed prefix width; supply the truncated high bits")
    planes = torch.empty((groups, bits, n, 4), device=codes.device, dtype=torch.int32)
    _launch("abq_pack_w", [codes.contiguous(), planes], [n, k, bits], (groups, n, 1), 128)
    factor = float(1 << (bits - 2))
    delta = (scale / factor).T.contiguous()
    offset = (scale * (0.5 / factor - zero)).T.contiguous()
    return Weight(planes, delta, offset, k, bits)


def a8_reference(x):
    xf = x.float()
    peak = xf.abs().amax(-1, keepdim=True)
    # Keep division tensor/tensor: scalar division can become a multiplication
    # by the rounded reciprocal, unlike the adapter's explicit __fdiv_rn.
    scale = torch.where(peak != 0, peak / torch.full_like(peak, 127.), 1.)
    return torch.round(xf / scale).clamp_(-127, 127).to(torch.int8), scale


def quantize(x):
    """Online per-token symmetric INT8 quantization and ABQ-compatible bit transposition."""
    _validate_x(x)
    m, k = x.shape
    groups = (k + 127) // 128
    args = dict(device=x.device, dtype=torch.int32)
    planes = torch.empty((groups, 8, m, 4), **args)
    sums = torch.empty((groups, m), **args)
    scales = torch.empty(m, device=x.device, dtype=torch.float32)
    _launch("abq_quant", [x, planes, sums, scales], [m, k], (m, 1, 1), 256)
    return Activation(planes, sums, scales, k)


def quantize_dequantize(x):
    """Apply the same A8 quantizer and materialize a single rounded FP16 activation for a TC comparator."""
    _validate_x(x)
    out = torch.empty_like(x)
    _launch("abq_fake_quant", [x, out], list(x.shape), (x.shape[0], 1, 1), 256)
    return out


TILES = ("4x32", "1x32", "2x64", "8x16", "16x8")


def linear_prepacked_tiled(qa, packed, bias=None, tile="4x32"):
    """ABQ grouped main loop, group-affine accumulation, one optional bias and FP16 output."""
    if qa.k != packed.k or qa.planes.device != packed.planes.device:
        raise ValueError("ABQ activation and weight need matching K and device")
    groups, bits, n, _ = packed.planes.shape
    m = qa.scales.numel()
    if tile not in TILES:
        raise ValueError(f"Expected explicit ABQ tile from {TILES}")
    tm, tn = map(int, tile.split("x"))
    if bias is not None:
        if bias.shape != (n,) or bias.device != qa.scales.device or not bias.is_floating_point():
            raise ValueError("Expected optional floating bias [out] on the input device")
        bias = bias.float().contiguous()
    device = qa.scales.device
    partial = torch.empty((groups, m, n), device=device, dtype=torch.float32)
    output = torch.empty((m, n), device=device, dtype=torch.float16)
    # Upstream allocates the larger of its double-buffer input and bit-expanded
    # accumulator, see AqBMMAKernel::{input,output}_buffer_size_static.
    skew = 8 if (bits * tn) % 16 == 0 else 0
    shared = max(2 * (8 * tm + bits * tn) * 128 // 8, (8 * tm) * (bits * tn + skew) * 4)
    name = f"abq_group_w{bits}" if tile == "4x32" else f"abq_tile_{tile}_w{bits}"
    threads = 128 if tile == "1x32" else 256
    _launch(name, [qa.planes, packed.planes, qa.sums, packed.delta, packed.offset, partial],
            [m, n], ((n+tn-1)//tn, (m+tm-1)//tm, groups), threads, shared)
    _launch("abq_reduce", [partial, qa.scales, bias, output], [m, n, groups],
            ((m*n+255)//256, 1, 1), 256)
    return output


def linear_prepacked(qa, packed, bias=None):
    return linear_prepacked_tiled(qa, packed, bias, "4x32")


def linear_tiled(x, packed, bias=None, tile="4x32"):
    return linear_prepacked_tiled(quantize(x), packed, bias, tile)


def linear(x, packed, bias=None):
    """FP16 input to FP16 output including activation quantization, packing and group reduction."""
    return linear_prepacked(quantize(x), packed, bias)

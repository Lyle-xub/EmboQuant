"""Thor attention, vision preprocessing and contiguous KV-cache append bridges."""

import ctypes as C
import importlib.util
import operator
import os
import site
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from ._buffers import buffer
from ._ops import check, lib, ptr, stream
from ._runtime import AttentionArgs, require, runtime

_ROOT = Path(__file__).resolve().parents[1]
_EXPERT_MAX_KEYS = 600


@lru_cache(maxsize=1)
def _fa4():
    # Normal Python environments discover the CuTe DSL and quack themselves.
    # Thor also supports dependency wheels installed into a read-only --target.
    deps = os.environ.get("EMBOQUANT_FA4_DEPS")
    if deps:
        site.addsitedir(deps)
    path = _ROOT / "third_party/flashrt/attention/fa4_backend.py"
    if not path.is_file():
        path = Path(__file__).with_name("_vendor_fa4") / "fa4_backend.py"
    spec = importlib.util.spec_from_file_location("_emboquant_fa4_backend", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@dataclass
class AttentionPlan:
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    out: torch.Tensor
    causal: bool
    backend: str
    lse: torch.Tensor | None
    workspace: torch.Tensor | None
    _args: object

    def run(self, *, copy_output=True):
        with torch.cuda.device(self.q.device):
            if self.backend == "fa4":
                self._args(
                    self.q,
                    self.k,
                    self.v,
                    causal=self.causal,
                    out=self.out,
                    num_splits=1,
                    return_lse=False,
                )
            elif self.backend == "sdpa_flash":
                q, k, v = (t.transpose(1, 2) for t in (self.q, self.k, self.v))
                with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                    result = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal,
                                                            enable_gqa=q.size(1) != k.size(1))
                result = result.transpose(1, 2)
                if not copy_output:
                    return result
                self.out.copy_(result)
            else:
                check(runtime().ms_fmha(C.byref(self._args), None, stream(self.q.device)))
        return self.out


def _require_heads(t, shape, dtype, device):
    if (
        t.shape != shape
        or t.dtype != dtype
        or t.device != device
        or t.stride(-1) != 1
        or t.stride(-2) != shape[-1]
        or t.stride(-3) < shape[-1] * shape[-2]
        or any(v > 2**31 - 1 for v in t.stride())
    ):
        raise ValueError(f"expected packed heads and channels in {shape} {dtype} on {device}")
    if (
        t.ndim == 4
        and t.shape[0] > 1
        and t.stride(0) < t.stride(1) * (t.shape[1] - 1) + shape[-1] * shape[-2]
    ):
        raise ValueError("overlapping attention batches")


def packed_qkv_buffer(batch, rows, heads, dim, device, arena=None):
    """Expose one contiguous projection destination as three strided FMHA operands."""
    packed = buffer((batch * rows, 3 * heads * dim), torch.bfloat16, device, arena)
    operands = tuple(t.view(batch, rows, heads, dim) for t in packed.chunk(3, dim=-1))
    return packed, operands


def prepare_attention(q, k, v, *, causal=False, backend="auto", out=None, arena=None):
    """Prepare [B,S,H,D] attention with packed heads and optional row padding. Causality is bottom-right aligned.

    `fa4` uses FlashRT's vendored CuTe-DSL implementation and supports D=256.
    `fmha` uses the compiled CUTLASS Thor forward kernel with preallocated
    workspace. Both accept grouped queries and write to the supplied output.
    `fmha_thor_out` uses the Thor BF16 schedule and skips the LSE output.
    `sdpa_flash` invokes PyTorch's FlashAttention backend and copies to the
    prepared output. It supports noncausal or square causal attention.
    """
    if not q.is_cuda or q.ndim != 4 or k.ndim != 4 or v.shape != k.shape:
        raise ValueError("expected Q,K,V matrices [B,S,H,D]")
    b, s, h, d = q.shape
    bk, sk, hk, dk = k.shape
    if (
        q.dtype not in (torch.float16, torch.bfloat16)
        or min(b, s, h, d, sk, hk) <= 0
        or bk != b
        or dk != d
        or h % hk
        or d % 8
        or (d > 128 and d != 256)
        or (causal and s > sk)
    ):
        raise ValueError("unsupported attention dimensions, dtype or causal alignment")
    for t in (q, k, v):
        _require_heads(t, t.shape, q.dtype, q.device)
        if t.data_ptr() % 16 or t.stride(1) % 8 or (b > 1 and t.stride(0) % 8):
            raise ValueError("TMA attention requires 16-byte aligned Q/K/V rows")

    out = buffer(q.shape, q.dtype, q.device, arena) if out is None else out
    require(out, q.shape, q.dtype, q.device, "attention output")
    if out.data_ptr() % 16:
        raise ValueError("attention output must be 16-byte aligned")
    if any(t.data_ptr() == out.data_ptr() for t in (q, k, v)):
        raise ValueError("attention output must have separate storage from Q/K/V")
    if backend not in ("auto", "fa4", "fmha", "fmha_thor", "fmha_thor_out", "sdpa_flash"):
        raise ValueError("unknown attention backend")
    output_only = backend == "fmha_thor_out"
    if output_only and q.dtype != torch.bfloat16:
        raise ValueError("output-only Thor FMHA requires BF16")
    with torch.cuda.device(q.device):
        if backend == "sdpa_flash":
            if causal and s != sk:
                raise ValueError("SDPA Flash requires equal Q and K lengths for causal attention")
            return AttentionPlan(q, k, v, out, causal, backend, None, None, None)
        if backend in ("fa4", "auto"):
            loader = _fa4()
            if loader.is_available():
                plan = AttentionPlan(q, k, v, out, causal, "fa4", None, None, loader.fa4_fwd())
                plan.run()  # Resolve lazy DSL compilation before capture.
                return plan
            if backend == "fa4" or d > 128:
                raise RuntimeError(f"FA4 dependencies unavailable: {loader.status()}")
        if k.stride() != v.stride():
            raise ValueError("native FMHA requires equal key/value strides")
        if d > 128:
            raise ValueError("native FMHA supports D <= 128; use FA4 for larger heads")
        lse = None if output_only else buffer((b, h, (s + 127) // 128 * 128), torch.float32, q.device, arena)
        thor_bf16 = backend in ("fmha_thor", "fmha_thor_out") and q.dtype == torch.bfloat16
        args = AttentionArgs(
            *(ptr(t) for t in (q, k, v, out, lse)),
            None,
            0,
            b,
            s,
            sk,
            h,
            hk,
            d,
            2 if thor_bf16 else int(q.dtype == torch.bfloat16),
            int(causal),
            q.stride(1),
            k.stride(1),
            q.stride(0),
            k.stride(0),
            q.device.index,
            torch.cuda.get_device_properties(q.device).multi_processor_count,
        )
        size = C.c_size_t()
        check(runtime().ms_fmha(C.byref(args), C.byref(size), stream(q.device)))
        workspace = buffer((size.value,), torch.uint8, q.device, arena) if size.value else None
        args.workspace, args.workspace_bytes = ptr(workspace), size.value
        plan = AttentionPlan(q, k, v, out, causal, "fmha", lse, workspace, args)
        plan.run()
    return plan


@lru_cache(maxsize=1)
def _expert_attention():
    call = getattr(lib(), "ms_pi05_expert_attention", None)
    if call is None:
        raise RuntimeError("rebuild the Thor library to enable split_kv_thor attention")
    call.argtypes = [C.c_void_p] * 7 + [C.c_int] * 3 + [C.c_void_p]
    call.restype = C.c_int
    return call


def supports_expert_attention(key_rows):
    """The specialized path is optional in ABI 6 and bounded in KV length."""
    return 1 <= key_rows <= _EXPERT_MAX_KEYS and hasattr(lib(), "ms_pi05_expert_attention")


@dataclass(frozen=True)
class ExpertAttentionPlan:
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    out: torch.Tensor
    partial: torch.Tensor
    lse: torch.Tensor
    key_bias: torch.Tensor | None
    causal: bool

    def run(self):
        with torch.cuda.device(self.q.device):
            check(_expert_attention()(
                *(ptr(t) for t in (self.q, self.k, self.v, self.key_bias, self.partial, self.lse, self.out)),
                self.k.shape[1], self.q.stride(1), int(self.causal), stream(self.q.device),
            ))
        return self.out


def prepare_expert_attention(q, k, v, *, causal=False, key_bias=None, out=None, workspace=None):
    """Fixed 8:1 D=256 attention, with optional additive key bias and lower-right causality."""
    if not q.is_cuda or q.ndim != 4 or k.ndim != 4 or not 1 <= k.shape[1] <= _EXPERT_MAX_KEYS or (
        causal and k.shape[1] < q.shape[1]
    ):
        raise ValueError("π0.5 expert attention expects CUDA queries and 1–600 keys")
    q_shape = (1, 10, 8, 256)
    kv_shape = (1, k.shape[1], 1, 256)
    device, dtype = q.device, torch.bfloat16
    _require_heads(q, q_shape, dtype, device)
    if q.stride(1) % 8 or q.data_ptr() % 16:
        raise ValueError("π0.5 expert attention needs 16-byte aligned query rows")
    require(k, kv_shape, dtype, device, "expert keys")
    require(v, kv_shape, dtype, device, "expert values")
    if key_bias is not None:
        require(key_bias, (k.shape[1],), dtype, device, "expert key bias")
    if out is None:
        out = torch.empty(q_shape, device=device, dtype=dtype)
    require(out, q_shape, dtype, device, "expert output")
    if out.untyped_storage().data_ptr() in {t.untyped_storage().data_ptr() for t in (q, k, v)}:
        raise ValueError("expert attention output must not alias Q/K/V")
    pshape, lshape = (10, 80, 256), (80, 10)
    if workspace is None:
        workspace = (torch.empty(pshape, device=device, dtype=torch.float16),
                     torch.empty(lshape, device=device, dtype=torch.float32))
    partial, lse = workspace
    require(partial, pshape, torch.float16, device, "expert split output")
    require(lse, lshape, torch.float32, device, "expert split LSE")
    return ExpertAttentionPlan(q, k, v, out, partial, lse, key_bias, causal)


def rope_kv_into(q, k, v, cos, sin, q_out, k_cache, v_cache, *, offset=0, interleaved=False):
    """Rotate Q,K and append K,V in one launch. cos/sin select the token positions."""
    if not q.is_cuda or q.ndim != 3 or k.ndim != 3 or k_cache.ndim != 3:
        raise ValueError("expected CUDA [S,H,D] input and cache")
    rows, h, d = q.shape
    kh = k.shape[1]
    capacity = k_cache.shape[0]
    offset = operator.index(offset)
    if min(rows, h, kh, d) <= 0 or d % 2 or offset < 0 or offset + rows > capacity:
        raise ValueError("invalid RoPE dimensions or KV cache offset")
    for t, shape in (
        (q, q.shape),
        (k, (rows, kh, d)),
        (v, (rows, kh, d)),
        (q_out, q.shape),
    ):
        _require_heads(t, shape, torch.bfloat16, q.device)
    for t, shape in (
        (cos, (rows, d // 2)),
        (sin, (rows, d // 2)),
        (k_cache, (capacity, kh, d)),
        (v_cache, (capacity, kh, d)),
    ):
        require(t, shape, torch.bfloat16, q.device, "RoPE tensor")
    with torch.cuda.device(q.device):
        check(
            runtime().ms_rope_kv(
                *(ptr(t) for t in (q, k, v, cos, sin, q_out, k_cache, v_cache)),
                rows,
                h,
                kh,
                d,
                offset,
                capacity,
                interleaved,
                q.stride(0),
                k.stride(0),
                v.stride(0),
                q_out.stride(0),
                stream(q.device),
            )
        )
    return q_out


def tail_rope_attention_into(q, kv, cos, sin, query_pos, *, heads, kv_heads=None, dim=128, out=None, arena=None):
    """Single-query NeoX RoPE + exact causal attention over `0..query_pos` in one kernel."""
    kv_heads = heads if kv_heads is None else kv_heads
    if not q.is_cuda or q.dtype != torch.bfloat16 or kv.dtype != torch.bfloat16:
        raise ValueError("tail_rope_attention_into expects CUDA BF16 q and kv tensors")
    if q.shape != (1, heads * dim) or q.stride(-1) != 1:
        raise ValueError(f"expected q shape {(1, heads * dim)} with unit inner stride")
    rows = kv.shape[0]
    if kv.shape != (rows, 2 * kv_heads * dim) or kv.stride(-1) != 1 or kv.stride(0) < 2 * kv_heads * dim:
        raise ValueError(f"expected fused kv shape {(rows, 2 * kv_heads * dim)}")
    k, v = kv.split(kv_heads * dim, dim=-1)
    require(cos, (rows, dim // 2), torch.bfloat16, q.device, "RoPE cos")
    require(sin, (rows, dim // 2), torch.bfloat16, q.device, "RoPE sin")
    require(query_pos, (1,), torch.int64, q.device, "query_pos")
    out = buffer((1, heads * dim), torch.bfloat16, q.device, arena) if out is None else out
    require(out, (1, heads * dim), torch.bfloat16, q.device, "tail attention output")
    with torch.cuda.device(q.device):
        check(
            runtime().ms_tail_rope_attention(
                *(ptr(t) for t in (q, k, v, cos, sin, query_pos, out)),
                rows,
                heads,
                kv_heads,
                dim,
                q.stride(0),
                k.stride(0),
                v.stride(0),
                stream(q.device),
            )
        )
    return out


def smolvla_attention_into(parts, cos, sin, valid, keys, values, out, *, mode, expanded_kv=None):
    """Run SmolVLA RoPE/cache update and, except in prefix_rope mode, masked GQA."""
    modes = {"prefix": 0, "self": 1, "cross": 2, "prefix_rope": 3}
    code = modes[mode]
    rotate_only = mode == "prefix_rope"
    if expanded_kv is not None and not rotate_only:
        raise ValueError("SmolVLA KV expansion requires prefix_rope mode")
    rows = 177 if code == 0 or rotate_only else 50
    q, k, v = (parts, None, None) if code == 2 else parts
    device = q.device
    if not q.is_cuda:
        raise ValueError("SmolVLA attention requires CUDA inputs")
    for t, heads in ((q, 15), (k, 5), (v, 5)):
        if t is not None:
            _require_heads(t.view(rows, heads, 64), (rows, heads, 64), torch.bfloat16, device)
    angles = 177 if rotate_only else 227
    if not rotate_only:
        require(valid, (177,), torch.bool, device, "SmolVLA attention mask")
    for t, shape, dtype in (
        (cos, (angles, 32), torch.float32), (sin, (angles, 32), torch.float32),
        (keys, (227, 5, 64), torch.bfloat16),
        (values, (227, 5, 64), torch.bfloat16), (out, (rows, 960), torch.bfloat16),
    ):
        require(t, shape, dtype, device, "SmolVLA attention buffer")
    with torch.cuda.device(device):
        cuda_stream = stream(device)
        if rotate_only:
            buffers = (q, k, v, cos, sin, keys, values, out)
            if expanded_kv is None:
                kernel = runtime().ms_smolvla_prefix_rope
            else:
                expanded_k, expanded_v = expanded_kv
                for t in (expanded_k, expanded_v):
                    require(t, (15, 177, 64), torch.bfloat16, device, "SmolVLA expanded KV buffer")
                buffers += (expanded_k, expanded_v)
                kernel = runtime().ms_smolvla_prefix_rope_expand
            check(kernel(*(ptr(t) for t in buffers), q.stride(0), k.stride(0), v.stride(0), cuda_stream))
        else:
            check(runtime().ms_smolvla_attention(
                *(ptr(t) for t in (q, k, v, cos, sin, valid, keys, values, out)),
                code, q.stride(0), k.stride(0) if k is not None else 0,
                v.stride(0) if v is not None else 0, cuda_stream,
            ))
    return out


def resize_normalize_into(pixels, out, *, mode="bicubic"):
    """Fuse HWC uint8 resize with CHW BF16 normalization to [-1,1] before interpolation overshoot."""
    if not pixels.is_cuda or pixels.ndim != 4 or pixels.shape[3] != 3 or out.ndim != 4:
        raise ValueError("expected input [views,H,W,3] and output [views,3,OH,OW]")
    n, h, w, _ = pixels.shape
    oh, ow = out.shape[-2:]
    require(pixels, pixels.shape, torch.uint8, pixels.device, "pixels")
    require(out, (n, 3, oh, ow), torch.bfloat16, pixels.device, "vision output")
    if mode not in ("bicubic", "bilinear"):
        raise ValueError("unknown resize mode")
    with torch.cuda.device(pixels.device):
        check(
            runtime().ms_resize_normalize(
                ptr(pixels), ptr(out), n, h, w, oh, ow, mode == "bicubic", stream(pixels.device)
            )
        )
    return out

"""Fixed-shape epilogues used by the Thor model configurations."""

import torch

from .._ops import check, ptr, stream
from .._runtime import require, runtime
from ..attention import _require_heads


def scaled_residual(x, branch, gamma):
    if not x.is_cuda or x.ndim != 2:
        raise ValueError("expected a CUDA residual matrix")
    for tensor, shape in ((x, x.shape), (branch, x.shape), (gamma, (x.shape[1],))):
        require(tensor, shape, torch.bfloat16, x.device, "scaled residual operand")
    with torch.cuda.device(x.device):
        out = torch.empty_like(x)
        check(runtime().ms_bf16_scaled_residual(ptr(x), ptr(branch), ptr(gamma), ptr(out),
                                                *x.shape, stream(x.device)))
    return out


def qwen_qk_rope_into(q, k, v, qw, kw, cosine, sine, plan):
    rows = q.size(0)
    if not q.is_cuda or rows < 1:
        raise ValueError("expected Qwen CUDA input rows")
    for tensor, heads in ((q, 16), (k, 8), (v, 8)):
        _require_heads(tensor, (rows, heads, 128), torch.bfloat16, q.device)
    for tensor, shape in ((qw, (128,)), (kw, (128,)), (cosine, (rows, 64)),
                          (sine, (rows, 64)), (plan.q, (1, rows, 16, 128)),
                          (plan.k, (1, rows, 8, 128)), (plan.v, (1, rows, 8, 128))):
        require(tensor, shape, torch.bfloat16, q.device, "Qwen norm/RoPE operand")
    with torch.cuda.device(q.device):
        check(runtime().ms_qwen_qk_rope(
            *(ptr(t) for t in (q, k, v, qw, kw, cosine, sine, plan.q, plan.k, plan.v)),
            rows, q.stride(0), k.stride(0), v.stride(0), stream(q.device)))


def cogact_ddim_step(eps, sample, coefficients):
    if not sample.is_cuda:
        raise ValueError("expected CUDA diffusion sample")
    require(eps, (2, 17, 7), torch.bfloat16, sample.device, "CFG predictions")
    require(sample, (16, 7), torch.float32, sample.device, "DDIM sample")
    with torch.cuda.device(sample.device):
        out = torch.empty_like(sample)
        check(runtime().ms_cogact_ddim(ptr(eps), ptr(sample), ptr(out),
                                        *coefficients, stream(sample.device)))
    return out

"""Centered NVFP4 mainloop and the sums of its actual packed activations."""

import pytest
import torch
from guarded_planes import guarded_prefix
from test_fused_gemm import decode_fp4, quantize_fp4
from test_producer import unpack_scales
from test_slice_math import reference

from emboquant import ComputeConfig, gemm_into, pack_weight, prepare_gemm
from emboquant.producer import prepare_producer, produce_into


def unpack_activation(p):
    codes = torch.stack((p.fp4 & 15, p.fp4 >> 4), dim=-1).flatten(1)
    scales = unpack_scales(p, p.x.shape[0], codes.shape[1] // 16)
    return decode_fp4(codes) * scales.repeat_interleave(16, 1)


@pytest.mark.parametrize(
    "m,k,dual", [(1, 1, False), (10, 527, True), (33, 387, False), (7, 12011, False)]
)
def test_fused_fp4_group_sums(m, k, dual):
    torch.manual_seed(432)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    p = prepare_producer(x, "rmsnorm", fp8=dual, fp4_sums=True)
    produce_into(p)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        produce_into(p)
    for _ in range(2):
        x.normal_()
        g.replay()
        reference = unpack_activation(p).reshape(m, -1, 128).sum(-1)
        torch.testing.assert_close(p.fp4_group_sums, reference, rtol=2e-6, atol=2e-6)


def test_effect_of_activation_rounding():
    # Identical FP4 values/scales, including identical QG128 sums. With
    # uniform nonzero weights the two exact progressive results differ by
    # >20%, so no deterministic FP4 consumer can approximate both to 2%.
    x = torch.full((2, 128), 1.28125, device="cuda", dtype=torch.bfloat16)
    x[1].fill_(1.71875)
    x[:, ::16] = 6.0
    p = produce_into(prepare_producer(x, fp8=False, fp4_sums=True))
    a = unpack_activation(p)
    assert torch.equal(a[0], a[1])
    assert torch.equal(p.fp4_group_sums[0], p.fp4_group_sums[1])
    targets = x.float().sum(-1)
    bound = (targets[1] - targets[0]) / (targets[0] + targets[1])
    assert bound.item() > 0.1


@pytest.mark.parametrize(
    "m,n,k", [(10, 217, 515), (149, 513, 1536), (287, 137, 4096), (40, 129, 4225)]
)
def test_centered_nvfp4(m, n, k):
    torch.manual_seed(139)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n, k, dtype=torch.bfloat16)
    bank = pack_weight(w)
    p = produce_into(prepare_producer(x, fp8=False, fp4_sums=True))
    bias = torch.randn(n, device="cuda", dtype=torch.bfloat16)
    residual = torch.randn(m, n, device="cuda", dtype=torch.bfloat16)
    plan = prepare_gemm(p, bank, bias=bias, residual=residual, compute=ComputeConfig("centered"))
    a = unpack_activation(p)[:, :k]
    _, _, digits, _ = reference(w)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        gemm_into(plan)
    q = 0
    for pp in range(1, 5):
        q = q * 4 + digits[pp - 1].cuda().float()
        c = 1 << (2 * pp - 1)
        d = 1.0 if pp == 1 else c / 6
        sp = bank.scales.float()[:, :, None] / 4 ** (pp - 1)
        beta = bank.neg_sz.float()[:, :, None] + (c + 0.5) * sp
        sf = (sp * d).clamp_min(1 / 512).to(torch.float8_e4m3fn).float()
        w4 = quantize_fp4((q - c) / d) * sf + beta
        expected = a @ w4[:n].flatten(1)[:, :k].T + bias.float() + residual.float()
        p.route.fill_(pp * 2)
        g.replay()
        assert ((plan.out.float() - expected).norm() / expected.norm()).item() < 0.004
        if pp < 4:
            full = plan.out.clone()
            with guarded_prefix(bank.planes, pp) as base:
                plan._args.planes = base
                torch.testing.assert_close(gemm_into(plan), full, atol=0, rtol=0)
            plan._args.planes = bank.planes.data_ptr()

"""Centered MXFP8 operand and final FP16 correction on native Thor UMMA."""

import pytest
import torch
from guarded_planes import guarded_prefix
from test_slice_math import reference

from emboquant import ComputeConfig, gemm_into, pack_weight, prepare_gemm
from emboquant.producer import prepare_producer, produce_into


@pytest.mark.parametrize("m,n,k,fused_sums", [(40, 217, 515, False), (149, 385, 2048, True)])
def test_mxf8_group_correction(m, n, k, fused_sums):
    torch.manual_seed(715)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n, k, dtype=torch.bfloat16)
    bank = pack_weight(w)
    p = produce_into(prepare_producer(x, fp4=False, fp8_layout="row", fp8_sums=fused_sums))
    plan = prepare_gemm(p, bank, compute=ComputeConfig("mxf8"))
    gemm_into(plan)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gemm_into(plan)

    scale, offset, digits, _ = reference(w)
    scale = scale.half().float()
    offset = offset.half().float()
    xp = p.fp8.view(torch.float8_e4m3fn).float()[:, :k] * p.row_scale[:, None]
    prefix = 0
    for plane in range(4):
        prefix = 4 * prefix + digits[plane].float()
        step = scale * 4.0 ** (-plane)
        exp_scale = torch.exp2(torch.floor(torch.log2(step)))
        center = 2 * 4**plane
        slope = (step / exp_scale).half().float()
        centered = ((prefix - center) * slope).half().to(torch.float8_e4m3fn).float()
        beta = (step * (center + 0.5) + offset).half().float()
        weight = (centered * exp_scale + beta).flatten(1)[:n, :k].cuda()
        expected = xp @ weight.T
        p.route.fill_(2 * (plane + 1))
        graph.replay()
        rel_l2 = (plan.out.float() - expected).norm() / expected.norm()
        assert rel_l2.item() < 0.005
        if plane < 3:
            full = plan.out.clone()
            with guarded_prefix(bank.planes, plane + 1) as address:
                plan._args.planes = address
                gemm_into(plan)
                torch.testing.assert_close(plan.out, full, rtol=0, atol=0)
            plan._args.planes = bank.planes.data_ptr()

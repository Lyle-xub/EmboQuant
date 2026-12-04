"""Small-scale E0M3 weights, affine metadata, and the per-tile overflow guard."""

import pytest
import torch

from emboquant import ComputeConfig, ThorTuningConfig, gemm_into, pack_weight, prepare_gemm
from emboquant.producer import prepare_producer, produce_into
from emboquant.tuner import KernelChoice, ShapeKernelTuner, model_candidates
from guarded_planes import guarded_prefix
from test_centered import unpack_activation
from test_slice_math import unpack_plane


def test_lift_requires_explicit_promotion():
    shape = (149, 4096, 2048)
    lifted = KernelChoice("register_stream_e0m3_lifted", 2)
    assert lifted not in model_candidates(*shape)
    assert lifted in model_candidates(*shape, include_lifted=True)
    table = {"149x4096x2048": [vars(lifted), vars(KernelChoice("register_stream_e0m3"))]}
    assert ShapeKernelTuner(table, model_tuning=True).choose(shape).engine == "register_stream_e0m3"
    assert ShapeKernelTuner(table, model_tuning=True, prefer_lifted=True).choose(shape) == lifted


@pytest.mark.parametrize("cta_group,k", [(1, 1152), (2, 2048), (2, 4304)])
def test_lift_underflow_and_safe_output(cta_group, k):
    torch.manual_seed(8741)
    m, n = 149, 272
    weight = torch.randn(n, k).clamp_(-2.5, 2.5).mul_(.012).add_(.005).bfloat16()
    # The first N tile has s<0.02. The next tiles have scales that would
    # overflow UE4M3 if lifted by 16. Test them in the same launch.
    weight[128:].mul_(4000)
    bank = pack_weight(weight)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    producer = produce_into(prepare_producer(x, fp4=True, fp4_sums=True, fp8=False))
    bias = torch.randn(n, device="cuda", dtype=x.dtype) * .1
    residual = torch.randn(m, n, device="cuda", dtype=x.dtype) * .2
    options = dict(bias=bias, residual=residual, tuning=ThorTuningConfig(cta_group))
    ordinary = prepare_gemm(producer, bank, compute=ComputeConfig("register_stream_e0m3"), **options)
    lifted = prepare_gemm(producer, bank, compute=ComputeConfig("register_stream_e0m3_lifted"), **options)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gemm_into(lifted)

    activation = unpack_activation(producer)[:, :k].cpu()
    scales, offsets = bank.scales.cpu().float(), bank.neg_sz.cpu().float()
    prefix = 0
    for plane in range(4):
        prefix = prefix * 4 + unpack_plane(bank.planes[plane]).float()
        dequantized = ((prefix + .5) * (scales / 4**plane)[..., None] + offsets[..., None]).flatten(1)
        expected = (activation @ dequantized[:n, :k].T).cuda() + bias.float() + residual.float()
        producer.route.fill_(2 * (plane + 1))
        before = torch.cuda.memory_allocated()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == before
        actual = lifted.out.float()
        baseline = gemm_into(ordinary).float()
        for region in (slice(0, 128), slice(128, None)):
            relative_error = (actual[:, region] - expected[:, region]).norm() / expected[:, region].norm()
            assert relative_error < .035, (plane, region, relative_error)
        if k == 4304 and plane < 3:
            with guarded_prefix(bank.planes, plane + 1) as active:
                lifted._args.planes = active
                torch.testing.assert_close(gemm_into(lifted).float(), actual, atol=0, rtol=0)
            lifted._args.planes = bank.planes.data_ptr()
        if plane >= 2:
            lifted_error = (actual[:, :128] - expected[:, :128]).norm()
            baseline_error = (baseline[:, :128] - expected[:, :128]).norm()
            assert lifted_error < .75 * baseline_error

"""Numerical, memory protection and graph checks for progressive Tensor Core engines."""

import pytest
import torch
from guarded_planes import guarded_prefix
from test_fused_gemm import assert_flat_kernel_pair
from test_slice_math import reference

from emboquant import (
    ComputeConfig,
    ThorTuningConfig,
    gemm_into,
    pack_weight,
    prepare_gemm,
)
from emboquant.producer import prepare_producer, produce_into
from emboquant.tuner import KernelChoice


@pytest.mark.parametrize(
    "engine,group,m,n,k",
    [
        ("quad", 1, 10, 217, 515),
        ("quad", 1, 32, 2304, 768),
        ("quad_transposed", 1, 40, 144, 1431),
        ("quad_transposed", 1, 40, 1552, 1536),
        ("quad_transposed", 1, 10, 128, 1021),
        ("quad_transposed", 1, 10, 64, 2045),
        ("quad_transposed", 1, 10, 64, 4093),
        ("quad_transposed", 1, 41, 64, 6141),
        ("accurate", 1, 40, 217, 515),
        ("accurate", 1, 149, 512, 2048),
        ("accurate", 2, 287, 389, 1152),
        ("quad_transposed_wide", 1, 40, 128, 1431),
        ("quad_transposed_wide", 1, 40, 1568, 1431),
        ("accurate_tc", 1, 40, 217, 515),
        ("accurate_tc", 2, 287, 389, 1152),
        ("persistent_i8", 1, 40, 217, 515),
        ("persistent_i8", 2, 287, 389, 1152),
        ("persistent", 1, 40, 217, 515),
        ("persistent", 2, 149, 385, 1152),
        ("persistent", 2, 287, 512, 1536),
        ("persistent", 2, 512, 256, 1152),
    ],
)
def test_graph_precision_and_memory_guard(engine, group, m, n, k):
    torch.manual_seed(1973)
    w = torch.randn(n, k, dtype=torch.bfloat16)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    bank = pack_weight(w)
    p = prepare_producer(x, forced_bits=2, **KernelChoice(engine).producer_options())
    bias = torch.randn(n, device="cuda", dtype=torch.bfloat16)
    residual = torch.randn(m, n, device="cuda", dtype=torch.bfloat16)
    opts = dict(bias=bias, residual=residual, tuning=ThorTuningConfig(group))
    plan = prepare_gemm(p, bank, compute=ComputeConfig(engine), **opts)
    # Persistent NVFP4 uses the same operand codebook as the base slice kernel.
    if engine == "persistent":
        baseline = prepare_gemm(p, bank, compute=ComputeConfig("umma"), **opts)
    else:
        _, _, _, terms = reference(w)
    produce_into(p)
    gemm_into(plan)
    torch.cuda.synchronize()
    full = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(full):
        produce_into(p)
        gemm_into(plan)
    assert_flat_kernel_pair(full)
    full.instantiate()
    for count in (1, 2, 3, 4, 1):
        p.forced_bits.fill_(count * 2)
        current = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        full.replay()
        torch.cuda.synchronize()
        assert torch.cuda.max_memory_allocated() == current
        assert p.route.item() == 2 * count
        if engine == "persistent":
            target = gemm_into(baseline).float()
            tolerance = 0.013
        else:
            weights = sum(terms[:count]).flatten(1)[:n, :k]
            target = (x.float().cpu() @ weights.T).cuda() + bias.float() + residual.float()
            tolerance = 0.02
        assert ((plan.out.float() - target).norm() / target.norm()).item() < tolerance
        if count < 4:
            output = plan.out.clone()
            explicit_guard = engine == "quad_transposed" and m in (10, 41)
            with guarded_prefix(bank.planes, count, explicit_no_access=explicit_guard) as address:
                plan._args.planes = address
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    gemm_into(plan)
                graph.replay()
                torch.testing.assert_close(plan.out, output, rtol=0, atol=0)
                del graph
            plan._args.planes = bank.planes.data_ptr()


def test_tc_activation_order():
    torch.manual_seed(1245)
    x = torch.randn(7, 515, device="cuda", dtype=torch.bfloat16)
    row = produce_into(prepare_producer(x, fp4=False, fp8_layout="int8_row"))
    tc = produce_into(prepare_producer(x, fp4=False, fp8_layout="int8_tc"))
    expected = row.fp8.reshape(len(x), -1, 4, 4).transpose(-1, -2).reshape_as(tc.fp8)
    torch.testing.assert_close(tc.fp8, expected, rtol=0, atol=0)
    torch.testing.assert_close(tc.row_scale, row.row_scale, rtol=0, atol=0)


@pytest.mark.parametrize("engine", ["persistent", "persistent_i8"])
@pytest.mark.parametrize("group", [1, 2])
def test_persistent_large_projection_launch(engine, group):
    # This shape dispatches the high-register, paired-K cluster specialization.
    m, n, k = 512, 16384, 2048
    bank = pack_weight(torch.ones(n, k, dtype=torch.bfloat16))
    x = torch.zeros(m, k, device="cuda", dtype=torch.bfloat16)
    producer = produce_into(prepare_producer(x, forced_bits=4, **KernelChoice(engine).producer_options()))
    bias = (torch.arange(n, device="cuda") % 17).bfloat16()
    plan = prepare_gemm(producer, bank, bias=bias, compute=ComputeConfig(engine), tuning=ThorTuningConfig(group))
    plan.out.fill_(float("nan"))
    torch.testing.assert_close(gemm_into(plan), bias.expand(m, n), rtol=0, atol=0)

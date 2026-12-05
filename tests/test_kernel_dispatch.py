import gc
import importlib.util
import sysconfig
from pathlib import Path

import pytest
import torch
from guarded_planes import guarded_prefix
from test_fused_gemm import operand_reference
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
    "engine,group,m",
    [
        ("humming", 1, 10),
        ("humming", 1, 149),
        ("humming_umma", 1, 40),
        ("humming_umma", 1, 287),
        ("tma", 1, 149),
        ("tma", 2, 287),
    ],
)
def test_progressive_engines(engine, group, m):
    torch.manual_seed(1283)
    w = torch.randn(217, 515).bfloat16()
    x = torch.randn(m, 515, device="cuda", dtype=torch.bfloat16)
    bias = torch.randn(217, device="cuda", dtype=torch.bfloat16)
    res = torch.randn(m, 217, device="cuda", dtype=torch.bfloat16)
    bank = pack_weight(w)
    p = produce_into(prepare_producer(x, **KernelChoice(engine).producer_options()))
    plan = prepare_gemm(
        p,
        bank,
        bias=bias,
        residual=res,
        compute=ComputeConfig(engine),
        tuning=ThorTuningConfig(group),
    )
    _, _, digits, _ = reference(w)
    p.route.fill_(8)
    gemm_into(plan)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gemm_into(plan)
    # Earlier CUDA graph tests can leave unreachable pools pending Python GC.
    # Retire them before taking the exact no-allocation replay baseline.
    gc.collect()
    torch.cuda.synchronize()
    for count in (1, 2, 3, 4, 1):
        p.route.fill_(2 * count)
        torch.cuda.reset_peak_memory_stats()
        current = torch.cuda.memory_allocated()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.max_memory_allocated() == current
        if engine == "humming":
            q = sum(d.float() * 4 ** (count - 1 - i) for i, d in enumerate(digits[:count])).cuda()
            weights = (
                (q + 0.5) * bank.scales.float()[..., None] / 4 ** (count - 1)
                + bank.neg_sz.float()[..., None]
            ).flatten(1)[:217, :515]
            a = (x.float() * p.row_scale.reciprocal()[:, None]).round().clamp(
                -127, 127
            ) * p.row_scale[:, None]
            y = a @ weights.T
        else:
            y = operand_reference(bank, count, p, 2 * count, digits, False)
        expected = y + bias.float() + res.float()
        assert ((plan.out.float() - expected).norm() / expected.norm()).item() < (
            0.005 if engine == "humming" else 0.013
        )
        if count < 4:
            output = plan.out.clone()
            with guarded_prefix(bank.planes, count) as address:
                plan._args.planes = address
                gemm_into(plan)
                torch.testing.assert_close(plan.out, output, rtol=0, atol=0)
            plan._args.planes = bank.planes.data_ptr()


def test_pybind_shares_kernel_abi():
    suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    path = Path(__file__).resolve().parents[1] / "build" / f"_emboquant_thor{suffix}"
    if not path.is_file():
        pytest.skip(f"optional pybind extension not built for {suffix}; inference uses the C ABI")
    spec = importlib.util.spec_from_file_location("_emboquant_thor", path)
    ext = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ext)
    from emboquant._ops import ABI_VERSION

    assert ext.abi_version() == ABI_VERSION
    x = torch.randn(11, 128, device="cuda", dtype=torch.bfloat16)
    p = prepare_producer(x, forced_bits=4)
    plan = prepare_gemm(p, pack_weight(torch.randn(256, 128)), compute=ComputeConfig("skinny"))
    current = torch.cuda.current_stream().cuda_stream
    ext.produce(bytes(p._args), current)
    ext.gemm(bytes(plan._args), current)
    expected = plan.out.clone()
    plan.out.zero_()
    torch.testing.assert_close(gemm_into(plan), expected, rtol=0, atol=0)
    with pytest.raises(ValueError):
        ext.gemm(b"", current)


def test_ctypes_runtime_abi_is_independent_of_pybind_suffix():
    from emboquant._ops import ABI_VERSION, lib

    assert lib().ms_abi_version() == ABI_VERSION == 6


@pytest.mark.parametrize(
    "engine,group,m,n,k",
    [
        ("tma", 2, 287, 22016, 4096),
        ("humming_umma", 1, 149, 12288, 2048),
        ("humming_umma", 1, 256, 1152, 1152),
        ("humming_umma", 1, 512, 1152, 1152),
    ],
)
def test_guarded_tuned_graph(engine, group, m, n, k):
    """High-throughput geometries must work with a guarded pointer baked into the graph."""
    torch.manual_seed(1877)
    bank = pack_weight(torch.randn(n, k, dtype=torch.bfloat16))
    p = produce_into(
        prepare_producer(torch.randn(m, k, device="cuda", dtype=torch.bfloat16), fp8=False)
    )
    opts = dict(compute=ComputeConfig(engine), tuning=ThorTuningConfig(group))
    reference = prepare_gemm(p, bank, **opts)
    restricted = prepare_gemm(p, bank, **opts)
    for count in (1, 2, 3):
        with guarded_prefix(bank.planes, count) as address:
            restricted._args.planes = address
            p.route.fill_(2 * count)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                gemm_into(restricted)
            for precision in {2, count * 2}:
                p.route.fill_(precision)
                graph.replay()
                torch.testing.assert_close(restricted.out, gemm_into(reference), rtol=0, atol=0)
            del graph

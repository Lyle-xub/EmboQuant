"""Model-only launch geometries, device-route replay, and inactive-plane guards."""

import pytest
import torch

from emboquant import ComputeConfig, ThorTuningConfig, gemm_into, pack_weight, prepare_gemm
from emboquant.producer import prepare_producer, produce_into
from emboquant.tuner import KernelChoice, model_candidates
from guarded_planes import guarded_prefix


def compare_routes(shape, candidate, reference, *, guard=False):
    m, n, k = shape
    assert candidate in model_candidates(m, n, k)
    torch.manual_seed(8263)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    x[0].add_(.25)
    bank = pack_weight(torch.randn(n, k, dtype=torch.bfloat16))
    producer = produce_into(prepare_producer(x, **candidate.producer_options()))
    bias = torch.randn(n, device="cuda", dtype=torch.bfloat16)
    residual = torch.randn(m, n, device="cuda", dtype=torch.bfloat16)
    sentinel = torch.full((m * n + 2,), -11., device="cuda", dtype=torch.bfloat16)
    plan = prepare_gemm(producer, bank, bias=bias, residual=residual, out=sentinel[1:-1].view(m, n),
                        compute=ComputeConfig(candidate.engine), tuning=ThorTuningConfig(candidate.cta_group))
    ref = prepare_gemm(producer, bank, bias=bias, residual=residual, compute=ComputeConfig(reference.engine),
                       tuning=ThorTuningConfig(reference.cta_group))
    gemm_into(plan)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gemm_into(plan)
    for count in range(1, 5):
        producer.route.fill_(count * 2)
        expected = gemm_into(ref).float()
        before = torch.cuda.memory_allocated()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == before
        error = (plan.out.float() - expected).norm() / expected.norm()
        assert error < .005, (candidate, shape, count, error)
        if guard and count < 4:
            stable = plan.out.clone()
            with guarded_prefix(bank.planes, count) as address:
                plan._args.planes = address
                torch.testing.assert_close(gemm_into(plan), stable, rtol=0, atol=0)
            plan._args.planes = bank.planes.data_ptr()
    assert sentinel[0] == -11 and sentinel[-1] == -11


@pytest.mark.parametrize("engine", ["quad_transposed_prefetch", "quad_transposed_shared"])
@pytest.mark.parametrize("m,n,k", [(10, 2048, 1024), (10, 192, 1024), (10, 192, 2048), (10, 192, 4096),
                                    (34, 192, 768), (34, 2048, 768), (34, 192, 3072),
                                    (41, 192, 1536), (41, 192, 3072), (41, 192, 6144)])
def test_prefetched_quad(m, n, k, engine):
    compare_routes((m, n, k), KernelChoice(engine), KernelChoice("quad_transposed"), guard=k == 6144)


@pytest.mark.parametrize("engine", ["persistent_down_aligned", "persistent_down_stream_k"])
@pytest.mark.parametrize("shape", [(526, 2048, 16384), (287, 4096, 11008), (149, 2048, 6144),
                                   (149, 2048, 8192), (261, 1024, 4096), (256, 1152, 4304), (512, 1152, 4304)])
def test_single_pass_down_projection(shape, engine):
    compare_routes(shape, KernelChoice(engine, 2), KernelChoice("register_stream_e0m3", 2),
                   guard=shape[0] in (256, 526))


@pytest.mark.parametrize("m,k,candidate", [
    (m, k, candidate) for m, k in ((34, 768), (41, 6144)) for candidate in (
        KernelChoice("register_stream_e0m3", 1),
        KernelChoice("register_stream_e0m3", 2),
        KernelChoice("persistent_register_e0m3", 2),
        KernelChoice("persistent_register_e0m3_k256", 2),
    )
] + [(10, k, KernelChoice("register_stream_e0m3", 1)) for k in (1024, 2048, 4096)])
def test_small_m_nvfp4(m, k, candidate):
    # Compare against a separately padded, pre-existing M=64 kernel.
    n = 256
    assert candidate in model_candidates(m, n, k)
    torch.manual_seed(6052)
    x = torch.randn(64, k, device="cuda", dtype=torch.bfloat16)
    a = produce_into(prepare_producer(x[:m], **candidate.producer_options()))
    b = produce_into(prepare_producer(x, **candidate.producer_options()))
    bank = pack_weight(torch.randn(n, k, dtype=torch.bfloat16))
    plan = prepare_gemm(a, bank, compute=ComputeConfig(candidate.engine), tuning=ThorTuningConfig(candidate.cta_group))
    ref = prepare_gemm(b, bank, compute=ComputeConfig("register_stream_e0m3"))
    for bits in (2, 4, 6, 8):
        a.route.fill_(bits)
        b.route.fill_(bits)
        expected = gemm_into(ref)[:m].float()
        error = (gemm_into(plan).float() - expected).norm() / expected.norm()
        assert error < .005, (candidate, m, k, bits, error)

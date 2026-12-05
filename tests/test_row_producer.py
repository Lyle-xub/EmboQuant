"""Vectorized A4 producer uses the same FP4 block scales and fused route score."""

import pytest
import torch

from emboquant import prepare_producer, produce_into
from test_centered import unpack_activation


@pytest.mark.parametrize("mode,m,k,layout", [
    ("identity", 256, 1152, "siglip"), ("rmsnorm", 287, 4096, "row"),
    ("layernorm", 526, 2048, "row"), ("gelu", 261, 4304, "row"),
    ("gelu_tanh", 512, 4304, "row"), ("geglu_tanh", 526, 16384, "row"),
    ("swiglu", 287, 11008, "row"),
])
def test_vector_quantizer(mode, m, k, layout):
    torch.manual_seed(5047)
    opt = dict(fp8=False, fp4=True, fp4_sums=True, fp4_sums_layout=layout)
    x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
    if mode in ("geglu_tanh", "swiglu"):
        x, opt["aux"] = torch.cat((x, torch.randn_like(x)), dim=-1).chunk(2, 1)
    if mode in ("rmsnorm", "layernorm"):
        opt["weight"] = torch.randn(k, dtype=x.dtype, device=x.device)
    ref = produce_into(prepare_producer(x, mode, **opt))
    fast = prepare_producer(x, mode, model_fp4=True, **opt)
    assert fast.model_fp4
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        produce_into(fast)
    for _ in range(2):
        x.normal_()
        produce_into(ref)
        graph.replay()
        ref_x, new_x = unpack_activation(ref), unpack_activation(fast)
        assert (new_x - ref_x).norm() / ref_x.norm() < .001
        if k % 128:
            assert torch.count_nonzero(new_x[:, k:]) == 0
        summaries = fast.workspace[:8*m*fast.summary_tiles].view(torch.float32).view(-1, m, 2)
        reference = ref.workspace[:8*m].view(torch.float32).view(m, 2)
        torch.testing.assert_close(summaries[:, :, 0].sum(0), reference[:, 0], rtol=2e-6, atol=1e-4)
        torch.testing.assert_close(summaries[:, :, 1].amax(0), reference[:, 1], rtol=2e-6, atol=1e-6)
        torch.testing.assert_close(fast.route, ref.route)
        sums = new_x.reshape(m, -1, 128).sum(-1)
        if layout == "siglip":
            group = torch.arange(sums.shape[1], device=x.device)[None, :]
            row = torch.arange(m, device=x.device)[:, None]
            actual = fast.fp4_group_sums[row, group ^ ((row & 4) * 2)]
            torch.testing.assert_close(actual, sums.bfloat16(), atol=0, rtol=0)
        else:
            torch.testing.assert_close(fast.fp4_group_sums, sums, atol=1e-4, rtol=2e-6)


@pytest.mark.parametrize("mode,m,k", [("swiglu", 287, 11008), ("geglu_tanh", 526, 16384)])
def test_gated_projection_matches_strided_fallback_on_graph_replay(mode, m, k):
    from emboquant import ComputeConfig, ThorTuningConfig, gemm_into, pack_weight, prepare_gemm

    torch.manual_seed(907)
    device = torch.device("cuda")
    joined = torch.randn(m, 2 * k, dtype=torch.bfloat16, device=device)
    gate, up = joined.split(k, dim=1)
    # A row pitch of 4 mod 8 supports the fused A4 producer's 8-byte load.
    # This exercises the original vector path alongside the 16-byte specialization.
    padded = torch.empty(m, 2 * k + 4, dtype=joined.dtype, device=device)
    fallback_gate, fallback_up = padded[:, :k], padded[:, k:2 * k]
    thresholds = torch.empty(3, device=device)
    forced = torch.zeros(1, device=device, dtype=torch.int32)
    options = dict(fp8=False, fp4=True, fp4_sums=True, model_fp4=True,
                   thresholds=thresholds, forced_bits=forced)
    fast = prepare_producer(gate, mode, aux=up, **options)
    fallback = prepare_producer(fallback_gate, mode, aux=fallback_up, **options)
    assert fast.model_fp4 and fallback.model_fp4
    bank = pack_weight(torch.randn(128, k, dtype=torch.bfloat16))
    gemm = dict(compute=ComputeConfig("persistent_register_e0m3_k256"), tuning=ThorTuningConfig(2))
    fast_plan = prepare_gemm(fast, bank, **gemm)
    fallback_plan = prepare_gemm(fallback, bank, **gemm)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        produce_into(fast)
        gemm_into(fast_plan)
        produce_into(fallback)
        gemm_into(fallback_plan)
    for count in range(4):
        joined.normal_()
        padded[:, :2 * k].copy_(joined)
        thresholds.fill_(1e8)
        thresholds[:count].fill_(-1.)
        before = torch.cuda.memory_allocated()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == before
        assert fast.route.item() == fallback.route.item() == 2 + 2 * count
        for lhs, rhs in ((fast.fp4, fallback.fp4), (fast.sfa, fallback.sfa),
                         (fast.fp4_group_sums, fallback.fp4_group_sums), (fast_plan.out, fallback_plan.out)):
            torch.testing.assert_close(lhs, rhs, atol=0, rtol=0)


@pytest.mark.parametrize("m,k,mode,layout,hb", [
    (41, 6144, "identity", "row", 0),
    (149, 2048, "rmsnorm", "row", 16),
    (512, 1152, "layernorm", "siglip", 0),
    (512, 4304, "gelu_tanh", "row", 16),
])
def test_aligned_octet_producer_matches_quad_fallback(m, k, mode, layout, hb, record_property):
    torch.manual_seed(1387)
    device = "cuda"
    x = torch.randn(m, k, device=device, dtype=torch.bfloat16)
    padded = torch.empty((m, k + 4), dtype=x.dtype, device=device)[:, :k]
    forced = torch.zeros((), dtype=torch.int32, device=device)
    options = dict(mode=mode, fp8=False, fp4_sums=True, fp4_sums_layout=layout,
                   persistent_rows=True, value_out=True, forced_bits=forced, hadamard_block=hb)
    if mode in ("rmsnorm", "layernorm"):
        options["weight"] = torch.randn(k, dtype=x.dtype, device=device)

    fast = prepare_producer(x, **options)
    fallback = prepare_producer(padded, **options)
    assert fast.persistent_rows and fallback.persistent_rows
    padded.copy_(x)
    produce_into(fast)
    produce_into(fallback)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        produce_into(fast)
        produce_into(fallback)
    for bits in (2, 4, 6, 8, 0):
        x.normal_()
        padded.copy_(x)
        forced.fill_(bits)
        graph.replay()
        ref = unpack_activation(fallback)
        result = unpack_activation(fast)
        delta = result - ref
        relative = (delta.norm() / ref.norm()).item()
        assert relative < .003
        assert torch.count_nonzero(result[:, k:]) == 0
        record_property(f"W{bits}_rel_L2", relative)
        record_property(f"W{bits}_max_abs", delta.abs().max().item())
        torch.testing.assert_close(fast.route, fallback.route, rtol=0, atol=0)

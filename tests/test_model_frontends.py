from types import SimpleNamespace

import pytest
import torch

from emboquant.attention import rope_kv_into
from emboquant.models.cogact_adapter import _ddim_coefficients
from emboquant.models.fused_ops import cogact_ddim_step, qwen_qk_rope_into, scaled_residual

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Thor CUDA required")


def test_qwen_norm_rope_fused_qkv_views():
    torch.manual_seed(174)
    rows = 149
    packed = torch.randn(rows, 32, 128, dtype=torch.bfloat16, device="cuda")
    q, k, v = packed.split((16, 8, 8), 1)
    qw, kw = torch.randn(2, 128, dtype=q.dtype, device=q.device).unbind()
    angle = torch.randn(rows, 64, device=q.device)
    cos, sin = angle.cos().bfloat16(), angle.sin().bfloat16()

    def dest():
        return SimpleNamespace(**{key: torch.empty((1, *src.shape), device=q.device, dtype=q.dtype)
                                  for key, src in zip("qkv", (q, k, v))})

    def norm(src, weight):
        x = src.float()
        return (x * (x.square().mean(-1, keepdim=True) + 1e-6).rsqrt()).bfloat16() * weight

    ref, actual = dest(), dest()
    rope_kv_into(norm(q, qw), norm(k, kw), v, cos, sin, ref.q[0], ref.k[0], ref.v[0])
    qwen_qk_rope_into(q, k, v, qw, kw, cos, sin, actual)
    for field in ("q", "k"):
        expected = getattr(ref, field)
        got = getattr(actual, field)
        assert (got != expected).sum().item() <= expected.numel() // 10000
        torch.testing.assert_close(got, expected, atol=.015625, rtol=.016)
    torch.testing.assert_close(actual.v, ref.v, atol=0, rtol=0)


def test_cfg_ddim_keeps_fp32_rounding_over_ten_steps():
    torch.manual_seed(311)
    ref = actual = torch.randn((16, 7), device="cuda") * 3
    for coeffs in _ddim_coefficients():
        inv, offset, prev, sigma = coeffs
        eps = torch.randn(2, 17, 7, device="cuda", dtype=torch.bfloat16)
        cond, uncond = eps[:, 1:].float()
        guided = uncond + 1.5 * (cond - uncond)
        pred = inv * ref - offset * guided
        ref = prev * pred + sigma * ((inv * ref - pred) / offset)
        actual = cogact_ddim_step(eps, actual, coeffs)
        assert (actual - ref).abs().max().item() < 1e-6


@pytest.mark.parametrize("shape", [(261, 1024), (10, 1024)])
def test_scaled_residual_keeps_bf16_product_rounding(shape):
    x, branch = torch.randn(2, *shape, device="cuda", dtype=torch.bfloat16).unbind()
    gamma = torch.randn(shape[1], dtype=x.dtype, device=x.device)
    torch.testing.assert_close(scaled_residual(x, branch, gamma), x + branch * gamma, atol=0, rtol=0)


@pytest.mark.parametrize("batch,rows,heads,dim,causal", [
    (1, 261, 16, 64, False), (1, 256, 16, 72, False), (2, 17, 12, 64, False),
    (1, 32, 32, 48, False), (1, 41, 32, 48, False), (1, 149, 32, 64, False),
    (1, 287, 32, 128, True),
])
def test_fmha_consumes_fused_projection_row_stride(batch, rows, heads, dim, causal):
    from emboquant.attention import packed_qkv_buffer, prepare_attention
    torch.manual_seed(704)
    device = torch.device("cuda", torch.cuda.current_device())
    packed, views = packed_qkv_buffer(batch, rows, heads, dim, device)
    packed.normal_()
    direct = prepare_attention(*views, backend="fmha_thor", causal=causal)
    output_only = prepare_attention(*views, backend="fmha_thor_out", causal=causal)
    copied = prepare_attention(*(t.contiguous() for t in views), backend="fmha", causal=causal)
    actual, expected = direct.run(), copied.run()
    assert direct.lse is not None and copied.lse is not None and output_only.lse is None
    torch.testing.assert_close(output_only.run(), actual, atol=0, rtol=0)
    if rows <= 32:
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    else:
        # A smaller KV tile rounds probabilities at different online-softmax
        # maxima before the reference and Thor kernels rescale the partials.
        torch.testing.assert_close(actual, expected, atol=.002, rtol=.008)
        difference = actual.float() - expected.float()
        assert difference.norm() / expected.float().norm() < .004


def test_release_resource_inventory_reads_captured_kernel_names():
    from kernel_oracles import graph_kernels
    x = torch.zeros(16, 128, device="cuda", dtype=torch.bfloat16)
    gamma = torch.ones(128, device=x.device, dtype=x.dtype)
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph):
        out = scaled_residual(x, x, gamma)
    symbols = graph_kernels(graph)
    assert sum(count for name, count in symbols.items() if "bf16_scaled_residual" in name) == 1
    graph.replay()
    assert out.count_nonzero().item() == 0


def test_pi05_expert_sdpa_flash_replay_matches_fp32_attention():
    from emboquant.attention import prepare_attention
    from emboquant.graph_runtime import FlatGraphRunner, graph_l2_window

    torch.manual_seed(179)
    options = dict(device="cuda", dtype=torch.bfloat16)
    q = torch.randn((1, 10, 8, 256), **options)
    cache = torch.randn((2, 1, 536, 1, 256), **options)
    k, v = cache.unbind()
    out = torch.empty_like(q)
    plan = prepare_attention(q, k, v, backend="sdpa_flash", out=out)
    assert plan.run() is out

    def run():
        with graph_l2_window(cache, cache.nbytes):
            plan.run()

    graph = FlatGraphRunner(persistent_l2_bytes=1 << 20, per_node_l2=True).capture(run)

    for _ in range(2):
        q.normal_()
        k.normal_()
        v.normal_()
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.max_memory_allocated() == before
        q32, k32, v32 = (t.transpose(1, 2).float() for t in (q, k, v))
        expected = (((q32 @ k32.transpose(-2, -1)) / 16).softmax(-1) @ v32).transpose(1, 2)
        assert (out.float() - expected).norm() / expected.norm() < .005

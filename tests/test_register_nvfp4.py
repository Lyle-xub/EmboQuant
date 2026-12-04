import pytest
import torch

from guarded_planes import guarded_prefix
from test_centered import unpack_activation
from test_fused_gemm import assert_flat_kernel_pair
from test_slice_math import reference
from emboquant import ComputeConfig, ResidualSliceLinear, ThorTuningConfig, audit_slice_banks, gemm_into, pack_weight
from emboquant.producer import prepare_producer, produce_into
from emboquant.config import SIGLIP_STREAM_ENGINES


@pytest.mark.parametrize(
    "engine,group,m,n,k",
    [
        *((engine, 1, m, 1152, 1152) for engine in SIGLIP_STREAM_ENGINES
          for m in (256, 512)),
        *((engine, 2, m, 1152, 1152)
          for engine in ("register_stream_e0m3_early", "register_stream_e0m3_early_deep",
                         "register_stream_e0m3_prime_direct")
          for m in (256, 512)),
        *((engine, g, m, 2696, k) for engine in ("persistent_register_async", "persistent_register_prefetch", "persistent_register_rotated") for g in (1, 2)
          for m, k in ((149, 2048), (287, 4096))),
        *((engine, 2, m, 2696, k) for engine in ("persistent_flip_panel", "persistent_flip_split_decode", "persistent_flip_lookahead")
          for m, k in ((149, 2048), (287, 4096), (512, 2048))),
        ("persistent_flip_panel", 1, 287, 2696, 4096),
        ("persistent_flip_paired208", 2, 512, 6144, 2048),
        ("persistent_flip_wide", 2, 512, 2696, 2048),
        ("persistent_flip_wide", 2, 149, 2696, 2048),
        ("persistent_register_cached_x", 2, 149, 2696, 2048),
        *(("persistent_register_wide", g, 287, 2696, 4096) for g in (1, 2)),
        ("persistent_register_wide", 2, 287, 16392, 4096),
        *(("persistent_flip_tail32", g, 287, 2696, 4096) for g in (1, 2)),
        ("persistent_flip_tail32", 1, 149, 2696, 2048),
        ("persistent_flip_streaming", 2, 512, 2696, 2048),
        ("persistent_flip_streaming", 2, 512, 16392, 2048),
        ("persistent_flip_streaming", 2, 149, 2696, 2048),
        ("persistent_flip_streaming", 2, 287, 2696, 4096),
        *(("persistent_flip_rotated", 2, m, n, k) for m, n, k in (
            (512, 2696, 2048), (512, 16392, 2048), (149, 2696, 2048), (287, 2696, 4096),
        )),
        ("register_stream_e0m3_panel", 1, 256, 1152, 1152),
        ("register_stream_e0m3_panel", 2, 512, 1152, 1152),
        ("persistent_register_tma_epilogue", 2, 287, 2696, 4096),
        ("persistent_register_tma_epilogue", 2, 149, 2696, 2048),
        ("register_stream_e0m3_panel_lookahead", 1, 256, 1152, 1152),
        ("register_stream_e0m3_panel_lookahead", 2, 512, 1152, 1152),
        ("persistent_flip_lookahead", 1, 287, 2696, 4096),
        ("persistent_flip_panel_k128", 2, 512, 2696, 2048),
        # Exercise multiple accumulator generations, including partial N tiles
        # and empty token panels in the second CTA of a two-SM cluster.
        *((engine, group, m, 2696, k)
          for engine in ("persistent_flip_nvfp4", "persistent_flip_e0m3")
          for group, m, k in ((1, 287, 4096), (2, 149, 2048), (2, 512, 2048))),
        ("register_stream_e0m3", 1, 287, 4104, 4096),
        ("register_stream_e0m3", 1, 287, 264, 4096),
        ("register_stream_e0m3", 2, 512, 520, 2048),
        ("register_stream_e0m3", 2, 512, 16392, 2048),
        ("persistent_flip_e0m3", 2, 512, 16392, 2048),
        ("persistent_flip_e0m3_single", 2, 287, 2696, 4096),
        ("persistent_flip_multicast", 2, 512, 2696, 2048),
        ("register_nvfp4", 1, 41, 143, 515),
        ("register_nvfp4", 2, 55, 201, 768),
        ("register_nvfp4", 1, 149, 513, 1152),
        ("register_nvfp4", 2, 149, 513, 1152),
        ("register_nvfp4", 1, 287, 137, 4225),
        ("register_nvfp4", 2, 287, 269, 4096),
        ("register_nvfp4", 2, 512, 217, 1536),
        ("register_nvfp4_wide", 1, 256, 143, 1152),
        ("register_nvfp4_wide", 2, 287, 269, 4096),
        ("register_nvfp4_wide", 2, 512, 400, 2048),
        ("register_nvfp4_wide", 1, 287, 264, 1152),
        ("register_nvfp4_tma", 1, 149, 259, 1127),
        ("register_nvfp4_tma", 1, 287, 256, 2048),
        ("register_nvfp4_tma", 2, 512, 217, 1152),
        ("register_nvfp4_stream", 2, 287, 269, 4225),
        ("persistent_register_e0m3", 1, 149, 265, 768),
        ("persistent_register_pair", 2, 287, 265, 768),
        ("register_nvfp4_stream", 1, 40, 264, 1536),
        ("register_nvfp4_stream", 2, 40, 264, 1536),
        ("register_nvfp4_stream", 1, 149, 264, 2048),
        ("register_nvfp4_stream", 2, 149, 272, 2048),
        ("register_nvfp4_stream", 1, 287, 264, 4096),
        ("register_nvfp4_stream", 2, 287, 264, 4096),
        ("register_nvfp4_stream", 1, 512, 520, 2048),
        ("register_nvfp4_stream", 2, 512, 520, 2048),
        *((engine, group, m, 1152, 1152)
          for engine in ("register_nvfp4_stream", "register_nvfp4_stream_direct", "register_nvfp4_full_k")
          for m in (256, 512) for group in (1, 2)),
        ("register_nvfp4_full_k", 1, 256, 259, 1127),
        ("register_nvfp4_full_k", 2, 256, 259, 1127),
        *(("persistent_register_e0m3", g, m, 2696, k) for g in (1, 2)
          for m, k in ((149, 2048), (287, 4096), (512, 2048))),
        ("persistent_register_nvfp4", 1, 149, 2728, 2048),
        ("persistent_register_nvfp4", 2, 149, 2728, 2048),
        ("persistent_register_nvfp4", 1, 287, 2696, 4096),
        ("persistent_register_nvfp4", 2, 287, 2696, 4096),
        ("persistent_register_pair", 2, 287, 2696, 4096),
        ("persistent_register_nvfp4", 1, 512, 264, 2048),
        ("persistent_register_nvfp4", 2, 512, 264, 2048),
        ("persistent_register_pair", 2, 512, 264, 2048),
        ("register_nvfp4_single", 1, 512, 137, 1536),
        ("register_nvfp4_single", 2, 512, 217, 1536),
    ],
)
def test_register_nvfp4(engine, group, m, n, k):
    torch.manual_seed(427)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n, k, dtype=torch.bfloat16)
    bank = pack_weight(w)
    p = prepare_producer(x, fp8=False, fp4=True, fp4_sums=True, forced_bits=2)
    bias = torch.randn(n, device="cuda", dtype=torch.bfloat16)
    residual = torch.randn(m, n, device="cuda", dtype=torch.bfloat16)
    layer = ResidualSliceLinear(bank, bias)
    plan = layer.prepare(
        p, residual=residual, compute=ComputeConfig(engine),
        tuning=ThorTuningConfig(group),
    ).gemm
    owners = []
    produce_into(p)
    unaligned = ()
    if n in (259, 265, 269) and engine in (
        "register_nvfp4_full_k", "register_nvfp4_stream", "persistent_register_pair",
        "persistent_register_e0m3",
    ):
        unaligned = (("scales", bank.scales), ("neg_sz", bank.neg_sz), ("fp4_group_sums", p.fp4_group_sums))
    if engine == "register_stream_e0m3_early" and m == 256:
        unaligned = (("fp4_group_sums", p.fp4_group_sums),)
    for field, t in unaligned:
        storage = torch.empty(t.numel() + 1, device=t.device, dtype=t.dtype)
        view = storage[1:].view_as(t).copy_(t)
        setattr(plan._args, field, view.data_ptr())
        # The input is constant across forced widths. Keep these views alive
        # through all replays and protected-plane launches.
        owners.append(view)
    gemm_into(plan)
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph):
        produce_into(p)
        gemm_into(plan)
    assert_flat_kernel_pair(graph)
    graph.instantiate()
    a = unpack_activation(p)[:, :k]
    _, _, _, terms = reference(w)
    for count in range(1, 5):
        p.forced_bits.fill_(2 * count)
        graph.replay()
        expected = a @ sum(terms[:count]).flatten(1)[:n, :k].cuda().T + bias.float() + residual.float()
        assert ((plan.out.float() - expected).norm() / expected.norm()).item() < .035
        if count < 4:
            before = plan.out.clone()
            with guarded_prefix(bank.planes, count) as addr:
                plan._args.planes = addr
                torch.testing.assert_close(gemm_into(plan), before, rtol=0, atol=0,
                                           msg=lambda message: f"W{count * 2} guarded replay: {message}")
            plan._args.planes = bank.planes.data_ptr()
    assert plan.workspace.nbytes == 0
    assert audit_slice_banks(layer)["derived_banks"] == 0

"""Exercise stream-K and packed-sum schedules through graph replay and the public GEMM API."""

import pytest
import torch

from guarded_planes import guarded_prefix
from emboquant import ComputeConfig, ThorTuningConfig, gemm_into, pack_weight, prepare_gemm
from emboquant.producer import prepare_producer, produce_into
from emboquant.tuner import KernelChoice, candidates
from kernel_comparisons import tuning_key
from test_centered import unpack_activation
from test_progressive_kernels import test_graph_precision_and_memory_guard as check_int8_schedule
from test_slice_math import reference
from test_stream_replay import test_two_streams_share_only_weight_bank as check_concurrent_replay


SHAPES = [
    *((engine, group, m, 1152, 1152)
      for engine, group in (("register_stream_e0m3_early", 1), ("register_stream_e0m3_early", 2),
                            ("register_stream_e0m3_kstream", 1), ("register_stream_e0m3_early_deep", 2),
                            ("register_stream_e0m3_prime_direct", 2))
      for m in (256, 512)),
    *((engine, 2, 149, 12288, 2048) for engine in ("persistent_register_tma_epilogue",
        "persistent_register_depth", "persistent_register_prefetch", "persistent_register_rotated",
        "persistent_register_stream_k_149")),
    ("register_stream_e0m3_startup", 1, 256, 1152, 1152),
    ("register_stream_e0m3_packed_sums", 1, 256, 1152, 1152),
    ("register_stream_e0m3_packed_sums", 1, 512, 1152, 1152),
    ("persistent_flip_streaming", 2, 512, 6144, 2048),
    ("persistent_flip_cached_sfa", 2, 512, 6144, 2048),
    ("persistent_flip_streaming", 2, 287, 4096, 4096),
    ("persistent_flip_rotated", 2, 287, 4096, 4096),
    ("persistent_flip_stream_k", 2, 287, 4096, 4096),
]


@pytest.mark.parametrize("engine,group,m,n,k", SHAPES)
@pytest.mark.parametrize("fused", [False, True], ids=["plain", "misaligned_fused"])
def test_dynamic_guarded_schedule(engine, group, m, n, k, fused):
    torch.manual_seed(211)
    assert KernelChoice(engine, group) in candidates(m, n, k)
    w = torch.randn(n, k, dtype=torch.bfloat16)
    bank = pack_weight(w)
    x = torch.randn(m, k, dtype=w.dtype, device="cuda")
    p = produce_into(prepare_producer(x, **KernelChoice(engine, group).producer_options()))
    storage = torch.full((m * n + 2,), -42., dtype=x.dtype, device=x.device)
    out = storage[1:-1].view(m, n) if fused else torch.empty_like(storage[:m * n]).view(m, n)
    bias = torch.randn(n, dtype=x.dtype, device=x.device) if fused else None
    residual = torch.randn_like(out) if fused else None
    plan = prepare_gemm(p, bank, out=out, bias=bias, residual=residual,
                        compute=ComputeConfig(engine), tuning=ThorTuningConfig(group))
    second = None
    if engine in ("persistent_flip_stream_k", "persistent_register_stream_k_149"):
        partial_rows = 14 * 288 if m == 287 else 16 * 160
        assert plan.workspace.nbytes == partial_rows * 256 * 2
        second = prepare_gemm(p, bank, workspace=plan.workspace, bias=bias, residual=residual,
                              compute=ComputeConfig(engine), tuning=ThorTuningConfig(group))
        assert second.workspace.data_ptr() == plan.workspace.data_ptr()
    else:
        assert plan.workspace.numel() == 0
    a = unpack_activation(p)[:, :k]
    _, _, _, terms = reference(w)
    expected = []
    for count in range(1, 5):
        y = a @ sum(terms[:count]).flatten(1)[:n, :k].to(x.device).T
        if fused:
            y += bias.float() + residual.float()
        expected.append(y)

    for count in range(1, 5):
        with guarded_prefix(bank.planes, count) as plane_ptr:
            plan._args.planes = plane_ptr
            if second is not None:
                second._args.planes = plane_ptr
            plan.route.fill_(2)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                gemm_into(plan)
                if second is not None:
                    gemm_into(second)
            # Every captured graph sees a changing device route. All planes
            # above its widest legal route remain inaccessible on every replay.
            for bits in (2 * count, 2, 2 * count):
                out.fill_(float("nan"))
                plan.route.fill_(bits)
                graph.replay()
                gold = expected[bits // 2 - 1]
                assert ((out.float() - gold).norm() / gold.norm()).item() < .035
                if second is not None:
                    torch.testing.assert_close(second.out, out, rtol=0, atol=0)
            del graph
    if fused:
        assert storage[0].item() == storage[-1].item() == -42.


def test_quad_paired_output_swizzle():
    check_int8_schedule("quad_transposed", 1, 32, 2304, 768)


@pytest.mark.parametrize("engine,shape", [
    ("persistent_flip_stream_k", (287, 4096, 4096)),
    ("persistent_register_stream_k_149", (149, 12288, 2048)),
])
def test_stream_k_concurrent_workspaces(engine, shape):
    check_concurrent_replay(engine, 2, *shape)


@pytest.mark.parametrize("engine,shape", [
    ("persistent_flip_stream_k", (287, 4096, 4096)),
    ("persistent_register_stream_k_149", (149, 12288, 2048)),
])
def test_stream_k_geometry(engine, shape):
    m, n, k = shape
    with pytest.raises(ValueError, match="requires CTA group 2"):
        KernelChoice(engine, 1)
    choice = KernelChoice(engine, 2)
    assert choice in candidates(m, n, k)
    assert choice not in candidates(m, n + 256, k)


def test_cached_activation_scale_geometry():
    choice = KernelChoice("persistent_flip_cached_sfa", 2)
    assert choice in candidates(512, 6144, 2048)
    assert choice not in candidates(512, 16384, 2048)
    with pytest.raises(ValueError, match="requires CTA group 2"):
        KernelChoice(choice.engine)


@pytest.mark.parametrize("engine", ["register_stream_e0m3_startup", "register_stream_e0m3_packed_sums"])
def test_siglip_startup_geometry(engine):
    choice = KernelChoice(engine, 1)
    assert choice in candidates(256, 1152, 1152)
    assert (choice in candidates(512, 1152, 1152)) == (engine == "register_stream_e0m3_packed_sums")
    assert choice not in candidates(256, 1160, 1152)
    with pytest.raises(ValueError, match="requires CTA group 1"):
        KernelChoice(choice.engine, 2)


def test_tuning_key_strict_fp8_cutoff():
    shape = (512, 6144, 2048)
    fixed = {"cold": {"FlashRT_W8A8": {"p50_us": 52.85, "samples_us": [52.85] * 3},
                      "FlashRT_W4A4": {"p50_us": 44.22 / 1.25}}}

    def key(mix):
        rows = {route: {"p50_us": value, "p90_us": value}
                for route, value in zip(("W2", "W4", "W6", "W8", "mix"), (40, 48, 62, 70, mix))}
        return tuning_key(shape, "cold", rows, rows, fixed)

    assert key(51.84)[:4] == (True, False, True, False)
    assert key(52.85)[:4] == (True, False, True, True)
    assert key(51.84) < key(52.85)


@pytest.mark.parametrize("mode,dual", [("identity", False), ("layernorm", True)])
@pytest.mark.parametrize("m", [256, 512])
def test_siglip_producer_padded_group_sums(mode, dual, m):
    from emboquant.graph_runtime import StaticWorkspaceArena

    x = torch.randn(m, 1168, dtype=torch.bfloat16, device="cuda")[:, :1152]
    arena = StaticWorkspaceArena(2 << 20, device=x.device)
    mark = arena.mark()
    arena.empty((arena.storage.numel(),), dtype=torch.uint8).fill_(255)
    arena.rewind(mark)
    packed = prepare_producer(x, mode, fp8=dual, fp4_sums_layout="siglip", arena=arena)
    row = prepare_producer(x, mode, fp8=dual, fp4_sums=True)
    assert packed.fp4_group_sums.shape == (m, 16)
    assert packed.fp4_group_sums.dtype == torch.bfloat16
    assert packed.fp4_group_sums.data_ptr() % 16 == 0
    assert row.fp4_group_sums.shape == (m, 9)
    assert row.fp4_group_sums.dtype == torch.float32
    produce_into(packed)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        produce_into(packed)
    rows = torch.arange(m, device=x.device)[:, None]
    physical = torch.arange(16, device=x.device)[None, :] ^ ((rows & 4) * 2)
    for _ in range(3):
        x.normal_()
        packed.fp4_group_sums.fill_(float("nan"))
        graph.replay()
        produce_into(row)
        logical = packed.fp4_group_sums[rows, physical]
        assert torch.equal(logical[:, :9], row.fp4_group_sums.bfloat16())
        assert torch.count_nonzero(logical[:, 9:]).item() == 0
        assert torch.equal(packed.fp4, row.fp4)
        assert torch.equal(packed.sfa, row.sfa)
        assert torch.equal(packed.route, row.route)


def test_siglip_sum_layout_pairing_and_alignment():
    x = torch.empty(256, 1152, dtype=torch.bfloat16, device="cuda")
    packed = KernelChoice("register_stream_e0m3_packed_sums")
    row = KernelChoice("register_stream_e0m3_startup")
    producers = [prepare_producer(x, **choice.producer_options()) for choice in (packed, row)]
    assert packed.accepts(producers[0]) and row.accepts(producers[1])
    assert not packed.accepts(producers[1]) and not row.accepts(producers[0])
    bank = pack_weight(torch.zeros(128, 1152, dtype=x.dtype))
    plan = prepare_gemm(producers[0], bank, compute=ComputeConfig(packed.engine))
    # A C ABI caller must satisfy the bulk copy's 16-byte source alignment.
    plan._args.fp4_group_sums += 4
    with pytest.raises(RuntimeError, match="invalid argument"):
        gemm_into(plan)


@pytest.mark.parametrize("shape", [(128, 1152), (256, 1024)])
def test_siglip_producer_rejects_other_shapes(shape):
    x = torch.empty(shape, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(ValueError, match="K=1152"):
        prepare_producer(x, fp4_sums_layout="siglip")

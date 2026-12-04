import numpy as np
import pytest
import torch

from emboquant.reuse import (
    ActionBoundaryReuse,
    AlternatingDenoisingReuse,
    MultimodalPrefixReuse,
)
from emboquant.graph_runtime import FlatGraphRunner, GraphStage, StaticWorkspaceArena


def test_prefix_query_sequence_and_drift():
    calls = []

    def compute():
        value = {"kv": object(), "cross_kv": object()}
        calls.append(value)
        return value

    p = MultimodalPrefixReuse(max_observation_delta=2)
    image = np.zeros((4, 4), dtype=np.uint8)
    a = p.get_or_compute(1, 0, "pick", compute, observation=image)
    image.fill(1)
    assert p.get_or_compute(1, 0, "pick", compute) is a
    assert p.get_or_compute(1, 1, "pick", compute, observation=image) is a
    assert p.get_or_compute(1, 2, "pick", compute, observation=image + 2) is not a
    assert p.get_or_compute(1, 2, "place", compute, observation=image) is not a
    assert p.get_or_compute(2, 2, "place", compute, observation=image) is not a
    assert len(calls) == 4
    p = MultimodalPrefixReuse()
    assert p.get_or_compute(1, 0, "pick", compute) is not p.get_or_compute(1, 1, "pick", compute)


def test_orientation_boundary_and_reset():
    p = ActionBoundaryReuse()
    a = np.array([0, 0, 0, 0.2, 0, 0, 1.0], dtype=float)
    p.record(a)
    assert p.boundary() == (False, False)
    p.record(a)
    assert p.boundary() == (True, True)
    repeated = p.reused_action()
    repeated[0] = 42
    assert p.reused_action()[0] == 0
    p.record(repeated, repeated=True)
    assert p.boundary() == (False, False)
    p.record(np.array([0, 0, 0, 0, 1.2, 0, 1.0]))
    assert p.boundary() == (True, False)
    p.reset()
    assert p.reused_action() is None
    with pytest.raises(ValueError):
        p.record([np.nan] * 7)


def _gated_ref(x, gate, feature):
    # The CUDA fusion rounds the fused multiply-add once to FP32 before the
    # BF16 residual write. Unfused FP32 multiplication differs at exact BF16
    # midpoints for the scaled FP8 cache. FP64 gives an independent FMA oracle.
    return (x.double() + gate.double() * feature.double()).float().bfloat16()


@pytest.mark.parametrize("cache_dtype", ["bf16", "fp8"])
def test_branch_bypass_live_gates_and_anchor_refresh(cache_dtype):
    d, m = 33, 5
    cache = AlternatingDenoisingReuse(2, m, d, steps=4, anchors=(0, 2), cache_dtype=cache_dtype)
    x = torch.randn(m, d, device="cuda", dtype=torch.bfloat16)
    ag = torch.randn(d, device="cuda", dtype=torch.bfloat16)
    bg = torch.randn(m, d, device="cuda", dtype=torch.bfloat16)
    out = torch.empty_like(x)
    calls = []

    def attention(t):
        calls.append("attention")
        return t.roll(1, dims=-1).contiguous()

    def ffn(t):
        calls.append("ffn")
        return (t * 2).contiguous()

    def forbidden(*args):
        raise AssertionError("ran a reused sublayer")

    with pytest.raises(RuntimeError):
        cache.run_layer(1, 0, x, ag, bg, forbidden, forbidden, out=out)
    for step in (0, 2):
        x.normal_()
        cache.run_layer(step, 0, x, ag, bg, attention, ffn, out=out)
        a = x.roll(1, dims=-1)
        tmp = _gated_ref(x, ag, a)
        b = (tmp * 2).bfloat16()
        torch.testing.assert_close(out, _gated_ref(tmp, bg, b), rtol=0, atol=0)
        if cache_dtype == "fp8":
            a, b = [
                (v.view(torch.float8_e4m3fn).float() * z[:, None])
                for v, z in zip(cache.branch_cache[0], cache.scales[0])
            ]
        ag.normal_()
        bg.normal_()
        x.normal_()
        graph = FlatGraphRunner().capture(
            lambda step=step: cache.run_layer(step + 1, 0, x, ag, bg, forbidden, forbidden, out=out)
        )
        assert graph.node_count == 1
        graph.replay()
        tmp = _gated_ref(x, ag, a)
        torch.testing.assert_close(out, _gated_ref(tmp, bg, b), rtol=0, atol=0)
    assert calls == ["attention", "ffn"] * 2
    cache.begin_query()
    with pytest.raises(RuntimeError):
        cache.run_layer(3, 0, x, ag, bg, forbidden, forbidden)


def test_real_model_branch_cache_capacity():
    p = AlternatingDenoisingReuse(32, 40, 1536, steps=4)
    assert p.branch_cache.dtype == torch.uint8
    assert p.cache_bytes == p.branch_cache.nbytes + p.scales.nbytes < 4 << 20
    # Compare the live-gated cached result to a full BF16 branch at GR00T dimensions.
    torch.manual_seed(297)
    x = torch.randn(40, 1536, device="cuda", dtype=torch.bfloat16)
    a, b, ga, gb = (torch.randn_like(x) for _ in range(4))
    anchor, replay = torch.empty_like(x), torch.empty_like(x)
    p.run_layer(0, 0, x, ga, gb, lambda _: a, lambda _: b, out=anchor)
    p.run_layer(1, 0, x, ga, gb, None, None, out=replay)
    assert ((replay.float() - anchor.float()).norm() / anchor.float().norm()).item() < 0.035
    with pytest.raises(ValueError):
        AlternatingDenoisingReuse(32, 40, 1536, steps=4, cache_dtype="bf16")


def test_arena_and_flat_two_stage_l2_graph():
    arena = StaticWorkspaceArena(32768)
    a = arena.empty((32, 32), dtype=torch.float32)
    mark = arena.mark()
    b = arena.empty((32, 32), dtype=torch.float32)
    arena.rewind(mark)
    tmp = arena.empty((32, 32), dtype=torch.float32)
    assert b.data_ptr() == tmp.data_ptr() and b.data_ptr() % 256 == 0
    with pytest.raises(MemoryError):
        arena.empty((33000,), dtype=torch.uint8)
    a.fill_(1)
    p = FlatGraphRunner(arena=arena).capture(
        GraphStage(lambda: tmp.copy_(a).mul_(2), a), GraphStage(lambda: tmp.add_(3), b)
    )
    for value in (5, 8):
        a.fill_(value)
        before = torch.cuda.memory_allocated()
        p.replay()
        assert torch.cuda.memory_allocated() == before
        assert torch.all(tmp == 2 * value + 3)
    if p.reserved_l2_bytes:
        assert p.window_bytes == [a.nbytes, b.nbytes]
        # Inspect the actual kernel-node attributes recorded by CUDA. A stream
        # can expose one window per kernel; the two stages use disjoint regions.
        import ctypes as C

        rt = C.CDLL("libcudart.so.13")
        raw = C.c_void_p(p.graph.raw_cuda_graph())
        n = C.c_size_t(p.node_count)
        nodes = (C.c_void_p * n.value)()
        assert rt.cudaGraphGetNodes(raw, nodes, C.byref(n)) == 0
        windows = []
        for address in nodes:
            node = C.c_void_p(address)
            kind = C.c_int(-1)
            assert rt.cudaGraphNodeGetType(node, C.byref(kind)) == 0
            if kind.value == 0:
                attr = (C.c_uint64 * 32)()
                assert rt.cudaGraphKernelNodeGetAttribute(node, 1, C.byref(attr)) == 0
                windows.append((attr[0], attr[1]))
        assert sorted(windows) == sorted([(a.data_ptr(), a.nbytes), (b.data_ptr(), b.nbytes)])


def test_complete_denoising_schedule_reanchors_each_replay():
    m, d = 4, 64
    p = AlternatingDenoisingReuse(1, m, d, steps=2)
    x = torch.randn(m, d, device="cuda", dtype=torch.bfloat16)
    gate = torch.ones(d, device=x.device, dtype=x.dtype)
    anchor_out = torch.empty_like(x)
    out = torch.empty_like(x)

    def anchor():
        p.run_layer(0, 0, x, gate, gate, lambda _: x, lambda _: x, out=anchor_out)

    def reuse():
        p.run_layer(1, 0, x, gate, gate, None, None, out=out)

    runner = FlatGraphRunner().capture(anchor, reuse)
    # Capturing an anchor emitted no eager store.
    with pytest.raises(RuntimeError, match="anchor"):
        reuse()
    assert runner.node_count == 3
    for _ in range(2):
        x.normal_()
        runner.replay()
        want = _gated_ref(_gated_ref(x, gate, x), gate, x)
        assert torch.equal(out, want)

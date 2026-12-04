import os

import pytest
import torch

from emboquant.attention import prepare_attention, resize_normalize_into, rope_kv_into
from emboquant.graph_runtime import FlatGraphRunner, StaticWorkspaceArena


def reference(q, k, v, causal):
    r = q.shape[2] // k.shape[2]
    q = q.float().transpose(1, 2)
    k = k.float().repeat_interleave(r, 2).transpose(1, 2)
    v = v.float().repeat_interleave(r, 2).transpose(1, 2)
    scores = (q @ k.transpose(-1, -2)) * (q.shape[-1] ** -0.5)
    if causal:
        mask = torch.ones(scores.shape[-2:], device=q.device, dtype=torch.bool).tril(
            k.shape[2] - q.shape[2]
        )
        scores = scores.masked_fill(~mask, -torch.inf)
    return (scores.softmax(-1) @ v).transpose(1, 2)


@pytest.mark.parametrize(
    "dtype,shape,causal",
    [
        (torch.float16, (1, 10, 47, 6, 2, 64), False),
        (torch.bfloat16, (2, 17, 33, 4, 2, 128), True),
        (torch.bfloat16, (1, 13, 13, 4, 4, 64), False),
        (torch.bfloat16, (1, 149, 287, 4, 2, 64), False),
    ],
)
def test_native_fmha(dtype, shape, causal):
    b, s, t, h, hk, d = shape
    torch.manual_seed(74)
    q = torch.randn(b, s, h, d, dtype=dtype, device="cuda")
    k = torch.randn(b, t, hk, d, dtype=dtype, device="cuda")
    v = torch.randn_like(k)
    arena = StaticWorkspaceArena(1 << 20)
    p = prepare_attention(q, k, v, causal=causal, backend="fmha", arena=arena)
    g = FlatGraphRunner(arena=arena).capture(p.run)
    for _ in range(2):
        q.normal_()
        g.replay()
        torch.testing.assert_close(
            p.out.float(), reference(q, k, v, causal), atol=0.015, rtol=0.015
        )


@pytest.mark.parametrize(
    "backend,s,t,h,hk,d", [("fa4", 16, 64, 8, 2, 128), ("auto", 512, 512, 8, 1, 256)]
)
def test_fa4_forward(backend, s, t, h, hk, d):
    from emboquant.attention import _fa4

    if not _fa4().is_available():
        if os.environ.get("EMBOQUANT_FA4_DEPS"):
            pytest.fail(_fa4().status())
        pytest.skip(_fa4().status())
    q = torch.randn(1, s, h, d, dtype=torch.bfloat16, device="cuda")
    k = torch.randn(1, t, hk, d, dtype=q.dtype, device=q.device)
    v = torch.randn_like(k)
    p = prepare_attention(q, k, v, backend=backend)
    assert p.backend == "fa4"
    graph = FlatGraphRunner().capture(p.run)
    graph.replay()
    torch.testing.assert_close(p.out.float(), reference(q, k, v, False), atol=0.02, rtol=0.02)


@pytest.mark.parametrize("interleaved", [False, True])
def test_rope_cache(interleaved):
    rows, d = 5, 32
    q = torch.randn(rows, 6, d, dtype=torch.bfloat16, device="cuda")
    k = torch.randn(rows, 2, d, dtype=q.dtype, device=q.device)
    v = torch.randn_like(k)
    angles = torch.randn(rows, d // 2, device=q.device)
    c = angles.cos().bfloat16()
    s = angles.sin().bfloat16()
    kc = torch.zeros(12, 2, d, device=q.device, dtype=q.dtype)
    vc = torch.zeros_like(kc)
    out = torch.empty_like(q)

    def rotate(t):
        a, b = (t[..., ::2], t[..., 1::2]) if interleaved else t.chunk(2, -1)
        co, si = c.float()[:, None, :], s.float()[:, None, :]
        lo = a.float() * co - b.float() * si
        hi = b.float() * co + a.float() * si
        return (
            torch.stack((lo, hi), dim=-1).flatten(-2)
            if interleaved
            else torch.cat((lo, hi), dim=-1)
        ).bfloat16()

    graph = FlatGraphRunner().capture(
        lambda: rope_kv_into(q, k, v, c, s, out, kc, vc, offset=3, interleaved=interleaved)
    )
    graph.replay()
    torch.testing.assert_close(out, rotate(q))
    torch.testing.assert_close(kc[3:8], rotate(k))
    assert (
        torch.equal(vc[3:8], v)
        and not torch.count_nonzero(kc[:3])
        and not torch.count_nonzero(vc[8:])
    )
    with pytest.raises(ValueError):
        rope_kv_into(q, k, v, c, s, out, kc, vc, offset=10)


@pytest.mark.parametrize("mode", ["bilinear", "bicubic"])
def test_vision_normalization(mode):
    p = torch.randint(0, 256, (2, 13, 7, 3), dtype=torch.uint8, device="cuda")
    out = torch.empty(2, 3, 13, 7, dtype=torch.bfloat16, device="cuda")
    resize_normalize_into(p, out, mode=mode)
    ref = ((p.float() - 127.5) / 127.5).permute(0, 3, 1, 2).bfloat16()
    torch.testing.assert_close(out, ref, rtol=0, atol=0)


def test_strided_split_qkv_to_rope_cache_and_fmha():
    rows, h, kh, d, off = 17, 4, 2, 64, 2
    from emboquant import FusedQKVSliceLinear, pack_weights

    widths = (h * d, kh * d, kh * d)
    weights = [(torch.randn(n, 128) / 128**0.5).bfloat16() for n in widths]
    x = torch.randn(rows, 128, device="cuda", dtype=torch.bfloat16)
    layer = FusedQKVSliceLinear(pack_weights(weights), widths)
    projection = layer.prepare(x)
    q, k, v = [part.view(rows, -1, d) for part in projection.run()]
    assert not q.is_contiguous()
    qout = torch.empty_like(q, memory_format=torch.contiguous_format)
    kc = torch.zeros(off + rows, kh, d, device="cuda", dtype=q.dtype)
    vc = torch.zeros_like(kc)
    a = torch.randn(rows, d // 2, device=q.device)
    c = a.cos().bfloat16()
    s = a.sin().bfloat16()

    def append():
        rope_kv_into(q, k, v, c, s, qout, kc, vc, offset=off)

    append()
    att = prepare_attention(qout[None], kc[None], vc[None], causal=True, backend="fmha")
    graph = FlatGraphRunner().capture(projection.run, append, att.run)
    x.normal_()
    graph.replay()

    def rotate(t):
        lo, hi = t.float().chunk(2, -1)
        return torch.cat(
            (lo * c[:, None] - hi * s[:, None], hi * c[:, None] + lo * s[:, None]), -1
        ).bfloat16()

    keys = torch.cat((kc[:off], rotate(k)))[None]
    values = torch.cat((vc[:off], v))[None]
    want = reference(rotate(q)[None], keys, values, True)
    torch.testing.assert_close(att.out.float(), want, atol=0.015, rtol=0.015)
    assert graph.node_count == 4


def test_bicubic_resize_and_normalize_partial_border_taps():
    pixels = torch.randint(0, 256, (1, 7, 9, 3), device="cuda", dtype=torch.uint8)
    out = torch.empty((1, 3, 13, 16), device="cuda", dtype=torch.bfloat16)
    resize_normalize_into(pixels, out, mode="bicubic")
    # PyTorch's antialiased upsampler uses the same Catmull-Rom taps and
    # renormalizes truncated border taps for align_corners=False.
    ref = torch.nn.functional.interpolate(
        pixels.permute(0, 3, 1, 2).float(),
        size=(13, 16),
        mode="bicubic",
        align_corners=False,
        antialias=True,
    )
    torch.testing.assert_close(out.float(), (ref / 127.5 - 1), rtol=0.005, atol=0.002)

"""Persistent row producers share the generic producer's consumer layouts."""

import pytest
import torch

from emboquant import prepare_producer, produce_into
from test_centered import unpack_activation


@pytest.mark.parametrize("layout,mode,m,k", [
    ("siglip", "layernorm", 256, 1152), ("a4", "adaln", 61, 1536),
    ("a4", "rmsnorm", 128, 4096), ("a4", "gelu_tanh", 128, 4304),
    ("a4", "swiglu", 149, 6144), ("a4", "identity", 41, 2048),
    ("int8_quad", "rmsnorm", 10, 1024), ("int8_quad", "identity", 10, 1024),
    ("int8_quad", "identity", 10, 2048), ("int8_quad", "geglu_tanh", 10, 4096),
    ("int8_quad", "adaln", 41, 1536), ("int8_quad", "gelu", 34, 3072),
    ("int8_quad", "layernorm", 34, 768), ("int8_quad", "gelu_tanh", 41, 6144),
    ("mma", "geglu", 21, 2048), ("mma", "identity", 4, 256),
])
def test_persistent_row_producer(layout, mode, m, k):
    torch.manual_seed(719)
    bf16 = dict(device="cuda", dtype=torch.bfloat16)
    # Exercise row pitches with unused BF16 values between valid inputs.
    x = torch.randn(m, k + 4, **bf16)[:, :k]
    opts = dict(forced_bits=0, value_out=True)
    if mode in ("geglu", "geglu_tanh", "swiglu"):
        opts["aux"] = torch.randn(m, k + 8, **bf16)[:, :k]
    norm = mode in ("rmsnorm", "layernorm", "adaln")
    if norm:
        opts.update(weight=torch.randn(k, **bf16), bias=torch.randn(k, **bf16))
    if mode == "adaln":
        mod_shape = (m, k) if layout == "a4" else (k,)
        opts.update({name: torch.randn(*mod_shape, **bf16) for name in ("gate", "mod_scale", "shift")})
    a4 = layout in ("a4", "siglip")
    if a4:
        opts.update(fp8=False, fp4=True, fp4_sums=True,
                    fp4_sums_layout="siglip" if layout == "siglip" else "row")
    else:
        opts.update(fp8=True, fp4=False, fp8_layout=layout)
    ref = prepare_producer(x, mode, **opts)
    fast = prepare_producer(x, mode, persistent_rows=True, **opts)
    assert fast.persistent_rows and not ref.persistent_rows
    assert fast.summary_count == min(m, 60 if a4 else 20)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        produce_into(fast)

    # Reuse the same graph with new inputs, thresholds and device forced bits.
    for i, forced in enumerate((0, 0, 6)):
        x.normal_()
        if i == 1:
            x[-1].zero_()
        for p in (ref, fast):
            p.thresholds.fill_(1e7 if i == 0 else -1)
            p.forced_bits.fill_(forced)
            (p.fp4 if a4 else p.fp8).fill_(255)
        produce_into(ref)
        allocated = torch.cuda.memory_allocated()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == allocated
        assert fast.route.item() == ref.route.item() == (2, 8, 6)[i]
        torch.testing.assert_close(fast.value_out.float(), ref.value_out.float(), atol=2e-5, rtol=.008)
        if mode == "adaln":
            assert torch.equal(fast.gate_out, opts["gate"].expand_as(x))
        def aggregate(p):
            values = p.workspace[:-4].view(torch.float32).reshape(-1, 2)
            return torch.stack((values[:, 0].sum(), values[:, 1].max()))
        torch.testing.assert_close(aggregate(fast), aggregate(ref), rtol=2e-6, atol=1e-6)
        assert torch.count_nonzero(fast.workspace[-4:]).item() == 0
        if a4:
            actual, expected = unpack_activation(fast), unpack_activation(ref)
            assert (actual - expected).norm() / expected.norm() < .001
            if k % 128:
                assert torch.count_nonzero(actual[:, k:]).item() == 0
            sums = actual.reshape(m, -1, 128).sum(-1)
            if layout == "siglip":
                group = torch.arange(16, device=x.device)[None, :]
                row = torch.arange(m, device=x.device)[:, None]
                padded = torch.nn.functional.pad(sums.bfloat16(), (0, 7))
                assert torch.equal(fast.fp4_group_sums[row, group ^ ((row & 4) * 2)], padded)
            else:
                torch.testing.assert_close(fast.fp4_group_sums, sums, atol=2e-5, rtol=2e-6)
        else:
            torch.testing.assert_close(fast.row_scale, ref.row_scale, atol=2e-8, rtol=1e-6)
            if norm:
                # A changed FP32 reduction order can tip exact midpoint cases
                # by one INT8 level. Check the packed words, including padding.
                delta = (fast.fp8.view(torch.int8).short() - ref.fp8.view(torch.int8).short()).abs()
                assert delta.max().item() <= 1 and delta.float().mean().item() < .0002
                torch.testing.assert_close(fast.fp8_group_sums, ref.fp8_group_sums, atol=1, rtol=0)
            else:
                assert torch.equal(fast.fp8, ref.fp8)
                assert torch.equal(fast.fp8_group_sums, ref.fp8_group_sums)


def test_persistent_row_falls_back_for_unaligned_modulation():
    m, k = 10, 1024
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    shift = torch.zeros(k + 1, device=x.device, dtype=x.dtype)[1:]
    opts = dict(fp8_layout="int8_quad", fp4=False, shift=shift, mod_scale=shift)
    fallback = prepare_producer(x, "adaln", persistent_rows=True, **opts)
    assert not fallback.persistent_rows and fallback.summary_count == m
    assert torch.equal(produce_into(fallback).fp8, produce_into(prepare_producer(x, "adaln", **opts)).fp8)

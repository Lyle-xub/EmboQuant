"""Static Thor-native π0.5 expert attention against flash SDPA."""

import pytest
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from emboquant.attention import prepare_expert_attention


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires the Thor attention kernels")
@pytest.mark.parametrize("length", (532, 536, 542))
@pytest.mark.parametrize("mask", ("unmasked", "key_bias", "causal"))
def test_expert_attention_replay(length, mask, record_property):
    torch.manual_seed(701)
    q = torch.randn(1, 10, 8, 256, device="cuda", dtype=torch.bfloat16)
    k, v = (torch.randn(1, length, 1, 256, device=q.device, dtype=q.dtype) for _ in range(2))
    keep = torch.arange(length, device=q.device) % 9 != 2
    bias = torch.where(keep, 0., -torch.inf).bfloat16() if mask == "key_bias" else None
    causal = mask == "causal"
    plan = prepare_expert_attention(q, k, v, key_bias=bias, causal=causal)
    plan.run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        plan.run()
    for _ in range(2):
        q.normal_()
        v.normal_()
        graph.replay()
        # Flash SDPA uses top-left causality. Place the expert at the end of
        # a square query layout to use the same lower-right causal mask.
        ref_q = F.pad(q, (0, 0, 0, 0, length - 10, 0)) if causal else q
        ref_k, ref_v = (k[:, keep], v[:, keep]) if bias is not None else (k, v)
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            reference = F.scaled_dot_product_attention(
                ref_q.transpose(1, 2), ref_k.transpose(1, 2), ref_v.transpose(1, 2),
                is_causal=causal, enable_gqa=True,
            ).transpose(1, 2)[:, -10:]
        a, b = plan.out.double(), reference.double()
        cosine = F.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()
        delta = a - b
        assert cosine > .9999
        record_property("cosine", cosine)
        record_property("max_abs", delta.abs().max().item())
        record_property("rmse", delta.square().mean().sqrt().item())


@pytest.mark.parametrize("prompt_tokens", (14, 90), ids=("old_abi6_library", "long_prompt"))
def test_expert_attention_falls_back_to_sdpa(monkeypatch, prompt_tokens):
    from emboquant import attention
    from emboquant.models import pi05_adapter

    calls = []

    def prepare(q, k, v, *, backend, out):
        calls.append(backend)
        return backend

    monkeypatch.setattr(attention, "lib", lambda: object())
    monkeypatch.setattr(pi05_adapter, "prepare_attention", prepare)
    adapter = pi05_adapter.Pi05Adapter.__new__(pi05_adapter.Pi05Adapter)
    torch.nn.Module.__init__(adapter)
    adapter.device = torch.device("cpu")
    adapter.static_attention = True
    adapter.expert_attention_backend = "split_kv_thor"
    adapter._reserve_sequence(prompt_tokens)
    assert calls == ["fa4"] * 18 + ["sdpa_flash"] * 18

import os

import numpy as np
import pytest
import torch

from emboquant import AlternatingDenoisingReuse, FlatGraphRunner, FusedKVSliceLinear, audit_slice_banks
from emboquant.models import load_libero_queries
from emboquant.models.groot_adapter import GrootAdapter, _pack_pixels
from model_fixtures import adapter_config


def test_groot_live_attention_and_single_ffn_cache():
    cache = AlternatingDenoisingReuse(32, 41, 1536, steps=4, anchors=(0, 2), ffn_only=True)
    assert cache.branch_cache.dtype == torch.bfloat16
    assert cache.cache_bytes == 32 * 41 * 1536 * 2 < 4 << 20
    assert cache.scratch is None and cache.scales is None
    live = torch.randn(41, 1536, device="cuda", dtype=torch.bfloat16)
    next_live, branch, anchor, replay = (torch.empty_like(live) for _ in range(4))
    next_live.normal_()
    branch.normal_()
    gate = torch.ones(1536, device="cuda", dtype=torch.bfloat16)
    def step():
        cache.run_layer(0, 31, live, None, gate, None, lambda _: branch, out=anchor)
        cache.run_layer(1, 31, next_live, None, gate, None, None, out=replay)
    graph = FlatGraphRunner().capture(step)
    assert graph.node_count == 2
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    graph.replay()
    torch.cuda.synchronize()
    assert torch.cuda.max_memory_allocated() == before
    torch.testing.assert_close(anchor, live + branch, rtol=0, atol=0)
    torch.testing.assert_close(replay, next_live + branch, rtol=0, atol=0)


def test_fused_cross_kv_bank_and_views():
    linears = [torch.nn.Linear(256, n, dtype=torch.bfloat16) for n in (128, 64)]
    layer = FusedKVSliceLinear.from_cpu(linears)
    audit = audit_slice_banks(layer)
    assert audit["banks"] == 1 and audit["derived_banks"] == 0
    x = torch.randn(21, 256, device="cuda", dtype=torch.bfloat16)
    k, v = layer(x)
    assert (k.shape, v.shape) == ((21, 128), (21, 64))
    assert k.untyped_storage().data_ptr() == v.untyped_storage().data_ptr()
    assert v.storage_offset() - k.storage_offset() == 128


@pytest.mark.skipif(os.environ.get("EMBOQUANT_MODEL") != "groot",
                    reason="the native GR00T processor belongs to the groot NGC environment")
@torch.inference_mode()
def test_groot_libero_frontend_parity():
    config = adapter_config("groot")
    # Construct just the processor and fixed inputs. Neither numerical reference
    # depends on loading the multi-billion parameter policy or its weights.
    config["tuning"]["static_category_views"] = False
    adapter = GrootAdapter.__new__(GrootAdapter)
    torch.nn.Module.__init__(adapter)
    adapter.config = config
    adapter.tuning = config["tuning"]
    adapter.model_config = config["models"]["groot"]
    adapter.device = torch.device("cuda", torch.cuda.current_device())
    adapter.setup()
    queries = load_libero_queries(adapter.model_config["request_manifest"], "groot")
    max_pixel_diff = max_action_diff = total_pixel_diff = 0.
    for query in queries[:8]:
        adapter._stage_reference(query)
        expected = [v.clone() for v in (adapter.pixels, adapter.tokens, adapter.cosine, adapter.sine,
                                        adapter.image_slots, adapter.text_slots, adapter.robot_state)]
        for v in (adapter.pixels, adapter.tokens, adapter.cosine, adapter.sine,
                  adapter.image_slots, adapter.text_slots, adapter.robot_state):
            v.zero_()
        adapter._active_instruction = None
        adapter.stage_inputs(query)
        _pack_pixels(adapter.raw_views, adapter.pixels)
        diff = (adapter.pixels.float() - expected[0].float()).abs()
        max_pixel_diff = max(max_pixel_diff, diff.max().item())
        total_pixel_diff += diff.mean().item()
        actual = [adapter.tokens, adapter.cosine, adapter.sine, adapter.image_slots,
                  adapter.text_slots, adapter.robot_state]
        for a, e in zip(actual, expected[1:], strict=True):
            torch.testing.assert_close(a, e, atol=0, rtol=0)
    print(f"8 observations: max pixel diff {max_pixel_diff}, mean {total_pixel_diff / 8}")
    assert max_pixel_diff == 0.
    for query in queries:
        raw = query.noise.reshape(40, 132).astype(np.float32)
        ref = adapter.reference_postprocess(raw, query)
        actual = adapter.postprocess(raw, query)
        max_action_diff = max(max_action_diff, float(np.max(np.abs(actual - ref))))
    print(f"24 queries: max decoded action diff {max_action_diff}")
    assert max_action_diff < 1e-6

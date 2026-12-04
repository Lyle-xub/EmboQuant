import json

import pytest
import torch

from emboquant import FixedBitRouter, PrecisionRouter, RMSCrestRouter, ScheduleRouter, build_router, register_router
from emboquant.producer import prepare_producer, produce_into
from emboquant.router import RouteSlots


def test_router_specs_and_scheduled_slot_precedence(tmp_path):
    @register_router("test_anchor_policy")
    class AnchorPolicy(PrecisionRouter):
        def __init__(self, bits=8):
            self.bits = bits

        def select_bits(self, slot, x=None, *, step=None, anchor=False):
            return self.bits if anchor else 2

    assert isinstance(build_router("quantile"), RMSCrestRouter)
    assert build_router("fixed:6")("projection") == 6
    assert build_router("w2")("projection") == 2
    assert build_router({"type": "test_anchor_policy", "bits": 6})("a", anchor=True) == 6
    fixed = FixedBitRouter("w4", anchor_bits=8, slot_bits={"*mlp*": 2}, slot_min_bits={"*mlp*": 6})
    assert fixed("encoder.q", anchor=True) == 8
    assert fixed("encoder.mlp", anchor=True) == 6
    path = tmp_path / "steps.json"
    path.write_text(json.dumps({
        "bits": 4, "slot_bits": {"*mlp*": 2}, "step_bits": {"0": 6, "1": {"*mlp*": 8}},
    }))
    schedule = build_router(str(path))
    assert schedule("action.q", step=0) == 6
    assert schedule("action.mlp", step=0) == 2
    assert schedule("action.mlp", step=1) == 8
    assert schedule("action.q", step=1) == 4
    assert build_router(lambda slot, x, **context: 6).requires_activation


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA producers")
def test_step_and_anchor_slots_remain_live_in_captured_producers():
    class ThresholdPolicy(PrecisionRouter):
        def thresholds(self, slot):
            return (1.5, 2.5, 3.5)

        def forced_bits(self, slot, *, step=None, anchor=False):
            return 8 if anchor else 0

    keys = ("0/attention/0", "1/attention/0")
    slots = RouteSlots(keys, torch.zeros((2, 8, 2)), "cuda", True)
    slots.activate(FixedBitRouter("w4"))
    x = torch.ones(8, 128, device="cuda", dtype=torch.bfloat16)
    contexts = ((keys[0], False), (keys[1], False), (keys[0], True))
    producers = [prepare_producer(x, fp4=False, **slots.producer_options(key, anchor=anchor))
                 for key, anchor in contexts]
    pointers = [(p.route.data_ptr(), p.thresholds.data_ptr(), p.forced_bits.data_ptr()) for p in producers]
    assert len(set(pointers)) == len(contexts)
    for producer in producers:
        produce_into(producer)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for producer in producers:
            produce_into(producer)

    def replay():
        graph.replay()
        return [p.route.item() for p in producers]

    assert replay() == [4, 4, 4]
    slots.activate(FixedBitRouter("w2", anchor_bits=8))
    assert replay() == [2, 2, 8]
    slots.activate(ScheduleRouter(step_bits={"0": 6, "1": 2}))
    assert replay() == [6, 2, 6]
    slots.activate(ThresholdPolicy())
    assert replay() == [4, 4, 8]
    slots.crest_weight.fill_(0)
    assert replay() == [2, 2, 8]
    assert pointers == [(p.route.data_ptr(), p.thresholds.data_ptr(), p.forced_bits.data_ptr()) for p in producers]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA producers")
def test_expert_producer_can_replay_forced_and_dynamic_routes():
    x = torch.linspace(-1, 1, 50 * 720, device="cuda", dtype=torch.bfloat16).reshape(50, 720)
    override = torch.tensor([4], device="cuda", dtype=torch.int32)
    options = dict(fp4=False, fp8_layout="int8_quad", persistent_rows=True, forced_bits=override)
    scored = prepare_producer(x, **options)
    inference = prepare_producer(x, **options, score_forced_routes=False)
    produce_into(scored)
    produce_into(inference)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        produce_into(scored)
        produce_into(inference)

    for bits in (4, 8, 0, -6, 4):
        override.fill_(bits)
        graph.replay()
        assert inference.route.item() == scored.route.item()
        torch.testing.assert_close(inference.fp8, scored.fp8, atol=0, rtol=0)
        torch.testing.assert_close(inference.row_scale, scored.row_scale, atol=0, rtol=0)
        torch.testing.assert_close(inference.fp8_group_sums, scored.fp8_group_sums, atol=0, rtol=0)

"""Full-checkpoint contracts in the model's own Thor NGC interpreter."""

from collections import Counter
import gc
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from emboquant import FixedBitRouter, RMSCrestRouter, ScheduleRouter
from emboquant.checkpoint import audit_slice_banks
from emboquant.measurement import NVMLSampler
from emboquant.models import create_adapter, load_libero_queries
from emboquant.models.libero_io import load_reference, paired_accuracy
from emboquant.residual_slice import ResidualSliceLinear
from guarded_planes import guarded_prefix
from model_fixtures import adapter_config, model_assets


@pytest.fixture(scope="module")
def fixture():
    model = os.environ.get("EMBOQUANT_MODEL")
    if model not in {"pi05", "groot", "cogact"}:
        pytest.fail("launch via scripts/run_thor.sh to select the model interpreter")
    manifest = model_assets(model).path("request_manifest")
    queries = load_libero_queries(manifest, model)
    ref, _ = load_reference(manifest, model, queries)
    return model, queries, ref


def test_frozen_queries(fixture, tmp_path):
    model, queries, ref = fixture
    assert len(queries) == len(ref) == 24
    assert all(q.repetition == i // 8 and q.id == queries[i % 8].id for i, q in enumerate(queries))
    pristine = model_assets(model).path("request_manifest")
    changed = tmp_path / "manifest.json"
    changed.write_bytes(pristine.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="SHA-256"):
        load_libero_queries(changed, model)
    changed.write_bytes(pristine.read_bytes())
    (tmp_path / "requests.npz").write_bytes(b"corrupted archive")
    with pytest.raises(ValueError, match="archive SHA-256"):
        load_libero_queries(changed, model)


@pytest.fixture(scope="module", params=("unified", "tuned"))
def loaded(fixture, request):
    model, queries, _ = fixture
    config = adapter_config(model, unified=request.param == "unified")
    ceiling = config["vram_ceilings_bytes"][model]
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    with NVMLSampler() as nv, torch.inference_mode():
        adapter = create_adapter(model, config)
        assert audit_slice_banks(adapter)["derived_banks"] == 0
        adapter.calibrate(queries[:8])
        adapter.capture(queries[0])
        assert all(g.node_count > 0 for g in adapter.graphs.values())
        assert adapter.arena.storage.nbytes < 64 << 20
        if request.param == "tuned":
            for rows in adapter.graph_dispatch.values():
                for row in rows:
                    assert row["profiled"], row
                    if int(row["shape"].split("x")[0]) >= 64:
                        assert row["engine"] not in ("quad", "humming"), row
        torch.cuda.synchronize()
        nv.sample()
        assert 0 < nv.total_peak < ceiling
        assert torch.cuda.max_memory_allocated() < ceiling
        try:
            yield adapter
            torch.cuda.synchronize()
            nv.sample()
            assert nv.total_peak < ceiling
        finally:
            adapter.release_graphs()


def test_no_shadow_banks(loaded):
    assert audit_slice_banks(loaded)["derived_banks"] == 0
    loaded.hidden = {"cache": SimpleNamespace(weight=torch.zeros(128, 128, device=loaded.device))}
    try:
        with pytest.raises(ValueError, match="unregistered"):
            audit_slice_banks(loaded)
    finally:
        del loaded.hidden


@pytest.mark.parametrize("mode", ("D2", "D1"))
def test_paired_actions_and_replay_memory(loaded, fixture, mode):
    model, queries, reference = fixture
    actual = []
    torch.cuda.reset_peak_memory_stats()
    start = torch.cuda.memory_allocated()
    counts = Counter()
    for q in queries[:8]:
        result = loaded.run_query(q, mode)
        actual.append(result.actions)
        counts.update(loaded.collect_route_histogram())
    assert 2 < sum(int(k[1:]) * v for k, v in counts.items()) / sum(counts.values()) < 8
    assert torch.cuda.max_memory_allocated() == start < loaded.config["vram_ceilings_bytes"][model]
    accuracy = paired_accuracy(actual, reference[:8])
    threshold = .98
    if "kernel_tuning" in loaded.config:
        threshold = .99
        min_bits = loaded.config.get("router", {}).get("slot_min_bits", {}).get("*", 2)
        assert all(counts[f"W{bits}"] > 0 for bits in (2, 4, 6, 8) if bits >= min_bits)
    assert accuracy["cosine_similarity"] >= threshold, (mode, accuracy)
    assert audit_slice_banks(loaded)["derived_banks"] == 0


def test_device_overrides(loaded, fixture):
    _, qs, _ = fixture
    graphs = [(g.graph, g.node_count) for g in loaded.graphs.values()]
    chunks = []
    try:
        for bits in (2, 4, 6, 8):
            loaded.force_all_routes(bits)
            chunks.append(loaded.run_query(qs[0], "D2").actions.copy())
            hist = loaded.collect_route_histogram()
            assert 0 < sum(hist.values()) == hist[f"W{bits}"]
    finally:
        loaded.force_all_routes(None)
    assert len({chunk.tobytes() for chunk in chunks}) == 4
    assert graphs == [(g.graph, g.node_count) for g in loaded.graphs.values()]


def test_router_replacement_keeps_graphs_and_one_bank(loaded, fixture):
    _, queries, _ = fixture
    graphs = tuple(runner.graph for runner in loaded.graphs.values())
    query = queries[0]
    seen = set()

    def choose(slot, x=None, *, step=None, anchor=False):
        assert x is not None and x.is_cuda
        if not seen:
            assert torch.isfinite(x).all()
        seen.add(step)
        return 6

    try:
        for width in (2, 4):
            loaded.set_router(FixedBitRouter(width))
            loaded.run_query(query)
            histogram = loaded.collect_route_histogram()
            assert 0 < sum(histogram.values()) == histogram[f"W{width}"]

        loaded.set_router(ScheduleRouter(bits=4, step_bits={"0": 2, "1": 8}))
        loaded.run_query(query)
        histogram = loaded.collect_route_histogram()
        assert all(histogram[f"W{width}"] for width in (2, 4, 8))

        loaded.set_router(choose)
        loaded.run_query(query)
        histogram = loaded.collect_route_histogram()
        assert 0 < sum(histogram.values()) == histogram["W6"]
        assert {None, 0, 1} <= seen

        loaded.set_router(RMSCrestRouter())
        loaded.run_query(query)
        assert sum(count > 0 for count in loaded.collect_route_histogram().values()) >= 2
        assert tuple(runner.graph for runner in loaded.graphs.values()) == graphs
        assert audit_slice_banks(loaded)["derived_copies"] == 0
    finally:
        loaded.set_router(None)


@pytest.mark.parametrize("stage", ("vision", "action"))
def test_guarded_projection(loaded, stage):
    if stage == "action":
        names = {
            "pi05": "paligemma_with_expert.gemma_expert.model.layers.0.self_attn.o_proj.weight",
            "groot": "action_head.model.transformer_blocks.0.attn1.to_out.0.weight",
            "cogact": "model.action_model.net.blocks.0.attn.proj.weight",
        }
        rows = loaded.reuse_shape[1]
    else:
        names = {
            "pi05": "paligemma_with_expert.paligemma.model.vision_tower.vision_model.encoder.layers.0.self_attn.out_proj.weight",
            "groot": "backbone.model.model.visual.blocks.0.attn.proj.weight",
            "cogact": "model.vision_backbone.siglip_featurizer.blocks.0.attn.proj.weight",
        }
        rows = 256 if loaded.model_name == "cogact" else 512
    layer = loaded.weight(names[loaded.model_name])
    x = torch.randn(rows, layer.in_features, device=loaded.device, dtype=torch.bfloat16)
    forced = torch.zeros(1, device=x.device, dtype=torch.int32)
    plan = ResidualSliceLinear.prepare(layer, x, producer_options=dict(forced_bits=forced), tuner=loaded.tuner)
    try:
        for bits in (2, 4, 6):
            forced.fill_(bits)
            expected = plan.run().clone()
            with guarded_prefix(layer.planes, bits // 2) as address:
                plan.gemm._args.planes = address
                torch.testing.assert_close(plan.run(), expected, rtol=0, atol=0)
            plan.gemm._args.planes = layer.planes.data_ptr()
    finally:
        plan.gemm._args.planes = layer.planes.data_ptr()


def test_closed_loop_episode_reset(loaded, fixture):
    _, q, _ = fixture
    q0 = loaded.run_query(q[0], "D1-CL")
    assert not q0.reused
    # Feed the controller two actually selected CPU actions with collinear rotations.
    # This deterministically exercises the boundary even for a policy with zero hits
    # on the natural fixture. The repeated vector must come from this same episode.
    controller = loaded.reuse.action
    controller.reset()
    a = q0.executed_action.copy()
    a[3:6] = [0.002, 0., 0.]
    controller.record(a)
    assert controller.reused_action() is None
    controller.record(a)
    hit = loaded.run_query(q[2], "D1-CL")
    np.testing.assert_array_equal(hit.executed_action, a)
    assert hit.reused and hit.action_ms == 0 and sum(loaded.collect_route_histogram().values()) == 0
    assert not loaded.run_query(q[4], "D1-CL").reused
    assert controller.steps == 1

"""Arm E activation metrics, anchor validity and allocation-free replay."""

import math
import os

import pytest
import torch

from emboquant.checkpoint import audit_slice_banks
from emboquant.graph_runtime import FlatGraphRunner, StaticWorkspaceArena
from emboquant.models import create_adapter, load_libero_queries
from emboquant.reuse import VLMDepthReuse
from model_fixtures import adapter_config


class _CPUArena:
    def empty(self, shape, *, dtype):
        return torch.empty(shape, dtype=dtype)


def _config(*names):
    return {
        "vlm_anchor_min_bits": 6,
        "slot_min_bits": {"fusion.merger.*": 8},
        "towers": {
            name: dict(layers=6, projection_prefix=name + ".layers", critical_layers=[0, 5],
                       candidate_layers=[2, 3, 4], mode="block", max_reuse=3)
            for name in names
        },
    }


def _calibrate(depth, *, device="cpu", observations=8, focus=False):
    x = torch.tensor([[64, 0, 0]] * 4, device=device, dtype=torch.bfloat16)
    a = torch.tensor([[0, 2, 0]] * 4, device=device, dtype=torch.bfloat16)
    f = torch.tensor([[0, 0, 2]] * 4, device=device, dtype=torch.bfloat16)
    groups = {"valid": torch.tensor([True, True, True, False], device=device)}
    if focus:
        groups["last_token"] = torch.tensor([2], device=device)
    b = a * 0.5
    b[3].mul_(128)
    if focus:
        b[2].neg_()
    deltas = [(a, f), (a, f), (b, f * 2), (-a, -f), (a * 64, f * 64), (a, f)]
    depth.begin_calibration()
    for _ in range(observations):
        depth.begin_prefix()
        for name in ("vision", "side"):
            tower = depth.tower(name)
            if tower is None:
                continue
            for i, (da, df) in enumerate(deltas):
                tower.observe(i, x, da, df, x + da + df, token_groups=groups)
    return a, f


@pytest.mark.parametrize("protect_reuse_anchors", (True, False))
def test_block_influence_cosine_scaling_and_soft_skip(protect_reuse_anchors):
    config = _config("vision")
    if not protect_reuse_anchors:
        config["protect_reuse_anchors"] = False
    depth = VLMDepthReuse(config, arena=_CPUArena())
    a, f = _calibrate(depth)
    source_bits = 6 if protect_reuse_anchors else 2
    assert depth.precision_floor("vision.layers.0.projection.weight") == 6
    assert depth.precision_floor("vision.layers.1.projection.weight/down") == source_bits
    assert depth.precision_floor("vision.layers.2.projection.weight") == 2
    assert depth.precision_floor("other.vision.layers.0.projection.weight") == 2
    assert depth.precision_floor("fusion.merger.projection.weight") == 8
    depth.finish_calibration()
    assert depth.precision_floor("vision.layers.1.projection.weight/down") == source_bits

    tower = depth.tower("vision")
    pair, soft = tower.decision(2), tower.decision(3)
    assert pair.mode == "block" and pair.anchor == soft.anchor == 1
    assert (pair.alpha_attn, pair.alpha_ffn) == pytest.approx((0.5, 1.25))
    assert (soft.alpha_attn, soft.alpha_ffn) == (0, 0)
    assert tower.decision(4) is None
    assert depth.cache_bytes == a.nbytes + f.nbytes
    rows = depth.summary()["vision"]["layers"]
    assert rows[2]["bi"] == pytest.approx(1 - 64 / math.sqrt(64**2 + 1 + 16), abs=1e-6)
    assert rows[2]["token_groups"]["valid"]["rho_attn"] == pytest.approx(1)
    assert rows[2]["token_groups"]["valid"]["token_count"] == 24
    assert rows[3]["soft_skip"]

    x = torch.zeros_like(a)
    with pytest.raises(RuntimeError, match="no current anchor"):
        tower.apply(2, x)
    tower.store(1, a, f)
    torch.testing.assert_close(tower.apply(2, x), a * 0.5 + f * 1.25, rtol=0, atol=0)
    torch.testing.assert_close(tower.apply(3, x), a * 0.5 + f * 1.25, rtol=0, atol=0)
    depth.begin_prefix()
    with pytest.raises(RuntimeError, match="no current anchor"):
        tower.apply(2, x)
    tower.select_schedule(mode="ffn", max_reuse=1)
    assert sum(tower.decision(i) is not None for i in range(6)) == 1
    assert all(tower.decision(i).alpha_attn == 0 for i in range(6) if tower.decision(i))


def test_focus_token_correlation_and_eight_observation_requirement():
    depth = VLMDepthReuse(_config("vision"), arena=_CPUArena())
    _calibrate(depth, observations=7, focus=True)
    with pytest.raises(ValueError, match="eight observations"):
        depth.finish_calibration()
    depth.abort_calibration()
    _calibrate(depth, focus=True)
    depth.finish_calibration()
    layer = depth.summary()["vision"]["layers"][2]
    groups = layer["token_groups"]
    assert groups["valid"]["rho_attn"] == pytest.approx(1 / 3)
    assert groups["last_token"]["rho_attn"] == pytest.approx(-1)
    assert groups["last_token"]["token_count"] == 8
    assert (layer["alpha_attn"], layer["alpha_ffn"]) == (0, 1.25)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Thor CUDA required")
@torch.inference_mode()
def test_dual_stream_depth_replay_has_independent_anchors():
    arena = StaticWorkspaceArena(4096)
    depth = VLMDepthReuse(_config("vision", "side"), arena=arena)
    a, f = _calibrate(depth, device="cuda")
    depth.finish_calibration()
    towers = depth.tower("vision"), depth.tower("side")
    assert depth.cache_bytes == 2 * (a.nbytes + f.nbytes)
    assert towers[0]._cache.data_ptr() != towers[1]._cache.data_ptr()
    assert all(tower._cache.untyped_storage().data_ptr() == arena.storage.data_ptr() for tower in towers)
    side, fork, join = torch.cuda.Stream(), torch.cuda.Event(), torch.cuda.Event()
    anchors = (a.clone(), -a), (f.clone(), -f)
    outputs = torch.empty_like(a), torch.empty_like(a)

    def run():
        depth.begin_prefix()
        main = torch.cuda.current_stream()
        outputs[0].zero_()
        fork.record(main)
        side.wait_event(fork)
        for i, stream in enumerate((main, side)):
            with torch.cuda.stream(stream):
                if i == 1:
                    outputs[i].zero_()
                towers[i].store(1, anchors[0][i], anchors[1][i])
                towers[i].apply(2, outputs[i])
                if i == 1:
                    join.record(side)
        main.wait_event(join)
        outputs[0].add_(outputs[1])

    run()
    torch.cuda.synchronize()
    graph = FlatGraphRunner(arena=arena, allow_fork_join=True).capture(run)
    assert graph.fork_nodes and graph.join_nodes
    for update in (2, 3, 2):
        anchors[0][0].copy_(a * update)
        allocated = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.max_memory_allocated() == allocated
        reference = (a * update * 0.5 + f * 1.25) + (-a * 0.5 - f * 1.25)
        torch.testing.assert_close(outputs[0], reference, rtol=0, atol=0)


@pytest.mark.skipif(os.environ.get("EMBOQUANT_MODEL") != "pi05", reason="requires π0.5 NGC dependencies")
@pytest.mark.parametrize("mode", ("ffn", "kv_only_block"))
@torch.inference_mode()
def test_pali_depth_replay_populates_fresh_kv(mode):
    config = adapter_config("pi05", mode="E-D1")
    towers = config["vlm_depth_reuse"]["towers"]
    policy = towers["paligemma"]
    # Exercise the K/V path even if the deployed policy chooses other layers.
    policy.update(mode=mode, candidate_layers=[10], eligible_layers=[10], max_reuse=1, max_bi=1.0)
    queries = load_libero_queries(config["models"]["pi05"]["request_manifest"], "pi05")[:8]
    adapter = create_adapter("pi05", config)
    try:
        adapter.calibrate(queries)
        assert adapter.vlm_depth.tower("paligemma").decision(10).mode == mode
        adapter.capture(queries[0])
        prefix = policy["projection_prefix"]
        block = prefix + ".10"
        names = {row["projection"] for row in adapter.graph_dispatch["prefix"]}
        assert block + ".self_attn.q_proj.weight" in names
        assert (block + ".self_attn.o_proj.weight" in names) == (mode == "ffn")
        assert block + ".mlp.gate_proj.weight" not in names
        assert block + ".mlp.gate_proj.weight/down" not in names
        assert prefix + ".17.self_attn.q_proj.weight" in names
        assert prefix + ".17.self_attn.o_proj.weight" not in names

        siglip = towers["siglip"]["projection_prefix"]
        projector = "paligemma_with_expert.paligemma.model.multi_modal_projector.linear.weight"
        critical = [f"{siglip}.{i}.self_attn.q_proj.weight" for i in (0, 26)]
        critical += [f"{prefix}.{i}.self_attn.q_proj.weight" for i in (0, 16, 17)]
        adapter.force_all_routes(2)
        length = len(adapter.token_ids) + 512
        previous = None
        for query in (queries[0], queries[-1]):
            adapter.stage_inputs(query)
            adapter.kv_cache[:, :, :length].fill_(float("nan"))
            torch.cuda.synchronize()
            allocated = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            adapter.graphs["prefix"].replay()
            torch.cuda.synchronize()
            assert torch.cuda.max_memory_allocated() == allocated
            for name in critical:
                assert_floor(adapter, name, 6)
            assert_floor(adapter, projector, 8)
            assert torch.isfinite(adapter.kv_cache[:, :, :length]).all().item()
            current = adapter.kv_cache[10, :, :length].cpu()
            if previous is not None:
                assert not torch.equal(current[0], previous[0])
                assert not torch.equal(current[1], previous[1])
            previous = current
        assert audit_slice_banks(adapter)["derived_banks"] == 0
    finally:
        adapter.release_graphs()


def configured(model, candidates):
    config = adapter_config(model, mode="E-D1")
    for name, (layer, mode) in candidates.items():
        policy = config["vlm_depth_reuse"]["towers"][name]
        policy.update(mode=mode, candidate_layers=[layer], eligible_layers=[layer], max_reuse=1,
                      max_bi=1.0, tau_cos=-1.0)
    queries = load_libero_queries(config["models"][model]["request_manifest"], model)[:8]
    return create_adapter(model, config), queries


def replay_without_growth(adapter, query):
    adapter.stage_inputs(query)
    torch.cuda.synchronize()
    allocated = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    adapter.graphs["prefix"].replay()
    torch.cuda.synchronize()
    assert torch.cuda.max_memory_allocated() == allocated
    assert audit_slice_banks(adapter)["derived_banks"] == 0


def assert_floor(adapter, projection, bits):
    slot = adapter.router.slots[f"None/{projection}/0"]
    assert adapter.router.route_bits[slot].item() == bits


@pytest.mark.skipif(os.environ.get("EMBOQUANT_MODEL") != "groot", reason="requires GR00T NGC dependencies")
@torch.inference_mode()
def test_groot_taps_and_injections_stay_live_with_depth_reuse():
    candidates = {"vision": (10, "block"), "language": (9, "ffn"), "vlsa": (2, "ffn")}
    adapter, queries = configured("groot", candidates)
    try:
        assert adapter.anchors == (0, 2)
        assert adapter.reuse.denoising.reuse_steps == {1, 3}
        adapter.calibrate(queries)
        adapter.capture(queries[0])
        adapter.force_all_routes(2)
        replay_without_growth(adapter, queries[0])
        projected = {row["projection"] for row in adapter.graph_dispatch["prefix"]}
        depth_config = adapter.config["vlm_depth_reuse"]
        towers = depth_config["towers"]
        anchor_bits = depth_config["vlm_anchor_min_bits"]
        visual = towers["vision"]["projection_prefix"]
        language = towers["language"]["projection_prefix"]
        vlsa = towers["vlsa"]["projection_prefix"]
        assert f"{visual}.10.attn.qkv.weight" not in projected
        assert f"{language}.9.self_attn.q_proj.weight" in projected
        assert f"{language}.9.mlp.gate_proj.weight" not in projected
        assert f"{vlsa}.2.attn1.to_q.weight" in projected
        assert f"{vlsa}.2.ff.net.0.proj.weight" not in projected
        for prefix, endpoints, attention in (
            (visual, (0, 23), ("attn.qkv", "attn.proj")),
            (language, (0, 15), ("self_attn.q_proj", "self_attn.o_proj")),
        ):
            for i in endpoints:
                projections = [f"{prefix}.{i}.{role}.weight" for role in attention]
                assert set(projections) <= projected
                protected = [name for name in projections if adapter.vlm_depth.precision_floor(name) >= anchor_bits]
                assert protected
                for name in protected:
                    assert_floor(adapter, name, adapter.vlm_depth.precision_floor(name))
        for i in (5, 11, 17):
            ffn = f"{visual}.{i}.mlp.linear_fc1.weight"
            assert ffn in projected
            assert f"{visual}.{i}.attn.proj.weight" in projected
            assert adapter.vlm_depth.precision_floor(ffn) == 2
        vision = visual.removesuffix(".blocks")
        for merge in ("deepstack_merger_list.0", "deepstack_merger_list.1", "deepstack_merger_list.2", "merger"):
            assert_floor(adapter, f"{vision}.{merge}.linear_fc2.weight", 8)
    finally:
        adapter.release_graphs()


@pytest.mark.skipif(os.environ.get("EMBOQUANT_MODEL") != "cogact", reason="requires CogACT NGC dependencies")
@torch.inference_mode()
def test_cogact_depth_replay_matches_serial_and_uses_disjoint_caches():
    candidates = {"dino": (19, "block"), "siglip": (21, "block"), "language": (20, "ffn")}
    adapter, queries = configured("cogact", candidates)
    try:
        adapter.calibrate(queries)
        summary = adapter.vlm_depth.summary()
        for name, (layer, mode) in candidates.items():
            assert summary[name]["layers"][layer]["source_anchor"] == layer - 1
            assert summary[name]["layers"][layer]["mode"] == mode
            assert 0 < summary[name]["cache_bytes"] < 5_000_000
        groups = summary["language"]["layers"][20]["token_groups"]
        assert groups["patch"]["token_count"] == 8 * 256
        assert groups["last_token"]["token_count"] == 8
        assert groups["valid"]["token_count"] >= 8 * 257
        caches = [adapter.vlm_depth.tower(name)._cache for name in candidates]
        ranges = sorted((t.data_ptr(), t.data_ptr() + t.nbytes) for t in caches)
        assert all(end <= begin for (_, end), (begin, _) in zip(ranges, ranges[1:]))
        adapter.dual_vision = False
        serial = []
        for query in (queries[0], queries[-1]):
            adapter.stage_inputs(query)
            adapter._prefix()
            serial.append(adapter.cognition.cpu())
        adapter.dual_vision = True
        adapter.capture(queries[0])
        graph = adapter.graphs["prefix"]
        assert graph.fork_nodes >= 1 and graph.join_nodes >= 1
        assert not torch.equal(*serial)
        for query, expected in zip((queries[0], queries[-1]), serial, strict=True):
            replay_without_growth(adapter, query)
            torch.testing.assert_close(adapter.cognition.cpu(), expected, rtol=0, atol=0)
        adapter.force_all_routes(2)
        replay_without_growth(adapter, queries[0])
        anchor_bits = adapter.config["vlm_depth_reuse"]["vlm_anchor_min_bits"]
        for tower, boundaries in (("dino", (0, 22)), ("siglip", (0, 25))):
            for i in boundaries:
                assert_floor(adapter, f"model.vision_backbone.{tower}_featurizer.blocks.{i}.attn.qkv.weight", anchor_bits)
        for i in (0, 31):
            assert_floor(adapter, f"model.llm_backbone.llm.model.layers.{i}.self_attn.q_proj.weight", anchor_bits)
        for i in (0, 2, 4):
            assert_floor(adapter, f"model.projector.projector.{i}.weight", 8)
    finally:
        adapter.release_graphs()

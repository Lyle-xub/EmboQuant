import os

import numpy as np
import pytest

import emboquant
from emboquant.assets import Assets, resolve_assets_path
from emboquant.models.libero_io import QueryRecord
from emboquant.presets import resolve
from emboquant.sdk import InProcessSession, _adapter_config, _calibration_batch
from emboquant.worker import _pack, _unpack


def _session(config):
    session = InProcessSession.__new__(InProcessSession)
    session._preset = resolve(config)
    session._prompt = "Pick up the block"
    session._aux = None
    session._episode = 1
    session._frame = 0
    session._rng = np.random.default_rng(42)
    return session


@pytest.mark.parametrize(("config", "noise_shape"), [
    ("pi05", (1, 10, 32)), ("groot_n17", (1, 40, 132)), ("cogact", (1, 16, 7)),
    ("smolvla", (1, 50, 32)), ("smovla", (1, 50, 32)),
])
def test_sdk_observation_and_query_record_round_trip(config, noise_shape):
    session = _session(config)
    observation = {
        "image": np.zeros((256, 256, 3), np.uint8),
        "wrist_image": np.zeros((224, 224, 3), np.uint8),
        "state": np.zeros(8),
    }
    noise = np.ones(noise_shape[1:], dtype=np.float32)
    query = session._query(observation, None, None, None, noise)
    assert query.decode_actions
    assert query.front224.shape == query.wrist224.shape == (224, 224, 3)
    assert query.front.shape == query.wrist.shape == (256, 256, 3)
    assert query.instruction == session._prompt
    assert query.noise.shape == noise_shape
    assert session._query(query, None, None, None, None) is query
    copied = _unpack(_pack(query))
    assert isinstance(copied, QueryRecord)
    np.testing.assert_array_equal(copied.noise, query.noise)
    np.testing.assert_array_equal(copied.front224, query.front224)


def test_sdk_gr00t_prepared_inputs_keep_normalized_and_unnormalized_state_separate():
    session = _session("groot")
    state = np.ones((1, 1, 132))
    aux = {"input_ids": np.zeros((1, 149)), "pixel_values": np.zeros((512, 1536))}
    raw = session._query(state, None, aux, None, None)
    decoded = session._query(state, None, aux, np.arange(8), None)
    nested = session._query(state, None, {**aux, "observation": decoded}, None, None)
    assert not raw.decode_actions and decoded.decode_actions
    assert raw.front is None and raw.prepared is not None
    np.testing.assert_array_equal(raw.normalized_state, state.reshape(-1))
    np.testing.assert_array_equal(decoded.state, np.arange(8))
    np.testing.assert_array_equal(nested.state, decoded.state)


def test_sdk_first_observation_calibration_batch_is_deterministic():
    session = _session("pi05")
    observation = {
        "image": np.full((256, 256, 3), 127, dtype=np.uint8),
        "wrist_image": np.full((224, 224, 3), 127, dtype=np.uint8),
        "state": np.arange(8),
    }
    first = session._query(observation, None, None, None, None)
    queries = _calibration_batch((first,))
    assert len(queries) == len({query.id for query in queries}) == 8
    assert queries[0] is first
    for query, repeat in zip(queries[1:], _calibration_batch((first,))[1:], strict=True):
        assert query.instruction == first.instruction
        np.testing.assert_array_equal(query.state, first.state)
        for field in ("front", "wrist", "front224", "wrist224", "noise"):
            value, original = getattr(query, field), getattr(first, field)
            assert value.shape == original.shape and value.dtype == original.dtype
            np.testing.assert_array_equal(value, getattr(repeat, field))
        assert not np.array_equal(query.noise, first.noise)


@pytest.mark.parametrize(("config", "field", "marker", "relative_path"), [
    ("pi05", "tokenizer", "tokenizer.model", "tokenizer.model"),
    ("pi05", "tokenizer", "../paligemma_tokenizer.model", "../paligemma_tokenizer.model"),
    ("groot_n17", "processor", "processor_config.json", "."),
    ("cogact", "tokenizer", "tokenizer/tokenizer_config.json", "tokenizer"),
    ("cogact", "tokenizer", "tokenizer_config.json", "."),
])
def test_sdk_discovers_checkpoint_companions(config, field, marker, relative_path, tmp_path):
    preset = resolve(config)
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    marker = checkpoint / marker
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.touch()
    override = {"models": {config: {"checkpoint": str(checkpoint)}}}
    effective = _adapter_config(preset, Assets.empty(), None, override, None)
    options = effective["models"][preset.model]
    assert options["checkpoint"] == str(checkpoint)
    assert options[field] == str((checkpoint / relative_path).resolve())
    assert options.get("request_manifest") is None


def test_sdk_thor_e_d1_without_assets(monkeypatch, tmp_path):
    checkpoint = os.environ.get("EMBOQUANT_SDK_CHECKPOINT")
    if not checkpoint:
        pytest.skip("set EMBOQUANT_SDK_CHECKPOINT in the model's Thor container")
    monkeypatch.delenv("EMBOQUANT_ASSETS", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))

    import torch

    from emboquant.graph_runtime import FlatGraphRunner
    from emboquant.model_config import load_model_config
    from emboquant.models.libero_io import NOISE_SHAPES

    preset = resolve(os.environ["EMBOQUANT_MODEL"], mode="E-D1")
    assert torch.cuda.is_available()
    assert resolve_assets_path(hardware=preset.hardware) is None
    replayed = []
    replay = FlatGraphRunner.replay

    def record_replay(graph):
        replayed.append(id(graph))
        return replay(graph)

    monkeypatch.setattr(FlatGraphRunner, "replay", record_replay)
    rng = np.random.default_rng(42)
    observation = {
        "image": rng.integers(0, 256, (256, 256, 3), dtype=np.uint8),
        "wrist_image": rng.integers(0, 256, (256, 256, 3), dtype=np.uint8),
        "state": np.zeros(8, dtype=np.float32),
        "initial_noise": rng.standard_normal(NOISE_SHAPES[preset.model], dtype=np.float32),
    }
    floors = (load_model_config(preset.model_config, preset.model)["router"]["slot_min_bits"]
              if preset.model == "smolvla" else None)
    router = emboquant.RMSCrestRouter(slot_min_bits=floors)
    with emboquant.load_model(
        checkpoint,
        config=preset.config,
        mode=preset.name,
        tokenizer=os.environ.get("EMBOQUANT_SDK_TOKENIZER") or None,
        processor=os.environ.get("EMBOQUANT_SDK_PROCESSOR") or None,
        router=router,
    ) as model:
        adapter = model._policy()
        assert adapter.model_config.get("request_manifest") is None
        assert adapter.vlm_depth is not None
        assert adapter.router is None
        assert not adapter.graphs

        model.set_prompt("Put the mug in the microwave.")
        first = model.infer(observation)
        horizon = {"pi05": 10, "groot": 16, "cogact": 16, "smolvla": 50}[preset.model]
        assert first.shape == (horizon, 7)
        assert np.isfinite(first).all()
        assert adapter.router.policy is router
        graphs = {stage: id(graph) for stage, graph in adapter.graphs.items()}
        assert all(graph.node_count > 0 for graph in adapter.graphs.values())
        assert replayed == [graphs["prefix"], graphs["D1"]]

        replayed.clear()
        next_observation = {**observation, "image": np.bitwise_not(observation["image"])}
        second = model.infer(next_observation)
        assert second.shape == first.shape and np.isfinite(second).all()
        assert replayed == [graphs["prefix"], graphs["D1"]]
        assert model.audit_slice_banks()["derived_copies"] == 0

        model.set_router(emboquant.FixedBitRouter(4, slot_min_bits=floors) if floors else "w4")
        replayed.clear()
        third = model.infer(next_observation)
        assert third.shape == first.shape and np.isfinite(third).all()
        assert replayed == [graphs["prefix"], graphs["D1"]]
        assert graphs == {stage: id(graph) for stage, graph in adapter.graphs.items()}
        histogram = model.route_summary()["histogram"]
        assert 0 < histogram["W4"] == sum(histogram.values()) - int(bool(floors))
        if floors:
            assert histogram["W8"] == 1
            model.verify_minimum_route_bits(4)
        assert model.audit_slice_banks()["derived_copies"] == 0

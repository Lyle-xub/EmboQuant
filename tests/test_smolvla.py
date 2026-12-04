import os
from pathlib import Path

import numpy as np
import pytest

from emboquant import load_model
from emboquant.assets import Assets
from emboquant.cli import _run
from emboquant.model_config import load_model_config
from emboquant.models.libero_io import NOISE_SHAPES
from emboquant.presets import available, resolve
from emboquant.sdk import _adapter_config


@pytest.mark.parametrize("mode", ("A", "B", "D2", "D1", "D1-CL", "E-D2", "E-D1", "E-D1-CL"))
def test_smolvla_presets_and_alias(mode):
    preset = resolve("smolvla", mode=mode)
    assert resolve("smovla", mode=mode) == preset
    assert preset.model == "smolvla" and preset.num_views == 2
    assert preset in available(config="smovla")["smolvla"]
    if preset.backend == "emboquant":
        assert preset.model_config.name == ("smolvla_thor_E.json" if mode.startswith("E-") else "smolvla_thor.json")


def test_smolvla_tuned_config():
    preset = resolve("smovla", mode="E-D1")
    config = load_model_config(preset.model_config, preset.model)
    assert config["slice"]["strict_single_bank"]
    assert not config["slice"]["allow_derived_weight_cache"]
    assert config["slice"]["weight_clip_ratio"] == 1.0
    assert config["runtime"]["use_flat_cuda_graph"]
    assert config["vram_ceilings_bytes"]["smolvla"] > 0
    assert Path(config["kernel_tuning"]).name == "shape_kernels_thor.json"
    floors = config["router"]["slot_min_bits"]
    assert floors["*"] == 4
    assert floors["model.vlm_with_expert.vlm.model.connector.modality_projection.proj.weight"] == 8
    reuse = config["reuse"]["denoising_sublayer_reuse"]
    assert reuse["default_anchor_steps_10"][0] == 0
    towers = config["vlm_depth_reuse"]["towers"]
    assert {name: tower["layers"] for name, tower in towers.items()} == {"siglip": 12, "smollm2": 16}
    with pytest.raises(ValueError, match="Unknown mode"):
        resolve("smovla", mode="C")


def test_smolvla_profiled_activation_kernels():
    from emboquant.tuner import ShapeKernelTuner

    preset = resolve("smolvla")
    config = load_model_config(preset.model_config, preset.model)
    profile = config["kernel_tuning"]
    tuner = ShapeKernelTuner.load(profile, model_tuning=True, prefer_a8=config["tuning"]["prefer_a8"])
    vision_shape = (2048, 2304, 768)
    expert_shape = (50, 1600, 720)
    assert tuner.table["2048x2304x768"] and tuner.table["50x1600x720"]
    assert tuner.choose(vision_shape).engine == "accurate_tc"
    assert tuner.choose(expert_shape).engine == "quad_transposed"
    default_tuner = ShapeKernelTuner.load(profile, model_tuning=True)
    assert default_tuner.choose(vision_shape).producer_options()["fp4"]


def test_smolvla_discovers_sibling_companion(tmp_path):
    checkpoint = tmp_path / "smolvla"
    checkpoint.mkdir()
    companion = tmp_path / "smolvlm"
    companion.mkdir()
    for name in ("tokenizer_config.json", "processor_config.json"):
        (companion / name).touch()
    preset = resolve("smovla")
    config = _adapter_config(preset, Assets.empty(), checkpoint, None, None)
    paths = config["models"]["smolvla"]
    assert paths["checkpoint"] == str(checkpoint)
    assert paths["tokenizer"] == paths["processor"] == str(companion)


def test_smolvla_processor_can_supply_tokenizer(tmp_path):
    checkpoint = tmp_path / "smolvla"
    checkpoint.mkdir()
    companion = tmp_path / "companion"
    companion.mkdir()
    (companion / "tokenizer_config.json").touch()
    preset = resolve("smovla")
    config = _adapter_config(preset, Assets.empty(), checkpoint, None, None, processor=companion)
    paths = config["models"]["smolvla"]
    assert paths["tokenizer"] == paths["processor"] == str(companion)


def test_smolvla_stages_builtin_native_reference(tmp_path, monkeypatch):
    checkpoint = tmp_path / "smolvla"
    checkpoint.mkdir()
    manifest = tmp_path / "manifest.json"
    manifest.touch()
    monkeypatch.setenv("EMBOQUANT_ASSETS", "")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    assert _run("thor", "smovla", "A", checkpoint=checkpoint, requests=manifest,
                output=tmp_path / "stage", stage_only=True) == 0


@pytest.mark.parametrize("mode", ("prefix", "self", "cross"))
def test_smolvla_fused_attention(mode):
    import torch

    if not torch.cuda.is_available():
        pytest.skip("requires Thor CUDA kernels")

    from emboquant.attention import smolvla_attention_into
    from emboquant._runtime import runtime
    from emboquant.models.smolvla_adapter import SmolVLAAdapter

    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(7)
    rows = 177 if mode == "prefix" else 50
    packed = torch.randn((rows, 1600), device=device, generator=generator, dtype=torch.bfloat16)
    q, k, v = packed.split((960, 320, 320), dim=1)
    cache = torch.randn((2, 227, 5, 64), device=device, generator=generator, dtype=torch.bfloat16)
    expected_k, expected_v = cache.clone().unbind(0)
    keys, values = cache.unbind(0)
    valid = torch.ones(177, device=device, dtype=torch.bool)
    valid[134:155] = False
    valid[171:176] = False
    angles = torch.arange(227, device=device)[:, None] / 10000 ** (
        torch.arange(32, device=device, dtype=torch.float32) / 32
    )
    cos, sin = angles.cos(), angles.sin()
    local = torch.arange(rows, device=device)
    if mode == "prefix":
        position = valid.cumsum(0) - 1
        mask = valid[:, None] & valid[None, :]
        mask[:-1, -1] = False
        start, end = 0, rows
    elif mode == "self":
        position = valid.sum() + local
        mask = torch.cat((valid.expand(rows, -1), local[:, None] >= local[None, :]), dim=-1)
        start, end = 177, 227
    else:
        position = local
        mask, end = valid.expand(rows, -1), 177

    rotate = SmolVLAAdapter._rotate
    cq, sq = cos[position], sin[position]
    query = rotate(q.view(rows, 15, 64), cq, sq)
    if mode != "cross":
        expected_k[start:end] = rotate(k.view(rows, 5, 64), cq, sq)
        expected_v[start:end] = v.view(rows, 5, 64)
    fallback = SmolVLAAdapter._attend(query, expected_k[:end], expected_v[:end], mask)
    kh, vh = (x[:end].transpose(0, 1).repeat_interleave(3, dim=0) for x in (expected_k, expected_v))
    scores = query.transpose(0, 1).float() @ kh.transpose(1, 2).float()
    probs = (scores * 0.125).masked_fill(~mask, torch.finfo(torch.float32).min).softmax(-1)
    eager = (probs.to(vh.dtype) @ vh).transpose(0, 1).reshape(rows, 960)
    live_rows = mask.any(dim=-1)
    out = torch.empty_like(q, memory_format=torch.contiguous_format)
    if mode == "prefix":
        smolvla_attention_into((q, k, v), cq, sq, None, keys, values, out, mode="prefix_rope")
        torch.testing.assert_close(out.view_as(query), query, atol=0, rtol=0)
        torch.testing.assert_close(keys, expected_k, atol=0, rtol=0)
        torch.testing.assert_close(values, expected_v, atol=0, rtol=0)
        if hasattr(runtime(), "ms_smolvla_prefix_rope_expand"):
            padded_valid = valid.clone()
            padded_valid[:3] = False
            padded_position = padded_valid.cumsum(0) - 1
            padded_cos, padded_sin = cos[padded_position], sin[padded_position]
            padded_mask = mask & padded_valid[:, None] & padded_valid[None, :]
            padded_q = rotate(q.view(rows, 15, 64), padded_cos, padded_sin)
            padded_k = rotate(k.view(rows, 5, 64), padded_cos, padded_sin)
            raw_v = v.view(rows, 5, 64)
            expanded = torch.empty((2, 15, 177, 64), device=device, dtype=torch.bfloat16).unbind(0)
            smolvla_attention_into((q, k, v), padded_cos, padded_sin, None, keys, values, out,
                                   mode="prefix_rope", expanded_kv=expanded)
            expected_expanded = tuple(t.transpose(0, 1).repeat_interleave(3, dim=0) for t in (padded_k, raw_v))
            torch.testing.assert_close(expanded, expected_expanded, atol=0, rtol=0)
            torch.testing.assert_close(out.view_as(padded_q), padded_q, atol=0, rtol=0)
            torch.testing.assert_close(keys[:rows], padded_k, atol=0, rtol=0)
            torch.testing.assert_close(values[:rows], raw_v, atol=0, rtol=0)
            expected = SmolVLAAdapter._attend(padded_q, padded_k, raw_v, padded_mask)
            actual = SmolVLAAdapter._attend(out.view_as(padded_q), *expanded, padded_mask, expanded=True)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            assert actual[~padded_valid].count_nonzero() == 0
    smolvla_attention_into(q if mode == "cross" else (q, k, v), cos, sin, valid, keys, values, out, mode=mode)
    torch.testing.assert_close(keys, expected_k, atol=0, rtol=0)
    torch.testing.assert_close(values, expected_v, atol=0, rtol=0)
    torch.testing.assert_close(out, fallback, atol=4e-3, rtol=2e-2)
    torch.testing.assert_close(out[live_rows], eager[live_rows], atol=5e-4, rtol=8e-3)
    assert out[~live_rows].count_nonzero() == 0


@pytest.mark.parametrize(("engine", "rows", "width"), [
    ("accurate_tc", 177, 960),
    ("quad_transposed", 50, 720),
])
def test_smolvla_bf16_residual_epilogue(engine, rows, width):
    import torch

    from emboquant import ComputeConfig, gemm_into, pack_weight, prepare_gemm
    from emboquant.producer import prepare_producer, produce_into
    from emboquant.tuner import KernelChoice

    if not torch.cuda.is_available():
        pytest.skip("requires Thor CUDA kernels")
    generator = torch.Generator(device="cuda").manual_seed(7)
    options = dict(device="cuda", dtype=torch.bfloat16, generator=generator)
    x = torch.randn(rows, 960, **options)
    weight = torch.randn(width, 960, **options)
    bias = torch.randn(width, **options)
    residual = torch.randn(rows, width, **options)
    bank = pack_weight(weight.cpu())
    producer = produce_into(prepare_producer(x, **KernelChoice(engine).producer_options()))
    producer.route.fill_(8)
    plan = prepare_gemm(producer, bank, bias=bias, compute=ComputeConfig(engine))
    expected = gemm_into(plan) + residual
    fused = prepare_gemm(producer, bank, bias=bias, residual=residual, out=residual,
                         round_residual=True, compute=ComputeConfig(engine))
    torch.testing.assert_close(gemm_into(fused), expected, atol=0, rtol=0)


def test_smolvla_thor_sdk_smoke(tmp_path, monkeypatch):
    checkpoint = os.environ.get("EMBOQUANT_SMOLVLA_CHECKPOINT")
    if not checkpoint:
        pytest.skip("set EMBOQUANT_SMOLVLA_CHECKPOINT and optionally EMBOQUANT_SMOLVLA_TOKENIZER on Thor")

    import torch

    assert torch.cuda.is_available()
    monkeypatch.setenv("EMBOQUANT_ASSETS", "")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    rng = np.random.default_rng(42)
    observation = {
        "observation.images.camera1": rng.integers(0, 256, (256, 256, 3), dtype=np.uint8),
        "observation.images.camera2": rng.integers(0, 256, (256, 256, 3), dtype=np.uint8),
        "observation.state": np.zeros(8, dtype=np.float32),
        "task": "Put the mug in the microwave.",
        "initial_noise": rng.standard_normal(NOISE_SHAPES["smolvla"], dtype=np.float32),
    }
    with load_model(checkpoint, config="smovla", mode="D2", in_process=True,
                    tokenizer=os.environ.get("EMBOQUANT_SMOLVLA_TOKENIZER") or None) as policy:
        action = policy.predict(observation)
        assert action.shape == (50, 7) and np.isfinite(action).all()
        assert {"prefix", "D2"} <= policy._policy().graphs.keys()
        assert policy.audit_slice_banks()["derived_copies"] == 0
        policy.verify_minimum_route_bits(4)
        assert policy.route_summary()["histogram"]["W2"] == 0

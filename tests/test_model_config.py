import json
from pathlib import Path

import pytest
import torch

from emboquant.model_config import load_model_config
from emboquant.router import calibration_thresholds


CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_recursive_overrides_and_profile_paths(tmp_path):
    base = tmp_path / "base.json"
    base.write_text(json.dumps({"router": {"quantiles": [0.2, 0.4, 0.8], "floor": 4},
                                "kernel_tuning": "measured.json"}))
    sub = tmp_path / "sub"
    sub.mkdir()
    child = sub / "pi05.json"
    child.write_text(json.dumps({"extends": "../base.json", "model": "pi05",
                                 "router": {"quantiles": [0.4, 0.7, 0.9]}}))
    resolved = load_model_config(child, "pi05")
    assert resolved["kernel_tuning"] == str(tmp_path / "measured.json")
    assert resolved["router"] == {"quantiles": [.4, .7, .9], "floor": 4}
    with pytest.raises(ValueError, match="cannot be used"):
        load_model_config(child, "groot")
    base.write_text(json.dumps({"extends": "sub/pi05.json"}))
    with pytest.raises(ValueError, match="cyclic"):
        load_model_config(child)


@pytest.mark.parametrize("model", ["pi05", "groot", "cogact", "smolvla"])
def test_tuned_model_inherits_guardrails(model):
    base = load_model_config(CONFIGS / "base_thor.json")
    cfg = load_model_config(CONFIGS / f"{model}_thor.json", model)
    assert cfg["vram_ceilings_bytes"] == base["vram_ceilings_bytes"]
    assert {key: cfg["slice"][key] for key in base["slice"]} == base["slice"]
    assert "tuning" not in base and "kernel_tuning" not in base
    assert Path(cfg["kernel_tuning"]).name == "shape_kernels_thor.json"
    assert cfg["reuse"]["action_boundary_reuse"]["angle_threshold_deg"] == 2.0


def test_family_quantiles_pool_matching_projection_roles_only():
    values = torch.arange(24, dtype=torch.float32).reshape(3, 8)
    q = torch.tensor([.25, .6, .9])
    names = ("0/vision.layers.0.qkv/0", "1/vision.layers.1.qkv/0", "0/action.layers.0.qkv/0")
    thresholds = calibration_thresholds(names, values, q, "family_quantiles")
    torch.testing.assert_close(thresholds[0], torch.quantile(values[:2], q))
    torch.testing.assert_close(thresholds[0], thresholds[1])
    torch.testing.assert_close(thresholds[2], torch.quantile(values[2], q))


def test_family_quantile_override_applies_only_to_exact_family():
    values = torch.arange(24, dtype=torch.float32).reshape(3, 8)
    q = torch.tensor([.25, .6, .9])
    names = ("None/prefix.layers.0.proj/0", "None/prefix.layers.1.proj/0",
             "None/prefix.layers.0.proj/down/0")
    overrides = {"prefix.layers.*.proj": [.75, .85, .95]}
    thresholds = calibration_thresholds(names, values, q, "family_quantiles", overrides)
    torch.testing.assert_close(thresholds[0], torch.quantile(values[:2], torch.tensor([.75, .85, .95])))
    torch.testing.assert_close(thresholds[0], thresholds[1])
    torch.testing.assert_close(thresholds[2], torch.quantile(values[2], q))
    with pytest.raises(ValueError, match="unknown projection families"):
        calibration_thresholds(names, values, q, "family_quantiles", {"proj": [.1, .2, .3]})


def test_measured_action_role_can_retain_a8():
    from emboquant.tuner import KernelChoice, ShapeKernelTuner
    a4 = KernelChoice("register_stream_e0m3", 1)
    a8 = KernelChoice("quad_transposed_prefetch", 1)
    tuner = ShapeKernelTuner({"41x1536x6144": [vars(a4), vars(a8)]}, model_tuning=True)
    shape = (41, 1536, 6144)
    assert tuner.choose(shape) == a4
    assert tuner.choose(shape, activation_layout="int8_quad") == a8

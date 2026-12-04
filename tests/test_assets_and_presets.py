import json

import pytest

from emboquant.assets import Assets, resolve_assets_path
from emboquant.model_config import load_model_config
from emboquant.presets import resolve


def test_missing_asset_profile_is_optional(tmp_path, monkeypatch):
    monkeypatch.setenv("EMBOQUANT_ASSETS", "")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))

    assert resolve_assets_path() is None
    with pytest.raises(FileNotFoundError, match="EMBOQUANT_ASSETS"):
        resolve_assets_path(required=True)
    with pytest.raises(FileNotFoundError):
        resolve_assets_path(tmp_path / "missing.json")

    profile = Assets.empty(model="groot_n17")
    assert profile.file is None
    assert profile.path("checkpoint", required=False) is None
    assert profile.paths("python_paths") == []
    with profile.gpu_guard(), profile.stage_for_launch() as staged:
        assert staged is None


def test_asset_precedence_and_legacy_model_alias(tmp_path, monkeypatch):
    monkeypatch.delenv("EMBOQUANT_ASSETS", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    legacy = tmp_path / "qmq" / "thor.json"
    legacy.parent.mkdir()
    tokenizer = legacy.parent / "tokenizer"
    tokenizer.touch()
    legacy.write_text(json.dumps({
        "env": {"TOKENIZERS_PARALLELISM": "false"},
        "models": {"groot_n17": {"tokenizer": "tokenizer",
                                "native_reference": {"request_manifest": "../manifest.json"}}},
    }))
    assert resolve_assets_path() == legacy
    profile = Assets.load(legacy, model="groot")
    assert profile.path("tokenizer") == tokenizer
    assert profile.environment()["TOKENIZERS_PARALLELISM"] == "false"
    manifest = tmp_path / "manifest.json"
    manifest.touch()
    assert profile.section("native_reference").path("request_manifest") == manifest
    current = tmp_path / "emboquant" / "thor.json"
    current.parent.mkdir()
    current.touch()
    assert resolve_assets_path() == current
    monkeypatch.setenv("EMBOQUANT_ASSETS", str(legacy))
    assert resolve_assets_path() == legacy
    assert resolve_assets_path(current) == current


def test_presets_and_router_overlay(tmp_path):
    base = tmp_path / "base.json"
    base.write_text(json.dumps({"router": {"type": "rms_crest", "crest_weight": 0.3},
                                "ditpa": {"multimodal_prefix_reuse": True}}))
    overlay = tmp_path / "overlay.json"
    overlay.write_text(json.dumps({"extends": "base.json", "router": {"type": "schedule",
                                                                   "schedule": "schedule.json"}}))
    cfg = load_model_config(overlay)
    assert cfg["reuse"] == {"multimodal_prefix_reuse": True}
    assert cfg["router"] == {"type": "schedule", "schedule": str(tmp_path / "schedule.json")}
    assert resolve("groot").name == "D2"
    assert resolve("groot", mode="e-d1-cl").config == "groot_n17"
    assert resolve("groot", mode="E-D1").model_config.name == "groot_thor_E.json"
    with pytest.raises(ValueError, match="Unknown mode"):
        resolve("cogact", mode="C")

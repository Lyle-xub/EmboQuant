"""Load repo configs and external model assets in the Thor test environment."""

from dataclasses import replace

import pytest

from emboquant.assets import Assets, resolve_assets_path
from emboquant.model_config import CONFIGS
from emboquant.presets import resolve
from emboquant.sdk import _adapter_config


def model_assets(model):
    preset = resolve(model)
    profile_path = resolve_assets_path(hardware=preset.hardware)
    if profile_path is None:
        pytest.skip("the archived model fixtures require a checkpoint and request manifest")
    return Assets.load(profile_path, model=preset.config)


def adapter_config(model, *, mode="D2", unified=False):
    preset = resolve(model, mode=mode)
    if unified:
        preset = replace(preset, model_config=CONFIGS / "base_thor.json")
    return _adapter_config(preset, model_assets(model), None, None, None)

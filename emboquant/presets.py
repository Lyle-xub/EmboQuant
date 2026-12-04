"""Public model and execution presets shared by the SDK and CLI."""

from dataclasses import dataclass
import json
from pathlib import Path

from .model_config import CONFIGS


_DATA = json.loads((CONFIGS / "presets.json").read_text())
MODELS = _DATA["models"]
HARDWARE = tuple(_DATA["hardware"])


@dataclass(frozen=True)
class Preset:
    name: str
    backend: str
    model: str
    config: str
    hardware: str
    model_config: Path | None
    adapter_mode: str | None
    num_views: int


def canonical_model(config):
    for name, options in MODELS.items():
        if config == name or config in options.get("aliases", ()):
            return name
    raise ValueError(f"Unknown model {config!r}. Choose {', '.join(MODELS)}.")


def resolve(config, hardware="thor", mode=None):
    config = canonical_model(config)
    if hardware not in HARDWARE:
        raise ValueError(f"Unknown platform {hardware!r}. Choose {', '.join(HARDWARE)}.")
    settings = _DATA["hardware"][hardware]
    models = MODELS[config]
    if mode is not None and not isinstance(mode, str):
        raise ValueError("mode must be a string")
    name = mode.upper() if mode is not None else settings["default"]
    modes = {key: value for key, value in settings["modes"].items()
             if config in value.get("models", MODELS)}
    if name not in modes:
        raise ValueError(f"Unknown mode {name!r} for {config}/{hardware}. Choose {', '.join(modes)}.")
    selected = modes[name]
    model_config = None
    if selected["backend"] == "emboquant":
        suffix = "_E" if selected.get("depth_reuse") else ""
        model_config = CONFIGS / f"{models['adapter']}_{hardware}{suffix}.json"
    return Preset(name, selected["backend"], models["adapter"], config, hardware,
                  model_config, selected.get("adapter_mode"), models["views"])


def available(hardware="thor", config=None):
    configs = (canonical_model(config),) if config is not None else MODELS
    return {name: [resolve(name, hardware, mode) for mode, value in _DATA["hardware"][hardware]["modes"].items()
                   if name in value.get("models", MODELS)] for name in configs}

"""Public comparison modes shared by the Python API and CLI."""

from dataclasses import dataclass
import json
from pathlib import Path


MODELS = {"pi05": "pi05", "groot_n17": "groot", "cogact": "cogact"}
MODEL_IDS = {short: config for config, short in MODELS.items()}
HARDWARE = {"rtx_sm120": "5090", "thor": "thor"}
VIEWS = {"pi05": 2, "groot_n17": 2, "cogact": 1}


@dataclass(frozen=True)
class Preset:
    name: str
    arm: str
    backend: str
    models: tuple[str, ...]


_CONFIG = json.loads(Path(__file__).with_name("presets.json").read_bytes())
PRESETS = {
    hardware: tuple(
        Preset(name, options.get("arm", name), options["backend"], tuple(options.get("models", MODELS)))
        for name, options in {**_CONFIG["references"], **settings["modes"]}.items()
    )
    for hardware, settings in _CONFIG["hardware"].items()
}


def supported(config, preset):
    return config in preset.models


def resolve(config, hardware, mode=None):
    if config not in MODELS or hardware not in HARDWARE:
        raise ValueError(f"Unknown QMQ model or hardware: {config!r}, {hardware!r}")
    if mode is not None and not isinstance(mode, str):
        raise ValueError("mode must be a string")
    name = mode.upper() if mode is not None else _CONFIG["hardware"][hardware]["default"]
    for preset in PRESETS[hardware]:
        if preset.name == name:
            if not supported(config, preset):
                raise ValueError("Upstream FlashRT does not provide a CogACT 16-bit reference")
            return preset
    allowed = ", ".join(preset.name for preset in PRESETS[hardware] if supported(config, preset))
    raise ValueError(f"Unknown mode {name!r} for {hardware}. Choose {allowed}.")

"""Resolve model configuration overlays relative to the declaring JSON file."""

import json
import os
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path


_CHECKOUT_CONFIGS = Path(__file__).resolve().parents[1] / "configs"
CONFIGS = _CHECKOUT_CONFIGS if (_CHECKOUT_CONFIGS / "base_thor.json").is_file() else Path(__file__).with_name("_configs")
MODEL_PATHS = frozenset({
    "checkpoint", "tokenizer", "processor", "request_manifest", "groot_source", "groot_backbone", "python",
    "script", "xubo_root", "graph_source", "upstream", "flashrt", "session_loader",
})


def _merge(parent, child):
    merged = dict(parent)
    for key, value in child.items():
        defaults = parent.get(key)
        if isinstance(value, dict) and isinstance(defaults, dict) and not (
            key == "router" and _router_type(value, defaults) != _router_type(defaults, {})
        ):
            merged[key] = _merge(defaults, value)
        else:
            merged[key] = deepcopy(value)
    return merged


def _router_type(router, defaults):
    kind = router.get("type", defaults.get("type", "rms_crest"))
    return "rms_crest" if kind in ("default", "quantile") else kind


def _resolve_model_paths(config, directory):
    def absolute(value):
        return os.path.abspath(directory / Path(value).expanduser())

    paths = {key: absolute(config[key]) for key in MODEL_PATHS & config.keys() if config[key] is not None}
    if (python_paths := config.get("python_paths")) is not None:
        paths["python_paths"] = [absolute(value) for value in python_paths]
    return {**config, **paths}


def load_model_config(source, model=None):
    def resolve(value, directory, chain):
        if isinstance(value, Mapping):
            model_directory = Path.cwd()
            data = _resolve_model_paths(value, model_directory)
        else:
            path = (directory / value).resolve()
            if path in chain:
                raise ValueError(f"cyclic config inheritance at {path}")
            chain = (*chain, path)
            directory = model_directory = path.parent
            data = _resolve_model_paths(json.loads(path.read_text()), model_directory)
        if "models" in data:
            data["models"] = {name: _resolve_model_paths(options, model_directory)
                              for name, options in data["models"].items()}
        legacy_reuse = data.pop("ditpa", None)
        if legacy_reuse is not None and "reuse" not in data:
            data["reuse"] = legacy_reuse
        parent = data.pop("extends", None)
        if "kernel_tuning" in data:
            data["kernel_tuning"] = str((directory / data["kernel_tuning"]).resolve())
        router = data.get("router")
        if isinstance(router, dict) and isinstance(router.get("schedule"), str):
            data["router"] = {**router, "schedule": str((directory / router["schedule"]).resolve())}
        base = resolve(parent, directory, chain) if parent is not None else {}
        return _merge(base, data)

    result = resolve(source, CONFIGS if isinstance(source, Mapping) else Path.cwd(), ())
    if model is not None and result.get("model", model) != model:
        raise ValueError(f"{result['model']} config cannot be used with {model}")
    return result

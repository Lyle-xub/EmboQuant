"""Unified LIBERO adapters. Model tokenizer dependencies load in their own container."""

from importlib import import_module

from pathlib import Path

from ..presets import MODELS, canonical_model
from .libero_io import load_libero_queries, QueryRecord, QueryResult

ROOT = Path(__file__).resolve().parents[2]
_CLASSES = {"pi05": "Pi05Adapter", "groot": "GrootAdapter", "cogact": "CogACTAdapter",
            "smolvla": "SmolVLAAdapter"}
__all__ = ["EmboQuantModelAdapter", *_CLASSES.values(), "create_adapter", "load_libero_queries",
           "QueryRecord", "QueryResult"]


def __getattr__(name):
    if name == "EmboQuantModelAdapter":
        from .base_adapter import EmboQuantModelAdapter

        return EmboQuantModelAdapter
    for model, cls in _CLASSES.items():
        if name == cls:
            return getattr(import_module(f".{model}_adapter", __name__), cls)
    raise AttributeError(name)


def create_adapter(model, config=ROOT / "configs/base_thor.json", *, device="cuda"):
    if model not in _CLASSES:
        model = MODELS[canonical_model(model)]["adapter"]
    return __getattr__(_CLASSES[model])(config, device=device)

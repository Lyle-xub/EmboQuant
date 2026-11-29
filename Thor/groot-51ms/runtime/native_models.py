"""Load GR00T N1.7 LIBERO with its local Cosmos processor and checkpoint."""

from contextlib import contextmanager
import importlib
import importlib.machinery
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np


LIBERO_STATE_NAMES = ("x", "y", "z", "roll", "pitch", "yaw", "gripper")


def groot_observation(sample, language_key):
    return {
        "video": {"image": sample.front[None, None], "wrist_image": sample.wrist[None, None]},
        "state": {
            name: sample.state[i:i + 1 if i < 6 else 8][None, None]
            for i, name in enumerate(LIBERO_STATE_NAMES)
        },
        "language": {language_key: [[sample.instruction]]},
    }


def groot_actions(values):
    return np.concatenate([values[name] for name in LIBERO_STATE_NAMES], axis=-1)[0]


def register_inference():
    gr00t = importlib.import_module("gr00t")
    if "gr00t.model" not in sys.modules:
        # Register inference modules without importing the upstream training pipeline.
        name = "gr00t.model"
        scope = ModuleType(name)
        scope.__path__ = [str(Path(path) / "model") for path in gr00t.__path__]
        scope.__package__ = name
        scope.__spec__ = importlib.machinery.ModuleSpec(name, loader=None, is_package=True)
        sys.modules[name] = scope
    importlib.import_module("gr00t.model.gr00t_n1d7.gr00t_n1d7")
    importlib.import_module("gr00t.model.gr00t_n1d7.processing_gr00t_n1d7")


@contextmanager
def checkpoint_backbone(processor):
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration, Qwen3VLProcessor

    read_processor = Qwen3VLProcessor.from_pretrained
    cosmos = "nvidia/Cosmos-Reason2-2B"

    def from_config(name, **kwargs):
        if name != cosmos:
            raise ValueError(f"Unexpected GR00T backbone: {name}")
        config = Qwen3VLConfig.from_pretrained(processor, local_files_only=True)
        opts = {k: v for k, v in kwargs.items() if k in ("attn_implementation", "dtype", "torch_dtype")}
        return Qwen3VLForConditionalGeneration._from_config(config, **opts)

    def from_processor(name, **kwargs):
        if name != cosmos:
            raise ValueError(f"Unexpected GR00T processor: {name}")
        return read_processor(processor, local_files_only=True)

    with (
        patch.object(Qwen3VLForConditionalGeneration, "from_pretrained", side_effect=from_config),
        patch.object(Qwen3VLProcessor, "from_pretrained", side_effect=from_processor),
    ):
        yield


def load_groot(checkpoint, processor, observations):
    register_inference()
    from gr00t.policy.gr00t_policy import Gr00tPolicy
    from transformers import AutoModel

    load = AutoModel.from_pretrained

    def checked_weights(*args, **kwargs):
        model, details = load(*args, output_loading_info=True, **kwargs)
        if problems := {key: value for key, value in details.items() if value}:
            raise ValueError(f"Incomplete GR00T checkpoint mapping: {problems}")
        return model

    with checkpoint_backbone(processor), patch.object(AutoModel, "from_pretrained", side_effect=checked_weights):
        owner = Gr00tPolicy("LIBERO_PANDA", str(checkpoint), device="cuda:0")
    owner.model.backbone._reset_rotary_inv_freq()
    head = owner.model.action_head
    if (head.config.action_horizon, head.action_dim, head.num_inference_timesteps) != (40, 132, 4):
        raise ValueError("Unexpected LIBERO action-head configuration")
    cfg = owner.get_modality_config()
    if (
        owner.embodiment_tag.value != "libero_sim"
        or tuple(cfg["video"].modality_keys) != ("image", "wrist_image")
        or tuple(cfg["video"].delta_indices) != (0,)
        or tuple(cfg["state"].modality_keys) != LIBERO_STATE_NAMES
        or tuple(cfg["state"].delta_indices) != (0,)
        or tuple(cfg["action"].modality_keys) != LIBERO_STATE_NAMES
        or list(cfg["action"].delta_indices) != list(range(16))
    ):
        raise ValueError("LIBERO camera, state or action contract changed")
    return SimpleNamespace(core=owner.model, owner=owner, queries=observations)

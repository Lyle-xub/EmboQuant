"""Native CogACT-LIBERO policy entry for a raw LIBERO observation."""

from hashlib import file_digest
import json
import os
from pathlib import Path
import sys
from threading import Lock
from types import SimpleNamespace
from unittest.mock import patch


CONFIG_PATH = Path(__file__).with_name("libero-profile.json")
BUILD_LOCK = Lock()


def read_profile(path=CONFIG_PATH):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def validate_session_checkpoint(checkpoint):
    path = Path(checkpoint).resolve(strict=True)
    bundle = Path(os.environ["QMQ_COGACT_LIBERO_BUNDLE"]).resolve(strict=True)
    expected = (bundle / read_profile()["model"]["checkpoint"]).resolve(strict=True)
    if path not in (bundle, expected):
        raise ValueError("CogACT-LIBERO uses the checkpoint in its configured publisher bundle")


def _sha(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def _bundle(profile):
    spec = profile["model"]
    root = Path(spec["directory"])
    checkpoint = root / spec["checkpoint"]
    tokenizer = root / spec["tokenizer"]
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Expected the pinned CogACT-LIBERO checkpoint at {checkpoint}")
    manifest = root / "SHA256SUMS"
    if _sha(manifest) != spec["manifest_sha256"]:
        raise ValueError("Expected the pinned publisher checksum manifest")
    hashes = {name: checksum for checksum, name in (line.split(maxsplit=1)
              for line in manifest.read_text(encoding="utf-8").splitlines())}
    if checkpoint.stat().st_size != spec["checkpoint_bytes"] or hashes[spec["checkpoint"]] != spec["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint identity differs from the pinned CogACT-LIBERO export: {checkpoint}")
    tokenizer_names = tuple(name for name in hashes if name.startswith(spec["tokenizer"] + "/"))
    for name in ("config.json", spec["statistics"], *tokenizer_names):
        if not (root / name).is_file():
            raise FileNotFoundError(root / name)
    with (root / "config.json").open(encoding="utf-8") as source:
        config = json.load(source)
    architecture = dict(action_model_type=spec["action_model"], action_dim=spec["action_dim"],
                        future_action_window_size=spec["future_action_window"],
                        past_action_window_size=spec["past_action_window"])
    if any(config.get(key) != value for key, value in architecture.items()) or (
        config.get("vla", {}).get("base_vlm"), config.get("use_ema", False)
    ) != (spec["base_vlm"], spec["use_ema"]):
        raise ValueError("Unexpected CogACT-LIBERO export architecture")
    with (root / spec["statistics"]).open(encoding="utf-8") as source:
        statistics = json.load(source)
    for key in profile["libero"]["action_statistics_keys"].values():
        action = statistics[key]["action"]
        if any(len(action[name]) != spec["action_dim"] for name in ("q01", "q99", "mask")) or action["mask"][-1]:
            raise ValueError(f"Invalid action statistics or normalized gripper in {key}")
    return checkpoint, tokenizer, statistics


class CogACTLiberoPolicy:
    def __init__(self, model, profile):
        self.model = model
        self.profile = profile

    @property
    def execution_horizon(self):
        return self.profile["libero"]["execute_actions"]

    def predict_chunk(self, raw_observation, instruction, suite=None):
        import numpy as np
        from PIL import Image

        settings = self.profile["libero"]
        runtime = self.profile["runtime"]
        if suite is None:
            suite = settings["default_suite"]
        image = np.asarray(raw_observation[settings["camera"]])
        if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
            raise ValueError("Expected raw uint8 LIBERO agentview RGB")
        if settings["rotate_raw_agentview_180"]:
            image = image[::-1, ::-1]
        action, _ = self.model.predict_action(
            Image.fromarray(np.ascontiguousarray(image)),
            instruction,
            unnorm_key=settings["action_statistics_keys"][suite],
            cfg_scale=runtime["cfg_scale"],
            use_ddim=True,
            num_ddim_steps=runtime["ddim_steps"],
            do_sample=runtime["do_sample"],
        )
        action = np.asarray(action, dtype=np.float64).copy()
        if action.shape != (settings["predicted_actions"], self.profile["model"]["action_dim"]) or not np.isfinite(action).all():
            raise ValueError("Expected a finite CogACT-LIBERO action chunk")
        if not np.isin(action[:, -1], (0.0, 1.0)).all():
            raise ValueError("Expected native binary CogACT-LIBERO gripper commands")
        action[:, -1] = settings["gripper_bias"] + settings["gripper_scale"] * action[:, -1]
        return action

    def plan(self, raw_observation, instruction, suite=None):
        """Return the actions to pass to the LIBERO environment before replanning."""
        return self.predict_chunk(raw_observation, instruction, suite)[:self.execution_horizon]


def load_policy(config_path=CONFIG_PATH, device="cuda:0"):
    profile = read_profile(config_path)
    spec, runtime = profile["model"], profile["runtime"]
    spec["directory"] = str(Path(os.environ["QMQ_COGACT_LIBERO_BUNDLE"]).expanduser().resolve())
    runtime["native_source_root"] = str(Path(os.environ["QMQ_COGACT_MODELS_ROOT"]).expanduser().resolve())
    checkpoint, tokenizer, statistics = _bundle(profile)

    if runtime["native_source_root"] not in sys.path:
        sys.path.insert(0, runtime["native_source_root"])
    from factory_cogact import upstream_loader
    upstream_loader()

    import timm
    import torch
    from prismatic.conf import ModelConfig
    from prismatic.models.backbones.llm.base_llm import HFCausalLLMBackbone
    from prismatic.models.backbones.llm.llama2 import LLaMa2LLMBackbone
    from prismatic.models.backbones.vision import dinosiglip_vit
    from prismatic.models.vlms.prismatic import PrismaticVLM
    from transformers import LlamaForCausalLM
    from vla import CogACT

    config = ModelConfig.get_choice_class(spec["base_vlm"])()
    state = torch.load(str(checkpoint), map_location="cpu", mmap=True, weights_only=True)["model"]
    vlm_components = ("vision_backbone", "llm_backbone", "projector")
    if set(state) != {*vlm_components, "action_model"}:
        raise ValueError("Expected all four original CogACT-LIBERO component groups")

    class LocalLlamaBackbone(LLaMa2LLMBackbone):
        def __init__(self):
            HFCausalLLMBackbone.__init__(
                self, config.llm_backbone_id, "llama2", LlamaForCausalLM, str(tokenizer),
                llm_max_length=config.llm_max_length, inference_mode=True, use_flash_attention_2=False,
            )
            self.tokenizer.add_special_tokens({"pad_token": "<PAD>"})
            self.llm.config.pad_token_id = self.tokenizer.pad_token_id
            self.llm.resize_token_embeddings(len(self.tokenizer), pad_to_multiple_of=64)

    def create_unloaded_vision(*args, **kwargs):
        kwargs["pretrained"] = False
        return timm.create_model(*args, **kwargs)

    # Scope the offline constructor override to the vision module as in the reference loader.
    factory = SimpleNamespace(create_model=create_unloaded_vision, data=timm.data)
    with BUILD_LOCK, patch.object(dinosiglip_vit, "timm", factory):
        vision = dinosiglip_vit.DinoSigLIPViTBackbone(config.vision_backbone_id, config.image_resize_strategy)
    language = LocalLlamaBackbone()
    if language.llm.config._attn_implementation != runtime["attention"]:
        raise ValueError(f"Expected causal {runtime['attention']} for the LIBERO checkpoint")
    vlm = PrismaticVLM(config.model_id, vision, language, arch_specifier=config.arch_specifier,
                       enable_mixed_precision_training=True)
    model = CogACT(
        vlm, action_model_type=spec["action_model"], action_dim=spec["action_dim"],
        future_action_window_size=spec["future_action_window"], past_action_window_size=spec["past_action_window"],
        use_ema=spec["use_ema"], norm_stats=statistics,
    )
    for component in vlm_components:
        getattr(vlm, component).load_state_dict(state[component], strict=True, assign=True)
    model.action_model.load_state_dict(state["action_model"], strict=True, assign=True)
    del state
    model.requires_grad_(False).eval()
    model.vlm.to(device=device, dtype=getattr(torch, runtime["vlm_dtype"]))
    model.action_model.to(device=device, dtype=getattr(torch, runtime["action_dtype"]))
    return CogACTLiberoPolicy(model, profile)

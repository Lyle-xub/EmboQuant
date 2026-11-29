"""Unquantized PyTorch LIBERO policy adapters and explicit noise injection."""

from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import torch

from native_inputs import array_sha


@dataclass
class NativePolicy:
    core: object
    owner: object
    queries: tuple
    query: object
    protocol: dict
    used_noises: dict


def dtype_counts(module):
    return dict(Counter(
        str(parameter.dtype) for parameter in module.parameters() if parameter.is_floating_point()
    ))


def with_noise(sample, invoke, used_noises):
    original = torch.randn
    captured = []

    def draw(*args, **kwargs):
        shape = kwargs.get("size", args)
        if len(shape) == 1 and isinstance(shape[0], (tuple, list, torch.Size)):
            shape = shape[0]
        device = kwargs.get("device")
        if tuple(shape) != sample.noise.shape or device is None or torch.device(device).type != "cuda":
            return original(*args, **kwargs)
        dtype = kwargs.get("dtype", torch.get_default_dtype())
        tensor = torch.from_numpy(sample.noise).to(device=device, dtype=dtype)
        captured.append(tensor)
        return tensor

    with patch.object(torch, "randn", draw):
        result = invoke()
    if len(captured) != 1:
        raise ValueError(f"{sample.id} expected one initial diffusion draw, saw {len(captured)}")
    if sample.id not in used_noises:
        actual = captured[0].detach().contiguous().view(torch.uint8).cpu().numpy()
        used_noises[sample.id] = {"dtype": str(captured[0].dtype), "sha256": array_sha(actual)}
    return result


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


def groot_source(root):
    project = root / "groot"
    assets = project / "assets"
    identity = json.loads((assets / "metadata_identity.json").read_text())
    files = {}
    for name, wanted in identity["equal_blob_ids"].items():
        data = (assets / "qwen" / name).read_bytes()
        git_blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        if git_blob != wanted:
            raise ValueError(f"GR00T Cosmos processor asset changed: {name}")
        files[name] = {"git_blob": git_blob, "sha256": hashlib.sha256(data).hexdigest()}
    commit = subprocess.check_output(
        ["git", "-C", str(project / "Isaac-GR00T"), "rev-parse", "HEAD"], text=True,
    ).strip()
    return {"isaac_gr00t_git_head": commit, "cosmos_processor": identity["Cosmos"], "processor_files": files}


def load_groot(root, checkpoint, samples, precision):
    sys.path.insert(0, str(root / "groot"))
    from factory_groot import checkpoint_backbone, register_inference
    from transformers import AutoModel

    register_inference()
    from gr00t.policy.gr00t_policy import Gr00tPolicy

    load = AutoModel.from_pretrained

    def strict_model(*args, **kwargs):
        model, details = load(*args, output_loading_info=True, **kwargs)
        problems = {key: value for key, value in details.items() if value}
        if problems:
            raise ValueError(f"Incomplete GR00T checkpoint mapping: {problems}")
        return model

    with checkpoint_backbone(), patch.object(AutoModel, "from_pretrained", side_effect=strict_model):
        owner = Gr00tPolicy("LIBERO_PANDA", str(checkpoint), device="cuda:0")
    owner.model.backbone._reset_rotary_inv_freq()
    head = owner.model.action_head
    if (head.config.action_horizon, head.action_dim, head.num_inference_timesteps) != (40, 132, 4):
        raise ValueError("Unexpected LIBERO action-head configuration")
    cfg = owner.get_modality_config()
    state_names = LIBERO_STATE_NAMES
    if (
        owner.embodiment_tag.value != "libero_sim"
        or tuple(cfg["video"].modality_keys) != ("image", "wrist_image")
        or tuple(cfg["video"].delta_indices) != (0,)
        or tuple(cfg["state"].modality_keys) != state_names
        or tuple(cfg["state"].delta_indices) != (0,)
        or tuple(cfg["action"].modality_keys) != state_names
        or list(cfg["action"].delta_indices) != list(range(16))
    ):
        raise ValueError("LIBERO camera, state, action, or embodiment contract changed")
    used_noises, observation_hashes = {}, {}
    source = groot_source(root)

    def query(sample):
        obs = groot_observation(sample, owner.language_key)
        if sample.id not in observation_hashes:
            observation_hashes[sample.id] = {
                "sequence": sample.sequence, "frame": sample.frame, "seed": sample.seed, "embodiment": "libero_sim",
                "rgb_sha256": {key: array_sha(value) for key, value in obs["video"].items()},
                "state_sha256": array_sha(sample.state),
                "state_fields_sha256": {key: array_sha(value) for key, value in obs["state"].items()},
                "instruction_sha256": hashlib.sha256(obs["language"][owner.language_key][0][0].encode("utf-8")).hexdigest(),
                "noise_fp32_sha256": array_sha(sample.noise),
            }
        values, _ = with_noise(sample, lambda: owner.get_action(obs), used_noises)
        return groot_actions(values)

    return NativePolicy(owner.model, owner, samples, query, {
        "entry": "NVIDIA Gr00tPolicy.get_action", "parameter_dtype_counts": dtype_counts(owner.model),
        "steps": 4, "internal_action_shape": [40, 132], "action_shape": [16, 7],
        "cameras": ["front RGB", "wrist RGB"], "camera_history": [0],
        "embodiment": "libero_sim", "action_order": state_names,
        "visual_attention": owner.model.backbone.model.model.visual.config._attn_implementation,
        "observation_hashes": observation_hashes, "native_source": source,
    }, used_noises)


def load_cogact(root, checkpoint, samples, precision):
    from PIL import Image

    source = root / "cogact/factory_cogact.py"
    script = source.read_text()
    start = script.index('    path = BASE / "weights/cogact/checkpoints/CogACT-Base.pt"')
    end = script.index("\n", start)
    script = script[:start] + "    path = CHECKPOINT" + script[end:]
    start = script.index('    sample = BASE / "CogACT/scripts/aml/test_image.png"')
    script = script[:start] + "    return model\n"
    model_file = checkpoint / "checkpoints/CogACT-Base.pt" if checkpoint.is_dir() else checkpoint
    scope = dict(__file__=str(source), __name__="thor_libero_cogact", CHECKPOINT=model_file)
    exec(compile(script, str(source), "exec"), scope)
    core = scope["load"]()
    if (core.future_action_window_size + 1, core.action_model.in_channels) != (16, 7):
        raise ValueError("Unexpected CogACT action geometry")
    if precision == "bf16":
        core.action_model.net.to(dtype=torch.bfloat16)
    used_noises = {}

    def query(sample):
        kwargs = dict(unnorm_key="fractal20220817_data", cfg_scale=1.5, use_ddim=True, num_ddim_steps=10)
        context = torch.autocast("cuda", dtype=torch.bfloat16) if precision == "bf16" else nullcontext()
        with context:
            action, _ = with_noise(sample, lambda: core.predict_action(
                Image.fromarray(sample.front, mode="RGB"), sample.instruction, **kwargs,
            ), used_noises)
        return np.asarray(action)

    return NativePolicy(core, core, samples, query, {
        "entry": "CogACT predict_action", "parameter_dtype_counts": dtype_counts(core),
        "vlm_dtypes": dtype_counts(core.vlm), "action_model_dtypes": dtype_counts(core.action_model.net),
        "steps": 10, "internal_action_shape": [16, 7], "action_shape": [16, 7],
        "cameras": ["front RGB"], "cfg_scale": 1.5, "sampler": "DDIM eta=0",
        "output_normalization": "fractal20220817_data",
    }, used_noises)


def load_pi05_flashvla(root, checkpoint, samples):
    """Use the pinned FlashVLA policy shell expected by the original A16 port."""
    import gc

    from accelerate import init_empty_weights
    from safetensors.torch import load_file

    sys.path.insert(0, str(root / "pi05"))
    from smoke import setup

    setup()
    from flashvla.policies.loading import remap_pi05_state_dict
    from flashvla.policies.pi05 import PI05Config, PI05Policy
    from flashvla.policies.pi05.convert_legacy_checkpoint import convert_legacy_state_dict
    from flashvla.policies.pi05.patches import FlashVLARMSNorm
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.policies.pi_gemma import PiGemmaRMSNorm
    import sentencepiece

    config = PI05Config(
        input_features={
            "observation.images.image": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224)),
            "observation.images.image2": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 224, 224)),
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(8,)),
        },
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(7,))},
        device="cuda", dtype="bfloat16", empty_cameras=0, chunk_size=10, state_cond=False,
        n_action_steps=10, num_inference_steps=10, compile_model=False,
    )
    config.fuse_qkv = False
    config.fuse_gate_up = False
    with init_empty_weights(include_buffers=False):
        core = PI05Policy(config)
    core.model.action_expert.lm_head = None
    loaded = remap_pi05_state_dict(load_file(str(checkpoint / "model.safetensors")))
    # FlashVLA's action sampler calls the expert transformer and numeric action
    # projection. The converted vocabulary head has no caller in this shell.
    unused_expert_head = loaded.pop("model.action_expert.lm_head.weight", None) is not None
    expected = core.state_dict()
    if set(loaded) != set(expected):
        loaded = convert_legacy_state_dict(loaded, tied_heads=True)
    if set(loaded) != set(expected):
        raise ValueError(f"FlashVLA parameter mapping mismatch: {sorted(set(loaded) ^ set(expected))}")
    for name, target in expected.items():
        tensor = loaded[name]
        if tensor.shape != target.shape:
            raise ValueError(f"FlashVLA parameter shape mismatch: {name}")
        device = "cpu" if name.endswith("lm_head.weight") else "cuda"
        loaded[name] = tensor.to(device=device, dtype=target.dtype)
    core.load_state_dict(loaded, strict=True, assign=True)
    del expected, loaded
    for module in core.modules():
        if type(module) is PiGemmaRMSNorm:
            module.__class__ = FlashVLARMSNorm
        for name, tensor in module._buffers.items():
            if tensor is not None:
                module._buffers[name] = tensor.cuda()
    core.requires_grad_(False).eval()
    core.reset()
    gc.collect()
    torch.cuda.empty_cache()
    tokenizer_path = root / "pi05/config-libero/paligemma_tokenizer.model"
    tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(tokenizer_path))
    norms = json.loads((checkpoint / "assets/physical-intelligence/libero/norm_stats.json").read_text())["norm_stats"]
    low = np.asarray(norms["actions"]["q01"], dtype=np.float32)[:7]
    high = np.asarray(norms["actions"]["q99"], dtype=np.float32)[:7]
    used_noises = {}

    def query(sample):
        prompt = sample.instruction.strip().replace("_", " ").replace("\n", " ")
        ids = tokenizer.encode(prompt, add_bos=True) + tokenizer.encode("\n")
        max_len = config.tokenizer_max_length
        ids = ids[:max_len]
        length = len(ids)
        ids += [0] * (max_len - length)
        tokens = torch.tensor([ids], device="cuda")
        token_mask = (torch.arange(max_len, device="cuda") < length)[None]
        images = [
            torch.from_numpy(image).permute(2, 0, 1)[None].to(device="cuda", dtype=torch.bfloat16) / 127.5 - 1
            for image in (sample.front224, sample.wrist224)
        ]
        masks = [torch.ones(1, device="cuda", dtype=torch.bool) for _ in images]
        state = torch.from_numpy(sample.state)[None].cuda()
        noise = torch.from_numpy(sample.noise).cuda()
        if sample.id not in used_noises:
            used_noises[sample.id] = {"dtype": str(noise.dtype), "sha256": array_sha(noise.cpu().numpy())}
        output = core.model.sample_actions(images, masks, tokens, token_mask, state, noise=noise, num_steps=10)[0]
        normalized = output[0, :, :7].detach().float().cpu().numpy()
        return (normalized + 1) / 2 * (high - low + 1e-6) + low

    return NativePolicy(core, core, samples, query, {
        "entry": "FlashVLA PI05Policy model.sample_actions", "parameter_dtype_counts": dtype_counts(core),
        "steps": 10, "internal_action_shape": [10, 32], "action_shape": [10, 7],
        "cameras": ["front224 RGB", "wrist224 RGB"], "discrete_state_input": False,
        "unused_expert_vocabulary_head_excluded": unused_expert_head,
    }, used_noises)


def load_model(model, checkpoint, samples, precision="native", xubo_root=None):
    root = Path(xubo_root) if xubo_root else Path.home() / "Xubo"
    if model == "groot":
        return load_groot(root, Path(checkpoint), samples, precision)
    if model == "cogact":
        return load_cogact(root, Path(checkpoint), samples, precision)
    if model == "pi05":
        from native_openpi import load_pi05

        return load_pi05(root, Path(checkpoint), samples, precision)
    raise ValueError(f"Unknown model: {model}")

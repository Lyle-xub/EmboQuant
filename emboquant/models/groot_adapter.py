"""LIBERO GR00T N1.7 inference with the checkpoint's Qwen3-VL and AlternateVLDiT."""

from collections import OrderedDict
from contextlib import nullcontext
import ctypes
from dataclasses import replace
from functools import lru_cache
import json
import math
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from ..attention import packed_qkv_buffer, prepare_attention, rope_kv_into
from .._ops import check, lib, stream
from .._runtime import require
from ..graph_runtime import graph_l2_window
from .base_adapter import EmboQuantModelAdapter
from .fused_ops import qwen_qk_rope_into

_VISION = "backbone.model.model.visual"
_TEXT = "backbone.model.model.language_model"
_DIT = "action_head.model"
_VLSA = "action_head.vl_self_attention"
_FIELDS = ("x", "y", "z", "roll", "pitch", "yaw", "gripper")
_VIEWS, _SIDE, _TEXT_ROWS = 2, 16, 149
_IMAGE_ROWS = _VIEWS * (_SIDE // 2) ** 2


def router_family(name):
    """Roles share dimensions and checkpoint semantics across transformer blocks."""
    if _TEXT in name:
        if ".q_proj." in name:
            return "language.qkv"
        if ".o_proj." in name:
            return "language.out"
        return "language.down" if name.endswith("/down") else "language.gate"
    if _VISION in name:
        if ".attn.qkv." in name:
            return "vision.qkv"
        if ".attn.proj." in name:
            return "vision.out"
        if ".mlp.linear_fc1." in name:
            return "vision.fc1"
        return "vision.fc2" if ".mlp.linear_fc2." in name else "vision.merger"
    if _VLSA in name:
        return "vlsa"
    if ".ff." in name:
        return "dit.ffn"
    return "dit.attention" if ".attn1." in name else "dit.modulation"


def _state_fields(record):
    return {key: record.state[i : i + 1 if i < 6 else 8][None] for i, key in enumerate(_FIELDS)}


def _libero_embodiment(modalities, embodiment_ids, tag=None):
    from gr00t.data.embodiment_tags import EmbodimentTag

    registered = {name.casefold(): name for name in modalities if name in embodiment_ids}
    aliases = ("libero_sim", "libero_panda")
    if tag is None:
        key = next((registered[name] for name in aliases if name in registered), None)
        if key is None:
            raise ValueError("the GR00T checkpoint has no registered LIBERO embodiment")
    else:
        key = registered.get(tag.casefold())
        if key is None:
            member = EmbodimentTag.__members__.get(tag.upper())
            if member is not None:
                key = registered.get(member.value.casefold())
        if key is None:
            raise ValueError(f"GR00T embodiment {tag!r} is absent from the checkpoint")
    try:
        return EmbodimentTag(key)
    except ValueError:
        if key.casefold() not in aliases:
            raise
        # Older GR00T enums use LIBERO_PANDA as the name for libero_sim. The
        # processor uses .value to look up all checkpoint-specific settings.
        return SimpleNamespace(value=key)


def _text_positions(ids, image_id, omega=None):
    """Qwen interleaved M-RoPE, with two temporally independent 8x8 visual grids."""
    mask = ids == image_id
    starts = torch.where(mask & ~F.pad(mask[:-1], (1, 0), value=False))[0].tolist()
    per_view = _IMAGE_ROWS // _VIEWS
    if len(starts) != _VIEWS or any(not mask[i : i + per_view].all() for i in starts):
        raise ValueError("unexpected Qwen LIBERO image-token spans")
    side = _SIDE // 2
    y, x = torch.meshgrid(torch.arange(side), torch.arange(side), indexing="ij")
    grid = torch.stack([torch.zeros_like(x), y, x]).flatten(1)
    chunks = []
    end = offset = 0
    for start in starts:
        n = start - end
        chunks.append((torch.arange(n) + offset).expand(3, -1))
        chunks.append(grid + n + offset)
        offset += n + side
        end = start + per_view
    chunks.append((torch.arange(len(ids) - end) + offset).expand(3, -1))
    pos = torch.cat(chunks, 1)
    if omega is None:
        omega = 5_000_000.0 ** (-torch.arange(64) / 64)
    angle = pos[:, :, None].float() * omega
    theta = angle[0]
    for axis in (1, 2):
        theta[:, axis:60:3] = angle[axis, :, axis:60:3]
    return mask, theta.cos().bfloat16(), theta.sin().bfloat16()


def _prepared_ids(aux):
    if "input_ids" not in aux:
        raise ValueError("prepared GR00T inputs require input_ids")
    return torch.as_tensor(aux["input_ids"], dtype=torch.long, device="cpu").reshape(-1)


@lru_cache(maxsize=1)
def _pixel_kernel():
    fn = lib().ms_groot_pixels
    fn.argtypes = [ctypes.c_void_p] * 3
    fn.restype = ctypes.c_int
    return fn


def _pack_pixels(raw, pixels):
    require(raw, (2, 256, 256, 3), torch.uint8, pixels.device, "raw")
    require(pixels, (512, 1536), torch.bfloat16, raw.device, "pixels")
    if not raw.is_cuda:
        raise ValueError("GR00T pixel packing requires CUDA tensors")
    check(_pixel_kernel()(raw.data_ptr(), pixels.data_ptr(), stream(raw.device)))


class _LiberoFrontend:
    """CPU-side text and state/action transforms specialized to the LIBERO checkpoint."""

    def __init__(self, processor, embodiment):
        config = processor.modality_configs[embodiment.value]
        qwen = processor.processor
        image = qwen.image_processor
        if (tuple(config["video"].modality_keys) != ("image", "wrist_image")
                or not processor.use_albumentations or processor.letter_box_transform
                or processor.shortest_image_edge != 256 or processor.crop_fraction != .95
                or (image.patch_size, image.temporal_patch_size, image.merge_size) != (16, 2, 2)
                or tuple(image.image_mean) != (.5,) * 3 or tuple(image.image_std) != (.5,) * 3
                or not (image.do_normalize and image.do_rescale and image.do_resize)
                or not math.isclose(image.rescale_factor, 1 / 255)
                or image.size["shortest_edge"] > 256 ** 2 or image.size["longest_edge"] < 256 ** 2):
            raise ValueError("unsupported GR00T image processor geometry or normalization")
        if (processor.exclude_state or processor.apply_sincos_state_encoding
                or any(tuple(config[m].modality_keys) != _FIELDS
                       or config[m].mean_std_embedding_keys for m in ("state", "action"))
                or any(a.rep.value != "absolute" for a in config["action"].action_configs)):
            raise ValueError("unsupported LIBERO state or action normalization")
        self.clip_state = processor.clip_outliers
        self.horizon = len(config["action"].delta_indices)
        params = processor.state_action_processor.norm_params[embodiment.value]
        def bounds(kind):
            return tuple(np.concatenate([params[kind][key][edge] for key in _FIELDS], axis=-1)
                         for edge in ("min", "max"))
        self.state_lo, state_hi = bounds("state")
        self.state_varies = ~np.isclose(state_hi, self.state_lo)
        self.state_range = np.where(self.state_varies, state_hi - self.state_lo, 1.)
        self.action_lo, action_hi = bounds("action")
        self.action_range = action_hi - self.action_lo
        if self.state_lo.shape != (8,) or self.action_lo.shape != (7,) or self.horizon != 16:
            raise ValueError("unexpected LIBERO state/action dimensions")

        self.tokenizer = qwen.tokenizer
        self.image_id = self.tokenizer.convert_tokens_to_ids(qwen.image_token)
        self.formalize = processor.formalize_language
        marker = "emboquantinstructionsentinel"
        conversation = [{"role": "user", "content": [
            {"type": "image"}, {"type": "image"}, {"type": "text", "text": marker}]}]
        template = qwen.apply_chat_template(conversation, tokenize=False, add_generation_prompt=False)
        expanded = template.replace(qwen.image_token, qwen.image_token * (_IMAGE_ROWS // _VIEWS))
        self.prefix, self.suffix = expanded.split(marker)
        self.omega = 5_000_000.0 ** (-torch.arange(64) / 64)
        self.text_cache = OrderedDict()

    def text(self, instruction):
        if instruction not in self.text_cache:
            language = re.sub(r"[^\w\s]", "", instruction.lower()) if self.formalize else instruction
            ids = self.tokenizer(self.prefix + language + self.suffix,
                                 return_tensors="pt")["input_ids"][0]
            mask, cos, sin = _text_positions(ids, self.image_id, self.omega)
            self.text_cache[instruction] = ids, cos, sin, torch.where(mask)[0], torch.where(~mask)[0]
            if len(self.text_cache) > 32:
                self.text_cache.popitem(last=False)
        self.text_cache.move_to_end(instruction)
        return self.text_cache[instruction]

    def state(self, raw):
        # Upstream writes the [0,1] fraction to the input dtype before rescaling.
        frac = ((raw - self.state_lo) / self.state_range).astype(raw.dtype)
        state = np.where(self.state_varies, 2 * frac - 1, 0)
        return np.clip(state, -1, 1) if self.clip_state else state

    def decode(self, raw):
        unit = (np.clip(raw[:self.horizon, :7], -1, 1) + 1.) / 2.
        return (unit * self.action_range + self.action_lo).astype(np.float32)


class GrootAdapter(EmboQuantModelAdapter):
    model_name = "groot"
    # The 40 flow tokens attend alongside one live proprioception token.
    reuse_shape = (32, 41, 1536, 4)

    def _router_family_floor(self, policy, slot):
        role = router_family(slot)
        return policy.family_min_bits.get(role, policy.family_min_bits.get(role.split(".")[0], 2))

    def fusion_groups(self, keys):
        for i in range(16):
            p = f"{_TEXT}.layers.{i}"
            yield "qkv", tuple(f"{p}.self_attn.{t}_proj.weight" for t in ("q", "k", "v"))
            yield "swiglu", tuple(f"{p}.mlp.{t}_proj.weight" for t in ("gate", "up", "down"))
        for prefix, indices in ((_VLSA, range(4)), (_DIT, range(1, 32, 2))):
            for i in indices:
                p = f"{prefix}.transformer_blocks.{i}.attn1"
                yield "qkv", tuple(f"{p}.to_{t}.weight" for t in ("q", "k", "v"))
        if self.config.get("tuning", {}).get("fuse_cross_kv"):
            for i in range(0, 32, 2):
                p = f"{_DIT}.transformer_blocks.{i}.attn1"
                yield "kv", (p + ".to_k.weight", p + ".to_v.weight")

    def _buf(self, name, value):
        self.register_buffer(name, value.to(self.device).contiguous(), persistent=False)

    def setup(self):
        depth_policies = self.config.get("vlm_depth_reuse", {}).get("towers", {})
        if any(policy.get("mode", "block") not in ("block", "ffn") for policy in depth_policies.values()):
            raise ValueError("GR00T VLM reuse supports only block and ffn modes")
        # Use the same CPU processor as the paired native run. Loading the processor
        # reads the LIBERO statistics and local Cosmos tokenizer. No model is built.
        os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
        for path in self.model_config.get("python_paths", ()):
            if path not in sys.path:
                sys.path.append(path)
        if (source := self.model_config.get("groot_source")) and source not in sys.path:
            sys.path.insert(0, source)
        try:
            from factory_groot import checkpoint_backbone, register_inference
        except ModuleNotFoundError as error:
            if error.name != "factory_groot":
                raise
            checkpoint_backbone = nullcontext
            if "python" in self.model_config:
                project = Path(self.model_config["python"]).parents[2]
                if (project / "factory_groot.py").is_file():
                    sys.path.insert(0, str(project))
                    from factory_groot import checkpoint_backbone, register_inference
                    register_inference()
        else:
            register_inference()

        from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor

        ckpt = Path(self.model_config["checkpoint"])
        native = json.loads((ckpt / "config.json").read_text())
        if (
            native["action_horizon"],
            native["num_inference_timesteps"],
            native["select_layer"],
            native["diffusion_model_cfg"]["num_layers"],
        ) != (40, 4, 16, 32):
            raise ValueError("unexpected GR00T model topology")
        processor = Path(self.model_config.get("processor") or ckpt)
        config_dir = processor if (processor / "processor_config.json").is_file() else ckpt
        backbone = self.model_config.get("groot_backbone")
        if processor != config_dir or (processor / "tokenizer_config.json").is_file():
            backbone = str(processor)
        if backbone is not None:
            self.processor = Gr00tN1d7Processor.from_pretrained(
                config_dir, model_name=backbone, transformers_loading_kwargs={"local_files_only": True}
            )
        else:
            with checkpoint_backbone():
                self.processor = Gr00tN1d7Processor.from_pretrained(config_dir)
        self.processor.eval()
        mapping_path = config_dir / "embodiment_id.json"
        embodiment_ids = (json.loads(mapping_path.read_text()) if mapping_path.is_file()
                          else self.processor.embodiment_id_mapping)
        self.embodiment = _libero_embodiment(
            self.processor.modality_configs, embodiment_ids, self.model_config.get("embodiment_tag")
        )
        self.category = self.processor.embodiment_id_mapping[self.embodiment.value]
        self.image_id = self.processor.processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        tuning = self.config.get("tuning", {})
        self.fused_qk_norm = tuning.get("fused_qk_norm", False)
        self.category_weights = {}
        if tuning.get("static_category_views"):
            for name in ("action_encoder.W1", "action_encoder.W2", "action_encoder.W3",
                         "action_decoder.layer1", "action_decoder.layer2",
                         "state_encoder.layer1", "state_encoder.layer2"):
                self.category_weights[name] = tuple(self.weight(f"action_head.{name}.{suffix}")[self.category]
                                                    for suffix in ("W", "b"))
        self.frontend = (_LiberoFrontend(self.processor, self.embodiment)
                         if tuning.get("gpu_fused_pixels") else None)
        self.fused_cross_kv = tuning.get("fuse_cross_kv", False)
        self.batch_modulations = tuning.get("batch_time_modulations", False)
        self.action_l2_bytes = tuning.get("action_l2_bytes", 0)
        self.ffn_only_cache = tuning.get("ffn_only_cache", False)
        self._active_instruction = None
        self._state_has_tail = self.frontend is None
        for name, shape, dtype in (
            ("pixels", (512, 1536), torch.bfloat16),
            ("image_slots", (_IMAGE_ROWS,), torch.long),
            ("robot_state", (1, 132), torch.bfloat16),
            ("initial_noise", (40, 132), torch.bfloat16),
            ("state_feature", (1, 1536), torch.bfloat16),
        ):
            self._buf(name, torch.empty(shape, dtype=dtype, device=self.device))
        if self.frontend is not None:
            self._buf("raw_views", torch.empty(2, 256, 256, 3, device=self.device, dtype=torch.uint8))
            self.robot_state.zero_()
        self._buf("unit_gate", torch.ones(1536, dtype=torch.bfloat16))
        if not self.ffn_only_cache:
            self._buf("zero_branch", torch.zeros(41, 1536, dtype=torch.bfloat16))
        self._prepare_vision_positions()
        times = torch.arange(4).float()[:, None] * 250
        timestep_angle = times * torch.exp(-math.log(10000) * torch.arange(128) / 127)
        encoding_angle = times * torch.exp(-math.log(10000) * torch.arange(768) / 768)
        self._buf(
            "time_embedding", torch.cat([timestep_angle.cos(), timestep_angle.sin()], -1).bfloat16()
        )
        self._buf(
            "action_time", torch.cat([encoding_angle.sin(), encoding_angle.cos()], -1).bfloat16()
        )
        self.direct_attention = tuning.get("direct_attention_inputs", False)
        self.attention_plans = {}
        self.qkv_destinations = {}
        for geometry in (
            ("vision", 2, 256, 256, 16, 16, 64, False),
            ("self", 1, 41, 41, 32, 32, 48, False),
            ("image", 1, 41, _IMAGE_ROWS, 32, 32, 48, False),
        ):
            self._reserve_attention(*geometry)
        for i in range(2, 32, 4):
            self._reserve_cross(i, "image", _IMAGE_ROWS)
        self.reserve_query_layout((_TEXT_ROWS, False))

    def _reserve_attention(self, name, batch, rows, src_rows, heads, kv_heads, dim, causal):
        direct = self.direct_attention and name in ("vlsa", "self")
        if direct:
            packed, (q, k, v) = packed_qkv_buffer(batch, rows, heads, dim, self.device)
            self.register_buffer(f"attn_{name}_packed", packed, persistent=False)
            self.qkv_destinations[name] = packed
        else:
            q = torch.empty(batch, rows, heads, dim, device=self.device, dtype=torch.bfloat16)
            k = torch.empty(batch, src_rows, kv_heads, dim, device=self.device, dtype=q.dtype)
            v = torch.empty_like(k)
        plan = prepare_attention(q, k, v, backend=self.tuning.get("fmha_backend", "fmha"), causal=causal)
        for attr in (("out", "lse", "workspace") if direct else ("q", "k", "v", "out", "lse", "workspace")):
            value = getattr(plan, attr)
            if value is not None:
                self.register_buffer(f"attn_{name}_{attr}", value, persistent=False)
        self.attention_plans[name] = plan

    def _reserve_cross(self, index, modality, rows):
        cache = torch.empty(2, rows, 1536, dtype=torch.bfloat16, device=self.device)
        self.register_buffer(f"cross_{index}", cache, persistent=False)
        if self.fused_cross_kv:
            shared = self.attention_plans[modality]
            k, v = (t.view(1, rows, 32, 48) for t in cache.unbind())
            plan = replace(shared, k=k, v=v)
            if plan.backend == "fmha":
                # The native plan stores addresses in its launch descriptor.
                plan._args = type(shared._args).from_buffer_copy(shared._args)
                plan._args.k, plan._args.v = k.data_ptr(), v.data_ptr()
            self.attention_plans[f"cross_{index}"] = plan

    @property
    def current_query_layout(self):
        return self.tokens.numel(), self._prepared_pixels

    def query_layout(self, query):
        prepared = getattr(query, "prepared", None)
        if prepared is not None:
            return _prepared_ids(prepared).numel(), True
        if self.frontend is not None:
            return self.frontend.text(query.instruction)[0].numel(), False
        return self._reference_inputs(query)["input_ids"][0].numel(), False

    @torch.inference_mode()
    def reserve_query_layout(self, layout):
        rows, self._prepared_pixels = layout
        text_rows = rows - _IMAGE_ROWS
        if not 0 < text_rows <= 256:
            raise ValueError("GR00T supports up to 256 text tokens")
        self._active_instruction = None
        if hasattr(self, "tokens") and self.tokens.numel() == rows:
            return
        for name, shape, dtype in (
            ("tokens", (rows,), torch.long),
            ("cosine", (rows, 64), torch.bfloat16),
            ("sine", (rows, 64), torch.bfloat16),
            ("text_slots", (text_rows,), torch.long),
        ):
            self.register_buffer(name, torch.empty(shape, dtype=dtype, device=self.device), persistent=False)
        self._reserve_attention("language", 1, rows, rows, 16, 8, 128, True)
        self._reserve_attention("vlsa", 1, rows, rows, 32, 32, 64, False)
        self._reserve_attention("text", 1, 41, text_rows, 32, 32, 48, False)
        for i in range(0, 32, 4):
            self._reserve_cross(i, "text", text_rows)
        self._seal_inventory()

    def _prepare_vision_positions(self):
        side = _SIDE
        y, x = torch.meshgrid(torch.arange(side), torch.arange(side), indexing="ij")
        coords = torch.stack((y, x), -1).view(8, 2, 8, 2, 2).permute(0, 2, 1, 3, 4).reshape(-1, 2)
        omega = 10000.0 ** (-torch.arange(16) / 16)
        theta = (coords[:, :, None] * omega).flatten(1).repeat(_VIEWS, 1)
        self._buf("vit_cos", theta.cos().bfloat16())
        self._buf("vit_sin", theta.sin().bfloat16())
        # The 48x48 learned position table is bilinearly interpolated in BF16.
        coord = torch.linspace(0, 47, steps=side)[coords]
        lo = coord.long()
        hi = (lo + 1).clamp(max=47)
        fy, fx = (coord - lo).T
        grid = [48 * a[:, 0] + b[:, 1] for a, b in ((lo, lo), (lo, hi), (hi, lo), (hi, hi))]
        coeff = ((1 - fy) * (1 - fx), (1 - fy) * fx, fy * (1 - fx), fy * fx)
        self._buf("pos_indices", torch.stack(grid))
        self._buf("pos_coeffs", torch.stack(coeff).bfloat16()[:, :, None])

    def stage_inputs(self, query):
        prepared = getattr(query, "prepared", None)
        normalized = getattr(query, "normalized_state", None)
        if prepared is not None:
            ids = _prepared_ids(prepared)
            geometry = prepared.get("image_grid_thw", prepared.get("grid_thw"))
            if geometry is not None and torch.as_tensor(geometry).reshape(-1, 3).tolist() != [[1, _SIDE, _SIDE]] * _VIEWS:
                raise ValueError("expected two prepared GR00T 16×16 patch grids")
            pixels = torch.as_tensor(prepared["pixel_values"], dtype=self.pixels.dtype).reshape_as(self.pixels)
            self.pixels.copy_(pixels, non_blocking=True)
            self._copy_text(ids)
            if normalized is None and self.frontend is not None:
                normalized = self.frontend.state(query.state)
            if normalized is None:
                raise ValueError("prepared GR00T inputs require a normalized state")
            self._copy_state(normalized)
            noise = torch.from_numpy(query.noise).reshape_as(self.initial_noise).bfloat16()
            self.initial_noise.copy_(noise, non_blocking=True)
            self._active_instruction = None
            return
        if self.frontend is not None:
            for target, view in zip(self.raw_views.unbind(), (query.front, query.wrist), strict=True):
                if view.shape != (256, 256, 3) or view.dtype != np.uint8:
                    raise ValueError("expected LIBERO uint8 [256,256,3] views")
                target.copy_(torch.from_numpy(view), non_blocking=True)
            if self._active_instruction != query.instruction:
                destinations = self.tokens, self.cosine, self.sine, self.image_slots, self.text_slots
                for dst, src in zip(destinations, self.frontend.text(query.instruction), strict=True):
                    dst.copy_(src, non_blocking=True)
                self._active_instruction = query.instruction
            self._copy_state(self.frontend.state(query.state) if normalized is None else normalized)
            noise = torch.from_numpy(query.noise).reshape(40, 132).bfloat16()
            self.initial_noise.copy_(noise, non_blocking=True)
            return
        self._stage_reference(query)

    def _copy_state(self, normalized):
        # Convert on the source device before any asynchronous host-to-device copy.
        state = torch.as_tensor(normalized, dtype=self.robot_state.dtype).reshape(-1)
        if state.numel() == 8 and self._state_has_tail:
            self.robot_state[:, 8:].zero_()
        self._state_has_tail = state.numel() == 132
        self.robot_state[0, :state.numel()].copy_(state, non_blocking=True)

    def _copy_text(self, ids):
        mask, cos, sin = _text_positions(ids, self.image_id)
        for dst, src in zip((self.tokens, self.cosine, self.sine, self.image_slots, self.text_slots),
                            (ids, cos, sin, torch.where(mask)[0], torch.where(~mask)[0]), strict=True):
            dst.copy_(src, non_blocking=True)

    def _reference_inputs(self, query):
        from gr00t.data.types import MessageType, VLAStepData

        step = VLAStepData(
            images={"image": query.front[None], "wrist_image": query.wrist[None]},
            states=_state_fields(query),
            actions={},
            text=query.instruction,
            embodiment=self.embodiment,
        )
        features = self.processor([{"type": MessageType.EPISODE_STEP.value, "content": step}])
        return self.processor.collator([features])["inputs"]

    def _stage_reference(self, query):
        batch = self._reference_inputs(query)
        ids = batch["input_ids"][0]
        if (
            len(ids) != self.tokens.numel()
            or not batch["attention_mask"].all()
            or batch["image_grid_thw"].tolist() != [[1, _SIDE, _SIDE]] * _VIEWS
            or batch["embodiment_id"].item() != self.category
        ):
            raise ValueError("LIBERO request does not match the captured GR00T shape or embodiment")
        self._copy_text(ids)
        normalized = getattr(query, "normalized_state", None)
        self._copy_state(batch["state"] if normalized is None else normalized)
        for dest, src in (
            (self.pixels, batch["pixel_values"]),
            (
                self.initial_noise,
                torch.from_numpy(np.array(query.noise, copy=True)).reshape(40, 132),
            ),
        ):
            dest.copy_(src.to(dtype=dest.dtype))

    def _embed(self, x, name):
        if name in self.category_weights:
            w, b = self.category_weights[name]
            return x @ w + b
        p = f"action_head.{name}"
        return x @ self.weight(p + ".W")[self.category] + self.weight(p + ".b")[self.category]

    def _project(self, name, x, **opts):
        return self.project(name + ".weight", x, **opts)

    def _norm_params(self, name, eps):
        return {
            "weight": self.weight(name + ".weight"),
            "bias": self.weight(name + ".bias"),
            "eps": eps,
        }

    def _attend(self, name, q, k, v, angles=None):
        plan = self.attention_plans[name]
        if angles is None and name in self.qkv_destinations and q.data_ptr() == plan.q.data_ptr():
            return plan.run().flatten(0, 1).flatten(1)
        if angles is None:
            for src, dst in ((q, plan.q), (k, plan.k), (v, plan.v)):
                dst.copy_(src.reshape_as(dst))
        else:

            def heads(t, target):
                return t.view(-1, *target.shape[-2:])

            rope_kv_into(
                heads(q, plan.q),
                heads(k, plan.k),
                heads(v, plan.v),
                *angles,
                plan.q.flatten(0, 1),
                plan.k.flatten(0, 1),
                plan.v.flatten(0, 1),
            )
        return plan.run().flatten(0, 1).flatten(1)

    def _merge(self, x, prefix, postshuffle):
        if postshuffle:
            x = x.reshape(-1, 4096)
        norm = self._norm_params(prefix + ".norm", 1e-6)
        x = F.layer_norm(x, (x.shape[-1],), **norm).reshape(-1, 4096)
        fuse_merger = self.use_unary_epilogue("merger")
        hidden = self._project(prefix + ".linear_fc1", x,
                               activation="gelu" if fuse_merger else "identity")
        return self._project(prefix + ".linear_fc2", hidden,
                             mode="identity" if fuse_merger else "gelu")

    def _vision(self):
        if self.frontend is not None and not self._prepared_pixels:
            _pack_pixels(self.raw_views, self.pixels)
        patch = _VISION + ".patch_embed.proj"
        x = F.linear(
            self.pixels, self.weight(patch + ".weight").flatten(1), self.weight(patch + ".bias")
        )
        w = self.weight(_VISION + ".pos_embed.weight")[self.pos_indices] * self.pos_coeffs
        x = x + (w[0] + w[1] + w[2] + w[3]).repeat(_VIEWS, 1)
        taps = []
        depth = self.vlm_depth.tower("vision") if self.vlm_depth else None
        for i in range(24):
            p = f"{_VISION}.blocks.{i}"
            before = x
            reuse = depth.decision(i) if depth else None
            if reuse and reuse.mode == "block":
                x = depth.apply(i, x)
            else:
                qkv = self._project(
                    p + ".attn.qkv", x, mode="layernorm", **self._norm_params(p + ".norm1", 1e-6)
                )
                y = self._attend("vision", *qkv.chunk(3, dim=1), angles=(self.vit_cos, self.vit_sin))
                attn_delta = self._project(p + ".attn.proj", y)
                x = x + attn_delta
                if reuse:
                    if reuse.mode != "ffn":
                        raise ValueError("GR00T VLM reuse supports only block and ffn modes")
                    x = depth.apply(i, x)
                else:
                    fuse_vision = self.use_unary_epilogue("vision")
                    y = self._project(
                        p + ".mlp.linear_fc1", x, mode="layernorm",
                        activation="gelu_tanh" if fuse_vision else "identity",
                        **self._norm_params(p + ".norm2", 1e-6)
                    )
                    ffn_delta = self._project(
                        p + ".mlp.linear_fc2", y, mode="identity" if fuse_vision else "gelu_tanh"
                    )
                    x = x + ffn_delta
                    if depth:
                        if depth.calibrating:
                            depth.observe(i, before, attn_delta, ffn_delta, x)
                        else:
                            depth.store(i, attn_delta, ffn_delta)
            if i in (5, 11, 17):
                taps.append(self._merge(x, f"{_VISION}.deepstack_merger_list.{len(taps)}", True))
        return self._merge(x, _VISION + ".merger", False), taps

    def _rms(self, x, name):
        z = x.float()
        return (z * torch.rsqrt(z.square().mean(-1, keepdim=True) + 1e-6)).bfloat16() * self.weight(
            name + ".weight"
        )

    def _language(self, images, taps):
        x = F.embedding(self.tokens, self.weight(_TEXT + ".embed_tokens.weight"))
        x.index_copy_(0, self.image_slots, images)
        depth = self.vlm_depth.tower("language") if self.vlm_depth else None
        for i in range(16):
            p = f"{_TEXT}.layers.{i}"
            before = x
            reuse = depth.decision(i) if depth else None
            if reuse and reuse.mode == "block":
                x = depth.apply(i, x)
            else:
                a = p + ".self_attn"
                q, k, v = self._project(
                    a + ".q_proj",
                    x,
                    mode="rmsnorm",
                    weight=self.weight(p + ".input_layernorm.weight"),
                    eps=1e-6,
                )
                q, k, v = q.view(-1, 16, 128), k.view(-1, 8, 128), v.view(-1, 8, 128)
                if self.fused_qk_norm:
                    plan = self.attention_plans["language"]
                    qwen_qk_rope_into(q, k, v, self.weight(a + ".q_norm.weight"),
                                      self.weight(a + ".k_norm.weight"), self.cosine, self.sine, plan)
                    y = plan.run().reshape(-1, 2048)
                else:
                    q = self._rms(q, a + ".q_norm")
                    k = self._rms(k, a + ".k_norm")
                    y = self._attend("language", q, k, v, angles=(self.cosine, self.sine))
                attn_delta = self._project(a + ".o_proj", y)
                x = x + attn_delta
                if reuse:
                    if reuse.mode != "ffn":
                        raise ValueError("GR00T VLM reuse supports only block and ffn modes")
                    x = depth.apply(i, x)
                else:
                    ffn_delta = self._project(
                        p + ".mlp.gate_proj",
                        x,
                        mode="rmsnorm",
                        weight=self.weight(p + ".post_attention_layernorm.weight"),
                        eps=1e-6,
                    )
                    x = x + ffn_delta
            if i < len(taps):
                x.index_copy_(0, self.image_slots, x.index_select(0, self.image_slots) + taps[i])
            if depth and reuse is None:
                if depth.calibrating:
                    depth.observe(i, before, attn_delta, ffn_delta, x)
                else:
                    depth.store(i, attn_delta, ffn_delta)
        # GR00T reads hidden_states[-1] from Qwen3VLForConditionalGeneration.
        # Transformers records the output of the last retained decoder layer;
        # the vocabulary RMSNorm is downstream of this action-conditioning tap.
        return x

    def _ffn(self, x, prefix, *, anchor=False, affine=False):
        fuse = self.use_unary_epilogue("vlsa" if affine else "action")
        norm = self._norm_params(prefix + ".norm3", 1e-5) if affine else {"eps": 1e-5}
        h = self._project(prefix + ".ff.net.0.proj", x, mode="layernorm", anchor=anchor,
                          activation="gelu_tanh" if fuse else "identity", **norm)
        return self._project(prefix + ".ff.net.2", h,
                             mode="identity" if fuse else "gelu_tanh", anchor=anchor)

    def vision_language(self):
        x = self._language(*self._vision())
        x = F.layer_norm(x, (2048,), **self._norm_params("action_head.vlln", 1e-5))
        depth = self.vlm_depth.tower("vlsa") if self.vlm_depth else None
        for i in range(4):
            p = f"{_VLSA}.transformer_blocks.{i}"
            before = x
            reuse = depth.decision(i) if depth else None
            if reuse and reuse.mode == "block":
                x = depth.apply(i, x)
                continue
            qkv = self._project(
                p + ".attn1.to_q", x, mode="layernorm", out=self.qkv_destinations.get("vlsa"),
                **self._norm_params(p + ".norm1", 1e-5)
            )
            attn_delta = self._project(p + ".attn1.to_out.0", self._attend("vlsa", *qkv))
            x = x + attn_delta
            if reuse:
                if reuse.mode != "ffn":
                    raise ValueError("GR00T VLM reuse supports only block and ffn modes")
                x = depth.apply(i, x)
                continue
            ffn_delta = self._ffn(x, p, affine=True)
            x = x + ffn_delta
            if depth:
                if depth.calibrating:
                    depth.observe(i, before, attn_delta, ffn_delta, x)
                else:
                    depth.store(i, attn_delta, ffn_delta)
        if self.fused_cross_kv:
            text = x.index_select(0, self.text_slots)
            image = x.index_select(0, self.image_slots)
        for i in range(0, 32, 2):
            # Cross-attention alternates text and image tokens. Select source
            # rows once, then retain K/V for every flow step within this query.
            cache = getattr(self, f"cross_{i}")
            a = f"{_DIT}.transformer_blocks.{i}.attn1"
            if self.fused_cross_kv:
                k, v = self._project(a + ".to_k", image if i % 4 else text)
                cache[0].copy_(k)
                cache[1].copy_(v)
            else:
                source = x.index_select(0, self.image_slots if i % 4 else self.text_slots)
                for j, field in enumerate(("k", "v")):
                    cache[j].copy_(self._project(a + ".to_" + field, source))
        self.state_feature.copy_(
            self._embed(
                self._embed(self.robot_state, "state_encoder.layer1").relu(), "state_encoder.layer2"
            )
        )

    def _time_mlp(self, embedding, anchor):
        p = _DIT + ".timestep_encoder.timestep_embedder"
        t = self._project(p + ".linear_1", embedding, anchor=anchor)
        return F.silu(self._project(p + ".linear_2", F.silu(t), anchor=anchor))

    def action(self, mode):
        actions = self.initial_noise
        if self.batch_modulations:
            # These inputs are known before the first flow update. A single
            # live route per batch keeps the anchor precision floor on all rows.
            times = self._time_mlp(self.time_embedding, True)
            modulations = [
                self._project(f"{_DIT}.transformer_blocks.{i}.norm1.linear", times, anchor=True)
                for i in range(32)
            ]
            final = self._project(_DIT + ".proj_out_1", times, anchor=True)
        for step in range(4):
            self.step = step
            anchor = self._precision_anchor(step, mode)
            encoded = self._embed(actions, "action_encoder.W1")
            encoded = torch.cat([encoded, self.action_time[step].expand(40, -1)], dim=1)
            encoded = self._embed(encoded, "action_encoder.W2")
            encoded = self._embed(encoded * encoded.sigmoid(), "action_encoder.W3")
            x = torch.cat(
                [
                    self.state_feature,
                    encoded + self.weight("action_head.position_embedding.weight")[:40],
                ],
                0,
            )
            if not self.batch_modulations:
                t = self._time_mlp(self.time_embedding[step : step + 1], anchor)
            for i in range(32):
                p = f"{_DIT}.transformer_blocks.{i}"
                mod = (modulations[i][step : step + 1] if self.batch_modulations
                       else self._project(p + ".norm1.linear", t, anchor=anchor))
                scale, shift = mod.chunk(2, 1)
                projection_out = self.qkv_destinations.get("self") if i % 2 else None
                if not i % 2 and self.direct_attention and self.fused_cross_kv:
                    projection_out = self.attention_plans[f"cross_{i}"].q.view(41, 1536)
                q = self._project(
                    p + ".attn1.to_q", x, mode="adaln", mod_scale=scale, shift=shift, anchor=anchor,
                    out=projection_out
                )
                if i % 2:
                    attn = self._attend("self", *q)
                elif self.fused_cross_kv:
                    plan = self.attention_plans[f"cross_{i}"]
                    if projection_out is None:
                        plan.q.copy_(q.view_as(plan.q))
                    with graph_l2_window(getattr(self, f"cross_{i}"), self.action_l2_bytes):
                        attn = plan.run().flatten(0, 1).flatten(1)
                else:
                    k, v = getattr(self, f"cross_{i}")
                    attn = self._attend("image" if i % 4 else "text", q, k, v)
                x = x + self._project(p + ".attn1.to_out.0", attn, anchor=anchor)
                if mode == "D2":
                    x = x + self._ffn(x, p, anchor=anchor)
                else:
                    # AlternateVLDiT's AdaLN modulates Q *before* attention. Its
                    # residual has no learned gate. Keep attention live and cache
                    # only the unmodulated FFN, with the checkpoint's unit gate.
                    x = self.reuse.denoising.run_layer(
                        step,
                        i,
                        x,
                        None if self.ffn_only_cache else self.unit_gate,
                        self.unit_gate,
                        None if self.ffn_only_cache else lambda src: self.zero_branch,
                        lambda src, block=p, is_anchor=anchor: self._ffn(
                            src, block, anchor=is_anchor
                        ),
                    )
            mod = (final[step : step + 1] if self.batch_modulations
                   else self._project(_DIT + ".proj_out_1", t, anchor=anchor))
            shift, scale = mod.chunk(2, 1)
            x = self._project(
                _DIT + ".proj_out_2",
                x,
                mode="adaln",
                shift=shift,
                mod_scale=scale,
                eps=1e-6,
                anchor=anchor,
            )
            velocity = self._embed(
                self._embed(x, "action_decoder.layer1").relu(), "action_decoder.layer2"
            )
            actions = actions + 0.25 * velocity[-40:]
        return actions

    def postprocess(self, cpu_numpy, query):
        if self.frontend is not None:
            return self.frontend.decode(cpu_numpy)
        return self.reference_postprocess(cpu_numpy, query)

    def reference_postprocess(self, cpu_numpy, query):
        state = {k: v[None] for k, v in _state_fields(query).items()}
        decoded = self.processor.decode_action(
            cpu_numpy.reshape(1, 40, 132), self.embodiment, state
        )
        return np.concatenate([decoded[k] for k in _FIELDS], axis=-1)[0].astype(np.float32)

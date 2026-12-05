"""CogACT inference over the progressive slice checkpoint.

The released DiT-B prepends a timestep/condition token to the action sequence.
All twelve transformer blocks use ungated residuals. The two CFG branches have
independent attention sequences of length 17.
"""

import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..attention import packed_qkv_buffer, prepare_attention, rope_kv_into, tail_rope_attention_into
from .._ops import check, ptr, stream
from .._runtime import runtime, require
from ..graph_runtime import StaticWorkspaceArena, run_plane0_projection
from .base_adapter import EmboQuantModelAdapter
from .fused_ops import cogact_ddim_step, scaled_residual


_VISION = "model.vision_backbone"
_LANGUAGE = "model.llm_backbone.llm.model"
_PROJECTOR = "model.projector.projector"
_DIT = "model.action_model.net"


class _SelfAttention(nn.Module):
    """Reuse fixed-address Thor FMHA inputs and output across transformer layers."""

    def __init__(self, batch, tokens, heads, dim, device, causal=False, arena=None, direct=False, backend="fmha"):
        super().__init__()
        shape = (batch, tokens, heads, dim)
        if direct:
            packed, operands = packed_qkv_buffer(batch, tokens, heads, dim, device, arena)
            self.register_buffer("packed", packed)
            self.q, self.k, self.v = operands
        else:
            self.packed = None
            for key in ("q", "k", "v"):
                value = (torch.zeros(shape, dtype=torch.bfloat16, device=device) if arena is None else
                         arena.empty(shape, dtype=torch.bfloat16).zero_())
                self.register_buffer(key, value)
        self.plan = prepare_attention(self.q, self.k, self.v, causal=causal, backend=backend, arena=arena)
        for key in ("out", "lse", "workspace"):
            self.register_buffer(key, getattr(self.plan, key))

    def forward(self, parts, rope=None):
        if (self.packed is not None and rope is None and
                all(x.data_ptr() == y.data_ptr() for x, y in zip(parts, (self.q, self.k, self.v), strict=True))):
            return self.plan.run().flatten(0, 1).flatten(1)
        inputs = [x.view(self.q.shape) for x in parts]
        if rope is None:
            for dst, src in zip((self.q, self.k, self.v), inputs, strict=True):
                dst.copy_(src)
        else:
            q, k, v = inputs
            rope_kv_into(q[0], k[0], v[0], *rope, self.q[0], self.k[0], self.v[0])
        return self.plan.run().flatten(0, 1).flatten(1)


def _pil_bicubic_coefficients():
    """Signed 22-bit normalized Catmull-Rom taps for Pillow's 256 -> 224 RGB8 path."""
    scale = 256 / 224
    table = np.zeros((224, 6), dtype=np.int32)
    for dst in range(224):
        center = (dst + 0.5) * scale
        begin = max(0, int(center - 2 * scale + 0.5))
        end = min(256, int(center + 2 * scale + 0.5))
        x = np.abs((np.arange(begin, end) - center + 0.5) / scale)
        taps = np.where(x < 1, ((1.5 * x - 2.5) * x * x + 1),
                        np.where(x < 2, -0.5 * (((x - 5) * x + 8) * x - 4), 0.0))
        taps *= (1 << 22) / taps.sum()
        table[dst, 0] = begin
        table[dst, 1:1 + len(taps)] = np.trunc(taps + np.copysign(0.5, taps)).astype(np.int32)
    return table


def _cogact_pixels_into(pixels, coeffs, dino, siglip):
    device = pixels.device
    require(pixels, (256, 256, 3), torch.uint8, device, "front RGB")
    require(coeffs, (224, 6), torch.int32, device, "bicubic coefficients")
    for out in (dino, siglip):
        require(out, (1, 3, 224, 224), torch.bfloat16, device, "tower pixels")
    with torch.cuda.device(device):
        check(runtime().ms_cogact_pixels(ptr(pixels), ptr(coeffs), ptr(dino), ptr(siglip), stream(device)))


def _ddim_coefficients():
    # Upstream squaredcos_cap_v2 with 100 diffusion steps and "ddim10" spacing.
    t = np.arange(101, dtype=np.float64) / 100
    curve = np.cos((t + 0.008) / 1.008 * np.pi / 2) ** 2
    betas = np.minimum(1 - curve[1:] / curve[:-1], 0.999)
    alpha = np.cumprod(1 - betas)[::10]
    previous = np.concatenate(([1.0], alpha[:-1]))
    return tuple(
        tuple(float(np.float32(x)) for x in row)
        for row in zip(np.sqrt(1 / alpha)[::-1], np.sqrt(1 / alpha - 1)[::-1],
                       np.sqrt(previous)[::-1], np.sqrt(1 - previous)[::-1])
    )


class CogACTAdapter(EmboQuantModelAdapter):
    model_name = "cogact"
    reuse_shape = (12, 34, 768, 10)
    text_capacity = 31  # 256 patches plus 31 tokens in the frozen LIBERO prompts.

    def fusion_groups(self, keys):
        for i in range(32):
            block = f"{_LANGUAGE}.layers.{i}"
            yield "qkv", tuple(f"{block}.self_attn.{op}_proj.weight" for op in ("q", "k", "v"))
            yield "swiglu", tuple(f"{block}.mlp.{op}_proj.weight" for op in ("gate", "up", "down"))

    def setup(self):
        from transformers import LlamaTokenizerFast

        depth_policies = self.config.get("vlm_depth_reuse", {}).get("towers", {})
        if any(policy.get("mode", "block") not in ("block", "ffn") for policy in depth_policies.values()):
            raise ValueError("CogACT VLM reuse supports only block and ffn modes")
        self.tokenizer = LlamaTokenizerFast.from_pretrained(
            self.model_config["tokenizer"], local_files_only=True
        )
        vocab_size = ((len(self.tokenizer) + 63) // 64) * 64
        if self.weights.inventory[f"{_LANGUAGE}.embed_tokens.weight"][0] != vocab_size:
            raise ValueError("the CogACT checkpoint vocabulary does not match the tokenizer")
        stats_path = Path(self.model_config["checkpoint"]) / "dataset_statistics.json"
        self.dataset_statistics = json.loads(stats_path.read_text())
        key = self.model_config.get("unnorm_key")
        if key is None:
            keys = self.dataset_statistics.keys()
            key = next((name for name in ("libero_10_no_noops", "libero_object_no_noops", "fractal20220817_data")
                        if name in keys), None)
            if key is None and len(keys) == 1:
                key = next(iter(keys))
        self.set_unnorm_key(key)
        configured_capacity = self.config.get("tuning", {}).get("text_capacity")
        if configured_capacity is not None:
            self.text_capacity = int(configured_capacity)

        def reserve(name, shape, dtype=torch.bfloat16):
            self.register_buffer(name, torch.empty(shape, dtype=dtype, device=self.device))

        reserve("dino_pixels", (1, 3, 224, 224))
        reserve("siglip_pixels", (1, 3, 224, 224))
        reserve("last_token", (1,), torch.int64)
        reserve("cognition", (1, 4096))
        reserve("noise", (16, 7), torch.float32)
        reserve("unit_gate", (768,))
        self.unit_gate.fill_(1)
        tuning = self.config.get("tuning", {})
        self.gpu_pixels = tuning.get("gpu_image_preprocessing", False)
        self.fused_updates = tuning.get("fused_updates", False)
        self.dual_vision = tuning.get("dual_stream_vision_dino_siglip", False)
        self.batch_timesteps = tuning.get("batch_time_embeddings", False)
        self.exact_tail_slicing = tuning.get("exact_tail_slicing", False)
        lang_tower = self.vlm_depth.tower("language") if self.vlm_depth is not None else None
        if self.exact_tail_slicing and lang_tower is not None:
            if 31 in lang_tower.critical and 31 not in lang_tower.kv_only:
                lang_tower.kv_only = lang_tower.kv_only | {31}
                lang_tower._observed_layers = tuple(i for i in lang_tower._observed_layers if i != 31)
        self.action_l2_bytes = tuning.get("action_l2_bytes", 0)
        if self.action_l2_bytes:
            names = ("attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2")
            self.action_plane_bytes = sum(
                self.weight(f"{_DIT}.blocks.{i}.{op}.weight").planes[0].nbytes
                for i in range(12) for op in names
            )
        self._text_cache = {}
        if self.gpu_pixels:
            reserve("raw_pixels", (256, 256, 3), torch.uint8)
            self.register_buffer("resize_coefficients", torch.from_numpy(_pil_bicubic_coefficients())
                                 .to(self.device))
        dino_arena = siglip_arena = None
        if self.dual_vision:
            self.vision_stream = torch.cuda.Stream(device=self.device)
            self.vision_fork = torch.cuda.Event()
            self.vision_join = torch.cuda.Event()
            dino_arena, siglip_arena = (StaticWorkspaceArena(4 << 20, device=self.device)
                                        for _ in range(2))
            self.register_buffer("dino_workspace", dino_arena.storage)
            self.register_buffer("siglip_workspace", siglip_arena.storage)
            reserve("siglip_features", (256, 1152))
        direct = tuning.get("direct_attention_inputs", False)
        backend = tuning.get("fmha_backend", "fmha")
        self.dino_attention = _SelfAttention(1, 261, 16, 64, self.device, arena=dino_arena, direct=direct, backend=backend)
        self.siglip_attention = _SelfAttention(1, 256, 16, 72, self.device, arena=siglip_arena, direct=direct, backend=backend)
        self.dit_attention = _SelfAttention(2, 17, 12, 64, self.device, direct=direct, backend=backend)
        self.reserve_query_layout(self.text_capacity)
        # Match upstream's CPU construction of float32 sinusoidal frequencies.
        freq = torch.exp(-math.log(10000) * torch.arange(128, dtype=torch.float32) / 128)
        angles = torch.arange(90, -1, -10)[:, None] * freq
        self.register_buffer("time_encoding", torch.cat([angles.cos(), angles.sin()], dim=1)
                             .to(device=self.device, dtype=torch.bfloat16))
        self.ddim = _ddim_coefficients()

    def set_unnorm_key(self, key):
        if not isinstance(key, str) or key not in self.dataset_statistics:
            available = ", ".join(sorted(self.dataset_statistics))
            raise ValueError(f"unknown CogACT unnorm_key {key!r}. Available keys are {available}")
        stats = self.dataset_statistics[key]["action"]
        low, high = (np.asarray(stats[name]) for name in ("q01", "q99"))
        mask = np.asarray(stats.get("mask", [True] * 7), dtype=bool)
        if (low.shape != (7,) or high.shape != (7,) or mask.shape != (7,)
                or not np.isfinite(low).all() or not np.isfinite(high).all() or np.any(low > high)):
            raise ValueError(f"invalid CogACT action statistics for {key!r}")
        self.low, self.high, self.unnorm_mask = low, high, mask
        self.unnorm_key = key

    def _prompt_tokens(self, instruction):
        ids = self._text_cache.get(instruction)
        if ids is None:
            prompt = f"In: What action should the robot take to {instruction.lower()}?\nOut:"
            ids = self.tokenizer.encode(prompt, add_special_tokens=True) + [29871, 2]
            if len(self._text_cache) >= 32:
                self._text_cache.pop(next(iter(self._text_cache)))
            self._text_cache[instruction] = ids
        return ids

    @property
    def current_query_layout(self):
        return self.text_capacity

    def query_layout(self, query):
        needed = len(self._prompt_tokens(query.instruction))
        if needed <= self.text_capacity:
            return self.text_capacity
        # Once a LIBERO prompt exceeds the tuned 31-token layout, step to 64
        # so causal padding avoids recapturing for subsequent tasks.
        if any(name.startswith("libero_") for name in self.dataset_statistics):
            return max(64, needed)
        return needed

    @torch.inference_mode()
    def reserve_query_layout(self, capacity):
        if capacity > 256:
            raise ValueError("CogACT supports up to 256 prompt tokens")
        self.text_capacity = capacity
        self._staged_text = {}
        self.register_buffer("text_ids", torch.empty(capacity, dtype=torch.int64, device=self.device))
        self.language_attention = _SelfAttention(
            1, 256 + capacity, 32, 128, self.device, causal=True,
            backend=self.tuning.get("fmha_backend", "fmha"),
        )
        position = torch.arange(256 + capacity, device=self.device, dtype=torch.float32)
        rotary_freq = 10000 ** (-torch.arange(64, device=self.device, dtype=torch.float32) / 64)
        angles = position[:, None] * rotary_freq
        self.register_buffer("rope_cos", angles.cos().bfloat16())
        self.register_buffer("rope_sin", angles.sin().bfloat16())
        self._seal_inventory()

    def stage_inputs(self, query):
        if self.gpu_pixels:
            self.raw_pixels.copy_(torch.from_numpy(query.front), non_blocking=True)
        else:
            from PIL import Image
            rgb = Image.fromarray(query.front).resize((224, 224), Image.Resampling.BICUBIC)
            pixels = torch.from_numpy(np.array(rgb)).permute(2, 0, 1).float().div_(255)
            mean = pixels.new_tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
            std = pixels.new_tensor((0.229, 0.224, 0.225)).view(3, 1, 1)
            self.dino_pixels.copy_(((pixels - mean) / std).bfloat16()[None])
            self.siglip_pixels.copy_(((pixels - 0.5) / 0.5).bfloat16()[None])
        ids = self._prompt_tokens(query.instruction)
        if len(ids) > self.text_capacity:
            raise ValueError(f"prompt has {len(ids)} tokens, captured capacity is {self.text_capacity}")
        staged = self._staged_text.get(query.instruction)
        if staged is None:
            if len(self._staged_text) >= 32:
                self._staged_text.pop(next(iter(self._staged_text)))
            staged = (torch.tensor(ids + [0] * (self.text_capacity - len(ids))),
                      torch.tensor([256 + len(ids) - 1]))
            self._staged_text[query.instruction] = staged
        self.text_ids.copy_(staged[0])
        self.last_token.copy_(staged[1])
        self.noise.copy_(torch.from_numpy(query.noise.reshape(16, 7).copy()))

    def _vision_tower(self, tower, pixels, attention, blocks):
        root = f"{_VISION}.{tower}_featurizer"
        weight = self.weight
        proj = self.project
        patch = F.conv2d(pixels, weight(f"{root}.patch_embed.proj.weight"),
                         weight(f"{root}.patch_embed.proj.bias"), stride=14)
        x = patch.flatten(2).transpose(1, 2) + weight(f"{root}.pos_embed")
        dino = tower == "dino"
        if dino:
            x = torch.cat((weight(f"{root}.cls_token"), weight(f"{root}.reg_token"), x), dim=1)
        x = x[0].contiguous()
        depth = self.vlm_depth.tower(tower) if self.vlm_depth else None
        token_groups = {"patch": slice(5 if dino else 0, None)}

        def residual(src, branch, gamma_name, collect_delta):
            if not dino:
                return src + branch, branch
            gamma = weight(gamma_name)
            if self.fused_updates and not collect_delta:
                return scaled_residual(src, branch, gamma), None
            delta = branch * gamma
            return src + delta, delta

        # The OpenVLA feature extractor requests the penultimate, unnormalized block.
        for i in range(blocks - 1):
            block = f"{root}.blocks.{i}"
            before = x
            reuse = depth.decision(i) if depth else None
            if reuse and reuse.mode == "block":
                x = depth.apply(i, x)
                continue
            collect_delta = depth is not None and depth.needs_delta(i)
            qkv = proj(f"{block}.attn.qkv.weight", x, mode="layernorm", out=attention.packed,
                       weight=weight(f"{block}.norm1.weight"), bias=weight(f"{block}.norm1.bias"),
                       eps=1e-6)
            a = proj(f"{block}.attn.proj.weight", attention(qkv.chunk(3, dim=-1)))
            x, attn_delta = residual(x, a, f"{block}.ls1.gamma", collect_delta)
            if reuse:
                if reuse.mode != "ffn":
                    raise ValueError("CogACT VLM reuse supports only block and ffn modes")
                x = depth.apply(i, x)
                continue
            fuse_vision = self.use_unary_epilogue("vision") or self.use_unary_epilogue(tower)
            h = proj(f"{block}.mlp.fc1.weight", x, mode="layernorm",
                     activation="gelu" if fuse_vision else "identity",
                     weight=weight(f"{block}.norm2.weight"), bias=weight(f"{block}.norm2.bias"),
                     eps=1e-6)
            h = proj(f"{block}.mlp.fc2.weight", h, mode="identity" if fuse_vision else "gelu")
            x, ffn_delta = residual(x, h, f"{block}.ls2.gamma", collect_delta)
            if collect_delta:
                if depth.calibrating:
                    depth.observe(i, before, attn_delta, ffn_delta, x, token_groups=token_groups)
                else:
                    depth.store(i, attn_delta, ffn_delta)
        return x[5:] if dino else x

    def vision_language(self):
        if self.gpu_pixels:
            _cogact_pixels_into(self.raw_pixels, self.resize_coefficients, self.dino_pixels, self.siglip_pixels)
        if self.dual_vision:
            main = torch.cuda.current_stream(self.device)
            self.vision_fork.record(main)
            self.vision_stream.wait_event(self.vision_fork)
        # Submit the towers in calibration order. Both streams depend only on
        # the fork until the projector consumes their final patch features.
        dino = self._vision_tower("dino", self.dino_pixels, self.dino_attention, 24)
        if self.dual_vision:
            with torch.cuda.stream(self.vision_stream):
                result = self._vision_tower("siglip", self.siglip_pixels, self.siglip_attention, 27)
                self.siglip_features.copy_(result)
                self.vision_join.record(self.vision_stream)
            main.wait_event(self.vision_join)
            siglip = self.siglip_features
        else:
            siglip = self._vision_tower("siglip", self.siglip_pixels, self.siglip_attention, 27)
        vision = torch.cat((dino, siglip), dim=-1)
        fuse_proj = self.use_unary_epilogue("projector")
        for i in (0, 2, 4):
            vision = self.project(
                f"{_PROJECTOR}.{i}.weight",
                vision,
                activation="gelu" if (fuse_proj and i != 4) else "identity",
            )
            if i != 4 and not fuse_proj:
                vision = F.gelu(vision)
        text = F.embedding(self.text_ids, self.weight(f"{_LANGUAGE}.embed_tokens.weight"))
        x = torch.cat((text[:1], vision, text[1:]), dim=0)
        depth = self.vlm_depth.tower("language") if self.vlm_depth else None
        token_groups = None
        if depth and depth.calibrating:
            token_groups = {
                "valid": torch.arange(x.size(0), device=x.device) <= self.last_token,
                "patch": slice(1, 257),
                "last_token": self.last_token,
            }
        for i in range(32):
            layer = f"{_LANGUAGE}.layers.{i}"
            if i == 31 and self.exact_tail_slicing:
                last = self._language_tail(layer, x).float()
                normalized = last * torch.rsqrt(last.square().mean(dim=-1, keepdim=True) + 1e-5)
                self.cognition.copy_(normalized.bfloat16() * self.weight(f"{_LANGUAGE}.norm.weight"))
                return self.cognition
            before = x
            reuse = depth.decision(i) if depth else None
            if reuse and reuse.mode == "block":
                x = depth.apply(i, x)
                continue
            parts = self.project(f"{layer}.self_attn.q_proj.weight", x, mode="rmsnorm",
                                 weight=self.weight(f"{layer}.input_layernorm.weight"), eps=1e-5)
            attended = self.language_attention(parts, (self.rope_cos, self.rope_sin))
            attn_delta = self.project(f"{layer}.self_attn.o_proj.weight", attended)
            x = x + attn_delta
            if reuse:
                if reuse.mode != "ffn":
                    raise ValueError("CogACT VLM reuse supports only block and ffn modes")
                x = depth.apply(i, x)
                continue
            ffn_delta = self.project(f"{layer}.mlp.gate_proj.weight", x, mode="rmsnorm",
                                     weight=self.weight(f"{layer}.post_attention_layernorm.weight"), eps=1e-5)
            x = x + ffn_delta
            if depth:
                if depth.calibrating:
                    depth.observe(i, before, attn_delta, ffn_delta, x, token_groups=token_groups)
                else:
                    depth.store(i, attn_delta, ffn_delta)
        last = x.index_select(0, self.last_token).float()
        normalized = last * torch.rsqrt(last.square().mean(dim=-1, keepdim=True) + 1e-5)
        self.cognition.copy_(normalized.bfloat16() * self.weight(f"{_LANGUAGE}.norm.weight"))
        return self.cognition

    def _language_tail(self, layer, x):
        norm_w = self.weight(f"{layer}.input_layernorm.weight")
        kv, qkv_route = self.project(
            f"{layer}.self_attn.q_proj.weight",
            x,
            mode="rmsnorm",
            weight=norm_w,
            eps=1e-5,
            output_rows=(4096, 12288),
            return_route=True,
        )
        x_last = x.index_select(0, self.last_token)
        q = self.project(
            f"{layer}.self_attn.q_proj.weight",
            x_last,
            mode="rmsnorm",
            weight=norm_w,
            eps=1e-5,
            output_rows=(0, 4096),
            shared_route=qkv_route,
        )
        attended = tail_rope_attention_into(
            q, kv, self.rope_cos, self.rope_sin, self.last_token,
            heads=32, kv_heads=32, dim=128,
        )
        x_last = x_last + self.project(f"{layer}.self_attn.o_proj.weight", attended)
        x_last = x_last + self.project(
            f"{layer}.mlp.gate_proj.weight",
            x_last,
            mode="rmsnorm",
            weight=self.weight(f"{layer}.post_attention_layernorm.weight"),
            eps=1e-5,
        )
        return x_last

    def _native_linear(self, name, x):
        return F.linear(x, self.weight(f"{name}.weight"), self.weight(f"{name}.bias"))

    def run_projection(self, name, layer, plan):
        if self.action_l2_bytes and name.startswith(_DIT + ".blocks."):
            # Cover every DiT-B base plane when they jointly fit in the
            # requested cache set-aside. A smaller budget scales each window.
            size = layer.planes[0].nbytes
            budget = min(size, self.action_l2_bytes * size // self.action_plane_bytes)
            return run_plane0_projection(layer, plan, budget)
        return plan.run()

    def _time_embedding(self, features, anchor):
        t = self.project(f"{_DIT}.t_embedder.mlp.0.weight", features, anchor=anchor)
        return self.project(f"{_DIT}.t_embedder.mlp.2.weight", F.silu(t), anchor=anchor)

    def _dit_block(self, i, step, x, mode):
        root = f"{_DIT}.blocks.{i}"
        anchor = step in self.anchors

        def attention(residual):
            qkv = self.project(f"{root}.attn.qkv.weight", residual, mode="layernorm", out=self.dit_attention.packed,
                               eps=1e-6, anchor=anchor)
            a = self.dit_attention(qkv.chunk(3, dim=-1))
            return self.project(f"{root}.attn.proj.weight", a, anchor=anchor)

        def ffn(residual):
            fuse_action = self.use_unary_epilogue("action")
            h = self.project(f"{root}.mlp.fc1.weight", residual, mode="layernorm",
                             activation="gelu_tanh" if fuse_action else "identity",
                             eps=1e-6, anchor=anchor)
            return self.project(f"{root}.mlp.fc2.weight", h,
                                mode="identity" if fuse_action else "gelu_tanh", anchor=anchor)

        # The condition enters as a token. It must mix into the action positions
        # at every step, including steps that reuse later residual branches.
        if mode == "D2" or i == 0:
            x = x + attention(x)
            return x + ffn(x)
        return self.reuse.denoising.run_layer(step, i, x, self.unit_gate, self.unit_gate,
                                               attention, ffn)

    def action(self, mode):
        conditions = torch.cat((self.cognition, self.weight(f"{_DIT}.z_embedder.uncondition")))
        z = self.project(f"{_DIT}.z_embedder.linear.weight", conditions)
        times = self._time_embedding(self.time_encoding, True) if self.batch_timesteps else None
        sample = self.noise
        for step, (inv, inv_minus_one, sqrt_prev, sigma_prev) in enumerate(self.ddim):
            self.step = step
            anchor = step in self.anchors
            t = (times[step:step + 1] if times is not None else
                 self._time_embedding(self.time_encoding[step:step + 1], anchor))
            action = self._native_linear(f"{_DIT}.x_embedder.linear", sample.bfloat16())
            x = torch.cat(((t + z)[:, None, :], action.expand(2, -1, -1)), dim=1)
            x = (x + self.weight(f"{_DIT}.positional_embedding")).view(34, 768)
            for i in range(12):
                x = self._dit_block(i, step, x, mode)
            x = F.layer_norm(x, (768,), eps=1e-6)
            eps = self._native_linear(f"{_DIT}.final_layer.linear", x).view(2, 17, 7)
            if self.fused_updates:
                sample = cogact_ddim_step(eps, sample, self.ddim[step])
                continue
            eps = eps[:, 1:]
            guided = eps[1].float() + 1.5 * (eps[0].float() - eps[1].float())
            # Reconstruct x0 and epsilon in the same order as the reference DDIM (eta=0).
            pred_x0 = inv * sample - inv_minus_one * guided
            eps_from_x0 = (inv * sample - pred_x0) / inv_minus_one
            sample = sqrt_prev * pred_x0 + sigma_prev * eps_from_x0
        return sample

    def postprocess(self, cpu_numpy, query):
        normalized = np.clip(cpu_numpy, -1, 1)
        normalized[:, 6] = (normalized[:, 6] >= 0.5)
        return np.where(self.unnorm_mask, (normalized + 1) * 0.5 * (self.high - self.low) + self.low,
                        normalized)

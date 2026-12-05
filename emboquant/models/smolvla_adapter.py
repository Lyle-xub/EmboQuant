"""SmolVLA LIBERO inference with batched vision and a cached action prefix."""

from collections import defaultdict
from contextlib import contextmanager
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from ..attention import prepare_attention, resize_normalize_into, rope_kv_into, smolvla_attention_into
from .._ops import check, ptr, stream
from .._runtime import runtime
from ..graph_runtime import FlatGraphRunner, graph_l2_window, run_plane0_projection
from .base_adapter import EmboQuantModelAdapter


_VLM = "model.vlm_with_expert.vlm.model"
_VISION = _VLM + ".vision_model"
_TEXT = _VLM + ".text_model"
_EXPERT = "model.vlm_with_expert.lm_expert"
_CONNECTOR = _VLM + ".connector.modality_projection.proj.weight"
_VISION_LAYERS = 12
_TEXT_LAYERS = 16
_VISION_ROWS = 2 * 32 * 32
_IMAGE_TOKENS = 128
_LANGUAGE_TOKENS = 48
_PREFIX_ROWS = _IMAGE_TOKENS + _LANGUAGE_TOKENS + 1
_CHUNK_SIZE = 50
_ACTION_DIM = 32
_STEPS = 10
_HEAD_DIM = 64
_Q_HEADS = 15
_KV_HEADS = 5


def _projections(block, parts):
    return tuple(block + f".{part}_proj.weight" for part in parts)


class SmolVLAAdapter(EmboQuantModelAdapter):
    model_name = "smolvla"
    reuse_shape = (_TEXT_LAYERS, _CHUNK_SIZE, 720, _STEPS)
    depth_arena_mib = 11
    preserve_native_weight_dtype = True
    current_query_layout = _PREFIX_ROWS

    def query_layout(self, query):
        return self.current_query_layout

    def reserve_query_layout(self, layout):
        if layout != self.current_query_layout:
            raise ValueError(f"SmolVLA captures a fixed {_PREFIX_ROWS}-row prefix")

    def checkpoint_weights_path(self):
        path = Path(self.model_config["checkpoint"])
        return path / "model.safetensors" if path.is_dir() else path

    def fusion_groups(self, keys):
        for layer in range(_VISION_LAYERS):
            yield "qkv", _projections(f"{_VISION}.encoder.layers.{layer}.self_attn", "qkv")
        for layer in range(_TEXT_LAYERS):
            text = f"{_TEXT}.layers.{layer}"
            expert = f"{_EXPERT}.layers.{layer}"
            if layer == _TEXT_LAYERS - 1 and self.tuning.get("final_prefix_kv_only", False):
                yield "kv", _projections(text + ".self_attn", "kv")
            else:
                yield "qkv", _projections(text + ".self_attn", "qkv")
            if layer % 2 == 0:
                yield "qkv", _projections(expert + ".self_attn", "qkv")
            for block in (text, expert):
                yield "swiglu", _projections(block + ".mlp", ("gate", "up", "down"))

    def setup(self):
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_config["tokenizer"], local_files_only=True)
        self.tokenizer.padding_side = "right"
        checkpoint = self.checkpoint_weights_path().parent
        pre = load_file(checkpoint / "policy_preprocessor_step_5_normalizer_processor.safetensors")
        post = load_file(checkpoint / "policy_postprocessor_step_0_unnormalizer_processor.safetensors")
        self.state_mean = pre["observation.state.mean"].numpy()
        self.state_scale = pre["observation.state.std"].numpy() + np.float32(1e-8)
        self.action_mean = post["action.mean"].numpy()
        self.action_scale = post["action.std"].numpy()
        self._text_cache = {}
        self._profiling_events = None
        self.gpu_pixels = self.tuning.get("gpu_image_preprocessing", True)
        self.static_attention = self.tuning.get("static_attention", True)
        self.copy_vision_attention_output = self.tuning.get("smolvla_copy_vision_attention_output", False)
        self.final_prefix_kv_only = self.tuning.get("final_prefix_kv_only", False)
        fused_attention = self.tuning.get("smolvla_fused_attention", True)
        runtime_library = runtime()
        fused_available = hasattr(runtime_library, "ms_smolvla_attention")
        self.fused_prefix_attention = fused_available and self.tuning.get("smolvla_fused_prefix_attention", fused_attention)
        self.fused_expert_attention = fused_available and self.tuning.get("smolvla_fused_expert_attention", fused_attention)
        self.fused_prefix_rope = self.tuning.get("smolvla_fused_prefix_rope", False) and hasattr(
            runtime_library, "ms_smolvla_prefix_rope"
        )
        self.expanded_prefix_kv = (self.fused_prefix_rope and not self.fused_prefix_attention
                                   and self.tuning.get("smolvla_prefix_rope_expand", False)
                                   and hasattr(runtime_library, "ms_smolvla_prefix_rope_expand"))
        self.fused_rope = self.tuning.get("fused_rope", False) and not (
            self.fused_prefix_attention or self.fused_expert_attention or self.fused_prefix_rope
        )
        self.action_l2_bytes = self.tuning.get("action_l2_bytes", 0)
        self.action_l2_planes = self.tuning.get("smolvla_action_l2_planes", 1)
        self.action_plane_bytes = 0
        if self.action_l2_bytes:
            for name in self.weights.logical_banks:
                if name.startswith(_EXPERT + ".layers."):
                    layer = self.weight(name)
                    self.action_plane_bytes += layer.planes[:self.action_l2_planes].nbytes
                    if hasattr(layer, "down"):
                        self.action_plane_bytes += layer.down.planes[:self.action_l2_planes].nbytes
        self.fused_residual = self.tuning.get("smolvla_fused_residual", False)
        self.round_residual = self.tuning.get("smolvla_round_residual", False)
        if self.round_residual and not hasattr(runtime(), "ms_gemm_round_residual"):
            self.fused_residual = False
        self.smolvla_patch = self.gpu_pixels and self.tuning.get("smolvla_fused_patch", False)
        self.channels_last_patch = (self.gpu_pixels and self.tuning.get("smolvla_channels_last_patch", False)
                                    and hasattr(runtime_library, "ms_smolvla_resize_channels_last"))
        self.smolvla_shuffle = self.tuning.get("smolvla_fused_shuffle", False)
        self.smolvla_euler = self.tuning.get("smolvla_fused_euler", False)
        self.smolvla_silu = self.tuning.get("smolvla_fused_silu", False)
        self.smolvla_embed = self.tuning.get("smolvla_fused_embed", False)

        self._setup_input_buffers()
        if self.smolvla_patch:
            self._buffer("patch_rows", (_VISION_ROWS, 768))
        else:
            pixel_format = torch.channels_last if self.channels_last_patch else torch.contiguous_format
            self._buffer("pixels", (2, 3, 512, 512), memory_format=pixel_format)
        if self.smolvla_shuffle:
            self._buffer("connector_rows", (_IMAGE_TOKENS, 12288))
        if self.smolvla_euler:
            self._buffer("euler_sample", (_CHUNK_SIZE, _ACTION_DIM), torch.float32)
        if self.smolvla_embed:
            self._buffer("action_embedding", (_CHUNK_SIZE, 1440))
        self._buffer("reuse_gate", (720,)).fill_(1)
        self._buffer("image_embed_scale", ()).fill_(math.sqrt(960))

        # LeRobot computes the frozen Euler schedule from Python scalars and
        # casts each time to FP32 before evaluating its FP64 Fourier features.
        t = torch.tensor([1.0 - i / _STEPS for i in range(_STEPS)], dtype=torch.float32)
        fraction = torch.linspace(0, 1, 360, dtype=torch.float64)
        period = 0.004 * (4.0 / 0.004) ** fraction
        phase = t[:, None] * (1.0 / period * (2 * math.pi))
        self.register_buffer("time_features", torch.cat((phase.sin(), phase.cos()), -1).to(self.device, torch.bfloat16))

        # LeRobot calls its own apply_rope(default max_wavelength=10000),
        # independently of the companion text config's rope_theta=100000.
        pos = torch.arange(_PREFIX_ROWS + _CHUNK_SIZE, dtype=torch.float32)[:, None]
        exponent = (2.0 / _HEAD_DIM) * torch.arange(_HEAD_DIM // 2, dtype=torch.float32)
        angles = pos / 10000 ** exponent
        rope_dtype = torch.bfloat16 if self.fused_rope else torch.float32
        self.register_buffer("rope_cos", angles.cos().to(self.device, rope_dtype))
        self.register_buffer("rope_sin", angles.sin().to(self.device, rope_dtype))
        self.register_buffer("suffix_offsets", torch.arange(_CHUNK_SIZE, device=self.device))
        att = torch.ones((_PREFIX_ROWS, _PREFIX_ROWS), device=self.device, dtype=torch.bool)
        att[:-1, -1] = False
        self.register_buffer("prefix_blocks", att)
        self.register_buffer("suffix_causal", torch.ones(
            (_CHUNK_SIZE, _CHUNK_SIZE), device=self.device, dtype=torch.bool).tril_())
        self._buffer("kv_cache", (_TEXT_LAYERS, 2, _PREFIX_ROWS + _CHUNK_SIZE, _KV_HEADS, _HEAD_DIM))
        self._buffer("prefix_q", (_PREFIX_ROWS, _Q_HEADS, _HEAD_DIM))
        self._buffer("expert_q", (_CHUNK_SIZE, _Q_HEADS, _HEAD_DIM))
        if self.fused_prefix_attention:
            self._buffer("prefix_attn", (_PREFIX_ROWS, _Q_HEADS * _HEAD_DIM))
        if self.expanded_prefix_kv:
            self._buffer("prefix_expanded", (2, _Q_HEADS, _PREFIX_ROWS, _HEAD_DIM))
        if self.fused_expert_attention:
            self._buffer("expert_attn", (_CHUNK_SIZE, _Q_HEADS * _HEAD_DIM))

        if self.static_attention:
            packed = self._buffer("vision_qkv", (_VISION_ROWS, 3 * 768))
            q, k, v = (part.view(2, 1024, 12, 64) for part in packed.chunk(3, -1))
            self.vision_plan = prepare_attention(q, k, v, backend=self.tuning.get("fmha_backend", "sdpa_flash"))
            for name in ("out", "lse", "workspace"):
                self.register_buffer("vision_" + name, getattr(self.vision_plan, name))

    def _buffer(self, name, shape, dtype=torch.bfloat16, *, memory_format=torch.contiguous_format):
        value = torch.empty(shape, dtype=dtype, device=self.device, memory_format=memory_format)
        self.register_buffer(name, value, persistent=False)
        return value

    def _setup_input_buffers(self):
        fields = (
            ("token_ids", (_LANGUAGE_TOKENS,), torch.long),
            ("state", (1, 32), torch.float32),
            ("noise", (_CHUNK_SIZE, _ACTION_DIM), torch.float32),
            ("raw_pixels", (2, 256, 256, 3), torch.uint8),
            ("prefix_valid", (_PREFIX_ROWS,), torch.bool),
        )
        self._input_host = None
        if not self.tuning.get("smolvla_pinned_inputs", True):
            for name, shape, dtype in fields:
                self._buffer(name, shape, dtype)
            self.state.zero_()
            self.prefix_valid.fill_(True)
            return

        size = sum(math.prod(shape) * dtype.itemsize for _, shape, dtype in fields)
        self._input_host = torch.empty(size, dtype=torch.uint8, pin_memory=True)
        self._input_copy = None
        device_inputs = self._buffer("_input_device", (size,), torch.uint8)
        self._input_fields = {}
        offset = 0
        for name, shape, dtype in fields:
            end = offset + math.prod(shape) * dtype.itemsize
            self._input_fields[name] = self._input_host[offset:end].view(dtype).view(shape).numpy()
            self.register_buffer(name, device_inputs[offset:end].view(dtype).view(shape), persistent=False)
            offset = end
        self._input_fields["state"].fill(0)
        self._input_fields["prefix_valid"].fill(True)
        self.state.zero_()
        self.prefix_valid.fill_(True)

    def _prompt(self, instruction):
        text = instruction if instruction.endswith("\n") else instruction + "\n"
        cached = self._text_cache.get(text)
        if cached is None:
            encoded = self.tokenizer(text, max_length=_LANGUAGE_TOKENS, padding="max_length",
                                     truncation=True, return_tensors="pt")
            cached = (encoded.input_ids[0], encoded.attention_mask[0].to(torch.bool))
            self._text_cache[text] = cached
        return cached

    def stage_inputs(self, query):
        tokens, valid = self._prompt(query.instruction)
        images = (query.front, query.wrist)
        if any(image is None or image.shape != (256, 256, 3) for image in images):
            raise ValueError("SmolVLA requires two 256x256 RGB camera views")
        state = np.asarray(query.state, dtype=np.float32).reshape(-1)
        if state.shape != self.state_mean.shape or not np.isfinite(state).all():
            raise ValueError("SmolVLA requires eight finite LIBERO state values")
        state = (state - self.state_mean) / self.state_scale
        noise = query.noise.reshape(_CHUNK_SIZE, _ACTION_DIM)
        if self._input_host is None:
            self.token_ids.copy_(tokens)
            self.prefix_valid[_IMAGE_TOKENS:-1].copy_(valid)
            for i, image in enumerate(images):
                self.raw_pixels[i].copy_(torch.from_numpy(image), non_blocking=True)
            self.state[0, :len(state)].copy_(torch.from_numpy(state))
            self.noise.copy_(torch.from_numpy(noise))
            return

        if self._input_copy is not None:
            self._input_copy.synchronize()
        fields = self._input_fields
        fields["token_ids"][:] = tokens.numpy()
        fields["prefix_valid"][_IMAGE_TOKENS:-1] = valid.numpy()
        fields["raw_pixels"][0], fields["raw_pixels"][1] = images
        fields["state"][0, :len(state)] = state
        fields["noise"][:] = noise
        self._input_device.copy_(self._input_host, non_blocking=True)
        if self._input_copy is None:
            self._input_copy = torch.cuda.Event()
        self._input_copy.record(torch.cuda.current_stream(self.device))

    def _native_linear(self, name, x):
        return F.linear(x, self.weight(name + ".weight"), self.weight(name + ".bias"))

    def _layernorm(self, name):
        return dict(weight=self.weight(name + ".weight"), bias=self.weight(name + ".bias"), eps=1e-6)

    def _rmsnorm(self, name):
        return dict(weight=self.weight(name + ".weight"), eps=1e-5)

    def _vision_attention(self, block, x, *, residual=None):
        parts = self.project(block + ".self_attn.q_proj.weight", x, mode="layernorm",
                             out=self.vision_qkv if self.static_attention else None,
                             **self._layernorm(block + ".layer_norm1"))
        if self.static_attention:
            y = self.vision_plan.run(copy_output=self.copy_vision_attention_output).reshape(_VISION_ROWS, 768)
        else:
            q, k, v = (p.reshape(2, 1024, 12, 64).transpose(1, 2) for p in parts)
            y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(_VISION_ROWS, 768)
        return self.project(block + ".self_attn.out_proj.weight", y, out=residual, residual=residual,
                            round_residual=residual is not None and self.round_residual)

    def _vision(self):
        with self._component("vision_patch_ms"):
            patch = _VISION + ".embeddings.patch_embedding"
            w, b = self.weight(patch + ".weight"), self.weight(patch + ".bias")
            pos = self.weight(_VISION + ".embeddings.position_embedding.weight")
            if self.smolvla_patch:
                x = self.patch_rows
                check(runtime().ms_smolvla_patch(
                    *(ptr(t) for t in (self.raw_pixels, w, b, pos, x)), stream(self.device)))
            else:
                if self.channels_last_patch:
                    check(runtime().ms_smolvla_resize_channels_last(
                        ptr(self.raw_pixels), ptr(self.pixels), stream(self.device)))
                elif self.gpu_pixels:
                    resize_normalize_into(self.raw_pixels, self.pixels, mode="bilinear")
                else:
                    inp = self.raw_pixels.permute(0, 3, 1, 2).float().div_(255)
                    self.pixels.copy_(F.interpolate(inp, size=(512, 512), mode="bilinear",
                                                    align_corners=False) * 2 - 1)
                x = F.conv2d(self.pixels, w, b, stride=16)
                x = (x.flatten(2).transpose(1, 2) + pos).reshape(_VISION_ROWS, 768).contiguous()

        depth = None if self.vlm_depth is None else self.vlm_depth.tower("siglip")
        for layer in range(_VISION_LAYERS):
            decision = None if depth is None else depth.decision(layer)
            if decision is not None and decision.mode == "block":
                with self._component("vision_reuse_ms"):
                    x = depth.apply(layer, x)
                continue
            needs_delta = depth is not None and depth.needs_delta(layer)
            before = x
            block = f"{_VISION}.encoder.layers.{layer}"
            with self._component("vision_attention_ms"):
                residual = x if self.fused_residual and not needs_delta else None
                att = self._vision_attention(block, x, residual=residual)
                x = att if residual is not None else x + att
            if decision is not None:
                with self._component("vision_reuse_ms"):
                    x = depth.apply(layer, x)
                continue
            with self._component("vision_mlp_ms"):
                fuse_vision = self.use_unary_epilogue("vision")
                act = self.project(block + ".mlp.fc1.weight", x, mode="layernorm",
                                   activation="gelu_tanh" if fuse_vision else "identity",
                                   **self._layernorm(block + ".layer_norm2"))
                fc2_mode = "identity" if fuse_vision else "gelu_tanh"
                if residual is not None:
                    x = self.project(block + ".mlp.fc2.weight", act, mode=fc2_mode, out=x, residual=x,
                                     round_residual=self.round_residual)
                    ffn = None
                else:
                    ffn = self.project(block + ".mlp.fc2.weight", act, mode=fc2_mode)
                    x = x + ffn
            self._depth_delta(depth, layer, before, att, ffn, x)

        with self._component("vision_connector_ms"):
            norm = self._layernorm(_VISION + ".post_layernorm")
            if self.smolvla_shuffle:
                rows = self.connector_rows
                check(runtime().ms_smolvla_vision_shuffle(
                    *(ptr(t) for t in (x, norm["weight"], norm["bias"], rows)), stream(self.device)))
            else:
                x = F.layer_norm(x, (768,), **norm)
                # Pack each 4x4 region in row-major patch order, then each camera.
                rows = x.view(2, 8, 4, 8, 4, 768).permute(0, 1, 3, 2, 4, 5).reshape(_IMAGE_TOKENS, 12288)
            return self.project(_CONNECTOR, rows)

    @staticmethod
    def _depth_delta(depth, layer, before, att, ffn, after, *, token_groups=None):
        if depth is not None and depth.needs_delta(layer):
            if depth.calibrating:
                depth.observe(layer, before, att, ffn, after, token_groups=token_groups)
            else:
                depth.store(layer, att, ffn)

    @staticmethod
    def _rotate(x, cos, sin):
        a, b = x.float().chunk(2, -1)
        cos, sin = cos.float()[:, None], sin.float()[:, None]
        return torch.cat((a * cos - b * sin, b * cos + a * sin), -1).to(x.dtype)

    def _rope_append(self, parts, cos, sin, q_out, keys, values, offset=0, *, expanded_kv=None):
        q, k, v = (t.view(t.shape[0], -1, _HEAD_DIM) for t in parts)
        if self.fused_prefix_rope and q.shape[0] == _PREFIX_ROWS:
            smolvla_attention_into(parts, cos, sin, None, keys, values,
                                   q_out.view(_PREFIX_ROWS, _Q_HEADS * _HEAD_DIM),
                                   mode="prefix_rope", expanded_kv=expanded_kv)
            return q_out
        if self.fused_rope:
            return rope_kv_into(q, k, v, cos, sin, q_out, keys, values, offset=offset)
        keys[offset:offset + k.shape[0]].copy_(self._rotate(k, cos, sin))
        values[offset:offset + v.shape[0]].copy_(v)
        return self._rotate(q, cos, sin)

    @staticmethod
    def _attend(q, k, v, mask, *, expanded=False):
        # Fixed-size prefix and suffix masks permit one captured graph for all
        # prompts. Repeat the five KV heads for masked SDPA backends without GQA.
        q = q.transpose(0, 1)[None]
        if expanded:
            k, v = k[None], v[None]
        else:
            k, v = (t.transpose(0, 1).repeat_interleave(_Q_HEADS // _KV_HEADS, dim=0)[None] for t in (k, v))
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).reshape(-1, 960)

    def _cache_cross_attention(self, layer, keys, values):
        block = f"{_EXPERT}.layers.{layer}.self_attn"
        for part, cache in zip("kv", (keys, values), strict=True):
            src = cache[:_PREFIX_ROWS]
            rows = src.view(_PREFIX_ROWS, 320)
            self.project(block + f".{part}_proj.weight", rows, out=rows)

    def _language(self, images):
        images = images * self.image_embed_scale
        text = F.embedding(self.token_ids, self.weight(_TEXT + ".embed_tokens.weight")) * math.sqrt(960)
        state = self._native_linear("model.state_proj", self.state).bfloat16()
        x = torch.cat((images, text, state))
        valid = self.prefix_valid
        depth = None if self.vlm_depth is None else self.vlm_depth.tower("smollm2")
        if not self.fused_prefix_attention:
            mask = self.prefix_blocks & valid[:, None] & valid[None, :]
        if not self.fused_prefix_attention or self.final_prefix_kv_only or depth is not None:
            position_ids = valid.cumsum(0) - 1
            cos, sin = self.rope_cos[position_ids], self.rope_sin[position_ids]
        for layer in range(_TEXT_LAYERS):
            block = f"{_TEXT}.layers.{layer}"
            attn = block + ".self_attn"
            norm = self._rmsnorm(block + ".input_layernorm")
            keys, values = self.kv_cache[layer].unbind(0)
            if self.final_prefix_kv_only and layer == _TEXT_LAYERS - 1:
                k, v = self.project(attn + ".k_proj.weight", x, mode="rmsnorm", **norm)
                keys[:_PREFIX_ROWS].copy_(self._rotate(k.view(_PREFIX_ROWS, _KV_HEADS, _HEAD_DIM), cos, sin))
                values[:_PREFIX_ROWS].copy_(v.view(_PREFIX_ROWS, _KV_HEADS, _HEAD_DIM))
                self._cache_cross_attention(layer, keys, values)
                break

            qkv = self.project(attn + ".q_proj.weight", x, mode="rmsnorm", **norm)
            decision = None if depth is None else depth.decision(layer)
            # Even expert layers concatenate their own rotated K/V with prefix
            # K/V. Odd layers project the already-rotated prefix K and raw V.
            if decision is not None and decision.mode == "kv_only_block":
                self._rope_append(qkv, cos, sin, self.prefix_q, keys, values)
                if layer % 2:
                    self._cache_cross_attention(layer, keys, values)
                x = depth.apply(layer, x)
                continue
            needs_delta = depth is not None and depth.needs_delta(layer)
            before = x
            if self.fused_prefix_attention:
                y = smolvla_attention_into(qkv, self.rope_cos, self.rope_sin, valid, keys, values,
                                           self.prefix_attn, mode="prefix")
            elif self.expanded_prefix_kv:
                expanded_kv = self.prefix_expanded.unbind(0)
                q = self._rope_append(qkv, cos, sin, self.prefix_q, keys, values, expanded_kv=expanded_kv)
                y = self._attend(q, *expanded_kv, mask, expanded=True)
            else:
                q = self._rope_append(qkv, cos, sin, self.prefix_q, keys, values)
                y = self._attend(q, keys[:_PREFIX_ROWS], values[:_PREFIX_ROWS], mask)
            if layer % 2:
                self._cache_cross_attention(layer, keys, values)
            residual = x if self.fused_residual and not needs_delta else None
            att = self.project(attn + ".o_proj.weight", y, out=residual, residual=residual,
                               round_residual=residual is not None and self.round_residual)
            x = att if residual is not None else x + att
            if decision is not None:
                if decision.mode != "ffn":
                    raise ValueError("SmolVLA text depth reuse requires ffn or kv_only_block mode")
                x = depth.apply(layer, x)
                continue
            if residual is not None:
                x = self._ffn(block, x, residual=x)
                ffn = None
            else:
                ffn = self._ffn(block, x)
                x = x + ffn
            self._depth_delta(depth, layer, before, att, ffn, x, token_groups={"valid": valid})

    def vision_language(self):
        images = self._vision()
        with self._component("text_prefix_ms"):
            self._language(images)

    def _ffn(self, block, x, anchor=False, residual=None):
        return self.project(block + ".mlp.gate_proj.weight", x, mode="rmsnorm", anchor=anchor,
                            residual=residual, out=residual,
                            round_residual=residual is not None and self.round_residual,
                            **self._rmsnorm(block + ".post_attention_layernorm"))

    def _expert_attention(self, layer, block, x, anchor, cos, sin, full_mask, cross_mask, *, residual=None):
        attn = block + ".self_attn"
        norm = self._rmsnorm(block + ".input_layernorm")
        parts = self.project(attn + ".q_proj.weight", x, mode="rmsnorm", anchor=anchor, **norm)
        keys, values = self.kv_cache[layer].unbind(0)
        kv_budget = max(0, self.action_l2_bytes - self.action_plane_bytes) // _TEXT_LAYERS
        with graph_l2_window(self.kv_cache[layer], kv_budget):
            if self.fused_expert_attention:
                y = smolvla_attention_into(parts, self.rope_cos, self.rope_sin, self.prefix_valid,
                                           keys, values, self.expert_attn, mode="cross" if layer % 2 else "self")
            elif layer % 2:
                q = parts.view(_CHUNK_SIZE, _Q_HEADS, _HEAD_DIM)
                # Native cross-attention subtracts the smallest suffix position.
                q = self._rotate(q, self.rope_cos[:_CHUNK_SIZE], self.rope_sin[:_CHUNK_SIZE])
                y = self._attend(q, keys[:_PREFIX_ROWS], values[:_PREFIX_ROWS], cross_mask)
            else:
                q = self._rope_append(parts, cos, sin, self.expert_q, keys, values, offset=_PREFIX_ROWS)
                y = self._attend(q, keys, values, full_mask)
        return self.project(attn + ".o_proj.weight", y, anchor=anchor, out=residual, residual=residual,
                            round_residual=residual is not None and self.round_residual)

    def run_projection(self, name, layer, plan):
        if self.action_l2_bytes and self._running_action and name.startswith(_EXPERT + ".layers."):
            # Gate/up and down are views into separate banks. Cover both fully
            # when all action weights fit, otherwise allocate each proportionally.
            return run_plane0_projection(layer, plan, self.action_l2_bytes, total_bytes=self.action_plane_bytes,
                                         planes=self.action_l2_planes)
        return plan.run()

    def action(self, mode):
        sample = self.noise
        if self.fused_expert_attention:
            cos = sin = full_mask = cross_mask = None
        else:
            offset = self.prefix_valid.sum()
            positions = self.suffix_offsets + offset
            cos, sin = self.rope_cos[positions], self.rope_sin[positions]
            cross_mask = self.prefix_valid.expand(_CHUNK_SIZE, -1)
            full_mask = torch.cat((cross_mask, self.suffix_causal), dim=1)
        for step in range(_STEPS):
            self.step = step
            anchor = self._precision_anchor(step, mode)
            with self._component("expert_embedding_ms"):
                t = self.time_features[step]
                if self.smolvla_embed:
                    w = self.weight("model.action_in_proj.weight")
                    b = self.weight("model.action_in_proj.bias")
                    check(runtime().ms_smolvla_action_embed(
                        *(ptr(v) for v in (sample, w, b, t, self.action_embedding)), stream(self.device)))
                    x = self.action_embedding
                else:
                    action = self._native_linear("model.action_in_proj", sample).bfloat16()
                    x = torch.cat((action, t.expand_as(action)), -1)
                x = self.project("model.action_time_mlp_in.weight", x, anchor=anchor)
                if self.smolvla_silu:
                    x = self.project("model.action_time_mlp_out.weight", x, mode="silu", anchor=anchor)
                else:
                    x = self.project("model.action_time_mlp_out.weight", F.silu(x), anchor=anchor)
            for layer in range(_TEXT_LAYERS):
                block = f"{_EXPERT}.layers.{layer}"

                def attention(src, residual=None):
                    with self._component("expert_attention_ms"):
                        return self._expert_attention(layer, block, src, anchor, cos, sin, full_mask, cross_mask,
                                                      residual=residual)

                def ffn(src, residual=None):
                    with self._component("expert_mlp_ms"):
                        return self._ffn(block, src, anchor, residual)

                if mode == "D2":
                    if self.fused_residual:
                        x = attention(x, residual=x)
                        x = ffn(x, residual=x)
                    else:
                        x = x + attention(x)
                        x = x + ffn(x)
                elif self.reuse.denoising.ffn_only:
                    x = x + attention(x)
                    x = self.reuse.denoising.run_layer(step, layer, x, None, self.reuse_gate, None, ffn)
                else:
                    x = self.reuse.denoising.run_layer(
                        step, layer, x, self.reuse_gate, self.reuse_gate, attention, ffn)
            with self._component("expert_output_ms"):
                norm = self.weight(_EXPERT + ".norm.weight")
                if self.smolvla_euler:
                    w = self.weight("model.action_out_proj.weight")
                    b = self.weight("model.action_out_proj.bias")
                    check(runtime().ms_smolvla_action_euler(
                        *(ptr(t) for t in (x, norm, w, b, sample, self.euler_sample)), stream(self.device)))
                    sample = self.euler_sample
                else:
                    xf = x.float()
                    xf = xf * xf.square().mean(-1, keepdim=True).add_(1e-5).rsqrt_()
                    x = norm * xf.bfloat16()
                    velocity = self._native_linear("model.action_out_proj", x.float())
                    sample = sample + (-1.0 / _STEPS) * velocity
        return sample[:, :7].contiguous()

    def postprocess(self, cpu_numpy, query):
        return cpu_numpy * self.action_scale + self.action_mean

    @contextmanager
    def _component(self, name):
        if self._profiling_events is None:
            yield
            return
        before, after = (torch.cuda.Event(enable_timing=True, external=True) for _ in range(2))
        before.record()
        yield
        after.record()
        self._profiling_events[name].append((before, after))

    @torch.inference_mode()
    def diagnose_components(self, queries, mode="D2"):
        """Capture a timed diagnostic graph and replay it over all supplied queries."""
        if mode not in ("D1", "D2") or mode not in self.graphs:
            raise ValueError("component profiling requires a captured D1 or D2 graph")
        queries = tuple(queries)
        if not queries:
            return []

        def compute():
            self._prefix()
            self._action_output.copy_(self._action(mode))

        events = defaultdict(list)
        self._profiling_events = events
        self._capturing = True
        try:
            with torch.cuda.device(self.device):
                self.stage_inputs(queries[0])
                torch.cuda.synchronize(self.device)
                graph = FlatGraphRunner(
                    device=self.device, arena=self.arena, persistent_l2_bytes=self.action_l2_bytes,
                    per_node_l2=bool(self.action_l2_bytes),
                ).capture(compute)
                measurements = []
                for query in queries:
                    self.stage_inputs(query)
                    graph.replay()
                    torch.cuda.synchronize(self.device)
                    measurements.append({name: sum(a.elapsed_time(b) for a, b in pairs)
                                         for name, pairs in events.items()})
            return measurements
        finally:
            self._capturing = False
            self._profiling_events = None
            self.reset_sequence()

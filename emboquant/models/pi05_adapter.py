"""OpenPI π0.5 LIBERO inference with a shared progressive bank per projection."""

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from emboquant.attention import (
    prepare_attention, prepare_expert_attention, resize_normalize_into, rope_kv_into, supports_expert_attention,
)
from emboquant.graph_runtime import graph_l2_window, run_plane0_projection

from .base_adapter import EmboQuantModelAdapter
from .fused_ops import scaled_residual


_PALI = "paligemma_with_expert.paligemma"
_VISION = _PALI + ".model.vision_tower.vision_model"
_PREFIX = _PALI + ".model.language_model"
_EXPERT = "paligemma_with_expert.gemma_expert.model"


class Pi05Adapter(EmboQuantModelAdapter):
    model_name = "pi05"
    reuse_shape = (18, 10, 1024, 10)

    def fusion_groups(self, keys):
        for root, depth in ((_VISION + ".encoder", 27), (_PREFIX, 18), (_EXPERT, 18)):
            for layer in range(depth):
                block = f"{root}.layers.{layer}"
                yield "qkv", tuple(block + f".self_attn.{part}_proj.weight" for part in ("q", "k", "v"))
                if root != _VISION + ".encoder":
                    yield "geglu_tanh", tuple(
                        block + f".mlp.{part}_proj.weight" for part in ("gate", "up", "down")
                    )

    def setup(self):
        import sentencepiece

        self.tokenizer = sentencepiece.SentencePieceProcessor(model_file=self.model_config["tokenizer"])
        stats_dir = Path(self.model_config["checkpoint"]) / "assets/physical-intelligence/libero"
        stats = json.loads((stats_dir / "norm_stats.json").read_bytes())["norm_stats"]["actions"]
        self.action_low = np.asarray(stats["q01"], dtype=np.float64)
        self.action_span = np.asarray(stats["q99"], dtype=np.float64) - self.action_low + 1e-6
        tuning = self.config.get("tuning", {})
        self.gpu_pixels = tuning.get("gpu_image_preprocessing", False)
        self.static_attention = tuning.get("static_attention", False)
        self.expert_attention_backend = tuning.get("expert_attention_backend", "fa4")
        if self.expert_attention_backend != "fa4" and (
            self.expert_attention_backend not in ("sdpa_flash", "split_kv_thor") or not self.static_attention
        ):
            raise ValueError("π0.5 sdpa_flash and split_kv_thor require static_attention")
        self.final_prefix_kv_only = tuning.get("final_prefix_kv_only", False)
        self.batch_modulations = tuning.get("batch_time_modulations", False)
        self.action_l2_bytes = tuning.get("action_l2_bytes", 0)
        self.static_coefficients = tuning.get("static_coefficients", False)
        if self.static_coefficients:
            # Replace the native small heads in their checkpoint slots. Both
            # GEMMs consume FP32 and no extra resident head copy is needed.
            for proj in ("action_in_proj", "action_out_proj"):
                for suffix in ("weight", "bias"):
                    self.weights.cast_native(f"{proj}.{suffix}", torch.float32)
            for layer in range(18):
                for norm in ("input_layernorm", "post_attention_layernorm"):
                    self.weight(f"{_PREFIX}.layers.{layer}.{norm}.weight").add_(1)
        self._text_cache = {}
        self._input_staged = False
        if self.gpu_pixels:
            self.register_buffer("raw_pixels", torch.empty((2, 224, 224, 3), dtype=torch.uint8,
                                                          device=self.device))
        self.register_buffer("pixels", torch.empty((2, 3, 224, 224), device=self.device,
                                                  dtype=torch.bfloat16 if self.gpu_pixels else torch.float32))
        self.register_buffer("noise", torch.empty((10, 32), dtype=torch.float32, device=self.device))

        # OpenPI advances time by repeated float32 addition. Its Fourier features
        # are evaluated in float64, then cast to the action MLP's input dtype.
        t = np.float32(1)
        times = []
        frequency = 2 * math.pi / (0.004 * 1000 ** torch.linspace(0, 1, 512, dtype=torch.float64))
        for _ in range(10):
            phase = float(t) * frequency
            times.append(torch.cat((phase.sin(), phase.cos())))
            t += np.float32(-0.1)
        self.register_buffer("time_features", torch.stack(times).to(self.device, torch.bfloat16))
        if self.static_attention:
            self.register_buffer("siglip_qkv", torch.empty((512, 3 * 1152), device=self.device,
                                                         dtype=torch.bfloat16))
            q, k, v = (t.view(2, 256, 16, 72) for t in self.siglip_qkv.chunk(3, -1))
            self.siglip_plan = prepare_attention(q, k, v, backend=tuning.get("fmha_backend", "fmha"))
            for name in ("out", "lse", "workspace"):
                self.register_buffer("siglip_" + name, getattr(self.siglip_plan, name))
            self._reserve_sequence(tuning["attention_prompt_tokens"])

    def _reserve_sequence(self, length):
        self.register_buffer("token_ids", torch.empty(length, dtype=torch.long, device=self.device))
        prefix = 512 + length
        total = prefix + 10
        positions = torch.arange(total, dtype=torch.float32)[:, None]
        inv_freq = 1 / 10000 ** (torch.arange(0, 256, 2, dtype=torch.float32) / 256)
        angles = positions * inv_freq
        self.register_buffer("rotary_cos", angles.cos().to(self.device, torch.bfloat16))
        self.register_buffer("rotary_sin", angles.sin().to(self.device, torch.bfloat16))
        if self.static_attention:
            # One contiguous K,V region per layer gives attention one access-policy
            # window spanning both arrays. All layers share their Q and output.
            self.register_buffer("kv_cache", torch.empty((18, 2, total, 1, 256),
                                 dtype=torch.bfloat16, device=self.device))
            self.keys, self.values = self.kv_cache.unbind(1)
            for name, rows, end in (("prefix", prefix, prefix), ("expert", 10, total)):
                q = torch.empty((1, rows, 8, 256), device=self.device, dtype=torch.bfloat16)
                out = torch.empty_like(q)
                self.register_buffer(name + "_q", q)
                self.register_buffer(name + "_out", out)
                backend = self.expert_attention_backend if name == "expert" else "fa4"
                if backend == "split_kv_thor" and not supports_expert_attention(end):
                    backend = "sdpa_flash"
                if backend == "split_kv_thor":
                    # The serial graph reuses one split workspace across expert layers.
                    first = prepare_expert_attention(q, self.keys[0, None, :end], self.values[0, None, :end], out=out)
                    self.register_buffer("expert_partial", first.partial, persistent=False)
                    self.register_buffer("expert_lse", first.lse, persistent=False)
                    plans = [first, *(prepare_expert_attention(
                        q, self.keys[i, None, :end], self.values[i, None, :end],
                        out=out, workspace=(first.partial, first.lse),
                    ) for i in range(1, 18))]
                else:
                    plans = [prepare_attention(q, self.keys[i, None, :end], self.values[i, None, :end],
                                               backend=backend, out=out) for i in range(18)]
                setattr(self, name + "_plans", plans)
        else:
            for name in ("keys", "values"):
                self.register_buffer(name, torch.empty((18, total, 1, 256), device=self.device,
                                                     dtype=torch.bfloat16))

    def _prompt_tokens(self, instruction):
        # The third (placeholder) camera and text padding are masked for every
        # attention key. Compacting valid tokens preserves OpenPI's cumsum RoPE.
        prompt = instruction.strip().replace("_", " ").replace("\n", " ")
        tokens = self._text_cache.get(prompt)
        if tokens is None:
            ids = (self.tokenizer.encode(prompt, add_bos=True) + self.tokenizer.encode("\n"))[:200]
            tokens = torch.tensor(ids, dtype=torch.long)
            if self.gpu_pixels:
                self._text_cache[prompt] = tokens
        return tokens

    @property
    def current_query_layout(self):
        return self.token_ids.numel() if hasattr(self, "token_ids") else None

    def query_layout(self, query):
        return self._prompt_tokens(query.instruction).numel()

    @torch.inference_mode()
    def reserve_query_layout(self, length):
        if length == self.current_query_layout:
            return
        if self.graphs:
            raise RuntimeError("release π0.5 graphs before changing the prompt layout")
        # The producer's zero-filled workspace depends on the packed row count.
        # Retire it with the old layout to keep only the active shape resident.
        for name in self._producer_scratch.values():
            delattr(self, name)
        self._producer_scratch.clear()
        self._reserve_sequence(length)
        self._seal_inventory()

    def stage_inputs(self, query):
        tokens = self._prompt_tokens(query.instruction)
        if not self._input_staged:
            self.reserve_query_layout(len(tokens))
        if len(tokens) != self.token_ids.numel():
            raise ValueError("compact π0.5 replay requires the captured prompt token count")
        self._input_staged = True
        self.token_ids.copy_(tokens)
        self.noise.copy_(torch.from_numpy(query.noise.reshape(10, 32)))
        if self.gpu_pixels:
            self.raw_pixels[0].copy_(torch.from_numpy(query.front224), non_blocking=True)
            self.raw_pixels[1].copy_(torch.from_numpy(query.wrist224), non_blocking=True)
            return
        images = np.stack((query.front224, query.wrist224)).transpose(0, 3, 1, 2)
        pixels = np.ascontiguousarray(images, dtype=np.float32)
        pixels /= 127.5
        pixels -= 1.0
        self.pixels.copy_(torch.from_numpy(pixels))

    def _norm_params(self, name):
        return dict(weight=self.weight(name + ".weight"), bias=self.weight(name + ".bias"), eps=1e-6)

    def _siglip(self):
        patch = _VISION + ".embeddings.patch_embedding"
        w, b = self.weight(patch + ".weight"), self.weight(patch + ".bias")
        if self.gpu_pixels:
            resize_normalize_into(self.raw_pixels, self.pixels, mode="bilinear")
        else:
            w, b = w.float(), b.float()
        x = F.conv2d(self.pixels, w, b, stride=14)
        pos = self.weight(_VISION + ".embeddings.position_embedding.weight")
        x = (x.flatten(2).transpose(1, 2) + pos.float()).bfloat16().reshape(512, 1152).contiguous()
        depth = None if self.vlm_depth is None else self.vlm_depth.tower("siglip")
        for layer in range(27):
            reuse = None if depth is None else depth.decision(layer)
            if reuse is not None and reuse.mode == "block":
                x = depth.apply(layer, x)
                continue
            b = f"{_VISION}.encoder.layers.{layer}"
            qkv = self.project(b + ".self_attn.q_proj.weight", x, mode="layernorm",
                               out=self.siglip_qkv if self.static_attention else None,
                               **self._norm_params(b + ".layer_norm1"))
            if self.static_attention:
                attn = self.siglip_plan.run().reshape(512, 1152)
            else:
                q, k, v = (t.view(2, 256, 16, 72) for t in qkv)
                attn = prepare_attention(q, k, v, backend="fmha").out.reshape(512, 1152)
            before = x
            attn_delta = self.project(b + ".self_attn.out_proj.weight", attn)
            x = x + attn_delta
            if reuse is not None:
                if reuse.mode != "ffn":
                    raise ValueError("π0.5 SigLIP depth reuse requires block or ffn mode")
                x = depth.apply(layer, x)
                continue
            fuse_vision = self.use_unary_epilogue("vision")
            mlp = self.project(b + ".mlp.fc1.weight", x, mode="layernorm",
                               activation="gelu_tanh" if fuse_vision else "identity",
                               **self._norm_params(b + ".layer_norm2"))
            ffn_delta = self.project(b + ".mlp.fc2.weight", mlp,
                                     mode="identity" if fuse_vision else "gelu_tanh")
            x = x + ffn_delta
            if depth is not None and depth.needs_delta(layer):
                if depth.calibrating:
                    depth.observe(layer, before, attn_delta, ffn_delta, x)
                else:
                    depth.store(layer, attn_delta, ffn_delta)
        return self.project(_PALI + ".model.multi_modal_projector.linear.weight", x, mode="layernorm",
                            **self._norm_params(_VISION + ".post_layernorm"))

    def _attention(self, layer, block, x, offset, anchor=False, *, kv_only=False, **norm):
        q, k, v = self.project(block + ".self_attn.q_proj.weight", x, mode="rmsnorm",
                               eps=1e-6, anchor=anchor, **norm)
        rows = x.shape[0]
        q, k, v = q.view(rows, 8, 256), k.view(rows, 1, 256), v.view(rows, 1, 256)
        end = offset + rows
        keys, values = self.keys[layer], self.values[layer]
        # The rotation kernel permits in-place Q and copies K/V into their final
        # position before the FA4 launch on the same stream.
        if self.static_attention:
            plan = (self.expert_plans if offset else self.prefix_plans)[layer]
            with graph_l2_window(self.kv_cache[layer], self.action_l2_bytes if offset else 0):
                rope_kv_into(q, k, v, self.rotary_cos[offset:end], self.rotary_sin[offset:end],
                             plan.q[0], keys, values, offset=offset)
                if kv_only:
                    return
                out = plan.run()
        else:
            rope_kv_into(q, k, v, self.rotary_cos[offset:end], self.rotary_sin[offset:end],
                         q, keys, values, offset=offset)
            if kv_only:
                return
            out = prepare_attention(q[None], keys[None, :end], values[None, :end], backend="fa4").out
        return self.project(block + ".self_attn.o_proj.weight", out.view(rows, 2048), anchor=anchor)

    def _prefix_gamma(self, name):
        gamma = self.weight(name)
        return gamma if self.static_coefficients else 1 + gamma

    def vision_language(self):
        vision = self._siglip()
        # This safetensors export stores the tied embedding under lm_head.weight.
        words = F.embedding(self.token_ids, self.weight(_PALI + ".lm_head.weight")) * math.sqrt(2048)
        x = torch.cat((vision, words))
        depth = None if self.vlm_depth is None else self.vlm_depth.tower("paligemma")
        for layer in range(18):
            b = f"{_PREFIX}.layers.{layer}"
            w = self._prefix_gamma(b + ".input_layernorm.weight")
            # The expert consumes each prefix layer's cached K/V. The final
            # prefix residual has no consumer after its cache is populated.
            if layer == 17 and self.final_prefix_kv_only:
                self._attention(layer, b, x, 0, kv_only=True, weight=w)
                return
            reuse = None if depth is None else depth.decision(layer)
            if reuse is not None and reuse.mode == "kv_only_block":
                self._attention(layer, b, x, 0, kv_only=True, weight=w)
                x = depth.apply(layer, x)
                continue
            before = x
            attn_delta = self._attention(layer, b, x, 0, weight=w)
            x = x + attn_delta
            if reuse is not None:
                if reuse.mode != "ffn":
                    raise ValueError("π0.5 PaliGemma depth reuse requires ffn or kv_only_block mode")
                x = depth.apply(layer, x)
                continue
            ffn_delta = self.project(b + ".mlp.gate_proj.weight", x, mode="rmsnorm",
                                     weight=self._prefix_gamma(b + ".post_attention_layernorm.weight"), eps=1e-6)
            x = x + ffn_delta
            if depth is not None and depth.needs_delta(layer):
                if depth.calibrating:
                    depth.observe(layer, before, attn_delta, ffn_delta, x)
                else:
                    depth.store(layer, attn_delta, ffn_delta)

    def run_projection(self, name, layer, plan):
        if self.action_l2_bytes and self.static_attention and name.startswith(_EXPERT + ".layers.") and (
            ".self_attn." in name or ".mlp." in name
        ):
            # Eighteen blocks, each with QKV, O, gate/up and down banks.
            budget = max(0, self.action_l2_bytes - self.kv_cache.nbytes) // (18 * 4)
            return run_plane0_projection(layer, plan, budget)
        return plan.run()

    def _time_mlp(self, features, anchor):
        cond = self.project("time_mlp_in.weight", features, anchor=anchor)
        return F.silu(self.project("time_mlp_out.weight", F.silu(cond), anchor=anchor))

    def _batched_modulations(self):
        cond = self._time_mlp(self.time_features, True)
        norms = [f"{_EXPERT}.layers.{i}.{kind}" for i in range(18)
                 for kind in ("input_layernorm", "post_attention_layernorm")]
        norms.append(_EXPERT + ".norm")
        modulations = {}
        for block in norms:
            projected = self.project(block + ".dense.weight", cond, anchor=True).view(10, 3, 1024)
            if self.static_coefficients:
                # The time MLP computed all ten rows on this replay. Round the
                # AdaRMS offset once per row with the original BF16 addition.
                projected[:, 0].add_(1)
            modulations[block] = projected
        return modulations

    def _modulation(self, block, cond, anchor):
        if self.batch_modulations:
            scale, shift, gate = cond[block][self.step].unbind()
            if self.static_coefficients:
                return {"weight": scale, "bias": shift}, gate
        else:
            scale, shift, gate = self.project(block + ".dense.weight", cond, anchor=anchor).view(3, 1024)
        return {"weight": 1 + scale, "bias": shift}, gate

    def _expert(self, x, cond, step, mode):
        anchor = self._precision_anchor(step, mode)
        offset = 512 + self.token_ids.numel()
        for layer in range(18):
            b = f"{_EXPERT}.layers.{layer}"
            attn_mod, attn_gate = self._modulation(b + ".input_layernorm", cond, anchor)
            ffn_mod, ffn_gate = self._modulation(b + ".post_attention_layernorm", cond, anchor)

            def attention(src):
                return self._attention(layer, b, src, offset, anchor, **attn_mod)

            def feed_forward(src):
                return self.project(b + ".mlp.gate_proj.weight", src, mode="rmsnorm",
                                    eps=1e-6, anchor=anchor, **ffn_mod)

            if mode == "D2":
                if self.static_coefficients:
                    x = scaled_residual(x, attention(x), attn_gate)
                    x = scaled_residual(x, feed_forward(x), ffn_gate)
                else:
                    x = x + attention(x) * attn_gate
                    x = x + feed_forward(x) * ffn_gate
            else:
                x = self.reuse.denoising.run_layer(
                    step, layer, x, attn_gate, ffn_gate, attention, feed_forward
                )
        # The final adaptive norm has no residual or gate.
        norm, _ = self._modulation(_EXPERT + ".norm", cond, anchor)
        xf = x.float()
        return xf * xf.square().mean(-1, keepdim=True).add(1e-6).rsqrt() * norm["weight"] + norm["bias"]

    def action(self, mode):
        sample = self.noise
        modulations = self._batched_modulations() if self.batch_modulations else None
        for step in range(10):
            self.step = step
            anchor = self._precision_anchor(step, mode)
            cond = modulations if modulations is not None else self._time_mlp(
                self.time_features[step:step + 1], anchor)
            x = F.linear(sample, self.weight("action_in_proj.weight").float(),
                         self.weight("action_in_proj.bias").float()).bfloat16()
            x = self._expert(x, cond, step, mode)
            velocity = F.linear(x.bfloat16().float(), self.weight("action_out_proj.weight").float(),
                                self.weight("action_out_proj.bias").float())
            sample = sample + (-0.1 * velocity)
        return sample[:, :7].contiguous()

    def postprocess(self, cpu_numpy, query):
        return ((cpu_numpy + 1) * 0.5 * self.action_span + self.action_low).astype(np.float32)

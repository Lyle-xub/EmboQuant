"""Uniform MoBiQuant W4A4 with shape-specific VLM and fused skinny actions."""

import os
from pathlib import Path

import numpy as np
import torch

from rtx_pi05 import library as native_library

import pi05_full_w4a4 as full
from pi05_w4a4_all_skinny import AllSkinnyBank, load_model
from pi05_w4a4_skinny import TARGETS


ARMS = (("action-skinny", "skinny-pdl", "selective-pdl") if os.environ.get("PI05_W4A4_SELECTIVE", "0") == "1"
        else ("two-skinny", "action-skinny", "fused-pdl"))
OLD_TWO = "two-skinny"
STAGES = ("vision_encoder", "transformer_encoder", "transformer_decoder")
GATE = "decoder_ffn_gate_up_w"
DOWN = "decoder_ffn_down_w"
ATTN_OUT = "decoder_attn_o_w"
SPLIT_ARMS = ("selective-pdl", "selective-pdl-split-kv")


class SplitKV:
    def __init__(self, pipe, path):
        self.pipe, self.enabled = pipe, False
        self.lib = lib = native_library("split", path)
        self.max_kv = pipe.encoder_seq_len + 10
        self.scratch = torch.empty(lib.pi05_split_kv_workspace(self.max_kv), device="cuda", dtype=torch.float32)

    def run(self, stage, layer, *, q_seq, kv_seq, stream):
        pipe = self.pipe
        if not self.enabled:
            return pipe.attn.run(stage, layer, q_seq=q_seq, kv_seq=kv_seq, stream=stream)
        if stage != "decoder" or q_seq != 10 or kv_seq > self.max_kv:
            raise ValueError("Unexpected geometry for the dedicated π0.5 decoder attention")
        k, v = pipe._enc_kv_layer_ptrs(layer, offset_tokens=0)
        valid = pipe.attn.dec_seqused.data_ptr() if pipe._fixed_shape else 0
        q, out = (pipe._attn_ptrs[key] for key in ("dec_Q", "dec_O"))
        if not q or not out:
            raise ValueError("Missing packed decoder Q or O")
        Bank.check_native(self.lib.pi05_split_kv(q, k, v, out, q_seq, kv_seq, valid, self.scratch.data_ptr(), stream),
                          "dedicated split-KV")
        return out


class Bank(AllSkinnyBank):
    def __init__(self, pipe, fvk, bridge, raw_pack, events):
        super().__init__(pipe, fvk)
        self.bridge = native_library("bridge", bridge)
        self.raw = native_library("pack", raw_pack)
        self.events = native_library("events", events)
        self.q = torch.empty((10, 4096//2), device="cuda", dtype=torch.uint8)
        self.sf = torch.empty((10, 4096//16), device="cuda", dtype=torch.uint8)
        self.scales = [torch.empty(10, device="cuda", dtype=torch.float32) for _ in range(2)]
        self.padded_action = torch.zeros((10, 128), device="cuda", dtype=torch.bfloat16)
        self.next_act, self.partial, self.stamps = None, None, None
        self.chain = None
        self.residual_norm = None

    def call(self, fn, *args):
        self.check_native(fn(*args), fn.__name__)

    def prepare_packet(self, x, k, pk, rows, stream):
        if pk != k:
            if (k, pk, rows) != (32, 128, 10):
                raise ValueError("Unexpected action boundary padding")
            self.check_native(self.copy_rows(self.padded_action.data_ptr(), 2*pk, x, 2*k, 2*k, rows, 3,
                                             stream), "pad the 32-component action")
            x = self.padded_action.data_ptr()
        self.call(self.raw.ae_tiered_pack, x, self.q.data_ptr(), self.sf.data_ptr(),
                  self.scales[0].data_ptr(), rows, pk, 4, 0, stream)
        return 0

    def launch(self, site, activation, output, rows, stream):
        name, layer, (k, n, pk), _, _, weight_alpha = site
        is_decoder = name.startswith("decoder_") and rows == 10
        use_native = name in TARGETS if self.mode == OLD_TWO else is_decoder
        cfg = self.chosen[rows, n, pk] if use_native else None
        if self.dispatch is not None:
            self.dispatch.append(dict(name=name, layer=layer, rows=rows, k=k, n=n, pk=pk, skinny_cfg=cfg,
                                      bits=4, pdl=self.mode.endswith("-pdl") and use_native))
        if not use_native:
            return full.NVFP4.launch(self, site, activation, output, rows, stream)
        if self.mode == OLD_TWO:
            self.skinny(site, activation, output, rows, stream, cfg)
        else:
            fused_norm = self.mode in ("fused-pdl", "selective-pdl")
            chain = self.chain
            if chain is not None and chain.calibrating and name in (ATTN_OUT, DOWN):
                chain.observe(name, layer, activation, rows*k, stream)
            weight, weight_sf = self.fragment(name, layer)
            weight_args = (weight.data_ptr(), weight_sf.data_ptr(), self.parts.data_ptr(), rows, n, pk, cfg,
                           self.mode.endswith("-pdl"), stream)
            onload = chain is not None and chain.enabled("o-onload") and name == ATTN_OUT
            if self.next_act is not None:
                x, size, scale, scalar = self.next_act
                if (x, size) != (activation, k) or pk != k or not fused_norm or onload:
                    raise ValueError(f"Fused activation did not correspond to {name}/{layer}")
                self.next_act = None
            elif onload:
                scale, scalar = chain.scale(name, layer), True
            else:
                buf = self.prepare_packet(activation, k, pk, rows, stream)
                scale, scalar = self.scales[buf].data_ptr(), False
            if onload:
                self.call(self.fvk.nvfp4_skinny_gemm_bf16_act, activation, scale, *weight_args)
            else:
                self.check_native(self.matmul(self.q.data_ptr(), self.sf.data_ptr(), *weight_args), "native W4A4 skinny")
            split = pk // self.chunk(cfg)
            if ((fused_norm and name in TARGETS) or (self.mode == "fused-pdl" and name == GATE)
                    or (chain is not None and chain.defer(name))):
                if self.partial is not None:
                    raise ValueError("A skinny partial result was not consumed")
                self.partial = output, rows, n, split, scale, scalar, weight_alpha.data_ptr(), layer, name
            else:
                if scalar:
                    raise ValueError("Calibrated activation needs a scalar-scale consumer")
                self.call(self.bridge.pi05_w4_reduce, self.parts.data_ptr(), scale, weight_alpha.data_ptr(),
                          output, None, rows, n, split, stream)
        if self.record is not None:
            self.record.append((name, layer, self.pipe._fp8_current_decoder_step, 4, rows))

    def fragment(self, name, layer):
        return self.fragments[name, layer]

    def norm(self, x, weight, style, out, gate, m, k, eps, stream):
        if self.mode not in ("fused-pdl", "selective-pdl"):
            return self.fvk.ada_rms_norm_style(x, weight, style, out, gate, m, k, eps, stream=stream)
        if self.next_act is not None:
            raise ValueError("Overwriting an unconsumed activation")
        if self.residual_norm is not None and self.residual_norm.pending is not None:
            self.residual_norm.consume(x, weight, style, gate, m, k, eps, stream)
        else:
            self.call(self.bridge.pi05_w4_norm_pack, x, weight, style, gate, self.q.data_ptr(), self.sf.data_ptr(),
                      self.scales[0].data_ptr(), m, k, eps, stream)
        self.next_act = out, k, self.scales[0].data_ptr(), False

    def geglu(self, merged, out, m, hidden, stream):
        calibrated = self.chain is not None and self.chain.enabled("geglu-calibrated")
        if self.mode != "fused-pdl" and not calibrated:
            return self.fvk.gate_geglu_merged(merged, out, m, hidden, stream=stream)
        source, rows, n, splits, scale, scalar, w_alpha, layer, _ = self.partial
        if (source, rows, n) != (merged, m, 2*hidden) or self.next_act is not None or scalar:
            raise ValueError("GeGLU cannot consume an unrelated partial tile")
        if calibrated:
            if (m, hidden) != (10, 4096):
                raise ValueError("Unsupported calibrated GeGLU geometry")
            dst = self.chain.scale(DOWN, layer)
            self.call(self.chain.lib.pi05_chain_geglu, self.parts.data_ptr(), scale, w_alpha, dst,
                      self.q.data_ptr(), self.sf.data_ptr(), splits, stream)
        else:
            dst = self.scales[1].data_ptr()
            self.call(self.bridge.pi05_w4_geglu_pack, self.parts.data_ptr(), scale, w_alpha,
                      self.q.data_ptr(), self.sf.data_ptr(), dst, m, hidden, splits, stream)
        self.next_act = out, hidden, dst, calibrated
        self.partial = None

    def residual(self, residual, out, gate, count, stream):
        if self.mode not in ("fused-pdl", "selective-pdl"):
            return self.fvk.gate_mul_residual(residual, out, gate, count, stream=stream)
        source, m, n, splits, scale, scalar, w_alpha, layer, name = self.partial
        if source != out or m*n != count:
            raise ValueError("Residual type or shape differs from the requested projection")
        if self.residual_norm is not None and self.residual_norm.defer_residual(
            name, layer, residual, gate, m, n, splits, scale, scalar, w_alpha
        ):
            self.partial = None
            return
        if scalar:
            self.call(self.chain.lib.pi05_chain_residual, self.parts.data_ptr(), scale, w_alpha,
                      residual, gate, m*n, splits, stream)
        else:
            self.call(self.bridge.pi05_w4_reduce, self.parts.data_ptr(), scale, w_alpha,
                      residual, gate, m, n, splits, stream)
        self.partial = None

    def create_timing(self):
        output = {}
        for label in STAGES:
            output[label] = self.events.create_event(), self.events.create_event()
        return output

    def stamp(self, label, original):
        def run(*args, **kwargs):
            stream = kwargs.get("stream", args[0] if args else 0)
            if self.stamps is not None:
                self.call(self.events.pi05_event_mark, self.stamps[label][0], stream)
            result = original(*args, **kwargs)
            if self.stamps is not None:
                self.call(self.events.pi05_event_mark, self.stamps[label][1], stream)
            return result
        return run

    def elapsed(self, stamps):
        result = []
        for label in STAGES:
            result.append(self.events.elapsed(*stamps[label]))
        return result

"""Real MoBiQuant 2/4/6/8-bit prefixes with NVFP4/FP8 fused consumers."""

import ctypes as ct

import torch

from pi05_mobiquant_w4a4 import dense_prefix
from pi05_uniform_w4a4_fused import ATTN_OUT, DOWN, GATE, Bank, full
from pi05_w4a4_residual_norm import FUSED_BOTH, ResidualChain
from pi05_w4a4_skinny import linear_scales


QKV = "decoder_attn_qkv_w"
WIDE_CFG = {QKV: (6, 4), ATTN_OUT: (6, 8), GATE: (7, 4), DOWN: (4, 8)}
WIDTHS = (2, 4, 6, 8)


def stage_for(name):
    if name.startswith("decoder_"):
        return "action"
    return "vision" if name.startswith("vision_") else "prefix"


class DynamicBank(Bank):
    def __init__(self, pipe, fvk, bridge, raw_pack, events, skinny):
        super().__init__(pipe, fvk, bridge, raw_pack, events)
        self.prefill_gemm = pipe.gemm
        self.hold = ct.CDLL(str(skinny))
        p, i = ct.c_void_p, ct.c_int
        self.fp8_gemm = self.hold._ZN8flash_rt15pi05_dec_skinny4gemmEPKvS2_PfiiiibP11CUstream_st
        self.fp8_onload = self.hold._ZN8flash_rt15pi05_dec_skinny13gemm_bf16_actEPK13__nv_bfloat16PKfPKvPfiiiibP11CUstream_st
        self.fp8_gemm.argtypes = [p]*3 + [i]*4 + [ct.c_bool, p]
        self.fp8_onload.argtypes = [p]*4 + [i]*4 + [ct.c_bool, p]
        self.a8 = torch.empty((10,4096), device="cuda", dtype=torch.uint8)
        self.prefill8 = torch.empty(640*32768, device="cuda", dtype=torch.uint8)
        self.a_scale = torch.zeros(1, device="cuda", dtype=torch.float32)
        self.alternates, self.fragments2 = {}, {}
        self.active = None
        self.route_log = None

    def pack_planes(self, planes, name, layer, k, n):
        w4 = super().pack_planes(planes, name, layer, k, n)
        if layer is None or (name.startswith("decoder_") and name not in WIDE_CFG):
            return w4
        for bits in (2, 6, 8):
            dense = dense_prefix(planes, bits, k, n)
            if bits == 2:
                self.alternates[name,layer,bits] = full.NVFP4.pack(self, dense, name, layer)
            else:
                scale = dense.abs().max().float().clamp_min(1.e-9).reshape(1) / 448.
                weight = (dense.T.float().contiguous() / scale).to(torch.float8_e4m3fn)
                self.alternates[name,layer,bits] = weight, scale
        return w4

    def prepare_alternates(self, stream):
        for (name,layer), (code,sf) in self.fragments.items():
            site = self.alternates.get((name,layer,2))
            if site is None:
                continue
            _, _, (_, n, pk), alt, scales, _ = site
            tmp = torch.empty_like(sf, memory_format=torch.contiguous_format)
            new, new_sf = torch.empty_like(code), torch.empty_like(sf)
            linear_scales(scales, tmp, n, pk)
            self.check_native(self.pack_layout(alt.data_ptr(), tmp.data_ptr(), new.data_ptr(), new_sf.data_ptr(), n, pk, stream),
                              "reorder native W2")
            self.fragments2[name,layer] = new, new_sf
        limit = max(self.parts.numel(), 10*8192*4)
        if limit != self.parts.numel():
            self.parts = torch.empty(limit, device="cuda", dtype=torch.float32)

    def fragment(self, name, layer):
        return self.fragments2[name,layer] if self.active is not None and self.active[2] == 2 else super().fragment(name,layer)

    def width(self, name, layer):
        if self.active is None or layer is None:
            return 4
        stage, index, bits = self.active
        if stage != stage_for(name) or index != (self.pipe._fp8_current_decoder_step if stage == "action" else layer):
            raise ValueError("Active router slot was attached to an unrelated projection")
        if bits is None:
            return self.original_bits[name,layer]
        return bits

    def launch(self, site, activation, output, rows, stream):
        name, layer, (k, n, pk), *_ = site
        bits = self.width(name, layer)
        if self.route_log is not None:
            self.route_log.append((name, layer, bits))
        native = self.weight_packet(site, bits, rows, stream)
        if bits <= 4:
            return super().launch(native, activation, output, rows, stream)
        weight, weight_scale = native
        if name not in WIDE_CFG:
            self.fvk.quantize_fp8_device(activation, self.prefill8.data_ptr(), self.a_scale.data_ptr(), rows*k, stream=stream)
            self.prefill_runner(name).fp8_nt_dev(self.prefill8.data_ptr(), weight.data_ptr(), output, rows, n, k,
                                               self.a_scale.data_ptr(), weight_scale.data_ptr(), stream=stream)
            return

        cfg, splits = WIDE_CFG[name]
        tail = (weight.data_ptr(), self.parts.data_ptr(), rows, n, pk, cfg, True, stream)
        if name == ATTN_OUT:
            scale = self.chain.scale(name, layer)
            self.call(self.fp8_onload, activation, scale, *tail)
            scalar = True
        else:
            if self.next_act is None:
                raise ValueError("Expected an upstream FP8 activation")
            x, size, scale, scalar = self.next_act
            if (x, size) != (activation, k):
                raise ValueError("Wrong FP8 activation for the selected projection")
            self.next_act = None
            self.call(self.fp8_gemm, self.a8.data_ptr(), *tail)
        if self.partial is not None:
            raise ValueError("Unconsumed FP8 projection")
        self.partial = output, rows, n, splits, scale, scalar, weight_scale.data_ptr(), layer, name

    def weight_packet(self, site, bits, rows, stream):
        if bits == 4:
            return site
        return self.alternates[site[0],site[1],bits]

    def prefill_runner(self,name):
        return self.prefill_gemm

    def wide_action(self):
        return self.active is not None and self.active[0] == "action" and self.active[2] > 4

    def norm(self, x, weight, style, out, gate, m, k, eps, stream):
        if not self.wide_action() or self.residual_norm.pending is not None:
            return super().norm(x, weight, style, out, gate, m, k, eps, stream)
        if self.next_act is not None:
            raise ValueError("Unconsumed activation before FP8 input norm")
        self.fvk.ada_rms_norm_style(x, weight, style, out, gate, m, k, eps, stream=stream)
        scale = self.scales[0].data_ptr()
        self.call(self.raw.ae_tiered_pack, out, self.a8.data_ptr(), self.sf.data_ptr(), scale, m, k, 8, 0, stream)
        self.next_act = out, k, scale, False

    def geglu(self, merged, out, m, hidden, stream):
        if not self.wide_action():
            return super().geglu(merged, out, m, hidden, stream)
        source, rows, n, splits, a, scalar, w, layer, _ = self.partial
        if (source, rows, n) != (merged, m, 2*hidden) or scalar or self.next_act is not None:
            raise ValueError("Invalid FP8 gate/up partial tile")
        dst = self.chain.scale(DOWN, layer)
        self.call(self.chain.lib.pi05_fp8_geglu, self.parts.data_ptr(), a, w, dst, self.a8.data_ptr(),
                  self.sf.data_ptr(), splits, stream)
        self.next_act, self.partial = (out, hidden, dst, True), None


class Consumer(ResidualChain):
    def __init__(self, bank, dynamic_chain, dynamic_residual):
        # Install the same calibrated consumers, with extra FP8 entry points.
        super().__init__(bank, dynamic_chain)
        self.arm = FUSED_BOTH
        self.lib.pi05_fp8_geglu.argtypes = [ct.c_void_p]*6 + [ct.c_int, ct.c_void_p]
        self.fp4_fused = self.fused
        self.fp8_fused = ct.CDLL(str(dynamic_residual)).pi05_fp8_residual_norm
        self.fp8_fused.argtypes = self.fp4_fused.argtypes
        self.fused = self.emit_norm

    def emit_norm(self, parts, a, w, x, gate, weight, style, packet, local, scale, splits, eps, stream):
        terminal = self.pending[0:2] == (DOWN,17)
        if self.bank.wide_action() and not terminal:
            return self.fp8_fused(parts, a, w, x, gate, weight, style, self.bank.a8.data_ptr(), local, scale, splits, eps, stream)
        return self.fp4_fused(parts, a, w, x, gate, weight, style, packet, local, scale, splits, eps, stream)

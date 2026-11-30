# SPDX-License-Identifier: Apache-2.0
"""QMQ RTX Pi0.5 stages derived from the licensed FlashRT RTX frontend."""

from types import MethodType

from flash_rt.models.pi05.pipeline_rtx import (
    ACTION_DIM, DEC_D, DEC_H, DEC_HD, DEC_L, DEC_NH, DEC_NKV,
    ENC_D, ENC_H, ENC_HD, ENC_L, ENC_NH, ENC_NKV,
    VIS_D, VIS_PATCH_FLAT, VIS_SEQ_PER_VIEW,
)

PADDED_VIS_H = 4352


def bind_layers(pipeline, *, prefix_geglu=False):
    """Install the padded SigLIP stages and the joined Gate/Up layers."""
    pipeline._qmq_prefix_geglu = bool(prefix_geglu)
    pipeline._qmq_decoder_consumers = False
    pipeline.vision_encoder = MethodType(vision_encoder, pipeline)
    pipeline._vision_layer = MethodType(_vision_layer, pipeline)
    pipeline._encoder_layer = MethodType(_encoder_layer, pipeline)
    pipeline._decoder_layer = MethodType(_decoder_layer, pipeline)


def bind_action_consumers(pipeline):
    pipeline._qmq_decoder_consumers = True


def bind_decoder(pipeline, action_step):
    """Run the native decoder shell with the QMQ per-step scheduler."""
    pipeline._dynamic_step = action_step
    pipeline.transformer_decoder = MethodType(transformer_decoder, pipeline)


def vision_encoder(self, stream: int = 0) -> None:
    """Run the full 27-layer SigLIP vision encoder.

    Input:  ``bufs['observation_images_normalized']`` (num_views, 224, 224, 3) bf16
    Output: ``bufs['vision_x']`` (num_views * 256, 1152) bf16
    """
    fvk = self.fvk
    gemm = self.gemm
    W = self.weights
    B = self.bufs
    seq = self.vision_seq
    nv = self.num_views
    attn_ptrs = self._attn_ptrs

    # A1: Patch embed — im2col + GEMM + bias + pos embed.
    # Note: ``fvk.patch_embed_bias_pos`` is FP16-only; we use the BF16
    # ``bias_residual`` kernel with a pre-replicated pos_emb buffer.
    fvk.patch_im2col(
        B["observation_images_normalized"].ptr.value,
        B["vision_patches"].ptr.value,
        nv, stream)
    gemm.bf16_nn(
        B["vision_patches"].ptr.value,
        W["vision_patch_embedding_w"],
        B["vision_x"].ptr.value,
        seq, VIS_D, VIS_PATCH_FLAT, stream=stream)
    if not self._strict_visual_fusion:
        fvk.bias_residual(
            B["vision_x"].ptr.value,
            B["vision_pos_embed_expanded"].ptr.value,
            W["vision_patch_embedding_b"],
            seq, VIS_D, stream=stream)

    # A2-A6: SigLIP transformer layers (vision_num_layers ≤ VIS_L=27)
    # Reducing layers is a quality/speed trade-off (untrained skip).
    use_fp8 = self.use_fp8 and "vision_attn_qkv_w_0" in self.weights.get("fp8", {})

    # Layer-0 pre-attn LayerNorm runs here (the rest are fused into
    # the prior layer's post-FFN bias_residual, so each iteration
    # arrives with vision_x_norm already containing LN of vision_x).
    # The NVFP4 layers run their own norm straight to e2m1.
    if self._strict_visual_fusion:
        # Preserve BF16 residual storage before the original LN reductions.
        fvk.bias_residual_layer_norm_bf16(
            B["vision_x"].ptr.value, B["vision_pos_embed_expanded"].ptr.value,
            W["vision_patch_embedding_b"],
            W["vision_pre_attn_norm_w"][0], W["vision_pre_attn_norm_b"][0],
            B["vision_x_norm"].ptr.value, seq, VIS_D, 1e-5, stream=stream)
    elif not (self._ffn_fp4 and self._vis_attn_fp4 and use_fp8 and self.fp8_calibrated):
        fvk.layer_norm(
            B["vision_x"].ptr.value,
            W["vision_pre_attn_norm_w"][0], W["vision_pre_attn_norm_b"][0],
            B["vision_x_norm"].ptr.value,
            seq, VIS_D, 1e-5, stream=stream)

    last = self.vision_num_layers - 1
    for i in range(self.vision_num_layers):
        self._vision_layer(i, seq, use_fp8, stream, is_last=(i == last))

    # A7 (optional): Spatial average pooling — reduce (nv*256, D) to (nv*64, D)
    # Runs only when vision_pool_factor > 1. vision_x_pooled is a separate
    # buffer; vision_x stays intact so this is non-destructive.
    if self.vision_pool_factor > 1:
        H = W_grid = 16  # 14×14 patches → 16×16 after im2col rounding? actually 16×16
        # VIS_SEQ_PER_VIEW = 256 = 16 × 16
        fvk.avg_pool_vision_tokens(
            B["vision_x"].ptr.value,
            B["vision_x_pooled"].ptr.value,
            nv, H, H, VIS_D, self.vision_pool_factor, stream)


def _vision_layer(self, i: int, seq: int, use_fp8: bool, stream: int,
                   is_last: bool = False) -> None:
    """One SigLIP transformer layer (pre-norm, LayerNorm, GELU FFN).

    Pre-attn LayerNorm is hoisted: layer 0's runs in
    :meth:`vision_encoder` before the loop; layers 1..N-1's runs
    as the LN tail of the previous layer's fused
    bias_residual_layer_norm at the post-FFN-down position.
    Each iteration enters with ``vision_x_norm`` already holding
    ``LayerNorm(vision_x)`` for *this* layer's pre-attn site.
    """
    fvk = self.fvk
    gemm = self.gemm
    W = self.weights
    B = self.bufs
    attn_ptrs = self._attn_ptrs
    use_int8_vis = self.use_int8_vision
    use_int8_vis_static = self.use_int8_vision_static

    if self._ffn_fp4 and self._vis_attn_fp4 and use_fp8 and self.fp8_calibrated:
        # Whole layer on NVFP4: the pre-attn norm runs here (vision_x_norm
        # is not used), the next layer runs its own.
        x_ptr = B["vision_x"].ptr.value
        self._vision_attn_nvfp4(
            i, seq, x_ptr, B["vision_QKV"].ptr.value,
            lambda: fvk.qkv_split(B["vision_QKV"].ptr.value, attn_ptrs["vis_Q"], attn_ptrs["vis_K"],
                                  attn_ptrs["vis_V"], seq, VIS_D, VIS_D, VIS_D, stream=stream),
            lambda: self.attn.run("siglip", i, q_seq=VIS_SEQ_PER_VIEW, stream=stream), stream,
            o_ptr=self.attn._vis_O72.data_ptr(), views=seq // VIS_SEQ_PER_VIEW)
        self._vision_ffn_nvfp4(i, seq, x_ptr, stream)
        return

    # QKV GEMM (static INT8 / dynamic INT8 / FP8 / BF16) → vision_QKV
    if use_int8_vis_static:
        self._vis_static_int8_gemm(
            B["vision_x_norm"].ptr.value, seq * VIS_D,
            f"vis_qkv_{i}", f"vision_attn_qkv_w_{i}",
            B["vision_QKV"].ptr.value,
            seq, 3 * VIS_D, VIS_D, stream)
    elif use_int8_vis:
        # Reuses encoder INT8 scratch (vision shapes always fit).
        self._enc_int8_gemm(
            B["vision_x_norm"].ptr.value, seq * VIS_D,
            f"vision_attn_qkv_w_{i}",
            B["vision_QKV"].ptr.value,
            seq, 3 * VIS_D, VIS_D, stream)
    elif use_fp8:
        self._fp8_gemm(
            B["vision_x_norm"].ptr.value, seq * VIS_D,
            f"vision_attn_qkv_w_{i}",
            B["vision_QKV"].ptr.value,
            seq, 3 * VIS_D, VIS_D, stream)
    else:
        gemm.bf16_nn(
            B["vision_x_norm"].ptr.value, W["vision_attn_qkv_w"][i],
            B["vision_QKV"].ptr.value,
            seq, 3 * VIS_D, VIS_D, stream=stream)
    if self._strict_visual_fusion:
        fvk.qkv_split_bias_bf16(
            B["vision_QKV"].ptr.value, W["vision_attn_qkv_b"][i],
            attn_ptrs["vis_Q"], attn_ptrs["vis_K"], attn_ptrs["vis_V"],
            seq, VIS_D, VIS_D, VIS_D, stream=stream)
    else:
        # add_bias_bf16 is a proper in-place add (no zero-buffer bandwidth waste)
        fvk.add_bias_bf16(
            B["vision_QKV"].ptr.value, W["vision_attn_qkv_b"][i],
            seq, 3 * VIS_D, stream=stream)

        # Split QKV into attn_backend's Q/K/V buffers
        fvk.qkv_split(
            B["vision_QKV"].ptr.value,
            attn_ptrs["vis_Q"], attn_ptrs["vis_K"], attn_ptrs["vis_V"],
            seq, VIS_D, VIS_D, VIS_D, stream=stream)

    # Self-attention (per-view batched)
    vis_o_ptr = self.attn.run(
        "siglip", i, q_seq=VIS_SEQ_PER_VIEW, stream=stream)

    # Attn output projection → x_norm
    if use_int8_vis_static:
        self._vis_static_int8_gemm(
            vis_o_ptr, seq * VIS_D,
            f"vis_o_{i}", f"vision_attn_o_w_{i}",
            B["vision_x_norm"].ptr.value,
            seq, VIS_D, VIS_D, stream)
    elif use_int8_vis:
        self._enc_int8_gemm(
            vis_o_ptr, seq * VIS_D,
            f"vision_attn_o_w_{i}",
            B["vision_x_norm"].ptr.value,
            seq, VIS_D, VIS_D, stream)
    elif use_fp8:
        self._fp8_gemm(
            vis_o_ptr, seq * VIS_D,
            f"vision_attn_o_w_{i}",
            B["vision_x_norm"].ptr.value,
            seq, VIS_D, VIS_D, stream)
    else:
        gemm.bf16_nn(
            vis_o_ptr, W["vision_attn_o_w"][i],
            B["vision_x_norm"].ptr.value,
            seq, VIS_D, VIS_D, stream=stream)
    if (self._ffn_fp4 and use_fp8 and self.fp8_calibrated
            and not use_int8_vis and not use_int8_vis_static):
        # x += attn_out + o_bias, then the NVFP4 FFN updates x in place;
        # the next layer's pre-attn LayerNorm feeds its FP8 QKV.
        fvk.bias_residual(
            B["vision_x"].ptr.value, B["vision_x_norm"].ptr.value,
            W["vision_attn_o_b"][i], seq, VIS_D, stream=stream)
        self._vision_ffn_nvfp4(i, seq, B["vision_x"].ptr.value, stream)
        if not is_last:
            fvk.layer_norm(
                B["vision_x"].ptr.value,
                W["vision_pre_attn_norm_w"][i + 1],
                W["vision_pre_attn_norm_b"][i + 1],
                B["vision_x_norm"].ptr.value,
                seq, VIS_D, 1e-5, stream=stream)
        return

    # x += x_norm + o_bias; x_norm = LayerNorm(x).
    # INT8 path uses the fused bf16-strict kernel; default BF16/FP8
    # path keeps the un-fused upstream pair so SM89/SM120 numerics
    # match upstream/main bit-for-bit.
    if self.use_int8_decoder:
        fvk.bias_residual_layer_norm_bf16(
            B["vision_x"].ptr.value,           # residual (in-place)
            B["vision_x_norm"].ptr.value,       # x (attn output)
            W["vision_attn_o_b"][i],            # bias_pre
            W["vision_pre_ffn_norm_w"][i],
            W["vision_pre_ffn_norm_b"][i],
            B["vision_x_norm"].ptr.value,       # out
            seq, VIS_D, 1e-5, stream=stream)
    else:
        fvk.bias_residual(
            B["vision_x"].ptr.value, B["vision_x_norm"].ptr.value,
            W["vision_attn_o_b"][i], seq, VIS_D, stream=stream)
        fvk.layer_norm(
            B["vision_x"].ptr.value,
            W["vision_pre_ffn_norm_w"][i], W["vision_pre_ffn_norm_b"][i],
            B["vision_x_norm"].ptr.value,
            seq, VIS_D, 1e-5, stream=stream)

    # FFN up → hidden, + bias, + GELU
    if use_int8_vis_static:
        self._vis_static_int8_gemm(
            B["vision_x_norm"].ptr.value, seq * VIS_D,
            f"vis_up_{i}", f"vision_ffn_up_w_{i}",
            B["vision_hidden"].ptr.value,
            seq, PADDED_VIS_H, VIS_D, stream)
    elif use_int8_vis:
        self._enc_int8_gemm(
            B["vision_x_norm"].ptr.value, seq * VIS_D,
            f"vision_ffn_up_w_{i}",
            B["vision_hidden"].ptr.value,
            seq, PADDED_VIS_H, VIS_D, stream)
    elif use_fp8:
        self._fp8_gemm(
            B["vision_x_norm"].ptr.value, seq * VIS_D,
            f"vision_ffn_up_w_{i}",
            B["vision_hidden"].ptr.value,
            seq, PADDED_VIS_H, VIS_D, stream)
    else:
        gemm.bf16_nn(
            B["vision_x_norm"].ptr.value, W["vision_ffn_up_w"][i],
            B["vision_hidden"].ptr.value,
            seq, PADDED_VIS_H, VIS_D, stream=stream)
    # bias + GELU on the FFN-hidden buffer.
    # INT8 path uses the fused bf16-strict kernel; default BF16/FP8
    # path keeps the un-fused upstream pair (add_bias + gelu_inplace)
    # so SM89/SM120 numerics match upstream/main bit-for-bit.
    if self.use_int8_decoder:
        fvk.bias_gelu_bf16_strict(
            B["vision_hidden"].ptr.value, W["vision_ffn_up_b"][i],
            seq, PADDED_VIS_H, stream=stream)
    else:
        self._bias_add_bf16(
            B["vision_hidden"].ptr.value, W["vision_ffn_up_b"][i],
            seq, PADDED_VIS_H, stream)
        fvk.gelu_inplace(
            B["vision_hidden"].ptr.value, seq * PADDED_VIS_H, stream=stream)

    # FFN down → x_norm, then x += x_norm + down_bias
    if use_int8_vis_static:
        self._vis_static_int8_gemm(
            B["vision_hidden"].ptr.value, seq * PADDED_VIS_H,
            f"vis_down_{i}", f"vision_ffn_down_w_{i}",
            B["vision_x_norm"].ptr.value,
            seq, VIS_D, PADDED_VIS_H, stream)
    elif use_int8_vis:
        self._enc_int8_gemm(
            B["vision_hidden"].ptr.value, seq * PADDED_VIS_H,
            f"vision_ffn_down_w_{i}",
            B["vision_x_norm"].ptr.value,
            seq, VIS_D, PADDED_VIS_H, stream)
    elif use_fp8:
        self._fp8_gemm(
            B["vision_hidden"].ptr.value, seq * PADDED_VIS_H,
            f"vision_ffn_down_w_{i}",
            B["vision_x_norm"].ptr.value,
            seq, VIS_D, PADDED_VIS_H, stream)
    else:
        gemm.bf16_nn(
            B["vision_hidden"].ptr.value, W["vision_ffn_down_w"][i],
            B["vision_x_norm"].ptr.value,
            seq, VIS_D, PADDED_VIS_H, stream=stream)
    if is_last:
        # Last layer: just bias_residual; vision_x is the final residual,
        # consumed by avg_pool_vision_tokens / multi-modal projector.
        # No follow-up LN to fuse.
        fvk.bias_residual(
            B["vision_x"].ptr.value, B["vision_x_norm"].ptr.value,
            W["vision_ffn_down_b"][i], seq, VIS_D, stream=stream)
    else:
        # Layers 0..N-2: post-FFN bias_residual + NEXT layer's pre-attn
        # LayerNorm. INT8 path fuses both into one kernel; default
        # BF16/FP8 path runs the un-fused upstream pair so SM89/SM120
        # numerics match upstream/main bit-for-bit. Either way,
        # vision_x_norm ends up holding LN(vision_x post-residual)
        # ready for layer i+1's attn QKV.
        if self.use_int8_decoder:
            fvk.bias_residual_layer_norm_bf16(
                B["vision_x"].ptr.value,                  # residual (in-place)
                B["vision_x_norm"].ptr.value,              # x (FFN-down output)
                W["vision_ffn_down_b"][i],                 # bias_pre
                W["vision_pre_attn_norm_w"][i + 1],
                W["vision_pre_attn_norm_b"][i + 1],
                B["vision_x_norm"].ptr.value,              # out (next layer's LN input)
                seq, VIS_D, 1e-5, stream=stream)
        else:
            fvk.bias_residual(
                B["vision_x"].ptr.value, B["vision_x_norm"].ptr.value,
                W["vision_ffn_down_b"][i], seq, VIS_D, stream=stream)
            fvk.layer_norm(
                B["vision_x"].ptr.value,
                W["vision_pre_attn_norm_w"][i + 1],
                W["vision_pre_attn_norm_b"][i + 1],
                B["vision_x_norm"].ptr.value,
                seq, VIS_D, 1e-5, stream=stream)


def _encoder_layer(self, i: int, seq: int, fuse_b1: bool, stream: int) -> None:
    """One Gemma-2B encoder layer."""
    fvk = self.fvk
    gemm = self.gemm
    W = self.weights
    B = self.bufs
    attn_ptrs = self._attn_ptrs
    fused = self.use_fp8 and self.fp8_calibrated
    use_int8_enc = self.use_int8_encoder

    # B1: RMSNorm → QKV GEMM
    if use_int8_enc:
        # Fused RMSNorm → INT8 (one global-memory pass, no intermediate BF16)
        qkv_name = f"encoder_attn_qkv_w_{i}"
        layer_scale_qkv = self._int8_scale_buf(qkv_name, seq)
        act_i8_ptr = self._pick_enc_int8_scratch(seq * ENC_D)
        if self._strict_visual_fusion and i == 0:
            # Consume the pending projector bias only for visual tokens.
            # Store BF16 back to encoder_x before the unchanged RMS/amax.
            fvk.pi05_projector_bias_rms_norm_int8(
                B["encoder_x"].ptr.value, W["encoder_multi_modal_projector_b"],
                self._rms_ones_enc.ptr.value, act_i8_ptr, layer_scale_qkv.ptr.value,
                seq, ENC_D, self.vision_seq_enc, 1e-6, stream=stream)
        else:
            fvk.rms_norm_int8_rowwise(
                B["encoder_x"].ptr.value, self._rms_ones_enc.ptr.value,
                act_i8_ptr, layer_scale_qkv.ptr.value,
                seq, ENC_D, 1e-6, stream=stream)
        self._int8_gemm_fused(
            act_i8_ptr, qkv_name,
            B["encoder_QKV"].ptr.value,
            seq, (ENC_NH + 2 * ENC_NKV) * ENC_HD, ENC_D,
            layer_scale_qkv.ptr.value, stream)
    elif fused:
        qkv_name = f"encoder_attn_qkv_w_{i}"
        act_scale_ptr = self.fp8_act_scales[qkv_name].ptr.value
        if fuse_b1:
            # Fused: previous layer B5 residual + this layer's RMSNorm → FP8
            fvk.residual_add_rms_norm_fp8(
                B["encoder_x"].ptr.value, B["encoder_x_norm"].ptr.value,
                self._rms_ones_enc.ptr.value,
                B["enc_act_fp8"].ptr.value,
                seq, ENC_D, 1e-6, act_scale_ptr, stream=stream)
        else:
            fvk.rms_norm_fp8(
                B["encoder_x"].ptr.value, self._rms_ones_enc.ptr.value,
                B["enc_act_fp8"].ptr.value,
                seq, ENC_D, 1e-6, act_scale_ptr, stream=stream)
        self._fp8_gemm_fused(
            B["enc_act_fp8"].ptr.value, qkv_name,
            B["encoder_QKV"].ptr.value,
            seq, (ENC_NH + 2 * ENC_NKV) * ENC_HD, ENC_D,
            act_scale_ptr, stream)
    elif self.use_fp8:
        # Pre-calibration FP8 path: separate RMSNorm + dynamic quant inside _fp8_gemm
        fvk.rms_norm(
            B["encoder_x"].ptr.value, self._rms_ones_enc.ptr.value,
            B["encoder_x_norm"].ptr.value,
            seq, ENC_D, 1e-6, stream=stream)
        self._fp8_gemm(
            B["encoder_x_norm"].ptr.value, seq * ENC_D,
            f"encoder_attn_qkv_w_{i}",
            B["encoder_QKV"].ptr.value,
            seq, (ENC_NH + 2 * ENC_NKV) * ENC_HD, ENC_D, stream)
    else:
        fvk.rms_norm(
            B["encoder_x"].ptr.value, self._rms_ones_enc.ptr.value,
            B["encoder_x_norm"].ptr.value,
            seq, ENC_D, 1e-6, stream=stream)
        gemm.bf16_nn(
            B["encoder_x_norm"].ptr.value, W["encoder_attn_qkv_w"][i],
            B["encoder_QKV"].ptr.value,
            seq, (ENC_NH + 2 * ENC_NKV) * ENC_HD, ENC_D, stream=stream)

    # Split QKV + apply RoPE. K/V go into attn_backend's layer cache slice.
    k_ptr, v_ptr = self._enc_kv_layer_ptrs(i, offset_tokens=0)
    fvk.qkv_split_rope(
        B["encoder_QKV"].ptr.value,
        B["encoder_rope_weights"].ptr.value,
        attn_ptrs["enc_Q"],  # (seq, 8, 256) — split from QKV into attn buf
        k_ptr, v_ptr,
        seq, ENC_NH * ENC_HD, ENC_NKV * ENC_HD, ENC_NKV * ENC_HD,
        ENC_HD, stream=stream)

    if i == ENC_L - 1 and not self.prefix_export:
        # Last layer: no post-attn projection/FFN needed — encoder output is
        # the K/V cache which the decoder reads. Skip to next phase.
        # With prefix_export the layer runs to completion so the exported
        # hidden state is the true final residual stream.
        return

    # B2: Attention (GQA) — returns output pointer (no copy).
    enc_o_ptr = self.attn.run("encoder", i, q_seq=seq, stream=stream)

    # B3: Attn output projection → x_norm (NVFP4 when the frontend
    # quantized it: FLASHRT_PI05_ENC_O_NVFP4=1, ~1% faster, action cosine
    # min 0.9990 vs 0.9992 on the LIBERO eval frames)
    if fused and self._ffn_fp4 and self._enc_o_fp4 and self.fp8_calibrated:
        self._ffn_fp4_check(seq, stream)
        x4, x4sf = B["ffn4_enc_x"].ptr.value, B["ffn4_enc_x_sf"].ptr.value
        o_w, o_sf, _ = self.weights["ffn_nvfp4"]["enc"][i]["o"]
        rc = fvk.nvfp4_quant(enc_o_ptr, ENC_D, x4, x4sf, self._ffn_fp4_s(("enc_o", i, "gs")), seq, ENC_D, stream)
        if rc == 0:
            rc = fvk.nvfp4_gemm_bias_res_bf16out(x4, o_w, x4sf, o_sf, self._ffn_fp4_zero_bias.ptr.value, 0,
                                                 B["encoder_x_norm"].ptr.value, seq, ENC_D, ENC_D,
                                                 self._ffn_fp4_s(("enc_o", i, "alpha")), 0.0, 1, stream)
        if rc != 0:
            raise RuntimeError(f"Gemma NVFP4 attention output layer {i} failed: status {rc}")
    elif use_int8_enc:
        self._enc_int8_gemm(
            enc_o_ptr, seq * ENC_D,
            f"encoder_attn_o_w_{i}",
            B["encoder_x_norm"].ptr.value,
            seq, ENC_D, ENC_D, stream)
    elif self.use_fp8:
        self._fp8_gemm(
            enc_o_ptr, seq * ENC_D,
            f"encoder_attn_o_w_{i}",
            B["encoder_x_norm"].ptr.value,
            seq, ENC_D, ENC_D, stream)
    else:
        gemm.bf16_nn(
            enc_o_ptr, W["encoder_attn_o_w"][i],
            B["encoder_x_norm"].ptr.value,
            seq, ENC_D, ENC_D, stream=stream)

    if fused and self._ffn_fp4:
        # NVFP4 FFN: x += x_norm, x_norm = FFN(RMS(x)); the next layer's
        # fused B1 adds x_norm back (no B5 in fused mode).
        self._encoder_ffn_nvfp4(i, seq, B["encoder_x"].ptr.value, B["encoder_x_norm"].ptr.value, stream)
        return

    # B4: (residual_add + RMSNorm) fused → INT8 gate GEMM + SiLU-gated up GEMM
    if use_int8_enc:
        # Fused: x += x_norm (attn_o); RMSNorm(x) → INT8.
        # Gate and up are quantized from the same activation (act_i8, act_scale).
        # Gate GEMM writes gate_buf; up GEMM + SiLU-gated EVT writes hidden
        # directly — eliminating the separate gate_geglu_merged kernel.
        gate_name = f"encoder_ffn_gate_w_{i}"
        up_name   = f"encoder_ffn_up_w_{i}"
        act_scale = self._int8_scale_buf(gate_name, seq)
        act_i8_ptr = self._pick_enc_int8_scratch(seq * ENC_D)
        fvk.residual_add_rms_norm_int8_rowwise(
            B["encoder_x"].ptr.value, B["encoder_x_norm"].ptr.value,
            self._rms_ones_enc.ptr.value,
            act_i8_ptr, act_scale.ptr.value,
            seq, ENC_D, 1e-6, stream=stream)
        # Gate GEMM → gate_buf (seq, ENC_H)
        self._int8_gemm_fused(
            act_i8_ptr, gate_name,
            B["encoder_gate_buf"].ptr.value,
            seq, ENC_H, ENC_D,
            act_scale.ptr.value, stream)
        # Up GEMM + SiLU(gate)*up in EVT epilogue → encoder_hidden (seq, ENC_H)
        self._int8_silu_gated_gemm_fused(
            act_i8_ptr, up_name,
            B["encoder_gate_buf"].ptr.value,
            B["encoder_hidden"].ptr.value,
            seq, ENC_H, ENC_D, act_scale.ptr.value, stream)
    elif fused:
        # Fused: residual + RMS → FP8 in one kernel, then FP8 GEMM
        gu_name = f"encoder_ffn_gate_up_w_{i}"
        act_scale_gu = self.fp8_act_scales[gu_name].ptr.value
        fvk.residual_add_rms_norm_fp8(
            B["encoder_x"].ptr.value, B["encoder_x_norm"].ptr.value,
            self._rms_ones_enc.ptr.value,
            B["enc_act_fp8"].ptr.value,
            seq, ENC_D, 1e-6, act_scale_gu, stream=stream)
        self._fp8_gemm_fused(
            B["enc_act_fp8"].ptr.value, gu_name,
            B["encoder_gate_merged"].ptr.value,
            seq, 2 * ENC_H, ENC_D, act_scale_gu, stream)
    elif self.use_fp8:
        # Pre-calibration: separate residual + rms + fp8_gemm
        fvk.residual_add(
            B["encoder_x"].ptr.value, B["encoder_x_norm"].ptr.value,
            seq * ENC_D, stream=stream)
        fvk.rms_norm(
            B["encoder_x"].ptr.value, self._rms_ones_enc.ptr.value,
            B["encoder_x_norm"].ptr.value,
            seq, ENC_D, 1e-6, stream=stream)
        self._fp8_gemm(
            B["encoder_x_norm"].ptr.value, seq * ENC_D,
            f"encoder_ffn_gate_up_w_{i}",
            B["encoder_gate_merged"].ptr.value,
            seq, 2 * ENC_H, ENC_D, stream)
    else:
        fvk.residual_add(
            B["encoder_x"].ptr.value, B["encoder_x_norm"].ptr.value,
            seq * ENC_D, stream=stream)
        fvk.rms_norm(
            B["encoder_x"].ptr.value, self._rms_ones_enc.ptr.value,
            B["encoder_x_norm"].ptr.value,
            seq, ENC_D, 1e-6, stream=stream)
        # Non-FP8 path: gate+up are separate 2 GEMMs into gate and hidden
        gemm.bf16_nn(B["encoder_x_norm"].ptr.value, W["encoder_ffn_gate_w"][i], B["encoder_gate_merged"].ptr.value, seq, 2 * ENC_H, ENC_D, stream=stream)

    # SiLU(gate) * up → hidden (already done by silu_gated EVT above for INT8),
    # then FFN down GEMM.
    if use_int8_enc:
        # encoder_hidden already has SiLU(gate)*up from the EVT kernel above.
        # Just run the down projection.
        self._enc_int8_gemm(
            B["encoder_hidden"].ptr.value, seq * ENC_H,
            f"encoder_ffn_down_w_{i}",
            B["encoder_x_norm"].ptr.value,
            seq, ENC_D, ENC_H, stream)
    elif fused:
        down_name = f"encoder_ffn_down_w_{i}"
        act_scale_down = self.fp8_act_scales[down_name].ptr.value
        fvk.gate_geglu_merged_fp8(
            B["encoder_gate_merged"].ptr.value,
            B["enc_act_fp8_large"].ptr.value,
            seq, ENC_H, act_scale_down, stream=stream)
        self._fp8_gemm_fused(
            B["enc_act_fp8_large"].ptr.value, down_name,
            B["encoder_x_norm"].ptr.value,
            seq, ENC_D, ENC_H, act_scale_down, stream)
    elif self.use_fp8:
        fvk.gate_geglu_merged(
            B["encoder_gate_merged"].ptr.value,
            B["encoder_hidden"].ptr.value,
            seq, ENC_H, stream=stream)
        self._fp8_gemm(
            B["encoder_hidden"].ptr.value, seq * ENC_H,
            f"encoder_ffn_down_w_{i}",
            B["encoder_x_norm"].ptr.value,
            seq, ENC_D, ENC_H, stream)
    else:
        if self._qmq_prefix_geglu:
            self._w4a4_bank.prefix_geglu(i, B["encoder_gate_merged"].ptr.value,
                                         B["encoder_hidden"].ptr.value, seq, ENC_H, stream)
        else:
            fvk.gate_geglu_merged(B["encoder_gate_merged"].ptr.value, B["encoder_hidden"].ptr.value, seq, ENC_H, stream=stream)
        gemm.bf16_nn(
            B["encoder_hidden"].ptr.value, W["encoder_ffn_down_w"][i],
            B["encoder_x_norm"].ptr.value,
            seq, ENC_D, ENC_H, stream=stream)

    # B5: Residual (skipped in fused mode — next layer's B1 handles it)
    if not fused:
        fvk.residual_add(
            B["encoder_x"].ptr.value, B["encoder_x_norm"].ptr.value,
            seq * ENC_D, stream=stream)


def _decoder_layer(self, i: int, step: int, enc_seq: int, ds: int,
                   skip_c1: bool, stream: int) -> None:
    """One Gemma-300M decoder layer."""
    fvk = self.fvk
    if self._qmq_decoder_consumers:
        bank = self._w4a4_bank
        norm, residual, geglu = bank.norm, bank.residual, bank.geglu
        rope, rope_devpos = bank.chain.qkv_split_rope, bank.chain.qkv_split_rope_devpos
        attention = self._split_kv.run
    else:
        norm, residual, geglu = fvk.ada_rms_norm_style, fvk.gate_mul_residual, fvk.gate_geglu_merged
        rope, rope_devpos = fvk.qkv_split_rope, fvk.qkv_split_rope_devpos
        attention = self.attn.run
    gemm = self.gemm
    W = self.weights
    B = self.bufs
    attn_ptrs = self._attn_ptrs
    fused = self.use_fp8_decoder and self.fp8_calibrated
    if fused and self._skinny:
        self._decoder_layer_skinny(i, step, enc_seq, ds, skip_c1, stream)
        return

    # C1: AdaRMSNorm with style modulation → FP8 (fused) or BF16
    qkv_name = f"decoder_attn_qkv_w_{i}"
    if fused:
        act_scale_qkv = self._fp8_static_scale_ptr(qkv_name)
        if not skip_c1:
            fvk.ada_rms_norm_style_fp8(
                B["decoder_x"].ptr.value, self._rms_ones_dec.ptr.value,
                self._style_slice_ptr("decoder_style_attn", step, i),
                B["dec_act_fp8"].ptr.value, B["gate_buf"].ptr.value,
                ds, DEC_D, 1e-6, act_scale_qkv, stream=stream)
        self._fp8_gemm_fused(
            B["dec_act_fp8"].ptr.value, qkv_name,
            B["decoder_QKV"].ptr.value,
            ds, (DEC_NH + 2 * DEC_NKV) * DEC_HD, DEC_D,
            act_scale_qkv, stream)
    else:
        if self.use_int8_decoder:
            act_i8_ptr = B["dec_act_int8"].ptr.value
            act_scale_qkv = self._int8_scale_buf(qkv_name, ds).ptr.value
            if not skip_c1:
                fvk.ada_rms_norm_style_int8(
                    B["decoder_x"].ptr.value, self._rms_ones_dec.ptr.value,
                    self._style_slice_ptr("decoder_style_attn", step, i),
                    act_i8_ptr, B["gate_buf"].ptr.value,
                    ds, DEC_D, 1e-6, act_scale_qkv, stream=stream)
        else:
            norm(
                B["decoder_x"].ptr.value, self._rms_ones_dec.ptr.value,
                self._style_slice_ptr("decoder_style_attn", step, i),
                B["x_normed_buf"].ptr.value, B["gate_buf"].ptr.value,
                ds, DEC_D, 1e-6, stream=stream)
        if self.use_fp8_decoder:
            self._fp8_gemm(
                B["x_normed_buf"].ptr.value, ds * DEC_D,
                qkv_name,
                B["decoder_QKV"].ptr.value,
                ds, (DEC_NH + 2 * DEC_NKV) * DEC_HD, DEC_D, stream)
        elif self.use_int8_decoder:
            self._int8_gemm_fused(
                B["dec_act_int8"].ptr.value, qkv_name,
                B["decoder_QKV"].ptr.value,
                ds, (DEC_NH + 2 * DEC_NKV) * DEC_HD, DEC_D,
                self._int8_scale_buf(qkv_name, ds).ptr.value, stream)
        else:
            gemm.bf16_nn(
                B["x_normed_buf"].ptr.value, W["decoder_attn_qkv_w"][i],
                B["decoder_QKV"].ptr.value,
                ds, (DEC_NH + 2 * DEC_NKV) * DEC_HD, DEC_D, stream=stream)

    # C2: QKV split + RoPE. Decoder K/V write into enc cache after prefix.
    if self._fixed_shape:
        # Fixed graph: append the action K/V right after the VALID prefix
        # (runtime row offset = devpos), so cross-attn over [0:valid+chunk]
        # is one contiguous (seqused) call. K/V pointers are cache base.
        k_base, v_base = self._enc_kv_layer_ptrs(i, offset_tokens=0)
        rope_devpos(
            B["decoder_QKV"].ptr.value,
            B["decoder_rope_weights"].ptr.value,
            attn_ptrs["dec_Q"],
            k_base, v_base, self.attn.dec_devpos.data_ptr(),
            ds, DEC_NH * DEC_HD, DEC_NKV * DEC_HD, DEC_NKV * DEC_HD,
            DEC_HD, stream=stream)
    else:
        k_ptr, v_ptr = self._enc_kv_layer_ptrs(i, offset_tokens=enc_seq)
        rope(
            B["decoder_QKV"].ptr.value,
            B["decoder_rope_weights"].ptr.value,
            attn_ptrs["dec_Q"],
            k_ptr, v_ptr,
            ds, DEC_NH * DEC_HD, DEC_NKV * DEC_HD, DEC_NKV * DEC_HD,
            DEC_HD, stream=stream)

    # C3: Cross-attention (decoder Q over enc+dec K/V cache) — returns ptr.
    dec_o_ptr = attention(
        "decoder", i,
        q_seq=ds,
        kv_seq=enc_seq + ds,
        stream=stream,
    )

    # C4: Attn output projection
    if self.use_fp8_decoder:
        self._fp8_gemm(
            dec_o_ptr, ds * DEC_NH * DEC_HD,
            f"decoder_attn_o_w_{i}",
            B["x_normed_buf"].ptr.value,
            ds, DEC_D, DEC_NH * DEC_HD, stream)
    elif self.use_int8_decoder:
        self._int8_gemm(
            dec_o_ptr, ds * DEC_NH * DEC_HD,
            f"decoder_attn_o_w_{i}",
            B["x_normed_buf"].ptr.value,
            ds, DEC_D, DEC_NH * DEC_HD, stream)
    else:
        gemm.bf16_nn(
            dec_o_ptr, W["decoder_attn_o_w"][i],
            B["x_normed_buf"].ptr.value,
            ds, DEC_D, DEC_NH * DEC_HD, stream=stream)

    # C4→C5: gate*residual + AdaRMSNorm + FFN gate_up (fused SiLU-gated for INT8)
    gu_name   = f"decoder_ffn_gate_up_w_{i}"    # FP8/BF16 merged name (legacy)
    gate_name = f"decoder_ffn_gate_w_{i}"       # INT8 separate gate
    up_name   = f"decoder_ffn_up_w_{i}"         # INT8 separate up
    if fused:
        act_scale_gu = self._fp8_static_scale_ptr(gu_name)
        fvk.gate_residual_ada_norm_fp8(
            B["decoder_x"].ptr.value, B["x_normed_buf"].ptr.value,
            B["gate_buf"].ptr.value,
            self._rms_ones_dec.ptr.value,
            self._style_slice_ptr("decoder_style_ffn", step, i),
            B["dec_act_fp8"].ptr.value, B["gate_buf"].ptr.value,
            ds, DEC_D, 1e-6, act_scale_gu, stream=stream)
        self._fp8_gemm_fused(
            B["dec_act_fp8"].ptr.value, gu_name,
            B["decoder_gate_merged"].ptr.value,
            ds, 2 * DEC_H, DEC_D, act_scale_gu, stream)
    else:
        if self.use_int8_decoder:
            act_i8_ptr = B["dec_act_int8"].ptr.value
            act_scale_gate = self._int8_scale_buf(gate_name, ds).ptr.value
            fvk.gate_residual_ada_norm_int8(
                B["decoder_x"].ptr.value, B["x_normed_buf"].ptr.value,
                B["gate_buf"].ptr.value,
                self._rms_ones_dec.ptr.value,
                self._style_slice_ptr("decoder_style_ffn", step, i),
                act_i8_ptr, B["gate_buf"].ptr.value,
                ds, DEC_D, 1e-6, act_scale_gate, stream=stream)
        else:
            residual(
                B["decoder_x"].ptr.value, B["x_normed_buf"].ptr.value,
                B["gate_buf"].ptr.value, ds * DEC_D, stream=stream)
            norm(
                B["decoder_x"].ptr.value, self._rms_ones_dec.ptr.value,
                self._style_slice_ptr("decoder_style_ffn", step, i),
                B["x_normed_buf"].ptr.value, B["gate_buf"].ptr.value,
                ds, DEC_D, 1e-6, stream=stream)
        if self.use_fp8_decoder:
            self._fp8_gemm(
                B["x_normed_buf"].ptr.value, ds * DEC_D,
                gu_name,
                B["decoder_gate_merged"].ptr.value,
                ds, 2 * DEC_H, DEC_D, stream)
        elif self.use_int8_decoder:
            # INT8: separate gate GEMM → decoder_gate_buf,
            #       up GEMM + SiLU-gated EVT → decoder_hidden.
            #       Eliminates gate_geglu_merged (C6).
            act_scale_gu_ptr = self._int8_scale_buf(gate_name, ds).ptr.value
            act_i8 = B["dec_act_int8"].ptr.value
            self._int8_gemm_fused(
                act_i8, gate_name,
                B["decoder_gate_buf"].ptr.value,
                ds, DEC_H, DEC_D,
                act_scale_gu_ptr, stream)
            self._int8_silu_gated_gemm_fused(
                act_i8, up_name,
                B["decoder_gate_buf"].ptr.value,
                B["decoder_hidden"].ptr.value,
                ds, DEC_H, DEC_D, act_scale_gu_ptr, stream)
        else:
            gemm.bf16_nn(B["x_normed_buf"].ptr.value, W["decoder_ffn_gate_w"][i], B["decoder_gate_merged"].ptr.value, ds, 2 * DEC_H, DEC_D, stream=stream)

    # C6: SiLU(gate) * up → FFN down
    down_name = f"decoder_ffn_down_w_{i}"
    if fused:
        act_scale_down = self._fp8_static_scale_ptr(down_name)
        fvk.gate_geglu_merged_fp8(
            B["decoder_gate_merged"].ptr.value,
            B["dec_act_fp8_large"].ptr.value,
            ds, DEC_H, act_scale_down, stream=stream)
        self._fp8_gemm_fused(
            B["dec_act_fp8_large"].ptr.value, down_name,
            B["x_normed_buf"].ptr.value,
            ds, DEC_D, DEC_H, act_scale_down, stream)
    elif self.use_fp8_decoder:
        geglu(
            B["decoder_gate_merged"].ptr.value,
            B["decoder_hidden"].ptr.value,
            ds, DEC_H, stream=stream)
        self._fp8_gemm(
            B["decoder_hidden"].ptr.value, ds * DEC_H,
            down_name,
            B["x_normed_buf"].ptr.value,
            ds, DEC_D, DEC_H, stream)
    elif self.use_int8_decoder:
        # decoder_hidden already filled by SiLU-gated EVT in C4→C5.
        # Skip gate_geglu_merged — go directly to down GEMM.
        self._int8_gemm(
            B["decoder_hidden"].ptr.value, ds * DEC_H,
            down_name,
            B["x_normed_buf"].ptr.value,
            ds, DEC_D, DEC_H, stream)
    else:
        geglu(B["decoder_gate_merged"].ptr.value, B["decoder_hidden"].ptr.value, ds, DEC_H, stream=stream)
        gemm.bf16_nn(
            B["decoder_hidden"].ptr.value, W["decoder_ffn_down_w"][i],
            B["x_normed_buf"].ptr.value,
            ds, DEC_D, DEC_H, stream=stream)

    # C7→C1_next: gate*residual + next layer's AdaRMSNorm → FP8 (fused)
    if fused and i < DEC_L - 1:
        next_qkv = f"decoder_attn_qkv_w_{i + 1}"
        act_scale_next = self._fp8_static_scale_ptr(next_qkv)
        fvk.gate_residual_ada_norm_fp8(
            B["decoder_x"].ptr.value, B["x_normed_buf"].ptr.value,
            B["gate_buf"].ptr.value,
            self._rms_ones_dec.ptr.value,
            self._style_slice_ptr("decoder_style_attn", step, i + 1),
            B["dec_act_fp8"].ptr.value, B["gate_buf"].ptr.value,
            ds, DEC_D, 1e-6, act_scale_next, stream=stream)
    elif self.use_int8_decoder and i < DEC_L - 1:
        next_qkv = f"decoder_attn_qkv_w_{i + 1}"
        act_scale_next = self._int8_scale_buf(next_qkv, ds).ptr.value
        fvk.gate_residual_ada_norm_int8(
            B["decoder_x"].ptr.value, B["x_normed_buf"].ptr.value,
            B["gate_buf"].ptr.value,
            self._rms_ones_dec.ptr.value,
            self._style_slice_ptr("decoder_style_attn", step, i + 1),
            B["dec_act_int8"].ptr.value, B["gate_buf"].ptr.value,
            ds, DEC_D, 1e-6, act_scale_next, stream=stream)
    else:
        residual(
            B["decoder_x"].ptr.value, B["x_normed_buf"].ptr.value,
            B["gate_buf"].ptr.value, ds * DEC_D, stream=stream)


def transformer_decoder(self, stream: int = 0,
                        rtc_prefix_len: int = 0) -> None:
    """Run 10-step diffusion denoise on ``bufs['diffusion_noise']``."""
    fvk = self.fvk
    gemm = self.gemm
    W = self.weights
    B = self.bufs
    enc_seq = self.encoder_seq_len
    ds = self.chunk_size
    fused = self.use_fp8_decoder and self.fp8_calibrated

    prev_decoder_step = getattr(self, "_fp8_current_decoder_step", -1)
    try:
        for step in range(self.num_steps):
            self._fp8_current_decoder_step = step
            self._copy_rtc_prefix(rtc_prefix_len, stream)
            skinny_step = fused and self._skinny
            if skinny_step and self._dec_fp4:
                # C0 + C1 of layer 0 in one launch, the norm emitting NVFP4.
                rc = fvk.pi05_dec_fp4_action_in_norm(
                    B["diffusion_noise"].ptr.value,
                    W["decoder_action_in_proj_w"], W["decoder_action_in_proj_b"],
                    B["decoder_x"].ptr.value, self._rms_ones_dec.ptr.value,
                    self._style_slice_ptr("decoder_style_attn", step, 0),
                    B["dec_act_fp8"].ptr.value, B["dec_act_sf"].ptr.value, B["gate_buf"].ptr.value,
                    self._fp8_static_scale_ptr("decoder_attn_qkv_w_0"),
                    ds, 1e-6, self._skinny_pdl, stream)
                if rc != 0:
                    raise RuntimeError(f"NVFP4 decoder action_in failed: cudaError {rc}")
            elif skinny_step:
                # C0 + C1 of layer 0 in one launch: action input
                # projection with bias into the residual stream, then
                # the first adaptive norm to FP8.
                rc = fvk.pi05_dec_skinny_action_in_norm(
                    B["diffusion_noise"].ptr.value,
                    W["decoder_action_in_proj_w"], W["decoder_action_in_proj_b"],
                    B["decoder_x"].ptr.value, self._rms_ones_dec.ptr.value,
                    self._style_slice_ptr("decoder_style_attn", step, 0),
                    B["dec_act_fp8"].ptr.value, B["gate_buf"].ptr.value,
                    self._fp8_static_scale_ptr("decoder_attn_qkv_w_0"),
                    ds, 1e-6, self._skinny_pdl, stream)
                if rc != 0:
                    raise RuntimeError(f"skinny decoder action_in failed: cudaError {rc}")
            else:
                # C0: Action input projection: noise (ds, 32) → decoder_x (ds, 1024)
                gemm.bf16_nn(
                    B["diffusion_noise"].ptr.value,
                    W["decoder_action_in_proj_w"],
                    B["decoder_x"].ptr.value,
                    ds, DEC_D, ACTION_DIM, stream=stream)
                self._bias_add_bf16(
                    B["decoder_x"].ptr.value, W["decoder_action_in_proj_b"],
                    ds, DEC_D, stream)

            # 18 decoder layers
            self._dynamic_step(step, enc_seq, ds, stream)

            if skinny_step:
                # C8 in one launch: output projection with bias, the
                # trace copies, and the in-place Euler update.
                trace_x = trace_delta = 0
                if self.denoise_trace:
                    off = step * ds * ACTION_DIM * 2
                    trace_x = B["denoise_trace_x"].ptr.value + off
                    trace_delta = B["denoise_trace_delta"].ptr.value + off
                if self.sde:
                    rc = fvk.pi05_dec_skinny_action_out_residual_sde(
                        B["x_normed_buf"].ptr.value,
                        W["decoder_action_out_proj_w"], W["decoder_action_out_proj_b"],
                        B["decoder_action_buf"].ptr.value, B["diffusion_noise"].ptr.value,
                        trace_x, trace_delta, *self._sde_step_ptrs(step, ds),
                        ds, self._skinny_pdl, stream)
                else:
                    rc = fvk.pi05_dec_skinny_action_out_residual(
                        B["x_normed_buf"].ptr.value,
                        W["decoder_action_out_proj_w"], W["decoder_action_out_proj_b"],
                        B["decoder_action_buf"].ptr.value, B["diffusion_noise"].ptr.value,
                        trace_x, trace_delta, ds, self._skinny_pdl, stream)
                if rc != 0:
                    raise RuntimeError(f"skinny decoder action_out failed: cudaError {rc}")
            else:
                # C8: Final AdaRMSNorm + output projection
                gemm.bf16_nn(
                    B["x_normed_buf"].ptr.value,
                    W["decoder_action_out_proj_w"],
                    B["decoder_action_buf"].ptr.value,
                    ds, ACTION_DIM, DEC_D, stream=stream)
                self._bias_add_bf16(
                    B["decoder_action_buf"].ptr.value,
                    W["decoder_action_out_proj_b"],
                    ds, ACTION_DIM, stream)
                if self.denoise_trace:
                    self._record_denoise_step(
                        step, B["diffusion_noise"], B["decoder_action_buf"],
                        ds, stream)
                # noise += action_buf (weights pre-scaled by -1/num_steps by frontend)
                if self.sde:
                    eps_ptr, sigma_ptr = self._sde_step_ptrs(step, ds)
                    rc = fvk.pi05_sde_residual_add(
                        B["diffusion_noise"].ptr.value,
                        B["decoder_action_buf"].ptr.value,
                        eps_ptr, sigma_ptr, ds * ACTION_DIM, stream)
                    if rc != 0:
                        raise RuntimeError(f"pi05_sde_residual_add failed: cudaError {rc}")
                else:
                    fvk.residual_add(
                        B["diffusion_noise"].ptr.value,
                        B["decoder_action_buf"].ptr.value,
                        ds * ACTION_DIM, stream=stream)
            self._copy_rtc_prefix(rtc_prefix_len, stream)
    finally:
        self._fp8_current_decoder_step = prev_decoder_step

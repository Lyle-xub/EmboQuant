# SPDX-License-Identifier: Apache-2.0
# Portions derived from FlashRT. See ../../../Kernal/licenses/FlashRT-NOTICE.
"""Pinned Thor inference stages with explicit per-stage routing callbacks."""

import math

from flash_rt.hardware.thor.shared_primitives import (
    _encoder_forward_fp16,
    _siglip_forward_fp16,
)
from flash_rt.models.pi05.pipeline_thor import (
    _action_update_fp16,
    _copy_rtc_prefix,
    _decoder_forward_fp16,
)


def siglip_forward(
    gemm, fvk, bufs, weights, dims, stream=0, *, attn=None, use_fp8=True, dispatch
):
    """Full SigLIP vision encoder ≡ siglip_forward_fp8_v7.

    Per-view independent attention (v7 strided FMHA).
    LayerNorm → FP8 → QKV GEMM → FMHA → FP8 → O GEMM+res → LN → FP8 → Up GELU → FP8 → Down+res

    Args:
        gemm: GemmRunner instance
        fvk: flash_rt_kernels module
        bufs: dict of GPU buffer pointers
            x (S,D), x_fp8 (S,D), qkv (S,3D), attn_out (S,D),
            hidden (S,H), hid_fp8 (S,H), scratch (S, max(D,H))
            When use_fp8=False: also expects ``x_norm`` (S,D fp16) and
            ``fg`` (S,D fp16) scratch buffers; ``x_fp8`` / ``hid_fp8``
            may be ignored.
        weights: dict — per-layer lists of GPU pointers
            ln_attn_w[L], ln_attn_b[L], qkv_w[L], qkv_b[L],
            o_w[L], o_b[L], ln_ffn_w[L], ln_ffn_b[L],
            up_w[L], up_b[L], down_w[L], down_b[L],
            alpha[L*4] (host floats; unused when use_fp8=False)
        dims: dict — S, D, H, NH, HD, L, num_views, seq_per_view
        use_fp8: When False, run a pure FP16 forward (no FP8 cast, no
            descale alpha; weights are FP16 [K,N] in the same layout).
    """
    if not use_fp8:
        return _siglip_forward_fp16(gemm, fvk, bufs, weights, dims, stream, attn=attn)
    S = dims["S"]
    D = dims["D"]
    H = dims["H"]
    NH = dims["NH"]
    HD = dims["HD"]
    L = dims["L"]
    nv = dims["num_views"]
    spv = dims["seq_per_view"]
    x = bufs["x"]
    x_fp8 = bufs["x_fp8"]
    qkv = bufs["qkv"]
    attn_out = bufs["attn_out"]
    hidden = bufs["hidden"]
    hid_fp8 = bufs["hid_fp8"]
    alpha = weights["alpha"]
    for l in range(L):

        def run_selected():
            a_qkv = alpha[l * 4 + 0]
            a_o = alpha[l * 4 + 1]
            a_up = alpha[l * 4 + 2]
            a_down = alpha[l * 4 + 3]
            fvk.layer_norm_fp8(
                x,
                x_fp8,
                weights["ln_attn_w"][l],
                weights["ln_attn_b"][l],
                S,
                D,
                1e-05,
                stream,
            )
            gemm.fp8_nn_bias(
                x_fp8,
                weights["qkv_w"][l],
                qkv,
                weights["qkv_b"][l],
                S,
                3 * D,
                D,
                a_qkv,
                stream,
            )
            scale = 1.0 / math.sqrt(float(HD))
            if attn is not None:
                attn.run("siglip", 0, q_seq=spv, stream=stream)
            else:
                stride = 3 * D
                Q_ptr = qkv
                K_ptr = qkv + D * 2
                V_ptr = qkv + 2 * D * 2
                fvk.fmha_strided_full(
                    Q_ptr,
                    K_ptr,
                    V_ptr,
                    attn_out,
                    nv,
                    spv,
                    spv,
                    NH,
                    NH,
                    HD,
                    stride,
                    stride,
                    stream,
                )
            fvk.quantize_fp8_static_fp16(
                attn_out, x_fp8, weights["unit_scale"], S * D, stream
            )
            gemm.fp8_nn_bias_res(
                x_fp8, weights["o_w"][l], x, weights["o_b"][l], S, D, D, a_o, stream
            )
            fvk.layer_norm_fp8(
                x,
                x_fp8,
                weights["ln_ffn_w"][l],
                weights["ln_ffn_b"][l],
                S,
                D,
                1e-05,
                stream,
            )
            gemm.fp8_nn_gelu_bias(
                x_fp8,
                weights["up_w"][l],
                hidden,
                weights["up_b"][l],
                S,
                H,
                D,
                a_up,
                stream,
            )
            fvk.quantize_fp8_static_fp16(
                hidden, hid_fp8, weights["unit_scale"], S * H, stream
            )
            gemm.fp8_nn_bias_res(
                hid_fp8,
                weights["down_w"][l],
                x,
                weights["down_b"][l],
                S,
                D,
                H,
                a_down,
                stream,
            )

        dispatch("vision", l, x, S * D, run_selected, stream)


def encoder_forward(
    gemm, fvk, bufs, weights, dims, stream=0, *, attn=None, use_fp8=True, dispatch
):
    """Full encoder forward ≡ encoder_full_static_cutlass.

    Static FP8 descale scheme:
      - RMSNorm→FP8 with per-layer calibrated act_scale
      - CUTLASS GEMM with alpha = alpha_host (act_scale * w_scale, precomputed)
      - quantize_fp8_static with act_scale
      - GELU(gate) × up with act_scale
      - All descaling fused into GEMM alpha

    Args:
        gemm: GemmRunner
        fvk: flash_rt_kernels module
        bufs: dict — x, x_fp8, qkv, logits, attn_out, o_fp8, gate, hidden, hid_fp8, fg, ctx
        weights: dict — qkv_w[L], o_w[L], gate_w[L], down_w[L], rope, Kc, Vc,
                        act_scales (device float ptr), alpha_host (host list[L*4])
        dims: dict — Se, D, H, NH, HD, L, total_keys
        use_fp8: When False, run a pure FP16 forward. Bufs must
            additionally provide ``x_norm`` (Se*D fp16) and ``ones``
            (D fp16, all 1.0) for noweight RMSNorm; weights must point
            at FP16 [K,N] tensors and ``act_scales``/``alpha_host`` are
            ignored.
    """
    if not use_fp8:
        return _encoder_forward_fp16(gemm, fvk, bufs, weights, dims, stream, attn=attn)
    Se = dims["Se"]
    D = dims["D"]
    H = dims["H"]
    NH = dims["NH"]
    HD = dims["HD"]
    L = dims["L"]
    total_keys = dims["total_keys"]
    Q_dim = NH * HD
    K_dim = HD
    attn_scale = 1.0 / math.sqrt(float(HD))
    x = bufs["x"]
    x_fp8 = bufs["x_fp8"]
    qkv = bufs["qkv"]
    logits = bufs["logits"]
    attn_out = bufs["attn_out"]
    o_fp8 = bufs["o_fp8"]
    gate = bufs["gate"]
    hid_fp8 = bufs["hid_fp8"]
    fg = bufs["fg"]
    act_scales = weights["act_scales"]
    alpha_host = weights["alpha_host"]
    for l in range(L):

        def run_selected():
            last = l == L - 1
            as_qkv = act_scales + (l * 4 + 0) * 4
            as_o = act_scales + (l * 4 + 1) * 4
            as_gu = act_scales + (l * 4 + 2) * 4
            as_d = act_scales + (l * 4 + 3) * 4
            fvk.rms_norm_fp8_noweight_fp16(x, x_fp8, Se, D, as_qkv, stream)
            fvk.cutlass_fp8_sq(
                x_fp8,
                weights["qkv_w"][l],
                qkv,
                Se,
                2560,
                D,
                alpha_host[l * 4 + 0],
                0.0,
                stream,
            )
            kv_elem_off = l * total_keys * HD
            fvk.qkv_split_rope_kvcache_fp16(
                qkv,
                weights["rope"],
                attn_out,
                weights["Kc"],
                weights["Vc"],
                Se,
                Q_dim,
                K_dim,
                HD,
                2560,
                kv_elem_off,
                HD,
                stream,
            )
            if not last:
                if attn is not None:
                    attn.run("encoder", l, q_seq=Se, stream=stream)
                else:
                    K_ptr = weights["Kc"] + kv_elem_off * 2
                    V_ptr = weights["Vc"] + kv_elem_off * 2
                    fvk.attention_qkv_fp16(
                        bufs["ctx"],
                        attn_out,
                        K_ptr,
                        V_ptr,
                        logits,
                        attn_out,
                        Se,
                        Se,
                        NH,
                        HD,
                        attn_scale,
                        stream,
                    )
                fvk.quantize_fp8_static_fp16(attn_out, o_fp8, as_o, Se * D, stream)
                fvk.cutlass_fp8_sq(
                    o_fp8,
                    weights["o_w"][l],
                    fg,
                    Se,
                    D,
                    D,
                    alpha_host[l * 4 + 1],
                    0.0,
                    stream,
                )
                fvk.residual_add_rms_norm_fp8_noweight_fp16(
                    x, fg, x_fp8, Se, D, as_gu, stream
                )
                fvk.cutlass_fp8_t1(
                    x_fp8,
                    weights["gate_w"][l],
                    gate,
                    Se,
                    H * 2,
                    D,
                    alpha_host[l * 4 + 2],
                    0.0,
                    stream,
                )
                fvk.gate_geglu_merged_fp8_fp16(gate, hid_fp8, Se, H, as_d, stream)
                fvk.cutlass_fp8_wide(
                    hid_fp8,
                    weights["down_w"][l],
                    fg,
                    Se,
                    D,
                    H,
                    alpha_host[l * 4 + 3],
                    0.0,
                    stream,
                )
                fvk.residual_add_fp16(x, fg, Se * D, stream)

        dispatch("prefix", l, x, Se * D, run_selected, stream)


def decoder_forward(
    ctx,
    fvk,
    bufs,
    weights,
    dims,
    stream=0,
    *,
    attn=None,
    use_fp8=True,
    rtc_prefix_len: int = 0,
    dispatch,
):
    """Full AE decoder forward pass ≡ pi05 ae_forward_static.

    Args:
        ctx: FvkContext (C++ object with cuBLAS handle)
        fvk: flash_rt_kernels module
        bufs: dict of GPU buffer pointers (uintptr_t)
            noise, x, xn, gate, qkv, logits, attn_out, hid, fg,
            xn_fp8, hid_fp8, ctx_fp8     [xn_fp8/hid_fp8/ctx_fp8 only when use_fp8=True]
        weights: dict of GPU buffer pointers
            ain_w, ain_b, sa, qw, Kc, Vc, ow, sf, gw, dw,
            aow, aob, fs, rope, w_scales, act_scales
            (w_scales/act_scales unused when use_fp8=False — weights are FP16)
        dims: dict
            S, D, H, NH, HD, steps, layers, enc_seq, total_keys
        stream: CUDA stream (int)
        use_fp8: When True (default) run the production static-FP8 path.
            When False, every GEMM uses ``fvk.gmm_fp16`` and the fused
            FP8 norm/quantize kernels are split into their FP16
            equivalents (``adarms_fp16``, ``gate_res_fp16``,
            ``gate_geglu_merged_fp16``). Used for FP16 baseline runs.
        rtc_prefix_len: Optional prefix length for RTC prefix-lock action
            graphs. When non-zero, the prefix rows of ``noise`` are restored
            from ``bufs['rtc_prev_action_chunk']`` before each denoise step and
            after each action update.
    """
    if not use_fp8:
        return _decoder_forward_fp16(
            ctx,
            fvk,
            bufs,
            weights,
            dims,
            stream,
            attn=attn,
            rtc_prefix_len=rtc_prefix_len,
        )
    S = dims["S"]
    D = dims["D"]
    H = dims["H"]
    NH = dims["NH"]
    HD = dims["HD"]
    steps = dims["steps"]
    layers = dims["layers"]
    enc_seq = dims["enc_seq"]
    total_keys = dims["total_keys"]
    fixed_shape = bool(dims.get("fixed_shape", False))
    if fixed_shape and attn is None:
        raise ValueError("Pi0.5 Thor fixed_shape decoder requires attn backend")
    D3 = 3 * D
    Q_dim = NH * HD
    K_dim = HD
    attn_scale = 1.0 / math.sqrt(float(HD))
    noise = bufs["noise"]
    x = bufs["x"]
    xn = bufs["xn"]
    gate = bufs["gate"]
    qkv = bufs["qkv"]
    logits = bufs["logits"]
    attn_out = bufs["attn_out"]
    hid = bufs["hid"]
    fg = bufs["fg"]
    action_f32 = bufs.get("action_f32")
    xn_fp8 = bufs["xn_fp8"]
    hid_fp8 = bufs["hid_fp8"]
    ctx_fp8 = bufs["ctx_fp8"]
    ain_w = weights["ain_w"]
    ain_b = weights["ain_b"]
    sa = weights["sa"]
    qw = weights["qw"]
    Kc = weights["Kc"]
    Vc = weights["Vc"]
    ow = weights["ow"]
    sf = weights["sf"]
    gw = weights["gw"]
    dw = weights["dw"]
    aow = weights["aow"]
    aob = weights["aob"]
    aob_dt = weights.get("aob_dt")
    dt = weights.get("dt")
    fs = weights["fs"]
    rope = weights["rope"]
    w_scales = weights["w_scales"]
    act_scales = weights["act_scales"]
    rtc_prefix_len = int(rtc_prefix_len or 0)
    for s in range(steps):
        _copy_rtc_prefix(bufs, dims, stream, rtc_prefix_len)
        step_scale_base = s * layers * 4
        fvk.gmm_fp16(ctx, noise, ain_w, x, S, D, 32, 0.0, stream)
        fvk.add_bias_fp16(x, ain_b, S, D, stream)

        def run_selected():
            for l in range(layers):
                si = (s * layers + l) * S * D3
                sa_ptr = sa + si * 2
                sf_ptr = sf + si * 2
                act_scale_qkv = act_scales + (step_scale_base + l * 4 + 0) * 4
                if l == 0:
                    fvk.fused_adarms_fp8_static_fp16(
                        x, sa_ptr, xn_fp8, gate, S, D, act_scale_qkv, stream
                    )
                w_scale_qkv = w_scales + (l * 4 + 0) * 4
                qw_ptr = qw + l * D * 2560
                fvk.fp8_gemm_descale_fp16(
                    xn_fp8, qw_ptr, qkv, S, 2560, D, act_scale_qkv, w_scale_qkv, stream
                )
                if fixed_shape:
                    kv_offset = l * total_keys * HD
                    fvk.qkv_split_rope_kvcache_fp16_devpos(
                        qkv,
                        rope,
                        attn_out,
                        Kc,
                        Vc,
                        weights["dec_devpos"],
                        S,
                        Q_dim,
                        K_dim,
                        HD,
                        2560,
                        kv_offset,
                        HD,
                        stream,
                    )
                else:
                    kv_offset = l * total_keys * HD + enc_seq * HD
                    fvk.qkv_split_rope_kvcache_fp16(
                        qkv,
                        rope,
                        attn_out,
                        Kc,
                        Vc,
                        S,
                        Q_dim,
                        K_dim,
                        HD,
                        2560,
                        kv_offset,
                        HD,
                        stream,
                    )
                if attn is not None:
                    attn.run("decoder", l, q_seq=S, kv_seq=total_keys, stream=stream)
                else:
                    K_ptr = Kc + l * total_keys * HD * 2
                    V_ptr = Vc + l * total_keys * HD * 2
                    fvk.attention_qkv_fp16(
                        ctx,
                        attn_out,
                        K_ptr,
                        V_ptr,
                        logits,
                        attn_out,
                        S,
                        total_keys,
                        NH,
                        HD,
                        attn_scale,
                        stream,
                    )
                act_scale_o = act_scales + (step_scale_base + l * 4 + 1) * 4
                w_scale_o = w_scales + (l * 4 + 1) * 4
                fvk.quantize_fp8_static_fp16(
                    attn_out, ctx_fp8, act_scale_o, S * NH * HD, stream
                )
                ow_ptr = ow + l * NH * HD * D
                fvk.fp8_gemm_descale_fp16(
                    ctx_fp8, ow_ptr, fg, S, D, NH * HD, act_scale_o, w_scale_o, stream
                )
                act_scale_gu = act_scales + (step_scale_base + l * 4 + 2) * 4
                fvk.gate_res_adarms_fp8_static_fp16(
                    fg, gate, x, sf_ptr, xn_fp8, gate, S, D, act_scale_gu, stream
                )
                w_scale_gu = w_scales + (l * 4 + 2) * 4
                gw_ptr = gw + l * D * H * 2
                fvk.fp8_gemm_descale_fp16(
                    xn_fp8, gw_ptr, fg, S, H * 2, D, act_scale_gu, w_scale_gu, stream
                )
                act_scale_down = act_scales + (step_scale_base + l * 4 + 3) * 4
                fvk.gate_geglu_merged_fp8_fp16(
                    fg, hid_fp8, S, H, act_scale_down, stream
                )
                w_scale_down = w_scales + (l * 4 + 3) * 4
                dw_ptr = dw + l * H * D
                fvk.fp8_gemm_descale_fp16(
                    hid_fp8, dw_ptr, fg, S, D, H, act_scale_down, w_scale_down, stream
                )
                if l < layers - 1:
                    si_next = (s * layers + l + 1) * S * D3
                    sa_next_ptr = sa + si_next * 2
                    act_scale_next = (
                        act_scales + (step_scale_base + (l + 1) * 4 + 0) * 4
                    )
                    fvk.gate_res_adarms_fp8_static_fp16(
                        fg,
                        gate,
                        x,
                        sa_next_ptr,
                        xn_fp8,
                        gate,
                        S,
                        D,
                        act_scale_next,
                        stream,
                    )
                else:
                    fvk.gate_res_fp16(fg, gate, x, S * D, stream)

        dispatch("action", s, x, S * D, run_selected, stream)
        fi = s * S * D3
        fs_ptr = fs + fi * 2
        fvk.adarms_fp16(x, fs_ptr, xn, gate, S, D, stream)
        _action_update_fp16(
            ctx, fvk, xn, aow, aob, noise, S, 32, D, stream, dt, action_f32, aob_dt
        )
        _copy_rtc_prefix(bufs, dims, stream, rtc_prefix_len)


STAGES = {
    "vision": siglip_forward,
    "prefix": encoder_forward,
    "action": decoder_forward,
}

# SPDX-License-Identifier: Apache-2.0
# Portions derived from FlashRT. See ../../../Kernal/licenses/FlashRT-NOTICE.
"""Pinned GR00T N1.7 stages with explicit fused I/O and shared input calls."""

from __future__ import annotations


def qwen3vl_vit_forward(
    gemm,
    fvk,
    bufs,
    weights,
    dims,
    *,
    attn,
    stream: int = 0,
    layers_subset=None,
    deepstack_taps=(5, 11, 17),
    deepstack_capture=None,
) -> None:
    """24-layer Qwen3-VL ViT (full-FP16 GEMMs, multi-view batched FMHA).

    Per layer (input ``h``, in-place residual update):

        xn   = LayerNorm(h, norm1_w, norm1_b, eps=1e-6)
        xn_q = quantize_fp8(xn, act_qkv_scale)
        Q    = fp8_nn_bias(xn_q, q_w, q_b, alpha_q)        — (S, D)
        K    = fp8_nn_bias(xn_q, k_w, k_b, alpha_k)
        V    = fp8_nn_bias(xn_q, v_w, v_b, alpha_v)
        rope_rotate_half(Q, cos, sin, S, NH, HD)            — split-half RoPE
        rope_rotate_half(K, cos, sin, S, NH, HD)
        O    = attn.run("vit", li, q_seq=Sper_view, kv_seq=Sper_view)
                                                            — multi-view FMHA;
                                                            stride=D (separated Q/K/V).
        O_q  = quantize_fp8(O, act_o_scale)
        o    = fp8_nn_bias(O_q, o_w, o_b, alpha_o)
        h   += o                                            (residual 1)

        xn   = LayerNorm(h, norm2_w, norm2_b, eps=1e-6)
        xn_q = quantize_fp8(xn, act_fc1_scale)
        h1   = fp8_nn_gelu_bias(xn_q, fc1_w, fc1_b, alpha_fc1)  — GELU(tanh-approx) fused
        h1_q = quantize_fp8(h1, act_fc2_scale)
        f2   = fp8_nn_bias(h1_q, fc2_w, fc2_b, alpha_fc2)
        h   += f2                                           (residual 2)

        if li in deepstack_taps and deepstack_capture is not None:
            deepstack_capture[deepstack_taps.index(li)](h)

    The fused QKV is split into 3 separate FP8 GEMMs (vs HF's single fused
    Linear) so RoPE can apply on contiguous Q/K with the existing split-half
    rope kernel — the FMHA kernel is invoked in separated mode (stride=D).
    Q/K/V/O slots come from ``attn.get_slot_ptrs("vit", li)``; per-layer
    indexing is irrelevant (vit slots are layer-shared).

    Q/K/V buffer layout is ``(S, NH*HD)`` row-major; attention is multi-view
    batched (each of the ``num_views`` image groups attends only within
    itself, like HF's ``cu_seqlens`` chunking).

    Args:
        bufs:
            h           — running hidden state, fp16 (S, D), in-place
            xn          — LayerNorm scratch, fp16 (S, D)
            xn_fp8      — FP8 quant scratch, fp8 (S, D)
            o_proj_out  — fp16 (S, D)
            fc1_out     — fp16 (S, ff_inner=4096)
            fc1_fp8     — fp8  (S, ff_inner)
        weights (length-num_layers lists, plus singletons):
            norm1_w/b, norm2_w/b
            q_w, q_b, k_w, k_b, v_w, v_b, o_w, o_b
            fc1_w, fc1_b, fc2_w, fc2_b
            alpha_q/k/v/o, alpha_fc1, alpha_fc2 (host floats)
            cos, sin (singleton fp16 device ptrs, shape (S, HD))
        scales_dev:
            act_qkv, act_o, act_fc1, act_fc2  (fp32 device scalar ptrs)
        dims:
            S (= total tokens, e.g. 1024), D (= 1024), NH (= 16), HD (= 64),
            ff_inner (= 4096), Sper_view (= S // num_views)
        deepstack_taps: layer indices to expose to the deepstack callback
            (default ``(5, 11, 17)`` per Qwen3-VL config).
        deepstack_capture: optional list[Callable[device-ptr-int, None]].
            Length must equal len(deepstack_taps). Each callback receives the
            ``h`` device ptr immediately after the corresponding tap layer's
            residual update; intended for tests that snapshot intermediate
            hidden states.
    """
    S = int(dims["S"])
    D = int(dims["D"])
    NH = int(dims["NH"])
    HD = int(dims["HD"])
    FF = int(dims["ff_inner"])
    h_ptr = int(bufs["h"])
    xn_ptr = int(bufs["xn"])
    o_proj_out = int(bufs["o_proj_out"])
    fc1_out_ptr = int(bufs["fc1_out"])
    cos_ptr = int(weights["cos"])
    sin_ptr = int(weights["sin"])
    layer_iter = range(24) if layers_subset is None else list(layers_subset)
    Sper = int(dims.get("Sper_view", S))
    for li in layer_iter:
        slots = attn.get_slot_ptrs("vit", li)
        Q_ptr, K_ptr, V_ptr, O_ptr = (slots["Q"], slots["K"], slots["V"], slots["O"])
        fvk.layer_norm_fp16(
            h_ptr,
            int(weights["norm1_w"][li]),
            int(weights["norm1_b"][li]),
            xn_ptr,
            S,
            D,
            1e-06,
            int(stream),
        )
        gemm.groot_begin_inputs(xn_ptr, S, D, int(stream))
        gemm.groot_fused_projection(
            xn_ptr,
            int(weights["q_w"][li]),
            Q_ptr,
            S,
            D,
            D,
            int(stream),
            int(weights["q_b"][li]),
            None,
            0,
            fvk,
        )
        gemm.groot_fused_projection(
            xn_ptr,
            int(weights["k_w"][li]),
            K_ptr,
            S,
            D,
            D,
            int(stream),
            int(weights["k_b"][li]),
            None,
            0,
            fvk,
        )
        gemm.groot_fused_projection(
            xn_ptr,
            int(weights["v_w"][li]),
            V_ptr,
            S,
            D,
            D,
            int(stream),
            int(weights["v_b"][li]),
            None,
            0,
            fvk,
        )
        gemm.groot_end_inputs()
        fvk.rope_rotate_half_fp16(Q_ptr, cos_ptr, sin_ptr, S, NH, HD, int(stream))
        fvk.rope_rotate_half_fp16(K_ptr, cos_ptr, sin_ptr, S, NH, HD, int(stream))
        attn.run("vit", li, q_seq=Sper, kv_seq=Sper, stream=int(stream))
        gemm.groot_fused_projection(
            O_ptr,
            int(weights["o_w"][li]),
            o_proj_out,
            S,
            D,
            D,
            int(stream),
            int(weights["o_b"][li]),
            h_ptr,
            2,
            fvk,
        )
        fvk.layer_norm_fp16(
            h_ptr,
            int(weights["norm2_w"][li]),
            int(weights["norm2_b"][li]),
            xn_ptr,
            S,
            D,
            1e-06,
            int(stream),
        )
        gemm.groot_fused_projection(
            xn_ptr,
            int(weights["fc1_w"][li]),
            fc1_out_ptr,
            S,
            FF,
            D,
            int(stream),
            int(weights["fc1_b"][li]),
            None,
            1,
            fvk,
        )
        gemm.groot_fused_projection(
            fc1_out_ptr,
            int(weights["fc2_w"][li]),
            o_proj_out,
            S,
            D,
            FF,
            int(stream),
            int(weights["fc2_b"][li]),
            h_ptr,
            2,
            fvk,
        )
        if deepstack_capture is not None and li in deepstack_taps:
            deepstack_capture[deepstack_taps.index(li)](h_ptr)


def deepstack_merge_forward(
    gemm, fvk, bufs, weights, dims, *, attn=None, stream: int = 0
) -> None:
    """3 deepstack mergers — taps ViT layers ``[5, 11, 17]`` and produces
    3 features for DeepStack injection into LLM layers ``[0, 1, 2]``.

    Per HF ``Qwen3VLVisionPatchMerger`` with ``use_postshuffle_norm=True``
    (modeling_qwen3_vl.py:586-598), each merger ``j ∈ {0,1,2}``:

        x = vit_block_{[5,11,17][j]}.view(N//4, 4*1024)   # spatial 4:1 merge
        x = LayerNorm(x, w=norm_w, b=norm_b, dim=4096, eps=1e-6)
        x = quantize_fp8(x, act_fc1_scale)
        x = fp8_nn_gelu_bias(x, fc1_w, fc1_b, alpha_fc1)  # GELU fused (tanh-approx; verify)
        x = quantize_fp8(x, act_fc2_scale)
        x = fp8_nn_bias(x, fc2_w, fc2_b, alpha_fc2)        # → (256, 2048)

    The spatial-merge reshape is a no-op pointer-wise: row-major
    ``(N=1024, 1024)`` and ``(N//4=256, 4096)`` share the same byte layout.

    Args:
        bufs (per-merger lists where noted):
            in            — list[3] device fp16 ptrs, each (Nin, Din) input
            ln_out        — shared device fp16 ptr,   (Nout, Dmid) scratch
            fp8_scratch   — shared device fp8  ptr,   (Nout, Dmid) scratch
            fc1_out       — shared device fp16 ptr,   (Nout, Dmid) scratch
            out           — list[3] device fp16 ptrs, each (Nout, Dout) output
        weights (per-merger lists):
            norm_w[j], norm_b[j]            — fp16 (Dmid,)
            fc1_w[j]                        — fp8  (Dmid, Dmid) (B in [K,N])
            fc1_b[j]                        — fp16 (Dmid,)
            fc2_w[j]                        — fp8  (Dmid, Dout)
            fc2_b[j]                        — fp16 (Dout,)
            alpha_fc1[j], alpha_fc2[j]      — host floats: act_scale × weight_scale
        scales_dev (per-merger lists):
            act_fc1[j], act_fc2[j]          — fp16 device scalar ptrs (amax/448)
        dims:
            Nin, Din, Nout, Dmid, Dout
    """
    Nin = int(dims["Nin"])
    Din = int(dims["Din"])
    Nout = int(dims["Nout"])
    Dmid = int(dims["Dmid"])
    Dout = int(dims["Dout"])
    ln_out = int(bufs["ln_out"])
    fc1_out = int(bufs["fc1_out"])
    for j in range(3):
        in_ptr = int(bufs["in"][j])
        out_ptr = int(bufs["out"][j])
        fvk.layer_norm_fp16(
            in_ptr,
            int(weights["norm_w"][j]),
            int(weights["norm_b"][j]),
            ln_out,
            Nout,
            Dmid,
            1e-06,
            int(stream),
        )
        gemm.groot_fused_projection(
            ln_out,
            int(weights["fc1_w"][j]),
            fc1_out,
            Nout,
            Dmid,
            Dmid,
            int(stream),
            int(weights["fc1_b"][j]),
            None,
            1,
            fvk,
        )
        gemm.groot_fused_projection(
            fc1_out,
            int(weights["fc2_w"][j]),
            out_ptr,
            Nout,
            Dout,
            Dmid,
            int(stream),
            int(weights["fc2_b"][j]),
            None,
            0,
            fvk,
        )


def qwen3vl_llm_forward(
    gemm, fvk, bufs, weights, dims, *, attn, stream: int = 0, layers_subset=None
) -> None:
    """16 truncated Qwen3-VL LLM decoder layers.

    Per layer (input ``h``, in-place residual update):

        xn = RMSNorm(h, in_ln_w, eps=1e-6)                  — fp16 (S, D)
        xn_fp8 = quantize_fp8(xn, act_qkv_scale)             — shared input fp8

        Q = fp8_nn_dev(xn_fp8, q_w, [d_act_qkv, d_w_q])     — (S, NHQ*HD = 2048)
        K = fp8_nn_dev(xn_fp8, k_w, [d_act_qkv, d_w_k])     — (S, NHKV*HD = 1024)
        V = fp8_nn_dev(xn_fp8, v_w, [d_act_qkv, d_w_v])

        # Per-head Q/K RMSNorm — view (S, NH*HD) as (S*NH, HD), apply with
        # weight (HD,). RMSNorm normalizes over last dim and applies elementwise
        # weight; per-head independence and weight sharing across heads make
        # the flat-and-norm equivalent to per-head loop.
        rms_norm_fp16(Q, q_norm_w, Q, S*NHQ,  HD, eps=1e-6)
        rms_norm_fp16(K, k_norm_w, K, S*NHKV, HD, eps=1e-6)

        # M-RoPE — split-half rotation with cos/sin built host-side from
        # 3-axis position_ids (frontend's set_prompt builds these).
        rope_rotate_half_fp16(Q, cos, sin, S, NHQ,  HD)
        rope_rotate_half_fp16(K, cos, sin, S, NHKV, HD)

        # GQA expand: K, V from NHKV=8 to NHQ=16 (factor=2)
        gpu_repeat_interleave_heads(K, K_exp, S, NHKV, HD, 2)
        gpu_repeat_interleave_heads(V, V_exp, S, NHKV, HD, 2)

        O = attn.run("llm", li, q_seq=S, kv_seq=S)            — MHA 16×128
        O_fp8 = quantize_fp8(O, act_o_scale)
        o = fp8_nn_dev(O_fp8, o_w, [d_act_o, d_w_o])
        h += o                                                 (residual 1)

        xn = RMSNorm(h, post_ln_w, eps=1e-6)
        xn_fp8 = quantize_fp8(xn, act_gateup_scale)
        gate = fp8_nn_dev(xn_fp8, gate_w, [d_act_gu, d_w_gate])  — (S, FF=6144)
        up   = fp8_nn_dev(xn_fp8, up_w,   [d_act_gu, d_w_up])
        gu_fp8 = silu_mul_split_fp8_fp16(gate, up, gu_fp8, S*FF, d_act_down)
        down = fp8_nn_dev(gu_fp8, down_w, [d_act_down, d_w_down])  — (S, D)
        h += down                                              (residual 2)

        if li ∈ deepstack_layers (default {0,1,2}):
            h += deepstack_inject[li]                          (S, D) pre-expanded

    DeepStack injection: HF Qwen3VL injects at LLM layers ``[0, 1, 2]``
    (post-residual-2). The injection adds ``deepstack_features[li]`` only at
    visual-token positions. We pre-expand to a full ``(S, D)`` buffer host-side
    (zeros at non-visual positions), so the kernel call is a uniform residual_add.

    Args:
        bufs:
            h, xn          — fp16 (S, D)
            xn_fp8         — fp8  (S, D)
            Q              — fp16 (S, NHQ*HD)
            K, V           — fp16 (S, NHKV*HD)
            K_exp, V_exp   — fp16 (S, NHQ*HD)  (GQA-expanded for MHA kernel)
            o_proj_out     — fp16 (S, D)
            gate_out, up_out — fp16 (S, FF)
            gu_fp8         — fp8  (S, FF)
        weights (length-num_layers lists):
            in_ln_w, post_ln_w        — fp16 (D,)
            q_norm_w, k_norm_w        — fp16 (HD,)
            q_w, k_w, v_w, o_w        — fp8  ([K, N])
            d_w_q/k/v/o               — fp32 dev scalar (per-tensor weight scale)
            gate_w, up_w, down_w      — fp8
            d_w_gate, d_w_up, d_w_down — fp32 dev scalar
            cos, sin                  — fp16 dev ptr (S, HD) shared across layers
        scales_dev (length-num_layers):
            act_qkv, act_o, act_gateup, act_down  — fp32 dev scalar ptrs
        dims:
            S, D, NHQ, NHKV, HD, FF
        deepstack (optional dict):
            inject_ptrs  — list[N=16] of int (0 = no inject); length-16 even if
                only 0/1/2 are non-zero. Default behaviour: read from
                ``weights["deepstack_inject"]`` if present, else no injection.
    """
    S = int(dims["S"])
    D = int(dims["D"])
    NHQ = int(dims["NHQ"])
    NHKV = int(dims["NHKV"])
    HD = int(dims["HD"])
    FF = int(dims["FF"])
    GQA = NHQ // NHKV
    h_ptr = int(bufs["h"])
    xn_ptr = int(bufs["xn"])
    Q_ptr = int(bufs["Q"])
    K_ptr = int(bufs["K"])
    V_ptr = int(bufs["V"])
    K_exp_ptr = int(bufs["K_exp"])
    V_exp_ptr = int(bufs["V_exp"])
    o_out_ptr = int(bufs["o_proj_out"])
    gate_ptr = int(bufs["gate_out"])
    up_ptr = int(bufs["up_out"])
    cos_ptr = int(weights["cos"])
    sin_ptr = int(weights["sin"])
    inject_ptrs = weights.get("deepstack_inject", [0] * 16)
    layer_iter = range(16) if layers_subset is None else list(layers_subset)
    for li in layer_iter:
        slots = attn.get_slot_ptrs("llm", li)
        fvk.rms_norm_fp16(
            h_ptr, int(weights["in_ln_w"][li]), xn_ptr, S, D, 1e-06, int(stream)
        )
        gemm.groot_begin_inputs(xn_ptr, S, D, int(stream))
        gemm.fp16_nn(
            xn_ptr, int(weights["q_w"][li]), Q_ptr, S, NHQ * HD, D, int(stream)
        )
        gemm.fp16_nn(
            xn_ptr, int(weights["k_w"][li]), K_ptr, S, NHKV * HD, D, int(stream)
        )
        gemm.fp16_nn(
            xn_ptr, int(weights["v_w"][li]), V_ptr, S, NHKV * HD, D, int(stream)
        )
        gemm.groot_end_inputs()
        fvk.rms_norm_fp16(
            Q_ptr, int(weights["q_norm_w"][li]), Q_ptr, S * NHQ, HD, 1e-06, int(stream)
        )
        fvk.rms_norm_fp16(
            K_ptr, int(weights["k_norm_w"][li]), K_ptr, S * NHKV, HD, 1e-06, int(stream)
        )
        fvk.rope_rotate_half_fp16(Q_ptr, cos_ptr, sin_ptr, S, NHQ, HD, int(stream))
        fvk.rope_rotate_half_fp16(K_ptr, cos_ptr, sin_ptr, S, NHKV, HD, int(stream))
        fvk.gpu_repeat_interleave_heads(K_ptr, K_exp_ptr, S, NHKV, HD, GQA, int(stream))
        fvk.gpu_repeat_interleave_heads(V_ptr, V_exp_ptr, S, NHKV, HD, GQA, int(stream))
        attn.run("llm", li, q_seq=S, kv_seq=S, stream=int(stream))
        gemm.fp16_nn(
            int(slots["O"]),
            int(weights["o_w"][li]),
            o_out_ptr,
            S,
            D,
            NHQ * HD,
            int(stream),
        )
        fvk.residual_add_fp16(h_ptr, o_out_ptr, S * D, int(stream))
        fvk.rms_norm_fp16(
            h_ptr, int(weights["post_ln_w"][li]), xn_ptr, S, D, 1e-06, int(stream)
        )
        gemm.groot_begin_inputs(xn_ptr, S, D, int(stream))
        gemm.fp16_nn(
            xn_ptr, int(weights["gate_w"][li]), gate_ptr, S, FF, D, int(stream)
        )
        gemm.fp16_nn(xn_ptr, int(weights["up_w"][li]), up_ptr, S, FF, D, int(stream))
        gemm.groot_end_inputs()
        fvk.silu_inplace_fp16(gate_ptr, S * FF, int(stream))
        fvk.mul_fp16(gate_ptr, up_ptr, gate_ptr, S * FF, int(stream))
        gemm.fp16_nn(
            gate_ptr, int(weights["down_w"][li]), o_out_ptr, S, D, FF, int(stream)
        )
        fvk.residual_add_fp16(h_ptr, o_out_ptr, S * D, int(stream))
        inject_ptr = int(inject_ptrs[li]) if li < len(inject_ptrs) else 0
        if inject_ptr != 0:
            fvk.residual_add_fp16(h_ptr, inject_ptr, S * D, int(stream))


def vl_self_attn_forward(
    gemm, fvk, bufs, weights, dims, *, attn, stream: int = 0, layers_subset=None
) -> None:
    """4-layer ``SelfAttentionTransformer`` (diffusers ``BasicTransformerBlock``,
    ``norm_type="layer_norm"``, ``activation_fn="gelu-approximate"``,
    ``positional_embeddings=None`` per N1.7 config).

    Per layer (input ``h``, in-place residual update):

        xn   = LayerNorm(h, norm1_w, norm1_b, eps=1e-5)
        xn_q = quantize_fp8(xn, act_qkv_scale)
        Q    = fp8_nn_bias(xn_q, q_w, q_b, alpha_q)        — (T, 2048)
        K    = fp8_nn_bias(xn_q, k_w, k_b, alpha_k)        — (T, 2048)
        V    = fp8_nn_bias(xn_q, v_w, v_b, alpha_v)        — (T, 2048)
        O    = attn.run("vl_self_attn", layer, T, T)        — MHA 32×64
        O_q  = quantize_fp8(O, act_o_scale)
        o    = fp8_nn_bias(O_q, o_w, o_b, alpha_o)
        h   += o                                            (residual 1)

        xn   = LayerNorm(h, norm3_w, norm3_b, eps=1e-5)
        xn_q = quantize_fp8(xn, act_fc1_scale)
        h1   = fp8_nn_gelu_bias(xn_q, fc1_w, fc1_b, alpha_fc1)  — (T, 8192)
        h1_q = quantize_fp8(h1, act_fc2_scale)
        f2   = fp8_nn_bias(h1_q, fc2_w, fc2_b, alpha_fc2)
        h   += f2                                           (residual 2)

    Q/K/V/O/logits live in attn-backend ``vl_self_attn`` slots — single
    buffer set shared across all 4 layers (layer-sequential).

    Args:
        bufs:
            h            — running hidden state, fp16 (T, D), in-place
            xn           — LN scratch, fp16 (T, D)
            xn_fp8       — FP8 quant scratch, fp8 (T, D)
            o_proj_out   — fp16 (T, D) scratch for o_proj output
            fc1_out      — fp16 (T, ff_inner=8192) scratch
            fc1_fp8      — fp8  (T, ff_inner) scratch
        weights (each is a length-num_layers list/sequence):
            norm1_w/b, norm3_w/b
            q_w, q_b, k_w, k_b, v_w, v_b, o_w, o_b   (FP8 weights, fp16 biases)
            fc1_w, fc1_b, fc2_w, fc2_b
            alpha_q, alpha_k, alpha_v, alpha_o      (host floats)
            alpha_fc1, alpha_fc2                    (host floats)
        scales_dev (each length-num_layers):
            act_qkv, act_o, act_fc1, act_fc2        (fp32 device scalar ptrs)
        dims:
            T (= seq_len), D (= 2048), NH (= 32), HD (= 64), ff_inner (= 8192)
        attn: ThorGrootN17AttnBackend (provides Q/K/V/O slot ptrs + run dispatch)
        layers_subset: iterable of layer indices to run; default = all 4.
            (Used by Phase 3b.2 cosine tests to validate one layer in isolation.)
    """
    T = int(dims["T"])
    D = int(dims["D"])
    NH = int(dims["NH"])
    HD = int(dims["HD"])
    FF = int(dims["ff_inner"])
    h_ptr = int(bufs["h"])
    xn_ptr = int(bufs["xn"])
    o_proj_out = int(bufs["o_proj_out"])
    fc1_out_ptr = int(bufs["fc1_out"])
    layer_iter = range(4) if layers_subset is None else list(layers_subset)
    for li in layer_iter:
        slots = attn.get_slot_ptrs("vl_self_attn", li)
        Q_ptr, K_ptr, V_ptr, O_ptr = (slots["Q"], slots["K"], slots["V"], slots["O"])
        fvk.layer_norm_fp16(
            h_ptr,
            int(weights["norm1_w"][li]),
            int(weights["norm1_b"][li]),
            xn_ptr,
            T,
            D,
            1e-05,
            int(stream),
        )
        gemm.groot_begin_inputs(xn_ptr, T, D, int(stream))
        gemm.groot_fused_projection(
            xn_ptr,
            int(weights["q_w"][li]),
            Q_ptr,
            T,
            D,
            D,
            int(stream),
            int(weights["q_b"][li]),
            None,
            0,
            fvk,
        )
        gemm.groot_fused_projection(
            xn_ptr,
            int(weights["k_w"][li]),
            K_ptr,
            T,
            D,
            D,
            int(stream),
            int(weights["k_b"][li]),
            None,
            0,
            fvk,
        )
        gemm.groot_fused_projection(
            xn_ptr,
            int(weights["v_w"][li]),
            V_ptr,
            T,
            D,
            D,
            int(stream),
            int(weights["v_b"][li]),
            None,
            0,
            fvk,
        )
        gemm.groot_end_inputs()
        attn.run("vl_self_attn", li, q_seq=T, kv_seq=T, stream=int(stream))
        gemm.groot_fused_projection(
            O_ptr,
            int(weights["o_w"][li]),
            o_proj_out,
            T,
            D,
            D,
            int(stream),
            int(weights["o_b"][li]),
            h_ptr,
            2,
            fvk,
        )
        fvk.layer_norm_fp16(
            h_ptr,
            int(weights["norm3_w"][li]),
            int(weights["norm3_b"][li]),
            xn_ptr,
            T,
            D,
            1e-05,
            int(stream),
        )
        gemm.groot_fused_projection(
            xn_ptr,
            int(weights["fc1_w"][li]),
            fc1_out_ptr,
            T,
            FF,
            D,
            int(stream),
            int(weights["fc1_b"][li]),
            None,
            1,
            fvk,
        )
        gemm.groot_fused_projection(
            fc1_out_ptr,
            int(weights["fc2_w"][li]),
            o_proj_out,
            T,
            D,
            FF,
            int(stream),
            int(weights["fc2_b"][li]),
            h_ptr,
            2,
            fvk,
        )


def dit_forward(
    gemm, fvk, bufs, weights, dims, *, attn, stream: int = 0, layers_subset=None
) -> None:
    """32-layer ``AlternateVLDiT`` (interleave_self_attention=True,
    attend_text_every_n_blocks=2). Full-FP16 GEMMs (this baseline runs the
    DiT in FP16; the FP8 production path runs it in bf16).

    Per HF ``AlternateVLDiT.forward`` (dit.py:339):
      * Odd layers (idx % 2 == 1) → SELF-attn over (B, Sa=41, D=1536)
      * Even layers (idx % 2 == 0) → CROSS-attn to encoder_hidden_states
        (post-vlsa backbone features). Cross-target alternates every 2
        cross-blocks (every 4 layers): idx ∈ {0, 4, 8, ...} → text
        (non-image positions); idx ∈ {2, 6, 10, ...} → image positions.

    Per BasicTransformerBlock with ``norm_type="ada_norm"`` and
    ``activation_fn="gelu-approximate"``:

        # AdaLN: norm1.linear(silu(temb)).chunk(2) → (shift, scale)
        # Done once per layer at set_prompt; pipeline reads pre-computed
        # (shift_msa[li], scale_msa[li]) from weights.
        ada_layer_norm_fp16(h, scale_msa[li], shift_msa[li], xn, Sa, D)

        # Attention dispatch via AttentionBackend
        if li % 2 == 1:        # self-attn
          Q = bf16_nn_bias(xn, q_w[li], q_b[li])  — (Sa, D)
          K = bf16_nn_bias(xn, k_w[li], k_b[li])
          V = bf16_nn_bias(xn, v_w[li], v_b[li])
          attn.run("dit_self", li, Sa, Sa)
        else:                  # cross-attn
          Q = bf16_nn_bias(xn, q_w[li], q_b[li])  — (Sa, D)
          # K, V pre-computed from encoder_hidden_states at set_prompt
          # and resident in dit_cross site's per-layer K/V slots.
          attn.run("dit_cross", li, Sa, Skv_target_li)
        o = bf16_nn_bias(O, o_w[li], o_b[li])
        h += o                                              # residual 1

        # Pre-FF LayerNorm (no affine — DiT default)
        layer_norm_no_affine_fp16(h, xn, Sa, D, eps=1e-5)

        # FFN: GELU(tanh-approx) (NOT GeGLU per ckpt shapes 1536→6144→1536)
        ff = bf16_nn_bias_gelu(xn, ff_proj_w[li], ff_proj_b[li])  — (Sa, 6144)
        out = bf16_nn_bias(ff, ff_down_w[li], ff_down_b[li])      — (Sa, D)
        h += out                                            # residual 2

    Args:
        bufs:
            h, xn          — bf16 (Sa, D)
            Q, K, V, O     — bf16 (Sa, D) for dit_self; (Sa, kv_dim_per_layer) per-layer for cross
            o_proj_out     — bf16 (Sa, D)
            ff_proj_out    — bf16 (Sa, 6144)
        weights (length 32 lists):
            scale_msa, shift_msa  — bf16 (D,) per layer (pre-computed at set_prompt)
            q_w, q_b              — bf16 ([D, D]) (Q always 1536→1536)
            k_w, k_b, v_w, v_b    — bf16; shape varies per layer (self: D, cross: 2048)
            o_w (1536, 1536), o_b — bf16
            ff_proj_w (6144, 1536), ff_proj_b
            ff_down_w (1536, 6144), ff_down_b
        dims:
            Sa (= 41), D (= 1536), NH (= 32), HD (= 48), FF (= 6144),
            Skv_text, Skv_image
    """
    Sa = int(dims["Sa"])
    D = int(dims["D"])
    FF = int(dims["FF"])
    Skv_text = int(dims.get("Skv_text", 0))
    Skv_image = int(dims.get("Skv_image", 0))
    h_ptr = int(bufs["h"])
    xn_ptr = int(bufs["xn"])
    o_out_ptr = int(bufs["o_proj_out"])
    ff_out_ptr = int(bufs["ff_proj_out"])
    layer_iter = range(32) if layers_subset is None else list(layers_subset)
    for li in layer_iter:
        is_self = li % 2 == 1
        j_attn = (li - 1) // 2 if is_self else li // 2
        fvk.ada_layer_norm_fp16(
            h_ptr,
            int(weights["scale_msa"][li]),
            int(weights["shift_msa"][li]),
            xn_ptr,
            Sa,
            D,
            1e-05,
            int(stream),
        )
        if is_self:
            slots = attn.get_slot_ptrs("dit_self", j_attn)
        else:
            slots = attn.get_slot_ptrs("dit_cross", j_attn)
        Q_ptr, K_ptr, V_ptr, O_ptr = (slots["Q"], slots["K"], slots["V"], slots["O"])
        gemm.groot_fused_projection(
            xn_ptr,
            int(weights["q_w"][li]),
            Q_ptr,
            Sa,
            D,
            D,
            int(stream),
            int(weights["q_b"][li]),
            None,
            0,
            fvk,
        )
        if is_self:
            gemm.groot_begin_inputs(xn_ptr, Sa, D, int(stream))
            gemm.groot_fused_projection(
                xn_ptr,
                int(weights["k_w"][li]),
                K_ptr,
                Sa,
                D,
                D,
                int(stream),
                int(weights["k_b"][li]),
                None,
                0,
                fvk,
            )
            gemm.groot_fused_projection(
                xn_ptr,
                int(weights["v_w"][li]),
                V_ptr,
                Sa,
                D,
                D,
                int(stream),
                int(weights["v_b"][li]),
                None,
                0,
                fvk,
            )
            gemm.groot_end_inputs()
            attn.run("dit_self", j_attn, q_seq=Sa, kv_seq=Sa, stream=int(stream))
        else:
            target_text = li % 4 == 0
            kv_seq = Skv_text if target_text else Skv_image
            attn.run("dit_cross", j_attn, q_seq=Sa, kv_seq=kv_seq, stream=int(stream))
        gemm.groot_fused_projection(
            O_ptr,
            int(weights["o_w"][li]),
            o_out_ptr,
            Sa,
            D,
            D,
            int(stream),
            int(weights["o_b"][li]),
            h_ptr,
            2,
            fvk,
        )
        fvk.layer_norm_no_affine_fp16(h_ptr, xn_ptr, Sa, D, 1e-05, int(stream))
        gemm.groot_fused_projection(
            xn_ptr,
            int(weights["ff_proj_w"][li]),
            ff_out_ptr,
            Sa,
            FF,
            D,
            int(stream),
            int(weights["ff_proj_b"][li]),
            None,
            1,
            fvk,
        )
        gemm.groot_fused_projection(
            ff_out_ptr,
            int(weights["ff_down_w"][li]),
            o_out_ptr,
            Sa,
            D,
            FF,
            int(stream),
            int(weights["ff_down_b"][li]),
            h_ptr,
            2,
            fvk,
        )


STAGES = {
    "qwen3vl_vit_forward": qwen3vl_vit_forward,
    "deepstack_merge_forward": deepstack_merge_forward,
    "qwen3vl_llm_forward": qwen3vl_llm_forward,
    "vl_self_attn_forward": vl_self_attn_forward,
    "dit_forward": dit_forward,
}


SITES = {
    "qwen3vl_vit_forward": {"bias": 6, "residual": 2, "gelu": 1, "shared_input": 1},
    "deepstack_merge_forward": {"bias": 2, "gelu": 1},
    "qwen3vl_llm_forward": {"shared_input": 2},
    "vl_self_attn_forward": {"bias": 6, "residual": 2, "gelu": 1, "shared_input": 1},
    "vlln_forward": {},
    "dit_forward": {"bias": 6, "shared_input": 1, "residual": 2, "gelu": 1},
}

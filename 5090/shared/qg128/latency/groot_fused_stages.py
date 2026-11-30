# SPDX-License-Identifier: Apache-2.0
"""QMQ's released GR00T RTX 5090 fused language and action stages."""

# Adapted from the matched FlashRT GR00T RTX FP16 pipeline
# (snapshot SHA-256 1188b0010096ce1de1585e4255dba604243ed2a842ccf44590499293c8552cf3).

def qwen3vl_llm_forward(gemm, fvk, bufs, weights, dims,
                        *, attn, stream: int = 0,
                        layers_subset=None) -> None:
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
    S    = int(dims["S"])
    D    = int(dims["D"])
    NHQ  = int(dims["NHQ"])
    NHKV = int(dims["NHKV"])
    HD   = int(dims["HD"])
    FF   = int(dims["FF"])
    GQA  = NHQ // NHKV

    h_ptr      = int(bufs["h"])
    xn_ptr     = int(bufs["xn"])
    Q_ptr      = int(bufs["Q"])
    K_ptr      = int(bufs["K"])
    V_ptr      = int(bufs["V"])
    K_exp_ptr  = int(bufs["K_exp"])
    V_exp_ptr  = int(bufs["V_exp"])
    o_out_ptr  = int(bufs["o_proj_out"])
    gate_ptr   = int(bufs["gate_out"])
    up_ptr     = int(bufs["up_out"])
    cos_ptr    = int(weights["cos"])
    sin_ptr    = int(weights["sin"])

    inject_ptrs = weights.get("deepstack_inject", [0] * 16)
    layer_iter = range(16) if layers_subset is None else list(layers_subset)

    for li in layer_iter:
        slots = attn.get_slot_ptrs("llm", li)
        # Backend's "llm" site uses single Q/K/V/O slots; we override K/V
        # with GQA-expanded versions before the MHA kernel.

        # ── Pre-attn RMSNorm ───────────────────────────────────────────
        fvk.rms_norm_fp16(
            h_ptr, int(weights["in_ln_w"][li]), xn_ptr,
            S, D, 1e-6, int(stream),
        )

        # ── 3 split FP16 GEMMs (no bias — Qwen3 QKV) ───────────────────
        gemm.fp16_nn(xn_ptr, int(weights["q_w"][li]), Q_ptr,
                     S, NHQ * HD, D, int(stream))
        gemm.fp16_nn(xn_ptr, int(weights["k_w"][li]), K_ptr,
                     S, NHKV * HD, D, int(stream))
        gemm.fp16_nn(xn_ptr, int(weights["v_w"][li]), V_ptr,
                     S, NHKV * HD, D, int(stream))

        # ── Per-head q_norm / k_norm (BEFORE M-RoPE — Qwen3 standard) ──
        fvk.rms_norm_fp16(
            Q_ptr, int(weights["q_norm_w"][li]), Q_ptr,
            S * NHQ, HD, 1e-6, int(stream),
        )
        fvk.rms_norm_fp16(
            K_ptr, int(weights["k_norm_w"][li]), K_ptr,
            S * NHKV, HD, 1e-6, int(stream),
        )

        # ── M-RoPE on Q and K ──────────────────────────────────────────
        fvk.rope_rotate_half_fp16(Q_ptr, cos_ptr, sin_ptr, S, NHQ,  HD, int(stream))
        fvk.rope_rotate_half_fp16(K_ptr, cos_ptr, sin_ptr, S, NHKV, HD, int(stream))

        # ── GQA expand: K, V from NHKV → NHQ heads ─────────────────────
        fvk.gpu_repeat_interleave_heads(K_ptr, K_exp_ptr, S, NHKV, HD, GQA, int(stream))
        fvk.gpu_repeat_interleave_heads(V_ptr, V_exp_ptr, S, NHKV, HD, GQA, int(stream))

        # ── MHA via attn backend ───────────────────────────────────────
        # Backend reads the LLM site's Q/K/V/O slots; we wrote the expanded
        # K_exp/V_exp into those slot ptrs at allocation time so the kernel
        # call is unchanged.
        attn.run("llm", li, q_seq=S, kv_seq=S, stream=int(stream))

        # ── O projection (FP16) ─────────────────────────────────────────
        gemm.fp16_nn(int(slots["O"]), int(weights["o_w"][li]), o_out_ptr,
                     S, D, NHQ * HD, int(stream))

        # ── Residual 1 ────────────────────────────────────────────────
        gemm.port_norm(h_ptr, o_out_ptr, 0, int(weights["post_ln_w"][li]), 0, 0, xn_ptr, S, D, True, 1e-6, int(stream))

        # ── gate / up FP16 GEMMs ──────────────────────────────────────
        gemm.port_band_mlp(xn_ptr,int(weights["gate_w"][li]),int(weights["up_w"][li]),gate_ptr,up_ptr,int(weights["down_w"][li]),o_out_ptr,S,D,FF,int(stream))

        # ── Residual 2 ────────────────────────────────────────────────
        fvk.residual_add_fp16(h_ptr, o_out_ptr, S * D, int(stream))

        # ── DeepStack injection (HF: layers 0, 1, 2) ──────────────────
        inject_ptr = int(inject_ptrs[li]) if li < len(inject_ptrs) else 0
        if inject_ptr != 0:
            fvk.residual_add_fp16(h_ptr, inject_ptr, S * D, int(stream))


def dit_forward(gemm, fvk, bufs, weights, dims,
                *, attn, stream: int = 0, layers_subset=None) -> None:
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

    h_ptr      = int(bufs["h"])
    xn_ptr     = int(bufs["xn"])
    o_out_ptr  = int(bufs["o_proj_out"])
    ff_out_ptr = int(bufs["ff_proj_out"])

    layer_iter = range(32) if layers_subset is None else list(layers_subset)

    for li in layer_iter:
        is_self = (li % 2 == 1)
        # Backend's ``dit_self`` and ``dit_cross`` sites are indexed
        # cross-only / self-only (16 entries each, NOT the full 0..31
        # layer index). Map here.
        j_attn = (li - 1) // 2 if is_self else li // 2

        # ── AdaLN modulated norm1 (bf16) ──────────────────────────────
        if li == 0 or layers_subset is not None:
            fvk.ada_layer_norm_fp16(
                h_ptr,
                int(weights["scale_msa"][li]), int(weights["shift_msa"][li]),
                xn_ptr, Sa, D, 1e-5, int(stream),
            )

        # ── Q always projects from D → D ──────────────────────────────
        if is_self:
            slots = attn.get_slot_ptrs("dit_self", j_attn)
        else:
            slots = attn.get_slot_ptrs("dit_cross", j_attn)
        Q_ptr, K_ptr, V_ptr, O_ptr = slots["Q"], slots["K"], slots["V"], slots["O"]

        # bf16_nn_bias / bf16_nn_bias_gelu epilogues hit
        # CUBLAS_STATUS_NOT_SUPPORTED at M=Sa=41 (M not 16-aligned). Match
        # N1.6's calibrate path: bf16_nn (no epilogue) + explicit
        # add_bias_bf16. Slightly more launches but works on every shape.
        if is_self:
            gemm.port_action_qkv(xn_ptr,tuple(int(weights[s+"_w"][li]) for s in ("q","k","v")),
                tuple(int(weights[s+"_b"][li]) for s in ("q","k","v")),(Q_ptr,K_ptr,V_ptr),Sa,D,int(stream))
            attn.run("dit_self", j_attn, q_seq=Sa, kv_seq=Sa, stream=int(stream))
        else:
            gemm.port_action_epilogue(xn_ptr,int(weights["q_w"][li]),int(weights["q_b"][li]),Q_ptr,Sa, D, D,int(stream),False)
            target_text = (li % 4 == 0)
            kv_seq = Skv_text if target_text else Skv_image
            attn.run("dit_cross", j_attn, q_seq=Sa, kv_seq=kv_seq,
                     stream=int(stream))

        gemm.port_bf16_project_norm(O_ptr,int(weights["o_w"][li]),h_ptr,int(weights["o_b"][li]),0,0,xn_ptr,Sa,D,D,int(stream))

        # ── FFN: GELU(tanh-approx) ────────────────────────────────────
        gemm.port_action_epilogue(xn_ptr,int(weights["ff_proj_w"][li]),int(weights["ff_proj_b"][li]),ff_out_ptr,Sa, FF, D,int(stream),True)
        if li+1 < 32 and layers_subset is None:
            scale,shift=int(weights["scale_msa"][li+1]),int(weights["shift_msa"][li+1])
            next_norm=xn_ptr
        else:
            scale=shift=next_norm=0
        gemm.port_bf16_project_norm(ff_out_ptr,int(weights["ff_down_w"][li]),h_ptr,int(weights["ff_down_b"][li]),scale,shift,next_norm,Sa,D,FF,int(stream))

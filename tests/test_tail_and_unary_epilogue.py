"""Unit tests for Thor Opt 1 (exact tail slicing) and Opt 2 (fused unary GEMM epilogue)."""

import pytest
import torch
import torch.nn.functional as F

from emboquant import ComputeConfig, ThorTuningConfig, gemm_into, pack_weight, prepare_gemm
from emboquant.attention import prepare_attention, rope_kv_into, tail_rope_attention_into
from emboquant.producer import prepare_producer, produce_into
from emboquant.residual_slice import FusedGateUpSliceLinear, FusedQKVSliceLinear, ResidualSliceLinear
from emboquant.tuner import KernelChoice, default_tuner

from guarded_planes import guarded_prefix


def _ref_unary(x: torch.Tensor, activation: str) -> torch.Tensor:
    zf = x.bfloat16().float()
    if activation == "gelu":
        return F.gelu(zf, approximate="none").bfloat16()
    if activation == "gelu_tanh":
        return F.gelu(zf, approximate="tanh").bfloat16()
    if activation == "silu":
        return F.silu(zf).bfloat16()
    return x.bfloat16()


@pytest.mark.parametrize(
    "m,engine,cta_group,start,stop",
    [
        (1, "quad_transposed", 1, 0, 512),
        (1, "quad_transposed", 1, 512, 1536),
        (34, "quad_transposed_wide", 1, 512, 1536),
        (287, "register_stream_e0m3", 2, 512, 1536),
        (320, "register_stream_e0m3", 1, 512, 1536),
        (287, "persistent_register_e0m3", 2, 512, 1536),
        (287, "persistent_flip_e0m3", 2, 512, 1536),
        (256, "accurate_tc", 2, 512, 1536),
    ],
)
def test_output_rows_zero_copy_matches_full_and_passes_vmm_guard(m, engine, cta_group, start, stop):
    torch.manual_seed(1205)
    n, k = 1536, 2048
    w = torch.randn(n, k, dtype=torch.bfloat16) * 0.05
    b = torch.randn(n, dtype=torch.bfloat16) * 0.1
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)

    layer = ResidualSliceLinear(pack_weight(w), bias=b)
    choice = KernelChoice(engine, cta_group)
    compute = ComputeConfig(engine)
    tuning = ThorTuningConfig(cta_group)

    full_plan = layer.prepare(
        x,
        producer_options={"forced_bits": 8, "persistent_rows": True},
        compute=compute,
        tuning=tuning,
    )
    shared_route = torch.tensor([8], device="cuda", dtype=torch.int32)
    sliced_plan = layer.prepare(
        x,
        producer_options={"forced_bits": 8, "persistent_rows": True},
        compute=compute,
        tuning=tuning,
        output_rows=(start, stop),
        route=shared_route,
    )
    assert sliced_plan.gemm.bank.plane_rows == n

    groups = (k + 127) // 128
    byte_offset = (start // 8) * groups * 256

    for bits in (2, 4, 6, 8):
        full_plan.producer.forced_bits.fill_(bits)
        shared_route.fill_(bits)
        expected = full_plan.run()[:, start:stop]

        with guarded_prefix(layer.planes, bits // 2) as guarded_base:
            old_ptr = sliced_plan.gemm._args.planes
            try:
                sliced_plan.gemm._args.planes = guarded_base + byte_offset
                actual = sliced_plan.run()
            finally:
                sliced_plan.gemm._args.planes = old_ptr
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "activation,h,k,out_n",
    [
        ("swiglu", 11008, 4096, 512),
        ("geglu_tanh", 2048, 720, 256),
    ],
)
def test_interleaved_gate_up_m1_matches_noninterleaved(activation, h, k, out_n):
    torch.manual_seed(2026)
    gate_w = torch.randn(h, k, dtype=torch.bfloat16) * 0.04
    up_w = torch.randn(h, k, dtype=torch.bfloat16) * 0.04
    down_w = torch.randn(out_n, h, dtype=torch.bfloat16) * 0.04
    x = torch.randn(1, k, device="cuda", dtype=torch.bfloat16)
    rms_w = torch.ones(k, device="cuda", dtype=torch.bfloat16)

    ref_mlp = FusedGateUpSliceLinear.from_cpu(
        [torch.nn.Linear(k, h, bias=False), torch.nn.Linear(k, h, bias=False)],
        torch.nn.Linear(h, out_n, bias=False),
        activation=activation,
        interleave_gate_up=False,
    )
    # Re-build both from identical weights.
    down_a = ResidualSliceLinear(pack_weight(down_w))
    down_b = ResidualSliceLinear(pack_weight(down_w))
    from emboquant.slice_bank import pack_weights

    non_inter = FusedGateUpSliceLinear(
        pack_weights((gate_w, up_w), interleave_gate_up=False),
        down_a,
        activation=activation,
        interleave_gate_up=False,
    )
    inter = FusedGateUpSliceLinear(
        pack_weights((gate_w, up_w), interleave_gate_up=True),
        down_b,
        activation=activation,
        interleave_gate_up=True,
    )
    del ref_mlp

    opts = {"forced_bits": 8, "persistent_rows": True, "weight": rms_w}
    down_opts = {"forced_bits": 8, "persistent_rows": True}
    plan_ref = non_inter.prepare(x, mode="rmsnorm", producer_options=opts, down_options=down_opts)
    plan_int = inter.prepare(x, mode="rmsnorm", producer_options=opts, down_options=down_opts)
    assert plan_int.activation.persistent_rows

    for bits in (4, 6, 8):
        for plan in (plan_ref, plan_int):
            plan.gate_up.producer.forced_bits.fill_(bits)
            plan.activation.forced_bits.fill_(bits)
        out_ref = plan_ref.run()
        out_int = plan_int.run()
        torch.testing.assert_close(out_int, out_ref, rtol=0, atol=0)


@pytest.mark.parametrize("rows,heads,kv_heads,dim", [(320, 32, 32, 128), (287, 32, 8, 128), (128, 16, 8, 64)])
def test_tail_rope_attention_matches_fa4_and_replays_cuda_graph(rows, heads, kv_heads, dim):
    torch.manual_seed(3100 + rows)
    q_all = torch.randn(rows, heads * dim, device="cuda", dtype=torch.bfloat16)
    kv_all = torch.randn(rows, 2 * kv_heads * dim, device="cuda", dtype=torch.bfloat16)

    pos_idx = torch.arange(rows, device="cuda", dtype=torch.float32)
    inv_freq = 10000.0 ** (-torch.arange(dim // 2, device="cuda", dtype=torch.float32) / (dim // 2))
    angles = pos_idx[:, None] * inv_freq
    cos = angles.cos().bfloat16()
    sin = angles.sin().bfloat16()

    q_rot = torch.empty(1, rows, heads, dim, device="cuda", dtype=torch.bfloat16)
    k_cache = torch.empty(1, rows, kv_heads, dim, device="cuda", dtype=torch.bfloat16)
    v_cache = torch.empty(1, rows, kv_heads, dim, device="cuda", dtype=torch.bfloat16)
    k_raw, v_raw = kv_all.split(kv_heads * dim, dim=-1)
    rope_kv_into(
        q_all.view(rows, heads, dim),
        k_raw.view(rows, kv_heads, dim),
        v_raw.view(rows, kv_heads, dim),
        cos,
        sin,
        q_rot[0],
        k_cache[0],
        v_cache[0],
    )
    fa_out = prepare_attention(q_rot, k_cache, v_cache, causal=True, backend="fa4").run()[0].reshape(rows, heads * dim)

    query_pos = torch.tensor([0], device="cuda", dtype=torch.int64)
    q_single = torch.empty(1, heads * dim, device="cuda", dtype=torch.bfloat16)
    tail_out = torch.empty(1, heads * dim, device="cuda", dtype=torch.bfloat16)

    # Warmup before capture
    q_single.copy_(q_all[:1])
    tail_rope_attention_into(q_single, kv_all, cos, sin, query_pos, heads=heads, kv_heads=kv_heads, dim=dim, out=tail_out)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        q_sel = q_all.index_select(0, query_pos)
        tail_rope_attention_into(
            q_sel, kv_all, cos, sin, query_pos, heads=heads, kv_heads=kv_heads, dim=dim, out=tail_out
        )

    for pos in (0, 1, 17, rows // 2, rows - 13, rows - 1):
        query_pos.fill_(pos)
        graph.replay()
        expected = fa_out[pos : pos + 1]
        torch.testing.assert_close(tail_out, expected, rtol=1e-2, atol=1.6e-2)
        cos_sim = F.cosine_similarity(tail_out.float(), expected.float(), dim=-1).item()
        assert cos_sim > 0.99999


def test_synthetic_llama_layer31_tail_matches_full_sequence():
    torch.manual_seed(4231)
    rows, hidden, ffn_h = 320, 4096, 11008
    from pathlib import Path
    from emboquant.slice_bank import pack_weights
    from emboquant.tuner import ShapeKernelTuner

    wq, wk, wv = (torch.randn(hidden, hidden, dtype=torch.bfloat16) * 0.02 for _ in range(3))
    wo = torch.randn(hidden, hidden, dtype=torch.bfloat16) * 0.02
    wg = torch.randn(ffn_h, hidden, dtype=torch.bfloat16) * 0.02
    wu = torch.randn(ffn_h, hidden, dtype=torch.bfloat16) * 0.02
    wd = torch.randn(hidden, ffn_h, dtype=torch.bfloat16) * 0.02

    qkv = FusedQKVSliceLinear(pack_weights((wq, wk, wv)), [hidden, hidden, hidden])
    o_proj = ResidualSliceLinear(pack_weight(wo))
    mlp = FusedGateUpSliceLinear(
        pack_weights((wg, wu), interleave_gate_up=True),
        ResidualSliceLinear(pack_weight(wd)),
        activation="swiglu",
        interleave_gate_up=True,
    )
    norm1 = torch.ones(hidden, device="cuda", dtype=torch.bfloat16)
    norm2 = torch.ones(hidden, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16) * 0.5
    last_token = torch.tensor([278], device="cuda", dtype=torch.int64)

    pos = torch.arange(rows, device="cuda", dtype=torch.float32)
    freq = 10000.0 ** (-torch.arange(64, device="cuda", dtype=torch.float32) / 64)
    cos = (pos[:, None] * freq).cos().bfloat16()
    sin = (pos[:, None] * freq).sin().bfloat16()

    def rms(t, w):
        z = t.float()
        return (z * torch.rsqrt(z.square().mean(-1, keepdim=True) + 1e-5)).bfloat16() * w

    xn = rms(x, norm1)
    qb, kb, vb = F.linear(xn, wq.cuda()), F.linear(xn, wk.cuda()), F.linear(xn, wv.cuda())
    qr_b, kc_b, vc_b = (torch.empty(1, rows, 32, 128, device="cuda", dtype=torch.bfloat16) for _ in range(3))
    rope_kv_into(qb.view(rows, 32, 128), kb.view(rows, 32, 128), vb.view(rows, 32, 128), cos, sin, qr_b[0], kc_b[0], vc_b[0])
    att_bf16 = prepare_attention(qr_b, kc_b, vc_b, causal=True, backend="fa4").run()[0].reshape(rows, hidden)
    xb = x + F.linear(att_bf16, wo.cuda())
    xbn = rms(xb, norm2)
    xb = xb + F.linear((F.silu(F.linear(xbn, wg.cuda()).float()) * F.linear(xbn, wu.cuda()).float()).bfloat16(), wd.cuda())
    bf16_last = xb.index_select(0, last_token)

    root = Path(__file__).resolve().parents[1]
    tuner = ShapeKernelTuner.load(root / "configs" / "shape_kernels_thor.json", model_tuning=True)
    for bits in (4, 6, 8):
        p_opts = {"forced_bits": bits, "persistent_rows": True, "model_fp4": True}
        q, k, v = qkv.prepare(x, mode="rmsnorm", producer_options={**p_opts, "weight": norm1}, tuner=tuner).run()
        qr = torch.empty(1, rows, 32, 128, device="cuda", dtype=torch.bfloat16)
        kc = torch.empty(1, rows, 32, 128, device="cuda", dtype=torch.bfloat16)
        vc = torch.empty(1, rows, 32, 128, device="cuda", dtype=torch.bfloat16)
        rope_kv_into(q.view(rows, 32, 128), k.view(rows, 32, 128), v.view(rows, 32, 128), cos, sin, qr[0], kc[0], vc[0])
        att_full = prepare_attention(qr, kc, vc, causal=True, backend="fa4").run()[0].reshape(rows, hidden)
        x_full = x + o_proj.prepare(att_full, producer_options=p_opts, tuner=tuner).run()
        x_full = x_full + mlp.prepare(
            x_full, mode="rmsnorm", producer_options={**p_opts, "weight": norm2}, down_options=p_opts, tuner=tuner
        ).run()
        full_last = x_full.index_select(0, last_token)

        kv_plan = qkv.prepare(
            x, mode="rmsnorm", producer_options={**p_opts, "weight": norm1}, output_rows=(4096, 12288), tuner=tuner
        )
        kv = kv_plan.run()
        torch.testing.assert_close(kv, torch.cat((k, v), dim=-1), rtol=0, atol=0)
        x_last = x.index_select(0, last_token)
        q_tail = qkv.prepare(
            x_last,
            mode="rmsnorm",
            producer_options={**p_opts, "weight": norm1},
            output_rows=(0, 4096),
            route=kv_plan.gemm.route,
            tuner=tuner,
        ).run()
        if bits == 8:
            assert F.cosine_similarity(q_tail.float(), qb.index_select(0, last_token).float(), dim=-1).item() > 0.9998
        att_tail = tail_rope_attention_into(q_tail, kv, cos, sin, last_token, heads=32, kv_heads=32, dim=128)
        x_last = x_last + o_proj.prepare(att_tail, producer_options=p_opts, tuner=tuner).run()
        x_last = x_last + mlp.prepare(
            x_last, mode="rmsnorm", producer_options={**p_opts, "weight": norm2}, down_options=p_opts, tuner=tuner
        ).run()

        cos_full = F.cosine_similarity(full_last.float(), bf16_last.float(), dim=-1).item()
        cos_tail = F.cosine_similarity(x_last.float(), bf16_last.float(), dim=-1).item()
        # Tail path upgrades Q, O, Gate, Up, Down from A4 NVFP4 to A8 INT8, so its
        # cosine similarity to the exact BF16 oracle exceeds full-sequence A4.
        assert cos_tail >= cos_full + 0.01, f"bits={bits} cos_tail={cos_tail} cos_full={cos_full}"


@pytest.mark.parametrize(
    "shape,engine,cta_group",
    [
        ((16, 256, 256), "skinny", 1),
        ((32, 256, 256), "humming", 1),
        ((34, 3072, 768), "quad_transposed", 1),
        ((41, 6144, 1536), "quad_transposed_wide", 1),
        ((41, 6144, 1536), "quad_transposed_prefetch", 1),
        ((2048, 3072, 768), "accurate_tc", 2),
        ((261, 4096, 1024), "register_stream_e0m3", 1),
        ((256, 4304, 1152), "register_stream_e0m3_batch", 1),
        ((512, 3456, 1152), "register_stream_e0m3_packed_sums", 1),
        ((256, 4096, 4096), "persistent_register_e0m3", 2),
        ((149, 8192, 2048), "persistent_register_prefetch", 2),
    ],
)
@pytest.mark.parametrize("activation", ["gelu", "gelu_tanh", "silu"])
def test_unary_epilogue_matches_reference_and_vmm_guard(shape, engine, cta_group, activation):
    m, n, k = shape
    torch.manual_seed(5500 + m + k)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 0.7
    w = torch.randn(n, k, dtype=torch.bfloat16) * 0.05
    bias = torch.randn(n, device="cuda", dtype=torch.bfloat16) * 0.2
    residual = torch.randn(m, n, device="cuda", dtype=torch.bfloat16) * 0.1

    bank = pack_weight(w)
    choice = KernelChoice(engine, cta_group)
    producer = prepare_producer(x, forced_bits=4, persistent_rows=True, **choice.producer_options())
    plain = prepare_gemm(
        producer, bank, bias=bias, compute=ComputeConfig(engine, "identity"), tuning=ThorTuningConfig(cta_group)
    )
    fused_no_res = prepare_gemm(
        producer, bank, bias=bias, compute=ComputeConfig(engine, activation), tuning=ThorTuningConfig(cta_group)
    )
    fused_with_res = prepare_gemm(
        producer,
        bank,
        bias=bias,
        residual=residual,
        compute=ComputeConfig(engine, activation),
        tuning=ThorTuningConfig(cta_group),
    )

    for bits in (2, 4, 6, 8):
        producer.forced_bits.fill_(bits)
        produce_into(producer)
        raw = gemm_into(plain)
        expected_no_res = _ref_unary(raw, activation)
        expected_with_res = _ref_unary(raw.float() + residual.float(), activation)

        with guarded_prefix(bank.planes, bits // 2) as guarded_base:
            for plan, expected in ((fused_no_res, expected_no_res), (fused_with_res, expected_with_res)):
                old_ptr = plan._args.planes
                try:
                    plan._args.planes = guarded_base
                    actual = gemm_into(plan)
                finally:
                    plan._args.planes = old_ptr
                torch.testing.assert_close(actual, expected, rtol=1.6e-2, atol=1.6e-2)

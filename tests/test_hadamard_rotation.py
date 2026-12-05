"""Unit tests for Thor Opt 3: Register-level Block Walsh-Hadamard Rotation (B=16/32/128)."""

import math
import pytest
import torch
import torch.nn.functional as F

from emboquant import ComputeConfig, SliceLayerConfig, ThorTuningConfig, gemm_into, pack_weight, prepare_gemm
from emboquant.producer import prepare_producer, produce_into
from emboquant.residual_slice import FusedGateUpSliceLinear, ResidualSliceLinear
from emboquant.slice_bank import bank_bytes, pack_weights
from emboquant.tuner import KernelChoice, ShapeKernelTuner

from guarded_planes import guarded_prefix


def _hadamard_signs(block: int, device="cuda") -> torch.Tensor:
    idx = torch.arange(block, device=device, dtype=torch.int64)
    shift = ((idx * 7 + (idx >> 5) * 13) & 31)
    neg = ((0x96696996 >> shift) & 1) != 0
    return torch.where(neg, -1.0, 1.0).to(torch.float64)


def _sylvester_hadamard(block: int, device="cuda") -> torch.Tensor:
    h = torch.tensor([[1.0]], device=device, dtype=torch.float64)
    while h.shape[0] < block:
        h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
    return h / math.sqrt(block)


def ref_block_fwht(x: torch.Tensor, block: int) -> torch.Tensor:
    if block == 0:
        return x.float()
    orig_shape = x.shape
    xf = x.to(torch.float64).reshape(-1, block)
    signs = _hadamard_signs(block, device=x.device)
    h = _sylvester_hadamard(block, device=x.device)
    out = (xf * signs) @ h
    return out.to(torch.float32).reshape(orig_shape)


@pytest.mark.parametrize("block", [16, 32, 128])
def test_hadamard_orthogonality_and_producer_exact_match(block):
    torch.manual_seed(7000 + block)
    x = torch.randn(37, 256, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(128, 256, device="cuda", dtype=torch.bfloat16)

    # Exact orthogonality in IEEE FP64/FP32 (without TF32 rounding): (x H_B) @ (w H_B)^T == x @ w^T
    xr = ref_block_fwht(x, block)
    wr = ref_block_fwht(w, block)
    torch.testing.assert_close(xr.double() @ wr.double().T, x.double() @ w.double().T, rtol=1e-5, atol=1e-5)

    # Verify persistent_rows (model_row_producer), fallback (produce Cache=True), and model_quad_row_producer
    p_persist = produce_into(
        prepare_producer(x, value_out=True, hadamard_block=block, persistent_rows=True, fp8=False, fp4=True, fp4_sums=True)
    )
    p_cache = produce_into(
        prepare_producer(x, value_out=True, hadamard_block=block, persistent_rows=False, fp8=False, fp4=True, fp4_sums=True)
    )
    torch.testing.assert_close(p_persist.value_out, xr.bfloat16(), rtol=0, atol=1.6e-2)
    torch.testing.assert_close(p_cache.value_out, xr.bfloat16(), rtol=0, atol=1.6e-2)

    x10 = torch.randn(10, 1024, device="cuda", dtype=torch.bfloat16)
    p_quad = produce_into(
        prepare_producer(
            x10,
            value_out=True,
            hadamard_block=block,
            persistent_rows=True,
            fp8=True,
            fp4=False,
            fp8_layout="int8_quad",
        )
    )
    torch.testing.assert_close(p_quad.value_out, ref_block_fwht(x10, block).bfloat16(), rtol=0, atol=1.6e-2)

    for m_hi, k_hi, is_fp4 in ((41, 6144, False), (34, 11008, True), (34, 16384, True)):
        x_hi = torch.randn(m_hi, k_hi, device="cuda", dtype=torch.bfloat16)
        p_hi = produce_into(
            prepare_producer(
                x_hi,
                value_out=True,
                hadamard_block=block,
                persistent_rows=True,
                fp8=not is_fp4,
                fp4=is_fp4,
                fp4_sums=is_fp4,
                fp8_layout="auto" if is_fp4 else "int8_quad",
            )
        )
        torch.testing.assert_close(p_hi.value_out, ref_block_fwht(x_hi, block).bfloat16(), rtol=0, atol=1.6e-2)


@pytest.mark.parametrize("block", [16, 32, 128])
@pytest.mark.parametrize(
    "shape,engine,cta_group",
    [
        ((34, 512, 768), "quad_transposed", 1),
        ((256, 512, 1024), "register_stream_e0m3", 1),
        ((256, 512, 1024), "accurate_tc", 2),
    ],
)
def test_hadamard_single_bank_vmm_guard_and_outlier_gain(block, shape, engine, cta_group):
    m, n, k = shape
    torch.manual_seed(8100 + block + m)
    # Create channel outliers in activation across 16-channel NVFP4 blocks & 128-channel weight groups
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 0.3
    x[:, ::16] *= 25.0
    w = torch.randn(n, k, dtype=torch.bfloat16) * 0.05
    w[:, ::64] *= 4.0

    oracle = (x.float() @ w.cuda().float().T).bfloat16()

    bank_plain = pack_weight(w, config=SliceLayerConfig(hadamard_block=0))
    bank_rot = pack_weight(w, config=SliceLayerConfig(hadamard_block=block))
    assert bank_rot.nbytes == bank_bytes(n, k)
    assert bank_rot.nbytes == bank_plain.nbytes

    choice = KernelChoice(engine, cta_group)
    prod_plain = prepare_producer(x, forced_bits=4, persistent_rows=True, hadamard_block=0, **choice.producer_options())
    prod_rot = prepare_producer(x, forced_bits=4, persistent_rows=True, hadamard_block=block, **choice.producer_options())
    plan_plain = prepare_gemm(prod_plain, bank_plain, compute=ComputeConfig(engine), tuning=ThorTuningConfig(cta_group))
    plan_rot = prepare_gemm(prod_rot, bank_rot, compute=ComputeConfig(engine), tuning=ThorTuningConfig(cta_group))

    for bits in (2, 4, 6, 8):
        prod_plain.forced_bits.fill_(bits)
        prod_rot.forced_bits.fill_(bits)
        produce_into(prod_plain)
        produce_into(prod_rot)
        out_plain = gemm_into(plan_plain)

        with guarded_prefix(bank_rot.planes, bits // 2) as guarded_base:
            old_ptr = plan_rot._args.planes
            try:
                plan_rot._args.planes = guarded_base
                out_rot = gemm_into(plan_rot)
            finally:
                plan_rot._args.planes = old_ptr

        cos_plain = F.cosine_similarity(out_plain.float().flatten(), oracle.float().flatten(), dim=0).item()
        cos_rot = F.cosine_similarity(out_rot.float().flatten(), oracle.float().flatten(), dim=0).item()
        if bits == 8:
            assert cos_rot > 0.996
        if bits == 2:
            # Error (1 - cos) drops by >30% at 2-bit when dispersing channel outliers
            assert (1.0 - cos_rot) < 0.75 * (1.0 - cos_plain), (
                f"B={block} bits={bits} cos_rot={cos_rot:.5f} vs cos_plain={cos_plain:.5f}"
            )
        if bits == 4:
            assert cos_rot > cos_plain, (
                f"B={block} bits={bits} cos_rot={cos_rot:.5f} vs cos_plain={cos_plain:.5f}"
            )


@pytest.mark.parametrize("rows", [1, 287, 320])
def test_interleaved_gate_up_epilogue_with_b16_hadamard(rows):
    from pathlib import Path

    torch.manual_seed(9200 + rows)
    k, h, out_n = 4096, 11008, 512
    wg = torch.randn(h, k, dtype=torch.bfloat16) * 0.02
    wu = torch.randn(h, k, dtype=torch.bfloat16) * 0.02
    wg[::16] *= 6.0
    wu[::16] *= 6.0
    wd = torch.randn(out_n, h, dtype=torch.bfloat16) * 0.02
    wd[:, ::64] *= 4.0
    x = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16) * 0.5
    x[:, ::16] *= 10.0
    norm_w = torch.ones(k, device="cuda", dtype=torch.bfloat16)

    # Exact BF16 oracle
    xf = x.float()
    xn = (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-5)).bfloat16() * norm_w
    hidden_bf16 = (F.silu(F.linear(xn, wg.cuda()).float()) * F.linear(xn, wu.cuda()).float()).bfloat16()
    oracle = F.linear(hidden_bf16, wd.cuda())

    root = Path(__file__).resolve().parents[1]
    tuner = ShapeKernelTuner.load(root / "configs" / "shape_kernels_thor.json", model_tuning=True)
    p_opts = {"forced_bits": 4, "persistent_rows": True, "model_fp4": True, "weight": norm_w}
    d_opts = {"forced_bits": 4, "persistent_rows": True, "model_fp4": True}

    cfg0 = SliceLayerConfig(hadamard_block=0)
    mlp0 = FusedGateUpSliceLinear(
        pack_weights((wg, wu), config=cfg0, interleave_gate_up=True),
        ResidualSliceLinear(pack_weight(wd, config=cfg0)),
        activation="swiglu",
        interleave_gate_up=True,
    )
    out0 = mlp0.prepare(x, mode="rmsnorm", producer_options=p_opts, down_options=d_opts, tuner=tuner).run()
    cos0 = F.cosine_similarity(out0.float().flatten(), oracle.float().flatten(), dim=0).item()

    cfg16 = SliceLayerConfig(hadamard_block=16)
    wd_rot = pack_weight(wd, config=cfg16)
    mlp = FusedGateUpSliceLinear(
        pack_weights((wg, wu), config=cfg16, interleave_gate_up=True),
        ResidualSliceLinear(wd_rot),
        activation="swiglu",
        interleave_gate_up=True,
    )
    mlp_split = FusedGateUpSliceLinear(
        pack_weights((wg, wu), config=cfg16, interleave_gate_up=False),
        ResidualSliceLinear(wd_rot),
        activation="swiglu",
        interleave_gate_up=False,
    )
    out = mlp.prepare(x, mode="rmsnorm", producer_options=p_opts, down_options=d_opts, tuner=tuner).run()
    out_split = mlp_split.prepare(x, mode="rmsnorm", producer_options=p_opts, down_options=d_opts, tuner=tuner).run()
    cos_equiv = F.cosine_similarity(out.float().flatten(), out_split.float().flatten(), dim=0).item()
    assert cos_equiv > 0.999, f"rows={rows} interleaved vs split B=16 mismatch: cos_equiv={cos_equiv:.6f}"
    cos = F.cosine_similarity(out.float().flatten(), oracle.float().flatten(), dim=0).item()
    assert cos > (0.98 if rows == 1 else 0.90) and cos >= cos0 - 0.006, f"rows={rows} cos16={cos:.5f} cos0={cos0:.5f}"


@pytest.mark.parametrize("block", [16, 32, 128])
def test_noninterleaved_gated_model_fp4_hadamard(block):
    torch.manual_seed(9500 + block)
    rows, k, h, out_n = 320, 4096, 11008, 256
    wg = torch.randn(h, k, dtype=torch.bfloat16) * 0.02
    wu = torch.randn(h, k, dtype=torch.bfloat16) * 0.02
    wd = torch.randn(out_n, h, dtype=torch.bfloat16) * 0.02
    x = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16) * 0.5

    oracle = F.linear(
        (F.silu(F.linear(x, wg.cuda()).float()) * F.linear(x, wu.cuda()).float()).bfloat16(),
        wd.cuda(),
    )
    cfg = SliceLayerConfig(hadamard_block=block)
    mlp = FusedGateUpSliceLinear(
        pack_weights((wg, wu), config=cfg, interleave_gate_up=False),
        ResidualSliceLinear(pack_weight(wd, config=cfg)),
        activation="swiglu",
        interleave_gate_up=False,
    )
    p_opts = {"forced_bits": 8, "persistent_rows": True, "model_fp4": True}
    d_opts = {"forced_bits": 8, "persistent_rows": False, "model_fp4": True}  # exercises gated_model_fp4!
    d_opts_ref = {"forced_bits": 8, "persistent_rows": True, "model_fp4": True}
    out = mlp.prepare(x, producer_options=p_opts, down_options=d_opts).run()
    out_ref = mlp.prepare(x, producer_options=p_opts, down_options=d_opts_ref).run()
    # gated_model_fp4 (8 vals/lane) and model_row_producer (4 vals/lane) must produce bit-identical output!
    torch.testing.assert_close(out, out_ref, rtol=0, atol=1.6e-2)
    cos = F.cosine_similarity(out.float().flatten(), oracle.float().flatten(), dim=0).item()
    assert cos > 0.96, f"B={block} cos={cos}"

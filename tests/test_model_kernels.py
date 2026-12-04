"""Model-shape dispatch, exact affine/K-tail references, and flat dynamic replay."""

import pytest
import torch

from emboquant import ComputeConfig, ResidualSliceLinear, ThorTuningConfig, audit_slice_banks, gemm_into, pack_weight
from emboquant.producer import prepare_producer, produce_into
from emboquant.tuner import KernelChoice, ShapeKernelTuner, model_candidates
from guarded_planes import guarded_prefix
from test_centered import unpack_activation
from test_slice_math import unpack_plane


@pytest.mark.parametrize("m,n,k", [
    (64, 144, 2176), (128, 4096, 4096), (149, 2048, 6144), (256, 4304, 1152),
    (261, 1024, 4096), (287, 4096, 11008), (512, 1152, 4304), (535, 2048, 16384),
])
def test_model_medium_fallback(m, n, k):
    tuner = ShapeKernelTuner(model_tuning=True)
    choice = tuner.choose((m, n, k))
    assert choice.engine == "register_stream_e0m3"
    choices = model_candidates(m, n, k)
    assert all(c.producer_options()["fp4"] for c in choices)
    if m == 287:
        assert all(c.cta_group == 2 for c in choices)
    else:
        assert {KernelChoice("register_stream_e0m3", i) for i in (1, 2)} <= set(choices)


@pytest.mark.parametrize("engine,group,m,n,k", [
    # Nonuniform N and M tails in both CTA configurations, and a partial
    # last group at K=4304; use the standard accuracy distribution.
    *(("register_stream_e0m3", g, 512 if g == 2 else 149, 144, 4304) for g in (1, 2)),
    ("register_stream_e0m3", 1, 64, 144, 6144),
    ("register_stream_e0m3", 2, 261, 144, 8192),
    ("register_stream_e0m3", 2, 287, 144, 11008),
    ("register_stream_e0m3", 1, 535, 144, 16384),
    ("register_stream_e0m3", 2, 256, 4304, 1152),
    *((engine, 1, m, 160, k)
      for engine in ("quad_transposed", "quad_transposed_wide")
      for m, k in ((3, 1024), (4, 256), (4, 1536), (7, 1536), (10, 4096), (21, 2048),
                   (34, 768), (34, 3072), (41, 1536), (41, 3072), (41, 6144))),
])
def test_model_kernel_all_widths(engine, group, m, n, k):
    torch.manual_seed(427)
    choice = KernelChoice(engine, group)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    if engine == "register_stream_e0m3":
        # Also validate a DC-biased token against the physical UE4M3 scale
        # oracle below; its scale-rounding error can exceed the random-X gate.
        x[0].add_(.25)
    bank = pack_weight(torch.randn(n, k, dtype=torch.bfloat16))
    bias = torch.randn(n, device="cuda", dtype=torch.bfloat16) if group == 1 and m % 2 else None
    layer = ResidualSliceLinear(bank, bias)
    producer = prepare_producer(x, forced_bits=2, **choice.producer_options())
    if producer.fp4 is not None:
        producer.fp4.fill_(255)
        producer.fp4_group_sums.fill_(float("nan"))
    produce_into(producer)
    guard = 1 if bias is not None else 8
    sentinel = torch.full((m * n + 2 * guard,), -100., device="cuda", dtype=torch.bfloat16)
    plan = layer.prepare(producer, out=sentinel[guard:-guard].view(m, n), compute=ComputeConfig(engine),
                         tuning=ThorTuningConfig(group)).gemm
    gemm_into(plan)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        produce_into(producer)
        gemm_into(plan)

    if producer.fp4 is not None:
        activations = unpack_activation(producer)
        if k % 128:
            assert torch.count_nonzero(producer.fp4[:, (k + 1) // 2:]).item() == 0
            assert torch.count_nonzero(activations[:, k:]).item() == 0
            expected_sums = activations[:, -128:].sum(-1)
            torch.testing.assert_close(producer.fp4_group_sums[:, -1], expected_sums, atol=2e-6, rtol=2e-6)
        activations = activations[:, :k]
    else:
        scale = producer.row_scale[:, None]
        activations = (x.float() * scale.reciprocal()).round().clamp(-127, 127) * scale
    # Keep the independent reconstructed weights on the CPU throughout.
    activation_cpu = activations.cpu()
    scale_cpu, offset_cpu = bank.scales.cpu().float(), bank.neg_sz.cpu().float()
    digits = 0
    for plane in range(4):
        digits = digits * 4 + unpack_plane(bank.planes[plane]).float()
        weights = (digits + .5) * (scale_cpu / 4**plane)[..., None] + offset_cpu[..., None]
        expected = (activation_cpu @ weights.flatten(1)[:n, :k].T).cuda()
        if bias is not None:
            expected += bias.float()
        producer.forced_bits.fill_(2 * (plane + 1))
        before = torch.cuda.memory_allocated()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == before
        if producer.fp4 is not None:
            measured, gold = plan.out[1:].float(), expected[1:]
            # Reconstruct the *physical* signed-integer operands for the
            # biased row. W8 has a signed residual rounded to units of s/32.
            center = (2., 2.125, 2.03125, 2.25)[plane]
            nominal = (digits + .5) / 4**plane - center
            if plane == 3:
                coarse = digits.div(32, rounding_mode="floor") - 4
                fine = ((digits.remainder(32) + .5 - 16) / 2).round().clamp(-7, 7)
                nominal = coarse * .5 + fine / 32
            hw_scale = scale_cpu.to(torch.float8_e4m3fn).float()
            operand = nominal * hw_scale[..., None]
            beta = center * scale_cpu + offset_cpu
            sums = producer.fp4_group_sums[:1].cpu()
            if scale_cpu.shape[1] <= 32:
                sums, beta = sums.bfloat16().float(), beta.bfloat16().float()
            physical = activation_cpu[:1] @ operand.flatten(1)[:n, :k].T + sums @ beta[:n].T
            if bias is not None:
                physical += bias.cpu().float()
            hw_error = (plan.out[:1].cpu().float() - physical).norm() / physical.norm()
            assert hw_error.item() < .005, (plane, hw_error)
        else:
            measured, gold = plan.out.float(), expected
        error = (measured - gold).norm() / gold.norm()
        assert error.item() < (.035 if producer.fp4 is not None else .004), (plane, error)
        if plane < 3 and k in (4304, 6144):
            stable = plan.out.clone()
            with guarded_prefix(bank.planes, plane + 1) as active:
                plan._args.planes = active
                torch.testing.assert_close(gemm_into(plan), stable, rtol=0, atol=0)
            plan._args.planes = bank.planes.data_ptr()
    assert (sentinel[:guard] == -100.).all() and (sentinel[-guard:] == -100.).all()
    assert audit_slice_banks(layer)["derived_banks"] == 0


@pytest.mark.parametrize("m,n,k,mode,engine", [
    (512, 1152, 4304, "gelu_tanh", "register_stream_e0m3"),
    (34, 768, 3072, "gelu", "quad_transposed"),
])
def test_fc2_activation_on_producer(m, n, k, mode, engine):
    from emboquant.config import ENGINE_IDS

    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    layer = ResidualSliceLinear(pack_weight(torch.randn(n, k, dtype=torch.bfloat16)))
    plan = layer.prepare(x, mode=mode, tuner=ShapeKernelTuner(model_tuning=True))
    assert plan.gemm._args.engine == ENGINE_IDS[engine]
    assert plan.gemm._args.activation == 0
    assert plan.producer._args.mode != 0
    assert torch.isfinite(plan.run()).all()


def test_model_medium_rejects_unified_fallback():
    tuner = ShapeKernelTuner({"149x2048x6144": [dict(engine="quad", cta_group=1)]}, model_tuning=True)
    with pytest.raises(ValueError, match="invalid model engine ranking"):
        tuner.choose((149, 2048, 6144))


@pytest.mark.parametrize("cta_group", [1, 2])
def test_long_k_shifted_activation_affine(cta_group):
    # A UE4M3-exact group scale isolates affine correction from hardware
    # scale rounding. Asymmetric group ranges and biased activations make
    # the incorrect fixed W2 beta conspicuous even on the last 80 columns.
    m, n, k = 149, 144, 4304
    torch.manual_seed(444)
    clip = torch.tensor(4.).sigmoid().item()
    weight = torch.rand(n, k) * 2 - .25
    weight[:, ::128] = -1 / clip
    weight[:, 1::128] = 3 / clip
    layer = ResidualSliceLinear(pack_weight(weight))
    assert torch.all(layer.scales == 1) and torch.all(layer.neg_sz == -1)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    x.add_(.25)
    producer = produce_into(prepare_producer(x, fp8=False, fp4=True, fp4_sums=True))
    plan = layer.prepare(producer, compute=ComputeConfig("register_stream_e0m3"),
                         tuning=ThorTuningConfig(cta_group)).gemm
    activation = unpack_activation(producer)[:, :k].cpu()
    prefix = 0
    for plane in range(4):
        prefix = 4 * prefix + unpack_plane(layer.planes[plane]).float()
        dequantized = ((prefix + .5) / 4**plane - 1).flatten(1)[:, :k]
        expected = (activation @ dequantized.T).cuda()
        producer.route.fill_(2 * (plane + 1))
        err = (gemm_into(plan).float() - expected).norm() / expected.norm()
        assert err < (.02 if plane == 3 else .004), (plane, err)


@pytest.mark.parametrize("engine", ["persistent_register_e0m3", "persistent_register_e0m3_k256"])
@pytest.mark.parametrize("m,n,k", [(526, 2696, 4304), (287, 144, 11008), (526, 144, 16384)])
def test_persistent_e0m3_metadata_page_reuse(engine, m, n, k):
    from kernel_oracles import exact_progressive_outputs

    torch.manual_seed(8309)
    weight = torch.randn(n, k, dtype=torch.bfloat16)
    layer = ResidualSliceLinear(pack_weight(weight))
    choice = KernelChoice(engine, 2)
    assert choice in model_candidates(m, n, k)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    producer = produce_into(prepare_producer(x, forced_bits=2, **choice.producer_options()))
    bias = torch.randn(n, dtype=torch.bfloat16, device="cuda") if k == 4304 else None
    if bias is not None:
        layer = ResidualSliceLinear(layer.bank, bias)
    plan = layer.prepare(producer, compute=ComputeConfig(engine), tuning=ThorTuningConfig(2)).gemm
    columns = torch.linspace(0, n - 1, min(128, n)).long().unique()
    expected = exact_progressive_outputs(weight[columns], unpack_activation(producer)[:, :k])
    columns = columns.cuda()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        produce_into(producer)
        gemm_into(plan)
    for count in (1, 2, 3, 4):
        producer.forced_bits.fill_(2 * count)
        before = torch.cuda.memory_allocated()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == before
        ref = expected[2 * count]
        if bias is not None:
            ref = ref + bias[columns].float()
        rel_l2 = (plan.out[:, columns].float() - ref).norm() / ref.norm()
        assert rel_l2 < .035, (m, n, k, count, rel_l2)
        if count < 4 and k == 11008:
            stable = plan.out.clone()
            with guarded_prefix(layer.planes, count) as address:
                plan._args.planes = address
                torch.testing.assert_close(gemm_into(plan), stable, rtol=0, atol=0)
            plan._args.planes = layer.planes.data_ptr()
    assert audit_slice_banks(layer)["derived_banks"] == 0

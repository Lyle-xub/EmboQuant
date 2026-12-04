import pytest
import torch

from emboquant import ComputeConfig, FusedGateUpSliceLinear, ThorTuningConfig, gemm_into, prepare_gemm
from emboquant.config import SliceLayerConfig
from emboquant.producer import prepare_producer, produce_into
from emboquant.slice_bank import pack_weight, pack_weights
from emboquant.tuner import ShapeKernelTuner
from kernel_oracles import unpack_nvfp4_input


def test_gate_up_row_interleave_crosses_loader_chunks():
    torch.manual_seed(3471)
    h, k = 256, 384
    a, b = torch.randn(2, h, k, dtype=torch.bfloat16)
    config = SliceLayerConfig(chunk_rows=37)
    interleaved = pack_weights((a, b), interleave_gate_up=True, config=config)
    expected = pack_weight(torch.stack((a.view(-1, 64, k), b.view(-1, 64, k)), 1).view(-1, k))
    for field in ("planes", "scales", "neg_sz", "palette"):
        assert torch.equal(getattr(interleaved, field), getattr(expected, field))


@pytest.mark.parametrize("m,mode", [(149, "swiglu"), (287, "swiglu"), (526, "geglu_tanh")])
@pytest.mark.parametrize("engine", ["gate_up_e0m3", "persistent_gate_up_e0m3"])
def test_gate_up_epilogue_replay(m, mode, engine):
    torch.manual_seed(1773)
    # Eleven channel groups force a second pair through a persistent
    # cluster, including metadata-barrier rollover and the cross-CTA tail.
    h, k = 11 * 128, 2048 if m != 287 else 4096
    inputs = [torch.nn.Linear(k, h, dtype=torch.bfloat16) for _ in range(2)]
    down = torch.nn.Linear(h, 128, bias=False, dtype=torch.bfloat16)
    layer = FusedGateUpSliceLinear.from_cpu(inputs, down, activation=mode, interleave_gate_up=True)
    ref_bank = pack_weights(tuple(l.weight.detach() for l in inputs))
    x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
    force = torch.zeros(1, device=x.device, dtype=torch.int32)
    thresholds = torch.empty(3, device=x.device)
    options = dict(fp4=True, fp4_sums=True, fp8=False)
    producer = prepare_producer(x, forced_bits=force, **options)
    tuner = ShapeKernelTuner()
    tuner.gate_up_engines[f"{m}x{2*h}x{k}"] = engine
    plan = layer.prepare(producer, tuner=tuner, down_compute=ComputeConfig("register_stream_e0m3"),
                         down_options=dict(thresholds=thresholds, value_out=True))
    baseline = prepare_gemm(producer, ref_bank, bias=layer.bias, compute=ComputeConfig("register_stream_e0m3"),
                            tuning=ThorTuningConfig(2))
    a, b = baseline.out.chunk(2, dim=1)
    ref = prepare_producer(a, mode, aux=b, thresholds=thresholds, model_fp4=True, **options)
    assert plan.gate_up.gemm.out is None
    assert plan.activation.x.stride() == (0, 0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        produce_into(producer)
        plan.run()
    for bits in (8, 6, 4, 2):
        if bits < 8:
            layer.planes[bits // 2:].fill_(0xff)
        x.normal_()
        force.fill_(bits)
        thresholds.fill_(1e8)
        thresholds[:bits // 2 - 1].fill_(-1.)
        before = torch.cuda.memory_allocated()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == before
        gemm_into(baseline)
        produce_into(ref)
        real, gold = unpack_nvfp4_input(plan.activation), unpack_nvfp4_input(ref)
        assert torch.isfinite(real).all()
        assert (real - gold).norm() / gold.norm() < .045
        gate = torch.nn.functional.silu(a.float()) if mode == "swiglu" else torch.nn.functional.gelu(
            a.float(), approximate="tanh"
        )
        values = plan.activation.value_out.float()
        expected = gate * b.float()
        assert (values - expected).norm() / expected.norm() < .045
        torch.testing.assert_close(plan.activation.fp4_group_sums, real.view(m, -1, 128).sum(-1),
                                   rtol=2e-6, atol=1e-4)
        assert plan.activation.route.item() == ref.route.item() == bits
        fused_stats = plan.activation.workspace[:8 * plan.activation.summary_count].view(torch.float32).view(-1, 2)
        ref_stats = ref.workspace[:8 * ref.summary_count].view(torch.float32).view(-1, 2)
        torch.testing.assert_close(fused_stats[:, 0].sum(), ref_stats[:, 0].sum(),
                                   rtol=.005, atol=1e-4)

"""Progressive Humming operands, masked tail accesses and graph replay."""

import pytest
import torch
from guarded_planes import guarded_prefix
from test_fused_gemm import assert_flat_kernel_pair, operand_reference
from test_slice_math import reference

from emboquant import ComputeConfig, gemm_into, pack_weight, prepare_gemm
from emboquant.producer import prepare_producer, produce_into
from emboquant.tuner import KernelChoice


@pytest.mark.parametrize(
    "engine,m,n,k",
    [
        ("humming", 10, 2048, 1024),
        ("humming", 40, 1536, 1536),
        ("humming_split", 40, 1536, 1536),
        ("quad", 40, 6144, 1536),
        ("quad_split", 40, 6144, 1536),
        ("quad_transposed", 10, 144, 1985),
        ("quad_transposed", 16, 144, 755),
        ("quad_transposed", 32, 144, 731),
        ("humming", 65, 81, 261),
        ("humming_umma", 10, 257, 259),
        ("humming_umma", 96, 129, 517),
        ("humming_umma", 145, 161, 257),
    ],
)
def test_progressive_humming(engine, m, n, k):
    torch.manual_seed(34)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n, k).bfloat16()
    bank = pack_weight(w)
    _, _, digits, _ = reference(w)
    integer = engine != "humming_umma"
    p = produce_into(prepare_producer(x, forced_bits=2, **KernelChoice(engine).producer_options()))
    plan = prepare_gemm(
        p,
        bank,
        bias=torch.randn(n, device="cuda").bfloat16(),
        residual=torch.randn(m, n, device="cuda").bfloat16(),
        compute=ComputeConfig(engine),
    )
    gemm_into(plan)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph):
        produce_into(p)
        gemm_into(plan)
    assert_flat_kernel_pair(graph)
    graph.instantiate()

    if integer:
        a = (x.float() * p.row_scale.reciprocal()[:, None]).round().clamp(-127, 127)
        pad = (128 - k % 128) % 128
        sums = torch.nn.functional.pad(a, (0, pad)).reshape(m, -1, 128).sum(-1)
        torch.testing.assert_close(sums, p.fp8_group_sums, rtol=0, atol=0)
        a *= p.row_scale[:, None]
    for count in (1, 2, 3, 4):
        p.forced_bits.fill_(count * 2)
        graph.replay()
        if integer:
            q = sum(d.float() * 4 ** (count - 1 - i) for i, d in enumerate(digits[:count])).cuda()
            weights = (q + 0.5) * (bank.scales.float() / 4 ** (count - 1))[
                ..., None
            ] + bank.neg_sz.float()[..., None]
            expected = a @ weights.flatten(1)[:n, :k].T
        else:
            expected = operand_reference(bank, count, p, count * 2, digits, skinny=False)
        expected += plan.bias.float() + plan.residual.float()
        error = (plan.out.float() - expected).norm() / expected.norm()
        assert error.item() < (0.004 if integer else 0.012), (count, error.item())
        if count < 4:
            stable = plan.out.clone()
            with guarded_prefix(bank.planes, count) as address:
                plan._args.planes = address
                torch.testing.assert_close(gemm_into(plan), stable, rtol=0, atol=0)
            plan._args.planes = bank.planes.data_ptr()


@pytest.mark.parametrize("engine", ["quad", "humming"])
def test_unsplit_epilogue_bf16_views(engine):
    # Odd N exercises a partial final warp and differently aligned row starts.
    # Offsetting the output makes the two plans vectorize different rows.
    torch.manual_seed(184)
    m, n, k = 19, 1283, 259
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    bank = pack_weight(torch.randn(n, k, dtype=torch.bfloat16))
    p = produce_into(prepare_producer(x, **KernelChoice(engine).producer_options()))
    storage = torch.full((m*n+2,), -45, device="cuda", dtype=torch.bfloat16)
    kwargs = dict(
        bias=torch.randn(n, device="cuda", dtype=torch.bfloat16),
        residual=torch.randn(m, n, device="cuda", dtype=torch.bfloat16),
        compute=ComputeConfig(engine, "silu"),
    )
    ordinary = prepare_gemm(p, bank, **kwargs)
    shifted = prepare_gemm(p, bank, out=storage[1:-1].view(m, n), **kwargs)
    split = prepare_gemm(p, bank, **(kwargs | {"compute": ComputeConfig(f"{engine}_split", "silu")}))
    for bits in (2, 4, 6, 8):
        p.route.fill_(bits)
        expected = gemm_into(ordinary)
        torch.testing.assert_close(expected, gemm_into(shifted), rtol=0, atol=0)
        relative = (gemm_into(split).float() - expected.float()).norm() / expected.float().norm()
        assert relative < 0.001
    assert storage[0].item() == storage[-1].item() == -45


@pytest.mark.parametrize("m,n,k,layout", [
    (65, 144, 1536, "int8_quad"),
    (40, 145, 1536, "int8_quad"),
    (40, 144, 1536, "int8"),
])
def test_transposed_plan_rejects_incompatible_tiles(m, n, k, layout):
    p = prepare_producer(torch.zeros(m, k, device="cuda", dtype=torch.bfloat16),
                         fp4=False, fp8_layout=layout)
    bank = pack_weight(torch.zeros(n, k, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="quad_transposed requires|incompatible"):
        prepare_gemm(p, bank, compute=ComputeConfig("quad_transposed"))


def test_transposed_paired_epilogue_bf16_view():
    m, n, k = 32, 144, 753
    torch.manual_seed(321)
    producer = produce_into(prepare_producer(
        torch.randn(m, k, device="cuda", dtype=torch.bfloat16),
        **KernelChoice("quad_transposed").producer_options(),
    ))
    bank = pack_weight(torch.randn(n, k, dtype=torch.bfloat16))
    storage = torch.full((m*n+2,), -45, device="cuda", dtype=torch.bfloat16)
    compute = ComputeConfig("quad_transposed")
    aligned = prepare_gemm(producer, bank, compute=compute)
    shifted = prepare_gemm(producer, bank, out=storage[1:-1].view(m, n), compute=compute)
    for bits in (2, 4, 6, 8):
        producer.route.fill_(bits)
        torch.testing.assert_close(gemm_into(aligned), gemm_into(shifted), rtol=0, atol=0)
    assert storage[0].item() == storage[-1].item() == -45

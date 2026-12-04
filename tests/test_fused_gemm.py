"""Check both device engines, including graph-safe precision changes and K/N tails."""

import ctypes as C

import pytest
import torch
from test_slice_math import reference

from emboquant import (
    ComputeConfig,
    ThorTuningConfig,
    gemm_into,
    pack_weight,
    prepare_gemm,
)
from emboquant.producer import prepare_producer, produce_into


def decode_fp4(q):
    grid = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=q.device)
    return torch.where(q >= 8, -1.0, 1.0) * grid[(q & 7).long()]


def quantize_fp4(x):
    # Midpoint ties choose the code with even LSB.
    thresholds = x.new_tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
    a = x.abs()[..., None]
    code = (
        (a > thresholds) | ((a == thresholds) & ((torch.arange(7, device=x.device) % 2) == 1))
    ).sum(-1)
    return decode_fp4(code | ((x < 0).long() << 3))


def operand_reference(bank, p, producer, bits, digits, skinny):
    n, k = bank.n, bank.k
    prefix = sum(d.float() * 4 ** (p - 1 - i) for i, d in enumerate(digits[:p])).cuda()
    s = bank.scales.float()[..., None] / 4 ** (p - 1)
    lo = bank.neg_sz.float()[..., None] + 0.5 * s
    if skinny:
        center = 1 << (bits - 1)
        w = (prefix - center).to(torch.float8_e4m3fn).float() * s + (lo + center * s)
        # Calculate the producer's logical FP8 values independently of its
        # physical MMA fragment order. These tests use the identity producer.
        a = producer.x.float() * producer.row_scale.reciprocal()[:, None]
        a = a.clamp(-448, 448).to(torch.float8_e4m3fn).float() * producer.row_scale[:, None]
    else:
        sf = (
            (torch.maximum(lo.abs(), (lo + ((1 << bits) - 1) * s).abs()) / 6)
            .clamp_min(1 / 512)
            .to(torch.float8_e4m3fn)
            .float()
        )
        w = quantize_fp4((lo + prefix * s) / sf) * sf
        q = producer.fp4
        a = decode_fp4(torch.stack((q & 15, q >> 4), -1)).flatten(1)
        m = a.shape[0]
        scales = (
            producer.sfa.view(torch.float8_e4m3fn).float().reshape((m + 127) // 128, -1, 32, 4, 4)
        )
        scales = scales.permute(0, 3, 2, 1, 4).reshape(-1, a.shape[1] // 16)[:m]
        a *= scales.repeat_interleave(16, 1)
    return a[:, :k] @ w.flatten(1)[:n, :k].T


def assert_flat_kernel_pair(graph):
    runtime = C.CDLL("libcudart.so.13")
    runtime.cudaGraphGetNodes.argtypes = [C.c_void_p, C.POINTER(C.c_void_p), C.POINTER(C.c_size_t)]
    runtime.cudaGraphNodeGetType.argtypes = [C.c_void_p, C.POINTER(C.c_int)]
    runtime.cudaGraphNodeGetDependencies.argtypes = [
        C.c_void_p,
        C.POINTER(C.c_void_p),
        C.c_void_p,
        C.POINTER(C.c_size_t),
    ]
    raw = C.c_void_p(graph.raw_cuda_graph())
    count = C.c_size_t()
    assert runtime.cudaGraphGetNodes(raw, None, C.byref(count)) == 0
    assert count.value == 2
    nodes = (C.c_void_p * count.value)()
    assert runtime.cudaGraphGetNodes(raw, nodes, C.byref(count)) == 0
    dependencies = []
    for node in nodes:
        kind = C.c_int(-1)
        assert runtime.cudaGraphNodeGetType(C.c_void_p(node), C.byref(kind)) == 0
        assert kind.value == 0  # cudaGraphNodeTypeKernel
        n = C.c_size_t()
        assert runtime.cudaGraphNodeGetDependencies(C.c_void_p(node), None, None, C.byref(n)) == 0
        dependencies.append(n.value)
    assert sorted(dependencies) == [0, 1]


@pytest.mark.parametrize(
    "m,n,k,group",
    [
        (10, 87, 273, 1),
        (10, 512, 1024, 1),
        (16, 1024, 1024, 1),
        (40, 512, 1536, 1),
        (32, 128, 256, 1),
        (40, 153, 387, 1),
        (64, 64, 128, 1),
        (149, 139, 257, 1),
        (287, 155, 385, 2),
    ],
)
def test_flat_graph(m, n, k, group):
    torch.manual_seed(401)
    torch.backends.cuda.matmul.allow_tf32 = False
    w = torch.randn(n, k).bfloat16()
    x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
    bank = pack_weight(w)
    _, _, digits, _ = reference(w)
    prod = prepare_producer(x, forced_bits=2)
    bias = torch.randn(n, device="cuda", dtype=torch.bfloat16)
    residual = torch.randn(m, n, device="cuda", dtype=torch.bfloat16)
    plan = prepare_gemm(prod, bank, bias=bias, residual=residual, tuning=ThorTuningConfig(group))
    produce_into(prod)
    gemm_into(plan)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph):
        produce_into(prod)
        gemm_into(plan)
    assert_flat_kernel_pair(graph)
    graph.instantiate()
    previous = None
    for bits in (2, 4, 6, 8, 2):
        prod.forced_bits.fill_(bits)
        current = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.cuda.max_memory_allocated() == current
        assert prod.route.item() == bits
        y = operand_reference(bank, bits // 2, prod, bits, digits, m <= 64)
        y = y + bias.float() + residual.float()
        # FP32 reference uses a different accumulation order. Rare exact
        # FP4 midpoints can be within one float32 ulp of opposite codes.
        error = (plan.out.float() - y).norm() / y.norm()
        assert error < (0.004 if m <= 64 else 0.012), (bits, error.item())
        if previous is not None:
            assert not torch.equal(previous, plan.out)
        previous = plan.out.clone()


@pytest.mark.parametrize(
    "m,n,k,group", [(10, 77, 259, 1), (40, 513, 1536, 1), (129, 77, 259, 1), (257, 77, 259, 2)]
)
def test_only_active_planes(m, n, k, group):
    from guarded_planes import guarded_prefix

    torch.manual_seed(29)
    bank = pack_weight(torch.randn(n, k))
    p = produce_into(prepare_producer(torch.randn(m, k, device="cuda").bfloat16()))
    for count in (1, 2, 3):
        p.route.fill_(2 * count)
        full = prepare_gemm(p, bank, tuning=ThorTuningConfig(group))
        short = prepare_gemm(p, bank, tuning=ThorTuningConfig(group))
        with guarded_prefix(bank.planes, count) as address:
            short._args.planes = address
            torch.testing.assert_close(gemm_into(full), gemm_into(short), rtol=0, atol=0)


@pytest.mark.parametrize("activation", ["gelu", "silu"])
def test_split_k_epilogue(activation):
    m, n, k = 10, 87, 1024
    torch.manual_seed(256)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n, k).bfloat16()
    prod = produce_into(prepare_producer(x, forced_bits=4))
    plan = prepare_gemm(
        prod,
        pack_weight(w),
        bias=torch.randn(n, device="cuda").bfloat16(),
        residual=torch.randn(m, n, device="cuda").bfloat16(),
        compute=ComputeConfig(activation=activation),
    )
    _, _, digits, _ = reference(w)
    y = (
        operand_reference(plan.bank, 2, prod, 4, digits, True)
        + plan.bias.float()
        + plan.residual.float()
    )
    ref = getattr(torch.nn.functional, activation)(y)
    out = gemm_into(plan).float()
    assert ((out - ref).norm() / ref.norm()).item() < 0.004

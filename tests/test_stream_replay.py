"""Replay GEMM with unmapped memory after the active planes and the TMA output."""

import ctypes as C

import pytest
import torch

from guarded_planes import guarded_prefix
from emboquant import ComputeConfig, ThorTuningConfig, gemm_into, pack_weight, prepare_gemm
from emboquant.producer import prepare_producer, produce_into
from emboquant.config import SIGLIP_STREAM_ENGINES
from test_centered import unpack_activation
from test_slice_math import reference


@pytest.mark.parametrize(
    "engine,group,m,n,k",
    [
        *((engine, group, m, n, 1152) for engine, group, m, n in (
            ("register_stream_e0m3", 1, 256, 1152),
            ("register_stream_e0m3", 2, 256, 1152),
            ("register_stream_e0m3", 1, 512, 1152),
            ("register_stream_e0m3", 2, 512, 1152),
            ("register_stream_e0m3_single", 2, 512, 1152),
            ("register_stream_e0m3", 2, 285, 264),
            ("register_stream_e0m3_batch", 1, 256, 1152),
            ("register_stream_e0m3_batch", 1, 512, 1152),
            ("register_stream_e0m3_batch", 2, 512, 1152),
            ("register_stream_e0m3_early", 2, 256, 1152),
            ("register_stream_e0m3_early", 2, 512, 1152),
            ("register_stream_e0m3_early_deep", 2, 256, 1152),
            ("register_stream_e0m3_early_deep", 2, 512, 1152),
            ("register_stream_e0m3_prime_direct", 2, 256, 1152),
            ("register_stream_e0m3_prime_direct", 2, 512, 1152),
        )),
        *((engine, 1, m, 1152, 1152) for engine in SIGLIP_STREAM_ENGINES
          for m in (256, 512)),
        # A partial final column after two full rounds through the 20 SMs
        # exercises slot reuse, the TMA store tail and each barrier parity.
        *((engine, g, m, 5128, k) for engine in ("persistent_register_async", "persistent_register_prefetch", "persistent_register_rotated") for g in (1, 2)
          for m, k in ((149, 2048), (287, 4096))),
        *((engine, 2, 512, 3848, 2048) for engine in (
            "persistent_flip_panel", "persistent_flip_split_decode", "persistent_flip_panel_k128", "persistent_flip_lookahead",
        )),
        ("persistent_flip_panel", 1, 287, 4168, 4096),
        ("persistent_flip_wide", 2, 512, 6256, 2048),
        ("persistent_flip_wide", 2, 149, 6264, 2048),
        ("persistent_register_cached_x", 2, 149, 5128, 2048),
        *(("persistent_register_wide", g, 287, 5128, 4096) for g in (1, 2)),
        ("persistent_register_wide", 2, 287, 16384, 4096),
        ("persistent_register_wide", 2, 287, 16392, 4096),
        *(("persistent_flip_tail32", g, 287, 6328, 4096) for g in (1, 2)),
        ("persistent_flip_tail32", 1, 149, 5128, 2048),
        ("persistent_flip_streaming", 2, 512, 6152, 2048),
        ("persistent_flip_streaming", 2, 512, 16392, 2048),
        ("persistent_flip_streaming", 2, 149, 5128, 2048),
        ("persistent_flip_streaming", 2, 287, 6328, 4096),
        *(("persistent_flip_rotated", 2, m, n, k) for m, n, k in (
            (512, 6152, 2048), (512, 16392, 2048), (149, 5128, 2048), (287, 6328, 4096),
        )),
        ("register_stream_e0m3_panel", 1, 256, 1152, 1152),
        ("register_stream_e0m3_panel", 2, 512, 1152, 1152),
        ("persistent_register_tma_epilogue", 2, 287, 5128, 4096),
        ("persistent_register_tma_epilogue", 2, 287, 5184, 4096),
        ("persistent_register_tma_epilogue", 2, 149, 5128, 2048),
        ("persistent_register_tma_epilogue", 2, 149, 5184, 2048),
        ("register_stream_e0m3_panel_lookahead", 1, 256, 1152, 1152),
        ("register_stream_e0m3_panel_lookahead", 2, 512, 1152, 1152),
        ("persistent_flip_lookahead", 1, 287, 4168, 4096),
        ("persistent_flip_lookahead", 2, 287, 3848, 4096),
        ("persistent_flip_lookahead", 2, 149, 3848, 2048),
        ("persistent_flip_panel", 2, 287, 3848, 4096),
        ("persistent_flip_panel", 2, 149, 3848, 2048),
        ("persistent_flip_split_decode", 2, 287, 3848, 4096),
        ("persistent_flip_split_decode", 2, 149, 3848, 2048),
    ],
)
def test_guarded_output_replay(engine, group, m, n, k):
    check_guarded_replay(engine, group, m, n, k, fused=False)


@pytest.mark.parametrize("engine,group,m,n,k", [
    ("register_stream_e0m3_early", 2, 256, 1152, 1152),
    ("register_stream_e0m3_early", 2, 512, 1152, 1152),
    ("register_stream_e0m3_early_deep", 2, 256, 1152, 1152),
    ("register_stream_e0m3_early_deep", 2, 512, 1152, 1152),
    ("register_stream_e0m3_prime_direct", 2, 256, 1152, 1152),
    ("register_stream_e0m3_prime_direct", 2, 512, 1152, 1152),
    ("persistent_flip_paired208", 2, 512, 6152, 2048),
    ("persistent_flip_streaming", 2, 287, 2696, 4096),
    ("persistent_flip_streaming", 2, 512, 16392, 2048),
    ("persistent_flip_rotated", 2, 287, 2696, 4096),
    ("persistent_flip_rotated", 2, 512, 16392, 2048),
    ("persistent_register_rotated", 1, 287, 5128, 4096),
    ("persistent_register_rotated", 2, 149, 5128, 2048),
])
def test_guarded_fused_output_replay(engine, group, m, n, k):
    check_guarded_replay(engine, group, m, n, k, fused=True)


def check_guarded_replay(engine, group, m, n, k, *, fused):
    torch.manual_seed(427)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n, k, dtype=torch.bfloat16)
    p = prepare_producer(x, fp8=False, fp4=True, fp4_sums=True)
    bank = pack_weight(w)
    bias = torch.randn(n, device=x.device, dtype=x.dtype) if fused else None
    residual = torch.randn((m, n), device=x.device, dtype=x.dtype) if fused else None
    plan = prepare_gemm(p, bank, bias=bias, residual=residual, compute=ComputeConfig(engine), tuning=ThorTuningConfig(group))
    produce_into(p)
    a = unpack_activation(p)[:, :k]
    _, _, _, terms = reference(w)

    driver = C.CDLL("libcuda.so.1")
    driver.cuMemcpyDtoDAsync_v2.argtypes = [C.c_uint64, C.c_uint64, C.c_size_t, C.c_void_p]
    driver.cuMemsetD8Async.argtypes = [C.c_uint64, C.c_ubyte, C.c_size_t, C.c_void_p]
    output_storage = torch.empty((2, m, n), dtype=x.dtype, device=x.device)
    snapshot = torch.empty_like(plan.out)
    failed = torch.zeros((), device=x.device, dtype=torch.bool)
    with guarded_prefix(output_storage, 1) as output_ptr:
        for count in range(1, 5):
            p.route.fill_(2 * count)
            plan._args.planes = bank.planes.data_ptr()
            plan._args.out = plan.out.data_ptr()
            expected = gemm_into(plan).clone()
            independent = a @ sum(terms[:count]).flatten(1)[:n, :k].cuda().T
            if fused:
                independent += bias.float() + residual.float()
            assert ((expected.float() - independent).norm() / independent.norm()).item() < .035

            with guarded_prefix(bank.planes, count) as plane_ptr:
                plan._args.planes = plane_ptr
                plan._args.out = output_ptr
                failed.zero_()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    stream = torch.cuda.current_stream().cuda_stream
                    # Poison the guarded output each time to catch skipped or late stores.
                    assert driver.cuMemsetD8Async(output_ptr, 255, snapshot.nbytes, stream) == 0
                    gemm_into(plan)
                    assert driver.cuMemcpyDtoDAsync_v2(
                        snapshot.data_ptr(), output_ptr, snapshot.nbytes, stream
                    ) == 0
                    failed.logical_or_((snapshot != expected).any())
                for _ in range(100):
                    graph.replay()
                assert not failed.item()
                del graph


@pytest.mark.parametrize("engine,group,m,n,k", [
    ("register_stream_e0m3_split", 1, 512, 1152, 1152),
    ("register_stream_e0m3_early", 2, 256, 1152, 1152),
    ("register_stream_e0m3_early", 2, 512, 1152, 1152),
    ("register_stream_e0m3_early_deep", 2, 256, 1152, 1152),
    ("register_stream_e0m3_early_deep", 2, 512, 1152, 1152),
    ("register_stream_e0m3_prime_direct", 2, 256, 1152, 1152),
    ("register_stream_e0m3_prime_direct", 2, 512, 1152, 1152),
    ("persistent_flip_panel", 2, 512, 3848, 2048),
    ("persistent_register_async", 2, 287, 5128, 4096),
    ("persistent_flip_paired208", 2, 512, 6144, 2048),
    ("persistent_flip_tail32", 1, 287, 4168, 4096),
])
def test_two_streams_share_only_weight_bank(engine, group, m, n, k):
    torch.manual_seed(531)
    bank = pack_weight(torch.randn(n, k, dtype=torch.bfloat16))
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    plans, graphs, expected = [], [], []
    for stream in streams:
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        p = produce_into(prepare_producer(x, fp8=False, fp4=True, fp4_sums=True))
        plan = prepare_gemm(p, bank, compute=ComputeConfig(engine), tuning=ThorTuningConfig(group))
        outputs = {}
        for bits in (2, 4, 6, 8):
            p.route.fill_(bits)
            outputs[bits] = gemm_into(plan).clone()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            gemm_into(plan)
        plans.append(plan)
        graphs.append(graph)
        expected.append(outputs)

    failed = [torch.zeros((), device="cuda", dtype=torch.bool) for _ in streams]
    for stream in streams:
        stream.wait_stream(torch.cuda.current_stream())
    for epoch in range(24):
        for i, stream in enumerate(streams):
            bits = 2 * (1 + (epoch + 2 * i) % 4)
            with torch.cuda.stream(stream):
                plans[i].route.fill_(bits)
                graphs[i].replay()
                failed[i].logical_or_((plans[i].out != expected[i][bits]).any())
    for stream in streams:
        torch.cuda.current_stream().wait_stream(stream)
    assert not any(error.item() for error in failed)

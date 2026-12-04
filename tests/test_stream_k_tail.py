import pytest
import torch

from emboquant import ComputeConfig, ThorTuningConfig, gemm_into, pack_weight, prepare_gemm
from emboquant.producer import prepare_producer, produce_into
from test_stream_replay import (
    check_guarded_replay,
    test_two_streams_share_only_weight_bank as check_concurrent_replay,
)


ENGINES = ("persistent_register_stream_k", "persistent_register_stream_k_compact")
SHAPE = (287, 4096, 4096)


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("engine", ENGINES)
def test_stream_k_protected_planes_and_output(engine, fused):
    check_guarded_replay(engine, 2, *SHAPE, fused=fused)


@pytest.mark.parametrize("engine", ENGINES)
def test_stream_k_two_stream_replay(engine):
    check_concurrent_replay(engine, 2, *SHAPE)


@pytest.mark.parametrize("engine,workspace_bytes", tuple(zip(ENGINES, (18 * 288 * 256 * 4, 14 * 288 * 256 * 2))))
def test_stream_k_workspace_bounds_and_reuse(engine, workspace_bytes):
    m, n, k = SHAPE
    bank = pack_weight(torch.zeros((n, k), dtype=torch.bfloat16))
    x = torch.zeros((m, k), device="cuda", dtype=torch.bfloat16)
    producer = produce_into(prepare_producer(x, fp4=True, fp4_sums=True, fp8=False))
    options = dict(compute=ComputeConfig(engine), tuning=ThorTuningConfig(2))
    plan = prepare_gemm(producer, bank, **options)
    assert plan.workspace.nbytes == workspace_bytes
    guarded = torch.full((workspace_bytes + 32,), 0xA5, device="cuda", dtype=torch.uint8)
    for scratch in (plan.workspace[:-1], guarded[1 : 1 + workspace_bytes]):
        with pytest.raises(ValueError, match="workspace"):
            prepare_gemm(producer, bank, workspace=scratch, **options)

    shared = guarded[16:-16]
    next_plan = prepare_gemm(producer, bank, workspace=shared, **options)
    assert next_plan.workspace.data_ptr() == shared.data_ptr()
    for bits in (8, 2, 6, 4):
        next_plan.route.fill_(bits)
        next_plan.out.fill_(float("nan"))
        gemm_into(next_plan)
        assert torch.all(next_plan.out == 0).item()
    assert (guarded[:16] == 0xA5).all().item()
    assert (guarded[-16:] == 0xA5).all().item()
    next_plan._args.workspace_bytes -= 1
    with pytest.raises(RuntimeError, match="CUDA error"):
        gemm_into(next_plan)
    next_plan._args.workspace_bytes += 1
    next_plan._args.workspace += 1
    with pytest.raises(RuntimeError, match="CUDA error"):
        gemm_into(next_plan)

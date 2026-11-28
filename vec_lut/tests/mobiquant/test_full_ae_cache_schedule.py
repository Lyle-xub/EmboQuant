"""Check actual residual reuse, cache writes, and per-layer packed prefix switches."""
import pytest
import torch

from gpu_vec_lut.mobiquant.full_ae_cache_schedule import LayerwiseSchedule
from gpu_vec_lut.mobiquant.packed import pack_mobislices
from gpu_vec_lut.mobiquant.persistent_pi05 import Op, Schedule
from gpu_vec_lut.mobiquant.reference import reference_mobislice_mm


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA NOT RUN')
@pytest.mark.parametrize('backend', ['staged', 'persistent'])
@torch.inference_mode()
def test_residual_refresh_reuse_and_disabled(backend):
    device = torch.device('cuda', torch.cuda.current_device())
    schedule = LayerwiseSchedule(device, 1, 1, None)
    hidden = torch.zeros_like(schedule.before)
    replacements = torch.empty_like(schedule.cache[0])
    for layer in range(18):
        replacements[layer].fill_(layer + 1)
        schedule.enter_block(0, layer, hidden)
        schedule.task(Op.COPY, (replacements[layer], hidden), hidden.numel(), 1)
        schedule.end_block(0, layer, hidden)
    schedule.freeze()
    run = getattr(schedule, backend)
    bits = [4, 8] * 9
    schedule.set_plan(bits)
    run()
    assert schedule.active_task_count == 18
    assert torch.count_nonzero(schedule.cache) == 0
    assert torch.all(hidden == 18)

    hidden.zero_()
    schedule.set_plan(bits, torch.zeros(1, 18, dtype=torch.bool))
    run()
    assert schedule.active_task_count == 54
    assert torch.all(schedule.cache == 1)
    hits = torch.arange(18).reshape(1, 18) % 2 == 1
    replacements[1::2].fill_(float('nan'))
    replacements[::2].fill_(16)
    schedule.set_plan(bits, hits)
    assert schedule.active_task_count == 36
    assert schedule.depths.tolist() == [2, 4] * 9 + [4]
    for start in (0, 5):
        hidden.fill_(start)
        run()
        assert torch.all(hidden == 17)
        assert torch.all(schedule.cache[0, 0] == 16 - start)
        assert torch.all(schedule.cache[0, 2::2] == -1)
        assert torch.all(schedule.cache[0, 1::2] == 1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA NOT RUN')
@pytest.mark.parametrize('backend', ['staged', 'persistent'])
@torch.inference_mode()
def test_runtime_prefix_depth_matches_packed_reference(backend):
    gen = torch.Generator().manual_seed(441)
    n, k, m = 5, 133, 7
    q = torch.randint(4, (4, m, k), dtype=torch.uint8, generator=gen)
    scales = torch.rand((4, m, 2), generator=gen)
    offsets = torch.randn((4, m, 2), generator=gen)
    packed = pack_mobislices(q, scales, offsets, bias=torch.randn(m, generator=gen)).to('cuda')
    x = torch.randn(n, k, generator=gen).cuda()
    out = torch.empty((n, m), device=x.device)
    depth = torch.tensor(2, device=x.device, dtype=torch.int32)
    schedule = Schedule(x.device, 1, definitions=(('PI05_LAYER_CACHE', 1),))
    schedule.task(Op.DIRECT, (x, packed.codes, packed.scales.transpose(1, 2).contiguous(),
                              packed.offsets.transpose(1, 2).contiguous(), packed.bias, None, out, depth),
                  n, k, m, 4, 0)
    schedule.freeze()
    for active in (2, 4, 2):
        depth.fill_(active)
        getattr(schedule, backend)()
        expected = reference_mobislice_mm(x, packed, fixed_slices=active)
        torch.testing.assert_close(out, expected, atol=1e-4, rtol=1e-4)

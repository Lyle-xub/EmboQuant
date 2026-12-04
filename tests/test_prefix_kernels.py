"""E0M3 primary/tail schedules for the compact π0.5 and CogACT prefixes."""

import pytest
import torch

from emboquant import ComputeConfig, ThorTuningConfig, gemm_into, pack_weight, prepare_gemm
from emboquant.producer import prepare_producer, produce_into
from guarded_planes import guarded_prefix
from test_centered import unpack_activation
from test_slice_math import unpack_plane


def umma_reference(plane, digits, scales, neg, activation, sums):
    """Model the rounded E4M3 SFB operands and BF16 affine-correction MMA."""
    centers = (2., 2.125, 2.03125, 2.25)
    if plane == 0:
        core = (digits - 1.5) * scales.to(torch.float8_e4m3fn).float()[..., None]
    else:
        residual_bits = 2 * (plane + 1) - 3
        hi = torch.div(digits, 2**residual_bits, rounding_mode="floor") - 4
        lo = digits.remainder(2**residual_bits)
        if plane == 3:
            lo = ((lo - 15.5) / 2).round().clamp(-7, 7)
        low_scale = (.25, .0625, .03125)[plane - 1]
        core = (hi * (scales * .5).to(torch.float8_e4m3fn).float()[..., None]
                + lo * (scales * low_scale).to(torch.float8_e4m3fn).float()[..., None])
    beta = (centers[plane] * scales + neg).bfloat16().float()
    return (activation @ core.flatten(1).T + sums @ beta.T).bfloat16().float()


@pytest.mark.parametrize("engine,m,n,k", [
    ("persistent_flip_streaming", 513, 2560, 2048),
    ("persistent_flip_streaming", 526, 32768, 2048),
    ("persistent_flip_rotated", 526, 32768, 2048),
    ("persistent_flip_rotated", 544, 2568, 2048),
    ("persistent_flip_paired208", 287, 22016, 4096),
])
def test_primary_and_tail_rows(engine, m, n, k):
    torch.manual_seed(833)
    bank = pack_weight(torch.randn(n, k, dtype=torch.bfloat16))
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    p = produce_into(prepare_producer(x, fp4=True, fp4_sums=True, fp8=False))
    activation = unpack_activation(p)[:, :k].cpu()
    y = torch.full((m * n + 16,), -7.0, device="cuda", dtype=torch.bfloat16)
    plan = prepare_gemm(p, bank, out=y[8:-8].view(m, n),
                        compute=ComputeConfig(engine), tuning=ThorTuningConfig(2))
    # Check all output channels when there are few tail rows. The deployed
    # gate/up matrices sample 128 channels distributed over the entire width.
    tile_count = n // 8 if n <= 4096 else 16
    tile_indices = torch.linspace(0, n // 8 - 1, tile_count, dtype=torch.float64).long().cuda()
    columns = (tile_indices[:, None] * 8 + torch.arange(8, device="cuda")).flatten()
    scales = bank.scales.index_select(0, columns).cpu().float()
    neg = bank.neg_sz.index_select(0, columns).cpu().float()
    sums = p.fp4_group_sums.cpu().bfloat16().float()
    digits = 0
    tail_start = 512 if m > 512 else 256
    for plane in range(4):
        digits = digits * 4 + unpack_plane(bank.planes[plane].index_select(0, tile_indices)).float()
        weights = ((digits + 0.5) * (scales / 4**plane)[..., None] + neg[..., None]).flatten(1)
        reference = activation @ weights.T
        rounding_reference = umma_reference(plane, digits, scales, neg, activation, sums)
        p.route.fill_(2 * (plane + 1))
        plan.out.fill_(float("nan"))
        with guarded_prefix(bank.planes, plane + 1) as active:
            plan._args.planes = active
            gemm_into(plan)
            observed = plan.out.index_select(1, columns).cpu().float()
        for region in (slice(0, tail_start), slice(tail_start, m)):
            error = (observed[region] - reference[region]).norm() / reference[region].norm()
            assert error.item() < .035, (m, n, plane, region, error)
            kernel_error = ((observed[region] - rounding_reference[region]).norm()
                            / rounding_reference[region].norm())
            assert kernel_error.item() < .003, (m, n, plane, region, kernel_error)
        assert torch.isfinite(plan.out).all()
        assert (y[:8] == -7).all() and (y[-8:] == -7).all()

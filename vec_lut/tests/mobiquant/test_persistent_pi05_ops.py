"""Non-projection task oracles for the packed Direct persistent PI0.5 AE."""
import pytest
import torch
from torch.nn import functional as F

from gpu_vec_lut.mobiquant.persistent_pi05 import Op, Schedule, float_bits


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA NOT RUN')


@pytest.mark.parametrize('resident', [False, True])
@torch.inference_mode()
def test_rotary_masked_gqa_tasks(resident):
    device = torch.device('cuda:0')
    rng = torch.Generator(device=device).manual_seed(314)
    n, h, kvh, d, p = 3, 4, 2, 36, 5
    scale = d**-0.5

    def activation(rows, heads):
        return torch.randn(rows, heads * d, generator=rng, device=device).bfloat16().float()

    q, k, v = activation(n, h), activation(n, kvh), activation(n, kvh)
    prefix_k, prefix_v = activation(p, kvh), activation(p, kvh)
    pad = torch.tensor([True, False, True, False, True], device=device)
    angles = torch.randn(n, d // 2, generator=rng, device=device)
    rope = torch.cat((angles.cos(), angles.sin()), dim=-1)
    rotated_q, rotated_k = torch.empty_like(q), torch.empty_like(k)
    scores = torch.empty(n, h, p + n, device=device)
    prob, out = torch.empty_like(scores), torch.empty_like(q)

    schedule = Schedule(device, 1)
    schedule.task(Op.ROPE, (q, rope, rotated_q), n, h, d, 1)
    schedule.task(Op.ROPE, (k, rope, rotated_k), n, kvh, d, 1)
    schedule.task(Op.SCORE, (rotated_q, rotated_k, prefix_k, scores, pad), n, h, kvh, d, p, float_bits(scale))
    schedule.task(Op.SOFTMAX, (scores, prob), n * h, p + n, 1)
    schedule.task(Op.AV, (prob, v, prefix_v, out), n, h, kvh, d, p, 1)
    schedule.freeze()
    (schedule.persistent if resident else schedule.staged)()

    def rotate(x, heads):
        left, right = x.reshape(n, heads, d).chunk(2, dim=-1)
        cos, sin = rope.unsqueeze(1).chunk(2, dim=-1)
        return torch.cat((left * cos - right * sin, right * cos + left * sin), dim=-1).bfloat16().float()

    expected_q, expected_k = rotate(q, h), rotate(k, kvh)
    torch.testing.assert_close(rotated_q.reshape(n, h, d), expected_q, rtol=0, atol=0)
    torch.testing.assert_close(rotated_k.reshape(n, kvh, d), expected_k, rtol=0, atol=0)
    full_k = torch.cat((prefix_k.reshape(p, kvh, d), expected_k), dim=0).transpose(0, 1)
    full_v = torch.cat((prefix_v, v), dim=0).reshape(p + n, kvh, d).transpose(0, 1)
    allowed = torch.cat((pad, torch.ones(n, device=device, dtype=torch.bool)))
    full_k = full_k.repeat_interleave(h // kvh, dim=0)
    full_v = full_v.repeat_interleave(h // kvh, dim=0)
    expected_score = expected_q.transpose(0, 1) @ full_k.transpose(-1, -2) * scale
    expected_score = expected_score.masked_fill(~allowed, torch.finfo(torch.float32).min)
    expected_prob = expected_score.softmax(dim=-1).bfloat16()
    expected_out = (expected_prob @ full_v.bfloat16()).transpose(0, 1).reshape(n, h * d).float()
    torch.testing.assert_close(scores, expected_score.transpose(0, 1), rtol=1e-5, atol=2e-6)
    torch.testing.assert_close(prob, expected_prob.transpose(0, 1).float(), rtol=8e-3, atol=1e-5)
    torch.testing.assert_close(out, expected_out, rtol=8e-3, atol=4e-3)
    assert not prob[..., ~allowed].any()


@pytest.mark.parametrize('resident', [False, True])
@torch.inference_mode()
def test_conditional_norm_and_update_tasks(resident):
    device = torch.device('cuda:0')
    rng = torch.Generator(device=device).manual_seed(317)
    n, k = 5, 137
    eps, dt = 1e-6, -0.1
    x = torch.randn(n, k, generator=rng, device=device).bfloat16().float()
    up = torch.randn(n, k, generator=rng, device=device).bfloat16().float()
    modulation = torch.randn(1, 3 * k, generator=rng, device=device)
    normed, product, residual, update = (torch.empty_like(x) for _ in range(4))
    step = torch.empty_like(x)

    schedule = Schedule(device, 1)
    schedule.task(Op.NORM, (x, modulation, normed), n, k, 1, float_bits(eps))
    schedule.task(Op.GELU, (normed, up, product), x.numel(), 1)
    schedule.task(Op.RESIDUAL, (x, product, modulation, residual), n, k, 1)
    schedule.task(Op.SILU, (residual, update), x.numel(), 0)
    schedule.task(Op.COPY, (x, step), x.numel(), 0)
    schedule.task(Op.EULER, (step, update, step), x.numel(), float_bits(dt))
    schedule.freeze()
    (schedule.persistent if resident else schedule.staged)()

    scale, shift, gate = modulation.chunk(3, dim=-1)
    expected_normed = (x * (x.square().mean(dim=-1, keepdim=True) + eps).rsqrt() * (1 + scale)
                       + shift).bfloat16().float()
    torch.testing.assert_close(normed, expected_normed, rtol=8e-3, atol=3e-3)
    # Compare each downstream task on its actual inputs to isolate the rounding
    # contract and distinguish accumulated error from a per-operation mismatch.
    expected_product = (F.gelu(normed.bfloat16(), approximate='tanh') * up.bfloat16()).float()
    torch.testing.assert_close(product, expected_product, rtol=8e-3, atol=2e-3)
    expected_residual = (x.bfloat16() + product.bfloat16() * gate.bfloat16()).float()
    torch.testing.assert_close(residual, expected_residual, rtol=0, atol=0)
    torch.testing.assert_close(update, F.silu(residual), rtol=1e-6, atol=2e-7)
    torch.testing.assert_close(step, x + dt * update, rtol=0, atol=0)

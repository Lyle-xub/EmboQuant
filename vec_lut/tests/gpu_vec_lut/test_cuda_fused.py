import pytest
import torch
from gpu_vec_lut import pack_weights, vec_lut_mm, direct_ternary_mm

SHAPES = [(1, 1, 1), (31, 3, 4), (32, 4, 5), (33, 5, 6), (65, 7, 7),
          (7, 63, 10), (3, 64, 17), (33, 67, 127), (32, 67, 1024), (7, 129, 1027)]


@pytest.mark.parametrize("g", [3, 4, 5])
@pytest.mark.parametrize("shape", SHAPES)
def test_fused(cuda, g, shape):
    n, m, k = shape
    torch.manual_seed(k)
    w = torch.randint(-1, 2, (m, k), device=cuda, dtype=torch.int8)
    p = pack_weights(w, g, torch.linspace(-1, 1, m, device=cuda))
    for integer in (True, False):
        x = torch.randint(-3, 4, (n, k), device=cuda).float() if integer else torch.randn(n, k, device=cuda)
        saved = x.clone(), p.data.clone()
        expected = (x @ w.float().T) * p.alpha
        y = vec_lut_mm(x, p)
        torch.testing.assert_close(y, expected, rtol=0 if integer else 1e-3, atol=0 if integer else 1e-3)
        torch.testing.assert_close(y, direct_ternary_mm(x, p), rtol=1e-3, atol=1e-3)
        assert y.is_contiguous() and y.dtype == torch.float32 and y.device == x.device
        assert torch.equal(x, saved[0]) and torch.equal(p.data, saved[1])
        assert torch.equal(vec_lut_mm(x, p), y)  # no stale table state


@pytest.mark.parametrize("pattern", ["zero_w", "zero_x", "ones", "neg", "alternating", "one_nonzero"])
def test_patterns(cuda, pattern):
    x = torch.arange(33 * 17, device=cuda).reshape(33, 17).float() % 7 - 3
    w = torch.ones(67, 17, device=cuda, dtype=torch.int8)
    if pattern == "zero_w": w.zero_()
    if pattern == "zero_x": x.zero_()
    if pattern == "neg": w.neg_()
    if pattern == "alternating": w[:, ::2] = -1
    if pattern == "one_nonzero":
        w.zero_()
        w[-1, -1] = -1
    torch.testing.assert_close(vec_lut_mm(x, pack_weights(w)), x @ w.float().T, rtol=0, atol=0)


def test_current_stream(cuda):
    stream = torch.cuda.Stream(device=cuda)
    with torch.cuda.stream(stream):
        x = torch.randn(33, 127, device=cuda)
        w = torch.randint(-1, 2, (67, 127), device=cuda, dtype=torch.int8)
        y = vec_lut_mm(x, pack_weights(w))
        expected = x @ w.float().T
        done = stream.record_event()
    torch.cuda.current_stream().wait_event(done)
    torch.testing.assert_close(y, expected, rtol=1e-3, atol=1e-3)

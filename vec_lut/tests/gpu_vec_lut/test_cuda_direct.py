import pytest
import torch
from gpu_vec_lut import pack_weights, direct_ternary_mm

SHAPES = [(1, 1, 1), (3, 13, 4), (7, 64, 5), (31, 67, 17),
          (32, 13, 127), (33, 67, 1024), (7, 129, 1027)]


@pytest.mark.cuda
@pytest.mark.parametrize("g", [3, 4, 5])
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("scaled", [False, True])
def test_direct(cuda, g, shape, scaled):
    n, m, k = shape
    torch.manual_seed(k + g)
    x = torch.randn(n, k, device=cuda)
    w = torch.randint(-1, 2, (m, k), device=cuda, dtype=torch.int8)
    a = torch.linspace(-1, 1, m, device=cuda) if scaled else None
    p = pack_weights(w, g, a)
    expected = x @ w.float().T
    if a is not None:
        expected *= a
    y = direct_ternary_mm(x, p)
    assert y.shape == (n, m) and y.is_contiguous()
    torch.testing.assert_close(y, expected, rtol=1e-3, atol=1e-3)

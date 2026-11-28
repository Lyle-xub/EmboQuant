import pytest
import torch
from gpu_vec_lut import (pack_weights, build_global_lut, lookup_global_lut, vec_lut_mm,
                         build_lut_reference, direct_ternary_mm)


@pytest.mark.parametrize("g", [3, 4, 5])
@pytest.mark.parametrize("shape", [(1, 1, 1), (7, 13, 17), (33, 67, 127)])
def test_every_entry(cuda, g, shape):
    n, m, k = shape
    torch.manual_seed(n + g)
    x = torch.randint(-3, 4, (n, k), device=cuda).float()
    w = torch.randint(-1, 2, (m, k), device=cuda, dtype=torch.int8)
    p = pack_weights(w, g, torch.linspace(-1, 1, m, device=cuda))
    lut = build_global_lut(x, g)
    torch.testing.assert_close(lut.cpu(), build_lut_reference(x.cpu(), g), rtol=0, atol=0)
    torch.testing.assert_close(lookup_global_lut(lut, p), direct_ternary_mm(x, p), rtol=0, atol=0)
    torch.testing.assert_close(vec_lut_mm(x, p, impl="global_lut"), (x @ w.float().T) * p.alpha, rtol=0, atol=0)


def test_capacity_and_shape(cuda):
    with pytest.raises(ValueError, match="max_bytes"):
        build_global_lut(torch.empty(32, 128, device=cuda), 5, max_bytes=1)
    p = pack_weights(torch.zeros(7, 5, device=cuda, dtype=torch.int8), 5)
    with pytest.raises(ValueError, match="L must"):
        lookup_global_lut(torch.zeros(1, 242, 7, device=cuda), p)

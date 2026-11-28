import pytest
import torch
from gpu_vec_lut import pack_weights, reference_matmul, build_lut_reference, lookup_reference


@pytest.mark.parametrize("g", [3, 4, 5])
@pytest.mark.parametrize("shape", [(1, 1, 1), (7, 13, 17), (33, 67, 127)])
@pytest.mark.parametrize("scaled", [False, True])
def test_reference(g, shape, scaled):
    n, m, k = shape
    torch.manual_seed(k)
    x = torch.randint(-3, 4, (n, k)).float()
    w = torch.randint(-1, 2, (m, k), dtype=torch.int8)
    alpha = torch.linspace(-1, 1, m) if scaled else None
    p = pack_weights(w, g, alpha)
    torch.testing.assert_close(lookup_reference(build_lut_reference(x, g), p),
                               reference_matmul(x, p), rtol=0, atol=0)


def test_cap():
    with pytest.raises(ValueError, match="max_bytes"):
        build_lut_reference(torch.zeros(32, 32), max_bytes=1)

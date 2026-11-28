from itertools import product
import pytest
import torch
from gpu_vec_lut import pack_weights, vec_lut_mm, direct_ternary_mm, FusedConfig


@pytest.mark.parametrize("g", [3, 4, 5])
@pytest.mark.parametrize("nt,mt,s", list(product([8, 16, 32, 64], [4, 8, 16, 32, 64, 128], [1, 2])))
def test_all_tiles(cuda, g, nt, mt, s):
    cfg = FusedConfig(nt, mt, s)
    try:
        cfg.validate(g, cuda)
    except ValueError as e:
        pytest.skip(str(e))
    torch.manual_seed(nt + mt + g)
    x = torch.randint(-2, 3, (nt + 1, 17), device=cuda).float()
    w = torch.randint(-1, 2, (mt + 1, 17), device=cuda, dtype=torch.int8)
    p = pack_weights(w, g)
    y = vec_lut_mm(x, p, impl="fused_tiled", config=cfg)
    torch.testing.assert_close(y, x @ w.float().T, rtol=0, atol=0)


@pytest.mark.parametrize("g", [3, 4, 5])
@pytest.mark.parametrize("impl", ["fused_tiled", "fused_s2", "fused_topo", "fused_staged", "fused_fp16lut"])
@pytest.mark.parametrize("shape", [(1, 3, 4), (33, 67, 127), (7, 129, 1027), (65, 128, 4096)])
def test_ablations(cuda, g, impl, shape):
    n, m, k = shape
    torch.manual_seed(k)
    x = torch.randn(n, k, device=cuda)
    w = torch.randint(-1, 2, (m, k), device=cuda, dtype=torch.int8)
    p = pack_weights(w, g, torch.linspace(-1, 1, m, device=cuda))
    y = vec_lut_mm(x, p, impl=impl)
    # Half table rounding is explicit; FP32 path keeps the original tolerance.
    atol = 0.06 if impl == "fused_fp16lut" else 1e-3
    torch.testing.assert_close(y, (x @ w.float().T) * p.alpha, rtol=1e-3, atol=atol)
    assert torch.equal(y, vec_lut_mm(x, p, impl=impl))


@pytest.mark.parametrize("g", [3, 4, 5])
@pytest.mark.parametrize("shape", [(1, 1, 1), (3, 13, 4), (7, 64, 5), (31, 67, 17),
                                  (32, 13, 127), (33, 67, 1024), (7, 129, 1027)])
def test_direct_tiled(cuda, g, shape):
    n, m, k = shape
    torch.manual_seed(k + g)
    x = torch.randn(n, k, device=cuda)
    w = torch.randint(-1, 2, (m, k), device=cuda, dtype=torch.int8)
    p = pack_weights(w, g, torch.linspace(-1, 1, m, device=cuda))
    torch.testing.assert_close(direct_ternary_mm(x, p, impl="direct_tiled"),
                               (x @ w.float().T) * p.alpha, rtol=1e-3, atol=1e-3)

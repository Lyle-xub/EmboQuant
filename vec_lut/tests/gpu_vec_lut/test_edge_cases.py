import pytest
import torch
from gpu_vec_lut import pack_weights, vec_lut_mm, PackedTernaryWeights


def test_interface_errors(cuda):
    p = pack_weights(torch.zeros(7, 5, device=cuda, dtype=torch.int8))
    for x in [torch.zeros(3, 5), torch.zeros(3, 4, device=cuda),
              torch.zeros(5, 3, device=cuda).T, torch.zeros(3, 5, device=cuda).half(),
              torch.zeros(0, 5, device=cuda), torch.zeros(3, 5, device=cuda, requires_grad=True)]:
        with pytest.raises((ValueError, TypeError)):
            vec_lut_mm(x, p)
    with pytest.raises(ValueError, match="alpha"):
        pack_weights(torch.zeros(7, 5, device=cuda, dtype=torch.int8), alpha=torch.ones(7))
    bad = PackedTernaryWeights(p.data, 5, 10, 7)
    with pytest.raises(ValueError, match="shape"):
        vec_lut_mm(torch.zeros(3, 10, device=cuda), bad)


def test_invalid_byte_is_safe(cuda):
    p = pack_weights(torch.zeros(7, 5, device=cuda, dtype=torch.int8))
    p.data.fill_(255)  # invalid caller mutation: no unsafe shared indexing
    assert torch.isnan(vec_lut_mm(torch.ones(3, 5, device=cuda), p)).all()
    with pytest.raises(ValueError, match="out of range"):
        p.validate()


def test_cross_device(cuda):
    if torch.cuda.device_count() < 2:
        pytest.skip("NOT RUN: two GPUs required for cross-device test")
    p = pack_weights(torch.zeros(7, 5, device="cuda:1", dtype=torch.int8))
    with pytest.raises(ValueError, match="same device"):
        vec_lut_mm(torch.zeros(3, 5, device=cuda), p)

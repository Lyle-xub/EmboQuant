import pytest
import torch
from gpu_vec_lut import pack_weights, unpack_ternary_reference, PackedTernaryWeights


@pytest.mark.parametrize("g", [3, 4, 5])
def test_exhaustive(g):
    codes = torch.arange(3**g)
    w = ((codes[:, None] // (3**torch.arange(g))) % 3 - 1).to(torch.int8)
    p = pack_weights(w, g)
    assert torch.equal(p.data[0], codes.to(torch.uint8))
    assert torch.equal(unpack_ternary_reference(p), w)


@pytest.mark.parametrize("g", [3, 4, 5])
@pytest.mark.parametrize("K", [1, 4, 5, 17, 127, 1027])
def test_roundtrip_tail(g, K):
    torch.manual_seed(K)
    w = torch.randint(-1, 2, (13, K), dtype=torch.int8)
    p = pack_weights(w, g)
    assert torch.equal(unpack_ternary_reference(p), w)
    if K % g:
        for j in range(K % g, g):
            assert torch.all((p.data[-1].long() // 3**j) % 3 == 1)


def test_known_code():
    assert pack_weights(torch.tensor([[-1, 0, 1, 1, -1]], dtype=torch.int8), 5).data.item() == 75


@pytest.mark.parametrize("w", [torch.zeros(2, 3), torch.zeros(0, 3, dtype=torch.int8),
    torch.zeros(3, dtype=torch.int8), torch.full((2, 3), 2, dtype=torch.int8),
    torch.full((2, 3), -2, dtype=torch.int8), torch.zeros(3, 4, dtype=torch.int8).T])
def test_bad_weights(w):
    with pytest.raises((ValueError, TypeError)):
        pack_weights(w)


def test_bad_metadata():
    with pytest.raises(ValueError, match="group_size"):
        pack_weights(torch.zeros(2, 3, dtype=torch.int8), 6)
    with pytest.raises(ValueError, match="out of range"):
        PackedTernaryWeights(torch.tensor([[255]], dtype=torch.uint8), 5, 5, 1).validate()

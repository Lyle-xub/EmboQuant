import pytest
import torch
from gpu_vec_lut.mobiquant.packed import pack_mobislices, unpack_mobislices

@pytest.mark.parametrize("g", [2,4])
def test_all_codes(g):
    idx = torch.arange(4**g)
    q = torch.stack([(idx >> (2*j)) & 3 for j in range(g)], -1).byte()[None].contiguous()
    s = torch.ones(1, 4**g, 1)
    p = pack_mobislices(q, s, -s, g)
    assert torch.equal(p.codes.flatten().long(), idx)
    assert torch.equal(unpack_mobislices(p), q)
    if g == 4: assert p.codes[0, 0, 228] == 228

@pytest.mark.parametrize("e", [1,2,3,4])
@pytest.mark.parametrize("g", [2,4])
@pytest.mark.parametrize("k", [1,7,129,257])
def test_tails(e,g,k):
    q = torch.randint(4,(e,17,k),dtype=torch.uint8)
    s = torch.ones(e,17,(k+127)//128)
    p = pack_mobislices(q,s,-s,g)
    assert p.codes.is_contiguous()
    assert torch.equal(unpack_mobislices(p.to('cpu')),q)
    if k%g: assert not (p.codes[:,-1] >> (2*(k%g))).any()

@pytest.mark.parametrize("g,qg", [(3,128),(5,128),(4,127),(2,0)])
def test_invalid_groups(g,qg):
    with pytest.raises(ValueError):
        pack_mobislices(torch.zeros(1,1,1,dtype=torch.uint8),torch.ones(1,1,1),torch.zeros(1,1,1),g,qg)

def test_known_228_and_bad_digits():
    q = torch.tensor([[[0,1,2,3]]],dtype=torch.uint8)
    s = torch.ones(1,1,1)
    assert pack_mobislices(q,s,s).codes.item() == 228
    q[0,0,0]=4
    with pytest.raises(ValueError,match="digits"): pack_mobislices(q,s,s)

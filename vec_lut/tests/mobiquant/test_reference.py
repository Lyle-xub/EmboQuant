import pytest
import torch
from gpu_vec_lut.mobiquant.packed import pack_mobislices
from gpu_vec_lut.mobiquant.reference import reference_mobislice_mm, lut_reference_mm

def sample(n=33,m=17,k=129,e=4,g=4,device='cpu',seed=31):
    gen=torch.Generator().manual_seed(seed)
    q=torch.randint(4,(e,m,k),generator=gen,dtype=torch.uint8)
    s=torch.rand(e,m,(k+127)//128,generator=gen)*.3+.02
    a=torch.randn(s.shape,generator=gen)*.2
    p=pack_mobislices(q,s,a,g,bias=torch.randn(m,generator=gen)).to(device)
    x=torch.randn(n,k,generator=gen).to(device)
    mask=torch.randint(2,(n,e),generator=gen,dtype=torch.bool).to(device)
    mask[:,0]=True
    return x,p,mask

@pytest.mark.parametrize("g",[2,4])
@pytest.mark.parametrize("shape",[(1,1,1),(3,3,4),(8,15,7),(31,16,128),(32,17,129),(33,3,256),(65,17,259)])
@pytest.mark.parametrize("e",[1,2,3,4])
def test_two_oracles(shape,e,g):
    x,p,mask=sample(*shape,e,g)
    y=reference_mobislice_mm(x,p,mask)
    torch.testing.assert_close(lut_reference_mm(x,p,mask),y,atol=1e-4,rtol=1e-4)
    torch.testing.assert_close(y.double(),reference_mobislice_mm(x,p,mask,dtype=torch.float64),atol=1e-4,rtol=1e-4)

@pytest.mark.parametrize("bits",range(8))
def test_independent_masks(bits):
    x,p,mask=sample(n=3)
    mask[:]=torch.tensor([True]+[bool(bits&(1<<i)) for i in range(3)])
    torch.testing.assert_close(lut_reference_mm(x,p,mask),reference_mobislice_mm(x,p,mask),atol=1e-4,rtol=1e-4)

def test_offset_and_bias_once():
    q=torch.zeros(4,1,129,dtype=torch.uint8)
    p=pack_mobislices(q,torch.ones(4,1,2),torch.ones(4,1,2)*2,bias=torch.tensor([3.]))
    x=torch.ones(1,129)
    assert reference_mobislice_mm(x,p).item()==129*2*4+3
    assert lut_reference_mm(x,p).item()==129*2*4+3

def test_invalid_inputs():
    x,p,mask=sample()
    mask[0,0]=False
    with pytest.raises(ValueError,match="Base"): reference_mobislice_mm(x,p,mask)
    with pytest.raises(TypeError): reference_mobislice_mm(x.half(),p)
    with pytest.raises(ValueError): reference_mobislice_mm(x[:0],p)
    with pytest.raises(ValueError): reference_mobislice_mm(x,p,fixed_slices=5)

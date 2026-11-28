import pytest
import torch
from gpu_vec_lut.mobiquant import PreparedAMV,reference_mobislice_mm
from .test_reference import sample
pytestmark=[pytest.mark.cuda,pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')]

@pytest.mark.parametrize('g',[2,4])
@pytest.mark.parametrize('nt',[8,16,32,64])
@pytest.mark.parametrize('mt',[4,8,16,32])
@pytest.mark.parametrize('warps',[4,8])
def test_tile_search(g,nt,mt,warps):
    x,p,mask=sample(n=65,m=35,k=257,g=g,device='cuda')
    fn=PreparedAMV(x,p,mask,impl='fused',n_tile=nt,m_tile=mt,warps=warps)
    torch.testing.assert_close(fn(x),reference_mobislice_mm(x,p,mask),atol=1e-4,rtol=1e-4)

@pytest.mark.parametrize('g',[2,4])
@pytest.mark.parametrize('nt',[8,32,64])
@pytest.mark.parametrize('builder',[0,1,2])
@pytest.mark.parametrize('unroll',[0,1])
def test_builder(g,nt,builder,unroll):
    x,p,mask=sample(n=33,m=17,k=129,g=g,device='cuda')
    fn=PreparedAMV(x,p,mask,impl='fused',n_tile=nt,m_tile=16,builder=builder,unroll=unroll)
    torch.testing.assert_close(fn(x),reference_mobislice_mm(x,p,mask),atol=1e-4,rtol=1e-4)

@pytest.mark.parametrize('g',[2,4])
@pytest.mark.parametrize('nt',[8,32,64])
@pytest.mark.parametrize('kt',[1,2,4,8])
@pytest.mark.parametrize('k',[1,129,257])
def test_factorized_group_batch(g,nt,kt,k):
    x,p,mask=sample(n=65,m=35,k=k,g=g,device='cuda')
    fn=PreparedAMV(x,p,mask,impl='fused',n_tile=nt,m_tile=32,builder=3,k_tile=kt,warps=8)
    counts=torch.empty(((x.shape[0]+nt-1)//nt,(p.M+31)//32),device='cuda',dtype=torch.uint32)
    actual=fn.kernel(fn.layout(x),counts=counts)
    torch.testing.assert_close(actual,reference_mobislice_mm(x,p,mask),atol=1e-4,rtol=1e-4)
    assert (counts.to(torch.int64)==p.T).all().item()

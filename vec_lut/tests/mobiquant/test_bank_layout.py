import pytest
import torch
from .test_reference import sample
from gpu_vec_lut.mobiquant import PreparedAMV,reference_mobislice_mm
pytestmark=[pytest.mark.cuda,pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')]

@pytest.mark.parametrize('g',[2,4])
@pytest.mark.parametrize('nt',[8,16,32,64])
@pytest.mark.parametrize('kt',[1,8])
def test_replicated_bank_layout(g,nt,kt):
    x,p,mask=sample(n=65,m=35,k=257,g=g,device='cuda')
    fn=PreparedAMV(x,p,mask,impl='fused',n_tile=nt,m_tile=32,warps=8,builder=3,k_tile=kt,bank_pad=1)
    torch.testing.assert_close(fn(x),reference_mobislice_mm(x,p,mask),atol=1e-4,rtol=1e-4)

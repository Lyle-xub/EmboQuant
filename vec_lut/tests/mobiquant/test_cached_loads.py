import pytest
import torch
from gpu_vec_lut.mobiquant import PreparedAMV,reference_mobislice_mm
from .test_reference import sample
pytestmark=[pytest.mark.cuda,pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')]

@pytest.mark.parametrize('g',[2,4])
@pytest.mark.parametrize('e',[1,2,3,4])
@pytest.mark.parametrize('kt',[1,8])
@pytest.mark.parametrize('opts',[(1,0,0),(1,1,0),(1,1,1)])
def test_cached_loads(g,e,kt,opts):
    x,p,mask=sample(n=33,m=35,k=129,e=e,g=g,device='cuda')
    fn=PreparedAMV(x,p,mask,impl='fused',n_tile=8,m_tile=32,warps=8,builder=3,k_tile=kt,
                   cache_mask=opts[0],prefetch=opts[1],unroll=opts[2])
    torch.testing.assert_close(fn(x),reference_mobislice_mm(x,p,mask),atol=1e-4,rtol=1e-4)

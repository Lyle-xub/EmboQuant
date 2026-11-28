import pytest
import torch
from gpu_vec_lut.mobiquant import PreparedAMV,reference_mobislice_mm
from .test_reference import sample
pytestmark=[pytest.mark.cuda,pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')]

@pytest.mark.parametrize('g',[2,4])
@pytest.mark.parametrize('e',[1,2,3,4])
@pytest.mark.parametrize('shape',[(1,1,1),(33,17,129),(65,129,259)])
@pytest.mark.parametrize('mt,unroll',[(8,1),(16,4),(64,8)])
def test_factorized(g,e,shape,mt,unroll):
    x,p,mask=sample(*shape,e=e,g=g,device='cuda')
    fn=PreparedAMV(x,p,mask,impl='global_factorized',m_tile=mt,unroll=unroll)
    expected=reference_mobislice_mm(x,p,mask)
    torch.testing.assert_close(fn(x),expected,atol=1e-4,rtol=1e-4)
    xt=fn.layout(x);table=fn.build_global(xt)
    torch.testing.assert_close(fn.kernel(xt,table),expected,atol=1e-4,rtol=1e-4)

def test_memory_cap():
    x,p,mask=sample(device='cuda')
    with pytest.raises(ValueError,match='memory cap'):
        PreparedAMV(x,p,mask,impl='global_factorized',global_limit_bytes=1)

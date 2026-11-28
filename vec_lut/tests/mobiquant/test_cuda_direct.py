import pytest
import torch
from gpu_vec_lut.mobiquant import PreparedAMV, reference_mobislice_mm
from .test_reference import sample
pytestmark=[pytest.mark.cuda,pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA unavailable")]

@pytest.mark.parametrize("impl",["direct_packed_naive","direct_packed_tiled","global_lut"])
@pytest.mark.parametrize("g",[2,4])
@pytest.mark.parametrize("shape",[(1,1,1),(3,15,7),(33,17,129),(65,35,257),(32,32,512)])
@pytest.mark.parametrize("e",[1,4])
def test_direct_global(impl,g,shape,e):
    x,p,mask=sample(*shape,e,g,device='cuda')
    fn=PreparedAMV(x,p,mask,impl=impl)
    actual=fn(x)
    torch.testing.assert_close(actual,reference_mobislice_mm(x,p,mask),atol=1e-4,rtol=1e-4)
    assert actual.is_contiguous()

def test_global_cap():
    x,p,mask=sample(device='cuda')
    with pytest.raises(ValueError,match="cap"): PreparedAMV(x,p,mask,impl='global_lut',global_limit_bytes=4)

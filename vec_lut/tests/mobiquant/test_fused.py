import pytest
import torch
from gpu_vec_lut.mobiquant import PreparedAMV,reference_mobislice_mm
from .test_reference import sample
pytestmark=[pytest.mark.cuda,pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA unavailable")]

@pytest.mark.parametrize("g",[2,4])
@pytest.mark.parametrize("fixed",[1,2,3,4])
@pytest.mark.parametrize("mt",[4,8,16])
@pytest.mark.parametrize("shape",[(1,1,1),(33,17,129),(65,35,257),(32,32,512)])
def test_fixed_and_build_count(g,fixed,mt,shape):
    x,p,_=sample(*shape,g=g,device='cuda')
    fn=PreparedAMV(x,p,fixed_slices=fixed,impl='fused',m_tile=mt)
    counts=torch.empty((shape[0]+31)//32,(p.M+mt-1)//mt,device='cuda',dtype=torch.uint32)
    y=fn.kernel(fn.layout(x),counts=counts)
    torch.testing.assert_close(y,reference_mobislice_mm(x,p,fixed_slices=fixed),atol=1e-4,rtol=1e-4)
    assert (counts.to(torch.int64)==p.T).all().item()

def test_stream_and_repeat():
    stream=torch.cuda.Stream()
    with torch.cuda.stream(stream):
        x,p,_=sample(device='cuda')
        fn=PreparedAMV(x,p,impl='fused')
        ref=reference_mobislice_mm(x,p)
        for _ in range(100): actual=fn(x)
        event=torch.cuda.Event();event.record()
    event.synchronize()
    torch.testing.assert_close(actual,ref,atol=1e-4,rtol=1e-4)

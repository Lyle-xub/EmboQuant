import importlib.util
import pytest
import torch
from gpu_vec_lut.mobiquant._ext import native_mobislice_mm
from gpu_vec_lut.mobiquant import reference_mobislice_mm
from .test_reference import sample
pytestmark=[pytest.mark.cuda,pytest.mark.skipif(not torch.cuda.is_available() or importlib.util.find_spec('gpu_vec_lut._amv_C') is None,reason='Native AMV extension unavailable; NVRTC tested separately')]

@pytest.mark.parametrize('g',[2,4])
@pytest.mark.parametrize('impl',['direct_packed_naive','direct_packed_tiled','global_lut','fused','qgroup_lut','qgroup_throughput','direct_packed_coalesced','qgroup_full'])
def test_native(g,impl):
    stream=torch.cuda.Stream()
    with torch.cuda.stream(stream):
        x,p,mask=sample(g=g,device='cuda')
        actual=native_mobislice_mm(x,p,mask,impl=impl)
        expected=reference_mobislice_mm(x,p,mask)
    stream.synchronize()
    torch.testing.assert_close(actual,expected,atol=1e-4,rtol=1e-4)

@pytest.mark.parametrize('g',[2,4])
@pytest.mark.parametrize('shape',[(1,1,1),(33,131,129),(65,257,259)])
@pytest.mark.parametrize('fixed',[None,1,4])
def test_native_throughput_tails(g,shape,fixed):
    x,p,mask=sample(*shape,g=g,device='cuda')
    if fixed is not None:mask=None
    actual=native_mobislice_mm(x,p,mask,fixed_slices=fixed,impl='qgroup_throughput')
    torch.testing.assert_close(actual,reference_mobislice_mm(x,p,mask,fixed_slices=fixed),atol=1e-4,rtol=1e-4)

@pytest.mark.parametrize('g',[2,4])
@pytest.mark.parametrize('shape',[(1,1,1),(33,131,129),(65,256,259)])
@pytest.mark.parametrize('fixed',[None,1,2,3,4])
def test_native_full(g,shape,fixed):
    x,p,mask=sample(*shape,g=g,device='cuda')
    if fixed is not None:mask=None
    actual=native_mobislice_mm(x,p,mask,fixed_slices=fixed,impl='qgroup_full')
    torch.testing.assert_close(actual,reference_mobislice_mm(x,p,mask,fixed_slices=fixed),atol=1e-4,rtol=1e-4)

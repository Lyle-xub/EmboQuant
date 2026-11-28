import importlib.util
import pytest,torch
from .test_reference import sample
from gpu_vec_lut.mobiquant._ext import native_mobislice_mm
from gpu_vec_lut.mobiquant import reference_mobislice_mm
pytestmark=pytest.mark.skipif(not torch.cuda.is_available() or importlib.util.find_spec('gpu_vec_lut._amv_C') is None,reason='Native unavailable')
@pytest.mark.parametrize('k',[1,127,129,257,897,1024,1153])
@pytest.mark.parametrize('impl',['qgroup_throughput','qgroup_full'])
@pytest.mark.parametrize('legacy',[False,True])
def test_native_split_cap(k,impl,legacy):
    x,p,mask=sample(3,33,k,g=4,device='cuda')
    y=native_mobislice_mm(x,p,mask,impl=impl,legacy_empty_splits=legacy)
    torch.testing.assert_close(y,reference_mobislice_mm(x,p,mask),atol=1e-4,rtol=1e-4)

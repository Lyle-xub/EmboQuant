import pytest
import torch
from gpu_vec_lut.mobiquant import (pack_mobislices,amv_lut_mm,direct_mobislice_mm,PreparedAMV,reference_mobislice_mm)
from .test_reference import sample

def test_explicit_cpu_error():
    x,p,_=sample(n=1,m=1,k=1)
    with pytest.raises(RuntimeError,match='CUDA unavailable'): amv_lut_mm(x,p)

@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')
@pytest.mark.parametrize('g',[2,4])
def test_offset_zero_digit_prefix_and_nonfinite(g):
    q=torch.zeros(4,17,129,dtype=torch.uint8)
    p=pack_mobislices(q,torch.ones(4,17,2),torch.ones(4,17,2)*2,g,bias=torch.ones(17)*3).to('cuda')
    x=torch.ones(33,129,device='cuda')
    for impl in ['fused','fused_optimized','direct_packed_naive','direct_packed_tiled','global_lut']:
        torch.testing.assert_close(PreparedAMV(x,p,impl=impl)(x),torch.full((33,17),1035.,device='cuda'),atol=0,rtol=0)
        for fixed in [1,2,3,4]:
            mask=torch.arange(4,device='cuda')[None,:].expand(33,-1)<fixed
            torch.testing.assert_close(PreparedAMV(x,p,mask,impl=impl)(x),PreparedAMV(x,p,fixed_slices=fixed,impl=impl)(x),atol=0,rtol=0)
    x[0,0]=float('nan')
    assert amv_lut_mm(x,p)[0].isnan().all()
    x[0,0]=float('inf')
    assert not amv_lut_mm(x,p)[0].isfinite().any()

@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')
def test_checked_mask_and_default():
    x,p,mask=sample(device='cuda')
    torch.testing.assert_close(amv_lut_mm(x,p,mask),reference_mobislice_mm(x,p,mask),atol=1e-4,rtol=1e-4)
    mask[0,0]=False
    for fn in [amv_lut_mm,direct_mobislice_mm]:
        with pytest.raises(ValueError,match='Base'):fn(x,p,mask)
    with pytest.raises(ValueError,match='contiguous'):amv_lut_mm(x.T.contiguous().T,p)

@pytest.mark.parametrize('qg',[4,16,128])
@pytest.mark.parametrize('g',[2,4])
@pytest.mark.parametrize('device',['cpu',pytest.param('cuda',marks=[pytest.mark.cuda,pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')])])
def test_small_quant_groups(qg,g,device):
    from gpu_vec_lut.mobiquant import lut_reference_mm
    torch.manual_seed(73)
    q=torch.randint(4,(4,17,129),dtype=torch.uint8)
    s=torch.rand(4,17,(129+qg-1)//qg)+.01
    p=pack_mobislices(q,s,-1.5*s,g,qg).to(device)
    x=torch.randn(33,129,device=device)
    mask=torch.rand(33,4,device=device)>.5;mask[:,0]=True
    ref=reference_mobislice_mm(x,p,mask)
    torch.testing.assert_close(lut_reference_mm(x,p,mask),ref,atol=1e-4,rtol=1e-4)
    if device=='cuda':
        for impl in ['fused','fused_optimized','direct_packed_naive','direct_packed_tiled','global_lut']:
            torch.testing.assert_close(PreparedAMV(x,p,mask,impl=impl)(x),ref,atol=1e-4,rtol=1e-4)

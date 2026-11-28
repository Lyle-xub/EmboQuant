import pytest
import torch
from gpu_vec_lut.mobiquant import PreparedAMV,reference_mobislice_mm,pack_mobislices
from .test_reference import sample
pytestmark=[pytest.mark.cuda,pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')]

@pytest.mark.parametrize('g',[2,4])
@pytest.mark.parametrize('e',[1,2,3,4])
@pytest.mark.parametrize('shape',[(1,1,1),(3,33,7),(33,65,129),(65,129,259)])
@pytest.mark.parametrize('mt,warps',[(32,1),(64,2),(32,4),(64,4),(128,8),(256,4)])
@pytest.mark.parametrize('stage',[0,1])
def test_qgroup(g,e,shape,mt,warps,stage):
    x,p,mask=sample(*shape,e=e,g=g,device='cuda')
    fn=PreparedAMV(x,p,mask,impl='qgroup_lut',m_tile=mt,warps=warps,stage_codes=stage)
    counts=torch.empty(((shape[0]+warps-1)//warps,(p.M+mt-1)//mt),device='cuda',dtype=torch.uint32)
    y=fn.kernel(fn.layout(x),counts=counts)
    torch.testing.assert_close(y,reference_mobislice_mm(x,p,mask),atol=1e-4,rtol=1e-4)
    assert (counts.to(torch.int64)==p.T).all().item()

@pytest.mark.parametrize('g',[2,4])
@pytest.mark.parametrize('qg',[4,16,128])
@pytest.mark.parametrize('unroll',[1,4,8,32])
def test_qgroup_offsets_masks(g,qg,unroll):
    k=129;n=8;m=35;b=(k+qg-1)//qg
    gen=torch.Generator().manual_seed(42)
    q=torch.randint(4,(4,m,k),generator=gen,dtype=torch.uint8)
    p=pack_mobislices(q,torch.rand(4,m,b,generator=gen)+.01,torch.randn(4,m,b,generator=gen),g,qg).to('cuda')
    mask=torch.tensor([[1]+[(bits>>j)&1 for j in range(3)] for bits in range(8)],dtype=torch.bool,device='cuda')
    x=torch.randn(n,k,generator=gen).cuda()
    y=PreparedAMV(x,p,mask,impl='qgroup_lut',unroll=unroll)(x)
    torch.testing.assert_close(y,reference_mobislice_mm(x,p,mask),atol=1e-4,rtol=1e-4)

@pytest.mark.parametrize('g',[2,4])
@pytest.mark.parametrize('layout',[1,2])
@pytest.mark.parametrize('m',[1,35,128,256])
@pytest.mark.parametrize('e',[1,4])
def test_channel_layout(g,layout,m,e):
    x,p,mask=sample(n=9,m=m,k=259,e=e,g=g,device='cuda')
    fn=PreparedAMV(x,p,mask,impl='qgroup_lut',m_tile=256,warps=8,unroll=4,channel_layout=layout)
    torch.testing.assert_close(fn(x),reference_mobislice_mm(x,p,mask),atol=1e-4,rtol=1e-4)

@pytest.mark.parametrize('g',[2,4])
@pytest.mark.parametrize('n,m,k',[(1,35,129),(33,1025,257)])
@pytest.mark.parametrize('fixed',[1,2,3,4])
def test_auto_fixed(g,n,m,k,fixed):
    from gpu_vec_lut.mobiquant import amv_lut_mm
    x,p,_=sample(n=n,m=m,k=k,g=g,device='cuda')
    y=amv_lut_mm(x,p,fixed_slices=fixed)
    torch.testing.assert_close(y,reference_mobislice_mm(x,p,fixed_slices=fixed),atol=1e-4,rtol=1e-4)

def test_legacy_config_preserved():
    x,p,mask=sample(device='cuda')
    fn=PreparedAMV(x,p,mask,impl='auto',n_tile=8,m_tile=16)
    assert fn.impl=='fused'
    torch.testing.assert_close(fn(x),reference_mobislice_mm(x,p,mask),atol=1e-4,rtol=1e-4)

def test_stream_repeat_dynamic_mask():
    stream=torch.cuda.Stream()
    with torch.cuda.stream(stream):
        x,p,mask=sample(n=9,m=35,k=129,device='cuda')
        fn=PreparedAMV(x,p,impl='auto');xt=fn.layout(x)
        expected=reference_mobislice_mm(x,p,mask)
        outputs=[fn.kernel(xt,_trusted_mask=mask) for _ in range(100)]
    stream.synchronize()
    for y in outputs:torch.testing.assert_close(y,expected,atol=1e-4,rtol=1e-4)

def test_nonfinite_propagation():
    x,p,_=sample(n=1,m=3,k=129,device='cuda')
    x[0,0]=float('nan')
    assert torch.isnan(PreparedAMV(x,p,impl='auto')(x)).all()

import pytest
import torch
from gpu_vec_lut.mobiquant import PreparedAMV,reference_mobislice_mm
from .test_reference import sample
pytestmark=[pytest.mark.cuda,pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')]

@pytest.mark.parametrize('g',[2,4])
@pytest.mark.parametrize('e',[1,2,3,4])
@pytest.mark.parametrize('shape',[(1,1,1),(9,35,129),(65,257,259)])
@pytest.mark.parametrize('mt,warps',[(32,1),(128,4),(256,8)])
def test_warp_private(g,e,shape,mt,warps):
    x,p,mask=sample(*shape,e=e,g=g,device='cuda')
    fn=PreparedAMV(x,p,mask,impl='qgroup_lut',m_tile=mt,warps=warps,unroll=4,warp_private=1)
    torch.testing.assert_close(fn(x),reference_mobislice_mm(x,p,mask),atol=1e-4,rtol=1e-4)

@pytest.mark.parametrize('g',[2,4])
@pytest.mark.parametrize('e',[1,2,3,4])
@pytest.mark.parametrize('shape',[(1,1,1),(9,35,129),(65,257,259)])
@pytest.mark.parametrize('mt,warps',[(32,1),(128,4),(256,8)])
def test_register_lut(g,e,shape,mt,warps):
    x,p,mask=sample(*shape,e=e,g=g,device='cuda')
    fn=PreparedAMV(x,p,mask,impl='warp_lut',m_tile=mt,warps=warps)
    torch.testing.assert_close(fn(x),reference_mobislice_mm(x,p,mask),atol=1e-4,rtol=1e-4)

@pytest.mark.parametrize('g',[2,4])
@pytest.mark.parametrize('rt',[2,4])
@pytest.mark.parametrize('e',[1,2,3,4])
@pytest.mark.parametrize('mt',[32,64,128])
def test_token_reuse(g,rt,e,mt):
    x,p,mask=sample(n=33,m=131,k=129,e=e,g=g,device='cuda')
    fn=PreparedAMV(x,p,mask,impl='warp_lut',m_tile=mt,warps=4,token_reuse=rt)
    torch.testing.assert_close(fn(x),reference_mobislice_mm(x,p,mask),atol=1e-4,rtol=1e-4)

@pytest.mark.parametrize('g',[2,4])
@pytest.mark.parametrize('k',[1,129,259])
@pytest.mark.parametrize('mt',[32,128,256])
@pytest.mark.parametrize('unroll',[1,4])
def test_lookahead(g,k,mt,unroll):
    x,p,mask=sample(n=33,m=131,k=k,g=g,device='cuda')
    fn=PreparedAMV(x,p,mask,impl='qgroup_lut',m_tile=mt,warps=8,unroll=unroll,lookahead=1)
    torch.testing.assert_close(fn(x),reference_mobislice_mm(x,p,mask),atol=1e-4,rtol=1e-4)

@pytest.mark.parametrize('g',[2,4])
@pytest.mark.parametrize('rt',[1,2,4])
@pytest.mark.parametrize('e',[1,2,3,4])
@pytest.mark.parametrize('shape',[(1,1,1),(33,131,129),(65,257,259)])
def test_shared_token_reuse(g,rt,e,shape):
    x,p,mask=sample(*shape,e=e,g=g,device='cuda')
    fn=PreparedAMV(x,p,mask,impl='reuse_lut',m_tile=128,warps=4,token_reuse=rt)
    torch.testing.assert_close(fn(x),reference_mobislice_mm(x,p,mask),atol=1e-4,rtol=1e-4)

@pytest.mark.parametrize('g',[2,4])
@pytest.mark.parametrize('cache_load',[0,1,2,3])
@pytest.mark.parametrize('swizzle',[0,1])
@pytest.mark.parametrize('shape',[(1,1,1),(33,131,129),(65,257,259)])
def test_cache_policy(g,cache_load,swizzle,shape):
    x,p,mask=sample(*shape,g=g,device='cuda')
    fn=PreparedAMV(x,p,mask,impl='qgroup_lut',m_tile=128,warps=4,unroll=4,cache_load=cache_load,swizzle=swizzle)
    counts=torch.empty(((shape[0]+3)//4,(p.M+127)//128),device='cuda',dtype=torch.uint32)
    torch.testing.assert_close(fn.kernel(fn.layout(x),counts=counts),reference_mobislice_mm(x,p,mask),atol=1e-4,rtol=1e-4)
    assert (counts.to(torch.int64)==p.T).all().item()

@pytest.mark.parametrize('g',[2,4])
@pytest.mark.parametrize('carveout',[-1,0,25,50,75,100])
@pytest.mark.parametrize('shape',[(1,1,1),(33,131,129),(65,257,259)])
def test_metadata_carveout(g,carveout,shape):
    x,p,mask=sample(*shape,g=g,device='cuda')
    for impl in ['qgroup_lut','direct_packed_tiled','direct_packed_naive']:
        cfg=dict(m_tile=128,warps=4,unroll=4,carveout=carveout) if impl=='qgroup_lut' else {}
        fn=PreparedAMV(x,p,mask,impl=impl,metadata_layout=1,**cfg)
        assert fn.p.codes.data_ptr()==p.codes.data_ptr()
        torch.testing.assert_close(fn(x),reference_mobislice_mm(x,p,mask),atol=1e-4,rtol=1e-4)

@pytest.mark.parametrize('g',[2,4])
@pytest.mark.parametrize('split_k',[2,4,8,16])
@pytest.mark.parametrize('shape',[(1,1,1),(33,131,129),(65,257,259)])
@pytest.mark.parametrize('fixed',[None,1,4])
def test_split_k(g,split_k,shape,fixed):
    x,p,mask=sample(*shape,g=g,device='cuda')
    if fixed is not None:mask=None
    fn=PreparedAMV(x,p,mask,fixed_slices=fixed,impl='qgroup_lut',m_tile=128,warps=8,unroll=4,split_k=split_k)
    counts=torch.empty((split_k,(shape[0]+7)//8,(p.M+127)//128),device='cuda',dtype=torch.uint32)
    torch.testing.assert_close(fn.kernel(fn.layout(x),counts=counts),reference_mobislice_mm(x,p,mask,fixed_slices=fixed),atol=1e-4,rtol=1e-4)
    assert (counts.to(torch.int64).sum(0)==p.T).all().item()

@pytest.mark.parametrize('g',[2,4])
@pytest.mark.parametrize('code_batch',[1,2,4,8])
@pytest.mark.parametrize('slice_sync',[0,1])
@pytest.mark.parametrize('shape',[(1,1,1),(33,131,129),(65,257,259)])
def test_batch_sync(g,code_batch,slice_sync,shape):
    x,p,mask=sample(*shape,g=g,device='cuda')
    fn=PreparedAMV(x,p,mask,impl='qgroup_lut',m_tile=128,warps=8,unroll=4,code_batch=code_batch,slice_sync=slice_sync)
    torch.testing.assert_close(fn(x),reference_mobislice_mm(x,p,mask),atol=1e-4,rtol=1e-4)

@pytest.mark.parametrize('g',[2,4])
def test_throughput_stream_independent_masks(g):
    stream=torch.cuda.Stream()
    with torch.cuda.stream(stream):
        x,p,mask=sample(n=65,m=1031,k=259,g=g,device='cuda')
        bits=torch.arange(65,device='cuda')%8
        for e in range(1,4):mask[:,e]=((bits>>(e-1))&1).bool()
        fn=PreparedAMV(x,p,impl='auto');xt=fn.layout(x)
        expected=reference_mobislice_mm(x,p,mask)
        outputs=[fn.kernel(xt,_trusted_mask=mask) for _ in range(20)]
        assert fn.p.codes.data_ptr()==p.codes.data_ptr() and fn.metadata_layout==1
    stream.synchronize()
    for y in outputs:torch.testing.assert_close(y,expected,atol=1e-4,rtol=1e-4)

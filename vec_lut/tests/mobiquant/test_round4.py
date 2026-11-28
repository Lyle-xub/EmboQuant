import pytest
import torch
from gpu_vec_lut.mobiquant import PreparedAMV,reference_mobislice_mm
from .test_reference import sample
pytestmark=[pytest.mark.cuda,pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')]

@pytest.mark.parametrize('g',[2,4])
@pytest.mark.parametrize('e',[1,2,3,4])
@pytest.mark.parametrize('shape',[(1,1,1),(9,36,7),(33,131,129),(65,256,259)])
@pytest.mark.parametrize('extra',[dict(warp_private=1),dict(warp_private=1,shuffle_build=1),dict(channel_layout=2),dict(channel_layout=2,warp_private=1)])
def test_candidate(g,e,shape,extra):
    x,p,mask=sample(*shape,e=e,g=g,device='cuda')
    fn=PreparedAMV(x,p,mask,impl='qgroup_lut',m_tile=256,warps=8,unroll=4,code_batch=2,metadata_layout=1,split_k=8,**extra)
    counts=torch.empty((8,(shape[0]+7)//8,(p.M+255)//256),device='cuda',dtype=torch.uint32)
    assert fn.p.codes.data_ptr()==p.codes.data_ptr()
    y=fn.kernel(fn.layout(x),counts=counts)
    torch.testing.assert_close(y,reference_mobislice_mm(x,p,mask),atol=1e-4,rtol=1e-4)
    assert (counts.to(torch.int64).sum(0)==p.T).all().item()

@pytest.mark.parametrize('g',[2,4])
def test_frozen_v07(g):
    from gpu_vec_lut.mobiquant.config import throughput_preset
    x,p,mask=sample(n=65,m=1031,k=259,g=g,device='cuda')
    old=PreparedAMV(x,p,mask,impl='v07')
    cfg=throughput_preset(65,1031,259,g,128)
    current=PreparedAMV(x,p,mask,impl='qgroup_lut',**cfg)
    assert old.impl=='qgroup_v07'
    torch.testing.assert_close(old(x),current(x),atol=0,rtol=0)

@pytest.mark.parametrize('g',[2,4])
@pytest.mark.parametrize('tile',[1,4,8])
@pytest.mark.parametrize('layout',[0,2])
@pytest.mark.parametrize('shape',[(1,1,1),(9,36,7),(33,131,129),(65,256,259)])
def test_full_table(g,tile,layout,shape):
    x,p,mask=sample(*shape,g=g,device='cuda')
    fn=PreparedAMV(x,p,mask,impl='qgroup_full',m_tile=128,warps=4,lut_tile=tile,channel_layout=layout,metadata_layout=1,split_k=8)
    torch.testing.assert_close(fn(x),reference_mobislice_mm(x,p,mask),atol=1e-4,rtol=1e-4)

@pytest.mark.parametrize('g',[2,4])
@pytest.mark.parametrize('rt',[2,4])
@pytest.mark.parametrize('e',[1,2,3,4])
@pytest.mark.parametrize('shape',[(1,1,1),(9,36,7),(33,131,129),(65,256,259)])
def test_vector_tokens(g,rt,e,shape):
    x,p,mask=sample(*shape,e=e,g=g,device='cuda')
    fn=PreparedAMV(x,p,mask,impl='qgroup_pair',m_tile=128,warps=4,token_reuse=rt,code_batch=2,metadata_layout=1,split_k=8)
    counts=torch.empty((8,(shape[0]+fn.nt-1)//fn.nt,(p.M+127)//128),device='cuda',dtype=torch.uint32)
    assert fn.p.codes.data_ptr()==p.codes.data_ptr()
    torch.testing.assert_close(fn.kernel(fn.layout(x),counts=counts),reference_mobislice_mm(x,p,mask),atol=1e-4,rtol=1e-4)
    assert (counts.to(torch.int64).sum(0)==p.T).all().item()

@pytest.mark.parametrize('g',[2,4])
@pytest.mark.parametrize('fixed',[1,2,3,4,None])
@pytest.mark.parametrize('shape',[(9,36,7),(33,131,129),(65,512,259)])
def test_full_specialization(g,fixed,shape):
    x,p,mask=sample(*shape,g=g,device='cuda')
    if fixed is not None:mask=None
    fn=PreparedAMV(x,p,mask,fixed_slices=fixed,impl='qgroup_full',m_tile=512,warps=4,lut_tile=1,channel_layout=2,metadata_layout=1,split_k=8,specialize=1)
    torch.testing.assert_close(fn(x),reference_mobislice_mm(x,p,mask,fixed_slices=fixed),atol=1e-4,rtol=1e-4)

@pytest.mark.parametrize('g',[2,4])
@pytest.mark.parametrize('hybrid',[1,2])
@pytest.mark.parametrize('qg',[4,16,128])
def test_hybrid_independent_masks(g,hybrid,qg):
    from gpu_vec_lut.mobiquant import pack_mobislices
    gen=torch.Generator().manual_seed(20261021)
    n,m,k=17,131,259;b=(k+qg-1)//qg
    p=pack_mobislices(torch.randint(4,(4,m,k),generator=gen,dtype=torch.uint8),torch.rand(4,m,b,generator=gen),torch.randn(4,m,b,generator=gen),g,qg).to('cuda')
    x=torch.randn(n,k,generator=gen).cuda()
    mask=torch.tensor([[True]+[bool((i%8)>>e&1) for e in range(3)] for i in range(n)],device='cuda')
    fn=PreparedAMV(x,p,mask,impl='qgroup_full',m_tile=256,warps=2,lut_tile=1,channel_layout=2,metadata_layout=1,split_k=8,specialize=1,hybrid=hybrid)
    torch.testing.assert_close(fn(x),reference_mobislice_mm(x,p,mask),atol=1e-4,rtol=1e-4)

def test_full_dynamic_mask_stream_graph():
    stream=torch.cuda.Stream()
    with torch.cuda.stream(stream):
        x,p,mask=sample(n=33,m=2048,k=2051,g=4,device='cuda')
        fn=PreparedAMV(x,p,impl='auto');assert fn.impl=='qgroup_full'
        xt=fn.layout(x)
        for _ in range(3):fn.kernel(xt,_trusted_mask=mask)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):y=fn.kernel(xt,_trusted_mask=mask)
        for bits in [0,2,4,5,7,1,6,3]:
            for e in range(1,4):mask[:,e]=bool(bits>>(e-1)&1)
            graph.replay()
            expected=reference_mobislice_mm(x,p,mask)
            torch.testing.assert_close(y,expected,atol=1e-3,rtol=1e-3)
    stream.synchronize()

def test_small_n_single_slice_guard():
    from gpu_vec_lut.mobiquant.config import full_table_preset
    assert full_table_preset(32,2048,2048,4,128,1) is None
    assert full_table_preset(32,2048,2048,4,128,4) is not None
    assert full_table_preset(128,4096,4096,4,128,1) is not None
    x,p,_=sample(n=32,m=2048,k=2048,g=4,device='cuda')
    fn=PreparedAMV(x,p,impl='auto',fixed_slices=1)
    assert fn.impl=='qgroup_lut'
    torch.testing.assert_close(fn(x),reference_mobislice_mm(x,p,fixed_slices=1),atol=1e-3,rtol=1e-3)

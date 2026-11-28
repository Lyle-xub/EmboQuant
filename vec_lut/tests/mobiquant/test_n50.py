import pytest
import torch
from gpu_vec_lut.mobiquant import pack_mobislices,reference_mobislice_mm
from gpu_vec_lut.mobiquant.n50_backend import binary8_pack,PreparedN50AMV
from gpu_vec_lut.mobiquant.n50_backend import PreparedN50W8
from gpu_vec_lut.mobiquant.exporter import synthetic_official_layer,export_official_layer
from gpu_vec_lut.mobiquant.official_structured import OfficialStructuredWeights,official_fp64_oracle

@pytest.mark.parametrize('k',[1,7,8,9,127,128,129,259])
def test_binary8_roundtrip(k):
    torch.manual_seed(k);q=torch.randint(4,(4,17,k),dtype=torch.uint8)
    s=torch.ones(4,17,(k+127)//128);p=pack_mobislices(q,s,-s)
    w=binary8_pack(p).long()
    u=torch.stack([((w>>j)&1)+2*((w>>(8+j))&1) for j in range(8)],-1)
    u=u.permute(0,2,1,3).reshape(4,17,-1)
    assert torch.equal(u[:,:,:k],q.long())
    assert not u[:,:,k:].any()

def test_binary8_all_words():
    w=torch.arange(65536).reshape(1,65536,1)
    q=torch.cat([(((w>>j)&1)+2*((w>>(8+j))&1)) for j in range(8)],2).to(torch.uint8)
    s=torch.ones(1,65536,1);p=pack_mobislices(q,s,s*0)
    assert torch.equal(binary8_pack(p).long().transpose(1,2),w)

@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')
@pytest.mark.parametrize('e',[1,2,3,4])
@pytest.mark.parametrize('bias',[False,True])
def test_binary8_fixed(e,bias):
    torch.manual_seed(e);q=torch.randint(4,(e,17,131),dtype=torch.uint8)
    s=torch.rand(e,17,2)+.1;p=pack_mobislices(q,s,-.3*s,bias=torch.randn(17) if bias else None).to('cuda')
    x=torch.randn(7,131,device='cuda')
    for fixed in range(1,e+1):
        f=PreparedN50AMV(x,p,fixed_slices=fixed,split_k=16)
        torch.testing.assert_close(f(x),reference_mobislice_mm(x,p,fixed_slices=fixed),atol=1e-4,rtol=1e-4)

@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')
@pytest.mark.parametrize('n,m,k',[(1,1,1),(3,37,7),(8,65,129),(17,131,259),(50,257,1025)])
@pytest.mark.parametrize('rt,mt,w,sk,builder',[(1,32,1,1,0),(1,128,2,8,1),(2,64,2,4,0),(4,32,2,16,1)])
def test_binary8_cuda(n,m,k,rt,mt,w,sk,builder):
    torch.manual_seed(123);torch.backends.cuda.matmul.allow_tf32=False
    q=torch.randint(4,(4,m,k),dtype=torch.uint8);s=torch.rand(4,m,(k+127)//128)*.2+.01;a=torch.randn_like(s)*s
    p=pack_mobislices(q,s,a,bias=torch.randn(m)*.01).to('cuda');x=torch.randn(n,k,device='cuda')
    mask=torch.tensor([[True]+[bool(i&(1<<e)) for e in range(3)] for i in range(n)],device='cuda')
    f=PreparedN50AMV(x,p,mask,token_reuse=rt,m_tile=mt,warps=w,split_k=sk,builder=builder)
    torch.testing.assert_close(f(x),reference_mobislice_mm(x,p,mask),atol=1e-4,rtol=1e-4)
    assert f.splits<=p.B

@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')
@pytest.mark.parametrize('builder',[0,1])
def test_binary8_graph_stream_and_fp64(builder):
    torch.manual_seed(52);torch.backends.cuda.matmul.allow_tf32=False
    n,m,k=8,17,259;q=torch.randint(4,(4,m,k),dtype=torch.uint8)
    s=torch.rand(4,m,(k+127)//128)*.1+.01;a=torch.randn_like(s)*s;bias=torch.randn(m)*.01
    p=pack_mobislices(q,s,a,bias=bias).to('cuda');x=torch.randn(n,k,device='cuda')
    mask=torch.tensor([[True]+[bool(i&(1<<e)) for e in range(3)] for i in range(n)],device='cuda')
    def oracle():
        # Independent scalar digit reconstruction with CPU FP64; no packed decode.
        b=torch.arange(k)//128;ww=s.double()[:,:,b]*q.double()+a.double()[:,:,b]
        v=torch.einsum('nk,emk->nem',x.cpu().double(),ww)
        return (v*mask.cpu()[:,:,None]).sum(1)+bias.double()
    f=PreparedN50AMV(x,p,mask,builder=builder,token_reuse=2,m_tile=64);f(x)
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):y=f(x)
    torch.cuda.current_stream().wait_stream(stream)
    torch.testing.assert_close(y.cpu().double(),oracle(),atol=1e-4,rtol=1e-4)
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=stream):out=f(x)
    for _ in range(2):
        mask[:,1:].logical_not_();g.replay();torch.cuda.synchronize()
        torch.testing.assert_close(out.cpu().double(),oracle(),atol=1e-4,rtol=1e-4)
    old=torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64);assert f(x).dtype==torch.float32
    finally:torch.set_default_dtype(old)

@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')
@pytest.mark.parametrize('r,batch',[(1,1),(2,1),(4,1),(2,2),(2,4),(2,8),(4,4)])
@pytest.mark.parametrize('n,m,k',[(1,1,128),(8,37,256),(17,65,512),(50,129,1024)])
def test_n50_w8(r,batch,n,m,k):
    torch.manual_seed(12);torch.backends.cuda.matmul.allow_tf32=False
    ex=export_official_layer(synthetic_official_layer(k=k,m=m,bias=True))
    w=OfficialStructuredWeights.from_export(ex,'cuda');x=torch.randn(n,k,device='cuda')
    mask=torch.tensor([[True]+[bool(i&(1<<e)) for e in range(3)] for i in range(n)],device='cuda')
    f=PreparedN50W8(x,w,mask,token_reuse=r,code_batch=batch,split_k=16)
    ref=official_fp64_oracle(x,ex.q,ex.scales[0],ex.official_z0,mask,ex.bias)
    torch.testing.assert_close(f(x).cpu().double(),ref,atol=1e-4,rtol=1e-4)
    with pytest.raises(ValueError):PreparedN50W8(x,w.packed,mask)
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):f(x)
    torch.cuda.current_stream().wait_stream(stream)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):y=f(x)
    mask[:,1:].logical_not_();graph.replay();torch.cuda.synchronize()
    ref=official_fp64_oracle(x,ex.q,ex.scales[0],ex.official_z0,mask,ex.bias)
    torch.testing.assert_close(y.cpu().double(),ref,atol=1e-4,rtol=1e-4)

@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')
def test_n50_routed_wrapper():
    from gpu_vec_lut.mobiquant import RoutedN50W8,OfficialRouterAdapter
    layer=synthetic_official_layer(k=128,m=17,bias=True)
    ex=export_official_layer(layer);w=OfficialStructuredWeights.from_export(ex,'cuda')
    gate=layer.Mask_Router.cuda().eval();gate.global_threshold=0.
    router=OfficialRouterAdapter(gate);x=torch.randn(8,128,device='cuda')
    f=RoutedN50W8(x,w,router,token_reuse=4,code_batch=2,split_k=16)
    scores,mask=router.scores_and_mask(x)
    assert torch.equal(mask[:,1:],scores>=0.)
    torch.testing.assert_close(f(x),reference_mobislice_mm(x,w.packed,mask),atol=1e-4,rtol=1e-4)
    with pytest.raises(ValueError):RoutedN50W8(x,w,router,fixed_slices=1)
    with pytest.raises(TypeError):RoutedN50W8(x,w,lambda x:mask)

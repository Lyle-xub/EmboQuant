import pytest
import torch
from gpu_vec_lut.mobiquant import pack_mobislices,reference_mobislice_mm
from gpu_vec_lut.mobiquant.review_backend import PreparedReviewAMV
from gpu_vec_lut.mobiquant.exporter import synthetic_official_layer,export_official_layer
from gpu_vec_lut.mobiquant.official_structured import OfficialStructuredWeights,official_fp64_oracle
pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')

@pytest.mark.parametrize('g',[2,4])
@pytest.mark.parametrize('n,m,k',[(1,1,1),(2,37,127),(8,65,129),(17,259,513),(33,129,1025)])
@pytest.mark.parametrize('warps,mt,sk',[(1,32,1),(2,128,8),(4,64,4)])
@pytest.mark.parametrize('kind',['byte','code_word32'])
def test_review_independent_affine(g,n,m,k,warps,mt,sk,kind):
    torch.manual_seed(7);torch.backends.cuda.matmul.allow_tf32=False
    q=torch.randint(4,(4,m,k),dtype=torch.uint8);s=torch.rand(4,m,(k+127)//128)*.1+.01;a=torch.randn_like(s)*s
    p=pack_mobislices(q,s,a,g,bias=torch.randn(m)*.01).to('cuda');x=torch.randn(n,k,device='cuda')
    mask=torch.tensor([[True]+[bool(i&(1<<e)) for e in range(3)] for i in range(n)],device='cuda')
    f=PreparedReviewAMV(x,p,mask,kind=kind,warps=warps,m_tile=mt,split_k=sk)
    ref=reference_mobislice_mm(x,p,mask)
    torch.testing.assert_close(f(x),ref,atol=1e-4,rtol=1e-4)
    assert f.splits<=p.B
    with pytest.raises(ValueError):PreparedReviewAMV(x,p,mask,kind='w8')

@pytest.mark.parametrize('kind',['s0z0','w8'])
@pytest.mark.parametrize('k,m',[(128,7),(256,65),(512,129),(2048,257)])
def test_official_cpu_double(kind,k,m):
    ex=export_official_layer(synthetic_official_layer(k=k,m=m,bias=True))
    w=OfficialStructuredWeights.from_export(ex,'cuda')
    mask=torch.tensor([[True]+[bool(i&(1<<e)) for e in range(3)] for i in range(8)],device='cuda')
    x=torch.randn(8,k,device='cuda');x[0]=0
    ref=official_fp64_oracle(x,ex.q,ex.scales[0],ex.official_z0,mask,ex.bias)
    f=PreparedReviewAMV(x,w,mask,kind=kind,warps=1)
    torch.testing.assert_close(f(x).cpu().double(),ref,atol=1e-4,rtol=1e-4)
    f(x);stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):f(x)
    torch.cuda.current_stream().wait_stream(stream)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):out=f(x)
    graph.replay();torch.cuda.synchronize()
    torch.testing.assert_close(out.cpu().double(),ref,atol=1e-4,rtol=1e-4)
    mask[:,1:].logical_not_()
    graph.replay();torch.cuda.synchronize()
    changed=official_fp64_oracle(x,ex.q,ex.scales[0],ex.official_z0,mask,ex.bias)
    torch.testing.assert_close(out.cpu().double(),changed,atol=1e-4,rtol=1e-4)
    old=torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        result=f(x)
        assert result.dtype==torch.float32
        torch.testing.assert_close(result.cpu().double(),changed,atol=1e-4,rtol=1e-4)
    finally:torch.set_default_dtype(old)

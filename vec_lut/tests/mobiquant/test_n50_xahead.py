import pytest,torch
from gpu_vec_lut.mobiquant.n50_xahead import PreparedXAhead
from gpu_vec_lut.mobiquant.n50_fast import PreparedBinary8V2
from gpu_vec_lut.mobiquant.exporter import synthetic_official_layer,export_official_layer
from gpu_vec_lut.mobiquant.official_structured import OfficialStructuredWeights
from gpu_vec_lut.mobiquant.chunk_oracle import chunk_fp64_oracle
from gpu_vec_lut.mobiquant import pack_mobislices
pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA NOT RUN')

@pytest.mark.parametrize('n,m,k',[(1,1,1),(50,33,9),(50,129,127),(50,33,129),(50,17,1024),(50,17,4096)])
def test_tails(n,m,k):
    torch.manual_seed(307)
    q=torch.randint(4,(4,m,k),dtype=torch.uint8);s=torch.rand(4,m,(k+127)//128)*.1;a=torch.randn_like(s)*.03;bias=torch.randn(m)*.01
    x=torch.randn(n,k,device='cuda');p=pack_mobislices(q,s,a,bias=bias).to('cuda')
    cfg=dict(warps=4,m_tile=64,token_reuse=2,split_k=16)
    f=PreparedXAhead(x,p,**cfg);base=PreparedBinary8V2(x,p,backend='cta_interleaved',prefetch=-1,**cfg)
    for depth in (1,2,3,4):
        d=torch.tensor([depth],device='cuda',dtype=torch.int32)
        y=f(x,d);assert torch.equal(y,base(x,d))
        torch.testing.assert_close(y.cpu().double(),chunk_fp64_oracle(x,q,s,a,depth,bias),atol=1e-4,rtol=1e-4)

@pytest.mark.parametrize('rt',[1,2,4])
def test_official_graph(rt):
    ex=export_official_layer(synthetic_official_layer(k=256,m=33,bias=True,seed=71));w=OfficialStructuredWeights.from_export(ex,'cuda')
    x=torch.randn(50,256,device='cuda');f=PreparedXAhead(x,w,official=True,warps=4,m_tile=256,token_reuse=rt)
    d=torch.tensor([4],device='cuda',dtype=torch.int32);stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):f(x,d)
    torch.cuda.current_stream().wait_stream(stream);g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=stream):y=f(x,d)
    for depth in (4,1,3,2):
        x.mul_(-.5);d.fill_(depth);g.replay();torch.cuda.synchronize()
        torch.testing.assert_close(y.cpu().double(),chunk_fp64_oracle(x,ex.q,ex.scales,ex.offsets,depth,ex.bias),atol=1e-4,rtol=1e-4)

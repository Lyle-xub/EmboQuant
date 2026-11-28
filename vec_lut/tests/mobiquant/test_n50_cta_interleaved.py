import pytest,torch
from gpu_vec_lut.mobiquant.n50_fast import PreparedBinary8V2
from gpu_vec_lut.mobiquant import pack_mobislices
from gpu_vec_lut.mobiquant.chunk_oracle import chunk_fp64_oracle
from gpu_vec_lut.mobiquant.exporter import synthetic_official_layer,export_official_layer
from gpu_vec_lut.mobiquant.official_structured import OfficialStructuredWeights
pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable: NOT RUN')

@pytest.mark.parametrize('n,m,k',[(1,1,1),(48,31,7),(50,33,9),(50,129,127),(56,33,128),(64,31,129),(50,17,1024),(50,17,4096)])
@pytest.mark.parametrize('rt,mt',[(1,128),(2,64),(2,32),(4,128)])
def test_generic(n,m,k,rt,mt):
    torch.manual_seed(43);q=torch.randint(4,(4,m,k),dtype=torch.uint8);s=torch.rand(4,m,(k+127)//128)*.1;a=torch.randn_like(s)*.03;bias=torch.randn(m)*.01
    x=torch.randn(n,k);p=pack_mobislices(q,s,a,bias=bias).to('cuda');xx=x.cuda()
    f=PreparedBinary8V2(xx,p,backend='cta_interleaved',prefetch=-1,token_reuse=rt,m_tile=mt,split_k=16)
    for d in (1,2,3,4):
        torch.testing.assert_close(f(xx,torch.tensor([d],device='cuda',dtype=torch.int32)).cpu().double(),chunk_fp64_oracle(x,q,s,a,d,bias),atol=1e-4,rtol=1e-4)

@pytest.mark.parametrize('rt,mt,mapping',[(1,128,0),(2,128,1),(2,64,0),(4,128,0)])
def test_official_graph(rt,mt,mapping):
    ex=export_official_layer(synthetic_official_layer(k=256,m=33,bias=True,seed=45));w=OfficialStructuredWeights.from_export(ex,'cuda')
    x=torch.randn(50,256,device='cuda');f=PreparedBinary8V2(x,w,official=True,backend='cta_interleaved',prefetch=-1,token_reuse=rt,m_tile=mt,channel_mapping=mapping)
    d=torch.tensor([4],device='cuda',dtype=torch.int32);stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):f(x,d)
    torch.cuda.current_stream().wait_stream(stream);g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=stream):y=f(x,d)
    for depth in (4,1,3,2):
        x.mul_(-.5);d.fill_(depth);g.replay();torch.cuda.synchronize()
        torch.testing.assert_close(y.cpu().double(),chunk_fp64_oracle(x,ex.q,ex.scales,ex.offsets,depth,ex.bias),atol=1e-4,rtol=1e-4)

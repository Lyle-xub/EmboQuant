import pytest,torch
from gpu_vec_lut.mobiquant.n50_fast import PreparedBinary8V2,binary8_pack_aosoa
from gpu_vec_lut.mobiquant.n50_backend import binary8_pack
from gpu_vec_lut.mobiquant import pack_mobislices
from gpu_vec_lut.mobiquant.chunk_oracle import chunk_fp64_oracle
from gpu_vec_lut.mobiquant.exporter import synthetic_official_layer,export_official_layer
from gpu_vec_lut.mobiquant.official_structured import OfficialStructuredWeights

@pytest.mark.parametrize('layout',['etm','emt','mt','tm'])
@pytest.mark.parametrize('ti,mi',[(2,2),(4,4),(8,16)])
def test_aosoa_cpu(layout,ti,mi):
    q=torch.randint(4,(4,33,129),dtype=torch.uint8);p=pack_mobislices(q,torch.ones(4,33,2),torch.zeros(4,33,2))
    ref=binary8_pack(p).int();v=binary8_pack_aosoa(p,layout,ti,mi).int();E,T,M=ref.shape
    for e in range(E):
      for t in range(T):
       for m in range(M):
        got=v[e,t,m] if layout=='etm' else v[e,m,t] if layout=='emt' else v[e,t//ti,m//mi,m%mi,t%ti] if layout=='mt' else v[e,t//ti,m//mi,t%ti,m%mi]
        assert got==ref[e,t,m]

CUDA=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable: NOT RUN')
@CUDA
@pytest.mark.parametrize('nt,kt,pad,broadcast',[(8,1,0,False),(16,2,1,True),(32,1,0,True)])
@pytest.mark.parametrize('n,m,k',[(1,1,1),(48,31,7),(50,33,8),(50,127,9),(50,129,127),(56,33,128),(64,31,129),(50,17,1024),(50,17,4096)])
def test_generic(n,m,k,nt,kt,pad,broadcast):
    torch.manual_seed(43);q=torch.randint(4,(4,m,k),dtype=torch.uint8);s=torch.rand(4,m,(k+127)//128)*.1;a=torch.randn_like(s)*.03;bias=torch.randn(m)*.01
    x=torch.randn(n,k);p=pack_mobislices(q,s,a,bias=bias).to('cuda');xx=x.cuda()
    f=PreparedBinary8V2(xx,p,backend='warp2d',prefetch=-1,token_tile=nt,k_tile=kt,table_padding=pad,code_broadcast=broadcast,split_k=16)
    for d in (1,2,3,4):
        torch.testing.assert_close(f(xx,torch.tensor([d],device='cuda',dtype=torch.int32)).cpu().double(),chunk_fp64_oracle(x,q,s,a,d,bias),atol=1e-4,rtol=1e-4)

@CUDA
@pytest.mark.parametrize('layout',['etm','emt','mt','tm'])
@pytest.mark.parametrize('nt',[8,16,32])
def test_official_graph(nt,layout):
    ex=export_official_layer(synthetic_official_layer(k=256,m=34,bias=True,seed=45));w=OfficialStructuredWeights.from_export(ex,'cuda')
    x=torch.randn(50,256,device='cuda');f=PreparedBinary8V2(x,w,official=True,backend='warp2d',prefetch=-1,token_tile=nt,code_layout=layout,m_tile=128)
    d=torch.tensor([4],device='cuda',dtype=torch.int32);stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):f(x,d)
    torch.cuda.current_stream().wait_stream(stream);g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=stream):y=f(x,d)
    for depth in (4,1,3,2):
        x.mul_(-.5);d.fill_(depth);g.replay();torch.cuda.synchronize()
        torch.testing.assert_close(y.cpu().double(),chunk_fp64_oracle(x,ex.q,ex.scales,ex.offsets,depth,ex.bias),atol=1e-4,rtol=1e-4)

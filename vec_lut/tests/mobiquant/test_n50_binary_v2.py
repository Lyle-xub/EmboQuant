import pytest
import torch
from gpu_vec_lut.mobiquant.n50_fast import PreparedBinary8V2
from gpu_vec_lut.mobiquant.n50_backend import binary8_pack
from gpu_vec_lut.mobiquant import pack_mobislices,dequantize
from gpu_vec_lut.mobiquant.chunk_oracle import chunk_fp64_oracle
from gpu_vec_lut.mobiquant.chunk_precision import ChunkPrecisionController

def inputs(n,m,k,seed=21):
    g=torch.Generator().manual_seed(seed);b=(k+127)//128
    q=torch.randint(4,(4,m,k),dtype=torch.uint8,generator=g)
    s=torch.rand(4,m,b,generator=g)*.1+.01;a=torch.randn(4,m,b,generator=g)*.03
    bias=torch.randn(m,generator=g)*.01;x=torch.randn(n,k,generator=g)
    return x,q,s,a,bias

def test_binary_pack_exhaustive_cpu():
    # All 65536 low/high index pairs, independent extraction.
    words=torch.arange(65536);q=torch.stack([((words>>j)&1)+2*((words>>(j+8))&1) for j in range(8)],1).byte()[None].expand(4,-1,-1).contiguous()
    p=pack_mobislices(q,torch.ones(4,65536,1),torch.zeros(4,65536,1))
    got=binary8_pack(p).int()
    assert torch.equal(got[0,0],words)

CUDA=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable: NOT RUN')
@CUDA
@pytest.mark.parametrize('cfg',[{},dict(prefetch=-1),dict(prefetch=0),dict(prefetch=2,builder=1),dict(prefetch=4,warps=1,m_tile=64),dict(row_major=False,token_reuse=2)])
@pytest.mark.parametrize('n,m,k',[(1,1,1),(48,31,7),(50,33,8),(50,127,9),(50,129,127),(56,33,128),(64,31,129),(50,17,1024),(50,17,4096)])
def test_generic_fp64(cfg,n,m,k):
    x,q,s,a,b=inputs(n,m,k);p=pack_mobislices(q,s,a,bias=b).to('cuda');xx=x.cuda()
    f=PreparedBinary8V2(xx,p,split_k=16,**cfg)
    assert f.splits==min(16,p.B)
    for d in (1,2,3,4):
        y=f(xx,torch.tensor([d],device='cuda',dtype=torch.int32));ref=chunk_fp64_oracle(x,q,s,a,d,b)
        torch.testing.assert_close(y.cpu().double(),ref,atol=1e-4,rtol=1e-4)

@CUDA
def test_device_depth_graph_and_x():
    x,q,s,a,b=inputs(50,33,129);p=pack_mobislices(q,s,a,bias=b).to('cuda');xx=x.cuda()
    f=PreparedBinary8V2(xx,p,prefetch=2,token_reuse=2)
    ctl=ChunkPrecisionController(torch.full((1,1),4,device='cuda',dtype=torch.int32),total_steps=10)
    plan=ctl.begin_query();d=plan.level_for(0,0);ptr=d.data_ptr()
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):f(xx,d)
    torch.cuda.current_stream().wait_stream(stream);graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):out=f(xx,d)
    for depth,factor in [(4,1.),(1,-2.),(3,1e-7),(2,0.)]:
        ctl.default_levels.fill_(depth);ctl.begin_query();xx.copy_(x*factor);graph.replay();torch.cuda.synchronize()
        assert d.data_ptr()==ptr and all(plan.level_for(0,i).data_ptr()==ptr for i in range(10))
        torch.testing.assert_close(out.cpu().double(),chunk_fp64_oracle(x*factor,q,s,a,depth,b),atol=1e-4,rtol=1e-4)

@CUDA
@pytest.mark.parametrize('m,k',[(4096,1024),(1024,4096)])
@pytest.mark.parametrize('seed',[71,72,73])
def test_rectangles(m,k,seed):
    torch.backends.cuda.matmul.allow_tf32=False;x,q,s,a,b=inputs(50,m,k,seed);xx=x.cuda()
    p=pack_mobislices(q,s,a,bias=b).to('cuda');w=dequantize(p)
    for pf in (1,2,4):
        f=PreparedBinary8V2(xx,p,prefetch=pf,split_k=16)
        for d in (1,2,3,4):
            torch.testing.assert_close(f(xx,torch.tensor([d],device='cuda',dtype=torch.int32)),xx@w[:d].sum(0).T+p.bias,atol=1e-3,rtol=1e-4)

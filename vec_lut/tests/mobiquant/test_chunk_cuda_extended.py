import pytest
import torch
from functools import partial
from gpu_vec_lut.mobiquant import pack_mobislices, dequantize
from gpu_vec_lut.mobiquant.chunk_precision import ChunkPrecisionController
from gpu_vec_lut.mobiquant.chunk_lut import PreparedChunkVecLUT, PreparedChunkFusedVecLUT, PreparedChunkFusedOptimized, PreparedChunkFusedTuned
from gpu_vec_lut.mobiquant.chunk_oracle import chunk_fp64_oracle
from gpu_vec_lut.mobiquant.exporter import synthetic_official_layer, export_official_layer
from gpu_vec_lut.mobiquant.official_structured import OfficialStructuredWeights, official_fp64_oracle

pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable: NOT RUN')
BACKENDS={'global':PreparedChunkVecLUT,'fused':PreparedChunkFusedVecLUT,'optimized':PreparedChunkFusedOptimized,'tuned':PreparedChunkFusedTuned}
BACKENDS['tuned_emt']=partial(PreparedChunkFusedTuned,weight_layout='emt')


def affine(n,m,k,seed=21,zero_digits=False):
    g=torch.Generator().manual_seed(seed)
    q=torch.randint(4,(4,m,k),dtype=torch.uint8,generator=g)
    if zero_digits:q.zero_()
    s=torch.rand(4,m,(k+127)//128,generator=g)*.1+.02
    a=torch.randn(s.shape,generator=g)*.03
    bias=torch.randn(m,generator=g)*.01
    x=torch.randn(n,k,generator=g)
    return x,q,s,a,bias


@pytest.mark.parametrize('backend',BACKENDS)
@pytest.mark.parametrize('depth',[1,2,3,4])
@pytest.mark.parametrize('n,m,k',[(1,1,1),(50,19,127),(50,17,128),(50,33,129),(48,31,257),(56,7,1024),(64,17,4096)])
def test_tails_fp64(backend,depth,n,m,k):
    torch.backends.cuda.matmul.allow_tf32=False
    x,q,s,a,b=affine(n,m,k)
    p=pack_mobislices(q,s,a,bias=b).to('cuda');xg=x.cuda()
    f=BACKENDS[backend](xg,p,split_k=16)
    assert f.splits==min(16,p.B)
    out=f(xg,torch.tensor([depth],device='cuda',dtype=torch.int32))
    oracle=chunk_fp64_oracle(x,q,s,a,depth,b)
    torch.testing.assert_close(out.cpu().double(),oracle,atol=1e-4,rtol=1e-4)


@pytest.mark.parametrize('backend',BACKENDS)
def test_graph_depth_and_activation_changes(backend):
    x,q,s,a,b=affine(50,35,129,zero_digits=True)
    p=pack_mobislices(q,s,a,bias=b).to('cuda');xg=x.cuda()
    ctl=ChunkPrecisionController(torch.full((1,3),4,dtype=torch.int32,device='cuda'),total_steps=10)
    plan=ctl.begin_query();level=plan.level_for(0,4)
    f=BACKENDS[backend](xg,p,split_k=16)
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):f(xg,level)
    torch.cuda.current_stream().wait_stream(stream)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):out=f(xg,level)
    ptr=level.data_ptr()
    for depth,scale in [(1,1.),(4,-2.),(2,1e-7),(3,0.)]:
        ctl.default_levels.fill_(depth);ctl.begin_query();xg.copy_(x*scale)
        assert plan.level_for(0,4).data_ptr()==ptr
        graph.replay();torch.cuda.synchronize()
        ref=chunk_fp64_oracle(x*scale,q,s,a,depth,b)
        torch.testing.assert_close(out.cpu().double(),ref,rtol=1e-4,atol=1e-4)


@pytest.mark.parametrize('backend',BACKENDS)
@pytest.mark.parametrize('depth',[1,2,3,4])
def test_official_noninteger_z0(backend,depth):
    ex=export_official_layer(synthetic_official_layer(k=256,m=17,bias=True,seed=43))
    structured=OfficialStructuredWeights.from_export(ex,device='cuda')
    assert (ex.official_z0!=ex.official_z0.round()).any()
    x=torch.randn(50,256,device='cuda');p=structured.packed
    f=BACKENDS[backend](x,p,split_k=16)
    out=f(x,torch.tensor([depth],device='cuda',dtype=torch.int32))
    mask=(torch.arange(4)<depth).expand(50,4)
    ref=official_fp64_oracle(x,ex.q,ex.scales[0],ex.official_z0,mask,ex.bias)
    torch.testing.assert_close(out.cpu().double(),ref,rtol=1e-4,atol=1e-4)


@pytest.mark.parametrize('backend',BACKENDS)
@pytest.mark.parametrize('m,k',[(4096,1024),(1024,4096)])
@pytest.mark.parametrize('seed',[71,72,73])
def test_real_trace_shapes_all_depths(backend,m,k,seed):
    torch.backends.cuda.matmul.allow_tf32=False
    x,q,s,a,b=affine(50,m,k,seed);x=x.cuda()
    p=pack_mobislices(q,s,a,bias=b).to('cuda');w=dequantize(p)
    f=BACKENDS[backend](x,p,split_k=16)
    for depth in (1,2,3,4):
        out=f(x,torch.tensor([depth],device='cuda',dtype=torch.int32))
        ref=x@w[:depth].sum(0).T+p.bias
        torch.testing.assert_close(out,ref,atol=1e-3,rtol=1e-4)

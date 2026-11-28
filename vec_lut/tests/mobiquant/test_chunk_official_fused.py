import pytest
import torch
from gpu_vec_lut.mobiquant.chunk_lut import PreparedChunkOfficialFused
from gpu_vec_lut.mobiquant.chunk_oracle import chunk_fp64_oracle
from gpu_vec_lut.mobiquant.official_structured import OfficialStructuredWeights
from gpu_vec_lut.mobiquant.exporter import synthetic_official_layer,export_official_layer
from gpu_vec_lut.mobiquant import dequantize
from gpu_vec_lut.mobiquant.chunk_precision import ChunkPrecisionController

pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable: NOT RUN')
CFG=dict(warps=8,outputs_per_warp=8,k_tile=8,split_k=8,token_tile=32)

@pytest.mark.parametrize('m,k',[(17,128),(35,256),(4096,1024),(1024,4096)])
@pytest.mark.parametrize('seed',[431,432,433])
@pytest.mark.parametrize('kt',[4,8])
def test_depths_fp64_and_dense(m,k,seed,kt):
    torch.backends.cuda.matmul.allow_tf32=False
    ex=export_official_layer(synthetic_official_layer(k=k,m=m,bias=True,seed=seed))
    sw=OfficialStructuredWeights.from_export(ex,'cuda');x=torch.randn(50,k,device='cuda')
    assert (ex.official_z0!=ex.official_z0.round()).any()
    f=PreparedChunkOfficialFused(x,sw,**dict(CFG,k_tile=kt));w=dequantize(sw.packed)
    for depth in (1,2,3,4):
        y=f(x,torch.tensor([depth],dtype=torch.int32,device='cuda'))
        ref=x@w[:depth].sum(0).T+sw.packed.bias
        torch.testing.assert_close(y,ref,atol=1e-3,rtol=1e-4)
        if m<100:
            oracle=chunk_fp64_oracle(x,ex.q,ex.scales,ex.offsets,depth,ex.bias)
            torch.testing.assert_close(y.cpu().double(),oracle,atol=1e-4,rtol=1e-4)

def test_graph_updates_and_structure_rejection():
    ex=export_official_layer(synthetic_official_layer(k=256,m=35,bias=True,seed=434))
    sw=OfficialStructuredWeights.from_export(ex,'cuda');x=torch.randn(50,256,device='cuda');base=x.clone()
    with pytest.raises(ValueError,match='Verified'):PreparedChunkOfficialFused(x,sw.packed)
    f=PreparedChunkOfficialFused(x,sw,**dict(CFG,k_tile=4))
    ctl=ChunkPrecisionController(torch.full((1,3),4,dtype=torch.int32,device='cuda'),total_steps=10)
    level=ctl.begin_query().level_for(0,0)
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):f(x,level)
    torch.cuda.current_stream().wait_stream(stream);graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):y=f(x,level)
    for depth,factor in [(1,1.),(4,-1.),(2,1e-7),(3,0.)]:
        ctl.default_levels.fill_(depth);ctl.begin_query();x.copy_(base*factor);graph.replay();torch.cuda.synchronize()
        oracle=chunk_fp64_oracle(x,ex.q,ex.scales,ex.offsets,depth,ex.bias)
        torch.testing.assert_close(y.cpu().double(),oracle,atol=1e-4,rtol=1e-4)

@pytest.mark.parametrize('factor',[1e-7,1e4])
def test_extreme_finite_activations(factor):
    ex=export_official_layer(synthetic_official_layer(k=256,m=35,bias=False,seed=435))
    sw=OfficialStructuredWeights.from_export(ex,'cuda');x=torch.randn(50,256,device='cuda')*factor
    f=PreparedChunkOfficialFused(x,sw,**dict(CFG,k_tile=4))
    for depth in (1,2,3,4):
        y=f(x,torch.tensor([depth],dtype=torch.int32,device='cuda'))
        oracle=chunk_fp64_oracle(x,ex.q,ex.scales,ex.offsets,depth)
        torch.testing.assert_close(y.cpu().double(),oracle,atol=1e-5*factor,rtol=1e-4)

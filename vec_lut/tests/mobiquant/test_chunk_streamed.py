import pytest
import torch
from gpu_vec_lut.mobiquant.chunk_lut import PreparedChunkOfficialStreamed
from gpu_vec_lut.mobiquant.exporter import synthetic_official_layer,export_official_layer
from gpu_vec_lut.mobiquant.official_structured import OfficialStructuredWeights
from gpu_vec_lut.mobiquant.chunk_oracle import chunk_fp64_oracle
from gpu_vec_lut.mobiquant.chunk_precision import ChunkPrecisionController
from gpu_vec_lut.mobiquant.chunk_runtime import ChunkInferenceSession,ChunkLUTLinear

pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable: NOT RUN')
BASE=dict(warps=8,outputs_per_warp=8,k_tile=4,split_k=8,token_tile=32)

@pytest.mark.parametrize('reuse_u,word',[(False,False),(True,False),(False,True),(True,True)])
@pytest.mark.parametrize('n',[1,48,50,56,64])
def test_fp64_graph_depth_x(reuse_u,word,n):
    ex=export_official_layer(synthetic_official_layer(k=256,m=35,bias=True,seed=828))
    sw=OfficialStructuredWeights.from_export(ex,'cuda');x=torch.randn(n,256,device='cuda');base=x.clone()
    f=PreparedChunkOfficialStreamed(x,sw,**BASE,reuse_u=reuse_u,code_word32=word)
    ctl=ChunkPrecisionController(torch.full((1,3),4,dtype=torch.int32,device='cuda'),total_steps=10)
    d=ctl.begin_query().level_for(0,0);st=torch.cuda.Stream();st.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(st):f(x,d)
    torch.cuda.current_stream().wait_stream(st);graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=st):y=f(x,d)
    for depth,factor in [(1,1),(2,-1),(3,1e-7),(4,0)]:
        ctl.default_levels.fill_(depth);ctl.begin_query();x.copy_(base*factor);graph.replay();torch.cuda.synchronize()
        ref=chunk_fp64_oracle(x,ex.q,ex.scales,ex.offsets,depth,ex.bias)
        torch.testing.assert_close(y.cpu().double(),ref,atol=1e-4,rtol=1e-4)

def test_official_public_linear_boundary():
    ex=export_official_layer(synthetic_official_layer(k=128,m=35,bias=False,seed=829))
    sw=OfficialStructuredWeights.from_export(ex,'cuda')
    ctl=ChunkPrecisionController(torch.tensor([[4]],dtype=torch.int32,device='cuda'),total_steps=1)
    session=ChunkInferenceSession(ctl);layer=ChunkLUTLinear(sw.packed,session,0,backend='fused_official',config=BASE,structure=sw)
    session.begin_query();session.next_step();x=torch.randn(1,50,128,device='cuda',dtype=torch.bfloat16)
    y=layer(x);assert y.shape==(1,50,35) and y.dtype==torch.bfloat16
    session.finish_query(torch.zeros(50,7,device='cuda'))

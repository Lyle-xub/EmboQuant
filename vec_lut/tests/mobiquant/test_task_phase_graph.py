import pytest
import torch
from gpu_vec_lut.mobiquant.chunk_lut import PreparedChunkOfficialStreamed
from gpu_vec_lut.mobiquant.chunk_precision import ChunkPrecisionController
from gpu_vec_lut.mobiquant.task_phase_precision import copy_uniform_depth
from gpu_vec_lut.mobiquant.exporter import synthetic_official_layer, export_official_layer
from gpu_vec_lut.mobiquant.official_structured import OfficialStructuredWeights
from gpu_vec_lut.mobiquant.chunk_oracle import chunk_fp64_oracle


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable: NOT RUN')
def test_task_plan_graph_replay_depth_and_x():
    ex=export_official_layer(synthetic_official_layer(k=256,m=35,bias=True,seed=1022))
    sw=OfficialStructuredWeights.from_export(ex,'cuda');x=torch.randn(50,256,device='cuda');base=x.clone()
    f=PreparedChunkOfficialStreamed(x,sw,warps=8,outputs_per_warp=8,k_tile=4,split_k=8,token_tile=32,reuse_u=True)
    c=ChunkPrecisionController(torch.full((54,1),4,dtype=torch.int32,device='cuda'),total_steps=10)
    plan=c.begin_query();d=plan.level_for(0,0);ptr=plan.levels.data_ptr()
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):f(x,d)
    torch.cuda.current_stream().wait_stream(stream);g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=stream): y=f(x,d)
    for depth,factor in [(1,1.),(2,-1.),(4,1e-6),(3,0.),(1,2.),(0,1.)]:
        copy_uniform_depth(c,torch.tensor([depth],device='cuda',dtype=torch.int32));c.begin_query()
        x.copy_(base*factor);g.replay();torch.cuda.synchronize()
        assert plan.levels.data_ptr()==ptr
        ref=chunk_fp64_oracle(x,ex.q,ex.scales,ex.offsets,depth if 1<=depth<=4 else 4,ex.bias)
        torch.testing.assert_close(y.cpu().double(),ref,atol=1e-4,rtol=1e-4)
    levels=torch.full((54,1),2,dtype=torch.int32,device='cuda')
    for invalid in (False,True):
        if invalid:levels[3,0]=3
        copy_uniform_depth(c,levels);c.begin_query();g.replay();torch.cuda.synchronize()
        ref=chunk_fp64_oracle(x,ex.q,ex.scales,ex.offsets,4 if invalid else 2,ex.bias)
        torch.testing.assert_close(y.cpu().double(),ref,atol=1e-4,rtol=1e-4)

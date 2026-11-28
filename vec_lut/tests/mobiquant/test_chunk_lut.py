import pytest
import torch
from gpu_vec_lut.mobiquant import pack_mobislices,reference_mobislice_mm
from gpu_vec_lut.mobiquant.chunk_precision import ChunkPrecisionController
from gpu_vec_lut.mobiquant.chunk_lut import PreparedChunkVecLUT,PreparedChunkFusedVecLUT


@pytest.mark.skipif(not torch.cuda.is_available(),reason='GPU CUDA NOT RUN')
@pytest.mark.parametrize('n,k,m',[(1,7,5),(33,129,17),(50,1024,65),(50,4096,17),(64,257,31)])
@pytest.mark.parametrize('level', [1,2,3,4])
@pytest.mark.parametrize('backend',[PreparedChunkVecLUT,PreparedChunkFusedVecLUT])
def test_chunk_vec_lut_correct(n,k,m,level,backend):
    torch.manual_seed(13)
    x=torch.randn(n,k,device='cuda')
    q=torch.randint(4,(4,m,k),dtype=torch.uint8)
    s=(torch.rand(4,m,(k+127)//128)+.1)
    a=torch.randn_like(s)*.2*s
    p=pack_mobislices(q,s,a,bias=torch.randn(m)).to('cuda')
    plan=ChunkPrecisionController(torch.full((1,3),level,dtype=torch.int32,device='cuda'),total_steps=10).begin_query()
    y=backend(x,p,warps=4,outputs_per_warp=2,split_k=4)(x,plan.level_for(0,0))
    mask=plan.broadcast_mask(0,0,n)
    ref=reference_mobislice_mm(x,p,mask)
    torch.testing.assert_close(y,ref,atol=1e-3 if k>1024 else 1e-4,rtol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(),reason='GPU CUDA NOT RUN')
def test_cuda_graph_update_chunk_level():
    torch.manual_seed(4)
    n,k,m=50,128,17
    x=torch.randn(n,k,device='cuda')
    q=torch.randint(4,(4,m,k),dtype=torch.uint8)
    s=torch.rand(4,m,1)+.1;a=torch.randn_like(s)*.1
    p=pack_mobislices(q,s,a).to('cuda')
    f=PreparedChunkVecLUT(x,p,split_k=1)
    control=ChunkPrecisionController(torch.tensor([[2,2,2]],dtype=torch.int32,device='cuda'),total_steps=10)
    plan=control.begin_query()
    level=plan.level_for(0,0)
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        _=f(x,level)
    torch.cuda.current_stream().wait_stream(stream)
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=stream):
        y=f(x,level)
    for depth in (1,4,2):
        plan.levels.fill_(depth)
        g.replay()
        torch.cuda.synchronize()
        ref=reference_mobislice_mm(x,p,plan.broadcast_mask(0,0,n))
        torch.testing.assert_close(y,ref,atol=1e-4,rtol=1e-4)

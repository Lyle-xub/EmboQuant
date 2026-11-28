import pytest
import torch
from gpu_vec_lut import pack_weights
from gpu_vec_lut.reference import PackedTernaryWeights
from gpu_vec_lut.v2 import V2Config
from gpu_vec_lut.v3 import fused_large

VARIANTS=("fused_reuse","fused_vector","fused_word")


@pytest.mark.parametrize("impl",VARIANTS)
@pytest.mark.parametrize("g",(3,4,5))
@pytest.mark.parametrize("shape",[(1,1,1),(7,33,17),(31,512,127),(33,513,1027),
                                  (65,67,4),(32,1024,4096),(128,512,4096)])
def test_large_n_edges(cuda,impl,g,shape):
    n,m,k=shape
    torch.manual_seed(n+m+k+g)
    x=torch.randn(n,k,device=cuda)
    w=torch.randint(-1,2,(m,k),device=cuda,dtype=torch.int8)
    # Contiguous scale with a deliberately unaligned storage offset.
    alpha=torch.randn(m+1,device=cuda)[1:]
    p=pack_weights(w,g,alpha=alpha)
    saved_x,saved_p=x.clone(),p.data.clone()
    y=fused_large(x,p,impl=impl)
    torch.testing.assert_close(y,(x@w.float().T)*alpha,atol=1e-3,rtol=1e-3)
    assert y.is_contiguous() and y.dtype==torch.float32
    assert torch.equal(x,saved_x) and torch.equal(p.data,saved_p)


@pytest.mark.parametrize("impl",VARIANTS)
@pytest.mark.parametrize("g",(3,4,5))
@pytest.mark.parametrize("split",(1,4,16))
def test_large_n_exact_stream_graph(cuda,impl,g,split):
    x=torch.randint(-3,4,(33,127),device=cuda).float()
    w=torch.randint(-1,2,(516,127),device=cuda,dtype=torch.int8)
    p=pack_weights(w,g)
    raw=torch.empty(p.data.numel()+1,device=cuda,dtype=torch.uint8)
    raw[1:].copy_(p.data.flatten())
    p=PackedTernaryWeights(raw[1:].view_as(p.data),g,127,516)
    cfg=V2Config(4,512,4,True,True,split,True)
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        y=fused_large(x,p,cfg,impl=impl)
        expected=x@w.float().T
    torch.cuda.current_stream().wait_stream(stream)
    torch.testing.assert_close(y,expected,rtol=0,atol=0)
    for _ in range(3):
        fused_large(x,p,cfg,impl=impl)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y=fused_large(x,p,cfg,impl=impl)
    for _ in range(2):
        graph.replay()
        torch.testing.assert_close(y,expected,rtol=0,atol=0)
    x.add_(1)
    graph.replay()
    torch.testing.assert_close(y,x@w.float().T,rtol=0,atol=0)


@pytest.mark.parametrize("nt",(4,8,16,32))
@pytest.mark.parametrize("sg",(1,4,8))
def test_word_tiles(cuda,nt,sg):
    x=torch.randint(-2,3,(33,131),device=cuda).float()
    w=torch.randint(-1,2,(519,131),device=cuda,dtype=torch.int8)
    p=pack_weights(w,5)
    y=fused_large(x,p,V2Config(nt,512,sg,True,True,4,False))
    torch.testing.assert_close(y,x@w.float().T,rtol=0,atol=0)

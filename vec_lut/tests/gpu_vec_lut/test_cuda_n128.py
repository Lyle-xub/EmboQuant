import pytest
import torch
from gpu_vec_lut import pack_weights
from gpu_vec_lut.reference import PackedTernaryWeights
from gpu_vec_lut.v4 import V4Config, fused_v4
from gpu_vec_lut.register_lut import register_lut
from gpu_vec_lut.v4 import n128_config


@pytest.mark.parametrize("g", (3,4,5))
@pytest.mark.parametrize("pre", (False,True))
@pytest.mark.parametrize("tile", [(1,4,1,1),(2,8,2,4),(8,4,1,8),(16,8,1,2),(32,4,1,1)])
@pytest.mark.parametrize("shape", [(1,1,1),(33,519,131),(128,512,1027)])
def test_v4_tiles(cuda,g,pre,tile,shape):
    n,m,k=shape
    torch.manual_seed(2026+g+n+m+k)
    x=torch.randn(n,k,device=cuda)
    w=torch.randint(-1,2,(m,k),device=cuda,dtype=torch.int8)
    alpha=torch.randn(m+1,device=cuda)[1:]
    p=pack_weights(w,g,alpha)
    cfg=V4Config(*tile,16,pre,g==5)
    y=fused_v4(x,p,cfg)
    torch.testing.assert_close(y,(x@w.float().T)*alpha,rtol=1e-3,atol=1e-3)
    assert y.dtype==torch.float32 and y.is_contiguous()


@pytest.mark.parametrize("g",(3,4,5))
@pytest.mark.parametrize("pre",(False,True))
@pytest.mark.parametrize("split",(1,4,16))
def test_v4_stream_graph_changes(cuda,g,pre,split):
    x=torch.randint(-3,4,(129,127),device=cuda).float()
    w=torch.randint(-1,2,(516,127),device=cuda,dtype=torch.int8)
    p=pack_weights(w,g)
    buf=torch.empty(p.data.numel()+1,device=cuda,dtype=torch.uint8)
    buf[1:].copy_(p.data.flatten())
    p=PackedTernaryWeights(buf[1:].view_as(p.data),g,127,516)
    cfg=V4Config(8,4,2,4,split,pre,True)
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        y=fused_v4(x,p,cfg)
        expected=x@w.float().T
    torch.cuda.current_stream().wait_stream(stream)
    torch.testing.assert_close(y,expected,rtol=0,atol=0)
    for _ in range(3):
        fused_v4(x,p,cfg)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y=fused_v4(x,p,cfg)
    graph.replay()
    torch.testing.assert_close(y,expected,rtol=0,atol=0)
    # X-dependent compact LUT must be rebuilt on every replay.
    x.add_(1)
    graph.replay()
    torch.testing.assert_close(y,x@w.float().T,rtol=0,atol=0)


def test_v4_table_cap(cuda):
    x=torch.ones(128,131,device=cuda)
    p=pack_weights(torch.ones(16,131,device=cuda,dtype=torch.int8),5)
    with pytest.raises(ValueError,match="cap"):
        fused_v4(x,p,V4Config(prebuilt=True),max_lut_bytes=1)


@pytest.mark.parametrize("g",(3,4,5))
@pytest.mark.parametrize("pre",(False,True))
def test_v4_symmetry_all_codes(cuda,g,pre):
    # Each code and its reflected sign partner, plus K padding and M/N tails.
    codes=torch.arange(3**g,device=cuda)
    w=(codes[:,None]//(3**torch.arange(g,device=cuda))%3-1).to(torch.int8)
    x=torch.randint(-3,4,(129,g),device=cuda).float()
    p=pack_weights(w,g)
    for cfg in (V4Config(1,4,1,1,1,pre,False,True),V4Config(4,8,2,4,16,pre,False,True),
                V4Config(1,8,1,1,16,pre,True,True)):
        torch.testing.assert_close(fused_v4(x,p,cfg),x@w.float().T,rtol=0,atol=0)


@pytest.mark.parametrize("g",(3,4,5))
@pytest.mark.parametrize("pre",(False,True))
@pytest.mark.parametrize("rn",(1,2,4))
def test_register_edges(cuda,g,pre,rn):
    x=torch.randint(-3,4,(129,131),device=cuda).float()
    w=torch.randint(-1,2,(519,131),device=cuda,dtype=torch.int8)
    p=pack_weights(w,g)
    y=register_lut(x,p,V4Config(1,4,rn,1,4,pre))
    torch.testing.assert_close(y,x@w.float().T,rtol=0,atol=0)


@pytest.mark.parametrize("g",(3,4,5))
@pytest.mark.parametrize("rep",(8,16,32))
@pytest.mark.parametrize("sym",(False,True))
@pytest.mark.parametrize("pre",(False,True))
def test_banked_edges(cuda,g,rep,sym,pre):
    x=torch.randint(-3,4,(129,131),device=cuda).float()
    w=torch.randint(-1,2,(519,131),device=cuda,dtype=torch.int8)
    p=pack_weights(w,g)
    cfg=V4Config(1,16,1,1,16,pre,False,sym,rep)
    torch.testing.assert_close(fused_v4(x,p,cfg),x@w.float().T,rtol=0,atol=0)


@pytest.mark.parametrize("g",(3,4,5))
@pytest.mark.parametrize("sg",(1,4,8))
@pytest.mark.parametrize("sym",(False,True))
@pytest.mark.parametrize("shape",[(1,1,1),(129,519,131)])
def test_pipeline_edges(cuda,g,sg,sym,shape):
    n,m,k=shape
    x=torch.randint(-3,4,(n,k),device=cuda).float()
    w=torch.randint(-1,2,(m,k),device=cuda,dtype=torch.int8)
    p=pack_weights(w,g)
    cfg=V4Config(1,8,1,sg,16,True,False,sym,0,True)
    torch.testing.assert_close(fused_v4(x,p,cfg),x@w.float().T,rtol=0,atol=0)


@pytest.mark.parametrize("g",(3,4,5))
@pytest.mark.parametrize("pre",(False,True))
@pytest.mark.parametrize("sym",(False,True))
@pytest.mark.parametrize("rn",(2,4))
def test_vector_major_edges(cuda,g,pre,sym,rn):
    x=torch.randint(-3,4,(129,131),device=cuda).float()
    w=torch.randint(-1,2,(519,131),device=cuda,dtype=torch.int8)
    p=pack_weights(w,g)
    cfg=V4Config(1,4,rn,4,16,pre,True,sym,0,pre,True)
    torch.testing.assert_close(fused_v4(x,p,cfg),x@w.float().T,rtol=0,atol=0)


@pytest.mark.parametrize("g",(3,4,5))
@pytest.mark.parametrize("mc",(1,2))
@pytest.mark.parametrize("pre",(False,True))
def test_slim_token_reuse(cuda,g,mc,pre):
    x=torch.randint(-3,4,(129,131),device=cuda).float()
    w=torch.randint(-1,2,(519,131),device=cuda,dtype=torch.int8)
    p=pack_weights(w,g)
    cfg=V4Config(1,mc,8,4,16,pre,True,False,0,pre,True)
    torch.testing.assert_close(fused_v4(x,p,cfg),x@w.float().T,rtol=0,atol=0)


@pytest.mark.parametrize("g",(3,4,5))
@pytest.mark.parametrize("scaled",(False,True))
@pytest.mark.parametrize("seed",(41,43))
def test_selected_graph_mutation_and_offsets(cuda,g,scaled,seed):
    torch.manual_seed(seed)
    x=torch.randint(-3,4,(129,131),device=cuda).float()
    w=torch.randint(-1,2,(516,131),device=cuda,dtype=torch.int8)
    alpha=torch.randint(-2,3,(517,),device=cuda).float()[1:] if scaled else None
    p=pack_weights(w,g,alpha)
    buf=torch.empty(p.data.numel()+1,device=cuda,dtype=torch.uint8)
    buf[1:].copy_(p.data.flatten())
    p=PackedTernaryWeights(buf[1:].view_as(p.data),g,131,516,alpha)
    cfg=n128_config(g,x.device)
    def ref():
        y=x@w.float().T
        return y if alpha is None else y*alpha
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        y=fused_v4(x,p,cfg)
        expected=ref()
    torch.cuda.current_stream().wait_stream(stream)
    torch.testing.assert_close(y,expected,rtol=0,atol=0)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y=fused_v4(x,p,cfg)
    for _ in range(3):
        x.add_(1)
        graph.replay()
        torch.testing.assert_close(y,ref(),rtol=0,atol=0)


@pytest.mark.parametrize("g",(3,4,5))
def test_selected_invalid_code_is_guarded(cuda,g):
    x=torch.ones(128,131,device=cuda)
    p=pack_weights(torch.ones(16,131,device=cuda,dtype=torch.int8),g)
    p.data[0,0]=255
    y=fused_v4(x,p,n128_config(g,x.device))
    assert torch.isnan(y[:,0]).all()
    torch.testing.assert_close(y[:,1:],torch.full_like(y[:,1:],131),rtol=0,atol=0)


@pytest.mark.parametrize("g",(3,4,5))
@pytest.mark.parametrize("n",(1,7,33,128,129))
def test_cooperative_table_matches_scalar(cuda,g,n):
    from dataclasses import replace
    from gpu_vec_lut.v4 import compact_table
    x=torch.randn(n,131,device=cuda)
    cfg=n128_config(g,x.device)
    a=compact_table(x,g,cfg)
    b=compact_table(x,g,replace(cfg,cooperative_build=False))
    torch.testing.assert_close(a,b,rtol=0,atol=0)

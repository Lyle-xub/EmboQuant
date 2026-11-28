import pytest
import torch
from gpu_vec_lut import pack_weights, vec_lut_mm, direct_ternary_mm
from gpu_vec_lut.v2 import V2Config, fused_v2, direct_split

VARIANTS=("fused_v2_full","fused_factorized","fused_batched","fused_coalesced","fused_split","direct_split",
          "fused_fast","direct_tuned")


@pytest.mark.parametrize("impl",VARIANTS)
@pytest.mark.parametrize("g",(3,4,5))
@pytest.mark.parametrize("shape",[(1,1,1),(7,33,17),(31,67,127),(33,129,1027),(65,17,4)])
def test_v2_edges(cuda,impl,g,shape):
    n,m,k=shape
    torch.manual_seed(n+m+k+g)
    x=torch.randn(n,k,device=cuda)
    w=torch.randint(-1,2,(m,k),device=cuda,dtype=torch.int8)
    alpha=torch.randn(m,device=cuda)
    p=pack_weights(w,g,alpha=alpha)
    f=direct_ternary_mm if impl.startswith("direct") else vec_lut_mm
    y=f(x,p,impl=impl)
    torch.testing.assert_close(y,(x@w.float().T)*alpha,rtol=1e-3,atol=1e-3)


@pytest.mark.parametrize("impl",VARIANTS)
@pytest.mark.parametrize("g",(3,4,5))
def test_v2_exact_and_stream(cuda,impl,g):
    x=torch.randint(-3,4,(9,1027),device=cuda).float()
    w=torch.randint(-1,2,(37,1027),device=cuda,dtype=torch.int8)
    p=pack_weights(w,g)
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        f=direct_ternary_mm if impl.startswith("direct") else vec_lut_mm
        y=f(x,p,impl=impl)
        expected=x@w.float().T
    torch.cuda.current_stream().wait_stream(stream)
    torch.testing.assert_close(y,expected,rtol=0,atol=0)


@pytest.mark.parametrize("splits",(1,2,4,8,16,32,64))
def test_split_reduction(cuda,splits):
    x=torch.randn(2,4096,device=cuda)
    w=torch.randint(-1,2,(137,4096),device=cuda,dtype=torch.int8)
    p=pack_weights(w,5,alpha=torch.randn(137,device=cuda))
    expected=(x@w.float().T)*p.alpha
    for y in (fused_v2(x,p,V2Config(n_tile=2,split_k=splits)),
              direct_split(x,p,split_k=splits,n_tile=1)):
        torch.testing.assert_close(y,expected,atol=1e-3,rtol=1e-3)


@pytest.mark.parametrize("g",(3,4,5))
@pytest.mark.parametrize("nt",(1,4,8))
@pytest.mark.parametrize("mt",(128,512))
@pytest.mark.parametrize("coalesced",(False,True))
def test_cooperative_builder(cuda,g,nt,mt,coalesced):
    x=torch.randint(-3,4,(33,127),device=cuda).float()
    w=torch.randint(-1,2,(513,127),device=cuda,dtype=torch.int8)
    p=pack_weights(w,g)
    cfg=V2Config(nt,mt,4,True,coalesced,16,True)
    y=fused_v2(x,p,cfg)
    torch.testing.assert_close(y,x@w.float().T,rtol=0,atol=0)


@pytest.mark.parametrize("impl",("fused_fast","direct_tuned"))
def test_fast_graph(cuda,impl):
    x=torch.randn(7,1027,device=cuda)
    w=torch.randint(-1,2,(129,1027),device=cuda,dtype=torch.int8)
    p=pack_weights(w,5)
    fn=direct_ternary_mm if impl.startswith("direct") else vec_lut_mm
    for _ in range(3):
        fn(x,p,impl=impl)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y=fn(x,p,impl=impl)
    for _ in range(3):
        graph.replay()
        torch.testing.assert_close(y,x@w.float().T,rtol=1e-3,atol=1e-3)

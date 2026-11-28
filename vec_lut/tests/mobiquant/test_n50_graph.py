import pytest,torch
from gpu_vec_lut.mobiquant.n50_graph import GraphLiteralCache

def test_restores_and_does_not_cache_cpu_or_tensors():
    original=torch.tensor
    with pytest.raises(RuntimeError):
        with GraphLiteralCache() as cache:
            a=torch.tensor([1.,2.]);b=torch.tensor([1.,2.])
            assert a.data_ptr()!=b.data_ptr() and not cache.cache
            raise RuntimeError('exercise restoration')
    assert torch.tensor is original

@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable: NOT RUN')
def test_graph_literals_preserve_dynamic_input_and_reject_new_constants():
    original=torch.tensor;cache=GraphLiteralCache();x=torch.arange(10,device='cuda',dtype=torch.float32)
    with cache:
        a=torch.tensor(2.,device='cuda');b=torch.tensor(2.,device='cuda')
        assert a.data_ptr()==b.data_ptr()
        stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):y=x*torch.tensor(2.,device='cuda')
        torch.cuda.current_stream().wait_stream(stream);cache.freeze()
        with pytest.raises(ValueError):torch.tensor(3.,device='cuda')
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):y=x*torch.tensor(2.,device='cuda')
    assert torch.tensor is original
    x.add_(1);graph.replay();torch.cuda.synchronize()
    torch.testing.assert_close(y,x*2,atol=0,rtol=0)

import pytest,torch
from gpu_vec_lut.mobiquant.n50_fast import PreparedBinary8V2
from gpu_vec_lut.mobiquant.exporter import synthetic_official_layer,export_official_layer
from gpu_vec_lut.mobiquant.official_structured import OfficialStructuredWeights,official_fp64_oracle
from gpu_vec_lut.mobiquant.chunk_precision import ChunkPrecisionController
pytestmark=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable: NOT RUN')

@pytest.mark.parametrize('n',[1,48,50,56,64])
@pytest.mark.parametrize('rt,mt,mapping,split_table,gamma',[(1,128,0,False,False),(2,64,0,False,False),(2,128,1,True,False),(4,32,1,True,True)])
def test_official_and_graph(n,rt,mt,mapping,split_table,gamma):
    ex=export_official_layer(synthetic_official_layer(k=256,m=33,bias=True,seed=44))
    w=OfficialStructuredWeights.from_export(ex,'cuda');assert (ex.official_z0!=ex.official_z0.round()).any()
    x=torch.randn(n,256,device='cuda');f=PreparedBinary8V2(x,w,official=True,token_reuse=rt,m_tile=mt,prefetch=-1,channel_mapping=mapping,table_split=split_table,precomputed_gamma=gamma)
    d=torch.tensor([4],dtype=torch.int32,device='cuda');stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):f(x,d)
    torch.cuda.current_stream().wait_stream(stream);g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=stream):y=f(x,d)
    for depth in (4,1,3,2):
        x.mul_(-.5);d.fill_(depth);g.replay();torch.cuda.synchronize()
        ref=official_fp64_oracle(x,ex.q,ex.scales[0],ex.official_z0,(torch.arange(4)<depth).expand(n,4),ex.bias)
        torch.testing.assert_close(y.cpu().double(),ref,atol=1e-4,rtol=1e-4)
    with pytest.raises(ValueError,match='Verified'):PreparedBinary8V2(x,w.packed,official=True)

import pytest
import torch
from torch import nn
from gpu_vec_lut.mobiquant.full_ae import export_ae_weight,FullAELinear,replace_linear_aliases
from gpu_vec_lut.mobiquant.official_structured import OfficialStructuredWeights
from gpu_vec_lut.mobiquant.chunk_oracle import chunk_fp64_oracle
from gpu_vec_lut.mobiquant.chunk_precision import ChunkPrecisionController
from gpu_vec_lut.mobiquant.n50_runtime import UniformQuerySession

@pytest.mark.parametrize('k',[32,128,129])
def test_export_tail_bias_once(k):
    torch.manual_seed(71);layer=nn.Linear(k,7)
    ex=export_ae_weight(layer);sw=OfficialStructuredWeights.from_export(ex)
    assert sw.packed.K==k and ex.q.shape==(4,7,k)
    assert torch.equal(ex.bias,layer.bias.detach())
    # Explicit zero-extension must produce identical active digits and affine state.
    padded=nn.Linear((k+127)//128*128,7)
    with torch.no_grad():
        padded.weight.zero_();padded.weight[:,:k].copy_(layer.weight);padded.bias.copy_(layer.bias)
    full=export_ae_weight(padded)
    assert torch.equal(ex.q,full.q[:,:,:k])
    assert torch.equal(ex.scales,full.scales) and torch.equal(ex.official_z0,full.official_z0)
    for d in range(1,5):
        out=chunk_fp64_oracle(torch.zeros(2,k),ex.q,ex.scales,ex.offsets,d,ex.bias)
        torch.testing.assert_close(out,layer.bias.detach().double().expand(2,7),atol=0,rtol=0)

def test_alias_coverage():
    m=nn.Module();m.a=nn.Linear(3,4);m.b=nn.Sequential(m.a)
    old=m.a;new=nn.Identity()
    assert replace_linear_aliases(m,old,new)==2
    assert m.a is new and m.b[0] is new

@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA NOT RUN')
@pytest.mark.parametrize('n,k,m',[(1,1024,3072),(50,32,1024),(50,1024,32),(50,1024,256),(50,2048,1024)])
@torch.inference_mode()
def test_full_ae_shapes(n,k,m):
    torch.manual_seed(72);layer=nn.Linear(k,m,device='cuda')
    ex=export_ae_weight(layer);sw=OfficialStructuredWeights.from_export(ex,'cuda')
    sess=UniformQuerySession(ChunkPrecisionController(torch.full((1,1),4,dtype=torch.int32,device='cuda'),total_steps=10))
    lut=FullAELinear(layer,sw,sess,0,n)
    x=torch.randn(1,n,k,device='cuda');depths=[4,1,3,2]
    for d in depths:
        sess.set_depth(d);sess.begin_query();sess.next_step()
        y=lut(x).reshape(n,m)
        ref=chunk_fp64_oracle(x.reshape(n,k)[:2],ex.q,ex.scales,ex.offsets,d,ex.bias)
        torch.testing.assert_close(y[:2].cpu().double(),ref,atol=1e-4,rtol=1e-4)
        for method in ('dense','direct'):
            other=FullAELinear(layer,sw,sess,0,n,method=method,depth=d)
            torch.testing.assert_close(y,other(x).reshape(n,m),atol=1e-4,rtol=1e-4)
        sess.abort_query()
    with pytest.raises(ValueError,match='Unprepared'):lut(x[:,:0])

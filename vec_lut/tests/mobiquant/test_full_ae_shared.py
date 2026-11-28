import copy
import pytest
import torch
from torch import nn
from gpu_vec_lut.mobiquant.full_ae_shared import mlp_groups, FullAEInstaller

def rows():
    # Deliberately non-adjacent, shuffled projection order.
    return [dict(name='model.layers.0.mlp.action_expert_mlp.' + p, N=50, M=m, K=k)
            for p, m, k in [('down_proj',128,256), ('gate_proj',256,128), ('up_proj',256,128)]]

def test_group_indices():
    assert mlp_groups(rows()) == [('model.layers.0.mlp', (1,2,0))]

@pytest.mark.parametrize('fault', ['missing','duplicate','shape','unknown'])
def test_group_reject(fault):
    r=rows()
    if fault=='missing':r.pop()
    elif fault=='duplicate':r.append(copy.deepcopy(r[0]))
    elif fault=='shape':r[0]['K']=128
    else:r[0]['name']=r[0]['name'].replace('down_proj','mystery')
    with pytest.raises(ValueError):mlp_groups(r)

def test_restore_all_aliases():
    model=nn.Module();model.a=nn.Linear(3,4);model.alias=nn.Sequential(model.a)
    i=FullAEInstaller(model,[dict(name='a')],[None],None)
    old=model.a;new=nn.Identity();model.a=new;model.alias[0]=new
    i.replacements=[(old,new)];i.restore()
    assert model.a is old and model.alias[0] is old and not i.replacements

def test_tuned_requires_explicit_measured_config():
    from gpu_vec_lut.mobiquant.full_ae_shared import TiledFullAELinear
    with pytest.raises(ValueError,match='official CTA'):
        TiledFullAELinear(None,None,None,0,50,dict(backend='direct',official=True))
    model=nn.Module();model.a=nn.Linear(3,4)
    installer=FullAEInstaller(model,[dict(name='a')],[None],None)
    with pytest.raises(ValueError,match='explicit measured'):
        installer.install('lut_shared_tuned',4)

@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA NOT RUN')
@torch.inference_mode()
def test_shared_adapter_depth_and_native_branch():
    from gpu_vec_lut.mobiquant.full_ae import export_ae_weight
    from gpu_vec_lut.mobiquant.official_structured import OfficialStructuredWeights
    from gpu_vec_lut.mobiquant.full_ae_shared import SharedFullAEMLP
    from gpu_vec_lut.mobiquant.chunk_precision import ChunkPrecisionController
    from gpu_vec_lut.mobiquant.n50_runtime import UniformQuerySession
    class Native(nn.Module):
        def __init__(self):super().__init__();self.vlm_mlp=nn.Identity()
        def forward(self,hs):
            assert hs[1] is None
            return [hs[0],None]
    torch.manual_seed(302)
    ws=[OfficialStructuredWeights.from_export(export_ae_weight(nn.Linear(k,m)),'cuda') for k,m in [(128,256),(128,256),(256,128)]]
    sess=UniformQuerySession(ChunkPrecisionController(torch.full((5,1),4,device='cuda',dtype=torch.int32),total_steps=10))
    lut=SharedFullAEMLP(Native(),ws,sess,(4,1,3));x=torch.randn(1,50,128,device='cuda').bfloat16();v=object()
    assert lut([v,None])==[v,None]
    for d in (4,1,3,2):
        sess.set_depth(d);dense=SharedFullAEMLP(Native(),ws,sess,(4,1,3),method='dense',depth=d)
        sess.begin_query();sess.next_step();out=lut([v,x]);assert out[0] is v
        assert set(sess.logical_calls)=={(4,0),(1,0),(3,0)}
        torch.testing.assert_close(out[1],dense([v,x])[1],atol=.001,rtol=.01)
        sess.abort_query()
    with pytest.raises(ValueError,match='Unprepared'):lut([None,x[:,:49]])

import pytest,torch
from gpu_vec_lut.mobiquant.chunk_precision import ChunkPrecisionController
from gpu_vec_lut.mobiquant.n50_runtime import UniformQuerySession

def test_uniform_query_boundary_cpu():
    ctl=ChunkPrecisionController(torch.full((3,1),4,dtype=torch.int32),total_steps=10)
    session=UniformQuerySession(ctl)
    assert (session.plan.levels==4).all()  # initialization fallback
    ptr=session.plan.levels.data_ptr()
    for depth in (4,1,3):
        session.set_depth(depth);session.begin_query()
        with pytest.raises(RuntimeError):session.set_depth(2)
        for step in range(10):
            session.next_step()
            for layer in range(3):assert int(session.level_for(layer))==depth
        session.finish_query(torch.zeros(50,7))
        assert session.plan.levels.data_ptr()==ptr and session.plan.step_group_map==(0,)*10
        assert len(session.logical_calls)==30
    with pytest.raises(ValueError):session.set_depth(0)
    with pytest.raises(ValueError):UniformQuerySession(ChunkPrecisionController(torch.full((3,3),4,dtype=torch.int32),total_steps=10))

def test_joint_preserves_backbone_dtype_and_vlm_branch(monkeypatch):
    from types import SimpleNamespace
    from torch import nn
    from gpu_vec_lut.mobiquant import n50_runtime
    class Native(nn.Module):
        def __init__(self):
            super().__init__();self.vlm_mlp=nn.Module();self.vlm_mlp.down_proj=nn.Linear(2,2,dtype=torch.bfloat16)
        def forward(self,hidden):
            v,h=hidden
            assert h is None
            return [None if v is None else v+1,None]
    # The integration contract is CPU-testable independently of CUDA LUT math.
    monkeypatch.setattr(n50_runtime,'PreparedV2MLP',lambda *args,**kwargs:lambda x,d:x*2)
    ctl=ChunkPrecisionController(torch.full((3,1),4,dtype=torch.int32),total_steps=10)
    session=UniformQuerySession(ctl);native=Native()
    w=SimpleNamespace(packed=SimpleNamespace(K=2,device='cpu'))
    joint=n50_runtime.V2JointModelMLP(native,[w,w,w],session,0)
    assert joint.vlm_mlp is native.vlm_mlp
    assert joint.vlm_mlp.down_proj.weight.dtype==torch.bfloat16
    v=torch.ones(1,2,2);h=torch.ones(1,50,2,dtype=torch.bfloat16)
    session.begin_query();session.next_step()
    vout,hout=joint([v,h])
    assert torch.equal(vout,v+1) and torch.equal(hout,h*2) and hout.dtype==h.dtype
    assert len(session.logical_calls)==3
    assert joint([v,None])[1] is None

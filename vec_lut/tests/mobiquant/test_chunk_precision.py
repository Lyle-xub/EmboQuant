import pytest
import torch
from gpu_vec_lut.mobiquant.chunk_precision import (
    PreviousChunkPrecisionPredictor,ChunkPrecisionController,
    smallest_acceptable_depth,
)
from gpu_vec_lut.mobiquant import pack_mobislices,reference_mobislice_mm,lut_reference_mm
from gpu_vec_lut.mobiquant.chunk_lut import chunk_vector_lut_reference


def test_no_token_router_and_group_scheduling():
    defaults=torch.tensor([[1,2,4],[4,3,2]],dtype=torch.int32)
    control=ChunkPrecisionController(defaults,total_steps=10)
    plan=control.begin_query()
    assert plan.step_group_map == (0,0,0,0,1,1,1,2,2,2)
    assert plan.level_for(0,0).item()==1
    assert plan.level_for(0,4).item()==2
    assert plan.level_for(0,9).item()==4
    for step in range(10):
        mask=plan.broadcast_mask(0,step,50)
        assert mask.shape==(50,4)
        assert bool(mask[:,0].all())
        assert torch.equal(mask[0].expand_as(mask),mask)
    assert not torch.equal(defaults[0],defaults[1])


def test_chunk_mask_matches_independent_reference():
    torch.manual_seed(4)
    e,m,k,n=4,7,19,50
    q=torch.randint(0,4,(e,m,k),dtype=torch.uint8)
    s=torch.rand(e,m,1)+0.1
    a=-0.2*s
    w=pack_mobislices(q,s,a,bias=torch.randn(m)*0.01)
    x=torch.randn(n,k)
    levels=torch.tensor([[1,3,4]],dtype=torch.int32)
    plan=ChunkPrecisionController(levels,total_steps=3).begin_query()
    for step,depth in enumerate((1,3,4)):
        mask=plan.broadcast_mask(0,step,n)
        ref=reference_mobislice_mm(x,w,fixed_slices=depth)
        torch.testing.assert_close(reference_mobislice_mm(x,w,mask),ref,rtol=1e-5,atol=1e-5)
        torch.testing.assert_close(lut_reference_mm(x,w,mask),ref,rtol=1e-5,atol=1e-5)
        torch.testing.assert_close(chunk_vector_lut_reference(x,w,depth),ref,rtol=1e-5,atol=1e-5)


def test_predictor_is_explicitly_required_and_device_only():
    defaults=torch.full((2,3),4,dtype=torch.int32)
    pred=PreviousChunkPrecisionPredictor(layers=2)
    ctl=ChunkPrecisionController(defaults,total_steps=10,predictor=pred,learned_enabled=True)
    # Untrained model MUST NOT be used as a deployed inference predictor.
    # This test only checks shape and deterministic tensor behavior.
    pred.eval()
    prev=torch.randn(50,7)
    plan=ctl.begin_query(prev)
    assert plan.levels.dtype==torch.int32 and tuple(plan.levels.shape)==(2,3)
    assert ((plan.levels>=1)&(plan.levels<=4)).all()
    with pytest.raises(ValueError):ctl.begin_query(torch.randn(49,7))
    pred.train()
    with pytest.raises(ValueError):ctl.begin_query(prev)
    ctl_static=ChunkPrecisionController(defaults,total_steps=10)
    ctl_untrained=ChunkPrecisionController(defaults,total_steps=10,predictor=pred)
    assert torch.equal(ctl_untrained.begin_query(prev).levels,defaults)
    assert torch.equal(ctl_static.begin_query(prev).levels,defaults)


def test_oracle_threshold_requires_no_monotonicity():
    errors=torch.tensor([[.01,.02,.003,.0002],[.9,.8,.7,.6],[.1,.3,.2,.4]])
    idx=smallest_acceptable_depth(errors,.015)
    assert idx.tolist()==[1,4,4]


def test_invalid_levels():
    with pytest.raises(ValueError):ChunkPrecisionController(torch.tensor([[0,2,4]]),total_steps=10)
    with pytest.raises(ValueError):ChunkPrecisionController(torch.tensor([[1,2,5]]),total_steps=10)
    with pytest.raises(ValueError):ChunkPrecisionController(torch.tensor([[1,2,3]]),total_steps=0)

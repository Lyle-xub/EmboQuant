"""Additional CPU contract tests; patch tests and previous suites stay intact."""
import pytest
import torch
from gpu_vec_lut.mobiquant.chunk_precision import ChunkPrecisionController, ChunkPrecisionPlan


@pytest.mark.parametrize('depth', [1,2,3,4])
def test_all_depths_three_groups_cpu(depth):
    levels=torch.tensor([[depth,4,1],[2,depth,3]],dtype=torch.int32)
    ctl=ChunkPrecisionController(levels,total_steps=10)
    plan=ctl.begin_query()
    assert plan.levels.data_ptr()!=levels.data_ptr()
    for layer in range(2):
        for step in range(10):
            mask=plan.broadcast_mask(layer,step,50)
            assert torch.equal(mask,mask[:1].expand_as(mask))
            assert mask[0].sum()==levels[layer,plan.step_group_map[step]]
    pointer=plan.levels.data_ptr()
    ctl.begin_query(torch.randn(50,7))
    assert ctl.begin_query().levels.data_ptr()==pointer
    assert torch.equal(plan.levels,levels)


@pytest.mark.parametrize('shape', [(0,3),(2,0),(3,),()])
def test_empty_or_wrong_shape_cpu(shape):
    with pytest.raises(ValueError):
        ChunkPrecisionController(torch.empty(shape,dtype=torch.int32),total_steps=10)


@pytest.mark.parametrize('mapping', [(0,), (0,1,3), (-1,0,1)])
def test_mapping_validated_before_inference(mapping):
    with pytest.raises(ValueError):
        ChunkPrecisionController(torch.ones((2,3),dtype=torch.int32),total_steps=3,step_group_map=mapping)


@pytest.mark.parametrize('bad', [0,5])
def test_public_cpu_plan_rejects_invalid_depth(bad):
    with pytest.raises(ValueError):
        ChunkPrecisionPlan(torch.tensor([[bad]],dtype=torch.int32),1,4,(0,))


def test_defaults_cannot_alias_caller_mutation():
    levels=torch.full((1,3),4,dtype=torch.int32)
    ctl=ChunkPrecisionController(levels,total_steps=10)
    levels.zero_()
    assert torch.all(ctl.begin_query().levels==4)

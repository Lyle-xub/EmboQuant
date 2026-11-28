import dataclasses
import pytest
import torch
from gpu_vec_lut.mobiquant.chunk_precision import ChunkPrecisionController
from gpu_vec_lut.mobiquant.task_phase_precision import (
    TaskPhaseContext, FixedDepthRouter, SequenceDepthRouter, OraclePhaseRouter,
    RuleBasedRouter, LearnedPhaseRouter, copy_uniform_depth)


def context(q=0, **kw):
    d = dict(episode_id='e', query_id=q, action_index=q*10,
             observation_timestamp=float(q), state=(0.,)*8, instruction='pick object')
    return TaskPhaseContext(**(d | kw))


@pytest.mark.parametrize('d', [0, 5, -1, True, 1.2])
def test_bad_cpu_depth(d):
    with pytest.raises(ValueError):
        FixedDepthRouter(d)


def test_stable_uniform_plan_and_device_guard():
    c = ChunkPrecisionController(torch.full((54, 1), 4, dtype=torch.int32), total_steps=10)
    p = c.begin_query(); ptr = p.levels.data_ptr()
    for d in [1, 1, 2, 4, 4, 3, 1]:
        copy_uniform_depth(c, d)
        assert c.begin_query() is p and p.levels.data_ptr() == ptr
        for step in range(10):
            for layer in range(54):
                assert p.level_for(layer, step).item() == d
    for d in [0, 5, -100]:
        with pytest.raises(ValueError):copy_uniform_depth(c, torch.tensor([d], dtype=torch.int32))


def test_uniform_matrix_adapter_and_nonuniform_rejection():
    from gpu_vec_lut.mobiquant.task_phase_precision import TaskPhasePrecisionAdapter
    c=ChunkPrecisionController(torch.full((3,1),4,dtype=torch.int32),total_steps=2)
    adapter=TaskPhasePrecisionAdapter(c);p=adapter.before_query(torch.full((3,1),2,dtype=torch.int32))
    assert p.levels.eq(2).all()
    with pytest.raises(ValueError):adapter.before_query(torch.tensor([[1],[2],[1]],dtype=torch.int32))
    two=ChunkPrecisionController(torch.ones((2,1),dtype=torch.int32),total_steps=2,slices=2)
    with pytest.raises(ValueError):TaskPhasePrecisionAdapter(two)


def test_oracle_hysteresis_unknown_and_timestamp():
    r = OraclePhaseRouter({'FREE_MOTION': 1, 'PRECONTACT': 4})
    c = context(phase='FREE_MOTION', phase_timestamp=0., phase_confidence=1., privileged=True)
    assert r.decide(c, None).depth == 4
    assert r.decide(c, None).depth == 1
    assert r.decide(dataclasses.replace(c, phase='PRECONTACT'), None).depth == 4
    for changes in [{'privileged': False}, {'phase': 'UNKNOWN'}, {'phase_confidence': float('nan')},
                    {'phase_confidence': .2}, {'phase_timestamp': 1.}]:
        assert r.decide(dataclasses.replace(c, **changes), None).depth == 4


def test_rule_ignores_privilege_and_untrained_fails():
    r = RuleBasedRouter(); p = torch.zeros(50, 7)
    c = context(executed_history=((0.,)*7,))
    assert r.decide(c, p).depth.item() == 3
    assert r.decide(dataclasses.replace(c, privileged=True, phase='CONTACT_OR_GRASP'), p).depth.item() == 3
    p[4, 6] = float('nan')
    assert r.decide(c, p).depth.item() == 4
    with pytest.raises(NotImplementedError):
        LearnedPhaseRouter()

import dataclasses
import pytest
import torch
from gpu_vec_lut.mobiquant.chunk_precision import ChunkPrecisionController
from gpu_vec_lut.mobiquant.task_phase_runtime import TaskPhaseSession
from gpu_vec_lut.mobiquant.task_phase_precision import FixedDepthRouter, SequenceDepthRouter, OraclePhaseRouter
from gpu_vec_lut.mobiquant.task_phase_precision import TaskPhaseContext


def context(q=0, **kw):
    return TaskPhaseContext(**(dict(episode_id='e',query_id=q,action_index=q*10,
        observation_timestamp=float(q),state=(0.,)*8,instruction='pick object') | kw))


def session(router):
    s = TaskPhaseSession(ChunkPrecisionController(torch.full((54,1),4,dtype=torch.int32), total_steps=10), router)
    s.reset('e')
    return s


def complete(s, value=0.):
    for _ in range(10):
        s.next_step()
        for layer in range(54):
            s.level_for(layer)
    s.finish_query(torch.full((50,7), value))


def test_actual_sequence_query_boundary():
    seq = [1,1,2,4,4,3,1]; s = session(SequenceDepthRouter(seq)); ptr = s.plan.levels.data_ptr()
    for q,d in enumerate(seq):
        s.stage_context(context(q)); s.begin_query()
        assert s.plan.levels.eq(d).all() and s.plan.levels.data_ptr() == ptr
        with pytest.raises(RuntimeError):
            s.stage_context(context(q))
        with pytest.raises(RuntimeError):
            s.begin_query()
        complete(s, q)
        assert len(s.layer_calls) == 540 and set(s.layer_calls.values()) == {1}
        assert s.previous_complete_chunk.shape == (50,7)
    assert len(s.decisions) == len(seq)


def test_first_reset_missing_stale_abort_nonfinite():
    s = session(OraclePhaseRouter({'FREE_MOTION':1}, lower_after=1))
    c = context(phase='FREE_MOTION',phase_timestamp=0.,phase_confidence=1.,privileged=True)
    s.stage_context(c); s.begin_query(); assert s.plan.levels.eq(4).all(); complete(s)
    with pytest.raises(ValueError):
        s.stage_context(c)
    c = dataclasses.replace(c, query_id=1, observation_timestamp=1., phase_timestamp=1.)
    s.stage_context(c); s.begin_query(); assert s.plan.levels.eq(1).all()
    before=s.previous_complete_chunk
    s.abort_query(); assert s.previous_complete_chunk is before
    c = dataclasses.replace(c, observation_timestamp=2., phase_timestamp=2.)
    s.stage_context(c); s.begin_query(); assert s.plan.levels.eq(4).all()
    with pytest.raises(FloatingPointError):
        complete(s,float('nan'))
    assert s.previous_complete_chunk is before and not s.active
    s.reset('new'); assert s.previous_complete_chunk is None
    s.begin_query(); assert s.plan.levels.eq(4).all(); complete(s)


def test_cached_action_manager_only_routes_at_chunk_boundary():
    from types import SimpleNamespace
    flashvla_manager = pytest.importorskip("flashvla.async_manager", reason="Requires the FlashVLA integration environment")
    s=session(FixedDepthRouter(2))
    class Policy(torch.nn.Module):
        config=SimpleNamespace(n_action_steps=10, action_feature=SimpleNamespace(shape=(7,)),type='pi05')
        def __init__(self):
            super().__init__(); self.p=torch.nn.Parameter(torch.zeros(1))
        def reset(self):
            pass
        def predict_action_chunk(self, batch):
            s.begin_query(); complete(s); return s.previous_complete_chunk[:10].unsqueeze(0)
    m=flashvla_manager.AsyncStreamingActionManager(Policy(),overlap_steps=0); m.reset()
    for step in range(25):
        if m.needs_observation():
            s.stage_context(context(s.query_index)); m.act({})
        else:
            count=len(s.decisions);m.pop_cached_action();assert len(s.decisions)==count
    assert len(s.decisions)==3


@pytest.mark.parametrize('changes', [{'state':(float('nan'),)}, {'observation_valid':False},
                                   {'observation_timestamp':float('nan')}, {'state':()}, {'instruction':''}])
def test_invalid_observation_never_reuses_low_depth(changes):
    s=session(FixedDepthRouter(1));s.stage_context(context(0));s.begin_query();complete(s)
    s.stage_context(context(1,**changes));s.begin_query();assert s.plan.levels.eq(4).all();complete(s)


def test_pending_context_and_wrong_episode_are_rejected():
    s=session(FixedDepthRouter(1))
    with pytest.raises(ValueError):s.stage_context(context(episode_id='old'))
    s.stage_context(context())
    with pytest.raises(RuntimeError):s.stage_context(context())


def test_router_refusal_and_arbitrary_horizon():
    class Refuse(FixedDepthRouter):
        def decide(self,*args):return None
    s=TaskPhaseSession(ChunkPrecisionController(torch.full((2,1),4,dtype=torch.int32),total_steps=2),Refuse(1),horizon=12,action_dim=3)
    s.reset('e');s.stage_context(context());s.begin_query();assert s.plan.levels.eq(4).all()
    for _ in range(2):s.next_step();s.level_for(0)
    s.finish_query(torch.zeros(12,3));assert s.previous_complete_chunk.shape==(12,3)
    assert s.decisions[-1]['reason']=='router_refused_prediction'


def test_non_oracle_router_cannot_read_simulator_phase():
    class Observe(FixedDepthRouter):
        def decide(self,c,previous):
            assert not c.privileged and c.phase=='UNKNOWN' and c.phase_timestamp is None
            assert c.state==(0.,)*8 and c.instruction=='pick object'
            return super().decide(c,previous)
    s=session(Observe(1));s.stage_context(context(phase='PRECONTACT',phase_timestamp=0.,phase_confidence=1.,privileged=True))
    s.begin_query();complete(s);assert s.plan.levels.eq(1).all()

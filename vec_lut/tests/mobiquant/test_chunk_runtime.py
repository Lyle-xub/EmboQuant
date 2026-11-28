import pytest
import torch
from gpu_vec_lut.mobiquant.chunk_precision import ChunkPrecisionController,PreviousChunkPrecisionPredictor
from gpu_vec_lut.mobiquant.chunk_runtime import ChunkInferenceSession,PI05ChunkContext,action_error_metrics


def session():
    return ChunkInferenceSession(ChunkPrecisionController(torch.tensor([[4,3,2]],dtype=torch.int32),total_steps=3))


def test_complete_previous_chunk_only_and_abort():
    s=session();s.begin_query()
    with pytest.raises(RuntimeError):s.finish_query(torch.zeros(50,7))
    with pytest.raises(RuntimeError):s.begin_query()
    for depth in (4,3,2):s.next_step();assert s.level_for(0).item()==depth
    with pytest.raises(ValueError):s.finish_query(torch.zeros(10,7))
    a=torch.randn(50,7);expected=a.clone();s.finish_query(a);a.zero_()
    torch.testing.assert_close(s.previous_complete_chunk,expected)
    pointer=s.plan.levels.data_ptr();s.begin_query()
    assert s.plan.levels.data_ptr()==pointer
    s.abort_query();torch.testing.assert_close(s.previous_complete_chunk,expected)
    s.reset();assert s.previous_complete_chunk is None


def test_adapter_observes_full_horizon_before_public_prefix():
    s=session()
    class Model:
        def denoise_step(self,x):return x+1
        def sample_actions(self,noise):
            for _ in range(3):noise=self.denoise_step(noise)
            return noise,None
    model=Model();adapter=PI05ChunkContext(model,s).attach()
    all_actions,_=model.sample_actions(torch.zeros(1,50,9))
    public_prefix=all_actions[:,:10,:7]
    assert public_prefix.shape==(1,10,7)
    assert s.previous_complete_chunk.shape==(50,7)
    assert (s.previous_complete_chunk==3).all()
    adapter.detach();assert not adapter.attached


def test_uncalibrated_predictor_not_deployed():
    pred=PreviousChunkPrecisionPredictor(layers=1).eval()
    ctl=ChunkPrecisionController(torch.full((1,3),4,dtype=torch.int32),total_steps=3,predictor=pred,learned_enabled=True)
    with pytest.raises(ValueError,match='provenance'):ChunkInferenceSession(ctl)


def test_action_metrics_check_suffix_and_temporal_errors():
    ref=torch.zeros(50,7);a=ref.clone();a[-1]=1
    out=action_error_metrics(a,ref)
    assert out['executed_prefix_rmse']==0 and out['action_rmse']>0
    assert out['difference_1_rmse']>0 and out['difference_3_rmse']>0
    same=action_error_metrics(ref,ref)
    assert all(v==0 for v in same.values())

"""Causal query lifecycle and explicit VLA linear integration for chunk plans.

The original per-token RoutedAMV and automatic dispatch are not modified.
Static levels are an experimental policy, not a calibrated task predictor.
"""
import torch
from torch import nn
from .chunk_lut import PreparedChunkVecLUT, PreparedChunkFusedVecLUT, PreparedChunkFusedOptimized


class ChunkInferenceSession:
    def __init__(self,controller,*,horizon=50,action_dim=7,predictor_provenance=None):
        if horizon<=0 or action_dim<=0:raise ValueError('Positive chunk dimensions required')
        if controller.learned_enabled:
            required=('checkpoint_id','calibration_dataset','held_out_evaluation')
            if not predictor_provenance or not all(predictor_provenance.get(k) for k in required):
                raise ValueError('Learned VLA routing requires explicit calibrated checkpoint and held-out provenance')
        self.controller=controller;self.horizon=horizon;self.action_dim=action_dim
        self.previous_complete_chunk=None;self.active=False;self.step_index=-1;self.query_index=0
        self.plan=controller.begin_query()

    def begin_query(self):
        if self.active:raise RuntimeError('Finish or abort the current query before starting another')
        self.plan=self.controller.begin_query(self.previous_complete_chunk)
        self.active=True;self.step_index=-1
        return self.plan

    def next_step(self):
        if not self.active:raise RuntimeError('No active action query')
        if self.step_index+1>=self.plan.total_steps:raise RuntimeError('Too many denoising steps')
        self.step_index+=1

    def level_for(self,layer):
        if not self.active or self.step_index<0:raise RuntimeError('Linear call outside active denoising step')
        return self.plan.level_for(layer,self.step_index)

    def finish_query(self,complete_chunk):
        if not self.active or self.step_index!=self.plan.total_steps-1:
            raise RuntimeError('Cannot publish an unfinished action chunk')
        if complete_chunk.shape!=(self.horizon,self.action_dim):
            raise ValueError('Full action horizon required, not the executed prefix')
        if complete_chunk.device!=self.plan.levels.device:raise ValueError('Chunk/plan device mismatch')
        self.previous_complete_chunk=complete_chunk.detach().float().clone()
        self.active=False;self.query_index+=1

    def abort_query(self):
        self.active=False;self.step_index=-1

    def reset(self):
        if self.active:raise RuntimeError('Cannot reset an active query')
        self.previous_complete_chunk=None;self.query_index=0;self.step_index=-1


class ChunkLUTLinear(nn.Module):
    """One actual AE projection, FP32 LUT with explicit mixed-model boundary.

    The surrounding native model can be BF16; returning to its input dtype is
    explicit and must be reported separately from the strict FP32 layer study.
    """
    def __init__(self,packed,session,layer_index,*,backend='fused_opt',config=None,structure=None):
        super().__init__()
        self.p=packed;self.session=session;self.layer_index=layer_index
        self.in_features=packed.K;self.out_features=packed.M
        classes={'global':PreparedChunkVecLUT,'fused':PreparedChunkFusedVecLUT,'fused_opt':PreparedChunkFusedOptimized}
        if backend not in classes and backend not in ('fused_official','fused_streamed'):raise ValueError('Explicit LUT backend required')
        x=torch.empty(session.horizon,packed.K,device=packed.device,dtype=torch.float32)
        if backend in ('fused_official','fused_streamed'):
            from .chunk_lut import PreparedChunkOfficialFused,PreparedChunkOfficialStreamed
            if structure is None or structure.packed is not packed:raise ValueError('Matching verified official structure required')
            cls=PreparedChunkOfficialFused if backend=='fused_official' else PreparedChunkOfficialStreamed
            self.prepared=cls(x,structure,**(config or {}))
        else:
            self.prepared=classes[backend](x,packed,**(config or {}))

    def forward(self,x):
        if x.numel()!=self.session.horizon*self.in_features or x.shape[-1]!=self.in_features:
            raise ValueError('ChunkLUTLinear requires one complete fixed-horizon chunk')
        dtype=x.dtype;shape=x.shape[:-1]
        y=self.prepared(x.reshape(self.session.horizon,self.in_features).float().contiguous(),
                        self.session.level_for(self.layer_index))
        return y.reshape(*shape,self.out_features).to(dtype)


class PI05ChunkContext:
    """Wrap existing PI05 model methods without editing upstream source.

    sample_actions returns the complete latent horizon before predict_action_chunk
    truncates it to consumed actions. Only the completed full horizon is retained.
    """
    def __init__(self,model,session):
        self.model=model;self.session=session
        self.sample=model.sample_actions;self.denoise=model.denoise_step
        self.attached=False

    def attach(self):
        if self.attached:raise RuntimeError('Already attached')
        def sample(*args,**kwargs):
            count=kwargs.get('num_steps')
            if count is not None and count!=self.session.plan.total_steps:
                raise ValueError('Denoising schedule differs from precision plan')
            self.session.begin_query()
            try:
                result=self.sample(*args,**kwargs)
                actions=result[0] if isinstance(result,tuple) else result
                if actions.ndim!=3 or actions.shape[0]!=1:raise ValueError('Batch-one full chunk required')
                self.session.finish_query(actions[0,:,:self.session.action_dim])
                return result
            except BaseException:
                self.session.abort_query();raise
        def denoise(*args,**kwargs):
            self.session.next_step();return self.denoise(*args,**kwargs)
        self.model.sample_actions=sample;self.model.denoise_step=denoise;self.attached=True
        return self

    def detach(self):
        if self.session.active:raise RuntimeError('Cannot detach mid-query')
        if self.attached:
            self.model.sample_actions=self.sample;self.model.denoise_step=self.denoise;self.attached=False


def action_error_metrics(actual,reference,executed_prefix=10):
    """Offline action-space proxies; not task success or physical jerk claims."""
    a=actual.detach().cpu().double();r=reference.detach().cpu().double()
    if a.shape!=r.shape or a.ndim!=2:raise ValueError('Matching full [H,action_dim] chunks required')
    if not 1<=executed_prefix<=a.shape[0]:raise ValueError('Invalid executed prefix')
    d=a-r
    result=dict(action_rmse=d.square().mean().sqrt().item(),max_abs=d.abs().max().item(),
                max_step_l2=d.norm(dim=-1).max().item(),
                executed_prefix_rmse=d[:executed_prefix].square().mean().sqrt().item())
    weights=torch.ones(a.shape[0],dtype=torch.float64);weights[:executed_prefix]=2
    result['prefix_weighted_rmse']=((d.square().mean(-1)*weights).sum()/weights.sum()).sqrt().item()
    for order in (1,2,3):
        result[f'difference_{order}_rmse']=torch.diff(d,n=order,dim=0).square().mean().sqrt().item() if a.shape[0]>order else None
    return result

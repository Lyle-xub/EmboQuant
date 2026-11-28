"""Opt-in query-uniform integration. Existing RoutedAMV/auto remain unchanged."""
import torch
from torch import nn
from .n50_fast import PreparedBinary8V2
from .n50_mlp import PreparedV2MLP
from .chunk_runtime import ChunkInferenceSession

class UniformQuerySession(ChunkInferenceSession):
    def __init__(self,controller,**kwargs):
        if controller.default_levels.shape[1]!=1 or any(controller.step_group_map):raise ValueError('Exactly one denoising group required')
        super().__init__(controller,**kwargs);self.logical_calls={}
    def begin_query(self):
        self.logical_calls={};return super().begin_query()
    def level_for(self,layer):
        d=super().level_for(layer);key=(layer,self.step_index)
        self.logical_calls[key]=self.logical_calls.get(key,0)+1
        return d
    def set_depth(self,depth):
        if self.active:raise RuntimeError('Precision cannot change inside a query')
        if not isinstance(depth,int) or not 1<=depth<=4:raise ValueError('Depth must be 1..4')
        # Only a physical query boundary may update this uniform fallback/plan.
        self.controller.default_levels.fill_(depth)

class V2Linear(nn.Module):
    def __init__(self,structure,session,index,*,backend='v2_base',config=None):
        super().__init__();self.session=session;self.index=index;self.p=structure.packed
        self.in_features=self.p.K;self.out_features=self.p.M
        self.prepared=PreparedBinary8V2(torch.empty(50,self.p.K,device=self.p.device),structure,backend=backend,**dict(dict(official=True,prefetch=-1,token_reuse=2,split_k=16),**(config or {})))
    def forward(self,x):
        shape=x.shape[:-1];dtype=x.dtype
        xx=x.reshape(50,self.p.K).float().contiguous()
        return self.prepared(xx,self.session.level_for(self.index)).reshape(*shape,self.p.M).to(dtype)

class V2JointModelMLP(nn.Module):
    """Preserve native VLM branch; combine the AE Gate/Up only.

    Caller must use UniformQuerySession.set_depth, which chooses the same depth
    for all projections. Native mixed-model rounding boundaries are explicit.
    """
    def __init__(self,original,weights,session,first_layer,*,joint_config=None,down_backend='v2_base',down_config=None):
        super().__init__();self.original=original;self.session=session;self.first=first_layer
        if len(weights)!=3:raise ValueError('Gate, Up, Down required')
        self.prepared=PreparedV2MLP(torch.empty(50,weights[0].packed.K,device=weights[0].packed.device),*weights,bf16_boundary=True,joint_config=joint_config,down_backend=down_backend,down_config=down_config)
    @property
    def vlm_mlp(self):
        # PI05.backbone_dtype inspects this public native branch during denoise.
        # Forward remains the wrapped original VLM; do not duplicate parameters.
        return self.original.vlm_mlp
    def forward(self,hidden_states):
        vh,hs=hidden_states
        v=self.original([vh,None])[0]
        if hs is None or hs.shape[1]==0:return [v,hs]
        d=self.session.level_for(self.first)
        # These are logical projection/depth trace entries. Gate/Up execute in
        # ONE physical LUT kernel, not two independent launches.
        self.session.level_for(self.first+1);self.session.level_for(self.first+2)
        y=self.prepared(hs.reshape(50,-1).float().contiguous(),d)
        return [v,y.reshape(*hs.shape[:-1],y.shape[-1]).to(hs.dtype)]

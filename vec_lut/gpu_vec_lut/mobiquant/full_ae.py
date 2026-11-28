"""Opt-in complete PI05 AE static-linear coverage; no hidden Dense fallback.

The official *weight* quantizer is used without its per-slice bias repetition.
Original model bias is added exactly once. Short K is zero-extended for official
QG128 calibration, then unused digits are removed. Inference keeps original K.
"""
import torch
from torch import nn
from .exporter import official_classes,export_official_layer
from .official_structured import OfficialStructuredWeights
from .n50_fast import PreparedBinary8V2

@torch.no_grad()
def export_ae_weight(linear,checkpoint_ref=None):
    k,m=linear.in_features,linear.out_features
    kp=(k+127)//128*128
    base=nn.Linear(kp,m,bias=False,dtype=torch.float32,device='cpu')
    base.weight.zero_();base.weight[:,:k].copy_(linear.weight.detach().float().cpu())
    quant=official_classes()['QuantMoE'](base,weight_quant_params=dict(n_bits=2,group_size=128,symmetric=False,lwc=True,dynamic_method='per_channel'),bit_list=[2]*4,disable_input_quant=True).eval()
    quant.temp_weight,quant.temp_bias=quant.weight.detach(),None
    quant.weight_quantizer(quant.temp_weight);quant.use_temporary_parameter=True
    quant.stage_config=dict(stage_type='buildq_routed',slice_bit_list=[2]*4)
    quant.Mask_Router.global_threshold=-float('inf')
    ex=export_official_layer(quant,checkpoint_ref=checkpoint_ref)
    ex.q=ex.q[:,:,:k].contiguous()
    ex.bias=None if linear.bias is None else linear.bias.detach().float().cpu().contiguous()
    ex.metadata.update(bias_fold='original PI05 bias once; weight-only official quantization, not upstream QuantMoE biased-forward equivalence',
                       original_K=k,calibration_K=kp,tail_policy='zero-extend weight to QG128 for official calibration; remove padded digits; no runtime X padding',
                       calibration='weight-only; no task-trained LWC/LET/router')
    return ex

def lut_config(n):
    # Frozen, bounded choice. N1 has no second token to reuse; no auto dispatch.
    return dict(backend='cta_interleaved',official=True,prefetch=-1,split_k=16,
                warps=4,token_reuse=1 if n==1 else 2,m_tile=256)

class FullAELinear(nn.Module):
    """Shape-frozen adapter. All casts/layout/reduction are inside forward.

    Original weight remains resident only for native dtype introspection and
    controlled baseline switching; it is never read by this forward's math.
    Unknown batch/token shapes fail rather than compiling or falling back.
    """
    def __init__(self,original,structure,session,index,n,*,method='lut',depth=4):
        super().__init__();self.session=session;self.index=index;self.n=n;self.method=method
        self.in_features=structure.packed.K;self.out_features=structure.packed.M
        self.register_buffer('weight',original.weight.detach(),persistent=False)
        self.p=structure.packed;self.fixed_depth=depth
        x=torch.empty(n,self.in_features,device=self.p.device,dtype=torch.float32)
        if method=='lut':self.prepared=PreparedBinary8V2(x,structure,**lut_config(n))
        elif method=='direct':
            from .api import PreparedAMV
            self.prepared=PreparedAMV(x,self.p,fixed_slices=depth,impl='direct_packed_coalesced')
        elif method=='dense':
            from .reference import dequantize
            self.dense_weight=dequantize(self.p)[:depth].sum(0).T.contiguous()
        else:raise ValueError('Explicit lut/direct/dense required')
    def forward(self,x):
        if x.shape[-1]!=self.in_features or x.numel()!=self.n*self.in_features:
            raise ValueError('Unprepared AE shape; no fallback or online repack')
        shape=x.shape[:-1];dtype=x.dtype;xx=x.reshape(self.n,self.in_features).float().contiguous()
        level=self.session.level_for(self.index)
        if self.method=='lut':y=self.prepared(xx,level)
        elif self.method=='direct':y=self.prepared(xx)
        else:
            y=xx@self.dense_weight
            if self.p.bias is not None:y=y+self.p.bias
        return y.reshape(*shape,self.out_features).to(dtype)

def replace_linear_aliases(model,original,replacement):
    """Replace every shared registration, not only the first named_modules path."""
    count=0
    for parent in list(model.modules()):
        for name,child in list(parent._modules.items()):
            if child is original:setattr(parent,name,replacement);count+=1
    if not count:raise ValueError('Original Linear is not registered in model')
    return count

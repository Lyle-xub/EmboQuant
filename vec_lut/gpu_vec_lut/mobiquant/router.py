"""Independent residual routing. Generic > and official >= stay explicit."""
import torch
from torch import nn

def router_scores_to_mask(scores,delta=0.,base_always_on=True):
    if scores.ndim!=2 or not 1<=scores.shape[1]<=4 or scores.shape[0]==0:
        raise ValueError("scores must be nonempty [N,E], E=1..4")
    if scores.dtype!=torch.float32 or not scores.is_contiguous():
        raise TypeError("scores must be contiguous FP32")
    if not base_always_on: raise ValueError("AMV-LUT requires base_always_on=True")
    if isinstance(delta,torch.Tensor):
        if delta.device!=scores.device or delta.dtype!=torch.float32:
            raise ValueError("threshold device/dtype must match scores")
        if tuple(delta.shape) not in ((),(scores.shape[1],),(1,scores.shape[1]),(scores.shape[0],1),tuple(scores.shape)):
            raise ValueError("threshold must be scalar, per-slice or explicitly broadcast per-token")
    mask=scores>delta
    mask[:,0]=True
    return mask.contiguous()

class OfficialRouterAdapter(nn.Module):
    """Execute the pinned official MLP and threshold strategy, preserving ties.

    Uses its two linear maps without training-only sigmoid/collected input copies.
    The source module must be eval; its calibrated threshold or target args apply.
    Actual pretrained router weights are an independent integration requirement.
    """
    def __init__(self,gate):
        super().__init__()
        if gate.training: raise ValueError("Official router must be in eval mode")
        self.gate=gate

    def scores_and_mask(self,x):
        if x.ndim!=2 or x.dtype!=torch.float32 or not x.is_contiguous():
            raise ValueError("Router input must be contiguous FP32 [N,K]")
        if self.gate.training: raise ValueError("Official router must remain in eval mode")
        scores=self.gate.router(x)
        self.gate.scores=scores
        delta=self.gate._compute_eval_threshold()
        residual=scores>=delta
        mask=torch.cat((torch.ones((x.shape[0],1),device=x.device,dtype=torch.bool),residual),1)
        return scores,mask

    def forward(self,x): return self.scores_and_mask(x)[1]

def route_statistics(mask):
    if mask.ndim!=2 or mask.dtype!=torch.bool or not mask[:,0].all().item():
        raise ValueError("Expected a legal independent mask")
    bits=(mask[:,1:].long()*(2**torch.arange(mask.shape[1]-1,device=mask.device))).sum(1)
    return dict(avg_bits=2*mask.sum(1).float().mean().item(),
                pattern_counts=torch.bincount(bits,minlength=2**(mask.shape[1]-1)).cpu().tolist())

class RoutedAMV:
    """Whole layer boundary: official MLP + threshold + transpose + CUDA kernel.

    The adapter constructs a guaranteed-true base column; no CPU mask validation
    round trip occurs here. No pretrained checkpoint or full-model claim implied.
    """
    def __init__(self,x,p,router,*,impl="auto",legacy_fused=False,**config):
        from .api import PreparedAMV
        if not isinstance(router,OfficialRouterAdapter):
            raise TypeError("RoutedAMV requires an OfficialRouterAdapter")
        if legacy_fused:
            if impl != "auto": raise ValueError("legacy_fused cannot override explicit impl")
            impl="fused_amv_lut_masked"
        self.router=router
        self.prepared=PreparedAMV(x,p,impl=impl,**config)
    def __call__(self,x):
        mask=self.router(x)
        return self.prepared.kernel(self.prepared.layout(x),_trusted_mask=mask)

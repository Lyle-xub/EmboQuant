"""Offline linear folding with an explicit FP32 routing-equivalence contract."""
import copy
import torch
from torch import nn
from .router import OfficialRouterAdapter

class FoldedOfficialRouter(OfficialRouterAdapter):
    """Strict mode retains official score evaluation for threshold decisions.

    Floating point matrix multiplication is not associative. A fixed epsilon guard
    cannot prove equality at every threshold. Strict mode therefore uses the
    original scores for all decisions (including quantile thresholds). The folded
    map is available for diagnostics. strict=False is an explicit experimental
    numerical contract; it is never enabled by auto dispatch.
    Weights are a frozen offline snapshot; recreate after changing the gate.
    """
    def __init__(self,gate,*,strict=True):
        super().__init__(copy.deepcopy(gate))
        layers=list(self.gate.router)
        if len(layers)!=2 or any(type(l) is not nn.Linear or l.bias is not None for l in layers):
            raise ValueError('Folding requires exactly two bias-free Linear maps')
        if layers[1].out_features!=3 or any(l.weight.dtype!=torch.float32 for l in layers):
            raise ValueError('Official E4 FP32 router required')
        # Offline FP64 product minimizes coefficient rounding, but cannot recover
        # the input-dependent rounding in the original first linear map.
        w=(layers[1].weight.detach().double()@layers[0].weight.detach().double()).float()
        self.register_buffer('folded_weight',w.contiguous())
        self.strict=bool(strict)

    def folded_scores(self,x):
        return torch.nn.functional.linear(x,self.folded_weight)

    def scores_and_mask(self,x):
        if self.strict: return super().scores_and_mask(x)
        if x.ndim!=2 or x.dtype!=torch.float32 or not x.is_contiguous() or self.gate.training:
            raise ValueError('Eval contiguous FP32 [N,K] required')
        scores=self.folded_scores(x)
        self.gate.scores=scores
        delta=self.gate._compute_eval_threshold()
        return scores,torch.cat((torch.ones_like(scores[:,:1],dtype=torch.bool),scores>=delta),1)

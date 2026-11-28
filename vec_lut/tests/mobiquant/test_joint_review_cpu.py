import inspect
import pytest
import torch
from gpu_vec_lut.mobiquant.exporter import synthetic_official_layer,export_official_layer
from gpu_vec_lut.mobiquant.official_structured import (OfficialStructuredWeights,official_fp64_oracle,route_masked_w8_pack,word32_pack)
from gpu_vec_lut.mobiquant.folded_router import FoldedOfficialRouter
from gpu_vec_lut.mobiquant.router import OfficialRouterAdapter,RoutedAMV

def masks():
    return torch.tensor([[True]+[bool(i&(1<<e)) for e in range(3)] for i in range(8)])

@pytest.mark.parametrize('k',[1,127,128,129,259])
@pytest.mark.parametrize('seed',[1,17])
def test_route_masked_w8_cpu_equivalence(k,seed):
    torch.manual_seed(seed);m=7;b=(k+127)//128
    q=torch.randint(4,(4,m,k),dtype=torch.uint8);s=torch.rand(m,b)*.2+.01;z=torch.rand(m,b)*8-2
    x=torch.randn(8,k);x[0]=0;bias=torch.randn(m)
    y=official_fp64_oracle(x,q,s,z,masks(),bias)
    w=official_fp64_oracle(x,q,s,z,masks(),bias,masked_w8=True)
    torch.testing.assert_close(y,w,rtol=1e-13,atol=1e-13)
    words=route_masked_w8_pack(q).long().T
    unpack=torch.stack([(words>>(8*j))&255 for j in range(4)],-1).reshape(m,-1)[:,:k]
    assert torch.equal(unpack,(q[0].long()<<6)|(q[1].long()<<4)|(q[2].long()<<2)|q[3].long())

def test_official_guard_and_word32():
    ex=export_official_layer(synthetic_official_layer(k=256,m=7,bias=True))
    s=OfficialStructuredWeights.from_export(ex);p=s.packed;w=word32_pack(p).long()
    u=torch.stack([(w>>(8*j))&255 for j in range(4)],2).flatten(1,2)[:,:p.T]
    assert torch.equal(u,p.codes.long())
    ex.scales[1]*=1.01
    with pytest.raises(ValueError):OfficialStructuredWeights.from_export(ex)
    with pytest.raises(ValueError):OfficialStructuredWeights.from_export(p)

@pytest.mark.parametrize('device',['cpu','cuda'])
def test_router_all_threshold_neighbors(device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    gate=synthetic_official_layer(k=128).Mask_Router.to(device).eval()
    x=torch.randn(8,128,device=device)
    official=OfficialRouterAdapter(gate);fold=FoldedOfficialRouter(gate)
    fast=FoldedOfficialRouter(gate,strict=False)
    with torch.no_grad():scores=gate.router(x)
    # Every token x every residual x below/tie/above each score; non-prefix masks
    # explicitly tested via all 8 combinations of per-element thresholds.
    for i in range(8):
      for e in range(3):
       for delta in [torch.nextafter(scores[i,e],torch.tensor(-float('inf'),device=device)),scores[i,e],torch.nextafter(scores[i,e],torch.tensor(float('inf'),device=device))]:
        gate.global_threshold=delta;fold.gate.global_threshold=delta;fast.gate.global_threshold=delta
        assert torch.equal(official(x),fold(x))
        sf,mf=fast.scores_and_mask(x);assert torch.equal(mf[:,1:],sf>=delta)
    for pattern in masks():
        delta=torch.where(pattern[1:].to(device),scores,torch.nextafter(scores,torch.full_like(scores,float('inf'))))
        gate.global_threshold=delta;fold.gate.global_threshold=delta
        expected=pattern.to(device).expand(8,-1)
        assert torch.equal(official(x),expected) and torch.equal(fold(x),expected)

def test_default_auto_and_native_contract():
    assert inspect.signature(RoutedAMV).parameters['impl'].default=='auto'
    from gpu_vec_lut.mobiquant._ext import native_mobislice_mm
    assert inspect.signature(native_mobislice_mm).parameters['legacy_empty_splits'].default is False

@pytest.mark.parametrize('target',['ratio','bits'])
def test_strict_folding_dynamic_official_threshold(target):
    gate=synthetic_official_layer(k=128).Mask_Router.eval();gate.global_threshold=None
    args=gate._compute_eval_threshold.__func__.__globals__['args']
    if target=='ratio':args.target_activation_ratio_eval=.4
    else:args.target_bit_eval=4.4
    x=torch.randn(17,128)
    normal=OfficialRouterAdapter(gate);strict=FoldedOfficialRouter(gate)
    scores,mask=normal.scores_and_mask(x)
    assert torch.equal(strict(x),mask)
    assert torch.equal(mask[:,1:],scores>=gate._compute_eval_threshold())

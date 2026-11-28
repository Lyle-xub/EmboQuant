import pytest
import torch
from gpu_vec_lut.mobiquant import (router_scores_to_mask,OfficialRouterAdapter,RoutedAMV,
    route_statistics,PreparedAMV,reference_mobislice_mm,pack_mobislices)
from gpu_vec_lut.mobiquant.exporter import official_classes,synthetic_official_layer,export_official_layer
from .test_reference import sample

def test_generic_strict_threshold_and_bits():
    scores=torch.tensor([[0.,0.,1.,-1.],[0.,-1.,-1.,1.]])
    mask=router_scores_to_mask(scores)
    assert mask.tolist()==[[True,False,True,False],[True,False,False,True]]
    assert route_statistics(mask)==dict(avg_bits=4.,pattern_counts=[0,0,1,0,1,0,0,0])
    with pytest.raises(ValueError): router_scores_to_mask(scores,base_always_on=False)

@pytest.mark.parametrize("policy",['default','calibrated','ratio','bits','ties'])
def test_official_threshold(policy):
    ns=official_classes()
    gate=ns['GateMask'](3,16).eval()
    x=torch.randn(11,16)
    if policy=='calibrated': gate.global_threshold=.13
    if policy=='ratio': ns['args'].target_activation_ratio_eval=.25
    if policy=='bits': ns['args'].target_bit_eval=4.
    if policy=='ties':
        with torch.no_grad(): gate.router[1].weight.zero_()
    official=gate(x,step=None)
    mask=OfficialRouterAdapter(gate)(x)
    torch.testing.assert_close(official,x[:,None,:]*mask[:,1:,None])
    if policy=='ties': assert mask.all()

@pytest.mark.parametrize("bias",[False,True])
def test_export_official_independent_forward(bias):
    layer=synthetic_official_layer(bias=bias)
    layer.Mask_Router.global_threshold=0.
    data=export_official_layer(layer)
    p=pack_mobislices(data.q,data.scales,data.offsets,bias=data.bias)
    x=torch.randn(33,128)
    mask=OfficialRouterAdapter(layer.Mask_Router)(x)
    torch.testing.assert_close(reference_mobislice_mm(x,p,mask),layer(x[None])[0],atol=1e-5,rtol=1e-5)

@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')
@pytest.mark.parametrize("bits",range(8))
@pytest.mark.parametrize("g",[2,4])
@pytest.mark.parametrize("n",[1,8,33,65])
def test_gpu_all_patterns(bits,g,n):
    x,p,mask=sample(n=n,g=g,device='cuda')
    mask[:]=torch.tensor([True]+[bool(bits&(1<<i)) for i in range(3)],device='cuda')
    ref=reference_mobislice_mm(x,p,mask)
    for impl in ['fused_amv_lut_masked','direct_packed_tiled']:
        torch.testing.assert_close(PreparedAMV(x,p,mask,impl=impl)(x),ref,atol=1e-4,rtol=1e-4)

@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')
def test_routed_boundary_and_random_mask():
    x,p,_=sample(k=256,device='cuda')
    gate=official_classes()['GateMask'](3,256).cuda().eval()
    router=OfficialRouterAdapter(gate)
    torch.testing.assert_close(RoutedAMV(x,p,router)(x),reference_mobislice_mm(x,p,router(x)),atol=1e-4,rtol=1e-4)

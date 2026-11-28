import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from gpu_vec_lut.mobiquant.full_ae import export_ae_weight
from gpu_vec_lut.mobiquant.official_structured import OfficialStructuredWeights, official_fp64_oracle
from gpu_vec_lut.mobiquant import token_routed_ae


def test_activation_rms_uses_four_token_precisions():
    x = torch.arange(1, 5, dtype=torch.float32).unsqueeze(1).expand(4, 8).contiguous()
    mask = token_routed_ae.activation_rms_mask(x)
    expected = torch.arange(4).unsqueeze(0) <= torch.arange(4).unsqueeze(1)
    assert torch.equal(mask, expected)
    assert mask.is_contiguous()
    assert torch.equal(token_routed_ae.activation_rms_mask(x.flip(0)), expected.flip(0))
    assert torch.equal(token_routed_ae.activation_rms_mask(-7 * x), expected)


@pytest.mark.parametrize('x', [torch.ones(1, 8), torch.zeros(4, 8),
                               torch.tensor([[1.0], [float('nan')]])])
def test_no_usable_rms_spread_uses_all_slices(x):
    assert token_routed_ae.activation_rms_mask(x).all()


def test_installer_restores_shared_linear_and_trace(monkeypatch):
    policy = nn.Module()
    policy.linear = original = nn.Linear(8, 8)
    policy.alias = nn.Sequential(original)
    manifest = [dict(name='linear', N=4)]

    class TraceLinear(nn.Identity):
        def __init__(self, _original, _weights, _n, *, method, capture_routes):
            super().__init__()
            self.route_history = [method] if capture_routes else []

    monkeypatch.setattr(token_routed_ae, 'TokenRoutedAELinear', TraceLinear)
    installer = token_routed_ae.TokenRoutedAEInstaller(policy, manifest, [None])
    (module,) = installer.install('direct', capture_routes=True)
    assert policy.linear is module and policy.alias[0] is module
    assert installer.route_history() == {'linear': ['direct']}
    installer.clear_route_history()
    assert installer.route_history() == {'linear': []}
    installer.install('native')
    assert policy.linear is original and policy.alias[0] is original
    assert installer.route_history() == {}


def test_direct_fusion_installs_only_direct_projections(monkeypatch):
    policy = nn.Module()
    policy.mlp = original = nn.Module()
    original.action_expert_mlp = expert = nn.Module()
    names = ('gate_proj', 'up_proj', 'down_proj')
    for name in names:
        setattr(expert, name, nn.Linear(8, 8))
    manifest = [dict(name='mlp.action_expert_mlp.' + name, N=50, M=8, K=8) for name in names]
    originals = [getattr(expert, name) for name in names]

    class TraceLinear(nn.Identity):
        def __init__(self, _original, _weights, _n, *, method, capture_routes):
            super().__init__()
            assert method == 'direct'
            self.route_history = []

    class Fused(nn.Module):
        def __init__(self, original, gate, up, down, _gate_weights, _up_weights):
            super().__init__()
            self.original = original
            self.projections = nn.ModuleList((gate, up, down))

    monkeypatch.setattr(token_routed_ae, 'TokenRoutedAELinear', TraceLinear)
    monkeypatch.setitem(sys.modules, 'gpu_vec_lut.mobiquant.token_direct_gate_up',
                        SimpleNamespace(TokenRoutedDirectFusedMLP=Fused))
    installer = token_routed_ae.TokenRoutedAEInstaller(policy, manifest, [None] * 3)
    replacements = installer.install('direct_fused')
    assert installer.fused_modules == [policy.mlp]
    assert list(policy.mlp.projections) == replacements
    assert [getattr(expert, name) for name in names] == replacements
    installer.restore()
    assert policy.mlp is original
    assert [getattr(expert, name) for name in names] == originals


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA NOT RUN')
@pytest.mark.parametrize('method', ('direct', 'lut'))
@torch.inference_mode()
def test_cuda_graph_replay_recomputes_routes_and_projections(method):
    torch.manual_seed(73)
    linear = nn.Linear(129, 67, device='cuda')
    export = export_ae_weight(linear)
    weights = OfficialStructuredWeights.from_export(export, 'cuda')
    routed = token_routed_ae.TokenRoutedAELinear(linear, weights, 4, method=method, capture_routes=True)
    x = torch.arange(1, 5, device='cuda', dtype=torch.float32).reshape(1, 4, 1)
    x = x.expand(1, 4, linear.in_features).contiguous()
    routed(x)
    torch.cuda.synchronize()
    routed.route_history.clear()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replayed = routed(x)
    captured_mask, = routed.route_history
    for inp in (x.clone(), x.flip(1)):
        x.copy_(inp)
        graph.replay()
        expected_mask = token_routed_ae.activation_rms_mask(inp[0])
        assert torch.equal(captured_mask, expected_mask)
        ref = official_fp64_oracle(inp[0], export.q, export.scales[0], export.official_z0,
                                   expected_mask, export.bias)
        torch.testing.assert_close(replayed[0].cpu().double(), ref, rtol=1e-4, atol=1e-4)

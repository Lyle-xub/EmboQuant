import pytest
import torch

from gpu_vec_lut.mobiquant.api import PreparedAMV
from gpu_vec_lut.mobiquant.full_ae import export_ae_weight
from gpu_vec_lut.mobiquant.n50_mlp import gate_up_epilogue
from gpu_vec_lut.mobiquant.official_structured import OfficialStructuredWeights
from gpu_vec_lut.mobiquant.token_direct_gate_up import PreparedTokenDirectGateUp


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable: NOT RUN')
@pytest.mark.parametrize('bf16', [False, True])
def test_direct_gate_up_graph(bf16):
    torch.manual_seed(123)

    def weights():
        layer = torch.nn.Linear(129, 19, bias=True)
        return OfficialStructuredWeights.from_export(export_ae_weight(layer), 'cuda')

    gate, up = weights(), weights()
    x = torch.randn(3, 129, device='cuda')
    mask = torch.tensor([[1, 0, 1, 0], [1, 1, 0, 1], [1, 0, 0, 0]],
                        device='cuda', dtype=torch.bool)
    fused = PreparedTokenDirectGateUp(x, gate, up, bf16_boundary=bf16)
    g = PreparedAMV(x, gate.packed, impl='direct_packed_coalesced')
    u = PreparedAMV(x, up.packed, impl='direct_packed_coalesced')
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fused(x, mask)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        y = fused(x, mask)
    for _ in range(2):
        x.mul_(-0.5)
        mask[:, 1:].logical_not_()
        graph.replay()
        xt = g.layout(x)
        pair = torch.stack((g.kernel(xt, _trusted_mask=mask), u.kernel(xt, _trusted_mask=mask)), -1)
        expected = gate_up_epilogue(pair.flatten(1), bf16_boundary=bf16, strict_tanh=True)
        torch.testing.assert_close(y, expected, atol=0, rtol=0)

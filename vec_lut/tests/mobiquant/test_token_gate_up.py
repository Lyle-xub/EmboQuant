import pytest
import torch

from gpu_vec_lut.mobiquant.exporter import export_official_layer, synthetic_official_layer
from gpu_vec_lut.mobiquant.n50_mlp import gate_up_epilogue
from gpu_vec_lut.mobiquant.official_structured import OfficialStructuredWeights
from gpu_vec_lut.mobiquant.review_backend import PreparedReviewAMV
from gpu_vec_lut.mobiquant.token_gate_up import PreparedTokenGateUp


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable: NOT RUN')
@pytest.mark.parametrize('splits', [1, 2])
@pytest.mark.parametrize('bf16', [False, True])
def test_token_gate_up_graph(splits, bf16):
    # Odd token/channel counts, independent slice masks and distinct biases.
    def weights(seed):
        layer = synthetic_official_layer(k=256, m=19, bias=True, seed=seed)
        return OfficialStructuredWeights.from_export(export_official_layer(layer), 'cuda')

    gate, up = weights(123), weights(124)
    x = torch.randn(3, 256, device='cuda')
    mask = torch.tensor([[1, 0, 1, 0], [1, 1, 0, 1], [1, 0, 0, 0]],
                        device='cuda', dtype=torch.bool)
    fused = PreparedTokenGateUp(x, gate, up, bf16_boundary=bf16, split_k=splits)
    g = PreparedReviewAMV(x, gate, kind='s0z0', split_k=splits)
    u = PreparedReviewAMV(x, up, kind='s0z0', split_k=splits)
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

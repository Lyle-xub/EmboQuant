import pytest
import torch
from gpu_vec_lut.mobiquant.exporter import export_official_layer, synthetic_official_layer

@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("k", [128, 256])
def test_executed_official_export(k, bias):
    layer = synthetic_official_layer(k=k, bias=bias)
    p = export_official_layer(layer)
    x = torch.randn(2, 9, k)
    y = torch.nn.functional.linear(x, p.dequantize().sum(0), p.bias)
    torch.testing.assert_close(y, layer(x), atol=1e-5, rtol=1e-5)
    assert p.q.dtype == torch.uint8 and p.q.max() <= 3
    assert p.metadata["integration_status"] == "INTEGRATION_NOT_TESTED"
    assert torch.equal(p.scales[1], p.scales[0]/4)

def test_unprepared_export_rejected():
    layer = synthetic_official_layer()
    layer.use_temporary_parameter = False
    with pytest.raises(ValueError, match="temporary"):
        export_official_layer(layer)

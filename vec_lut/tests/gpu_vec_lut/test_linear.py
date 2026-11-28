import pytest
import torch
from gpu_vec_lut.linear import TernaryLinear, residual_ternary, FP32Boundary, TernaryGateUp


@pytest.mark.parametrize("g", [3, 4, 5])
@pytest.mark.parametrize("planes", [1, 2, 4])
def test_module_scaled_planes_bias_tails(g, planes):
    torch.manual_seed(21)
    weights = [(torch.randint(-1, 2, (13, 17), dtype=torch.int8), torch.randn(13)) for _ in range(planes)]
    bias = torch.randn(13)
    module = TernaryLinear(weights, bias, group_size=g, backend="gemm")
    x = torch.randn(3, 7, 17).transpose(0, 1)
    expected = sum((x @ w.float().T) * a for w, a in weights) + bias
    torch.testing.assert_close(module(x), expected)
    assert not list(module.parameters())
    clone = TernaryLinear(weights, bias, group_size=g, backend="gemm")
    clone.load_state_dict(module.state_dict())
    clone.set_backend("gemm")
    torch.testing.assert_close(clone(x), expected)


def test_residual_error_monotone_and_zero_rows():
    torch.manual_seed(7)
    w = torch.randn(19, 37)
    w[0] = 0
    residual = w.clone()
    previous = residual.square().sum(1)
    for t, alpha in residual_ternary(w, 4):
        assert set(t.unique().tolist()) <= {-1, 0, 1}
        assert alpha[0] == 0
        residual -= t.float() * alpha[:, None]
        error = residual.square().sum(1)
        assert (error <= previous + 1e-6).all()
        previous = error


@pytest.mark.parametrize("planes", [0, 9, True, 1.5])
def test_reject_bad_planes(planes):
    with pytest.raises(ValueError):
        residual_ternary(torch.ones(3, 7), planes)


def test_explicit_conversion_and_cpu_cuda_guard():
    module = TernaryLinear(residual_ternary(torch.ones(3, 7)), backend="gemm")
    with pytest.raises(ValueError, match="FP32"):
        module(torch.ones(1, 7, dtype=torch.bfloat16))
    assert FP32Boundary(module)(torch.ones(1, 7, dtype=torch.bfloat16)).dtype == torch.bfloat16
    with pytest.raises(ValueError, match="gradients"):
        module(torch.ones(1, 7, requires_grad=True))
    module.set_backend("vec_lut")
    with pytest.raises(ValueError, match="CUDA"):
        module(torch.ones(1, 7))


@pytest.mark.parametrize("g", [3,4,5])
@pytest.mark.parametrize("planes", [1,4])
def test_fused_gate_up_preserves_packed_weights_and_values(g, planes):
    torch.manual_seed(8)
    gate = TernaryLinear(residual_ternary(torch.randn(13,17),planes), group_size=g, backend="gemm")
    up = TernaryLinear(residual_ternary(torch.randn(13,17),planes), group_size=g, backend="gemm")
    fused = TernaryGateUp(gate,up)
    for i in range(planes):
        assert torch.equal(fused.inner.packed(i).data, torch.cat([gate.packed(i).data,up.packed(i).data],dim=1))
    x = torch.randn(3,7,17)
    a,b = fused(x)
    torch.testing.assert_close(a,gate(x))
    torch.testing.assert_close(b,up(x))
    fused.mixed = True
    a,b = fused(x.bfloat16())
    assert a.dtype == b.dtype == torch.bfloat16


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("g", [3, 4, 5])
@pytest.mark.parametrize("planes", [1, 4])
def test_same_packed_cuda_backends(g, planes):
    torch.manual_seed(21)
    w = torch.randn(67, 127, device="cuda")
    module = TernaryLinear(residual_ternary(w, planes), torch.randn(67, device="cuda"),
                            group_size=g, backend="gemm")
    x = torch.randn(33, 127, device="cuda")
    expected = module(x)
    codes = [module.packed(i).data.clone() for i in range(planes)]
    for backend in ("direct", "vec_lut"):
        module.set_backend(backend)
        torch.testing.assert_close(module(x), expected, atol=1e-3, rtol=1e-3)
        for i in range(planes):
            assert torch.equal(codes[i], module.packed(i).data)

"""Exercise C++ final validation independently of the Python API, when built."""
import importlib.util
import pytest
import torch


def test_native_binding_contract(cuda):
    if importlib.util.find_spec("gpu_vec_lut._C") is None:
        pytest.skip("NOT RUN: native CUDAExtension not built; NVRTC tests are separate")
    from gpu_vec_lut import _C, pack_weights
    torch.manual_seed(173)
    x = torch.randint(-2,3,(33,127),device=cuda).float()
    w = torch.randint(-1,2,(67,127),device=cuda,dtype=torch.int8)
    a = torch.linspace(-1,1,67,device=cuda)
    expected = (x @ w.float().T) * a
    for g in (3,4,5):
        p = pack_weights(w,g,a)
        torch.testing.assert_close(_C.direct(x,p.data,a,g),expected,rtol=0,atol=0)
        l = _C.build_lut(x,g,256*1024**2)
        torch.testing.assert_close(_C.lookup_lut(l,p.data,a,g,127),expected,rtol=0,atol=0)
        torch.testing.assert_close(_C.fused(x.T.contiguous(),p.data,a,g).T,expected,rtol=0,atol=0)
        with pytest.raises(RuntimeError):
            _C.direct(x.half(),p.data,a,g)
        with pytest.raises(RuntimeError):
            _C.direct(x,p.data.cpu(),a,g)
        with pytest.raises(RuntimeError):
            _C.direct(x,p.data,a[:3],g)
        with pytest.raises(RuntimeError):
            _C.build_lut(x,g,1)

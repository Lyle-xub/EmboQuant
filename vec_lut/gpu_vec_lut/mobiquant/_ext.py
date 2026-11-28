"""Optional nvcc/PyTorch C++ extension; NVRTC stays the default portable path."""
from .packed import validate_input

def native_mobislice_mm(x,p,mask=None,*,fixed_slices=None,impl='fused',legacy_empty_splits=False):
    validate_input(x,p,mask,fixed_slices)
    if x.device.type!='cuda': raise RuntimeError('Native AMV requires CUDA')
    from gpu_vec_lut import _amv_C
    names={'direct_packed_naive':0,'direct_packed_tiled':1,'global_lut':2,'fused':3,'qgroup_lut':4,'qgroup_throughput':5,'direct_packed_coalesced':6,'qgroup_full':7}
    if impl not in names: raise ValueError('Native backend supports direct/global/fused and QG128 qgroup_lut configurations')
    s=p.scales.transpose(1,2).contiguous() if names[impl]>=5 else p.scales
    a=p.offsets.transpose(1,2).contiguous() if names[impl]>=5 else p.offsets
    return _amv_C.run(x.T.contiguous(),p.codes,s,a,p.bias,mask,p.g,p.QG,fixed_slices or p.E,names[impl],legacy_empty_splits)

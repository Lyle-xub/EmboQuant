"""One opt-in X-load lookahead candidate; no change to historical dispatch."""
from .. import _nvrtc
from .n50_fast import PreparedBinary8V2

def enable_xahead(prepared):
    if not isinstance(prepared,PreparedBinary8V2):
        raise TypeError('PreparedBinary8V2 required')
    if prepared.source not in ('mobiquant/n50_binary_cta_interleaved.cu','mobiquant/n50_gate_up_interleaved.cu'):
        raise ValueError('Only preserved CTA-interleaved arithmetic is supported')
    prepared.source='mobiquant/n50_binary_xahead.cu';prepared.name='amv_xahead_main'
    prepared.resources=_nvrtc.resources(prepared.source,prepared.name,prepared.p.device,
                                       prepared.definitions,prepared.shared,prepared.warps*32)
    return prepared

class PreparedXAhead(PreparedBinary8V2):
    def __init__(self,x,weights,**kwargs):
        super().__init__(x,weights,backend='cta_interleaved',prefetch=-1,**kwargs)
        enable_xahead(self)

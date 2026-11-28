"""Opt-in binary-8 shared LUT for rectangular Action Expert shape experiments.

The byte representation remains authoritative. Offline bit-plane packing changes
the layout, not precision: q = bit0 + 2*bit1. No route-dependent preparation.
"""
import time
import torch
from .. import _nvrtc
from .packed import validate_input,tensor_check
from .official_structured import OfficialStructuredWeights,route_masked_w8_pack
from .packed import unpack_mobislices

def binary8_pack(p):
    if p.g!=4:raise ValueError('binary8 requires g=4')
    # Each word holds two bitplanes across eight successive scalar K positions.
    codes=p.codes.to(torch.int32)
    if p.T%2:codes=torch.nn.functional.pad(codes,(0,0,0,1))
    lo=codes[:,0::2];hi=codes[:,1::2]
    word=torch.zeros_like(lo)
    for j in range(4):
        word|=((lo>>(2*j))&1)<<j
        word|=((hi>>(2*j))&1)<<(j+4)
        word|=((lo>>(2*j+1))&1)<<(j+8)
        word|=((hi>>(2*j+1))&1)<<(j+12)
    return word.to(torch.uint16).contiguous()

class PreparedN50AMV:
    def __init__(self,x,p,mask=None,*,fixed_slices=None,warps=2,m_tile=128,split_k=8,token_reuse=1,builder=1):
        validate_input(x,p,mask,fixed_slices)
        if not x.is_cuda:raise RuntimeError('CUDA required')
        if p.g!=4 or p.QG!=128:raise ValueError('binary8 requires g4/QG128')
        if warps not in (1,2,4,8) or m_tile not in (32,64,128,256) or split_k not in (1,2,4,8,16) or token_reuse not in (1,2,4) or builder not in (0,1):raise ValueError('Unsupported binary8 configuration')
        self.p,self.n,self.mask,self.fixed=p,x.shape[0],mask,fixed_slices or p.E
        self.warps,self.mt,self.splits,self.rt=warps,m_tile,min(split_k,p.B),token_reuse
        if self.splits*self.n*p.M>2147483647:raise ValueError('Split-K output indexing limit exceeded')
        start=time.perf_counter();self.codes=binary8_pack(p)
        self.s=p.scales.transpose(1,2).contiguous();self.a=p.offsets.transpose(1,2).contiguous()
        torch.cuda.synchronize();self.prepare_ms=1000*(time.perf_counter()-start)
        self.shared=warps*token_reuse*256*4
        if self.shared>torch.cuda.get_device_properties(p.device).shared_memory_per_block:raise ValueError('Shared memory limit')
        self.definitions=tuple(dict(AMV_MT=m_tile,AMV_WARPS=warps,AMV_RT=token_reuse,AMV_BUILD=builder).items())
        self.source='mobiquant/n50_binary_lut.cu';self.name='amv_n50_binary'
        self.resources=_nvrtc.resources(self.source,self.name,p.device,self.definitions,self.shared,warps*32)
        self.resident_bytes=sum(t.numel()*t.element_size() for t in (self.codes,self.s,self.a))+(0 if p.bias is None else p.M*4)
        self.extra_retained_bytes=p.codes.numel()+p.scales.numel()*8
    def layout(self,x):
        tensor_check(x,(self.n,self.p.K),torch.float32,self.p.device,'X');return x.T.contiguous()
    def kernel(self,xt,*,_trusted_mask=None):
        p=self.p;n=self.n;tensor_check(xt,(p.K,n),torch.float32,p.device,'XT')
        mask=self.mask if _trusted_mask is None else _trusted_mask
        if mask is not None:tensor_check(mask,(n,p.E),torch.bool,p.device,'mask')
        y=torch.empty((n,p.M),device=p.device,dtype=torch.float32)
        partials=torch.empty((self.splits,n,p.M),device=p.device,dtype=torch.float32) if self.splits>1 else y
        _nvrtc.launch(self.source,self.name,[xt,self.codes,self.s,self.a,p.bias,mask,partials],[n,p.M,p.K,p.E,self.fixed],((p.M+self.mt-1)//self.mt,(n+self.warps*self.rt-1)//(self.warps*self.rt),self.splits),device=p.device,threads=self.warps*32,shared=self.shared,definitions=self.definitions)
        if self.splits>1:_nvrtc.launch(self.source,'amv_binary_reduce',[partials,y],[n*p.M,self.splits],((n*p.M+255)//256,1,1),device=p.device,threads=256,definitions=self.definitions)
        return y
    def __call__(self,x):return self.kernel(self.layout(x))

class PreparedN50W8(PreparedN50AMV):
    """Explicit official-only W8 Direct candidate; shared launch validation API."""
    def __init__(self,x,weights,mask=None,*,fixed_slices=None,warps=2,m_tile=128,split_k=8,token_reuse=2,code_batch=1):
        if not isinstance(weights,OfficialStructuredWeights):raise ValueError('Verified official s0/z0 export required')
        p=weights.packed;validate_input(x,p,mask,fixed_slices)
        if not x.is_cuda:raise RuntimeError('CUDA required')
        if warps not in (1,2,4,8) or m_tile not in (32,64,128,256) or split_k not in (1,2,4,8,16) or token_reuse not in (1,2,4) or code_batch not in (1,2,4,8):raise ValueError('Unsupported W8 configuration')
        self.p,self.n,self.mask,self.fixed=p,x.shape[0],mask,fixed_slices or p.E
        self.warps,self.mt,self.splits,self.rt=warps,m_tile,min(split_k,p.B),token_reuse
        if self.splits*self.n*p.M>2147483647:raise ValueError('Split-K output indexing limit exceeded')
        start=time.perf_counter();self.codes=route_masked_w8_pack(unpack_mobislices(p));self.s=weights.s0;self.a=weights.z0
        torch.cuda.synchronize();self.prepare_ms=1000*(time.perf_counter()-start)
        self.shared=0;self.source='mobiquant/n50_w8_direct.cu';self.name='amv_n50_w8'
        self.definitions=tuple(dict(AMV_MT=m_tile,AMV_WARPS=warps,AMV_RT=token_reuse,AMV_BATCH=code_batch).items())
        self.resources=_nvrtc.resources(self.source,self.name,p.device,self.definitions,0,warps*32)
        self.resident_bytes=self.codes.numel()*4+self.s.numel()*8+(0 if p.bias is None else p.M*4)
        self.extra_retained_bytes=p.codes.numel()+p.scales.numel()*8

class RoutedN50W8:
    """Opt-in official router + layout + W8 layer; no online CPU mask checks."""
    def __init__(self,x,weights,router,**config):
        from .router import OfficialRouterAdapter
        if not isinstance(router,OfficialRouterAdapter):raise TypeError('OfficialRouterAdapter required')
        if 'fixed_slices' in config:raise ValueError('A routed layer must expose every independent slice')
        self.router=router;self.prepared=PreparedN50W8(x,weights,**config)
    def __call__(self,x):
        mask=self.router(x)
        return self.prepared.kernel(self.prepared.layout(x),_trusted_mask=mask)

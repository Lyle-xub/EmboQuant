"""Opt-in joint-review candidates; no automatic dispatch promotions."""
import time
import torch
from .. import _nvrtc
from .packed import validate_input,tensor_check,unpack_mobislices
from .official_structured import OfficialStructuredWeights,word32_pack,route_masked_w8_pack

class PreparedReviewAMV:
    def __init__(self,x,weights,mask=None,*,fixed_slices=None,kind='byte',warps=2,m_tile=128,split_k=8):
        structured=isinstance(weights,OfficialStructuredWeights)
        p=weights.packed if structured else weights
        if kind not in ('byte','code_word32','s0z0','w8'):raise ValueError('Unknown review candidate')
        if kind in ('s0z0','w8') and not structured:raise ValueError('s0,z0 and W8 require explicit verified official export')
        validate_input(x,p,mask,fixed_slices)
        if not x.is_cuda:raise RuntimeError('CUDA required')
        if p.QG!=128 or warps not in (1,2,4,8) or m_tile not in (32,64,128,256) or split_k not in (1,2,4,8,16):raise ValueError('Unsupported QG/launch configuration')
        self.p,self.n,self.mask,self.fixed=p,x.shape[0],mask,fixed_slices or p.E
        self.warps,self.mt,self.splits=warps,m_tile,min(split_k,p.B)
        if self.splits*self.n*p.M>2147483647:raise ValueError('Split-K output indexing limit exceeded')
        self.kind=kind;self.source='mobiquant/'+('route_masked_w8_direct.cu' if kind=='w8' else 'review_lut.cu')
        self.name='amv_w8_direct' if kind=='w8' else 'amv_review_lut'
        start=time.perf_counter()
        self.codes=word32_pack(p) if kind=='code_word32' else route_masked_w8_pack(unpack_mobislices(p)) if kind=='w8' else p.codes
        self.s=weights.s0 if kind in ('s0z0','w8') else p.scales.transpose(1,2).contiguous()
        self.a=weights.z0 if kind in ('s0z0','w8') else p.offsets.transpose(1,2).contiguous()
        torch.cuda.synchronize();self.prepare_ms=1000*(time.perf_counter()-start)
        self.shared=0 if kind=='w8' else warps*(128//p.g)*(32 if p.g==4 else 16)*4
        self.definitions=tuple(dict(AMV_G=p.g,AMV_MT=m_tile,AMV_WARPS=warps,AMV_WORD32=int(kind=='code_word32'),AMV_STRUCTURED=int(kind=='s0z0')).items())
        self.resources=_nvrtc.resources(self.source,self.name,p.device,self.definitions,self.shared,warps*32)
        self.resident_bytes=sum(t.numel()*t.element_size() for t in (self.codes,self.s,self.a))+(0 if p.bias is None else p.bias.numel()*4)
        self.extra_retained_bytes=sum(t.numel()*t.element_size() for t in (p.codes,p.scales,p.offsets) if t.data_ptr() not in (self.codes.data_ptr(),self.s.data_ptr(),self.a.data_ptr()))
    def layout(self,x):
        tensor_check(x,(self.n,self.p.K),torch.float32,self.p.device,'X');return x.T.contiguous()
    def kernel(self,xt,*,_trusted_mask=None):
        p=self.p;n=self.n;tensor_check(xt,(p.K,n),torch.float32,p.device,'XT')
        mask=self.mask if _trusted_mask is None else _trusted_mask
        if mask is not None:tensor_check(mask,(n,p.E),torch.bool,p.device,'mask')
        y=torch.empty((n,p.M),device=p.device,dtype=torch.float32)
        partials=torch.empty((self.splits,n,p.M),device=p.device,dtype=torch.float32) if self.splits>1 else y
        _nvrtc.launch(self.source,self.name,[xt,self.codes,self.s,self.a,p.bias,mask,partials],[n,p.M,p.K,p.E,self.fixed],((p.M+self.mt-1)//self.mt,(n+self.warps-1)//self.warps,self.splits),device=p.device,threads=self.warps*32,shared=self.shared,definitions=self.definitions)
        if self.splits>1:_nvrtc.launch(self.source,'amv_review_reduce',[partials,y],[n*p.M,self.splits],((n*p.M+255)//256,1,1),device=p.device,threads=256,definitions=self.definitions)
        return y
    def __call__(self,x):return self.kernel(self.layout(x))

"""Explicit official MoBiQuant structure; never inferred from synthetic weights."""
from dataclasses import dataclass
import torch
from .exporter import ExportedSlices,REVISION,HASHES
from .packed import pack_mobislices,tensor_check

@dataclass(frozen=True)
class OfficialStructuredWeights:
    packed: object
    s0: torch.Tensor  # [B,M], contiguous
    z0: torch.Tensor

    def __post_init__(self):
        p=self.packed
        if p.E!=4 or p.QG!=128 or p.metadata.get('quantization_structure')!='official_s0_z0_e4_qg128_v1' or p.metadata.get('source_revision')!=REVISION:
            raise ValueError('Official E4/QG128 export provenance required')
        tensor_check(self.s0,(p.B,p.M),torch.float32,p.device,'s0')
        tensor_check(self.z0,(p.B,p.M),torch.float32,p.device,'z0')
        for e in range(4):
            s=self.s0.T/4**e;a=s*(.5-self.z0.T if e==0 else -1.5)
            if not torch.equal(s,p.scales[e]) or not torch.equal(a,p.offsets[e]):
                raise ValueError('Official structure violated; independent synthetic affine weights cannot use this backend')

    @classmethod
    def from_export(cls,export,device=None):
        if not isinstance(export,ExportedSlices) or export.metadata.get('source_revision')!=REVISION or export.metadata.get('source_hashes')!=HASHES or export.metadata.get('quantization_structure')!='official_s0_z0_e4_qg128_v1':
            raise ValueError('Verified official export required; synthetic independent affine parameters are unsupported')
        if export.q.shape[0]!=4 or export.quant_group!=128: raise ValueError('E4 QG128 required')
        s=export.scales
        # Upstream round_zero_point is deliberately NOT rounded. Export it
        # directly: recovering it by division would introduce a second rounding.
        z=export.official_z0
        if z is None or z.shape!=s[0].shape or z.dtype!=torch.float32 or not torch.isfinite(z).all():
            raise ValueError('Original official FP32 z0 is required')
        expected_s=torch.stack([s[0]/4**e for e in range(4)])
        expected_a=expected_s*torch.stack([.5-z]+[torch.full_like(z,-1.5)]*3)
        if not torch.equal(s,expected_s) or not torch.equal(export.offsets,expected_a):
            raise ValueError('Official scale/offset identities do not hold exactly')
        p=pack_mobislices(export.q,s,export.offsets,bias=export.bias,metadata=export.metadata)
        if device is not None:p=p.to(device)
        return cls(p,p.scales[0].T.contiguous(),z.to(p.device).T.contiguous())

def route_masked_w8_pack(q):
    """Offline E4 -> one byte/weight, then four K bytes/uint32 in [ceil(K/4),M]."""
    if q.ndim!=3 or q.shape[0]!=4 or q.dtype!=torch.uint8 or (q>3).any().item():
        raise ValueError('E4 digits 0..3 required')
    byte=(q[0]<<6)|(q[1]<<4)|(q[2]<<2)|q[3]
    k=byte.shape[1];v=torch.nn.functional.pad(byte,(0,(-k)%4)).long().reshape(byte.shape[0],-1,4)
    return sum(v[:,:,j]<<(8*j) for j in range(4)).T.contiguous().to(torch.uint32)

def word32_pack(p):
    """Four consecutive t indices, NOT four contiguous bytes of original P."""
    v=torch.nn.functional.pad(p.codes.permute(0,2,1),(0,(-p.T)%4)).long().reshape(p.E,p.M,-1,4)
    return sum(v[:,:,:,j]<<(8*j) for j in range(4)).transpose(1,2).contiguous().to(torch.uint32)

def official_fp64_oracle(x,q,s0,z0,mask,bias=None,*,masked_w8=False):
    """Independent CPU double oracle; no call to the packed/reference backend."""
    x=x.detach().cpu().double();q=q.detach().cpu().long()
    s0=s0.detach().cpu().double();z0=z0.detach().cpu().double();mask=mask.cpu().bool()
    n,k=x.shape;m=q.shape[1];out=torch.zeros(n,m,dtype=torch.float64)
    for b in range((k+127)//128):
        lo,hi=b*128,min(k,(b+1)*128)
        for i in range(n):
            if masked_w8:
                h=[int(v) for v in mask[i,1:]]
                route=192|h[0]*48|h[1]*12|h[2]*3
                byte=(q[0,:,lo:hi]<<6)|(q[1,:,lo:hi]<<4)|(q[2,:,lo:hi]<<2)|q[3,:,lo:hi]
                beta=64*(.5-z0[:,b])-1.5*(16*h[0]+4*h[1]+h[2])
                w=s0[:,b,None]/64*((byte&route).double()+beta[:,None])
            else:
                w=(q[0,:,lo:hi].double()+.5-z0[:,b,None])*s0[:,b,None]
                for e in range(1,4):
                    if mask[i,e]:w=w+(q[e,:,lo:hi].double()-1.5)*(s0[:,b,None]/4**e)
            out[i]+=w@x[i,lo:hi]
    if bias is not None:out+=bias.detach().cpu().double()
    return out

def error_metrics(actual,oracle):
    a=actual.detach().cpu().double();r=oracle.detach().cpu().double();d=(a-r).abs()
    near=r.abs()<1e-5
    return dict(max_abs=d.max().item(),max_rel=(d/r.abs().clamp_min(1e-12)).max().item(),
                rmse=d.square().mean().sqrt().item(),near_zero_count=int(near.sum()),
                near_zero_max_abs=d[near].max().item() if near.any() else None,
                relative_denominator_floor=1e-12,near_zero_threshold=1e-5)

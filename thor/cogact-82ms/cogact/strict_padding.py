"""Single canonical QG128 source extended for the actual RTX NF4/FP8 consumers."""
from dataclasses import dataclass
import ctypes as ct

import torch
from torch.nn import functional as F


class TailKernel:
    def __init__(self,library):
        p,i=ct.c_void_p,ct.c_int
        self.clear=ct.CDLL(str(library)).qg128_zero_extension
        self.clear.argtypes=[p,p,p,i,i,i,i,i,p]
        self.clear.restype=i


@dataclass
class AlignedQG128:
    words: torch.Tensor
    scale: torch.Tensor
    center: torch.Tensor
    bias: torch.Tensor | None
    n: int
    k: int
    pn: int
    pk: int
    cuda: TailKernel

    @classmethod
    def prepare(cls,words,scale,center,k,bias,library):
        _,n,kw=words.shape
        pn,pk=(n+127)//128*128,(k+127)//128*128
        if (words.dtype!=torch.int32 or words.shape!=(4,n,(k+15)//16) or
            scale.shape!=(n,(k+127)//128) or center.shape!=scale.shape):
            raise ValueError("Expected row-major logical QG128 planes and BF16 affine")
        if (n,k)!=(pn,pk):
            out=torch.zeros((4,pn,pk//16),device=words.device,dtype=words.dtype)
            out[:,:n,:kw].copy_(words)
            if k!=pk:
                # Repeat a real digit from the same final group while scanning
                # gains. Every depth's global maximum stays exactly unchanged.
                last=(words[:,:,-1].long()>>(2*((k-1)%16)))&3
                fill=(last*0x55555555).to(torch.int32)
                if k%16:
                    mask=(1<<(2*(k%16)))-1
                    out[:,:n,kw-1]=(words[:,:,-1]&mask)|(fill&~mask)
                if kw<pk//16:
                    out[:,:n,kw:]=fill[...,None]
            words=out
            if n!=pn:
                scale=F.pad(scale,(0,0,0,pn-n))
                center=F.pad(center,(0,0,0,pn-n))
                if bias is not None:
                    bias=F.pad(bias,(0,pn-n))
        return cls(words,scale,center,bias,n,k,pn,pk,library)

    def bind(self,engine,cache=True):
        return engine.prepare(self.words,self.scale,self.center,cache=cache)

    def project(self,engine,plan,x,selected,backend,producer=None):
        if x.shape[-1]!=self.k or backend not in ("nvfp4","e4m3"):
            raise ValueError("Wrong logical projection K or native arithmetic")
        if self.k!=self.pk:
            if producer is not None:
                raise ValueError("Activation fusion for a padded K must supply verified zero fill")
            x=F.pad(x,(0,self.pk-self.k))
        if (self.n,self.k)==(self.pn,self.pk):
            kw={} if producer is None else dict(activation_producer=producer)
            return engine.project(x.contiguous(),plan,selected,bias=self.bias,**kw)
        fp4=backend=="nvfp4"
        attr="_rtx_pack" if fp4 else "_encode"
        original=getattr(engine,attr)
        def packed(*args):
            rc=original(*args)
            if rc: return rc
            payload=args[7]
            sfb=args[8] if fp4 else None
            dirty=args[10] if fp4 else args[6]
            return self.cuda.clear(payload,sfb,dirty,self.n,self.k,self.pn,self.pk,int(fp4),args[-1])
        setattr(engine,attr,packed)
        try:
            kw={} if producer is None else dict(activation_producer=producer)
            y=engine.project(x.contiguous(),plan,selected,bias=self.bias,**kw)
        finally:
            setattr(engine,attr,original)
        return y[...,:self.n].contiguous() if self.n!=self.pn else y

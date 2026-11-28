"""One QG128 base and three 2-bit residual planes from the pinned MoBiQuant quantizer."""
from pathlib import Path
import os
import sys

import torch
from torch import nn
from torch.nn.functional import pad

OLD=Path(os.environ.get("VLA_PREVIOUS",Path.home()/"Code/dependencies/mobiquant-vla"))
if not (OLD/"shared/weight_formats.py").exists():
    OLD=Path(__file__).resolve().parents[4]/"benchmarks/mobiquant/cross_vla_20261125"
sys.path.insert(0,str(OLD/"shared"))
from weight_formats import official


class Planes(nn.Module):
    def __init__(self, words, scale, zero, k):
        super().__init__()
        self.register_buffer("words",words)
        self.register_buffer("scale",scale)
        self.register_buffer("zero",zero)
        self.k=k
        self.n=scale.shape[1]

    @classmethod
    @torch.no_grad()
    def encode(cls,weight):
        if weight.ndim!=2 or not weight.is_floating_point() or min(weight.shape)<1:
            raise ValueError("Expected nonempty floating point [out,in]")
        n,k=weight.shape
        g=(k+127)//128
        kw=(k+15)//16
        words=torch.empty((4,kw,n),device=weight.device,dtype=torch.int32)
        scale=torch.empty((g,n),device=weight.device,dtype=torch.float32)
        zero=torch.empty_like(scale)
        shifts=torch.arange(16,device=weight.device)*2
        quantizer=official()["TruncPTQQuantizer"]
        for i in range(0,n,256):
            j=min(i+256,n)
            padded=pad(weight[i:j].detach().float(),(0,g*128-k))
            obj=quantizer(n_bits=2,group_size=128,shape=padded.shape,symmetric=False,lwc=True,
                          dynamic_method="per_channel").to(weight.device)
            obj.per_token_dynamic_calibration(padded)
            s=obj.scale.reshape(j-i,g,1)
            z=obj.round_zero_point.reshape_as(s)
            scale[:,i:j]=s[:,:,0].T
            zero[:,i:j]=z[:,:,0].T
            residue=padded.reshape(j-i,g,128)
            for e in range(4):
                se=s/(4**e)
                ze=z if e==0 else 2.
                digit=(residue/se+ze).floor().clamp_(0,3)
                residue=residue-se*(digit-ze+.5)
                q=digit.reshape(j-i,-1)[:,:kw*16].reshape(j-i,kw,16).long()
                words[e,:,i:j]=(q<<shifts).sum(-1).to(torch.int32).T
        return cls(words,scale,zero,k)

    def affine(self,bits):
        if bits not in (2,4,6,8):raise ValueError(bits)
        s=self.scale.T.contiguous()
        a=s*(.5-self.zero.T)
        for e in range(1,bits//2):
            a=a-1.5*(s/(4**e))
        return s/(4**(bits//2-1)),a

    def unpack(self,bits):
        s,a=self.affine(bits)
        shifts=2*torch.arange(16,device=s.device)
        prefix=None
        for p in self.words[:bits//2]:
            digit=((p.T[...,None].long()>>shifts)&3).reshape(self.n,-1)[:,:self.k].to(torch.uint8)
            prefix=digit if prefix is None else prefix*4+digit
        return prefix.contiguous(),s,a

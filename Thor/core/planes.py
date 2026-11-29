"""One QG128 base and three 2-bit residual planes from the MoBiQuant quantizer."""

import torch
from torch import nn
from torch.nn.functional import pad

def _calibrate(grouped):
    # Inference initialization of the asymmetric 2-bit TruncPTQQuantizer from
    # MoBiQuant e2f54d197b401b13f9c636a6b29e9ef3ac7720d5. The clipping parameters
    # are initialized to 4.0 and broadcast as float32 tensors, as in the export.
    lo = grouped.amin(dim=-1, keepdim=True)
    hi = grouped.amax(dim=-1, keepdim=True)
    clip = torch.full_like(lo, 4.0).sigmoid()
    lo = clip * lo
    hi = clip * hi
    scale = ((hi - lo) / 4).clamp(min=1e-5, max=1e4)
    zero = (-lo / scale).clamp(min=-1e4, max=1e4)
    return scale, zero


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
        for i in range(0,n,256):
            j=min(i+256,n)
            padded=pad(weight[i:j].detach().float(),(0,g*128-k))
            residue=padded.reshape(j-i,g,128)
            s,z=_calibrate(residue)
            scale[:,i:j]=s[:,:,0].T
            zero[:,i:j]=z[:,:,0].T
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

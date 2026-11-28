"""A16 tensor-core MoBiSlice GEMM. Only active physical planes are read.

The L2 hint targets the guaranteed base plane of the next K tile. The staged
path separately computes the base immediately after X arrives and refines that
exact partial output without reading the base codes a second time.
"""
import torch
import triton
import triton.language as tl
from torch import nn


@triton.jit
def _project(X,P,S,Z,B,BASE,Y,T:tl.constexpr,K:tl.constexpr,N:tl.constexpr,
             KW:tl.constexpr,DEPTH:tl.constexpr,PART:tl.constexpr,PREFETCH:tl.constexpr,
             BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,BIAS:tl.constexpr,
             SX:tl.constexpr,SK:tl.constexpr):
    tile_r=tl.program_id(0);tile_n=tl.program_id(1)
    row=tile_r*BM+tl.arange(0,BM)
    col=tile_n*BN+tl.arange(0,BN)
    ri=tl.arange(0,BK)
    wk=tl.arange(0,BK//16)
    shift=(tl.arange(0,16)*2)[None,:,None]
    acc=tl.full((BM,BN),0,tl.float32)
    for it in range(tl.cdiv(K,BK)):
        if PREFETCH and PART!=2:
            if it+1<tl.cdiv(K,BK):
                # One hint per aligned 128-byte column interval and packed K row.
                word_next=(it+1)*(BK//16)+wk
                line=tile_n*BN+tl.arange(0,BN//32)*32
                addr=P+tl.minimum(word_next,KW-1)[:,None]*N+tl.minimum(line,N-1)[None,:]
                tl.inline_asm_elementwise("prefetch.global.L2 [$1]; mov.u32 $0, 0;",
                    constraints="=r,l",args=[addr],dtype=tl.int32,is_pure=False,pack=1)
        k=it*BK+ri
        x=tl.load(X+row[:,None]*SX+k[None,:]*SK,(row[:,None]<T)&(k[None,:]<K),other=0).to(tl.bfloat16)
        word=it*(BK//16)+wk
        loc=word[:,None]*N+col[None,:]
        valid=(word[:,None]<KW)&(col[None,:]<N)
        s=tl.load(S+(it*BK//128)*N+col,col<N,other=0)
        if PART!=2:
            bword=tl.load(P+loc,valid,other=0).to(tl.uint32)
            base=((bword[:,None,:]>>shift)&3).reshape(BK,BN)
            z=tl.load(Z+(it*BK//128)*N+col,col<N,other=0)
        if PART==3 or PART==1:
            # Base MMA is independent of all residual planes.
            partial=tl.dot(x,base.to(tl.bfloat16))
        if PART!=1:
            residual=tl.full((BK,BN),0,tl.uint32)
            for e in tl.static_range(1,DEPTH):
                w=tl.load(P+e*KW*N+loc,valid,other=0).to(tl.uint32)
                digit=((w[:,None,:]>>shift)&3).reshape(BK,BN)
                residual=residual*4+digit
        if PART==4:
            code=base*(4**(DEPTH-1))+residual
            weight=((code.to(tl.float32)+.5)*(1./(4**(DEPTH-1)))-z[None,:])*s[None,:]
            acc=tl.dot(x,weight.to(tl.bfloat16),acc)
        else:
            sx=tl.sum(x.to(tl.float32),1)
            if PART==1:
                v=partial+sx[:,None]*(.5-z)[None,:]
            elif PART==2:
                v=tl.dot(x,residual.to(tl.bfloat16))*(1./(4**(DEPTH-1)))
                v=v+sx[:,None]*(.5/(4**(DEPTH-1))-.5)
            elif PART==3:
                if DEPTH>1:partial+=tl.dot(x,residual.to(tl.bfloat16))*(1./(4**(DEPTH-1)))
                v=partial+sx[:,None]*(.5/(4**(DEPTH-1))-z)[None,:]
            else:
                code=base*(4**(DEPTH-1))+residual
                v=tl.dot(x,code.to(tl.bfloat16))*(1./(4**(DEPTH-1)))
                v+=sx[:,None]*(.5/(4**(DEPTH-1))-z)[None,:]
            acc+=v*s[None,:]
    outloc=row[:,None]*N+col[None,:]
    mask=(row[:,None]<T)&(col[None,:]<N)
    if PART==2:acc+=tl.load(BASE+outloc,mask,other=0)
    if BIAS:acc+=tl.load(B+col,col<N,other=0)[None,:]
    tl.store(Y+outloc,acc,mask)


def launch(x,bank,bits,part,bias,output_dtype,*,prefetch=False,base=None,tile=None):
    if bits not in (2,4,6,8) or x.shape[-1]!=bank.k or x.device!=bank.words.device:
        raise ValueError("Shape/device/precision mismatch")
    if part==2 and base is None:raise ValueError("Refinement requires the matching base output")
    x=x.reshape(-1,bank.k)
    t=x.shape[0];n=bank.n
    bm,bn,bk=tile or (16 if t<=32 else 32,64, min(128,max(16,triton.next_power_of_2(bank.k))))
    y=torch.empty((t,n),device=x.device,dtype=output_dtype)
    _project[(triton.cdiv(t,bm),triton.cdiv(n,bn))](x,bank.words,bank.scale,bank.zero,
        bias if bias is not None else bank.scale,base if base is not None else x,y,t,bank.k,n,
        bank.words.shape[1],bits//2,part,prefetch,bm,bn,bk,bias is not None,x.stride(0),x.stride(1),
        num_warps=4,num_stages=2,enable_fp_fusion=False)
    return y


class Projection(nn.Module):
    def __init__(self,bank,bits,bias=None,*,mode="affine",prefetch=False,tile=None,matched_output=False):
        super().__init__()
        if mode not in ("affine","combined","base_first","staged"):raise ValueError(mode)
        self.bank=bank;self.bits=bits;self.mode=mode;self.prefetch=prefetch;self.tile=tile
        self.matched_output=matched_output
        self.register_buffer("bias",None if bias is None else bias.detach().to(torch.bfloat16 if matched_output else bias.dtype))

    def output_dtypes(self,x):
        caller=torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else x.dtype
        return (torch.bfloat16 if self.matched_output else caller),caller

    def begin_base(self,x):
        return launch(x,self.bank,2,1,None,torch.float32,prefetch=self.prefetch,tile=self.tile)

    def finish_base(self,x,base):
        dtype,caller=self.output_dtypes(x)
        if self.bits==2:
            y=base if self.bias is None else base+self.bias
            return y.to(dtype).to(caller).reshape(*x.shape[:-1],self.bank.n)
        y=launch(x,self.bank,self.bits,2,self.bias,dtype,base=base,tile=self.tile)
        return y.to(caller).reshape(*x.shape[:-1],self.bank.n)

    def forward(self,x):
        dtype,caller=self.output_dtypes(x)
        if self.mode=="staged" and self.bits>2:
            base=self.begin_base(x)
            result=launch(x,self.bank,self.bits,2,self.bias,dtype,base=base,tile=self.tile)
        else:
            part={"affine":4,"combined":0,"base_first":3,"staged":1}[self.mode]
            result=launch(x,self.bank,self.bits,part,self.bias,dtype,prefetch=self.prefetch,tile=self.tile)
        return result.to(caller).view(*x.shape[:-1],self.bank.n)

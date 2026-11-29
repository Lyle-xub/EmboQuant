"""Four precision branches of the released CogACT action residual/normalization schedule."""
import ctypes as ct
from types import SimpleNamespace

import torch
from west_cog_slice_dit import pointwise,short_attention


def call(fn,*args):
    code=fn(*args)
    if code: raise RuntimeError(f"CogACT residual chain failed with CUDA status {code}")


def cogact_action_chain(engine,port,attention,pointwise):
    kinds={torch.float32:0,torch.bfloat16:1,torch.float16:2}

    def resnorm(x,delta,normalizer):
        x,delta=x.contiguous(),delta.contiguous()
        dtype=torch.promote_types(x.dtype,delta.dtype)
        norm_dtype=torch.float32 if torch.is_autocast_enabled() else dtype
        w,b=normalizer.weight,normalizer.bias
        width=x.shape[-1]
        residual=torch.empty_like(x,dtype=dtype)
        normed=torch.empty_like(x,dtype=norm_dtype)
        kinds_io=(kinds[x.dtype],kinds[delta.dtype],0 if w is None else kinds[w.dtype],
                  0 if b is None else kinds[b.dtype],kinds[dtype],kinds[norm_dtype])
        call(port.cogact_resnorm,x.data_ptr(),delta.data_ptr(),0 if w is None else w.data_ptr(),
             0 if b is None else b.data_ptr(),residual.data_ptr(),normed.data_ptr(),x.numel()//width,
             width,*kinds_io,float(normalizer.eps),torch.cuda.current_stream().cuda_stream)
        label=("residual-layernorm",width,*kinds_io)
        if label not in port.action_chain_checks:
            ref=pointwise(x,delta)
            ref_norm=normalizer(ref)
            first=float((ref.float()-residual.float()).abs().max())
            second=float((ref_norm.float()-normed.float()).abs().max())
            if first!=0 or second!=0:
                raise ValueError((label,first,second))
            port.action_chain_checks[label]=dict(op=label,residual_max_abs=first,norm_max_abs=second)
        return residual,normed

    def blocks(h):
        layers=engine.net.blocks
        x=layers[0].norm1(h)
        for index,block in enumerate(layers):
            trace=getattr(engine,"fused_capture_blocks",None)
            if trace is not None:
                trace.append((engine.state.current,index))
            att=block.attn
            update=att.proj(attention(att.qkv(x),att.num_heads,att.scale))
            h,x=resnorm(h,update,block.norm2)
            delta=block.mlp(x)
            if index+1<len(layers):
                h,x=resnorm(h,delta,layers[index+1].norm1)
            else:
                h=pointwise(h,delta)
        return h

    engine.port_blocks=blocks


def install(pipeline,build):
    p,i=ct.c_void_p,ct.c_int
    fn=ct.CDLL(str(build/"action-chain.so")).qg128_cogact_resnorm
    fn.argtypes=[p]*6+[i]*8+[ct.c_float,p]
    fn.restype=i
    port=SimpleNamespace(cogact_resnorm=fn,action_chain_checks={})
    cogact_action_chain(pipeline,port,short_attention,pointwise)
    return port.action_chain_checks

"""FlashRT CogACT DiT and shared normalization/activation stages for GR00T.

Install after checkpoint loading, quantization and physical projection merging.
The action head uses joint QKV and keeps attention within its own CFG sample.
"""
import ctypes as ct
from functools import lru_cache
import hashlib
import inspect
import os
from pathlib import Path

import torch
from torch import nn


ROOT=Path(__file__).resolve().parents[3]
KINDS={torch.float32:0,torch.bfloat16:1,torch.float16:2}
P=ct.c_void_p
I=ct.c_int
F=ct.c_float


@lru_cache(maxsize=1)
def library():
    path=Path(os.environ.get("FLASHRT_POLICY_KERNEL_LIB",str(ROOT/"flash_rt/libflashrt_slice_policy.so")))
    lib=ct.CDLL(str(path))
    for fn,args in ((lib.slice_policy_norm,[P,P,P,P,I,I,I,I,I,I,F,I,P]),
                    (lib.slice_policy_pointwise,[P,P,P,I,I,I,I,I,P]),
                    (lib.slice_policy_attention,[P,P,I,I,I,I,I,F,P])):
        fn.argtypes=args;fn.restype=I
    return lib


def _call(fn,x,*args):
    with torch.cuda.device(x.device):
        status=fn(*args,torch.cuda.current_stream(x.device).cuda_stream)
    if status:raise RuntimeError(f"FlashRT policy kernel launch failed with CUDA status {status}")


def normalization(x,w,b,eps,rms=False):
    x=x.contiguous()
    d=x.shape[-1]
    dtype=(torch.promote_types(x.dtype,w.dtype) if w is not None else x.dtype) if rms else (
        torch.float32 if torch.is_autocast_enabled() else x.dtype)
    if (not x.numel() or any(v is not None and (not v.is_contiguous() or v.numel()!=d or v.device!=x.device)
                              for v in (w,b))):
        raise ValueError("Unsupported dense policy normalization input")
    out=torch.empty_like(x,dtype=dtype)
    _call(library().slice_policy_norm,x,x.data_ptr(),w.data_ptr() if w is not None else 0,
          b.data_ptr() if b is not None else 0,out.data_ptr(),x.numel()//d,d,KINDS[x.dtype],
          KINDS[w.dtype] if w is not None else 0,KINDS[b.dtype] if b is not None else 0,KINDS[dtype],eps,int(rms))
    return out


def pointwise(x,y=None,op=0):
    x=x.contiguous()
    if y is not None and (x.shape!=y.shape or x.device!=y.device):raise ValueError("Wrong residual shape or device")
    if y is not None:y=y.contiguous()
    dtype=x.dtype if y is None else torch.promote_types(x.dtype,y.dtype)
    out=torch.empty_like(x,dtype=dtype)
    if x.numel():
        _call(library().slice_policy_pointwise,x,x.data_ptr(),y.data_ptr() if y is not None else 0,out.data_ptr(),
              x.numel(),KINDS[x.dtype],KINDS[y.dtype] if y is not None else 0,KINDS[dtype],op)
    return out


def short_attention(qkv,heads,scale):
    if qkv.ndim!=3 or qkv.shape[-1]%(heads*3):raise ValueError("Expected packed [B,T,3HD] attention operands")
    qkv=qkv.contiguous()
    batch,t,width=qkv.shape;d=width//(3*heads)
    out=qkv.new_empty((batch,t,heads*d))
    _call(library().slice_policy_attention,qkv,qkv.data_ptr(),out.data_ptr(),batch,t,heads,d,KINDS[qkv.dtype],scale)
    return out


def _cogact(block):
    att=block.attn
    if block.training or any(not isinstance(getattr(att,n,nn.Identity()),nn.Identity) for n in ("q_norm","k_norm")):
        raise ValueError("CogACT requires the verified inference attention configuration")
    def forward(x):
        qkv=att.qkv(block.norm1(x))
        a=short_attention(qkv,att.num_heads,att.scale)
        x=pointwise(x,att.proj(a))
        # timm's dropout is identity under eval; the physical MLP grouping remains live.
        return pointwise(x,block.mlp(block.norm2(x)))
    return forward


def install_policy_stages(core,model):
    """Install audited model stages and return their scope and binary fingerprint."""
    if model not in ("cogact","groot","pi05"):raise ValueError(model)
    if model=="pi05":return {"model":model,"stages":[],"scope":"π0.5 uses the separate policy-specific kernel and solver path"}
    lib=library()
    installed=[]
    blocks=0
    for name,module in list(core.named_modules()):
        cls=type(module).__name__
        if model=="cogact" and cls=="DiTBlock" and name.startswith("action_model.net."):
            module.forward=_cogact(module)
            blocks+=1;category="CogACT DiT with FlashRT self-attention and residual updates"
        elif type(module) is nn.LayerNorm and len(module.normalized_shape)==1:
            def norm(x,m=module):return normalization(x,m.weight,m.bias,m.eps)
            module.forward=norm;category="LayerNorm"
        elif type(module) is nn.GELU:
            op=1 if module.approximate=="tanh" else 2
            def gelu(x,code=op):return pointwise(x,op=code)
            module.forward=gelu;category="GELU"
        elif type(module) is nn.SiLU and not module.inplace:
            def silu(x):return pointwise(x,op=3)
            module.forward=silu;category="SiLU"
        elif cls in ("LlamaRMSNorm","Qwen3VLTextRMSNorm") and hasattr(module,"variance_epsilon"):
            src=inspect.getsource(type(module).forward)
            if "self.weight" not in src or "rsqrt" not in src or "1.0 + self.weight" in src:continue
            def rms(x,m=module):return normalization(x,m.weight,None,m.variance_epsilon,rms=True)
            module.forward=rms;category=cls
        else:continue
        installed.append({"path":name,"operation":category})
    if not installed or (model=="cogact" and blocks!=12):raise ValueError(("Unexpected model-stage coverage",model,blocks,len(installed)))
    return dict(model=model,stages=installed,dit_blocks=blocks,
                library_sha256=hashlib.sha256(Path(lib._name).read_bytes()).hexdigest())

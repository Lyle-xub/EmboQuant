"""Direct eager launch of π0.5 normalization and the Q/K rotary pair."""
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import torch


@lru_cache(maxsize=1)
def library():
    from torch.utils.cpp_extension import load
    root=Path(__file__).resolve().parent
    files=[root/"point_ops.cpp",root/"point_ops.cu"]
    digest=hashlib.sha256(b"".join(p.read_bytes() for p in files)+torch.__version__.encode()).hexdigest()[:14]
    name="vla_pi_eager_"+digest
    directory=root.parent/"eager-build"/name;directory.mkdir(parents=True,exist_ok=True)
    cuda_flags=["-O3","--fmad=false"]
    local_cxx=Path.home()/"Code/dependencies/AnyBCQ/envs/repro/bin/x86_64-conda-linux-gnu-g++"
    if not os.environ.get("CC") and local_cxx.is_file():cuda_flags+=["-ccbin",str(local_cxx)]
    return load(name,[str(p) for p in files],build_directory=str(directory),extra_cflags=["-O3"],
                extra_cuda_cflags=cuda_flags,with_cuda=True)


def rotate(module,original):
    call=library().rotate
    def forward(positions,query,key):
        if (torch.is_grad_enabled() or not query.is_cuda or query.ndim!=4 or key.ndim!=4 or positions.ndim!=2 or
                query.dtype not in (torch.float32,torch.float16,torch.bfloat16) or positions.dtype not in (torch.int32,torch.int64) or
                query.dtype!=key.dtype or query.shape[0]!=key.shape[0] or query.shape[2:]!=key.shape[2:] or
                query.shape[2]!=positions.shape[1] or query.shape[0]!=positions.shape[0] or
                query.shape[-1]%2 or not query.numel() or not key.numel() or not positions.is_cuda):
            return original(positions,query,key)
        return call(query,key,positions,module.cos_sin_cache)
    return forward


def rms(module,original,fused):
    engine=library();moments=engine.moments;affine=engine.affine;reduce=engine.rms
    def forward(x,cond=None):
        if (torch.is_grad_enabled() or not x.is_cuda or x.ndim!=3 or not x.is_contiguous() or not x.numel()
                or x.dtype not in (torch.bfloat16,torch.float16,torch.float32)):
            return original(x,cond)
        adaptive=cond is not None and module.dense is not None
        if adaptive and (cond.shape[-1]!=module.cond_dim or cond.ndim not in (2,3) or cond.shape[0]!=x.shape[0] or
                (cond.ndim==3 and cond.shape[1] not in (1,x.shape[1])) or module.dense._forward_pre_hooks or
                module.dense._forward_hooks or torch.nn.modules.module._global_forward_pre_hooks or torch.nn.modules.module._global_forward_hooks):
            return original(x,cond)
        inv=None if fused else moments(x,module.eps)
        if adaptive:
            mod=module.dense(cond.to(module.dense.weight.dtype))
            if mod.ndim==2:mod=mod.unsqueeze(1)
            gate=mod[...,2*x.shape[-1]:].to(x.dtype)
        else:mod=module.weight;gate=None
        y=reduce(x,mod,module.eps,adaptive) if fused else affine(x,inv,mod,adaptive)
        return y,gate
    return forward

"""FP32 large-N LUT kernels with independently selectable memory optimizations."""
import torch
from .reference import check_x
from ._nvrtc import launch
from .v2 import V2Config, v2_config, finish


def auto_impl(N, M, K, g):
    """Conservative dispatch: retain V2 outside the measured large-N domain."""
    if N==128 and M>=2048 and K>=2048 and g in (4,5):
        return "fused_n128"
    return previous_auto_impl(N,M,K,g)


def previous_auto_impl(N,M,K,g):
    """Frozen V3 default for fair regressions, including small/g=3 shapes."""
    return "fused_large" if N>=32 and M>=512 and K>=512 and g in (4,5) else "fused_fast"


def large_config(impl, N, M, K, g):
    if impl == "fused_reuse":
        return v2_config("fused_fast", N, max(M,512), K, g)
    # Static experimental configurations; selection is updated from recorded tuning.
    if impl == "fused_vector":
        return V2Config(8 if g==4 else 4,512,4,True,True,16,False)
    if impl in ("fused_word","fused_large"):
        return V2Config(4,512,1,True,True,16,g==5)
    raise ValueError(f"unknown large-N implementation: {impl}")


def kernel_spec(impl, cfg, g):
    name={"fused_reuse":"vec_lut_reuse","fused_vector":"vec_lut_vector",
          "fused_word":"vec_lut_word","fused_large":"vec_lut_word"}[impl]
    definitions=cfg.definitions(g)
    if name!="vec_lut_reuse":
        definitions+=(("VECTOR_LUT",1),)
    return name+".cu",name,definitions


@torch.no_grad()
def fused_large(X, packed, config=None, *, impl="fused_large"):
    check_x(X,packed,cuda=True)
    N,K=X.shape
    cfg=config if config is not None else large_config(impl,N,packed.M,K,packed.group_size)
    if not isinstance(cfg,V2Config):
        raise TypeError("large-N config must be V2Config")
    cfg.validate(packed.group_size,X.device)
    if not cfg.factorized or not cfg.channel_lanes or cfg.m_tile<128:
        raise ValueError("large-N kernels require factorized tables, channel lanes and MT>=128")
    if impl!="fused_reuse" and cfg.n_tile%4:
        raise ValueError("vector LUT requires n_tile divisible by 4")
    if impl in ("fused_word","fused_large") and cfg.m_tile!=512:
        raise ValueError("word packed loads require m_tile=512")
    if N*packed.M>2**31-1 or (N+cfg.n_tile-1)//cfg.n_tile>65535:
        raise ValueError("large-N output/grid exceeds supported CUDA range")
    splits=min(cfg.split_k,packed.data.shape[0])
    part=torch.empty((splits,N,packed.M),device=X.device,dtype=torch.float32)
    filename,name,defs=kernel_spec(impl,cfg,packed.group_size)
    launch(filename,name,[X,packed.data,packed.alpha,part],[N,packed.M,K,splits],
           ((packed.M+cfg.m_tile-1)//cfg.m_tile,(N+cfg.n_tile-1)//cfg.n_tile,splits),
           device=X.device,shared=cfg.shared_bytes(packed.group_size),definitions=defs)
    return finish(part,packed,N,splits,cfg.definitions(packed.group_size))

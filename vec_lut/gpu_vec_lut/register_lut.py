"""Experimental warp-register LUT; retains the original packed byte format."""
import torch
from .reference import check_x
from .v4 import V4Config,compact_table
from .v2 import V2Config,finish
from ._nvrtc import launch


@torch.no_grad()
def register_lut(X,packed,cfg=V4Config(),*,max_lut_bytes=256*1024**2):
    check_x(X,packed,cuda=True)
    if not isinstance(cfg,V4Config):
        raise TypeError("config must be V4Config")
    cfg.validate(packed.group_size,X.device)
    if cfg.symmetric or cfg.token_lanes!=1 or cfg.vector_major or cfg.channels_per_thread<4:
        raise ValueError("register LUT requires factorized LN=1")
    N,K=X.shape
    if N*packed.M>2**31-1 or (N+cfg.n_tile-1)//cfg.n_tile>65535:
        raise ValueError("register output/grid exceeds supported CUDA range")
    table=compact_table(X,packed.group_size,cfg,max_lut_bytes) if cfg.prebuilt else None
    splits=min(cfg.split_k,packed.data.shape[0])
    part=torch.empty((splits,N,packed.M),dtype=torch.float32,device=X.device)
    launch("vec_lut_register.cu","vec_lut_register",[X,table,packed.data,packed.alpha,part],
           [N,packed.M,K,splits],((packed.M+cfg.m_tile-1)//cfg.m_tile,(N+cfg.n_tile-1)//cfg.n_tile,splits),
           device=X.device,definitions=cfg.definitions(packed.group_size))
    return finish(part,packed,N,splits,V2Config().definitions(packed.group_size))

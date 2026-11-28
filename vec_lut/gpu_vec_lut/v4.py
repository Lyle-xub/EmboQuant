"""FP32 cross-CTA table materialization and 2-D token/channel lane experiments."""
from dataclasses import dataclass
import torch
from .reference import check_group,check_x,check_matrix
from ._nvrtc import launch
from .v2 import V2Config,finish


@dataclass(frozen=True)
class V4Config:
    token_lanes: int = 1
    channels_per_thread: int = 4
    token_vectors: int = 1
    groups_per_tile: int = 1
    split_k: int = 16
    prebuilt: bool = False
    warp_builder: bool = False
    symmetric: bool = False
    replicas: int = 0
    pipeline: bool = False
    vector_major: bool = False
    cooperative_build: bool = False

    @property
    def n_tile(self):
        return self.token_lanes*4*self.token_vectors

    @property
    def m_tile(self):
        return 128//self.token_lanes*self.channels_per_thread

    def rows(self,g):
        return (3**g+1)//2 if self.symmetric else 3**(g//2)+3**(g-g//2)

    def shared_bytes(self,g):
        return self.n_tile*self.rows(g)*self.groups_per_tile*4*max(1,self.replicas)*(2 if self.pipeline else 1)

    def table_shape(self,N,K,g):
        prefix=((K+g-1)//g,(N+self.n_tile-1)//self.n_tile)
        return prefix+((self.n_tile//4,self.rows(g),4) if self.vector_major else (self.rows(g),self.n_tile))

    def definitions(self,g):
        return (("GROUP",g),("LN",self.token_lanes),("MC",self.channels_per_thread),
                ("RN",self.token_vectors),("SG",self.groups_per_tile),
                ("PREBUILT",int(self.prebuilt)),("WARP_BUILDER",int(self.warp_builder)),
                ("SYMMETRIC",int(self.symmetric)),("REPLICAS",self.replicas),("PIPELINE",int(self.pipeline)),
                ("VECTOR_MAJOR",int(self.vector_major)))

    def validate(self,g,device):
        check_group(g)
        if any(type(v) is not int for v in (self.token_lanes,self.channels_per_thread,
                self.token_vectors,self.groups_per_tile,self.split_k,self.replicas)):
            raise TypeError("V4 integer configuration fields must be integers")
        if self.token_lanes not in (1,2,4,8,16,32) or self.channels_per_thread not in (1,2,4,8,16,32):
            raise ValueError("unsupported V4 lane/channel tile")
        if self.token_vectors not in (1,2,4,8) or self.groups_per_tile not in (1,2,4,8,16):
            raise ValueError("unsupported V4 token/group vectors")
        if self.split_k not in (1,2,4,8,16,32,64):
            raise ValueError("unsupported V4 split_k")
        if self.replicas not in (0,8,16,32):
            raise ValueError("unsupported shared table replication")
        if any(type(b) is not bool for b in (self.prebuilt,self.warp_builder,self.symmetric,self.pipeline,
                                            self.vector_major,self.cooperative_build)):
            raise TypeError("prebuilt/warp_builder/symmetric/pipeline must be bool")
        if self.pipeline and (not self.prebuilt or self.replicas):
            raise ValueError("pipeline requires prebuilt tables without replication")
        if self.vector_major and self.replicas:
            raise ValueError("vector-major layout cannot combine with replication")
        if self.cooperative_build and (not self.vector_major or self.symmetric):
            raise ValueError("cooperative build requires vector-major factorized tables")
        prop=torch.cuda.get_device_properties(device)
        if self.pipeline and prop.major<8:
            raise ValueError("cp.async pipeline requires SM80 or newer")
        if self.shared_bytes(g)>getattr(prop,"shared_memory_per_block_optin",prop.shared_memory_per_block):
            raise ValueError("V4 shared memory exceeds device limit")
        return self


def n128_config(g,device=None):
    """Fixed selection from recorded N=128 tuning; no runtime autotuning."""
    check_group(g)
    capable=torch.cuda.get_device_properties(device).major>=8
    return V4Config(token_lanes=1,channels_per_thread=2,token_vectors=4,
                    groups_per_tile=4 if g==4 else 2,split_k=8,prebuilt=True,
                    warp_builder=True,pipeline=capable,vector_major=True,cooperative_build=True)


@torch.no_grad()
def compact_table(X,g,cfg,max_bytes=256*1024**2):
    check_matrix(X,"X",torch.float32)
    if not X.is_cuda or X.requires_grad:
        raise ValueError("compact_table requires CUDA X without gradients")
    if not isinstance(cfg,V4Config):
        raise TypeError("config must be V4Config")
    cfg.validate(g,X.device)
    shape=cfg.table_shape(*X.shape,g)
    import math
    count=math.prod(shape)
    if count*4>max_bytes or count>2**31-1:
        raise ValueError("compact LUT exceeds configured memory/index cap")
    table=torch.empty(shape,dtype=torch.float32,device=X.device)
    kernel="build_compact_vector" if cfg.cooperative_build else "build_compact"
    blocks=(count//(cfg.rows(g)*4)+3)//4 if cfg.cooperative_build else (count+127)//128
    launch("vec_lut_v4.cu",kernel,[X,table],list(X.shape),(blocks,1,1),
           device=X.device,definitions=cfg.definitions(g))
    return table


@torch.no_grad()
def fused_v4(X,packed,cfg=V4Config(),*,max_lut_bytes=256*1024**2):
    check_x(X,packed,cuda=True)
    if not isinstance(cfg,V4Config):
        raise TypeError("config must be V4Config")
    cfg.validate(packed.group_size,X.device)
    N,K=X.shape
    if N*packed.M>2**31-1 or (N+cfg.n_tile-1)//cfg.n_tile>65535:
        raise ValueError("V4 output/grid exceeds supported CUDA range")
    table=compact_table(X,packed.group_size,cfg,max_lut_bytes) if cfg.prebuilt else None
    splits=min(cfg.split_k,packed.data.shape[0])
    part=torch.empty((splits,N,packed.M),dtype=torch.float32,device=X.device)
    launch("vec_lut_v4.cu","vec_lut_v4",[X,table,packed.data,packed.alpha,part],
           [N,packed.M,K,splits],((packed.M+cfg.m_tile-1)//cfg.m_tile,(N+cfg.n_tile-1)//cfg.n_tile,splits),
           device=X.device,definitions=cfg.definitions(packed.group_size),shared=cfg.shared_bytes(packed.group_size))
    return finish(part,packed,N,splits,V2Config().definitions(packed.group_size))

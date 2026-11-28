"""FP32 shared-memory factorization, K batching, coalesced channels and Split-K."""
from dataclasses import dataclass, replace
import torch
from .reference import check_x, check_group
from ._nvrtc import launch


@dataclass(frozen=True)
class V2Config:
    n_tile: int = 8
    m_tile: int = 64
    groups_per_tile: int = 16
    factorized: bool = True
    channel_lanes: bool = True
    split_k: int = 16
    warp_builder: bool = False

    def shared_bytes(self, g):
        a = g//2
        rows = 3**a + 3**(g-a) if self.factorized else 3**g
        return self.n_tile*self.groups_per_tile*rows*4

    def definitions(self, g):
        return (("GROUP",g), ("NT",self.n_tile), ("MT",self.m_tile),
                ("SG",self.groups_per_tile), ("FACTOR",int(self.factorized)),
                ("CHANNEL_LANES",int(self.channel_lanes)),("WARP_BUILDER",int(self.warp_builder)))

    def validate(self, g, device):
        check_group(g)
        if self.n_tile not in (1,2,4,8,16,32) or self.m_tile not in (32,64,128,256,512):
            raise ValueError("unsupported V2 token/channel tile")
        if self.groups_per_tile not in (1,2,4,8,16,32) or self.split_k not in (1,2,4,8,16,32,64):
            raise ValueError("unsupported V2 groups/split_k")
        if type(self.factorized) is not bool or type(self.channel_lanes) is not bool:
            raise TypeError("factorized/channel_lanes must be bool")
        if type(self.warp_builder) is not bool or (self.warp_builder and not self.factorized):
            raise ValueError("warp_builder requires factorized FP32 tables")
        prop=torch.cuda.get_device_properties(device)
        limit=getattr(prop,"shared_memory_per_block_optin",prop.shared_memory_per_block)
        if self.shared_bytes(g)>limit:
            raise ValueError(f"shared memory {self.shared_bytes(g)} exceeds device limit {limit}")
        return self


def v2_config(impl, N, M=None, K=None, g=5):
    if impl == "fused_fast":
        # Fixed, explicit heuristic from the recorded RTX 5070 Ti experiments.
        # No timing, JIT choice search or change of arithmetic precision in inference.
        nt=min(4,1 << (N-1).bit_length())
        mt=128 if N==1 or g<5 else 512
        sg=4 if N==1 or g==5 else 1
        if M is not None and M<mt:
            mt=64 if M<=64 else 128
        split=16 if K is None or K>256 else 1
        return V2Config(nt,mt,sg,True,True,split,g==5)
    nt=min(8, 1 << (N-1).bit_length())
    base=V2Config(n_tile=nt,groups_per_tile=1,factorized=False,channel_lanes=False,split_k=1)
    configs={"fused_v2_full":base,
             "fused_factorized":replace(base,factorized=True),
             "fused_batched":replace(base,factorized=True,groups_per_tile=16),
             "fused_coalesced":replace(base,factorized=True,groups_per_tile=16,channel_lanes=True),
             "fused_split":replace(base,factorized=True,groups_per_tile=16,channel_lanes=True,split_k=16)}
    if impl not in configs:
        raise ValueError(f"unsupported V2 impl {impl}")
    return configs[impl]


def finish(partial, packed, N, splits, definitions):
    if splits==1:
        return partial[0]
    y=torch.empty((N,packed.M),dtype=torch.float32,device=packed.device)
    launch("vec_lut_v2.cu","reduce_split",[partial,packed.alpha,y],[N,packed.M,splits],
           ((y.numel()+127)//128,1,1),device=packed.device,definitions=definitions)
    return y


@torch.no_grad()
def fused_v2(X,packed,config=None,*,impl="fused_split"):
    check_x(X,packed,cuda=True)
    N,K=X.shape
    cfg=config if config is not None else v2_config(impl,N,packed.M,K,packed.group_size)
    if not isinstance(cfg,V2Config):
        raise TypeError("config must be V2Config")
    cfg.validate(packed.group_size,X.device)
    if N*packed.M>2**31-1 or (N+cfg.n_tile-1)//cfg.n_tile>65535:
        raise ValueError("V2 output or token grid exceeds supported 32-bit/CUDA grid range")
    splits=min(cfg.split_k,packed.data.shape[0])
    partial=torch.empty((splits,N,packed.M),device=X.device,dtype=torch.float32)
    launch("vec_lut_v2.cu","vec_lut_v2",[X,packed.data,packed.alpha,partial],
           [N,packed.M,K,splits],((packed.M+cfg.m_tile-1)//cfg.m_tile,(N+cfg.n_tile-1)//cfg.n_tile,splits),
           device=X.device,shared=cfg.shared_bytes(packed.group_size),definitions=cfg.definitions(packed.group_size))
    return finish(partial,packed,N,splits,cfg.definitions(packed.group_size))


@torch.no_grad()
def direct_split(X,packed,*,split_k=16,n_tile=4):
    check_x(X,packed,cuda=True)
    if split_k not in (1,2,4,8,16,32,64) or n_tile not in (1,2,4,8):
        raise ValueError("unsupported Direct split_k/n_tile")
    N,K=X.shape
    if N*packed.M>2**31-1 or (N+n_tile-1)//n_tile>65535:
        raise ValueError("Direct output or token grid exceeds supported 32-bit/CUDA grid range")
    splits=min(split_k,packed.data.shape[0])
    partial=torch.empty((splits,N,packed.M),device=X.device,dtype=torch.float32)
    launch("direct_split.cu","direct_split",[X,packed.data,packed.alpha,partial],
           [N,packed.M,K,splits],((packed.M+127)//128,(N+n_tile-1)//n_tile,splits),
           device=X.device,definitions=(("GROUP",packed.group_size),("DN",n_tile)))
    return finish(partial,packed,N,splits,V2Config().definitions(packed.group_size))


def direct_config(N,K):
    return dict(n_tile=1 if N==1 else 8,split_k=1 if K<=256 else 64 if N<=8 else 16)

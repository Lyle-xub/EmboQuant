"""Opt-in Binary8 token-lane shared LUT. No changes to historical auto routing.

The offline uint16 [E,ceil(K/8),M] layout is identical to PreparedN50AMV.
One dynamic depth is shared by the whole chunk. k_tile counts EIGHT K values.
"""
import torch
from .. import _nvrtc
from .packed import validate_input, tensor_check
from .n50_backend import binary8_pack
from .official_structured import OfficialStructuredWeights


class PreparedChunkBinaryLUT:
    def __init__(self,x,weights,*,warps=4,outputs_per_warp=8,k_tile=1,
                 split_k=8,token_tile=32,builder=1,fold_affine=False,centered=False,
                 workspace_cap_mib=64):
        structure=weights if isinstance(weights,OfficialStructuredWeights) else None
        if fold_affine and structure is None:
            raise ValueError('fold_affine requires verified OfficialStructuredWeights')
        p=structure.packed if structure is not None else weights
        validate_input(x,p)
        if not x.is_cuda:raise RuntimeError('Chunk Binary8 requires CUDA')
        if p.g!=4 or p.QG!=128 or not 1<=x.shape[0]<=64:
            raise ValueError('g4/QG128 and 1..64 tokens required')
        if warps not in (1,2,4,8) or outputs_per_warp not in (1,2,4,8,16,32):
            raise ValueError('Unsupported warp/output configuration')
        if k_tile not in (1,2) or k_tile>warps or token_tile not in (32,64):
            raise ValueError('k_tile 1/2 <= warps, token_tile 32/64 required')
        if split_k not in (1,2,4,8,16) or builder not in (0,1):
            raise ValueError('Unsupported split/builder')
        self.p=p;self.n=x.shape[0];self.warps=warps;self.oc=outputs_per_warp
        self.splits=min(split_k,p.B);self.nt=token_tile;self.kt=k_tile
        self.shared=(k_tile*(128 if centered else 256)+warps)*token_tile*4
        if self.shared>torch.cuda.get_device_properties(p.device).shared_memory_per_block_optin:
            raise ValueError('Binary8 shared LUT exceeds hardware limit')
        self.workspace_bytes=self.splits*self.n*p.M*4 if self.splits>1 else 0
        if self.workspace_bytes>workspace_cap_mib*1024**2 or self.splits*self.n*p.M>2147483647:
            raise ValueError('Split-K workspace/index limit')
        self.codes=binary8_pack(p)
        self.structure=structure if fold_affine else None
        self.s=structure.s0 if fold_affine else p.scales.transpose(1,2).contiguous()
        self.a=structure.z0 if fold_affine else p.offsets.transpose(1,2).contiguous()
        self.source='mobiquant/chunk_binary_centered.cu' if centered else 'mobiquant/chunk_binary_lut.cu'
        self.name='amv_chunk_binary'
        self.definitions=tuple(dict(CB_W=warps,CB_C=outputs_per_warp,CB_KT=k_tile,
                                   CB_NT=token_tile,CB_BUILD=builder,CB_FOLD=int(fold_affine)).items())
        self.resources=_nvrtc.resources(self.source,self.name,p.device,self.definitions,self.shared,warps*32)
        self.impl='chunk_binary_token_lut_experimental'

    def layout(self,x):
        tensor_check(x,(self.n,self.p.K),torch.float32,self.p.device,'X')
        return x.T.contiguous()

    def kernel(self,xt,depth):
        p=self.p;n=self.n
        tensor_check(xt,(p.K,n),torch.float32,p.device,'XT')
        tensor_check(depth,(1,),torch.int32,p.device,'Chunk depth')
        y=torch.empty((n,p.M),device=p.device,dtype=torch.float32)
        partial=torch.empty((self.splits,n,p.M),device=p.device,dtype=torch.float32) if self.splits>1 else y
        _nvrtc.launch(self.source,self.name,[xt,self.codes,self.s,self.a,p.bias,depth,partial],
                      [n,p.M,p.K,p.E,self.splits],((p.M+self.warps*self.oc-1)//(self.warps*self.oc),
                      (n+self.nt-1)//self.nt,self.splits),device=p.device,threads=self.warps*32,
                      shared=self.shared,definitions=self.definitions)
        if self.splits>1:
            _nvrtc.launch('mobiquant/chunk_vector_lut.cu','amv_chunk_vec_reduce',[partial,y],
                          [n*p.M,self.splits],((n*p.M+255)//256,1,1),device=p.device,threads=256)
        return y

    def __call__(self,x,depth):return self.kernel(self.layout(x),depth)

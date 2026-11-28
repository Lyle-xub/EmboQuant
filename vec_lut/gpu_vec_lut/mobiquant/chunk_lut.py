"""Opt-in experimental GPU LUT backend for one Action Chunk (H<=64).

Primary goal: exercise a TRUE 1->N LUT read: warp lanes read consecutive
Token values for the SAME packed weight index. This kernel is not claimed
faster than the existing Binary8 or W8 kernels without a GPU benchmark.
"""
from __future__ import annotations
import torch
from .. import _nvrtc
from .packed import validate_input,tensor_check


class PreparedChunkVecLUT:
    uses_global_lut = True
    def __init__(self, x: torch.Tensor, p, *, warps=4, outputs_per_warp=2,
                 split_k=1, workspace_cap_mib=64):
        validate_input(x, p)
        if not x.is_cuda:
            raise RuntimeError('PreparedChunkVecLUT requires an NVIDIA CUDA device')
        if p.g != 4 or p.QG != 128:
            raise ValueError('Chunk LUT v1 requires g=4, QG=128')
        if x.shape[0] > 64:
            raise ValueError('Chunk LUT v1 supports up to 64 Token positions')
        if warps not in (1,2,4,8) or outputs_per_warp not in (1,2,4,8,16,32):
            raise ValueError('Invalid warps / outputs_per_warp configuration')
        if split_k not in (1,2,4,8,16):
            raise ValueError('Invalid split_k')
        self.n, self.p = x.shape[0],p
        self.npad = ((self.n+31)//32)*32
        self.warps=warps
        self.oc=outputs_per_warp
        self.splits=min(split_k,p.B)
        self.source='mobiquant/chunk_vector_lut.cu'
        self.definitions=(('AMV_CHUNK_WARPS',warps),('AMV_CHUNK_OUTS_PER_WARP',outputs_per_warp))
        table_bytes=p.T*32*self.npad*4 if self.uses_global_lut else 0
        aux_bytes=p.B*self.npad*4 if self.uses_global_lut else 0
        partial_bytes=(self.splits*self.n*p.M*4) if self.splits>1 else 0
        if table_bytes+aux_bytes+partial_bytes>workspace_cap_mib*1024*1024:
            raise ValueError('Chunk LUT workspace exceeds configured cap')
        self.workspace_bytes=table_bytes+aux_bytes+partial_bytes
        self.resources=None  # queried explicitly in benchmarks, not preparation
        self.impl='chunk_vec_lut_experimental'

    def layout(self,x):
        tensor_check(x,(self.n,self.p.K),torch.float32,self.p.device,'X')
        return x.T.contiguous()

    def kernel(self,xt:torch.Tensor,depth:torch.Tensor):
        p=self.p
        tensor_check(xt,(p.K,self.n),torch.float32,p.device,'XT')
        tensor_check(depth,(1,),torch.int32,p.device,'Chunk depth')
        # Device-side depth must be initialized by a ChunkPrecisionPlan. Its
        # value is purposefully NOT read on CPU, preserving CUDA Graph replay.
        n,t,b=self.n,p.T,p.B
        table=torch.empty((t,32,self.npad),dtype=torch.float32,device=p.device)
        sx=torch.empty((b,self.npad),dtype=torch.float32,device=p.device)
        _nvrtc.launch(self.source,'amv_chunk_vec_build',[xt,table],[n,p.K,self.npad],
                      (t,1,1),device=p.device,threads=self.npad,definitions=self.definitions)
        _nvrtc.launch(self.source,'amv_chunk_vec_sum',[xt,sx],[n,p.K,p.QG,self.npad],
                      (b,1,1),device=p.device,threads=self.npad,definitions=self.definitions)
        y=torch.empty((n,p.M),dtype=torch.float32,device=p.device)
        partial=torch.empty((self.splits,n,p.M),dtype=torch.float32,device=p.device) if self.splits>1 else y
        _nvrtc.launch(self.source,'amv_chunk_vec_lookup',
                      [table,sx,p.codes,p.scales,p.offsets,p.bias,depth,partial],
                      [n,p.M,p.K,p.E,p.QG,self.npad,self.splits],
                      ((p.M+self.warps*self.oc-1)//(self.warps*self.oc),
                       (n+31)//32,self.splits),device=p.device,
                      threads=self.warps*32,definitions=self.definitions)
        if self.splits>1:
            _nvrtc.launch(self.source,'amv_chunk_vec_reduce',[partial,y],
                          [n*p.M,self.splits],((n*p.M+255)//256,1,1),
                          device=p.device,threads=256,definitions=self.definitions)
        return y

    def __call__(self,x,depth:torch.Tensor):
        return self.kernel(self.layout(x),depth)


class ChunkVecLUTLayer:
    """Use an already-created plan; never run a router inside each linear layer.

    Instantiate once per layer, call plan=controller.begin_query(...) once per
    policy query, and pass the plan to all denoising steps.
    """
    def __init__(self,x,p,*,layer_index:int,backend="global",**kernel_config):
        if backend not in ("global", "fused"):
            raise ValueError("backend must be global or fused")
        self.layer_index=layer_index
        cls = PreparedChunkVecLUT if backend == "global" else PreparedChunkFusedVecLUT
        self.prepared=cls(x,p,**kernel_config)

    def __call__(self,x,plan,step_index:int):
        return self.prepared(x,plan.level_for(self.layer_index,step_index))

@torch.no_grad()
def chunk_vector_lut_reference(x:torch.Tensor,p,depth:int):
    """Small CPU/GPU oracle for factorized-32 table indexing; NOT an accelerator.

    This reconstructs the proposed CUDA table directly from x, so indexing
    and quant-group math can be checked even when NVRTC/CUDA is unavailable.
    """
    validate_input(x,p)
    if p.g!=4 or not 1<=depth<=p.E:
        raise ValueError('g=4 and a valid fixed prefix depth are required')
    if x.shape[0] > 64:
        raise ValueError('Reference limited to <=64 token positions')
    n=x.shape[0];out=torch.zeros((n,p.M),device=x.device,dtype=torch.float32)
    digits=torch.arange(16,device=x.device)
    dlo=(digits&3).float();dhi=(digits>>2).float()
    for b in range(p.B):
        raw=[torch.zeros_like(out) for _ in range(depth)]
        for t in range(b*(p.QG//4),min((b+1)*(p.QG//4),p.T)):
            row=torch.nn.functional.pad(x[:,t*4:min((t+1)*4,p.K)],
                                        (0,4-min(4,p.K-t*4)))
            lo=row[:,0:1]*dlo+row[:,1:2]*dhi
            hi=row[:,2:3]*dlo+row[:,3:4]*dhi
            for e in range(depth):
                code=p.codes[e,t].long()
                raw[e]+=lo[:,code&15]+hi[:,code>>4]
        sx=x[:,b*p.QG:min((b+1)*p.QG,p.K)].sum(1,keepdim=True)
        for e in range(depth):
            out+=raw[e]*p.scales[e,:,b] + sx*p.offsets[e,:,b]
    if p.bias is not None:out+=p.bias
    return out


class PreparedChunkFusedVecLUT(PreparedChunkVecLUT):
    """Second opt-in prototype: fused shared-memory streamed LUT, no global L.

    Uses two token segments of 32 inside each warp, CTA-uniform chunk depth.
    Validated experimental kernel; see isolated chunk_v1 measurements.
    """
    uses_global_lut = False
    def __init__(self,x,p,*,warps=4,outputs_per_warp=2,k_tile=4,split_k=1,
                 workspace_cap_mib=64):
        super().__init__(x,p,warps=warps,outputs_per_warp=outputs_per_warp,
                         split_k=split_k,workspace_cap_mib=workspace_cap_mib)
        if k_tile not in (1,2,4,8,16):
            raise ValueError('k_tile must be 1,2,4,8,16 (t groups of four K values)')
        self.k_tile=k_tile
        self.source='mobiquant/chunk_fused_vec_lut.cu'
        self.definitions=(('AMV_CHUNK_WARPS',warps),
                          ('AMV_CHUNK_OUTS_PER_WARP',outputs_per_warp),
                          ('AMV_CHUNK_KT',k_tile))
        self.shared=(k_tile*32*64+64)*4
        if self.shared>torch.cuda.get_device_properties(p.device).shared_memory_per_block_optin:
            raise ValueError('Fused LUT exceeds max dynamic shared memory')
        self.impl='chunk_fused_vec_lut_experimental'
        self.workspace_bytes=self.splits*self.n*p.M*4 if self.splits>1 else 0

    def kernel(self,xt:torch.Tensor,depth:torch.Tensor):
        p=self.p
        tensor_check(xt,(p.K,self.n),torch.float32,p.device,'XT')
        tensor_check(depth,(1,),torch.int32,p.device,'Chunk depth')
        n=self.n
        y=torch.empty((n,p.M),device=p.device,dtype=torch.float32)
        partial=torch.empty((self.splits,n,p.M),device=p.device,dtype=torch.float32) if self.splits>1 else y
        _nvrtc.launch(self.source,'amv_chunk_fused_lookup',
                      [xt,p.codes,p.scales,p.offsets,p.bias,depth,partial],
                      [n,p.M,p.K,p.E,p.QG,self.splits],
                      ((p.M+self.warps*self.oc-1)//(self.warps*self.oc),1,self.splits),
                      device=p.device,threads=self.warps*32,shared=self.shared,
                      definitions=self.definitions)
        if self.splits>1:
            _nvrtc.launch('mobiquant/chunk_vector_lut.cu','amv_chunk_vec_reduce',
                          [partial,y],[n*p.M,self.splits],
                          ((n*p.M+255)//256,1,1),device=p.device,threads=256)
        return y


class PreparedChunkFusedOptimized(PreparedChunkVecLUT):
    """LUT-first L2 candidate: configurable token tile and wider M reuse.

    k_tile is the number of g4 table groups, not scalar K values. The
    original 64-token fused kernel remains separately available for ablation.
    """
    uses_global_lut = False
    def __init__(self,x,p,*,warps=4,outputs_per_warp=16,k_tile=8,split_k=8,
                 token_tile=32,workspace_cap_mib=64):
        super().__init__(x,p,warps=warps,outputs_per_warp=outputs_per_warp,
                         split_k=split_k,workspace_cap_mib=workspace_cap_mib)
        if k_tile not in (4,8,16) or token_tile not in (32,64):
            raise ValueError('k_tile in 4/8/16 and token_tile in 32/64 required')
        self.k_tile=k_tile;self.token_tile=token_tile
        self.codes=p.codes
        self.source='mobiquant/chunk_fused_vec_lut_opt.cu'
        self.definitions=(('AMV_CHUNK_WARPS',warps),('AMV_CHUNK_OUTS_PER_WARP',outputs_per_warp),
                          ('AMV_CHUNK_KT',k_tile),('AMV_CHUNK_NT',token_tile))
        self.shared=(k_tile*32*token_tile+token_tile)*4
        if self.shared>torch.cuda.get_device_properties(p.device).shared_memory_per_block_optin:
            raise ValueError(f'Fused LUT requires {self.shared} shared bytes, exceeds GPU opt-in limit')
        self.impl='chunk_fused_vec_lut_optimized'
        self.workspace_bytes=self.splits*self.n*p.M*4 if self.splits>1 else 0

    def kernel(self,xt,depth):
        p=self.p;n=self.n
        tensor_check(xt,(p.K,n),torch.float32,p.device,'XT')
        tensor_check(depth,(1,),torch.int32,p.device,'Chunk depth')
        y=torch.empty((n,p.M),device=p.device,dtype=torch.float32)
        partial=torch.empty((self.splits,n,p.M),device=p.device,dtype=torch.float32) if self.splits>1 else y
        _nvrtc.launch(self.source,'amv_chunk_fused_lookup',
                      [xt,self.codes,p.scales,p.offsets,p.bias,depth,partial],[n,p.M,p.K,p.E,p.QG,self.splits],
                      ((p.M+self.warps*self.oc-1)//(self.warps*self.oc),(n+self.token_tile-1)//self.token_tile,self.splits),
                      device=p.device,threads=self.warps*32,shared=self.shared,definitions=self.definitions)
        if self.splits>1:
            _nvrtc.launch('mobiquant/chunk_vector_lut.cu','amv_chunk_vec_reduce',[partial,y],
                          [n*p.M,self.splits],((n*p.M+255)//256,1,1),device=p.device,threads=256)
        return y


class PreparedChunkFusedTuned(PreparedChunkFusedOptimized):
    """Second ablation: bounded slice unrolling and optional offline [E,M,T].

    The prefix condition stays device-dynamic; unrolling only gives each slice
    accumulator a constant register address. This is still a shared LUT kernel.
    """
    def __init__(self,x,p,*,slice_unroll=True,weight_layout='etm',**config):
        super().__init__(x,p,**config)
        if weight_layout not in ('etm','emt'):raise ValueError('weight_layout must be etm or emt')
        self.source='mobiquant/chunk_fused_vec_lut_v2.cu'
        self.definitions+= (('AMV_CHUNK_SLICE_UNROLL',int(slice_unroll)),('AMV_CHUNK_EMT',int(weight_layout=='emt')))
        self.codes=p.codes if weight_layout=='etm' else p.codes.permute(0,2,1).contiguous()
        self.impl='chunk_fused_vec_lut_tuned'


class PreparedChunkOfficialFused(PreparedChunkFusedOptimized):
    """Shared LUT with a single weighted accumulator for verified official slices.

    Explicitly requires OfficialStructuredWeights. Independent affine slices are
    not accepted. The FP32 association changes, but fmad/TF32 remain disabled.
    No W8 packing or integer dot product is used: all four original Slice codes
    index the same shared factorized table.
    """
    def __init__(self,x,structure,**config):
        from .official_structured import OfficialStructuredWeights
        if not isinstance(structure,OfficialStructuredWeights):
            raise ValueError('Verified OfficialStructuredWeights required; no synthetic inference')
        super().__init__(x,structure.packed,**config)
        self.structure=structure
        self.source='mobiquant/chunk_fused_vec_lut_official.cu'
        self.impl='chunk_fused_vec_lut_official'

    def kernel(self,xt,depth):
        p=self.p;n=self.n
        tensor_check(xt,(p.K,n),torch.float32,p.device,'XT')
        tensor_check(depth,(1,),torch.int32,p.device,'Chunk depth')
        y=torch.empty((n,p.M),device=p.device,dtype=torch.float32)
        partial=torch.empty((self.splits,n,p.M),device=p.device,dtype=torch.float32) if self.splits>1 else y
        _nvrtc.launch(self.source,'amv_chunk_fused_lookup',
                      [xt,self.codes,self.structure.s0,self.structure.z0,p.bias,depth,partial],
                      [n,p.M,p.K,p.E,p.QG,self.splits],
                      ((p.M+self.warps*self.oc-1)//(self.warps*self.oc),(n+self.token_tile-1)//self.token_tile,self.splits),
                      device=p.device,threads=self.warps*32,shared=self.shared,definitions=self.definitions)
        if self.splits>1:
            _nvrtc.launch('mobiquant/chunk_vector_lut.cu','amv_chunk_vec_reduce',[partial,y],
                          [n*p.M,self.splits],((n*p.M+255)//256,1,1),device=p.device,threads=256)
        return y


class PreparedChunkOfficialStreamed(PreparedChunkOfficialFused):
    """L2 ablation: reuse table input loads for U and optional offline t-word32.

    Both retain shared factorized lookup and original Slice semantics. Word32
    packs four consecutive t codes; its extra resident storage is not free.
    """
    def __init__(self,x,structure,*,reuse_u=True,code_word32=False,**config):
        super().__init__(x,structure,**config)
        self.source='mobiquant/chunk_fused_vec_lut_streamed.cu'
        self.definitions+=(('AMV_CHUNK_REUSE_U',int(reuse_u)),('AMV_CHUNK_WORD32',int(code_word32)))
        if reuse_u:self.shared=(self.k_tile*32+self.warps)*self.token_tile*4
        if self.shared>torch.cuda.get_device_properties(self.p.device).shared_memory_per_block_optin:
            raise ValueError('Shared memory with U exceeds hardware limit')
        if code_word32:
            from .official_structured import word32_pack
            self.codes=word32_pack(self.p)
        self.impl='chunk_fused_vec_lut_streamed'

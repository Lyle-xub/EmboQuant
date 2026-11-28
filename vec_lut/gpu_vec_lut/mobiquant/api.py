"""Checked APIs and prepared launches (weights and masks are immutable).

The prepared object validates masks once; use it when a fixed mask is reused.
Public calls validate CUDA mask values synchronously and include that overhead.
"""
import torch
from .. import _nvrtc
from .packed import validate_input, tensor_check

class PreparedAMV:
    def __init__(self, x, p, mask=None, *, fixed_slices=None, impl="direct_packed_naive", **config):
        validate_input(x,p,mask,fixed_slices)
        if x.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("AMV-LUT CUDA unavailable; use reference_mobislice_mm on CPU")
        self.requested_impl=impl
        if impl=="direct_packed_coalesced":
            config=dict(metadata_layout=1,**config);impl="direct_packed_tiled"
        if impl=="auto" and not config:
            from .config import full_table_preset
            full=full_table_preset(x.shape[0],p.M,p.K,p.g,p.QG,fixed_slices or p.E)
            if full is not None:config=full;impl="qgroup_full"
        if impl in ("auto","v06","v07"):
            old_requested=impl=="v06";v07_requested=impl=="v07"
            from .config import qgroup_preset,throughput_preset
            legacy=bool(set(config)&{'n_tile','builder','k_tile','bank_pad','cache_mask','prefetch'}) or config.get('m_tile',32)<32 or config.get('unroll',1)==0
            if p.QG<=128 and not legacy:
                preset=qgroup_preset(x.shape[0],p.M,p.g) if old_requested else throughput_preset(x.shape[0],p.M,p.K,p.g,p.QG)
                keep_v06=old_requested or (x.shape[0]<32 and not config)
                config=dict(preset,**config);impl="qgroup_v06" if keep_v06 else ("qgroup_v07" if v07_requested else "qgroup_lut")
            else:
                impl="fused_optimized"
        if impl=="fused_optimized":
            from .config import OPTIMIZED_PRESETS
            config=dict(OPTIMIZED_PRESETS[p.g],**config)
            impl="fused"
        self.p,self.mask,self.n,self.impl,self.config=p,mask,x.shape[0],impl,dict(config)
        self.fixed=fixed_slices or p.E
        self.definitions=(("AMV_G",p.g),)
        self.metadata_layout=int(config.pop("metadata_layout",0))
        if self.metadata_layout not in (0,1) or (self.metadata_layout and impl not in ("qgroup_lut","qgroup_full","qgroup_pair","qgroup_v07","direct_packed_naive","direct_packed_tiled")):
            raise ValueError("metadata_layout=1 requires qgroup_lut or Direct")
        self.scales=p.scales.transpose(1,2).contiguous() if self.metadata_layout else p.scales
        self.offsets=p.offsets.transpose(1,2).contiguous() if self.metadata_layout else p.offsets
        self.definitions+=(("AMV_META_LAYOUT",self.metadata_layout),)
        self.global_limit=int(config.pop("global_limit_bytes",256*1024**2))
        self.global_entries=(32 if p.g==4 else 16) if impl=="global_factorized" else 4**p.g
        if impl in ("global_lut","global_factorized") and p.T*self.global_entries*self.n*4>self.global_limit:
            raise ValueError("Global LUT exceeds explicit memory cap")
        if impl in ("fused","fused_amv_lut_fixed","fused_amv_lut_masked"):
            self.nt=int(config.pop("n_tile",32));self.mt=int(config.pop("m_tile",4));self.warps=int(config.pop("warps",4))
            self.builder=int(config.pop("builder",0));self.unroll=int(config.pop("unroll",0))
            self.kt=int(config.pop("k_tile",1))
            self.bank_pad=int(config.pop("bank_pad",0))
            self.cache_mask=int(config.pop("cache_mask",0));self.prefetch=int(config.pop("prefetch",0))
            if self.nt not in (8,16,32,64) or self.mt not in (4,8,16,32) or self.warps not in (4,8):
                raise ValueError("Require n_tile=8/16/32/64, m_tile=4/8/16/32, warps=4/8")
            if self.builder not in (0,1,2,3) or self.unroll not in (0,1): raise ValueError("Unsupported builder/unroll")
            if self.kt not in (1,2,4,8) or (self.kt!=1 and self.builder!=3): raise ValueError("K tiling requires factorized builder=3, tile=1/2/4/8")
            if self.bank_pad not in (0,1) or (self.bank_pad and self.builder!=3):raise ValueError("bank_pad requires builder=3")
            if self.cache_mask not in (0,1) or self.prefetch not in (0,1):raise ValueError("cache_mask/prefetch require 0 or 1")
            self.definitions+=(("AMV_NT",self.nt),("AMV_MT",self.mt),("AMV_WARPS",self.warps),
                               ("AMV_BUILDER",self.builder),("AMV_UNROLL",self.unroll),("AMV_KT",self.kt),("AMV_BANK_PAD",self.bank_pad),
                               ("AMV_CACHE_MASK",self.cache_mask),("AMV_PREFETCH",self.prefetch))
            entries=32 if self.builder==3 and p.g==4 else 4**p.g
            physical_nt=max(32,self.nt) if self.bank_pad else self.nt
            self.shared=(entries+(32 if self.builder==1 and p.g==4 else 0))*physical_nt*4*self.kt
            if self.shared>torch.cuda.get_device_properties(p.device).shared_memory_per_block_optin:
                raise ValueError("Fused tile exceeds device shared memory limit")
        elif impl in ("qgroup_lut","qgroup_full","qgroup_pair","qgroup_v06","qgroup_v07"):
            self.warps=int(config.pop("warps",4));self.mt=int(config.pop("m_tile",64));self.unroll=int(config.pop("unroll",1))
            self.stage_codes=int(config.pop("stage_codes",0))
            self.channel_layout=int(config.pop("channel_layout",0))
            self.warp_private=int(config.pop("warp_private",0))
            self.shuffle_build=int(config.pop("shuffle_build",0))
            if self.shuffle_build not in (0,1) or (self.shuffle_build and not self.warp_private):raise ValueError("shuffle_build requires warp_private=1")
            if impl in ("qgroup_v06","qgroup_v07") and self.shuffle_build:raise ValueError("v06/v07 are frozen")
            self.lookahead=int(config.pop("lookahead",0))
            self.cache_load=int(config.pop("cache_load",0));self.swizzle=int(config.pop("swizzle",0))
            self.carveout=int(config.pop("carveout",-1))
            self.split_k=int(config.pop("split_k",1))
            self.slice_sync=int(config.pop("slice_sync",0));self.code_batch=int(config.pop("code_batch",1))
            if self.slice_sync not in (0,1) or self.code_batch not in (1,2,4,8):raise ValueError("slice_sync=0/1; code_batch=1/2/4/8")
            if self.code_batch>1 and (self.lookahead or self.stage_codes or self.channel_layout==1):raise ValueError("code_batch needs byte or aligned vector loads")
            if impl=="qgroup_v07" and self.code_batch>1 and self.channel_layout:raise ValueError("v07 does not support vector batches")
            if self.split_k not in (1,2,4,8,16):raise ValueError("split_k must be 1/2/4/8/16")
            if self.split_k*x.shape[0]*p.M>2147483647:raise ValueError("split-K output indexing limit exceeded")
            if self.carveout not in (-1,0,25,50,75,100):raise ValueError("carveout must be -1/0/25/50/75/100")
            if self.cache_load not in (0,1,2,3) or self.swizzle not in (0,1):raise ValueError("cache_load=0/1/2/3; swizzle=0/1")
            if self.cache_load and (self.stage_codes or self.lookahead or self.channel_layout==2):raise ValueError("cache_load requires direct byte loads")
            if self.warps not in (1,2,4,8) or self.mt not in ((32,64,128,256,512) if impl=="qgroup_full" else (32,64,128,256)) or self.unroll not in (1,4,8,32):
                raise ValueError("qgroup_lut requires warps=1/2/4/8, m_tile=32/64/128/256, unroll=1/4/8/32")
            if self.stage_codes not in (0,1):raise ValueError("stage_codes requires 0 or 1")
            if self.warp_private not in (0,1) or (self.warp_private and self.stage_codes):raise ValueError("warp_private=0/1 requires unstaged packed codes")
            if self.lookahead not in (0,1) or (self.lookahead and (self.stage_codes or self.channel_layout)):raise ValueError("lookahead=0/1 requires default channel layout and unstaged codes")
            if self.channel_layout not in (0,1,2) or (self.channel_layout==2 and self.mt<128):raise ValueError("channel_layout=2 needs m_tile>=128; supported layouts are 0/1/2")
            self.nt=self.warps
            self.shared=self.warps*(p.QG//p.g)*(32 if p.g==4 else 16)*4
            if impl=="qgroup_pair":
                self.rt=int(config.pop("token_reuse",2))
                if self.rt not in (2,4):raise ValueError("Vector LUT token_reuse=2/4")
                if any((self.stage_codes,self.lookahead,self.shuffle_build,self.slice_sync,self.swizzle,self.cache_load,self.channel_layout)):raise ValueError("Unsupported vector LUT option")
                self.nt=self.warps*self.rt;self.shared*=self.rt
                self.definitions+=(("AMV_RT",self.rt),)
            if impl=="qgroup_full":
                hybrid=int(config.pop("hybrid",0))
                if hybrid not in (0,1,2) or (hybrid and self.channel_layout!=2):raise ValueError("hybrid=0/1/2 requires channel_layout=2")
                self.definitions+=(("AMV_HYBRID",hybrid),)
                specialize=int(config.pop("specialize",0))
                if specialize not in (0,1):raise ValueError("specialize=0/1")
                if specialize:self.definitions+=(("AMV_SHAPE_N",self.n),("AMV_SHAPE_M",p.M),("AMV_SHAPE_K",p.K),("AMV_SHAPE_E",p.E),("AMV_SHAPE_FIXED",self.fixed))
                self.lut_tile=int(config.pop("lut_tile",4))
                if self.lut_tile not in (1,2,4,8,16):raise ValueError("lut_tile=1/2/4/8/16")
                if any((self.stage_codes,self.lookahead,self.shuffle_build,self.slice_sync,self.swizzle,self.cache_load,self.channel_layout==1)):raise ValueError("Unsupported full LUT option")
                self.shared=self.warps*self.lut_tile*(4**p.g)*4
                if hybrid:self.shared=max(self.shared,self.warps*(p.QG//p.g)*(32 if p.g==4 else 16)*4)
                self.definitions+=(("AMV_LUT_TILE",self.lut_tile),)
            if self.stage_codes:self.shared+=self.fixed*(p.QG//p.g)*self.mt
            if self.shared>torch.cuda.get_device_properties(p.device).shared_memory_per_block_optin:
                raise ValueError("Quantization group LUT exceeds device shared memory limit")
            self.definitions+=(("AMV_QWARPS",self.warps),("AMV_QMT",self.mt),("AMV_QGROUP",p.QG),("AMV_QUNROLL",self.unroll),("AMV_STAGE_CODES",self.stage_codes),("AMV_CHANNEL_LAYOUT",self.channel_layout))
            self.definitions+=(("AMV_WARP_PRIVATE",self.warp_private),)
            self.definitions+=(("AMV_SHUFFLE_BUILD",self.shuffle_build),)
            self.definitions+=(("AMV_LOOKAHEAD",self.lookahead),)
            self.definitions+=(("AMV_CACHE_LOAD",self.cache_load),("AMV_SWIZZLE",self.swizzle))
            self.definitions+=(("AMV_CARVEOUT",self.carveout),)
            self.definitions+=(("AMV_SLICE_SYNC",self.slice_sync),("AMV_CODE_BATCH",self.code_batch))
            self.definitions+=(("AMV_SPLIT_K",self.split_k),)
            if impl=="qgroup_v06" and any((self.metadata_layout,self.cache_load,self.swizzle,self.warp_private,self.lookahead,self.slice_sync,self.code_batch!=1,self.split_k!=1,self.carveout!=-1)):
                raise ValueError("v06 is the frozen original qgroup kernel")
        elif impl in ("warp_lut","reuse_lut"):
            self.warps=int(config.pop("warps",4));self.mt=int(config.pop("m_tile",128));self.rt=int(config.pop("token_reuse",1))
            if self.warps not in (1,2,4,8) or self.mt not in (32,64,128,256) or self.rt not in (1,2,4):
                raise ValueError("warp_lut requires warps=1/2/4/8, m_tile=32/64/128/256, token_reuse=1/2/4")
            self.nt=self.warps*self.rt;self.shared=0
            self.definitions+=(("AMV_RW",self.warps),("AMV_RMT",self.mt),("AMV_RT",self.rt),("AMV_RQG",p.QG))
            if impl=="reuse_lut":
                self.unroll=int(config.pop("unroll",4))
                if self.unroll not in (1,4,8):raise ValueError("reuse_lut unroll must be 1/4/8")
                self.definitions+=(("AMV_RUNROLL",self.unroll),)
                self.shared=self.nt*(p.QG//p.g)*(32 if p.g==4 else 16)*4
                if self.shared>torch.cuda.get_device_properties(p.device).shared_memory_per_block_optin:
                    raise ValueError("Token reuse LUT exceeds shared memory limit")
        elif impl=="global_factorized":
            self.mt=int(config.pop("m_tile",16));self.warps=int(config.pop("warps",4));self.unroll=int(config.pop("unroll",4))
            if self.warps not in (4,8) or self.mt not in (8,16,32,64) or self.unroll not in (1,4,8):
                raise ValueError("global_factorized requires warps=4/8, m_tile=8/16/32/64, unroll=1/4/8")
            self.definitions+=(("AMV_GF_MT",self.mt),("AMV_GF_WARPS",self.warps),("AMV_GF_UNROLL",self.unroll),("AMV_GF_QGROUP",p.QG))
        elif impl not in ("direct_packed_naive","direct_packed_tiled","global_lut"):
            raise ValueError(f"Unknown implementation {impl}")
        if config: raise ValueError(f"Unknown configuration: {config}")

    def layout(self,x):
        tensor_check(x,(self.n,self.p.K),torch.float32,self.p.device,"X")
        return x.T.contiguous()

    def build_global(self,xt):
        p=self.p
        tensor_check(xt,(p.K,self.n),torch.float32,p.device,"X_T")
        size=p.T*self.global_entries*self.n
        if size*4>self.global_limit: raise ValueError("Global LUT exceeds explicit memory cap")
        table=torch.empty((p.T,self.global_entries,self.n),device=p.device,dtype=torch.float32)
        source,name=("global_factorized.cu","amv_factor_build") if self.impl=="global_factorized" else ("global_lut.cu","amv_global_build")
        _nvrtc.launch("mobiquant/"+source,name,[xt,table],[self.n,p.K],
                      ((size+255)//256,1,1),device=p.device,threads=256,definitions=self.definitions)
        return table

    def kernel(self,xt,table=None,*,counts=None,_trusted_mask=None):
        p,n=self.p,self.n
        tensor_check(xt,(p.K,n),torch.float32,p.device,"X_T")
        y=torch.empty(n,p.M,device=p.device,dtype=torch.float32)
        if _trusted_mask is not None:
            tensor_check(_trusted_mask,(n,p.E),torch.bool,p.device,"trusted router mask")
        tensors=[xt,p.codes,self.scales,self.offsets,p.bias,self.mask if _trusted_mask is None else _trusted_mask,y]
        ints=[n,p.M,p.K,p.E,p.QG,self.fixed]
        source="mobiquant/direct_slice.cu"; name="amv_direct"; shared=0
        grid=((n*p.M+127)//128,1,1)
        threads=128
        if self.impl.startswith("fused") or self.impl in ("qgroup_lut","qgroup_full","qgroup_pair","qgroup_v06","qgroup_v07","warp_lut","reuse_lut"):
            source,name={"qgroup_pair":("mobiquant/pair_amv_lut.cu","amv_qgroup"),"qgroup_full":("mobiquant/full_amv_lut.cu","amv_qgroup"),"qgroup_v07":("mobiquant/qgroup_v07.cu","amv_qgroup"),"qgroup_v06":("mobiquant/qgroup_v06.cu","amv_qgroup"),"reuse_lut":("mobiquant/reuse_amv_lut.cu","amv_reuse_lut"),"qgroup_lut":("mobiquant/qgroup_amv_lut.cu","amv_qgroup"),"warp_lut":("mobiquant/warp_amv_lut.cu","amv_warp_lut")}.get(self.impl,("mobiquant/fused_amv_lut.cu","amv_fused"))
            grid=((p.M+self.mt-1)//self.mt,(n+self.nt-1)//self.nt,1)
            if self.impl in ("qgroup_lut","qgroup_full","qgroup_pair","qgroup_v07") and self.split_k>1:
                grid=(grid[0],grid[1],self.split_k)
                partials=torch.empty((self.split_k,n,p.M),device=p.device,dtype=torch.float32)
                tensors[-1]=partials
            shared=self.shared;threads=self.warps*32
            if counts is not None:
                tensor_check(counts,((grid[2],grid[1],grid[0]) if grid[2]>1 else (grid[1],grid[0])),torch.uint32,p.device,"build counts")
            tensors.append(counts)
        elif self.impl=="direct_packed_tiled":
            name="amv_direct_tiled"; grid=((p.M+31)//32,(n+3)//4,1);shared=4*p.QG*4
            if shared>torch.cuda.get_device_properties(p.device).shared_memory_per_block:
                raise ValueError("Direct tile exceeds shared memory; use naive or smaller QG")
        elif self.impl in ("global_lut","global_factorized"):
            if table is None: table=self.build_global(xt)
            tensor_check(table,(p.T,self.global_entries,n),torch.float32,p.device,"global LUT")
            tensors.append(table);source="mobiquant/global_lut.cu";name="amv_global_lookup"
            if self.impl=="global_factorized":
                source="mobiquant/global_factorized.cu";name="amv_factor_lookup"
                grid=((p.M+self.mt-1)//self.mt,(n+31)//32,1);threads=self.warps*32
        _nvrtc.launch(source,name,tensors,ints,grid,device=p.device,threads=threads,shared=shared,definitions=self.definitions)
        if self.impl in ("qgroup_lut","qgroup_full","qgroup_pair","qgroup_v07") and self.split_k>1:
            _nvrtc.launch(source,"amv_reduce_partials",[partials,y],[n*p.M,self.split_k],((n*p.M+255)//256,1,1),device=p.device,threads=256,definitions=self.definitions)
        return y

    def __call__(self,x): return self.kernel(self.layout(x))

def direct_mobislice_mm(x,p,mask=None,*,fixed_slices=None,impl="direct_packed_naive"):
    return PreparedAMV(x,p,mask,fixed_slices=fixed_slices,impl=impl)(x)

def amv_lut_mm(x,p,mask=None,*,fixed_slices=None,impl="auto",**config):
    return PreparedAMV(x,p,mask,fixed_slices=fixed_slices,impl=impl,**config)(x)

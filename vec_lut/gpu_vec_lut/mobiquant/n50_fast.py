"""Explicit Dense-Parity v2 candidates. Does not participate in auto dispatch."""
import time
import torch
from .. import _nvrtc
from .packed import validate_input,tensor_check
from .n50_backend import binary8_pack
from .official_structured import OfficialStructuredWeights

def binary8_pack_aosoa(p,layout='etm',tinner=4,minner=4):
    """Offline lossless layouts. No assumption that adjacent M and T both coalesce."""
    if layout not in ('etm','emt','mt','tm') or tinner not in (2,4,8) or minner not in (2,4,8,16):raise ValueError('Unsupported code layout')
    words=binary8_pack(p)
    if layout=='etm':return words
    e,t,m=words.shape
    # Padding int32 avoids unsupported uint16 pad implementations.
    v=torch.nn.functional.pad(words.int(),(0,0,0,(-t)%tinner))
    if layout=='emt':return v.permute(0,2,1).contiguous().to(torch.uint16)
    v=torch.nn.functional.pad(v,(0,(-m)%minner)).reshape(e,-1,tinner,(m+minner-1)//minner,minner)
    order=(0,1,3,4,2) if layout=='mt' else (0,1,3,2,4)
    return v.permute(order).contiguous().to(torch.uint16)

class PreparedBinary8V2:
    """Device depth is a validated ChunkPrecisionPlan view, integers 1..4.

    One construction / pack per layer. Depth and activation changes after Graph
    capture do not select another graph, repack weights or trigger compilation.
    """
    def __init__(self,x,weights,*,backend='v2_base',official=False,warps=2,m_tile=128,
                 split_k=8,token_reuse=1,builder=0,prefetch=1,row_major=True,
                 channel_mapping=0,table_split=False,precomputed_gamma=False,
                 token_tile=8,k_tile=1,code_broadcast=False,table_padding=0,
                 code_layout='etm',tinner=4,minner=4):
        if official and not isinstance(weights,OfficialStructuredWeights):raise ValueError('Verified OfficialStructuredWeights required')
        if not official and isinstance(weights,OfficialStructuredWeights):raise ValueError('Explicit official=True required')
        p=weights.packed if official else weights;validate_input(x,p,None,4)
        if not x.is_cuda:raise RuntimeError('CUDA unavailable: NOT RUN')
        if p.g!=4 or p.QG!=128 or p.E!=4:raise ValueError('E4/g4/QG128 required')
        if backend not in ('v2_base','reg16','cta_shared','cta_interleaved','warp2d'):raise ValueError('Unknown opt-in backend')
        if warps not in (1,2,4,8) or m_tile not in ((32,64,128,256,512) if backend in ('warp2d','cta_interleaved') else (32,64,128,256)) or split_k not in (1,2,4,8,16):raise ValueError('Unsupported tile/split')
        if token_reuse not in (1,2,4) or builder not in (0,1) or prefetch not in (-1,0,1,2,4):raise ValueError('Unsupported reuse/builder/prefetch')
        if channel_mapping not in (0,1):raise ValueError('Unsupported channel mapping')
        if not official and (channel_mapping or table_split or precomputed_gamma):raise ValueError('These ablations require official route')
        self.p,self.n,self.warps,self.mt,self.rt=p,x.shape[0],warps,m_tile,token_reuse
        self.splits=min(split_k,p.B);self.row_major=row_major
        if code_layout!='etm' and backend!='warp2d':raise ValueError('AoSoA pilot is specific to Warp2D')
        start=time.perf_counter();self.codes=binary8_pack_aosoa(p,code_layout,tinner,minner)
        if official:
            self.structure=weights;self.s=weights.s0;self.a=weights.z0
            if precomputed_gamma:
                gamma=.5-weights.z0;values=[gamma]
                for step in (.375,.09375,.0234375):gamma=gamma-step;values.append(gamma)
                self.a=torch.stack(values)
        else:self.s=p.scales.transpose(1,2).contiguous();self.a=p.offsets.transpose(1,2).contiguous()
        torch.cuda.synchronize();self.prepare_ms=(time.perf_counter()-start)*1000
        self.shared=warps*token_reuse*256*4
        if self.shared>torch.cuda.get_device_properties(p.device).shared_memory_per_block_optin:raise ValueError('Shared limit')
        self.definitions=tuple(dict(MT=m_tile,WARPS=warps,RT=token_reuse,BUILD=builder,PF=max(1,prefetch),HOIST=int(prefetch>0),INLINE=int(prefetch<0),ROW=int(row_major)).items())
        self.source='mobiquant/n50_binary_v2.cu';self.name='amv_v2_main'
        if official:
            self.source='mobiquant/n50_binary_official.cu'
            self.definitions+=(('MAP',channel_mapping),('LSPLIT',int(table_split)),('GAMMA',int(precomputed_gamma)))
        if backend in ('reg16','cta_shared','cta_interleaved'):
            if prefetch!=-1 or table_split:raise ValueError('reg16 uses per-slice loads and no shared table')
            self.source='mobiquant/n50_binary_reg16.cu';self.shared=0
            defs=dict(self.definitions);defs.update(OFFICIAL=int(official),MAP=channel_mapping,GAMMA=int(precomputed_gamma));self.definitions=tuple(defs.items())
            if backend in ('cta_shared','cta_interleaved'):
                if token_reuse>2 and backend=='cta_shared':raise ValueError('Original CTA shared pilot supports RT1/2')
                self.source='mobiquant/n50_binary_cta_shared.cu';self.shared=token_reuse*256*4
                if backend=='cta_interleaved':self.source='mobiquant/n50_binary_cta_interleaved.cu'
        if backend=='warp2d':
            if token_reuse!=1 or prefetch!=-1 or token_tile not in (8,16,32) or k_tile not in (1,2) or table_padding not in (0,1):raise ValueError('Unsupported Warp2D configuration')
            self.source='mobiquant/n50_binary_warp2d.cu';self.shared=k_tile*256*(token_tile+table_padding)*4
            defs=dict(self.definitions);defs.update(OFFICIAL=int(official),MAP=0,GAMMA=int(precomputed_gamma),NT=token_tile,KT=k_tile,BCAST=int(code_broadcast),PAD=table_padding,LAYOUT=('etm','emt','mt','tm').index(code_layout),TI=tinner,MI=minner);self.definitions=tuple(defs.items())
        if self.shared>torch.cuda.get_device_properties(p.device).shared_memory_per_block_optin:raise ValueError('Shared limit')
        self.resources=_nvrtc.resources(self.source,self.name,p.device,self.definitions,self.shared,warps*32)
        self.workspace_bytes=self.splits*self.n*p.M*4 if self.splits>1 else 0
        self.grid=((p.M+self.mt-1)//self.mt,(self.n+warps*token_reuse-1)//(warps*token_reuse),self.splits)
        if backend in ('cta_shared','cta_interleaved'):self.grid=((p.M+warps*self.mt-1)//(warps*self.mt),(self.n+token_reuse-1)//token_reuse,self.splits)
        if backend=='warp2d':
            tile_m=warps*(32//token_tile)*(m_tile//32)
            self.grid=((p.M+tile_m-1)//tile_m,(self.n+token_tile-1)//token_tile,self.splits)
    def layout(self,x):
        tensor_check(x,(self.n,self.p.K),torch.float32,self.p.device,'X')
        return x if self.row_major else x.T.contiguous()
    def kernel(self,x,depth):
        p=self.p;n=self.n
        tensor_check(x,(n,p.K) if self.row_major else (p.K,n),torch.float32,p.device,'prepared X')
        tensor_check(depth,(1,),torch.int32,p.device,'chunk depth')
        y=torch.empty(n,p.M,device=p.device,dtype=torch.float32)
        partial=torch.empty(self.splits,n,p.M,device=p.device,dtype=torch.float32) if self.splits>1 else y
        _nvrtc.launch(self.source,self.name,[x,self.codes,self.s,self.a,p.bias,depth,partial],
                      [n,p.M,p.K],self.grid,device=p.device,threads=self.warps*32,shared=self.shared,definitions=self.definitions)
        if self.splits>1:_nvrtc.launch('mobiquant/n50_binary_lut.cu','amv_binary_reduce',[partial,y],[n*p.M,self.splits],((n*p.M+255)//256,1,1),device=p.device,threads=256,definitions=(('AMV_MT',128),('AMV_WARPS',2),('AMV_RT',1),('AMV_BUILD',0)))
        return y
    def __call__(self,x,depth):return self.kernel(self.layout(x),depth)

"""Fuse the Gate/Up GEMM writeback with the GeGLU input of Down."""

import ctypes as ct
from statistics import median

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from pi05_qg128_prefix_opt import FUSED,GATE,PrefixBank


BASE,A4,A8,BOTH="separate-geglu","epilogue-a4","epilogue-a8","epilogue-a4-a8"
ARMS=(BASE,A4,A8,BOTH)
ROWS,HIDDEN,INPUT=526,16384,2048


@triton.jit
def tile_coords(pid,M:tl.constexpr,H:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,GM:tl.constexpr):
    mt:tl.constexpr=tl.cdiv(M,BM)
    nt:tl.constexpr=(2*H)//BN
    group=pid//(GM*nt)
    first=group*GM
    size=tl.minimum(mt-first,GM)
    pn=(pid%(GM*nt))//size
    pm=first+(pid%(GM*nt))%size
    return pm,pn


@triton.jit
def gate_to_e4m3(acc,a_gain,w_gain,d_gain,BM:tl.constexpr,BN:tl.constexpr):
    value=(acc*(tl.load(a_gain)*tl.load(w_gain))).to(tl.bfloat16).to(tl.float32)
    gate,up=tl.split(tl.reshape(value,(BM,BN//2,2)))
    activation=(gate/(1.+tl.exp(-1.5957691216057308*gate*(1.+.044715*gate*gate)))*up).to(tl.bfloat16).to(tl.float32)
    fp8=tl.clamp(activation*tl.div_rn(1.,tl.load(d_gain)),-448.,448.).to(tl.float8e4nv)
    return fp8.to(tl.uint8,bitcast=True)


@triton.jit
def qg128_gate_fp8_epilogue(A,B,D,a_gain,w_gain,d_gain,M:tl.constexpr,H:tl.constexpr,K:tl.constexpr,
                           BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,GM:tl.constexpr):
    pm,pn=tile_coords(tl.program_id(0),M,H,BM,BN,GM)
    rows=pm*BM+tl.arange(0,BM)
    cols=pn*BN+tl.arange(0,BN)
    local=tl.arange(0,BK)
    acc=tl.full((BM,BN),0.,tl.float32)
    for i in range(K//BK):
        k=i*BK+local
        a=tl.load(A+rows[:,None]*K+k[None,:],rows[:,None]<M,0).to(tl.float8e4nv,bitcast=True)
        b=tl.load(B+cols[:,None]*K+k[None,:]).to(tl.float8e4nv,bitcast=True)
        acc=tl.dot(a,tl.trans(b),acc,max_num_imprecise_acc=0)
    # Match the two BF16 boundaries in the separated Gate/Up and GeGLU path.
    fp8=gate_to_e4m3(acc,a_gain,w_gain,d_gain,BM,BN)
    col=pn*(BN//2)+tl.arange(0,BN//2)
    tl.store(D+rows[:,None]*H+col[None,:],fp8,rows[:,None]<M)


@triton.jit
def qg128_gate_fp8_epilogue_tma(A,B,D,a_gain,w_gain,d_gain,M:tl.constexpr,H:tl.constexpr,K:tl.constexpr,
                               BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,GM:tl.constexpr):
    tasks:tl.constexpr=tl.cdiv(M,BM)*(2*H//BN)
    for job in range(tl.program_id(0),tasks,tl.num_programs(0)):
        pm,pn=tile_coords(job,M,H,BM,BN,GM)
        acc=tl.full((BM,BN),0.,tl.float32)
        for i in range(K//BK):
            a=A.load([pm*BM,i*BK])
            b=B.load([pn*BN,i*BK])
            acc=tl.dot(a,tl.trans(b),acc,max_num_imprecise_acc=0)
        fp8=gate_to_e4m3(acc,a_gain,w_gain,d_gain,BM,BN)
        rows=pm*BM+tl.arange(0,BM)
        cols=pn*(BN//2)+tl.arange(0,BN//2)
        tl.store(D+rows[:,None]*H+cols[None,:],fp8,rows[:,None]<M)


class EpilogueBank(PrefixBank):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.epi_arm=BASE
        self.pending_gate=None
        self.a4_input=torch.zeros((640,INPUT//2),device="cuda",dtype=torch.uint8)
        self.a4_sf=torch.zeros(self.fvk.nvfp4_sf_swizzled_bytes(640,INPUT),device="cuda",dtype=torch.uint8)
        self.fold=torch.empty((640,HIDDEN),device="cuda",dtype=torch.uint8)
        self.fp8_output=self.prefill8[ROWS*INPUT:ROWS*(INPUT+HIDDEN)]
        self.unit=torch.ones(1,device="cuda",dtype=torch.float32)
        self.epi_cfg=None
        self.descriptors={}

    def enabled_for(self,bits):
        return self.epi_arm in ((A4,BOTH) if bits<=4 else (A8,BOTH))

    def _encode_site(self,name,layer,rows,bits,slot,stream):
        if name!=GATE or not self.enabled_for(bits):
            return super()._encode_site(name,layer,rows,bits,slot,stream)
        k,n,pk=self.sites[name,layer][2]
        if (rows,k,n,pk)!=(ROWS,INPUT,2*HIDDEN,INPUT):
            raise ValueError("Invalid interleaved Gate/Up geometry")
        source=self.sources[name,layer]
        self._transcode(source,source.gains[bits],*self.workspace[slot],k,n,bits,3 if bits<=4 else 4,stream)

    def low_geglu(self,x,weights,sf,gain,stream):
        _,packed,scales=self.scratch[ROWS,HIDDEN]
        self.fvk.quantize_bf16_to_nvfp4_swizzled_v2(x,self.a4_input.data_ptr(),self.a4_sf.data_ptr(),ROWS,INPUT,stream)
        self.call(self.fvk.nvfp4_gemm_geglu_fold_fp4out,self.a4_input.data_ptr(),weights.data_ptr(),self.a4_sf.data_ptr(),sf.data_ptr(),
                  self.fold.data_ptr(),scales.data_ptr(),640,2*HIDDEN,INPUT,gain.data_ptr(),gain.data_ptr(),self.unit.data_ptr(),stream)
        self.fvk.fp4_swiglu_even_col_compact_v2(self.fold.data_ptr(),packed.data_ptr(),ROWS,HIDDEN,stream)
        return packed,scales,0

    def high_geglu(self,x,weight,gain,layer,bits,stream):
        self.fvk.quantize_fp8_device(x,self.prefill8.data_ptr(),self.a_scale.data_ptr(),ROWS*INPUT,stream=stream)
        down_gain=self.prefix_scales[bits//2-3,layer:layer+1]
        self.launch_fp8_epilogue(weight,gain,down_gain,self.epi_cfg)
        return self.fp8_output,None,down_gain.data_ptr()

    def launch_fp8_epilogue(self,weight,gain,down_gain,config):
        bm,bn,bk,warps,stages,gm,mode=config
        tasks=triton.cdiv(ROWS,bm)*(2*HIDDEN//bn)
        if mode!="ldg":
            key=(weight.data_ptr(),bm,bn,bk)
            if key not in self.descriptors:
                self.descriptors[key]=(TensorDescriptor(self.prefill8.view(torch.float8_e4m3fn),[ROWS,INPUT],[INPUT,1],[bm,bk]),
                    TensorDescriptor(weight.view(torch.float8_e4m3fn),[2*HIDDEN,INPUT],[INPUT,1],[bn,bk]))
            if mode=="persistent-tma":
                tasks=min(tasks,torch.cuda.get_device_properties(0).multi_processor_count)
            return qg128_gate_fp8_epilogue_tma[(tasks,)](*self.descriptors[key],self.fp8_output,self.a_scale,gain,
                         down_gain,ROWS,HIDDEN,INPUT,bm,bn,bk,gm,num_warps=warps,num_stages=stages)
        return qg128_gate_fp8_epilogue[(tasks,)](
            self.prefill8,weight,self.fp8_output,self.a_scale,gain,down_gain,ROWS,HIDDEN,INPUT,bm,bn,bk,gm,
            num_warps=warps,num_stages=stages)

    def launch(self,site,activation,output,rows,stream):
        name,layer=site[:2]
        if name!=GATE:
            return super().launch(site,activation,output,rows,stream)
        bits=self.width(name,layer)
        if not self.enabled_for(bits):
            return super().launch(site,activation,output,rows,stream)
        if self.pending_gate is not None or self.pending_down is not None:
            raise ValueError("An epilogue operand was overwritten before Down")
        native=self.weight_packet(site,bits,rows,stream)
        if bits<=4:
            _,_,_,weight,sf,gain=native
            packet=self.low_geglu(activation,weight,sf,gain,stream)
        else:
            weight,gain=native
            packet=self.high_geglu(activation,weight,gain,layer,bits,stream)
        self.pending_gate=(layer,output,bits,*packet)
        if self.route_log is not None:
            self.route_log.append((name,layer,bits))
        self.advance_group()

    def prefix_geglu(self,layer,merged,out,rows,hidden,stream):
        if self.pending_gate is None:
            return super().prefix_geglu(layer,merged,out,rows,hidden,stream)
        lj,output,bits,*packet=self.pending_gate
        if (lj,output,rows,hidden)!=(layer,merged,ROWS,HIDDEN):
            raise ValueError("Wrong Gate/Up result for the fused consumer")
        self.pending_down=(layer,out,bits,*packet)
        self.pending_gate=None

    def leave_group(self):
        if self.pending_gate is not None:
            raise ValueError("Unconsumed Gate/Up epilogue output")
        super().leave_group()

    def tune_epilogue(self):
        stream=self.main
        inp=torch.randn((ROWS,INPUT),device="cuda",dtype=torch.bfloat16,
                        generator=torch.Generator(device="cuda").manual_seed(7210))
        merged=inp.new_empty((ROWS,2*HIDDEN))
        source=self.sources[GATE,0]
        weight,sf=self.workspace[0]
        gain=source.gains[8]
        self._transcode(source,gain,weight,sf,INPUT,2*HIDDEN,8,2,stream.cuda_stream)
        self.fvk.quantize_fp8_device(inp.data_ptr(),self.prefill8.data_ptr(),self.a_scale.data_ptr(),inp.numel(),stream=stream.cuda_stream)
        self.prefill_gemm.fp8_nt_dev(self.prefill8.data_ptr(),weight.data_ptr(),merged.data_ptr(),ROWS,2*HIDDEN,INPUT,
                                     self.a_scale.data_ptr(),gain.data_ptr(),stream=stream.cuda_stream)
        # The check uses a reference scale derived from this specific synthetic activation.
        gate,up=(x.float() for x in merged.chunk(2,dim=1))
        peak=((gate/(1.+torch.exp(-1.5957691216057308*gate*(1.+.044715*gate.square())))*up).bfloat16()).abs().max()
        down_scale=(peak.float()/448.).reshape(1)
        ref=torch.empty_like(self.fp8_output)
        self.call(self.prefix_native.pi05_prefix_geglu_pack,merged.data_ptr(),ref.data_ptr(),0,down_scale.data_ptr(),
                  ROWS,HIDDEN,1,stream.cuda_stream)
        ref_float=ref.view(torch.float8_e4m3fn).float()
        self._transcode(source,gain,weight,sf,INPUT,2*HIDDEN,8,4,stream.cuda_stream)
        ldg=((64,128,64,4,2,8),(64,128,64,4,3,8),(64,128,128,4,3,8),(64,256,64,8,3,8),
                  (128,64,64,4,3,8),(128,128,64,8,3,8),(128,128,128,8,3,8),(128,256,64,8,3,8),
                  (32,256,128,4,3,8),(32,128,128,4,4,8))
        tma=((64,128,64,4,3,8),(64,128,128,4,3,8),(64,256,128,8,3,8),
             (128,128,128,4,3,8),(128,128,128,8,3,8),(128,256,64,8,3,8))
        variants=[(*v,"ldg") for v in ldg]+[(*v,mode) for v in tma for mode in ("tma","persistent-tma")]
        tested=[]
        for config in variants:
            def launch(): return self.launch_fp8_epilogue(weight,gain,down_scale,config)
            try:
                kernel=launch()
                x=self.fp8_output.view(torch.float8_e4m3fn).float()
                err=float(((x-ref_float).square().mean()/ref_float.square().mean()).sqrt())
            except (triton.CompilationError,triton.OutOfResources) as error:
                tested.append(dict(config=config,error=str(error)[-500:]))
                continue
            candidate=dict(config=config,relative_rmse=err,tma_ptx="cp.async.bulk.tensor" in kernel.asm.get("ptx",""))
            if err<.04:
                g=torch.cuda.CUDAGraph()
                stream.synchronize()
                with torch.cuda.graph(g,stream=stream,capture_error_mode="relaxed"):
                    launch()
                times=[]
                for _ in range(5):
                    a,b=(torch.cuda.Event(enable_timing=True) for i in range(2))
                    a.record(stream)
                    for i in range(6):g.replay()
                    b.record(stream);b.synchronize();times.append(a.elapsed_time(b)/6.)
                candidate["p50_ms"]=median(times)
            tested.append(candidate)
        eligible=[v for v in tested if "p50_ms" in v]
        if not eligible:
            raise ValueError(("No valid FP8 epilogue",tested))
        best=min(eligible,key=lambda v:v["p50_ms"])
        self.epi_cfg=tuple(best["config"])
        print("FP8 epilogue tile tuning",best,flush=True)
        return dict(winner=best,candidates=tested)

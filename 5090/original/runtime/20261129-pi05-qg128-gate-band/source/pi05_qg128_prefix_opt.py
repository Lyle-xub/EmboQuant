"""Bounded prefix weight lookahead and FlashRT-style GeGLU activation output."""

import ctypes as ct
from statistics import median

import numpy as np
import torch

from pi05_qg128_stream import CUTLASS,FP8,QG128Bank


BASE,EARLY,FUSED,BOTH="baseline","prefix-lookahead","prefix-geglu","prefix-both"
TUNED,TUNED_FUSED="prefix-fp8-tuned","prefix-fp8-tuned-geglu"
ATTN_FIRST,ATTN_FIRST_FUSED="prefix-qkv-first","prefix-qkv-first-geglu"
ARMS=(BASE,EARLY,FUSED,BOTH,TUNED,TUNED_FUSED,ATTN_FIRST,ATTN_FIRST_FUSED)
QKV="encoder_attn_qkv_w"
O="encoder_attn_o_w"
GATE="encoder_ffn_gate_up_w"
DOWN="encoder_ffn_down_w"


def rewrite_encoder(source):
    origin=('fvk.gate_geglu_merged(B["encoder_gate_merged"].ptr.value, '
            'B["encoder_hidden"].ptr.value, seq, ENC_H, stream=stream)')
    native=('self._w4a4_bank.prefix_geglu(i, B["encoder_gate_merged"].ptr.value, '
            'B["encoder_hidden"].ptr.value, seq, ENC_H, stream)')
    if source.count(origin)!=1:
        raise ValueError("The checked language prefix GeGLU call changed")
    return source.replace(origin,native)


class PrefixBank(QG128Bank):
    def __init__(self,*args,prefix_lib):
        super().__init__(*args)
        self.prefix_native=ct.CDLL(str(prefix_lib))
        self.prefix_native.pi05_prefix_geglu_pack.argtypes=[ct.c_void_p]*4+[ct.c_int]*3+[ct.c_void_p]
        self.prefix_arm=BASE
        self.early=False
        self.ffn_worker=torch.cuda.Stream()
        self.prefix_ready=[torch.cuda.Event() for _ in range(4)]
        self.attn_slots=[]
        self.pending_down=None
        self.calibrating_prefix=False
        self.prefix_peaks=torch.zeros((2,17),device="cuda",dtype=torch.float32)

    def prepare_alternates(self,stream):
        super().prepare_alternates(stream)
        for name in (QKV,O):
            k,n,pk=self.sites[name,0][2]
            self.attn_slots.append((torch.empty(k*n,device="cuda",dtype=torch.uint8),
                torch.zeros(self.fvk.nvfp4_sf_swizzled_bytes(n,pk),device="cuda",dtype=torch.uint8)))

    def enter_group(self,stage,index):
        if self.prefix_arm not in (EARLY,BOTH,ATTN_FIRST,ATTN_FIRST_FUSED) or stage!="prefix" or index==17:
            return super().enter_group(stage,index)
        if self.plan is not None or self.early:
            raise ValueError("Previous prefix lookahead lease is still live")
        self.plan=[(name,layer,rows,self.width(name,layer)) for name,layer,rows in self.groups[stage,index]]
        if [name for name,*_ in self.plan] != [QKV,O,GATE,DOWN]:
            raise ValueError("Prefix projection order changed")
        self.position,self.early=0,True
        self.worker.wait_stream(self.main)
        self.prepare_early_weights(0,2)
        if self.prefix_arm in (EARLY,BOTH):
            self.start_ffn_worker()

    def start_ffn_worker(self):
        self.ffn_worker.wait_stream(self.main)
        self.prepare_early_weights(2,4)

    def prepare_early_weights(self,start,stop):
        for i in range(start,stop):
            name,layer,_,bits=self.plan[i]
            target=self.worker if i<2 else self.ffn_worker
            code,meta=self.attn_slots[i] if i<2 else self.workspace[i-2]
            k,n,pk=self.sites[name,layer][2]
            source=self.sources[name,layer]
            self._transcode(source,source.gains[bits],code,meta,k if bits>4 else pk,n,bits,
                            FP8 if bits>4 else CUTLASS,target.cuda_stream)
            self.prefix_ready[i].record(target)

    def leave_group(self):
        if self.pending_down is not None:
            raise ValueError("Unconsumed packed GeGLU activation")
        if self.early:
            self.main.wait_stream(self.ffn_worker)
        super().leave_group()
        self.early=False

    def advance_group(self):
        if self.early:
            if self.position==0 and self.prefix_arm in (ATTN_FIRST,ATTN_FIRST_FUSED):
                self.start_ffn_worker()
            self.position+=1
        else:
            super().advance_group()

    def weight_packet(self,site,bits,rows,stream):
        if not self.early:
            return super().weight_packet(site,bits,rows,stream)
        name,layer,shape,*_=site
        at=self.position
        if self.plan[at]!=(name,layer,rows,bits):
            raise ValueError("Wrong early-prefetched input for a prefix GEMM")
        self.main.wait_event(self.prefix_ready[at])
        weight,sf=self.attn_slots[at] if at<2 else self.workspace[at-2]
        gain=self.sources[name,layer].gains[bits]
        return (weight,gain) if bits>4 else (name,layer,shape,weight,sf,gain)

    def prefix_geglu(self,layer,merged,out,rows,hidden,stream):
        bits=self.width(DOWN,layer)
        if self.prefix_arm not in (FUSED,BOTH,TUNED_FUSED,ATTN_FIRST_FUSED):
            self.fvk.gate_geglu_merged(merged,out,rows,hidden,stream=stream)
            if self.calibrating_prefix:
                at=17*(bits//2-3)+layer
                self.call(self.chain.lib.pi05_chain_peak,out,self.prefix_peaks.data_ptr()+4*at,rows*hidden,stream)
            return
        if self.pending_down is not None or (rows,hidden)!=(526,16384):
            raise ValueError("Unexpected prefix GeGLU geometry or pending activation")
        if bits>4:
            packed,meta=self.prefill8,None
            gain=self.prefix_scales.data_ptr()+4*(17*(bits//2-3)+layer)
        else:
            _,packed,meta=self.scratch[rows,hidden]
            gain=0
        self.call(self.prefix_native.pi05_prefix_geglu_pack,merged,packed.data_ptr(),0 if meta is None else meta.data_ptr(),
                  gain,rows,hidden,int(bits>4),stream)
        self.pending_down=(layer,out,bits,packed,meta,gain)

    def launch(self,site,activation,output,rows,stream):
        if self.pending_down is None:
            return super().launch(site,activation,output,rows,stream)
        layer,old_out,bits,packed,meta,act_gain=self.pending_down
        name,lj,(k,n,pk),*_=site
        if (name,lj,activation)!=(DOWN,layer,old_out) or self.width(name,layer)!=bits or (rows,n,k,pk)!=(526,2048,16384,16384):
            raise ValueError("GeGLU and Down readiness differ")
        native=self.weight_packet(site,bits,rows,stream)
        if bits>4:
            weights,gain=native
            self.prefill_runner(name).fp8_nt_dev(packed.data_ptr(),weights.data_ptr(),output,rows,n,k,act_gain,
                                               gain.data_ptr(),stream=stream)
        else:
            _,_,_,weights,sf,gain=native
            self.call(self.fvk.nvfp4_gemm_bias_res_bf16out,packed.data_ptr(),weights.data_ptr(),meta.data_ptr(),sf.data_ptr(),
                      self.zeros[n].data_ptr(),0,output,rows,n,pk,gain.data_ptr(),0.,1,stream)
        if self.route_log is not None:
            self.route_log.append((name,layer,bits))
        self.pending_down=None
        self.advance_group()

    def calibrate_ffn(self,router,archive):
        runtime=router.runtime
        rng=np.random.default_rng(2026112904)
        self.calibrating_prefix=True
        try:
            with np.load(archive,allow_pickle=False) as inputs:
                for bits in (6,8):
                    route=router.identical([bits]*55)
                    for i in range(int(inputs["n"])):
                        noise=rng.standard_normal((10,32),dtype=np.float32)
                        runtime.feed(inputs[f"img_{i}"],inputs[f"wrist_{i}"],noise)
                        router.body(route)
                        runtime.read()
        finally:
            self.calibrating_prefix=False
        if not torch.isfinite(self.prefix_peaks).all() or not (self.prefix_peaks>0).all():
            raise ValueError("Missing independent GeGLU calibration for W6 or W8")
        self.prefix_scales=(self.prefix_peaks/448.).contiguous()
        return dict(amax=self.prefix_peaks.cpu().tolist(),scale=self.prefix_scales.cpu().tolist(),seed=2026112904,
                    held_out_n=8,sites=17,depths=[6,8])

    def check_fp4_packet(self,stream):
        rows,hidden=5,2048
        x=torch.randn((rows,2*hidden),device="cuda",dtype=torch.bfloat16,
                      generator=torch.Generator(device="cuda").manual_seed(8559))
        bf16=x.new_empty((rows,hidden))
        packed=torch.empty((rows,hidden//2),device="cuda",dtype=torch.uint8)
        meta=torch.zeros(self.fvk.nvfp4_sf_swizzled_bytes(rows,hidden),device="cuda",dtype=torch.uint8)
        c,sf=torch.empty_like(packed),torch.zeros_like(meta)
        self.fvk.gate_geglu_merged(x.data_ptr(),bf16.data_ptr(),rows,hidden,stream=stream)
        self.fvk.quantize_bf16_to_nvfp4_swizzled_v2(bf16.data_ptr(),packed.data_ptr(),meta.data_ptr(),rows,hidden,stream)
        self.call(self.prefix_native.pi05_prefix_geglu_pack,x.data_ptr(),c.data_ptr(),sf.data_ptr(),0,rows,hidden,0,stream)
        return dict(fp4_packet_exact=torch.equal(packed,c),fp4_scale_exact=torch.equal(meta,sf))

    def prefill_runner(self,name):
        if self.prefix_arm in (TUNED,TUNED_FUSED) and name in (GATE,DOWN):
            return self.tuned_runner
        return super().prefill_runner(name)

    def tune_prefix_fp8(self):
        self.tuned_runner=self.fvk.GemmRunner()
        rows,stream=526,self.main
        evidence=[]
        for name in (GATE,DOWN):
            k,n,_=self.sites[name,0][2]
            inp=torch.randn((rows,k),device="cuda",dtype=torch.bfloat16,
                            generator=torch.Generator(device="cuda").manual_seed(7194))
            out=inp.new_empty((rows,n))
            self._encode_site(name,0,rows,8,0,stream.cuda_stream)
            self.fvk.quantize_fp8_device(inp.data_ptr(),self.prefill8.data_ptr(),self.a_scale.data_ptr(),rows*k,
                                         stream=stream.cuda_stream)
            a,b=self.prefill8,self.workspace[0][0]
            scales=self.sources[name,0].gains[8]
            args=(a.data_ptr(),b.data_ptr(),out.data_ptr(),rows,n,k,self.a_scale.data_ptr(),scales.data_ptr())
            stream.synchronize()
            self.tuned_runner.autotune_fp8_nt_dev(*args,32)
            torch.cuda.synchronize()
            versions={"stock":self.prefill_gemm,"tuned":self.tuned_runner}
            data,checks={},{}
            for label,runner in versions.items():
                runner.fp8_nt_dev(*args,stream=stream.cuda_stream)
                checks[label]=out.clone()
                graph=torch.cuda.CUDAGraph()
                stream.synchronize()
                with torch.cuda.graph(graph,stream=stream,capture_error_mode="relaxed"):
                    runner.fp8_nt_dev(*args,stream=stream.cuda_stream)
                times=[]
                for _ in range(5):
                    before,after=(torch.cuda.Event(enable_timing=True) for i in range(2))
                    before.record(stream)
                    for i in range(10): graph.replay()
                    after.record(stream);after.synchronize()
                    times.append(before.elapsed_time(after)/10.)
                data[label]=dict(paired_samples_ms=times,p50_ms=median(times))
            diff=(checks["stock"].float()-checks["tuned"].float()).abs()
            if not torch.isfinite(diff).all():
                raise ValueError("The tuned FP8 GEMM produced nonfinite output")
            row=dict(name=name,rows=rows,n=n,k=k,exact=torch.equal(checks["stock"],checks["tuned"]),
                     mean_abs=float(diff.mean()),max_abs=float(diff.max()),measurements=data)
            evidence.append(row)
            print("prefix FP8 tuning",row,flush=True)
        return evidence

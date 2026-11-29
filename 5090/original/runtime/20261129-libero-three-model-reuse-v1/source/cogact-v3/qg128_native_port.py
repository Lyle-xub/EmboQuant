"""Portable QG128-to-native projection backend for isolated SBQ comparisons."""

import ctypes as ct
from functools import partial
from pathlib import Path
import os
from statistics import median
import hashlib
import json

import torch
from torch import nn


P,I,F,B=ct.c_void_p,ct.c_int,ct.c_float,ct.c_bool


class NativeLaunchError(RuntimeError):
    def __init__(self,name,status):
        super().__init__(name,status)
        self.status=status


def symbol(lib,name,args,restype=I):
    entry=getattr(lib,name)
    entry.argtypes=args
    entry.restype=restype
    return entry


def call(entry,*args):
    status=entry(*args)
    if status:
        raise NativeLaunchError(entry.__name__,status)


def sf_size(rows,k):
    return ((rows+127)//128)*(k//64)*512


def supported(k,n):
    return k>=128 and k%128==0 and n>=128 and n%32==0


class NativePort:
    def __init__(self):
        from flash_rt import flash_rt_kernels

        root=Path(os.environ["QG128_PORT"])
        self.fvk=flash_rt_kernels
        self.run=self.fvk.GemmRunner()
        upstream=ct.CDLL(str(root/"build/upstream.so"))
        decoder=ct.CDLL(str(root/"build/libpi05_denoise_consumers.so"))
        transcode=ct.CDLL(os.environ.get("QG128_WEIGHT_TRANSCODE_LIBRARY",str(root/"build/libpi05_qg128_stream.so")))
        self.convert=symbol(transcode,"pi05_qg128_transcode",[P]*6+[I]*6+[P])
        self.convert_band=symbol(transcode,"pi05_qg128_gate_band_transcode",[P]*5+[I]*5+[P])
        self.fp8_trials=int(os.environ.get("QG128_FP8_GEMM_ALGOS","0"))
        self.fp8_shapes=set()
        self.fp8_frozen=False
        self.nvfp4=symbol(upstream,"_ZN8flash_rt4gemm33nvfp4_gemm_bias_res_bf16out_sm120EPKvS2_S2_S2_S2_S2_PviiiPKffiP11CUstream_st",
                          [P]*7+[I]*3+[P,F,I,P])
        self.a4=symbol(upstream,"_ZN8flash_rt13nvfp4_prefill5quantEPK13__nv_bfloat16iPhS4_PKfiiP11CUstream_st",
                       [P,I,P,P,P,I,I,P])
        self.skinny4=symbol(upstream,"_ZN8flash_rt12nvfp4_skinny13gemm_bf16_actEPK13__nv_bfloat16PKfPKvS7_PfiiiibP11CUstream_st",
                           [P]*5+[I]*4+[B,P])
        self.skinny4_packed=symbol(upstream,"_ZN8flash_rt12nvfp4_skinny4gemmEPKvS2_S2_S2_PfiiiibP11CUstream_st",
                                  [P]*5+[I]*4+[B,P])
        self.skinny8=symbol(decoder,"_ZN8flash_rt15pi05_dec_skinny4gemmEPKvS2_PfiiiibP11CUstream_st",
                           [P]*3+[I]*4+[B,P])
        self.cfg={}
        for fmt,lib,space in ((4,upstream,"12nvfp4_skinny"),(8,decoder,"15pi05_dec_skinny")):
            supports=symbol(lib,f"_ZN8flash_rt{space}15config_supportsEiii",[I]*3,B)
            chunk=symbol(lib,f"_ZN8flash_rt{space}14config_k_chunkEi",[I])
            count=symbol(lib,f"_ZN8flash_rt{space}12config_countEv",[])()
            self.cfg[fmt]=(supports,[(i,chunk(i)) for i in range(count)])
        glue=ct.CDLL(str(root/"build/libqg128_native_port.so"))
        self.reduce=symbol(glue,"qg128_native_reduce",[P]*5+[I]*3+[P])
        self.finish=symbol(glue,"qg128_native_finish",[P]*3+[I]*3+[P])
        self.layers=[]
        self.buffers={}
        self.max_weight=self.max_sf=self.max_out=0
        self.frozen=False
        self.active_width=None
        self.routed=os.environ.get("QG128_PORT_MODE")=="full"
        self.device_depth=os.environ.get("QG128_COGACT_DEVICE_DEPTH","0")=="1"
        self.cogact_partitions=()
        self.depth_route=None
        if self.device_depth:
            depth_library=os.environ.get("QG128_DEVICE_DEPTH_LIBRARY",str(root/"build/libqg128_device_depth.so"))
            self.convert_depth=symbol(ct.CDLL(depth_library),"qg128_device_depth_fp8",[P]*8+[I]*4+[P])
        self.fused=os.environ.get("QG128_PORT_FUSIONS")=="1"
        self.pdl=os.environ.get("QG128_PORT_PDL","1")=="1"
        self.denoise_mode=os.environ.get("QG128_DENOISE_MODE","")
        if self.denoise_mode not in ("","base","merge","tune"):
            raise ValueError("Unknown denoising experiment mode")
        if self.denoise_mode and not self.fused:
            raise ValueError("The paired denoising benchmark requires fused consumers")
        self.split_consumers=self.denoise_mode in ("merge","tune")
        self.skinny_choices={}
        self.tuning=[]
        self.split_checks={}
        self.prefetch=os.environ.get("QG128_WEIGHT_PREFETCH","0")=="1"
        self.group_control=os.environ.get("QG128_ROUTER_GROUP_CONTROL","0")=="1"
        if self.group_control and (self.routed or not self.prefetch):
            raise ValueError("The grouped static control requires prefetch with a locked route")
        self.prefetch_scope=os.environ.get("QG128_PREFETCH_SCOPE","all")
        if self.prefetch_scope not in ("all","action"):
            raise ValueError("Unsupported weight prefetch scope")
        self.weight_action=False
        self.band_gate=os.environ.get("QG128_BAND_GATE","0")=="1"
        self.hybrid_action=os.environ.get("QG128_HYBRID_ACTION","0")=="1"
        self.action_chain=os.environ.get("QG128_HYBRID_FUSE_CHAIN","0")=="1"
        self.action_qkv=os.environ.get("QG128_GROOT_QKV_PACKET","0")=="1"
        self.action_bf16_norm=os.environ.get("QG128_GROOT_BF16_RESNORM","0")=="1"
        if self.action_qkv and not self.action_chain:
            raise ValueError("Grouped QKV needs the action-chain epilogue")
        if self.action_bf16_norm and not self.action_chain:
            raise ValueError("BF16 residual fusion needs the action-chain epilogue")
        self.action_chain_checks={}
        if self.action_chain:
            if not self.hybrid_action or not self.fused:
                raise ValueError("The action-chain experiment uses the fused hybrid A16 path")
            action=ct.CDLL(os.environ.get("QG128_ACTION_CHAIN_LIBRARY",str(root/"build/libqg128_action_chain.so")))
            self.cogact_resnorm=symbol(action,"qg128_cogact_resnorm",[P]*6+[I]*8+[F,P])
            self.groot_epilogue=symbol(action,"qg128_groot_epilogue",[P]*3+[I]*2+[B,P])
            if self.action_qkv:
                self.groot_qkv=symbol(action,"qg128_groot_qkv",[P]*9+[I]*2+[P])
        self.prefix_dispatch=os.environ.get("QG128_PREFIX_DISPATCH","native")
        if self.prefix_dispatch not in ("native","low-a16","vision-a16"):
            raise ValueError("Unsupported prefix projection dispatch")
        if self.routed and self.denoise_mode and not self.hybrid_action:
            raise ValueError("The tuned denoising comparison requires a locked hybrid action path")
        if self.routed and self.prefetch and self.prefetch_scope!="all":
            raise ValueError("Routed prefetch uses the full locked weight plan")
        self.weight_worker=self.weight_pipeline=self.weight_discovery=None
        self.weight_proofs=[]
        self.band_checks={}
        self.frozen_tuning=None
        if self.band_gate:
            band_lib=ct.CDLL(str(root/"build/libqg128_port_banded_gate.so"))
            self.swiglu_band=symbol(band_lib,"qg128_swiglu_band",[P]*3+[I]*4+[P])
            self.swiglu_packet=symbol(band_lib,"qg128_swiglu_packet",[P]*4+[I,P])
        selected=os.environ.get("QG128_PORT_SKINNY_TABLE")
        if selected:
            path=Path(selected)
            raw=path.read_bytes()
            entries=json.loads(raw)["tuning"]
            self.skinny_choices={
                (r["bits"],r["rows"],r["n"],r["k"],r["prepacked_a4"]):
                (r["selected_cfg"],next(t["chunk"] for t in r["trials"] if t["cfg"]==r["selected_cfg"]))
                for r in entries
            }
            self.frozen_tuning=dict(sha256=hashlib.sha256(raw).hexdigest(),path=str(path),
                                    choices=len(self.skinny_choices))
        if self.denoise_mode=="tune":
            self.last_cuda_error=symbol(ct.CDLL("libcudart.so"),"cudaGetLastError",[])
        self.sites={}
        if self.fused:
            library=os.environ.get("QG128_PORT_CONSUMER_LIB",str(root/"build/libqg128_port_consumers.so"))
            lib=ct.CDLL(library)
            self.produce=symbol(lib,"qg128_port_produce",[P]*5+[I]*5+[P])
            self.resnorm=symbol(lib,"qg128_port_resnorm",[P]*9+[I]*4+[F,P])
            if self.action_bf16_norm:
                groot_fusion=ct.CDLL(os.environ.get("QG128_GROOT_BF16_RESNORM_LIBRARY",
                                                   str(root/"build/libqg128_bf16_resnorm.so")))
                self.groot_bf16_resnorm=symbol(groot_fusion,"qg128_groot_bf16_resnorm",[P]*6+[I]*2+[F,P])
            if self.split_consumers:
                self.split_resnorm=symbol(lib,"qg128_port_split_resnorm",[P]*12+[I]*4+[F,P])
        self.unit=torch.ones(1,device="cuda",dtype=torch.float32)

    def make(self,name,words,scale,zero,k,bias,widths,*,skinny=False,bands=False):
        if self.frozen:
            raise ValueError("Cannot add a bank after workspace allocation")
        result=PortBank(self,words,scale,zero,k,bias,widths,skinny=skinny,bands=bands)
        self.layers.append(dict(name=name,k=k,n=result.out_features,bits=list(widths),
                                skinny=skinny,two_bands=bands))
        self.sites[name]=(result,widths[0])
        self.max_weight=max(self.max_weight,k*result.out_features)
        self.max_sf=max(self.max_sf,sf_size(result.out_features,k))
        self.max_out=max(self.max_out,result.out_features)
        return result

    def freeze(self):
        self.zero_bias=torch.zeros(self.max_out,device="cuda",dtype=torch.bfloat16)
        self.frozen=True

    def join_pair(self,left,right):
        if (self.frozen or left.k!=right.k or left.out_features!=right.out_features
                or left.bias is not None or right.bias is not None or left.gains.keys()!=right.gains.keys()
                or left.out_features%64):
            raise ValueError("Incompatible Gate and Up banks for output bands")
        out=PortBank.__new__(PortBank)
        nn.Module.__init__(out)
        out.ctx,out.k,out.in_features=self,left.k,left.k
        out.out_features=left.out_features+right.out_features
        out.words=torch.cat((left.words,right.words),dim=-1)
        out.scale=torch.cat((left.scale,right.scale),dim=-1)
        out.center=torch.cat((left.center,right.center),dim=-1)
        out.gains={bits:torch.maximum(left.gains[bits],right.gains[bits]) for bits in left.gains}
        out.bias=None
        out.use_skinny=False
        out.bands=True
        self.max_weight=max(self.max_weight,out.k*out.out_features)
        self.max_sf=max(self.max_sf,sf_size(out.out_features,out.k))
        self.max_out=max(self.max_out,out.out_features)
        return out

    def workspace(self,stream):
        if not self.frozen:
            raise ValueError("Setup must finish before executing projections")
        if stream not in self.buffers:
            self.buffers[stream]=tuple((torch.empty(self.max_weight,dtype=torch.uint8,device="cuda"),
                torch.zeros(self.max_sf,dtype=torch.uint8,device="cuda")) for _ in range(2))
        return self.buffers[stream]

    def config(self,fmt,n,k):
        supports,candidates=self.cfg[fmt]
        valid=[(c,b) for c,b in candidates if supports(c,n,k)]
        return min(valid,key=lambda row:(abs(row[1]-512),row[0]),default=None)

    def fp8_gemm(self,x,weights,y,rows,n,k,act_gain,weight_gain,stream):
        shape=(rows,n,k)
        if self.fp8_trials and shape not in self.fp8_shapes:
            if self.fp8_frozen:
                raise ValueError(f"FP8 shape was absent from the frozen same-process cache: {shape}")
            if torch.cuda.is_current_stream_capturing():
                raise ValueError(f"FP8 shape was not tuned before capture: {shape}")
            torch.cuda.synchronize()
            print(f"QG128 FP8 tune M/N/K {shape}",flush=True)
            self.run.autotune_fp8_nt_dev(x,weights,y,*shape,act_gain,weight_gain,self.fp8_trials)
            self.fp8_shapes.add(shape)
        self.run.fp8_nt_dev(x,weights,y,*shape,act_gain,weight_gain,stream)

    def discover_weights(self,fn):
        from qg128_port_prefetch import ProjectionPrefetch

        self.weight_discovery=[]
        try:
            fn()
            context=ProjectionPrefetch(self,self.weight_discovery)
        finally:
            self.weight_discovery=None
        self.weight_proofs.append(dict(projections=len(context.plan),
            two_bands=sum(p[3] for p in context.plan),workspace_bytes=sum(t.nbytes for p in context.slots for t in p)))
        return context

    def packet(self,bank,bits,layout,bands,rows,stream):
        task=(bank,bits,layout,bands,rows)
        if self.prefetch_scope=="all" or self.weight_action:
            if self.weight_discovery is not None:
                self.weight_discovery.append(task)
            if self.weight_pipeline is not None:
                return self.weight_pipeline.take(task)
        weights,scales=(t.data_ptr() for t in self.workspace(stream)[0])
        bank.encode_packet(bits,layout,bands,weights,scales,stream)
        return weights,scales

    def finish_packet(self):
        if self.weight_pipeline is not None and (self.prefetch_scope=="all" or self.weight_action):
            self.weight_pipeline.done()

    def enter_weight_action(self):
        self.weight_action=True
        if self.prefetch_scope=="action" and self.weight_pipeline is not None:
            self.weight_pipeline.start()

    def tune_skinny(self,key,stock,launch,rows,n,k,a_scale,weight_gain,proj_bias,stream):
        if self.frozen_tuning is not None:
            raise ValueError(f"No match in the frozen skinny table for {key}")
        if torch.cuda.is_current_stream_capturing():
            raise ValueError(f"Skinny shape appeared after warmup: {key}")
        current=torch.cuda.current_stream()
        supports,options=self.cfg[4 if key[0]<=4 else 8]
        reference=torch.empty((rows,n),device="cuda",dtype=torch.bfloat16)
        trial=torch.empty_like(reference)

        def compare(cfg,target,partials):
            splits=k//cfg[1]
            launch(cfg,partials)
            call(self.reduce,partials.data_ptr(),a_scale.data_ptr(),weight_gain,proj_bias,
                 target.data_ptr(),rows*n,n,splits,stream)

        compare(stock,reference,torch.empty(rows*n*(k//stock[1]),device="cuda",dtype=torch.float32))
        records=[]
        for cfg in (c for c in options if supports(c[0],n,k)):
            partials=torch.empty(rows*n*(k//cfg[1]),device="cuda",dtype=torch.float32)
            try:
                compare(cfg,trial,partials)
            except NativeLaunchError as err:
                if err.status!=1 or cfg==stock:
                    raise
                self.last_cuda_error()
                records.append(dict(cfg=cfg[0],chunk=cfg[1],rejected="native CUDA invalid value",cuda_status=err.status))
                continue
            diff=(trial.float()-reference.float()).abs()
            scale=float(reference.float().square().mean().sqrt())
            rms=float(diff.square().mean().sqrt())/max(scale,1.e-6)
            error=float(diff.max())
            row=dict(cfg=cfg[0],chunk=cfg[1],relative_rms=rms,max_abs=error)
            if not rms<=0.003:
                records.append(row)
                continue
            current.synchronize()
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=current):
                compare(cfg,trial,partials)
            graph.replay()
            times=[]
            for _ in range(5):
                start,end=(torch.cuda.Event(enable_timing=True) for _ in range(2))
                start.record(current)
                for _ in range(10):
                    graph.replay()
                end.record(current)
                end.synchronize()
                times.append(start.elapsed_time(end)/10)
            records.append(dict(**row,samples_ms=times,p50_ms=median(times)))
        qualified=[r for r in records if "p50_ms" in r]
        if not qualified:
            raise ValueError(f"No sound skinny result for {key}")
        win=min(qualified,key=lambda x:x["p50_ms"])
        self.skinny_choices[key]=(win["cfg"],win["chunk"])
        self.tuning.append(dict(bits=key[0],rows=rows,n=n,k=k,prepacked_a4=key[-1],baseline_cfg=stock[0],
                                selected_cfg=win["cfg"],trials=records))
        print("Skinny tuned",key,"stock",stock,"selected",self.skinny_choices[key],flush=True)
        return self.skinny_choices[key]

    def consume_split(self,x,dst,normed,ptrs,eps,partials,a_scale,w_gain,proj_bias,splits,key):
        cols=x.shape[-1]
        rows=x.numel()//cols
        kind={torch.float32:0,torch.bfloat16:1,torch.float16:2}[x.dtype]
        stream=torch.cuda.current_stream().cuda_stream
        dst_norm=0 if normed is None else normed.data_ptr()
        key=(*key,kind,bool(dst_norm),bool(ptrs[3]))
        checking=key not in self.split_checks
        if checking:
            if torch.cuda.is_current_stream_capturing():
                raise ValueError(f"Split fusion boundary appeared after warmup: {key}")
            delta=torch.empty(x.shape,device=x.device,dtype=torch.bfloat16)
            call(self.reduce,partials.data_ptr(),a_scale.data_ptr(),w_gain,proj_bias,delta.data_ptr(),
                 rows*cols,cols,splits,stream)
            typed=delta.to(x.dtype)
            reference=torch.empty_like(dst)
            ref_norm=None if normed is None else torch.empty_like(normed)
            call(self.resnorm,x.data_ptr(),typed.data_ptr(),*ptrs,reference.data_ptr(),
                 0 if ref_norm is None else ref_norm.data_ptr(),rows,cols,0,kind,eps,stream)
        call(self.split_resnorm,x.data_ptr(),partials.data_ptr(),a_scale.data_ptr(),w_gain,proj_bias,*ptrs,
             dst.data_ptr(),dst_norm,rows,cols,splits,kind,eps,stream)
        if checking:
            d=float((reference.float()-dst.float()).abs().max())
            n=0. if normed is None else float((ref_norm.float()-normed.float()).abs().max())
            # FP32 normalization may round differently after the compiler
            # inlines the producer. BF16/FP16 results still must agree exactly.
            dlimit=nlimit=0.
            if kind==0:
                dlimit=1.e-6*max(1.,float(reference.abs().max()))
                if ref_norm is not None:
                    nlimit=8.e-6*max(1.,float(ref_norm.abs().max()))
            if not (d<=dlimit and n<=nlimit):
                raise ValueError(("Fused reduction, residual and normalization differ",key,d,n))
            self.split_checks[key]=dict(key=key,splits=splits,residual_max_abs=d,norm_max_abs=n,
                                        residual_limit=dlimit,norm_limit=nlimit)

    def denoise_receipt(self):
        return dict(mode=self.denoise_mode,pdl=self.pdl,tuning=self.tuning,checks=list(self.split_checks.values()),
                    frozen_tuning=self.frozen_tuning,prefetch=self.prefetch,weight_graphs=self.weight_proofs,
                    prefetch_scope=self.prefetch_scope,band_gate=self.band_gate,band_checks=list(self.band_checks.values()),
                    hybrid_action=self.hybrid_action,prefix_dispatch=self.prefix_dispatch,
                    action_chain=self.action_chain,action_qkv=self.action_qkv,
                    action_bf16_norm=self.action_bf16_norm,
                    action_chain_checks=list(self.action_chain_checks.values()),
                    fp8_gemm_algos=self.fp8_trials,fp8_tuned_shapes=sorted(self.fp8_shapes),
                    weight_transcode_library=os.environ.get("QG128_WEIGHT_TRANSCODE_LIBRARY"),
                    gate_word_bytes_dropped=getattr(self,"gate_word_bytes_dropped",0),group_control=self.group_control)

    def norm_after(self,x,y,norm):
        dtype={torch.float32:0,torch.bfloat16:1,torch.float16:2}[x.dtype]
        attrs=(norm.weight,norm.bias)
        if x.dtype!=y.dtype or any(v is not None and v.dtype!=x.dtype for v in attrs):
            raise ValueError("Unsupported residual/norm operand precision")
        dst,normed=(torch.empty_like(x) for _ in range(2))
        w,b=(0 if v is None else v.data_ptr() for v in attrs)
        call(self.resnorm,x.data_ptr(),y.data_ptr(),0,w,b,0,0,dst.data_ptr(),normed.data_ptr(),
             x.numel()//x.shape[-1],x.shape[-1],0,dtype,float(norm.eps),torch.cuda.current_stream().cuda_stream)
        return dst,normed


class PortBank(nn.Module):
    def __init__(self,ctx,words,scale,zero,k,bias,widths,*,skinny,bands):
        super().__init__()
        from planes import Planes

        self.ctx,self.words,self.k=ctx,words,k
        self.in_features,self.out_features=k,words.shape[-1]
        self.scale=scale.bfloat16()
        self.center=((2-zero)*scale).bfloat16()
        self.bias=None if bias is None else bias.bfloat16().contiguous()
        depth_port=ctx.device_depth and min(widths)>=6
        widths={2,4,6,8} if ctx.routed else set(widths)
        q=Planes(words,scale,zero,k)
        self.gains={}
        gains8=[]
        for bits in sorted(widths):
            u,_,_=q.unpack(bits)
            unit=4.**(1-bits//2)
            w=torch.addcmul(self.center.T.float()[...,None],
                            (u.view(self.out_features,-1,128).float()*unit)-(2.-.5*unit),
                            self.scale.T.float()[...,None]).bfloat16()
            peak=w.abs().max().float().reshape(1)
            self.gains[bits]=(torch.where(peak>0,peak/2688.,1.) if bits<=4
                              else peak.clamp_min(1.e-9)/448.)
            if depth_port:
                gains8.append(peak.clamp_min(1.e-9)/448.)
            del w,u
        if depth_port:
            self.depth_gains=torch.cat(gains8)
        self.use_skinny=skinny
        self.bands=bands and self.out_features%128==0

    def prepare(self,widths):
        if not set(widths)<=set(self.gains):
            raise ValueError("Packed widths differ")
        return self

    def bind(self,bits):
        return partial(self, bits=bits)

    def describe(self,rows,bits):
        return dict(backend="qg128_native_port",bits=bits,K=self.k,M=self.out_features,T=rows)

    def encode_packet(self,bits,layout,bands,weights,w_sf,stream):
        k,n=self.k,self.out_features
        src=[t.data_ptr() for t in (self.words,self.scale,self.center,self.gains[bits])]
        if bands:
            for band in range(2):
                call(self.ctx.convert_band,*src,weights+band*(k*n//2),k,n,n//2,bits,band*(n//4),stream)
        else:
            call(self.ctx.convert,*src,weights,w_sf,k,n,k,n,bits,layout,stream)

    def fp8_depth_packet(self,bands,stream):
        ctx=self.ctx
        if ctx.prefetch or ctx.weight_pipeline is not None or not hasattr(self,"depth_gains"):
            raise ValueError("Expected a CogACT routed FP8 projection with one QG128 bank")
        decision,next_receipt=ctx.depth_route
        k,n=self.k,self.out_features
        weights=ctx.workspace(stream)[0][0].data_ptr()
        gain=torch.empty_like(ctx.unit)
        bank=(self.words.data_ptr(),self.scale.data_ptr(),self.center.data_ptr(),self.depth_gains.data_ptr())
        cuts=((n//2,0,0),(n//2,1,k*n//2)) if bands else ((n,-1,0),)
        for width,band,offset in cuts:
            start=band*(n//4) if band>=0 else -1
            call(ctx.convert_depth,*bank,weights+offset,gain.data_ptr(),decision,next_receipt(),k,n,width,start,stream)
        return weights,gain

    def launch_into(self,x,y,rows,bits,stream,producer=None,consumer=None,fp8_input=None):
        ctx=self.ctx
        k,n=self.k,self.out_features
        bits=int(bits if ctx.active_width is None else ctx.active_width)
        bp=0 if self.bias is None else self.bias.data_ptr()
        low=bits<=4
        cfg=ctx.config(4 if low else 8,n,k) if self.use_skinny and rows<=48 else None
        if consumer is not None and cfg is None:
            raise ValueError(f"No skinny split for the captured consumer {rows}x{n}x{k}")
        a_scale=torch.empty(1,dtype=torch.float32,device="cuda") if not low else ctx.unit
        if fp8_input is not None:
            if producer is not None or low:
                raise ValueError("Prepared FP8 activation requires the original high-precision consumer")
            a,a_scale=fp8_input
        elif producer is not None:
            up,kind=producer
            a=torch.empty(rows*k//(2 if low else 1),dtype=torch.uint8,device="cuda")
            a_sf=torch.zeros(rows*k//16 if cfg is not None else sf_size(rows,k),
                             dtype=torch.uint8,device="cuda") if low else a_scale
            peak=None if low else torch.empty_like(a_scale)
            call(ctx.produce,x,up,a.data_ptr(),a_sf.data_ptr(),0 if low else peak.data_ptr(),
                 rows,k,bits,int(cfg is not None),kind,stream)
        elif not low:
            a=torch.empty(rows*k,dtype=torch.uint8,device="cuda")
            ctx.fvk.quantize_fp8_device(x,a.data_ptr(),a_scale.data_ptr(),rows*k,stream)

        bands=self.bands and not low and cfg is None
        layout=int(cfg is not None) if low else 2
        if ctx.depth_route is not None:
            if low or cfg is not None:
                raise ValueError("Device-depth prefix must retain its native FP8 consumers")
            weights,gain_storage=self.fp8_depth_packet(bands,stream)
            gain=gain_storage.data_ptr()
            w_sf=0
        else:
            gain=self.gains[bits].data_ptr()
            weights,w_sf=ctx.packet(self,bits,layout,bands,rows,stream)
        if bands:
            # Existing grouped Gate+Up order is [Gate,Up]. Both bands preserve it.
            staging=torch.empty((rows,n//2),dtype=torch.bfloat16,device="cuda")
            for band in range(2):
                ctx.fp8_gemm(a.data_ptr(),weights+band*(k*n//2),staging.data_ptr(),rows,n//2,k,
                             a_scale.data_ptr(),gain,stream)
                call(ctx.finish,staging.data_ptr(),y,bp,rows,n//2,band,stream)
            ctx.finish_packet()
            return
        else:
            if cfg is not None:
                def compute(cfg,partials):
                    choice=cfg[0]
                    if low and producer is not None:
                        call(ctx.skinny4_packed,a.data_ptr(),a_sf.data_ptr(),weights,w_sf,partials.data_ptr(),
                             rows,n,k,choice,ctx.pdl,stream)
                    elif low:
                        call(ctx.skinny4,x,ctx.unit.data_ptr(),weights,w_sf,partials.data_ptr(),rows,n,k,choice,ctx.pdl,stream)
                    else:
                        call(ctx.skinny8,a.data_ptr(),weights,partials.data_ptr(),rows,n,k,choice,ctx.pdl,stream)

                key=(bits,rows,n,k,low and producer is not None)
                if ctx.denoise_mode=="tune" and rows in (34,41):
                    cfg=ctx.skinny_choices.get(key) or ctx.tune_skinny(key,cfg,compute,rows,n,k,a_scale,gain,bp,stream)
                splits=k//cfg[1]
                partials=torch.empty(rows*n*splits,dtype=torch.float32,device="cuda")
                compute(cfg,partials)
                ctx.finish_packet()
                if consumer is None:
                    call(ctx.reduce,partials.data_ptr(),a_scale.data_ptr(),gain,bp,y,rows*n,n,splits,stream)
                else:
                    consumer(partials,a_scale,gain,bp,splits,key)
                return
            if low:
                if producer is None:
                    a=torch.empty(rows*k//2,dtype=torch.uint8,device="cuda")
                    a_sf=torch.zeros(sf_size(rows,k),dtype=torch.uint8,device="cuda")
                    call(ctx.a4,x,k,a.data_ptr(),a_sf.data_ptr(),ctx.unit.data_ptr(),rows,k,stream)
                call(ctx.nvfp4,a.data_ptr(),weights,a_sf.data_ptr(),w_sf,bp or ctx.zero_bias.data_ptr(),0,y,rows,n,k,gain,0.,
                     int(k>=4096 and n<=2048 and rows>=128),stream)
                ctx.finish_packet()
                return
            ctx.fp8_gemm(a.data_ptr(),weights,y,rows,n,k,a_scale.data_ptr(),gain,stream)
        ctx.finish_packet()
        if bp:
            call(ctx.finish,y,y,bp,rows,n,-1,stream)

    def gated_down(self,x,down,bits,dtype):
        ctx=self.ctx
        current=torch.cuda.current_stream().cuda_stream
        act=x.to(torch.bfloat16).contiguous()
        rows=act.numel()//self.k
        n=self.out_features
        h=n//4
        if bits<=4 or not self.bands or self.bias is not None or down.k!=n//2 or down.bands:
            raise ValueError("Band fusion received an incompatible Gate/Up and Down")
        a=torch.empty(rows*self.k,device=x.device,dtype=torch.uint8)
        ag=torch.empty(1,device=x.device,dtype=torch.float32)
        ctx.fvk.quantize_fp8_device(act.data_ptr(),a.data_ptr(),ag.data_ptr(),a.numel(),current)
        if ctx.depth_route is None:
            weights,_=ctx.packet(self,bits,2,True,rows,current)
            gain=self.gains[bits].data_ptr()
        else:
            weights,gain_storage=self.fp8_depth_packet(True,current)
            gain=gain_storage.data_ptr()
        staging=torch.empty((rows,2*h),device=x.device,dtype=torch.bfloat16)
        compact=torch.empty_like(staging)
        peak=torch.zeros_like(ag)
        key=(bits,rows,self.k,n,dtype)
        checking=key not in ctx.band_checks
        if checking and torch.cuda.is_current_stream_capturing():
            raise ValueError("An unseen high Gate/Up band reached graph capture")
        reference=torch.empty((rows,n),device=x.device,dtype=torch.bfloat16) if checking else None
        for band in range(2):
            ctx.fp8_gemm(a.data_ptr(),weights+band*(2*h*self.k),staging.data_ptr(),rows,2*h,self.k,
                         ag.data_ptr(),gain,current)
            call(ctx.swiglu_band,staging.data_ptr(),compact.data_ptr(),peak.data_ptr(),rows,h,band,dtype,current)
            if checking:
                call(ctx.finish,staging.data_ptr(),reference.data_ptr(),0,rows,2*h,band,current)
        ctx.finish_packet()
        values=torch.empty(compact.numel(),device=x.device,dtype=torch.uint8)
        scale=torch.empty_like(ag)
        call(ctx.swiglu_packet,compact.data_ptr(),peak.data_ptr(),scale.data_ptr(),values.data_ptr(),values.numel(),current)
        if checking:
            typ=(torch.float32,torch.bfloat16,torch.float16)[dtype]
            g,u=(v.to(typ).contiguous() for v in reference.chunk(2,dim=1))
            golden=torch.empty_like(values)
            g_scale,p=torch.empty_like(scale),torch.empty_like(scale)
            call(ctx.produce,g.data_ptr(),u.data_ptr(),golden.data_ptr(),g_scale.data_ptr(),p.data_ptr(),
                 rows,2*h,bits,0,dtype,current)
            mismatches=int((golden!=values).sum())
            gain_error=float((g_scale-scale).abs().max())
            if mismatches or gain_error:
                raise ValueError(("Two-band activation changed the original FP8 operands",key,mismatches,gain_error))
            ctx.band_checks[key]=dict(bits=bits,rows=rows,k=self.k,n=n,dtype=dtype,
                                      equal_values=values.numel(),gain_max_abs=gain_error)
        out=torch.empty((*x.shape[:-1],down.out_features),device=x.device,dtype=torch.bfloat16)
        down.launch_into(0,out.data_ptr(),rows,bits,current,fp8_input=(values,scale))
        return out

    def forward(self,x,bits=4):
        act=x.to(torch.bfloat16).contiguous()
        out=torch.empty((*x.shape[:-1],self.out_features),dtype=torch.bfloat16,device=x.device)
        self.launch_into(act.data_ptr(),out.data_ptr(),act.numel()//self.k,bits,
                         torch.cuda.current_stream().cuda_stream)
        return out.to(x.dtype)

    def from_producer(self,x,up,bits):
        x=x.contiguous()
        up=None if up is None else up.contiguous()
        dtype={torch.float32:0,torch.bfloat16:1,torch.float16:2}[x.dtype]
        out=torch.empty((*x.shape[:-1],self.out_features),dtype=torch.bfloat16,device=x.device)
        self.launch_into(x.data_ptr(),out.data_ptr(),x.numel()//self.k,bits,
                         torch.cuda.current_stream().cuda_stream,
                         producer=(0 if up is None else up.data_ptr(),dtype))
        return out.to(x.dtype)

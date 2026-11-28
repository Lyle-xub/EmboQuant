"""Measure every return from the public policy with matched observations, noise and routing."""
from collections import Counter
from contextlib import ExitStack, contextmanager, nullcontext
import inspect
import json
import gzip
import os
import re
import subprocess
from pathlib import Path
import sys
import time
from types import MethodType
from unittest.mock import patch
import numpy as np
import torch
from support import ROOT,V1,V2,V3,DEPTHS,BLOCKS,init,read,save,sha,skipped


def load_workload(model):
    from fixtures import load_model,flatten
    if model!="pi05":
        core,obs=load_model(model)
        return core,[r[0] for r in obs],[lambda fn=r[-1]:flatten(fn()).copy() for r in obs],None
    from runner import load
    core,obs,cal=load(model)
    from base import ASSETS
    meta=read(V1/"evidence/sequence/pi05/native_b1/inputs.json")
    for m,(row,_) in zip(meta,obs,strict=True):
        if (row["seed"],row["instruction"],row["episode"],row["query_id"],sha(ASSETS/row["data_file"]))!=(
                m["seed"],m["instruction"],m["episode"],m["query"],m["file_sha256"]):
            raise ValueError("π0.5 fixture identity has changed")
    return core,meta,[lambda fn=fn:np.asarray(fn(),dtype=np.float32).reshape(-1).copy() for r,fn in obs],cal


def controller(model,depths):
    from api import AdjacentReuse
    class Stateful(AdjacentReuse):
        def arm(self,policy):
            self.policy=policy
            self.mode="none" if policy=="off" else "step"
            self.step_enabled=self.mode=="step"
            self.allowed=skipped(self.depths,policy)
            self.saved=None
        def begin(self,*a,**k):
            self.saved=None
            super().begin(*a,**k)
        def decide(self,x):
            n=self.current
            if self.pending is None or n!=len(self.events):raise RuntimeError("Invalid step progression")
            old=self.saved;self.saved=None
            use=n in self.allowed
            if use and (old is None or old[0]!=n-1 or (old[1]!=self.bits and self.policy!="crosswidth")):
                raise RuntimeError("Missing causal residual")
            route="step" if use else "compute"
            self.events.append(dict(step=n,bits=self.bits,route=route,source_step=old[0] if use else None,
                                    source_bits=old[1] if use else None))
            return route,old[2] if use else None,None
        def store(self,chunk_delta,step_delta,probe):
            if self.current+1 in self.allowed:
                if step_delta is None:raise ValueError("No stored block-stack residual")
                self.saved=(self.current,self.bits,step_delta.detach().clone())
    return Stateful(model,depths,"all-alternate")


def qualify_pi(core,st,cal,views,info):
    from pipeline_opt import StepState
    fold=StepState(core,len(st.depths));original=core.model.denoise_step
    def wrapped(*a,**k):
        st.current=fold.step
        return original(*a,**k)
    def reset(fn):
        def call():st.current=-1;return fn()
        return call
    proof=[]
    with ExitStack() as ctx:
        ctx.enter_context(patch.object(core.model,"denoise_step",wrapped))
        for index,vv in enumerate(views):
            for bits,module in vv.items():
                def track(mod,a,i=index,b=bits):
                    if st.current>=0:
                        if b!=st.depths[st.current]:raise ValueError(("Incorrect table qualification width",i,st.current,b))
                        proof.append((st.current,i,b))
                ctx.callback(module.register_forward_pre_hook(track).remove)
        try:fold.qualify([(label,reset(fn)) for label,fn in cal])
        except ValueError as exc:
            if "not bitwise invariant" not in str(exc):raise
            return None,dict(status="REJECTED",reason=str(exc))
    counts=Counter(proof)
    return fold,dict(status="PASS",bits=st.depths,**fold.record_summary(),preparation_projection_launches=[
                     dict(step=s,bank=i,bits=b,count=n) for (s,i,b),n in sorted(counts.items())])


def pi_engine(core,st,arm,fold):
    from pipeline_opt import PiPipeline
    engine=PiPipeline(core,"fused_all" if arm!="off" else "fused_euler",fold)
    cls=type(engine)
    original=inspect.getsource(cls.sample)
    import textwrap
    source=textwrap.dedent(original)
    before='skipped={s for s in range(1,len(ts)-1,2)} if self.style=="fused_all" else set()'
    loop='for step,time in enumerate(ts):'
    if source.count(before)!=1 or source.count(loop)!=2:raise ValueError("Unrecognized frozen π pipeline")
    source=source.replace(before,"skipped=self.allowed_steps")
    source=source.replace(loop,loop+'\n                self.controller.current=step',1)
    # Changing the host step occurs in eager evaluation and at capture. Each
    # graph subsequently replays the actual fixed kernel sequence.
    lines=source.splitlines()
    i=next(i for i,l in enumerate(lines) if l.lstrip().startswith(loop))
    lines[i+1]=" "*(len(lines[i])-len(lines[i].lstrip())+4)+"self.controller.current=step"
    ns=dict(cls.sample.__globals__)
    exec(compile("\n".join(lines),inspect.getsourcefile(cls.sample),"exec"),ns)
    engine.sample=MethodType(ns["sample"],engine);engine.allowed_steps=skipped(st.depths,arm);engine.controller=st
    return engine


def shared_engine(core,model,st,arm,fold,quant):
    if model=="pi05" and quant:return pi_engine(core,st,arm,fold)
    from runtime import Runtime
    engine=Runtime(core,model,st)
    if model=="groot" and quant:
        from groot_layout import GeometryState
        engine.geometry=GeometryState(core)
    return engine


@contextmanager
def attached(engine,model,mode,quant):
    if model=="pi05" and quant:
        with engine.installed(mode):yield
    else:
        with ExitStack() as stack:
            if hasattr(engine,"geometry"):stack.enter_context(engine.geometry.installed())
            stack.enter_context(engine.attached());stack.enter_context(engine.execution(mode))
            yield


def physical(views,info,model,method,core,metadata,calls,st,arms,fold,quant):
    rows=[];actions={}
    from contextlib import ExitStack
    count=torch.zeros(len(views),4,device="cuda",dtype=torch.int32)
    stages=torch.zeros(len(st.depths)+1,len(views),4,device="cuda",dtype=torch.int32)
    expected_width=(2,4,6,8)
    realization={}
    for arm in arms:
        st.arm(arm)
        for mode in ("eager","graph"):
            eng=shared_engine(core,model,st,arm,fold,quant)
            if model=="pi05" and quant:eng.audit_blocks=True
            diag=[]
            with ExitStack() as ctx:
                def save_launch(idx,bits):
                    def track(module,args):
                        x=args[0]
                        count[idx,expected_width.index(bits)].add_(1)
                        key=(idx,bits,x.numel()//x.size(-1),str(x.dtype))
                        if key not in realization:
                            if method.startswith("flash"):
                                desc=module.bank.describe(x,bits)
                            else:
                                from humming.kernel.humming import HummingKernel
                                cfg=module._configs.reshape(-1).tolist()
                                T=key[2]
                                kid=cfg[0] if len(cfg)<=2 else next(cfg[i+2] for i in range(0,len(cfg),4) if cfg[i]<T<=(cfg[i+1] if cfg[i+1]>0 else 1<<30))
                                k=HummingKernel._id2kernel[kid];desc=dict(cubin_sha256=sha(Path(k.kernel_filename)),backend="standard_humming")
                            realization[key]=desc
                    return track
                for idx,vv in enumerate(views):
                    for bits,op in vv.items():ctx.callback(op.register_forward_pre_hook(save_launch(idx,bits)).remove)
                if model=="pi05" and quant:
                    original=eng.original_step
                    # The copied denoise body in PiPipeline elides this method;
                    # attach the counter at the live suffix operation instead.
                    original_suffix=core.model.suffix_embedder
                    def before_suffix(mod,args):
                        stages[st.current].copy_(count);count.zero_()
                    ctx.callback(original_suffix.register_forward_pre_hook(before_suffix).remove)
                else:
                    old=st.next_step
                    def next_step():stages[st.current+1].copy_(count);count.zero_();old()
                    ctx.enter_context(patch.object(st,"next_step",next_step))
                ctx.enter_context(attached(eng,model,mode,quant))
                for j in (0,3):
                    for repeat in range(2):
                        count.zero_();stages.zero_();st.clear();st.begin(-5,metadata[j],(),())
                        y=calls[j]()
                        if model!="pi05" or not quant:st.commit()
                        stages[-1].copy_(count);torch.cuda.synchronize()
                    a=stages.cpu().numpy();actions[f"{arm}-{mode}-{j}"]=y
                    by_step=a.sum(axis=1).tolist()
                    used=[]
                    for step,idx,b in np.argwhere(a):
                        active=expected_width[b];occurs=int(a[step,idx,b])
                        if step>0 and active!=st.depths[step-1]:raise RuntimeError(("Wrong actual step width",model,method,step-1,idx,active))
                        if step==0 and info["depth_plan"][info["declared_banks"][idx]["members"][0]][0]!=active:
                            raise RuntimeError(("Wrong actual prefix width",idx,active))
                        used.append((int(step)-1,int(idx),active,occurs))
                    diag.append(dict(index=j,by_step=by_step,active=used))
            rows.append(dict(arm=arm,mode=mode,queries=diag,block_hooks=getattr(eng,"block_audits",None),captures=eng.pool.builds))
            eng.pool.entries.clear();del eng;torch.cuda.empty_cache()
    for arm in arms:
        e,g=(next(r for r in rows if r["arm"]==arm and r["mode"]==mode) for mode in ("eager","graph"))
        if e["queries"]!=g["queries"]:raise RuntimeError(("Actual eager vs Graph width differs",model,arm))
    return rows,[dict(bank=k[0],bits=k[1],T=k[2],dtype=k[3],runtime=v) for k,v in realization.items()]


@torch.inference_mode()
def run(model,method,block,out):
    if method.startswith("flash"):
        os.environ.setdefault("FLASHRT_POLICY_KERNEL_LIB",str(ROOT/"port-src/build/libflashrt_slice_policy.so"))
        os.environ.setdefault("CXX","/home/xubo/Code/dependencies/AnyBCQ/envs/repro/bin/x86_64-conda-linux-gnu-g++")
        os.environ.setdefault("CUDA_HOME","/home/xubo/Code/dependencies/AnyBCQ/tools/cuda-12.8")
        if method.startswith("flashported"):os.environ.setdefault("FLASHRT_FRAGMENT_CATALOG",str(ROOT/"evidence/kernel/fragment/catalog.json"))
    inv=init(model)
    from install_policy import install
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(8721)
    core,inputs,calls,cal=load_workload(model)
    quant=method!="native"
    steps=DEPTHS[model] if method.endswith("mix") else [4]*len(DEPTHS[model])
    st=controller(model,steps);st.arm("off")
    info,views=install(core,model,method,st,inv)
    sources=[Path(__file__),Path(__file__).with_name("support.py"),Path(__file__).with_name("install_policy.py")]
    info["source_sha256"]={p.name:sha(p) for p in sources}
    if method.startswith("flash"):
        info["flashrt_commit"]=subprocess.check_output(["git","-C",ROOT/"FlashRT","rev-parse","HEAD"],text=True).strip()
        info["native_stage_sha256"]=sha(Path(os.environ["FLASHRT_POLICY_KERNEL_LIB"]))
        manifest=read(ROOT/"evidence/backend-accepted.json")
        for path,digest in manifest["sha256"].items():
            if sha(ROOT/path)!=digest:raise ValueError(("Qualified FlashRT artifact changed",path))
        info["qualified_artifacts"]=manifest["sha256"]
        if method.startswith("flashported") or method=="flashpaddedmix":
            gate=read(ROOT/"evidence/ported-accepted.json")
            matches=(gate["status"]=="PASS" and gate["catalog_sha256"]==info["original_catalog_sha256"] and
                     sha(ROOT/"FlashRT/flash_rt/libflashrt_fragment_sm120.so")==gate["library_sha256"] and
                     sha(ROOT/gate["qa_path"])==gate["qa_sha256"])
            if not matches:raise ValueError("Qualified driver fragment catalog, library or numerical check changed")
            info["fragment_qualification"]=gate
    if quant and model in ("groot","pi05"):
        from model_shell import install_shell
        info["model_shell"]=install_shell(core,model,"all" if model=="groot" else "cpp_fused")
    if method.startswith("flashported") and block==2 and model in ("groot","cogact"):
        eng=shared_engine(core,model,st,"off",None,True)
        before={}
        with attached(eng,model,"eager",True):
            for index,meta in enumerate(inputs):
                st.clear();st.begin(-19,meta,(),())
                before[f"q{index}"]=calls[index]()
                st.commit()
        torch.cuda.synchronize()
        np.savez_compressed(out/"before-flashrt-stages.npz",**before)
        del eng
    if method.startswith("flash") and model in ("groot","cogact"):
        from flash_rt.models.cogact.slice_dit import install_policy_stages
        info["flashrt_model_stages"]=install_policy_stages(core,model)
    fold=None
    if quant and model=="pi05":
        fold,qualification=qualify_pi(core,st,cal,views,info)
        save(out/"time-table.json",qualification)
    save(out/"installation.json",info);save(out/"inputs.json",inputs)
    if method.startswith("flash"):
        from flash_rt.core.interop_graph import use_flashrt_graphs
        ctx=use_flashrt_graphs(model=model)
    else:ctx=nullcontext(None)
    with ctx as graph_stats:
        benchmark(model,method,block,out,core,inputs,calls,quant,steps,st,info,views,fold,graph_stats)
    if graph_stats is not None:save(out/"flashrt-graphs.json",graph_stats)


@contextmanager
def stage_annotations(eng,core,model,mode,quant):
    with ExitStack() as stack:
        def annotate(obj,attr,name):
            old=getattr(obj,attr)
            def annotated(*a,**kw):
                stage=name(*a,**kw) if callable(name) else name
                with torch.profiler.record_function("policy-stage/"+stage):return old(*a,**kw)
            stack.enter_context(patch.object(obj,attr,annotated))
        if model=="pi05" and quant:
            annotate(eng,"graph",lambda key,*_: "visual-prefix" if key=="observation" else "denoiser")
        else:
            if mode=="graph":
                def graph_stage(key,*a,**kw):
                    name=key if isinstance(key,str) else key[0]
                    return "visual-prefix" if name in ("pi-vlm","gr-vlm") else "denoiser"
                annotate(eng.pool,"call",graph_stage)
            if model=="groot" and mode=="eager":
                annotate(core.backbone,"forward","visual-prefix");annotate(eng.denoiser,eng.entry,"denoiser")
            elif model=="cogact":
                if mode=="eager":annotate(eng.denoiser,eng.entry,"denoiser")
                for n,m in core.vlm.vision_backbone.named_modules():
                    if re.search(r"(?:^|\.)blocks\.\d+$",n):annotate(m,"forward","vision")
                for m in core.vlm.llm_backbone.modules():
                    if type(m).__name__=="LlamaDecoderLayer":annotate(m,"forward","language-prefix")
            elif model=="pi05" and mode=="eager":
                annotate(core.model.prefix_embedder,"forward","prefix-embed")
                annotate(eng.denoiser,eng.entry,"denoiser")
        yield


def profile_query(out,arm,mode,model,method,fn,ported_banks=0):
    from collections import defaultdict
    trace=out/f"{arm}-{mode}.json.gz"
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as profiler:
        fn();torch.cuda.synchronize()
    profiler.export_chrome_trace(str(trace))
    with gzip.open(trace,"rt") as f:events=json.load(f)["traceEvents"]
    kernels=Counter(e["name"] for e in events if e.get("cat")=="kernel")
    host_humming=Counter(e["name"] for e in events if e.get("cat")=="cpu_op" and "humming::" in e.get("name","").lower())
    device_api=Counter(e["name"] for e in events if e.get("cat") in ("cuda_driver","cuda_runtime") and
                       any(key in e.get("name","").lower() for key in ("launch","memcpy","synchronize")))
    slice_symbols=("slice_mma_sm120","slice_gemv_sm120")
    if not kernels:raise ValueError("No CUPTI device kernels")
    if method.startswith("flash") and host_humming:raise ValueError(("Unexpected registered Humming host operator",host_humming))
    ported=method.startswith("flashported") or method=="flashpaddedmix"
    if method.startswith("flash") and not ported and (any("humming<" in k.lower() for k in kernels)
                                      or not any(any(s in k for s in slice_symbols) for k in kernels)):
        raise ValueError("FlashRT physical GEMM mismatch")
    if ported and not (any(any(s in k for s in slice_symbols) for k in kernels) or
                       (ported_banks and any("humming<" in k.lower() for k in kernels))):
        raise ValueError("Missing ported or native direct GPU GEMM")
    spans=defaultdict(list)
    for e in events:
        if e.get("name","").startswith("policy-stage/") and "dur" in e:
            spans[e["tid"]].append((e["ts"],e["ts"]+e["dur"],e["name"].split("/",1)[1]))
    attribution=defaultdict(set)
    for e in events:
        if e.get("cat") not in ("cuda_driver","cuda_runtime"):continue
        valid={label for a,b,label in spans[e.get("tid")] if a<=e["ts"]<=b}
        for field in ("correlation","External id"):
            value=e.get("args",{}).get(field)
            if value and valid:attribution[field,value].update(valid)
    totals=defaultdict(float);counts=Counter();intervals=[];launches={};stage_us=defaultdict(float);stage_counts=Counter()
    for e in events:
        cat=e.get("cat","")
        if cat not in ("kernel","gpu_memcpy","gpu_memset"):continue
        name=e["name"].lower()
        if cat!="kernel":label=cat
        elif any(s in name for s in slice_symbols):label="flashrt_slice"
        elif "flashrt_policy_" in name or "flashrt_cogact_" in name:label="flashrt_policy"
        elif "humming<" in name:
            label="flashrt_fragment" if ported and ported_banks else "humming"
            if method=="flashpaddedmix" and re.search(r"shape<0u?,\s*(?:4352u?,\s*1152u?|1152u?,\s*4352u?)>",name):
                label="flashrt_padded_fragment"
        else:label="other_kernels"
        start=float(e["ts"]);end=start+float(e["dur"])
        stage="unattributed"
        for field in ("correlation","External id"):
            via=attribution[field,e.get("args",{}).get(field)]
            if len(via)==1:stage=next(iter(via));break
        stage_us[stage]+=end-start;stage_counts[stage]+=1
        intervals.append((start,end));totals[label]+=end-start;counts[label]+=1
        if cat=="kernel":
            args=e.get("args",{})
            attrs={k:args[k] for k in ("grid","block","registers per thread","shared memory","blocks per SM","warps per SM",
                                       "est. achieved occupancy %") if k in args}
            key=(e["name"],json.dumps(attrs,sort_keys=True))
            row=launches.setdefault(key,dict(name=e["name"],group=label,**attrs,launches=0,device_us=0))
            row["launches"]+=1;row["device_us"]+=end-start
    merged=[]
    for a,b in sorted(intervals):
        if not merged or a>merged[-1][1]:merged.append([a,b])
        else:merged[-1][1]=max(merged[-1][1],b)
    span=merged[-1][1]-merged[0][0];busy=sum(b-a for a,b in merged)
    save(out/f"{arm}-{mode}-profile.json",dict(model=model,method=method,arm=arm,mode=mode,kernels=dict(kernels),
         host_humming_operators=dict(host_humming),cuda_api_counts=dict(device_api),
         stage_summed_gpu_us=dict(stage_us),stage_event_counts=dict(stage_counts),stage_ranges=sum(len(v) for v in spans.values()),
         gpu_event_counts=dict(counts),gpu_event_us=dict(totals),first_to_last_device_us=span,device_busy_union_us=busy,
         internal_idle_us=span-busy,kernel_shapes=sorted(launches.values(),key=lambda r:-r["device_us"]),
         trace_sha256=sha(trace),query=0,profiled_queries=1))


def benchmark(model,method,block,out,core,inputs,calls,quant,steps,st,info,views,fold,graph_stats):
    arms=["off","full"]+(["crosswidth"] if method.endswith("mix") and method!="flashpaddedmix" else [])
    if block==2:arms.reverse()
    samples=[];actions={};routes={};hooks={}
    epoch_offset_ns=time.time_ns()-time.perf_counter_ns()
    for arm in arms:
        st.arm(arm)
        eng=shared_engine(core,model,st,arm,fold,quant)
        for mode in (("eager","graph") if block==1 else ("graph","eager")):
            ispi=model=="pi05" and quant
            def one(i,rep):
                st.clear();st.begin(rep,inputs[i],(),())
                y=calls[i]()
                if not ispi:st.commit()
                return y
            with attached(eng,model,mode,quant):
                physical_blocks=[]
                with ExitStack() as hook:
                    if ispi:eng.audit_blocks=True
                    else:
                        for j,b in enumerate(eng.blocks):
                            def seen(m,args,y,idx=j):
                                if eng.inside:physical_blocks.append((st.current,idx))
                            hook.callback(b.register_forward_hook(seen).remove)
                    for i in range(len(inputs)):one(i,-1)
                    if ispi:eng.audit_blocks=False
                if ispi:hooks[arm+mode]=eng.block_audits
                elif mode=="eager":
                    expected=[(s,k) for _ in inputs for s in range(len(steps)) if s not in st.allowed for k in range(BLOCKS[model])]
                    if physical_blocks!=expected:raise RuntimeError(("Eager block coverage",len(physical_blocks),len(expected)))
                    hooks[arm+mode]=physical_blocks
                built=len(eng.pool.builds)
                for rep in range(2):
                    for i in range(len(inputs)):
                        before=sum(eng.pool.replays.values())
                        native_before=graph_stats["replays"] if graph_stats is not None else 0
                        torch.cuda.synchronize()
                        start=time.perf_counter_ns();y=one(i,rep);torch.cuda.synchronize();end=time.perf_counter_ns();ms=(end-start)/1e6
                        n=sum(eng.pool.replays.values())-before
                        if (mode=="graph")!=(n>0) or len(eng.pool.builds)!=built or not np.isfinite(y).all():
                            raise RuntimeError(("Invalid timed query",mode,arm,i,n,built,len(eng.pool.builds)))
                        if not ispi and {e["step"] for e in st.events if e["route"]=="step"}!=st.allowed:raise ValueError("Unexpected actual route")
                        tag=f"{arm}_{mode}_r{rep}_q{i}"
                        actual_flash_replays=graph_stats["replays"]-native_before if graph_stats is not None else 0
                        if graph_stats is not None and (mode=="graph")!=(actual_flash_replays>0):
                            raise ValueError(("Unexpected native FlashRT graph replay",mode,actual_flash_replays))
                        actions[tag]=y;samples.append(dict(arm=arm,mode=mode,rep=rep,index=i,seed=inputs[i]["seed"],action=tag,ms=ms,
                            epoch_begin_ns=epoch_offset_ns+start,epoch_end_ns=epoch_offset_ns+end,
                            graph_replays=n,flashrt_replays=actual_flash_replays,skipped_steps=sorted(st.allowed),skipped_blocks=BLOCKS[model]*len(st.allowed)))
                routes[arm+mode]=eng.pool.builds
                print("complete",model,method,arm,mode,flush=True)
        eng.pool.entries.clear();del eng;torch.cuda.empty_cache()
    np.savez_compressed(out/"actions.npz",**actions)
    save(out/"samples.json",samples);save(out/"capture.json",routes);save(out/"block-hooks.json",hooks)
    if method=="flashpaddedmix" and block==2:
        storage=[]
        for ix,vv in enumerate(views):
            bank=next(iter(vv.values())).bank
            if info["declared_banks"][ix]["padded_fragment"]:
                storage.append(dict(bank=ix,by_workspace=[dict(rows=t,stream=s,bytes=sum(v.nbytes for v in pair if v is not None))
                    for (t,s),pair in bank.workspaces.items()]))
        save(out/"padding-workspaces.json",dict(scope="after timed eager and Graph, before profiling",banks=storage))
    if views and block==1:
        observed,kernels=physical(views,info,model,method,core,inputs,calls,st,arms,fold,quant)
        save(out/"device-widths.json",observed);save(out/"kernel-paths.json",kernels)
    if block==2:
        policies=["off","full"] if method.endswith("mix") else ["off"]
        modes=("eager","graph") if method=="native" or method.endswith("mix") else ("graph",)
        for arm in policies:
            st.arm(arm)
            eng=shared_engine(core,model,st,arm,fold,quant)
            for mode in modes:
                with attached(eng,model,mode,quant):
                    one(0,-3);one(0,-3);torch.cuda.synchronize()
                    with stage_annotations(eng,core,model,mode,quant):
                        profile_query(out,arm,mode,model,method,lambda:one(0,-3),info.get("ported_banks",0))
            eng.pool.entries.clear();del eng;torch.cuda.empty_cache()
    save(out/"status.json",dict(status="PASS",model=model,method=method,block=block,steps=steps,arms=arms,
         inputs=len(inputs),samples=len(samples),core=type(core).__name__,torch=torch.__version__,gpu=torch.cuda.get_device_name(),
         controller="greedy same-width real adjacent residual; crosswidth stress uses fixed odd steps"))


if __name__=="__main__":
    model,method,block,out=sys.argv[1:]
    run(model,method,int(block),Path(out))

import os
"""Isolated real full-query graph and exact execution-state ablation."""
import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
import inspect
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from pipeline_opt import PiPipeline, StepState, ROOT, R1
from groot_fold import GrootStepState
from groot_layout import GeometryState

WORKSPACE_STUDY_PARENT = Path(__file__).resolve().parents[2]
WORKSPACE_GROUPED_LAYOUT = WORKSPACE_STUDY_PARENT.parent.name in {'experiments', 'archive'}
WORKSPACE_CODE_ROOT = WORKSPACE_STUDY_PARENT.parents[1] if WORKSPACE_GROUPED_LAYOUT else WORKSPACE_STUDY_PARENT
WORKSPACE_EARLY_ROOT = WORKSPACE_CODE_ROOT / "archive/early-experiments" if WORKSPACE_GROUPED_LAYOUT else WORKSPACE_CODE_ROOT

R2=WORKSPACE_EARLY_ROOT/"vla_sliceaware_v2_20261126"
OLD=Path(os.environ["VLA_FULL_POLICY_WORKSPACE"])/"dependencies/mobiquant-vla"
GPT=WORKSPACE_EARLY_ROOT/"vla_gptq_validation_20261125"


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(value,indent=2,allow_nan=False));tmp.replace(path)


def load(model):
    if model=="pi05":
        sys.path.insert(0,str(GPT/"pi05"))
        from base import load,obs,noise,split
        core,proc,_=load()
        def prepare(r):
            values=obs(r);nz=noise(r)
            def call():
                return core.predict_action_chunk(proc.preprocess(values),noise=nz).detach().cpu().float().numpy().copy()
            return r,call
        test=[prepare(r) for r in sorted(split("test"),key=lambda r:(r["task"],r["query_id"]))]
        cal={}
        for r in split("calibration"):cal.setdefault(r["episode_id"],r)
        keys=list(dict.fromkeys(sorted(cal, key=lambda k:(k.split("-")[-1],k))))
        good=[prepare(cal[k]) for k in (keys[0],next(k for k in keys if k.split("-")[-1]!=keys[0].split("-")[-1]))]
        return core,test,[(r["episode_id"],call) for r,call in good]
    from fixtures import load_model,flatten
    core,test=load_model("groot")
    sys.path.insert(0,str(GPT/"calibration"))
    from inputs import iter_observations
    # The attached policy belongs to the measured model. The test fixture's
    # callable closes over the same underlying get_action through factory_groot.
    inner=inspect.getclosurevars(test[0][3]).globals.get("run")
    if inner is None:inner=inspect.getclosurevars(test[0][3]).nonlocals.get("run")
    container=inspect.getclosurevars(inner).nonlocals
    policy=container["policy"]
    good={}
    for row,observation in iter_observations("groot",GPT/"calibration"):
        key=row["id"];episode=key.rsplit("-f",1)[0]
        if episode not in good:
            def call(o=observation):
                torch.manual_seed(34010)
                return flatten(policy.get_action(o)[0])
            good[episode]=call
        if len(good)==2:break
    return core,[(r[0],lambda fn=r[-1]:flatten(fn()).copy()) for r in test],list(good.items())


def binding(model,policy,method):
    sys.path.insert(0,str(R2/"campaign"))
    from bind import Bind
    from fixtures import PREV
    from controller import Controller
    schedule=[4]*(4 if model=="groot" else 10)
    controller=Controller(model,schedule,"none",0.,0)
    if method=="native":return controller,dict(method=method)
    inventory=json.loads((PREV/"anyprecision/evidence"/model/"inventory.json").read_bytes())["layers"]
    install=Bind(method,4)
    return controller,install(policy,model,controller,inventory)


@contextmanager
def execution(model,policy,controller,arm,mode,fold):
    if model=="pi05":
        engine=PiPipeline(policy,arm,fold if arm in ("folded","single_folded","fused","fused_euler","fused_all") else None)
        with engine.installed(mode):yield engine
        return
    from runtime import Runtime
    runtime=Runtime(policy,model,controller)
    runtime.geometry=GeometryState(policy) if arm=="layout" else None
    if arm=="folded":
        call=runtime.pool.call
        def by_step(label,*args,**kwargs):
            if isinstance(label,tuple) and label[0]=="ae":label=(label,controller.current)
            return call(label,*args,**kwargs)
        runtime.pool.call=by_step
    with ExitStack() as stack:
        if runtime.geometry is not None:stack.enter_context(runtime.geometry.installed())
        stack.enter_context(runtime.attached())
        stack.enter_context(runtime.execution(mode))
        if arm=="folded":stack.enter_context(fold.installed(controller))
        yield runtime


@torch.inference_mode()
def run(args):
    sys.path.insert(0,str(R1/"frozen_reuse_v2"))
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    core,queries,cal=load(args.model)
    st,install=binding(args.model,core,args.method)
    if not args.no_shell:
        sys.path.insert(0,str(R2/"eager"))
        from model_shell import install_shell
        install["shell"]=install_shell(core,args.model,"cpp_fused" if args.model=="pi05" else "all")
    folder=ROOT/"evidence/pipeline"/args.model/args.method/f"block-{args.block}"
    if folder.exists():raise FileExistsError(folder)
    folder.mkdir(parents=True)
    write(folder/"inputs.json",[meta for meta,_ in queries])
    write(folder/"installation.json",install)
    arms=("stage","single","single_mask","folded","single_folded","language","fused","fused_euler","fused_all") if args.model=="pi05" else ("stage","layout","folded")
    if args.block==2:arms=arms[::-1]
    if args.arms:arms=tuple(a for a in arms if a in args.arms)
    fold=None
    if set(arms)&{"folded","single_folded","fused","fused_euler","fused_all"}:
        fold=StepState(core,10) if args.model=="pi05" else GrootStepState(core)
        started=time.perf_counter()
        try:fold.qualify(cal)
        except ValueError as ex:
            if "bitwise invariant" not in str(ex):raise
            write(folder/"folding.json",dict(status="REJECTED",reason=str(ex)))
            arms=tuple(a for a in arms if a not in ("folded","single_folded","fused","fused_euler","fused_all"))
        else:
            setup=fold.record_summary()
            setup.update(status="PASS",seconds=time.perf_counter()-started)
            write(folder/"folding.json",setup)
    if set(arms)&{"fused_euler","fused_all"}:
        from euler import verify
        write(folder/"euler-check.json",dict(status="PASS",bitwise_cases=verify()))
    actions={};measurements=[];graphs={};stats={};routes={};cold_stream=[]
    for arm in arms:
        for mode in (("graph","eager") if args.block==1 else ("eager","graph")):
            with execution(args.model,core,st,arm,mode,fold) as engine:
                def one(i):
                    meta,call=queries[i]
                    if args.model=="groot":
                        st.clear();st.begin(i,meta,(),[])
                    y=call()
                    if args.model=="groot":st.commit()
                    return y
                for i in range(len(queries)):one(i)
                torch.cuda.synchronize()
                expected=len(engine.pool.builds)
                before=sum(engine.pool.replays.values())
                cache=engine.lang if args.model=="pi05" else engine.geometry
                lang=(cache.hits,cache.misses) if cache is not None else (0,0)
                for rep in range(args.reps):
                    for i in range(len(queries)):
                        torch.cuda.synchronize();start=time.perf_counter_ns()
                        y=one(i)
                        torch.cuda.synchronize();ms=(time.perf_counter_ns()-start)/1e6
                        if not np.isfinite(y).all():raise ValueError((i,"nonfinite full action array"))
                        if len(engine.pool.builds)!=expected:raise ValueError(("Unexpected capture in measured query",i))
                        tag=f"{arm}_{mode}_{rep}_{i}";actions[tag]=y
                        measurements.append(dict(arm=arm,mode=mode,index=i,rep=rep,ms=ms,action=tag))
                stats[arm,mode]=dict(arm=arm,mode=mode,replays=sum(engine.pool.replays.values())-before,
                       cache_domain="language_embedding" if args.model=="pi05" else "visual_geometry",
                       cache_hits=cache.hits-lang[0] if cache is not None else 0,
                       cache_misses=cache.misses-lang[1] if cache is not None else 0)
                if cache is not None:
                    # Keep graph captures warm and start a fresh cache for
                    # consecutive observations in each independent episode.
                    for i in range(len(queries)):
                        if i%3==0:(cache.values if args.model=="pi05" else cache.records).clear()
                        h0,m0=cache.hits,cache.misses
                        torch.cuda.synchronize();start=time.perf_counter_ns()
                        one(i)
                        torch.cuda.synchronize();ms=(time.perf_counter_ns()-start)/1e6
                        cold_stream.append(dict(arm=arm,mode=mode,index=i,ms=ms,hits=cache.hits-h0,misses=cache.misses-m0))
                graphs[arm+"-"+mode]=engine.pool.builds
                if arm=="fused_all":routes[mode]=engine.stack_proof
                if args.block==1 and mode=="graph" and arm in ("stage","layout","folded","fused","fused_euler","fused_all"):
                    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as trace:
                        one(0);torch.cuda.synchronize()
                    trace.export_chrome_trace(str(folder/f"{arm}-graph-trace.json.gz"))
            engine.pool.entries.clear()
            del engine
            torch.cuda.empty_cache()
            print(args.model,args.method,arm,mode,"complete",flush=True)
    np.savez_compressed(folder/"actions.npz",**actions)
    write(folder/"graphs.json",graphs);write(folder/"samples.json",measurements);write(folder/"hits.json",list(stats.values()))
    write(folder/"cold-stream.json",cold_stream)
    if routes:
        write(folder/"stack-routes.json",routes)
        audit={}
        for mode in ("eager","graph"):
            with execution(args.model,core,st,"fused_all",mode,fold) as engine:
                engine.audit_blocks=True
                queries[0][1]()
                audit[mode]=engine.block_audits
            engine.pool.entries.clear();del engine
        if not audit["eager"] or not any(r["captured"] for r in audit["graph"]):
            raise ValueError("No physical eager/Graph audit")
        write(folder/"physical-block-audit.json",audit)
    write(folder/"status.json",dict(status="PASS",model=args.model,method=args.method,block=args.block,arms=list(arms),
                                     quantized_steps=st.depths,action_shape=list(next(iter(actions.values())).shape)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("model",choices=("groot","pi05"));p.add_argument("--method",choices=("combined","native","stockhost"),default="combined")
    p.add_argument("--block",type=int,default=1);p.add_argument("--reps",type=int,default=3);p.add_argument("--arms",nargs="+")
    p.add_argument("--no-shell",action="store_true")
    run(p.parse_args())

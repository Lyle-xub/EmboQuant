"""Time consecutive queries with and without both forms of residual reuse."""
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"campaign"))
from support import init, save, DEPTHS, BLOCKS
from run import attached, load_workload, qualify_pi
from install_policy import install
from combined import make_controller, pi_pipeline


def observation_data(model):
    from fixtures import ROOT as frozen, OLD, GPT, FRAMES
    if model=="groot":
        for frame in FRAMES:
            with np.load(OLD/f"models_native/assets/droid_episode1_frame{frame}.npz") as ar:
                yield tuple(ar[k][-1].copy() for k in ("wrist_left","exterior_1_left")),ar["state"].copy()
    elif model=="cogact":
        path=Path(os.environ["VLA_FULL_POLICY_WORKSPACE"])/'archive/early-experiments/vla_sliceaware_20261126/fixtures/fractal'
        for item in json.loads((path/"manifest.json").read_bytes())["rows"]:
            with np.load(path/item["file"]) as ar:yield (ar["image"].copy(),),ar["state"].copy()
    else:
        from base import obs,split
        for row in sorted(split("test"),key=lambda r:(r["task"],r["query_id"])):
            live=obs(row)
            yield tuple(np.asarray(live[k]) for k in ("front","wrist")),np.asarray(live["state"])


@torch.inference_mode()
def run(model,method,out):
    if method.startswith("stock"):
        os.environ.pop("CXX",None)
    inventory=init(model)
    from runtime import Runtime
    from model_shell import install_shell
    from groot_layout import GeometryState
    from flash_rt.core.interop_graph import use_flashrt_graphs
    torch.set_num_threads(4);torch.manual_seed(8721)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    core,meta,calls,cal=load_workload(model)
    pixels=list(observation_data(model))
    assert len(meta)==len(pixels)==9
    st=make_controller(model,DEPTHS[model])
    info,views=install(core,model,method,st,inventory)
    if model in ("groot","pi05"):install_shell(core,model,"all" if model=="groot" else "cpp_fused")
    fold=None
    if model=="pi05":
        fold,proof=qualify_pi(core,st,cal,views,info)
        save(out/"time-table.json",proof)
    samples=[];actions={};traces=[];stages={}
    ctx=use_flashrt_graphs(model=model) if method.startswith("flash") else nullcontext(None)
    with ctx as graph_stats:
        conditions=(["gemm_only"] if model!="pi05" and method.startswith("flash") else [])+["off","combined"]
        for arm in conditions:
            if method.startswith("flash") and model!="pi05" and arm=="off":
                from flash_rt.models.cogact.slice_dit import install_policy_stages
                stages=install_policy_stages(core,model)
            for mode in ("graph","eager"):
                st.arm(arm=="combined")
                eng=pi_pipeline(core,st,fold) if model=="pi05" else Runtime(core,model,st)
                if model=="groot":eng.geometry=GeometryState(core)
                def one(i,rep):
                    st.begin(rep,meta[i],*pixels[i])
                    y=calls[i]()
                    if model!="pi05":
                        if len(st.events)!=len(st.plan):raise RuntimeError("Incomplete residual schedule")
                        st.publish()
                    return y
                with attached(eng,model,mode,True):
                    for i in range(9):one(i,-1)
                    ngraphs=len(eng.pool.builds)
                    for rep in range(2):
                        for i in range(9):
                            torch.cuda.synchronize()
                            start=time.perf_counter_ns()
                            y=one(i,rep)
                            torch.cuda.synchronize()
                            ms=(time.perf_counter_ns()-start)/1e6
                            if len(eng.pool.builds)!=ngraphs or not np.isfinite(y).all():raise ValueError("Untimed warmup incomplete")
                            key=f"{arm}-{mode}-{rep}-{i}"
                            actions[key]=y
                            samples.append(dict(arm=arm,mode=mode,rep=rep,index=i,action=key,ms=ms,
                                routes=list(st.plan),chunk_distance=st.observation_distance,chunk_gate=st.chunk_ok,
                                skipped_blocks=BLOCKS[model]*sum(r!="compute" for r in st.plan),
                                source_queries={str(n):s[2] for n,s in st.sources.items()}))
                    if mode=="graph":
                        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
                            for i in range(3):one(i,-2);torch.cuda.synchronize()
                        trace=out/f"{arm}-graph.json.gz";prof.export_chrome_trace(str(trace));traces.append(trace.name)
                    print("done",model,method,arm,mode,flush=True)
                eng.pool.entries.clear();del eng;torch.cuda.empty_cache()
    save(out/"samples.json",samples);save(out/"inputs.json",meta)
    np.savez_compressed(out/"actions.npz",**actions)
    save(out/"status.json",dict(status="PASS",model=model,method=method,flashrt_graphs=graph_stats,
         stages=stages,streams=3,observations=9,traces=traces))


if __name__=="__main__":
    model,method=sys.argv[1:];out=ROOT/"evidence/stream"/model/method;out.mkdir(parents=True,exist_ok=True)
    run(model,method,out)

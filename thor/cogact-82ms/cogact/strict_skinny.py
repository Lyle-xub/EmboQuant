"""Qualify cuBLASLt on the four true 34-row W6/W8 CogACT DiT geometries."""
import ctypes as ct
import json
from pathlib import Path
from statistics import median
import sys

import torch


P,I=ct.c_void_p,ct.c_int
SHAPES=((34,2304,768),(34,768,768),(34,3072,768),(34,768,3072))


def library(path):
    lib=ct.CDLL(str(path))
    lib.lt_plan.argtypes=[I,I,I,ct.c_size_t,P,ct.POINTER(P),ct.POINTER(I)]
    lib.lt_run.argtypes=[P,I,P,P,P,P,ct.c_size_t,P]
    lib.lt_destroy.argtypes=[P]
    return lib


class SkinnyLt:
    def __init__(self,lib,shape,workspace,gain,algo=None):
        self.lib,self.shape,self.workspace,self.gain,self.algo=lib,shape,workspace,gain,algo
        self.handle=self.count=None
        handle,count=P(),I()
        rc=lib.lt_plan(*shape,workspace.nbytes,gain.data_ptr(),ct.byref(handle),ct.byref(count))
        if rc==0:
            self.handle,self.count=handle,count.value

    def __call__(self,a,b,y,m,n,k,gain,workspace,size,stream):
        if gain!=self.gain.data_ptr() or self.shape!=(m,n,k):
            raise ValueError("Mismatching skinny FP8 plan or scale")
        return self.lib.lt_run(self.handle,self.algo,a,b,y,self.workspace.data_ptr(),self.workspace.nbytes,stream)

    def close(self):
        if self.handle:
            self.lib.lt_destroy(self.handle)
            self.handle=None


def install(engine,libpath,proof):
    data=json.loads(Path(proof).read_bytes())
    lib=library(libpath)
    workspace=torch.empty(32<<20,device="cuda",dtype=torch.uint8)
    plans=[]
    for row in data["rows"]:
        if row["selected"] is None:
            continue
        shape=tuple(row["shape"])
        plan=SkinnyLt(lib,shape,workspace,engine.alpha,row["selected"])
        if plan.count is None or row["selected"]>=plan.count:
            raise RuntimeError(f"cuBLASLt heuristic no longer reproducible at {shape}")
        engine.gemm_by_shape[shape]=plan
        plans.append(plan)
    return plans


def benchmark(lt,cutlass,out):
    lib=library(lt)
    original=ct.CDLL(str(cutlass)).cogact_qkvo_gemm
    original.argtypes=[P]*3+[I]*3+[P,P,ct.c_size_t,P]
    stream=torch.cuda.Stream()
    results=[]
    with torch.cuda.stream(stream),torch.inference_mode():
        workspace=torch.empty(32<<20,device="cuda",dtype=torch.uint8)
        alpha=torch.tensor([.013671875],device="cuda")
        for m,n,k in SHAPES:
            gen=torch.Generator(device="cuda").manual_seed(n+k)
            a=torch.randn(m,k,device="cuda",dtype=torch.bfloat16,generator=gen).to(torch.float8_e4m3fn)
            b=torch.randn(n,k,device="cuda",dtype=torch.bfloat16,generator=gen).to(torch.float8_e4m3fn)
            shape=(m,n,k)
            reference=torch.empty(m,n,device="cuda",dtype=torch.bfloat16)
            y=torch.empty_like(reference)
            args=(a.data_ptr(),b.data_ptr(),y.data_ptr(),m,n,k,alpha.data_ptr(),workspace.data_ptr(),workspace.nbytes,stream.cuda_stream)
            base_args=(*args[:2],reference.data_ptr(),*args[3:])
            def capture(call):
                if call(): return None
                g=torch.cuda.CUDAGraph()
                with torch.cuda.graph(g,stream=stream):
                    if call(): raise RuntimeError(f"Captured FP8 candidate failed at {shape}")
                g.replay()
                return g
            graphs={-1:capture(lambda:original(*base_args))}
            plan=SkinnyLt(lib,shape,workspace,alpha)
            cases={}
            for algo in range(plan.count or 0):
                plan.algo=algo
                graph=capture(lambda:plan(*args))
                matches=graph is not None and torch.equal(y.view(torch.int16),reference.view(torch.int16))
                cases[algo]=dict(bitwise=matches)
                if matches: graphs[algo]=graph
            samples={key:[] for key in graphs}
            start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            keys=list(graphs)
            for rep in range(24):
                for key in keys[rep%len(keys):]+keys[:rep%len(keys)]:
                    start.record(); graphs[key].replay(); end.record(); end.synchronize()
                    if rep>=6: samples[key].append(start.elapsed_time(end))
            candidates=[(median(t),aidx) for aidx,t in samples.items() if aidx!=-1 and
                        median(t)<.95*median(samples[-1]) and sum(b>c for b,c in zip(samples[-1],t))>=15]
            selected=min(candidates)[1] if candidates else None
            results.append(dict(shape=shape,selected=selected,qualification=cases,samples=samples))
            print(shape,selected,median(samples[-1]),median(samples[selected]) if selected is not None else None,flush=True)
            graphs.clear(); plan.close()
    out.write_text(json.dumps(dict(gpu=torch.cuda.get_device_name(),rows=results,
                                  source="synthetic FP8 data at the exact native action projection sizes"),indent=2))


if __name__=="__main__":
    benchmark(*map(Path,sys.argv[1:4]))

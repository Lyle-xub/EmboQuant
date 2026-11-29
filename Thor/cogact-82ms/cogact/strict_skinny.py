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


def install(engine,libpath,choices):
    lib=library(libpath)
    workspace=torch.empty(32<<20,device="cuda",dtype=torch.uint8)
    plans=[]
    for m,n,k,index in choices:
        shape=(m,n,k)
        plan=SkinnyLt(lib,shape,workspace,engine.alpha,index)
        if plan.count is None or index>=plan.count:
            raise RuntimeError(f"cuBLASLt heuristic no longer reproducible at {shape}")
        engine.gemm_by_shape[shape]=plan
        plans.append(plan)
    return plans

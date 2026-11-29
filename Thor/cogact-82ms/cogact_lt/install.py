"""Opt in to the measured cuBLASLt variant only on the full 287-row O geometry."""
import ctypes as ct
import json
from pathlib import Path
from statistics import median

import torch


class OutputGemm:
    def __init__(self, engine, library, algorithm):
        self.shape=(287,4096,4096)
        self.algo=algorithm
        self.gain=engine.alpha
        self.workspace=torch.empty(32<<20,dtype=torch.uint8,device=self.gain.device)
        p,i=ct.c_void_p,ct.c_int
        self.lib=ct.CDLL(str(library))
        self.lib.lt_plan.argtypes=[i,i,i,ct.c_size_t,p,ct.POINTER(p),ct.POINTER(i)]
        self.lib.lt_run.argtypes=[p,i,p,p,p,p,ct.c_size_t,p]
        self.lib.lt_destroy.argtypes=[p]
        self.handle,count=p(),i()
        rc=self.lib.lt_plan(*self.shape,self.workspace.nbytes,self.gain.data_ptr(),ct.byref(self.handle),ct.byref(count))
        if rc or count.value<=self.algo: raise RuntimeError(f"Unreproducible cuBLASLt heuristic {rc}/{count.value}")
        engine.gemm_by_shape[self.shape]=self

    def __call__(self,a,b,y,m,n,k,gain,workspace,size,stream):
        if (m,n,k)!=self.shape or gain!=self.gain.data_ptr(): raise ValueError("Unexpected Lt shape or gain pointer")
        return self.lib.lt_run(self.handle,self.algo,a,b,y,self.workspace.data_ptr(),self.workspace.nbytes,stream)

    def close(self):
        if self.handle:
            self.lib.lt_destroy(self.handle)
            self.handle=ct.c_void_p()

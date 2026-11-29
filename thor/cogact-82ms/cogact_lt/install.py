"""Opt in to the measured cuBLASLt variant only on the full 287-row O geometry."""
import ctypes as ct
import json
from pathlib import Path
from statistics import median

import torch


class OutputGemm:
    def __init__(self, engine, folder=None):
        root=Path(folder) if folder is not None else Path(__file__).resolve().parent
        measurements=json.loads((root/"timings.json").read_bytes())
        if measurements["gpu"]!=torch.cuda.get_device_name():
            raise ValueError("Target GPU differs from the cuBLASLt measurements")
        self.shape=(287,4096,4096)
        row=next(x for x in measurements["rows"] if tuple(x["shape"])==self.shape)
        ref=row["samples_ms"]["cutlass"]
        eligible=[]
        for case in row["cases"]:
            if case.get("m")!=self.shape[0] or not case.get("finite") or case["max_abs"]!=0:
                continue
            vals=row["samples_ms"][case["label"]]
            if median(vals)<.95*median(ref) and sum(v<r for r,v in zip(ref,vals,strict=True))>=12:
                eligible.append((median(vals),case["algo"]))
        if not eligible: raise ValueError("No eligible unpadded cuBLASLt output projection")
        _,self.algo=min(eligible)
        self.gain=engine.alpha
        self.workspace=torch.empty(32<<20,dtype=torch.uint8,device=self.gain.device)
        p,i=ct.c_void_p,ct.c_int
        self.lib=ct.CDLL(str(root/"lt.so"))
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

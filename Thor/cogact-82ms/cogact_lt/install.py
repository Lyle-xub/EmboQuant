"""Opt in to the measured cuBLASLt variant only on the full 287-row O geometry."""
import torch
from bindings.cogact_api import library as native_library


class OutputGemm:
    def __init__(self, engine, library, algorithm):
        self.shape=(287,4096,4096)
        self.algo=algorithm
        self.gain=engine.alpha
        self.workspace=torch.empty(32<<20,dtype=torch.uint8,device=self.gain.device)
        self.lib = native_library(library, "lt")
        rc, self.handle, count = self.lib.lt_plan(*self.shape, self.workspace.nbytes, self.gain.data_ptr())
        if rc or count <= self.algo:
            self.close()
            raise RuntimeError(f"Unreproducible cuBLASLt heuristic {rc}/{count}")
        engine.gemm_by_shape[self.shape]=self

    def __call__(self,a,b,y,m,n,k,gain,workspace,size,stream):
        if (m,n,k)!=self.shape or gain!=self.gain.data_ptr(): raise ValueError("Unexpected Lt shape or gain pointer")
        return self.lib.lt_run(self.handle,self.algo,a,b,y,self.workspace.data_ptr(),self.workspace.nbytes,stream)

    def close(self):
        if self.handle:
            self.lib.lt_destroy(self.handle)
            self.handle=None

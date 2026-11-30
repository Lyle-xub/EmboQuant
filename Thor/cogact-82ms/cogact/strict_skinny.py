"""Qualify cuBLASLt on the four true 34-row W6/W8 CogACT DiT geometries."""
import torch
from bindings.cogact_api import library


SHAPES=((34,2304,768),(34,768,768),(34,3072,768),(34,768,3072))


class SkinnyLt:
    def __init__(self,lib,shape,workspace,gain,algo=None):
        self.lib,self.shape,self.workspace,self.gain,self.algo=lib,shape,workspace,gain,algo
        self.handle=self.count=None
        rc, handle, count = lib.lt_plan(*shape, workspace.nbytes, gain.data_ptr())
        if rc==0:
            self.handle,self.count=handle,count

    def __call__(self,a,b,y,m,n,k,gain,workspace,size,stream):
        if gain!=self.gain.data_ptr() or self.shape!=(m,n,k):
            raise ValueError("Mismatching skinny FP8 plan or scale")
        return self.lib.lt_run(self.handle,self.algo,a,b,y,self.workspace.data_ptr(),self.workspace.nbytes,stream)

    def close(self):
        if self.handle:
            self.lib.lt_destroy(self.handle)
            self.handle=None


def install(engine,libpath,choices):
    lib=library(libpath, "lt")
    workspace=torch.empty(32<<20,device="cuda",dtype=torch.uint8)
    plans=[]
    for m,n,k,index in choices:
        shape=(m,n,k)
        plan=SkinnyLt(lib,shape,workspace,engine.alpha,index)
        if plan.count is None or index>=plan.count:
            plan.close()
            raise RuntimeError(f"cuBLASLt heuristic no longer reproducible at {shape}")
        engine.gemm_by_shape[shape]=plan
        plans.append(plan)
    return plans

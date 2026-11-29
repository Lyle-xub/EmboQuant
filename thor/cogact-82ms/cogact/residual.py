"""Two-level physical DiT residual reuse with equal live width and computed provenance."""
import ctypes as ct
import hashlib

import numpy as np
import torch


class Residuals:
    def __init__(self,path,legacy=False):
        p=ct.c_void_p
        i=ct.c_int
        self.switch=ct.CDLL(str(path)).cogact_residual_switch
        self.switch.argtypes=[p,p,i,p,p,p,i,p,p,p,p,p,p,p,i,i,ct.POINTER(p)]
        self.switch.restype=i
        self.tags=torch.zeros(10,device="cuda",dtype=torch.int32)
        self.kinds=torch.zeros_like(self.tags)
        self.sources=torch.zeros_like(self.tags)
        self.cross=torch.zeros_like(self.tags[:1])
        self.previous=None
        self.cache={}
        self.legacy=legacy
        self.storage=None
        self.before=self.published=self.consumed=None

    def prepare(self,x):
        if self.published is None:
            if torch.cuda.is_current_stream_capturing():
                raise ValueError("Long-lived residuals must be allocated during real eager warmup")
            shape=(10,*x.shape)
            self.published=torch.zeros(shape,dtype=x.dtype,device=x.device)
            self.consumed=torch.zeros_like(self.published)
            self.before=torch.zeros_like(self.published)
            if not self.legacy:
                self.storage=torch.zeros_like(self.published)
                self.cache=dict(enumerate(self.storage.unbind(0)))
        if self.published.shape[1:]!=x.shape or self.published.dtype!=x.dtype:
            raise ValueError("Changing a persistent residual's geometry")

    def prefix_finished(self):
        if self.storage is not None:
            self.before.copy_(self.storage)

    def byte_receipt(self):
        def hashes(t):
            values=t.detach().contiguous().view(torch.uint8).cpu().numpy()
            return [hashlib.sha256(memoryview(v).cast("B")).hexdigest() for v in values]
        return dict(computed_at_publication=hashes(self.published),consumed_in_hit_branch=hashes(self.consumed),
                    after_next_prefix=hashes(self.before) if self.storage is not None else None,
                    live_cache_after_query=hashes(torch.stack([self.cache[s] for s in range(10)])),
                    kinds=self.kinds.cpu().tolist(),sources=self.sources.cpu().tolist())

    def observe(self,q):
        image=q.front[::12,::16,:3].astype(np.float32)/255.
        previous=self.previous
        eligible=False
        if (previous is not None and not q.sequence_start and previous[0]==q.sequence
                and previous[1]+1==q.frame and previous[2]==q.instruction):
            eligible=(np.abs(previous[3]-image).mean()<=.10 and np.abs(previous[4]-q.state).max()<=.35)
        self.previous=(q.sequence,q.frame,q.instruction,image,q.state)
        self.cross.fill_(int(eligible))

    def capture(self,route,step,x,bits,adjacent,run):
        graph=route.builder
        name=f"denoise.{step}"
        slot=graph.slot(name,bits)
        if slot!=83+step:
            raise ValueError("Unexpected 5090 action slot")
        value=x.bfloat16().contiguous()
        graph.stop_parent()
        children=(ct.c_void_p*(4 if route.strict else 3))()
        code=self.switch(graph.handle,value.data_ptr(),value.numel(),graph.weights.data_ptr(),
                         graph.scale.data_ptr(),graph.bias.data_ptr(),slot,graph.desired.data_ptr(),
                         graph.features.data_ptr(),graph.forced[slot].data_ptr(),self.cross.data_ptr(),
                         self.tags.data_ptr(),self.kinds.data_ptr(),self.sources.data_ptr(),int(adjacent),int(route.strict),children)
        if code:
            raise RuntimeError(f"CogACT device residual switch CUDA error {code}")
        # Each action step has a separate residual for the previous eligible
        # request. Its producer overwrites the value only on the compute branch.
        if self.legacy and step not in self.cache:
            self.cache[step]=torch.empty_like(x)
        result=torch.empty_like(x)
        for branch,child in enumerate(children):
            how=max(0,branch-1) if route.strict else branch
            graph.api("ir_branch_start",graph.raw,child)
            try:
                if how==0:
                    if route.strict:
                        route.action_family="nvfp4" if branch==0 else "e4m3"
                    try:
                        computed=run()
                    finally:
                        route.action_family=None
                    self.cache[step].copy_(computed-x)
                    self.published[step].copy_(self.cache[step])
                    result.copy_(computed)
                    if route.strict:
                        first=route.native_marks[2 if branch==0 else 0,slot,0]
                    else:
                        first=(route.native_marks[2,slot,0] if route.native_marks is not None and "-action4" in route.mode
                               else route.receipts[slot,0])
                    graph.executed[slot].copy_(first)
                else:
                    source=self.cache[step-1] if how==1 and step else self.cache[step]
                    self.consumed[step].copy_(source)
                    result.copy_(x+source)
                    graph.executed[slot].copy_(self.sources[step])
                    route.receipts[slot].fill_(-1)
            finally:
                graph.api("ir_branch_stop",graph.raw)
        graph.branches.append(dict(slot=name,compute_or_reuse=["compute","adjacent-step","previous-query"],
                                   same_actual_width_required=True,source_must_be_computed=True))
        graph.start_parent()
        return result

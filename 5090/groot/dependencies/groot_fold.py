"""Exact hoisting of GR00T's fixed step-dependent DiT modulation."""
from contextlib import contextmanager,ExitStack
import inspect
from unittest.mock import patch

import torch

from pipeline_opt import fingerprint, replace_forward, signature


class GrootStepState:
    def __init__(self,core):
        self.head=core.action_head
        self.owner=self.head.model
        self.step_count=self.head.num_inference_timesteps
        if self.step_count!=4:raise ValueError("Expected the fixed four-step GR00T checkpoint")
        norms=[(f"block-{i}",b.norm1) for i,b in enumerate(self.owner.transformer_blocks)
               if type(b.norm1).__name__=="AdaLayerNorm"]
        if len(norms)!=32:raise ValueError(("Unexpected adaptive norms",len(norms)))
        self.mods=[(name,m.linear) for name,m in norms]+[("output",self.owner.proj_out_1)]
        self.norms=norms
        self.encoder=self.owner.timestep_encoder
        source=inspect.getsource(self.owner.forward)
        if "temb = self.timestep_encoder(timestep)" not in source or "self.proj_out_1(F.silu(conditioning))" not in source:
            raise ValueError("The timestep dependency changed")
        self.records={}
        self.checked=[]

    @contextmanager
    def record(self):
        data={}
        tag=-1
        with ExitStack() as stack:
            function=self.owner.forward
            def step(*a,**k):
                nonlocal tag
                tag+=1
                return function(*a,**k)
            stack.enter_context(patch.object(self.owner,"forward",step))
            for name,module in [("time",self.encoder),*self.mods]:
                old=module.forward
                def observe(x,_name=name,_old=old):
                    out=_old(x)
                    key=(tag,_name)
                    if key in data:raise ValueError(("Duplicate time projection",key))
                    data[key]=(x.detach().clone(),out.detach().clone())
                    return out
                stack.enter_context(replace_forward(module,observe))
            yield data
        if tag+1!=self.step_count or len(data)!=self.step_count*(1+len(self.mods)):
            raise ValueError(("Unexpected true GR00T modulation calls",tag+1,len(data)))

    def qualify(self,queries):
        for label,call in queries:
            with self.record() as data:call()
            if self.records:
                for key,pair in data.items():
                    if not all(torch.equal(a,b) for a,b in zip(pair,self.records[key])):
                        details=[(tuple(a.shape),str(a.dtype),float((a.float()-b.float()).abs().max()),
                                  fingerprint(a),fingerprint(b)) for a,b in zip(pair,self.records[key])]
                        raise ValueError(("GR00T condition not bitwise invariant",label,key,details))
            else:self.records=data
            self.checked.append(label)
        if len(self.checked)<2:raise ValueError("Two independent observations required")
        self.contract={k:signature(v[0]) for k,v in self.records.items()}
        self.records={k:v[1] for k,v in self.records.items()}

    @contextmanager
    def installed(self,controller):
        if not self.records:raise RuntimeError("Unverified timestep table")
        with ExitStack() as stack:
            def lookup(name,x):
                key=(controller.current,name)
                if signature(x)!=self.contract[key]:raise ValueError(("GR00T timestep input changed",key))
                return self.records[key]
            def time(x):return lookup("time",x)
            stack.enter_context(patch.object(self.encoder,"forward",time))
            for name,norm in self.norms:
                def forward(x,temb=None,_name=name,_norm=norm):
                    # The validation checked linear(silu(temb)) byte-for-byte.
                    scale,shift=self.records[controller.current,_name].chunk(2,dim=1)
                    return _norm.norm(x)*(1+scale[:,None])+shift[:,None]
                stack.enter_context(patch.object(norm,"forward",forward))
            def output(x):return lookup("output",x)
            stack.enter_context(replace_forward(self.owner.proj_out_1,output))
            yield

    def record_summary(self):
        return dict(steps=self.step_count,projections=len(self.mods),checks=self.checked,
                    modulation_calls_removed=len(self.mods)*self.step_count,
                    bytes=sum(t.nbytes for t in self.records.values()),
                    table_sha256={f"{step}:{name}":fingerprint(v) for (step,name),v in self.records.items()})

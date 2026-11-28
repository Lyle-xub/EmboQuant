"""A causal same-step chunk bank and a one-step, within-query feature residual."""
from dataclasses import dataclass
import math
import numpy as np
import torch


@dataclass
class Entry:
    residual:torch.Tensor
    bits:int
    step:int
    probe:torch.Tensor|None
    sequence:str
    query:int
    frame:int
    rep:int
    signature:tuple


def probe(x):
    v=x.detach().reshape(-1)
    return v[::max(1,math.ceil(v.numel()/192))].float()


def drift(a,b):
    return float(((a-b).abs().mean()/b.abs().mean().clamp_min(1e-8)).item())


class Controller:
    def __init__(self,model,depths,mode,threshold,tail_start):
        if mode not in ("none","chunk","step","both","calibration"):raise ValueError(mode)
        self.model=model;self.depths=tuple(depths);self.mode=mode;self.threshold=float(threshold);self.tail_start=int(tail_start)
        self.chunk_enabled=mode in ("chunk","both")
        self.step_enabled=mode in ("step","both","calibration")
        self.chunk_eligible=range(2 if model=="groot" else 6)
        self.step_eligible=range(1,min(len(self.depths)-1,math.ceil(.6*len(self.depths))+1))
        self.key=None;self.bank={};self.last_obs=None;self.last_frame=None
        self.category_ids=None;self.category_tensor=None;self.current=-1
        self.pending=None

    @property
    def step(self):return self.current

    @property
    def bits(self):return self.depths[max(0,self.current)]

    def clear(self):
        self.key=None;self.bank={};self.last_obs=None;self.last_frame=None
        self.pending=None;self.previous=None;self.category_ids=None;self.category_tensor=None

    def begin(self,rep,meta,images,condition):
        if self.pending is not None:raise RuntimeError("Overlapping policy queries")
        key=(rep,meta["sequence"],meta["instruction"],meta.get("embodiment"))
        self.current=-1;self.previous=None;self.pending={};self.events=[]
        self.category_ids=None;self.category_tensor=None
        self.chunk_ok=False;self.observation_distance=None;self.current_obs=None
        self.meta=meta
        self.rep=rep
        contiguous=(key==self.key and self.last_frame is not None and self.last_frame+meta["stride"]==meta["frame"]
                    and self.last_query+1==meta["query"])
        if not contiguous:self.bank={};self.last_obs=None
        self.key=key;self.last_frame=meta["frame"];self.last_query=meta["query"]
        if self.chunk_enabled:
            size={"groot":(18,24),"cogact":(12,16),"pi05":(24,24)}[self.model]
            features=np.concatenate([np.asarray(im)[::size[0],::size[1],:3].reshape(-1) for im in images]).astype("float32")/255.
            condition=np.asarray(condition,dtype=np.float32)
            self.current_obs=(features,condition)
            if contiguous and self.last_obs is not None and all(x.shape==y.shape for x,y in zip(self.current_obs,self.last_obs)):
                im=float(np.abs(features-self.last_obs[0]).mean());st=float(np.abs(condition-self.last_obs[1]).max())
                self.observation_distance=[im,st];self.chunk_ok=im<=.10 and st<=.35

    def next_step(self):
        self.current+=1
        if self.current>=len(self.depths):raise RuntimeError("Denoising exceeded frozen schedule")

    def decide(self,x):
        n=self.current;bits=self.bits
        if self.pending is None or n!=len(self.events):raise RuntimeError(("Out-of-order physical step",n))
        action="compute";source=None;tested=False;distance=None
        self.signature=(tuple(x.shape),x.dtype,x.device,torch.is_autocast_enabled(),torch.get_autocast_dtype("cuda"),self.meta.get("embodiment"))
        def compatible(e):
            return e is not None and e.bits==bits and e.signature==self.signature and e.sequence==self.meta["sequence"] and e.rep==self.rep
        entry=self.bank.get(n)
        if self.chunk_enabled and self.chunk_ok and n in self.chunk_eligible and compatible(entry) and entry.query==self.meta["query"]-1:
            action="chunk";source=entry
        prior=self.previous
        candidate=self.step_enabled and n in self.step_eligible and compatible(prior) and prior.step==n-1 and prior.query==self.meta["query"]
        current_probe=probe(x) if self.step_enabled and (candidate or n+1 in self.step_eligible) else None
        if not source and candidate and current_probe is not None and prior.probe is not None and current_probe.shape==prior.probe.shape:
            tested=True;distance=drift(current_probe,prior.probe)
            if self.mode!="calibration" and np.isfinite(distance) and distance<=self.threshold:
                action="step";source=prior
        e=dict(step=n,bits=bits,route=action,step_test=tested,drift=distance,chunk_gate=self.chunk_ok,
               chunk_candidate=bool(self.chunk_enabled and n in self.chunk_eligible and self.chunk_ok and entry),
               chunk_observation_diff=self.observation_distance,
               source_step=source.step if source else None,source_bits=source.bits if source else None,
               source_query=source.query if source else None,source_frame=source.frame if source else None,
               source_sequence=source.sequence if source else None,source_rep=source.rep if source else None,
               cached_shape=list(source.residual.shape) if source else None,cached_dtype=str(source.residual.dtype) if source else None,
               cached_device=str(source.residual.device) if source else None)
        self.events.append(e)
        if action!="compute":self.previous=None
        return action,source.residual if source else None,current_probe

    def store(self,chunk_delta,step_delta,xprobe):
        if self.events[-1]["route"]!="compute":raise RuntimeError("Approximate output cannot be published to cache")
        if self.chunk_enabled and self.current in self.chunk_eligible:
            self.pending[self.current]=Entry(chunk_delta.detach().clone(),self.bits,self.current,None,
                self.meta["sequence"],self.meta["query"],self.meta["frame"],self.rep,self.signature)
        if self.step_enabled and self.current+1 in self.step_eligible:
            self.previous=Entry(step_delta.detach().clone(),self.bits,self.current,xprobe.detach().clone(),
                self.meta["sequence"],self.meta["query"],self.meta["frame"],self.rep,self.signature)
        else:self.previous=None

    def commit(self):
        if self.pending is None or len(self.events)!=len(self.depths):
            self.clear()
            raise RuntimeError("Incomplete policy query")
        self.bank,self.pending=self.pending,None
        self.last_obs=self.current_obs;self.previous=None

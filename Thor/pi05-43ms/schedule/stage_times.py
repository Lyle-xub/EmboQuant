from contextlib import contextmanager
import ctypes as ct
import json,os,sys
from pathlib import Path
from unittest.mock import patch
import torch

class StageEvents:
    def __init__(self):
        self.lib=ct.CDLL("libcudart.so")
        self.ev={}
        self.count={}
        self.anchor=self.event()
        for phase in ("vision","prefix","action"):
            self.ev[phase]=self.event(),self.event()
    def event(self):
        ev=ct.c_void_p()
        self.check(self.lib.cudaEventCreateWithFlags(ct.byref(ev),0))
        return ev
    @staticmethod
    def check(code):
        if code: raise ValueError(f"CUDA timing call returned {code}")
    def mark(self,phase,point,s):
        target=ct.c_void_p(s)
        capturing=ct.c_int()
        self.check(self.lib.cudaStreamIsCapturing(target,ct.byref(capturing)))
        if capturing.value!=1:
            return False
        self.check(self.lib.cudaEventRecordWithFlags(self.ev[phase][point],target,1))
        self.count[phase,point]=self.count.get((phase,point),0)+1
        return True
    def forward(self,phase,fn):
        def apply(*args,**kwargs):
            s=kwargs.get("stream",0)
            self.mark(phase,0,s)
            r=fn(*args,**kwargs)
            self.mark(phase,1,s)
            return r
        return apply
    @contextmanager
    def wrap(self,frontend,routed=False):
        import flash_rt.frontends.torch.pi05_thor as m
        in_capture=False
        patch_image=frontend._patch_embed_ops
        project=frontend._postln_project_ops
        def before(s,*,uint8_input=False):
            nonlocal in_capture
            if uint8_input:
                in_capture=self.mark("vision",0,s)
            return patch_image(s,uint8_input=uint8_input)
        def after(s):
            nonlocal in_capture
            result=project(s)
            if in_capture:
                assert self.mark("vision",1,s)
                in_capture=False
            return result
        if routed:
            import native_router as n
            old=n.route_wrap
            def decorate(fn,phase,visit):
                fast=old(fn,phase,visit)
                return self.forward(phase,fast) if phase in ("prefix","action") else fast
            instrument=patch.object(n,"route_wrap",decorate)
        else:
            instrument=patch.multiple(m,encoder_forward=self.forward("prefix",m.encoder_forward),
                                       decoder_forward=self.forward("action",m.decoder_forward))
        with patch.object(frontend,"_patch_embed_ops",before),patch.object(frontend,"_postln_project_ops",after),instrument:
            yield
    def start(self):
        self.check(self.lib.cudaEventRecord(self.anchor,ct.c_void_p()))
        self.check(self.lib.cudaEventSynchronize(self.anchor))
    def elapsed(self,first,last):
        value=ct.c_float()
        self.check(self.lib.cudaEventElapsedTime(ct.byref(value),first,last))
        return float(value.value)
    def values(self):
        val={}
        for phase,(s,e) in self.ev.items():
            assert self.elapsed(self.anchor,s)>=0,"old event"
            val[phase+"_ms"]=self.elapsed(s,e)
            assert val[phase+"_ms"]>0
        val["vision_to_prefix_ms"]=self.elapsed(self.ev["vision"][1],self.ev["prefix"][0])
        val["prefix_to_action_ms"]=self.elapsed(self.ev["prefix"][1],self.ev["action"][0])
        return val


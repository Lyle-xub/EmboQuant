from contextlib import contextmanager
from unittest.mock import patch
import torch

class StageEvents:
    def __init__(self):
        self.ev={}
        self.count={}
        self.anchor=torch.cuda.Event(enable_timing=True)
        for phase in ("vision","prefix","action"):
            self.ev[phase] = tuple(torch.cuda.Event(enable_timing=True, external=True) for _ in range(2))

    def mark(self,phase,point,s):
        current = torch.cuda.current_stream()
        if s != current.cuda_stream or not torch.cuda.is_current_stream_capturing():
            return False
        self.ev[phase][point].record(current)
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
        self.anchor.record(torch.cuda.default_stream())
        self.anchor.synchronize()
    def values(self):
        val={}
        for phase,(s,e) in self.ev.items():
            assert self.anchor.elapsed_time(s)>=0,"old event"
            val[phase+"_ms"]=s.elapsed_time(e)
            assert val[phase+"_ms"]>0
        val["vision_to_prefix_ms"]=self.ev["vision"][1].elapsed_time(self.ev["prefix"][0])
        val["prefix_to_action_ms"]=self.ev["prefix"][1].elapsed_time(self.ev["action"][0])
        return val


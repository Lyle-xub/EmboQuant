"""Conditional traversal of the actual AE blocks. Approximate queries never fill either bank."""
from collections import Counter
from contextlib import ExitStack,contextmanager
import math
from unittest.mock import patch
import torch
from torch import nn
from graphs import Graphs,gr_backbone,pi_sampler


class SpanList(nn.ModuleList):
    def __init__(self,original,engine):
        super().__init__(list(original))
        object.__setattr__(self,"engine",engine)

    def __iter__(self):
        modules=list(self._modules.values())
        if not self.engine.inside or self.engine.route=="compute":return iter(modules)
        start=self.engine.cache.tail_start if self.engine.route=="step" else 0
        return iter((*modules[:start],self.engine.replace))


class Runtime:
    def __init__(self,core,model,cache):
        self.core=core;self.model=model;self.cache=cache;self.pool=Graphs()
        self.inside=False;self.route="compute";self.source=None;self.mode="eager";self.calibration=None
        if model=="groot":
            self.owner=core.action_head.model;self.attr="transformer_blocks";self.denoiser=self.owner;self.entry="forward"
        elif model=="cogact":
            self.owner=core.action_model.net;self.attr="blocks";self.denoiser=self.owner;self.entry="forward"
        else:
            self.owner=core.model;self.attr="layers";self.denoiser=core.model;self.entry="denoise_step"
        self.blocks=list(getattr(self.owner,self.attr))
        if not 0<=cache.tail_start<len(self.blocks):raise ValueError(cache.tail_start)
        self.seen=Counter();self.cog_targets=None

    def hidden(self,value):return value[1] if self.model=="pi05" else value

    def replace(self,x,*args,**kwargs):
        h=self.hidden(x)
        if self.source is None or (h.shape,h.dtype,h.device)!=(self.source.shape,self.source.dtype,self.source.device):
            raise ValueError("Residual source has an incompatible tensor contract")
        out=h+self.source
        return [None,out] if self.model=="pi05" else out

    def inputs(self,idx):
        def cb(module,args,kwargs):
            if self.inside:
                h=args[0] if args else kwargs["hidden_states"]
                self.anchors[idx]=self.hidden(h)
        return cb

    def output(self,_,args,result):
        if self.inside:self.last=self.hidden(result)

    def apply(self,original,args,kwargs,saved):
        self.anchors={};self.last=None;self.source=saved;self.inside=True
        try:
            y=original(*args,**kwargs)
            if self.route=="compute" and self.cache.mode!="none":
                if self.last is None:raise RuntimeError("Real last AE block did not execute")
                if self.calibration is not None:self.calibration.observe(self)
                all_delta=(self.last-self.anchors[0]) if self.cache.chunk_enabled else None
                step_delta=(self.last-self.anchors[self.cache.tail_start]) if self.cache.step_enabled else None
                return y,all_delta,step_delta
            return y,None,None
        finally:self.source=None;self.inside=False;self.last=None;self.anchors={}

    def wrapped(self,original):
        def forward(*args,**kwargs):
            if self.model!="groot":self.cache.next_step()
            sample=(args[3] if len(args)>3 else kwargs["x_t"]) if self.model=="pi05" else (args[0] if args else kwargs["hidden_states" if self.model=="groot" else "x"])
            route,source,xprobe=self.cache.decide(sample)
            self.current_probe=xprobe
            self.route=route
            n=len(self.blocks)
            skipped=n if route=="chunk" else n-self.cache.tail_start if route=="step" else 0
            event=self.cache.events[-1]
            event.update(physical_blocks_skipped=skipped,physical_blocks_expected=n-skipped)
            def call(vals):return self.apply(original,*vals)
            inputs=(args,kwargs,source)
            if self.mode=="graph":
                # For pi0.5 the captured DiT stack implicitly reads the live VLM prefix K/V.
                # Captured prefix outputs have fixed addresses per input geometry.
                kv=tuple((layer.self_attn.attn.k_cache.data_ptr(),layer.self_attn.attn.v_cache.data_ptr()) for layer in self.blocks) if self.model=="pi05" and route!="chunk" else ()
                # The cached closure uses the selected span at capture; current-step / query decisions stay outside the graph.
                y,all_delta,step_delta=self.pool.call(("ae",self.cache.bits,route,kv),call,inputs,self.blocks,n-skipped)
            else:y,all_delta,step_delta=call(inputs)
            if route=="compute" and self.cache.mode!="none":self.cache.store(all_delta,step_delta,xprobe)
            return y
        return forward

    @contextmanager
    def attached(self):
        with ExitStack() as ctx:
            if self.cache.mode!="none":
                ctx.enter_context(patch.object(self.owner,self.attr,SpanList(self.blocks,self)))
                starts={self.cache.tail_start}
                if self.cache.chunk_enabled:starts.add(0)
                if self.calibration is not None:starts.update(self.calibration.starts)
                for i in sorted(starts):
                    hook=self.blocks[i].register_forward_pre_hook(self.inputs(i),with_kwargs=True);ctx.callback(hook.remove)
                ctx.callback(self.blocks[-1].register_forward_hook(self.output).remove)
            if self.model=="groot":
                original=self.core.action_head.action_encoder.forward
                def action_entry(*args,**kwargs):
                    self.cache.next_step()
                    return original(*args,**kwargs)
                ctx.enter_context(patch.object(self.core.action_head.action_encoder,"forward",action_entry))
            old=getattr(self.denoiser,self.entry)
            ctx.enter_context(patch.object(self.denoiser,self.entry,self.wrapped(old)))
            yield self

    @contextmanager
    def execution(self,mode):
        self.mode=mode
        with ExitStack() as ctx:
            if mode=="graph":
                if self.model=="groot":
                    ctx.enter_context(patch.object(self.core.backbone,"forward",gr_backbone(self.core,self.pool)))
                elif self.model=="pi05":
                    from gpu_vec_lut.mobiquant.n50_graph import GraphLiteralCache,install_graph_safe_suffix
                    orig=install_graph_safe_suffix(self.core.model.suffix_embedder)
                    ctx.callback(setattr,self.core.model.suffix_embedder,"forward",orig)
                    if not hasattr(self,"literals"):self.literals=GraphLiteralCache()
                    ctx.enter_context(self.literals)
                    ctx.enter_context(patch.object(self.core.model,"sample_actions",pi_sampler(self.core,self.pool)))
                else:
                    from cogact_vlm_graph import VisionBlockGraph,LlamaPrefillGraph
                    import re
                    embed=self.core.action_model.net.t_embedder
                    if not hasattr(self,"timestep_embedding"):
                        dim=embed.frequency_embedding_size;half=dim//2
                        frequencies=torch.exp(-math.log(10000)*torch.arange(0,half,dtype=torch.float32,device="cpu")/half).to("cuda")
                        def timesteps(t,d,max_period=10000):
                            if d!=dim or max_period!=10000:raise ValueError("Changed timestep frequency contract")
                            phase=t[:,None].float()*frequencies[None]
                            y=torch.cat([torch.cos(phase),torch.sin(phase)],dim=-1)
                            return torch.cat([y,torch.zeros_like(y[:,:1])],dim=-1) if d%2 else y
                        test=torch.tensor([0,1,7,11,500,999],device="cuda")
                        if not torch.equal(embed.timestep_embedding(test,dim),timesteps(test,dim)):raise ValueError("Timestep constants differ from native")
                        self.timestep_embedding=timesteps
                    ctx.enter_context(patch.object(embed,"timestep_embedding",self.timestep_embedding))
                    if self.cog_targets is None:
                        self.cog_targets=[]
                        for name,mod in self.core.vlm.vision_backbone.named_modules():
                            if re.search(r"(?:^|\.)blocks\.\d+$",name):self.cog_targets.append((name,mod,VisionBlockGraph(mod)))
                        for name,mod in self.core.vlm.llm_backbone.named_modules():
                            if type(mod).__name__=="LlamaDecoderLayer":self.cog_targets.append((name,mod,LlamaPrefillGraph(mod)))
                    for name,mod,wrapper in self.cog_targets:ctx.enter_context(patch.object(mod,"forward",wrapper))
            try:yield
            finally:self.mode="eager"

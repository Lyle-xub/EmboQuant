"""Causal combination of full denoiser-stack residuals across frames and steps."""
import inspect
from types import FunctionType, MethodType

import torch


def make_controller(model, widths):
    from controller import Controller
    from support import skipped

    class Combined(Controller):
        def arm(self, enabled):
            self.enabled = enabled
            self.mode = "both" if enabled else "none"
            self.chunk_enabled = self.step_enabled = enabled
            self.clear()

        def begin(self, rep, meta, images, state):
            super().begin(rep, meta, images, state)
            self.previous_delta = None
            self.sources = {}
            self.outgoing = {}
            self.plan = []
            adjacent = skipped(self.depths, "full")
            for n, bits in enumerate(self.depths):
                source = self.bank.get(n)
                if self.chunk_ok and source and source[:4] == (rep, meta["sequence"], meta["query"]-1, bits):
                    self.sources[n] = source
                    self.plan.append("chunk")
                elif self.enabled and n in adjacent and self.plan[n-1] == "compute":
                    self.plan.append("step")
                else:
                    self.plan.append("compute")

        def decide(self, x):
            n = self.current
            route = self.plan[n]
            source = self.sources[n][-1] if route == "chunk" else self.previous_delta if route == "step" else None
            if route != "compute" and source is None:
                raise ValueError(("Missing actual residual", self.model, self.meta, n, route))
            self.previous_delta = None
            self.events.append(dict(step=n, bits=self.bits, route=route))
            return route, source, None

        def store(self, chunk_delta, step_delta, _probe):
            n = self.current
            if n in self.chunk_eligible:
                self.outgoing[n] = chunk_delta.detach().clone()
            if n+1 < len(self.plan) and self.plan[n+1] == "step":
                self.previous_delta = step_delta.detach().clone()

        def publish(self, persistent=None):
            if persistent is not None:
                self.outgoing = {n: persistent[n] for n,r in enumerate(self.plan)
                                 if self.enabled and r == "compute" and n in self.chunk_eligible}
            self.bank = {n:(self.rep,self.meta["sequence"],self.meta["query"],self.depths[n],v)
                         for n,v in self.outgoing.items()}
            self.last_obs = self.current_obs
            self.pending = None

    c = Combined(model, widths, "both", 0., 0)
    c.arm(False)
    return c


def pi_pipeline(core, st, fold):
    from pipeline_opt import PiPipeline
    from euler import advance

    class StreamingPi(PiPipeline):
        def __init__(self):
            super().__init__(core, "fused_euler", fold)
            self.residuals = {}

        def sample(self, images, img_masks, tokens, masks, state, noise=None, num_steps=None, profile=False):
            count = self.model.config.num_inference_steps if num_steps is None else num_steps
            if count != len(st.depths) or profile or self.invalidated:
                raise ValueError("Changed sampler contract")
            if noise is None:
                noise = self.model.sample_noise((tokens.size(0),self.model.config.chunk_size,self.model.config.max_action_dim),tokens.device)
            key = (count,tokens.size(0),tokens.device)
            if key not in self.constants:
                dt = torch.tensor(-1./count, device=tokens.device, dtype=torch.float32)
                ts = [torch.ones((), device=tokens.device, dtype=torch.float32)]
                for _ in range(count-1):
                    ts.append(ts[-1]+dt)
                if fold is not None:
                    fold.verify_schedule(ts,tokens.size(0))
                self.constants[key] = dt, ts
            dt, ts = self.constants[key]
            lang = self.lang.get(tokens)
            pad, att, kv = self.graph("observation",self.prefilling,(images,img_masks,tokens,masks,lang))
            for module,(k,v) in zip(self.cache,kv):
                module.k_cache,module.v_cache=k,v
            addresses = tuple((k.data_ptr(),v.data_ptr()) for k,v in kv)
            plan = tuple(st.plan)
            def chain(values):
                pad,att,state,x=values
                original=inspect.unwrap(self.original_step.__func__)
                build=original.__globals__["build_attention_mask_and_position_ids"]
                cached=[]
                def once(padding,attention,dtype):
                    if not cached:cached.append(build(padding,attention,dtype))
                    return cached[0]
                code=FunctionType(original.__code__,dict(original.__globals__,build_attention_mask_and_position_ids=once),
                                  original.__name__,original.__defaults__,original.__closure__)
                denoise=MethodType(code,self.model)
                prior=None
                for n,(t,route) in enumerate(zip(ts,plan)):
                    st.current=n
                    if fold is not None:fold.step=n
                    args=(pad,att,state,x,t.expand(tokens.size(0)))
                    if route=="chunk":
                        velocity=self.skip_blocks(denoise,args,self.residuals[n])
                    elif route=="step":
                        velocity=self.skip_blocks(denoise,args,prior)
                    elif st.enabled and (n in st.chunk_eligible or n+1<len(plan) and plan[n+1]=="step"):
                        velocity,prior=self.record_residual(denoise,args)
                        if n in st.chunk_eligible:
                            if n not in self.residuals:self.residuals[n]=torch.empty_like(prior)
                            self.residuals[n].copy_(prior)
                    else:
                        velocity=denoise(*args)
                    x=advance(x,velocity,dt)
                return x
            result=self.graph(("decision",addresses,plan,st.enabled),chain,(pad,att,state,noise))
            st.publish(self.residuals)
            return result,None

    return StreamingPi()

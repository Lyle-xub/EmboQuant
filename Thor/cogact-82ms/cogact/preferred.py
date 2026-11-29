"""Run the archived preferred/alternate CUDA Graph nodes around 93 real model stages."""
import os
import inspect
from pathlib import Path
from types import SimpleNamespace

import torch
from qg128_port_graph import RoutedCapture
from west_cog_pipeline import CogACTPipeline


class PreferredPipeline(CogACTPipeline):
    def compute(self,names,pixels,tokens,noise,skipped):
        if skipped:
            raise ValueError("The live D2 benchmark runs all ten steps")
        route = self.state
        route.current = -1
        z = self.condition(names,pixels,tokens).to(dtype=self.net.positional_embedding.dtype)
        conditions = torch.cat((z,self.net.z_embedder.uncondition.unsqueeze(0)),dim=0)
        by_width = {}
        x = noise
        for step,(t,ra,rb,ca,cb) in enumerate(self.steps):
            route.current = step
            bits = self.depths[step]
            if bits not in by_width:
                by_width[bits] = self.net.z_embedder(conditions,False)
            xa = self.net.x_embedder(torch.cat((x,x),dim=0))
            h = torch.cat((t+by_width[bits],xa),dim=1) + self.net.positional_embedding
            if route.residual is not None:
                route.residual.prepare(h)
                if step==0 and route.builder is not None:
                    route.residual.prefix_finished()
            def compute_blocks():
                if hasattr(self,"port_blocks"):
                    return self.port_blocks(h)
                v=h
                for block in self.net.blocks:
                    v=block(v)
                return v
            def blocks():
                if route.action_group is not None and route.builder is not None:
                    return route.action_group.run(route,step,compute_blocks)
                return compute_blocks()
            if route.residual is not None and route.builder is not None:
                adjacent=step>0 and bits==self.depths[step-1]
                h=route.residual.capture(route,step,h,bits,adjacent,blocks)
            else:
                h = dispatch(route,f"denoise.{step}",h,bits,blocks)
            eps = self.net.final_layer(h)[:,1:,:7]
            guided = eps[1:]+1.5*(eps[:1]-eps[1:])
            x0 = ra*x-rb*guided
            x = x0*ca+cb*((ra*x-x0)/rb)
        return x


def dispatch(route,label,x,bits,run):
    owner = route.builder
    if owner is None:
        route.score(label,x)
        return run()
    route.preferred_width=bits
    try:
        if "-bound" in route.mode and route.bound_proof.get(label,False):
            target=torch.empty_like(x,memory_format=torch.contiguous_format)
            language=".llm.model.layers." in label
            def destination():
                route.output_target=target
                try:
                    value=run()
                finally:
                    route.output_target=None
                if language:
                    if not isinstance(value,tuple) or len(value)!=1:
                        raise ValueError("Changing full Llama output signature")
                    value=value[0]
                if value.data_ptr()!=target.data_ptr() or value.shape!=target.shape or value.dtype!=target.dtype:
                    raise ValueError(f"Block did not produce its original output at the shared address: {label}")
                return None
            owner.split(label,x,bits,destination)
            return (target,) if language else target
        return owner.split(label,x,bits,run)
    finally:
        route.preferred_width=None


def install(route,core,template):
    route.builder = None
    preferred = {}
    for bank in template["declared_banks"]:
        name=bank["members"][0]
        for label in route.labels[:-10]:
            if name.startswith(label+"."):
                preferred.setdefault(label,bank["depths"][0])
                break
    for label in route.labels[:-10]:
        module=core.get_submodule(label)
        original=module.forward
        if "-bound" in route.mode and "vision_backbone" in label:
            stock=inspect.getsource(type(module).forward)
            if ("x + self.drop_path1(self.ls1(self.attn(self.norm1(x))))" in stock and
                "x + self.drop_path2(self.ls2(self.mlp(self.norm2(x))))" in stock):
                def vision(x,fn=original,m=module,name=label):
                    def write(target):
                        a=x+m.drop_path1(m.ls1(m.attn(m.norm1(x))))
                        delta=m.drop_path2(m.ls2(m.mlp(m.norm2(a))))
                        return torch.add(a,delta,out=target)
                    if route.output_target is not None:
                        return write(route.output_target)
                    reference=fn(x)
                    if name not in route.bound_proof:
                        tested=write(torch.empty_like(reference))
                        route.bound_proof[name]=torch.equal(reference,tested)
                    return reference
                original=vision
        def wrapped(*args,fn=original,name=label,**kwargs):
            x=args[0] if args else kwargs["hidden_states"]
            return dispatch(route,name,x,preferred[name],lambda:fn(*args,**kwargs))
        module.forward=wrapped


def capture(route,stream,run_query):
    os.environ["QG128_ROUTER_DISPATCH"]="preferred"
    port=SimpleNamespace(cogact_partitions=(),device_depth=False,active_width=None)
    graph=RoutedCapture(port,stream,audit=True)
    route.builder=graph
    # Use the same live CUDA output and force and calibration tensors as the
    # projection consumers, including the independent real branch write.
    graph.weights=route.network
    graph.scale=route.gain
    graph.bias=route.shift
    graph.desired=route.selected
    graph.features=route.features
    route.forced=graph.forced
    try:
        result=graph.capture(run_query)
    finally:
        route.builder=None
    if graph.labels!=route.labels:
        raise ValueError("The actual conditional graph consumed a different 5090 slot order")
    graph.pin(False)
    return graph,result

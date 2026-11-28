"""Capture genuine public policy stages while keeping data-dependent decisions on the host."""
from collections import Counter
from contextlib import ExitStack
import torch
from torch.utils import _pytree


class Graphs:
    def __init__(self):
        self.entries={};self.replays=Counter();self.builds=[]

    def call(self,label,fn,values,blocks=None,expected=None):
        flat,spec=_pytree.tree_flatten(values)
        norm=lambda x:(tuple(x.shape),tuple(x.stride()),x.dtype,x.device) if torch.is_tensor(x) else (type(x).__name__,x)
        key=(label,str(spec),tuple(norm(x) for x in flat),torch.is_autocast_enabled(),
             torch.get_autocast_dtype("cuda"),torch.cuda.current_stream().cuda_stream)
        if key not in self.entries:
            outer=torch.cuda.current_stream();stream=torch.cuda.Stream();stream.wait_stream(outer)
            with torch.cuda.stream(stream):
                storage=[x.detach().clone() if torch.is_tensor(x) else x for x in flat]
                static=_pytree.tree_unflatten(storage,spec)
                for _ in range(2):fn(static)
            outer.wait_stream(stream)
            graph=torch.cuda.CUDAGraph()
            executed=[]
            with ExitStack() as hooks:
                for i,block in enumerate(blocks or ()):
                    hooks.callback(block.register_forward_hook(lambda m,args,out,ix=i:executed.append(ix)).remove)
                with torch.cuda.graph(graph,stream=stream):result=fn(static)
            stream.synchronize()
            self.entries[key]=(graph,storage,result,stream)
            if expected is not None and executed!=list(range(expected)):raise RuntimeError(("captured block count",label,executed,expected))
            self.builds.append(dict(label=str(label),tensors=[list(x.shape) for x in flat if torch.is_tensor(x)],
                                    captured_physical_blocks=executed))
        graph,storage,result,_=self.entries[key]
        for x,s in zip(flat,storage):
            if torch.is_tensor(x):s.copy_(x)
        graph.replay();self.replays[str(label)]+=1
        return result


def gr_backbone(core,pool):
    from transformers.feature_extraction_utils import BatchFeature
    from groot_vlm_layout import Layout
    layout=Layout(core);orig=core.backbone.forward
    def forward(inputs):
        names=("input_ids","attention_mask","image_grid_thw","pixel_values")
        data={"b."+k:inputs[k] for k in names}
        host_layout=layout.prepare(data)
        def compute(static):
            batch=BatchFeature(data={k:static["b."+k] for k in names})
            with layout.captured(static,host_layout):return dict(orig(batch))
        return BatchFeature(data=pool.call(("gr-vlm",host_layout),compute,data))
    return forward


def pi_sampler(core,pool):
    model=core.model
    from flashvla.policies.pi05.utils import build_attention_mask_and_position_ids
    cache=[layer.self_attn.attn for layer in model.layers]
    def prefill(args):
        images,img_masks,tokens,masks=args
        x,pad,att=model.prefix_embedder(images,img_masks,tokens,masks)
        for module in cache:module.reset_cache()
        attention,positions=build_attention_mask_and_position_ids(pad,att,x.dtype)
        hidden=[x,None]
        for layer in model.layers:
            hidden=layer(hidden,attention,positions,[None,None],use_cache=True)
        return pad,att,[(module.k_cache,module.v_cache) for module in cache]
    def sample(images,img_masks,tokens,masks,state,noise=None,num_steps=None,profile=False):
        if profile:raise ValueError("Use the separate CUPTI run")
        if num_steps is None:num_steps=model.config.num_inference_steps
        if noise is None:
            noise=model.sample_noise((tokens.shape[0],model.config.chunk_size,model.config.max_action_dim),tokens.device)
        pad,att,kv=pool.call("pi-vlm",prefill,(images,img_masks,tokens,masks))
        for mod,(k,v) in zip(cache,kv):mod.k_cache,mod.v_cache=k,v
        dt=torch.tensor(-1./num_steps,dtype=torch.float32,device=tokens.device)
        time=torch.tensor(1.,dtype=torch.float32,device=tokens.device)
        x=noise
        for _ in range(num_steps):
            v=model.denoise_step(pad,att,state,x,time.expand(tokens.shape[0]))
            x=x+dt*v;time=time+dt
        return x,None
    return sample

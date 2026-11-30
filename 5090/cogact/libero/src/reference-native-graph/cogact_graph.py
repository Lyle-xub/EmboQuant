"""Graph-safe CogACT single-token prefill and official ten-step DDIM sampling."""

import ast
from contextlib import ExitStack, contextmanager
import inspect
import math
from textwrap import dedent
from types import MethodType
from unittest.mock import patch

import numpy as np
import torch

from openpi_capture import graph_method


def source_functions(core):
    original = inspect.unwrap(core.predict_action.__func__)
    source = dedent(inspect.getsource(original))
    start = source.index("    image_transform, tokenizer =")
    resident = source.index("    # Invoke super().generate")
    end = source.index("    normalized_actions =")
    ns = original.__globals__.copy()
    preprocessor = "def prepare(self,image,instruction):\n" + source[start:resident] + "    return input_ids,pixel_values\n"
    exec(compile(preprocessor, inspect.getfile(original), "exec"),ns)
    body = source[resident:end]
    begin = body.index("        output = super(PrismaticVLM, self.vlm).generate(")
    stop = body.index("        # fmt: on",begin)
    body = body[:begin] + """        output = self.vlm(
            input_ids=input_ids, pixel_values=pixel_values, attention_mask=attention_mask,
            output_hidden_states=True, return_dict=True, use_cache=True)
""" + body[stop:]
    old = "output.hidden_states[0][-1][:,-1,:]"
    if body.count(old)!=1:
        raise ValueError("Unexpected official CogACT cognition selection")
    body=body.replace(old,"output.hidden_states[-1][:,-1,:]")
    noise = "torch.randn(B, self.future_action_window_size+1, self.action_model.in_channels, device=cognition_features.device).to(model_dtype)"
    if body.count(noise)!=1:
        raise ValueError("Unexpected official CogACT noise initialization")
    body=body.replace(noise,"initial_noise.to(model_dtype)")
    head = "def resident(self,input_ids,pixel_values,attention_mask,initial_noise,cfg_scale=1.5,use_ddim=True,num_ddim_steps=10):\n"
    exec(compile(head+body+"    return samples[0]\n",inspect.getfile(original),"exec"), ns)

    def prepare(image,instruction):
        ids, pixels = ns["prepare"](core,image,instruction)
        gen = core.vlm.generation_config
        mask = core.vlm._prepare_attention_mask_for_generation(ids,gen.pad_token_id,gen.eos_token_id)
        if not bool(mask.all()):
            raise ValueError("CogACT Graph expects one unpadded language prompt")
        return ids,pixels,mask

    return prepare, MethodType(ns["resident"],core)


@contextmanager
def all_camera_prefill(core):
    """The camera-image capture has no unimodal batch entries."""
    from transformers.modeling_attn_mask_utils import AttentionMaskConverter

    vlm=core.vlm
    vanilla=inspect.unwrap(vlm.forward.__func__)
    tree=ast.parse(dedent(inspect.getsource(vanilla)))
    function=tree.body[0]
    replacements=0
    for node in ast.walk(function):
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="unimodal_indices" for t in node.targets):
            node.value=ast.parse('torch.empty((0,), dtype=torch.long, device=input_ids.device)',mode="eval").body
            replacements+=1
    if replacements!=1 or "multimodal_indices" not in inspect.signature(vanilla).parameters:
        raise ValueError("Expected the original Prismatic mixed-modality batching method")
    namespace=vanilla.__globals__.copy()
    exec(compile(ast.fix_missing_locations(tree),inspect.getsourcefile(vanilla),"exec"),namespace)
    method=namespace[vanilla.__name__]
    def forward(*args,**kwargs):
        if kwargs.get("pixel_values") is None or kwargs.get("multimodal_indices") is not None:
            raise ValueError("Explicit camera-only rows required for Graph")
        return method(vlm,*args,**kwargs)
    original_ignore=AttentionMaskConverter._ignore_causal_mask_sdpa
    def ignore_mask(attention_mask,*args,**kwargs):
        # All image and text tokens are valid. Use the native no-padding branch
        # without evaluating a CUDA scalar in Python.
        return original_ignore(None,*args,**kwargs)
    with (patch.object(vlm,"forward",forward),
          patch.object(AttentionMaskConverter,"_ignore_causal_mask_sdpa",staticmethod(ignore_mask))):
        yield


@contextmanager
def freeze_solver_constants(core, num_steps=10):
    from action_model import gaussian_diffusion, models, respace

    sampler = core.action_model.create_ddim(ddim_step=num_steps)
    assert core.action_model.ddim_diffusion is sampler
    table = torch.tensor(sampler.timestep_map, dtype=torch.long, device="cuda")
    coefficients = {}
    frequencies = {}

    def coefficient(arr,timesteps,shape):
        key = arr.dtype.str, arr.shape, arr.tobytes()
        if key not in coefficients:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Unwarmed native DDIM coefficient")
            coefficients[key]=torch.from_numpy(arr).to(timesteps.device)
        value=coefficients[key][timesteps].float()
        while value.ndim<len(shape):
            value=value[...,None]
        return value+torch.zeros(shape,device=timesteps.device)

    def wrapped(wrapper,x,ts,**kwargs):
        if wrapper.timestep_map is not sampler.timestep_map or ts.dtype != table.dtype:
            raise ValueError("A different diffusion schedule reached the captured query")
        return wrapper.model(x,table[ts],**kwargs)

    loop=graph_method(sampler.ddim_sample_loop_progressive,(
        ("th.tensor([i] * shape[0], device=device)",
         "th.full((shape[0],), i, device=device, dtype=th.long)"),
    ))

    def time_embedding(t,dim,max_period=10000):
        key=dim,max_period,t.device
        if key not in frequencies:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Unwarmed native time-embedding frequency")
            half=dim//2
            frequencies[key]=torch.exp(-math.log(max_period)*torch.arange(half,dtype=torch.float32)/half).to(t.device)
        points=t[:,None].float()*frequencies[key][None]
        embedded=torch.cat([torch.cos(points),torch.sin(points)],dim=-1)
        if dim%2:
            embedded=torch.cat([embedded,torch.zeros_like(embedded[:,:1])],dim=-1)
        return embedded

    with ExitStack() as stack:
        stack.enter_context(patch.object(gaussian_diffusion,"_extract_into_tensor",coefficient))
        stack.enter_context(patch.object(respace._WrappedModel,"__call__",wrapped))
        stack.enter_context(patch.object(sampler,"ddim_sample_loop_progressive",MethodType(loop,sampler)))
        stack.enter_context(patch.object(models.TimestepEmbedder,"timestep_embedding",staticmethod(time_embedding)))
        yield sampler, table, coefficients, frequencies


def decode(core, action):
    value=action.cpu().numpy().clip(-1,1)
    value[:,6]=np.where(value[:,6]<.5,0,1)
    stats=core.get_action_stats("fractal20220817_data")
    low,high=np.asarray(stats["q01"]),np.asarray(stats["q99"])
    return np.where(stats.get("mask",np.ones(7,dtype=bool)),.5*(value+1)*(high-low)+low,value)

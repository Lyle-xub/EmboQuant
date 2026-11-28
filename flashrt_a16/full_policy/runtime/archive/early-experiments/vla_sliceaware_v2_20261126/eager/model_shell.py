"""Optional model call-path controls. Quantization, learned weights and physical fusion stay fixed."""
import hashlib
import inspect
import textwrap
import types
import torch


def empty_kwargs(module,original):
    def forward(hidden_states,encoder_hidden_states=None,attention_mask=None,**kwargs):
        if kwargs:return original(hidden_states,encoder_hidden_states,attention_mask,**kwargs)
        return module.processor(module,hidden_states,encoder_hidden_states=encoder_hidden_states,attention_mask=attention_mask)
    return forward


def replace_body(method,replacements):
    fn=method.__func__;source=textwrap.dedent(inspect.getsource(fn));changed=source
    for old,new in replacements:
        if changed.count(old)!=1:raise RuntimeError(f"Unrecognized source in {fn.__qualname__}: {old[:45]}")
        changed=changed.replace(old,new)
    namespace=dict(fn.__globals__)
    exec(compile(changed,inspect.getsourcefile(fn) or fn.__name__,"exec"),namespace)
    return types.MethodType(namespace[fn.__name__],method.__self__)


def vision_layout(method):
    return replace_body(method,[
        ("grid_ts, grid_hs, grid_ws = grid_thw[:, 0], grid_thw[:, 1], grid_thw[:, 2]",
         "grid_ts, grid_hs, grid_ws = zip(*grid_thw.detach().cpu().tolist())"),
        ("idx_list[i].extend(indices[i].tolist())","idx_list[i].append(indices[i])"),
        ("weight_list[i].extend(weights[i].tolist())","weight_list[i].append(weights[i])"),
        ("torch.tensor(idx_list, dtype=torch.long, device=self.pos_embed.weight.device)",
         "torch.stack([torch.cat(ix) for ix in idx_list]).to(device=self.pos_embed.weight.device, dtype=torch.long)"),
        ("torch.tensor(\n        weight_list, dtype=self.pos_embed.weight.dtype, device=self.pos_embed.weight.device\n    )",
         "torch.stack([torch.cat(ws) for ws in weight_list]).to(device=self.pos_embed.weight.device, dtype=self.pos_embed.weight.dtype)")])


def shell_changes(core,model,level="all"):
    """Return the exact methods to replace, plus source hashes for reproducibility."""
    if level not in ("primary","all","cpp_exact","cpp_fused"):raise ValueError(level)
    result=[];sources={}
    for path,module in core.named_modules():
        cls=type(module);name=cls.__name__;origin=cls.__module__
        attr="forward";old=module.forward;new=None
        if model=="groot":
            if name=="Attention" and origin=="diffusers.models.attention_processor":
                source=inspect.getsource(old)
                if "attn_parameters = set(inspect.signature(self.processor.__call__).parameters.keys())" not in source:
                    raise RuntimeError("Unsupported Diffusers processor")
                new=empty_kwargs(module,old)
            elif level=="all" and name=="Qwen3VLVisionAttention" and origin.endswith("modeling_qwen3_vl"):
                new=replace_body(old,[
                    ("lengths = cu_seqlens[1:] - cu_seqlens[:-1]","lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()"),
                    ("torch.split(tensor, lengths.tolist(), dim=2)","torch.split(tensor, lengths, dim=2)")])
            elif level=="all" and name=="Qwen3VLVisionModel" and origin.endswith("modeling_qwen3_vl"):
                attr="fast_pos_embed_interpolate";old=getattr(module,attr);new=vision_layout(old)
        elif model=="pi05":
            native=level in ("cpp_exact","cpp_fused")
            if native:import point_cpp as pc
            else:import pointwise as pw
            if name=="RotaryEmbedding" and origin.endswith(".layers.rope"):
                new=pc.rotate(module,old) if native else pw.rotary(module,old)
            elif level!="primary" and name=="FlashVLARMSNorm" and origin.endswith(".policies.pi05.patches"):
                new=pc.rms(module,old,level=="cpp_fused") if native else pw.rms(module,old)
        else:raise ValueError(model)
        if new is not None:
            sources[f"{origin}.{name}.{attr}"]=hashlib.sha256(inspect.getsource(old).encode()).hexdigest()
            result.append((path,module,attr,old,new))
    if not result:raise RuntimeError(("Did not find installed model operators",model))
    return result,sources


def install_shell(core,model,level):
    changes,sources=shell_changes(core,model,level)
    for _,module,name,_,new in changes:setattr(module,name,new)
    return dict(level=level,patched=[p+"."+attr for p,_,attr,_,_ in changes],source_hashes=sources,
                geometry="recomputed from live inputs",changes_to_projection_groups=0)

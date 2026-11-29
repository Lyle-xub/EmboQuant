"""Fused Llama QKV/RoPE, unpadded causal attention and merged SwiGLU at 287 rows."""
import ctypes as ct
from statistics import median

import torch
from torch.nn import functional as F


def load(path,name,args):
    f=getattr(ct.CDLL(str(path)),name)
    f.argtypes=args
    f.restype=ct.c_int
    return f


def install(core,build):
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

    p,i=ct.c_void_p,ct.c_int
    rope=load(build/"slices.so","cogact_rope",[p,p,p,p,i,i,i,p])
    inplace=load(build/"slices.so","cogact_rope_in_place",[p,p,p,i,i,i,p])
    mathlib=build/"libcogact_opt.so"
    swiglu=load(mathlib,"thor_cog_swiglu_bf16",[p,p,i,i,p])
    layers=core.vlm.llm_backbone.llm.model.layers
    t,h,d=287,32,128
    positions=torch.arange(t,device="cuda")[None]
    generator=torch.Generator(device="cuda").manual_seed(429)
    testing=torch.randn((1,t,3*h*d),dtype=torch.bfloat16,device="cuda",generator=generator)
    def rotate(x,c,s):
        z=torch.empty((3,1,h,t,d),dtype=x.dtype,device=x.device)
        if rope(x.data_ptr(),c.data_ptr(),s.data_ptr(),z.data_ptr(),t,h,d,torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("CogACT full-token QKV/RoPE kernel failed")
        return z.unbind(0)
    def strided(x,c,s):
        if inplace(x.data_ptr(),c.data_ptr(),s.data_ptr(),t,h,d,torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("In-place QKV/RoPE launch failed")
        return tuple(v.view(1,t,h,d).transpose(1,2) for v in x.split(h*d,dim=-1))
    def attend(q,k,v):
        return F.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=0.0).transpose(1,2).contiguous().view(1,t,h*d)
    def compare_rotations(c,s):
        source=testing.clone()
        q,k,v=rotate(source,c,s)
        baseline=attend(q,k,v)
        alt=strided(source,c,s)
        exact_qkv=all(torch.equal(x.view(torch.int16),y.view(torch.int16)) for x,y in zip((q,k,v),alt,strict=True))
        result=attend(*alt)
        exact_result=torch.equal(result.view(torch.int16),baseline.view(torch.int16))
        trial=dict(identical_qkv=exact_qkv,identical_attention=exact_result,used=False)
        if not exact_qkv or not exact_result:
            return trial
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            graphs=[]
            kept=[]
            for transform in (rotate,strided):
                source.copy_(testing)
                attend(*transform(source,c,s))
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=stream):
                    kept.append(attend(*transform(source,c,s)))
                graphs.append(graph)
            times=[[],[]]
            start,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
            for rep in range(16):
                for j in (rep%2,1-rep%2):
                    source.copy_(testing)
                    start.record(stream)
                    graphs[j].replay()
                    end.record(stream)
                    end.synchronize()
                    times[j].append(start.elapsed_time(end))
        wins=sum(a>b for a,b in zip(*times,strict=True))
        trial.update(contiguous_ms=times[0],strided_ms=times[1],wins=wins,
                     used=wins>=13 and median(times[1])<.95*median(times[0]))
        return trial
    def activate(x):
        hidden=x.size(-1)//2
        y=torch.empty((*x.shape[:-1],hidden),dtype=x.dtype,device=x.device)
        if swiglu(x.data_ptr(),y.data_ptr(),x.numel()//(2*hidden),hidden,torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("CogACT SwiGLU failed")
        return y
    proof=[]
    positions_checked=set()
    choice=None
    causal=torch.arange(t,device="cuda")[:,None]>=torch.arange(t,device="cuda")[None,:]
    ga,up=testing.chunk(2,dim=-1)
    if not torch.equal(activate(testing).view(torch.int16),(F.silu(ga)*up).view(torch.int16)):
        raise ValueError("Fused BF16 SwiGLU changed the tested values")
    for idx,layer in enumerate(layers):
        a,mlp=layer.self_attn,layer.mlp
        if (a.num_heads,a.num_key_value_heads,a.head_dim)!=(h,h,d) or a.config.pretraining_tp!=1:
            raise ValueError("Unexpected Llama attention geometry")
        Q,K,V=[v.reshape(1,t,h,d).transpose(1,2) for v in testing.split(h*d,dim=-1)]
        c,s=a.rotary_emb(V,positions)
        c,s=c.contiguous(),s.contiguous()
        q,k,v=rotate(testing,c,s)
        qr,kr=apply_rotary_pos_emb(Q,K,c,s)
        if not all(torch.equal(x.view(torch.int16),y.view(torch.int16)) for x,y in ((q,qr),(k,kr),(v,V))):
            raise ValueError("Fused RoPE changed a BF16 bit")
        if "-inplace" in a.q_proj.bank.route.mode and choice is None:
            choice=compare_rotations(c,s)
        active_rotate=strided if choice and choice["used"] else rotate
        if active_rotate is strided:
            q2,k2,v2=strided(testing.clone(),c,s)
            if not all(torch.equal(x.view(torch.int16),y.view(torch.int16)) for x,y in ((q,q2),(k,k2),(v,v2))):
                raise ValueError("In-place rotary geometry diverged across Llama layers")
        if a.q_proj.bank is not a.k_proj.bank or a.q_proj.bank is not a.v_proj.bank or mlp.gate_proj.bank is not mlp.up_proj.bank:
            raise ValueError("Expected physical QKV and gate/up groups")
        proof.append(dict(layer=idx,tokens=t,rotary_values_bitwise=3*t*h*d,strided_qkv=active_rotate is strided,
                          strided_trial=choice if idx==0 else None,
                          prior_attention=type(a).__name__,kind="all-token/batch-one causal SDPA"))
        def attention(hidden_states,attention_mask=None,position_ids=None,past_key_value=None,output_attentions=False,
                      use_cache=False,cache_position=None,att=a,cos=c,sin=s,layer_no=idx,source_norm=None,
                      transform=active_rotate,**kwargs):
            if hidden_states.shape!=(1,t,h*d) or use_cache or past_key_value is not None or output_attentions:
                raise ValueError("This specialization requires a full unpadded 287-token CogACT condition")
            if layer_no not in positions_checked:
                if not torch.equal(position_ids,positions):
                    raise ValueError("CogACT language positions are not the complete original sequence")
                if attention_mask is not None:
                    mask=attention_mask[0,0,:t,:t]
                    if not torch.equal(mask==0,causal):
                        raise ValueError("Only the unpadded native causal mask can enter the FlashAttention path")
                positions_checked.add(layer_no)
            joined=att.q_proj.bank(hidden_states,normalizer=source_norm)
            result=attend(*transform(joined,cos,sin))
            return att.o_proj(result),None,None
        def gated(x,module=mlp,source_norm=None):
            joined=module.gate_proj.bank(x,normalizer=source_norm)
            bank=module.down_proj.bank
            if bank.route.gate is not None or bank.route.high_fusion is not None:
                h=joined.shape[-1]//2
                shape_view=joined.view(-1)[:joined.numel()//2].view(*joined.shape[:-1],h)
                return bank(shape_view,merged=joined)
            return module.down_proj(activate(joined))
        a.forward=attention
        mlp.forward=gated
        if a.q_proj.bank.route.norm is not None or a.q_proj.bank.route.high_fusion is not None or "-bound" in a.q_proj.bank.route.mode:
            def fused_layer(hidden_states,attention_mask=None,position_ids=None,past_key_value=None,
                            output_attentions=False,use_cache=False,cache_position=None,owner=layer,layer_no=idx,**kwargs):
                route=owner.self_attn.q_proj.bank.route
                fused=route.norm is not None or route.high_fusion is not None
                normalized=hidden_states if fused else owner.input_layernorm(hidden_states)
                update,_,_=owner.self_attn(normalized,attention_mask=attention_mask,
                    position_ids=position_ids,past_key_value=past_key_value,output_attentions=output_attentions,
                    use_cache=use_cache,cache_position=cache_position,source_norm=owner.input_layernorm if fused else None)
                value=hidden_states+update
                normalized=value if fused else owner.post_attention_layernorm(value)
                delta=owner.mlp(normalized,source_norm=owner.post_attention_layernorm if fused else None)
                if route.output_target is not None:
                    return (torch.add(value,delta,out=route.output_target),)
                reference=value+delta
                key=f"vlm.llm_backbone.llm.model.layers.{layer_no}"
                if "-bound" in route.mode and key not in route.bound_proof:
                    check=torch.add(value,delta,out=torch.empty_like(reference))
                    route.bound_proof[key]=torch.equal(reference,check)
                return (reference,)
            layer.forward=fused_layer
    return proof

"""Attach fused activation and residual consumers at the native model boundaries."""

import re

import torch

from qg128_native_port import PortBank,call


def groot_fusions(runtime):
    port=runtime.native_port
    if not (port.band_gate and port.hybrid_action and port.action_chain
            and port.action_qkv and port.action_bf16_norm):
        raise ValueError("The fixed GR00T fused stages require the released QMQ projection configuration")
    if port.action_chain:
        stock=runtime.ops["dit_forward"][1]["fvk"]

        def a16_project(a,w,rows,n,k,stream):
            key=runtime.ptrs[w]
            name,(_,bank),shape=runtime.banks[key]
            if bank is None or isinstance(bank,PortBank) or shape!=(n,k):
                raise ValueError(f"Expected an A16 DiT projection for {name}")
            bits=runtime.bits(name)
            if runtime.trace is not None:
                runtime.trace.append((name,runtime.step,bits,rows,k,n,key))
            out=torch.empty((rows,n),dtype=torch.bfloat16,device=a.device)
            bank.launch_into(a.data_ptr(),out.data_ptr(),rows,bits,stream)
            return out

        def epilogue(x,w,bias,y,rows,n,k,stream,gelu=False):
            a=runtime.fp16_output(x,rows,k).bfloat16().contiguous()
            out=a16_project(a,w,rows,n,k,stream)
            call(port.groot_epilogue,out.data_ptr(),bias,y,rows,n,gelu,stream)
            label=("cast-bias-gelu" if gelu else "cast-bias",n,k)
            if label not in port.action_chain_checks:
                reference=out.half()
                stock.add_bias_fp16(reference.data_ptr(),bias,rows,n,stream)
                if gelu:
                    stock.gelu_inplace_fp16(reference.data_ptr(),rows*n,stream)
                actual=runtime.fp16_output(y,rows,n)
                diff=float((reference.float()-actual.float()).abs().max())
                limit=0.001*max(1.,float(reference.abs().max())) if gelu else 0.
                if not diff<=limit:
                    raise ValueError((label,diff,limit))
                port.action_chain_checks[label]=dict(op=label,max_abs=diff,limit=limit)

        runtime.port_action_epilogue=epilogue
        if port.action_bf16_norm:
            def project_bf16(x,w,residual,bias,scale,shift,y,rows,n,k,stream):
                a=runtime.fp16_output(x,rows,k).bfloat16().contiguous()
                delta=a16_project(a,w,rows,n,k,stream)
                label=("bf16-cast-bias-residual-norm",n,k,bool(scale),bool(y))
                check=label not in port.action_chain_checks
                if check:
                    ref=runtime.fp16_output(residual,rows,n).clone()
                    old=delta.half()
                    ref_norm=torch.empty_like(ref) if y else None
                    if ref_norm is None:
                        stock.add_bias_fp16(old.data_ptr(),bias,rows,n,stream)
                        stock.residual_add_fp16(ref.data_ptr(),old.data_ptr(),rows*n,stream)
                    else:
                        call(port.resnorm,ref.data_ptr(),old.data_ptr(),bias,0,0,scale,shift,
                             ref.data_ptr(),ref_norm.data_ptr(),rows,n,0,2,1.e-5,stream)
                call(port.groot_bf16_resnorm,residual,delta.data_ptr(),bias,scale,shift,y,rows,n,1.e-5,stream)
                if check:
                    delta_equal=torch.equal(ref,runtime.fp16_output(residual,rows,n))
                    diff=0. if ref_norm is None else float((ref_norm.float()-runtime.fp16_output(y,rows,n).float()).abs().max())
                    limit=0. if ref_norm is None else 0.001*max(1.,float(ref_norm.abs().max()))
                    if not delta_equal or diff>limit:
                        raise ValueError((label,delta_equal,diff,limit))
                    port.action_chain_checks[label]=dict(op=label,residual_equal=delta_equal,
                                                         norm_max_abs=diff,norm_atol=limit)

            runtime.port_bf16_project_norm=project_bf16
        if port.action_qkv:
            def qkv(x,weights,biases,targets,rows,width,stream):
                a=runtime.fp16_output(x,rows,width).bfloat16().contiguous()
                outputs=[a16_project(a,w,rows,width,width,stream) for w in weights]
                call(port.groot_qkv,*(t.data_ptr() for t in outputs),*biases,*targets,rows,width,stream)
                label=("qkv-packet",width)
                if label not in port.action_chain_checks:
                    for out,bias,target in zip(outputs,biases,targets,strict=True):
                        ref=out.half()
                        stock.add_bias_fp16(ref.data_ptr(),bias,rows,width,stream)
                        if not torch.equal(ref,runtime.fp16_output(target,rows,width)):
                            raise ValueError("Grouped QKV epilogue changed a projection")
                    port.action_chain_checks[label]=dict(op=label,max_abs=0.,limit=0.)
            runtime.port_action_qkv=qkv

    def producer(x,up,w,y,rows,n,k,stream):
        key=runtime.ptrs[w]
        name,(_,bank),shape=runtime.banks[key]
        if not isinstance(bank,PortBank) or shape!=(n,k):
            raise ValueError(f"Fused producer expects an installed weight bank for {name}")
        if runtime.trace is not None:
            runtime.trace.append((name,runtime.step,runtime.bits(name),rows,k,n,key))
        tmp=torch.empty((rows,n),device="cuda",dtype=torch.bfloat16)
        bank.launch_into(x,tmp.data_ptr(),rows,runtime.bits(name),stream,producer=(up,2))
        runtime.fp16_output(y,rows,n).copy_(tmp)

    def norm(x,delta,projection_bias,w,scale,shift,y,rows,width,rms,eps,stream):
        label=("bias-residual-ada" if scale else "bias-residual-ln",width)
        check=port.action_chain and not rms and label not in port.action_chain_checks
        if check:
            reference=runtime.fp16_output(x,rows,width).clone()
            delta_ref=runtime.fp16_output(delta,rows,width).clone()
            norm_ref=torch.empty_like(reference)
            stock.add_bias_fp16(delta_ref.data_ptr(),projection_bias,rows,width,stream)
            stock.residual_add_fp16(reference.data_ptr(),delta_ref.data_ptr(),rows*width,stream)
            if scale:
                stock.ada_layer_norm_fp16(reference.data_ptr(),scale,shift,norm_ref.data_ptr(),rows,width,eps,stream)
            else:
                stock.layer_norm_no_affine_fp16(reference.data_ptr(),norm_ref.data_ptr(),rows,width,eps,stream)
        call(port.resnorm,x,delta,projection_bias,w,0,scale,shift,x,y,rows,width,int(rms),2,eps,stream)
        if check:
            after=runtime.fp16_output(x,rows,width)
            normed=runtime.fp16_output(y,rows,width)
            error=float((reference.float()-after.float()).abs().max())
            norm_error=float((norm_ref.float()-normed.float()).abs().max())
            limit=0.002*max(1.,float(norm_ref.abs().max()))
            if error!=0. or not norm_error<=limit:
                raise ValueError((label,error,norm_error,limit))
            port.action_chain_checks[label]=dict(op=label,residual_max_abs=error,norm_max_abs=norm_error,limit=limit)

    runtime.port_producer=producer
    runtime.port_norm=norm
    if runtime.native_port.band_gate:
        def band_mlp(x,gate_w,up_w,gate_tmp,up_tmp,down_w,y,rows,n,h,stream):
            keys=[runtime.ptrs[w] for w in (gate_w,up_w,down_w)]
            gate,up,down=(runtime.banks[key][1][1] for key in keys)
            override=runtime.native_port.active_width
            bits=override or runtime.bits(runtime.banks[keys[0]][0])
            if not (bits>4 and isinstance(gate,PortBank) and gate is up and gate.bands
                    and isinstance(down,PortBank) and (override or runtime.bits(runtime.banks[keys[-1]][0]))==bits):
                runtime.fp16_nn(x,gate_w,gate_tmp,rows,h,n,stream)
                runtime.fp16_nn(x,up_w,up_tmp,rows,h,n,stream)
                return producer(gate_tmp,up_tmp,down_w,y,rows,n,h,stream)
            if runtime.trace is not None:
                for key in keys:
                    name,_,(output,inner)=runtime.banks[key]
                    runtime.trace.append((name,runtime.step,bits,rows,inner,output,key))
            result=gate.gated_down(runtime.fp16_output(x,rows,n),down,bits,2)
            runtime.fp16_output(y,rows,n).copy_(result)
        runtime.port_band_mlp=band_mlp
    if runtime.native_port.split_consumers:
        def project_norm(a,w,x,projection_bias,scale,shift,y,rows,n,k,stream,activated=False):
            key=runtime.ptrs[w]
            name,(_,bank),shape=runtime.banks[key]
            if not isinstance(bank,PortBank) or shape!=(n,k):
                raise ValueError(f"Fused residual consumer expects an installed bank for {name}")
            bits=runtime.bits(name)
            if runtime.trace is not None:
                runtime.trace.append((name,runtime.step,bits,rows,k,n,key))
            residual=runtime.fp16_output(x,rows,n)
            normed=None if not y else runtime.fp16_output(y,rows,n)
            fp16=None if activated else runtime.fp16_output(a,rows,k)
            bf16=None if fp16 is None else fp16.bfloat16().contiguous()
            def consume(*inputs):
                runtime.native_port.consume_split(residual,residual,normed,(projection_bias,0,0,scale,shift),
                                                 1.e-5,*inputs)
            bank.launch_into(a if activated else bf16.data_ptr(),0,rows,bits,stream,
                             producer=(0,2) if activated else None,consumer=consume)
        runtime.port_project_norm=project_norm

    from groot_fused_stages import dit_forward, qwen3vl_llm_forward

    for stage in (qwen3vl_llm_forward, dit_forward):
        name = stage.__name__
        runtime.ops[name] = (stage, runtime.ops[name][1])


def cogact_fusions(engine):
    from flash_rt.models.cogact.slice_dit import pointwise,short_attention

    port=engine.port
    for key,(bank,bits) in port.sites.items():
        if not key.endswith(".mlp.down_proj"):
            continue
        name=key.removesuffix(".down_proj")
        module=engine.core.get_submodule(name)
        gate=port.sites.get(name+".gate_proj+"+name+".up_proj")
        banded=gate is not None and port.band_gate and gate[1]==bits and gate[0].bands
        def fused(x,_m=module,_bank=bank,_bits=bits,_g=gate[0] if banded else None):
            selected=port.active_width or _bits
            if _g is not None and selected>4:
                result_dtype=torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else x.dtype
                kind={torch.float32:0,torch.bfloat16:1,torch.float16:2}[result_dtype]
                return _g.gated_down(x,_bank,selected,kind).to(result_dtype)
            gate,up=_m.gate_proj(x),_m.up_proj(x)
            return _bank.from_producer(gate,up,_bits)
        module.forward=fused

    if port.hybrid_action:
        if port.action_chain:
            cogact_action_chain(engine,port,short_attention,pointwise)
        return

    def skinny_consumer(bank,x,residual,norm,bits,activated=False):
        act=x.contiguous() if activated else x.to(torch.bfloat16).contiguous()
        dst=torch.empty_like(residual)
        normed=None if norm is None else torch.empty_like(residual)
        if norm is None:
            w=b=0
        else:
            if any(v is not None and v.dtype!=residual.dtype for v in (norm.weight,norm.bias)):
                raise ValueError("Unsupported CogACT norm parameter precision")
            w,b=(0 if v is None else v.data_ptr() for v in (norm.weight,norm.bias))
        kind={torch.float32:0,torch.bfloat16:1,torch.float16:2}[x.dtype]
        def consume(*inputs):
            port.consume_split(residual,dst,normed,(0,w,b,0,0),0. if norm is None else float(norm.eps),*inputs)
        bank.launch_into(act.data_ptr(),0,act.numel()//bank.k,bits,torch.cuda.current_stream().cuda_stream,
                         producer=(0,kind) if activated else None,consumer=consume)
        return dst,normed

    def blocks(h):
        normed=engine.net.blocks[0].norm1(h)
        bits=engine.depths[engine.state.current]
        for index,block in enumerate(engine.net.blocks):
            trace=getattr(engine,"fused_capture_blocks",None)
            if trace is not None:
                trace.append((engine.state.current,index))
            att=block.attn
            qkv=att.qkv(normed)
            value=short_attention(qkv,att.num_heads,att.scale)
            if port.split_consumers:
                obank,_=port.sites[f"action_model.net.blocks.{index}.attn.proj"]
                h,next_ff=skinny_consumer(obank,value,h,block.norm2,bits)
            else:
                h,next_ff=port.norm_after(h,att.proj(value),block.norm2)
            bank,_=port.sites[f"action_model.net.blocks.{index}.mlp.fc2"]
            ff=block.mlp.fc1(next_ff)
            next_norm=engine.net.blocks[index+1].norm1 if index+1<len(engine.net.blocks) else None
            if port.split_consumers:
                h,normed=skinny_consumer(bank,ff,h,next_norm,bits,activated=True)
            else:
                ff=bank.from_producer(ff,None,bits)
                if next_norm is None:
                    h=pointwise(h,ff)
                else:
                    h,normed=port.norm_after(h,ff,next_norm)
        return h
    engine.blocks=blocks


def cogact_action_chain(engine,port,attention,pointwise):
    kinds={torch.float32:0,torch.bfloat16:1,torch.float16:2}

    def resnorm(x,delta,normalizer):
        x,delta=x.contiguous(),delta.contiguous()
        dtype=torch.promote_types(x.dtype,delta.dtype)
        norm_dtype=torch.float32 if torch.is_autocast_enabled() else dtype
        w,b=normalizer.weight,normalizer.bias
        width=x.shape[-1]
        residual=torch.empty_like(x,dtype=dtype)
        normed=torch.empty_like(x,dtype=norm_dtype)
        kinds_io=(kinds[x.dtype],kinds[delta.dtype],0 if w is None else kinds[w.dtype],
                  0 if b is None else kinds[b.dtype],kinds[dtype],kinds[norm_dtype])
        call(port.cogact_resnorm,x.data_ptr(),delta.data_ptr(),0 if w is None else w.data_ptr(),
             0 if b is None else b.data_ptr(),residual.data_ptr(),normed.data_ptr(),x.numel()//width,
             width,*kinds_io,float(normalizer.eps),torch.cuda.current_stream().cuda_stream)
        label=("residual-layernorm",width,*kinds_io)
        if label not in port.action_chain_checks:
            ref=pointwise(x,delta)
            ref_norm=normalizer(ref)
            first=float((ref.float()-residual.float()).abs().max())
            second=float((ref_norm.float()-normed.float()).abs().max())
            if first!=0 or second!=0:
                raise ValueError((label,first,second))
            port.action_chain_checks[label]=dict(op=label,residual_max_abs=first,norm_max_abs=second)
        return residual,normed

    def blocks(h):
        layers=engine.net.blocks
        x=layers[0].norm1(h)
        for index,block in enumerate(layers):
            trace=getattr(engine,"fused_capture_blocks",None)
            if trace is not None:
                trace.append((engine.state.current,index))
            att=block.attn
            update=att.proj(attention(att.qkv(x),att.num_heads,att.scale))
            h,x=resnorm(h,update,block.norm2)
            delta=block.mlp(x)
            if index+1<len(layers):
                h,x=resnorm(h,delta,layers[index+1].norm1)
            else:
                h=pointwise(h,delta)
        return h

    engine.port_blocks=blocks

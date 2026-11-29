"""Check gains, active bytes, true zero extension and hardware output on real matrices."""
from copy import copy
import ctypes as ct
from dataclasses import replace
from pathlib import Path

import torch
from cogact_ffn.operands import expand


@torch.inference_mode()
def qualify(bank):
    h=bank.physical
    n,k,pn,pk=h.n,h.k,h.pn,h.pk
    if bank.spec["members"]==["vlm.llm_backbone.llm.lm_head"]:
        return {"unused_by_source_policy":True}
    rows=34 if bank.descriptor=="action" else (256 if bank.descriptor else 2)
    gen=torch.Generator(device="cuda").manual_seed(1223+n+k)
    x=torch.randn((rows,k),device="cuda",dtype=torch.bfloat16,generator=gen)*.125
    shift=torch.arange(16,device="cuda")*2
    g=torch.arange(k,device="cuda")//128
    width=torch.empty((),dtype=torch.int32,device="cuda")
    q=0
    stream=torch.cuda.current_stream().cuda_stream
    results=[]
    original=[h.words.permute(0,2,1).contiguous(),h.scale.T.contiguous(),h.center.T.contiguous()]
    for i,bit in enumerate((2,4,6,8)):
        q=4*q+((bank.words[i].long()[:,:,None]>>shift)&3).view(n,-1)[:,:k]
        low=bit<=4
        plan=bank.low if low else bank.plan
        if plan is None:
            continue
        trial=copy(bank.route.fp4 if low else bank.route.fast)
        if low:
            plan=replace(plan,payload=torch.empty(pn*pk//2,device="cuda",dtype=torch.uint8),
                         sfb=torch.empty(pn*pk//16,device="cuda",dtype=torch.uint8),previous=torch.zeros(1,device="cuda",dtype=torch.int32),
                         executed_bits=torch.zeros(1,device="cuda",dtype=torch.int32),changed=torch.zeros_like(width))
        else:
            plan=replace(plan,cached=torch.empty(pn*pk,device="cuda",dtype=torch.uint8),
                         previous=torch.zeros(1,device="cuda",dtype=torch.int32),executed_bits=torch.zeros(1,device="cuda",dtype=torch.int32))
        width.fill_(bit)
        output=h.project(trial,plan,x,width,"nvfp4" if low else "e4m3")
        unit=4.**(-i)
        real=torch.addcmul(bank.center[:,g].float(),q.float()*unit-(2.-.5*unit),bank.scale[:,g].float()).bfloat16()
        peak=real.abs().max().float()
        gain=torch.where(peak>0,peak/2688.,1.) if low else peak.clamp_min(1.e-9)/448.
        actual_gain=plan.rtx_gains[i] if low else plan.gains[i]
        torch.testing.assert_close(actual_gain,gain,rtol=0,atol=0)
        if low:
            # Use the original 5090 transcode, then mask logical tails
            # independently of the GPU adapter under test.
            from cogact_ffn.native import _load,P,I
            lib=Path(bank.route.strict_oracle)
            oracle=_load(lib,"pi05_qg128_transcode",[P]*6+[I]*6+[P])
            data=torch.empty_like(plan.payload)
            sfb=torch.empty_like(plan.sfb)
            rc=oracle(*(v.data_ptr() for v in original),gain.data_ptr(),data.data_ptr(),sfb.data_ptr(),
                      pk,pn,pk,pn,bit,0,stream)
            if rc: raise RuntimeError(f"Original RTX pack CUDA error {rc}")
            shaped=data.view(pn,pk//2)
            shaped[n:]=0
            shaped[:n,(k+1)//2:]=0
            if k%2: shaped[:n,k//2]&=15
            rr=torch.arange(pn,device="cuda")[:,None]
            gg=torch.arange(pk//16,device="cuda")[None,:]
            sw=(rr//128*(pk//64)+gg//4)*512+rr%32*16+(rr//32%4)*4+gg%4
            sfb[sw[(rr>=n)|(gg>=(k+15)//16)]]=0
            if not torch.equal(plan.payload,data) or not torch.equal(plan.sfb,sfb):
                raise ValueError(f"RTX real-weight NVFP4 payload/SFB mismatch at {n}x{k} W{bit}")
            a=expand(trial.activation,trial.sfa,rows,pk)
            b=expand(data,sfb,pn,pk)
            bias=(h.bias.float() if h.bias is not None else torch.zeros(pn,device="cuda"))
            expected=torch.addmm(bias,a,b.T,alpha=float(gain)).bfloat16()[:,:n]
        else:
            data=torch.zeros((pn,pk),dtype=torch.uint8,device="cuda")
            data[:n,:k]=(real.float()*gain.reciprocal()).clamp(-448,448).to(torch.float8_e4m3fn).view(torch.uint8)
            if not torch.equal(plan.cached.view(pn,pk),data):
                raise ValueError(f"Real-weight E4M3 payload mismatch at {n}x{k} W{bit}")
            a=trial.activation[:rows*pk].view(torch.float8_e4m3fn).float().view(rows,pk)
            b=data.view(torch.float8_e4m3fn).float()
            expected=((a@b.T)*trial.alpha).bfloat16()
            if h.bias is not None: expected.add_(h.bias)
            expected=expected[:,:n]
        delta=(output.float()-expected.float()).abs()
        torch.testing.assert_close(output,expected,rtol=.03,atol=.035)
        if int(plan.executed_bits)!=bit: raise ValueError("Strict packet used a different depth")
        results.append(dict(width=bit,arithmetic="NVFP4" if low else "E4M3",true_logical_gain=float(gain),
                            mismatched_weight_bytes=0,output_max_abs=float(delta.max())))
    return dict(logical_nk=[n,k],native_nk=[pn,pk],rows=rows,checkpoint_weight=True,
                reference="RTX low / independent E4M3 byte codes then dense unpacked accumulation",checks=results)

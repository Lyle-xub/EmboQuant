"""W2/W4 RTX operand rules on Thor, with the scalar gain applied before BF16 output and bias."""

import ctypes as ct
from copy import copy
from dataclasses import replace
from pathlib import Path

import torch

from .native import _call,_load,I,P
from .nvfp4 import NativeNVFP4


class NativeRtxLow(NativeNVFP4):
    def __init__(self, native_pack, package, build, max_rows=512):
        super().__init__(native_pack,package,max_rows=max_rows)
        build = Path(build)
        self._rtx_peak = _load(build/"liblow.so","live_rtx_gains",[P]*4+[I,P])
        self._rtx_pack = _load(build/"liblow.so","live_rtx_low",[P]*11+[I,I,P])
        self._rtx_activation = _load(build/"liblow.so","live_rtx_activation",[P,I,P,P,P,I,P])
        self._rtx_multiply = _load(build/"libbias.so","live_rtx_bias_gemm",[P]*6+[I]*3+[P,P,ct.c_size_t,P])
        self.unit = torch.ones(1,dtype=torch.float32,device=self.device)
        self.alpha = torch.empty_like(self.unit)
        self.workspace = torch.empty(4*1024**2,device=self.device,dtype=torch.uint8)
        self.gain_bytes = 0

    @torch.inference_mode()
    def prepare(self, words, scale, center, cache=True):
        bank = super().prepare(words,scale,center,cache)
        bank.rtx_gains = torch.empty(4,device=self.device,dtype=torch.float32)
        _call(self._rtx_peak,words.data_ptr(),scale.data_ptr(),center.data_ptr(),bank.rtx_gains.data_ptr(),
              words.shape[1]*words.shape[2],torch.cuda.current_stream(self.device).cuda_stream)
        self.gain_bytes += bank.rtx_gains.nbytes
        return bank

    def prepare_padded(self, words, scale, center, logical_k, cache=True):
        raise ValueError("RTX low-bit source expects 128-aligned N/K; use the qualified Thor padded plan for SigLIP")

    @torch.inference_mode()
    def project(self, x, plan, selected_bits, bias=None):
        _,n,kw = plan.words.shape
        k,rows = kw*16,x.numel()//(kw*16)
        if (x.device!=self.device or x.dtype!=torch.bfloat16 or x.shape[-1]!=k
                or not x.is_contiguous() or not 0<rows<=self.max_rows
                or selected_bits.device!=self.device or selected_bits.dtype!=torch.int32 or selected_bits.numel()!=1):
            raise ValueError("Invalid RTX low-width projection operands")
        if bias is not None and (bias.device!=self.device or bias.dtype!=torch.bfloat16 or bias.shape!=(n,)):
            raise ValueError("Invalid RTX low-width BF16 bias")
        self.started = True
        stream = torch.cuda.current_stream(self.device).cuda_stream
        payload = self.payload if plan.payload is None else plan.payload
        sfb = self.sfb if plan.sfb is None else plan.sfb
        prev = 0 if plan.previous is None else plan.previous.data_ptr()
        _call(self._rtx_pack,plan.words.data_ptr(),plan.scale.data_ptr(),plan.center.data_ptr(),
              selected_bits.data_ptr(),prev,plan.rtx_gains.data_ptr(),self.alpha.data_ptr(),
              payload.data_ptr(),sfb.data_ptr(),plan.executed_bits.data_ptr(),plan.changed.data_ptr(),n,k,stream)
        _call(self._rtx_activation,x.data_ptr(),k,self.activation.data_ptr(),self.sfa.data_ptr(),
              self.unit.data_ptr(),rows,stream)
        y = torch.empty((*x.shape[:-1],n),device=self.device,dtype=torch.bfloat16)
        tile=self.tiles.get((rows,n,k))
        if bias is None and tile is not None:
            _call(self.tile_gemm,self.activation.data_ptr(),self.sfa.data_ptr(),payload.data_ptr(),sfb.data_ptr(),
                  y.data_ptr(),rows,n,k,tile,self.tile_workspace.data_ptr(),self.tile_workspace.nbytes,
                  self.alpha.data_ptr(),stream)
        else:
            b = self.zero if bias is None else bias
            _call(self._rtx_multiply,self.activation.data_ptr(),self.sfa.data_ptr(),payload.data_ptr(),sfb.data_ptr(),
                  b.data_ptr(),y.data_ptr(),rows,n,k,self.alpha.data_ptr(),self.workspace.data_ptr(),self.workspace.nbytes,stream)
        return y

    def memory(self):
        return {**super().memory(), "weight_gain_bytes":self.gain_bytes, "gemm_workspace_bytes":self.workspace.nbytes,
                "activation_and_selected_gain_bytes":self.unit.nbytes+self.alpha.nbytes}

    @torch.inference_mode()
    def qualify_gain_tile(self, plan, rows):
        """Compare one real Llama weight at W2/W4 to the fused-gain stock GEMM before timed capture."""
        _,n,kw=plan.words.shape
        shape=(rows,n,kw*16)
        if shape not in self.tiles:
            raise ValueError("Select this tile from the measured campaign first")
        trial_engine=copy(self)
        gen=torch.Generator(device=self.device).manual_seed(3103+n+kw)
        x=torch.randn(rows,kw*16,device=self.device,generator=gen,dtype=torch.bfloat16)*.25
        w=torch.zeros(1,dtype=torch.int32,device=self.device)
        packet=replace(plan,payload=torch.empty(n*kw*8,dtype=torch.uint8,device=self.device),
                       sfb=torch.empty(n*kw,dtype=torch.uint8,device=self.device),previous=torch.zeros_like(w),
                       executed_bits=torch.empty_like(w),changed=torch.empty_like(w))
        result=[]
        for bits in (2,4):
            w.fill_(bits)
            trial_engine.tiles={}
            raw=trial_engine.project(x,packet,w)
            trial_engine.tiles=self.tiles
            got=trial_engine.project(x,packet,w)
            errors=int((raw!=got).sum())
            if errors or not bool(torch.isfinite(got).all()):
                raise ValueError(f"Real bank {shape} W{bits} fused-gain tile differs at {errors} BF16 outputs")
            result.append({"bits":bits,"true_weight_gain":float(packet.rtx_gains[bits//2-1]),"bf16_differences":errors})
        return {"shape_mnk":shape,"tile":self.tiles[shape],"comparison":result}

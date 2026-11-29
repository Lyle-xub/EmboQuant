"""One-bank direct BF16 MoBiQuant branches for the anchored π0.5 two-band D2."""

import ctypes as ct
import hashlib
import os
from pathlib import Path

import torch

from pi05_qg128_gate_band import BandBank


GATE = "encoder_ffn_gate_up_w"
DOWN = "encoder_ffn_down_w"
ACTION = frozenset(("decoder_attn_qkv_w", "decoder_attn_o_w", "decoder_ffn_gate_up_w", "decoder_ffn_down_w"))
GEMMA_FFN = frozenset((GATE, DOWN))
ALIGNED_PREFIX = frozenset(("encoder_attn_qkv_w", "encoder_attn_o_w", "encoder_multi_modal_projector_w",
                            "vision_attn_qkv_w", "vision_attn_o_w"))
SCOPES = {
    "disabled": frozenset(),
    "action": ACTION,
    "gemma-ffn": GEMMA_FFN,
    "action+gemma-ffn": ACTION | GEMMA_FFN,
    "aligned": ACTION | GEMMA_FFN | ALIGNED_PREFIX,
}
NATIVE_SHA256 = "720d0173896e79ec6fc7de0557ea47009be1d8ada709de6d52d268603366b6ce"
NATIVE_CUBIN_SHA256 = "f5812399c524d5200e94c0f524548aea79ac11aae7f8b079a50db865277be262"
STREAM_OP = "flashrt_slice_bf16_variant"


def file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class DirectA16Bank(BandBank):
    """The default arm stays exact. Opt-in scopes share the original resident QG128 tensors."""

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        fragment_root=Path(os.environ["QMQ_PI05_NATIVE_FRAGMENT_ROOT"])
        library=fragment_root/"flash_rt/libflashrt_slice_sm120.so"
        cubin=library.with_suffix(".cubin")
        if (file_sha(library),file_sha(cubin))!=(NATIVE_SHA256,NATIVE_CUBIN_SHA256):
            raise ValueError("The verified native slice kernel or executable changed")
        self.direct_a16_library=library
        self.direct_a16_cubin=cubin
        self.direct_a16_backend=ct.CDLL(str(library))
        self.direct_a16_kernel=getattr(self.direct_a16_backend,STREAM_OP)
        p,i=ct.c_void_p,ct.c_int
        self.direct_a16_kernel.argtypes=[p]*6+[i]*5+[p,i]
        self.direct_a16_kernel.restype=i
        self.direct_a16_scope="disabled"
        self.direct_capture_receipts=None

    def direct_metadata(self):
        return dict(backend=STREAM_OP,library=str(self.direct_a16_library),library_sha256=NATIVE_SHA256,
                    cubin=str(self.direct_a16_cubin),cubin_sha256=NATIVE_CUBIN_SHA256,
                    resident_weight_copy_bytes=0,activation_dtype="torch.bfloat16",accumulation_dtype="FP32",
                    scope=self.direct_a16_scope,
                    selected_names=sorted(SCOPES[self.direct_a16_scope]),fixed_action_out="original A4/NVFP4",
                    switched_terminal_contract="BF16 AdaRMS, then original A4 packet for the retained action-out",
                    retired_only_from_launch="old low precision transcode, activation pack, and low GEMM in switched scopes")

    def _switch_direct(self,name,bits):
        return bits in (2,4) and name in SCOPES[self.direct_a16_scope]

    def _direct_action_step(self):
        active=self.active
        return active is not None and active[0]=="action" and self._switch_direct("decoder_attn_qkv_w",active[2])

    def is_inline(self,name,bits):
        # Use the existing prefetch plan to suppress these specific weight transcodes.
        return self._switch_direct(name,bits) or super().is_inline(name,bits)

    def launch(self,site,activation,output,rows,stream):
        name,layer=site[:2]
        bits=self.width(name,layer)
        if not self._switch_direct(name,bits):
            return super().launch(site,activation,output,rows,stream)
        if self.plan is not None and self.plan[self.position]!=(name,layer,rows,bits):
            raise ValueError(("The direct W2/W4 site is out of original transcode order",name,layer,rows,bits))
        self.current_slot=self.position%2 if self.plan is not None else 0
        self.launch_direct(site,activation,output,rows,bits,stream)
        if self.route_log is not None:
            self.route_log.append((name,layer,bits))
        self.advance_group()

    def launch_direct(self,site,activation,output,rows,bits,stream):
        name,layer,(k,n,pk),*_=site
        source=self.sources[name,layer]
        if (k,n,pk)!=(source.k,source.n,k) or k%128 or n%8 or source.words.shape!=(4,k//16,n) or \
                source.scale.shape!=source.center.shape or source.scale.shape!=(k//128,n):
            raise ValueError(("The direct kernel cannot consume this site without repacking",name,layer,rows,k,n,pk))
        if not (source.words.dtype==torch.int32 and source.scale.dtype==source.center.dtype==torch.bfloat16) or \
                not all(t.is_contiguous() for t in (source.words,source.scale,source.center)):
            raise ValueError("The established canonical QG128 backing tensor types changed")
        weights=source.words.data_ptr()
        scale=source.scale.data_ptr()
        center=source.center.data_ptr()
        variant=0
        self.call(self.direct_a16_kernel,activation,weights,scale,center,None,output,rows,n,k,pk,bits,stream,variant)
        if self.direct_capture_receipts is not None:
            stage,index,slot,fixed=self._receipt_scope(name,layer)
            data=dict(stage=stage,index=index,slot=slot,fixed=fixed,projection=name,layer=layer,bits=bits,rows=rows,k=k,n=n,
                      words_ptr=weights,scale_ptr=scale,center_ptr=center,activation_ptr=activation,output_ptr=output,
                      active_weight_slices=bits//2,variant=variant,kernel_family="slice_mma_sm120",actual_backing="shared QG128")
            self.direct_capture_receipts.append(data)

    def _receipt_scope(self,name,layer):
        if layer is None:
            if name!="encoder_multi_modal_projector_w":
                raise ValueError(("Unexpected fixed projection in the direct BF16 scope",name))
            return "prefix",None,None,True
        stage,index,_=self.active
        return stage,index,{"vision":0,"prefix":27,"action":45}[stage]+index,False

    def prefix_geglu(self,layer,merged,out,rows,hidden,stream):
        if self._switch_direct(GATE,self.width(GATE,layer)):
            if self.pending_gate is not None or self.pending_down is not None:
                raise ValueError("Direct Gemma FFN unexpectedly inherited a low-activation pack")
            return self.fvk.gate_geglu_merged(merged,out,rows,hidden,stream=stream)
        return super().prefix_geglu(layer,merged,out,rows,hidden,stream)

    def _assert_no_action_pack(self):
        if self.next_act is not None or self.partial is not None or self.residual_norm.pending is not None:
            raise ValueError("The direct BF16 action branch still has an A4/A8 producer or consumer")

    def norm(self,x,weight,style,out,gate,m,k,eps,stream):
        if self._direct_action_step():
            self._assert_no_action_pack()
            return self.fvk.ada_rms_norm_style(x,weight,style,out,gate,m,k,eps,stream=stream)
        return super().norm(x,weight,style,out,gate,m,k,eps,stream)

    def geglu(self,merged,out,m,hidden,stream):
        if self._direct_action_step():
            self._assert_no_action_pack()
            return self.fvk.gate_geglu_merged(merged,out,m,hidden,stream=stream)
        return super().geglu(merged,out,m,hidden,stream)

    def residual(self,residual,out,gate,count,stream):
        if self._direct_action_step():
            self._assert_no_action_pack()
            return self.fvk.gate_mul_residual(residual,out,gate,count,stream=stream)
        return super().residual(residual,out,gate,count,stream)

    def install_direct_consumers(self):
        """BF16 RoPE consumes a direct projection output instead of the anchored packed partials."""
        chain=self.chain
        for name in ("qkv_split_rope","qkv_split_rope_devpos"):
            previous=getattr(chain,name)
            native=getattr(self.fvk,name)

            def route(*args,_previous=previous,_native=native,**kwargs):
                if self._direct_action_step():
                    self._assert_no_action_pack()
                    return _native(*args,**kwargs)
                return _previous(*args,**kwargs)

            setattr(chain,name,route)

        original_final=chain.final_norm

        def final_norm(x,weight,style,out,gate,rows,width,eps,stream):
            if not self._direct_action_step():
                return original_final(x,weight,style,out,gate,rows,width,eps,stream)
            self._assert_no_action_pack()
            self.fvk.ada_rms_norm_style(x,weight,style,out,gate,rows,width,eps,stream=stream)
            slot=self.prepare_packet(out,width,width,rows,stream)
            self.next_act=(out,width,self.scales[slot].data_ptr(),False)

        chain.final_norm=final_norm

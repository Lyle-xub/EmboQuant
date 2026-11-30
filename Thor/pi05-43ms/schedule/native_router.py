"""Insert CUDA conditionals at the original Thor SigLIP, prefix and denoise loops."""
from collections import Counter
from functools import partial
from unittest.mock import patch

import torch

from bindings.qmq_bindings import pi05 as pi05_native

WIDTHS=(2,4,6,8)
STAGE=slice(27,45)
NAME_GROUPS={
    "vision":("_sig_qkv_w","_sig_o_w","_sig_up_w","_sig_down_w"),
    "prefix":("_enc_qkv_w","_enc_o_w","_enc_gu_w","_enc_d_w"),
    "action":("_dec_qkv_flat","_dec_o_flat","_dec_gu_flat","_dec_d_flat"),
}


def route_wrap(fn, stage, visit):
    from routed_stages import STAGES

    implementation = STAGES[stage]
    if fn.__name__ != implementation.__name__:
        raise ValueError(f"Unexpected stage function {fn.__name__!r} for {stage}")
    return partial(implementation, dispatch=visit)


class OpaqueAddress:
    """An identity used only by the Python dispatch map during capture."""
    def __init__(self, pointer):
        self.ptr=pointer

    def data_ptr(self):
        return self.ptr


class NativeRouter:
    def __init__(self,run,dense,frontend,weights,scales):
        self.dense=dense
        self.f=frontend
        self.by_ptr={}
        self.banks=weights
        self.active=None
        self.width=None
        self.slot=None
        self.counts=Counter()
        self.graphs=[]
        self.picked=torch.zeros(55,dtype=torch.int32,device="cuda")
        self.executed=torch.zeros_like(self.picked)
        self.force=torch.full_like(self.picked,-1)
        self.network,self.scales,self.bias=[torch.as_tensor(x,device="cuda",dtype=torch.float32) for x in scales]
        self.api = pi05_native(run)
        self.enc_scale=frontend._enc_calib_scales.detach().cpu().tolist()
        self.ae_scale=frontend._ae_calib_scales.detach().cpu().view(10,18,4).tolist()
        self.vision_seen=(0,)
        self.bind_addresses()

    def bind_addresses(self):
        f=self.f
        for stage,fields in NAME_GROUPS.items():
            for index,field in enumerate(fields):
                original=getattr(f,field)
                if stage=="action":
                    base=original.data_ptr()
                    for layer in range(18):
                        w=self.banks[stage,layer,index]
                        self.by_ptr[base+layer*w.k*w.n]=w
                    setattr(f,field,OpaqueAddress(base))
                    continue
                for layer,t in enumerate(original):
                    key=stage,layer,index
                    w=self.banks.get(key)
                    if w is not None:
                        self.by_ptr[t.data_ptr()]=w
                setattr(f,field,[OpaqueAddress(t.data_ptr()) for t in original])
        if len(self.by_ptr)!=249:
            raise ValueError(f"Unexpected routed projection count {len(self.by_ptr)}")

    def project(self,a,b,y,m,n,k,stream,bias=None,epilogue=None):
        w=self.by_ptr[b]
        bits=self.width
        if bits is None:
            raise ValueError("Routed projection ran outside a layer or denoise route")
        if w.stage=="vision":
            scale=1.
        elif w.stage=="prefix":
            scale=self.enc_scale[w.layer*4+w.projection]
        else:
            s=self.slot-45
            if not 0<=s<10:
                raise ValueError("Action GEMM outside the denoise route")
            scale=self.ae_scale[s][w.layer][w.projection]
        self.dense.project(w,bits,a,y,m,n,k,scale,stream,bias,epilogue)
        if self.active is not None:
            self.counts[(w.stage,bits)]+=1

    def capture_pipeline(self):
        import flash_rt.frontends.torch.pi05_thor as native

        owner=self
        f=self.f
        original_gemm=f._gemm
        original_fvk=native.fvk
        class GemmOps:
            def __getattr__(self,name):
                return getattr(original_gemm,name)
            def fp8_nn_bias(self,a,b,y,bias,m,n,k,alpha,s):
                owner.project(a,b,y,m,n,k,s,bias,0)
            def fp8_nn_bias_res(self,a,b,y,bias,m,n,k,alpha,s):
                owner.project(a,b,y,m,n,k,s,bias,2)
            def fp8_nn_gelu_bias(self,a,b,y,bias,m,n,k,alpha,s):
                owner.project(a,b,y,m,n,k,s,bias,1)
        class Kernels:
            def __getattr__(self,name):
                return getattr(original_fvk,name)
            def cutlass_fp8_sq(self,a,b,y,m,n,k,alpha,beta,s):
                if beta!=0:
                    raise ValueError("Unexpected native prefix GEMM beta")
                owner.project(a,b,y,m,n,k,s)
            cutlass_fp8_t1=cutlass_fp8_sq
            cutlass_fp8_wide=cutlass_fp8_sq
            def fp8_gemm_descale_fp16(self,a,b,y,m,n,k,activation_scale,weight_scale,s):
                owner.project(a,b,y,m,n,k,s)

        class Graph:
            def __init__(self):
                self.handle = None
                self.nodes = 0
                self.seen=[]
                self.replays=0
            def capture_begin(self):
                if owner.active is not None:
                    raise ValueError("Unfinished routed capture")
                self.stream=torch.cuda.current_stream()
                self.handle = owner.api.create_graph(self.stream.cuda_stream)
                owner.dense.check(owner.api.ir_start(self.handle), "Start QMQ graph capture")
                owner.active=self
            def capture_end(self):
                owner.dense.check(owner.api.ir_stop(self.handle), "End QMQ graph capture")
                self.nodes = owner.api.instantiate_graph(self.handle)
                owner.active=None
                owner.graphs.append(self)
            def replay(self):
                current=torch.cuda.current_stream()
                self.stream.wait_stream(current)
                owner.dense.check(owner.api.ir_replay(self.handle), "Replay QMQ graph")
                current.wait_stream(self.stream)
                self.replays+=1
            def close(self):
                if self.handle is not None:
                    owner.dense.check(owner.api.ir_delete(self.handle), "Close QMQ graph")
                    self.handle = None

        f._siglip_graph=f._siglip_u8_graph=f._enc_ae_graph=None
        replacements={name:route_wrap(getattr(native,name),stage,self.visit) for name,stage in
                      (("siglip_forward","vision"),("encoder_forward","prefix"),("decoder_forward","action"))}
        with patch.multiple(native,fvk=Kernels(),**replacements),patch.object(f,"_gemm",GemmOps()), \
             patch.object(torch.cuda,"CUDAGraph",Graph):
            f._capture_siglip_graph()
            f._capture_enc_ae_graph()
        expected=[list(range(27)),list(range(27)),list(range(27,55))]
        if [g.seen for g in self.graphs]!=expected or not all(g.nodes for g in self.graphs):
            raise ValueError("Graph coverage did not contain all 55 original slots")

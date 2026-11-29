"""Insert CUDA conditionals at the original Thor SigLIP, prefix and denoise loops."""
import ast
from collections import Counter
import ctypes as ct
import inspect
from unittest.mock import patch

import torch

from router_helpers import ConditionalBackend

P=ct.c_void_p
I=ct.c_int
WIDTHS=(2,4,6,8)
STAGE=slice(27,45)
NAME_GROUPS={
    "vision":("_sig_qkv_w","_sig_o_w","_sig_up_w","_sig_down_w"),
    "prefix":("_enc_qkv_w","_enc_o_w","_enc_gu_w","_enc_d_w"),
    "action":("_dec_qkv_flat","_dec_o_flat","_dec_gu_flat","_dec_d_flat"),
}


def route_wrap(fn, stage, visit):
    """Keep every upstream operation and replace only the host loop's body boundary."""
    tree=ast.parse(inspect.getsource(fn))
    compiled=tree.body[0]

    def install(nodes, variable, slot, n):
        target=[node for node in nodes if isinstance(node,ast.For) and
                isinstance(node.target,ast.Name) and node.target.id==variable]
        if len(target)!=1:
            raise ValueError(f"Changed FlashRT {stage} iteration boundary")
        loop=target[0]
        closure=ast.parse("def run_selected():\n    pass").body[0]
        closure.body=loop.body
        replace=ast.parse(f"_dispatch({stage!r},{slot},x,{n},run_selected,stream)").body[0]
        loop.body=[closure,replace]
        return loop
    if stage=="vision":
        install(compiled.body,"l","l","S*D")
    elif stage=="prefix":
        install(compiled.body,"l","l","Se*D")
    else:
        steps=[x for x in compiled.body if isinstance(x,ast.For) and isinstance(x.target,ast.Name) and x.target.id=="s"]
        if len(steps)!=1:
            raise ValueError("Changed FlashRT denoise loop")
        layers=[x for x in steps[0].body if isinstance(x,ast.For) and isinstance(x.target,ast.Name) and x.target.id=="l"]
        if len(layers)!=1:
            raise ValueError("Changed FlashRT action layer loop")
        loop=layers[0]
        closure=ast.parse("def run_selected():\n    pass").body[0]
        closure.body=[loop]
        here=steps[0].body.index(loop)
        steps[0].body[here:here+1]=[closure,ast.parse("_dispatch('action',s,x,S*D,run_selected,stream)").body[0]]
    env=dict(fn.__globals__,_dispatch=visit)
    exec(compile(ast.fix_missing_locations(tree),inspect.getsourcefile(fn),"exec"),env)
    return env[fn.__name__]


class OpaqueAddress:
    """An identity used only by the Python dispatch map during capture."""
    def __init__(self, pointer):
        self.ptr=pointer

    def data_ptr(self):
        return self.ptr


class NativeRouter:
    def __init__(self,run,dense,frontend,weights,forced,scales,scope):
        self.dense=dense
        self.f=frontend
        self.scope=scope
        self.by_ptr={}
        self.allowed={}
        self.banks=weights
        self.active=None
        self.width=None
        self.slot=None
        self.counts=Counter()
        self.graphs=[]
        self.arm=scope
        self.picked=torch.zeros(55,dtype=torch.int32,device="cuda")
        self.executed=torch.zeros_like(self.picked)
        self.force=torch.full_like(self.picked,-1)
        self.locked=torch.from_numpy(forced//2-1).to(device="cuda",dtype=torch.int32)
        self.network,self.scales,self.bias=[torch.as_tensor(x,device="cuda",dtype=torch.float32) for x in scales]
        for i,observed in enumerate(forced.T):
            self.allowed[i]=tuple(sorted(set(int(x) for x in observed))) if scope=="scoped" else WIDTHS
        self.api=ConditionalBackend(run/"build"/getattr(dense,"router_binary","librouter_fp16.so"))
        self.api.lib.ir_activation_mlp_switch.argtypes=[P,P,I,P,P,P,I,P,P,P,ct.POINTER(P)]
        self.api.lib.ir_activation_mlp_switch.restype=I
        self.api.lib.ir_delete.argtypes=[P]
        self.api.lib.ir_delete.restype=I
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

    def visit(self,stage,index,pointer,count,body,stream):
        slot={"vision":0,"prefix":27,"action":45}[stage]+index
        old_width,old_slot=self.width,self.slot
        self.slot=slot
        allowed=self.allowed[slot]
        if self.active is None:
            try:
                self.width=allowed[-1]
                return body()
            finally:
                self.width,self.slot=old_width,old_slot
        graph=self.active
        if stream!=graph.stream.cuda_stream:
            raise ValueError("Routed segment ran on the wrong capture stream")
        graph.seen.append(slot)
        self.api("ir_stop",graph.handle)
        bodies=(P*4)()
        self.api("ir_activation_mlp_switch",graph.handle,pointer,count,self.network.data_ptr(),self.scales.data_ptr(),
                 self.bias.data_ptr(),slot,self.picked.data_ptr(),None,self.force.data_ptr()+slot*4,bodies)
        for requested,branch in zip(WIDTHS,bodies,strict=True):
            if requested in allowed:
                physical=requested
            else:
                physical=min(allowed,key=lambda w:(abs(w-requested),w))
            self.width=physical
            self.api("ir_branch_start",stream,branch)
            body()
            self.api("ir_record",self.executed.data_ptr(),slot,physical,stream)
            self.api("ir_branch_stop",stream)
        self.api("ir_start",graph.handle)
        self.width,self.slot=old_width,old_slot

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
                self.handle=P()
                self.nodes=ct.c_size_t()
                self.seen=[]
                self.replays=0
            def capture_begin(self):
                if owner.active is not None:
                    raise ValueError("Unfinished routed capture")
                self.stream=torch.cuda.current_stream()
                owner.api("ir_new",ct.byref(self.handle),self.stream.cuda_stream)
                owner.api("ir_start",self.handle)
                owner.active=self
            def capture_end(self):
                owner.api("ir_stop",self.handle)
                owner.api("ir_instantiate",self.handle,ct.byref(self.nodes))
                owner.active=None
                owner.graphs.append(self)
            def replay(self):
                current=torch.cuda.current_stream()
                self.stream.wait_stream(current)
                owner.api("ir_replay",self.handle)
                current.wait_stream(self.stream)
                self.replays+=1
            def close(self):
                owner.api("ir_delete",self.handle)

        f._siglip_graph=f._siglip_u8_graph=f._enc_ae_graph=None
        replacements={name:route_wrap(getattr(native,name),stage,self.visit) for name,stage in
                      (("siglip_forward","vision"),("encoder_forward","prefix"),("decoder_forward","action"))}
        with patch.multiple(native,fvk=Kernels(),**replacements),patch.object(f,"_gemm",GemmOps()), \
             patch.object(torch.cuda,"CUDAGraph",Graph):
            f._capture_siglip_graph()
            f._capture_enc_ae_graph()
        expected=[list(range(27)),list(range(27)),list(range(27,55))]
        if [g.seen for g in self.graphs]!=expected or not all(g.nodes.value for g in self.graphs):
            raise ValueError("Graph coverage did not contain all 55 original slots")

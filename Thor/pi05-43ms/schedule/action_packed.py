from pathlib import Path
"""Use the existing Thor register-fed QG128 path at native AE geometry."""
from bindings.qmq_bindings import pi05 as pi05_native
import json

import torch

from overlap_dense import OverlappedDense


class HybridDense(OverlappedDense):
    def __init__(self,run):
        super().__init__(run,hybrid=True)
        native = pi05_native(run)
        self.layout = native.skinny_a16_pack
        self.action = native.thor_action_register
        self.from_a8 = native.thor_action_a8_to_bf16
        self.to_half = native.thor_action_bf16_to_half
        arc=Path(__file__).resolve().parents[1]/"config/action.json"
        selected=json.loads(arc.read_text())
        names=("qkv","o","gate_up","down")
        self.action_cfg={(i,int(width)):tuple(variant) for i,name in enumerate(names)
                         for width,variant in selected[name].items()}
        self.a16=torch.empty(10*4096,dtype=torch.bfloat16,device="cuda")
        self.y16=torch.empty(10*8192,dtype=torch.bfloat16,device="cuda")
        self.scratch=torch.empty(10*8192*8,dtype=torch.float32,device="cuda")
        self.counters=torch.zeros(512,dtype=torch.int32,device="cuda")

    def prepare_weight(self,x,stage,layer,projection,widths,scope):
        w=super().prepare_weight(x,stage,layer,projection,widths,scope)
        if stage!="action":
            return w
        k,n=w.k,w.n
        groups,nt=k//128,n//8
        packed=torch.empty((4,nt,groups,32,2),dtype=torch.int32,device="cuda")
        self.check(self.layout(w.words.data_ptr(),packed.data_ptr(),n,k,torch.cuda.current_stream().cuda_stream),
                   "Retile QG128 action representation")
        w.words=packed.permute(1,2,0,3,4).contiguous()
        s,z=(v.view(groups,nt,8).permute(1,0,2) for v in (w.scale,w.center))
        w.scale=torch.stack((s,z),dim=-1).contiguous()
        w.center=None
        return w

    def project(self,w,bits,a,y,m,n,k,scale,stream,bias=None,epilogue=None):
        if w.stage!="action":
            return super().project(w,bits,a,y,m,n,k,scale,stream,bias,epilogue)
        if m!=10 or k!=w.k or n!=w.n or bias is not None:
            raise ValueError("Unexpected action-expert geometry")
        tile,split=self.action_cfg[w.projection,bits]
        self.check(self.from_a8(a,self.a16.data_ptr(),scale,m*k,stream),"Unpack native FP8 action input")
        self.check(self.action(self.a16.data_ptr(),w.words.data_ptr(),w.scale.data_ptr(),w.scale.data_ptr(),
                               self.y16.data_ptr(),self.scratch.data_ptr(),self.counters.data_ptr(),
                               n,k,bits,tile,split,0,0,stream),"Register-fed QG128 action GEMM")
        self.check(self.to_half(self.y16.data_ptr(),y,m*n,stream),"Return action GEMM as FP16")

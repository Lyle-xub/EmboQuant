"""Allocator-aware child graphs for the Xubo MoBiQuant activation router."""

import ctypes as ct
from pathlib import Path
import os
from contextlib import contextmanager,nullcontext

import numpy as np
import torch

from router_helpers import ConditionalBackend


WIDTHS=(2,4,6,8)
VLM_SLOT_PREFIXES=("qwen3vl_vit_forward.", "qwen3vl_llm_forward.")


class RoutedCapture:
    def __init__(self,port,stream,*,audit=False,weight_plan=None,conditional=True):
        self.port,self.stream=port,stream
        self.audit=audit
        self.conditional=conditional
        self.vlm_floor4=os.environ.get("QG128_GROOT_VLM_FLOOR4")=="1"
        self.dispatch=os.environ.get("QG128_ROUTER_DISPATCH","switch")
        if self.dispatch not in ("switch","preferred","device-tail"):
            raise ValueError(f"Unknown GPU router dispatch {self.dispatch}")
        root=Path(os.environ["QG128_PORT"])
        self.api=ConditionalBackend(Path(os.environ.get("QG128_ROUTER_GRAPH_LIBRARY",root/"build/libqg128_port_graph.so")))
        p,i=ct.c_void_p,ct.c_int
        entries=[
            ("ir_activation_mlp_switch",[p,p,i,p,p,p,i,p,p,p,ct.POINTER(p)]),
            ("ir_replay_children",[p,p]),
        ]
        if self.dispatch=="preferred":
            entries.append(("ir_default_or_alternate",[p,p,i,p,p,p,i,p,p,p,i,ct.POINTER(p)]))
        if self.dispatch=="device-tail":
            entries.extend((("ir_device_tail",[p,p,i,p,p,p,i,p,p,p,p,p]),
                            ("ir_device_upload",[p,ct.POINTER(p),ct.POINTER(ct.c_size_t)]),
                            ("ir_device_append",[p,p])))
        if port.device_depth:
            entries.append(("ir_score_depth",[p,i,p,p,p,i,p,p,p,p]))
        if os.environ.get("QG128_COGACT_PREFIX_EVENTS")=="timer":
            entries.append(("ir_stamp_prefix",[p,p]))
        for name,args in entries:
            entry=getattr(self.api.lib,name)
            entry.argtypes=args
            entry.restype=i
        self.raw=stream.cuda_stream
        self.root=self.handle=self.new_graph()
        self.roots=[self.root]
        self.partitions=port.cogact_partitions
        if self.partitions and (weight_plan is not None or not conditional or self.dispatch=="device-tail"):
            raise ValueError("Split replay requires fixed CogACT buffers and a host-launched Graph")
        self.pool=torch.cuda.MemPool()
        self.labels=[]
        self.branches=[]
        self.weight_plan=weight_plan
        self.parent_context=None
        self.parent_open=False
        if weight_plan is not None:
            from qg128_port_prefetch import ProjectionPrefetch
            with torch.cuda.stream(stream):
                def make(plan):
                    return ProjectionPrefetch(port,plan) if plan else None
                self.parent_prefetch=[make(plan) for plan in weight_plan.parents]
                self.branch_prefetch=[
                    {bit:make(weight_plan.branch(i,bit)) for bit in (WIDTHS if conditional else (default,))}
                    for i,(default,_) in enumerate(weight_plan.bodies)
                ]
        self.capacity=128
        self.device_steps=[]
        if self.dispatch=="device-tail":
            self.device_order=torch.zeros((self.capacity,4),dtype=torch.int64,device="cuda")
            self.device_error=torch.zeros(1,dtype=torch.int32,device="cuda")
        self.host_force=torch.full((self.capacity,),-1,dtype=torch.int32)
        self.forced=self.host_force.cuda()
        self.scale=torch.ones(self.capacity,device="cuda")
        self.bias=torch.zeros((self.capacity,4),device="cuda")
        self.desired=torch.full_like(self.forced,-1)
        self.executed=torch.full_like(self.forced,-1)
        self.features=torch.empty((self.capacity,8),device="cuda")
        self.depth_counts={}
        if port.device_depth and audit:
            self.depth_receipts=torch.full((self.capacity,8),-1,device="cuda",dtype=torch.int32)
        with np.load(Path(__file__).with_name("mlp-weights.npz"),allow_pickle=False) as data:
            values=np.concatenate([data[key].astype(np.float32).ravel() for key in ("w1","b1","w2")])
        if values.shape!=(52,):
            raise ValueError("Unexpected router MLP shape")
        self.weights=torch.from_numpy(values).cuda()

    def new_graph(self):
        handle=ct.c_void_p()
        self.api("ir_new",ct.byref(handle),self.raw)
        return handle

    @contextmanager
    def override(self,bits):
        previous=self.port.active_width
        self.port.active_width=bits
        try:
            yield
        finally:
            self.port.active_width=previous

    def capture(self,f):
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream),torch.cuda.use_mem_pool(self.pool):
            self.start_parent()
            try:
                output=f()
            finally:
                if self.parent_open:
                    self.stop_parent()
            count=ct.c_size_t()
            if self.dispatch=="device-tail" and self.conditional:
                order=[]
                total=0
                for children,continuation in reversed(self.device_steps):
                    row=[]
                    for graph in children:
                        entry=ct.c_void_p()
                        self.api("ir_device_append",graph,continuation)
                        self.api("ir_device_upload",graph,ct.byref(entry),ct.byref(count))
                        total+=count.value
                        row.append(entry.value)
                    order.append(row)
                entry=ct.c_void_p()
                self.api("ir_device_upload",self.root,ct.byref(entry),ct.byref(count))
                count.value+=total
                self.device_order[:len(order)].copy_(torch.tensor(order[::-1],dtype=torch.int64))
            else:
                total=0
                for graph in self.roots:
                    self.api("ir_instantiate",graph,ct.byref(count))
                    total+=count.value
                count.value=total
            self.forced.copy_(self.host_force)
        self.nodes=count.value
        return output

    def start_parent(self):
        self.api("ir_start",self.handle)
        self.parent_open=True
        if self.weight_plan is not None:
            prefetch=self.parent_prefetch[len(self.labels)]
            if prefetch is not None:
                self.parent_context=prefetch.active()
                self.parent_context.__enter__()

    def stop_parent(self):
        if self.parent_context is not None:
            self.parent_context.__exit__(None,None,None)
            self.parent_context=None
        self.api("ir_stop",self.handle)
        self.parent_open=False

    def slot(self,name,default_bit):
        slot=len(self.labels)
        if slot>=self.capacity or default_bit not in WIDTHS or name in self.labels:
            raise ValueError((name,slot,default_bit))
        if self.weight_plan is not None and self.weight_plan.labels[slot]!=name:
            raise ValueError(f"Routed prefetch order differs at {name}")
        self.labels.append(name)
        self.host_force[slot]=WIDTHS.index(default_bit)
        return slot

    def transcode(self,name,x,default_bit,func):
        if self.weight_plan is not None or self.port.depth_route is not None:
            raise ValueError("Device-depth capture needs a single prefix stream")
        slot=self.slot(name,default_bit)
        x=x.to(torch.bfloat16).contiguous()
        self.api("ir_score_depth",x.data_ptr(),x.numel(),self.weights.data_ptr(),self.scale.data_ptr(),
                 self.bias.data_ptr(),slot,self.desired.data_ptr(),self.features.data_ptr() if self.audit else None,
                 self.forced.data_ptr()+4*slot,self.raw)
        self.depth_counts[slot]=0

        def next_receipt():
            i=self.depth_counts[slot]
            if i>=8:
                raise ValueError(f"Unexpected projection count in {name}")
            self.depth_counts[slot]=i+1
            return self.depth_receipts[slot,i].data_ptr() if self.audit else None

        self.port.depth_route=(self.desired[slot].data_ptr(),next_receipt)
        try:
            output=func()
        finally:
            self.port.depth_route=None
        expected=4 if ".dino_featurizer." in name else 5
        if self.depth_counts[slot]!=expected:
            raise ValueError((name,expected,self.depth_counts[slot]))
        self.branches.extend(dict(slot=name,bits=bit,table=(bit==default_bit),execution="device-transcode")
                             for bit in WIDTHS)
        return output

    def split(self,name,x,default_bit,func):
        floor=self.vlm_floor4 and name.startswith(VLM_SLOT_PREFIXES)
        if floor and default_bit==2:
            raise ValueError(f"Expected promoted GR00T VLM locked width before capture: {name}")
        slot=self.slot(name,default_bit)
        if slot in self.partitions:
            self.stop_parent()
            self.handle=self.new_graph()
            self.roots.append(self.handle)
            self.start_parent()
        if not self.conditional:
            self.stop_parent()
            self.api("ir_start",self.handle)
            prefetch=self.branch_prefetch[slot][default_bit]
            with (prefetch.active() if prefetch else nullcontext()):
                output=func()
            self.api("ir_stop",self.handle)
            self.start_parent()
            return output
        x=x.to(torch.bfloat16).contiguous()
        self.stop_parent()
        args=(self.handle,x.data_ptr(),x.numel(),self.weights.data_ptr(),self.scale.data_ptr(),
              self.bias.data_ptr(),slot,self.desired.data_ptr(),self.features.data_ptr() if self.audit else None,
              self.forced.data_ptr()+4*slot)
        if self.dispatch=="device-tail":
            children=[self.new_graph() for _ in WIDTHS]
            after=self.new_graph()
            self.api("ir_device_tail",*args,self.device_order[slot].data_ptr(),self.device_error.data_ptr())
            self.device_steps.append((children,after))
        else:
            children=(ct.c_void_p*4)()
            if self.dispatch=="preferred":
                self.api("ir_default_or_alternate",*args,WIDTHS.index(default_bit),children)
            else:
                self.api("ir_activation_mlp_switch",*args,children)
        output=None
        for bit,child in zip(WIDTHS,children,strict=True):
            physical_bit=4 if floor and bit==2 else bit
            if self.dispatch=="device-tail":
                self.api("ir_start",child)
            else:
                self.api("ir_branch_start",self.raw,child)
            prefetch=self.branch_prefetch[slot][physical_bit] if self.weight_plan is not None else None
            try:
                with self.override(None if physical_bit==default_bit else physical_bit),(prefetch.active() if prefetch else nullcontext()):
                    candidate=func()
                if bit==WIDTHS[0]:
                    output=allocate(candidate)
                copy_tensors(output,candidate)
                if self.audit:
                    self.api("ir_record",self.executed.data_ptr(),slot,physical_bit,self.raw)
            finally:
                if self.dispatch=="device-tail":
                    self.api("ir_stop",child)
                else:
                    self.api("ir_branch_stop",self.raw)
            self.branches.append(dict(slot=name,bits=bit,executed_bits=physical_bit,table=(bit==default_bit)))
        if self.dispatch=="device-tail":
            self.handle=after
        self.start_parent()
        return output

    def replay(self):
        if self.audit and self.depth_counts:
            self.executed.fill_(-1)
            self.depth_receipts.fill_(-1)
        outer=torch.cuda.current_stream().cuda_stream
        for graph in self.roots:
            self.api("ir_replay_children",graph,outer)

    def stamp_prefix(self,clock,index):
        self.api("ir_stamp_prefix",clock[index].data_ptr(),self.raw)

    def check_replays(self):
        if self.dispatch=="device-tail":
            status=int(self.device_error.item())
            if status:
                raise RuntimeError(f"Device CUDA Graph launch returned {status}")

    def check(self,locked=True):
        self.check_replays()
        size=len(self.labels)
        picked=(self.host_force[:size]+1)*2
        desired=self.desired[:size].cpu()
        actual=self.executed[:size].cpu()
        expected=desired.clone()
        if self.vlm_floor4:
            vlm=torch.tensor([name.startswith(VLM_SLOT_PREFIXES) for name in self.labels],dtype=torch.bool)
            expected[(desired==2) & vlm]=4
        transcodes={}
        if self.depth_counts:
            reads=self.depth_receipts[:size].cpu()
            for slot,count in self.depth_counts.items():
                packet=reads[slot,:count]
                if not torch.all(packet==desired[slot]) or not torch.all(reads[slot,count:]==-1):
                    raise ValueError(("Incorrect depth in transcode",self.labels[slot],packet,desired[slot]))
                actual[slot]=packet[0]
                transcodes[self.labels[slot]]=packet.tolist()
        if (not self.audit or not torch.equal(expected,actual) or
                (locked and not torch.equal(picked,actual)) or not torch.isin(actual,torch.tensor(WIDTHS)).all()):
            raise ValueError(("Conditional widths were not executed",self.labels,desired,actual))
        features=self.features[:size].cpu()
        if not torch.isfinite(features).all():
            raise ValueError("Router received nonfinite features")
        proof=dict(labels=self.labels,selected=actual.tolist(),feature_rms=features.square().mean().sqrt().item(),
                   nodes=self.nodes,branches=self.branches,dispatch=self.dispatch)
        if self.partitions:
            proof.update(partitions=list(self.partitions),launches_per_query=len(self.roots))
        if self.depth_counts:
            proof.update(transcode_depths=transcodes,conditional_slots=size-len(transcodes))
        if self.weight_plan is not None:
            count=lambda p:0 if p is None else len(p.plan)
            proof["weight_plan"]=dict(parents=[count(p) for p in self.parent_prefetch],
                body=[count(s[int(bit)]) for s,bit in zip(self.branch_prefetch,actual,strict=True)],
                worker_captured=True)
        return proof

    def calibrate(self,cuts):
        cuts=np.asarray(cuts,dtype=np.float32)
        if cuts.shape!=(len(self.labels),3) or not np.isfinite(cuts).all():
            raise ValueError("Calibration output does not match the routed slots")
        gain=1./np.maximum(np.square(cuts[:,1]),np.float32(1.e-8))
        shift=np.concatenate((np.zeros((len(gain),1),dtype=np.float32),
                              -np.cumsum(np.square(cuts)*gain[:,None],axis=1)),axis=1)
        self.scale[:len(gain)].copy_(torch.from_numpy(np.ascontiguousarray(gain)))
        self.bias[:len(gain)].copy_(torch.from_numpy(np.ascontiguousarray(shift)))

    def pin(self,value):
        if value:
            self.forced.copy_(self.host_force)
        else:
            self.forced.fill_(-1)


def allocate(x):
    if x is None:
        return None
    if isinstance(x,torch.Tensor):
        return torch.empty_like(x)
    if isinstance(x,tuple):
        return tuple(allocate(v) for v in x)
    raise TypeError(f"Unexpected router branch output {type(x)}")


def copy_tensors(dst,src):
    if dst is None and src is None:
        return
    if isinstance(dst,torch.Tensor) and isinstance(src,torch.Tensor):
        if dst.shape!=src.shape or dst.dtype!=src.dtype:
            raise ValueError("Conditional branches disagree on output geometry or dtype")
        dst.copy_(src)
        return
    for left,right in zip(dst,src,strict=True):
        copy_tensors(left,right)

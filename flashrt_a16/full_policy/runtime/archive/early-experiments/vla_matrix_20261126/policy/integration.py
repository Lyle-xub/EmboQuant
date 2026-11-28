"""Opt-in projection installation in freshly loaded policies, with no action reuse."""
from collections import Counter,defaultdict
from contextlib import ExitStack
from contextvars import ContextVar
import json
from pathlib import Path
import re
import sys
import time
from unittest.mock import patch
import torch
from torch import nn
from torch.nn import functional as F
from planes import Planes, OLD
from kernel import Projection

sys.path[:0]=[str(OLD/"orchestration"),str(OLD/"models_native"),str(OLD/"humming_lab")]
import model_suite as suite
from adapter import build
from prebound import PreboundAffine
from weight_formats import dequantize

original_install=suite.install
MEASURED_TABLE=Path(__file__).resolve().parents[1]/"evidence/mobi/selection.json"
OBSERVERS=[]
PREPARATION=[]
SELECTORS=[]
ROUTE_AUDIT=[]


class Materialized(nn.Module):
    def __init__(self,w,b,quantized):
        super().__init__()
        self.register_buffer("w",w)
        self.register_buffer("b",b)
        self.quantized=quantized

    def forward(self,x):
        if not self.quantized:return F.linear(x,self.w,self.b)
        dtype=torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else x.dtype
        return F.linear(x.to(self.w.dtype),self.w,self.b).to(dtype)


class Select(nn.Module):
    def __init__(self,default,other):
        super().__init__()
        self.default=default
        self.other=nn.ModuleDict(other)
        self.selected_calls=0
        self.default_calls=0
        SELECTORS.append(self)

    def forward(self,x):
        key=str(x.numel()//x.shape[-1])+"_"+str(x.dtype).split(".")[-1]
        if key in self.other:
            op=self.other[key]
            self.selected_calls+=1
        else:
            op=self.default
            self.default_calls+=1
        return op(x)


class SharedProjection(nn.Module):
    """Keep views of a single projection only within the current enclosing block."""
    def __init__(self,op,widths):
        super().__init__()
        self.op=op;self.widths=widths
        self.slot=ContextVar("current_shared_projection",default=None)
        self.physical_calls=0
        self.logical_calls=0

    def head(self,x,i):
        state=self.slot.get()
        if state is None:raise RuntimeError("A projection was invoked outside its owner")
        self.logical_calls+=1
        item=state.get("pending")
        if item is None or item[0] is not x or i in item[2]:
            values=self.op(x).split(self.widths,dim=-1)
            item=(x,values,set());state["pending"]=item
            self.physical_calls+=1
        item[2].add(i)
        value=item[1][i]
        if len(item[2])==len(self.widths):state.clear()
        return value


class Head(nn.Module):
    def __init__(self,group,i):
        super().__init__();self.group=group;self.i=i
    def forward(self,x):return self.group.head(x,self.i)

class AheadGroup(nn.Module):
    """Issue mandatory base work of sibling projections when their shared X is ready."""
    def __init__(self,ops,parallel):
        super().__init__();self.ops=nn.ModuleList(ops)
        self.slot=ContextVar("base_partials",default=None)
        self.stream=torch.cuda.Stream() if parallel else None
        self.launched=0;self.consumed=0;self.discarded=0

    def head(self,x,i):
        state=self.slot.get()
        if state is None:raise RuntimeError("Missing base-prefetch scope")
        if i==0:
            current=torch.cuda.current_stream()
            if self.stream is not None:self.stream.wait_stream(current)
            with torch.cuda.stream(self.stream or current):
                for j,op in enumerate(self.ops):
                    if j:
                        partial=op(x) if op.bits==2 else op.begin_base(x)
                        state[j]=(x,partial)
                        self.launched+=1
                if self.stream is not None:
                    x.record_stream(self.stream)
                    state["ready"]=self.stream.record_event()
        pending=state.pop(i,None)
        if pending is not None:
            source,p=pending
            if "ready" in state:torch.cuda.current_stream().wait_event(state["ready"])
            if self.stream is not None:p.record_stream(torch.cuda.current_stream())
            if source is x:
                self.consumed+=1
                return p if self.ops[i].bits==2 else self.ops[i].finish_base(x,p)
            self.discarded+=1
        return self.ops[i](x)


def wrap_owner(module,groups):
    original=module.forward
    def forward(*args,**kwargs):
        tokens=[g.slot.set({}) for g in groups]
        try:return original(*args,**kwargs)
        finally:
            for g,t in zip(groups,tokens):
                state=g.slot.get()
                if isinstance(g,AheadGroup) and state and "ready" in state and any(isinstance(k,int) for k in state):
                    torch.cuda.current_stream().wait_event(state["ready"])
                g.slot.reset(t)
    module.forward=forward


class PiProjection(nn.Module):
    def __init__(self,original,paths,plan,step):
        super().__init__()
        self.in_features=original.in_features;self.out_features=original.out_features
        self.paths=nn.ModuleDict({str(b):op for b,op in paths.items()})
        self.plan=plan;self.step=step
        self.register_buffer("weight",original.weight.new_empty(0))

    def forward(self,x):
        b=self.plan[0] if len(self.plan)==1 else self.plan[self.step.current]
        return self.paths[str(b)](x).to(x.dtype)


def owner_of(n):
    found=list(re.finditer(r"(?:^|\.)(?:layers|blocks|transformer_blocks)\.\d+(?=\.|$)",n))
    return n[:found[-1].end()] if found else None


def grouping(rows,enabled):
    if not enabled:return []
    names={r["name"]:r for r in rows}
    groups=[]
    for n,r in names.items():
        parent,_,leaf=n.rpartition(".")
        suffix={"q_proj":("q_proj","k_proj","v_proj"),"gate_proj":("gate_proj","up_proj"),"to_k":("to_k","to_v")}.get(leaf)
        if not suffix or not owner_of(n):continue
        siblings=[parent+"."+key for key in suffix]
        if all(k in names and names[k]["K"]==r["K"] and names[k]["depths"]==r["depths"] for k in siblings):
            groups.append(siblings)
    return groups


def prepare(w,b,depths,method,selection=None):
    if method=="native_dense":return {d:Materialized(w.detach(),None if b is None else b.detach(),False) for d in depths}
    deterministic=method.endswith("_det")
    method=method.removesuffix("_det")
    bank=Planes.encode(w)
    if method in ("split_tc","paired_w4"):
        from split_tc import build_split
        return build_split(bank,depths,b,paired=method=="paired_w4")
    methods={}
    for d in depths:
        if method in ("humming","dense","selected","offset_fma"):
            q,s,o=bank.unpack(d)
            if method=="offset_fma":
                from folded import build_folded
                op=build_folded(q,s,o,d,torch.bfloat16,b,disable_stream_k=deterministic)
            elif method=="dense":
                op=Materialized(dequantize(q,s,o,torch.bfloat16),None if b is None else b.bfloat16(),True)
            else:
                op=PreboundAffine(build(q,s,o,d,torch.bfloat16,b),disable_stream_k=deterministic)
            if method=="selected":
                extras={}
                for rec in selection:
                    if (rec["M"],rec["K"],rec["bits"])!=(w.shape[0],w.shape[1],d):continue
                    name=rec["winner"];pf=name.endswith("_pf");mode=name.removesuffix("_pf")
                    extras[str(rec["N"])+"_"+rec["dtype"]]=Projection(bank,d,b,mode=mode,prefetch=pf,tile=rec.get("tile"),matched_output=True)
                if extras:op=Select(op,extras)
        else:
            pf=method.endswith("_pf");mode=method.removesuffix("_pf")
            op=Projection(bank,d,b,mode=mode,prefetch=pf,matched_output=True)
        methods[d]=op
    return methods


def install_rows(core,rows,mode,depth_state,*,pi=False,pi_plans=None,prepare_physical=None):
    torch.cuda.synchronize()
    started=time.perf_counter()
    ahead=mode in ("ahead_serial","ahead_overlap","ahead_tc_serial","ahead_tc_overlap")
    fuse=mode.startswith("joint_")
    method=("split_tc" if "_tc_" in mode else "staged_pf") if ahead else mode.removeprefix("joint_")
    selection=json.loads(MEASURED_TABLE.read_text())["selected"] if method=="selected" else []
    aliases=defaultdict(list)
    for p in core.modules():
        for field,child in p._modules.items():
            if child is not None:aliases[id(child)].append((p,field))
    groups=grouping(rows,fuse or ahead)
    peers={name:members for members in groups for name in members}
    done=set();owners=defaultdict(list);logical={}
    def shell(mod,n,paths):
        row=logical[n]
        if pi:return PiProjection(mod,paths,pi_plans[n],depth_state)
        return suite.QuantLinear(mod.weight,paths,row["depths"][0] if len(row["depths"])==1 else None,depth_state)
    for row in rows:logical[row["name"]]=row
    def build_paths(w,b,depths,names,category=None):
        if prepare_physical is not None:
            return prepare_physical(w,b,depths,names,category)
        return prepare(w,b,depths,method,selection)
    for row in rows:
        name=row["name"]
        if name in done:continue
        done.add(name);mod=core.get_submodule(name);depths=row["depths"]
        if "embodiments" in row:
            paths={}
            for cat in row["embodiments"]:
                w=mod.W[cat].T.contiguous()
                paths[cat]=suite.QuantLinear(w,build_paths(w,mod.b[cat],depths,[name],cat),
                                             depths[0] if len(depths)==1 else None,depth_state)
            rep=suite.ConditionalLinear(paths,depths[0] if len(depths)==1 else None,depth_state)
            for p,attr in aliases[id(mod)]:setattr(p,attr,rep)
            continue
        members=peers.get(name,[name]);done.update(members)
        originals=[core.get_submodule(n) for n in members]
        if len(originals)==1:
            paths=build_paths(mod.weight,mod.bias,depths,[name])
            outputs=[shell(mod,name,paths)]
        elif ahead:
            separate=[prepare(m.weight,m.bias,depths,method,selection) for m in originals]
            by_depth={b:AheadGroup([p[b] for p in separate],mode.endswith("_overlap")) for b in depths}
            owners[owner_of(name)].extend(by_depth.values())
            outputs=[shell(m,n,{b:Head(g,i) for b,g in by_depth.items()}) for i,(n,m) in enumerate(zip(members,originals))]
        else:
            widths=tuple(m.out_features for m in originals)
            w=torch.cat([m.weight.detach() for m in originals],dim=0)
            b=None
            if any(m.bias is not None for m in originals):
                b=torch.cat([m.bias if m.bias is not None else w.new_zeros(m.out_features) for m in originals])
            packed=build_paths(w,b,depths,members)
            by_depth={bit:SharedProjection(op,widths) for bit,op in packed.items()}
            owners[owner_of(name)].extend(by_depth.values())
            outputs=[shell(m,n,{b:Head(g,i) for b,g in by_depth.items()}) for i,(n,m) in enumerate(zip(members,originals))]
        for old,rep in zip(originals,outputs):
            for p,attr in aliases[id(old)]:setattr(p,attr,rep)
    for n,gs in owners.items():
        wrap_owner(core.get_submodule(n),gs)
        OBSERVERS.extend(gs)
    torch.cuda.synchronize()
    PREPARATION.append(dict(mode=mode,seconds=time.perf_counter()-started,projections=len(rows),
                            allocated_after=torch.cuda.memory_allocated()))
    return dict(horizontal_groups=groups,projection_count=len(rows),method=mode,
                scope="separate process per variant; original unused linear tensors released after offline preparation")


def installer(mode,*,prepare_physical=None):
    def put(ctx,core,model,cfg,state,categories=None,parts=None):
        if mode=="native":return original_install(ctx,core,model,suite.options()["native"],state,categories,parts)
        plan=original_install(ctx,core,model,("native",None,cfg[2],cfg[3],cfg[4],False),state,categories,parts)
        plan.update(install_rows(core,plan["layers"],mode,state,prepare_physical=prepare_physical))
        return plan
    return put


def pi_installer(mode,*,prepare_physical=None):
    from pi05_adapter import text_or_vision_layer
    from routing import STEP_BITS
    def put(core,trace,step,scheme,engine,fixed,vlm_dynamic,ae_dynamic):
        rows=[];plans={}
        for name,r in trace.items():
            if r["component"]=="ae" and ae_dynamic:plan=tuple(STEP_BITS)
            elif r["component"]=="vlm" and vlm_dynamic:plan=(text_or_vision_layer(name,trace),)
            else:plan=(fixed,)
            plans[name]=plan
            rows.append(dict(name=name,depths=sorted(set(plan)),bits=plan,**r))
        details=install_rows(core,rows,mode,step,pi=True,pi_plans=plans,prepare_physical=prepare_physical)
        if vlm_dynamic or ae_dynamic:
            # Observe the first real warm-up query. Hooks are removed before timing.
            expected=sum(r["calls"] for r in rows)
            observed=Counter()
            handles=[]
            remaining=[expected]
            def observer(name,bit,component,plan):
                def count(module,inputs,output):
                    step_id=step.current if component=="ae" else -1
                    choice=plan[step_id] if len(plan)>1 else plan[0]
                    if bit!=choice:raise AssertionError((name,step_id,bit,choice))
                    observed[name,step_id,bit]+=1
                    remaining[0]-=1
                    if remaining[0]==0:
                        for handle in handles:handle.remove()
                        actual=Counter()
                        for (n,j,b),calls in observed.items():
                            actual[n]+=calls
                            ROUTE_AUDIT.append(dict(name=n,step=j,bits=b,logical_calls=calls))
                        if actual!=Counter({r["name"]:r["calls"] for r in rows}):
                            raise AssertionError("Dynamic warm-up projection coverage changed")
                return count
            for r in rows:
                for bit,path in core.get_submodule(r["name"]).paths.items():
                    handles.append(path.register_forward_hook(observer(r["name"],int(bit),r["component"],plans[r["name"]])))
        for r in rows:r["implementation"]=mode
        if rows:rows[0]["installation"]=details
        return rows
    return put

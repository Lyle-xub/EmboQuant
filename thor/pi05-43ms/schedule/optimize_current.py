"""Increment the measured 48.53-ms SWITCH path, preserving its per-site arithmetic."""
from contextlib import contextmanager
import ctypes as ct
import inspect
import json
from pathlib import Path
import sys
import textwrap
from unittest.mock import patch

import torch
import bench_live_router as bench
import prefix_live_nvfp4 as prefix
from single_bank import SingleBankDense


class PrefixPayloads:
    def __init__(self,router,out):
        self.dense=router.dense
        lib=ct.CDLL(str(out/"prefix-cache.so"))
        p=ct.c_void_p
        self.miss,self.join=lib.pi_prefix_miss,lib.pi_prefix_join
        self.miss.argtypes=[p,p,ct.c_int]+[ct.POINTER(p)]*3
        self.join.argtypes=[p]*4
        self.buffers={}
        self.tags=torch.full((18,),-1,dtype=torch.int32,device="cuda")
        self.state=None
        stream=torch.cuda.current_stream().cuda_stream
        for (stage,layer,part),w in router.banks.items():
            if stage!="prefix": continue
            alternate=torch.empty(w.n*w.k,device="cuda",dtype=torch.uint8)
            if hasattr(w,"code_bits"):
                w8=w.words
            else:
                w8=torch.empty_like(alternate)
                self.dense.pack_small(w,8,w8,stream)
            self.buffers[id(w)]=(w8,alternate)
        torch.cuda.synchronize()
        (out/"prefix-layout-cache.json").write_text(json.dumps(dict(
            native_prefix_projections=len(self.buffers),lower_slots=1,cold_tag=-1,
            lower_bytes=sum(a.nbytes for _,a in self.buffers.values()),
            added_W8_minor_bytes=sum(self.buffers[id(w)][0].nbytes for (s,l,p),w in router.banks.items()
                                     if s=="prefix" and not hasattr(w,"code_bits"))),indent=2))

    @contextmanager
    def group(self,weights,bits,stream):
        if self.state is not None: raise ValueError("Concurrent use of a prefix operand cache")
        native=[]
        if bits!=8:
            parent,join,child=(ct.c_void_p() for _ in range(3))
            self.dense.check(self.miss(stream,self.tags[weights[0].layer].data_ptr(),bits,ct.byref(parent),
                                       ct.byref(join),ct.byref(child)),"cache miss branch")
        for w in weights:
            w8,other=self.buffers[id(w)]
            if bits!=8:
                if hasattr(w,"code_bits"): self.dense.decode_window(w,bits,other,0,w.n,stream,0)
                else: self.dense.pack_small(w,bits,other,stream)
            native.append(w8 if bits==8 else other)
        if bits!=8: self.dense.check(self.join(stream,parent,join,child),"prefix producer join")
        self.state=[weights,native,bits,0]
        try:
            yield
            if self.state[3]!=len(weights): raise RuntimeError("Incomplete cached group")
        finally: self.state=None

    def project(self,w,bits,a,y,m,n,k,scale,stream,bias,epilogue):
        weights,data,width,index=self.state
        if weights[index] is not w or bits!=width or bias is not None: raise ValueError("Wrong cached prefix operand")
        self.dense.check(self.dense.gemm(a,data[index].data_ptr(),y,m,n,k,scale*w.gains[bits][1],
                                         stream,self.dense.config[m,n,k]),"same-depth cached prefix GEMM")
        self.state[3]+=1


def run(root,out):
    extra=True
    prepacked=True
    group,project=SingleBankDense.group,SingleBankDense.project
    @contextmanager
    def wrapped_group(dense,weights,bits,stream):
        pool=getattr(dense,"prefix_payloads",None)
        if pool and weights[0].stage=="prefix":
            with pool.group(weights,bits,stream): yield
        else:
            with group(dense,weights,bits,stream): yield
    def wrapped_project(dense,w,bits,a,y,m,n,k,scale,stream,bias=None,epilogue=None):
        pool=getattr(dense,"prefix_payloads",None)
        if pool and pool.state is not None: return pool.project(w,bits,a,y,m,n,k,scale,stream,bias,epilogue)
        return project(dense,w,bits,a,y,m,n,k,scale,stream,bias,epilogue)
    class CachedRouter(bench.LiveRouter):
        def capture_pipeline(self):
            if extra: self.dense.prefix_payloads=PrefixPayloads(self,out)
            return super().capture_pipeline()
    prepare=prefix.LiveNVFP4Prefix.prepare
    def prepared(backend,frontend,banks=None):
        proof=prepare(backend,frontend,banks)
        if not prepacked or banks is None: return proof
        backend.retained={}
        records=[]
        stream=torch.cuda.current_stream().cuda_stream
        for layer,bits in sorted(backend.eligible):
            if bits!=2: raise ValueError("Only qualified W2 prefix paths may use this cache")
            pairs=[]
            for part in (2,3):
                w=banks["prefix",layer,part]
                packed=torch.empty(w.n*w.k//2,device="cuda",dtype=torch.uint8)
                sf=torch.zeros(backend.rows.sfa_size_bytes(w.n,w.k,True),device="cuda",dtype=torch.uint8)
                backend.pack(w,bits,packed.data_ptr(),sf.data_ptr(),stream)
                pairs.append((packed,sf))
            backend.retained[layer,bits]=pairs
            records.append(dict(layer=layer,width=bits,bytes=sum(t.nbytes for pair in pairs for t in pair)))
        torch.cuda.synchronize()
        (out/"prepared-W2-FFN.json").write_text(json.dumps(records))
        proof["verified_W2_operand_bytes"]=sum(r["bytes"] for r in records)
        return proof
    original_capture=prefix.LiveNVFP4Prefix.capture
    if prepacked:
        code=textwrap.dedent(inspect.getsource(original_capture))
        start=code.index("        dense.pack_gate.wait_stream(main)")
        end=code.index("        try:",start)
        code=code[:start]+'''        owner.weights=[tuple(t.data_ptr() for t in pair) for pair in owner.retained[weights[0].layer,bits]]
'''+code[end:]
        code=code.replace("            main.wait_stream(dense.pack_gate)","            pass")
        code=code.replace("            main.wait_event(dense.gate_ready[index-2])","            pass")
        env=dict(vars(prefix)); exec(compile(code,"pinned-W2-capture","exec"),env)
        capture=env["capture"]
    else: capture=original_capture
    with patch.multiple(SingleBankDense,group=wrapped_group,project=wrapped_project),patch.multiple(
            prefix.LiveNVFP4Prefix,prepare=prepared,capture=capture),patch.object(bench,"LiveRouter",CachedRouter):
        bench.run_live(root,out,"primary+vision-primary+minor-tune+palette-w2")

if __name__=="__main__":
    run(Path(sys.argv[1]),Path(sys.argv[2]))

from pathlib import Path
"""Double-buffer the routed QG128 operands without adding resident weight copies."""
from contextlib import contextmanager
import ctypes as ct
import json
from collections import Counter

import torch

from dense_gemm import Dense2SM, P, I
from native_router import NativeRouter


class OverlappedDense(Dense2SM):
    def __init__(self,run,hybrid=False):
        super().__init__(run)
        self.hybrid=hybrid
        self.side=torch.cuda.Stream()
        self.ready=[torch.cuda.Event() for _ in range(2)]
        self.free=[torch.cuda.Event() for _ in range(2)]
        self.frame=None
        self.tiledlib=ct.CDLL(str(run/"libthor_gate_pack_tiled.so"))
        self.tiled=self.tiledlib.thor_gate_pack_tiled
        self.tiled.argtypes=[P]*5+[I,I,I,I,P]
        self.tiled.restype=I
        rules=Path(__file__).resolve().parents[1]/"config/pack.json"
        self.tiled_candidates={}
        for choice in json.loads(rules.read_text()):
            if choice["op"]=="pack" and choice["chosen"] is not None:
                kind,k,n,bits=choice["geometry"]
                self.tiled_candidates[k,n,bits]=choice["chosen"]
        self.qualified_tiles={}
        self.tiling_check=[]

    def prepare_extended(self,banks):
        first={}
        max_second=0
        for w in banks.values():
            if w.special is not None or (self.hybrid and w.stage=="action"):
                continue
            if w.projection%2:
                max_second=max(max_second,w.k*w.n)
            for bits in w.gains:
                key=w.k,w.n,bits
                if key in self.tiled_candidates:
                    first.setdefault(key,w)
        self.second=torch.empty(max_second,device="cuda",dtype=torch.uint8)
        stream=torch.cuda.current_stream().cuda_stream
        for key,w in first.items():
            k,n,bits=key
            g=w.gains[bits][0]
            extra=torch.empty(n*k,device="cuda",dtype=torch.uint8)
            p=[a.data_ptr() for a in (w.words,w.scale,w.center,g)]
            self.check(self.pack(*p,self.weight_scratch.data_ptr(),k,n,bits,stream),"Baseline pack")
            config=self.tiled_candidates[key]
            rc=self.tiled(*p,extra.data_ptr(),k,n,bits,config,stream)
            equal=rc==0 and torch.equal(extra,self.weight_scratch[:n*k])
            self.tiling_check.append(dict(k=k,n=n,bits=bits,variant=config,equal=bool(equal),code=rc))
            if equal:
                self.qualified_tiles[key]=config

    @contextmanager
    def group(self, weights, bits, stream):
        if self.hybrid and weights[0].stage=="action":
            yield
            return
        if self.frame is not None:
            raise ValueError("Overlapping packed operand groups")
        main=torch.cuda.current_stream()
        if stream!=main.cuda_stream:
            raise ValueError("Group and stream mismatch")
        enabled=any(w.special is None for w in weights)
        self.frame=[weights,bits,main,0,enabled]
        if enabled:
            self.side.wait_stream(main)
            self.prefetch(0)
        try:
            yield
            if self.frame[3]!=len(weights):
                raise ValueError("Not all prefetched operands were consumed")
        finally:
            if enabled:
                main.wait_stream(self.side)
            self.frame=None

    def prefetch(self,index):
        weights,bits,main,_,_=self.frame
        w=weights[index]
        if w.special is not None:
            return
        slot=index%2
        if index>1:
            self.side.wait_event(self.free[slot])
        dest=(self.weight_scratch,self.second)[slot]
        gain=w.gains[bits][0]
        p=[t.data_ptr() for t in (w.words,w.scale,w.center,gain)]
        key=w.k,w.n,bits
        if key in self.qualified_tiles:
            code=self.tiled(*p,dest.data_ptr(),w.k,w.n,bits,self.qualified_tiles[key],self.side.cuda_stream)
        else:
            code=self.pack(*p,dest.data_ptr(),w.k,w.n,bits,self.side.cuda_stream)
        self.check(code,"Lookahead QG128 transcode")
        self.ready[slot].record(self.side)

    def project(self,w,bits,a,y,m,n,k,scale,stream,bias=None,epilogue=None):
        weights,group_bits,main,index,active=self.frame
        if w is not weights[index] or group_bits!=bits or (k,n)!=(w.k,w.n):
            raise ValueError(("Lookahead operand order",w.stage,w.layer,w.projection,index,bits))
        if active and index+1<len(weights):
            self.prefetch(index+1)
        slot=index%2
        b=w.special
        if b is None:
            main.wait_event(self.ready[slot])
            b=(self.weight_scratch,self.second)[slot]
        alpha=float(scale*w.gains[bits][1])
        visual=getattr(self,"visual_tail",None)
        fused=visual is not None and (m,n,k,epilogue) in visual.qualified
        if fused:
            self.check(visual.project(a,b.data_ptr(),y,m,n,k,alpha,stream,bias,epilogue,self.workspace),
                       "2SM dense with vision epilogue")
        else:
            dest=y if bias is None else self.bias_scratch.data_ptr()
            self.check(self.gemm(a,b.data_ptr(),dest,m,n,k,alpha,stream,self.config[m,n,k]),
                       f"2SM dense {m}x{n}x{k} from prefetched operand")
        if w.special is None:
            self.free[slot].record(main)
        if bias is not None and not fused:
            self.check(self.epilogue(dest,y,bias,m,n,epilogue,stream),"Vision epilogue")
        self.frame[3]+=1


class OverlapRouter(NativeRouter):
    def visit(self,stage,index,pointer,count,body,stream):
        if stage=="action":
            batch=[self.banks[stage,l,p] for l in range(18) for p in range(4)]
        elif stage=="prefix" and index==17:
            batch=[self.banks[stage,index,0]]
        else:
            batch=[self.banks[stage,index,p] for p in range(4)]

        def scheduled():
            with self.dense.group(batch,self.width,stream):
                return body()
        return super().visit(stage,index,pointer,count,scheduled,stream)

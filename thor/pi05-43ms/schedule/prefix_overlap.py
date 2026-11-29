"""Operate on one retiled Gate/Up and Down bank with a per-layer scratch schedule."""
from contextlib import contextmanager
import ctypes as ct
import json
from statistics import median

import torch

from action_packed import HybridDense
from dense_gemm import P,I


PREFIX_SCHEDULES={
    "retile":(1,False,False),
    "early":(1,True,False),
    "band2":(2,True,False),
    "band4":(4,True,False),
    "band4limit":(4,True,True),
    "priority":(4,True,True),
    "priority2":(2,True,True),
    "lutretile":(1,False,False),
    "lutband4":(4,True,False),
    "band4cap40":(4,True,True),
    "band4cap80":(4,True,True),
}


def reshape_fixed_geometry(dense,shapes,prior):
    dense.config={tuple(row["shape"]):row["variant"] for row in prior}
    dense.specs=prior
    if set(dense.config)!=shapes:
        raise ValueError("The real 2SM dispatch geometry changed")
    dense.weight_scratch=torch.empty(max(n*k for m,n,k in shapes),device="cuda",dtype=torch.uint8)
    dense.bias_scratch=torch.empty(max(m*n for m,n,k in shapes if m==512),device="cuda",dtype=torch.float16)


class PrefixDense(HybridDense):
    def __init__(self,run,mode):
        super().__init__(run)
        self.mode=mode
        self.bands,self.early,self.limited=PREFIX_SCHEDULES[mode]
        pack_image="libpack_nk_lut.so" if mode.startswith("lut") else "libpack_nk_window.so"
        self.nk_lib=ct.CDLL(str(run/"build"/pack_image))
        self.nk=self.nk_lib.thor_qg128_nk_window
        self.nk.argtypes=[P]*5+[I]*7+[P]
        self.nk.restype=I
        self.window_lib=None
        if self.bands>1:
            self.window_lib=ct.CDLL(str(run/"build/libgemm_window.so"))
            self.window=self.window_lib.thor_2sm_window
            self.window.argtypes=[P]*3+[I]*4+[ct.c_float,P,P,ct.c_size_t,I,P]
            self.window.restype=I
        self.kind_cfg={}
        self.prefix_proof=[]
        self.projection_proof=[]
        self.group_state=None
        self.pack_down=torch.cuda.Stream()
        self.pack_gate=torch.cuda.Stream()
        self.pack_minor=torch.cuda.Stream()
        self.minor_ready=[torch.cuda.Event() for _ in range(2)]
        self.gate_ready=[torch.cuda.Event() for _ in range(2)]
        self.gate_free=[torch.cuda.Event() for _ in range(2)]
        self.down_ready=torch.cuda.Event()
        self.down_temp=None
        self.minor=[]
        count=torch.cuda.get_device_properties(0).multi_processor_count
        multiplier={"band4cap40":2,"band4cap80":4}.get(mode,1)
        self.cta_cap=count*multiplier if self.limited else 0
        self.priority=None
        if mode.startswith("priority"):
            self.router_binary="librouter_priority.so"
            rt=ct.CDLL("libcudart.so")
            least,greatest=ct.c_int(),ct.c_int()
            self.check(rt.cudaDeviceGetStreamPriorityRange(ct.byref(least),ct.byref(greatest)),
                       "CUDA stream priority range")
            if greatest.value>=least.value:
                raise ValueError("Thor reports a single stream priority")
            self.priority=greatest.value

    @staticmethod
    def large(w):
        return w.stage=="prefix" and w.projection in (2,3) and w.special is None

    def prepare_weight(self,*args,**kwargs):
        w=super().prepare_weight(*args,**kwargs)
        if self.large(w):
            # This replaces the sole canonical bank before placing it in the arena.
            w.words=w.words.transpose(1,2).contiguous()
            w.scale=w.scale.t().contiguous()
            w.center=w.center.t().contiguous()
        return w

    @staticmethod
    def time_kernel(call,stream):
        call()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):
            for _ in range(3):
                call()
        start=torch.cuda.Event(enable_timing=True)
        end=torch.cuda.Event(enable_timing=True)
        us=[]
        for _ in range(3):
            start.record(stream)
            graph.replay()
            end.record(stream)
            end.synchronize()
            us.append(start.elapsed_time(end)*1000/3)
        return us

    def prepare_extended(self,banks):
        # Keep the existing vision, small prefix projection and direct AE code.
        minor={key:v for key,v in banks.items() if not self.large(v)}
        super().prepare_extended(minor)
        s=torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            self.tune_prefix(banks,s)
        s.synchronize()
        if not self.early:
            self.second=torch.empty(32*2**20,dtype=torch.uint8,device="cuda")
        elif self.bands==1:
            self.second=torch.empty(32*2**20,dtype=torch.uint8,device="cuda")
            self.down_temp=self.second
        else:
            gate_bytes=64*2**20//self.bands
            self.weight_scratch=torch.empty(gate_bytes,dtype=torch.uint8,device="cuda")
            self.second=torch.empty_like(self.weight_scratch)
            self.down_temp=torch.empty(32*2**20,dtype=torch.uint8,device="cuda")
        if self.early:
            widths=[max(w.n*w.k for w in banks.values() if w.stage=="prefix" and w.projection==i)
                    for i in (0,1)]
            self.minor=[torch.empty(n,dtype=torch.uint8,device="cuda") for n in widths]

    def launch_nk(self,w,bits,dst,offset,width,stream,config=None):
        if config is None:
            config=self.kind_cfg[w.k,w.n,bits]
        p=[x.data_ptr() for x in (w.words,w.scale,w.center,w.gains[bits][0])]
        cap=self.cta_cap if w.projection==2 else 0
        self.check(self.nk(*p,dst.data_ptr(),w.k,w.n,offset,width,bits,config,cap,stream),
                   "N-major FP8 transcode")

    def tune_prefix(self,banks,stream):
        # Each tuned depth uses checkpoint-derived weights. Reference is the previous canonical pack.
        samples={}
        for w in banks.values():
            if self.large(w):
                for bits in w.gains:
                    samples.setdefault((w.k,w.n,bits),w)
        m=next(dim[0] for dim in self.config if dim[0] not in (10,512))
        for (k,n,bits),w in sorted(samples.items()):
            canonical=w.words.transpose(1,2).contiguous()
            scl=w.scale.t().contiguous()
            ctr=w.center.t().contiguous()
            true=torch.empty(n*k,device="cuda",dtype=torch.uint8)
            self.check(self.pack(canonical.data_ptr(),scl.data_ptr(),ctr.data_ptr(),w.gains[bits][0].data_ptr(),
                                true.data_ptr(),k,n,bits,stream.cuda_stream),"Canonical FP8 comparison")
            window=n//self.bands if w.projection==2 else n
            test=torch.empty(window*k,device="cuda",dtype=torch.uint8)
            # Verify a nonzero source column offset as well as any weight boundary used by the runner.
            off=0 if window==n else n-window
            choices={}
            for variant in range(6):
                def launch():
                    self.launch_nk(w,bits,test,off,window,stream.cuda_stream,variant)
                launch()
                equal=bool(torch.equal(true[off*k:(off+window)*k],test))
                choices[variant]=dict(bitwise=equal,us=self.time_kernel(launch,stream) if equal else [])
            options=[v for v,row in choices.items() if row["bitwise"]]
            if not options:
                raise ValueError(("No bitwise-equal NK FP8 transcode",k,n,bits))
            best=min(options,key=lambda v:median(choices[v]["us"]))
            self.kind_cfg[k,n,bits]=best
            self.prefix_proof.append(dict(k=k,n=n,bits=bits,band_width=window,cap=self.cta_cap if w.projection==2 else 0,
                                          chosen=best,candidates=choices))
            if self.bands>1 and w.projection==2:
                self.validate_window(w,true,bits,m,window,stream)

    def validate_window(self,w,weights,bits,m,width,stream):
        a=(torch.randn((m,w.k),device="cuda")*.25).to(torch.float8_e4m3fn)
        native=torch.empty((m,w.n),device="cuda",dtype=torch.float16)
        split=torch.empty_like(native)
        alpha=.03125*w.gains[bits][1]
        variance=self.config[m,w.n,w.k]
        self.check(self.gemm(a.data_ptr(),weights.data_ptr(),native.data_ptr(),m,w.n,w.k,
                             alpha,stream.cuda_stream,variance),"Reference full Gate/Up")
        for begin in range(0,w.n,width):
            self.launch_window(a.data_ptr(),weights.data_ptr()+begin*w.k,split.data_ptr(),
                               m,width,w.k,w.n,begin,alpha,stream.cuda_stream,variance)
        diff=(native.float()-split.float()).abs()
        equal=bool(torch.equal(native,split))
        self.projection_proof.append(dict(shape=[m,w.n,w.k],bits=bits,window=width,max_abs=float(diff.max()),bitwise=equal))
        if not equal:
            raise ValueError(("Gate/Up band shape changed FP16 outputs",bits,m,width,float(diff.max())))

    def launch_window(self,a,b,y,m,n,k,ld,begin,alpha,stream,variant):
        c=self.window(a,b,y+2*begin,m,n,k,ld,alpha,None,self.workspace.data_ptr(),
                      self.workspace.nbytes,variant,stream)
        self.check(c,"Strided output 2SM")

    def pack_small(self,w,bits,out,stream):
        p=[v.data_ptr() for v in (w.words,w.scale,w.center,w.gains[bits][0])]
        key=w.k,w.n,bits
        if key in self.qualified_tiles:
            rc=self.tiled(*p,out.data_ptr(),w.k,w.n,bits,self.qualified_tiles[key],stream)
        else:
            rc=self.pack(*p,out.data_ptr(),w.k,w.n,bits,stream)
        self.check(rc,"Small projection prefetch")

    @contextmanager
    def group(self,weights,bits,stream):
        target=self.early and len(weights)==4 and weights[0].stage=="prefix" and self.large(weights[2])
        if not target:
            with super().group(weights,bits,stream):
                yield
            return
        main=torch.cuda.current_stream()
        if main.cuda_stream!=stream or self.group_state is not None or not self.large(weights[3]):
            raise ValueError("Unexpected prefix branch context")
        self.group_state=[weights,bits,main,0]
        self.pack_minor.wait_stream(main)
        for i in range(2):
            self.pack_small(weights[i],bits,self.minor[i],self.pack_minor.cuda_stream)
            self.minor_ready[i].record(self.pack_minor)
        self.pack_gate.wait_stream(main)
        self.prefetch_gate(0)
        self.pack_down.wait_stream(main)
        if self.bands>1:
            self.pack_down.wait_event(self.gate_ready[0])
        d=weights[3]
        self.launch_nk(d,bits,self.down_temp,0,d.n,self.pack_down.cuda_stream)
        self.down_ready.record(self.pack_down)
        try:
            yield
            if self.group_state[3]!=4:
                raise ValueError("Missing prefix projection")
        finally:
            for producer in (self.pack_minor,self.pack_gate,self.pack_down):
                main.wait_stream(producer)
            self.group_state=None

    def prefetch_gate(self,i):
        weights,bits,_,_=self.group_state
        g=weights[2]
        width=g.n//self.bands
        slot=i%2
        if i>1:
            self.pack_gate.wait_event(self.gate_free[slot])
        self.launch_nk(g,bits,(self.weight_scratch,self.second)[slot],i*width,width,self.pack_gate.cuda_stream)
        self.gate_ready[slot].record(self.pack_gate)

    def prefetch(self,index):
        weights,bits,_,_,_ = self.frame
        w=weights[index]
        if not self.large(w):
            return super().prefetch(index)
        slot=index%2
        if index>1:
            self.side.wait_event(self.free[slot])
        dest=(self.weight_scratch,self.second)[slot]
        self.launch_nk(w,bits,dest,0,w.n,self.side.cuda_stream)
        self.ready[slot].record(self.side)

    def project(self,w,bits,a,y,m,n,k,scale,stream,bias=None,epilogue=None):
        if self.group_state is None:
            return super().project(w,bits,a,y,m,n,k,scale,stream,bias,epilogue)

        weights,width,main,index=self.group_state
        if (weights[index] is not w or width!=bits or (k,n)!=(w.k,w.n) or bias is not None):
            raise ValueError("Unexpected projection in the scheduled prefix layer")
        variant=self.config[m,n,k]
        alpha=float(scale*w.gains[bits][1])
        if index==2:
            for i in range(self.bands):
                slot=i%2
                if i+1<self.bands:
                    self.prefetch_gate(i+1)
                main.wait_event(self.gate_ready[slot])
                b=(self.weight_scratch,self.second)[slot].data_ptr()
                if self.bands>1:
                    size=n//self.bands
                    self.launch_window(a,b,y,m,size,k,n,i*size,alpha,stream,variant)
                else:
                    self.check(self.gemm(a,b,y,m,n,k,alpha,stream,variant),"Prefetched full Gate/Up 2SM")
                self.gate_free[slot].record(main)
        else:
            ready,dest=(self.minor_ready[index],self.minor[index]) if index<2 else (self.down_ready,self.down_temp)
            main.wait_event(ready)
            self.check(self.gemm(a,dest.data_ptr(),y,m,n,k,alpha,stream,variant),"Prefetched prefix 2SM")
        self.group_state[3]+=1

    def extra_scratch(self):
        shared={self.weight_scratch.data_ptr(),self.second.data_ptr()}
        buffers=[*self.minor]
        if self.down_temp is not None:
            buffers.append(self.down_temp)
        return sum(t.nbytes for t in buffers if t.data_ptr() not in shared)

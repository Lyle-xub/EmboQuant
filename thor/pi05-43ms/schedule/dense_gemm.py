"""SM110a CUTLASS 2SM FP8 dense GEMM and QG128 progressive weights."""
import ctypes as ct
import statistics

import torch
from planes import Planes

P=ct.c_void_p
I=ct.c_int


class Dense2SM:
    def __init__(self,run):
        self.lib=ct.CDLL(str(run/"build/libdense_2sm.so"))
        self.mm=self.lib.thor_2sm_gemm
        self.mm.argtypes=[P,P,P,I,I,I,ct.c_float,P,P,ct.c_size_t,I,P]
        self.mm.restype=I
        self.epilogue=self.lib.thor_2sm_vision_epilogue
        self.epilogue.argtypes=[P,P,P,I,I,I,P]
        self.epilogue.restype=I
        self.pack_lib=ct.CDLL(str(run/"source/libthor_pack_e4m3.so"))
        self.pack=self.pack_lib.thor_pack_e4m3
        self.pack.argtypes=[P]*5+[I,I,I,P]
        self.pack.restype=I
        self.config={}
        self.specs=[]
        self.workspace=torch.empty(4*1024**2,device="cuda",dtype=torch.uint8)
        self.weight_scratch=None
        self.bias_scratch=None

    @staticmethod
    def check(code,op):
        if code:
            raise ValueError(f"{op} returned 0x{code:x}")

    def gemm(self,a,b,y,m,n,k,alpha,stream,variant):
        return self.mm(a,b,y,m,n,k,alpha,None,self.workspace.data_ptr(),self.workspace.nbytes,variant,stream)

    def geometry_prepare(self,shapes):
        stream=torch.cuda.current_stream()
        self.weight_scratch=torch.empty(max(n*k for m,n,k in shapes),device="cuda",dtype=torch.uint8)
        self.bias_scratch=torch.empty(max(m*n for m,n,k in shapes if m==512),device="cuda",dtype=torch.float16)
        for m,n,k in sorted(shapes):
            a=torch.full((m,k),0x20,device="cuda",dtype=torch.uint8)
            b=torch.full((n,k),0x38,device="cuda",dtype=torch.uint8)
            b[1::2].fill_(0xb0)
            y=torch.empty((m,n),device="cuda",dtype=torch.float16)
            expected=torch.full_like(y,k*0.125*0.5)
            expected[:,1::2].fill_(k*(-0.5)*0.125*0.5)
            outcomes={}
            for variant in range(3):
                launch=lambda: self.gemm(a.data_ptr(),b.data_ptr(),y.data_ptr(),m,n,k,.5,stream.cuda_stream,variant)
                try:
                    code=launch()
                    if code:
                        outcomes[variant]={"skip":code}
                        continue
                    err=float((y-expected).abs().max())
                    if err!=0:
                        outcomes[variant]={"max_error":err}
                        continue
                    graph=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph,stream=stream):
                        for _ in range(5):
                            self.check(launch(),"2SM tuning graph")
                    event1,event2=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                    times=[]
                    for _ in range(3):
                        event1.record(stream)
                        graph.replay()
                        event2.record(stream)
                        event2.synchronize()
                        times.append(event1.elapsed_time(event2)*200)
                    outcomes[variant]={"us":times,"max_error":err}
                except RuntimeError as exc:
                    outcomes[variant]={"error":str(exc)}
            possible=[(statistics.median(s["us"]),v) for v,s in outcomes.items() if "us" in s]
            if not possible:
                raise ValueError(("No qualified 2SM dense dispatch",m,n,k,outcomes))
            _,picked=min(possible)
            self.config[m,n,k]=picked
            self.specs.append(dict(shape=[m,n,k],variant=picked,alternatives=outcomes))

    def prepare_weight(self,x,stage,layer,projection,widths,scope):
        # The native weight loader supplies [K,N] for SigLIP and AE, [N,K] for prefix.
        w=x if stage=="prefix" else x.t()
        n,k=w.shape
        planes=Planes.encode(w.to(torch.float32).contiguous())
        width=max(widths)
        s=planes.scale.bfloat16().contiguous()
        z=((2-planes.zero)*planes.scale).bfloat16().contiguous()
        gains={}
        for bits in (2,4,6,8):
            if bits>width:
                continue
            g=((z.float().abs()+s.float()*(2.-.5/4**(bits//2-1))).amax().clamp_min_(1.e-9)/448.).reshape(1)
            gains[bits]=g,float(g.item())
        words=planes.words[:width//2].clone()
        out=None
        if scope=="scoped" and tuple(widths)==(8,):
            out=torch.empty(n*k,device="cuda",dtype=torch.uint8)
            self.check(self.pack(words.data_ptr(),s.data_ptr(),z.data_ptr(),gains[8][0].data_ptr(),
                       out.data_ptr(),k,n,8,torch.cuda.current_stream().cuda_stream),"QG128 sole W8 format")
            words=s=z=None
        return Projection(stage,layer,projection,k,n,words,s,z,gains,out)

    def project(self,weight,bits,a,y,m,n,k,scale,stream,bias=None,epilogue=None):
        if (k,n)!=(weight.k,weight.n):
            raise ValueError(("Native projection geometry",m,n,k,weight.k,weight.n))
        gg,gain=weight.gains[bits]
        b=weight.special
        if b is None:
            b=self.weight_scratch
            self.check(self.pack(weight.words.data_ptr(),weight.scale.data_ptr(),weight.center.data_ptr(),
                         gg.data_ptr(),b.data_ptr(),k,n,bits,stream),"QG128 to the exact FP8 scratch operand")
        dest=y if bias is None else self.bias_scratch.data_ptr()
        self.check(self.gemm(a,b.data_ptr(),dest,m,n,k,float(scale*gain),stream,self.config[m,n,k]),
                   f"2SM dense {m}x{n}x{k}")
        if bias is not None:
            self.check(self.epilogue(dest,y,bias,m,n,epilogue,stream),"Vision bias, residual or GELU")


class Projection:
    def __init__(self,stage,layer,projection,k,n,words,scale,center,gains,special):
        self.stage=stage
        self.layer=layer
        self.projection=projection
        self.k=k
        self.n=n
        self.words=words
        self.scale=scale
        self.center=center
        self.gains=gains
        self.special=special

    def bytes(self):
        return sum(v.nbytes for v in (self.words,self.scale,self.center,self.special) if v is not None)

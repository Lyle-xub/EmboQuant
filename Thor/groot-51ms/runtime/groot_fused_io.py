"""Reuse BF16 projection scratch and fuse exact West FP16 output operations."""
from collections import Counter

import torch

from fused_stages import SITES, STAGES
from native_api import operators


class ProjectionIO:
    def __init__(self, build, runtime):
        from flash_rt.models.groot_n17.slice_pipeline import _view

        self.runtime,self.view = runtime,_view
        self.base = runtime.launch_exact
        native = operators(build)
        self.ingress = native.groot_projection_ingress
        self.egress = native.groot_projection_egress
        rows = max(runtime.Sv,runtime.S,41)
        largest = max(max(shape) for _,_,shape in runtime.banks.values())
        self.input = torch.empty(rows*largest,device="cuda",dtype=torch.bfloat16)
        self.output = torch.empty_like(self.input)
        self.cache = None
        self.audit = Counter()

    @staticmethod
    def check(rc, label):
        if rc:
            raise RuntimeError(f"GR00T {label} CUDA error {rc}")

    def begin(self, data, rows, k, stream):
        if self.cache is not None or rows*k>self.input.numel():
            raise ValueError("Unexpected GR00T shared projection input")
        self.check(self.ingress(data,self.input.data_ptr(),rows*k,stream),"shared BF16 ingress")
        self.cache = (data,rows,k,stream)
        self.audit["shared_inputs"] += 1

    def end(self):
        if self.cache is None:
            raise ValueError("Missing GR00T shared projection input")
        self.cache = None

    def dispatch(self,key,a,out,bits,bias=None,residual=None,tail=0,fvk=None):
        _,(_,bank),(n,k) = self.runtime.banks[key]
        rows = a.numel()//k
        stream = torch.cuda.current_stream().cuda_stream
        x = a.data_ptr()
        y = out.data_ptr()
        if bank is None or n%2 or rows*k%2 or not a.is_contiguous() or not out.is_contiguous():
            self.base(key,a,out,bits)
            if bias is not None:
                fvk.add_bias_fp16(y,bias,rows,n,stream)
                if tail==1:
                    fvk.gelu_inplace_fp16(y,rows*n,stream)
                elif tail==2:
                    fvk.residual_add_fp16(residual,y,rows*n,stream)
            return
        if a.dtype!=torch.float16 or out.dtype!=torch.float16 or max(rows*k,rows*n)>self.output.numel():
            raise ValueError("Unexpected GR00T BF16 ingress or FP16 output geometry")
        if self.cache is None:
            self.check(self.ingress(x,self.input.data_ptr(),rows*k,stream),"BF16 ingress")
        else:
            if self.cache!=(x,rows,k,stream) or x in (y,residual):
                raise ValueError("GR00T shared input is modified by a sibling")
            self.audit["shared_consumers"] += 1
        bank.launch_into(self.input.data_ptr(),self.output.data_ptr(),rows,bits,stream)
        self.check(self.egress(self.output.data_ptr(),bias,y,residual,rows,n,tail,stream),"projection egress")
        self.audit[{0:"bias_or_cast",1:"fused_gelu",2:"fused_residual"}[tail]] += 1

    def pointer_projection(self, x, w, y, rows, n, k, stream, bias=None, residual=None, tail=0, fvk=None):
        runtime = self.runtime
        key = runtime.ptrs[w]
        name,_,shape = runtime.banks[key]
        if shape!=(n,k) or stream!=torch.cuda.current_stream().cuda_stream:
            raise ValueError("GR00T pointer projection geometry changed")
        bits = runtime.bits(name)
        self.dispatch(key,self.view(x,rows,k),self.view(y,rows,n),bits,bias,residual,tail,fvk)
        if runtime.trace is not None:
            runtime.trace.append(dict(key=key,name=name,rows=rows,n=n,k=k,bits=bits,backend="a16_fused_io"))

    def install(self):
        runtime = self.runtime
        if set(runtime.ops) != SITES.keys():
            raise ValueError("Unexpected GR00T projection stages")
        for name, implementation in STAGES.items():
            upstream, args = runtime.ops[name]
            if upstream.__name__ != implementation.__name__:
                raise ValueError(f"Unexpected GR00T projection stage {upstream.__name__!r}")
            runtime.ops[name] = implementation, args
        runtime.launch_exact = self.dispatch
        runtime.fp16_nn = self.pointer_projection
        runtime.groot_fused_projection = self.pointer_projection
        runtime.groot_begin_inputs = self.begin
        runtime.groot_end_inputs = self.end
        return dict(rewrite_sites=SITES,scratch_bytes=self.input.nbytes+self.output.nbytes)

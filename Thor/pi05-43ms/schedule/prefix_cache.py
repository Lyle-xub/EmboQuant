"""Selected persistent prefix operand cache."""
from contextlib import contextmanager
import ctypes as ct
import torch


class PrefixPayloads:
    def __init__(self,router,native):
        self.dense=router.dense
        lib=ct.CDLL(str(native/"prefix-cache.so"))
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

import os
"""SM120 native FlashRT multi-width BF16 projection over resident two-bit planes."""
import ctypes
from functools import lru_cache
import hashlib
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

FLASHRT_SOURCE = Path(__file__).resolve().parents[2]
LIB = Path(os.environ["VLA_FULL_POLICY_KERNEL_LIB_DIR"])/"libflashrt_slice_sm120.so"
WIDTHS=(2,4,6,8)


@lru_cache(maxsize=1)
def _backend():
    lib=ctypes.CDLL(str(LIB))
    fn=lib.flashrt_slice_bf16_variant
    fn.argtypes=[ctypes.c_void_p]*6+[ctypes.c_int]*5+[ctypes.c_void_p,ctypes.c_int]
    fn.restype=ctypes.c_int
    return fn,lib


@lru_cache(maxsize=1)
def _identity():
    cubin=LIB.with_suffix(".cubin")
    return hashlib.sha256(cubin.read_bytes()).hexdigest()


@lru_cache(maxsize=1)
def _torch_binding():
    from torch.utils.cpp_extension import load
    source=FLASHRT_SOURCE/"csrc/gemm/slice_bound.cpp"
    if not source.is_file():source=LIB.parent/"_native_sources/slice_bound.cpp"
    tag=hashlib.sha256(source.read_bytes()+torch.__version__.encode()).hexdigest()[:14]
    return load(name="flashrt_slice_bound_"+tag,sources=[str(source)],
                extra_cflags=["-O3"],with_cuda=True,verbose=False)


class SliceAwareLinear(nn.Module):
    def __init__(self,words,scale,center,bias,k,n):
        super().__init__()
        self.register_buffer("words",words)
        self.register_buffer("scale",scale)
        self.register_buffer("center",center)
        self.register_buffer("bias",bias)
        self.in_features=k
        self.out_features=self.shape_n=n
        self.padded_k=words.shape[1]*16
        self.routes={}
        self._generation=0
        self.register_load_state_dict_post_hook(self._invalidate)

    def _invalidate(self,*_):
        self._generation+=1

    def _apply(self,fn,recurse=True):
        result=super()._apply(fn,recurse=recurse);self._invalidate()
        return result

    @classmethod
    @torch.no_grad()
    def from_packed_planes(cls,planes,scale,zero,in_features,bias=None):
        if planes.ndim!=3 or planes.shape[0]!=4 or planes.dtype!=torch.int32:
            raise ValueError("Expected int32 [4,ceil(K/16),N] base-first digit planes")
        k,n=in_features,planes.shape[2]
        if k<=0 or n<=0 or (k+15)//16!=planes.shape[1]:
            raise ValueError("Invalid matrix dimensions")
        if not planes.is_cuda or torch.cuda.get_device_capability(planes.device)!=(12,0):
            raise ValueError("Expected SM120 CUDA device")
        groups=(k+127)//128
        if scale.shape!=(groups,n) or zero.shape!=scale.shape:
            raise ValueError("Invalid group parameter geometry")
        params=[scale,zero]
        if bias is not None:
            if bias.shape!=(n,):raise ValueError("Incompatible bias")
            params.append(bias)
        if any(t.device!=planes.device or not t.is_floating_point() for t in params):
            raise ValueError("Group parameters and bias must be floating point on the bank's device")
        pn=(n+7)//8*8;pk=groups*128
        words=F.pad(planes,(0,pn-n,0,pk//16-planes.shape[1])).contiguous()
        s=F.pad(scale.float(),(0,pn-n)).to(torch.bfloat16).contiguous()
        c=F.pad((2-zero.float())*scale.float(),(0,pn-n)).to(torch.bfloat16).contiguous()
        b=None if bias is None else bias.to(torch.bfloat16).contiguous()
        return cls(words,s,c,b,k,n)

    def prepare(self,widths=WIDTHS):
        if any(b not in WIDTHS for b in widths):raise ValueError("Invalid width")
        _backend()
        return self

    def set_route(self,rows,bits,variant):
        if rows<=0 or bits not in WIDTHS or variant not in (1,2,3,4,5):
            raise ValueError("Invalid native FlashRT schedule")
        self.routes[rows,bits]=variant
        self._invalidate()

    def describe(self,x,bits):
        rows=x if isinstance(x,int) else x.numel()//self.in_features
        variant=self.routes.get((rows,bits),0)
        selected=variant or (1 if rows<=2 else 2 if rows<=64 else 3)
        return dict(backend="flashrt_native_sm120",T=rows,K=self.in_features,M=self.out_features,
                    bits=bits,width=bits,compiled_weight_width=bits,cubin_sha256=_identity(),
                    symbol="slice_gemv_sm120" if selected==1 else "slice_mma_sm120",
                    variant=selected,word_zip=selected in (4,5),stages=3 if selected==5 else 0 if selected==1 else 2,
                    base_ptr=self.words.data_ptr(),active_bytes=self.words.nbytes*bits//8,
                    total_bytes=self.words.nbytes,physical_tiling=[1,32,16] if selected==1 else
                    [32,128,128] if selected==5 else [32,128,128 if bits<=4 else 64] if selected==2 or (selected==4 and rows<=64) else [64,128,64])

    def experimental_variants(self,rows,bits):
        return [4,5] if bits>=4 else [5]

    def launch_into(self,x_ptr,y_ptr,rows,bits,stream_ptr):
        if bits not in WIDTHS:raise ValueError("Width must be 2, 4, 6 or 8")
        fn=_backend()[0]
        err=fn(x_ptr,self.words.data_ptr(),self.scale.data_ptr(),self.center.data_ptr(),
               0 if self.bias is None else self.bias.data_ptr(),y_ptr,rows,self.out_features,
               self.in_features,self.padded_k,bits,stream_ptr,self.routes.get((rows,bits),0))
        if err:raise RuntimeError(f"FlashRT native slice GEMM CUDA status {err}")

    def forward(self,x,bits=4):
        if x.ndim<1 or not x.is_floating_point() or x.shape[-1]!=self.in_features or x.device!=self.words.device:
            raise ValueError("Expected floating-point input on bank device with matching K")
        if self.words.dtype!=torch.int32 or self.scale.dtype!=torch.bfloat16 or self.center.dtype!=torch.bfloat16:
            raise ValueError("Packed bank dtype changed; rebuild the BF16 projection")
        if bits not in WIDTHS:raise ValueError("Invalid width")
        with torch.cuda.device(x.device):
            a=x.to(torch.bfloat16).contiguous()
            y=torch.empty((*x.shape[:-1],self.out_features),device=x.device,dtype=torch.bfloat16)
            if x.numel():
                self.launch_into(a.data_ptr(),y.data_ptr(),x.numel()//self.in_features,bits,
                                 torch.cuda.current_stream(x.device).cuda_stream)
            return y.to(x.dtype)

    def bind(self,bits,*,prepared=True):
        self.prepare((bits,))
        return BoundSlice(self,bits,prepared)


class BoundSlice:
    def __init__(self,layer,bits,prepared):
        self.layer=layer
        self.bits=bits
        self.prepared=prepared
        self._refresh()

    def _refresh(self):
        layer=self.layer
        self.generation=layer._generation
        if self.prepared:
            pointer=ctypes.cast(_backend()[0],ctypes.c_void_p).value
            selection={t:v for (t,b),v in layer.routes.items() if b==self.bits}
            self.handle=_torch_binding().Bound(pointer,layer.words,layer.scale,layer.center,layer.bias,
                                               layer.in_features,layer.out_features,self.bits,selection)
            self.call=self.handle.run

    def __call__(self,x):
        if self.generation!=self.layer._generation:self._refresh()
        if self.prepared and not (self.layer._forward_pre_hooks or self.layer._forward_hooks):
            return self.call(x)
        return self.layer(x,self.bits)

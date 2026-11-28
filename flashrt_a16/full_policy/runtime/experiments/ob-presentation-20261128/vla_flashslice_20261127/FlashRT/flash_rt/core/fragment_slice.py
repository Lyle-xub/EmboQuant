"""Driver-launched, SHA-verified, fragment-interleaved SM120 progressive GEMM."""
import ctypes
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import torch
from torch import nn
from .slice_aware import SliceAwareLinear, WIDTHS

FLASHRT_SOURCE = Path(__file__).resolve().parents[2]
LIB = Path(os.environ["VLA_FULL_POLICY_KERNEL_LIB_DIR"])/"libflashrt_fragment_sm120.so"
FIELDS=("k","n","bits","bias","bm","bn","bk","ctas","threads","smem","ctarows","ctacols",
        "tma_a","tma_b","tma_c","tma_scale","tma_zero","tma_bias","bulk","pdl")
class ABIError(RuntimeError):pass

def check(result):
    if result:raise ABIError(f"FlashRT SM120 fragment CUDA status {result}")

@lru_cache(maxsize=1)
def backend():
    lib=ctypes.CDLL(str(LIB));ptr=ctypes.c_void_p;num=ctypes.c_int
    lib.flashrt_fragment_pack.argtypes=[ptr,ptr,num,num,num,num,ptr]
    lib.flashrt_fragment_open.argtypes=[ctypes.c_char_p,ctypes.c_char_p,ctypes.POINTER(num),ctypes.POINTER(ptr)]
    lib.flashrt_fragment_launch.argtypes=[ptr]*8+[num,ptr]
    return lib

@lru_cache(maxsize=2)
def catalog(path):
    data=json.loads(path.read_bytes());maps={}
    for r in data["routes"]:
        key=r["model"],r["K"],r["M"],r["bias"]
        maps.setdefault(key,{}).setdefault(r["bits"],{})[r["T"]]=r["sha256"]
    precise={}
    for r in data.get("exact_overrides",[]):
        key=r["model"],r["K"],r["M"],r["bias"]
        precise.setdefault(key,{}).setdefault(r["bits"],{})[r["T"]]=r["sha256"]
    return maps,data["images"],precise

@lru_cache(maxsize=2048)
def opened(path,sha,device):
    image = catalog(path)[1][sha]
    pool = os.environ.get("VLA_FULL_POLICY_FRAGMENT_BIN")
    obj = Path(pool) / (sha + ".cubin") if pool else path.parent / image.get("file", "bin/" + sha + ".cubin")
    if hashlib.sha256(obj.read_bytes()).hexdigest()!=sha:raise ValueError("FlashRT fragment CUBIN identity changed")
    pointer=ctypes.c_void_p()
    with torch.cuda.device(device):
        check(backend().flashrt_fragment_open(os.fsencode(obj),image["symbol"].encode(),
            (ctypes.c_int*len(FIELDS))(*image["params"]),ctypes.byref(pointer)))
    return pointer.value

def group_layout(x,bias=False):
    perm=[0,1,8,9,16,17,24,25] if bias else list(range(0,64,8))
    count=sum(v<8 for v in perm)
    indices=torch.tensor([v+count*i for i in range(8//count) for v in perm],device=x.device)
    return x.reshape(-1,len(indices))[:,indices].contiguous().reshape(x.shape)

class FragmentSliceLinear(nn.Module):
    def __init__(self,words,scale,center,bias,path,selection,exact,k,n):
        super().__init__()
        self.register_buffer("words",words);self.register_buffer("scale",scale)
        self.register_buffer("center",center);self.register_buffer("bias",bias)
        self.path=path;self.selection=selection;self.exact=exact;self.in_features=k;self.out_features=n;self.shape_n=n
        self.handles={};self.locks={};self.generation=0
        self.register_load_state_dict_post_hook(self.invalidate)

    def invalidate(self,*_):
        self.generation+=1
        self.handles.clear();self.locks.clear()

    def _apply(self,fn,recurse=True):
        ret=super()._apply(fn,recurse=recurse);self.invalidate();return ret

    @classmethod
    @torch.no_grad()
    def from_packed_planes(cls,planes,scale,zero,in_features,bias=None,*,model,rows=None):
        path=Path(os.environ.get("FLASHRT_FRAGMENT_CATALOG",Path(__file__).resolve().parents[3]/"evidence/kernel/fragment/catalog.json"))
        if not path.is_file():raise FileNotFoundError(path)
        n=planes.shape[-1];k=int(in_features)
        model_maps=catalog(path)[0].get((model,k,n,bias is not None),{})
        if set(model_maps)!=set(WIDTHS) or k%128 or n%64:
            return SliceAwareLinear.from_packed_planes(planes,scale,zero,k,bias)
        if planes.shape!=(4,k//16,n) or planes.dtype!=torch.int32 or (scale.shape!=zero.shape or scale.shape!=(k//128,n)):
            raise ValueError("Invalid progressive bank")
        if not planes.is_cuda or torch.cuda.get_device_capability(planes.device)!=(12,0) or any(
            x.device!=planes.device or not x.is_floating_point() for x in (scale,zero)+(() if bias is None else (bias,))):
            raise ValueError("Expected SM120 tensors on one device")
        if bias is not None and bias.shape!=(n,):raise ValueError("Invalid bias")
        if rows is not None:
            expected=(rows,) if isinstance(rows,int) else tuple(rows)
            if not expected or any(t<=0 for t in expected):raise ValueError("Expected positive token counts")
        with torch.cuda.device(planes.device):
            source=planes.contiguous();words=torch.empty_like(source)
            check(backend().flashrt_fragment_pack(source.data_ptr(),words.data_ptr(),n,k//16,n,k//16,
                                                   torch.cuda.current_stream().cuda_stream))
            s=group_layout(scale.to(torch.bfloat16))
            c=group_layout(((2-zero.float())*scale.float()).bfloat16())
            b=None if bias is None else group_layout(bias.bfloat16(),True)
            return cls(words,s,c,b,path,model_maps,catalog(path)[2].get((model,k,n,bias is not None),{}),k,n)

    def entry(self,rows,width):
        if rows in self.exact.get(width,{}):return self.exact[width][rows],rows
        choices=self.selection[width]
        # Shape-N/K, dtypes, bias and widths are compiled. T is a runtime ABI parameter.
        origin=min(choices,key=lambda t:(abs(t-rows),t))
        return choices[origin],origin

    def describe(self,x,bits):
        t=x if isinstance(x,int) else x.numel()//self.in_features
        sha,origin=self.entry(t,bits);img=catalog(self.path)[1][sha]
        return dict(backend="flashrt_driver_fragment_sm120",T=t,K=self.in_features,M=self.out_features,bits=bits,
            width=bits,compiled_weight_width=img["params"][2],cubin_sha256=sha,mangled_name=img["symbol"],symbol=img["symbol"],
            variant="fragment",physical_tiling=img["block"],warp=img["warp"],stages=img["stages"],
            source_rows=origin,exact_rows=t==origin,executable_sha256=img["executable_sha256"],
            base_ptr=self.words.data_ptr(),total_bytes=self.words.nbytes,active_bytes=self.words.nbytes*bits//8)

    def prepare(self,widths=WIDTHS):
        if self.words.dtype!=torch.int32 or self.scale.dtype!=torch.bfloat16 or self.center.dtype!=torch.bfloat16:
            raise ValueError("Expected original BF16 fragment bank")
        for w in widths:
            for sha in (*self.selection[w].values(),*self.exact.get(w,{}).values()):
                if sha not in self.handles:self.handles[sha]=opened(self.path,sha,self.words.device)
        return self

    def launch_into(self,x_ptr,y_ptr,rows,bits,stream_ptr):
        sha,_=self.entry(rows,bits)
        if sha not in self.handles:self.prepare([bits])
        if stream_ptr not in self.locks:
            ext=torch.cuda.ExternalStream(stream_ptr,device=self.words.device) if stream_ptr else torch.cuda.default_stream(self.words.device)
            with torch.cuda.stream(ext):
                self.locks[stream_ptr]=torch.zeros(2048,dtype=torch.int32,device=self.words.device)
        check(backend().flashrt_fragment_launch(self.handles[sha],x_ptr,self.words.data_ptr(),self.scale.data_ptr(),
             self.center.data_ptr(),None if self.bias is None else self.bias.data_ptr(),y_ptr,self.locks[stream_ptr].data_ptr(),rows,stream_ptr))

    def forward(self,x,bits=4):
        if x.ndim<1 or not x.is_floating_point() or x.device!=self.words.device or x.shape[-1]!=self.in_features:raise ValueError("Invalid activation")
        with torch.cuda.device(x.device):
            a=x.to(torch.bfloat16).contiguous()
            y=torch.empty((*x.shape[:-1],self.out_features),dtype=torch.bfloat16,device=x.device)
            t=x.numel()//self.in_features
            if t:self.launch_into(a.data_ptr(),y.data_ptr(),t,bits,torch.cuda.current_stream().cuda_stream)
            return y.to(x.dtype)

    def bind(self,bits,*,prepared=True):
        self.prepare([bits])
        if not prepared:return lambda x:self(x,bits)
        return BoundFragment(self,bits)


@lru_cache(maxsize=1)
def bridge():
    from torch.utils.cpp_extension import load
    source=FLASHRT_SOURCE/"csrc/gemm/fragment_bound.cpp"
    if not source.is_file():source=LIB.parent/"_native_sources/fragment_bound.cpp"
    tag=hashlib.sha256(source.read_bytes()+torch.__version__.encode()).hexdigest()[:14]
    return load(name="flashrt_fragment_bound_"+tag,sources=[str(source)],with_cuda=True,extra_cflags=["-O3"])


class BoundFragment:
    def __init__(self,layer,width):
        self.layer=layer;self.width=width;self._refresh()

    def _refresh(self):
        l=self.layer
        l.prepare((self.width,))
        table={r:l.handles[sha] for r,sha in l.selection[self.width].items()}
        self.generation=l.generation
        self.handle=bridge().FragmentBound(ctypes.cast(backend().flashrt_fragment_launch,ctypes.c_void_p).value,
             l.words,l.scale,l.center,l.bias,l.in_features,l.out_features,table,
             {r:l.handles[sha] for r,sha in l.exact.get(self.width,{}).items()})
        self.call=self.handle.run

    def __call__(self,x):
        if self.generation!=self.layer.generation:self._refresh()
        if self.layer._forward_pre_hooks or self.layer._forward_hooks:return self.layer(x,self.width)
        return self.call(x)

"""Thor FlashRT NVFP4 projection fed by a live-width QG128 weight conversion."""

from dataclasses import dataclass
import ctypes as ct
import importlib
from pathlib import Path
from statistics import median
import sys

import torch

try:
    from .native import I, P, _call, _load
except ImportError:  # Standalone qualification script.
    from native import I, P, _call, _load


def flashrt_fp4(package):
    package = Path(package).resolve(strict=True)
    if package.name != "flash_rt":
        raise ValueError("Expected the pinned FlashRT native package directory")
    try:
        pkg = importlib.import_module("flash_rt")
    except ModuleNotFoundError as error:
        if error.name != "flash_rt":
            raise
        sys.path.insert(0,str(package.parent))
        pkg = importlib.import_module("flash_rt")
    if str(package) not in pkg.__path__:
        pkg.__path__.append(str(package))
    return importlib.import_module("flash_rt.flash_rt_fp4")


@dataclass
class FP4Bank:
    words: torch.Tensor
    scale: torch.Tensor
    center: torch.Tensor
    payload: torch.Tensor | None
    sfb: torch.Tensor | None
    previous: torch.Tensor | None
    executed_bits: torch.Tensor
    changed: torch.Tensor
    rtx_gains: torch.Tensor | None = None
    padded_shape: tuple | None = None


class NativeNVFP4:
    def __init__(self, pack_library, package, max_rows=512, device="cuda"):
        self.pack = _load(pack_library, "live_nvfp4_pack", [P]*9 + [I, I, P])
        self.fp4 = flashrt_fp4(package)
        self.device = torch.empty(0,device=device).device
        self.max_rows = max_rows
        self.activation = self.sfa = self.payload = self.sfb = torch.empty(0,dtype=torch.uint8,device=self.device)
        self.zero = torch.empty(0,dtype=torch.bfloat16,device=self.device)
        self.cached_bytes = 0
        self.counter_bytes = 0
        self.started = False
        self.tiles = {}
        self.tile_workspace = self.activation[:0]

    def register_tiles(self, library, report):
        """Nominate bit-equal, faster bias-free GEMMs measured on this GPU and shape."""
        if self.started or report["device"] != torch.cuda.get_device_name(self.device):
            raise ValueError("Choose tiles on the matching device before graph capture")
        self.tile_gemm = _load(library,"live_fp4_gemm_variant",[P]*5+[I]*4+[P,ct.c_size_t,P,P])
        size = _load(library,"live_fp4_workspace",[I]*4)
        size.restype = ct.c_size_t
        for row in report["shapes"]:
            variants = row["variants"]
            base = variants["-1"]["samples_ms"]
            candidates = []
            for t in ("0","1","2"):
                s = variants[t]
                latency = s["samples_ms"]
                if (len(latency)==len(base) and len(base)>=12 and s["finite"] and s["changed_bf16_outputs"]==0
                    and sum(v<ref for v,ref in zip(latency,base))>=.8*len(base) and median(latency)<=.95*median(base)):
                    candidates.append((median(latency),int(t)))
            if candidates:
                shape = tuple(row["shape_mnk"])
                _,tile = min(candidates)
                self.tiles[shape] = tile
                self.tile_workspace = self._grow(self.tile_workspace,max(16,size(*shape,tile)))
        return self.tiles.copy()

    def _grow(self, t, size, *, zero=False):
        if t.numel() >= size:
            return t
        return (torch.zeros if zero else torch.empty)(size,dtype=t.dtype,device=self.device)

    def enable_padding(self, library):
        self.pack_padded = _load(library,"live_nvfp4_padded",[P]*9 + [I]*4 + [P])

    def prepare_padded(self, words, scale, center, logical_k, cache=True):
        if (words.shape[1],logical_k) not in ((4304,1152),(1152,4304)) or words.shape[2]*16!=logical_k:
            raise ValueError("Padded projection expects a CogACT SigLIP FFN weight")
        if not hasattr(self,"pack_padded"):
            raise RuntimeError("Enable the padded CUDA converter first")
        return self._prepare(words,scale,center,cache,pad=True)

    @torch.inference_mode()
    def prepare(self, words, scale, center, cache=True):
        return self._prepare(words,scale,center,cache,pad=False)

    @torch.inference_mode()
    def _prepare(self, words, scale, center, cache, pad):
        if self.started:
            raise RuntimeError("Prepare all NVFP4 banks before capturing")
        if words.ndim != 3 or words.shape[0] != 4 or words.dtype not in (torch.int32,torch.uint32):
            raise ValueError("Expected four packed 2-bit planes")
        _,n,kw = words.shape
        k = kw*16
        if n <= 0 or k <= 0 or (not pad and (n%128 or k%128)) or words.numel() > 2**31-1:
            raise ValueError(f"Unsupported NVFP4 weight shape {(n,k)}")
        if any(t.device != self.device or not t.is_contiguous() for t in (words,scale,center)):
            raise ValueError("Expected contiguous same-device QG128 tensors")
        if any(t.dtype != torch.bfloat16 or t.shape != (n,(k+127)//128) for t in (scale,center)):
            raise ValueError("Expected original BF16 scale and center [N,K/128]")
        padded_shape = None
        if pad:
            n,k = (n+127)//128*128, (k+127)//128*128
            padded_shape = (n,k)
        count = self.fp4.sfa_size_bytes(n,k,True)
        if count != n*k//16:
            raise ValueError("Weight SFB layout has uncovered padding")
        payload = sfb = previous = None
        if cache:
            payload = torch.empty(n*k//2,device=self.device,dtype=torch.uint8)
            sfb = torch.empty(count,device=self.device,dtype=torch.uint8)
            previous = torch.zeros(1,device=self.device,dtype=torch.int32)
            self.cached_bytes += payload.nbytes + sfb.nbytes + previous.nbytes
        else:
            self.payload = self._grow(self.payload,n*k//2)
            self.sfb = self._grow(self.sfb,count)
        self.activation = self._grow(self.activation,self.max_rows*k//2)
        self.sfa = self._grow(self.sfa,self.fp4.sfa_size_bytes(self.max_rows,k,False),zero=True)
        self.zero = self._grow(self.zero,n,zero=True)
        executed = torch.zeros(1,device=self.device,dtype=torch.int32)
        changed = torch.empty_like(executed)
        self.counter_bytes += changed.nbytes + executed.nbytes
        return FP4Bank(words,scale,center,payload,sfb,previous,executed,changed,padded_shape=padded_shape)

    @torch.inference_mode()
    def project(self, x, plan, selected_bits, bias=None, activation_producer=None):
        _,n,kw = plan.words.shape
        k, rows = kw*16,x.numel()//(kw*16)
        dtypes=(torch.bfloat16,) if activation_producer is None else (torch.bfloat16,torch.float16,torch.float32)
        if (x.device != self.device or x.dtype not in dtypes or x.shape[-1] != k
                or not x.is_contiguous() or not 0 < rows <= self.max_rows):
            raise ValueError("Invalid NVFP4 projection activation")
        if selected_bits.device != self.device or selected_bits.dtype != torch.int32 or selected_bits.numel() != 1:
            raise ValueError("Expected one device int32 width")
        if bias is not None and (bias.device!=self.device or bias.dtype!=torch.bfloat16 or bias.shape!=(n,)):
            raise ValueError("Invalid BF16 projection bias")
        self.started = True
        stream = torch.cuda.current_stream(self.device).cuda_stream
        payload = self.payload if plan.payload is None else plan.payload
        sfb = self.sfb if plan.sfb is None else plan.sfb
        prev = 0 if plan.previous is None else plan.previous.data_ptr()
        pack_args = (plan.words.data_ptr(),plan.scale.data_ptr(),plan.center.data_ptr(),selected_bits.data_ptr(),
                     prev,payload.data_ptr(),sfb.data_ptr(),plan.executed_bits.data_ptr(),plan.changed.data_ptr())
        real_n = n
        if plan.padded_shape is None:
            _call(self.pack,*pack_args,n,k,stream)
        else:
            pad_n,pad_k = plan.padded_shape
            _call(self.pack_padded,*pack_args,n,k,pad_n,pad_k,stream)
            if pad_k!=k:
                if activation_producer is not None:
                    raise ValueError("Custom activation producers must use the original aligned K")
                x=torch.nn.functional.pad(x,(0,pad_k-k))
            if pad_n!=n and bias is not None:
                bias=torch.nn.functional.pad(bias,(0,pad_n-n))
            n,k=pad_n,pad_k
        out = torch.empty((*x.shape[:-1],n),device=x.device,dtype=torch.bfloat16)
        if activation_producer is None:
            _call(self.fp4.quantize_fp4_dynamic_sfa_bf16_vec,x.data_ptr(),self.activation.data_ptr(),
                  self.sfa.data_ptr(),rows,k,False,stream)
        else:
            activation_producer(self.activation,self.sfa,stream)
        tile = self.tiles.get((rows,n,k))
        if bias is None and tile is not None:
            _call(self.tile_gemm,self.activation.data_ptr(),self.sfa.data_ptr(),payload.data_ptr(),sfb.data_ptr(),
                  out.data_ptr(),rows,n,k,tile,self.tile_workspace.data_ptr(),self.tile_workspace.nbytes,0,stream)
        else:
            b = self.zero if bias is None else bias
            _call(self.fp4.cutlass_fp4_gemm_bias_bf16,self.activation.data_ptr(),self.sfa.data_ptr(),
                  payload.data_ptr(),sfb.data_ptr(),b.data_ptr(),out.data_ptr(),rows,n,k,stream)
        return out if n==real_n else out[..., :real_n]

    def memory(self):
        return {"last_width_cache_bytes":self.cached_bytes, "receipt_and_state_bytes":self.counter_bytes,
                "shared_workspace_bytes":sum(t.nbytes for t in (self.activation,self.sfa,self.payload,self.sfb,
                                                                self.zero,self.tile_workspace))}

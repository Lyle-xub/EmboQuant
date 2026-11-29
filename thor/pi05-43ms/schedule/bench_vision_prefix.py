"""Paired measurement on the original FlashRT Thor FP8 pipeline."""
from collections import Counter
import json
from unittest.mock import patch
import weakref

import torch


GIB=1024**3


def read(path):
    return json.loads(path.read_text())


def save(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")


def memory_tracker():
    from flash_rt.core.cuda_buffer import CudaBuffer
    tracked=weakref.WeakValueDictionary()
    original=CudaBuffer.__init__

    def make(self,*args,**kw):
        original(self,*args,**kw)
        tracked[id(self)]=self

    def snapshot():
        torch.cuda.synchronize()
        raw=Counter()
        seen=set()
        for value in list(tracked.values()):
            if value.ptr.value and value.ptr.value not in seen:
                raw["managed" if value._managed else "device"]+=value.nbytes
                seen.add(value.ptr.value)
        allocated=torch.cuda.memory_allocated()
        return dict(torch_allocated_bytes=allocated,torch_reserved_bytes=torch.cuda.memory_reserved(),
                    torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                    native_cuda_buffers=dict(raw),audited_active_bytes=allocated+sum(raw.values()))

    return patch.object(CudaBuffer,"__init__",make),snapshot


class PackedLoader:
    def __init__(self,dense,scope,routes,pack_nvfp4_arena=False):
        from flash_rt.executors.torch_weights import Quant
        self.dense=dense
        self.scope=scope
        self.routes=routes
        self.projections={}
        self.counter=0
        self.arena=None
        original=Quant.apply

        def apply(obj,w,ctx):
            if type(ctx.target).__name__=="Pi05TorchFrontendThor":
                call=self.counter
                self.counter+=1
                stage,within=(
                    ("vision",call) if call<108 else
                    ("prefix",call-108) if call<180 else ("action",call-180))
                layer,part=divmod(within,4)
                if ctx.layer_idx!=layer or stage=="action" and layer>=18:
                    raise ValueError(("Native weight loader order changed",call,ctx.layer_idx,layer))
                if not (stage=="prefix" and layer==17 and part):
                    slot=layer if stage=="vision" else 27+layer
                    bits=tuple(sorted(set(self.routes[:,slot]))) if scope=="scoped" and stage!="action" else (2,4,6,8)
                    item=self.dense.prepare_weight(w,stage,layer,part,bits,scope)
                    self.projections[stage,layer,part]=self.arena.store(item) if self.arena else item
                    if pack_nvfp4_arena and hasattr(item,"fp4_mixed"):
                        item.fp4_mixed=tuple(self.arena.take(value) for value in item.fp4_mixed)
            return original(obj,w,ctx)

        self.use=patch.object(Quant,"apply",apply)

    def qualified(self):
        if self.counter!=252 or len(self.projections)!=249:
            raise ValueError((self.counter,len(self.projections)))

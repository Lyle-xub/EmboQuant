"""Intercept FlashRT model load and prepare the selected physical banks."""
import json
from unittest.mock import patch

import torch


def read(path):
    return json.loads(path.read_bytes())


class PackedLoader:
    def __init__(self,dense):
        from flash_rt.executors.torch_weights import Quant
        self.dense=dense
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
                    item=self.dense.prepare_weight(w,stage,layer,part,(2,4,6,8),"full")
                    self.projections[stage,layer,part]=self.arena.store(item)
            return original(obj,w,ctx)

        self.use=patch.object(Quant,"apply",apply)

    def qualified(self):
        if self.counter!=252 or len(self.projections)!=249:
            raise ValueError((self.counter,len(self.projections)))

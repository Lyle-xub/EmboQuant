"""Reuse the geometry-only Torch interpolation and visual rotary table."""
from collections import OrderedDict
from contextlib import contextmanager
import inspect
from unittest.mock import patch

import torch


class GeometryState:
    def __init__(self,core,limit=8):
        self.visual=core.backbone.model.model.visual
        self.limit=limit
        self.records=OrderedDict()
        self.hits=0
        self.misses=0
        self.sources={n:getattr(self.visual,n) for n in ("fast_pos_embed_interpolate","rot_pos_emb")}
        fields={n:inspect.getsource(getattr(type(self.visual),n)) for n in self.sources}
        if "self.pos_embed" not in fields["fast_pos_embed_interpolate"] or "self.rotary_pos_emb" not in fields["rot_pos_emb"]:
            raise ValueError("Unknown Qwen3-VL position table")

    def value(self,name,grid):
        weight=self.visual.pos_embed.weight
        revision=None if torch.is_inference(weight) else weight._version
        dims=tuple(map(tuple,grid.detach().cpu().tolist()))
        key=(name,dims,grid.device,grid.dtype,weight.data_ptr(),weight.dtype,revision,
             torch.is_autocast_enabled(),torch.get_autocast_dtype("cuda"))
        if key in self.records:
            self.hits+=1
            self.records.move_to_end(key)
        else:
            self.misses+=1
            self.records[key]=self.sources[name](grid).detach().clone()
            if len(self.records)>self.limit:self.records.popitem(last=False)
        return self.records[key]

    @contextmanager
    def installed(self):
        from contextlib import ExitStack
        with ExitStack() as stack:
            for n in self.sources:
                stack.enter_context(patch.object(self.visual,n,lambda grid_thw,_name=n:self.value(_name,grid_thw)))
            yield

"""Rehome heterogeneous immutable weight views in one aligned CUDA arena."""
import gc

import torch


def compact(projections):
    holders=[]
    end=0
    for projection in projections:
        for key in ("words","scale","center","special"):
            obj=getattr(projection,key)
            if obj is None:
                continue
            if not obj.is_contiguous():
                raise ValueError(f"Noncontiguous weight field {key}")
            start=(end+127)//128*128
            end=start+obj.nbytes
            holders.append((projection,key,start,obj.nbytes))
    arena=torch.empty(end,dtype=torch.uint8,device="cuda")
    start_allocated=torch.cuda.memory_allocated()
    for projection,key,start,length in holders:
        obj=getattr(projection,key)
        dest=arena.narrow(0,start,length).view(obj.dtype).view(obj.shape)
        dest.copy_(obj)
        setattr(projection,key,dest)
    del obj,dest
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    released=start_allocated-torch.cuda.memory_allocated()
    if released<sum(length for _,_,_,length in holders):
        raise ValueError("Former per-projection allocations remained alive")
    return arena,dict(arena_bytes=end,view_count=len(holders),former_allocations_released=released,
                      alignment=128)


class LoadArena:
    """Store final weights directly in one CUDA allocation during loading."""
    def __init__(self, size):
        self.storage=torch.empty(size,dtype=torch.uint8,device="cuda")
        self.end=0
        self.views=0

    def take(self,value):
        start=(self.end+127)//128*128
        self.end=start+value.nbytes
        if self.end>self.storage.nbytes:
            raise ValueError("The native weight arena exceeds the validated shape budget")
        result=self.storage.narrow(0,start,value.nbytes).view(value.dtype).view(value.shape)
        result.copy_(value)
        self.views+=1
        return result

    def store(self, weight):
        for name in ("words","scale","center","special"):
            obj=getattr(weight,name)
            if obj is not None:
                setattr(weight,name,self.take(obj))
        weight.gains={bits:(self.take(gain),host) for bits,(gain,host) in weight.gains.items()}
        return weight

    def metadata(self):
        return dict(arena_bytes=self.storage.nbytes,logical_end_bytes=self.end,view_count=self.views,alignment=128)

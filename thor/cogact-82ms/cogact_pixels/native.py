"""Pillow-equivalent 256×256 RGB to independent full 224×224 CogACT camera tower inputs."""

import ctypes as ct
import math
from pathlib import Path

import numpy as np
from PIL import Image
import torch


def coefficients(source=256,target=224):
    """Use the Pillow bicubic convolution polynomial, clipped support and signed 22-bit rounding."""
    if (source,target)!=(256,224):
        raise ValueError("This frontend specializes the fixed 256 to 224 CogACT camera transform")
    ratio=source/target
    support=2*ratio
    starts=np.empty(target,np.int32)
    weights=np.zeros((target,6),np.int32)
    for i in range(target):
        center=(i+.5)*ratio
        lo=max(0,int(center-support+.5))
        hi=min(source,int(center+support+.5))
        starts[i]=lo
        floating=[]
        for j in range(lo,hi):
            d=abs((j-center+.5)*(1./ratio))
            if d<1.:
                w=((1.5*d-2.5)*d)*d+1.
            elif d<2.:
                w=(((d-5.)*d+8.)*d-4.)*(-.5)
            else:
                w=0.
            floating.append(w)
        total=sum(floating)
        for j,w in enumerate(floating):
            value=w/total*(1<<22)
            weights[i,j]=int(value+math.copysign(.5,value))
    return starts,weights


class Pixels:
    def __init__(self, lib, table):
        if not (table.is_cuda and table.shape==(2,3,256) and table.dtype==torch.float32 and table.is_contiguous()):
            raise ValueError("Expected the original CogACT FLOAT32 tower normalization tables")
        self.table=table
        self.device=table.device
        self.first,self.weights=(torch.from_numpy(v).to(self.device) for v in coefficients())
        self.call=ct.CDLL(str(Path(lib).resolve(strict=True))).cogact_pixels
        self.call.argtypes=[ct.c_void_p]*8
        self.call.restype=ct.c_int

    def __call__(self,frame,verify=False):
        if isinstance(frame,Image.Image):
            if frame.mode!="RGB":
                raise ValueError("Expected an RGB camera observation")
            frame=np.array(frame,copy=True)
        if not isinstance(frame,np.ndarray) or frame.shape!=(256,256,3) or frame.dtype!=np.uint8:
            raise ValueError("Expected a fresh CPU uint8 256×256×3 RGB observation")
        if not frame.flags.c_contiguous or not frame.flags.writeable:
            frame=frame.copy(order="C")
        src=torch.from_numpy(frame).to(self.device,non_blocking=True)
        stage=torch.empty((256,224,3),device=self.device,dtype=torch.uint8)
        result=torch.empty((2,1,3,224,224),device=self.device,dtype=torch.float32)
        rgb=torch.empty((224,224,3),device=self.device,dtype=torch.uint8) if verify else None
        rc=self.call(src.data_ptr(),self.first.data_ptr(),self.weights.data_ptr(),self.table.data_ptr(),
                     stage.data_ptr(),result.data_ptr(),0 if rgb is None else rgb.data_ptr(),
                     torch.cuda.current_stream(self.device).cuda_stream)
        if rc: raise RuntimeError(f"GPU bicubic frontend failed with CUDA status {rc}")
        return (tuple(result.unbind(0)),rgb,stage) if verify else tuple(result.unbind(0))

"""Compare the vector QG128 packer byte-for-byte against the archived packer."""

import argparse
import ctypes as ct
import json
from pathlib import Path

import torch

from qg128_native_port import I, P, call, sf_size, symbol


def verify(old, new):
    libs = [ct.CDLL(str(path)) for path in (old,new)]
    fixed = [symbol(lib,"pi05_qg128_transcode",[P]*6+[I]*6+[P]) for lib in libs]
    band = [symbol(lib,"pi05_qg128_gate_band_transcode",[P]*5+[I]*5+[P]) for lib in libs]
    torch.manual_seed(432577)
    cases=[]
    stream=torch.cuda.current_stream().cuda_stream
    for k,n in ((256,256),(1024,3072),(4096,2048)):
        words=torch.randint(-(1<<31),1<<31,(4,k//16,n),dtype=torch.int32,device="cuda")
        dense_scale=(torch.arange(k//128*n,device="cuda").reshape(k//128,n)%33/16).bfloat16()
        center=(torch.rand_like(dense_scale)-.5).contiguous()
        for width in (2,4,6,8):
            gain=torch.tensor([1./128 if width>4 else 1./512],dtype=torch.float32,device="cuda")
            src=[t.data_ptr() for t in (words,dense_scale,center,gain)]
            for layout in ((2,4) if width>4 else (0,1,3)):
                size=k*n if width>4 else k*n//2
                values=[torch.zeros(size,device="cuda",dtype=torch.uint8) for _ in libs]
                scales=[torch.zeros(sf_size(n,k),device="cuda",dtype=torch.uint8) for _ in libs]
                for op,o,s in zip(fixed,values,scales,strict=True):
                    call(op,*src,o.data_ptr(),s.data_ptr(),k,n,k,n,width,layout,stream)
                if not torch.equal(*values) or not torch.equal(*scales):
                    raise ValueError((width,layout,k,n,int((values[0]!=values[1]).sum())))
                cases.append(dict(k=k,n=n,width=width,layout=layout,bytes=size))
            if width>4:
                for start in (0,n//4):
                    values=[torch.empty(k*n//2,device="cuda",dtype=torch.uint8) for _ in libs]
                    for op,o in zip(band,values,strict=True):
                        call(op,*src,o.data_ptr(),k,n,n//2,width,start,stream)
                    if not torch.equal(*values):
                        raise ValueError((width,"band",start,k,n))
                    cases.append(dict(k=k,n=n,width=width,band_start=start,bytes=k*n//2))
    return cases


def verify_banks(banks, original):
    lib=ct.CDLL(str(original))
    fixed=symbol(lib,"pi05_qg128_transcode",[P]*6+[I]*6+[P])
    band=symbol(lib,"pi05_qg128_gate_band_transcode",[P]*5+[I]*5+[P])
    stream=torch.cuda.current_stream().cuda_stream
    report=[]
    for name,bank in banks:
        k,n=bank.k,bank.out_features
        data=torch.empty(k*n,device="cuda",dtype=torch.uint8)
        expected=torch.empty_like(data)
        scales=torch.zeros(sf_size(n,k),device="cuda",dtype=torch.uint8)
        reference=torch.zeros_like(scales)
        for width,gain in bank.gains.items():
            low=width<=4
            layout=0 if low else 2
            size=k*n//2 if low else k*n
            bank.encode_packet(width,layout,False,data.data_ptr(),scales.data_ptr(),stream)
            args=[x.data_ptr() for x in (bank.words,bank.scale,bank.center,gain)]
            call(fixed,*args,expected.data_ptr(),reference.data_ptr(),k,n,k,n,width,layout,stream)
            different=int((data[:size]!=expected[:size]).sum())
            scale_different=int((scales!=reference).sum()) if low else 0
            report.append(dict(bank=name,width=width,k=k,n=n,weight_mismatches=different,scale_mismatches=scale_different))
            if bank.bands and not low:
                bank.encode_packet(width,2,True,data.data_ptr(),scales.data_ptr(),stream)
                for index in (0,1):
                    offset=index*k*n//2
                    call(band,*args,expected.data_ptr()+offset,k,n,n//2,width,index*n//4,stream)
                report.append(dict(bank=name,width=width,k=k,n=n,weight_mismatches=int((data!=expected).sum()),
                                   scale_mismatches=0,banded=True))
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("old",type=Path)
    p.add_argument("new",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    assert torch.cuda.get_device_name()=="NVIDIA GeForce RTX 5090"
    cases=verify(args.old,args.new)
    args.out.write_text(json.dumps(cases,indent=2)+"\n",encoding="utf-8")
    print(f"Compared {len(cases)} QG128 layouts and bands byte-for-byte")

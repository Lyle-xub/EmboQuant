"""Exact single-bank prefix and CUDA Graph checks for the native FlashRT backend."""
import json
from pathlib import Path
import sys
import torch
import torch.nn.functional as F

from flash_rt.core.slice_aware import SliceAwareLinear


@torch.inference_mode()
def validate():
    torch.manual_seed(631)
    records=[]
    for k,n,bias in [(65,13,True),(256,384,True),(7,7,False),(1024,1024,False)]:
        d=torch.randint(0,4,(4,n,k),dtype=torch.int64,device="cuda")
        padded=F.pad(d,(0,(-k)%16)).reshape(4,n,-1,16)
        words=(padded << (2*torch.arange(16,device="cuda"))).sum(-1).to(torch.int32).transpose(1,2).contiguous()
        scale=torch.rand((k+127)//128,n,device="cuda")+.2
        z=torch.rand_like(scale)+1.4
        b=torch.randn(n,device="cuda")*.2 if bias else None
        layer=SliceAwareLinear.from_packed_planes(words,scale,z,k,b).prepare()
        refs={}
        code=torch.zeros(n,k,device="cuda")
        for ix in range(4):
            code=code*4+d[ix]
            v=((code+.5)/(4**ix)-2).bfloat16().float()
            s=scale.T.bfloat16().float().repeat_interleave(128,dim=1)[:,:k]
            c=((2-z)*scale).T.bfloat16().float().repeat_interleave(128,dim=1)[:,:k]
            refs[2*(ix+1)]=(v*s+c).bfloat16().float()
        bound={bits:layer.bind(bits) for bits in refs}
        for t in (1,10,41,128):
            u=torch.randn(t,2*k,device="cuda",dtype=torch.bfloat16)
            x=u[:,::2]
            for bits in (2,4,6,8,2):
                fn=bound[bits]
                y=fn(x)
                ref=F.linear(x.float(),refs[bits],None if b is None else b.bfloat16().float())
                err=float((y.float()-ref).norm()/ref.norm().clamp_min(1e-6))
                if not torch.isfinite(y).all() or err>.012:raise RuntimeError((t,k,n,bits,err))
                records.append(dict(**layer.describe(t,bits),rrms=err))
        if len({layer.words[:b//2].data_ptr() for b in refs})!=1:raise ValueError("physical bank changed")
        # A one-hot query also checks digit ordering and BF16 rounding independently.
        mark=F.one_hot(torch.arange(37,device="cuda")%k,k).bfloat16()
        for bits in refs:
            expected=(refs[bits][:,torch.arange(37,device="cuda")%k].T + (0 if b is None else b.bfloat16().float())).bfloat16()
            if not torch.equal(bound[bits](mark),expected):raise ValueError(("one-hot",k,n,bits))
        x=torch.randn(10,k,device="cuda",dtype=torch.bfloat16)
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):ey=layer(x,4)
        stream.synchronize()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=stream):outputs=[bound[b](x) for b in (8,2,6,4)]
        for i in (1,-1):
            x.copy_(mark[:10]*i)
            graph.replay()
            for bits,y in zip((8,2,6,4),outputs):
                if not torch.equal(y,layer(x,bits)):raise ValueError(("changed-input graph",bits,k))
    return dict(status="PASS",gpu=torch.cuda.get_device_name(),cases=records,one_hot_exact=True,changed_graph_inputs=True)


if __name__=="__main__":
    result=validate()
    if len(sys.argv)>1:Path(sys.argv[1]).write_text(json.dumps(result,indent=2))
    print("PASS",len(result["cases"]),max(r["rrms"] for r in result["cases"]))

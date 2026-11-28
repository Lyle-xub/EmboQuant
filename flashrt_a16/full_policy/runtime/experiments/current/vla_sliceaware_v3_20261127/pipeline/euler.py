"""Single-pass flow integration with the PyTorch multiply rounding preserved."""
import torch
import triton
import triton.language as tl


@triton.jit
def _advance(actions, velocity, timestep, out, n: tl.constexpr, tile: tl.constexpr):
    i=tl.program_id(0)*tile+tl.arange(0,tile)
    v=tl.load(velocity+i,i<n,other=0.)
    x=tl.load(actions+i,i<n,other=0.).to(tl.float32)
    dt=tl.load(timestep).to(v.dtype).to(tl.float32)
    product=(v.to(tl.float32)*dt).to(v.dtype).to(tl.float32)
    tl.store(out+i,x+product,i<n)


def advance(x,v,dt):
    if (x.dtype!=torch.float32 or v.dtype not in (torch.float32,torch.bfloat16,torch.float16)
            or dt.dtype!=torch.float32 or dt.shape or x.shape!=v.shape or x.device!=v.device or x.device!=dt.device
            or not x.is_cuda or not x.is_contiguous() or not v.is_contiguous() or not x.numel()):
        return x+dt*v
    result=torch.empty_like(x)
    _advance[(triton.cdiv(result.numel(),256),)](x,v,dt,result,result.numel(),256,num_warps=4,enable_fp_fusion=False)
    return result


@torch.inference_mode()
def verify(device="cuda"):
    torch.manual_seed(20261127)
    cases=0
    for shape in ((1,50,32),(1,49,7),(2,16,17)):
        for dtype in (torch.float32,torch.float16,torch.bfloat16):
            x=torch.randn(shape,dtype=torch.float32,device=device)
            v=torch.randn(shape,dtype=dtype,device=device)
            for value in (-.1,-.25,.125):
                dt=torch.tensor(value,device=device)
                y=advance(x,v,dt)
                if not torch.equal(y,x+dt*v):raise ValueError((shape,dtype,value,(y-(x+dt*v)).abs().max().item()))
                cases+=1
    return cases

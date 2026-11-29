"""Expand a packed native FP4 operand for the strict projection check."""
import torch


def expand(data, scales, rows, k):
    rr = torch.arange(rows,device="cuda")[:,None]
    gg = torch.arange(k//16,device="cuda")[None,:]
    indices = (rr//128*(k//64)+gg//4)*512 + (rr%32)*16 + ((rr//32)%4)*4 + gg%4
    sf = scales[indices].to(torch.int32)
    mant = (sf & 7).float()
    exp = (sf>>3) & 15
    factors = torch.where(exp==0,mant/512.,torch.ldexp(1.+mant/8.,exp-7))
    byte = data[:rows*k//2].reshape(rows,-1).to(torch.int32)
    q = torch.stack((byte & 15,byte >> 4),dim=-1).reshape(rows,k//16,16)
    lut = torch.tensor([0,.5,1,1.5,2,3,4,6],device="cuda")
    return ((1-2*(q>>3))*lut[q&7]*factors[:,:,None]).reshape(rows,k)

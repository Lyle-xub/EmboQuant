"""Independent CPU FP64 oracle for prefix-depth affine slice weights."""
import torch


def chunk_fp64_oracle(x, q, scales, offsets, depth, bias=None, qgroup=128):
    if not 1 <= depth <= q.shape[0]:
        raise ValueError('depth outside slice range')
    x=x.detach().cpu().double();q=q.detach().cpu().double()
    s=scales.detach().cpu().double();a=offsets.detach().cpu().double()
    out=torch.zeros(x.shape[0],q.shape[1],dtype=torch.float64)
    for b in range(s.shape[-1]):
        lo,hi=b*qgroup,min((b+1)*qgroup,x.shape[-1])
        weight=torch.zeros(q.shape[1],hi-lo,dtype=torch.float64)
        for e in range(depth):
            weight+=s[e,:,b,None]*q[e,:,lo:hi]+a[e,:,b,None]
        out+=x[:,lo:hi]@weight.T
    if bias is not None:out+=bias.detach().cpu().double()
    return out

import torch
from .packed import unpack_mobislices, validate_input

def dequantize(p, dtype=torch.float32):
    b = torch.arange(p.K, device=p.device) // p.QG
    return p.scales.to(dtype)[..., b] * unpack_mobislices(p).to(dtype) + p.offsets.to(dtype)[..., b]

def reference_mobislice_mm(x, p, mask=None, *, fixed_slices=None, dtype=torch.float32):
    validate_input(x, p, mask, fixed_slices)
    w = dequantize(p, dtype)
    y = torch.zeros((x.shape[0], p.M), dtype=dtype, device=x.device)
    for e in range(fixed_slices or p.E):
        z = x.to(dtype) @ w[e].T
        # where avoids 0*NaN from inactive slices.
        y += z if mask is None else torch.where(mask[:, e, None], z, 0)
    if p.bias is not None: y += p.bias.to(dtype)
    return y.contiguous()

def lut_reference_mm(x, p, mask=None, *, fixed_slices=None):
    """Independent small-shape oracle, constructs tables without dense weights."""
    validate_input(x, p, mask, fixed_slices)
    n = x.shape[0]
    ids = torch.arange(4**p.g, device=x.device)
    digits = torch.stack([(ids >> (2*j)) & 3 for j in range(p.g)], 0).float()
    y = torch.zeros(n, p.M, device=x.device)
    for b in range(p.B):
        raw = torch.zeros(p.E, n, p.M, device=x.device)
        for t in range(b*p.QG//p.g, min((b+1)*p.QG//p.g, p.T)):
            part = x[:, t*p.g:min((t+1)*p.g, p.K)]
            part = torch.nn.functional.pad(part, (0, p.g-part.shape[1]))
            table = part @ digits
            for e in range(fixed_slices or p.E): raw[e] += table[:, p.codes[e, t].long()]
        sx = x[:, b*p.QG:min((b+1)*p.QG, p.K)].sum(1, keepdim=True)
        for e in range(fixed_slices or p.E):
            z = raw[e]*p.scales[e, :, b] + sx*p.offsets[e, :, b]
            y += z if mask is None else torch.where(mask[:, e, None], z, 0)
    if p.bias is not None: y += p.bias
    return y.contiguous()

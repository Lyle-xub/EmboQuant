"""Versioned little-endian base-4 weights. Packing is an offline operation."""
from dataclasses import dataclass, field
import torch

def tensor_check(x, shape, dtype, device=None, name="tensor"):
    if not isinstance(x, torch.Tensor) or tuple(x.shape) != tuple(shape):
        raise ValueError(f"{name} must have shape {tuple(shape)}")
    if x.dtype != dtype:
        raise TypeError(f"{name} must be {dtype}")
    if not x.is_contiguous():
        raise ValueError(f"{name} must be contiguous; make layout conversion explicit")
    if device is not None and x.device != device:
        raise ValueError(f"{name} device mismatch")
    if x.requires_grad:
        raise ValueError("AMV-LUT is inference-only")
    if x.numel()>2147483647:
        raise ValueError("32-bit kernel indexing limit exceeded")

@dataclass(frozen=True)
class MoBiPackedWeights:
    codes: torch.Tensor
    scales: torch.Tensor
    offsets: torch.Tensor
    K: int
    M: int
    E: int
    g: int = 4
    QG: int = 128
    bias: torch.Tensor | None = None
    version: int = 1
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.version != 1 or self.g not in (2, 4) or self.QG <= 0 or self.QG % self.g:
            raise ValueError("Version 1 requires g in {2,4} and positive QG divisible by g")
        if not 1 <= self.E <= 4 or min(self.K, self.M) <= 0:
            raise ValueError("Require E=1..4, K>0, M>0")
        tensor_check(self.codes, (self.E, self.T, self.M), torch.uint8, name="codes")
        for name, x in (("scales", self.scales), ("offsets", self.offsets)):
            tensor_check(x, (self.E, self.M, self.B), torch.float32, self.device, name)
            if not torch.isfinite(x).all().item():
                raise ValueError(f"{name} must be finite")
        if not (self.scales > 0).all().item():
            raise ValueError("scales must be positive")
        if self.g == 2 and (self.codes > 15).any().item():
            raise ValueError("g=2 codes must fit four bits")
        if self.K % self.g and (self.codes[:, -1] >> (2*(self.K % self.g))).any().item():
            raise ValueError("Padding digits must be zero")
        if self.bias is not None:
            tensor_check(self.bias, (self.M,), torch.float32, self.device, "bias")
            if not torch.isfinite(self.bias).all().item():
                raise ValueError("bias must be finite")

    @property
    def T(self): return (self.K + self.g - 1) // self.g
    @property
    def B(self): return (self.K + self.QG - 1) // self.QG
    @property
    def device(self): return self.codes.device
    def to(self, device):
        return MoBiPackedWeights(self.codes.to(device), self.scales.to(device), self.offsets.to(device),
            self.K, self.M, self.E, self.g, self.QG, None if self.bias is None else self.bias.to(device),
            self.version, dict(self.metadata))

def pack_mobislices(q, scales, offsets, small_group=4, quant_group=128, bias=None, metadata=None):
    if not isinstance(q, torch.Tensor) or q.ndim != 3:
        raise ValueError("q must be [E,M,K]")
    tensor_check(q, q.shape, torch.uint8, name="q")
    e, m, k = q.shape
    if min(e, m, k) <= 0 or e > 4 or small_group not in (2, 4):
        raise ValueError("Require E=1..4, M/K>0, g=2 or 4")
    if (q > 3).any().item(): raise ValueError("q digits must be 0..3")
    t = (k+small_group-1)//small_group
    padded = torch.nn.functional.pad(q, (0, t*small_group-k)).reshape(e, m, t, small_group)
    codes = torch.zeros((e, m, t), dtype=torch.uint8, device=q.device)
    for j in range(small_group): codes |= padded[..., j] << (2*j)
    return MoBiPackedWeights(codes.transpose(1, 2).contiguous(), scales, offsets, k, m, e,
                             small_group, quant_group, bias, metadata=dict(metadata or {}))

def unpack_mobislices(p):
    q = torch.stack([(p.codes >> (2*j)) & 3 for j in range(p.g)], -1)
    return q.permute(0, 2, 1, 3).reshape(p.E, p.M, -1)[..., :p.K].contiguous()

def validate_input(x, p, mask=None, fixed_slices=None):
    if not isinstance(x, torch.Tensor) or x.ndim != 2 or x.shape[0] <= 0:
        raise ValueError("X must be nonempty [N,K]")
    tensor_check(x, (x.shape[0], p.K), torch.float32, p.device, "X")
    if x.shape[0]*p.M>2147483647: raise ValueError("Output indexing limit exceeded")
    if fixed_slices is not None:
        if mask is not None or not isinstance(fixed_slices, int) or not 1 <= fixed_slices <= p.E:
            raise ValueError("fixed_slices requires mask=None and an integer 1..E")
    if mask is not None:
        tensor_check(mask, (x.shape[0], p.E), torch.bool, p.device, "mask")
        if not mask[:, 0].all().item(): raise ValueError("Base slice must always be active")
    return mask

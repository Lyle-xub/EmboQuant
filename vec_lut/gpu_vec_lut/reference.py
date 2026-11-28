"""Mathematical oracle. Packing is little-endian base 3, independent of GGUF."""
from dataclasses import dataclass
import torch


def check_group(g):
    if type(g) is not int or g not in (3, 4, 5):
        raise ValueError("group_size must be 3, 4, or 5")


def check_matrix(t, name, dtype):
    if not isinstance(t, torch.Tensor) or t.ndim != 2 or min(t.shape) <= 0:
        raise ValueError(f"{name} must be a nonempty 2D tensor")
    if t.dtype != dtype:
        raise TypeError(f"{name} must have dtype {dtype}")
    if not t.is_contiguous():
        raise ValueError(f"{name} must be contiguous; make the copy explicitly")
    if t.numel() > 2**31 - 1:
        raise ValueError(f"{name} exceeds supported 32-bit dimension range")


@dataclass(frozen=True)
class PackedTernaryWeights:
    """Treat data as immutable after validation; validate() checks external bytes."""
    data: torch.Tensor
    group_size: int
    original_K: int
    M: int
    alpha: torch.Tensor | None = None

    @property
    def device(self):
        return self.data.device

    def validate(self, *, values=True):
        check_group(self.group_size)
        check_matrix(self.data, "packed data", torch.uint8)
        if type(self.original_K) is not int or type(self.M) is not int or self.original_K <= 0 or self.M <= 0:
            raise ValueError("original_K and M must be positive")
        if self.data.shape != ((self.original_K + self.group_size - 1) // self.group_size, self.M):
            raise ValueError("packed data shape must be [ceil(K/g),M]")
        if self.alpha is not None:
            a = self.alpha
            if a.dtype != torch.float32 or a.shape != (self.M,) or not a.is_contiguous():
                raise ValueError("alpha must be contiguous float32 [M]")
            if a.device != self.device:
                raise ValueError("alpha and packed data must be on the same device")
            if a.requires_grad:
                raise ValueError("inference only: alpha must not require gradients")
        if values and bool((self.data >= 3 ** self.group_size).any()):
            raise ValueError("packed index out of range")
        return self

    def to(self, device):
        return PackedTernaryWeights(self.data.to(device), self.group_size, self.original_K,
                                    self.M, None if self.alpha is None else self.alpha.to(device))


@torch.no_grad()
def pack_ternary_reference(W, group_size=5, alpha=None):
    check_group(group_size)
    check_matrix(W, "W", torch.int8)
    if bool(((W < -1) | (W > 1)).any()):
        raise ValueError("W must contain only -1, 0, +1")
    M, K = W.shape
    G = (K + group_size - 1) // group_size
    padded = torch.zeros((M, G * group_size), dtype=torch.int16, device=W.device)
    padded[:, :K] = W
    powers = 3 ** torch.arange(group_size, dtype=torch.int64, device=W.device)
    codes = ((padded.reshape(M, G, group_size) + 1) * powers).sum(-1)
    result = PackedTernaryWeights(codes.T.to(torch.uint8).contiguous(), group_size, K, M, alpha)
    return result.validate(values=False)


@torch.no_grad()
def unpack_ternary_reference(packed):
    packed.validate()
    powers = 3 ** torch.arange(packed.group_size, device=packed.device)
    w = ((packed.data.T.to(torch.int64).unsqueeze(-1) // powers) % 3 - 1)
    return w.reshape(packed.M, -1)[:, :packed.original_K].to(torch.int8).contiguous()


def check_x(X, packed, *, cuda=False):
    check_matrix(X, "X", torch.float32)
    packed.validate(values=False)  # no host synchronization in the inference path
    if X.shape[1] != packed.original_K:
        raise ValueError("X K does not match packed original_K")
    if X.device != packed.device:
        raise ValueError("X and packed weights must be on the same device")
    if cuda and not X.is_cuda:
        raise ValueError("CUDA API requires CUDA tensors")
    if X.requires_grad:
        raise ValueError("inference only: X must not require gradients")


@torch.no_grad()
def reference_matmul(X, packed):
    check_x(X, packed)
    y = X @ unpack_ternary_reference(packed).float().T
    return y if packed.alpha is None else y * packed.alpha


@torch.no_grad()
def build_lut_reference(X, group_size=5, max_bytes=256 * 1024**2):
    check_group(group_size)
    check_matrix(X, "X", torch.float32)
    N, K = X.shape
    G, Q = (K + group_size - 1) // group_size, 3**group_size
    if G * Q * N * 4 > max_bytes:
        raise ValueError("global LUT exceeds max_bytes")
    padded = torch.zeros((N, G * group_size), dtype=X.dtype, device=X.device)
    padded[:, :K] = X
    digits = ((torch.arange(Q, device=X.device)[:, None] //
               (3 ** torch.arange(group_size, device=X.device))) % 3 - 1).float()
    return torch.einsum("ngj,qj->gqn", padded.reshape(N, G, group_size), digits).contiguous()


@torch.no_grad()
def lookup_reference(L, packed):
    packed.validate()
    if L.ndim != 3 or L.shape[:2] != (packed.data.shape[0], 3**packed.group_size):
        raise ValueError("L must have shape [G,3**g,N]")
    if L.device != packed.device or L.dtype != torch.float32:
        raise ValueError("L must be float32 on packed device")
    t = torch.arange(L.shape[0], device=L.device)[:, None]
    y = L[t, packed.data.long()].sum(0).T.contiguous()
    return y if packed.alpha is None else y * packed.alpha

"""Inference-only FP32 modules. Dense-to-ternary conversion is explicit and lossy."""
from __future__ import annotations

import torch
from torch import nn
from .api import pack_weights, vec_lut_mm, direct_ternary_mm, dense_weights
from .reference import PackedTernaryWeights
from .reference import unpack_ternary_reference


@torch.no_grad()
def residual_ternary(weight, planes=1, iterations=12):
    """Greedy residual ternary approximation with row-wise least-squares scales.

    Each plane alternates nearest-centroid assignment and scale fitting. This
    is an uncalibrated weight-only experiment, not lossless packing or QAT.
    """
    if weight.ndim != 2 or min(weight.shape) <= 0 or not weight.is_floating_point():
        raise ValueError("weight must be a nonempty floating-point matrix")
    if not torch.isfinite(weight).all():
        raise ValueError("weight must be finite")
    if type(planes) is not int or not 1 <= planes <= 8:
        raise ValueError("planes must be an integer in [1,8]")
    if type(iterations) is not int or iterations <= 0:
        raise ValueError("iterations must be positive")
    residual = weight.detach().float().clone()
    result = []
    for _ in range(planes):
        absolute = residual.abs()
        scale = absolute.mean(1) * 1.5
        for _ in range(iterations):
            active = absolute > scale[:, None] * 0.5
            scale = (absolute * active).sum(1) / active.sum(1).clamp_min(1)
        # Final assignment and optimal scale for that assignment.
        active = absolute > scale[:, None] * 0.5
        scale = (absolute * active).sum(1) / active.sum(1).clamp_min(1)
        ternary = (residual.sign() * active).to(torch.int8).contiguous()
        result.append((ternary, scale.contiguous()))
        residual.sub_(ternary.float() * scale[:, None])
    return result


class TernaryLinear(nn.Module):
    """Cache base-3 weights once; all backends use the same packed bytes/scales.

    Inputs/output/accumulation FP32. Explicit contiguous flattening belongs to
    forward and thus is included in policy latency. No silent dtype conversion.
    GEMM caches the reconstructed FP32 weight once. Direct and Vec-LUT retain
    the same packed planes/scales; floating-point reduction order may differ.
    Bias is added once after summing all planes.
    """
    def __init__(self, planes, bias=None, *, group_size=5, backend="vec_lut"):
        super().__init__()
        if not planes:
            raise ValueError("at least one ternary plane is required")
        self.group_size = group_size
        self.out_features, self.in_features = planes[0][0].shape
        self.num_planes = len(planes)
        for i, (weight, scale) in enumerate(planes):
            if tuple(weight.shape) != (self.out_features, self.in_features):
                raise ValueError("plane shapes differ")
            p = pack_weights(weight, group_size, scale)
            self.register_buffer(f"codes_{i}", p.data)
            self.register_buffer(f"scale_{i}", p.alpha)
        if bias is not None and (bias.shape != (self.out_features,) or bias.dtype != torch.float32):
            raise ValueError("bias must be FP32 [out_features]")
        self.register_buffer("bias", None if bias is None else bias.detach().clone())
        self.set_backend(backend)
        self.eval()

    def packed(self, i):
        return PackedTernaryWeights(getattr(self, f"codes_{i}"), self.group_size,
                                    self.in_features, self.out_features, getattr(self, f"scale_{i}"))

    def set_backend(self, backend):
        if backend not in ("vec_lut", "direct", "gemm"):
            raise ValueError("backend must be vec_lut, direct or gemm")
        dense = None
        if backend == "gemm":
            for i in range(self.num_planes):
                p = self.packed(i)
                plane = dense_weights(p)
                if p.alpha is not None:
                    plane = plane * p.alpha
                dense = plane if dense is None else dense + plane
        self.register_buffer("dense_weight", dense, persistent=False)
        self.backend = backend
        return self

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        self.set_backend(self.backend)

    @torch.no_grad()
    def forward(self, x):
        if x.dtype != torch.float32 or x.requires_grad:
            raise ValueError("TernaryLinear requires FP32 inference input without gradients")
        if x.ndim < 1 or x.shape[-1] != self.in_features or x.numel() == 0:
            raise ValueError("invalid input shape")
        flat = x.reshape(-1, self.in_features).contiguous()
        result = None
        if self.backend == "gemm":
            self.packed(0).validate(values=False)
            result = flat @ self.dense_weight
        for i in range(self.num_planes):
            if self.backend == "gemm":
                break
            p = self.packed(i)
            p.validate(values=False)
            if flat.device != p.device:
                raise ValueError("input and packed weights must be on the same device")
            if self.backend == "direct":
                value = direct_ternary_mm(flat, p, impl="direct_tuned")
            else:
                value = vec_lut_mm(flat, p)
            result = value if result is None else result + value
        if self.bias is not None:
            result = result + self.bias
        return result.reshape(*x.shape[:-1], self.out_features)


class FP32Boundary(nn.Module):
    """Explicit bridge for a separately labeled mixed-precision experiment."""
    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(self, x):
        return self.inner(x.float()).to(x.dtype)


class TernaryGateUp(nn.Module):
    """One packed matmul for gate/up, with the identical already-quantized bytes."""
    def __init__(self, gate, up, *, mixed=False):
        super().__init__()
        if (gate.in_features != up.in_features or gate.num_planes != up.num_planes or
            gate.group_size != up.group_size or gate.backend != up.backend):
            raise ValueError("incompatible gate/up representations")
        planes = [(torch.cat([unpack_ternary_reference(gate.packed(i)), unpack_ternary_reference(up.packed(i))]),
                   torch.cat([gate.packed(i).alpha, up.packed(i).alpha])) for i in range(gate.num_planes)]
        if gate.bias is not None or up.bias is not None:
            raise ValueError("PI05 gate/up fusion expects bias-free projections")
        self.inner = TernaryLinear(planes, group_size=gate.group_size, backend=gate.backend)
        self.gate_features = gate.out_features
        self.mixed = mixed

    def forward(self, x):
        output = self.inner(x.float() if self.mixed else x)
        gate, up = output[..., :self.gate_features], output[..., self.gate_features:]
        return (gate.to(x.dtype), up.to(x.dtype)) if self.mixed else (gate, up)


def fuse_ternary_gate_up(policy):
    """Opt-in ablation; no new quantization and no change to activation function."""
    count = 0
    for name, mlp in list(policy.named_modules()):
        if not name.endswith(".mlp.action_expert_mlp"):
            continue
        gate, up = mlp.gate_proj, mlp.up_proj
        mixed = isinstance(gate, FP32Boundary)
        gate = gate.inner if mixed else gate
        up = up.inner if mixed else up
        if not isinstance(gate, TernaryLinear) or not isinstance(up, TernaryLinear):
            raise ValueError("fusion requires existing ternary gate/up modules")
        mlp.gate_up_proj = TernaryGateUp(gate, up, mixed=mixed)
        del mlp.gate_proj
        del mlp.up_proj
        count += 1
    if count == 0:
        raise ValueError("no PI05 expert MLPs found")
    return count


def expert_ffn_linears(policy):
    return {name: layer for name, layer in policy.named_modules()
            if isinstance(layer, nn.Linear) and ".mlp.action_expert_mlp." in name
            and name.rsplit(".", 1)[-1] in ("gate_proj", "up_proj", "down_proj")}


@torch.no_grad()
def replace_expert_ffn(policy, *, planes=1, group_size=5, backend="vec_lut", mixed=False):
    """Replace only unfused expert FFNs, leaving the rest of the policy intact."""
    targets = expert_ffn_linears(policy)
    if not targets:
        raise ValueError("no unfused PI05 expert FFN layers found; disable gate/up fusion")
    records = []
    for name, layer in targets.items():
        if layer.weight.dtype != torch.float32 and not mixed:
            raise ValueError("strict mode requires FP32 weights; mixed bridge must be explicit")
        approximation = residual_ternary(layer.weight, planes)
        new = TernaryLinear(approximation, None if layer.bias is None else layer.bias.float(),
                            group_size=group_size, backend=backend)
        parent, key = name.rsplit(".", 1)
        setattr(policy.get_submodule(parent), key, FP32Boundary(new) if mixed else new)
        records.append({"name": name, "shape": list(layer.weight.shape), "planes": planes,
                        "g": group_size, "packed_bytes": sum(new.packed(i).data.numel() for i in range(planes)),
                        "scale_bytes": planes * layer.out_features * 4})
        targets[name] = None  # Release replaced GPU weights incrementally.
    return records

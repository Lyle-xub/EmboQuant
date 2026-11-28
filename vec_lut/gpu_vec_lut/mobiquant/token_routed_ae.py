"""Opt-in token-level MoBiQuant for the PI05 action expert."""

import torch
from torch import nn

from .api import PreparedAMV
from .full_ae import replace_linear_aliases
from .official_structured import OfficialStructuredWeights


def activation_rms_mask(x):
    """Choose nested 2/4/6/8-bit prefixes from one layer's FP32 token RMS.

    Standardize across tokens within this layer call. A single token or a
    degenerate distribution uses all four slices. Decisions stay on device.
    """
    if x.ndim != 2 or min(x.shape) < 1 or x.dtype != torch.float32:
        raise ValueError('Routing requires nonempty FP32 [N,K] activations')
    if x.shape[0] == 1:
        return torch.ones((1, 4), device=x.device, dtype=torch.bool)

    rms = x.square().mean(dim=1).sqrt()
    variance, mean = torch.var_mean(rms, correction=0)
    valid = torch.isfinite(variance) & (variance > 1e-12)
    score = (rms - mean) * variance.clamp_min(1e-12).rsqrt()
    return torch.stack((torch.ones_like(score, dtype=torch.bool),
                        (score > -0.75) | ~valid,
                        (score > 0.0) | ~valid,
                        (score > 0.75) | ~valid), dim=1)


class TokenRoutedAELinear(nn.Module):
    """Original PI05 dtype boundaries with FP32 route, projection, and bias."""

    def __init__(self, original, structure, n, *, method='lut', capture_routes=False):
        super().__init__()
        if not isinstance(structure, OfficialStructuredWeights):
            raise TypeError('Verified official MoBiQuant weight export required')
        self.p = structure.packed
        self.in_features, self.out_features = self.p.K, self.p.M
        if (original.in_features, original.out_features) != (self.in_features, self.out_features):
            raise ValueError('Projection and packed weight dimensions disagree')
        if original.weight.device != self.p.device or n < 1:
            raise ValueError('Weight devices must agree and token count must be positive')
        self.n = n
        self.capture_routes = capture_routes
        self.route_history = []
        # PI05 inspects native weight dtype even when the projection is replaced.
        self.register_buffer('weight', original.weight.detach(), persistent=False)
        example = torch.empty(n, self.in_features, device=self.p.device, dtype=torch.float32)
        if method == 'lut':
            from .review_backend import PreparedReviewAMV

            self.prepared = PreparedReviewAMV(example, structure, kind='s0z0')
        elif method == 'direct':
            self.prepared = PreparedAMV(example, self.p, impl='direct_packed_coalesced')
        else:
            raise ValueError('Choose lut or direct for a token-routed projection')

    def prepare_input(self, x):
        if x.ndim < 1 or x.shape[-1] != self.in_features or x.numel() != self.n * self.in_features:
            raise ValueError('Unprepared AE projection shape')
        return x.reshape(self.n, self.in_features).float().contiguous()

    def route(self, x):
        return activation_rms_mask(x)

    def project(self, x, mask):
        return self.prepared.kernel(self.prepared.layout(x), _trusted_mask=mask)

    def forward(self, x):
        xx = self.prepare_input(x)
        mask = self.route(xx)
        if self.capture_routes:
            self.route_history.append(mask)
        y = self.project(xx, mask)
        return y.reshape(*x.shape[:-1], self.out_features).to(x.dtype)


class TokenRoutedAEInstaller:
    """Switch one policy between native and explicit token-routed projections."""

    def __init__(self, policy, manifest, structures):
        self.policy = policy
        self.manifest = tuple(manifest)
        self.structures = tuple(structures)
        if len(self.manifest) != len(self.structures):
            raise ValueError('Manifest and packed weights must have equal length')
        self.originals = [policy.get_submodule(row['name']) for row in self.manifest]
        if len({id(layer) for layer in self.originals}) != len(self.originals):
            raise ValueError('Manifest must list each projection only once')
        if any(not isinstance(layer, nn.Linear) for layer in self.originals):
            raise ValueError('Manifest entries must target native Linear modules')
        self.modules = []
        self.fused_modules = []
        self.replacements = []

    def _replace(self, original, replacement):
        replace_linear_aliases(self.policy, original, replacement)
        self.replacements.append((original, replacement))

    def restore(self):
        for original, replacement in reversed(self.replacements):
            replace_linear_aliases(self.policy, replacement, original)
        self.replacements.clear()
        self.modules.clear()
        self.fused_modules.clear()

    def install(self, method, *, capture_routes=False):
        if method not in ('native', 'lut', 'direct', 'lut_fused', 'direct_fused'):
            raise ValueError('Choose native, lut, direct, lut_fused, or direct_fused')
        self.restore()
        if method == 'native':
            return []
        projection = method.removesuffix('_fused')
        modules = [TokenRoutedAELinear(original, structure, row['N'], method=projection,
                                       capture_routes=capture_routes)
                   for original, structure, row in zip(self.originals, self.structures, self.manifest)]
        fused = []
        if method.endswith('_fused'):
            from .full_ae_shared import mlp_groups

            if projection == 'direct':
                from .token_direct_gate_up import TokenRoutedDirectFusedMLP as FusedMLP
            else:
                from .token_gate_up import TokenRoutedFusedMLP as FusedMLP

            for name, (gate, up, down) in mlp_groups(self.manifest):
                original = self.policy.get_submodule(name)
                wrapper = FusedMLP(original, modules[gate], modules[up], modules[down],
                                   self.structures[gate], self.structures[up])
                fused.append((original, wrapper))
            if not fused:
                raise ValueError('Fused method requires complete AE MLP groups')
        try:
            for original, module in zip(self.originals, modules):
                self._replace(original, module)
            for original, module in fused:
                self._replace(original, module)
        except Exception:
            self.restore()
            raise
        self.modules = modules
        self.fused_modules = [module for _, module in fused]
        return list(modules)

    def clear_route_history(self):
        for module in self.modules:
            module.route_history.clear()

    def route_history(self):
        return {row['name']: list(module.route_history)
                for row, module in zip(self.manifest, self.modules)}

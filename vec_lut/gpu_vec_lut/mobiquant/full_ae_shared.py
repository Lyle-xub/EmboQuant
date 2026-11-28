"""Opt-in full-AE integration of the existing P7 Gate/Up LUT, never auto.

All static AE linears remain covered. The native VLM branch and native BF16
MLP rounding boundaries are preserved. Dense sharing is a separate baseline.
"""
import torch
from torch import nn
from .full_ae import FullAELinear, replace_linear_aliases, lut_config
from .n50_runtime import UniformQuerySession
from .n50_mlp import PreparedV2MLP, interleave_gate_up, gate_up_epilogue
from .reference import dequantize
from .n50_fast import PreparedBinary8V2

JOINT_CONFIG = dict(interleaved=True, strict_tanh=True, warps=4,
                    token_reuse=2, m_tile=256, split_k=16)

class TiledFullAELinear(FullAELinear):
    """Explicit measured shape configuration; inherited forward keeps all casts."""
    def __init__(self, original, structure, session, index, n, config):
        nn.Module.__init__(self)
        if config.get('backend') != 'cta_interleaved' or config.get('official') is not True:
            raise ValueError('Measured official CTA LUT config required')
        self.session,self.index,self.n,self.method=session,index,n,'lut'
        self.in_features,self.out_features=structure.packed.K,structure.packed.M
        self.register_buffer('weight',original.weight.detach(),persistent=False)
        self.p=structure.packed
        self.prepared=PreparedBinary8V2(torch.empty(n,self.in_features,device=self.p.device),structure,**config)

def mlp_groups(manifest):
    """Resolve explicit projection indices; do not assume 3*i or adjacency."""
    groups = {}
    for i, row in enumerate(manifest):
        if '.action_expert_mlp.' not in row['name']:
            continue
        parent, projection = row['name'].rsplit('.action_expert_mlp.', 1)
        if projection not in ('gate_proj', 'up_proj', 'down_proj'):
            raise ValueError('Unknown AE MLP projection: ' + projection)
        group = groups.setdefault(parent, {})
        if projection in group:
            raise ValueError('Duplicate AE MLP projection')
        group[projection] = i
    result = []
    for parent, group in groups.items():
        if set(group) != {'gate_proj', 'up_proj', 'down_proj'}:
            raise ValueError('Incomplete AE MLP: ' + parent)
        indices = tuple(group[k] for k in ('gate_proj', 'up_proj', 'down_proj'))
        g, u, d = (manifest[i] for i in indices)
        if not (g['N'] == u['N'] == d['N'] == 50 and
                (g['M'], g['K']) == (u['M'], u['K']) == (d['K'], d['M'])):
            raise ValueError('Incompatible N50 MLP shapes')
        result.append((parent, indices))
    return result

class SharedFullAEMLP(nn.Module):
    def __init__(self, original, weights, session, indices, *, method='lut', depth=4):
        super().__init__()
        if not isinstance(session, UniformQuerySession):
            raise ValueError('UniformQuerySession is required')
        # Preparation-only validation, never a device read in the query.
        if session.controller.default_levels.unique().numel() != 1:
            raise ValueError('All AE projections must share query precision')
        if len(indices) != 3 or len(set(indices)) != 3:
            raise ValueError('Three distinct projection indices required')
        if method not in ('lut', 'dense'):
            raise ValueError('Explicit LUT or Dense shared path required')
        self.original, self.session, self.indices = original, session, tuple(indices)
        self.method, self.fixed_depth = method, depth
        self.k, self.m = weights[0].packed.K, weights[0].packed.M
        self.down_bias = weights[2].packed.bias
        if method == 'lut':
            cfg = lut_config(50); backend = cfg.pop('backend')
            self.prepared = PreparedV2MLP(
                torch.empty(50, self.k, device=weights[0].packed.device), *weights,
                bf16_boundary=True, joint_config=JOINT_CONFIG,
                down_backend=backend, down_config=cfg)
        else:
            joint = interleave_gate_up(weights[0], weights[1])
            self.gu_weight = dequantize(joint.packed)[:depth].sum(0).T.contiguous()
            self.gu_bias = joint.packed.bias
            self.down_weight = dequantize(weights[2].packed)[:depth].sum(0).T.contiguous()

    @property
    def vlm_mlp(self):
        return self.original.vlm_mlp

    def forward(self, hidden_states):
        vh, hs = hidden_states
        v = self.original([vh, None])[0]
        if hs is None or hs.shape[1] == 0:
            return [v, hs]
        if hs.shape[-1] != self.k or hs.numel() != 50 * self.k:
            raise ValueError('Unprepared shared AE MLP shape')
        depth = self.session.level_for(self.indices[0])
        self.session.level_for(self.indices[1]); self.session.level_for(self.indices[2])
        x = hs.reshape(50, self.k).float().contiguous()
        if self.method == 'lut':
            y = self.prepared(x, depth)
        else:
            pair = x @ self.gu_weight
            if self.gu_bias is not None:
                pair = pair + self.gu_bias
            h = gate_up_epilogue(pair, bf16_boundary=True, strict_tanh=True)
            y = h @ self.down_weight
            if self.down_bias is not None:
                y = y + self.down_bias
        return [v, y.reshape(*hs.shape[:-1], self.k).to(hs.dtype)]

class FullAEInstaller:
    """Install one method at a time, restoring all shared registrations first."""
    def __init__(self, policy, manifest, structures, session, tile_config=None):
        self.policy, self.manifest, self.structures, self.session = policy, manifest, structures, session
        self.originals = [policy.get_submodule(r['name']) for r in manifest]
        self.groups = mlp_groups(manifest)
        self.mlps = {name: policy.get_submodule(name) for name, _ in self.groups}
        self.replacements = []
        self.tile_config = tile_config or {}

    def restore(self):
        for original, new in reversed(self.replacements):
            replace_linear_aliases(self.policy, new, original)
        self.replacements.clear()

    def install(self, method, depth):
        self.restore()
        if method == 'native':
            return []
        tuned = method.endswith('_tuned')
        if tuned and (method != 'lut_shared_tuned' or not self.tile_config):
            raise ValueError('Tuned LUT requires an explicit measured configuration')
        label = method.removesuffix('_tuned')
        shared = label.endswith('_shared')
        base = label.removesuffix('_shared')
        if base not in ('lut', 'dense', 'direct') or (shared and base == 'direct'):
            raise ValueError('Unknown full AE method')
        skip = {i for _, indices in self.groups for i in indices} if shared else set()
        modules = []
        for i, (o, w, r) in enumerate(zip(self.originals, self.structures, self.manifest)):
            if i in skip:
                continue
            key = ','.join(str(r[k]) for k in ('N','M','K'))
            if tuned and key in self.tile_config:
                new = TiledFullAELinear(o,w,self.session,i,r['N'],self.tile_config[key]['config'])
            else:
                new = FullAELinear(o, w, self.session, i, r['N'], method=base, depth=depth)
            replace_linear_aliases(self.policy, o, new)
            self.replacements.append((o, new)); modules.append(new)
        if shared:
            for name, indices in self.groups:
                o = self.mlps[name]
                new = SharedFullAEMLP(o, [self.structures[i] for i in indices], self.session,
                                      indices, method=base, depth=depth)
                replace_linear_aliases(self.policy, o, new)
                self.replacements.append((o, new)); modules.append(new)
        return modules

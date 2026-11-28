"""Opt-in tiled packed Direct Gate/Up and GELU in one launch."""

import torch

from .. import _nvrtc
from .api import PreparedAMV
from .n50_mlp import interleave_gate_up
from .packed import tensor_check
from .token_gate_up import TokenRoutedFusedMLP


class PreparedTokenDirectGateUp:
    """Compute two projections from packed bytes and apply GELU × Up.

    The router supplies a contiguous bool mask and keeps slice 0 active.
    The output is FP32 with optional native BF16 rounding boundaries.
    """

    source = 'mobiquant/direct_slice.cu'
    name = 'amv_direct_gate_up_tiled'

    def __init__(self, x, gate, up, *, bf16_boundary=True):
        p = interleave_gate_up(gate, up).packed
        self.base = PreparedAMV(x, p, impl='direct_packed_coalesced')
        self.definitions = self.base.definitions + (
            ('AMV_DIRECT_GATE_UP', 1), ('AMV_DIRECT_GATE_UP_BF16', int(bf16_boundary)),
        )
        _nvrtc.get_kernel(self.source, self.name, p.device, self.definitions)

    def layout(self, x):
        return self.base.layout(x)

    def kernel(self, xt, mask):
        base = self.base
        p, n = base.p, base.n
        tensor_check(xt, (p.K, n), torch.float32, p.device, 'XT')
        tensor_check(mask, (n, p.E), torch.bool, p.device, 'shared Gate/Up mask')
        out = torch.empty((n, p.M // 2), device=p.device, dtype=torch.float32)
        _nvrtc.launch(
            self.source, self.name,
            [xt, p.codes, base.scales, base.offsets, p.bias, mask, out],
            [n, p.M, p.K, p.E, p.QG, base.fixed],
            ((p.M + 31) // 32, (n + 3) // 4, 1),
            device=p.device, threads=128, shared=4 * p.QG * 4,
            definitions=self.definitions,
        )
        return out

    def __call__(self, x, mask):
        return self.kernel(self.layout(x), mask)


class TokenRoutedDirectFusedMLP(TokenRoutedFusedMLP):
    """Reuse the PI05 branch wrapper with a Direct-only fused projection."""

    _projection = PreparedTokenDirectGateUp

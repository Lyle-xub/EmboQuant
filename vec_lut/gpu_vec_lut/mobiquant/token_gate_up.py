"""Opt-in token-routed Gate/Up and activation fusion for the PI05 AE."""

import torch
from torch import nn

from .. import _nvrtc
from .n50_mlp import interleave_gate_up
from .packed import tensor_check
from .review_backend import PreparedReviewAMV


class PreparedTokenGateUp:
    """Share one LUT for a Gate/Up pair with the same per-token slice mask.

    A single split emits the activated product directly. Multiple splits use
    a second launch to reduce both projections and activate in one pass.
    The returned tensor is FP32, with optional native BF16 rounding boundaries.
    The router supplies a contiguous bool mask and keeps slice 0 active.
    """

    def __init__(self, x, gate, up, *, bf16_boundary=True, warps=2, m_tile=128, split_k=8):
        joint = interleave_gate_up(gate, up)
        self.base = PreparedReviewAMV(
            x, joint, kind='s0z0', warps=warps, m_tile=m_tile, split_k=split_k,
        )
        self.definitions = self.base.definitions + (
            ('AMV_GATE_UP', 1), ('AMV_GATE_UP_BF16', int(bf16_boundary)),
        )
        if self.base.splits == 1:
            _nvrtc.get_kernel(self.base.source, self.base.name, x.device, self.definitions)
        else:
            _nvrtc.get_kernel(self.base.source, 'amv_review_gate_up_reduce', x.device, self.definitions)

    def layout(self, x):
        return self.base.layout(x)

    def kernel(self, xt, mask):
        fn = self.base
        p, n = fn.p, fn.n
        tensor_check(xt, (p.K, n), torch.float32, p.device, 'XT')
        tensor_check(mask, (n, p.E), torch.bool, p.device, 'shared Gate/Up mask')
        out = torch.empty((n, p.M // 2), device=p.device, dtype=torch.float32)
        split = fn.splits > 1
        partials = torch.empty((fn.splits, n, p.M), device=p.device, dtype=torch.float32) if split else out
        _nvrtc.launch(
            fn.source, fn.name, [xt, fn.codes, fn.s, fn.a, p.bias, mask, partials],
            [n, p.M, p.K, p.E, fn.fixed],
            ((p.M + fn.mt - 1) // fn.mt, (n + fn.warps - 1) // fn.warps, fn.splits),
            device=p.device, threads=fn.warps * 32, shared=fn.shared,
            definitions=fn.definitions if split else self.definitions,
        )
        if split:
            size = out.numel()
            _nvrtc.launch(
                fn.source, 'amv_review_gate_up_reduce', [partials, out], [size, fn.splits],
                ((size + 255) // 256, 1, 1), device=p.device, threads=256,
                definitions=self.definitions,
            )
        return out

    def __call__(self, x, mask):
        return self.kernel(self.layout(x), mask)


class TokenRoutedFusedMLP(nn.Module):
    """Apply Gate/Up fusion only to the AE branch of a joint PI05 MLP."""

    _projection = PreparedTokenGateUp

    def __init__(self, original, gate, up, down, gate_structure, up_structure):
        super().__init__()
        activation = original.action_expert_mlp.act_fn
        gelu_tanh = isinstance(activation, nn.GELU) and activation.approximate == 'tanh'
        if not gelu_tanh and type(activation).__name__ not in ('GELUTanh', 'PytorchGELUTanh'):
            raise ValueError('Fused AE Gate/Up requires the GELU tanh activation')
        self.original = original
        self.gate, self.up, self.down = gate, up, down
        self.dtype = gate.weight.dtype
        if self.dtype not in (torch.float32, torch.bfloat16) or up.weight.dtype != self.dtype:
            raise ValueError('Fused AE Gate/Up requires matching FP32 or BF16 projections')
        example = torch.empty((gate.n, gate.in_features), device=gate.weight.device, dtype=torch.float32)
        self.fused = self._projection(
            example, gate_structure, up_structure, bf16_boundary=self.dtype == torch.bfloat16,
        )

    @property
    def vlm_mlp(self):
        return self.original.vlm_mlp

    @property
    def action_expert_mlp(self):
        return self.original.action_expert_mlp

    def forward(self, hidden_states):
        vlm_hidden, ae_hidden = hidden_states
        vlm_output = self.original([vlm_hidden, None])[0]
        if ae_hidden is None or ae_hidden.shape[1] == 0:
            return [vlm_output, ae_hidden]
        if ae_hidden.dtype != self.dtype:
            raise ValueError('Fused AE activation dtype differs from prepared model dtype')
        x = self.gate.prepare_input(ae_hidden)
        mask = self.gate.route(x)
        if self.gate.capture_routes:
            self.gate.route_history.append(mask)
        if self.up.capture_routes:
            self.up.route_history.append(mask)
        h = self.fused(x, mask).reshape(*ae_hidden.shape[:-1], self.gate.out_features)
        return [vlm_output, self.down(h.to(self.dtype))]

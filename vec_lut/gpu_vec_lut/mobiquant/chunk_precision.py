"""Chunk-level MoBiSlice precision plans for action-chunk diffusion AEs.

A plan chooses ONE prefix depth (1..E 2-bit slices) for the entire action
chunk, per layer and denoising-step group. It is deliberately *not* the
original token-wise MoBiRoute and is not a reproduction of CHASE-VLA: CHASE
predicts activation scales, whereas this module predicts weight precision.

All inference selections remain device tensors, with no .item(), CPU transfers,
or inference-time access to the current/future generated action chunk.
"""
from __future__ import annotations
from dataclasses import dataclass
import torch
from torch import nn


def _validate_default_levels(levels: torch.Tensor, n_layers: int, n_groups: int, n_slices: int):
    if not isinstance(levels, torch.Tensor) or tuple(levels.shape) != (n_layers, n_groups):
        raise ValueError('default_levels must be [num_layers, denoise_groups]')
    if levels.dtype not in (torch.int32, torch.int64):
        raise TypeError('default_levels must be integer')
    if (levels < 1).any().item() or (levels > n_slices).any().item():
        raise ValueError('Each prefix depth must be in [1,num_slices]')


class PreviousChunkPrecisionPredictor(nn.Module):
    """Learned, optional chunk-level router. Must be trained/calibrated first.

    logits: [batch, layer, denoising-group, slice-depth (1..E)].
    This shared-trunk structure is a *proposed* adaptation, not the architecture
    or trained weights from CHASE-VLA or MoBiQuant.
    """
    def __init__(self, *, horizon=50, action_dim=7, layers: int,
                 denoise_groups=3, slices=4, hidden=64):
        super().__init__()
        if min(horizon, action_dim, layers, denoise_groups, slices, hidden) <= 0:
            raise ValueError('Positive dimensions required')
        self.horizon, self.action_dim = horizon, action_dim
        self.layers, self.groups, self.slices = layers, denoise_groups, slices
        self.register_buffer('mean', torch.zeros(horizon * action_dim))
        self.register_buffer('std', torch.ones(horizon * action_dim))
        self.net = nn.Sequential(
            nn.Linear(horizon * action_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, layers * denoise_groups * slices),
        )

    def forward(self, previous_chunk: torch.Tensor):
        if previous_chunk.ndim != 3 or tuple(previous_chunk.shape[1:]) != (self.horizon, self.action_dim):
            raise ValueError(f'previous_chunk must be [B,{self.horizon},{self.action_dim}]')
        z = previous_chunk.reshape(previous_chunk.shape[0], -1).float()
        z = (z - self.mean) / self.std.clamp_min(1e-6)
        return self.net(z).reshape(-1, self.layers, self.groups, self.slices)


@dataclass(frozen=True)
class ChunkPrecisionPlan:
    """One precomputed precision choice per layer and denoise-step group.

    Device int32 [layers,groups]. No host read is needed for dispatch.
    This first prototype handles batch=1 action chunks of H tokens.
    """
    levels: torch.Tensor
    total_steps: int
    slices: int
    step_group_map: tuple[int, ...]

    def __post_init__(self):
        if self.levels.ndim != 2 or self.levels.dtype != torch.int32 or not self.levels.is_contiguous():
            raise ValueError('levels must be contiguous int32 [layers,groups]')
        if self.total_steps <= 0 or len(self.step_group_map) != self.total_steps:
            raise ValueError('step_group_map must cover every denoising call')
        if any(not 0 <= g < self.levels.shape[1] for g in self.step_group_map):
            raise ValueError('step group out of range')
        if not 1 <= self.slices <= 4 or min(self.levels.shape) <= 0:
            raise ValueError('Positive layer/group dimensions and 1..4 slices required')
        # GPU levels are produced by validated defaults or bounded argmax. Do not
        # read them on the host in the query path. CPU construction checks values.
        if not self.levels.is_cuda:
            _validate_default_levels(self.levels, *self.levels.shape, self.slices)

    def level_for(self, layer: int, step_index: int):
        if not (0 <= layer < self.levels.shape[0]) or not (0 <= step_index < self.total_steps):
            raise IndexError('Invalid layer or denoise-step index')
        g = self.step_group_map[step_index]
        return self.levels[layer, g].reshape(1)  # device view, never .item()

    def broadcast_mask(self, layer: int, step_index: int, tokens: int):
        """Compatibility only: [H,E] mask for unmodified AMV kernels.

        The optimized Chunk-Vec-LUT kernel consumes one scalar level directly,
        avoiding this allocation and per-token router mask reads.
        """
        if tokens <= 0:
            raise ValueError('tokens must be positive')
        level = self.level_for(layer, step_index)
        e = torch.arange(self.slices, device=level.device, dtype=level.dtype)
        return (e < level).expand(tokens, self.slices).contiguous()


class ChunkPrecisionController:
    """Policy-query planner: previous *complete* chunk -> one plan.

    First query / no trained predictor: calibrated `default_levels` fallback.
    Learned scores are disabled unless the caller explicitly opts in AFTER
    loading and validating a trained predictor.
    No inference-time use of current chunk, no online teacher, no token routing.
    """
    def __init__(self, default_levels: torch.Tensor, *, total_steps: int,
                 predictor: PreviousChunkPrecisionPredictor | None = None,
                 slices: int = 4, step_group_map: tuple[int, ...] | None = None,
                 learned_enabled: bool = False):
        if total_steps <= 0 or not 1 <= slices <= 4:
            raise ValueError('total_steps / slices must be positive')
        if not isinstance(default_levels, torch.Tensor) or default_levels.ndim != 2 or min(default_levels.shape) <= 0:
            raise ValueError('default_levels must be nonempty [layers,groups]')
        layers, groups = default_levels.shape
        _validate_default_levels(default_levels, layers, groups, slices)
        if step_group_map is None:
            step_group_map = tuple(min((i * groups) // total_steps, groups - 1)
                                   for i in range(total_steps))
        self.default_levels = default_levels.to(torch.int32).contiguous().clone()
        self.total_steps, self.slices = total_steps, slices
        self.step_group_map = tuple(step_group_map)
        if predictor is not None and (predictor.layers, predictor.groups, predictor.slices) != (layers, groups, slices):
            raise ValueError('Predictor output dimensions do not match defaults')
        if learned_enabled and predictor is None:
            raise ValueError("learned_enabled requires a loaded, calibrated predictor")
        self.predictor = predictor
        self.learned_enabled = learned_enabled
        # Stable device storage is essential: graphs retain views of this plan
        # across queries. A plan is a live view, not a historical snapshot.
        self._plan = ChunkPrecisionPlan(self.default_levels.clone(), total_steps,
                                        slices, self.step_group_map)

    @torch.no_grad()
    def begin_query(self, previous_complete_chunk: torch.Tensor | None = None):
        if previous_complete_chunk is None or not self.learned_enabled:
            levels = self.default_levels
        else:
            if self.predictor.training:
                raise ValueError('Predictor must be in eval mode for inference')
            if previous_complete_chunk.ndim != 2:
                raise ValueError('Only one action chunk [H,action_dim] per policy query in v1')
            if previous_complete_chunk.device != self.default_levels.device:
                raise ValueError('Previous chunk must be on the same device as routing plan')
            logits = self.predictor(previous_complete_chunk.unsqueeze(0))
            levels = (logits.argmax(-1)[0] + 1).to(torch.int32).contiguous()
        self._plan.levels.copy_(levels)
        return self._plan


def smallest_acceptable_depth(errors: torch.Tensor, max_error: float | torch.Tensor):
    """Offline oracle label for calibration ONLY, not runtime routing.

    `errors[...,depth]` is a user-provided action-sensitive metric for depths
    1,2,3,4; metric may combine motion/velocity error, local AE error, etc.
    The first *acceptable* depth is chosen; if none qualifies, use full depth.
    No monotonic-error assumption is made.
    """
    if errors.ndim < 1 or errors.shape[-1] <= 0:
        raise ValueError('errors must have a depth dimension')
    ok = errors <= max_error
    found = ok.any(-1)
    first = ok.to(torch.int64).argmax(-1) + 1
    return torch.where(found, first, torch.full_like(first, errors.shape[-1]))

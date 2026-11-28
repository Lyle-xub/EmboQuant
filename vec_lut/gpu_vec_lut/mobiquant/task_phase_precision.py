"""Opt-in, causal physical-phase scheduling; no changes to token/group auto APIs.

Privileged phase labels are accepted only by OraclePhaseRouter. A decision applies
to a complete policy query, never to an individual token or diffusion step.
"""
from dataclasses import dataclass, replace
import math
from typing import Protocol
import torch

PHASES = ('FREE_MOTION', 'APPROACH', 'PRECONTACT', 'CONTACT_OR_GRASP',
          'TRANSPORT', 'PRE_PLACE', 'RELEASE', 'UNKNOWN')


@dataclass(frozen=True)
class TaskPhaseContext:
    episode_id: str
    query_id: int
    action_index: int
    observation_timestamp: float
    state: tuple[float, ...] = ()
    instruction: str = ''
    observation_valid: bool = True
    executed_history: tuple[tuple[float, ...], ...] = ()
    phase: str = 'UNKNOWN'
    phase_timestamp: float | None = None
    phase_confidence: float = 0.0
    privileged: bool = False
    current_images_or_features: object | None = None
    task_id: str | None = None

    def valid_observation(self):
        return (self.observation_valid and bool(self.state) and bool(self.instruction)
                and math.isfinite(self.observation_timestamp)
                and all(math.isfinite(v) for v in self.state)
                and all(math.isfinite(v) for a in self.executed_history for v in a))

    def deployment_view(self):
        """Strip simulator phase metadata before invoking non-Oracle policies."""
        return replace(self,phase='UNKNOWN',phase_timestamp=None,phase_confidence=0.,privileged=False)


@dataclass(frozen=True)
class DepthDecision:
    depth: int | torch.Tensor
    reason: str
    phase: str = 'UNKNOWN'


class TaskPhaseRouter(Protocol):
    allow_initial: bool
    def decide(self, context: TaskPhaseContext, previous_complete_chunk: torch.Tensor | None) -> DepthDecision | None: ...
    def reset(self) -> None: ...


class FixedDepthRouter:
    # Explicit experimental exception: fixed baselines must really be fixed,
    # including their first query. Invalid observations still force depth 4.
    allow_initial = True
    def __init__(self, depth):
        if type(depth) is not int or not 1 <= depth <= 4:
            raise ValueError('Integer depth 1..4 required')
        self.depth = depth

    def decide(self, context, previous_complete_chunk):
        return DepthDecision(self.depth, 'fixed_baseline_initial_exception')

    def reset(self):
        pass


class SequenceDepthRouter(FixedDepthRouter):
    def __init__(self, depths):
        self.depths = tuple(depths)
        if not self.depths:
            raise ValueError('Nonempty sequence required')
        for depth in self.depths:
            FixedDepthRouter(depth)

    def decide(self, context, previous_complete_chunk):
        if context.query_id >= len(self.depths):
            return DepthDecision(4, 'sequence_exhausted')
        return DepthDecision(self.depths[context.query_id], 'deterministic_experiment')


class OraclePhaseRouter:
    allow_initial = False
    uses_privileged = True
    def __init__(self, phase_depths, *, lower_after=2, min_confidence=.9):
        if lower_after < 1 or not 0 <= min_confidence <= 1:
            raise ValueError('Invalid hysteresis/confidence')
        for phase, depth in phase_depths.items():
            if phase not in PHASES:
                raise ValueError('Unknown phase')
            FixedDepthRouter(depth)
        self.phase_depths = dict(phase_depths)
        self.lower_after, self.min_confidence = lower_after, min_confidence
        self.reset()

    def reset(self):
        self.current, self.low_count = 4, 0

    def decide(self, context, previous_complete_chunk):
        valid = (context.privileged and context.phase != 'UNKNOWN'
                 and context.phase in self.phase_depths
                 and math.isfinite(context.phase_confidence)
                 and context.phase_confidence >= self.min_confidence
                 and context.phase_timestamp == context.observation_timestamp)
        if not valid:
            self.reset()
            return DepthDecision(4, 'unknown_or_unreliable_phase', context.phase)
        target = self.phase_depths[context.phase]
        if target >= self.current:
            self.current, self.low_count = target, 0
        else:
            self.low_count += 1
            if self.low_count >= self.lower_after:
                self.current, self.low_count = target, 0
        return DepthDecision(self.current, 'privileged_oracle_hysteresis', context.phase)


class RuleBasedRouter:
    """Conservative deployable baseline, deliberately ignores privileged fields.

    Only previous completed prediction and executed gripper history are used.
    Lack of a reliable visual target estimate is not disguised as object distance.
    Threshold is in normalized action coordinates, not physical distance.
    """
    allow_initial = False
    def __init__(self, low_depth=3, gripper_threshold=.2):
        FixedDepthRouter(low_depth)
        self.low_depth, self.gripper_threshold = low_depth, gripper_threshold

    def reset(self):
        pass

    def decide(self, context, previous_complete_chunk):
        if previous_complete_chunk is None or not context.executed_history:
            return DepthDecision(4, 'missing_history')
        p = previous_complete_chunk
        risk = (~torch.isfinite(p).all() |
                (torch.diff(p[:, -1]).abs().amax() >= self.gripper_threshold))
        d = torch.where(risk, 4, self.low_depth).to(torch.int32).reshape(1)
        return DepthDecision(d, 'previous_prediction_gripper_rule')


class LearnedPhaseRouter:
    allow_initial = False
    def __init__(self, *args, **kwargs):
        raise NotImplementedError('NOT RUN: no task-calibrated, held-out predictor checkpoint')


def copy_uniform_depth(controller, depth):
    """In-place [L,1] update. Device invalid values fall back without host reads."""
    if controller.slices != 4:
        raise ValueError('Task-phase v1 requires the official four-slice format')
    if controller.default_levels.shape[1] != 1 or set(controller.step_group_map) != {0}:
        raise ValueError('Task phase requires exactly one group for every layer/step')
    if isinstance(depth, torch.Tensor):
        if depth.shape not in ((1,),controller.default_levels.shape) or depth.dtype != torch.int32:
            raise ValueError('Device depth must be int32 [1] or uniform [L,1]')
        if depth.device != controller.default_levels.device:
            raise ValueError('Device depth must be on the plan device')
        first=depth.reshape(-1)[:1]
        valid=(depth>=1).all() & (depth<=4).all() & (depth==first).all()
        if not depth.is_cuda and not bool(valid):
            raise ValueError('CPU levels must be uniform and in 1..4')
        safe = torch.where(valid, first, 4)
        controller.default_levels.copy_(safe.expand_as(controller.default_levels))
    else:
        FixedDepthRouter(depth)
        controller.default_levels.fill_(depth)


class TaskPhasePrecisionAdapter:
    """Explicit boundary adapter for integrations that own their query lifecycle."""
    def __init__(self, controller):
        self.controller=controller
        copy_uniform_depth(controller,4)

    def before_query(self, depth):
        copy_uniform_depth(self.controller,depth)
        return self.controller.begin_query()

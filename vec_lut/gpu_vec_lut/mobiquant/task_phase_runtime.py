"""Strict query-boundary adapter for the existing real PI05ChunkContext."""
import time
import math
import torch
from .chunk_runtime import ChunkInferenceSession
from .task_phase_precision import DepthDecision, copy_uniform_depth


class TaskPhaseSession(ChunkInferenceSession):
    def __init__(self, controller, router, **kwargs):
        if controller.learned_enabled:
            raise ValueError('Task router owns this opt-in controller')
        copy_uniform_depth(controller, 4)
        super().__init__(controller, **kwargs)
        self.router = router
        self.episode_id = None
        self.pending = None
        self.last_timestamp = float('-inf')
        self.force_recovery = False
        self.decisions = []
        self.layer_calls = {}

    def reset(self, episode_id=None):
        super().reset()
        self.episode_id = episode_id
        self.pending = None
        self.last_timestamp = float('-inf')
        self.force_recovery = False
        self.router.reset()
        copy_uniform_depth(self.controller, 4)
        self.controller.begin_query()

    def stage_context(self, context):
        if self.active or self.pending is not None:
            raise RuntimeError('Context can only be staged once before a new query')
        if context.episode_id != self.episode_id or context.query_id != self.query_index:
            raise ValueError('Stale episode/query context')
        if context.action_index < 0 or context.observation_timestamp <= self.last_timestamp:
            raise ValueError('Stale observation or invalid action index')
        self.pending = context

    def begin_query(self):
        if self.active:
            raise RuntimeError('Cannot change precision mid-query')
        start = time.perf_counter()
        c, self.pending = self.pending, None
        if c is None or not c.valid_observation():
            d = DepthDecision(4, 'missing_or_nonfinite_observation')
            self.router.reset()
        elif self.force_recovery:
            d = DepthDecision(4, 'recovery_after_abort')
            self.router.reset()
        elif self.previous_complete_chunk is None and not self.router.allow_initial:
            d = DepthDecision(4, 'first_query_fallback')
            self.router.reset()
        else:
            router_context=c if getattr(self.router,'uses_privileged',False) else c.deployment_view()
            d = self.router.decide(router_context, self.previous_complete_chunk)
            if d is None:
                d=DepthDecision(4,'router_refused_prediction')
                self.router.reset()
        if c is not None and math.isfinite(c.observation_timestamp):
            self.last_timestamp = c.observation_timestamp
        copy_uniform_depth(self.controller, d.depth)
        plan = super().begin_query()
        self.force_recovery = False
        self.layer_calls = {}
        self.decisions.append(dict(episode_id=self.episode_id, query_id=self.query_index,
                                  reason=d.reason, phase=d.phase,
                                  router_submit_ms=(time.perf_counter()-start)*1000))
        return plan

    def level_for(self, layer):
        result = super().level_for(layer)
        key = (layer, self.step_index)
        self.layer_calls[key] = self.layer_calls.get(key, 0) + 1
        return result

    def finish_query(self, complete_chunk):
        # Explicit output validation boundary, not a routing/dispatch host read.
        # Its synchronization is included in measured full query wall time.
        if not bool(torch.isfinite(complete_chunk).all()):
            self.abort_query()
            raise FloatingPointError('Nonfinite completed action chunk')
        super().finish_query(complete_chunk)

    def abort_query(self):
        super().abort_query()
        self.pending = None
        self.force_recovery = True
        self.router.reset()

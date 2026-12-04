"""Prefix, VLM depth, denoising-step and boundary reuse for batch-one queries."""

import ctypes as C
import math
import operator
from dataclasses import dataclass
from fnmatch import fnmatchcase

import numpy as np
import torch

from ._ops import check, ptr, stream
from ._runtime import require, runtime


def _cpu_observation(value):
    if isinstance(value, torch.Tensor) and value.device.type != "cpu":
        raise ValueError("cross-frame checks consume CPU observations at the query boundary")
    data = np.asarray(value, dtype=np.float32)
    if not data.size or not np.isfinite(data).all():
        raise ValueError("observation must be nonempty and finite")
    return data


class MultimodalPrefixReuse:
    """Own the vision prefix, self-KV and cross-KV returned by a single callback.

    Context keys must identify the prompt, preprocessing and any conditioning.
    Optional cross-query reuse compares against the observation that created the
    cached prefix, using maximum absolute pixel difference in the input's units.
    """

    def __init__(self, max_observation_delta=None):
        if max_observation_delta is not None and not (
            math.isfinite(max_observation_delta) and max_observation_delta >= 0
        ):
            raise ValueError("max_observation_delta must be finite and nonnegative")
        self.max_observation_delta = max_observation_delta
        self.reset()

    def reset(self):
        self._valid = False
        self.value = self._sequence = self._query = self._context = self._observation = None

    def get_or_compute(self, sequence, query, context, compute, *, observation=None):
        if self._valid and sequence != self._sequence:
            self.reset()
        image = None
        if self._valid and context == self._context and query == self._query:
            return self.value
        if self.max_observation_delta is not None:
            image = _cpu_observation(observation)
            if (
                self._valid
                and context == self._context
                and image.shape == self._observation.shape
                and np.max(np.abs(image - self._observation)) <= self.max_observation_delta
            ):
                self._query = query
                return self.value
        # Commit new keys and values together only after a successful prefix.
        value = compute()
        self.value, self._sequence, self._query, self._context = value, sequence, query, context
        self._observation = None if image is None else image.copy()
        self._valid = True
        return value


class ActionBoundaryReuse:
    """Apply orientation-conditioned boundary reuse to executed CPU actions, expressed in radians."""

    def __init__(self, threshold_deg=2.0, min_executed_steps=2):
        self.min_executed_steps = operator.index(min_executed_steps)
        if self.min_executed_steps < 2:
            raise ValueError("orientation comparison needs at least two executed steps")
        if not math.isfinite(threshold_deg) or threshold_deg < 0:
            raise ValueError("invalid action reuse angle")
        self.threshold_deg = threshold_deg
        self.reset()

    def reset(self):
        self.cumulative_rad = np.zeros(3, dtype=np.float64)
        self.previous_action = None
        self.previous_was_repeat = False
        self.steps = 0
        self.angle_deg = None

    def boundary(self):
        eligible = self.steps >= self.min_executed_steps and not self.previous_was_repeat
        return eligible, bool(eligible and self.angle_deg < self.threshold_deg)

    def reused_action(self):
        return self.previous_action.copy() if self.boundary()[1] else None

    def record(self, action, repeated=False):
        if isinstance(action, torch.Tensor) and action.device.type != "cpu":
            raise ValueError("record the executed CPU action at the policy boundary")
        action = np.asarray(action, dtype=np.float64)
        if action.ndim != 1 or action.size < 6 or not np.isfinite(action).all():
            raise ValueError("expected a finite action vector with rotation at [3:6]")
        previous = np.degrees(self.cumulative_rad)
        self.cumulative_rad += action[3:6]
        current = np.degrees(self.cumulative_rad)
        ratio = np.dot(current, previous) / (
            np.linalg.norm(current) * np.linalg.norm(previous) + 1e-8
        )
        self.angle_deg = math.degrees(math.acos(float(np.clip(ratio, -1.0, 1.0))))
        self.previous_action = action.copy()
        self.previous_was_repeat = bool(repeated)
        self.steps += 1


@dataclass(frozen=True)
class VLMDepthDecision:
    mode: str
    anchor: int
    alpha_attn: float
    alpha_ffn: float


def _row_cos(dot, lhs_sq, rhs_sq):
    return (dot / (lhs_sq.sqrt() * rhs_sq.sqrt()).clamp_min(1e-12)).clamp(-1, 1)


class _VLMDepthTower:
    """One fixed traversal and one pair of anchor deltas on its own stream."""

    _modes = {"block", "ffn", "kv_only_block"}

    def __init__(self, policy, arena, anchor_bits, protect_reuse_anchors):
        self.layers = operator.index(policy["layers"])
        self.projection_prefix = policy["projection_prefix"].rstrip(".") + "."
        self.critical = frozenset(map(operator.index, policy["critical_layers"]))
        self.kv_only = frozenset(map(operator.index, policy.get("kv_only_layers", ())))
        self.candidates = frozenset(map(operator.index, policy.get("candidate_layers", ())))
        self.eligible = frozenset(map(operator.index, policy.get("eligible_layers", self.candidates)))
        self.max_reuse = operator.index(policy.get("max_reuse", len(self.candidates)))
        self.max_bi = float(policy.get("max_bi", 0.05))
        self.max_cache_bytes = operator.index(policy.get("max_cache_bytes", 4_999_999))
        self.tau_cos = float(policy.get("tau_cos", 0.1))
        max_gap = operator.index(policy.get("max_anchor_gap", 4))
        self.mode = policy.get("mode", "block")
        if (
            self.layers < 1 or self.projection_prefix == "."
            or not self.critical <= set(range(self.layers))
            or not self.kv_only <= self.critical
            or not self.candidates <= set(range(1, self.layers)) - self.critical
            or not self.eligible <= self.candidates
            or not 0 <= self.max_reuse <= len(self.candidates)
            or not 0 <= self.max_bi <= 2 or not -1 <= self.tau_cos <= 1
            or min(max_gap, self.max_cache_bytes) < 1 or self.mode not in self._modes
        ):
            raise ValueError(f"invalid VLM depth policy for {self.projection_prefix}")
        self._arena = arena
        self._anchor_bits = anchor_bits
        self._protect_reuse_anchors = protect_reuse_anchors
        self._cache = None
        self._stored_anchor = None
        self._observed_layers = tuple(i for i in range(self.layers) if i not in self.kv_only)
        self._refs = {}
        if self.max_reuse:
            # Candidate runs borrow their preceding live layer. Leave a live
            # separator in long runs so calibration and inference both need
            # only one anchor, even when some candidates remain live.
            source = None
            for i in range(self.layers):
                if i not in self.candidates or source is None or i - source > max_gap:
                    source = None if i in self.kv_only else i
                else:
                    self._refs[i] = source
        self._potential_anchors = frozenset(self._refs.values())
        self.abort_calibration()

    @property
    def cache_bytes(self):
        return 0 if self._cache is None else self._cache.nbytes

    def begin_prefix(self):
        self._stored_anchor = None
        self._next_layer = 0

    def begin_calibration(self):
        self.abort_calibration()
        self.calibrating = True

    def abort_calibration(self):
        self.calibrating = False
        self._counts = {}
        self._sums = {}
        self._groups = None
        self._metrics = {}
        self._schedule = {}
        self._sources = {}
        self.begin_prefix()

    def precision_floor(self, layer):
        anchors = self._potential_anchors if self.calibrating else self._sources
        protected = layer in self.critical or (self._protect_reuse_anchors and layer in anchors)
        return self._anchor_bits if protected else 2

    def decision(self, layer):
        return self._schedule.get(layer)

    def needs_delta(self, layer):
        return self.calibrating or layer in self._sources

    def _bind(self, value):
        if 2 * value.nbytes > self.max_cache_bytes:
            raise ValueError(f"VLM depth cache exceeds {self.max_cache_bytes} bytes")
        shape = (2, *value.shape)
        if self._cache is None:
            self._cache = self._arena.empty(shape, dtype=torch.bfloat16)
        elif self._cache.shape != shape:
            # A different prompt length retires the captured graph before warmup.
            # Keep one replacement cache for the new language geometry.
            self._cache = torch.empty(shape, dtype=torch.bfloat16, device=value.device)
        require(value, self._cache.shape[1:], torch.bfloat16, self._cache.device, "anchor delta")

    def _store(self, layer, attn_delta, ffn_delta, branches):
        for b in branches:
            value = (attn_delta, ffn_delta)[b]
            self._bind(value)
            self._cache[b].copy_(value)
        self._stored_anchor = layer

    def store(self, layer, attn_delta, ffn_delta):
        branches = self._sources.get(layer)
        if branches:
            self._store(layer, attn_delta, ffn_delta, branches)

    def apply(self, layer, x):
        decision = self._schedule[layer]
        if decision.alpha_attn or decision.alpha_ffn:
            if self._stored_anchor != decision.anchor:
                raise RuntimeError(f"VLM depth layer {layer} has no current anchor {decision.anchor}")
            require(x, self._cache.shape[1:], torch.bfloat16, self._cache.device, "VLM residual")
            # In-place BF16 residual writes keep the same rounding and ordering
            # as live attention and FFN. A zero coefficient emits no node.
            if decision.alpha_attn:
                x.add_(self._cache[0], alpha=decision.alpha_attn)
            if decision.alpha_ffn:
                x.add_(self._cache[1], alpha=decision.alpha_ffn)
        return x

    def observe(self, layer, before, attn_delta, ffn_delta, after, *, token_groups=None):
        if not self.calibrating:
            return
        if self._next_layer >= len(self._observed_layers) or layer != self._observed_layers[self._next_layer]:
            raise RuntimeError(f"unexpected VLM depth calibration order at layer {layer}")
        self._next_layer += 1
        groups = token_groups if token_groups is not None else {"valid": slice(None)}
        if not groups or (self._groups is not None and tuple(groups) != self._groups):
            raise ValueError("VLM token groups must stay consistent across observations and layers")
        self._groups = tuple(groups)

        x, y = before.float(), after.float()
        x_sq, y_sq = x.square().sum(-1), y.square().sum(-1)
        bi = 1 - torch.where((x_sq == 0) & (y_sq == 0), 1., _row_cos((x * y).sum(-1), x_sq, y_sq))
        rows = [torch.ones_like(bi), bi]
        if layer in self._refs:
            if self._stored_anchor != self._refs[layer]:
                raise RuntimeError(f"VLM depth layer {layer} has no calibration anchor")
            for b, value in enumerate((attn_delta, ffn_delta)):
                delta, anchor = value.float(), self._cache[b].float()
                dot, energy = (delta * anchor).sum(-1), anchor.square().sum(-1)
                rho = _row_cos(dot, delta.square().sum(-1), energy)
                rows.extend((rho, dot, energy))
        elif layer in self._potential_anchors:
            self._store(layer, attn_delta, ffn_delta, (0, 1))

        metrics = torch.stack(rows, dim=-1)
        totals = torch.stack([
            (metrics * selector[:, None]).sum(0)
            if isinstance(selector, torch.Tensor) and selector.dtype == torch.bool
            else metrics[selector].reshape(-1, metrics.size(-1)).sum(0)
            for selector in groups.values()
        ])
        if layer in self._sums:
            self._sums[layer].add_(totals)
        else:
            self._sums[layer] = totals
        self._counts[layer] = self._counts.get(layer, 0) + 1

    def finish_calibration(self):
        if not self.calibrating or any(self._counts.get(i) != 8 for i in self._observed_layers):
            raise ValueError("VLM depth calibration requires eight observations of each live layer")
        self._metrics = {}
        for layer, totals in self._sums.items():
            groups = {}
            for name, row in zip(self._groups, totals.cpu().tolist(), strict=True):
                count, influence, *branches = row
                if count <= 0 or not all(map(math.isfinite, row)):
                    raise ValueError(f"invalid VLM depth statistics at layer {layer}, group {name}")
                result = {"token_count": int(count), "bi": influence / count}
                if branches:
                    for branch, (rho, dot, energy) in zip(("attn", "ffn"),
                                                           (branches[:3], branches[3:]), strict=True):
                        result[f"rho_{branch}"] = rho / count
                        result[f"projection_{branch}"] = max(0., min(1.25, dot / (energy + 1e-12)))
                groups[name] = result
            self._metrics[layer] = groups
        self._sums.clear()
        self._counts.clear()
        self.calibrating = False
        self.begin_prefix()
        self.select_schedule()

    def select_schedule(self, *, mode=None, max_reuse=None, max_bi=None, eligible_layers=None):
        """Select a static policy from the same observation statistics before capture."""
        if self.calibrating or not self._metrics:
            raise RuntimeError("finish VLM depth calibration before selecting a schedule")
        mode = self.mode if mode is None else mode
        max_reuse = self.max_reuse if max_reuse is None else operator.index(max_reuse)
        max_bi = self.max_bi if max_bi is None else float(max_bi)
        eligible = self.eligible if eligible_layers is None else frozenset(eligible_layers)
        if (mode not in self._modes or not 0 <= max_reuse <= len(self.candidates)
                or not 0 <= max_bi <= 2 or not eligible <= self.candidates):
            raise ValueError("invalid VLM depth schedule limits")
        risks = [(max(s["bi"] for s in self._metrics[i].values()), i) for i in self._refs if i in eligible]
        selected = [i for bi, i in sorted(risks) if bi <= max_bi][:max_reuse]
        self._schedule = {}
        self._sources = {}
        for i in selected:
            groups = self._metrics[i]
            primary = next(iter(groups.values()))
            coeffs = [
                primary[f"projection_{b}"] if all(s[f"rho_{b}"] > self.tau_cos for s in groups.values()) else 0.
                for b in ("attn", "ffn")
            ]
            if mode == "ffn":
                coeffs[0] = 0.
            anchor = self._refs[i]
            self._schedule[i] = VLMDepthDecision(mode, anchor, *coeffs)
            for branch, coeff in enumerate(coeffs):
                if coeff:
                    self._sources.setdefault(anchor, set()).add(branch)

    def summary(self):
        layers = []
        for i in range(self.layers):
            groups = self._metrics.get(i, {})
            decision = self.decision(i)
            source = i in self._sources
            layers.append(dict(
                layer=i, critical=i in self.critical, anchor=source or i in self.critical,
                stores_delta=source, min_bits=self.precision_floor(i),
                candidate=i in self.candidates, reference_anchor=self._refs.get(i),
                bi=next(iter(groups.values()))["bi"] if groups else None,
                token_groups=groups,
                mode=decision.mode if decision else ("kv_only" if i in self.kv_only else "live"),
                source_anchor=decision.anchor if decision else None,
                alpha_attn=decision.alpha_attn if decision else None,
                alpha_ffn=decision.alpha_ffn if decision else None,
                soft_skip=bool(decision and not (decision.alpha_attn or decision.alpha_ffn)),
            ))
        return {"layers": layers, "reused_layers": len(self._schedule), "cache_bytes": self.cache_bytes}


class VLMDepthReuse:
    """Calibrate static layer schedules from eight unlabeled VLM activations."""

    def __init__(self, config, *, arena):
        bits = config.get("vlm_anchor_min_bits", 6)
        self._slot_min_bits = dict(config.get("slot_min_bits", {}))
        if bits not in (6, 8) or any(bits not in (6, 8) for bits in self._slot_min_bits.values()):
            raise ValueError("VLM critical paths require W6 or W8 minimum precision")
        self._towers = {
            name: _VLMDepthTower(policy, arena, bits, config.get("protect_reuse_anchors", True))
            for name, policy in config["towers"].items()
        }

    @property
    def cache_bytes(self):
        return sum(tower.cache_bytes for tower in self._towers.values())

    def tower(self, name):
        return self._towers.get(name)

    def precision_floor(self, projection_name):
        floor = max((bits for pattern, bits in self._slot_min_bits.items()
                     if fnmatchcase(projection_name, pattern)), default=2)
        for tower in self._towers.values():
            if not projection_name.startswith(tower.projection_prefix):
                continue
            index = projection_name[len(tower.projection_prefix):].partition(".")[0]
            if index.isdecimal():
                floor = max(floor, tower.precision_floor(int(index)))
        return floor

    def begin_prefix(self):
        for tower in self._towers.values():
            tower.begin_prefix()

    def begin_calibration(self):
        for tower in self._towers.values():
            tower.begin_calibration()

    def abort_calibration(self):
        for tower in self._towers.values():
            tower.abort_calibration()

    def finish_calibration(self):
        for tower in self._towers.values():
            tower.finish_calibration()

    def register_dynamic_buffers(self, owner):
        """Publish resized language caches in the adapter's buffer inventory."""
        for name, tower in self._towers.items():
            cache = tower._cache
            if cache is not None and cache.untyped_storage().data_ptr() != tower._arena.storage.data_ptr():
                owner.register_buffer(f"_depth_cache_{name}", cache, persistent=False)

    def summary(self):
        return {name: tower.summary() for name, tower in self._towers.items()}


class AlternatingDenoisingReuse:
    """Capture a fixed schedule of anchor writes and live-gated cache reads.

    `run_layer` accepts time-dependent gates and two callables. Each callable
    computes its pre-gate output from the current residual. An anchor writes
    that output and applies the gate; a reuse step issues one kernel for the
    two ordered residual updates. Capture an anchor and its dependent reuse steps
    in the same graph for independent queries. A standalone reuse graph reads
    the current query's previously executed anchor. Use one controller per stream.
    """

    def __init__(
        self,
        layers,
        rows,
        hidden,
        *,
        steps,
        anchors=(0,),
        reuse_steps=None,
        device="cuda",
        cache_dtype="auto",
        arena=None,
        ffn_only=False,
    ):
        dims = tuple(operator.index(x) for x in (layers, rows, hidden, steps))
        if min(dims) <= 0:
            raise ValueError("positive layers, rows, hidden, steps required")
        self.layers, self.rows, self.hidden, self.steps = dims
        anchor_set = frozenset(operator.index(i) for i in anchors)
        if 0 not in anchor_set or not anchor_set <= set(range(steps)):
            raise ValueError("anchor schedule must start at step zero and remain in range")
        reuse = set(range(steps)) - anchor_set if reuse_steps is None else set(reuse_steps)
        if reuse & anchor_set or not reuse <= set(range(steps)):
            raise ValueError("reuse and anchor steps must be disjoint and in range")
        self.anchors, self.reuse_steps = anchor_set, frozenset(reuse)
        self.ffn_only = ffn_only
        branches = 1 if ffn_only else 2
        cap = 4 << 20
        numel = branches * layers * rows * hidden
        compact = cache_dtype == "fp8" or (cache_dtype == "auto" and 2 * numel >= cap)
        if cache_dtype not in ("auto", "bf16", "fp8"):
            raise ValueError("cache_dtype must be auto, bf16 or fp8")
        self.cache_bytes = numel + 4 * (branches * layers * rows) if compact else 2 * numel
        if self.cache_bytes >= cap:
            raise ValueError(f"branch cache would require {self.cache_bytes} bytes")

        def allocate(shape, dtype):
            return (
                arena.empty(shape, dtype=dtype)
                if arena is not None
                else torch.empty(shape, device=device, dtype=dtype)
            )

        self.branch_cache = allocate(
            (layers, branches, rows, hidden), torch.uint8 if compact else torch.bfloat16
        )
        self.device = self.branch_cache.device
        if self.device.type != "cuda":
            raise ValueError("CUDA branch cache required")
        self.scales = allocate((layers, branches, rows), torch.float32) if compact else None
        self.scratch = None if ffn_only else allocate((rows, hidden), torch.bfloat16)
        self.begin_query()

    def is_anchor(self, step):
        return step in self.anchors

    def begin_query(self):
        self._written = [None] * self.layers
        self._capture = None
        self._captured_writes = None

    def _anchor_state(self, cuda_stream):
        # Capture records commands but does not execute a branch write. Track
        # validity within that recording independently from eager executions.
        if not torch.cuda.is_current_stream_capturing():
            return self._written
        ident = C.c_uint64()
        check(runtime().ms_capture_id(cuda_stream, C.byref(ident)))
        if self._capture != ident.value:
            self._capture = ident.value
            self._captured_writes = self._written.copy()
        return self._captured_writes

    def _gate_rows(self, g):
        count = self.rows if tuple(g.shape) == (self.rows, self.hidden) else 1
        if tuple(g.shape) not in ((self.rows, self.hidden), (1, self.hidden), (self.hidden,)):
            raise ValueError("gate must be [D], [1,D] or [M,D]")
        require(g, g.shape, torch.bfloat16, self.device, "gate")
        return count

    def run_layer(self, step, layer, x, attention_gate, ffn_gate, attention, ffn, *, out=None):
        if not 0 <= step < self.steps or not 0 <= layer < self.layers:
            raise IndexError("invalid step or layer")
        shape = (self.rows, self.hidden)
        out = x if out is None else out
        require(x, shape, torch.bfloat16, self.device, "residual")
        require(out, shape, torch.bfloat16, self.device, "output")
        bg = self._gate_rows(ffn_gate)
        if self.ffn_only:
            if attention is not None or attention_gate is not None:
                raise ValueError("FFN-only reuse expects an already-applied attention residual")
            branches = ((x, out, ffn, ffn_gate, bg),)
        else:
            ag = self._gate_rows(attention_gate)
            branches = ((x, self.scratch, attention, attention_gate, ag),
                        (self.scratch, out, ffn, ffn_gate, bg))
        data = self.branch_cache[layer]
        scales = (None, None) if self.scales is None else self.scales[layer]
        api = runtime()
        with torch.cuda.device(self.device):
            s = stream(self.device)
            written = self._anchor_state(s)
            if step in self.reuse_steps:
                if written[layer] != max(i for i in self.anchors if i < step):
                    raise RuntimeError(
                        "required anchor has not initialized this layer in the current query"
                    )
                check(
                    api.ms_reuse_gated_residual(
                        ptr(x),
                        ptr(branches[0][3]),
                        ptr(ffn_gate) if not self.ffn_only else 0,
                        ptr(data[0]),
                        ptr(data[1]) if not self.ffn_only else 0,
                        ptr(scales[0]),
                        ptr(scales[1]) if not self.ffn_only else 0,
                        ptr(out),
                        self.rows,
                        self.hidden,
                        branches[0][4],
                        bg if not self.ffn_only else 0,
                        s,
                    )
                )
                return out
            anchor = self.is_anchor(step)
            for i, (src, dst, fn, gate, ng) in enumerate(branches):
                value = fn(src)
                require(value, shape, torch.bfloat16, self.device, "pre-gate branch")
                if anchor:
                    # Invalidate first: a failing FFN must not publish half an anchor.
                    written[layer] = None
                    check(
                        api.ms_reuse_store(
                            ptr(src),
                            ptr(gate),
                            ptr(value),
                            ptr(dst),
                            ptr(data[i]),
                            ptr(scales[i]),
                            self.rows,
                            self.hidden,
                            ng,
                            s,
                        )
                    )
                else:
                    check(
                        api.ms_reuse_gated_residual(
                            ptr(src),
                            ptr(gate),
                            0,
                            ptr(value),
                            0,
                            0,
                            0,
                            ptr(dst),
                            self.rows,
                            self.hidden,
                            ng,
                            0,
                            s,
                        )
                    )
            if anchor:
                written[layer] = step
        return out


class HierarchicalReuseController:
    """Coordinate sequence resets and query lifetimes across the three reuse levels."""

    def __init__(self, denoising, *, max_observation_delta=None, threshold_deg=2.0, min_executed_steps=2):
        self.denoising = denoising
        self.prefix = MultimodalPrefixReuse(max_observation_delta)
        self.action = ActionBoundaryReuse(threshold_deg, min_executed_steps)
        self._sequence = object()

    def start_sequence(self, sequence):
        if sequence != self._sequence:
            self.prefix.reset()
            self.action.reset()
            self.denoising.begin_query()
            self._sequence = sequence

    def begin_query(self, sequence, query, context, compute_prefix, *, observation=None):
        self.start_sequence(sequence)
        self.denoising.begin_query()
        return self.prefix.get_or_compute(
            sequence, query, context, compute_prefix, observation=observation
        )

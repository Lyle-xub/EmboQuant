"""Training-free routing policies and persistent CUDA producer slots."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from fnmatch import fnmatchcase
from functools import partial
from importlib import import_module
from inspect import Parameter, signature
import json
from math import isfinite
from operator import index
from pathlib import Path
import re
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from numpy import ndarray

    from .models.libero_io import QueryRecord

_BITS = (2, 4, 6, 8)
_CODES = (-8, -6, -4, -2, 0, *_BITS)
_DECISION_KEYS = {"bits", "default", "forced_bits", "thresholds", "crest_weight",
                  "family_bits", "slot_bits", "step_bits"}
_ROUTERS = {}


def _width(value, *, allow_zero=False):
    if isinstance(value, str):
        value = value.lower().removeprefix("w")
        value = int(value) if value.isdecimal() else value
    try:
        value = index(value)
    except TypeError:
        raise ValueError(f"unsupported bit width {value!r}; expected 2, 4, 6 or 8") from None
    if value not in _BITS and not (allow_zero and value == 0):
        raise ValueError(f"unsupported bit width {value!r}; expected 2, 4, 6 or 8")
    return value


def _code(value):
    if isinstance(value, str):
        value = value.lower()
        if value.startswith("-"):
            return -_width(value[1:])
        return _width(value, allow_zero=True)
    try:
        value = index(value)
    except TypeError:
        raise ValueError(f"unsupported route code {value!r}") from None
    if value not in _CODES:
        raise ValueError(f"unsupported route code {value!r}; expected 0 or a signed bit width")
    return value


def _quantiles(values):
    values = tuple(float(value) for value in values)
    if len(values) != 3 or not 0 <= values[0] <= values[1] <= values[2] <= 1:
        raise ValueError("expected three ascending quantiles in [0, 1]")
    return values


def _bit_patterns(values):
    return {pattern: _width(bits) for pattern, bits in (values or {}).items()}


def _overrides(slot, patterns):
    return (bits for pattern, bits in patterns.items() if fnmatchcase(slot, pattern))


def _slot_bits(slot, patterns, default):
    for bits in _overrides(slot, patterns):
        default = bits
    return default


def _family(slot):
    _, name = split_slot(slot)
    return re.sub(r"(?<=\.)\d+(?=\.)", "*", name)


def calibration_thresholds(names, values, q, mode, family_quantile_overrides=None):
    import torch

    if family_quantile_overrides is not None and not isinstance(family_quantile_overrides, Mapping):
        raise ValueError("family quantile overrides must map projection families to three quantiles")
    overrides = family_quantile_overrides or {}
    if mode == "per_slot":
        if overrides:
            raise ValueError("family quantile overrides require family_quantiles calibration")
        return torch.quantile(values, q, dim=1).T.contiguous()
    if mode == "global":
        if overrides:
            raise ValueError("family quantile overrides require family_quantiles calibration")
        return torch.quantile(values, q).expand(len(names), -1).contiguous()
    if mode != "family_quantiles":
        raise ValueError(f"unknown router score normalization: {mode}")
    groups = defaultdict(list)
    for i, name in enumerate(names):
        groups[_family(name)].append(i)
    if unknown := overrides.keys() - groups.keys():
        raise ValueError(f"unknown projection families in quantile overrides: {sorted(unknown)}")
    thresholds = values.new_empty(len(names), 3)
    for family, indices in groups.items():
        quantiles = q.new_tensor(_quantiles(overrides[family])) if family in overrides else q
        members = torch.tensor(indices, device=values.device)
        thresholds.index_copy_(0, members, torch.quantile(values.index_select(0, members), quantiles)
                               .expand(len(indices), -1))
    return thresholds


@dataclass(frozen=True)
class RouterContext:
    """CPU query metadata and persistent device slots at one inference boundary."""

    stage: Literal["prefix", "action"]
    mode: Literal["D2", "D1", "D1-CL"]
    model: Literal["pi05", "groot", "cogact", "smolvla"]
    query: QueryRecord
    state: ndarray
    prev_action: ndarray | None
    prev_chunk: ndarray | None
    action_history: tuple[ndarray, ...]
    prefix_reused: bool
    extra: Mapping
    slots: RouteSlots


class PrecisionRouter:
    """Static, device-score, query-boundary or live-activation precision policy."""

    requires_activation = False
    graph_capturable = False
    activation_space = "rotated"
    enforce_min_bits = True

    def select_bits(self, slot, x=None, *, step=None, anchor=False):
        if bits := self.forced_bits(slot, step=step, anchor=anchor):
            return bits
        raise NotImplementedError("implement select_bits or provide device score thresholds")

    def __call__(self, slot, x=None, *, step=None, anchor=False):
        return self.select_bits(slot, x, step=step, anchor=anchor)

    def thresholds(self, slot):
        """Return three ascending score thresholds for a projection."""
        raise NotImplementedError

    def forced_bits(self, slot, *, step=None, anchor=False):
        """Return a floor for threshold routing, or an exact width for a static policy."""
        return 0

    def bind(self, slots, *, model=None, device=None):
        """Prepare weights and static device buffers before any graph capture."""

    def reset_episode(self):
        """Reset router state when the adapter begins a new sequence."""

    def route_query(self, context):
        """Optionally update device routing before the prefix boundary."""

    def route_action(self, context):
        """Optionally update device routing after the prefix and before denoising."""

    def select_bits_tensor(self, slot, x, *, out=None, step=None, anchor=False):
        """Write or return a signed route code without reading CUDA data on the host."""
        raise NotImplementedError


def register_router(name, factory=None):
    """Register a router factory, or use as ``@register_router(name)``."""
    if not isinstance(name, str) or not name or ':' in name:
        raise ValueError("router names must be nonempty and contain no colon")

    def register(value):
        if not callable(value):
            raise TypeError("a router factory must be callable")
        key = name.lower()
        if key in _ROUTERS and _ROUTERS[key] is not value:
            raise ValueError(f"router {name!r} is already registered")
        _ROUTERS[key] = value
        return value

    return register if factory is None else register(factory)


def get_router(name):
    """Look up a registered router factory or import a module-qualified factory."""
    if name.lower() in _ROUTERS:
        return _ROUTERS[name.lower()]
    module, separator, attribute = name.partition(":")
    if separator:
        return getattr(import_module(module), attribute)
    raise ValueError(f"unknown router {name!r}; registered names: {', '.join(router_names())}")


def router_names():
    """Return registered names, including aliases."""
    return tuple(sorted(_ROUTERS))


@register_router("default")
@register_router("quantile")
@register_router("rms_crest")
class RMSCrestRouter(PrecisionRouter):
    """Calibrate the fused score ``RMS + crest_weight * absmax / RMS``."""

    def __init__(self, *, quantiles=(0.30, 0.60, 0.85), crest_weight=1.0,
                 score_normalization="per_slot", family_quantile_overrides=None,
                 anchor_step_min_bits=4, slot_min_bits=None, slot_forced_bits=None,
                 family_min_bits=None):
        self.quantiles = _quantiles(quantiles)
        self.crest_weight = float(crest_weight)
        if not isfinite(self.crest_weight) or self.crest_weight < 0:
            raise ValueError("crest_weight must be finite and nonnegative")
        if score_normalization not in ("global", "per_slot", "family_quantiles"):
            raise ValueError(f"unknown router score normalization: {score_normalization!r}")
        self.score_normalization = score_normalization
        self.family_quantile_overrides = dict(family_quantile_overrides or {})
        self.anchor_step_min_bits = _width(anchor_step_min_bits)
        self.slot_min_bits = _bit_patterns(slot_min_bits)
        self.slot_forced_bits = _bit_patterns(slot_forced_bits)
        self.family_min_bits = _bit_patterns(family_min_bits)
        self._calibrated_thresholds = {}

    def thresholds(self, slot):
        return self._calibrated_thresholds.get(slot, (2.0, 4.0, 6.0))

    def forced_bits(self, slot, *, step=None, anchor=False):
        floor = self.anchor_step_min_bits if anchor else 2
        return max(floor, max(_overrides(slot, self.slot_min_bits), default=2))

    def _fit(self, names, components):
        rms, crest = components.unbind(dim=-1)
        values = rms + self.crest_weight * crest
        thresholds = calibration_thresholds(names, values, values.new_tensor(self.quantiles),
                                            self.score_normalization, self.family_quantile_overrides)
        self._calibrated_thresholds = {}
        for name, row in zip(names, thresholds.tolist(), strict=True):
            _, slot = split_slot(name)
            self._calibrated_thresholds[name] = tuple(row)
            self._calibrated_thresholds.setdefault(slot, tuple(row))
        return thresholds

    @classmethod
    def calibrate(cls, observations, *, device="cuda", precomputed_scores=False,
                  separate_anchors=False, policy=None, family_floor=None, model=None, **options):
        """Fit eight observations and allocate their fused producer slots."""
        import torch

        from .producer import activation_components

        names = None
        scores = []
        for query in observations:
            if not isinstance(query, Mapping) or not query:
                raise ValueError("each calibration query must map slot names to activations")
            if names is None:
                names = tuple(query)
            if query.keys() != set(names) or len(scores) >= 8:
                raise ValueError("calibration requires eight queries with identical slot names")
            rows = []
            for name in names:
                x = query[name].detach().float()
                if not x.numel():
                    raise ValueError(f"empty calibration tensor for {name}")
                if precomputed_scores:
                    if x.numel() == 1:
                        x = torch.stack((x.reshape(()), x.new_zeros(())))
                    elif x.shape != (2,):
                        raise ValueError(f"expected producer RMS and crest for {name}")
                else:
                    x = torch.stack(activation_components(x))
                rows.append(x)
            scores.append(torch.stack(rows).cpu())
        if len(scores) != 8:
            raise ValueError("calibration requires exactly eight queries")
        slots = RouteSlots(names, torch.stack(scores, dim=1), device, separate_anchors)
        slots.activate(cls(**options) if policy is None else policy, family_floor=family_floor, model=model)
        return slots


@register_router("fixed")
class FixedBitRouter(PrecisionRouter):
    """Force one width, with optional anchor and projection-pattern overrides."""

    def __init__(self, bits=4, *, anchor_bits=None, slot_bits=None, slot_min_bits=None):
        self.bits = _width(bits)
        self.anchor_bits = None if anchor_bits is None else _width(anchor_bits)
        self.slot_bits = _bit_patterns(slot_bits)
        self.slot_min_bits = _bit_patterns(slot_min_bits)

    def select_bits(self, slot, x=None, *, step=None, anchor=False):
        default = self.anchor_bits if anchor and self.anchor_bits is not None else self.bits
        return max(_slot_bits(slot, self.slot_bits, default), max(_overrides(slot, self.slot_min_bits), default=2))


@register_router("schedule")
class ScheduleRouter(PrecisionRouter):
    """Set widths globally by step, by slot pattern, or by both.

    A step can map to a width or to a map of projection patterns. Matching
    step-specific patterns take precedence over general slot rules.
    """

    def __init__(self, schedule=None, *, bits=4, slot_bits=None, step_bits=None):
        if schedule is not None:
            if isinstance(schedule, (str, Path)):
                schedule = json.loads(Path(schedule).expanduser().read_text())
            if not isinstance(schedule, Mapping):
                raise ValueError("a precision schedule must be a mapping")
            bits = schedule.get("bits", bits)
            slot_bits = schedule.get("slot_bits", slot_bits)
            step_bits = schedule.get("step_bits", step_bits)
        self.bits = _width(bits)
        self.slot_bits = _bit_patterns(slot_bits)
        self.step_bits = {
            int(step): _bit_patterns(value) if isinstance(value, Mapping) else _width(value)
            for step, value in (step_bits or {}).items()
        }
        if any(step < 0 for step in self.step_bits):
            raise ValueError("denoising step indices must be nonnegative")

    def select_bits(self, slot, x=None, *, step=None, anchor=False):
        decision = self.step_bits.get(step, self.bits)
        if isinstance(decision, Mapping):
            return _slot_bits(slot, decision, _slot_bits(slot, self.slot_bits, self.bits))
        return _slot_bits(slot, self.slot_bits, decision)


def _activation_callback(fn):
    """Resolve optional arguments once, never by retrying an invoked callback."""
    try:
        params = signature(getattr(fn, "forward", fn)).parameters
    except (TypeError, ValueError):
        return lambda slot, x, **kw: fn(slot, x, **kw)
    if any(p.kind == Parameter.VAR_KEYWORD for p in params.values()):
        return lambda slot, x, **kw: fn(slot, x, **kw)
    accepted = {p.name for p in params.values() if p.kind in (Parameter.POSITIONAL_OR_KEYWORD,
                                                               Parameter.KEYWORD_ONLY)}
    return lambda slot, x, **kw: fn(slot, x, **{k: v for k, v in kw.items() if k in accepted})


def _bind_module(fn, device):
    from torch import nn

    if isinstance(fn, nn.Module):
        fn.to(device=device).eval()


class CallableRouter(PrecisionRouter):
    """Run a callback against live activations, optionally inside CUDA Graphs."""

    requires_activation = True

    def __init__(self, fn, *, graph_capturable=False, activation_space="rotated", enforce_min_bits=None):
        if not callable(fn):
            raise TypeError("activation router must be callable")
        self.fn = fn
        self.graph_capturable = graph_capturable
        self.activation_space = activation_space
        self.enforce_min_bits = bool(graph_capturable) if enforce_min_bits is None else enforce_min_bits

    def bind(self, slots, *, model=None, device=None):
        _bind_module(self.fn, device)
        self._invoke = _activation_callback(self.fn)

    def select_bits(self, slot, x=None, *, step=None, anchor=False):
        invoke = getattr(self, "_invoke", None) or _activation_callback(self.fn)
        return invoke(slot, x, step=step, anchor=anchor)

    def select_bits_tensor(self, slot, x, *, out=None, step=None, anchor=False):
        return self._invoke(slot, x, out=out, step=step, anchor=anchor)


@register_router("query")
class QueryRouter(PrecisionRouter):
    """Run a small callable at either boundary without modifying the model graphs.

    ``fn`` is the prefix callback unless ``on_prefix`` is given. Callbacks take
    a RouterContext, or the result of ``feature_fn(context)`` when configured.
    """

    def __init__(self, fn=None, *, on_prefix=None, on_action=None, base_policy=None,
                 enforce_min_bits=True, use_stream=False, feature_fn=None):
        self.fn = fn
        self.base_policy = base_policy
        self.enforce_min_bits = enforce_min_bits
        self.use_stream = use_stream
        self.feature_fn = feature_fn
        prefix = fn if on_prefix is None else on_prefix
        for callback in (fn, prefix, on_action, feature_fn):
            if callback is not None and not callable(callback):
                raise TypeError("query router callbacks and feature_fn must be callable")
        if prefix is not None:
            self.route_query = partial(self._call, prefix)
        if on_action is not None:
            self.route_action = partial(self._call, on_action)
        self._modules = (fn, prefix, on_action, feature_fn)
        self._stream = None

    def bind(self, slots, *, model=None, device=None):
        import torch

        modules = {id(fn): fn for fn in self._modules}
        for fn in modules.values():
            _bind_module(fn, device)
        self._stream = None
        if self.use_stream and device.type == "cuda":
            self._stream = torch.cuda.Stream(device=device)
            self._ready, self._done = torch.cuda.Event(), torch.cuda.Event()

    def _call(self, callback, context):
        return callback(context if self.feature_fn is None else self.feature_fn(context))

    @contextmanager
    def _on_stream(self):
        import torch

        current = torch.cuda.current_stream(self._stream.device)
        self._ready.record(current)
        self._stream.wait_event(self._ready)
        try:
            with torch.cuda.stream(self._stream):
                yield
        finally:
            self._done.record(self._stream)
            current.wait_event(self._done)


def build_router(spec=None):
    """Resolve a router instance, callable, registered name, shorthand or mapping."""
    if spec is None:
        return RMSCrestRouter()
    if isinstance(spec, PrecisionRouter):
        return spec
    if isinstance(spec, type) and issubclass(spec, PrecisionRouter):
        return spec()
    if isinstance(spec, Path):
        return ScheduleRouter(spec)
    options = {}
    if isinstance(spec, Mapping):
        options = dict(spec)
        kind = "schedule" if "step_bits" in options or "schedule" in options else "rms_crest"
        spec = options.pop("type", kind)
    if callable(spec):
        return CallableRouter(spec)
    if not isinstance(spec, str):
        raise TypeError("router must be a name, mapping, PrecisionRouter or callable")
    if spec.lower() in {f"w{bits}" for bits in _BITS}:
        return FixedBitRouter(spec, **options)
    if spec.lower().startswith("fixed:"):
        return FixedBitRouter(spec.partition(":")[2], **options)
    if spec.startswith("schedule:"):
        return ScheduleRouter(spec.partition(":")[2], **options)
    if spec.endswith(".json") and Path(spec).expanduser().is_file():
        return ScheduleRouter(spec, **options)
    router = get_router(spec)(**options)
    if not isinstance(router, PrecisionRouter):
        raise TypeError("a router factory must return a PrecisionRouter")
    return router


def split_slot(key):
    """Split the adapter's unique step / projection / invocation key."""
    step, separator, slot = key.partition("/")
    projection, slash, occurrence = slot.rpartition("/")
    if not separator or not slash or not occurrence.isdecimal() or not (step == "None" or step.isdecimal()):
        return None, key
    return (None if step == "None" else int(step)), projection


def clamp_forced_bits_gpu(forced, floor):
    """Apply per-entry floors to exact, lower-bound and score-fallback codes."""
    import torch

    pos = torch.maximum(forced, floor)
    neg = -torch.maximum(-forced, floor)
    zero = torch.where(floor > 2, -floor, torch.zeros_like(floor))
    return torch.where(forced > 0, pos, torch.where(forced < 0, neg, zero))


def _overridden_hook(policy, name):
    hook = getattr(policy, name)
    return None if getattr(hook, "__func__", None) is getattr(PrecisionRouter, name) else hook


def _integer_tensor(tensor):
    import torch

    return tensor.dtype in (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64)


class RouteSlots:
    """Own producer addresses across captures and router replacements."""

    def __init__(self, names, components, device, separate_anchors):
        import torch

        self._slot_names = tuple(names)
        self.slots = MappingProxyType({name: i for i, name in enumerate(self._slot_names)})
        if len(self.slots) != len(self._slot_names):
            raise ValueError("route slot names must be unique")
        self._keys = tuple(split_slot(name) for name in self._slot_names)
        self._families = tuple(_family(name) for name in self._slot_names)
        self.components = components
        self.separate_anchors = separate_anchors
        count = self.slot_count * (2 if separate_anchors else 1)
        families, steps = defaultdict(list), defaultdict(list)
        for i in range(count):
            families[self._families[i % self.slot_count]].append(i)
            steps[self._keys[i % self.slot_count][0]].append(i)
        self._family_indices = MappingProxyType({key: tuple(value) for key, value in families.items()})
        self._step_indices = MappingProxyType({key: tuple(value) for key, value in steps.items()})
        # These are public, mutable control buffers even when calibration
        # constructed them under inference_mode.
        with torch.inference_mode(False):
            self.thresholds = torch.empty((count, 3), dtype=torch.float32, device=device)
            self.route_bits = torch.full((count,), 2, dtype=torch.int32, device=device)
            self.forced_bits = torch.zeros_like(self.route_bits)
            self.crest_weight = torch.ones((), dtype=torch.float32, device=device)
            self._base_forced_bits = torch.zeros_like(self.forced_bits)
            self._min_bits_tensor = torch.full_like(self.forced_bits, 2)
        self._hadamard_mats = {}
        self.slot_min_bits = {}
        self._family_floor = None
        self._calibrated_base = None
        self._model = None

    @property
    def slot_names(self):
        return self._slot_names

    @property
    def slot_count(self):
        return len(self._slot_names)

    @property
    def entry_count(self):
        return self.forced_bits.numel()

    @property
    def keys(self):
        """(Denoising step or None, projection name) for each logical slot."""
        return self._keys

    @property
    def families(self):
        """Projection family of each logical slot, parallel to slot_names."""
        return self._families

    @property
    def family_indices(self):
        """Family to entry indices, including anchor entries when separate."""
        return self._family_indices

    @property
    def step_indices(self):
        """Step (None for the prefix) to entry indices, including anchors."""
        return self._step_indices

    @property
    def min_bits_tensor(self):
        """Read-only floor metadata on the producer device. Do not write to it."""
        return self._min_bits_tensor

    @property
    def device(self):
        return self.forced_bits.device

    def _buffers(self):
        for name in ("route_bits", "forced_bits", "thresholds", "crest_weight", "_base_forced_bits", "_min_bits_tensor"):
            yield name.lstrip("_"), getattr(self, name)
        for block, (forward, inverse) in self._hadamard_mats.items():
            yield f"hadamard_{block}", forward
            yield f"hadamard_{block}_inverse", inverse

    def indices_for(self, pattern, *, step=None, anchor=None):
        """Match a projection or full slot glob. None selects all steps or anchors."""
        matches = tuple(i for i, key in enumerate(self.keys)
                        if (step is None or key[0] == step) and self._matches(i, pattern))
        if not self.separate_anchors or anchor is False:
            return matches
        anchored = tuple(i + self.slot_count for i in matches)
        return anchored if anchor is True else matches + anchored

    def _matches(self, i, pattern):
        return fnmatchcase(self.keys[i][1], pattern) or fnmatchcase(self.slot_names[i], pattern)

    def route_index(self, name, anchor=False):
        return self.slots[name] + (len(self.slots) if anchor and self.separate_anchors else 0)

    def producer_options(self, name, *, anchor=False):
        i = self.route_index(name, anchor)
        floor = getattr(self.policy, "anchor_step_min_bits", 2) if anchor and not self.separate_anchors else 2
        return {
            "route": self.route_bits[i : i + 1],
            "thresholds": self.thresholds[i],
            "forced_bits": self.forced_bits[i : i + 1],
            "crest_weight": self.crest_weight,
            "min_bits": floor,
        }

    def verify_minimum_bits(self, minimum):
        minimum = _width(minimum)
        if self.policy.requires_activation or not self.slots:
            raise RuntimeError("minimum precision verification requires nonempty device-routed slots")
        forces = self.forced_bits.tolist()
        allowed = {force for bits in _BITS if bits >= minimum for force in (-bits, bits)}
        for name in self.slots:
            for anchor in (False, True):
                i = self.route_index(name, anchor)
                force = forces[i]
                options = self.producer_options(name, anchor=anchor)
                # The producer uses positive forces exactly and negative forces as
                # lower bounds. Its CUDA argument must reference the checked slot.
                if force not in allowed or options["forced_bits"].data_ptr() != self.forced_bits[i:i + 1].data_ptr():
                    raise RuntimeError(
                        f"producer {name} (anchor={anchor}, forced_bits={force}) can route below W{minimum}"
                    )

    def activate(self, policy, *, family_floor=None, model=None, calibrated_base=None):
        import torch

        if policy.activation_space not in ("raw", "rotated"):
            raise ValueError("router activation_space must be 'raw' or 'rotated'")
        prefix_hook = _overridden_hook(policy, "route_query")
        action_hook = _overridden_hook(policy, "route_action")
        boundary = prefix_hook is not None or action_hook is not None or isinstance(policy, QueryRouter)
        dynamic = policy.requires_activation or boundary
        graph_live = policy.requires_activation and policy.graph_capturable
        if graph_live and _overridden_hook(policy, "select_bits_tensor") is None:
            raise TypeError("a graph-capturable activation router must implement select_bits_tensor")
        score_policy = base_policy = policy
        if dynamic:
            spec = getattr(policy, "base_policy", None)
            if calibrated_base is None:
                calibrated_base = self._calibrated_base or RMSCrestRouter()
            if spec is not None:
                base_policy = build_router(spec)
            elif policy.requires_activation or all(
                _overridden_hook(policy, name) is None for name in ("thresholds", "select_bits", "__call__")
            ):
                base_policy = calibrated_base
            score_policy = base_policy
            if type(base_policy).thresholds is PrecisionRouter.thresholds:
                score_policy = calibrated_base
        rms = isinstance(score_policy, RMSCrestRouter)
        auto = type(score_policy).thresholds is not PrecisionRouter.thresholds
        names = self.slot_names
        contexts = (False, True) if self.separate_anchors else (False,)
        if auto:
            if type(score_policy).thresholds is RMSCrestRouter.thresholds:
                base = score_policy._fit(names, self.components)
            else:
                base = torch.tensor([score_policy.thresholds(slot) for _, slot in self.keys],
                                    dtype=torch.float32, device="cpu").reshape(-1, 3)
        else:
            base = torch.tensor((2., 4., 6.), device="cpu").expand(len(names), -1)
        if base.shape != (len(names), 3) or not bool(torch.isfinite(base).all() and (base[:, 1:] >= base[:, :-1]).all()):
            raise ValueError("per-slot thresholds must be finite and ascending triplets")

        def minima(name, step, slot, anchor):
            family = _family(name)
            width = self.slot_min_bits.get(name, 2)
            for candidate in floor_sources:
                width = max(width, max(_overrides(slot, getattr(candidate, "slot_min_bits", {})), default=2),
                            max(_overrides(family, getattr(candidate, "family_min_bits", {})), default=2),
                            getattr(candidate, "anchor_step_min_bits", 2) if anchor else 2)
                if isinstance(candidate, RMSCrestRouter) and family_floor is not None:
                    width = max(width, family_floor(candidate, slot))
            return _width(width)

        def decide(name, step, slot, anchor, floor):
            # A live activation policy must always start with the actual score.
            # An exact base force would make the ABI return that width instead.
            if policy.requires_activation:
                return 0
            if type(base_policy).thresholds is PrecisionRouter.thresholds:
                return _width(base_policy(slot, step=step, anchor=anchor))
            if isinstance(base_policy, RMSCrestRouter) and (forced := _slot_bits(slot, base_policy.slot_forced_bits, 0)):
                return forced
            floor = max(floor, _width(base_policy.forced_bits(slot, step=step, anchor=anchor), allow_zero=True))
            return -floor if floor > 2 else 0

        floor_sources = (policy,) if base_policy is policy else (policy, base_policy)
        entries = [(name, step, slot, anchor) for anchor in contexts
                   for name, (step, slot) in zip(names, self.keys, strict=True)]
        floors = tuple(minima(*entry) for entry in entries)
        values = torch.tensor([decide(*entry, floor) for entry, floor in zip(entries, floors, strict=True)],
                              dtype=torch.int32, device="cpu")
        floor_tensor = torch.tensor(floors, dtype=torch.int32, device="cpu")
        if dynamic and not policy.requires_activation and policy.enforce_min_bits:
            values = clamp_forced_bits_gpu(values, floor_tensor)
        self.thresholds.copy_(base.repeat(len(contexts), 1))
        self.forced_bits.copy_(values)
        self._base_forced_bits.copy_(values)
        self._min_bits_tensor.copy_(floor_tensor)
        self.crest_weight.fill_(score_policy.crest_weight if rms else 1.0)
        self.policy = policy
        self._family_floor = family_floor
        self._calibrated_base = calibrated_base if dynamic else (score_policy if rms else self._calibrated_base)
        self._model = model
        self._forced_values = values
        self._min_bits_cpu = floors
        self.depth_floor_checks = {
            name: floor for name, floor in self.slot_min_bits.items() if policy.enforce_min_bits and (
                dynamic or auto and (not rms or _slot_bits(split_slot(name)[1], policy.slot_forced_bits, floor) >= floor)
            )
        }
        self.prefix_hook, self.action_hook = prefix_hook, action_hook
        self.reset_hook = _overridden_hook(policy, "reset_episode")
        if policy.requires_activation and not self._hadamard_mats:
            self._prepare_hadamard()
        policy.bind(self, model=model, device=self.device)
        self._boundary_stream = (policy._on_stream if isinstance(policy, QueryRouter) and policy._stream is not None
                                 else None)

    def set_slot_min_bits(self, floors):
        if any(name not in self.slots or bits not in _BITS for name, bits in floors.items()):
            raise ValueError("precision floors require known slots and supported widths")
        self.slot_min_bits = dict(floors)
        self.activate(self.policy, family_floor=self._family_floor, model=self._model,
                      calibrated_base=self._calibrated_base)

    def reset_forced_bits_to_base(self):
        self.forced_bits.copy_(self._base_forced_bits)

    def clamp_min_bits(self):
        self.forced_bits.copy_(clamp_forced_bits_gpu(self.forced_bits, self._min_bits_tensor))

    def _copy_entries(self, target, values, leaf_shape):
        if values.shape in (leaf_shape, (self.entry_count, *leaf_shape)):
            target.copy_(values, non_blocking=True)
        elif self.separate_anchors and values.shape == (self.slot_count, *leaf_shape):
            target[:self.slot_count].copy_(values, non_blocking=True)
            target[self.slot_count:].copy_(values, non_blocking=True)
        else:
            raise ValueError(f"expected a value of shape {leaf_shape}, or one per slot or entry")

    def _copy_forced_bits(self, values):
        import torch

        if isinstance(values, torch.Tensor):
            if not _integer_tensor(values):
                raise TypeError("forced_bits requires an integer tensor")
            if values.device.type == "cpu" and any(value not in _CODES for value in values.reshape(-1).tolist()):
                raise ValueError("forced_bits requires zero or signed supported widths")
            self._copy_entries(self.forced_bits, values, ())
        elif isinstance(values, (tuple, list)):
            self._copy_forced_bits(torch.tensor([_code(value) for value in values], dtype=torch.int32, device="cpu"))
        else:
            self.forced_bits.fill_(_code(values))

    def apply_forced_bits(self, values, *, enforce_min_bits=True):
        """Copy an integer scalar or per-slot/per-entry codes into existing storage."""
        self._copy_forced_bits(values)
        if enforce_min_bits:
            self.clamp_min_bits()

    def apply_thresholds(self, values):
        """Copy a score triplet or one triplet per slot/entry into existing storage."""
        import torch

        values = values if isinstance(values, torch.Tensor) else torch.as_tensor(values, dtype=torch.float32, device="cpu")
        if values.device.type == "cpu" and (values.ndim < 1 or values.shape[-1] != 3 or
                not bool(torch.isfinite(values).all() and (values[..., 1:] >= values[..., :-1]).all())):
            raise ValueError("thresholds must be finite ascending triplets")
        self._copy_entries(self.thresholds, values, (3,))

    def _pattern_updates(self, decision):
        def put(updates, indices, width):
            code = _code(width)
            updates.update((i, code) for i in indices)

        updates = {}
        for pattern, width in decision.get("family_bits", {}).items():
            put(updates, (i for family, members in self.family_indices.items()
                          if family == pattern or fnmatchcase(family, pattern) for i in members), width)
        for pattern, width in decision.get("slot_bits", {}).items():
            put(updates, self.indices_for(pattern), width)
        for step, value in decision.get("step_bits", {}).items():
            step = None if step in (None, "None", "prefix") else int(step)
            indices = self.step_indices.get(step, ())
            if isinstance(value, Mapping):
                for pattern, width in value.items():
                    put(updates, (i for i in indices if self._matches(i % self.slot_count, pattern)), width)
            else:
                put(updates, indices, value)
        return updates

    def apply_decision(self, decision, *, enforce_min_bits=True):
        """Apply a boundary decision. Partial overrides start from the calibrated base."""
        import torch

        if isinstance(decision, Mapping):
            keys = decision.keys() - {"incremental"}
            if keys & _DECISION_KEYS:
                if unknown := keys - _DECISION_KEYS:
                    raise ValueError(f"unknown structured route decision keys: {sorted(unknown)}")
            else:
                decision = {"slot_bits": {key: value for key, value in decision.items() if key != "incremental"},
                            "incremental": decision.get("incremental", False)}
            updates = self._pattern_updates(decision)
            if "bits" in decision or "default" in decision:
                self._copy_forced_bits(decision["bits"] if "bits" in decision else decision["default"])
            if "forced_bits" in decision:
                self._copy_forced_bits(decision["forced_bits"])
            partial_update = any(decision.get(key) for key in ("slot_bits", "family_bits", "step_bits"))
            if partial_update and not decision.get("incremental") and not (decision.keys() & {"bits", "default", "forced_bits"}):
                self.reset_forced_bits_to_base()
            if updates:
                indices = torch.tensor(list(updates), dtype=torch.int64, device="cpu").to(self.device, non_blocking=True)
                codes = torch.tensor(list(updates.values()), dtype=torch.int32, device="cpu").to(self.device, non_blocking=True)
                self.forced_bits.index_copy_(0, indices, codes)
            if "thresholds" in decision:
                self.apply_thresholds(decision["thresholds"])
            if "crest_weight" in decision:
                weight = decision["crest_weight"]
                if isinstance(weight, torch.Tensor):
                    if weight.shape not in ((), (1,)):
                        raise ValueError("crest_weight must be scalar")
                    self.crest_weight.copy_(weight.reshape(()), non_blocking=True)
                else:
                    weight = float(weight)
                    if not isfinite(weight) or weight < 0:
                        raise ValueError("crest_weight must be finite and nonnegative")
                    self.crest_weight.fill_(weight)
        elif decision is not None:
            self._copy_forced_bits(decision)
        if enforce_min_bits:
            self.clamp_min_bits()

    def run_boundary(self, hook, context):
        if self._boundary_stream is None:
            self.apply_decision(hook(context), enforce_min_bits=self.policy.enforce_min_bits)
        else:
            with self._boundary_stream():
                self.apply_decision(hook(context), enforce_min_bits=self.policy.enforce_min_bits)

    def force(self, name, bits=None):
        for anchor in ((False, True) if self.separate_anchors else (False,)):
            i = self.route_index(name, anchor)
            value = int(self._forced_values[i]) if bits is None else max(_width(bits), self.slot_min_bits.get(name, 2))
            self.forced_bits[i].fill_(value)

    def force_all(self, bits=None):
        if bits is None:
            self.reset_forced_bits_to_base()
            return
        bits = _width(bits)
        self.forced_bits.fill_(bits)
        for name, floor in self.slot_min_bits.items():
            if floor > bits:
                self.force(name, floor)

    def _prepare_hadamard(self):
        import torch

        h = torch.ones((1, 1), dtype=torch.float32, device="cpu")
        for block in (16, 32, 128):
            while h.shape[0] < block:
                h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
            # CUDA rotates row vectors by D_sign @ H, not by H alone. The
            # signed transform is orthogonal, but its inverse is H @ D_sign.
            signs = torch.tensor([-1 if (0x96696996 >> ((i * 7 + (i >> 5) * 13) & 31)) & 1 else 1
                                  for i in range(block)], device="cpu")
            forward = (h * (signs[:, None] * block ** -0.5)).to(device=self.device, dtype=torch.bfloat16)
            self._hadamard_mats[block] = (forward, forward.T.contiguous())

    def activation_for_policy(self, producer):
        """Return the requested BF16 activation, transforming only when necessary."""
        materialized = producer.value_out is not None
        values = producer.value_out if materialized else producer.x
        block = producer.hadamard_block
        raw = self.policy.activation_space == "raw"
        if block and raw == materialized:
            matrix = self._hadamard_mats[block][int(raw)]
            return (values.reshape(-1, block) @ matrix).reshape(values.shape)
        return values

    def select_live(self, key, producer, *, anchor=False):
        step, slot = self.keys[self.slots[key]]
        values = self.activation_for_policy(producer)
        bits = _width(self.policy(slot, values, step=step, anchor=anchor))
        if self.policy.enforce_min_bits:
            bits = max(bits, self._min_bits_cpu[self.route_index(key, anchor)])
        producer.forced_bits.fill_(bits)
        producer.route.fill_(bits)

    def select_live_graph(self, key, producer, *, anchor=False):
        """Select after the producer and before its GEMM, entirely on the device."""
        import torch

        i = self.route_index(key, anchor)
        step, slot = self.keys[self.slots[key]]
        out = producer.forced_bits
        code = self.policy.select_bits_tensor(slot, self.activation_for_policy(producer),
                                              out=out, step=step, anchor=anchor)
        if code is not None and code is not out:
            if isinstance(code, torch.Tensor):
                if code.device != self.device or code.shape not in ((), (1,)) or not _integer_tensor(code):
                    raise ValueError("a captured live router must return one integer on the producer device")
                out.copy_(code)
            else:
                out.fill_(_code(code))
        route = producer.route
        chosen = torch.where(out > 0, out, torch.maximum(route, -out))
        if self.policy.enforce_min_bits:
            chosen = torch.maximum(chosen, self._min_bits_tensor[i:i + 1])
        route.copy_(chosen)

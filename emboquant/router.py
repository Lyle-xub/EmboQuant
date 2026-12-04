"""Training-free routing policies and persistent CUDA producer slots."""

from collections import defaultdict
from collections.abc import Mapping
from fnmatch import fnmatchcase
from importlib import import_module
import json
from math import isfinite
from operator import index
from pathlib import Path
import re

_BITS = (2, 4, 6, 8)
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


class PrecisionRouter:
    """Implement ``select_bits`` or override ``__call__`` for a bit decision.

    Set ``requires_activation = True`` to receive the live CUDA activation in
    eager execution. A device-score policy instead overrides ``thresholds``
    and can return a precision floor from ``forced_bits``.
    """

    requires_activation = False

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
                  separate_anchors=False, policy=None, family_floor=None, **options):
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
        slots.activate(cls(**options) if policy is None else policy, family_floor=family_floor)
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


class CallableRouter(PrecisionRouter):
    """Run a Python callback against the live activation tensor."""

    requires_activation = True

    def __init__(self, fn):
        if not callable(fn):
            raise TypeError("activation router must be callable")
        self.fn = fn

    def select_bits(self, slot, x=None, *, step=None, anchor=False):
        return self.fn(slot, x, step=step, anchor=anchor)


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


class RouteSlots:
    """Own producer addresses across captures and router replacements."""

    def __init__(self, names, components, device, separate_anchors):
        import torch

        self.slots = {name: i for i, name in enumerate(names)}
        self.components = components
        self.separate_anchors = separate_anchors
        count = len(names) * (2 if separate_anchors else 1)
        self.thresholds = torch.empty((count, 3), dtype=torch.float32, device=device)
        self.route_bits = torch.full((count,), 2, dtype=torch.int32, device=device)
        self.forced_bits = torch.zeros_like(self.route_bits)
        self.crest_weight = torch.ones((), dtype=torch.float32, device=device)
        self.slot_min_bits = {}
        self._family_floor = None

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

    def activate(self, policy, *, family_floor=None):
        import torch

        rms = isinstance(policy, RMSCrestRouter)
        auto = type(policy).thresholds is not PrecisionRouter.thresholds
        names = tuple(self.slots)
        contexts = (False, True) if self.separate_anchors else (False,)
        keys = tuple(split_slot(name) for name in names)
        if auto and not policy.requires_activation:
            if type(policy).thresholds is RMSCrestRouter.thresholds:
                base = policy._fit(names, self.components)
            else:
                base = torch.tensor([policy.thresholds(slot) for _, slot in keys], dtype=torch.float32)
        else:
            base = torch.tensor((2., 4., 6.)).expand(len(names), -1)
        if base.shape != (len(names), 3) or not bool(torch.isfinite(base).all() and (base[:, 1:] >= base[:, :-1]).all()):
            raise ValueError("per-slot thresholds must be finite and ascending triplets")

        def decide(name, step, slot, anchor):
            if policy.requires_activation:
                return 0
            if not auto:
                return _width(policy(slot, step=step, anchor=anchor))
            if rms and (forced := _slot_bits(slot, policy.slot_forced_bits, 0)):
                return forced
            floor = _width(policy.forced_bits(slot, step=step, anchor=anchor), allow_zero=True)
            family = family_floor(policy, slot) if rms and family_floor is not None else 2
            floor = max(floor, self.slot_min_bits.get(name, 2), family)
            return -floor if floor > 2 else 0

        values = torch.tensor([decide(name, step, slot, anchor) for anchor in contexts
                               for name, (step, slot) in zip(names, keys, strict=True)], dtype=torch.int32)
        self.thresholds.copy_(base.repeat(len(contexts), 1))
        self.forced_bits.copy_(values)
        self.crest_weight.fill_(policy.crest_weight if rms else 1.0)
        self.policy = policy
        self._family_floor = family_floor
        self._forced_values = values
        self.depth_floor_checks = {
            name: floor for name, floor in self.slot_min_bits.items()
            if auto and not policy.requires_activation and
            (not rms or _slot_bits(split_slot(name)[1], policy.slot_forced_bits, floor) >= floor)
        }

    def set_slot_min_bits(self, floors):
        if any(name not in self.slots or bits not in _BITS for name, bits in floors.items()):
            raise ValueError("precision floors require known slots and supported widths")
        self.slot_min_bits = dict(floors)
        self.activate(self.policy, family_floor=self._family_floor)

    def force(self, name, bits=None):
        for anchor in ((False, True) if self.separate_anchors else (False,)):
            i = self.route_index(name, anchor)
            value = int(self._forced_values[i]) if bits is None else max(_width(bits), self.slot_min_bits.get(name, 2))
            self.forced_bits[i].fill_(value)

    def force_all(self, bits=None):
        if bits is None:
            self.forced_bits.copy_(self._forced_values)
            return
        bits = _width(bits)
        self.forced_bits.fill_(bits)
        for name, floor in self.slot_min_bits.items():
            if floor > bits:
                self.force(name, floor)

    def select_live(self, key, producer, *, anchor=False):
        step, slot = split_slot(key)
        values = producer.value_out if producer.value_out is not None else producer.x
        bits = _width(self.policy(slot, values, step=step, anchor=anchor))
        producer.forced_bits.fill_(bits)
        producer.route.fill_(bits)

"""Use a full DiT block-stack residual from the immediately preceding computed step."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]

WORKSPACE_STUDY_PARENT = Path(__file__).resolve().parents[2]
WORKSPACE_GROUPED_LAYOUT = WORKSPACE_STUDY_PARENT.parent.name in {'experiments', 'archive'}
WORKSPACE_CODE_ROOT = WORKSPACE_STUDY_PARENT.parents[1] if WORKSPACE_GROUPED_LAYOUT else WORKSPACE_STUDY_PARENT
WORKSPACE_EARLY_ROOT = WORKSPACE_CODE_ROOT / "archive/early-experiments" if WORKSPACE_GROUPED_LAYOUT else WORKSPACE_CODE_ROOT

LEGACY = WORKSPACE_EARLY_ROOT / "vla_sliceaware_20261126"
if not LEGACY.is_dir():
    LEGACY = ROOT.parents[3] / "results/mobiquant/sliceaware_20261126"
W4 = {"groot": (4,) * 4, "cogact": (4,) * 10, "pi05": (4,) * 10}
BLOCKS = {"groot": 32, "cogact": 12, "pi05": 18}
TAIL = {"groot": 24, "cogact": 9, "pi05": 15}

# Both frozen ports include the exact CogACT timestep operation required for
# capture. The other two policies do not use that patched branch.
FROZEN = LEGACY / "frozen_reuse_cogact_v2"
sys.path.insert(0, str(FROZEN))
from controller import Controller, Entry, drift, probe
from runtime import Runtime



class AdjacentReuse(Controller):
    """Consecutive precision-compatible steps may share a real residual."""

    def __init__(self, model, widths, policy, threshold=None, allowed_steps=None):
        if policy not in ("none", "tail-alternate", "all-alternate", "all-guarded"):
            raise ValueError(f"Unknown denoising policy {policy}")
        tail = TAIL[model] if policy.startswith("tail-") else 0
        mode = "none" if policy == "none" else "step"
        super().__init__(model, widths, mode, threshold if threshold is not None else -1, tail)
        self.policy = policy
        self.gated = policy == "all-guarded"
        self.enabled = self.step_enabled and (not self.gated or self.threshold >= 0)
        # The first and last steps always traverse the model. Each skipped step
        # consumes a real prior; a skipped step never becomes a new source.
        interior = range(1, len(self.depths) - 1)
        self.step_eligible = set(interior if self.gated else interior[::2]) if self.enabled else set()
        if self.gated and allowed_steps is not None:
            if not set(allowed_steps).issubset(interior):
                raise ValueError("Frozen reuse steps intersect a protected endpoint")
            self.step_eligible.intersection_update(allowed_steps)
        if not self.enabled:
            self.step_enabled = False
            self.mode = "none"

    def decide(self, x):
        n = self.current
        if self.pending is None or n != len(self.events):
            raise RuntimeError("Out-of-order denoiser step")
        self.signature = (
            tuple(x.shape), tuple(x.stride()), x.dtype, x.device,
            torch.is_autocast_enabled(), torch.get_autocast_dtype("cuda"),
            torch.cuda.current_stream(x.device).cuda_stream if x.is_cuda else None,
            self.meta.get("embodiment"),
        )
        prior = self.previous
        source = None
        distance = None
        tested = False
        xprobe = None
        compatible = (
            n in self.step_eligible and prior is not None and prior.step == n - 1
            and prior.bits == self.bits and prior.query == self.meta["query"]
            and prior.sequence == self.meta["sequence"] and prior.rep == self.rep
            and prior.signature == self.signature
        )
        if self.gated and (compatible or n + 1 in self.step_eligible):
            xprobe = probe(x)
        if compatible:
            if self.gated:
                tested = bool(xprobe is not None and prior.probe is not None and xprobe.shape == prior.probe.shape)
                if tested:
                    distance = drift(xprobe, prior.probe)
                    if not np.isfinite(distance):
                        distance = None
                if distance is not None and distance <= self.threshold:
                    source = prior
            else:
                source = prior
        route = "step" if source is not None else "compute"
        self.events.append(dict(step=n, bits=self.bits, route=route, step_test=tested, drift=distance,
                                source_step=None if source is None else source.step,
                                source_bits=None if source is None else source.bits,
                                source_query=None if source is None else source.query,
                                source_rep=None if source is None else source.rep,
                                source_sequence=None if source is None else source.sequence))
        self.previous = None
        return route, None if source is None else source.residual, xprobe

    def store(self, chunk_delta, step_delta, xprobe):
        if self.events[-1]["route"] != "compute":
            raise RuntimeError("A reused result cannot fill the residual")
        if self.current + 1 in self.step_eligible and self.depths[self.current + 1] == self.bits:
            # A residual must survive writes into the mutable graph-owned buffers.
            self.previous = Entry(
                step_delta.detach().clone(), self.bits, self.current,
                None if xprobe is None else xprobe.detach().clone(), self.meta["sequence"],
                self.meta["query"], self.meta["frame"], self.rep, self.signature,
            )


def calibration_for(model, backend="combined-w4"):
    p = ROOT / "evidence/reuse/calibration" / backend / (model + ".json")
    return json.loads(p.read_bytes())


@contextmanager
def sim_context(core, model, policy, *, steps=None, mode="eager", threshold=None,
                backend="native", allowed_steps=None):
    """Wrap a serial policy and leave begin/commit scoped to each caller query."""
    if policy == "all-guarded" and threshold is None:
        frozen = calibration_for(model, backend)
        threshold, allowed_steps = frozen["threshold"], frozen["allowed_steps"]
    widths = W4[model] if steps is None else tuple(steps)
    if len(widths) != len(W4[model]):
        raise ValueError("Schedule width must describe every denoising step")
    state = AdjacentReuse(model, widths, policy, threshold, allowed_steps)
    rt = Runtime(core, model, state)
    with rt.attached(), rt.execution(mode):
        try:
            yield state, rt
        finally:
            state.clear()

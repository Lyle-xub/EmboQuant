"""Choose residual sources for a serial, route-specialized SBQ CUDA Graph."""

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class Source:
    rep: int
    sequence: int
    frame: int
    request: int
    step: int
    bits: int


class ResidualSchedule:
    def __init__(self, widths, cross_steps, sample_stride):
        self.widths = tuple(widths)
        self.cross_steps = set(cross_steps)
        self.sample_stride = sample_stride
        self.previous = None

    def reset(self):
        self.previous = None

    def begin(self, enabled, rep, index, meta, images, state):
        if meta["sequence_start"]:
            self.reset()
        source = Source(rep, int(meta["sequence"]), int(meta["frame"]), index, -1, -1)
        features = None
        distance = None
        prior = {}
        if enabled:
            y, x = self.sample_stride
            features = (np.concatenate([im[::y, ::x, :3].reshape(-1) for im in images]).astype(np.float32) / 255,
                        np.asarray(state, dtype=np.float32))
            if self.previous is not None:
                item, old, candidates = self.previous
                if (item.rep, item.sequence, item.frame + 1, item.request + 1) == (
                    source.rep, source.sequence, source.frame, source.request
                ):
                    distance = (float(np.abs(features[0] - old[0]).mean()),
                                float(np.abs(features[1] - old[1]).max()))
                    # The archived A16 gate admits nearby, contiguous observations.
                    if distance[0] <= .10 and distance[1] <= .35:
                        prior = candidates
        events = []
        actual_compute = {}
        for step, bits in enumerate(self.widths):
            actual = Source(source.rep, source.sequence, source.frame, source.request, step, bits)
            cross = prior.get(step)
            adjacent = actual_compute.get(step - 1)
            if enabled and cross is not None and cross.bits == bits:
                route, reused = "chunk", cross
            elif enabled and adjacent is not None and adjacent.bits == bits:
                route, reused = "step", adjacent
            else:
                route, reused = "compute", None
                actual_compute[step] = actual
            events.append(dict(step=step, bits=bits, route=route, source=asdict(reused) if reused else None))
        # Publish after the GPU launch has returned its actual result.
        next_sources = {step: item for step, item in actual_compute.items() if step in self.cross_steps}
        signature = tuple((entry["route"], entry["source"]["step"] if entry["source"] else None)
                          for entry in events)
        needed = set(next_sources)
        needed.update(entry["source"]["step"] for entry in events if entry["route"] == "step")
        return signature, events, distance, needed if enabled else set(), (source, features, next_sources)

    def commit(self, state):
        self.previous = state

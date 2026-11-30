"""Allocator-aware CUDA conditional replay for the GR00T stages."""
import json
from collections import Counter

import numpy as np
import torch

from native_api import operators

WIDTHS = (2, 4, 6, 8)


class ConditionalAPI:
    def __init__(self, build):
        self.native = operators(build)

    def __call__(self, name, *args):
        rc = getattr(self.native, f"groot_{name}")(*args)
        if rc:
            reason = self.native.error_string(rc)
            raise RuntimeError(f"GR00T CUDA graph {name} error {rc}: {reason}")


class RoutingData:
    def __init__(self, calibration_file):
        from router_weights import load_router_weights
        calibration = json.loads(calibration_file.read_text())
        self.labels = [label for graph in calibration["graph_labels"] for label in graph]
        if len(self.labels) != 48 or len(set(self.labels)) != 48:
            raise ValueError("The archived 5090 route contract has 48 unique slots")
        cuts = np.array([cuts for group in calibration["cuts"] for cuts in group], dtype=np.float32)
        if cuts.shape != (48, 3) or not np.isfinite(cuts).all():
            raise ValueError("The archived GR00T calibration is incomplete")
        gain = 1.0 / np.maximum(np.square(cuts[:, 1]), np.float32(1.e-8))
        shift = np.concatenate((np.zeros((len(gain), 1), dtype=np.float32),
                                -np.cumsum(np.square(cuts)*gain[:, None], axis=1)), axis=1)
        weights = load_router_weights()
        packed = np.concatenate([weights[name].astype(np.float32).ravel() for name in ("w1", "b1", "w2")])
        if packed.shape != (52,) or not np.isfinite(packed).all():
            raise ValueError("Unexpected archived GR00T MLP parameters")
        self.weights = torch.from_numpy(packed).cuda()
        self.scales = torch.from_numpy(gain).cuda()
        self.bias = torch.from_numpy(shift).cuda()
        self.slot = {name: i for i,name in enumerate(self.labels)}
        self.forced = torch.full((48,), -1, device="cuda", dtype=torch.int32)
        self.picked = torch.empty_like(self.forced)
        self.executed = torch.empty_like(self.forced)

    def force(self, width=None):
        self.forced.fill_(-1 if width is None else WIDTHS.index(width))

    def audit(self):
        picks = self.picked.cpu().tolist()
        executed = self.executed.cpu().tolist()
        if picks != executed or not set(picks).issubset(WIDTHS):
            raise ValueError("GR00T did not physically execute every selected width")
        return dict(labels=self.labels, picked=picks, executed=executed)


class Capture:
    def __init__(self, api, data, stream, pipeline):
        self.api, self.data, self.stream, self.pipeline = api, data, stream, pipeline
        self.raw = stream.cuda_stream
        self.handle = api.native.create_graph(self.raw)
        self.nodes = 0
        self.pool = torch.cuda.MemPool()
        self.labels = []
        self.calls = {}
        self.begin = torch.cuda.Event(enable_timing=True, external=True)
        self.end = torch.cuda.Event(enable_timing=True, external=True)
        self.language_start = torch.cuda.Event(enable_timing=True, external=True)
        self.language_marked = False

    def capture(self, call):
        pipe = self.pipeline
        current = torch.cuda.current_stream()
        self.stream.wait_stream(current)
        with torch.cuda.stream(self.stream), torch.cuda.use_mem_pool(self.pool):
            pipe.route_capture = self
            try:
                self.api("graph_start", self.handle)
                self.begin.record(self.stream)
                call()
                self.end.record(self.stream)
                self.api("graph_stop", self.handle)
                self.nodes = self.api.native.finalize_graph(self.handle)
            finally:
                pipe.route_capture = None
        current.wait_stream(self.stream)

    def split(self, name, x, call):
        slot = self.data.slot[name]
        if name in self.calls:
            raise ValueError(f"Duplicate GR00T route slot {name}")
        self.labels.append(name)
        self.calls[name] = {}
        bf = x.to(torch.bfloat16).contiguous()
        self.api("graph_stop", self.handle)
        d = self.data
        children = self.api.native.switch_graph(
            self.handle, bf.data_ptr(), bf.numel(), d.weights.data_ptr(), d.scales.data_ptr(),
            d.bias.data_ptr(), slot, d.picked.data_ptr(), d.forced.data_ptr(),
        )
        for width, child in zip(WIDTHS, children, strict=True):
            self.api("branch_start", self.raw, child)
            self.pipeline.active_width = width
            self.pipeline.trace = []
            try:
                call()
                evidence = self.pipeline.trace
                if not evidence or any(row["bits"] != width for row in evidence):
                    raise ValueError(f"No matching physical {width}-bit weights in {name}")
                self.calls[name][width] = evidence
                self.api("graph_record", d.executed.data_ptr(), slot, width, self.raw)
            finally:
                self.pipeline.trace = None
                self.pipeline.active_width = None
                self.api("branch_end", self.raw)
        self.api("graph_start", self.handle)

    def mark_language(self):
        if self.language_marked:
            raise ValueError("GR00T language stage was marked twice")
        self.language_start.record(self.stream)
        self.language_marked = True

    def replay(self):
        self.api("graph_replay", self.handle, torch.cuda.current_stream().cuda_stream)



class Stages:
    def __init__(self, run, pipeline, calibration):
        self.pipeline = pipeline
        self.data = RoutingData(calibration)
        self.api = ConditionalAPI(run / "build")
        self.stream = torch.cuda.Stream()
        self.graphs = {}
        self.replays = Counter()

    def call(self, label, func):
        if label not in self.graphs:
            pipe = self.pipeline
            outer = torch.cuda.current_stream()
            self.stream.wait_stream(outer)
            with torch.cuda.stream(self.stream):
                saved = pipe.live_actions.clone()
                # Warm library/library-handle paths at the exact capture stream and every physical depth.
                for bits in WIDTHS:
                    pipe.active_width = bits
                    func()
                    pipe.live_actions.copy_(saved)
                pipe.active_width = None
            self.stream.synchronize()
            graph = Capture(self.api, self.data, self.stream, pipe)
            graph.capture(func)
            self.graphs[label] = graph
        self.graphs[label].replay()
        self.replays[label] += 1




    def close(self):
        for graph in self.graphs.values():
            self.api("graph_delete", graph.handle)

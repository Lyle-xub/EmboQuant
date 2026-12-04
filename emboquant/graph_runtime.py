"""Static activation storage, graph capture and persisting L2 windows on Thor."""

import ctypes as C
import math
import operator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import torch

from ._ops import check, ptr, stream
from ._runtime import runtime


_l2_capture = ContextVar("emboquant_l2_capture", default=None)


@contextmanager
def graph_l2_window(hot, byte_budget, *, spread=False):
    """Attach a window to the kernels emitted by one operator during capture."""
    state = _l2_capture.get()
    if state is None or byte_budget <= 0:
        yield
        return
    capture_stream, cap, windows = state
    size = min(hot.nbytes, cap) if spread else min(byte_budget, hot.nbytes, cap)
    if not hot.is_contiguous():
        raise ValueError("the persisting L2 region must be contiguous")
    mark = C.c_void_p()
    check(runtime().ms_l2_mark(capture_stream, C.byref(mark)))
    yield
    check(runtime().ms_l2_set_nodes(capture_stream, mark, ptr(hot), size, min(1.0, byte_budget / size)))
    windows[hot.data_ptr()] = size


def run_plane0_projection(layer, plan, byte_budget, *, total_bytes=None, planes=1):
    """Apply a per-GEMM window to the leading weight planes."""
    if _l2_capture.get() is None or byte_budget <= 0:
        return plan.run()
    from .residual_slice import FeedForwardPlan

    def window(bank):
        hot = bank.planes[:planes]
        limit = byte_budget if not total_bytes else byte_budget * hot.nbytes // total_bytes
        return graph_l2_window(hot, limit, spread=planes > 1)

    if isinstance(plan, FeedForwardPlan):
        with window(layer):
            plan.gate_up.run()
        plan.produce_activation()
        with window(layer.down):
            return plan.down.run()
    with window(layer):
        return plan.run()


def run_with_activation_window(plan):
    """Retain a GEMM's packed activation while independent output tiles consume it."""
    from .residual_slice import FeedForwardPlan

    def run(linear):
        operand = linear.gemm.producer.fp4
        if operand is None:
            return linear.run()
        with graph_l2_window(operand, operand.nbytes):
            return linear.run()

    if isinstance(plan, FeedForwardPlan):
        run(plan.gate_up)
        plan.produce_activation()
        return run(plan.down)
    return run(plan)


class StaticWorkspaceArena:
    """One aligned CUDA allocation, strictly smaller than 64 MiB."""

    def __init__(self, capacity_bytes, *, device="cuda"):
        size = operator.index(capacity_bytes)
        if not 0 <= size < (64 << 20) or torch.device(device).type != "cuda":
            raise ValueError("arena requires a CUDA device and capacity in [0,64 MiB)")
        self.storage = torch.empty(size, device=device, dtype=torch.uint8)
        self.device = self.storage.device
        self.offset = 0

    def empty(self, shape, *, dtype):
        shape = tuple(operator.index(dim) for dim in shape)
        if any(dim < 0 for dim in shape):
            raise ValueError("negative arena dimension")
        size = math.prod(shape) * dtype.itemsize
        offset = (self.offset + 255) // 256 * 256 if size else self.offset
        if offset + size > self.storage.numel():
            raise MemoryError(
                f"workspace request ends at {offset + size} bytes, capacity {self.storage.numel()}"
            )
        if not size:
            return self.storage[:0].view(dtype).view(shape)
        result = self.storage[offset : offset + size].view(dtype).view(shape)
        self.offset = offset + size
        return result

    def mark(self):
        return self.offset

    def rewind(self, mark):
        """Reuse bytes after mark only after every view and graph that uses them retires."""
        if not 0 <= mark <= self.offset:
            raise ValueError("arena mark outside allocated range")
        self.offset = operator.index(mark)


@dataclass(frozen=True)
class GraphStage:
    """Capture a callable. A stage-wide L2 window covers a single stream's chain."""

    call: object
    hot: torch.Tensor | None = None
    hit_ratio: float = 1.0


class FlatGraphRunner:
    """Retain stages and buffers across replay. Opt-in fork/join graphs require
    a static, single-root, single-sink DAG of device work.
    """

    def __init__(self, *, device="cuda", arena=None, persistent_l2_bytes=32 << 20,
                 allow_fork_join=False, per_node_l2=False):
        self.arena = arena
        with torch.cuda.device(device):
            self.device = torch.device("cuda", torch.cuda.current_device())
        if arena is not None and arena.device != self.device:
            raise ValueError("runner and arena devices differ")
        self.persistent_l2_bytes = operator.index(persistent_l2_bytes)
        if not 0 <= self.persistent_l2_bytes <= (32 << 20):
            raise ValueError("L2 request must be in [0,32 MiB]")
        self.reserved_l2_bytes = 0
        self.window_bytes = []
        self.graph = None
        self.node_count = 0
        self.allow_fork_join = allow_fork_join
        self.per_node_l2 = per_node_l2
        self.fork_nodes = self.join_nodes = 0
        self.node_window_bytes = []
        self._stages = ()

    def capture(self, *stages):
        """Prepare inputs and warm lazy kernels first. Capture has no eager warmup side effects."""
        if self.graph is not None or not stages:
            raise ValueError("capture expects a new runner and at least one stage")
        stages = tuple(s if isinstance(s, GraphStage) else GraphStage(s) for s in stages)
        for stage in stages:
            if not callable(stage.call):
                raise TypeError("stage must be callable")
            if stage.hot is not None and (
                stage.hot.device != self.device
                or not stage.hot.is_contiguous()
                or not stage.hot.numel()
                or not 0 < stage.hit_ratio <= 1
            ):
                raise ValueError(
                    "L2 windows require a nonempty contiguous device tensor and ratio in (0,1]"
                )
        with torch.cuda.device(self.device):
            dll = runtime()
            reserved, maximum = C.c_size_t(), C.c_size_t()
            if self.persistent_l2_bytes and (self.per_node_l2 or any(s.hot is not None for s in stages)):
                check(
                    dll.ms_l2_setup(self.persistent_l2_bytes, C.byref(reserved), C.byref(maximum))
                )
            graph = torch.cuda.CUDAGraph(keep_graph=True)
            window = []
            node_windows = {}
            with torch.cuda.graph(graph):
                capture_stream = stream(self.device)
                for stage in stages:
                    size = (
                        min(maximum.value, self.persistent_l2_bytes, stage.hot.nbytes)
                        if reserved.value and stage.hot is not None
                        else 0
                    )
                    mark = C.c_void_p()
                    if size:
                        check(dll.ms_l2_mark(capture_stream, C.byref(mark)))
                    token = None
                    if self.per_node_l2 and reserved.value:
                        token = _l2_capture.set((capture_stream, min(maximum.value, reserved.value),
                                                 node_windows))
                    try:
                        stage.call()
                    finally:
                        if token is not None:
                            _l2_capture.reset(token)
                    if size:
                        check(
                            dll.ms_l2_set_nodes(
                                capture_stream,
                                mark,
                                ptr(stage.hot),
                                size,
                                min(stage.hit_ratio, reserved.value / size),
                            )
                        )
                    window.append(size)
            count = C.c_size_t()
            if self.allow_fork_join:
                forks, joins = C.c_size_t(), C.c_size_t()
                check(dll.ms_graph_topology(graph.raw_cuda_graph(), C.byref(count),
                                            C.byref(forks), C.byref(joins)))
                if not forks.value or not joins.value:
                    raise ValueError("requested a parallel graph but captured no fork and join")
                self.fork_nodes, self.join_nodes = forks.value, joins.value
            else:
                check(dll.ms_flat_graph_nodes(graph.raw_cuda_graph(), C.byref(count)))
            graph.instantiate()
            self.node_count = count.value
        self.graph, self._stages = graph, stages
        self.reserved_l2_bytes, self.window_bytes = reserved.value, window
        self.node_window_bytes = list(node_windows.values())
        return self

    def replay(self):
        if self.graph is None:
            raise RuntimeError("capture the graph before replay")
        with torch.cuda.device(self.device):
            self.graph.replay()


FusedResidualSliceRuntime = FlatGraphRunner

"""Run a deterministic PyTorch model stage with the FlashRT CUDA Graph runtime.

Torch owns its capture allocator pool and graph inputs. FlashRT instantiates the
captured CUDA nodes and launches its own executable on the caller's current
stream. Supply diffusion noise as an input to a stage. Torch random generators
need a replay prologue and are deliberately rejected during this interop capture.
"""
from contextlib import contextmanager, ExitStack
from ctypes import byref, c_size_t, c_void_p
from importlib import import_module
import sys
from unittest.mock import patch
import weakref

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from .cuda_graph import CUDAGraph, _check, _cudart


class _DeterministicStage(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs=kwargs or {}
        if torch.Tag.nondeterministic_seeded in func.tags:
            schema=func._schema
            values={arg.name:(args[i] if i<len(args) else kwargs.get(arg.name,arg.default_value))
                    for i,arg in enumerate(schema.arguments)}
            dropout=(schema.name in ("aten::dropout","aten::native_dropout","aten::dropout_")
                     and (values.get("train") is False or values.get("p")==0))
            attention=("attention" in schema.name and "dropout_p" in values and values["dropout_p"]==0)
            if not (dropout or attention):
                raise RuntimeError(f"Pass the random value as a FlashRT stage input: {func}")
        return func(*args, **kwargs)


def _destroy(handle, device):
    with torch.cuda.device(device):
        _cudart.cudaGraphExecDestroy(handle)


class StageGraph:
    """A CUDA graph with allocator-managed captured tensors and FlashRT replay."""

    def __init__(self, counters=None):
        self._owner=torch.cuda.CUDAGraph(keep_graph=True)
        self._backend=CUDAGraph()
        self._device=None
        self._capture_guard=None
        self._release=None
        self._counters=counters if counters is not None else dict(captures=0,replays=0,nodes=[])

    def capture_begin(self, *args, **kwargs):
        if self._backend.captured:raise RuntimeError("Create a fresh stage for recapture")
        self._device=torch.cuda.current_device()
        self._owner.capture_begin(*args,**kwargs)
        self._capture_guard=_DeterministicStage()
        self._capture_guard.__enter__()

    def capture_end(self):
        if self._capture_guard is None:raise RuntimeError("Capture has not started")
        self._capture_guard.__exit__(None,None,None)
        self._capture_guard=None
        self._owner.capture_end()
        raw=c_void_p(self._owner.raw_cuda_graph())
        nodes=c_size_t()
        _check(_cudart.cudaGraphGetNodes(raw,None,byref(nodes)),"get captured stage nodes")
        if not nodes.value:raise ValueError("Empty device graph")
        _check(_cudart.cudaGraphInstantiate(byref(self._backend._graph_exec),raw,0),"instantiate FlashRT stage")
        self._backend._graph=raw
        self._backend._captured=True
        self._release=weakref.finalize(self,_destroy,self._backend._graph_exec,self._device)
        self._release.atexit=False
        self._counters["captures"]+=1
        self._counters["nodes"].append(nodes.value)

    def replay(self):
        if self._device is None:raise RuntimeError("Replay before capture")
        with torch.cuda.device(self._device):
            stream=c_void_p(torch.cuda.current_stream(self._device).cuda_stream)
            self._backend.replay(stream)
        self._counters["replays"]+=1

    def pool(self):
        return self._owner.pool()

    def reset(self):
        if self._release is not None:self._release()
        self._backend._captured=False
        self._backend._graph=c_void_p()
        self._backend._graph_exec=c_void_p()
        self._owner.reset()


class _Namespace:
    def __init__(self, base, **extra):
        self._base=base
        self.__dict__.update(extra)

    def __getattr__(self, name):
        return getattr(self._base,name)


@contextmanager
def use_flashrt_graphs(model=None, modules=()):
    """Use StageGraph in named model adapters without changing global torch.

    A model-specific adapter may also construct StageGraph directly. The
    context only replaces module-local references to torch for existing stage
    capture implementations. Callers own the serial lifetime of those adapters.
    """
    names=set(modules)
    if model is not None or not names:names.add("graphs")
    if model=="cogact":names.add("cogact_vlm_graph")
    counters=dict(captures=0,replays=0,nodes=[],executor="flash_rt.core.cuda_graph.CUDAGraph.replay")
    view=_Namespace(torch,cuda=_Namespace(torch.cuda,CUDAGraph=lambda:StageGraph(counters)))
    with ExitStack() as scope:
        for name in sorted(names):
            mod=sys.modules.get(name) or import_module(name)
            if getattr(mod,"torch",None) is not torch:raise ValueError(f"Expected torch stage adapter in {name}")
            scope.enter_context(patch.object(mod,"torch",view))
        yield counters

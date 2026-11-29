"""Capture and verify native PyTorch queries with no FlashRT runtime."""

import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np
import torch


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(path)


def no_flashrt():
    names = [n for n in sys.modules if n.startswith(("flash_rt", "flashrt"))]
    libs = [line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
            if "/" in line and Path(line.split()[-1]).name.startswith(("libflashrt", "flash_rt_kernels"))]
    if names or libs:
        raise RuntimeError(("FlashRT in the native control", names, libs))


def quiet_gpu():
    raw = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True
    )
    peers = [p for p in raw.splitlines() if p.strip().isdigit() and int(p.strip()) != os.getpid()]
    if peers:
        raise RuntimeError(f"GPU is shared with active processes: {peers}")


def map_tree(fn, value):
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return fn(value)
    if isinstance(value, tuple):
        return tuple(map_tree(fn, each) for each in value)
    if isinstance(value, dict):
        return {key: map_tree(fn, each) for key, each in value.items()}
    raise TypeError(type(value))


def signature(value):
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return tuple(value.shape), value.dtype, value.device
    if isinstance(value, tuple):
        return tuple(signature(x) for x in value)
    if isinstance(value, dict):
        return tuple((k, signature(x)) for k, x in sorted(value.items()))
    raise TypeError(type(value))


def copy_tree(dst, src):
    if dst is None and src is None:
        return
    if isinstance(dst, torch.Tensor):
        dst.copy_(src)
    elif isinstance(dst, tuple):
        for out, value in zip(dst, src, strict=True):
            copy_tree(out, value)
    elif isinstance(dst, dict):
        for key in dst:
            copy_tree(dst[key], src[key])
    else:
        raise TypeError(type(dst))


class Captured:
    def __init__(self, function, inputs):
        self.static = map_tree(torch.clone, inputs)
        self.key = signature(inputs)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                function(*self.static)
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        source_error = ""
        try:
            with torch.cuda.graph(self.graph, stream=side):
                try:
                    self.output = function(*self.static)
                except Exception:
                    source_error = traceback.format_exc()
                    raise
        except Exception as exc:
            raise RuntimeError(f"First failure in capture:\n{source_error}\nFinalization:\n{traceback.format_exc()}") from exc

    def stage(self, inputs):
        if self.key != signature(inputs):
            raise ValueError("Input geometry differs from the recorded Graph")
        copy_tree(self.static, inputs)

    def __call__(self, inputs):
        self.stage(inputs)
        self.graph.replay()
        return self.output


def timing(function):
    torch.cuda.synchronize()
    begin = time.perf_counter_ns()
    value = function()
    torch.cuda.synchronize()
    return (time.perf_counter_ns()-begin)/1e6, value


def quantiles(samples):
    return dict(p50=float(np.percentile(samples,50)),p95=float(np.percentile(samples,95)),n=len(samples))


def trace(graph):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA]) as profile:
        graph.replay()
        torch.cuda.synchronize()
    cuda = [x.name for x in profile.events() if x.device_type == torch.autograd.DeviceType.CUDA]
    stock = sorted(set(name for name in cuda if "humming" in name.lower()))
    if not stock or any("flashrt" in name.lower() for name in cuda):
        raise ValueError("Graph did not produce an unambiguous stock Humming CUDA trace")
    return dict(cuda_events=len(cuda),humming_events=sum("humming" in n.lower() for n in cuda),
                humming_symbols=stock)

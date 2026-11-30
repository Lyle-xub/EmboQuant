"""Load typed bindings to the selected RTX 5090 π0.5 libraries."""

from functools import lru_cache
import os
from pathlib import Path
import weakref

from qmq_bindings import extension


def library(group, path):
    library_path = str(Path(path).resolve(strict=True))
    return extension("_qmq_rtx_pi05", "rtx_pi05.cpp", (library_path,), ("QMQ_RTX_PI05_" + group.upper(),))


@lru_cache(maxsize=1)
def cudart():
    toolkit = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
    for directory in (toolkit / "lib64", toolkit / "lib", toolkit / "targets/x86_64-linux/lib"):
        if (path := directory / "libcudart.so").is_file():
            return library("cudart", path)
    return extension("_qmq_rtx_pi05", "rtx_pi05.cpp", ("-lcudart",), ("QMQ_RTX_PI05_CUDART",))


def address(value):
    return getattr(value, "value", value)


def check(status, operation):
    if status:
        raise RuntimeError(f"CUDA error {status}: {operation}")


class CudaGraph:
    def __init__(self):
        self.api = cudart()
        self.executable = None
        self.nodes = 0

    @property
    def captured(self):
        return self.executable is not None

    def begin_capture(self, stream):
        check(self.api.begin_capture(address(stream), 2), "Begin CUDA Graph capture")

    def end_capture(self, stream):
        self.executable, self.nodes = self.api.finish_capture(address(stream))
        self._release = weakref.finalize(self, self.api.destroy, self.executable)

    def replay(self, stream):
        if not self.captured:
            raise RuntimeError("No graph captured")
        check(self.api.launch(self.executable, address(stream)), "Launch CUDA Graph")


class ConditionalBackend:
    def __init__(self, path):
        library_path = str(Path(path).resolve(strict=True))
        self.lib = extension("_qmq_rtx_pi05_router", "rtx_pi05_router.cpp", (library_path,))

    def __call__(self, name, *args):
        status = getattr(self.lib, name)(*args)
        if status:
            raise RuntimeError(f"{name}: CUDA error {status}: {self.lib.cuda_error(status)}")


class ConditionalGraph:
    def __init__(self, api, stream, observations, thresholds, desired, actual, forced):
        self.api, self.stream = api, address(stream)
        self.handle = api.lib.create(self.stream)
        self.observations, self.thresholds = observations, thresholds
        self.desired, self.actual, self.forced = desired, actual, forced
        self.nodes = 0

    def start(self):
        self.api("ir_start", self.handle)

    def stop(self):
        self.api("ir_stop", self.handle)

    def split(self, pointer, size, slot):
        self.stop()
        return self.api.lib.split(self.handle, pointer, size, self.observations.data_ptr(), slot,
                                  self.thresholds.data_ptr(), self.desired.data_ptr(), self.forced.data_ptr())

    def start_branch(self, graph):
        self.api("ir_branch_start", self.stream, graph)

    def stop_branch(self, slot, bits):
        self.api("ir_record", self.actual.data_ptr(), slot, bits, self.stream)
        self.api("ir_branch_stop", self.stream)

    def instantiate(self):
        self.stop()
        self.nodes = self.api.lib.instantiate(self.handle)

    def replay(self, stream):
        if address(stream) != self.stream:
            raise ValueError("CUDA Graph replay requires its capture stream")
        self.api("ir_replay", self.handle)

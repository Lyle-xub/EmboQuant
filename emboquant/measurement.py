"""Wall-clock distributions and per-process GPU memory measurements."""

import ctypes as C
import os
import threading


class _ProcessInfo(C.Structure):
    # nvml.h uses the same MIG-aware struct for the v2 and v3 entry points.
    # On aarch64 this has 24-byte stride and usedGpuMemory is at offset 8.
    _fields_ = [("pid", C.c_uint), ("usedGpuMemory", C.c_ulonglong),
                ("gpuInstanceId", C.c_uint), ("computeInstanceId", C.c_uint)]


class _CTypesNVML:
    _INSUFFICIENT_SIZE = 7
    _UNSUPPORTED = (3, 13)

    def __init__(self):
        self._lib = C.CDLL("libnvidia-ml.so.1")
        self._init = self._function("nvmlInit_v2")
        self._shutdown = self._function("nvmlShutdown")
        self._handle = self._function("nvmlDeviceGetHandleByIndex_v2", C.c_uint, C.POINTER(C.c_void_p))
        self._processes = []
        for version in (3, 2):
            try:
                self._processes.append(self._function(f"nvmlDeviceGetComputeRunningProcesses_v{version}",
                                                     C.c_void_p, C.POINTER(C.c_uint), C.POINTER(_ProcessInfo)))
            except AttributeError:
                continue
        if not self._processes:
            raise RuntimeError("NVML does not export a supported compute process query")

    def _function(self, name, *args):
        fn = getattr(self._lib, name)
        fn.argtypes = args
        fn.restype = C.c_int
        return fn

    @staticmethod
    def _check(status, call):
        if status:
            raise RuntimeError(f"{call} failed with NVML error {status}")

    def nvmlInit(self):
        self._check(self._init(), "nvmlInit_v2")

    def nvmlShutdown(self):
        self._check(self._shutdown(), "nvmlShutdown")

    def nvmlDeviceGetHandleByIndex(self, index):
        handle = C.c_void_p()
        self._check(self._handle(index, C.byref(handle)), "nvmlDeviceGetHandleByIndex_v2")
        return handle

    def nvmlDeviceGetComputeRunningProcesses(self, handle):
        for query in self._processes:
            count, rows = C.c_uint(), None
            while True:
                status = query(handle, C.byref(count), rows)
                if status in self._UNSUPPORTED:
                    break
                if status != self._INSUFFICIENT_SIZE:
                    self._check(status, "nvmlDeviceGetComputeRunningProcesses")
                    return [] if rows is None else rows[:count.value]
                count.value = count.value * 2 + 5  # New contexts can appear between calls.
                rows = (_ProcessInfo * count.value)()
        self._check(status, "nvmlDeviceGetComputeRunningProcesses")


class NVMLSampler:
    """Track this process on device 0, including the zero-context interval before load."""

    def __init__(self):
        try:
            import pynvml as nv
        except ModuleNotFoundError as error:
            if error.name != "pynvml":
                raise
            nv = _CTypesNVML()

        self.nv = nv
        nv.nvmlInit()
        try:
            self.handle = nv.nvmlDeviceGetHandleByIndex(0)
        except BaseException:
            nv.nvmlShutdown()
            raise
        self.pid = os.getpid()
        self.peak = self.total_peak = self.samples = 0
        self.observed_context = False
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.error = None
        self.thread = threading.Thread(target=self._poll, daemon=True)

    def sample(self):
        with self.lock:
            rows = self.nv.nvmlDeviceGetComputeRunningProcesses(self.handle)
            value = next((p.usedGpuMemory for p in rows if p.pid == self.pid), 0)
            if value is None or value < 0 or value >= 1 << 60:
                raise RuntimeError(f"unavailable NVML process accounting for {self.pid}")
            self.observed_context |= value > 0
            self.samples += 1
            self.peak = max(value, self.peak)
            self.total_peak = max(value, self.total_peak)
            return int(value)

    def _poll(self):
        try:
            while not self.stop.wait(.025):
                self.sample()
        except Exception as exc:
            self.error = exc

    def reset(self):
        with self.lock:
            self.peak = 0
        self.sample()

    def __enter__(self):
        try:
            self.initial = self.sample()
            self.thread.start()
        except BaseException:
            self.nv.nvmlShutdown()
            raise
        return self

    def __exit__(self, kind, value, tb):
        self.stop.set()
        self.thread.join()
        self.nv.nvmlShutdown()
        if self.error is not None and kind is None:
            raise RuntimeError("NVML polling failed") from self.error


def distribution(values):
    import numpy as np
    p10, p50, p90 = np.percentile(values, [10, 50, 90])
    return dict(p10=float(p10), p50=float(p50), p90=float(p90), mean=float(np.mean(values)))


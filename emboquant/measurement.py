"""Wall-clock distributions and per-process GPU memory measurements."""

import os
import threading


class NVMLSampler:
    """Track this process on device 0, including the zero-context interval before load."""

    def __init__(self):
        import pynvml as nv

        self.nv = nv
        nv.nvmlInit()
        self.handle = nv.nvmlDeviceGetHandleByIndex(0)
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
        self.initial = self.sample()
        self.thread.start()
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


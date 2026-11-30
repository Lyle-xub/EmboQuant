"""Physical residual reuse with a verified source width and query continuity."""

from pathlib import Path
import subprocess


CORE = Path(__file__).resolve().parent
RESIDUAL_ENV = "QMQ_THOR_D1_LIBRARY"


def prepare_residual_library(assets, work, arm, *, source=None):
    if arm not in ("D1", "D2"):
        raise ValueError(f"Unknown Thor denoising arm {arm!r}")
    if arm == "D2":
        return {}
    path = assets.path("residual_native", required=False)
    if path is None:
        compiler = assets.path("nvcc", required=False) or assets.build_env().get("NVCC", "nvcc")
        include = CORE.parent / "Thor/pi05-43ms/kernels"
        path = work / "residual.so"
        subprocess.run(
            [str(compiler), "-O3", "-std=c++17", "-arch=sm_110a", "-rdc=true", "-shared",
             "-Xcompiler=-fPIC", f"-I{include}", f"-I{CORE / 'kernels'}",
             str(source or CORE / "kernels/thor_residual.cu"), "-o", str(path)],
            env=assets.build_env(), check=True,
        )
    if not path.is_file():
        raise FileNotFoundError(path)
    return {RESIDUAL_ENV: str(path)}


class QueryGate:
    def __init__(self, views, stride):
        self.views, self.stride = views, stride
        self.previous = None
        self.distance = None

    def observe(self, query):
        import numpy as np

        self.distance = None
        if query is None:
            self.previous = None
            return False
        h, w = self.stride
        pixels = np.concatenate([
            getattr(query, name)[::h, ::w, :3].ravel() for name in self.views
        ]).astype(np.float32) / 255.0
        sequence = (query.sequence, query.frame, query.instruction)
        if (self.previous is not None and not query.sequence_start
                and (query.sequence, query.frame - 1, query.instruction) == self.previous[0]):
            self.distance = [float(np.abs(pixels - self.previous[1]).mean()),
                             float(np.abs(query.state - self.previous[2]).max())]
        self.previous = (sequence, pixels, query.state.copy())
        return self.distance is not None and self.distance[0] <= 0.10 and self.distance[1] <= 0.35


class FP16Residual:
    def __init__(self, library, *, steps, cross_steps, elements, gate, signatures=None):
        import torch
        from bindings.qmq_bindings import extension

        if elements <= 0 or elements % 2 or not 0 < cross_steps <= steps:
            raise ValueError("Unsupported FP16 residual geometry")
        if signatures is not None and len(signatures) != steps:
            raise ValueError("Expected one signature per action step")
        self.ops = extension("_qmq_thor_residual", "thor_residual.cpp", (str(library),))
        self.steps, self.cross_steps, self.elements = steps, cross_steps, elements
        self.gate, self.signatures = gate, signatures
        self.state = torch.zeros(2 * steps + cross_steps + 2, dtype=torch.int32, device="cuda")
        self.saved = torch.zeros((steps, elements), dtype=torch.float16, device="cuda")
        self.prior = torch.empty_like(self.saved[:cross_steps])
        self.before = torch.empty_like(self.saved[0])

    @staticmethod
    def check(status, operation):
        if status:
            raise RuntimeError(f"Thor residual {operation} failed with CUDA status {status}")

    def begin(self, query=None, *, enabled=True):
        import torch

        eligible = self.gate.observe(query)
        self.prior.copy_(self.saved[:self.cross_steps])
        self.check(self.ops.begin(self.state.data_ptr(), self.steps, self.cross_steps, enabled,
                                  eligible, torch.cuda.current_stream().cuda_stream), "begin query")

    def same_signature(self, step):
        return step > 0 and (self.signatures is None or self.signatures[step] == self.signatures[step - 1])

    def capture(self, stream, step, width, hidden, compute):
        parent, join, child = self.ops.split(stream, self.state.data_ptr(), step, width, self.steps,
                                             self.cross_steps, self.same_signature(step))
        self.check(self.ops.snapshot(stream, hidden, self.before.data_ptr(), self.elements), "snapshot")
        compute()
        kind = self.state[self.steps + self.cross_steps + step].data_ptr()
        self.check(self.ops.finish(
            stream, parent, join, child, kind, hidden, self.before.data_ptr(), self.saved[step].data_ptr(),
            self.prior[min(step, self.cross_steps - 1)].data_ptr(), self.saved[max(0, step - 1)].data_ptr(),
            self.elements // 2,
        ), "publish or apply")

    def receipt(self, picked):
        state = self.state.cpu().tolist()
        fresh = state[:self.steps]
        prior = state[self.steps:self.steps + self.cross_steps]
        kinds = state[self.steps + self.cross_steps:-2]
        adjacent_enabled, cross_enabled = state[-2:]
        for step, (kind, width) in enumerate(zip(kinds, picked[-self.steps:], strict=True)):
            cross = cross_enabled and step < self.cross_steps and prior[step] == width
            adjacent = adjacent_enabled and self.same_signature(step) and fresh[step - 1] == width
            if kind != (1 if cross else 2 if adjacent else 0) or fresh[step] != (0 if kind else width):
                raise ValueError(f"Invalid Thor residual provenance for step {step}: {state}")
        return dict(kinds=kinds, fresh_widths=fresh, prior_widths=prior, distance=self.gate.distance)

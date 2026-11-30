"""Load the linked QMQ projection router for RTX model schedules."""

from pathlib import Path


class PortGraphBackend:
    """Compiled bindings for the QG128 four-way conditional graph."""

    def __init__(self, library, *, dispatch, depth=False, timer=False):
        from qmq_bindings import router

        self.library = Path(library).resolve(strict=True)
        features = []
        if dispatch != "switch":
            features.append(dispatch.replace("-", "_"))
        if depth:
            features.append("depth")
        if timer:
            features.append("timer")
        self.native = router(self.library, tuple(features))

    def __call__(self, name, *args):
        status = getattr(self.native, name)(*args)
        if status:
            raise RuntimeError(f"{name}: CUDA error {status}: {self.native.cuda_error(status)}")

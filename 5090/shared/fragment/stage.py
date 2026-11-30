"""Install the QMQ RTX 5090 Fragment runtime into an isolated experiment run."""

import importlib.util
from pathlib import Path
import shutil


HERE = Path(__file__).resolve().parent


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare(*, model, run, source, env):
    if model != "pi05":
        _load("stage_native").prepare_native(model=model, run=run, source=source, env=env)
        return

    for name in ("qmq_fragment.py", "pi05_qmq_fragment.py", "pi05_direct_a16.py", "pi05-image-route.json"):
        shutil.copyfile(HERE / name, source / name)
    env["PI05_HISTORICAL_AUDIT"] = str(source / "pi05-image-route.json")
    env["QMQ_BACKEND"] = "fragment"

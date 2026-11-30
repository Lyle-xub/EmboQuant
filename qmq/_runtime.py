"""Start a persistent QMQ session in the selected model environment."""

import importlib
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
from tempfile import mkdtemp
from threading import Lock

from ._wire import pack, unpack


ROOT = Path(__file__).resolve().parents[1]
WORKER = Path(__file__).with_name("_worker.py")
MODELS = {"pi05": "pi05", "groot_n17": "groot", "cogact": "cogact", "cogact_libero": "cogact-libero"}
HARDWARE = {"rtx_sm120": "5090", "thor": "Thor"}
VIEWS = {"pi05": 2, "groot_n17": 2, "cogact": 1, "cogact_libero": 1}


class Model:
    """A loaded model. The worker owns its CUDA context and graph for the session lifetime."""

    def __init__(self, command, env, work):
        self._work = work
        self._lock = Lock()
        self._log = (work / "session.log").open("wb")
        try:
            self._process = subprocess.Popen(command, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                             stderr=self._log)
        finally:
            self._log.close()
        try:
            ready = self._receive()
            if ready != "ready":
                raise RuntimeError(f"Unexpected QMQ startup response. See {work / 'session.log'}")
        except BaseException:
            self.close()
            raise

    def _receive(self):
        try:
            success, result = pickle.load(self._process.stdout)
        except (EOFError, pickle.UnpicklingError) as error:
            raise RuntimeError(f"The QMQ worker stopped. See {self._work / 'session.log'}") from error
        if not success:
            raise RuntimeError(f"{result}. See {self._work / 'session.log'}")
        return unpack(result)

    def _call(self, operation, *args, **kwargs):
        with self._lock:
            if self._process.stdin.closed or self._process.poll() is not None:
                raise RuntimeError("The QMQ model session is closed")
            request = pickle.dumps((operation, pack(args), pack(kwargs)), protocol=5)
            self._process.stdin.write(request)
            self._process.stdin.flush()
            return self._receive()

    def set_prompt(self, *args, **kwargs):
        return self._call("set_prompt", *args, **kwargs)

    def infer(self, *args, **kwargs):
        return self._call("infer", *args, **kwargs)

    def predict(self, *args, **kwargs):
        return self._call("predict", *args, **kwargs)

    def close(self):
        with self._lock:
            if self._process.stdin.closed:
                return
            try:
                # End-of-file tells the worker to release the model and any GPU lock.
                self._process.stdin.close()
                self._process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()
            finally:
                self._process.stdout.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def _assets_path(assets, platform, model):
    configured = assets or os.environ.get("QMQ_ASSETS")
    if configured:
        return Path(configured).expanduser().resolve(strict=True)
    suffix = "sh" if platform == "5090" else "json"
    config = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    default = config / "qmq" / platform.lower() / f"{model}.{suffix}"
    if not default.is_file():
        raise FileNotFoundError(f"Set QMQ_ASSETS or pass assets= to load_model. Default asset profile: {default}")
    return default.resolve()


def _rtx(work, assets, model, backend):
    restore = importlib.import_module("5090.shared.restore_layout").restore
    driver = importlib.import_module("5090.shared.original.run")
    bundle = restore(work / "runtime")
    settings = {"QMQ_ENV_FILE": str(assets), "QMQ_KERNEL_ROOT": str(bundle / "Kernal"),
                "QMQ_STAGE_ONLY": "0", "QMQ_SESSION_WORKER": str(WORKER),
                "QMQ_SESSION_SPEC": str(work / "session.json")}
    environment = driver.load_environment(settings, runtime=bundle / "5090/original/runtime")
    if model == "cogact-libero":
        return ["bash", str(bundle / "5090/cogact-libero/run.sh"), "hybrid", str(work / "policy")], environment, work / "policy"
    fragment = bundle / "5090/fragment/stage.py" if backend == "fragment" else None
    prepare = driver.launch_extension(fragment)
    run, entries = driver.stage(work / "staged", [model], "session", prepare, "live", environment,
                                runtime=bundle / "5090/original/runtime", helper=bundle / "5090/original")
    _, command, env = entries[0]
    return command, env, run


def _thor(work, assets_path, model):
    models = {"groot": "groot-51ms", "pi05": "pi05-43ms", "cogact": "cogact-82ms"}
    if model not in models:
        raise ValueError(f"{model} is an RTX-only QMQ configuration")
    runner = importlib.import_module(f"Thor.{models[model]}.replay")
    assets = runner.Assets.load(assets_path)
    runtime = work / "policy"
    runtime.mkdir()
    loader, env = runner.prepare_session(assets, runtime)
    command, env = assets.python_command(WORKER, (work / "session.json", loader), env)
    return command, env, runtime


def load_model(checkpoint, *, framework="torch", config, hardware, num_views=None, embodiment_tag=None,
               assets=None, backend=None, work_dir=None):
    """Load the QMQ D2 policy. Supply a platform asset profile through assets or QMQ_ASSETS."""
    if framework != "torch":
        raise ValueError("QMQ supports framework='torch'")
    if config not in MODELS or hardware not in HARDWARE:
        raise ValueError(f"Unknown QMQ model or hardware: {config!r}, {hardware!r}")
    if num_views is None:
        num_views = VIEWS[config]
    if num_views != VIEWS[config]:
        raise ValueError(f"{config} requires {VIEWS[config]} camera views")
    if embodiment_tag is not None and config != "groot_n17":
        raise ValueError("embodiment_tag applies to GR00T N1.7")
    platform, model = HARDWARE[hardware], MODELS[config]
    choices = ("fragment", "nvfp4") if platform == "5090" and model != "cogact-libero" else ("native",)
    backend = backend or choices[0]
    if backend not in choices:
        raise ValueError(f"Expected backend in {choices} for {config} on {hardware}")
    checkpoint = Path(checkpoint).expanduser().resolve(strict=True)
    profile = _assets_path(assets, platform, model)
    parent = Path(work_dir or os.environ.get("QMQ_WORK_DIR") or profile.parent).expanduser().resolve()
    parent.mkdir(parents=True, exist_ok=True)
    work = Path(mkdtemp(prefix="qmq-session-", dir=parent))
    command, environment, run = (_rtx(work, profile, model, backend) if platform == "5090"
                                 else _thor(work, profile, model))
    spec = dict(checkpoint=str(checkpoint), assets=str(profile), work_dir=str(work), run=str(run),
                config=config, hardware=hardware, backend=backend, num_views=num_views,
                embodiment_tag=embodiment_tag, arm="D2")
    (work / "session.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    return Model(command, environment, work)

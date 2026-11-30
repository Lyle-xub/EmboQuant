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

from Kernal.workspace import Assets

from ._presets import HARDWARE, MODELS, VIEWS, resolve
from ._wire import pack, unpack


ROOT = Path(__file__).resolve().parents[1]
WORKER = Path(__file__).with_name("_worker.py")
THOR_RUNNERS = {"groot": "groot-51ms", "pi05": "pi05-43ms", "cogact": "cogact-82ms"}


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


def assets_path(assets, platform):
    configured = assets or os.environ.get("QMQ_ASSETS")
    if configured:
        path = Path(configured).expanduser().resolve(strict=True)
        if path.suffix.lower() != ".json":
            raise ValueError("QMQ assets must be a JSON file")
        return path
    config = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    default = config / "qmq" / f"{platform}.json"
    if not default.is_file():
        raise FileNotFoundError(f"Set QMQ_ASSETS or pass assets= to load_model. Default asset profile: {default}")
    return default.resolve()


def _rtx(work, assets, model, preset, checkpoint):
    if preset.arm in ("A", "B") and "native_reference" in assets.values:
        assets = assets.section("native_reference")
    driver = importlib.import_module("5090.shared.original.run")
    settings = {**driver.model_environment(assets, preset.arm, checkpoint),
                "QMQ_STAGE_ONLY": "0", "QMQ_SESSION_WORKER": str(WORKER),
                "QMQ_SESSION_SPEC": str(work / "session.json")}
    if preset.arm in ("A", "B"):
        baseline = importlib.import_module("5090.shared.baseline")
        return baseline.prepare_session(model, preset.arm, work, {**os.environ, **settings})
    restore = importlib.import_module("5090.shared.restore_layout").restore
    bundle = restore(work / "runtime")
    settings["QMQ_KERNEL_ROOT"] = str(bundle / "Kernal")
    settings["QMQ_ONLY_ARM"] = preset.arm
    environment = driver.load_environment(settings, runtime=bundle / "5090/original/runtime")
    fragment = bundle / "5090/fragment/stage.py" if preset.backend == "fragment" else None
    prepare = driver.launch_extension(fragment)
    routing = "live" if preset.arm == "D2" else "archived"
    run, entries = driver.stage(work / "staged", [model], "session", prepare, routing, environment,
                                runtime=bundle / "5090/original/runtime", helper=bundle / "5090/original")
    _, command, env = entries[0]
    return command, env, run


def _thor(work, assets, model, preset):
    runner = importlib.import_module(f"Thor.{THOR_RUNNERS[model]}.replay")
    runtime = work / "policy"
    runtime.mkdir()
    loader, env = runner.prepare_session(assets, runtime, arm=preset.arm)
    command, env = assets.python_command(WORKER, (work / "session.json", loader), env)
    return command, env, runtime


def _reference(work, assets, config, hardware, preset):
    if preset.arm == "C":
        profile = assets.section("flashrt_reference")
        from Thor.reference.flashrt16 import prepare_session

        loader, env = prepare_session(profile, config, hardware)
    else:
        profile = assets.section("native_reference")
        from Thor.reference.replay import prepare_session

        loader, env = prepare_session(profile, config, preset.arm)
    command, env = profile.python_command(WORKER, (work / "session.json", loader), env)
    return command, env, work


def load_model(checkpoint=None, *, config, hardware, mode=None, framework="torch", num_views=None,
               embodiment_tag=None, assets=None, work_dir=None):
    """Load one comparison mode using the platform's JSON assets."""
    if framework != "torch":
        raise ValueError("QMQ supports framework='torch'")
    preset = resolve(config, hardware, mode)
    if num_views is None:
        num_views = VIEWS[config]
    if num_views != VIEWS[config]:
        raise ValueError(f"{config} requires {VIEWS[config]} camera views")
    if embodiment_tag is not None and config != "groot_n17":
        raise ValueError("embodiment_tag applies to GR00T N1.7")
    platform, model = HARDWARE[hardware], MODELS[config]
    profile = assets_path(assets, platform)
    selected = Assets.load(profile, model=config)
    reference = ("flashrt_reference" if preset.arm == "C" else
                 "native_reference" if preset.arm in ("A", "B") and platform == "thor" else None)
    if checkpoint is not None:
        checkpoint = Path(checkpoint).expanduser().resolve(strict=True)
    else:
        section = reference or ("native_reference" if preset.arm in ("A", "B") else None)
        source = selected.section(section) if section in selected.values else selected
        checkpoint = source.path("checkpoint", required=False) or selected.path("checkpoint")
    parent = Path(work_dir or os.environ.get("QMQ_WORK_DIR") or profile.parent / "sessions").expanduser().resolve()
    parent.mkdir(parents=True, exist_ok=True)
    work = Path(mkdtemp(prefix="qmq-session-", dir=parent))
    if reference:
        command, environment, run = _reference(work, selected, config, hardware, preset)
    elif platform == "5090":
        command, environment, run = _rtx(work, selected, model, preset, checkpoint)
    else:
        command, environment, run = _thor(work, selected, model, preset)
    spec = dict(checkpoint=str(checkpoint), assets=str(profile), work_dir=str(work), run=str(run),
                config=config, hardware=hardware, backend=preset.backend, num_views=num_views,
                embodiment_tag=embodiment_tag, arm=preset.arm, mode=preset.name)
    (work / "session.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    return Model(command, environment, work)

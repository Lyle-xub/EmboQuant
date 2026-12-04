"""Resolve a QMQ-compatible external asset profile and its launch environment."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
import threading


_MODEL_NAMES = {"pi05": ("pi05",), "groot_n17": ("groot_n17", "groot"),
                "groot": ("groot", "groot_n17"), "cogact": ("cogact",),
                "smolvla": ("smolvla", "smovla"), "smovla": ("smovla", "smolvla")}
_LOCK_HELD = "EMBOQUANT_LOCK_HELD"
_LOCAL_LOCKS = {}
_LOCK_MUTEX = threading.Lock()


def resolve_assets_path(assets=None, hardware="thor", *, required=False):
    if not hardware or Path(hardware).name != hardware or hardware in (".", ".."):
        raise ValueError(f"Invalid platform {hardware!r}")
    explicit = assets or os.environ.get("EMBOQUANT_ASSETS")
    if explicit:
        return Path(explicit).expanduser().resolve(strict=True)
    config_home = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    current = config_home / "emboquant" / f"{hardware}.json"
    legacy = config_home / "qmq" / f"{hardware}.json"
    for candidate in (current, legacy):
        if candidate.is_file():
            return candidate.resolve()
    if required:
        raise FileNotFoundError(f"Set --assets or EMBOQUANT_ASSETS, or create {current}")
    return None


class Assets:
    """Resolve relative paths from the declaring profile and preserve venv entry points."""

    def __init__(self, file, values, *, model=None, inherited_env=None):
        self.file = Path(file) if file is not None else None
        self.values = values
        self.model = model
        self.inherited_env = inherited_env or {}

    @classmethod
    def empty(cls, model=None):
        """Create a profile with no configured paths or GPU lock."""
        return cls(None, {}, model=model)

    @classmethod
    def load(cls, file, model=None, *, require_model=True):
        file = Path(file).expanduser().resolve(strict=True)
        data = json.loads(file.read_text())
        if not isinstance(data, dict):
            raise ValueError("The assets file must contain a JSON object")
        model = model or os.environ.get("EMBOQUANT_ASSET_MODEL")
        if "models" not in data:
            return cls(file, data, model=model)
        models = data["models"]
        if not isinstance(models, dict):
            raise ValueError("'models' must be an object")
        aliases = _MODEL_NAMES.get(model, (model,))
        selected = next((models[name] for name in aliases if name in models), None)
        if selected is None and not require_model:
            selected = {}
        if not isinstance(selected, dict):
            raise ValueError(f"The assets file needs a models.{model} object")
        shared = {key: value for key, value in data.items() if key not in ("models", "env") and (
            selected or key == "gpu_lock"
        )}
        return cls(file, {**shared, **selected}, model=model, inherited_env=cls._environment(data))

    @staticmethod
    def _environment(values):
        env = values.get("env", {})
        if not isinstance(env, dict) or any(not isinstance(value, str) for value in env.values()):
            raise ValueError("'env' must be an object of string values")
        return env

    def environment(self):
        env = {**self.inherited_env, **self._environment(self.values)}
        if self.model:
            env["EMBOQUANT_ASSET_MODEL"] = self.model
        return env

    def section(self, name):
        values = self.values.get(name)
        if not isinstance(values, dict):
            raise ValueError(f"The assets file needs a '{name}' object")
        defaults = {key: self.values[key] for key in ("checkpoint", "python", "launcher", "gpu_lock",
                    "request_manifest", "python_paths") if key in self.values}
        return type(self)(self.file, {**defaults, **values}, model=self.model, inherited_env=self.environment())

    def _resolve(self, value, *, preserve_symlinks=False):
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Asset paths must be nonempty strings")
        directory = self.file.parent if self.file is not None else Path.cwd()
        path = directory / Path(value).expanduser()
        if preserve_symlinks:
            return Path(os.path.abspath(path))
        return path.resolve(strict=True)

    def path(self, key, *, required=True):
        if key in self.values:
            return self._resolve(self.values[key], preserve_symlinks=key == "python")
        if required:
            raise ValueError(f"Set '{key}' in the assets file")
        return None

    def paths(self, key):
        values = self.values.get(key, [])
        if not isinstance(values, list):
            raise ValueError(f"'{key}' must be an array of paths")
        return [self._resolve(value) for value in values]

    def lock_path(self):
        value = self.values.get("gpu_lock")
        if value is not None:
            return self._resolve(value, preserve_symlinks=True)
        return None

    @contextmanager
    def stage_for_launch(self):
        if not self.values.get("launcher"):
            yield self.file
            return
        from .launch import ROOT, stage_profile

        with stage_profile(self.file, ROOT / "build" / "tmp") as staged:
            yield staged

    @contextmanager
    def gpu_guard(self):
        lock = self.lock_path()
        if lock is None or os.environ.get(_LOCK_HELD) == str(lock):
            yield
            return
        import fcntl

        with _LOCK_MUTEX:
            entry = _LOCAL_LOCKS.get(lock)
            if entry is None:
                handle = lock.open("rb")
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX)
                except BaseException:
                    handle.close()
                    raise
                entry = [handle, 0]
                _LOCAL_LOCKS[lock] = entry
            entry[1] += 1
        try:
            yield
        finally:
            with _LOCK_MUTEX:
                entry[1] -= 1
                if not entry[1]:
                    entry[0].close()
                    del _LOCAL_LOCKS[lock]

    def python_command(self, script, args=(), env=None, *, guard_gpu=True):
        launcher = self.values.get("launcher")
        python = self.path("python", required=False) or ("python3" if launcher else sys.executable)
        command = [str(python), "-B", "-u", str(script), *map(str, args)]
        environment = {**self.environment(), **(env or {})}
        lock = self.lock_path()
        if guard_gpu and lock is not None:
            environment[_LOCK_HELD] = str(lock)
        for key in ("EMBOQUANT_LIBRARY",):
            if key in os.environ:
                environment.setdefault(key, os.environ[key])
        if launcher is not None:
            if not isinstance(launcher, list) or not launcher or not all(isinstance(a, str) for a in launcher):
                raise ValueError("'launcher' must contain an executable path and optional arguments")
            command = [str(self._resolve(launcher[0])), *launcher[1:],
                       "env", *(f"{key}={value}" for key, value in environment.items()), *command]
        if guard_gpu and lock is not None and os.environ.get(_LOCK_HELD) != str(lock):
            # Hold the lock in the foreground on the host. Container launchers may
            # close inherited file descriptors or use a separate PID namespace.
            command = ["flock", "--exclusive", str(lock), *command]
        return command, {**os.environ, **environment}

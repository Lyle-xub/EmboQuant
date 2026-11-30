"""Resolve external JSON assets and launch model environments."""

import json
import os
from pathlib import Path
import subprocess
import sys


CORE = Path(__file__).resolve().parent


class Assets:
    """Resolve paths relative to an external JSON file, independently of cwd."""

    def __init__(self, file, values, *, model=None, inherited_env=None):
        self.file = file
        self.values = values
        self.model = model
        self.inherited_env = inherited_env or {}

    @classmethod
    def load(cls, file, model=None):
        file = Path(file).expanduser().resolve(strict=True)
        data = json.loads(file.read_bytes())
        if not isinstance(data, dict):
            raise ValueError("The assets file must contain a JSON object")
        model = model or os.environ.get("QMQ_ASSET_MODEL")
        if "models" not in data:
            return cls(file, data, model=model)
        if not isinstance(data["models"], dict) or not isinstance(selected := data["models"].get(model), dict):
            raise ValueError(f"The JSON asset profile needs a models.{model} object")
        return cls(file, selected, model=model, inherited_env=cls._environment(data))

    @staticmethod
    def _environment(values):
        env = values.get("env", {})
        if not isinstance(env, dict) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in env.items()):
            raise ValueError("Asset profile 'env' must be an object of string values")
        return env

    def environment(self):
        env = {**self.inherited_env, **self._environment(self.values)}
        if self.model:
            env["QMQ_ASSET_MODEL"] = self.model
        return env

    def section(self, name):
        values = self.values.get(name)
        if not isinstance(values, dict):
            raise ValueError(f"The asset profile needs an object named '{name}'")
        defaults = {key: self.values[key] for key in ("checkpoint", "python", "launcher", "gpu_lock",
                     "request_manifest", "python_paths") if key in self.values}
        return type(self)(self.file, {**defaults, **values}, model=self.model, inherited_env=self.environment())

    def _resolve(self, value):
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Asset paths must be nonempty strings")
        return (self.file.parent / Path(value).expanduser()).resolve(strict=True)

    def path(self, key, *, required=True):
        if key not in self.values:
            if required:
                raise ValueError(f"Set '{key}' in the assets file")
            return None
        return self._resolve(self.values[key])

    def paths(self, key):
        values = self.values.get(key, [])
        if not isinstance(values, list):
            raise ValueError(f"'{key}' must be an array of paths")
        return [self._resolve(value) for value in values]

    def build_env(self):
        env = {**os.environ, **self.environment()}
        if nvcc := self.path("nvcc", required=False):
            env["NVCC"] = str(nvcc)
        return env

    def python_command(self, script, args=(), env=None):
        launcher = self.values.get("launcher")
        python = "python3" if launcher else sys.executable
        if "python" in self.values:
            # Invoking the target of a virtual environment symlink bypasses pyvenv.cfg.
            value = self.values["python"]
            if not isinstance(value, str) or not value.strip():
                raise ValueError("'python' must be an executable path")
            python = Path(os.path.abspath(self.file.parent / Path(value).expanduser()))
            if launcher is None and not (python.is_file() or python.is_symlink()):
                raise FileNotFoundError(python)
        command = [str(python), "-B", "-u", str(script), *map(str, args)]
        env = {**self.environment(), **{str(key): str(value) for key, value in (env or {}).items()}}
        if launcher is not None:
            if not isinstance(launcher, list) or not launcher or not all(isinstance(a, str) for a in launcher):
                raise ValueError("'launcher' must contain an executable path and optional arguments")
            command = [
                str(self._resolve(launcher[0])), *launcher[1:],
                "env", *(f"{key}={value}" for key, value in env.items()), *command,
            ]
        if lock := self.path("gpu_lock", required=False):
            command = ["bash", str(CORE / "gpu-guard.sh"), str(lock), *command]
        return command, {**os.environ, **env}

    def run_python(self, script, args=(), env=None):
        command, environment = self.python_command(script, args, env)
        subprocess.run(command, env=environment, check=True)

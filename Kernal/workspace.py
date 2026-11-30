"""Resolve external assets and run a model from a fresh Thor workspace."""

import json
import os
from pathlib import Path
import subprocess
import sys


CORE = Path(__file__).resolve().parent


class Assets:
    """Resolve paths relative to an external JSON file, independently of cwd."""

    def __init__(self, file, values):
        self.file = file
        self.values = values

    @classmethod
    def load(cls, file):
        file = Path(file).expanduser().resolve(strict=True)
        data = json.loads(file.read_bytes())
        if not isinstance(data, dict):
            raise ValueError("The assets file must contain a JSON object")
        return cls(file, data)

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
        env = os.environ.copy()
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
            if not (python.is_file() or python.is_symlink()):
                raise FileNotFoundError(python)
        command = [str(python), "-B", "-u", str(script), *map(str, args)]
        env = {str(key): str(value) for key, value in (env or {}).items()}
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

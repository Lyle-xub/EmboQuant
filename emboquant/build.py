"""Build the shared Thor CUDA library and its optional Python binding."""

import os
from pathlib import Path
import shutil
import subprocess
import sys

from .assets import Assets, resolve_assets_path
from .launch import ROOT, launch_python, scoped_environment
from .presets import resolve


def build(build_dir="build", *, assets=None, model="pi05", jobs=None):
    directory = Path(build_dir).expanduser().resolve()
    model_config = resolve(model).config
    file = resolve_assets_path(assets, required=False)
    profile = Assets.load(file, model=model_config) if file is not None else Assets.empty(model=model_config)
    if shutil.which("cmake") is None:
        if not profile.values.get("launcher") or os.environ.get("EMBOQUANT_IN_PROCESS"):
            raise RuntimeError("CMake is required to build EmboQuant")
        command = ["-m", "emboquant", "build", "--build-dir", str(directory), "--model", model]
        if jobs is not None:
            command.extend(("--jobs", str(jobs)))
        return launch_python(profile, command)
    env = {**os.environ, **scoped_environment(directory)}
    configure = ["cmake", "-S", str(ROOT), "-B", str(directory), "-DCMAKE_BUILD_TYPE=Release",
                 f"-DPython3_EXECUTABLE={sys.executable}"]
    if cuda := profile.path("cuda_home", required=False):
        configure.append(f"-DCUDAToolkit_ROOT={cuda}")
    nvcc = profile.path("nvcc", required=False) or (cuda / "bin" / "nvcc" if cuda else None)
    if nvcc is not None:
        configure.append(f"-DCMAKE_CUDA_COMPILER={nvcc}")
    if not (directory / "CMakeCache.txt").exists() and shutil.which("ninja"):
        configure.extend(("-G", "Ninja"))
    subprocess.run(configure, env=env, check=True)
    jobs = jobs or int(os.environ.get("EMBOQUANT_BUILD_JOBS", "4"))
    subprocess.run(["cmake", "--build", str(directory), "--parallel", str(jobs)], env=env, check=True)
    return 0

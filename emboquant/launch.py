"""Run Python in a model environment with the host's shared GPU lock."""

import argparse
from contextlib import contextmanager, nullcontext
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from .assets import Assets, resolve_assets_path
from .presets import resolve


ROOT = Path(__file__).resolve().parents[1]
_PATHS = {
    "checkpoint", "tokenizer", "processor", "request_manifest", "python", "gpu_lock",
    "cuda_home", "nvcc", "cogact_source", "openvla_source", "groot_source",
    "flashrt", "cutlass", "script", "checkpoint_receipt", "xubo_root", "upstream",
    "graph_source", "native_dir", "router_calibration", "depth_plan", "flashrt_runtime", "session_loader",
    "fragment_catalog", "fa4_source",
}


@contextmanager
def stage_profile(file, directory):
    """Expose the asset profile to a launcher that only mounts the working tree."""
    file = Path(file)

    def absolute(value):
        return os.path.abspath(file.parent / Path(value).expanduser())

    def normalize(data):
        result = {}
        for key, value in data.items():
            if key in _PATHS and isinstance(value, str):
                value = absolute(value)
            elif key == "python_paths" and isinstance(value, list):
                value = [absolute(path) for path in value]
            elif key == "launcher" and isinstance(value, list) and value:
                value = [absolute(value[0]), *value[1:]]
            elif key != "env" and isinstance(value, dict):
                value = normalize(value)
            result[key] = value
        return result

    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=directory, suffix=".json") as staged:
        json.dump(normalize(json.loads(file.read_text())), staged)
        staged.flush()
        yield Path(staged.name)


def scoped_environment(directory):
    cache = directory / "cache"
    temp = directory / "tmp"
    cache.mkdir(parents=True, exist_ok=True)
    temp.mkdir(parents=True, exist_ok=True)
    return {
        "TMPDIR": str(temp), "XDG_CACHE_HOME": str(cache),
        "CUDA_CACHE_PATH": str(cache / "cuda"), "HF_HOME": str(cache / "huggingface"),
        "TORCH_HOME": str(cache / "torch"), "TRITON_CACHE_DIR": str(cache / "triton"),
        "TORCHINDUCTOR_CACHE_DIR": str(cache / "inductor"), "NUMBA_CACHE_DIR": str(cache / "numba"),
        "MPLCONFIGDIR": str(cache / "matplotlib"), "PYTHONDONTWRITEBYTECODE": "1",
        "PYTEST_ADDOPTS": f"-o cache_dir={cache / 'pytest'}",
    }


def launch_python(profile, python_args, *, work_dir=ROOT / "build", guard_gpu=True):
    env = scoped_environment(work_dir)
    deps = profile.paths("python_paths")
    python_paths = [str(ROOT), *map(str, deps)]
    if inherited := os.environ.get("PYTHONPATH"):
        python_paths.append(inherited)
    env.update({
        "PYTHONPATH": os.pathsep.join(python_paths),
        "EMBOQUANT_MODEL": resolve(profile.model).model,
        "EMBOQUANT_IN_PROCESS": "1",
    })
    if deps:
        env["EMBOQUANT_FA4_DEPS"] = str(deps[0])
    staging = stage_profile(profile.file, work_dir / "tmp") if profile.file else nullcontext()
    with staging as staged:
        if staged is not None:
            env["EMBOQUANT_ASSETS"] = str(staged)
        command, environment = profile.python_command(
            "-m", ("emboquant.launch", "_inside", *python_args), env, guard_gpu=guard_gpu)
        return subprocess.call(command, cwd=ROOT, env=environment)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "_inside":
        os.chdir(ROOT)
        os.execv(sys.executable, [sys.executable, "-B", "-u", *argv[1:]])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets")
    parser.add_argument("model")
    parser.add_argument("python_args", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if not args.python_args:
        parser.error("Pass Python arguments after the model name")
    preset = resolve(args.model)
    profile_path = resolve_assets_path(args.assets, preset.hardware)
    profile = Assets.load(profile_path, model=preset.config) if profile_path else Assets.empty(preset.config)
    command = args.python_args
    if command[0] == "--build":
        command = ["-m", "emboquant", "build", *command[1:]]
    return launch_python(profile, command)


if __name__ == "__main__":
    raise SystemExit(main())

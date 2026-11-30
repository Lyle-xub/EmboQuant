#!/usr/bin/env python3
"""Replay Thor comparison profiles using their original installed entry points."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from uuid import uuid4


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Kernal"))
from workspace import Assets

COGACT_D1 = (
    "cache-fp8-mixed-rtx-fastblocks-tiles-avector-lt-inplace-mark-bound-front-pixel-"
    "stricttiers-highfusion-skinny-highanchor-actgroup-gelua8-d1"
)
SECTIONS = {
    "A": "native_reference", "B": "native_reference", "C": "flashrt_reference",
    "C-W8": "flashrt_reference", "D1": "residual_reference", "D1-D2": "residual_reference",
    "D2-W2": "width_reference",
}


def profile_assets(assets, section):
    profile = assets.values.get(section)
    if not isinstance(profile, dict):
        raise ValueError(f"The asset file needs an object named '{section}'")
    return Assets(assets.file, profile)


def file_asset(profile, key):
    path = profile.path(key)
    if not path.is_file():
        raise ValueError(f"'{key}' must be a file: {path}")
    return path


def directory_asset(profile, key):
    path = profile.path(key)
    if not path.is_dir():
        raise ValueError(f"'{key}' must be a directory: {path}")
    return path


def request_manifest(profile):
    path = file_asset(profile, "request_manifest")
    manifest = json.loads(path.read_bytes())
    archive = path.parent / manifest["archive"]
    if not archive.is_file():
        raise FileNotFoundError(archive)
    return path


def execution_env(profile):
    custom = profile.values.get("env", {})
    if not isinstance(custom, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in custom.items()):
        raise ValueError("'env' must be an object with string values")
    paths = profile.paths("python_paths")
    env = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1", **custom}
    if paths:
        env["PYTHONPATH"] = os.pathsep.join(map(str, paths))
    return env


def native_run(profile, model, config, output):
    script = file_asset(profile, "script")
    support = ["native_inputs.py", "native_models.py"]
    if model == "pi05":
        support.append("native_openpi.py")
    for name in support:
        if not script.with_name(name).is_file():
            raise FileNotFoundError(script.with_name(name))
    args = [model, config, "--manifest", request_manifest(profile),
            "--checkpoint", profile.path("checkpoint"), "--out", output,
            "--xubo-root", directory_asset(profile, "xubo_root")]
    if receipt := profile.path("checkpoint_receipt", required=False):
        args.extend(("--checkpoint-receipt", receipt))
    if config == "B" and model != "pi05":
        graph = directory_asset(profile, "graph_source")
        if not (graph / "native-graph-fa2-metadata-runtime" / "runtime.py").is_file():
            raise FileNotFoundError(f"Missing native CUDA Graph runtime in {graph}")
        args.extend(("--graph-source", graph))
    return script, args


def flashrt_run(profile, model, config, output):
    script = file_asset(profile, "script")
    args = [model, "--manifest", request_manifest(profile), "--checkpoint", profile.path("checkpoint"),
            "--xubo", directory_asset(profile, "xubo_root"), "--upstream", directory_asset(profile, "upstream"),
            "--output", output, "--tier", "16-bit" if config == "C" else "thor-default"]
    return script, args


def residual_run(profile, model, attempt):
    script = file_asset(profile, "script")
    if model == "pi05":
        return ["bash", script, "reuse", attempt], script.parent / attempt, {}
    if model == "groot":
        return ["bash", script, "native-w8-slice-low-reuse-pixels", attempt], script.parent / "runs" / attempt, {}
    campaign = directory_asset(profile, "campaign_dir")
    env = {"COGACT_CAMPAIGN_SOURCE": str(campaign), "COGACT_PROFILE": "1"}
    return ["bash", script, attempt, COGACT_D1], campaign / attempt, env


def width_run(profile, model, attempt):
    script = file_asset(profile, "script")
    campaign = directory_asset(profile, "campaign_dir")
    matrix = file_asset(profile, "matrix")
    spec = json.loads(matrix.read_bytes())["models"][model]["arms"]["D2-W2"]
    if not spec.get("launch"):
        raise ValueError(f"The matrix does not provide a {model} D2-W2 launcher")
    runner = campaign / ("source/pi05_run.sh" if model == "pi05" else f"{model}/run_{model}_v4.sh")
    if not runner.is_file():
        raise FileNotFoundError(f"Missing {model} v4 runner in {campaign}")
    args = [campaign, f"{model}:D2-W2", "--matrix", matrix, "--suffix", f"-{attempt}"]
    return script, args, campaign / model / f"D2-W2-{attempt}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("pi05", "groot", "cogact"))
    parser.add_argument("config", choices=SECTIONS)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--stage-only", action="store_true", help="Validate the external source and print its resolved run plan")
    args = parser.parse_args()
    if args.output is None and not args.stage_only:
        parser.error("--output is required for execution")
    output = (args.output or Path("qmq-thor-reference-stage")).expanduser().absolute()
    if not args.stage_only and (output.exists() or output.is_symlink()):
        parser.error(f"--output already exists: {output}")
    try:
        profile = profile_assets(Assets.load(args.assets), SECTIONS[args.config])
        env = execution_env(profile)
        attempt = "qmq-stage-only" if args.stage_only else f"qmq-{uuid4().hex[:12]}"
        history = None
        if args.config in ("D1", "D1-D2"):
            command, history, additions = residual_run(profile, args.model, attempt)
            env.update(additions)
            script, command_args = command[1], command[2:]
        elif args.config == "D2-W2":
            script, command_args, history = width_run(profile, args.model, attempt)
            command = None
        else:
            run = native_run if args.config in ("A", "B") else flashrt_run
            script, command_args = run(profile, args.model, args.config, output)
            command = None
        receipt = {"platform": "thor", "model": args.model, "config": args.config, "script": str(script),
                   "arguments": list(map(str, command_args)),
                   "result_dir": str(history or output)}
        if args.stage_only:
            print(json.dumps(receipt, indent=2))
            return 0
        if sys.platform != "linux":
            parser.error("Thor model execution requires Linux")
        if history is not None:
            output.mkdir(parents=True, exist_ok=False)
            (output / "run-plan.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        if command is None:
            profile.run_python(script, command_args, env)
        else:
            if not shutil.which("bash"):
                raise FileNotFoundError("bash")
            subprocess.run(command, env={**os.environ, **env}, check=True)
        if history is not None:
            if not history.is_dir():
                raise FileNotFoundError(f"The historical launcher produced no result directory: {history}")
            (output / "results").symlink_to(history, target_is_directory=True)
        return 0
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(1, f"QMQ Thor: {exc}\n")
    except subprocess.CalledProcessError as exc:
        parser.exit(exc.returncode or 1, f"QMQ Thor: reference launcher exited with {exc.returncode}\n")


if __name__ == "__main__":
    raise SystemExit(main())

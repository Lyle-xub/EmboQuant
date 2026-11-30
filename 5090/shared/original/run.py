#!/usr/bin/env python3
"""Run the original QMQ RTX 5090 model schedules in a fresh directory."""

import argparse
import csv
import importlib.util
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys


HERE = Path(__file__).resolve().parent
RUNTIME = HERE / "runtime"
GPU = "NVIDIA GeForce RTX 5090"
RELEASE = "20261129-libero-three-model-reuse-v1"
LAUNCHERS = {
    "pi05": "pi05/v2/run_pi05_reuse.sh",
    "groot": "groot/run-pair.sh",
    "cogact": "cogact-v3/run_reuse_pair.sh",
}


def launch_extension(path):
    if path is None:
        return None
    spec = importlib.util.spec_from_file_location("qmq_5090_extension", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load Python staging extension: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.prepare


def load_environment(additions=None, *, runtime=RUNTIME):
    env = {**os.environ, **(additions or {})}
    env["QMQ_RUNTIME_ROOT"] = str(runtime)
    env.setdefault("QMQ_ASSET_ROOT", str(runtime.parents[2]))
    return env


def model_environment(assets, arm, checkpoint=None):
    env = assets.environment()
    checkpoint = checkpoint or assets.path("checkpoint", required=False)
    if checkpoint is not None:
        fields = {"pi05": "QMQ_PI05_CHECKPOINT" if arm in ("A", "B") else "QMQ_PI05_RELEASE_CHECKPOINT",
                  "groot_n17": "VLA_GROOT_CHECKPOINT", "cogact": "QMQ_COGACT_CHECKPOINT"}
        env[fields[assets.model]] = str(checkpoint)
    return env


def stage(output, models, attempt, prepare, router, environment, *, runtime=RUNTIME, helper=HERE):
    run = output / "run"
    output.mkdir(parents=True)
    for dependency in runtime.iterdir():
        if dependency.is_dir():
            (output / dependency.name).symlink_to(dependency, target_is_directory=True)
    (run / "source").mkdir(parents=True)
    (run / "provenance").mkdir()
    (run / "inputs").symlink_to(runtime / RELEASE / "inputs", target_is_directory=True)
    entries = []
    for model in models:
        relative = Path(LAUNCHERS[model])
        source = run / "source" / relative.parent
        shutil.copytree(runtime / RELEASE / "source" / relative.parent, source)
        launcher = source / relative.name
        env = environment.copy()
        env["CUDA_VISIBLE_DEVICES"] = "0"
        env["QMQ_LIVE_ROUTER"] = "1" if router == "live" else "0"
        env["QMQ_BACKEND"] = "nvfp4"
        env.pop("QMQ_FRAGMENT_MODEL", None)
        if prepare is not None:
            prepare(model=model, run=run, source=source, env=env)
        if router == "live":
            shutil.copy2(helper / "live_probe.py", source)
        base = ["bash", str(launcher), str(run), attempt]
        entries.append((model, base, env))
    return run, entries


def check_device():
    if sys.platform != "linux":
        raise ValueError("QMQ RTX 5090 model inference requires Linux")
    physical = subprocess.check_output(
        ["nvidia-smi", "-i", "0", "--query-gpu=name,compute_cap", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    if physical != f"{GPU}, 12.0":
        raise ValueError(f"Expected GPU index 0 to be {GPU} (SM 12.0), found {physical}")


def latency_summary(run, models, attempt, selected):
    rows = []
    for model in models:
        model_root = run / "arms" / model / attempt
        samples_file = (model_root if model == "pi05" else model_root / selected) / "samples.json"
        data = json.loads(samples_file.read_bytes())
        if isinstance(data, dict):
            data = data["samples"]
        if model == "pi05":
            data = [row for row in data if row["arm"] == selected]
        if len(data) != 24:
            raise ValueError(f"Expected 24 measured samples for {model}/{selected}, got {len(data)}")
        samples = [row["wall_ms"] if "wall_ms" in row else row["ms"] for row in data]
        rows.append({
            "model": model, "arm": selected, "samples": len(samples),
            "p50_ms": statistics.median(samples), "router": "archived locked dispatch",
            "raw": samples_file.relative_to(run).as_posix(),
        })
    (run / "latency-summary.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    with (run / "latency-summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=(*LAUNCHERS, "all"), default="all")
    parser.add_argument("--output", type=Path, required=True, help="New directory, created by the launcher")
    parser.add_argument("--attempt", default="qmq", help="Basename for model evidence inside the new directory")
    parser.add_argument("--arm", choices=("D1", "D2"), default="D2", help="Time one QMQ arm")
    parser.add_argument("--extension", type=Path, help="Optional Python staging hook for a different backend")
    parser.add_argument("--stage-only", action="store_true", help="Prepare sources and record commands without CUDA")
    args = parser.parse_args()
    if Path(args.attempt).name != args.attempt or args.attempt in (".", "..", ""):
        parser.error("--attempt must be a nonempty basename")
    output = args.output.resolve()
    models = list(LAUNCHERS) if args.model == "all" else [args.model]
    if output.exists():
        parser.error(f"--output already exists: {output}")
    try:
        if not args.stage_only:
            check_device()
        environment = load_environment()
        environment["QMQ_STAGE_ONLY"] = "1" if args.stage_only else "0"
        environment["QMQ_ONLY_ARM"] = args.arm
        prepare = launch_extension(args.extension)
        run, entries = stage(output, models, args.attempt, prepare, "archived", environment)
        plan = {
            "name": "QMQ",
            "device": GPU,
            "fixture": RELEASE,
            "backend": "MoBiQuant NVFP4/FP8 with archived A16 boundaries" if prepare is None else args.extension.name,
            "arm": args.arm,
            "router": "archived locked dispatch",
            "models": {model: command for model, command, _ in entries},
        }
        (output / "run-plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        print(f"QMQ replay: {output}", flush=True)
        if args.stage_only:
            return 0
        for model, command, env in entries:
            print(f"Running {model}", flush=True)
            subprocess.run(command, cwd=run, env=env, check=True)
        latency_summary(run, models, args.attempt, args.arm)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"QMQ: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

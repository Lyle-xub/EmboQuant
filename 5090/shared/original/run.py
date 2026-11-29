#!/usr/bin/env python3
"""Run the original QMQ RTX 5090 model schedules in a fresh directory."""

import argparse
import csv
import hashlib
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
CAMPAIGNS = {
    "latency": "20261129-libero-three-model-reuse-v1",
    "original": "20261129-libero-d1d2-task-success-v1",
    "floor4": "20261129-libero-d1d2-vlm-floor4-v1",
}
LAUNCHERS = {
    "latency": {
        "pi05": "pi05/v2/run_pi05_reuse.sh",
        "groot": "groot/run-pair.sh",
        "cogact": "cogact-v3/run_reuse_pair.sh",
    },
    "original": {
        "pi05": "pi05/run_pi05_task_success.sh",
        "groot": "groot/run.sh",
        "cogact": "cogact-v2/run.sh",
    },
    "floor4": {
        "pi05": "pi05/run_pi05_task_success.sh",
        "groot": "groot-v2/run.sh",
        "cogact": "cogact-v2/run.sh",
    },
}


def verify_snapshot():
    for line in (HERE / "runtime.sha256").read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        with (RUNTIME / name).open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"QMQ runtime snapshot SHA-256 mismatch: {name}")


def launch_extension(path):
    if path is None:
        return None
    spec = importlib.util.spec_from_file_location("qmq_5090_extension", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load Python staging extension: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.prepare


def unique_replace(path, old, new):
    source = path.read_text(encoding="utf-8")
    if source.count(old) != 1:
        raise ValueError(f"Expected one staging anchor in {path}: {old!r}")
    path.write_text(source.replace(old, new), encoding="utf-8")


def stage_live_probe(model, source):
    shutil.copy2(HERE / "live_probe.py", source)
    if model == "pi05":
        anchor = '    save(out / "unlocked-router-audit.json", unlocked)\n'
        unique_replace(
            source / "pi05_reuse_campaign.py", anchor,
            anchor + "    import live_probe\n"
            "    live_probe.pi05(out, router, range(count),\n"
            "                    lambda index: full.run_query(runtime, full_graph, data, index), action_slots)\n",
        )
        return
    hook = {
        "groot": "    live_probe.groot(a.attempt, session, payload)\n",
        "cogact": "    live_probe.cogact(args.out, engine, ReuseController(False, engine.depths), requests)\n",
    }[model]
    anchor = '\n\nif __name__ == "__main__":'
    unique_replace(source / f"{model}_sbq.py", anchor, "\n    import live_probe\n" + hook + anchor)


def load_environment():
    env = os.environ.copy()
    if settings := env.get("QMQ_ENV_FILE"):
        settings = str(Path(settings).resolve(strict=True))
        result = subprocess.check_output(
            ["bash", "-c", 'set -a; source "$1" >&2 && env -0', "qmq-env", settings],
            env=env,
        )
        env = dict(os.fsdecode(item).split("=", 1) for item in result.split(b"\0") if item)
        env["QMQ_ENV_FILE"] = settings
    env["QMQ_RUNTIME_ROOT"] = str(RUNTIME)
    env.setdefault("QMQ_ASSET_ROOT", str(HERE.parent.parent))
    return env


def stage(output, campaign, models, attempt, prepare, router, environment):
    run = output / "run"
    output.mkdir(parents=True)
    for dependency in RUNTIME.iterdir():
        if dependency.is_dir():
            (output / dependency.name).symlink_to(dependency, target_is_directory=True)
    (run / "source").mkdir(parents=True)
    (run / "provenance").mkdir()
    (run / "inputs").symlink_to(RUNTIME / CAMPAIGNS["latency"] / "inputs", target_is_directory=True)
    entries = []
    for model in models:
        relative = Path(LAUNCHERS[campaign][model])
        source = run / "source" / relative.parent
        shutil.copytree(RUNTIME / CAMPAIGNS[campaign] / "source" / relative.parent, source)
        launcher = source / relative.name
        env = environment.copy()
        env["CUDA_VISIBLE_DEVICES"] = "0"
        if campaign == "latency" and model == "cogact":
            # The original v3 postprocessor can match both CPU and GPU annotations.
            unique_replace(
                source / "cogact_sbq.py",
                'e.get("name")=="CogACT timed graph "+arm and e.get("ph")=="X"]',
                'e.get("name")=="CogACT timed graph "+arm and e.get("ph")=="X"'
                ' and e.get("cat")=="user_annotation"]',
            )
        if prepare is not None:
            prepare(campaign=campaign, model=model, run=run, source=source, launcher=launcher, env=env)
        if router == "live":
            stage_live_probe(model, source)
        base = ["bash", str(launcher), str(run), attempt]
        commands = [base + [task] for task in ("0", "9")] if model == "groot" and campaign != "latency" else [base]
        entries.append((model, commands, env))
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


def check_pi05_rollout(run, attempt):
    root = run / "arms/pi05" / attempt
    for task in (0, 9):
        marker = root / f"task{task}/exit-status.txt"
        if not marker.exists() or marker.read_text().strip() != "0":
            raise RuntimeError(f"π0.5 task {task} failed; see {root / f'task{task}' / 'run.log'}")


def latency_summary(run, models, attempt, router):
    rows = []
    for model in models:
        model_root = run / "arms" / model / attempt
        for arm in ("D1", "D2"):
            samples_file = (model_root if model == "pi05" else model_root / arm) / "samples.json"
            data = json.loads(samples_file.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data = data["samples"]
            if model == "pi05":
                data = [row for row in data if row["arm"] == arm]
            if len(data) != 24:
                raise ValueError(f"Expected 24 measured samples for {model}/{arm}, got {len(data)}")
            samples = [row["wall_ms"] if "wall_ms" in row else row["ms"] for row in data]
            rows.append({
                "model": model, "arm": arm, "samples": len(samples),
                "p50_ms": statistics.median(samples), "router": "archived locked dispatch",
                "raw": samples_file.relative_to(run).as_posix(),
            })
        if router == "live":
            samples_file = model_root / "live-router-samples.json"
            data = json.loads(samples_file.read_text(encoding="utf-8"))
            if len(data) != 24:
                raise ValueError(f"Expected 24 live router measurements for {model}")
            rows.append({
                "model": model, "arm": "D2", "samples": len(data),
                "p50_ms": statistics.median(row["wall_ms"] for row in data),
                "router": "unforced live CUDA dispatch with device markers",
                "raw": samples_file.relative_to(run).as_posix(),
            })
    (run / "latency-summary.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    with (run / "latency-summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", choices=CAMPAIGNS, default="latency")
    parser.add_argument("--model", choices=(*LAUNCHERS["latency"], "all"), default="all")
    parser.add_argument("--output", type=Path, required=True, help="New directory, created by the launcher")
    parser.add_argument("--attempt", default="qmq", help="Basename for model evidence inside the new directory")
    parser.add_argument("--router", choices=("archived", "live"), default="archived",
                        help="Also time unforced physical CUDA route selection in the frozen-query D2 arm")
    parser.add_argument("--extension", type=Path, help="Optional Python staging hook for a different backend")
    parser.add_argument("--stage-only", action="store_true", help="Prepare sources and record commands without CUDA")
    args = parser.parse_args()
    if Path(args.attempt).name != args.attempt or args.attempt in (".", "..", ""):
        parser.error("--attempt must be a nonempty basename")
    if args.router == "live" and args.campaign != "latency":
        parser.error("--router live is available for the frozen-query latency campaign")

    output = args.output.resolve()
    models = list(LAUNCHERS[args.campaign]) if args.model == "all" else [args.model]
    if output.exists():
        parser.error(f"--output already exists: {output}")
    try:
        verify_snapshot()
        if not args.stage_only:
            check_device()
        environment = load_environment()
        environment["QMQ_STAGE_ONLY"] = "1" if args.stage_only else "0"
        prepare = launch_extension(args.extension)
        run, entries = stage(output, args.campaign, models, args.attempt, prepare, args.router, environment)
        plan = {
            "name": "QMQ",
            "device": GPU,
            "campaign": args.campaign,
            "archive": CAMPAIGNS[args.campaign],
            "backend": "MoBiQuant NVFP4/FP8 with archived A16 boundaries" if prepare is None else args.extension.name,
            "router": args.router,
            "router_note": "Experimental reference GPU router. Replace before deployment.",
            "models": {model: commands for model, commands, _ in entries},
        }
        (output / "run-plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        print(f"QMQ {args.campaign}: {output}", flush=True)
        if args.stage_only:
            return 0
        for model, commands, env in entries:
            print(f"Running {model}", flush=True)
            for command in commands:
                subprocess.run(command, cwd=run, env=env, check=True)
            if model == "pi05" and args.campaign != "latency":
                check_pi05_rollout(run, args.attempt)
        if args.campaign == "latency":
            latency_summary(run, models, args.attempt, args.router)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"QMQ: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

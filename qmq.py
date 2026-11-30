#!/usr/bin/env python3
"""List and run QMQ's public comparison modes."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from qmq._presets import HARDWARE, MODEL_IDS, MODELS, PRESETS, resolve, supported
from qmq._runtime import ROOT, THOR_RUNNERS, assets_path


PLATFORMS = {platform: hardware for hardware, platform in HARDWARE.items()}


def catalog():
    for hardware, platform in HARDWARE.items():
        for config, model in MODELS.items():
            for preset in PRESETS[hardware]:
                if supported(config, preset):
                    yield {"platform": platform, "model": model, "mode": preset.name, "backend": preset.backend}


def show(args):
    rows = [r for r in catalog() if (args.platform is None or r["platform"] == args.platform)
            and (args.model is None or r["model"] == args.model)]
    if args.json:
        print(json.dumps(rows, indent=2))
        return
    print(f"{'PLATFORM':8}  {'MODEL':8}  {'MODE':7}  BACKEND")
    for row in rows:
        print(f"{row['platform']:8}  {row['model']:8}  {row['mode']:7}  {row['backend']}")


def command(args, preset, hardware, profile):
    model = args.model
    if preset.arm == "C" or (hardware == "thor" and preset.arm in ("A", "B")):
        cmd = [sys.executable, "-B", str(ROOT / "Thor/reference/replay.py"), model, preset.arm,
               "--hardware", hardware, "--assets", str(profile)]
    elif hardware == "thor":
        path = ROOT / "Thor" / THOR_RUNNERS[model] / "replay.py"
        cmd = [sys.executable, "-B", str(path), "--arm", preset.arm]
        if args.stage_only:
            return [*cmd, "--verify-only" if model == "groot" else "--verify"]
        if model == "groot":
            return [*cmd, "--assets", str(profile), "--work-dir", str(args.output), "--benchmark"]
        return [*cmd, "--assets", str(profile), "--run", str(args.output)]
    else:
        cmd = [sys.executable, "-B", str(ROOT / "5090/replay.py"), model]
        if profile is not None:
            cmd += ["--assets", str(profile)]
        if preset.arm in ("A", "B"):
            cmd += ["--baseline", preset.arm]
        else:
            cmd += ["--arm", preset.arm, "--backend", preset.backend]
    if args.output is not None:
        cmd += ["--output", str(args.output)]
    if args.stage_only:
        cmd.append("--stage-only")
    return cmd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("list", help="List comparison modes")
    listing.add_argument("--platform", choices=PLATFORMS)
    listing.add_argument("--model", choices=MODEL_IDS)
    listing.add_argument("--json", action="store_true")
    run = commands.add_parser("run", help="Run one comparison mode")
    run.add_argument("platform", choices=PLATFORMS)
    run.add_argument("model", choices=MODEL_IDS)
    run.add_argument("mode", help="A, B, C, D1 or D2, with -FC or -NV on RTX QMQ modes")
    run.add_argument("--assets", type=Path, help="JSON asset profile")
    run.add_argument("--output", type=Path, help="New result directory")
    run.add_argument("--stage-only", action="store_true")
    args = parser.parse_args()
    if args.command == "list":
        show(args)
        return 0

    hardware = PLATFORMS[args.platform]
    try:
        preset = resolve(MODEL_IDS[args.model], hardware, args.mode)
        if args.output is None and not (args.stage_only and hardware == "thor"):
            raise ValueError("--output is required")
        if args.output is not None:
            args.output = args.output.expanduser().absolute()
        try:
            profile = assets_path(args.assets, args.platform)
        except FileNotFoundError:
            if not args.stage_only or args.assets is not None or preset.arm == "C" or (
                hardware == "thor" and preset.arm in ("A", "B")
            ):
                raise
            profile = None
    except (OSError, ValueError) as error:
        run.error(str(error))
    return subprocess.call(command(args, preset, hardware, profile), cwd=ROOT)


if __name__ == "__main__":
    raise SystemExit(main())

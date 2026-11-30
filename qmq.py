#!/usr/bin/env python3
"""List QMQ comparison configurations and launch a published runtime."""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
PLATFORMS = ("5090", "thor")
MODELS = ("pi05", "groot", "cogact", "cogact-libero")


@dataclass(frozen=True)
class Configuration:
    platform: str
    model: str
    config: str
    status: str
    description: str
    alternative: str | None = None


def catalog():
    rows = []
    for model in MODELS[:3]:
        for config, status, description, alternative in (
            ("A", "runnable", "Native model Eager", None),
            ("B", "runnable", "Native TorchInductor / CUDA Graph reference", None),
            ("G", "runnable", "Native CUDA Graph without TorchInductor", None),
            ("D2", "paired", "QMQ-FC, full denoising", "D1-D2"),
            ("D1", "paired", "QMQ-FC, residual reuse", "D1-D2"),
            ("D1-D2", "runnable", "QMQ-FC, paired full denoising and residual reuse", None),
            ("D1-D2-NV", "runnable", "QMQ-NV, paired full denoising and residual reuse", None),
        ):
            rows.append(Configuration("5090", model, config, status, description, alternative))

    for config, status, description, alternative in (
        ("A", "paired", "Native CogACT-LIBERO Eager", "REFERENCE"),
        ("B", "unavailable", "The native CUDA Graph chart reference uses CogACT-Base", None),
        ("D2", "paired", "Fixed language FP8 and live vision/action routing, full denoising", "D1-D2"),
        ("D1", "paired", "Fixed language FP8 and live vision/action routing, residual reuse", "D1-D2"),
        ("REFERENCE", "runnable", "Native Eager and fixed language FP8 / BF16 DiT reference", None),
        ("D1-D2", "runnable", "CogACT-LIBERO paired live-router replay", None),
    ):
        rows.append(Configuration("5090", "cogact-libero", config, status, description, alternative))

    for model in MODELS[:3]:
        stock = "unavailable" if model == "cogact" else "external"
        for config, status, description in (
            ("A", "external", "Native model Eager"),
            ("B", "external", "Native TorchInductor / CUDA Graph reference"),
            ("C", stock, "Upstream FlashRT 16-bit reference"),
            ("C-W8", stock, "Upstream FlashRT W8A8 reference"),
            ("D2", "runnable", "Released QMQ live routing, full denoising"),
            ("D1", "paired" if model == "pi05" else "external", "QMQ live routing with residual reuse"),
        ):
            alternate = "D1-D2" if config == "D1" and model == "pi05" else None
            rows.append(Configuration("thor", model, config, status, description, alternate))
        rows.append(Configuration(
            "thor", model, "D2-W2", "external", "Historical v4 QMQ comparison enabling qualified W2 branches",
        ))
    rows.append(Configuration("thor", "pi05", "D1-D2", "external",
                              "Archived four-way SWITCH schedule, measured with and without residual reuse"))
    return rows


THOR_RUNNERS = {
    "pi05": ("pi05-43ms", "--run", "--verify"),
    "groot": ("groot-51ms", "--work-dir", "--verify-only"),
    "cogact": ("cogact-82ms", "--run", "--verify"),
}


def make_command(args, entry):
    if entry.platform == "thor":
        if entry.status == "external":
            command = [sys.executable, str(ROOT / "Thor/reference/replay.py"), entry.model, entry.config,
                       "--assets", str(args.assets)]
            if args.output is not None:
                command += ["--output", str(args.output)]
            if args.stage_only:
                command.append("--stage-only")
            return command
        folder, output_flag, verify_flag = THOR_RUNNERS[entry.model]
        command = [sys.executable, str(ROOT / "Thor" / folder / "replay.py")]
        if args.stage_only:
            return [*command, verify_flag]
        return [*command, "--assets", str(args.assets), output_flag, str(args.output)]

    command = [sys.executable, str(ROOT / "5090/replay.py"), entry.model, "--output", str(args.output)]
    if args.assets:
        command += ["--env-file", str(args.assets)]
    if entry.config in ("A", "B", "G"):
        command += ["--baseline", entry.config]
    elif entry.model == "cogact-libero":
        command += ["--cogact-mode", "reference" if entry.config == "REFERENCE" else "hybrid"]
    else:
        command += ["--backend", "nvfp4" if entry.config.endswith("-NV") else "fragment"]
        if args.router is not None:
            command += ["--router", args.router]
    if args.stage_only:
        command.append("--stage-only")
    return command


def show(entries, args):
    rows = [entry for entry in entries if (args.platform is None or args.platform == entry.platform)
            and (args.model is None or args.model == entry.model)]
    if args.json:
        print(json.dumps([asdict(entry) for entry in rows], indent=2))
        return
    print(f"{'PLATFORM':8}  {'MODEL':14}  {'CONFIG':10}  {'STATUS':13}  DESCRIPTION")
    for entry in rows:
        alternative = f". Use {entry.alternative}" if entry.alternative else ""
        print(f"{entry.platform:8}  {entry.model:14}  {entry.config:10}  {entry.status:13}  {entry.description}{alternative}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("list", help="List measured configurations and runtime coverage")
    listing.add_argument("--platform", choices=PLATFORMS)
    listing.add_argument("--model", choices=MODELS)
    listing.add_argument("--json", action="store_true", help="Write the catalog as JSON")
    run = commands.add_parser("run", help="Run an available configuration")
    run.add_argument("platform", choices=PLATFORMS)
    run.add_argument("model", choices=MODELS)
    run.add_argument("config", type=str.upper)
    run.add_argument("--assets", type=Path, help="5090 shell environment file or Thor model asset JSON")
    run.add_argument("--output", type=Path, help="New output directory")
    run.add_argument("--stage-only", action="store_true", help="Stage the 5090 runtime or verify the Thor source tree")
    run.add_argument("--router", choices=("archived", "live"), help="5090 pairs: also measure unforced D2 with live")
    args = parser.parse_args()
    entries = catalog()
    if args.command == "list":
        show(entries, args)
        return 0

    entry = next((row for row in entries if (row.platform, row.model, row.config) ==
                  (args.platform, args.model, args.config)), None)
    if entry is None:
        run.error(f"unknown configuration; use qmq.py list --platform {args.platform} --model {args.model}")
    if entry.status not in ("runnable", "external"):
        alternative = f"; use {entry.alternative} to run both arms" if entry.alternative else ""
        run.error(f"{entry.config} is {entry.status}{alternative}")
    if not (args.stage_only and entry.platform == "thor") and args.output is None:
        run.error("--output is required")
    if (not args.stage_only or entry.status == "external") and args.assets is None:
        run.error("--assets is required")
    if args.router is not None and (entry.platform != "5090" or entry.model == "cogact-libero"
                                    or entry.config in ("A", "B", "G")):
        run.error("--router applies to 5090 π0.5, GR00T, and CogACT-Base pairs")
    if args.assets is not None:
        args.assets = args.assets.expanduser().absolute()
    if args.output is not None:
        args.output = args.output.expanduser().absolute()
    return subprocess.call(make_command(args, entry), cwd=ROOT)


if __name__ == "__main__":
    raise SystemExit(main())

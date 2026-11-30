#!/usr/bin/env python3
"""Stage or run a QMQ model using the sources in this RTX 5090 checkout."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
from shared.restore_layout import restore
from shared import baseline


def command(args, bundle, output):
    tree = bundle / "5090"
    if args.model == "cogact-libero":
        result = [
            "bash", str(tree / "cogact-libero/run.sh"), args.cogact_mode, str(output),
            "--repetitions", str(args.repetitions),
        ]
    else:
        result = [
            sys.executable, "-B", str(tree / "original/run.py"),
            "--campaign", "latency", "--model", args.model, "--router", args.router,
            "--output", str(output),
        ]
        if args.backend == "fragment":
            result += ["--extension", str(tree / "fragment/stage.py")]
    if args.stage_only:
        result.append("--stage-only")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("pi05", "groot", "cogact", "cogact-libero"))
    parser.add_argument("--output", type=Path, required=True,
                        help="New result directory")
    parser.add_argument("--env-file", type=Path, help="Shell configuration for external model assets")
    parser.add_argument("--baseline", choices=("A", "B", "G"),
                        help="Native eager (A), torch.compile + CUDA Graph (B), or CUDA Graph-only (G)")
    parser.add_argument("--backend", choices=("nvfp4", "fragment"),
                        help="π0.5, GR00T and CogACT backend (default: nvfp4)")
    parser.add_argument("--router", choices=("archived", "live"),
                        help="π0.5, GR00T and CogACT router mode (default: archived)")
    parser.add_argument("--cogact-mode", choices=("hybrid", "reference"),
                        help="CogACT-LIBERO mode (default: hybrid)")
    parser.add_argument("--repetitions", type=int, help="CogACT-LIBERO paired repeats (default: 5)")
    parser.add_argument("--stage-only", action="store_true", help="Validate and stage without GPU execution")
    args = parser.parse_args()
    if args.baseline and (args.model == "cogact-libero" or args.backend or args.router):
        parser.error("--baseline applies only to pi05, groot and CogACT Base without a QMQ backend or router")
    if args.model == "cogact-libero":
        if args.backend is not None or args.router is not None:
            parser.error("--backend and --router are for pi05, groot and cogact")
        if args.repetitions is not None and args.repetitions < 3:
            parser.error("--repetitions must be at least 3")
    elif args.cogact_mode is not None or args.repetitions is not None:
        parser.error("--cogact-mode and --repetitions are for cogact-libero")
    args.backend = args.backend or "nvfp4"
    args.router = args.router or "archived"
    args.cogact_mode = args.cogact_mode or "hybrid"
    args.repetitions = args.repetitions or 5
    output = args.output.expanduser().absolute()
    if output.exists() or output.is_symlink():
        parser.error(f"--output already exists: {output}")
    output = output.resolve()
    if output.is_relative_to(Path(__file__).resolve().parent):
        parser.error("Choose an output directory outside the 5090 source tree")
    if sys.platform != "linux":
        parser.error("The RTX 5090 launchers require Linux or WSL")

    try:
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        if args.env_file:
            env["QMQ_ENV_FILE"] = str(args.env_file.expanduser().resolve(strict=True))
        output.mkdir(parents=True, exist_ok=False)
        if args.baseline:
            return baseline.run(args.model, args.baseline, output, env, args.stage_only)
        # Keep the assembled runtime beside results so that paths recorded in
        # the run plan still work after this command exits.
        bundle = restore(output / "runtime")
        env["QMQ_KERNEL_ROOT"] = str(bundle / "Kernal")
        result = command(args, bundle, output / "results")
        return subprocess.call(result, env=env)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"QMQ: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())

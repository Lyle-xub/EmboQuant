#!/usr/bin/env python3
"""Stage or run a QMQ model using the sources in this RTX 5090 checkout."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from Kernal.workspace import Assets
from qmq._presets import MODEL_IDS
from shared.restore_layout import restore
from shared import baseline
from shared.original.run import model_environment


def command(args, bundle, output):
    tree = bundle / "5090"
    result = [sys.executable, "-B", str(tree / "original/run.py"), "--model", args.model,
              "--arm", args.arm, "--output", str(output)]
    if args.backend == "fragment":
        result += ["--extension", str(tree / "fragment/stage.py")]
    if args.stage_only:
        result.append("--stage-only")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODEL_IDS)
    parser.add_argument("--output", type=Path, required=True,
                        help="New result directory")
    parser.add_argument("--assets", type=Path, help="JSON profile for external model assets")
    parser.add_argument("--baseline", choices=("A", "B"),
                        help="Native eager (A) or torch.compile + CUDA Graph (B)")
    parser.add_argument("--backend", choices=("nvfp4", "fragment"),
                        help="π0.5, GR00T and CogACT backend (default: nvfp4)")
    parser.add_argument("--arm", choices=("D1", "D2"), default="D2", help="Time one QMQ arm")
    parser.add_argument("--stage-only", action="store_true", help="Validate and stage without GPU execution")
    args = parser.parse_args()
    if args.baseline and args.backend:
        parser.error("--backend is for D1 and D2")
    args.backend = args.backend or "nvfp4"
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
        if args.assets:
            assets = Assets.load(args.assets, model=MODEL_IDS[args.model])
            if args.baseline and "native_reference" in assets.values:
                assets = assets.section("native_reference")
            env.update(model_environment(assets, args.baseline or args.arm))
        env["PYTHONDONTWRITEBYTECODE"] = "1"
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

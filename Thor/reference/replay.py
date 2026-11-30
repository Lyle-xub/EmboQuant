#!/usr/bin/env python3
"""Run the native A/B or upstream 16-bit C comparison on a frozen fixture."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

if __package__:
    from .flashrt16 import prepare_session as prepare_c
    from .native_ab import prepare_session
else:
    from flashrt16 import prepare_session as prepare_c
    from native_ab import prepare_session


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Kernal"))
from workspace import Assets


MODEL_IDS = {"pi05": "pi05", "groot": "groot_n17", "cogact": "cogact"}


def _manifest(profile):
    path = profile.path("request_manifest")
    data = json.loads(path.read_bytes())
    archive = path.parent / data["archive"]
    if not archive.is_file():
        raise FileNotFoundError(archive)
    return path


def _native_command(profile, model, arm, output):
    if model == "cogact" and arm == "B" and (runner := profile.path("bf16_runner", required=False)):
        campaign = profile.path("bf16_campaign")
        return ["bash", str(runner), str(campaign), str(output)], profile.build_env(), True

    script = profile.path("script")
    support = ["native_inputs.py", "native_models.py"]
    if model == "pi05":
        support.append("native_openpi.py")
    for name in support:
        if not script.with_name(name).is_file():
            raise FileNotFoundError(script.with_name(name))
    args = [model, arm, "--manifest", _manifest(profile), "--checkpoint", profile.path("checkpoint"),
            "--out", output, "--xubo-root", profile.path("xubo_root")]
    if receipt := profile.path("checkpoint_receipt", required=False):
        args.extend(("--checkpoint-receipt", receipt))
    if arm == "B" and model != "pi05":
        graph = profile.path("graph_source")
        if not (graph / "native-graph-fa2-metadata-runtime" / "runtime.py").is_file():
            raise FileNotFoundError(f"Missing native CUDA Graph runtime in {graph}")
        args.extend(("--graph-source", graph))
    options = profile.values.get("env", {})
    if not isinstance(options, dict) or any(not isinstance(value, str) for value in options.values()):
        raise ValueError("Native reference env values must be strings")
    env = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1", **options}
    if paths := profile.paths("python_paths"):
        env["PYTHONPATH"] = os.pathsep.join(map(str, paths))
    argv, environment = profile.python_command(script, args, env)
    return argv, environment, False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODEL_IDS)
    parser.add_argument("arm", choices=("A", "B", "C"))
    parser.add_argument("--hardware", choices=("thor", "rtx_sm120"), default="thor")
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--stage-only", action="store_true")
    args = parser.parse_args()
    if args.arm != "C" and args.hardware != "thor":
        parser.error("Use the RTX native A/B launchers")
    if args.output is None and not args.stage_only:
        parser.error("--output is required")
    output = (args.output or Path("qmq-reference-stage")).expanduser().absolute()
    if not args.stage_only and (output.exists() or output.is_symlink()):
        parser.error(f"--output already exists: {output}")
    try:
        assets = Assets.load(args.assets, model=MODEL_IDS[args.model])
        if args.arm == "C":
            profile = assets.section("flashrt_reference")
            script, additions = prepare_c(profile, args.model, args.hardware)
            command, environment = profile.python_command(
                script, (args.model, "--hardware", args.hardware, "--checkpoint", profile.path("checkpoint"),
                         "--manifest", _manifest(profile), "--output", output), additions,
            )
            creates_output = False
        else:
            profile = assets.section("native_reference")
            command, environment, creates_output = _native_command(profile, args.model, args.arm, output)
        if args.stage_only:
            print(json.dumps({"model": args.model, "arm": args.arm, "hardware": args.hardware,
                              "argv": command, "result_dir": str(output)}, indent=2))
            return 0
        if creates_output:
            output.mkdir(parents=True, exist_ok=False)
        code = subprocess.call(command, env=environment)
        if args.arm == "C" and code == 0:
            result = output / "status.json"
            if not result.is_file() or json.loads(result.read_bytes()).get("status") != "PASS":
                raise RuntimeError("FlashRT C exited without confirming a completed benchmark")
        return code
    except (OSError, KeyError, ValueError, RuntimeError) as error:
        parser.exit(1, f"QMQ reference: {error}\n")


if __name__ == "__main__":
    main()

"""Launch the existing native eager and CUDA Graph baselines on RTX 5090."""

import json
import subprocess

from .restore_layout import ASSETS, BUNDLE


def prepare(model, baseline, output, env, *, stage_only=False):
    if model not in ("pi05", "groot", "cogact") or baseline not in ("A", "B"):
        raise ValueError(f"Unsupported RTX native baseline {model}/{baseline}")
    source = BUNDLE / model / "native"
    inputs = ASSETS / "runtime/20261129-libero-three-model-reuse-v1/inputs"
    run_root = output / "results"
    for file in ("requests.npz", "manifest.json"):
        if not (inputs / file).is_file():
            raise FileNotFoundError(inputs / file)
    if model == "pi05":
        command = ["bash", str(source / "run_pi05.sh"), str(run_root), str(inputs), baseline]
    elif model == "groot":
        command = ["bash", str(BUNDLE / "groot/native/replay.sh"), str(run_root), baseline, "native"]
    else:
        command = ["bash", str(BUNDLE / "cogact/native/replay.sh"), baseline,
                   str(run_root), "native"]
    subprocess.run(["bash", "-n", command[1]], check=True)
    plan = {"model": model, "baseline": baseline, "stage_only": stage_only, "command": command}
    (output / "run-plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    if not stage_only and model != "pi05":
        run_root.mkdir()
        (run_root / "inputs").symlink_to(inputs, target_is_directory=True)
    return command, env, run_root


def run(model, baseline, output, env, stage_only):
    command, env, _ = prepare(model, baseline, output, env, stage_only=stage_only)
    if stage_only:
        print(output / "run-plan.json")
        return 0
    return subprocess.call(command, env=env)


def prepare_session(model, baseline, work, env):
    output = work / "native"
    output.mkdir()
    return prepare(model, baseline, output, env)

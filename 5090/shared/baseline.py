"""Launch the existing native eager and CUDA Graph baselines on RTX 5090."""

import json
import subprocess

from .restore_layout import ASSETS, BUNDLE


def run(model, baseline, output, env, stage_only):
    source = BUNDLE / model / "graph-only"
    inputs = ASSETS / "runtime/20261129-libero-three-model-reuse-v1/inputs"
    run_root = output / "results"
    for file in ("requests.npz", "manifest.json"):
        if not (inputs / file).is_file():
            raise FileNotFoundError(inputs / file)
    if model == "pi05":
        command = ["bash", str(source / "run_pi05.sh"), str(run_root), str(inputs), baseline]
    elif model == "groot":
        command = ["bash", str(source / "groot_run.sh"), str(run_root), baseline, "native"]
    else:
        command = ["bash", str(source / "run_graph_only.sh"), "fp32" if baseline == "G" else baseline,
                   str(run_root), "native"]
    subprocess.run(["bash", "-n", command[1]], check=True)
    plan = {"model": model, "baseline": baseline, "stage_only": stage_only, "command": command}
    (output / "run-plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    if stage_only:
        print(output / "run-plan.json")
        return 0
    if model != "pi05":
        run_root.mkdir()
        (run_root / "inputs").symlink_to(inputs, target_is_directory=True)
    return subprocess.call(command, env=env)

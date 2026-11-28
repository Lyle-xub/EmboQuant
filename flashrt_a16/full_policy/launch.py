"""Reproduce the frozen original-A16 full-policy schedule on a physical RTX 5090."""
import argparse
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
MODE = {"pi05": "flashpaddedmix", "groot": "flashportedmix", "cogact": "flashpaddedmix"}
ACTION_SIZE = {"pi05": 70, "groot": 680, "cogact": 112}
BANK_KEYS = ("id", "members", "category", "K", "M", "has_bias", "depths",
             "canonical_planes_sha256", "physical_code_bytes", "bank_backend", "padded_fragment", "selected_routes")
INSTALL_KEYS = ("backend", "depth_plan", "logical_projections", "physical_banks")
ROUTE_KEYS = ("arm", "mode", "rep", "index", "routes", "skipped_blocks")


def load(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def compare(label, actual, expected):
    if actual != expected:
        raise RuntimeError(f"The frozen {label} differs from the current run")


def protocol(core, model):
    if model == "pi05":
        return {"internal_action_slots": int(core.config.chunk_size),
                "denoise_steps": int(core.config.num_inference_steps),
                "action_output_steps": int(core.config.n_action_steps)}
    if model == "groot":
        return {"internal_action_slots": getattr(core.config, "action_horizon", None),
                "denoise_steps": int(core.action_head.num_inference_timesteps),
                "camera_history": [-15, 0], "cameras": ["exterior_1_left", "wrist_left"],
                "embodiment": "OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT"}
    return {"internal_action_slots": 16, "denoise_steps": 10, "cfg_scale": 1.5,
            "solver": "DDIM", "unnorm_key": "fractal20220817_data"}


def verify(args, reference, study):
    inputs = load(reference / "fixtures.json") + load(reference / "model-sources.json")
    for item in inputs:
        path = args.workspace / item["path"]
        if not path.is_file() or sha(path) != item["sha256"]:
            raise ValueError(f"Missing or changed fixture or model source: {path}")
    for catalog_name in ("fragment", "fragment-bias-tail"):
        catalog = load(study / "evidence/kernel" / catalog_name / "catalog.json")
        for digest in catalog["images"]:
            path = args.artifacts / "fragments" / "bin" / f"{digest}.cubin"
            if not path.is_file() or sha(path) != digest:
                raise ValueError(f"Missing or changed original fragment CUBIN: {path}")
    canonical = args.artifacts / "libflashrt_slice_sm120.cubin"
    expected = {row["cubin_sha256"] for row in load(study / "evidence/kernel/frozen.json")["routes"]}
    if not canonical.is_file() or {sha(canonical)} != expected:
        raise ValueError(f"Missing or changed original canonical A16 CUBIN: {canonical}")
    for name in ("libflashrt_slice_sm120.so", "libflashrt_slice_sm120.cubin",
                 "libflashrt_fragment_sm120.so", "libflashrt_slice_policy.so"):
        if not (args.artifacts / name).is_file():
            raise FileNotFoundError(args.artifacts / name)


def execute(args, reference, study):
    import numpy as np
    import torch

    if torch.cuda.get_device_name() != "NVIDIA GeForce RTX 5090":
        raise RuntimeError("The frozen timings and SM120 program set target an RTX 5090")
    model = args.model
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    os.environ["VLA_FULL_POLICY_WORKSPACE"] = str(args.workspace)
    os.environ["VLA_FULL_POLICY_FRAGMENT_BIN"] = str(args.artifacts / "fragments" / "bin")
    os.environ["VLA_FULL_POLICY_KERNEL_LIB_DIR"] = str(args.artifacts)
    os.environ["VLA_PREVIOUS"] = str(args.workspace / "dependencies/mobiquant-vla")
    os.environ["FLASHRT_POLICY_KERNEL_LIB"] = str(args.artifacts / "libflashrt_slice_policy.so")
    sys.path[:0] = [str(study / part) for part in ("FlashRT", "campaign", "stream")]
    from support import init, save

    init(model)
    torch.set_num_threads(4)
    torch.manual_seed(8721)
    spec = spec_from_file_location("original_a16_stream", study / "stream/bench.py")
    backend = module_from_spec(spec)
    spec.loader.exec_module(backend)
    install, load_workload = backend.install, backend.load_workload

    def record_install(*values):
        receipt, views = install(*values)
        actual = {key: receipt[key] for key in INSTALL_KEYS}
        actual["declared_banks"] = [{key: row[key] for key in BANK_KEYS}
                                    for row in receipt["declared_banks"]]
        compare("precision schedule, packed weights or kernel dispatch",
                actual, load(reference / "installation.json"))
        save(out / "installation.json", receipt)
        return receipt, views

    def record_load(name):
        core, meta, calls, calibration = load_workload(name)
        compare("observation identities", meta, load(reference / "inputs.json"))
        geometry = protocol(core, name)
        compare("action/camera protocol", geometry, load(reference / "protocol.json"))
        save(out / "protocol.json", geometry)
        return core, meta, calls, calibration

    backend.install = record_install
    backend.load_workload = record_load
    backend.run(model, MODE[model], out)
    samples = load(out / "samples.json")
    compare("per-observation precision/reuse routes",
            [{key: row[key] for key in ROUTE_KEYS} for row in samples],
            load(reference / "routes.json"))

    status = load(out / "status.json")
    graph = status["flashrt_graphs"]
    if status["observations"] != 9 or status["status"] != "PASS" or graph["replays"] < 1:
        raise ValueError("The full FlashRT Graph did not replay all matched observations")
    with np.load(out / "actions.npz", allow_pickle=False) as actions:
        if len(actions.files) != len(samples) or any(
            actions[row["action"]].size != ACTION_SIZE[model] or
            not np.isfinite(actions[row["action"]]).all() for row in samples
        ):
            raise ValueError("Invalid returned public actions")
    combined = [row for row in samples if row["arm"] == "combined" and row["mode"] == "graph"]
    expected = {"step", "chunk"}
    if len(combined) != 18 or not expected.issubset({route for row in combined for route in row["routes"]}):
        raise ValueError("The original adjacent-step and cross-query reuse were not both observed")
    modules = ["combined", "controller", "runtime", "fastpath",
               "flash_rt.core.interop_graph", "flash_rt.core.fragment_slice"]
    if model == "pi05":
        modules.append("pipeline_opt")
    origins = {}
    for name in modules:
        module = sys.modules.get(name)
        if module is None:
            raise RuntimeError(f"The packed runtime did not load {name}")
        path = Path(module.__file__).resolve()
        if not path.is_relative_to(HERE / "runtime"):
            raise RuntimeError(f"Unexpected external A16 scheduling source: {path}")
        origins[name] = path.relative_to(HERE).as_posix()
    save(out / "reproduction.json", {
        "status": "PASS", "model": model, "backend": MODE[model],
        "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "observations": 9, "combined_graph_samples": len(combined),
        "combined_graph_p50_ms": float(np.median([r["ms"] for r in combined])),
        "graph_captures": graph["captures"], "graph_replays": graph["replays"],
        "graph_executor": graph["executor"], "scheduler_sources": origins,
        "reuse_routes": {route: sum(row["routes"].count(route) for row in combined)
                         for route in ("step", "chunk")},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODE)
    parser.add_argument("--workspace", type=Path, required=True,
                        help="Root holding the original model environments, checkpoints and frozen inputs")
    parser.add_argument("--artifacts", type=Path, required=True, help="Output from build.sh")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    args.workspace = args.workspace.resolve()
    args.artifacts = args.artifacts.resolve()
    if args.out is None and not args.check_only:
        parser.error("--out is required for a run")
    if args.out is not None:
        args.out = args.out.resolve()
    reference = HERE / "reference" / args.model
    study = HERE / "runtime" / load(HERE / "layout.json")["study"]
    verify(args, reference, study)
    if args.check_only:
        print(f"{args.model}: frozen fixtures and original A16 device binaries verified")
    else:
        execute(args, reference, study)


if __name__ == "__main__":
    main()

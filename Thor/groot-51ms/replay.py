#!/usr/bin/env python3
"""Build and replay the GR00T N1.7 four-step graph with explicit external assets."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


MODEL = Path(__file__).resolve().parent
CORE = MODEL.parents[1] / "Kernal"
sys.path.insert(0, str(CORE))
from thor_residual import prepare_residual_library
from workspace import Assets


def verify_source():
    config = json.loads((MODEL / "dispatch.json").read_text())
    if len(config["coarse_w2_slots"]) != 12 or not config["attention"] or not config["fused_bias"]:
        raise ValueError("Incomplete GR00T kernel dispatch")
    for name in ("router_weights.py", "native_inputs.py", "planes.py", "workspace.py"):
        if not (CORE / name).is_file():
            raise FileNotFoundError(CORE / name)
    for name in ("pack_nk_window", "dense_2sm", "single_bank", "bank_fast", "qg128_action_chain"):
        if not (CORE / "kernels" / f"{name}.cu").is_file():
            raise FileNotFoundError(CORE / "kernels" / f"{name}.cu")
    for path in (MODEL / "runtime").glob("*.py"):
        compile(path.read_bytes(), str(path), "exec")
    for name in ("groot.cpp", "python_call.hpp", "qmq_bindings.py"):
        path = CORE / "bindings" / name
        if not path.is_file():
            raise FileNotFoundError(path)


def build(assets, work):
    cutlass = assets.path("cutlass")
    nvcc = assets.path("nvcc", required=False) or os.environ.get("NVCC") or shutil.which("nvcc")
    if not nvcc:
        raise ValueError("Supply nvcc in the asset configuration, NVCC or PATH")
    subprocess.run(["bash", str(MODEL / "build.sh"), str(work), str(cutlass), str(nvcc)], check=True)


def runtime_environment(assets, work):
    flashrt = assets.path("flashrt_runtime")
    paths = [MODEL / "runtime", CORE, flashrt, *assets.paths("python_paths")]
    return {
        "PYTHONPATH": os.pathsep.join(map(str, paths)),
        "FLASHRT_FRAGMENT_CATALOG": str(assets.path("fragment_catalog")),
        "LINGBOT_FA4_SRC": str(assets.path("fa4_source")),
        "CUTE_DSL_ARCH": "sm_101a",
        "TRITON_CACHE_DIR": str(work / "triton"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "NO_ALBUMENTATIONS_UPDATE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "OMP_NUM_THREADS": "2",
    }


def prepare_session(assets, work, arm="D2"):
    native = assets.path("native_dir", required=False)
    if native is None:
        build(assets, work)
    else:
        (work / "build").symlink_to(native, target_is_directory=True)
    env = {**runtime_environment(assets, work), **prepare_residual_library(assets, work, arm)}
    return MODEL / "runtime/serve.py", env


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "Required asset paths for replay: checkpoint, processor, request_manifest, "
            "router_calibration, depth_plan, flashrt_runtime (SM110a FlashRT package parent "
            "with GR00T slice_pipeline and fragment_slice), "
            "fragment_catalog, fa4_source, cutlass. Optional: nvcc, python_paths (array), "
            "python, launcher (command array), gpu_lock. Build-only requires cutlass and an available nvcc."
        ),
    )
    ap.add_argument("--assets", type=Path, help="external assets JSON; relative paths resolve from that file")
    ap.add_argument("--work-dir", type=Path, help="new directory for compiled libraries and the replay receipt")
    ap.add_argument("--query-index", type=int, default=0)
    ap.add_argument("--benchmark", action="store_true", help="Time the complete frozen request set")
    ap.add_argument("--arm", choices=("D1", "D2"), default="D2")
    ap.add_argument("--verify-only", action="store_true", help="validate repository sources and dispatch configuration")
    ap.add_argument("--build-only", action="store_true")
    args = ap.parse_args()
    if args.verify_only:
        verify_source()
        print("Verified GR00T source and dispatch configuration.")
        return
    if args.assets is None or args.work_dir is None:
        ap.error("--assets and --work-dir are required to build or replay")
    config = args.assets.resolve(strict=True)
    assets = Assets.load(config, model="groot_n17")
    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=False)
    if args.build_only:
        build(assets, work)
        return
    script, env = prepare_session(assets, work, args.arm)
    selection = "benchmark" if args.benchmark else args.query_index
    assets.run_python(script, (config, work, selection, args.arm), env)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Build or run the PI0.5 full-token policy with its live 55-slot GPU router."""
import argparse
import ast
import json
import os
from pathlib import Path
import subprocess
import sys


MODEL = Path(__file__).resolve().parent
CORE = MODEL.parents[1] / "Kernal"
sys.path.insert(0, str(CORE))
from thor_residual import prepare_residual_library
from workspace import Assets

SPEC = json.loads((MODEL / "manifest.json").read_bytes())


def verify():
    sources = [MODEL / "schedule/policy.py", MODEL / "build.sh"]
    sources += [CORE / name for name in ("planes.py", "router_helpers.py", "router_weights.py", "native_inputs.py")]
    sources += [CORE / "kernels" / name for name in SPEC["shared_kernels"]]
    for path in sources:
        if not path.is_file():
            raise FileNotFoundError(path)
    for path in (MODEL / "schedule").glob("*.py"):
        ast.parse(path.read_bytes(), filename=str(path))
    actions = json.loads((MODEL / "config/action.json").read_bytes())
    if len(actions)!=4 or any(set(table)!={"2","4","6","8"} for table in actions.values()):
        raise ValueError("Incomplete PI0.5 action dispatch table")
    if len(SPEC["native_libraries"])!=18:
        raise ValueError("Incomplete PI0.5 native library list")


def check_native(native):
    for name in SPEC["native_libraries"]:
        if not (native / name).is_file():
            raise FileNotFoundError(native / name)


def build(native, assets):
    flash = assets.path("flashrt")
    cutlass = assets.path("cutlass")
    native.mkdir(parents=True, exist_ok=False)
    subprocess.run(["bash", str(MODEL / "build.sh"), str(native), str(flash), str(cutlass)],
                   env=assets.build_env(), check=True)
    check_native(native)


def runtime_environment(assets, output):
    tokenizer = assets.path("tokenizer")
    flash = assets.path("flashrt")
    python_paths = assets.paths("python_paths")
    search = [MODEL / "schedule", CORE, *python_paths, flash]
    env = {
        "PYTHONPATH":os.pathsep.join(map(str, search)),
        "LINGBOT_FA4_SRC":str(flash / "csrc/attention/flash_attn_4_src"),
        "CUTE_DSL_ARCH":"sm_101a",
        "FLASH_RT_PALIGEMMA_TOKENIZER":str(tokenizer),
        "TRITON_CACHE_DIR":str(output / "compiler-cache"),
        "HF_HUB_OFFLINE":"1", "TRANSFORMERS_OFFLINE":"1", "PYTHONDONTWRITEBYTECODE":"1",
        "TOKENIZERS_PARALLELISM":"false", "OMP_NUM_THREADS":"1", "MKL_NUM_THREADS":"1",
    }
    if cuda_home := assets.path("cuda_home", required=False):
        env["CUDA_HOME"] = str(cuda_home)
    return env


def prepared_native(assets, output, native=None):
    if native is None:
        native = assets.path("native_dir", required=False)
    if native is None:
        native = output / "native"
        build(native, assets)
    else:
        check_native(native)
    return native


def prepare_session(assets, work, arm="D2"):
    native = prepared_native(assets, work)
    env = {**runtime_environment(assets, work), **prepare_residual_library(assets, work, arm),
           "QMQ_PI05_NATIVE": str(native)}
    return MODEL / "schedule/policy.py", env


def run(output, assets, native, audit, arm="D2"):
    checkpoint = assets.path("checkpoint")
    manifest = assets.path("request_manifest")
    output.mkdir(parents=True, exist_ok=False)
    native = prepared_native(assets, output, native)
    env = {**runtime_environment(assets, output), **prepare_residual_library(assets, output, arm)}
    args = ["--native",native,"--output",output,"--checkpoint",checkpoint,"--requests",manifest,"--arm",arm]
    if audit:
        args.append("--audit")
    assets.run_python(MODEL / "schedule/policy.py", args, env)
    print(output / "status.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "Asset paths resolve relative to the assets JSON. Running requires checkpoint (PI0.5 PyTorch "
        "directory), request_manifest (referencing a sibling observation NPZ), tokenizer and flashrt "
        "(source with its native modules and FA4). Building also requires cutlass. Optional keys: "
        "python_paths (extra dependency directories), cuda_home, nvcc, python, launcher, gpu_lock. "
        "Run from the active model environment, or set its launcher and interpreter in the assets file."
    ))
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--verify",action="store_true",help="Check the packaged application and core")
    action.add_argument("--build",type=Path,metavar="NEW_DIR",help="Build native libraries into a fresh directory")
    action.add_argument("--run",type=Path,metavar="NEW_DIR",help="Run the full policy into a fresh output directory")
    parser.add_argument("--assets",type=Path,help="External asset-path configuration")
    parser.add_argument("--native-dir",type=Path,help="Use an explicitly supplied PI0.5 native build")
    parser.add_argument("--audit",action="store_true",help="Also save per-query routes, timings and forced-width actions")
    parser.add_argument("--arm", choices=("D1", "D2"), default="D2")
    args=parser.parse_args()
    if args.verify:
        verify()
        print("PI0.5 source and dispatch checks passed")
        return
    if args.assets is None:
        parser.error("--assets is required for --build and --run")
    if args.build and (args.native_dir or args.audit):
        parser.error("--native-dir and --audit apply to --run")
    assets=Assets.load(args.assets, model="pi05")
    if args.build:
        build(args.build.expanduser().resolve(),assets)
    else:
        native=args.native_dir.expanduser().resolve(strict=True) if args.native_dir else None
        run(args.run.expanduser().resolve(),assets,native,args.audit,args.arm)


if __name__=="__main__":
    main()

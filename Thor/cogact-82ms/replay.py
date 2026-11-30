#!/usr/bin/env python3
"""Build or run the fixed CogACT-Base mixed-precision CUDA graph on Thor."""
import argparse
import ast
import json
import os
from pathlib import Path
import subprocess
import sys

PACKAGE=Path(__file__).resolve().parent
CORE=PACKAGE.parents[1]/"Kernal"
sys.path.insert(0,str(CORE))
sys.path.insert(0,str(PACKAGE/"cogact"))
from thor_residual import prepare_residual_library
from workspace import Assets
from layout import projection_plan, route_labels

CONFIG=json.loads((PACKAGE/"config.json").read_text(encoding="utf8"))
REQUIRED=("checkpoint","tokenizer","cogact_source","openvla_source","request_manifest","flashrt","cutlass")
LIBRARIES=("router.so","slices.so","strict-padding.so","action-chain.so","liblive_qg128.so","libactivation_vec.so",
           "liblive_nvfp4.so","liblow.so","libbias.so","libfp4_tiles.so","libcogact_opt.so","libcogact_qkvo_gemm.so",
           "libqmq_slice_policy_sm110a.so","lt.so","libpix.so","norm.so","gate.so","norm-oracle.so")


def verify():
    config=CONFIG
    banks=projection_plan(config)["declared_banks"]
    if len(banks)!=389 or sum(len(b["members"]) for b in banks)!=485 or len(route_labels(config))!=93:
        raise ValueError("CogACT model layout changed")
    if len(config["router_thresholds"])!=93 or not all(len(row)==3 for row in config["router_thresholds"]):
        raise ValueError("Expected three ordered cutoffs for each live router slot")
    if any(row!=sorted(row) for row in config["router_thresholds"]):
        raise ValueError("Router thresholds are out of order")
    for file in PACKAGE.rglob("*.py"):
        ast.parse(file.read_text(encoding="utf8"),filename=str(file))
    for file in (CORE/"workspace.py",CORE/"native_inputs.py",CORE/"planes.py",CORE/"router_weights.py",
                 CORE/"router_helpers.py",CORE/"kernels/qg128_action_chain.cu",PACKAGE/"build.sh"):
        if not file.is_file():raise FileNotFoundError(file)


def build_native(assets,dest):
    dest.mkdir(parents=True,exist_ok=False)
    subprocess.run(["bash",str(PACKAGE/"build.sh"),str(dest),str(assets.path("flashrt")),str(assets.path("cutlass"))],
                   env=assets.build_env(),check=True)
    verify_build(dest)


def verify_build(dest):
    for name in LIBRARIES:
        if not (dest / name).is_file():
            raise FileNotFoundError(dest / name)


def prepared_native(assets, run, build=None):
    build = build or assets.path("native_dir", required=False)
    if build is None:
        build = run / "build"
        build_native(assets, build)
    else:
        verify_build(build)
    return build


def runtime_environment(assets, build):
    pythonpath = [CORE, PACKAGE / "frontend", PACKAGE, assets.path("flashrt"), *assets.paths("python_paths")]
    return {"PYTHONPATH": os.pathsep.join(map(str, pythonpath)), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
            "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "4",
            "QMQ_POLICY_KERNEL_LIB": str(build / "libqmq_slice_policy_sm110a.so"),
            "QG128_ROUTER_GRAPH_LIBRARY": str(build / "router.so")}


def prepare_session(assets, work, arm="D2"):
    native = prepared_native(assets, work)
    env = {**runtime_environment(assets, native), "QMQ_COGACT_NATIVE": str(native),
           **prepare_residual_library(assets, work, arm, source=PACKAGE / "cogact/residual.cu")}
    return PACKAGE / "cogact/run_model.py", env


def main():
    parser=argparse.ArgumentParser(description=__doc__,epilog="Asset JSON keys: checkpoint, tokenizer, cogact_source, openvla_source, request_manifest, flashrt and cutlass. Optional keys: nvcc, python_paths, launcher, python and gpu_lock. Paths are relative to the JSON file unless absolute. The launcher must mount the checkout, asset paths and output directory at the same paths.")
    actions=parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--verify",action="store_true",help="Verify the source layout and router configuration")
    actions.add_argument("--build",metavar="NEW_BUILD",type=Path,help="Compile the model's native libraries into a new directory")
    actions.add_argument("--run",metavar="NEW_RUN",type=Path,help="Build and replay three complete CPU-to-CPU passes over the supplied observations")
    parser.add_argument("--assets",type=Path,help="JSON file containing the external asset locations")
    parser.add_argument("--built",type=Path,help="Use a matching native directory previously made by --build")
    parser.add_argument("--arm", choices=("D1", "D2"), default="D2")
    args=parser.parse_args()
    if args.verify:
        verify()
        print("Verified CogACT static layout: 389 physical banks, 485 logical projections and 93 live route slots")
        return
    if args.assets is None:parser.error("--assets is required to build or run")
    assets=Assets.load(args.assets, model="cogact")
    if args.build:
        if args.built:parser.error("--built applies only to --run")
        build_native(assets,args.build.expanduser().resolve());return
    for key in REQUIRED:
        assets.path(key)
    run=args.run.expanduser().resolve();run.mkdir(parents=True,exist_ok=False)
    build = prepared_native(assets, run, args.built.expanduser().resolve(strict=True) if args.built else None)
    env = {**runtime_environment(assets, build),
           **prepare_residual_library(assets, run, args.arm, source=PACKAGE / "cogact/residual.cu")}
    assets.run_python(PACKAGE / "cogact/run_model.py", (assets.file, run, build, args.arm), env)
    result=json.loads((run/"strict-precision.json").read_bytes())
    if result["wrong_tier_receipts"] or result["total_unforced_slots"]!=93*result["timed_queries"]:
        raise ValueError("Strict native receipts failed")
    print(run/"status.json")


if __name__=="__main__":main()

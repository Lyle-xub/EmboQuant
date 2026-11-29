#!/usr/bin/env python3
"""Build or run the fixed CogACT-Base mixed-precision CUDA graph on Thor."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

PACKAGE=Path(__file__).resolve().parent
CORE=PACKAGE.parent/"core"
sys.path.insert(0,str(CORE))
sys.path.insert(0,str(PACKAGE/"cogact"))
from workspace import Assets, digest
from layout import projection_plan, route_labels

CONFIG=json.loads((PACKAGE/"config.json").read_text(encoding="utf8"))
REQUIRED=("checkpoint","tokenizer","cogact_source","openvla_source","request_manifest","flashrt","cutlass")
LIBRARIES=("router.so","slices.so","strict-padding.so","action-chain.so","liblive_qg128.so","libactivation_vec.so",
           "liblive_nvfp4.so","liblow.so","libbias.so","libfp4_tiles.so","libcogact_opt.so","libcogact_qkvo_gemm.so",
           "libflashrt_slice_policy_sm110a.so","lt.so","libpix.so","norm.so","gate.so","norm-oracle.so")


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


def source_digest():
    h=hashlib.sha256()
    files=sorted(p for p in PACKAGE.rglob("*") if p.is_file() and p.suffix in (".py",".cu",".cuh",".cpp",".sh"))
    for f in [*files,CORE/"kernels/qg128_action_chain.cu"]:
        h.update(f.relative_to(PACKAGE.parent).as_posix().encode());h.update(bytes.fromhex(digest(f)))
    return h.hexdigest()


def build_native(assets,dest):
    dest.mkdir(parents=True,exist_ok=False)
    subprocess.run(["bash",str(PACKAGE/"build.sh"),str(dest),str(assets.path("flashrt")),str(assets.path("cutlass"))],
                   env=assets.build_env(),check=True)
    proof={"sources":source_digest(),"libraries":{name:digest(dest/name) for name in LIBRARIES}}
    (dest/"native.json").write_text(json.dumps(proof,indent=2)+"\n")


def verify_build(dest):
    ref=json.loads((dest/"native.json").read_bytes())
    if ref["sources"]!=source_digest() or set(ref["libraries"])!=set(LIBRARIES):
        raise ValueError("Build provenance differs from the current CogACT source")
    for name,expected in ref["libraries"].items():
        if digest(dest/name)!=expected:raise ValueError(f"Changed native library: {name}")


def main():
    parser=argparse.ArgumentParser(description=__doc__,epilog="Asset JSON keys: checkpoint, tokenizer, cogact_source, openvla_source, request_manifest, flashrt and cutlass. Optional keys: nvcc, python_paths, launcher, python and gpu_lock. Paths are relative to the JSON file unless absolute. The launcher must mount the checkout, asset paths and output directory at the same paths.")
    actions=parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--verify",action="store_true",help="Verify the source layout and router configuration")
    actions.add_argument("--build",metavar="NEW_BUILD",type=Path,help="Compile the model's native libraries into a new directory")
    actions.add_argument("--run",metavar="NEW_RUN",type=Path,help="Build and replay three complete CPU-to-CPU passes over the supplied observations")
    parser.add_argument("--assets",type=Path,help="JSON file containing the external asset locations")
    parser.add_argument("--built",type=Path,help="Use a matching native directory previously made by --build")
    args=parser.parse_args()
    verify()
    if args.verify:
        print("Verified CogACT static layout: 389 physical banks, 485 logical projections and 93 live route slots")
        return
    if args.assets is None:parser.error("--assets is required to build or run")
    assets=Assets.load(args.assets)
    if args.build:
        if args.built:parser.error("--built applies only to --run")
        build_native(assets,args.build.expanduser().resolve());return
    for key in REQUIRED:assets.path(key)
    checkpoint=assets.path("checkpoint")
    if checkpoint.is_dir():checkpoint=checkpoint/"checkpoints/CogACT-Base.pt"
    if digest(checkpoint)!=CONFIG["checkpoint"]["checkpoint_sha256"]:raise ValueError("CogACT checkpoint checksum mismatch")
    run=args.run.expanduser().resolve();run.mkdir(parents=True,exist_ok=False)
    if args.built:
        build=args.built.expanduser().resolve(strict=True);verify_build(build)
    else:
        build=run/"build";build_native(assets,build)
    pythonpath=[CORE,PACKAGE/"frontend",PACKAGE,assets.path("flashrt"),*assets.paths("python_paths")]
    env={"PYTHONPATH":os.pathsep.join(map(str,pythonpath)),"HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1",
         "PYTHONDONTWRITEBYTECODE":"1","OMP_NUM_THREADS":"4","FLASHRT_POLICY_KERNEL_LIB":str(build/"libflashrt_slice_policy_sm110a.so"),
         "QG128_ROUTER_GRAPH_LIBRARY":str(build/"router.so")}
    assets.run_python(PACKAGE/"cogact/run_model.py",[assets.file,run,build],env)
    result=json.loads((run/"strict-precision.json").read_bytes())
    if result["wrong_tier_receipts"] or result["total_unforced_slots"]!=93*result["timed_queries"]:
        raise ValueError("Strict native receipts failed")
    print(run/"status.json")


if __name__=="__main__":main()

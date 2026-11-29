#!/usr/bin/env python3
"""Stage, build and run the selected GR00T D2 graph on the installed Thor environment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess


PACKAGE = Path(__file__).resolve().parent
BASE = Path("vla-full-query-20261128")
RUNS = BASE/"Results/comparison-thor"
V1 = RUNS/"20261128-v1"
GUARD = RUNS/"20261129-pi05-live-router-d-v3"


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source,"sha256").hexdigest()


def verify(qmq,manifest):
    for relative,expected in manifest["source"].items():
        if digest(PACKAGE/relative)!=expected:
            raise ValueError(f"Package checksum mismatch: {relative}")
    for item in manifest["shared_qmq_files"]:
        if digest(qmq/item["path"])!=item["sha256"]:
            raise ValueError(f"Shared QMQ source checksum mismatch: {item['path']}")


def stage(xubo,work,qmq,manifest):
    if not work.is_relative_to(xubo) or work==xubo or work.exists():
        raise ValueError("Choose a fresh directory inside the Xubo NGC mount")
    for item in manifest["thor_assets"].values():
        if digest(xubo/item["path"])!=item["sha256"]:
            raise ValueError(f"Installed Thor asset checksum mismatch: {item['path']}")
    flash=xubo/V1/"source/FlashRT-upstream"
    commit=subprocess.check_output(["git","-C",str(flash),"rev-parse","HEAD"],text=True).strip()
    if commit!=manifest["flashrt_git"]: raise ValueError(f"Unexpected FlashRT revision {commit}")
    for name in (V1/"inputs/manifest.json",V1/"checkpoints/groot-libero_10",GUARD/"source/gpu-guard.sh",
                 BASE/"a16-gr-cog-optin-20261128/capsule",Path("groot/.venv/bin/python"),Path("bin/ngc")):
        if not (xubo/name).exists(): raise FileNotFoundError(xubo/name)
    fixture=json.loads((xubo/V1/"inputs/manifest.json").read_bytes())
    if fixture["archive_sha256"]!=manifest["fixture_sha256"]:
        raise ValueError("Unexpected GR00T query archive")
    work.mkdir(parents=True)
    for name in manifest["source"]:
        dest=work/"code"/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(PACKAGE/name,dest)
    shutil.copyfile(PACKAGE/"manifest.json",work/"code/manifest.json")
    for item in manifest["shared_qmq_files"]:
        dest=work/item["destination"]
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(qmq/item["path"],dest)
    (work/"source/router-calibration.json").symlink_to((xubo/manifest["thor_assets"]["router_calibration"]["path"]).resolve())


def replay(xubo,work,index):
    subprocess.run(["bash",str(work/"code/build.sh"),str(work),str(xubo)],check=True)
    shared=xubo/V1/"source"
    flash=shared/"FlashRT-upstream"
    deps=shared/"flashrt-c-deps"
    guard=xubo/GUARD
    args=["bash",str(guard/"source/gpu-guard.sh"),str(guard),str(xubo/"bin/ngc"),"groot","env",
          f"PYTHONPATH={os.pathsep.join(map(str,(work/'code/runtime',shared,deps,deps/'nvidia_cutlass_dsl/python_packages',flash)))}",
          f"LINGBOT_FA4_SRC={flash/'csrc/attention/flash_attn_4_src'}","CUTE_DSL_ARCH=sm_101a",
          f"TRITON_CACHE_DIR={work/'triton'}","PYTHONDONTWRITEBYTECODE=1","HF_HUB_OFFLINE=1","TRANSFORMERS_OFFLINE=1",
          "NO_ALBUMENTATIONS_UPDATE=1","TOKENIZERS_PARALLELISM=false","OMP_NUM_THREADS=2",
          str(xubo/"groot/.venv/bin/python"),"-B","-u",str(work/"code/runtime/serve.py"),str(xubo),str(work),str(index)]
    subprocess.run(["flock","/tmp/xubo-live-slices-r1.lock",*args],check=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--qmq-root",type=Path,default=PACKAGE.parents[1])
    ap.add_argument("--xubo-root",type=Path,default=Path.home()/"Xubo")
    ap.add_argument("--work-dir",type=Path,help="new directory inside the Thor Xubo mount")
    ap.add_argument("--query-index",type=int,default=0)
    ap.add_argument("--verify-only",action="store_true",help="validate package and shared repository source hashes")
    ap.add_argument("--stage-only",action="store_true",help="prepare the fresh runnable workspace without executing it")
    args=ap.parse_args()
    manifest=json.loads((PACKAGE/"manifest.json").read_bytes())
    qmq=args.qmq_root.resolve()
    verify(qmq,manifest)
    if args.verify_only:
        print("Verified GR00T D2 source and shared QMQ files.")
        return
    if args.work_dir is None: ap.error("--work-dir is required for staging and replay")
    xubo,work=args.xubo_root.resolve(),args.work_dir.resolve()
    stage(xubo,work,qmq,manifest)
    if not args.stage_only: replay(xubo,work,args.query_index)


if __name__=="__main__":
    main()

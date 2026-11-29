#!/usr/bin/env python3
"""Verify or stage the 81.781 ms CogACT source, then optionally build and replay on Thor."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess


PACKAGE = Path(__file__).resolve().parent
MANIFEST = json.loads((PACKAGE/"reference/manifest.json").read_bytes())
BASE = Path("vla-full-query-20261128")
CMP = BASE/"Results/comparison-thor"
V1 = CMP/"20261128-v1"
V7 = CMP/"20261129-thor-gr-cog-single-v7/cogact"
WORK = BASE/"a16-gr-cog-optin-20261128"
CAPSULE = WORK/"capsule"
SBQ = CMP/"20261128-sbq-v2/source/cogact-sbq-sm110a-matched-v3"
GUARD = CMP/"20261129-pi05-live-router-d-v3/source"
PACKAGES = ("cogact","cogact_ffn","cogact_lt","cogact_pixels","cogact_fp8_fusion")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def verify_source():
    for name,expected in MANIFEST["source_files"].items():
        if digest(PACKAGE/name)!=expected:
            raise ValueError(f"Source checksum differs at {name}")


def link(target,source,require=True):
    if require and not source.exists():
        raise FileNotFoundError(f"Missing external asset {source}")
    target.parent.mkdir(parents=True,exist_ok=True)
    target.symlink_to(source.resolve())


def stage(xubo,root):
    if not root.is_relative_to(xubo) or root==xubo:
        raise ValueError("Choose a fresh child of the Xubo mount so the NGC CogACT session can read it")
    if root.exists():
        raise FileExistsError(f"Use a new workspace: {root}")
    for entry in MANIFEST["external_file_checks"].values():
        obj=xubo/entry["origin_relative_to_xubo"]
        if not obj.is_file() or digest(obj)!=entry["sha256"]:
            raise ValueError(f"Missing or changed external dependency: {obj}")
    required=(Path("cogact"),Path("profiling-v3"),BASE/"checkpoints/cogact",
              V1/"inputs",V1/"source/FlashRT-upstream",V1/"source/cutlass-da5e086-thor-headers",
              CAPSULE,V7/"qkvo/port-setup/flashrt-opt-in",V7/"B-BF16-r2",WORK/"thor_a16_pi05_optin.py")
    for item in required:
        if not (xubo/item).exists(): raise FileNotFoundError(xubo/item)
    ngc=(xubo/"bin/ngc").resolve(strict=True)
    root.mkdir(parents=True)
    campaign=root/"campaign"
    for name in PACKAGES:
        shutil.copytree(PACKAGE/name,campaign/name)
    shutil.copytree(PACKAGE/"frontend",campaign/"frontend")
    for item in required:
        link(root/item,xubo/item)
    # NGC derives its bind mount and container work directory from argv[0].
    # Call the actual launcher by its canonical path, including when this
    # workspace itself lives below the original Xubo mount.
    (root/"bin").mkdir()
    bridge=root/"bin/ngc"
    bridge.write_text('#!/usr/bin/env bash\nexec '+shlex.quote(str(ngc))+' "$@"\n')
    bridge.chmod(0o755)
    link(root/SBQ,campaign/"frontend")
    link(root/GUARD/"gpu-guard.sh",campaign/"frontend/gpu-guard.sh")
    native=campaign/"platform-kernels"
    native.mkdir()
    link(root/V7/"build",native)
    link(root/WORK/"libflashrt_slice_policy_sm110a.so",native/"libflashrt_slice_policy_sm110a.so",require=False)
    (root/"staged.json").write_text(json.dumps({"reference_arm":MANIFEST["reference_arm"],"source_snapshot":"src-s03",
        "model_asset_root":str(xubo),"campaign":str(campaign)},indent=2))
    return campaign


def prepare_binaries(root,xubo,reuse):
    campaign=root/"campaign"
    for name in MANIFEST["reference_native_binaries"]:
        if os.path.lexists(campaign/name):
            raise FileExistsError(f"Native binaries already exist. Use a new workspace instead of replacing {campaign/name}")
    if reuse:
        for name,row in MANIFEST["reference_native_binaries"].items():
            actual=xubo/row["origin_relative_to_xubo"]
            if not actual.is_file() or digest(actual)!=row["sha256"]:
                raise ValueError(f"Cannot reuse the measured binary {actual}")
            link(campaign/name,actual)
        shutil.copyfile(PACKAGE/"donors/qg128_port_consumers.cu",campaign/"cogact_fp8_fusion/build-01/qg128_port_consumers.cu")
    else:
        subprocess.run(["bash",str(PACKAGE/"build.sh"),str(campaign),str(root/V1/"source/FlashRT-upstream"),
                        str(root/V1/"source/cutlass-da5e086-thor-headers")],check=True)
    recorded={k:digest(campaign/k) for k in MANIFEST["reference_native_binaries"]}
    (root/"runtime-sha256.json").write_text(json.dumps(recorded,indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__,epilog=
        "Reference Thor: python3 replay.py --run ~/Xubo/strict82-replay-01 --reuse-reference. "
        "Drop --reuse-reference to build the native project kernels with CUDA 13.")
    actions=parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--verify",action="store_true",help="Check the release source manifest on any host")
    actions.add_argument("--stage",type=Path,metavar="NEW_WORKSPACE",help="Validate dependencies and create an isolated Thor workspace")
    actions.add_argument("--run",type=Path,metavar="NEW_WORKSPACE",help="Stage, prepare native libraries and run the original 24-query benchmark")
    actions.add_argument("--run-staged",type=Path,metavar="WORKSPACE",help="Build/reuse libraries and replay an untouched previously staged workspace")
    parser.add_argument("--xubo-root",type=Path,default=Path.home()/"Xubo",help="External model/checkpoint/NGC workspace")
    parser.add_argument("--reuse-reference",action="store_true",help="Use local archived binaries only when their SHA-256 matches the measurement")
    args=parser.parse_args()
    verify_source()
    if args.verify:
        print(f"Verified {len(MANIFEST['source_files'])} source/configuration files for {MANIFEST['reference_arm']}")
        return
    root=(args.stage or args.run or args.run_staged).expanduser().resolve()
    xubo=args.xubo_root.expanduser().resolve(strict=True)
    if args.run_staged:
        state=json.loads((root/"staged.json").read_bytes())
        if (state["model_asset_root"]!=str(xubo) or not root.is_relative_to(xubo) or
                state["reference_arm"]!=MANIFEST["reference_arm"]):
            raise ValueError("The staged workspace differs from this release")
    else:
        stage(xubo,root)
    if args.stage:
        print(f"Staged {root}")
        return
    prepare_binaries(root,xubo,args.reuse_reference)
    source=root/"campaign/cogact"
    environment={**os.environ,"COGACT_CAMPAIGN_SOURCE":str(source),"COGACT_CODE":str(source),"COGACT_PROFILE":"1"}
    subprocess.run(["bash",str(source/"run.sh"),"reference-replay",MANIFEST["mode"]],env=environment,check=True)
    evidence=source/"reference-replay/strict-precision.json"
    precision=json.loads(evidence.read_bytes())
    if precision["wrong_tier_receipts"] or precision["total_unforced_slots"]!=2232:
        raise ValueError("Strict native width receipts failed")
    print(source/"reference-replay/status.json")


if __name__=="__main__":
    main()

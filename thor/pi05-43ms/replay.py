#!/usr/bin/env python3
"""Verify, stage or execute the selected full-token PI0.5 policy on NVIDIA Thor."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess


SOURCE=Path(__file__).resolve().parent
MANIFEST=json.loads((SOURCE/"manifest.json").read_bytes())


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def stage(root,xubo,shared):
    if root.exists() or root==xubo or not root.is_relative_to(xubo):
        raise ValueError("Choose a fresh directory inside the Xubo NGC bind mount")
    for item in MANIFEST["external_inputs"].values():
        if digest(xubo/item["reference"])!=item["sha256"]:
            raise ValueError(f"Frozen external input differs: {item['reference']}")
    runtime=root/"runtime"
    runtime.mkdir(parents=True)
    shutil.copytree(SOURCE/"schedule",runtime/"source")
    shutil.copytree(SOURCE/"config",runtime/"config")
    shutil.copyfile(shared/"cogact/router_helpers.py",runtime/"source/router_helpers.py")
    shutil.copyfile(shared/"cogact/mlp-weights.npz",runtime/"config/mlp-weights.npz")
    (runtime/"build").mkdir()
    (root/"output").mkdir()
    for name,item in MANIFEST["external_inputs"].items():
        target=runtime/name
        target.parent.mkdir(exist_ok=True,parents=True)
        target.symlink_to((xubo/item["reference"]).resolve(strict=True))
    source=xubo/"vla-full-query-20261128/Results/comparison-thor/20261129-pi05-live-router-d-v3/checkpoints"
    (runtime/"checkpoints").symlink_to(source.resolve(strict=True))
    return runtime


def run(root,xubo,reuse,shared):
    runtime=stage(root,xubo,shared)
    out=root/"output"
    archive=xubo/"vla-full-query-20261128/Results/comparison-thor"
    flash=archive/"20261128-v1/source/FlashRT-upstream"
    deps=archive/"20261128-v1/source/flashrt-c-deps"
    port=xubo/"vla-full-query-20261128/a16-p5-opt-in-20261128"
    previous=archive/"20261129-pi05-live-router-d-v3"
    if reuse:
        for name,item in MANIFEST["reference_binaries"].items():
            lib=(xubo/item["reference"]).resolve(strict=True)
            if digest(lib)!=item["sha256"]: raise ValueError(f"Measured binary mismatch: {name}")
            (out/name if name=="prefix-cache.so" else runtime/name).symlink_to(lib)
    else:
        cutlass=Path(os.environ.get("CUTLASS_PATH",archive/"20261128-v1/source/cutlass-da5e086-thor-headers"))
        subprocess.run(["bash",str(SOURCE/"build.sh"),str(runtime),str(out),str(flash),str(cutlass)],check=True)
    env=dict(
        PYTHONPATH=os.pathsep.join(map(str,(runtime/"source",port/"capsule/adapters",deps,
                                            deps/"nvidia_cutlass_dsl/python_packages",flash))),
        LINGBOT_FA4_SRC=str(flash/"csrc/attention/flash_attn_4_src"),CUTE_DSL_ARCH="sm_101a",
        CUDA_HOME="/usr/local/cuda-13.0",PI05_A16_OVERLAY=str(archive/"20261128-v1/provenance/pi05-a16-pi05-v3/flashrt-opt-in"),
        FLASHRT_FRAGMENT_CATALOG=str(port/"pi05-sm110a-catalog/catalog.json"),VLA_PREVIOUS=str(port/"capsule/quantization"),
        TRITON_CACHE_DIR=str(root/"compiler-cache"),THOR_COMPACT_STORE="scalar",
        FLASH_RT_PALIGEMMA_TOKENIZER=str(xubo/"pi05/config-libero/paligemma_tokenizer.model"),
        NO_ALBUMENTATIONS_UPDATE="1",PYTHONDONTWRITEBYTECODE="1",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
    subprocess.run(["flock","/tmp/xubo-live-slices-r1.lock","bash",str(previous/"source/gpu-guard.sh"),
                    str(previous),str(xubo/"bin/ngc"),"pi05","env",*(f"{k}={v}" for k,v in env.items()),
                    "env/bin/python","-B","-u",str(runtime/"source/optimize_current.py"),str(runtime),str(out)],check=True)
    status=json.loads((out/"status.json").read_bytes())
    records=json.loads((out/"route-live.json").read_bytes())["observed"]
    if status.get("status")!="PASS" or not status.get("live_d_routes") or status.get("n")!=24 or len(records)!=24:
        raise ValueError("PI0.5 reference query count or live dispatch changed")
    if any(len(row["picked"])!=55 or row["picked"]!=row["executed"] for row in records):
        raise ValueError("Actual CUDA route differs from the live chosen depth")
    frames=[r["picked"] for r in records]
    evidence={"actions_sha256":digest(out/"actions.npy"),"forced_actions_sha256":digest(out/"forced-actions.npy"),
              "widths_sha256":hashlib.sha256(json.dumps(frames,separators=(",",":")).encode()).hexdigest()}
    reference=MANIFEST["reference_runs"][MANIFEST["selected_run"]]
    if any(v!=reference[k] for k,v in evidence.items()):
        raise ValueError(f"PI0.5 actions or widths differ from the recorded implementation: {evidence}")
    (out/"verification.json").write_text(json.dumps({"status":"PASS","slots":55,"samples":24,**evidence},indent=2))
    print(out/"status.json")


def main():
    parser=argparse.ArgumentParser(description=__doc__,epilog=
        "python3 replay.py --run ~/Xubo/pi05-replay-01 --reuse-reference")
    a=parser.add_mutually_exclusive_group(required=True)
    a.add_argument("--verify",action="store_true")
    a.add_argument("--stage",type=Path,metavar="FRESH_WORKSPACE")
    a.add_argument("--run",type=Path,metavar="FRESH_WORKSPACE")
    parser.add_argument("--reuse-reference",action="store_true",help="Use checksum-matching native libraries already on Thor")
    parser.add_argument("--xubo-root",type=Path,default=Path.home()/"Xubo")
    parser.add_argument("--shared-cogact",type=Path,default=SOURCE.parent/"cogact-82ms",
                        help="Sibling QMQ thor/cogact-82ms shared router definitions")
    args=parser.parse_args()
    for f,h in MANIFEST["sha256"].items():
        if digest(SOURCE/f)!=h: raise ValueError(f"Package checksum mismatch: {f}")
    shared=args.shared_cogact.expanduser().resolve(strict=True)
    for f,h in MANIFEST["shared_cogact_files"].items():
        if digest(shared/f)!=h: raise ValueError(f"Shared router checksum mismatch: {f}")
    if args.verify:
        print(f"Verified {len(MANIFEST['sha256'])} selected PI0.5 source/configuration files")
        return
    root=(args.run or args.stage).expanduser().resolve()
    xubo=args.xubo_root.expanduser().resolve(strict=True)
    if args.run:run(root,xubo,args.reuse_reference,shared)
    else:stage(root,xubo,shared)


if __name__=="__main__": main()

"""Replay native eager and the previously verified fixed FP8/BF16 D2 on hybrid fixtures."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch


FIXTURE_SHA = "8b4e487c0b47f2bb853ef155be94abf51b7e9f61d14b9421e01af81aaa767b59"


def digest(array):
    return sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--model",choices=("installed-base","libero"),required=True)
    cli.add_argument("--fixtures",type=Path)
    cli.add_argument("--repetitions",type=int,default=5)
    args = cli.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4)
    if torch.cuda.device_count()!=1 or torch.cuda.get_device_name()!="NVIDIA GeForce RTX 5090":
        raise ValueError("Expected Xubo RTX 5090")
    from reference_support import build, load_subject, measures

    args.mode="latency"
    collection=args.fixtures or args.run/"inputs/frozen-sequences.npz"
    manifest=json.loads(collection.with_suffix(".json").read_bytes())
    if sha256(collection.read_bytes()).hexdigest()!=FIXTURE_SHA or manifest["archive_sha256"]!=FIXTURE_SHA:
        raise ValueError("Incorrect frozen hybrid inputs")
    cases=[]
    with np.load(collection,allow_pickle=False) as archive:
        for i,q in enumerate(manifest["queries"]):
            raw=archive["front"][i].copy()
            noise=archive["noise"][i].copy()
            if i!=q["case"] or digest(raw)!=q["raw_front_sha256"] or digest(noise)!=q["noise_sha256"]:
                raise ValueError(("Mismatch in frozen RGB or action noise",i))
            cases.append((q,dict(agentview_image=raw),torch.from_numpy(noise)))
    if len(cases)!=20 or args.repetitions<3:
        raise ValueError("Expected complete paired fixture and repeated measurements")
    base=load_subject(args)
    engine,bank=build(base,"fp8-all-bf16")
    try:
        def infer(method,case):
            q,obs,noise=case
            torch.cuda.synchronize()
            start=perf_counter_ns()
            actions=method(obs,q["instruction"],"libero_10",initial_noise=noise)
            torch.cuda.synchronize()
            return actions.copy(),(perf_counter_ns()-start)/1.e6
        for case in cases:
            infer(engine.reference,case)
            infer(engine.warmup,case)
        rows,outputs=[],{}
        rng=np.random.default_rng(20261129)
        before=len(engine.captures)
        names=("native","fixed")
        for rep in range(args.repetitions):
            for pos,i in enumerate(rng.permutation(len(cases)).tolist()):
                case=cases[i]
                order=names if (rep+pos)%2==0 else names[::-1]
                pair={name:infer(engine.reference if name=="native" else engine.fast,case) for name in order}
                native,ms1=pair["native"]
                fixed,ms2=pair["fixed"]
                rows.append(dict(case=i,rep=rep,sequence=case[0]["sequence"],query_index=case[0]["query_index"],
                                 first_arm=order[0],native_ms=ms1,fixed_ms=ms2,**measures(native,fixed)))
                for name in names:
                    outputs[f"r{rep}-c{i}-{name}"]=pair[name][0]
        if len(engine.captures)!=before or before!=2:
            raise RuntimeError("Reference warmup/capture count changed in the measured window")
        for item in engine.capture_records:
            if item["visual_tokens"]!=256 or item["denoise_steps"]!=10 or item["observed_llama_layer_token_counts"]!=[item["total_prefix_tokens"]]*32:
                raise RuntimeError("Reference full-token graph proof failed")
        with (args.out/"timing.csv").open("x",encoding="utf-8",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        np.savez_compressed(args.out/"actions.npz",**outputs)
        t=np.array([(r["native_ms"],r["fixed_ms"]) for r in rows])
        p50,p90=np.percentile(t,[50,90],axis=0)
        result=dict(status="PASS",checkpoint=base.profile["model"],n=len(rows),frozen_inputs_sha256=FIXTURE_SHA,
                    scope="CPU raw RGB, instruction and frozen host noise to CPU physical signed-gripper actions",
                    baseline="Native publisher eager with frozen noise injected at the original sampling site",
                    fixed="Archived full-token language FP8 and BF16 DDIM10 D2, native vision",
                    captures=engine.capture_records,native_p50_ms=p50[0],native_p90_ms=p90[0],fixed_p50_ms=p50[1],
                    fixed_p90_ms=p90[1],native_to_fixed_p50_speedup=p50[0]/p50[1],
                    first8_pose_mae=float(np.mean([r["first8_pose_mae"] for r in rows])),
                    first8_gripper_mismatches=sum(r["first8_gripper_mismatches"] for r in rows))
        (args.out/"status.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        print(args.model,len(rows),"same checkpoint controls, P50s",p50.tolist(),flush=True)
    finally:
        engine.close()


if __name__ == "__main__":
    main()

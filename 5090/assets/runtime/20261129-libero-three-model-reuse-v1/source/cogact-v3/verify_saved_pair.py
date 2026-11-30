"""Verify the already recorded CogACT CPU latency, routing and paired CUDA trace."""

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def write_new(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def verify_arm(root, arm, requests, events):
    path=root/arm
    samples=read(path/"samples.json")
    warm=read(path/"timing-status.json")
    audit=read(path/"router-replay-audit.json")
    cfg=read(path/"actual-config.json")
    noise=read(path/"noise-proof.json")
    assert cfg["router_widths_locked"] and cfg["fp8_algorithms_frozen"] and cfg["router_slots"]==93
    assert warm["status"]=="TIMED_AND_AUDITED" and warm["shared_fp8_algorithm_cache"]
    assert len(samples)==warm["graph_replays"]==warm["n"]==24
    assert [row["actual_noise_sha256"] for row in noise]==[row["noise_sha256"] for row in requests]
    assert audit["locked"] and len(audit["labels"])==93 and len(audit["requests"])==len(requests)==8
    assert [row["index"] for row in audit["requests"]]==list(range(8))
    assert len(set(tuple(row["selected_widths"]) for row in audit["requests"]))==1
    matched={(row["rep"],row["index"]):row for row in samples}
    totals=Counter()
    with np.load(path/"actions.npz") as actions,np.load(path/"audit-actions.npz") as checked:
        for row in samples:
            index=row["index"]
            meta=requests[index]
            assert all(row[key]==meta[key] for key in ("sequence","frame","seed"))
            assert row["bits"]==cfg["bits"] and row["graph_replays"]==1
            assert row["action_slots"]==list(range(16)) and row["output_shape"]==[16,7]
            assert row["internal_action_shape"]==[1,16,7]
            out=actions[row["action"]]
            assert out.shape==(16,7) and np.isfinite(out).all() and digest(out)==row["output_sha256"]
            expected_slots=[e["step"] for e in row["events"] if e["route"]=="compute"]
            assert row["computed_steps"]==expected_slots
            assert row["step_hits"]==row["routes"].count("step")
            assert row["chunk_hits"]==row["routes"].count("chunk")
            assert [e["route"] for e in row["events"]]==row["routes"]
            for e in row["events"]:
                kind=e["route"]
                totals[kind]+=1
                step=e["step"]
                assert e["bits"]==row["bits"][step]
                if kind=="compute":
                    assert e["executed_blocks"]==12
                    continue
                assert arm=="D1" and e["executed_blocks"]==0
                assert e["source_sequence"]==row["sequence"] and e["source_rep"]==row["rep"]
                if kind=="step":
                    assert e["source_query"]==meta["query"] and e["source_step"]==step-1
                    source=row
                else:
                    assert kind=="chunk" and not meta["sequence_start"]
                    assert e["source_query"]==meta["query"]-1 and e["source_step"]==step
                    source=matched[row["rep"],index-1]
                prior=source["events"][e["source_step"]]
                assert prior["route"]=="compute" and prior["bits"]==e["bits"]==e["source_bits"]
            if row["rep"]==0:
                proof=audit["requests"][index]
                item=checked[row["action"]]
                assert proof["route_receipts"]==row["events"] and proof["graph_replays"]==1
                assert proof["timed_output_sha256"]==row["output_sha256"]
                assert item.shape==(16,7) and np.isfinite(item).all() and digest(item)==proof["output_sha256"]
    assert totals["step"]==warm["step_hits"] and totals["chunk"]==warm["chunk_hits"]
    assert (totals["compute"],totals["step"],totals["chunk"])==((156,24,60) if arm=="D1" else (240,0,0))

    marker,=[e for e in events if e.get("name")=="CogACT timed graph "+arm
             and e.get("ph")=="X" and e.get("cat")=="user_annotation"]
    begin,end=marker["ts"],marker["ts"]+marker["dur"]
    arm_events=[e for e in events if e.get("ph")=="M" or begin<=e.get("ts",0)<=end]
    launches=[e for e in arm_events if "cudagraphlaunch" in e.get("name","").casefold()]
    kernels=[e for e in arm_events if e.get("cat")=="kernel"]
    assert len(launches)==len(requests)==8
    launches.sort(key=lambda e:e["ts"])
    starts=[entry["ts"] for entry in launches]+[end]
    per_query=[]
    fp8=Counter()
    for index,(start,stop) in enumerate(zip(starts[:-1],starts[1:],strict=True)):
        actual=[e for e in kernels if start<=e["ts"]<stop]
        scorers=sum("route_default_or_alternate" in e["name"] for e in actual)
        norms=sum("qg128_cogact_residual_layernorm" in e["name"] for e in actual)
        computed=len(matched[0,index]["computed_steps"])
        assert scorers==93 and norms==23*computed,(arm,index,scorers,norms,computed)
        per_query.append(dict(index=index,scorers=scorers,dit_fused_residual_layernorm=norms,computed_steps=computed))
        for e in actual:
            name=e["name"]
            if all(part in name for part in ("e4m3","cublas","gemm")):
                args=e["args"]
                fp8[index,name,tuple(args.get("grid",[])),tuple(args.get("block",[]))]+=1
    assert len(fp8)>0
    receipt=dict(cuda_events=len(kernels),cuda_graph_launches=len(launches),
                 graph_launch_names=sorted({e["name"] for e in launches}),per_query=per_query,
                 gpu_scorer_calls=sum(row["scorers"] for row in per_query),
                 gpu_dit_residual_layernorm_calls=sum(row["dit_fused_residual_layernorm"] for row in per_query),
                 measured_replays=warm["graph_replays"],untimed_captures=warm["graph_captures"],
                 full_paired_trace="graph-trace-paired.json.gz",
                 fp8_gemm=[dict(index=i,kernel=name,grid=grid,block=block,calls=calls)
                           for (i,name,grid,block),calls in sorted(fp8.items())])
    return cfg,audit,warm,receipt,arm_events


def action_error(delta):
    return dict(motion_max_abs=float(np.abs(delta[...,:6]).max()),
                motion_mae=float(np.abs(delta[...,:6]).mean()),mae=float(np.abs(delta).mean()),
                rmse=float(np.sqrt(np.square(delta).mean())),gripper_slots_changed=int(np.count_nonzero(delta[...,6])))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("exact_v8",type=Path)
    args=parser.parse_args()
    root=args.root
    frozen=read(root/"inputs-read.json")
    assert frozen["sha256"]=="cf339eb3536d32fccc42bea3ac484b0f5c2f3edb571cb13167f053e3a9ef9c5f"
    with gzip.open(root/"graph-trace-paired.json.gz","rt") as stream:
        raw=json.load(stream)
    arms={arm:verify_arm(root,arm,frozen["rows"],raw["traceEvents"]) for arm in ("D1","D2")}
    c1,r1,_,g1,_=arms["D1"]
    c2,r2,_,g2,_=arms["D2"]
    assert c1.pop("reuse_enabled") is True and c2.pop("reuse_enabled") is False and c1==c2
    assert g1["fp8_gemm"]==g2["fp8_gemm"]
    assert r1["labels"]==r2["labels"] and len(r1["labels"])==93
    assert all(a["selected_widths"]==b["selected_widths"] for a,b in zip(r1["requests"],r2["requests"],strict=True))
    supplemental=read(root/"D2/four-width-supplement.json")
    assert not supplemental["locked"] and {bit for row in supplemental["requests"] for bit in row["widths"]}=={2,4,6,8}
    with (np.load(root/"D1/actions.npz") as a,np.load(root/"D2/actions.npz") as b,
          np.load(args.exact_v8/"actions.npz") as historical):
        assert a.files==b.files==historical.files
        delta=np.stack([a[key]-b[key] for key in a.files])
        per_query=[dict(action=key,**action_error(error)) for key,error in zip(a.files,delta,strict=True)]
        same_input={}
        for label,archive in (("D1",a),("D2",b),("exact_v8",historical)):
            repeats=np.stack([archive[key]-archive["r0"+key[2:]] for key in archive.files if not key.startswith("r0-")])
            same_input[label]=action_error(repeats)
        historical_error=action_error(np.stack([b[key]-historical[key] for key in b.files]))
    for arm,(_,_,timing,receipt,arm_events) in arms.items():
        with gzip.open(root/arm/"graph-trace.json.gz","xt") as stream:
            json.dump({**raw,"traceEvents":arm_events},stream)
        write_new(root/arm/"graph-proof.json",receipt)
        write_new(root/arm/"status.json",{**timing,"status":"PASS"})
    write_new(root/"paired-action-error.json",dict(per_query=per_query,shape=list(delta.shape),
              **action_error(delta),same_input_repeat_minus_first=same_input,D2_minus_exact_v8=historical_error,
              fp8_graph_signatures_exact_match=True,locked_precision_receipts_exact_match=True))
    write_new(root/"status.json",dict(status="PASS",arms=["D1","D2"],
              graph_executor="cudaGraphLaunch via ir_replay_children",timed_and_audited_by="cogact_sbq.py",
              verified_from_saved_joint_trace_by=Path(__file__).name,
              postprocessor_recovery="Joint Kineto trace captured both arms. CPU user_annotation filtering excludes duplicate GPU annotations."))


if __name__=="__main__":
    main()

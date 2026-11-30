"""Verify the completed CogACT floor and compare against the original rollout."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import numpy as np


ARMS=("D1","D2")
MOTION_DIMS=("dx","dy","dz","rot_x","rot_y","rot_z")


def read(path):
    return json.loads(path.read_bytes())


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def tuning(log):
    source=log.read_text()
    data={}
    pattern=r"QG128 FP8 tune M/N/K \((\d+), (\d+), (\d+)\)\n\s+autotune: tested (\d+) algos, best=(\d+) \(([\d.]+) us\)"
    for m,n,k,count,best,time in re.findall(pattern,source):
        key=(int(m),int(n),int(k))
        assert key not in data
        data[key]=dict(candidates=int(count),best_candidate_index=int(best),time_us=float(time))
    return data


def verify_episode(root,summary,expected):
    folder=root/summary["path"]
    queries=read(folder/"queries.json")
    assert summary==read(folder/"episode.json")
    assert len(queries)==summary["queries"]==summary["graph_replays"] and len(queries)>0
    assert summary["terminal_reason"] in {"success","horizon"} and summary["steps"]>0
    assert summary["steps"]==520 or summary["success"]
    with np.load(folder/"trajectory.npz") as trajectory:
        raw=trajectory["native_fractal_actions"]
        applied=trajectory["applied_controls"]
        deltas=trajectory["physical_world_deltas"]
        clips=trajectory["clipped"]
        assert raw.shape==(len(queries),16,7) and np.isfinite(raw).all()
        assert applied.shape==(summary["steps"],7) and np.isfinite(applied).all()
        assert np.array_equal(clips.sum(axis=0),summary["actuator_clip_counts"])
        assert digest(trajectory["settled_sim"])==summary["settled_state_sha256"]
        assert digest(trajectory["initial_front"])==summary["initial_camera_sha256"]
        physical_limits=np.array([.05,.05,.05,.5,.5,.5])
        np.testing.assert_allclose(applied[:,:6]*physical_limits,np.clip(deltas,-physical_limits,physical_limits),
                                   rtol=0,atol=2.e-8)
        at=0
        for query,row in enumerate(queries):
            assert row["query"]==query and row["frame"]==at and row["sequence_start"]==(query==0)
            assert row["seed"]==1000*summary["seed"]+query and row["noise_sha256"]==summary["query_noise_sha256"][query]
            assert digest(raw[query])==row["output_sha256"] and row["graph_replays"]==1
            slots=row["executed_action_slots"]
            assert slots==list(range(len(slots))) and len(slots)<=8
            np.testing.assert_array_equal(applied[at:at+len(slots),6],1-2*raw[query,slots,6])
            at+=len(slots)
            if expected is not None:
                floor=row["vlm_floor"]
                assert floor["original_widths"]==expected["old_widths"][:83]
                assert floor["executed_widths"]==expected["planned_widths"][:83]
                assert floor["slot_labels"]==expected["slot_labels"][:83] and floor["promotions"]==23
                assert floor["action_denoise_widths"]==expected["unmodified_action_widths"]
                assert row["locked_gpu_widths"]==expected["planned_widths"] and 2 not in floor["executed_widths"]
        assert at==summary["steps"]
    if expected is not None:
        assert summary["promoted_vlm_slots"]==23*len(queries) and summary["actual_vlm_w2_slots"]==0


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original",type=Path)
    parser.add_argument("floor",type=Path)
    parser.add_argument("original_log",type=Path)
    parser.add_argument("floor_log",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    old=read(args.original/"policy.json")
    new=read(args.floor/"policy.json")
    proof=new["vlm_floor"]
    assert old["router_depth"]==new["router_depth"]==proof["unmodified_action_widths"]
    assert old["fp8_tuned_shapes"]==new["fp8_tuned_shapes"]
    assert old["checkpoint_revision"]==new["checkpoint_revision"]
    assert old["checkpoint_archive_sha256"]==new["checkpoint_archive_sha256"]
    assert old["unnorm_key"]==new["unnorm_key"]=="fractal20220817_data"
    old_banks={tuple(bank["members"]):bank for bank in old["native_install"]}
    vlm_banks=[bank for bank in old_banks if all(name.startswith("vlm.") for name in bank)]
    assert len(vlm_banks)==336 and len(old_banks)==len(new["native_install"])==389
    original2={bank for bank in vlm_banks if old_banks[bank]["bits"]==[2]}
    assert len(original2)==92 and original2=={tuple(bank["members"]) for bank in proof["promoted_banks"]}
    assert Counter(bank["selection"] for bank in proof["promoted_banks"])=={
        "GPU-selected live alternate":78,"frozen padded binding":14}
    for bank in new["native_install"]:
        key=tuple(bank["members"])
        prev=old_banks[key]
        assert bank["backend"]==prev["backend"] and bank["sha"]==prev["sha"]
        assert bank["bits"]==([4] if key in original2 and bank["backend"]=="PaddedFragmentSliceLinear" else prev["bits"])
    baseline=read(args.original/"summary.json")
    floor=read(args.floor/"summary.json")
    assert floor["status"]==baseline["status"]=="PASS" and len(floor["episodes"])==len(baseline["episodes"])==20
    identify=lambda episode:(episode["arm"],episode["task_id"],episode["init_id"])
    original_rows={identify(row):row for row in baseline["episodes"]}
    rows=[]
    for row in floor["episodes"]:
        original=original_rows[identify(row)]
        verify_episode(args.original,original,None)
        verify_episode(args.floor,row,proof)
        for field in ("initial_state_sha256","settled_state_sha256","initial_camera_sha256","seed","adapter"):
            assert row[field]==original[field],(identify(row),field)
        common=min(len(row["query_noise_sha256"]),len(original["query_noise_sha256"]))
        assert row["query_noise_sha256"][:common]==original["query_noise_sha256"][:common]
        rows.append(dict(arm=row["arm"],task_id=row["task_id"],init_id=row["init_id"],original_success=original["success"],
                         floor_success=row["success"],common_noise_queries=common))
    all_tuning=[]
    a,b=tuning(args.original_log),tuning(args.floor_log)
    assert a.keys()==b.keys()=={tuple(shape) for shape in old["fp8_tuned_shapes"]}
    for shape in sorted(a):
        same=all(a[shape][key]==b[shape][key] for key in ("candidates","best_candidate_index"))
        all_tuning.append(dict(shape=shape,original=a[shape],floor=b[shape],log_candidates_match=same))
    clips={}
    for label,pair in (("original",baseline),("floor4",floor)):
        clips[label]={}
        for arm in ARMS:
            arm_rows=[r for r in pair["episodes"] if r["arm"]==arm]
            clip=np.asarray([r["actuator_clip_counts"] for r in arm_rows]).sum(axis=0)
            clips[label][arm]=dict(steps=sum(r["steps"] for r in arm_rows),per_dimension=dict(zip(MOTION_DIMS,clip.tolist(),strict=True)))
    report=dict(status="PASS",original=baseline["results"],floor4=floor["results"],verified_episodes=40,
                cross_variant_episode_pairs=rows,promoted_vlm_slots_per_query=23,actual_vlm_w2_slots=0,actuator_clips=clips,
                fp8_candidate_selection=all_tuning,
                same_candidate_indices_for_all_shapes=all(row["log_candidates_match"] for row in all_tuning),
                fp8_caveat="Each pair used one locked cache. Candidate indices are startup logs; cross-run kernel algorithm IDs were not exported.")
    with args.out.open("x") as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
        stream.write("\n")


if __name__=="__main__":
    main()

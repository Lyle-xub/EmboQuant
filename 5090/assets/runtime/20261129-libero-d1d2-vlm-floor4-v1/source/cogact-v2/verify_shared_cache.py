"""Verify the same-process and same-graph CogACT width-floor comparison."""

import argparse
from collections import Counter
import json
from pathlib import Path

from verify_floor import read, tuning, verify_episode


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempt",type=Path)
    parser.add_argument("run_log",type=Path)
    parser.add_argument("simulator_preflight",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    control=read(args.attempt/"policy.json")
    receipt=read(args.attempt/"summary.json")
    assert receipt["status"]=="PASS" and receipt["same_native_fp8_gemm_runner"]
    assert receipt["shared_graph_executables"]==control["frozen_graph_entries"]==8
    assert receipt["frozen_fp8_shapes"]==control["fp8_tuned_shapes"] and len(receipt["frozen_fp8_shapes"])==17
    assert receipt["verified_cases"]==10 and receipt["live_variant_mask_sets"]==20 and receipt["shared_packed_qg128_banks"]==389
    choices=tuning(args.run_log)
    assert set(choices)==set(map(tuple,receipt["frozen_fp8_shapes"]))
    assert len(control["padded_capture_widths"])==14
    assert all(bank["depths"]==[2,4] for bank in control["padded_capture_widths"])
    proof=control["vlm_floor"]
    assert Counter(bank["selection"] for bank in proof["promoted_banks"])=={
        "GPU-selected native W4 branch":78,"GPU-selected padded W4 branch":14}
    preflight=args.simulator_preflight.read_text()
    fixture=json.loads(preflight[preflight.index("{"):])
    assert fixture["status"]=="PASS"
    initial={(row["task_id"],item["init_id"]):item for row in fixture["tasks"] for item in row["initial_states"]}
    graphs={}
    graph_visits=Counter()
    episode_cases={}
    for variant in ("original","floor4"):
        root=args.attempt/variant
        summary=read(root/"summary.json")
        assert summary["status"]=="PASS" and summary["action_chunk_consumed"]==8
        assert len(summary["episodes"])==20 and summary["results"]==receipt["results"][variant]
        for episode in summary["episodes"]:
            verify_episode(root,episode,proof if variant=="floor4" else None)
            assert episode["variant"]==variant and episode["new_graphs"]==0
            key=(episode["task_id"],episode["init_id"])
            case=episode_cases.setdefault(key,{})
            assert (variant,episode["arm"]) not in case
            case[variant,episode["arm"]]=episode
            frozen=initial[key]
            assert episode["seed"]==frozen["seed"] and episode["initial_state_sha256"]==frozen["init_sha256"]
            assert episode["settled_state_sha256"]==frozen["sim_post_settle_sha256"]
            assert episode["initial_camera_sha256"]==frozen["front_sha256"]
            all_queries=read(root/episode["path"]/"queries.json")
            for query in all_queries:
                graph=(episode["task_id"],tuple(query["routes"]))
                assert graphs.setdefault(graph,query["graph_entry_id"])==query["graph_entry_id"]
                graph_visits[variant,query["graph_entry_id"]]+=1
                if variant=="original":
                    actual=query["vlm_floor"]
                    assert actual["original_widths"]==actual["executed_widths"]==proof["old_widths"][:83]
                    assert query["locked_gpu_widths"]==proof["old_widths"]
                    assert actual["promotions"]==0 and actual["executed_widths"].count(2)==23
    assert set(episode_cases)==set(initial)
    matched_queries=0
    for arms in episode_cases.values():
        assert len(arms)==4
        rows=list(arms.values())
        common=min(len(r["query_noise_sha256"]) for r in rows)
        matched_queries+=common
        assert all(row["query_noise_sha256"][:common]==rows[0]["query_noise_sha256"][:common] for row in rows)
        for field in ("initial_state_sha256","settled_state_sha256","adapter","seed"):
            assert all(row[field]==rows[0][field] for row in rows)
    assert len(graphs)==len(set(graphs.values()))==8
    assert all((variant,graph) in graph_visits for variant in ("original","floor4") for graph in graphs.values())
    report=dict(status="PASS",verified_episodes=40,matched_cases=10,common_queries_across_four_arms=matched_queries,
                shared_fp8_shapes_and_candidate_indices=[dict(shape=shape,**choice) for shape,choice in sorted(choices.items())],
                actual_graph_visits=[dict(variant=variant,graph_id=graph,queries=count)
                                     for (variant,graph),count in sorted(graph_visits.items())],results=receipt["results"])
    with args.out.open("x") as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
        stream.write("\n")


if __name__=="__main__":
    main()

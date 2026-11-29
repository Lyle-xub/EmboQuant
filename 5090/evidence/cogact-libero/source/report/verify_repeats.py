"""Audit same-input repeats and check selected widths against the original CUPTI trace."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import gzip
import hashlib
from itertools import combinations
import json
from pathlib import Path
import re

import numpy as np


ARMS = ("D1", "D2")
WIDTHS = {2, 4, 6, 8}
HUMMING_WIDTH = re.compile(r"FloatingPointType<16u, 8u, 7u>, IntegerType<false, ([2468])u>")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def summarize(values):
    pose, gripper, vision, action = (np.asarray([item[k] for item in values]) for k in (
        "first8_pose_mae", "first8_gripper_mismatches", "vision_hamming", "action_hamming"
    ))
    return dict(n=len(values), first8_pose_mae_mean=float(pose.mean()), first8_pose_mae_p50=float(np.median(pose)),
                first8_pose_mae_p90=float(np.quantile(pose, 0.9)), first8_pose_mae_max=float(pose.max()),
                first8_gripper_mismatches=int(gripper.sum()), first8_gripper_denominator=8 * len(values),
                vision_hamming_total=int(vision.sum()), vision_hamming_p50=float(np.median(vision)),
                vision_hamming_max=int(vision.max()), pairs_with_vision_differences=int((vision > 0).sum()),
                action_hamming_total=int(action.sum()), action_hamming_max=int(action.max()),
                pairs_with_action_differences=int((action > 0).sum()))


def verify_sources(events):
    """Check observed route ancestry, never using D1 copies as source residuals."""
    sequence_rows = {(row["arm"], row["repetition"], row["sequence"], row["query_index"]): row["receipt"]
                     for row in events}
    if len(sequence_rows) != 200:
        raise ValueError("Duplicate or missing paired query identity")
    counts = {arm: Counter() for arm in ARMS}
    for (arm, rep, sequence, query), receipt in sequence_rows.items():
        actual = receipt["actual_widths"]
        if len(actual) != 61 or actual != receipt["natural_widths"] or set(actual) - WIDTHS:
            raise ValueError("Native scorer widths differ from effective CUDA branch receipts")
        if receipt["cache_reset"] != (query == 0):
            raise ValueError("Incorrect sequence cache reset")
        step_events = receipt["events"]
        if len(step_events) != 10:
            raise ValueError("Expected a complete ten-step trace")
        for step, event in enumerate(step_events):
            width, route = event["bits"], event["route"]
            if event["step"] != step or width != actual[51 + step]:
                raise ValueError("Action scorer event geometry or width differs")
            fresh = route == "compute"
            if event["executed_blocks"] != (12 if fresh else 0) or (
                receipt["physical_compute_widths"][51 + step] != (width if fresh else None)
            ):
                raise ValueError("Unexpected physical action compute scope")
            if not fresh:
                adjacent = route == "step"
                source_query, source_step = (query, step - 1) if adjacent else (query - 1, step)
                if (arm != "D1" or route not in {"step", "chunk"} or source_query < 0 or source_step < 0
                        or (not adjacent and source_step >= 6)
                        or (event["source_rep"], event["source_sequence"], event["source_query"], event["source_step"]) != (
                            rep, sequence, source_query, source_step)):
                    raise ValueError("Unexpected cached residual identity")
                source = sequence_rows[arm, rep, sequence, source_query]["events"][source_step]
                if source["route"] != "compute" or source["bits"] != width or event["source_bits"] != width:
                    raise ValueError("A residual was reused without a fresh, same-width source")
            counts[arm][route] += 1
    return {arm: dict(counts[arm]) for arm in ARMS}


def repeat_comparisons(arm, events, actions, cases, labels):
    left, right = arm.split("/")
    repetitions = list(range(5))
    pair_order = list(combinations(repetitions, 2)) if left == right else [(r, r) for r in repetitions]
    all_rows = []
    first = Counter()
    all_vision = Counter()
    all_action = Counter()
    for case in cases:
        for a, b in pair_order:
            pa, pb = (actions[f"r{r}-c{case}-{mode}"][:8] for r, mode in ((a, left), (b, right)))
            one, two = (events[case, r, mode]["actual_widths"] for r, mode in ((a, left), (b, right)))
            if pa.shape != (8, 7) or pb.shape != (8, 7) or not (np.isfinite(pa).all() and np.isfinite(pb).all()):
                raise ValueError("Expected complete finite first-eight controls")
            vision = [j for j in range(51) if one[j] != two[j]]
            action = [j - 51 for j in range(51, 61) if one[j] != two[j]]
            first[labels[vision[0]] if vision else "identical"] += 1
            all_vision.update(labels[j] for j in vision)
            all_action.update(action)
            all_rows.append(dict(case=case, left_repetition=a, right_repetition=b, vision_hamming=len(vision),
                                 action_hamming=len(action), first_divergent_vision_slot=vision[0] if vision else None,
                                 first8_pose_mae=float(np.abs(pa[:, :6] - pb[:, :6]).mean()),
                                 first8_gripper_mismatches=int((pa[:, 6] != pb[:, 6]).sum())))
    return dict(**summarize(all_rows), first_divergent_vision_layer=dict(first),
                differing_vision_choices_by_layer=dict(all_vision), differing_action_choices_by_step=dict(all_action),
                identical_vision_route=summarize([row for row in all_rows if row["vision_hamming"] == 0]),
                pairs=all_rows)


def humming_widths(names):
    return [int(match[1]) for name in names if (match := HUMMING_WIDTH.search(name))]


def check_trace(root):
    profiles = read(root / "profile-events.json")
    if len(profiles) != 20:
        raise ValueError("Expected all 20 separately profiled query receipts")
    with gzip.open(root / "graph-trace.json.gz", "rt", encoding="utf-8") as stream:
        timeline = json.load(stream)["traceEvents"]
    kernels = sorted((event for event in timeline if event.get("cat") == "kernel"), key=lambda event: event["ts"])
    starts = [event["ts"] for event in kernels]
    markers = {event["name"]: event for event in timeline
               if event.get("cat") == "user_annotation" and event["name"].startswith("hybrid/")}
    siglip, dit = Counter(), Counter()
    reused = 0
    per_query = []
    for row in profiles:
        receipt = row["receipt"]
        marker = markers[row["name"]]
        start = bisect_left(starts, marker["ts"])
        end = bisect_right(starts, marker["ts"] + marker["dur"])
        names = [event["name"] for event in kernels[start:end]]
        vision_scores = [i for i, name in enumerate(names) if "route_default_or_alternate" in name]
        language_start, = [i for i, name in enumerate(names) if "cogact_fixed_language_begin" in name]
        action_scores = [i for i, name in enumerate(names) if "hybrid_action_route" in name]
        action_markers = [i for i, name in enumerate(names) if "hybrid_action_store_receipt" in name]
        if len(vision_scores) != 51 or len(action_scores) != 10 or len(action_markers) != 10:
            raise ValueError((row["name"], "Unexpected real CUDA scorer/marker coverage"))
        ends = vision_scores[1:] + [language_start]
        branches = []
        for slot in range(24, 51):
            label = receipt["router_labels"][slot]
            bits = receipt["actual_widths"][slot]
            actual = humming_widths(names[vision_scores[slot]:ends[slot]])
            if actual != [bits, bits] or ".siglip_featurizer.blocks." not in label:
                raise ValueError((row["name"], label, bits, actual))
            siglip.update(actual)
            branches.append(dict(layer=label, effective_bits=bits, physical_humming_bits=actual))
        steps = []
        for step, event in enumerate(receipt["events"]):
            actual = humming_widths(names[action_scores[step]:action_markers[step]])
            expected = [event["bits"]] * 48 if event["route"] == "compute" else []
            if actual != expected:
                raise ValueError((row["name"], event, actual))
            dit.update(actual)
            reused += event["route"] != "compute"
            steps.append(dict(**event, physical_humming_gemms=len(actual), physical_humming_widths=dict(Counter(actual))))
        per_query.append(dict(marker=row["name"], siglip_tail_branches=branches, action_steps=steps))
    return dict(profiled_queries=len(per_query), physical_siglip_tail_gemms_by_bits=dict(siglip),
                physical_dit_gemms_by_bits=dict(dit), profiled_reused_steps_with_zero_dit_gemms=reused,
                queries=per_query)


def verify(run):
    raw = run / "paired/libero-v2"
    raw_names = ("status.json", "events.json", "actions.npz", "profile-events.json", "graph-trace.json.gz", "trace-proof.json")
    raw_sha = {f"paired/libero-v2/{name}": sha(raw / name) for name in raw_names}
    trace = read(raw / "trace-proof.json")
    if trace["status"] != "PASS" or trace["trace_sha256"] != raw_sha["paired/libero-v2/graph-trace.json.gz"]:
        raise ValueError("The input profiler trace does not match the committed run")
    rows = read(raw / "events.json")
    physical_cases = verify_sources(rows)
    events = {(row["case"], row["repetition"], row["arm"]): row["receipt"] for row in rows}
    cases = sorted({key[0] for key in events})
    labels = rows[0]["receipt"]["router_labels"]
    if set(events) != {(case, rep, arm) for case in range(20) for rep in range(5) for arm in ARMS} or any(
        row["receipt"]["router_labels"] != labels for row in rows
    ):
        raise ValueError("Complete ordered pairing or routed-label identity differs")
    with np.load(raw / "actions.npz", allow_pickle=False) as actions:
        repeatability = {key: repeat_comparisons(key, events, actions, cases, labels)
                         for key in ("D1/D1", "D2/D2", "D1/D2")}
    by_case = {key: defaultdict(list) for key in repeatability}
    for key, row in repeatability.items():
        for pair in row["pairs"]:
            by_case[key][pair["case"]].append(pair["first8_pose_mae"])
    cross = by_case["D1/D2"]
    within = [by_case[key] for key in ("D1/D1", "D2/D2")]
    return dict(status="PASS", source_files_sha256=raw_sha, source_case_count=len(cases), repetitions_per_case=5,
                paired_reuse_sources_verified=physical_cases, repeatability=repeatability,
                cross_arm_mean_exceeds_both_same_case_arm_means=sum(
                    bool(np.mean(cross[c]) > max(np.mean(group[c]) for group in within)) for c in cases),
                cross_arm_pairs_exceed_both_same_case_arm_maxima=sum(
                    value > max(max(group[c]) for group in within) for c in cases for value in cross[c]),
                cupti_branch_proof=check_trace(raw),
                interpretation="Same-arm variation is observed. The first differing vision slots are in SigLIP, also in D2. The source receipts retain same-width freshly computed predecessors. The upstream numerical cause of vision route variations is unresolved.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    report = verify(args.run)
    with (args.run / "report/repeatability.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")

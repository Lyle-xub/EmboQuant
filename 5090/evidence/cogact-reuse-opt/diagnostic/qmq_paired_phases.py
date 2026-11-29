"""Time CogACT arms in alternating order using independent reuse state."""

import csv
from itertools import groupby
import json
import os
import time

import numpy as np
import torch


def stats(values):
    return {f"p{q}_ms": float(np.percentile(values, q)) for q in (10, 50, 90, 95)}


def action_difference(delta):
    return dict(exact=bool(np.all(delta == 0)), max_abs=float(np.abs(delta).max()),
                mae=float(np.abs(delta).mean()), motion_max_abs=float(np.abs(delta[..., :6]).max()),
                motion_mae=float(np.abs(delta[..., :6]).mean()),
                gripper_changes=int(np.count_nonzero(delta[..., -1])))


def benchmark(engine, requests, receipts, out, controller, verify_rows):
    target = out / "interleaved"
    target.mkdir(exist_ok=False)
    reps = int(os.environ.get("QMQ_COGACT_DIAG_REPS", "8"))
    if reps < 2:
        raise ValueError("Expected at least two full replay rounds")
    arms = ("D1", "D2")
    controllers = {arm: controller(arm == "D1", engine.depths) for arm in arms}
    before = engine.graph_stats.copy()
    samples = []
    outputs = {}
    for rep in range(reps):
        for i, request in enumerate(requests):
            order = arms if (rep+i) % 2 == 0 else arms[::-1]
            for position, arm in enumerate(order):
                torch.cuda.synchronize()
                start = time.perf_counter_ns()
                action, receipt = engine.query(request, rep, controllers[arm])
                torch.cuda.synchronize()
                wall_ms = (time.perf_counter_ns() - start) / 1.e6
                phases = engine.prefix_timing() if engine.measure_prefix else {}
                expected = receipts[arm]["rows"][i]
                assert all(
                    {k: v for k, v in actual.items() if k != "source_rep"} ==
                    {k: v for k, v in reference.items() if k != "source_rep"}
                    for actual, reference in zip(receipt["events"], expected["events"], strict=True)
                ), (arm, rep, i)
                assert action.shape == (16, 7) and np.isfinite(action).all() and receipt["graph_replays"] == 1
                key = f"{arm}-r{rep}-q{i}"
                outputs[key] = action
                samples.append(dict(arm=arm, rep=rep, index=i, sequence=request[0]["sequence"],
                                    frame=request[0]["frame"], seed=request[0]["seed"],
                                    position=position, wall_ms=wall_ms, action=key, **phases, **receipt))
    if (engine.graph_stats["captures"] != before["captures"] or
            engine.graph_stats["replays"] - before["replays"] != len(samples)):
        raise ValueError("Unexpected capture or replay during the balanced experiment")
    groups = {arm: [row for row in samples if row["arm"] == arm] for arm in arms}
    for arm, group in groups.items():
        verify_rows(group, arm == "D1", requests)
    reference = {arm: np.load(out / arm / "actions.npz") for arm in arms}
    parity = {}
    try:
        for arm, group in groups.items():
            diff = np.stack([outputs[row["action"]] - reference[arm][f'r0-q{row["index"]}'] for row in group])
            parity[arm] = {"max_abs": float(np.abs(diff).max()), "mae": float(np.abs(diff).mean()),
                           "exact": bool(np.all(diff == 0))}
    finally:
        for value in reference.values():
            value.close()
    fields = ["wall_ms", "gpu_prefix_ms", "gpu_dit_ms"] if engine.measure_prefix else ["wall_ms"]
    pairs = [{row["arm"]: row for row in pair} for pair in zip(samples[::2], samples[1::2], strict=True)]
    summary = dict(status="PASS", phase_marks="CUDA events, read after timed window" if engine.measure_prefix else None,
                   design="alternating arm order within each paired query, independent controllers",
                   pairs=len(pairs), parity_vs_grouped=parity, arms={}, paired_d1_minus_d2={})
    for arm, group in groups.items():
        summary["arms"][arm] = {field: stats([row[field] for row in group]) for field in fields}
        summary["arms"][arm]["reuse_hits"] = {key: sum(row[key] for row in group) for key in ("step_hits", "chunk_hits")}
        summary["arms"][arm]["wall_by_position"] = [stats([row["wall_ms"] for row in group if row["position"]==i])
                                                       for i in (0,1)]
    for field in fields:
        summary["paired_d1_minus_d2"][field] = stats([pair["D1"][field]-pair["D2"][field] for pair in pairs])
    (target / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (target / "samples.json").write_text(json.dumps(samples, indent=2) + "\n")
    csv_keys = ["arm", "rep", "index", "sequence", "frame", "seed", "position", *fields,
                "step_hits", "chunk_hits", "graph_replays", "action"]
    with (target / "samples.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=csv_keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(samples)
    np.savez_compressed(target / "actions.npz", **outputs)
    print("CogACT interleaved", json.dumps(summary), flush=True)
    toggle = os.environ.get("QMQ_COGACT_DIAG_TOGGLE_ATTR")
    if toggle:
        benchmark_toggle(engine, requests, out, controller, verify_rows, toggle, reps)


def benchmark_toggle(engine, requests, out, controller, verify_rows, toggle, reps):
    if engine.measure_prefix:
        raise ValueError("Measure candidate wall time without GPU phase markers")
    if getattr(engine, toggle, None) is not False:
        raise ValueError(f"Expected a disabled candidate on the staged engine: {toggle}")
    original_captures = engine.graph_stats["captures"]
    torch.cuda.reset_peak_memory_stats()
    enabled_state = controller(True, engine.depths)
    inputs = []
    try:
        for request in requests:
            metadata, image, _, _, _ = request
            instruction = metadata["instruction"]
            setattr(engine, toggle, False)
            native_names, native_pixels, native_tokens = engine.prepare(image, instruction)
            setattr(engine, toggle, True)
            names, pixels, tokens = engine.prepare(image, instruction)
            matched = (names == native_names and torch.equal(tokens, native_tokens)
                       and all(a.dtype == b.dtype and a.device == b.device and torch.equal(a, b)
                               for a,b in zip(pixels,native_pixels,strict=True)))
            inputs.append({"index": metadata["index"], "exact": matched})
            if not matched:
                raise ValueError("CogACT candidate altered an input prepared for the Graph")
            engine.query(request, -20, enabled_state)
    finally:
        setattr(engine, toggle, False)
    warm_captures = engine.graph_stats["captures"] - original_captures
    if os.environ.get("QMQ_COGACT_DIAG_SAME_GRAPHS", "1") == "1" and warm_captures:
        raise ValueError(f"Replay-only candidate captured {warm_captures} additional CUDA graphs")

    # Keep each arm's sequence contiguous. Two variants can share static graph
    # output storage, which also stores residuals across queries in a sequence.
    sequences = [tuple(group) for _, group in groupby(enumerate(requests), key=lambda item:item[1][0]["sequence"])]
    arms = ("baseline", "candidate")
    controllers = {arm: controller(True, engine.depths) for arm in arms}
    before = engine.graph_stats.copy()
    samples, outputs = [], {}
    try:
        for rep in range(reps):
            for seq_i, sequence in enumerate(sequences):
                order = arms if (rep+seq_i) % 2 == 0 else arms[::-1]
                for position, arm in enumerate(order):
                    setattr(engine, toggle, arm == "candidate")
                    for i, request in sequence:
                        torch.cuda.synchronize()
                        start = time.perf_counter_ns()
                        action, receipt = engine.query(request, rep, controllers[arm])
                        torch.cuda.synchronize()
                        wall_ms = (time.perf_counter_ns() - start) / 1.e6
                        if action.shape != (16, 7) or not np.isfinite(action).all() or receipt["graph_replays"] != 1:
                            raise ValueError(f"Invalid CogACT candidate replay: {arm} {rep} {i}")
                        key = f"{arm}-r{rep}-q{i}"
                        outputs[key] = action
                        samples.append(dict(arm=arm, rep=rep, index=i, sequence=request[0]["sequence"],
                                            position=position, ms=wall_ms, action=key, **receipt))
    finally:
        setattr(engine, toggle, False)
    if (engine.graph_stats["captures"] != before["captures"] or
            engine.graph_stats["replays"] - before["replays"] != len(samples)):
        raise ValueError("Unexpected capture or replay during candidate timing")
    by_arm = {arm: [row for row in samples if row["arm"] == arm] for arm in arms}
    for group in by_arm.values():
        verify_rows(group, True, requests)
    pairs = list(zip(by_arm["baseline"], by_arm["candidate"], strict=True))
    diffs = []
    for baseline, candidate in pairs:
        for key in ("rep", "index", "events"):
            if baseline[key] != candidate[key]:
                raise ValueError(f"CogACT candidate changed paired {key}")
        diffs.append(outputs[candidate["action"]] - outputs[baseline["action"]])
    delta = np.stack(diffs)
    comparison = action_difference(delta)
    status = "PASS" if comparison["exact"] else "ACTION_MISMATCH"
    # Sample the repeat floor with the same graph handles and same controller
    # schedule as the candidate. Keep both copies outside the latency window.
    repeat_diffs = []
    repeat_action_values = []
    for rep in range(reps):
        for sequence in sequences:
            two = []
            for _ in (0, 1):
                repeat_controller = controller(True, engine.depths)
                values = []
                for _, request in sequence:
                    action, receipt = engine.query(request, rep, repeat_controller)
                    assert receipt["graph_replays"] == 1 and np.isfinite(action).all()
                    values.append(action)
                two.append(np.stack(values))
            repeat_diffs.extend(two[1] - two[0])
            repeat_action_values.extend(zip(*two,strict=True))
    repeat_floor = action_difference(np.stack(repeat_diffs))
    repeat_floor["pairs"] = len(repeat_diffs)
    if engine.graph_stats["captures"] != before["captures"]:
        raise ValueError("A repeat-baseline control rebuilt a CUDA graph")
    summary = dict(status=status, candidate=toggle, pairs=len(pairs),
                   design="alternate baseline and candidate order by complete sequence", phase_markers=False,
                   new_graph_captures=warm_captures, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                   peak_reserved_bytes=torch.cuda.max_memory_reserved(), actions_exact=status == "PASS",
                   action_comparison=comparison, matched_prepared_inputs=inputs,
                   baseline_repeat=repeat_floor,
                   arms={arm:dict(**stats([row["ms"] for row in group]),
                                  reuse_hits={field:sum(row[field] for row in group) for field in ("step_hits", "chunk_hits")})
                         for arm,group in by_arm.items()},
                   paired_candidate_minus_baseline=stats([candidate["ms"]-base["ms"] for base,candidate in pairs]))
    target = out / "candidate-pair"
    target.mkdir(exist_ok=False)
    (target / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (target / "samples.json").write_text(json.dumps(samples, indent=2) + "\n")
    csv_keys = ["arm", "rep", "index", "sequence", "position", "ms", "step_hits", "chunk_hits", "graph_replays", "action"]
    with (target / "samples.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=csv_keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(samples)
    np.savez_compressed(target / "actions.npz", **outputs)
    np.savez_compressed(target / "baseline-repeat-actions.npz", actions=np.asarray(repeat_action_values))
    print("CogACT candidate", json.dumps(summary), flush=True)

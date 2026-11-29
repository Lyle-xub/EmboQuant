"""Independently validate π0.5 locked widths, residual sources, and actions."""

from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np


def read(path):
    return json.loads(path.read_text())


def verify(run, anchor):
    anchor_config = read(anchor / "actual-config.json")
    config = read(run / "actual-config.json")
    rows = read(run / "reuse-events.json")
    timing = read(run / "samples.json")
    proof = read(run / "route-proof.json")
    old_widths = anchor_config["forced_routes"]
    action_slots = config["action_slots"]
    expected_slots = [(index, step) for index, (stage, step) in enumerate(proof["slots"]) if stage == "action"]
    if [(slot, step) for step, slot in enumerate(action_slots)] != expected_slots:
        raise ValueError("The ten physical action slots differ")
    if any(anchor_config[key] != config[key] for key in ("fixture_sha256", "checkpoint_sha256", "router_sha256", "scale_sha256")):
        raise ValueError("Immutable anchor identities differ")
    if read(run / "inputs-read.json") != {arm: read(anchor / "inputs-read.json") for arm in ("D1", "D2")}:
        raise ValueError("An arm read a different camera, noise or prompt")
    if config["forced_routes"] != old_widths or proof["locked_routes"] != old_widths:
        raise ValueError("Width table changed")

    preceding = {}
    counts = {arm: Counter() for arm in ("D1", "D2")}
    keys_by_arm = {arm: [] for arm in counts}
    for row, sample in zip(rows, timing, strict=True):
        arm, rep, index = row["arm"], row["rep"], row["index"]
        keys_by_arm[arm].append((rep, index))
        if [row[key] for key in ("arm", "rep", "index")] != [sample[key] for key in ("arm", "rep", "index")]:
            raise ValueError("Timing and device marker order drifted")
        if row["actual_gpu_locked_widths"] != old_widths[index]:
            raise ValueError("The live GPU scorer selected the wrong locked width")
        routes = Counter()
        for step, (slot, mark, actual) in enumerate(zip(action_slots, row["actual_gpu_action_markers"], row["events"], strict=True)):
            bits = old_widths[index][slot]
            mode = "compute" if mark == bits else "step" if mark == -bits else "chunk" if mark == -bits-16 else None
            if (actual["step"], actual["bits"], actual["route"]) != (step, bits, mode):
                raise ValueError("An action marker differs from the physically captured step")
            routes[mode] += 1
            source = actual["source"]
            if mode == "compute":
                if source is not None:
                    raise ValueError("A computed step claimed a residual source")
                preceding[arm, rep, index, step] = (row["sequence"], row["frame"], bits)
            else:
                want_query = index if mode == "step" else index - 1
                want_step = step - 1 if mode == "step" else step
                want_frame = row["frame"] if mode == "step" else row["frame"] - 1
                want_key = (row["sequence"], want_frame, bits)
                if (arm == "D2" or (mode == "chunk" and row["sequence_start"])
                        or preceding.get((arm, rep, want_query, want_step)) != want_key
                        or (source["rep"], source["request"], source["step"]) != (rep, want_query, want_step)
                        or (source["sequence"], source["frame"], source["bits"]) != want_key):
                    raise ValueError(("An invalid or uncomputed residual was used", row, actual))
        if [routes[mode] for mode in ("compute", "step", "chunk")] != [row[key] for key in ("compute_steps", "adjacent_hits", "cross_hits")]:
            raise ValueError("Physical action marker totals changed")
        counts[arm].update(routes)

    with np.load(run / "actions.npz", allow_pickle=False) as actions, np.load(anchor / "actions.npz", allow_pickle=False) as anchored:
        old = anchored["gate-two-bands"]
        if any(actions[arm].shape != old.shape or not np.isfinite(actions[arm]).all() for arm in counts):
            raise ValueError("Action shape or finiteness differs")
        expected_order = [(rep, index) for rep in range(len(old) // len(old_widths)) for index in range(len(old_widths))]
        if any(keys != expected_order for keys in keys_by_arm.values()) or not np.array_equal(actions["D2"], old):
            raise ValueError("The frozen input order or exact D2 action changed")
        delta = actions["D1"].astype(np.float64) - actions["D2"]
        errors = dict(mae=float(np.abs(delta).mean()), rmse=float(np.sqrt(np.square(delta).mean())), max_abs=float(np.abs(delta).max()))
    return dict(status="PASS", ordered_requests_per_arm=len(old), checked_action_slots=10,
                checked_router_slots=len(proof["slots"]), device_marker_totals=counts, d2_anchor_bit_exact=True,
                internal_shape=config["internal_shape"], output_shape=config["action_shape"], action_errors=errors)


if __name__ == "__main__":
    directory, anchor = map(Path, sys.argv[1:])
    result = verify(directory, anchor)
    (directory / "independent-pair-verification.json").write_text(json.dumps(result, indent=2) + "\n")

"""Independently verify paired simulator tasks, GPU markers, and predictions."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def read(path):
    return json.loads(path.read_text())


def digest(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def require(result, description):
    if not result:
        raise ValueError(description)


def verify_episode(path):
    episode = read(path / "episode.json")
    rows = episode["query_results"]
    task, initial_id, arm = episode["task_id"], episode["init_id"], episode["arm"]
    seed = 20261129 + task * 1000 + initial_id
    require(episode["episode_seed"] == seed, "Wrong episode seed")
    previous = {}
    totals = Counter()
    promoted_total = 0
    for index, row in enumerate(rows):
        noise = np.random.default_rng(seed * 1000 + index).standard_normal((10, 32), dtype=np.float32)
        require(row["query_index"] == index and row["action_index"] == index * 10
                and row["noise_seed"] == seed * 1000 + index and row["noise_sha256"] == digest(noise),
                "Frozen noise or launch order mismatch")
        require(row["cuda_graph_replays"] == 1 and row["graph_nodes"] > 0, "Invalid CUDA Graph replay")
        floor = row["vlm_floor"]
        raw = floor["original_widths"]
        physical = floor["executed_widths"]
        slots = floor["slot_labels"]
        require(len(raw) == len(physical) == len(slots) == 45 and len(set(slots)) == 45, "Invalid VLM floor slot map")
        require(physical == [max(4, bits) for bits in raw] and row["gpu_widths"][:45] == physical, "Physical VLM W2 floor mismatch")
        require(row["gpu_widths"][45:] == row["gpu_pre_floor_widths"][45:], "An action width was changed by the VLM floor")
        require(row["gpu_natural_widths"][:45] == floor["natural_widths"], "Invalid live raw diagnostic")
        require(floor["promoted_slots"] == [i for i, bits in enumerate(raw) if bits == 2] and floor["promotions"] == len(floor["promoted_slots"]),
                "VLM W2-to-W4 count mismatch")
        require(arm != "D2" or row["gpu_natural_widths"] == row["gpu_pre_floor_widths"], "D2 live route was pre-locked")
        require(len(row["gpu_widths"]) == 55 and len(row["gpu_action_markers"]) == len(row["events"]) == 10,
                "Router/action slot cardinality changed")
        count = Counter()
        for step, (marker, event) in enumerate(zip(row["gpu_action_markers"], row["events"], strict=True)):
            bits = row["gpu_widths"][45+step]
            mode = "compute" if marker == bits else "step" if marker == -bits else "chunk" if marker == -bits-16 else None
            require((step, bits, mode) == (event["step"], event["bits"], event["route"]), "GPU action marker mismatch")
            source = event["source"]
            if mode == "compute":
                require(source is None, "Computed step claims a cached residual")
                previous[index, step] = bits
            else:
                require(arm == "D1", "D2 reused a residual")
                source_index = index if mode == "step" else index-1
                source_step = step-1 if mode == "step" else step
                require(source_index >= 0 and source_step >= 0 and previous.get((source_index, source_step)) == bits,
                        "Reuse source was not previously executed at matching precision")
                require((source["sequence"], source["request"], source["frame"], source["step"], source["bits"])
                        == (initial_id, source_index, source_index, source_step, bits), "Reuse source identity changed")
            count[mode] += 1
        require([count[mode] for mode in ("compute", "step", "chunk")]
                == [row[field] for field in ("compute_steps", "adjacent_hits", "cross_hits")], "GPU route count mismatch")
        if not row["after_first_success"]:
            totals.update(count)
            promoted_total += floor["promotions"]

    with np.load(path / "trajectory.npz", allow_pickle=False) as archive:
        predictions = archive["predicted_chunks"]
        actions = archive["executed_actions"]
        checks = archive["success_predicate"]
        hits = np.flatnonzero(checks)
        first = int(hits[0] + 1) if len(hits) else None
        require(predictions.shape == (len(rows), 10, 7) and actions.shape == (episode["executed_simulator_steps"], 7)
                and np.isfinite(predictions).all() and np.array_equal(predictions.reshape(-1, 7)[:len(actions)], actions),
                "Simulator did not execute the reported action chunks")
        require(len(checks) == len(actions) and len(archive["simulator_states"]) == len(actions), "Truncated simulator trajectory")
        require(episode["first_success_step"] == first and episode["success"] == (first is not None), "Success differs from trajectory")
        require(episode["actions_to_success_or_timeout"] == (first or 520), "Termination disagrees with success")
        require(len(actions) == (520 if arm == "D2" else first or 520), "Invalid D1/D2 simulator horizon")

    require([totals[mode] for mode in ("compute", "step", "chunk")]
            == [episode[field] for field in ("compute_steps", "adjacent_hits", "cross_hits")], "Episode route count mismatch")
    require(promoted_total == episode["vlm_w2_to_w4"] and episode["actual_vlm_w2"] == 0, "Episode VLM floor totals mismatch")
    return episode


def verify(root):
    pairs = []
    for task in (0, 9):
        for initial in range(5):
            pair_path = root / f"task{task}" / f"i{initial}"
            arms = {arm: verify_episode(pair_path / arm) for arm in ("D1", "D2")}
            require(arms["D1"]["simulator_identity"] == arms["D2"]["simulator_identity"], "D1/D2 initial simulator state mismatch")
            for d1, d2 in zip(arms["D1"]["query_results"], arms["D2"]["query_results"]):
                require(d1["noise_sha256"] == d2["noise_sha256"] and d1["gpu_widths"] == d2["gpu_widths"]
                        and d1["gpu_pre_floor_widths"] == d2["gpu_pre_floor_widths"], "D1/D2 width or noise mismatch")
            for field in ("front_sha256", "wrist_sha256", "robot_state_sha256"):
                require(arms["D1"]["query_results"][0][field] == arms["D2"]["query_results"][0][field], "First policy observation mismatch")
            pairs.append(dict(task_id=task, init_id=initial, paired=True, d1_success=arms["D1"]["success"], d2_success=arms["D2"]["success"]))
    return dict(status="PASS", pairs=pairs)


if __name__ == "__main__":
    target = Path(sys.argv[1])
    document = verify(target)
    (target / "independent-evidence-verification.json").write_text(json.dumps(document, indent=2) + "\n")

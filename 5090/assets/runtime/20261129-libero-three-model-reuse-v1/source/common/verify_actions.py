"""Check the new run's saved actions against the frozen order and compare arms."""

import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np


OUT_SHAPES = {"pi05": (10, 7), "groot": (16, 7), "cogact": (16, 7)}
STEP_BITS = {
    "pi05": (8, 6, 4, 2, 2, 2, 4, 4, 6, 8),
    "groot": (8, 4, 4, 8),
    "cogact": (8, 6, 6, 4, 4, 2, 2, 4, 6, 8),
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def array_sha(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def check_frozen(root):
    frozen = read(root / "inputs/manifest.json")
    path = root / "inputs/requests.npz"
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != frozen["archive_sha256"]:
            raise ValueError("Frozen request archive SHA-256 differs")
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != set(frozen["arrays"]):
            raise ValueError("Frozen request array inventory differs")
        for name, expected in frozen["arrays"].items():
            value = archive[name]
            if (list(value.shape), str(value.dtype), array_sha(value)) != (
                expected["shape"], expected["dtype"], expected["sha256"]
            ):
                raise ValueError(("Frozen archive array differs", name))
        for index, row in enumerate(frozen["observations"]):
            for key in ("sequence", "frame", "instruction", "seed", "sequence_start"):
                if archive[key][index] != row[key]:
                    raise ValueError(("Frozen metadata differs", index, key))
            for key, expected in row["sha256"].items():
                actual = (hashlib.sha256(row["instruction"].encode()).hexdigest() if key == "instruction_utf8"
                          else array_sha(archive[key][index]))
                if actual != expected:
                    raise ValueError(("Frozen per-observation field differs", index, key))
    return frozen


def normalize_action(action, shape):
    if action.shape == (1, *shape):
        action = action[0]
    if action.shape != shape or not np.isfinite(action).all():
        raise ValueError((action.shape, shape, "action invalid"))
    return action.astype(np.float64)


def check_arm(root, armspec, frozen):
    sample_path = root / armspec["samples"]
    raw = read(sample_path)
    rows = raw["samples"] if isinstance(raw, dict) else raw
    if "filter" in armspec:
        rows = [row for row in rows if all(row.get(k) == v for k, v in armspec["filter"].items())]
    order = [(rep, index) for rep in range(frozen["repetitions"]) for index in range(len(frozen["observations"]))]
    if len(rows) != len(order):
        raise ValueError((sample_path, "unexpected sample count", len(rows), len(order)))
    values = []
    shape = OUT_SHAPES[armspec["model"]]
    is_a16 = armspec["arm"] in ("D1", "D2")
    schedule = STEP_BITS[armspec["model"]]
    hits = dict(step=0, chunk=0)
    previous_row = None
    action_path = root / armspec["actions"] if "actions" in armspec else sample_path.with_name("actions.npz")
    with np.load(action_path, allow_pickle=False) as archive:
        for pos, (row, expected) in enumerate(zip(rows, order, strict=True)):
            rep, index = int(row["rep"]), int(row["index"])
            source = frozen["observations"][index]
            if ((rep, index) != expected or int(row["seed"]) != source["seed"]
                    or ("frame" in row and int(row["frame"]) != source["frame"])
                    or ("sequence" in row and int(row["sequence"]) != source["sequence"])):
                raise ValueError((sample_path, pos, row, expected))
            action = archive[row["action"]] if "action" in row else archive["actions"][pos]
            values.append(normalize_action(action, shape))
            if is_a16:
                events = row.get("step_events", row.get("events"))
                routes = row.get("routes", row.get("reuse_routes"))
                observed_bits = row.get("step_bits", row.get("bits", row.get("schedule")))
                if events is not None:
                    routes = [event["route"] for event in events] if routes is None else routes
                    observed_bits = [event["bits"] for event in events] if observed_bits is None else observed_bits
                    expected_graphs = 5 if armspec["model"] == "groot" else 1
                    if row.get("graph_replays", row.get("graph_replay_count")) != expected_graphs:
                        raise ValueError((sample_path, pos, "SBQ per-request Graph dispatch differs"))
                if tuple(observed_bits) != schedule or len(routes) != len(schedule):
                    raise ValueError((sample_path, pos, "A16 step precision/layout differs"))
                for step, route in enumerate(routes):
                    if route == "compute":
                        continue
                    if route not in hits or armspec["arm"] == "D2":
                        raise ValueError((sample_path, pos, step, "unexpected A16 reuse route"))
                    if route == "chunk" and source["sequence_start"]:
                        raise ValueError((sample_path, pos, step, "reuse crossed a sequence reset"))
                    if route == "step" and (step == 0 or schedule[step - 1] != schedule[step]
                                             or routes[step - 1] != "compute"):
                        raise ValueError((sample_path, pos, step, "adjacent step source is invalid"))
                    if armspec["model"] == "pi05" and "step_events" in row:
                        if route == "chunk":
                            if (previous_row is None or previous_row["routes"][step] != "compute"
                                    or int(previous_row["sequence"]) != int(row["sequence"])):
                                raise ValueError((sample_path, pos, step, "cross-query source did not compute"))
                            prior, prior_step = previous_row, step
                        else:
                            prior, prior_step = row, step - 1
                        expected_source = dict(rep=int(prior["rep"]), sequence=int(prior["sequence"]),
                                               frame=int(prior["frame"]), request=int(prior["index"]),
                                               step=prior_step, bits=schedule[prior_step])
                        if row["step_events"][step]["source"] != expected_source:
                            raise ValueError((sample_path, pos, step, "recorded residual identity differs"))
                    hits[route] += 1
            previous_row = row
    data = np.stack(values)
    initial = np.tile(data[:len(frozen["observations"])], (frozen["repetitions"], 1, 1))
    check = dict(n=len(data), shape=list(shape), temporal_order_verified=True,
                 repeated_observation_max_abs=float(np.max(np.abs(data - initial))))
    if is_a16:
        if armspec["arm"] == "D1" and not all(hits.values()):
            raise ValueError((sample_path, "D1 did not hit both reuse levels", hits))
        check["observed_reuse_hits"] = hits
        check["step_bits"] = schedule
    if armspec["model"] == "pi05" and armspec["arm"] in ("A", "B"):
        audit = read(sample_path.with_name("inputs-read.json"))
        with np.load(root / "inputs/requests.npz", allow_pickle=False) as archive:
            for index, record in enumerate(audit):
                for source, observed in (("front224", "base_0_rgb"), ("wrist224", "left_wrist_0_rgb")):
                    image = archive[source][index].astype(np.float32).transpose((2, 0, 1))
                    normalized = image * np.float32(1 / 255) * np.float32(2) - np.float32(1)
                    if array_sha(normalized) != record["images"][observed]:
                        raise ValueError((sample_path, index, observed, "native image hash differs"))
                if record["noise_sha256"] != frozen["observations"][index]["sha256"]["noise_pi05"]:
                    raise ValueError((sample_path, index, "native noise hash differs"))
        if len(audit) != len(frozen["observations"]):
            raise ValueError((sample_path, "native audit count differs"))
        check["normalized_native_camera_and_noise_sha256_verified"] = True
        check["prompt_token_ids"] = [item["prompt_token_ids"] for item in audit]
    return data, check


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    root = args.manifest.parent
    frozen = check_frozen(root)
    report = read(args.manifest)
    arm_checks = {}
    comparisons = {}
    samples = {}
    for arm in report["arms"]:
        if arm["status"] not in ("PASS", "MEASURED"):
            continue
        model, code = arm["model"], arm["arm"]
        data, check = check_arm(root, arm, frozen)
        arm_checks[f"{model}/{code}"] = check
        samples.setdefault(model, {})[code] = data
    for model, arms in samples.items():
        for first, second in combinations(arms, 2):
            delta = arms[first] - arms[second]
            result = {
                "mae": float(np.abs(delta).mean()), "rmse": float(np.sqrt(np.square(delta).mean())),
                "max_abs": float(np.abs(delta).max()), "identical_cpu_values": bool(np.all(delta == 0)),
            }
            if model == "cogact":
                result["binary_gripper_disagreements"] = int(np.count_nonzero(delta[..., -1]))
                result["binary_gripper_slots"] = int(delta[..., -1].size)
            comparisons[f"{model}/{first}-{second}"] = result
    args.out.write_text(json.dumps({"observations_sha256": frozen["archive_sha256"],
                                    "arms": arm_checks, "pairwise": comparisons}, indent=2) + "\n")


if __name__ == "__main__":
    main()

"""Independently validate GR00T closed-loop traces, actions and frozen episode pairing."""

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


def read(path):
    text = path.read_text(encoding="utf-8")
    # The archived LIBERO preflight writes its task-order notice before JSON.
    return json.loads(text[text.index("{"):])


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def validate_episode(path, frozen, arm, task, init):
    row = read(path)
    label = f"t{task:02d}-i{init:02d}"
    assert row["status"] == "COMPLETE" and row["arm"] == arm
    assert row["task_id"] == task and row["init_id"] == init and row["episode_seed"] == frozen["seed"]
    assert row["initial_state_sha256"] == frozen["init_sha256"]
    assert row["settled_state_sha256"] == frozen["sim_post_settle_sha256"]
    # The rollout records raw camera bytes. The shared preflight records the
    # 180-degree-rotated policy images, so compare the raw hashes arm to arm.
    assert set(row["settled_camera_sha256"]) == {"agentview_image", "robot0_eye_in_hand_image"}
    assert all(len(value) == 64 for value in row["settled_camera_sha256"].values())
    steps = row["simulator_steps"]
    assert row["horizon"] == 520 and row["replan"] == 8 and 0 < steps <= 520
    assert row["success"] or steps == 520
    with np.load(path.with_name("trajectory.npz"), allow_pickle=False) as data:
        chunks = data["predicted_actions"]
        actual = data["applied_controls"]
        assert np.isfinite(chunks).all() and np.isfinite(actual).all()
        assert chunks.shape == (row["query_count"], 16, 7) and actual.shape == (steps, 7)
        predicted = chunks[:, :8].reshape(-1, 7)[:steps].copy()
        predicted[:, -1] = -np.sign(2 * predicted[:, -1] - 1)
        np.testing.assert_array_equal(predicted, actual)
        assert row["terminal_state_sha256"] == digest(data["terminal_state"])
        assert data["eef_positions"].shape == (steps, 3)
    known = {}
    counts = Counter({"compute": 0, "step": 0, "chunk": 0})
    for index, query in enumerate(row["queries"]):
        assert query["query"] == index and query["query_seed"] == frozen["seed"] * 1000 + index
        assert query["sim_step"] == 8 * index and query["graph_replay_count"] == 5
        assert len(query["noise_sha256"]) == 64 and query["decoded_action_shape"] == [16, 7]
        floor = query["vlm_floor"]
        count = floor["original_widths"].count(2)
        assert len(floor["slot_labels"]) == len(floor["original_widths"]) == len(floor["executed_widths"]) == 40
        assert floor["promotions"] == count == 10
        assert floor["executed_widths"] == [4 if width == 2 else width for width in floor["original_widths"]]
        assert [event["bits"] for event in query["events"]] == [8, 4, 4, 8]
        assert [event["step"] for event in query["events"]] == list(range(4))
        assert query["fresh_dit_slots"] == [e["step"] for e in query["events"] if e["route"] == "compute"]
        for event in query["events"]:
            route, step, bits = (event[k] for k in ("route", "step", "bits"))
            counts[route] += 1
            if route == "compute":
                assert event["source"] is None and event["computed_blocks"] == 32
                known[index, step] = event
                continue
            assert arm == "D1" and route in ("step", "chunk") and event["computed_blocks"] == 0
            previous = (index, step - 1) if route == "step" else (index - 1, step)
            origin = known[previous]
            assert event["source"] == dict(rep=init, sequence=label, query=previous[0], frame=previous[0],
                                            step=previous[1], bits=bits, signature=event["signature"])
            assert origin["bits"] == bits and origin["signature"] == event["signature"]
    assert row["reuse_hits"] == counts
    assert len(row["queries"]) == row["query_count"] == (steps + 7) // 8
    return row


def verify_trace(folder, arm):
    config = read(folder / f"warm-trace-{arm}.json")
    with gzip.open(folder / f"warm-trace-{arm}.json.gz", "rt", encoding="utf-8") as stream:
        trace = json.load(stream)["traceEvents"]
    launches = sum(e.get("name") == "cudaGraphLaunch" for e in trace)
    names = [e["name"] for e in trace if e.get("cat") == "kernel"]
    scores = sum("route_default_or_alternate" in name for name in names)
    fresh = sum(name.startswith("ada_layer_norm_fp16_kernel(") for name in names)
    w2_transcodes = sum("qg128_transcode<1," in name for name in names)
    assert launches == config["cuda_graph_launches"] == 5
    assert scores == config["score_kernel_launches"] == 48
    assert fresh == config["fresh_dit_kernel_starts"] == (2 if arm == "D1" else 4)
    assert w2_transcodes == 0
    return dict(graph_launches=launches, gpu_scores=scores, computed_dit_starts=fresh, w2_transcodes=w2_transcodes)


def verify(run, attempt):
    protocol = read(run / "provenance/protocol.json")
    preflight = read(run / "provenance/simulator-preflight.json")
    matrix, traces = [], {}
    for task, pre in zip(protocol["task_ids"], preflight["tasks"], strict=True):
        folder = run / "arms/groot" / attempt / f"task-{task:02d}"
        assert task == pre["task_id"] and (folder / "exit-code").read_text().strip() == "0"
        traces[str(task)] = {arm: verify_trace(folder, arm) for arm in ("D1", "D2")}
        expected_floor = read(folder / "vlm-floor-proof.json")
        assert expected_floor["status"] == "PASS" and expected_floor["fallback_children_w2_routed_to_w4"] == 40
        for init, frozen in zip(protocol["init_ids"], pre["initial_states"], strict=True):
            assert init == frozen["init_id"]
            pair = {}
            for arm in ("D1", "D2"):
                path = folder / arm / f"t{task:02d}-i{init:02d}" / "episode.json"
                row = validate_episode(path, frozen, arm, task, init)
                for query in row["queries"]:
                    assert all(value == expected_floor[key] for key, value in query["vlm_floor"].items())
                pair[arm] = row
                matrix.append(dict(
                    arm=arm, task_id=task, init_id=init, seed=row["episode_seed"], success=row["success"],
                    steps=row["simulator_steps"], initial_state_sha256=row["initial_state_sha256"],
                    settled_state_sha256=row["settled_state_sha256"], path=path.relative_to(run).as_posix(),
                    reuse_hits=row["reuse_hits"],
                    physical_vlm_w2=0, vlm_w2_to_w4_count=sum(q["vlm_floor"]["promotions"] for q in row["queries"]),
                ))
            assert pair["D1"]["settled_camera_sha256"] == pair["D2"]["settled_camera_sha256"]
            for a, b in zip(pair["D1"]["queries"], pair["D2"]["queries"]):
                assert all(a[k] == b[k] for k in ("query", "sim_step", "query_seed", "noise_sha256"))
    return dict(status="PASS", model="groot", episodes=matrix, cupti_warm_trace=traces)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("attempt")
    args = parser.parse_args()
    result = verify(args.run, args.attempt)
    with (args.run / "provenance" / f"groot-{args.attempt}-verification.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")

"""Independently reconstruct the paired D1/D2 timing, actions and residual lineage."""

import argparse
from collections import Counter
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from audit_controls import CONFIG_SHA, MODELS, REQUEST_SHA, read, require, sha, trace_proof
from verify_actions import OUT_SHAPES, check_frozen, normalize_action


ROUTER_SLOTS = {"pi05": 55, "groot": 48, "cogact": 93}
STEPS = {"pi05": 10, "groot": 4, "cogact": 10}
ANCHORS = {"pi05": 16.789, "groot": 22.328, "cogact": 32.075}
ATTEMPTS = {"pi05": "paired-v2", "groot": "router-reuse-v1", "cogact": "reuse-pair-v3"}


def pair_rows(model, source, arm):
    parent = source if model == "pi05" else source / arm
    sample_path = parent / "samples.json"
    rows = read(sample_path)
    if isinstance(rows, dict):
        rows = rows["samples"]
    if model == "pi05":
        rows = [row for row in rows if row["arm"] == arm]
        lineage = [row for row in read(source / "reuse-events.json") if row["arm"] == arm]
        for row, evidence in zip(rows, lineage, strict=True):
            require(all(row[k] == evidence[k] for k in ("rep", "index", "sequence", "frame")),
                    "π0.5 timed sample and GPU replay identity")
            row.update(evidence)
    with np.load(parent / "actions.npz", allow_pickle=False) as archive:
        if model == "pi05":
            actions = np.stack([normalize_action(value, OUT_SHAPES[model]) for value in archive[arm]])
        else:
            actions = np.stack([normalize_action(archive[row["action"]], OUT_SHAPES[model]) for row in rows])
    return rows, actions, sample_path


def verify_lineage(rows, model, arm, frozen):
    order = [(rep, i) for rep in range(frozen["repetitions"]) for i in range(len(frozen["observations"]))]
    require([(row["rep"], row["index"]) for row in rows] == order, (model, arm, "replay order"))
    hit = Counter({"compute": 0, "step": 0, "chunk": 0})
    widths, graph_counts = [], set()
    by_identity = {(row["rep"], row["index"]): row for row in rows}
    sequence_starts = [i for i, obs in enumerate(frozen["observations"]) if obs["sequence_start"]]
    for row in rows:
        rep, index = row["rep"], row["index"]
        obs = frozen["observations"][index]
        require(all(int(row[key]) == obs[key] for key in ("sequence", "frame")) and
                ("seed" not in row or row["seed"] == obs["seed"]), (model, arm, index, "source identity"))
        events = row["events"]
        require([e["step"] for e in events] == list(range(STEPS[model])), (model, arm, index, "action slots"))
        for step, e in enumerate(events):
            route, bits = e["route"], e["bits"]
            require(route in hit and bits in (2, 4, 6, 8), (model, index, step, route, bits))
            hit[route] += 1
            if model in ("groot", "cogact"):
                require(e.get("executed_blocks", e.get("computed_blocks")) ==
                        ({"groot": 32, "cogact": 12}[model] if route == "compute" else 0),
                        (model, index, step, "physical denoise blocks"))
            if route == "compute":
                require(e.get("source") is None and "source_step" not in e, (model, index, step, "compute provenance"))
                continue
            require(arm == "D1" and (route != "chunk" or not obs["sequence_start"]),
                    (model, index, step, "unexpected reuse"))
            source_index, source_step = (index, step - 1) if route == "step" else (index - 1, step)
            require(source_index >= 0 and source_step >= 0, (model, index, step, "negative source"))
            prior = by_identity[rep, source_index]
            require(int(prior["sequence"]) == obs["sequence"] and
                    int(prior["frame"]) + (route == "chunk") == int(row["frame"]) and
                    prior["events"][source_step]["route"] == "compute" and
                    prior["events"][source_step]["bits"] == bits, (model, index, step, "stale residual source"))
            if model == "cogact":
                source = {"rep": e["source_rep"], "sequence": e["source_sequence"], "query": e["source_query"],
                          "step": e["source_step"], "bits": e["source_bits"]}
            else:
                source = e["source"]
            query_key = "request" if model == "pi05" else "query"
            expected_query = (source_index if model == "pi05" else
                              source_index - max(start for start in sequence_starts if start <= source_index))
            require(int(source["sequence"]) == obs["sequence"] and source["rep"] == rep and
                    source[query_key] == expected_query and source["bits"] == bits and source["step"] == source_step,
                    (model, index, step, "recorded residual origin"))
            if "frame" in source:
                require(source["frame"] == prior["frame"], (model, index, step, "residual source frame"))
            if model == "groot":
                require(source["signature"] == e["signature"] == prior["events"][source_step]["signature"],
                        (model, index, step, "residual precision signature"))
        widths.append([e["bits"] for e in events])
        graph_counts.add(row.get("graph_replays", row.get("graph_replay_count", 1)))
    require((hit["step"] > 0, hit["chunk"] > 0) == (arm == "D1", arm == "D1"), (model, arm, hit))
    require(graph_counts == {5 if model == "groot" else 1}, (model, arm, "graph launch plan"))
    return dict(compute=hit["compute"], adjacent=hit["step"], cross=hit["chunk"],
                steps_total=sum(hit.values()), graph_replays_per_query=next(iter(graph_counts))), widths


def gpu_proof(model, source, d1, d2, frozen):
    n = len(frozen["observations"])
    if model == "pi05":
        config = read(source / "actual-config.json")
        trace = trace_proof(source)
        expected = read(source / "route-proof.json")["locked_routes"]
        physical = read(source / "trace-kernel-verification.json")
        inputs = read(source / "inputs-read.json")
        require(inputs["D1"] == inputs["D2"] and config["fixture_sha256"] == REQUEST_SHA and
                config["checkpoint_sha256"] == "6e052995aa547746184779badaed2a3b13c82800847ac935045813c003462298",
                "π0.5 shared fixture, actual staged input and checkpoint")
        for record, obs in zip(inputs["D1"], frozen["observations"], strict=True):
            require(all(record["source_sha256"][k] == obs["sha256"][k] for k in
                        ("front224", "wrist224", "state", "noise_pi05")), "π0.5 staged source hashes")
        require(config["status"] == "PASS" and config["gpu_router_slots"] == 55 and physical["status"] == "PASS" and
                read(source / "action-error.json")["d2_anchor_bit_exact"] and
                trace["graph_launch_apis"]["cudaGraphLaunch"] == physical["real_graph_launches"] == 2*n,
                "π0.5 actual anchored CUDA Graph")
        for row in (*d1, *d2):
            markers = [e["bits"] if e["route"] == "compute" else -e["bits"] -
                       (16 if e["route"] == "chunk" else 0) for e in row["events"]]
            require(row["actual_gpu_locked_widths"] == expected[row["index"]] and
                    row["actual_gpu_action_markers"] == markers and
                    [expected[row["index"]][slot] for slot in config["action_slots"]] ==
                    [event["bits"] for event in row["events"]], "π0.5 locked GPU branch audit")
        for evidence in physical["queries"]:
            rows = d1 if evidence["arm"] == "D1" else d2
            row = rows[evidence["index"]]
            require(evidence["gpu_router_scores"] == 55 and
                    evidence["action_fused_residual_norms"] == 36*row["compute_steps"] and
                    evidence["add_kernels"] == physical["baseline_add_kernels"] + row["adjacent_hits"] + row["cross_hits"],
                    "π0.5 physical compute and reuse kernels")
        audited = [bits for row in read(source / "unlocked-router-audit.json") for bits in row["gpu_selected_widths"]]
        return dict(locked_slots=55, actual_profiled_graph_launches=trace["graph_launch_apis"]["cudaGraphLaunch"],
                    physical_trace_receipt=physical,
                    unlocked_widths=dict(Counter(audited)), d2_anchor_action_bit_exact=True)
    if model == "groot":
        configs = {arm: read(source / arm / "config.json") for arm in ("D1", "D2")}
        cfg = configs["D1"]
        require(all(cfg[k] == configs["D2"][k] for k in ("observation_hashes", "consumed_source_io",
                    "libero_request_archive_sha256", "checkpoint_manifest_sha256", "quantized_operands")) and
                cfg["libero_request_archive_sha256"] == REQUEST_SHA and
                cfg["checkpoint_manifest_sha256"] == "6ff7d41b8d7acf23063f2509fbe987cffdb346f18d8b02f1fb9632ce205cb0b1" and
                sha(source / "D1/installation.json") == sha(source / "D2/installation.json"),
                "GR00T actual input, checkpoint and shared QG128 installation")
        for observed, expected in zip(cfg["observation_hashes"], frozen["observations"], strict=True):
            require(observed["rgb_sha256"] == {"image": expected["sha256"]["front"],
                                               "wrist_image": expected["sha256"]["wrist"]} and
                    all(observed[field] == expected["sha256"][key] for field, key in
                        (("noise_fp32_sha256", "noise_groot"), ("state_sha256", "state"),
                         ("instruction_sha256", "instruction_utf8"))), "GR00T request source SHA-256")
        for a, b in zip(d1, d2, strict=True):
            def selected(row):
                return [(e["slot"], e["bits"]) for e in row["gpu_routed_slots"]]
            require(len(selected(a)) == 48 and selected(a) == selected(b), "GR00T actual locked GPU branches")
            for row in (a, b):
                require(row["gpu_routed_slots"][-4:] == [dict(slot=f'denoise.{e["step"]}', bits=e["bits"],
                    execution="model_compute" if e["route"] == "compute" else "residual_add") for e in row["events"]],
                    "GR00T actual compute/reuse routing branch")
        profiles = {}
        for arm, rows in (("D1", d1), ("D2", d2)):
            require(read(source / arm / "status.json")["status"] == "PASS", (model, arm, "run status"))
            config = configs[arm]
            profiles[arm] = {}
            for name in ("trace_sequence_start", "trace_cross_request"):
                report = config[name]
                index = report["query_index"]
                with gzip.open(source / arm / report["trace"], "rt", encoding="utf-8") as stream:
                    events = json.load(stream)["traceEvents"]
                api_launches = sum(e.get("name") == "cudaGraphLaunch" for e in events)
                gpu_scorers = sum("route_default_or_alternate" in e.get("name", "") and e.get("cat") == "kernel"
                                  for e in events)
                fresh_starts = sum(e.get("name", "").startswith("ada_layer_norm_fp16_kernel(") and e.get("cat") == "kernel"
                                   for e in events)
                slots = sum(e["route"] == "compute" for e in rows[index]["events"])
                require(api_launches == report["cuda_graph_launches"] == 5 and
                        gpu_scorers == report["score_kernel_launches"] == 48 and slots == fresh_starts ==
                        report["fresh_dit_kernel_starts"], (model, arm, name, "CUPTI mismatch"))
                profiles[arm][str(index)] = dict(graph_launches=api_launches, gpu_scorers=gpu_scorers,
                                                  fresh_dit_starts=slots)
        return dict(locked_slots=48, profiler_queries=profiles)

    d1_config, d2_config = (read(source / arm / "actual-config.json") for arm in ("D1", "D2"))
    require(d1_config.pop("reuse_enabled") and not d2_config.pop("reuse_enabled") and d1_config == d2_config
            and d1_config["fp8_algorithms_frozen"], "CogACT frozen same-process FP8 configuration")
    inputs = read(source / "inputs-read.json")
    require(inputs["sha256"] == REQUEST_SHA and sha(source / "installation.json") == d1_config["installation_sha256"],
            "CogACT frozen requests and shared QG128 installation")
    for observed, expected in zip(inputs["rows"], frozen["observations"], strict=True):
        require(all(observed[field] == expected["sha256"][key] for field, key in
                    (("front_sha256", "front"), ("noise_sha256", "noise_cogact"),
                     ("state_sha256", "state"), ("instruction_sha256", "instruction_utf8"))),
                "CogACT request source SHA-256")
    profiles = [read(source / arm / "graph-proof.json") for arm in ("D1", "D2")]
    require(profiles[0]["fp8_gemm"] == profiles[1]["fp8_gemm"], "CogACT identical FP8 CUPTI kernel signatures")
    audits = [read(source / arm / "router-replay-audit.json") for arm in ("D1", "D2")]
    require(len(audits[0]["labels"]) == 93 and audits[0]["labels"] == audits[1]["labels"], "CogACT slot labels")
    for a, b in zip(audits[0]["requests"], audits[1]["requests"], strict=True):
        require(a["selected_widths"] == b["selected_widths"] and len(a["selected_widths"]) == 93,
                "CogACT actual locked GPU branches")
    for arm, profile, rows in zip(("D1", "D2"), profiles, (d1, d2), strict=True):
        noise = read(source / arm / "noise-proof.json")
        require([row["actual_noise_sha256"] for row in noise] ==
                [row["sha256"]["noise_cogact"] for row in frozen["observations"]] and
                all(row["action_slots"] == list(range(16)) and row["internal_action_shape"] == [1, 16, 7] and
                    row["output_shape"] == [16, 7] for row in rows), "CogACT physical noise and slots")
        fresh = sum(e["route"] == "compute" for row in rows if row["rep"] == 0 for e in row["events"])
        require(profile["cuda_graph_launches"] == n and profile["gpu_scorer_calls"] == n*93 and
                profile["gpu_dit_residual_layernorm_calls"] == 23*fresh and
                read(source / arm / "status.json")["status"] == "PASS", ("CogACT CUPTI physical trace", arm))
    return dict(locked_slots=93, fp8_kernel_geometry_and_counts_equal=True, scorers_per_profiled_arm=n*93,
                graph_launches_per_profiled_arm=n, fp8_config=d1_config["fp8_cache"])


def paired(run, attempts):
    frozen = check_frozen(run)
    require(frozen["archive_sha256"] == REQUEST_SHA and sha(run / "provenance/comparison.md") == CONFIG_SHA,
            "Frozen D-pair archive and table match authorization")
    result = {}
    sample_csv = []
    for model, attempt in attempts.items():
        source = run / "arms" / model / attempt
        rows, actions, summaries, widths = {}, {}, {}, {}
        for arm in ("D1", "D2"):
            rows[arm], actions[arm], sample_path = pair_rows(model, source, arm)
            summary, widths[arm] = verify_lineage(rows[arm], model, arm, frozen)
            for row in rows[arm]:
                ms = row.get("wall_ms", row.get("ms"))
                require(ms > 0 and np.isfinite(ms), (model, arm, "CPU latency"))
                sample_csv.append(dict(model=model, arm=arm, rep=row["rep"], index=row["index"], wall_ms=ms))
            summaries[arm] = dict(**summary, samples=sample_path.relative_to(run).as_posix(),
                                  output_shape=list(OUT_SHAPES[model]))
        require(widths["D1"] == widths["D2"], (model, "denoise precision differs"))
        delta = actions["D1"] - actions["D2"]
        error = dict(mae=float(np.abs(delta).mean()), rmse=float(np.sqrt(np.square(delta).mean())),
                     max_abs=float(np.abs(delta).max()))
        if model == "cogact":
            error.update(gripper_disagreements=int(np.count_nonzero(delta[..., -1])),
                         gripper_slots=int(delta[..., -1].size))
        proof = gpu_proof(model, source, rows["D1"], rows["D2"], frozen)
        result[model] = dict(status="PASS", source=source.relative_to(run).as_posix(), arms=summaries,
                             action_error=error, gpu=proof, anchor_ms=ANCHORS[model])
    return result, sample_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--attempt", action="append", default=[], metavar="MODEL=FOLDER")
    args = parser.parse_args()
    attempts = ATTEMPTS | dict(arg.split("=", 1) for arg in args.attempt)
    require(set(attempts) == set(MODELS), "Three named D1/D2 pairs required")
    report, samples = paired(args.run, attempts)
    (args.run / "provenance/d-pair-audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with (args.run / "provenance/d-timing-samples.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(samples[0]))
        writer.writeheader()
        writer.writerows(samples)


if __name__ == "__main__":
    main()

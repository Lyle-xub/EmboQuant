"""Validate and render the isolated full-token hybrid timing results."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
import csv
import gzip
from hashlib import file_digest, sha256
from html import escape
import json
import os
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

from paper_style import BASELINE, METHOD, bar_style, figsize, panel_title, paper_axis, save_paper, use_venue


ARMS = ("D1", "D2")
WIDTHS = (2, 4, 6, 8)
COUNTS = ("vision", "action_selected", "action_compute", "action_step", "action_chunk")
SUBJECTS = {
    "installed-base": ("CogACT-Base", "1d35ec754c5c1ed7ab9ac22c9aba478e7269bab7db5b40df2703b2dc1e1009c0"),
    "libero": ("CogACT-LIBERO", "e8ba4c6d08edc5284727c9650e814e7461265ebdd38fb0a62e1c789fd152c9bd"),
}
ARCHIVE_SHA = "8b4e487c0b47f2bb853ef155be94abf51b7e9f61d14b9421e01af81aaa767b59"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, description):
    if not condition:
        raise ValueError(description)


def file_sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def array_sha(value):
    return sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def check_fixtures(root):
    file = root / "inputs/frozen-sequences.npz"
    manifest = read(file.with_suffix(".json"))
    require(file_sha(file) == manifest["archive_sha256"] == ARCHIVE_SHA, "Frozen archive SHA-256 changed")
    fixtures = manifest["queries"]
    sequences = {}
    with np.load(file, allow_pickle=False) as data:
        require(data["front"].shape == (20, 256, 256, 3) and data["front"].dtype == np.uint8
                and data["noise"].shape == (20, 1, 16, 7) and data["noise"].dtype == np.float32
                and data["state"].shape == (20, 8), "Unexpected frozen camera/state/noise geometry")
        for i, row in enumerate(fixtures):
            require(row["case"] == i and 8 * row["query_index"] == row["action_index"], ("Fixture order", i))
            for field, label in (("front", "raw_front_sha256"), ("state", "state_sha256"), ("noise", "noise_sha256")):
                require(array_sha(data[field][i]) == row[label], ("Source digest", i, field))
            require(array_sha(data["front"][i, ::-1, ::-1]) == row["historical_rotated_front_sha256"], ("Camera orientation", i))
            sequences.setdefault(row["sequence"], []).append(i)
    require(len(fixtures) == len({row["raw_front_sha256"] for row in fixtures}) == 20 and sorted(map(len, sequences.values())) == [5] * 4,
            "Require four distinct real ordered H8 sequences and 20 distinct frames")
    return fixtures, sequences


def pair_orders(sequences, repetitions, seed):
    rng = np.random.default_rng(seed)
    names = list(sequences)
    orientation = rng.integers(0, 2, size=len(names))
    for rep in range(repetitions):
        for index in rng.permutation(len(names)):
            arm = ARMS[(int(orientation[index]) + rep) % 2]
            for case in sequences[names[index]]:
                yield rep, case, arm


def receipts(records):
    keyed = {(row["repetition"], row["arm"], row["case"]): row for row in records}
    require(len(keyed) == len(records), "Duplicate action route receipt")
    return keyed


def count_widths(row, prior, scope, counters):
    arm, receipt = row["arm"], row["receipt"]
    widths, names = receipt["actual_widths"], receipt["router_labels"]
    events = receipt["events"]
    require(len(names) == len(set(names)) == len(widths) == 61 and widths == receipt["natural_widths"]
            and all(width in WIDTHS for width in widths) and all(name.startswith("vlm.vision_backbone.") for name in names[:51])
            and names[51:] == [f"denoise.{i}" for i in range(10)], ("Live CUDA slot scope", arm, scope))
    require(len(events) == 10 and receipt["output_shape"] == [16, 7] and not receipt["graph_captured"]
            and [entry["bits"] for entry in events] == widths[51:] and receipt["graph_replays"] > 0,
            ("Action or graph shape", arm, scope))
    frames = receipt["language_prefill"]
    require(receipt["visual_tokens"] == frames["visual_tokens"] == 256
            and receipt["full_language_rows"] == frames["token_rows"] == receipt["text_tokens"] + 256
            and frames["layer_token_rows"] == [receipt["full_language_rows"]] * 32, ("Full physical token rows", arm, scope))
    counters["vision"].update(widths[:51])
    counters["action_selected"].update(widths[51:])
    computed = []
    physical_widths = list(widths[:51])
    for step, (event, width) in enumerate(zip(events, widths[51:], strict=True)):
        route = event["route"]
        require(route in ("compute", "step", "chunk") and event["step"] == step
                and event["executed_blocks"] == (12 if route == "compute" else 0), ("Real block coverage", scope, step))
        counters[f"action_{route}"].update((width,))
        if route == "compute":
            computed.append(step)
            physical_widths.append(width)
            continue
        physical_widths.append(None)
        require(arm == "D1" and (route != "chunk" or (scope > 0 and step < 6)), ("Invalid reuse mode", scope, step))
        if route == "chunk":
            gate = receipt["chunk_distance"]
            require(gate is not None and gate[0] <= .10 and gate[1] <= .35, ("Invalid original cross-query eligibility", scope, step))
        query, source_step = (scope, step - 1) if route == "step" else (scope - 1, step)
        require(source_step >= 0 and (event["source_sequence"], event["source_query"], event["source_step"], event["source_bits"]) ==
                (row["sequence"], query, source_step, width), ("Same precision/sequence source", scope, step))
        source = (events if route == "step" else prior["receipt"]["events"])[source_step]
        require(source["route"] == "compute" and source["bits"] == width, ("Reuse of invalid residual", scope, step))
    if scope == 0:
        require(receipt["chunk_hits"] == 0 and (arm != "D1" or receipt["cache_reset"]), ("Sequence cache reset", row))
    require(computed == receipt["computed_steps"] and sum(r["route"] == "step" for r in events) == receipt["step_hits"]
            and sum(r["route"] == "chunk" for r in events) == receipt["chunk_hits"], ("Action receipt sums", row))
    require(receipt.get("physical_compute_widths") == physical_widths, ("Physical precision and skipped-width inventory", arm, scope))
    return len(computed), receipt["step_hits"], receipt["chunk_hits"]


def find_key(value, key):
    if isinstance(value, dict):
        if key in value:
            yield value[key]
        for nested in value.values():
            yield from find_key(nested, key)
    elif isinstance(value, list):
        for nested in value:
            yield from find_key(nested, key)


def trace_receipts(path):
    summary = read(path / "trace-proof.json")
    file = path / "graph-trace.json.gz"
    require(summary["status"] == "PASS" and summary["trace_sha256"] == file_sha(file), "Physical trace or digest changed")
    with gzip.open(file, "rt", encoding="utf-8") as stream:
        events = json.load(stream)["traceEvents"]
    kernel = sorted((entry for entry in events if entry.get("cat") == "kernel"), key=lambda entry: entry["ts"])
    timestamps = [entry["ts"] for entry in kernel]
    launches = sorted(entry["ts"] for entry in events if entry["name"] == "cudaGraphLaunch")
    annotations = {entry["name"]: entry for entry in events if entry.get("cat") == "user_annotation" and "hybrid/" in entry["name"]}
    expected = read(path / "profile-events.json")
    require(len(expected) == len(summary["rows"]) == 20, "Missing physical full-sequence traces")
    results = []
    for reference, claimed in zip(expected, summary["rows"], strict=True):
        case = reference["name"]
        marker = annotations[case]
        start, end = marker["ts"], marker["ts"] + marker["dur"]
        region = kernel[bisect_left(timestamps, start):bisect_right(timestamps, end)]
        count = bisect_right(launches, end) - bisect_left(launches, start)
        names = [entry["name"].lower() for entry in region]
        begins = [i for i, name in enumerate(names) if "cogact_fixed_language_begin" in name]
        ends = [i for i, name in enumerate(names) if "cogact_fixed_language_end" in name]
        require(len(begins) == len(ends) == 1 and begins[0] < ends[0], ("Physical language bounds", case))
        llm = names[begins[0]:ends[0] + 1]
        scorer = lambda name: any(tag in name for tag in ("route_default_or_alternate", "tiny_activation_router", "hybrid_action_route"))
        fp8 = sum("e4m3" in name and ("gemm" in name or "cutlass" in name) for name in llm)
        vision_scores = sum("route_default_or_alternate" in name for name in names)
        action_scores = sum("hybrid_action_route" in name for name in names)
        action_markers = sum("hybrid_action_store_receipt" in name for name in names)
        physical = (count, fp8, sum(map(scorer, llm)), vision_scores + action_scores, vision_scores, action_scores,
                    action_markers, sum("qg128_cogact_residual_layernorm" in name for name in names))
        computed = len(reference["receipt"]["computed_steps"])
        require(physical == (reference["receipt"]["graph_replays"], 128, 0, 61, 51, 10, 10, 23 * computed),
                ("CUPTI actual execution", case, physical))
        require(physical == tuple(claimed[name] for name in ("graph_launches", "fixed_language_fp8_gemms", "fixed_language_scores",
                "live_vision_action_scores", "live_vision_scores", "live_action_scores", "physical_action_receipt_markers",
                "actual_dit_residual_norms")), ("CUPTI summary mismatch", case))
        results.append(dict(name=case, graph_replays=count, fixed_fp8=fp8, live_scorers=61, actual_dit_norms=physical[-1],
                            compute_steps=computed))
    return results


def numbers(data, key):
    return np.asarray([float(row[key]) for row in data], dtype=np.float64)


def verify_attempt(path, fixtures, sequences):
    status, method = read(path / "status.json"), read(path / "method.json")
    subject = status["model_subject"]
    checkpoint = SUBJECTS[subject][1]
    require(status["status"] == "PASS" and method["model_subject"] == subject
            and method["input_archive_sha256"] == ARCHIVE_SHA, "Unaccepted completed attempt")
    known = set(find_key(method, "checkpoint_sha256")) | set(find_key(method, "source_checkpoint_sha256"))
    require(checkpoint in known and not (known & ({entry[1] for entry in SUBJECTS.values()} - {checkpoint})),
            ("Checkpoint SHA-256 mismatch", known, checkpoint))
    installation = read(path / "hybrid-installation.json")
    require(installation["checkpoint"]["checkpoint_sha256"] == checkpoint
            and tuple(installation[k] for k in ("live_vision_slots", "live_action_slots", "routed_language_slots")) == (51, 10, 0)
            and installation["language"]["physical_fp8_gemm_count"] == 128
            and installation["cross_query_retained_step_range"] == list(range(6))
            and (installation["observation_limit"], installation["state_limit"]) == (.10, .35),
            "Actual installation differs from the matched hybrid scope or archived reuse gate")
    warm = read(path / "warmup.json")
    for sequence, cases in sequences.items():
        for arm in ARMS:
            for item, case in zip(warm[f"{sequence}/{arm}"], cases, strict=True):
                noise = item["device_input_witness"]
                require(noise["actual_noise_sha256"] == fixtures[case]["noise_sha256"]
                        and noise["noise_shape"] == [1, 16, 7] and noise["noise_dtype"] == "torch.float32",
                        ("Staged device noise differs from frozen FP32 bytes", sequence, arm, case))
    prompts = read(path / "prompt-proof.json")
    require(prompts["status"] == "PASS" and {row["task"] for row in prompts["rows"]} == {0, 9}
            and all(row["expected_ids_sha256"] == row["native_prepare_ids_sha256"]
                    and row["assistant_cognition_suffix"] == [29871, 2] and not row["tokenizer_truncation"]
                    and row["total_language_rows"] == row["prompt_tokens"] + 256 for row in prompts["rows"]),
            "Frozen original token identity or prompt suffix differs")
    prompt_rows = {row["task"]: row["total_language_rows"] for row in prompts["rows"]}

    capture = trace_receipts(path)
    observed = receipts(read(path / "events.json"))
    with (path / "timing.csv").open(encoding="utf-8", newline="") as stream:
        timing = list(csv.DictReader(stream))
    order = list(pair_orders(sequences, status["repetitions"], status["order_seed"]))
    n = len(timing)
    require(n == len(order) == status["paired_samples"] and len(observed) == 2 * n, "Incomplete paired timing / receipt count")
    widths = {arm: {stage: Counter() for stage in COUNTS} for arm in ARMS}
    with np.load(path / "actions.npz", allow_pickle=False) as data:
        require(len(data.files) == 2 * n, "Incomplete paired CPU action arrays")
        for row, (rep, case, order_arm) in zip(timing, order, strict=True):
            item = fixtures[case]
            require((int(row["repetition"]), int(row["case"]), row["first_arm"], row["sequence"],
                     int(row["query_index"]), int(row["action_index"]), int(row["seed"])) ==
                    (rep, case, order_arm, item["sequence"], item["query_index"], item["action_index"], item["seed"]),
                    ("Frozen paired order / noise seed", rep, case))
            q = item["query_index"]
            actions = []
            for arm in ARMS:
                current = observed[(rep, arm, case)]
                require(current["sequence"] == item["sequence"] and current["query_index"] == q, ("Receipt identity", rep, case))
                require(current["receipt"]["full_language_rows"] == prompt_rows[item["task"]], ("Runtime and tokenizer rows differ", rep, case))
                previous = observed[(rep, arm, sequences[item["sequence"]][q - 1])] if q else None
                observed_counts = count_widths(current, previous, q, widths[arm])
                require(observed_counts == tuple(int(row[f"{arm.lower()}_{key}"]) for key in ("compute_steps", "step_hits", "chunk_hits")),
                        ("CSV reuse routing disagrees with actual evidence", rep, case))
                action = data[f"r{rep}-c{case}-{arm}"]
                require(action.shape == (16, 7) and np.isfinite(action).all() and np.isin(action[:, 6], (-1., 1.)).all(),
                        ("Invalid decoded CPU action", rep, case))
                actions.append(action.astype(np.float64))
            difference = np.abs(actions[0][:, :6] - actions[1][:, :6])
            require(np.allclose((difference.mean(), difference.max(), difference[:8].mean()),
                    tuple(float(row[k]) for k in ("pose_mae", "pose_max", "first8_pose_mae")))
                    and int(row["first8_gripper_mismatches"]) == np.count_nonzero(actions[0][:8, 6] != actions[1][:8, 6]),
                    ("Action error not reproduced", rep, case))
            left, right = (observed[(rep, arm, case)]["receipt"]["actual_widths"] for arm in ARMS)
            require((sum(a != b for a, b in zip(left[:51], right[:51], strict=True)),
                      sum(a != b for a, b in zip(left[51:], right[51:], strict=True))) ==
                     (int(row["different_vision_choices"]), int(row["different_action_choices"])),
                     ("Live inter-arm route differences", rep, case))
    metrics = {}
    for arm in ARMS:
        timers = numbers(timing, f"{arm.lower()}_ms")
        val = widths[arm]
        require(np.isfinite(timers).all() and (timers > 0).all(), ("Invalid synchronized CPU query time", arm))
        require(sum(val["vision"].values()) == 51 * n and sum(val["action_selected"].values()) == 10 * n and all(
                val["action_selected"][w] == sum(val[key][w] for key in COUNTS[2:]) for w in WIDTHS), ("Selected/executed width sums", arm))
        entry = dict(p50_ms=float(np.median(timers)), p90_ms=float(np.percentile(timers, 90)),
                     computed_steps=sum(val["action_compute"].values()), step_hits=sum(val["action_step"].values()),
                     chunk_hits=sum(val["action_chunk"].values()))
        claimed = status["arms"][arm]
        require(np.allclose(list(entry.values()), [claimed[key] for key in entry]), ("Rebuilt stats differ", arm))
        metrics[arm] = {**entry, "widths": {key: {str(w): val[key][w] for w in WIDTHS} for key in COUNTS}}
    require(metrics["D2"]["computed_steps"] == 10 * n and metrics["D2"]["step_hits"] == metrics["D2"]["chunk_hits"] == 0,
            "D2 did not execute every DiT stack")
    d1, d2 = (numbers(timing, f"{arm.lower()}_ms") for arm in ARMS)
    delta = d2 - d1
    speed = float(np.median(d2 / d1))
    require(np.isclose(speed, status["median_paired_speedup"]), "Paired speedup differs from the original timer")
    return dict(status="PASS", attempt=path.name, subject=subject, checkpoint_sha256=checkpoint, pairs=n,
                arms=metrics, paired_speedup=speed, p50_ratio=float(np.median(d2) / np.median(d1)),
                delta_median_ms=float(np.median(delta)), delta_p10_ms=float(np.percentile(delta, 10)),
                delta_p90_ms=float(np.percentile(delta, 90)), paired_ms=delta.tolist(),
                pose_mae=float(numbers(timing, "pose_mae").mean()), pose_max=float(numbers(timing, "pose_max").max()),
                first8_pose_mae=float(numbers(timing, "first8_pose_mae").mean()),
                first8_gripper_mismatches=int(numbers(timing, "first8_gripper_mismatches").sum()),
                first8_gripper_commands=8 * n, language_rows=sorted(set(prompt_rows.values())),
                different_vision_choices=int(numbers(timing, "different_vision_choices").sum()),
                different_action_choices=int(numbers(timing, "different_action_choices").sum()),
                physical_profiles=capture)


def verify_reference(root, accepted):
    file = root / "report/matched-reference.json"
    current = next((row for row in accepted if row["subject"] == "libero"), None)
    if not file.is_file() or current is None:
        return None
    reference = read(file)
    control = root / "controls/libero-reference-v1"
    meta = read(control / "status.json")
    require(reference["fixture_sha256"] == meta["frozen_inputs_sha256"] == ARCHIVE_SHA and
            reference["checkpoint_sha256"] == meta["checkpoint"]["checkpoint_sha256"] == current["checkpoint_sha256"],
            "Native/fixed controls and hybrid do not share the same checkpoint and frozen source inputs")
    with (control / "timing.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    n = reference["pairs_per_arm"]
    keys = {f'r{row["rep"]}-c{row["case"]}' for row in rows}
    require(len(keys) == len(rows) == n == meta["n"] == current["pairs"], "Incomplete matched cross-process controls")
    for arm in ("native", "fixed"):
        lat = numbers(rows, f"{arm}_ms")
        target = reference["arms"][arm]
        require(np.allclose((np.median(lat), np.percentile(lat, 90)), (target["p50_ms"], target["p90_ms"])),
                ("Rebuilt control timing does not match the summary", arm))
    with (np.load(control / "actions.npz", allow_pickle=False) as native,
          np.load(root / current["raw_dir"] / "actions.npz", allow_pickle=False) as hybrid):
        for arm in ("fixed", "D1", "D2"):
            file = native if arm == "fixed" else hybrid
            expected = reference["arms"][arm]
            if arm in ARMS:
                stats = current["arms"][arm]
                require(np.allclose((stats["p50_ms"], stats["p90_ms"]), (expected["p50_ms"], expected["p90_ms"])),
                        ("Rebuilt hybrid timing differs from the matched reference", arm))
            mean, peak, flips = [], [], 0
            for key in keys:
                raw, real = native[f"{key}-native"], file[f"{key}-{arm}"]
                require(raw.shape == real.shape == (16, 7), ("Cross-process action geometry", arm, key))
                pose = np.abs(raw[:8, :6] - real[:8, :6])
                mean.append(pose.mean())
                peak.append(pose.max())
                flips += int(np.count_nonzero(raw[:8, 6] != real[:8, 6]))
            require(np.allclose((np.mean(mean), np.max(peak)), (expected["physical_first8_mae_vs_native"],
                    expected["physical_first8_max_vs_native"])) and flips == expected["first8_gripper_mismatches_vs_native"]
                    and expected["first8_gripper_checks"] == 8 * n, ("Cross-process decoded action digest disagrees", arm))
    return reference


def verify_repeatability(root, accepted):
    file = root / "report/repeatability.json"
    if not file.is_file() or not accepted:
        return None
    data = read(file)
    require(data["status"] == "PASS" and all(file_sha(root / path) == expected
            for path, expected in data["source_files_sha256"].items()), "A/A diagnostic source changed")
    repeat = data["repeatability"]
    current = next(row for row in accepted if row["subject"] == "libero")
    require(np.isclose(repeat["D1/D2"]["first8_pose_mae_mean"], current["first8_pose_mae"])
            and repeat["D1/D2"]["first8_gripper_mismatches"] == current["first8_gripper_mismatches"],
            "A/A diagnostic does not match the measured D1/D2 arm")
    keys = ("n", "first8_pose_mae_mean", "first8_gripper_mismatches", "first8_gripper_denominator")
    result = {arm: {key: repeat[arm][key] for key in keys} for arm in ("D1/D1", "D2/D2")}
    result["cross_identical_vision"] = {key: repeat["D1/D2"]["identical_vision_route"][key] for key in keys}
    return result


def latency_figure(row, directory):
    fig, (left, right) = plt.subplots(1, 2, figsize=figsize("text", 2.35), gridspec_kw={"width_ratios": [1.1, 1]})
    metrics = row["arms"]
    for index, arm in enumerate(("D2", "D1")):
        y = 1 - index
        color = BASELINE if arm == "D2" else METHOD
        values = metrics[arm]
        left.barh(y, values["p50_ms"], height=.34, **bar_style(color))
        left.plot([values["p50_ms"], values["p90_ms"]], [y, y], color="#222222", lw=.8, marker="|", ms=6)
        left.text(values["p90_ms"] + .7, y, f'{values["p50_ms"]:.2f}', va="center")
    left.set(xlim=(0, max(v["p90_ms"] for v in metrics.values()) * 1.22), xlabel="CPU-to-CPU latency (ms)", yticks=[0, 1], yticklabels=["D1", "D2"])
    paper_axis(left, grid_axis="x")
    panel_title(left, "(a) Per-arm query latency")
    values = np.sort(row["paired_ms"])
    right.step(values, (np.arange(len(values)) + 1) / len(values), where="post", color="#405e7e", lw=1.15)
    right.axvline(0, color="#444444", lw=.8, ls="--")
    right.axvline(row["delta_median_ms"], color="#405e7e", lw=.75, ls=":")
    right.set(xlabel="Paired D2 - D1 (ms)", ylabel="Empirical fraction", ylim=(0, 1.03))
    paper_axis(right, grid_axis="both")
    panel_title(right, "(b) Within-request difference")
    fig.tight_layout(pad=.9, w_pad=1.25)
    fig.savefig(directory / f'{row["attempt"]}-latency.svg', bbox_inches="tight", pad_inches=.02, facecolor="white")
    save_paper(fig, directory / f'{row["attempt"]}-latency')
    plt.close(fig)


def width_figure(row, directory):
    fig, (left, right) = plt.subplots(1, 2, figsize=figsize("text", 2.65))
    n = row["pairs"]
    x = np.arange(len(WIDTHS))
    for index, (arm, color) in enumerate((("D2", BASELINE), ("D1", METHOD))):
        x_arm = x + (index - .5) * .32
        widths = row["arms"][arm]["widths"]
        left.bar(x_arm, [widths["vision"][str(w)] / n for w in WIDTHS], .29, **bar_style(color))
        bottom = np.zeros(len(WIDTHS))
        for key, hatch in (("action_compute", None), ("action_step", "////"), ("action_chunk", "....")):
            values = np.asarray([widths[key][str(w)] / n for w in WIDTHS])
            right.bar(x_arm, values, .29, bottom=bottom, **bar_style(color, hatch=hatch))
            bottom += values
    for axis, title, label in ((left, "(a) Vision selections and execution", "Vision blocks per query"),
                               (right, "(b) Action selections by execution", "Denoising steps per query")):
        axis.set(xticks=x, xticklabels=[f"W{w}" for w in WIDTHS], ylabel=label)
        axis.set_ylim(0)
        paper_axis(axis, grid_axis="y")
        panel_title(axis, title)
    keys = ((BASELINE, None, "D2"), (METHOD, None, "D1"), ("white", None, "Compute"),
            ("white", "////", "Adjacent reuse"), ("white", "....", "Cross-query reuse"))
    legend = [Patch(facecolor=color, edgecolor="#222222", linewidth=.5, hatch=hatch, label=label)
              for color, hatch, label in keys]
    fig.legend(handles=legend, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(.52, .99))
    fig.tight_layout(rect=(0, 0, 1, .86), pad=.8, w_pad=1.05)
    fig.savefig(directory / f'{row["attempt"]}-widths.svg', bbox_inches="tight", pad_inches=.02, facecolor="white")
    save_paper(fig, directory / f'{row["attempt"]}-widths')
    plt.close(fig)


def attempt_failure(root, path, description):
    log = next((file for file in (path / "run.log", root / "logs" / f"{path.name}.log",
                                  root / "logs" / f"{path.name}-launch.log") if file.is_file()), None)
    excerpt, reasons = "", []
    if log is not None:
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
        reasons = [line for line in lines if any(word in line.lower() for word in ("error:", "exception:", "exception(", "failed"))]
        excerpt = (reasons[-1] if reasons else next((line for line in reversed(lines) if line), ""))[:700]
    return dict(attempt=path.name, status="FAILED" if log is not None and reasons else "INCOMPLETE", reason=description,
                raw_dir=path.relative_to(root).as_posix(),
                log=log.relative_to(root).as_posix() if log is not None else None, excerpt=excerpt)


def link(root, report, path, label):
    href = Path(os.path.relpath(root / path, report)).as_posix()
    return f'<a href="{escape(href, quote=True)}">{escape(label)}</a>'


def result_section(row, root, report):
    attempt = row["attempt"]
    model = SUBJECTS[row["subject"]][0]
    raw = row["raw_dir"]
    arms = row["arms"]
    latency = []
    for arm in ARMS:
        entry = arms[arm]
        latency.append(f'<tr><th>{arm}</th><td>{entry["p50_ms"]:.3f}</td><td>{entry["p90_ms"]:.3f}</td>'
                       f'<td>{entry["computed_steps"]:,}</td><td>{entry["step_hits"]:,}</td><td>{entry["chunk_hits"]:,}</td></tr>')
    widths = []
    for arm in ARMS:
        for key, label in zip(COUNTS, ("视觉选择并计算", "动作选档", "动作实际计算", "动作相邻步跳过", "动作跨查询跳过"), strict=True):
            cells = [arms[arm]["widths"][key][str(w)] for w in WIDTHS]
            widths.append(f'<tr><th>{arm} · {label}</th>{"".join(f"<td>{value:,}</td>" for value in cells)}<td>{sum(cells):,}</td></tr>')
    controls = row["first8_gripper_commands"]
    mismatches = row["first8_gripper_mismatches"]
    downloads = " · ".join(link(root, report, f"{raw}/{file}", label) for file, label in (
        ("timing.csv", "计时 CSV"), ("actions.npz", "CPU 动作"), ("events.json", "逐槽收据"),
        ("graph-trace.json.gz", "CUPTI"), ("method.json", "配置"), ("prompt-proof.json", "完整 token")))
    profile = row["physical_profiles"]
    geometry = "、".join(str(v) for v in row["language_rows"])
    return f"""
    <section aria-labelledby="{escape(attempt)}">
      <header><h2 id="{escape(attempt)}">{escape(model)}</h2><p class="muted">{escape(attempt)} · {row['pairs']} 对 · 已通过原始数据核验</p></header>
      <div class="facts">
        <div><span>D1 查询 P50</span><strong>{arms['D1']['p50_ms']:.3f} ms</strong></div>
        <div><span>D2 查询 P50</span><strong>{arms['D2']['p50_ms']:.3f} ms</strong></div>
        <div><span>逐对加速比中位数</span><strong>{row['paired_speedup']:.3f}×</strong></div>
      </div>
      <figure><img src="{escape(attempt)}-latency.svg" alt="D1 和 D2 的 CPU 查询延迟与逐对差值经验分布">
      <figcaption>柱长为 P50，延伸线末端为 P90。右图为逐对 D2 减 D1，正差表示该对 D1 更快。分位数描述已测样本。</figcaption>
      <div class="files"><a href="{escape(attempt)}-latency.pdf">PDF</a> · <a href="{escape(attempt)}-latency.svg">SVG</a></div></figure>
      <p>逐对 D2 减 D1 的中位数为 {row['delta_median_ms']:.3f} ms，P10 至 P90 为 {row['delta_p10_ms']:.3f} 至 {row['delta_p90_ms']:.3f} ms。</p>
      <div class="scroll"><table><thead><tr><th>配置</th><th>P50 (ms)</th><th>P90 (ms)</th><th>动作计算</th><th>相邻步复用</th><th>跨查询复用</th></tr></thead>
      <tbody>{''.join(latency)}</tbody></table></div>
      <figure><img src="{escape(attempt)}-widths.svg" alt="W2、W4、W6、W8 的视觉和动作精度分布">
      <figcaption>柱高按查询归一。视觉的 51 个槽均实际计算。动作柱的总高是选档，实心为执行 DiT 块，斜线和点纹分别为相邻步与跨查询跳过。</figcaption>
      <div class="files"><a href="{escape(attempt)}-widths.pdf">PDF</a> · <a href="{escape(attempt)}-widths.svg">SVG</a></div></figure>
      <div class="scroll"><table><thead><tr><th>计数范围</th><th>W2</th><th>W4</th><th>W6</th><th>W8</th><th>合计</th></tr></thead>
      <tbody>{''.join(widths)}</tbody></table></div>
      <p>核验 {len(profile)} 次独立分析回放。每次都发出 61 次实时 GPU 评分，语言段执行 128 次 E4M3 GEMM。32 个语言层各处理完整的 {geometry} 行，其中含 256 个视觉 token。</p>
      <p>两组实际选档有 {row['different_vision_choices']:,}/{51 * row['pairs']:,} 个视觉槽和 {row['different_action_choices']:,}/{10 * row['pairs']:,} 个动作槽不同。动作精度统计覆盖按槽路由的 DiT 主干。</p>
      <p>前八个动作的前六维 MAE 为 {row['first8_pose_mae']:.6f}，夹爪差异为 {mismatches:,}/{controls:,}。完整 16 行 MAE 为 {row['pose_mae']:.6f}，最大绝对差为 {row['pose_max']:.6f}。</p>
      <p class="muted hash">checkpoint SHA-256 {row['checkpoint_sha256']}</p>
      <p class="files">{downloads}</p>
    </section>"""


def reference_section(reference, root, report):
    if reference is None:
        return ""
    labels = {"native": "发布方原生 eager", "fixed": "固定语言 FP8 · 完整 DDIM10", "D1": "混合路由 D1", "D2": "混合路由 D2"}
    html = []
    for arm, label in labels.items():
        row = reference["arms"][arm]
        mae = "—" if arm == "native" else f'{row["physical_first8_mae_vs_native"]:.5f}'
        flips = ("—" if arm == "native" else
                 f'{row["first8_gripper_mismatches_vs_native"]:,}/{row["first8_gripper_checks"]:,}')
        html.append(f'<tr><th>{label}</th><td>{row["p50_ms"]:.3f}</td><td>{row["p90_ms"]:.3f}</td><td>{mae}</td><td>{flips}</td></tr>')
    files = " · ".join(link(root, report, path, label) for path, label in (
        ("controls/libero-reference-v1/timing.csv", "原生与固定 FP8 计时"),
        ("controls/libero-reference-v1/actions.npz", "原生与固定 FP8 动作"),
        ("report/matched-reference.json", "四臂核验")))
    return f"""
    <section><h2>同输入参考</h2>
      <p>原生与固定 FP8 在一个进程交替计时，D1 与 D2 在另一个进程交替计时。两批使用相同检查点、20 个观测和冻结噪声，计时范围均为 CPU 到 CPU。每臂包含 {reference['pairs_per_arm']} 次查询。动作误差对照相同请求的原生输出，统计前八个控制的前六维及夹爪。</p>
      <div class="scroll"><table><thead><tr><th>配置</th><th>P50 (ms)</th><th>P90 (ms)</th><th>姿态 MAE</th><th>夹爪差异</th></tr></thead>
      <tbody>{''.join(html)}</tbody></table></div><p class="files">{files}</p></section>"""


def repeatability_section(result, root, report):
    if result is None:
        return ""
    left, right, same = (result[k] for k in ("D1/D1", "D2/D2", "cross_identical_vision"))
    return f"""<section><h2>同配置重复诊断</h2>
    <p>每臂有 {left['n']} 对同请求重复比较。D1/D1 的前八个动作姿态 MAE 为 {left['first8_pose_mae_mean']:.5f}，夹爪差异 {left['first8_gripper_mismatches']}/{left['first8_gripper_denominator']:,}。D2/D2 为 {right['first8_pose_mae_mean']:.5f}，夹爪差异 {right['first8_gripper_mismatches']}/{right['first8_gripper_denominator']:,}。</p>
    <p>在视觉选档完全相同的 {same['n']} 对 D1/D2 中，姿态 MAE 为 {same['first8_pose_mae_mean']:.5f}，夹爪差异 {same['first8_gripper_mismatches']}/{same['first8_gripper_denominator']:,}。</p>
    <p class="files">{link(root, report, 'report/repeatability.json', 'A/A 原始核验')}</p></section>"""


def render(root, output, document):
    results, failures = document["accepted"], document["other_attempts"]
    sections = "".join(result_section(row, root, output) for row in results)
    problems = ""
    if failures:
        items = []
        for failure in failures:
            raw = (link(root, output, failure["raw_dir"], failure["attempt"])
                   if (root / failure["raw_dir"]).exists() else escape(failure["attempt"]))
            text = escape(str(failure["reason"]))
            log = "" if not failure["log"] else " · " + link(root, output, failure["log"], "运行日志")
            quote = "" if not failure["excerpt"] else f'<code>{escape(failure["excerpt"])}</code>'
            items.append(f'<li>{raw} · {text}{log}{quote}</li>')
        problems = f'<section><h2>其余尝试</h2><ul>{"".join(items)}</ul></section>'
    if not sections:
        sections = '<section><h2>测量状态</h2><p>完整的配对计时与物理轨迹正在等待核验。</p></section>'
    reference = reference_section(document["matched_reference"], root, output)
    repeatability = repeatability_section(document["repeatability"], root, output)
    css = """
    :root{color-scheme:light;--ink:#202d3b;--muted:#546473;--line:#d9e0e7;--light:#f3f6f8;--blue:#285179}
    *{box-sizing:border-box}body{font-family:'Segoe UI','Microsoft YaHei',sans-serif;line-height:1.65;color:var(--ink);margin:0}
    main{max-width:1030px;padding:54px 26px 72px;margin:auto}h1,h2{line-height:1.22;letter-spacing:-.018em;margin:0 0 9px}
    h1{font-size:clamp(28px,5vw,42px)}h2{font-size:26px}p{margin:10px 0 18px}.lead{max-width:740px;color:var(--muted)}
    section{margin:40px 0 0;padding-top:30px;border-top:1px solid var(--line)}.muted{color:var(--muted);font-size:14px}
    .facts{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin:19px 0 22px}.facts div{background:var(--light);padding:13px 16px;border-radius:7px}
    .facts span{display:block;color:var(--muted);font-size:14px}.facts strong{font-size:26px;font-variant-numeric:tabular-nums}
    .scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;margin:12px 0 24px;font-size:14px}
    th,td{padding:8px 11px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}th:first-child{text-align:left}
    thead th{background:var(--light);font-weight:600}tbody th{font-weight:500}figure{margin:25px 0}figure img{display:block;width:100%;max-width:840px}
    figcaption,.files{font-size:14px;color:var(--muted)}figcaption{padding-top:5px}.files{margin-top:7px}a{color:var(--blue);text-underline-offset:3px}
    .hash,code{overflow-wrap:anywhere}code{display:block;background:var(--light);padding:8px;margin:4px 0 11px;font-size:12px}
    @media(max-width:650px){main{padding:32px 17px 48px}.facts{gap:6px}.facts div{padding:8px}.facts strong{font-size:19px}}
    """
    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>CogACT 固定语言 FP8 与动态 MoBiQuant</title><style>{css}</style>
    <main><header><h1>CogACT 固定语言 FP8 与动态 MoBiQuant</h1>
    <p class="lead">Xubo RTX 5090 · D1 和 D2 使用相同的实时 GPU 路由机制。四条实采序列各取五个按 H8 排列的请求，按检查点分别计时。输入为 CPU 图像、指令、状态和冻结噪声，计时止于同步返回 CPU 动作。</p>
    <p class="lead">D1 仅复用实际算出的同位宽残差。D2 完整执行十步。回放用于量化延迟与动作变化，闭环任务成功率未在这组计时中测量。</p></header>
    {sections}{reference}{repeatability}{problems}<p class="files"><a href="summary.json">独立核验 JSON</a> · {link(root, output, 'inputs/frozen-sequences.json', '冻结请求清单')}</p></main></html>"""
    (output / "index.html").write_text(html, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    output = (args.output or root / "report").resolve()
    output.mkdir(parents=True, exist_ok=True)
    installed = root / "paired"
    names = {entry.name for entry in installed.iterdir() if entry.is_dir()} if installed.is_dir() else set()
    names.update(log.stem for log in (root / "logs").glob("*.log") if re.fullmatch(r"(?:base|libero)-v\d+", log.stem))
    attempts = [installed / name for name in sorted(names)]
    results, failures = [], []
    complete = [path for path in attempts if (path / "status.json").is_file() and read(path / "status.json").get("status") == "PASS"]
    if complete:
        fixtures, sequences = check_fixtures(root)
        for path in complete:
            try:
                proof = verify_attempt(path, fixtures, sequences)
            except (ValueError, KeyError, FileNotFoundError, TypeError) as error:
                failures.append(attempt_failure(root, path, f"独立核验失败 {error}"))
            else:
                proof["raw_dir"] = path.relative_to(root).as_posix()
                results.append(proof)
    failures.extend(attempt_failure(root, path, "未通过完整产物验收") for path in attempts if path not in complete)
    if not attempts:
        failures.extend(attempt_failure(root, installed / name, "尚无已归档计时样本") for name in ("base-v1", "libero-v1"))
    use_venue("article")
    plt.rcParams["axes.unicode_minus"] = False
    for row in results:
        latency_figure(row, output)
        width_figure(row, output)
    subjects = {row["subject"] for row in results}
    reference = verify_reference(root, results)
    repeatability = verify_repeatability(root, results)
    document = dict(status="PASS" if "libero" in subjects else "INCOMPLETE", target_subject="libero",
                    input_archive_sha256=ARCHIVE_SHA, accepted=results, other_attempts=failures,
                    matched_reference=reference, repeatability=repeatability)
    (output / "summary.json").write_text(json.dumps(document, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    render(root, output, document)
    print(json.dumps(dict(status=document["status"], accepted=[row["attempt"] for row in results],
                          other_attempts=[row["attempt"] for row in failures]), ensure_ascii=False))


if __name__ == "__main__":
    main()

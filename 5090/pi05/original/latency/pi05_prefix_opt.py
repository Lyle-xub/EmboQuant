"""Interleave current SBQ D2 with independent prefix Gate/Up and O variants."""

import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

import pi05_sbq_v3 as sbq
from pi05_sbq_opt_v2 import choose_fragments, merge_gate_up, padded_vision


LABELS = ("baseline", "gateup", "attention_o")


def bind(group, rows, selected):
    for physical in group:
        for bits, sha in selected.items():
            physical.exact.setdefault(bits, {})[rows] = sha


def stage_groups(bank, joined):
    def pick(key):
        return [site.bank for (name, layer), site in bank.by_name.items() if name == key and layer < 17]

    return {
        "vision_up": (512, [site.bank for (name, _), site in bank.by_name.items() if name == "vision_ffn_up_w"]),
        "vision_down": (512, [site.bank for (name, _), site in bank.by_name.items() if name == "vision_ffn_down_w"]),
        "prefix_down": (526, pick("encoder_ffn_down_w")),
        "prefix_joined_gate_up": (526, joined["encoder"]),
        "action_joined_gate_up": (10, joined["decoder"]),
        "prefix_attention_o": (526, pick("encoder_attn_o_w")),
    }


def frozen_request(data, index):
    return tuple(data[key][index] for key in ("front224", "wrist224", "noise_pi05"))


def qualify(runtime, data, metadata, ids, graph):
    audited = []
    for index, row in enumerate(metadata["observations"]):
        front, wrist, noise = frozen_request(data, index)
        runtime.feed(front, wrist, noise)
        source = {key: sbq.digest(data[key][index]) for key in ("front224", "wrist224", "noise_pi05", "state")}
        if any(row["sha256"][key] != sha for key, sha in source.items()):
            raise ValueError("A frozen request does not match its recorded bytes")
        audited.append(dict(index=index, source_sha256=source, prompt_token_ids=ids, **runtime.input_witness(noise)))
        graph.replay(runtime.raw)
        action = runtime.read()
        if action.shape != (10, 7) or not np.isfinite(action).all():
            raise ValueError("Expected a finite CPU action")
    return audited


def run_query(runtime, graph, data, index):
    runtime.feed(*frozen_request(data, index))
    graph.replay(runtime.raw)
    return runtime.read()


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "out", "model_root", "prior"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA GeForce RTX 5090":
        raise RuntimeError("Expected a single physical RTX 5090")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(20261128)
    sys.path.append(str(args.model_root / "pi05/matched"))
    archive = args.run / "inputs/requests.npz"
    metadata = json.loads(archive.with_name("manifest.json").read_text())
    if sbq.file_sha(archive) != metadata["archive_sha256"]:
        raise ValueError("Frozen request SHA-256 differs")
    with np.load(archive, allow_pickle=False) as stored:
        data = dict(stored)

    original, widths, ids = sbq.setup(args, data, metadata)
    model, bank, stream = original.model, original.bank, original.stream
    local = json.loads((args.out / "installation.json").read_text())
    prior = json.loads((args.prior / "installation.json").read_text())
    for field in ("checkpoint_sha256", "frozen_requests_sha256", "route_table_sha256", "banks", "bitwidths"):
        if local[field] != prior[field]:
            raise ValueError(f"Current D2 changed its frozen installation in {field}")
    previous_routes = json.loads((args.prior / "tuning.json").read_text())
    programs = json.loads(Path(os.environ["FLASHRT_FRAGMENT_CATALOG"]).with_name("candidates.json").read_text())["programs"]
    archived = {(r["name"], r["layer"]): r for r in prior["banks"]}
    signature = tuple(("compute", None) for _ in widths)
    runtime, graph, routes, inputs = {}, {}, {}, {}
    with torch.cuda.stream(stream):
        padded_vision(model, bank)
        joined = merge_gate_up(model, bank, archived)
        groups = stage_groups(bank, joined)
        current = {}
        for site, (rows, physical) in groups.items():
            restored = {r["bits"]: r["chosen"] for r in previous_routes if r["site"] == site}
            if site == "prefix_attention_o":
                restored = {bits: physical[0].entry(rows, bits)[0] for bits in (2, 4, 6, 8)}
            if set(restored) != {2, 4, 6, 8}:
                raise ValueError(f"Incomplete previous dispatch for {site}")
            bind(physical, rows, restored)
            current[site] = restored
        targets = {"gateup": "prefix_joined_gate_up", "attention_o": "prefix_attention_o"}
        winners, tuning = {}, {}
        for variant, site in targets.items():
            rows, physical = groups[site]
            print(f"Timing candidate fragments for {site} at {rows} rows", flush=True)
            scored = choose_fragments(physical, rows, programs, stream, original.graph_class)
            tuning[variant] = scored
            winners[variant] = {item["bits"]: item["chosen"] for item in scored}
            bind(physical, rows, current[site])
        sbq.save(args.out / "tuning.json", tuning)
        for variant in LABELS:
            route = {key: value.copy() for key, value in current.items()}
            if variant in targets:
                route[targets[variant]] = winners[variant]
            for site, (rows, physical) in groups.items():
                bind(physical, rows, route[site])
            routes[variant] = route
            runtime[variant] = sbq.PointerQuery(model, bank, stream, original.norm)
            run = runtime[variant]
            run.feed(*frozen_request(data, 0))
            run.body(signature, set())
            run.read()
            run.feed(*frozen_request(data, 0))
            graph[variant] = run.graph_for(variant, signature, set())
            inputs[variant] = qualify(run, data, metadata, ids, graph[variant])
        sbq.save(args.out / "selected-routes.json", routes)

        samples = {label: [] for label in LABELS}
        actions = {label: {} for label in LABELS}
        for rep in range(metadata["repetitions"]):
            for index, meta in enumerate(metadata["observations"]):
                shift = (index + rep) % len(LABELS)
                for order, variant in enumerate(LABELS[shift:] + LABELS[:shift]):
                    torch.cuda.synchronize()
                    start = time.perf_counter_ns()
                    action = run_query(runtime[variant], graph[variant], data, index)
                    wall = (time.perf_counter_ns() - start) / 1e6
                    if action.shape != (10, 7) or not np.isfinite(action).all():
                        raise ValueError("Measured action is invalid")
                    key = f"r{rep}-q{index}"
                    actions[variant][key] = action.copy()
                    samples[variant].append(dict(index=index, rep=rep, sequence=meta["sequence"], frame=meta["frame"],
                                                 seed=meta["seed"], position=order, wall_ms=wall, action=key))

        from torch.profiler import ProfilerActivity, profile

        reference = runtime["baseline"].capture_evidence["baseline"]["physical_projected_calls"]
        for variant in LABELS:
            out = args.out / variant
            out.mkdir()
            proof = runtime[variant].capture_evidence[variant]
            if proof["physical_projected_calls"] != reference:
                raise ValueError("Actual projection width, geometry or order changed")
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                for index in (0, 1):
                    run_query(runtime[variant], graph[variant], data, index)
                torch.cuda.synchronize()
            prof.export_chrome_trace(str(out / "graph-trace.json.gz"))
            launch_count = sum(event.count for event in prof.key_averages() if "GraphLaunch" in event.key)
            if launch_count != 2:
                raise ValueError("Expected two actual CUDA Graph launches in diagnostic replay")
            sbq.save(out / "graph-proof.json", dict(diagnostic_graph_launches=launch_count, **proof))
            sbq.save(out / "inputs-read.json", inputs[variant])
            sbq.save(out / "samples.json", samples[variant])
            np.savez_compressed(out / "actions.npz", **actions[variant])
            delta = np.stack([actions[variant][key].astype(np.float64) - action for key, action in actions["baseline"].items()])
            summary = {f"p{q}_ms": float(np.percentile([row["wall_ms"] for row in samples[variant]], q))
                       for q in (10, 50, 90, 95)}
            sbq.save(out / "status.json", dict(status="PASS", n=len(delta), **summary, reuse_enabled=False,
                                               max_abs_vs_baseline=float(np.abs(delta).max()),
                                               mae_vs_baseline=float(np.abs(delta).mean()),
                                               action_shape=[10, 7], frozen_requests_sha256=metadata["archive_sha256"]))
            print(variant, summary, flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Benchmark custom routers in one Thor model session."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from emboquant import CallableRouter, PrecisionRouter, QueryRouter, load_model
from emboquant.assets import Assets, resolve_assets_path
from emboquant.benchmark import write_json
from emboquant.measurement import distribution
from emboquant.models.libero_io import load_libero_queries, load_reference, paired_accuracy
from emboquant.presets import resolve


class SmallQueryMLP(nn.Module):
    """Demo only: choose a signed code from robot state and the previous action."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(15, 8), nn.Tanh(), nn.Linear(8, 3))
        self.register_buffer("codes", torch.tensor([0, -4, -6], dtype=torch.int32))

    def forward(self, context):
        features = np.zeros(15, dtype=np.float32)
        state = context.state.reshape(-1)[:8]
        features[:state.size] = state
        if context.prev_action is not None:
            features[8:] = context.prev_action
        x = torch.from_numpy(features).to(self.codes.device, non_blocking=True)
        # gather consumes the CUDA index directly, including batch-one inputs.
        return self.codes.gather(0, self.net(x).argmax().view(1)).reshape(())


class SmallActivationRouter(PrecisionRouter):
    """Score one short activation tile, lifting precision for larger values."""

    requires_activation = True
    graph_capturable = True

    def __init__(self, activation_space="rotated"):
        self.activation_space = activation_space

    def select_bits_tensor(self, slot, x, *, out=None, step=None, anchor=False):
        high = x[0, :32].abs().mean() > 0.8
        out.copy_(high.to(torch.int32).mul_(-4))


def eager_example(slot, x):
    return 6 if x[0, :32].abs().mean().item() > 0.8 else 4


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--mode", default="D1")
    parser.add_argument("--assets")
    parser.add_argument("--limit", type=int, default=24)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--reference", type=Path, help="paired native actions.npy if not in the manifest archive")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--eager", action="store_true", help="also measure the legacy CPU-synchronized callback")
    parser.add_argument("--router-stream", action="store_true", help="run the query MLP on a dedicated CUDA stream")
    args = parser.parse_args(argv)
    preset = resolve(args.model, mode=args.mode)
    if preset.backend != "emboquant" or args.limit < 1 or args.warmup < 0:
        parser.error("select an EmboQuant mode, positive limit and nonnegative warmup")
    assets = resolve_assets_path(args.assets, required=True)
    manifest = Assets.load(assets, preset.config).path("request_manifest")
    records = load_libero_queries(manifest, preset.model)
    native = np.load(args.reference, allow_pickle=False) if args.reference else None
    if native is None:
        try:
            native, _ = load_reference(manifest, preset.model, records)
        except FileNotFoundError:
            pass

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(4)
        query_router = QueryRouter(SmallQueryMLP(), use_stream=args.router_stream)
    variants = [("rms_crest", None), ("query_mlp", query_router),
                ("activation_rotated", SmallActivationRouter("rotated")),
                ("activation_raw", SmallActivationRouter("raw"))]
    if args.eager:
        variants.append(("activation_eager", CallableRouter(eager_example)))

    rows = []
    with load_model(config=preset.config, mode=preset.name, assets=assets, calibration=records[:8]) as session:
        adapter = session._policy()
        # Keep layout fixed to isolate routing changes from prompt-shape recaptures.
        index = [i for i, record in enumerate(records)
                 if adapter.query_layout(record) == adapter.current_query_layout][:args.limit]
        queries = [records[i] for i in index]
        for name, router in variants:
            before = session.capture_count
            session.set_router(router)
            captures = session.capture_count
            if name == "query_mlp" and captures != before:
                raise RuntimeError("query router replacement recaptured a model graph")
            for record in queries[:args.warmup]:
                session.run_query(record)
            session.reset_episode()
            durations, results, replayed = [], [], []
            bits = Counter()
            for record in queries:
                result = session.run_query(record)
                routing = session.route_summary()
                durations.append(result.elapsed_ms)
                results.append(result.actions)
                replayed.append(routing["graph_replayed"])
                bits.update(routing["histogram"])
            if session.capture_count != captures or any(value != (name != "activation_eager")
                                                        for value in replayed):
                raise RuntimeError(f"unexpected graph behavior for {name}")
            timing = distribution(durations)
            rows.append(dict(router=name, p50_ms=timing["p50"], p90_ms=timing["p90"],
                             delta_ms=timing["p50"] - (rows[0]["p50_ms"] if rows else timing["p50"]),
                             cosine=paired_accuracy(results, native[index])["cosine_similarity"]
                             if native is not None else None,
                             mean_bits=sum(int(key[1:]) * value for key, value in bits.items()) / sum(bits.values()),
                             graph_replayed=all(replayed), capture_count=captures))
            print(json.dumps(rows[-1]), flush=True)
    if args.output is not None:
        write_json(args.output, dict(model=preset.config, mode=preset.name, queries=len(index), routers=rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

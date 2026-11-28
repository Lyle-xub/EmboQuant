import argparse
from itertools import product
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from benchmarks.benchmark_gemm import benchmark_case, metadata, save_result, IMPLEMENTATIONS, ROOT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", choices=["smoke", "standard", "full", "key"], default="smoke")
    parser.add_argument("--config", default=str(ROOT / "benchmarks/configs/default.json"))
    parser.add_argument("--output")
    parser.add_argument("--impl", nargs="+", choices=IMPLEMENTATIONS, default=IMPLEMENTATIONS)
    parser.add_argument("--warmup", type=int)
    parser.add_argument("--repetitions", type=int)
    parser.add_argument("--graph-batch", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    if args.preset == "full":
        shapes = list(product(cfg["full_N"], cfg["full_M"], cfg["full_K"])) + [(33,67,127),(7,129,1027)]
    elif args.preset == "key":
        shapes = [(n,4096,4096) for n in (1,8,32,128)]
    else:
        shapes = cfg[args.preset]
    groups = [4,5] if args.preset == "key" else cfg["groups"]
    meta = metadata()
    output = args.output or f'results/veclut_{meta["timestamp"][:10]}_{meta["commit"][:8]}_{args.preset}.json'
    run_config=dict(implementations=args.impl,shapes=[list(s) for s in shapes],groups=groups,
                    warmup=args.warmup or cfg["warmup"],repetitions=args.repetitions or cfg["repetitions"],
                    graph_batch=args.graph_batch or cfg["graph_batch"],seed=cfg["seed"])
    payload = dict(meta, preset=args.preset, implementations=args.impl,run_config=run_config,
                   rows=[], cases=[], status="RUNNING")
    if args.resume and Path(output).exists():
        old = json.loads(Path(output).read_text())
        if (old["source_sha256"] != meta["source_sha256"] or old["preset"] != args.preset
                or old.get("run_config") != run_config):
            raise ValueError("resume requires identical sources, shapes, implementations and timing configuration")
        payload = old
    done = {tuple(c["shape"]) for c in payload["cases"]}
    for N,M,K in shapes:
        for g in groups:
            if (N,M,K,g) in done:
                continue
            print(f"START N={N} M={M} K={K} g={g}", flush=True)
            result = benchmark_case(N,M,K,g, implementations=args.impl,
                warmup=args.warmup or cfg["warmup"], repetitions=args.repetitions or cfg["repetitions"],
                graph_batch=args.graph_batch or cfg["graph_batch"], seed=cfg["seed"], meta=meta)
            rows = result.pop("rows")
            payload["rows"].extend(rows)
            payload["cases"].append(dict(shape=[N,M,K,g], **result))
            save_result(payload, output)  # durable checkpoint after every shape
            print(f"SAVED {len(payload['cases'])}/{len(shapes)*len(groups)} shapes, {len(rows)} records", flush=True)
    payload["status"] = ("FAILED" if any(r["status"]=="FAILED" for r in payload["rows"])
                         else "PASS" if torch.cuda.is_available() else "NOT RUN")
    payload["environment_after"] = metadata()["environment"]
    save_result(payload, output)
    if payload["status"] == "FAILED":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

"""Check the frozen queries and summarize end-to-end RTX 5090 latency."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median, quantiles


HERE = Path(__file__).resolve().parent
CHART = HERE.parent / "latency-configs"
CASES = (
    ("pi05", "pi05", "native mixed BF16/FP32"),
    ("groot", "groot", "BF16"),
    ("cogact", "cogact", "FP32 DiT"),
    ("cogact", "cogact-bf16", "BF16 DiT"),
)


def read(path):
    return json.loads(path.read_bytes())


def samples(path, fixture):
    rows = read(path)
    if isinstance(rows, dict):
        rows = rows["samples"]
    observations = fixture["observations"]
    expected = [(rep, index) for rep in range(fixture["repetitions"]) for index in range(len(observations))]
    if [(int(row["rep"]), int(row["index"])) for row in rows] != expected:
        raise ValueError(f"Unexpected query order in {path}")
    times = []
    for row in rows:
        observation = observations[int(row["index"])]
        for name in ("sequence", "frame", "seed"):
            if name in row and int(row[name]) != int(observation[name]):
                raise ValueError(f"Frozen query field {name} changed in {path}")
        elapsed = float(row["wall_ms"] if "wall_ms" in row else row["ms"])
        if elapsed <= 0 or not math.isfinite(elapsed):
            raise ValueError(f"Invalid sample latency in {path}")
        times.append(elapsed)
    return times


def summarize():
    chart = read(CHART / "configuration.json")
    fixture = read(CHART / chart["manifest"])
    requests = HERE.parents[1] / "original/runtime/20261129-libero-three-model-reuse-v1/inputs/requests.npz"
    with requests.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != fixture["archive_sha256"] or actual != chart["fixture_sha256"]:
        raise ValueError("Frozen request archive SHA-256 changed")

    results = []
    for model, run, precision in CASES:
        source = Path("raw") / run / "samples.json"
        pure = samples(HERE / source, fixture)
        eager = None if run == "cogact-bf16" else median(samples(CHART / "raw/native" / model / "A/samples.json", fixture))
        compiled = None if run == "cogact" else median(samples(CHART / "raw/native" / model / "B/samples.json", fixture))
        same_run_eager = median(samples(HERE / "raw/cogact/same-run-eager/samples.json", fixture)) if run == "cogact" else None
        deciles = quantiles(pure, n=10, method="inclusive")
        p50 = median(pure)
        results.append(dict(model=model, precision=precision, n=len(pure), eager_reference_p50_ms=eager,
                            eager_same_run_p50_ms=same_run_eager, graph_only_p50_ms=p50, graph_only_p10_ms=deciles[0],
                            graph_only_p90_ms=deciles[-1], compiled_graph_reference_p50_ms=compiled,
                            eager_over_graph=eager / p50 if eager is not None else None, samples=source.as_posix()))
    return {"fixture_sha256": actual, "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    result = summarize()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    rows = result["results"]
    with (args.output / "summary.csv").open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

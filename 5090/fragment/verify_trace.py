"""Verify archived Fragment image symbols and absence of NVFP4 in timed query traces."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import subprocess


def kernels(paths):
    counts = Counter()
    for path in paths:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as source:
            trace = json.load(source)
        counts.update(event["name"] for event in trace["traceEvents"] if event.get("cat") == "kernel")
    if not counts:
        raise ValueError("The supplied traces have no CUDA kernel events")
    return counts


def verify(receipt, counts):
    symbols = {row["mangled_name"] for row in receipt}
    if not symbols:
        raise ValueError("No captured Fragment dispatches in receipt")
    names = sorted(symbols)
    labels = subprocess.check_output(["c++filt", "-n"], input="\n".join(names) + "\n", text=True).splitlines()
    matched = {name: counts.get(name, 0) if name == label else counts.get(name, 0) + counts.get(label, 0)
               for name, label in zip(names, labels, strict=True)}
    forbidden = {name: count for name, count in counts.items() if any(
        token in name.casefold() for token in ("nvfp4", "e2m1", "float_e2m1_t")
    )}
    return {
        "status": "PASS" if any(matched.values()) and not forbidden else "FAIL",
        "total_kernel_launches": sum(counts.values()),
        "fragment_launches": sum(matched.values()),
        "captured_fragment_symbols": len(symbols),
        "observed_fragment_symbols": sum(count > 0 for count in matched.values()),
        "remaining_nvfp4": forbidden,
        "fragment_kernel_launches_by_symbol": {name: count for name, count in matched.items() if count},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("trace", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = verify(json.loads(args.receipt.read_bytes()), kernels(args.trace))
    with args.output.open("x", encoding="utf-8") as target:
        json.dump(result, target, indent=2)
        target.write("\n")
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

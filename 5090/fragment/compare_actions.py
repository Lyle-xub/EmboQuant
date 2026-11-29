"""Compare CPU actions returned for the same frozen queries."""

import argparse
import json
from pathlib import Path

import numpy as np


def compare(reference, candidate):
    with np.load(reference, allow_pickle=False) as baseline, np.load(candidate, allow_pickle=False) as result:
        if not baseline.files or set(baseline.files) != set(result.files):
            raise ValueError("Reference and candidate request identifiers differ")
        expected = np.stack([baseline[name] for name in baseline.files]).astype(np.float64)
        actual = np.stack([result[name] for name in baseline.files]).astype(np.float64)
    if expected.shape != actual.shape or not np.isfinite(expected).all() or not np.isfinite(actual).all():
        raise ValueError("Actions have inconsistent shapes or non-finite values")
    difference = actual - expected
    absolute = np.abs(difference)
    return {
        "requests": expected.shape[0],
        "action_shape": list(expected.shape[1:]),
        "mae": float(absolute.mean()),
        "rmse": float(np.square(difference).mean() ** 0.5),
        "max_abs": float(absolute.max()),
        "mae_per_channel": absolute.reshape(-1, absolute.shape[-1]).mean(axis=0).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.reference, args.candidate), indent=2))


if __name__ == "__main__":
    main()

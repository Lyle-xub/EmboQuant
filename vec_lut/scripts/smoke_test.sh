#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname "$0")/.."
python scripts/verify_env.py --output results/environment.json
python -m pytest tests/gpu_vec_lut -q
python benchmarks/sweep.py --preset smoke --output results/smoke.json

#!/usr/bin/env bash
set -euo pipefail

run=${1:?new run directory}
base=${2:-"$HOME/Code/experiments/Results/comparison-xubo-5090"}
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
runner="$base/20261128-v1/source/pi05_native.sh"
baseline="$base/qmq-chart-20261129.2/pi05-fixed/source/pi05_native.py"
mkdir -- "$run"
run=$(cd -- "$run" && pwd -P)
mkdir -- "$run/source"
ln -s "$base/20261129-libero-three-model-reuse-v1/inputs" "$run/inputs"
python3 "$here/prepare_pi05.py" "$baseline" "$run/source/pi05_native.py"
sha256sum "$runner" "$baseline" "$run/source/pi05_native.py" "$run/inputs/requests.npz" > "$run/source.sha256"
nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total --format=csv > "$run/device.csv"
export TORCHDYNAMO_DISABLE=1
exec bash "$runner" "$HOME/Code" "$run" G graph-only

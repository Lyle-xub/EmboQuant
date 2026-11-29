#!/usr/bin/env bash
set -euo pipefail

run=$(cd -- "${1:?isolated run}" && pwd -P)
base=${2:-"$HOME/Code/experiments/Results/comparison-xubo-5090"}
seed="$base/20261128-v1"
tested="$base/20261129-router-flashrt-w8"
mkdir -p "$run/source" "$run/arms/groot" "$run/provenance"
ln -s "$seed/inputs" "$run/inputs"
ln -s "$seed/checkpoints" "$run/checkpoints"
ln -s "$seed/provenance/flashrt-upstream" "$run/provenance/flashrt-upstream"
cp -L "$seed/code/groot/"{groot_run.sh,groot_native.py} "$run/source/"
lib="$tested/build/libflashrt_tn_fp16_fixed.so"
python3 "$run/prepare.py" "$tested/source-groot-fix/groot_upstream.py" "$run/source/groot_upstream.py"
sha256sum "$run/inputs/requests.npz" "$run/source/"* "$lib" > "$run/input-source.sha256"
exec bash "$run/source/groot_run.sh" "$run" C upstream-fp4-tn --compat-tn "$lib" --diagnose-kernel

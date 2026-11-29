#!/usr/bin/env bash
set -euo pipefail

run=$(cd -- "${1:?isolated run}" && pwd -P)
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
if [[ -n ${QMQ_ENV_FILE:-} ]]; then source "$QMQ_ENV_FILE"; fi
base=${2:-${VLA_5090_ARCHIVE:-}}
if [[ -n $base ]]; then
    base=$(cd -- "$base" && pwd -P)
    export VLA_GROOT_CHECKPOINT=${VLA_GROOT_CHECKPOINT:-"$base/20261128-v1/checkpoints/groot-libero_10"}
    VLA_GROOT_FROZEN_REQUESTS_DIR=${VLA_GROOT_FROZEN_REQUESTS_DIR:-"$base/20261128-v1/inputs"}
    VLA_GROOT_FLASHRT_COMPAT_TN=${VLA_GROOT_FLASHRT_COMPAT_TN:-"$base/20261129-router-flashrt-w8/build/libflashrt_tn_fp16_fixed.so"}
fi
fixtures=$(cd -- "${VLA_GROOT_FROZEN_REQUESTS_DIR:?set VLA_GROOT_FROZEN_REQUESTS_DIR}" && pwd -P)
lib=$(realpath -e -- "${VLA_GROOT_FLASHRT_COMPAT_TN:?set VLA_GROOT_FLASHRT_COMPAT_TN}")
source_dir="$here/source"
native="$source_dir/groot_native.py"
launcher="$source_dir/groot_run.sh"
if [[ ! -f $native ]]; then native="$here/../original/latency/groot_native.py"; fi
if [[ ! -f $launcher ]]; then launcher="$here/../graph-only/groot_run.sh"; fi
mkdir -p "$run/source" "$run/arms/groot" "$run/provenance"
ln -s "$fixtures" "$run/inputs"
cp -- "$native" "$run/source/groot_native.py"
cp -- "$launcher" "$run/source/groot_run.sh"
cp -- "$source_dir/groot_upstream.py" "$run/source/groot_upstream.py"
sha256sum "$run/inputs/requests.npz" "$run/source/"* "$lib" > "$run/input-source.sha256"
exec bash "$run/source/groot_run.sh" "$run" C upstream-fp4-tn --compat-tn "$lib" --diagnose-kernel

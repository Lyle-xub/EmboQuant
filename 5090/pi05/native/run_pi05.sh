#!/usr/bin/env bash
set -euo pipefail

run=${1:?new run directory}
arm=${3:-A}
case "$arm" in A|B) ;; *) printf 'Unknown native arm %s\n' "$arm" >&2; exit 2 ;; esac
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
inputs=${2:-${QMQ_PI05_GRAPH_INPUTS:-${QMQ_RUNTIME_ROOT:+$QMQ_RUNTIME_ROOT/20261129-libero-three-model-reuse-v1/inputs}}}
inputs=$(cd -- "${inputs:?provide the frozen input directory as the second argument}" && pwd -P)
norm=${QMQ_PI05_NORM_DIR:?set QMQ_PI05_NORM_DIR to the OpenPI normalization directory}
python=${QMQ_PI05_GRAPH_PYTHON:-${QMQ_PI05_PYTHON:-python3}}
baseline="$here/pi05_native.py"
test -f "$inputs/requests.npz"
test -f "$inputs/manifest.json"
mkdir -- "$run"
run=$(cd -- "$run" && pwd -P)
ln -s -- "$inputs" "$run/inputs"
if [[ -n ${QMQ_PI05_OPENPI_ROOT:-} ]]; then
    export PYTHONPATH="$QMQ_PI05_OPENPI_ROOT/src:$QMQ_PI05_OPENPI_ROOT/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}"
fi
if [[ -n ${QMQ_PI05_OPENPI_ADAPTER_ROOT:-} ]]; then
    export PYTHONPATH="$QMQ_PI05_OPENPI_ADAPTER_ROOT${PYTHONPATH:+:$PYTHONPATH}"
fi
if [[ $arm == B ]]; then
    unset TORCHDYNAMO_DISABLE
    export TORCHINDUCTOR_CACHE_DIR="$run/cache/inductor" TRITON_CACHE_DIR="$run/cache/triton"
else
    export TORCHDYNAMO_DISABLE=1
fi
export JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
gpu_lock=${QMQ_GPU_LOCK:-${XDG_RUNTIME_DIR:-/tmp}/qmq-rtx5090.lock}
locks=(flock -w 3600 -E 75 "$gpu_lock")
if [[ -n ${QMQ_GPU_LOCK_SECONDARY:-} && $QMQ_GPU_LOCK_SECONDARY != "$gpu_lock" ]]; then
    locks+=(flock -w 3600 -E 75 "$QMQ_GPU_LOCK_SECONDARY")
fi
out="$run/arms/pi05/$arm"
mkdir -p -- "$out"
if [[ -n ${QMQ_SESSION_SPEC:-} ]]; then
    args=("$python" -B "${QMQ_SESSION_WORKER:?}" "$QMQ_SESSION_SPEC" "$baseline")
else
    checkpoint=${QMQ_PI05_CHECKPOINT:?set QMQ_PI05_CHECKPOINT to the verified OpenPI checkpoint directory}
    args=("$python" -u "$baseline" "$arm" "$run" "$out" "$checkpoint" "$norm")
    exec >"$out/run.log" 2>&1
fi
exec "${locks[@]}" bash -ec '
    if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q "[0-9]"; then exit 75; fi
    exec "$@"
' bash "${args[@]}"

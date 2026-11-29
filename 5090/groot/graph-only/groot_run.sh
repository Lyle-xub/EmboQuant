#!/usr/bin/env bash
set -euo pipefail

run=$(cd -- "${1:?new experiment root}" && pwd -P)
arm=${2:?A, B, C, G or D}
attempt=${3:?new attempt name}
shift 3
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
if [[ -n ${QMQ_ENV_FILE:-} ]]; then source "$QMQ_ENV_FILE"; fi
shared=${VLA_SHARED_ROOT:?set VLA_SHARED_ROOT}
if [[ -f "$shared/humming_lab/activate.sh" ]]; then source "$shared/humming_lab/activate.sh"; fi
models=${VLA_GROOT_MODEL_ROOT:-"$shared/models_native"}
python=${VLA_GROOT_PYTHON:-"$models/grenv/bin/python"}
export VLA_GROOT_MODEL_ROOT="$models"
export CUDA_HOME=${VLA_CUDA_HOME:-"${CUDA_HOME:?set VLA_CUDA_HOME or CUDA_HOME}"}
default_cxx=c++
if [[ -n ${VLA_TOOLS_ROOT:-} ]]; then default_cxx="$VLA_TOOLS_ROOT/envs/repro/bin/x86_64-conda-linux-gnu-g++"; fi
export CXX=${QMQ_CXX:-${CXX:-$default_cxx}}
if [[ -n ${VLA_TOOLS_ROOT:-} ]]; then export PATH="$VLA_TOOLS_ROOT/envs/repro/bin:$PATH"; fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HUMMING_USE_TORCH_STABLE_API=0
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 NO_ALBUMENTATIONS_UPDATE=1
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false MAX_JOBS=2

out="$run/arms/groot/$attempt"
mkdir -p "$run/arms/groot/cache/"{torch,inductor,triton,humming}
mkdir "$out"
export TORCH_EXTENSIONS_DIR="$run/arms/groot/cache/torch"
export TORCHINDUCTOR_CACHE_DIR="$run/arms/groot/cache/inductor"
export TRITON_CACHE_DIR="$run/arms/groot/cache/triton"
export HUMMING_CACHE_DIR="$run/arms/groot/cache/humming"
exec >"$out/run.log" 2>&1

begin=$(date --iso-8601=seconds)
printf 'checking frozen input and pinned checkpoint at %s\n' "$begin"
export VLA_GROOT_CHECKPOINT=${VLA_GROOT_CHECKPOINT:-"$run/checkpoints/groot-libero_10"}
test -r "$VLA_GROOT_CHECKPOINT/manifest.json"
test -r "$run/inputs/requests.npz"
printf 'waiting for GPU locks at %s\n' "$(date --iso-8601=seconds)"
if [[ "$arm" == C ]]; then
    checkout=${VLA_FLASHRT_PUBLIC_ROOT:?set VLA_FLASHRT_PUBLIC_ROOT for the public FlashRT arm}
    cmd=("$here/groot_upstream.py" "$run" "$out" --checkout "$checkout")
else
    if [[ "$arm" == D ]]; then
        export PYTHONPATH="$VLA_SHARED_ROOT/humming_lab/env/lib/python3.11/site-packages:${PYTHONPATH:-}"
    fi
    cmd=("$here/groot_native.py" "$run" "$arm" "$out")
fi
set +e
flock "$VLA_SHARED_ROOT/gpu-bench.lock" flock "$VLA_NATIVE_RUNTIME/gpu.lock" \
    bash -c '
        if nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | grep -q "[0-9]"; then
            nvidia-smi
            printf "An unrelated CUDA compute process is active.\n" >&2
            exit 75
        fi
        printf "started with both GPU locks at %s\n" "$(date --iso-8601=seconds)"
        nvidia-smi --query-gpu=name,driver_version,clocks.current.sm,temperature.gpu --format=csv
        exec "$@"
    ' bash "$python" -u "${cmd[@]}" "$@"
result=$?
set -e
printf '%s\n' "$result" >"$out/exit-code"
printf 'finished with status %s at %s\n' "$result" "$(date --iso-8601=seconds)"
exit "$result"

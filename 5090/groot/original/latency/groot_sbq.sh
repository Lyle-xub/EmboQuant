#!/usr/bin/env bash
set -euo pipefail

run=$(cd -- "${1:?new isolated SBQ run root}" && pwd -P)
attempt=${2:?new attempt basename}
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
if [[ -n ${QMQ_ENV_FILE:-} ]]; then source "$QMQ_ENV_FILE"; fi
shared=${VLA_SHARED_ROOT:?set VLA_SHARED_ROOT}
if [[ -f "$shared/humming_lab/activate.sh" ]]; then source "$shared/humming_lab/activate.sh"; fi
models=${VLA_GROOT_MODEL_ROOT:-"$shared/models_native"}
python=${VLA_GROOT_PYTHON:-"$models/grenv/bin/python"}
export VLA_GROOT_MODEL_ROOT="$models"
west=${VLA_GROOT_MATCHED_ROOT:-"${VLA_CURRENT_ROOT:?set VLA_CURRENT_ROOT or VLA_GROOT_MATCHED_ROOT}/west-a16-matched-side-20261128"}
export VLA_GROOT_MATCHED_ROOT="$west"
export VLA_GROOT_CHECKPOINT=${VLA_GROOT_CHECKPOINT:-"$run/checkpoints/groot-libero_10"}
out="$run/arms/groot/$attempt"
mkdir -p "$run/arms/groot" "$run/arms/groot/cache/"{torch,triton,humming}
mkdir "$out"
mobi=${VLA_GROOT_MOBIQUANT_SOURCE:-"${VLA_ARCHIVE_ROOT:?set VLA_ARCHIVE_ROOT or VLA_GROOT_MOBIQUANT_SOURCE}/vla_native_kernels_20261126/mobi"}
export PYTHONPATH="$west/runtime/FlashRT:$models:$mobi:$VLA_SHARED_ROOT/shared:$VLA_SLICEAWARE_V2_ROOT/humming-source:$VLA_SHARED_ROOT/humming_lab/env/lib/python3.11/site-packages${QMQ_KERNEL_ROOT:+:$QMQ_KERNEL_ROOT/bindings}"
export VLA_PREVIOUS="$VLA_SHARED_ROOT"
export CUDA_HOME=${VLA_CUDA_HOME:-"${CUDA_HOME:?set VLA_CUDA_HOME or CUDA_HOME}"}
default_cxx=c++
if [[ -n ${VLA_TOOLS_ROOT:-} ]]; then default_cxx="$VLA_TOOLS_ROOT/envs/repro/bin/x86_64-conda-linux-gnu-g++"; fi
export CXX=${QMQ_CXX:-${CXX:-$default_cxx}}
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false NO_ALBUMENTATIONS_UPDATE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MAX_JOBS=2 PYTHONDONTWRITEBYTECODE=1
export FLASHRT_FRAGMENT_CATALOG=${FLASHRT_FRAGMENT_CATALOG:-"$VLA_NATIVE_RUNTIME/matched-platform/fragment-plus/catalog.json"}
export HUMMING_USE_TORCH_STABLE_API=0
export TORCH_EXTENSIONS_DIR="$run/arms/groot/cache/torch"
export TRITON_CACHE_DIR="$run/arms/groot/cache/triton"
export HUMMING_CACHE_DIR="$run/arms/groot/cache/humming"
command=("$python" -u "$here/groot_sbq.py" "$run" "$out")
if [[ -n "${QMQ_SESSION_SPEC:-}" ]]; then
    command=("$python" -B "${QMQ_SESSION_WORKER:?set QMQ_SESSION_WORKER}" "$QMQ_SESSION_SPEC" "$here/groot_sbq.py")
else
    exec >"$out/run.log" 2>&1
fi

set +e
flock "$VLA_SHARED_ROOT/gpu-bench.lock" flock "$VLA_NATIVE_RUNTIME/gpu.lock" \
    bash -c '
        if nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | grep -q "[0-9]"; then
            nvidia-smi >&2
            printf "Another CUDA compute process is active.\n" >&2
            exit 75
        fi
        printf "started with both GPU locks at %s\n" "$(date --iso-8601=seconds)" >&2
        nvidia-smi --query-gpu=name,driver_version,clocks.current.sm,temperature.gpu --format=csv >&2
        exec "$@"
    ' bash "${command[@]}"
status=$?
set -e
printf '%s\n' "$status" >"$out/exit-code"
printf 'finished with status %s at %s\n' "$status" "$(date --iso-8601=seconds)" >&2
exit "$status"

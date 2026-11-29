#!/usr/bin/env bash
set -euo pipefail

run=$(cd -- "${1:?new isolated SBQ run root}" && pwd -P)
attempt=${2:?new attempt basename}
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
source "$HOME/Code/docs/operations/paths.sh"
source "$VLA_SHARED_ROOT/humming_lab/activate.sh"
west="$VLA_CURRENT_ROOT/west-a16-matched-side-20261128"
matched="$VLA_NATIVE_RUNTIME/matched-platform"
out="$run/arms/groot/$attempt"
mkdir -p "$run/arms/groot" "$run/arms/groot/cache/"{torch,triton,humming}
mkdir "$out"
export PYTHONPATH="$west/runtime/FlashRT:$VLA_SHARED_ROOT/models_native:$VLA_ARCHIVE_ROOT/vla_native_kernels_20261126/mobi:$VLA_SHARED_ROOT/shared:$VLA_SLICEAWARE_V2_ROOT/humming-source:$VLA_SHARED_ROOT/humming_lab/env/lib/python3.11/site-packages"
export VLA_PREVIOUS="$VLA_SHARED_ROOT"
export CUDA_HOME="$VLA_CUDA_HOME" CXX="$VLA_TOOLS_ROOT/envs/repro/bin/x86_64-conda-linux-gnu-g++"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false NO_ALBUMENTATIONS_UPDATE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MAX_JOBS=2 PYTHONDONTWRITEBYTECODE=1
export FLASHRT_FRAGMENT_CATALOG="$matched/fragment-plus/catalog.json" HUMMING_USE_TORCH_STABLE_API=0
export TORCH_EXTENSIONS_DIR="$run/arms/groot/cache/torch"
export TRITON_CACHE_DIR="$run/arms/groot/cache/triton"
export HUMMING_CACHE_DIR="$run/arms/groot/cache/humming"
exec >"$out/run.log" 2>&1

set +e
flock "$VLA_SHARED_ROOT/gpu-bench.lock" flock "$VLA_NATIVE_RUNTIME/gpu.lock" \
    bash -c '
        if nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | grep -q "[0-9]"; then
            nvidia-smi
            printf "Another CUDA compute process is active.\n" >&2
            exit 75
        fi
        printf "started with both Xubo GPU locks at %s\n" "$(date --iso-8601=seconds)"
        nvidia-smi --query-gpu=name,uuid,pci.bus_id,driver_version,clocks.current.sm,temperature.gpu --format=csv
        exec "$@"
    ' bash "$VLA_SHARED_ROOT/models_native/grenv/bin/python" -u "$here/groot_sbq.py" "$run" "$out"
status=$?
set -e
printf '%s\n' "$status" >"$out/exit-code"
printf 'finished with status %s at %s\n' "$status" "$(date --iso-8601=seconds)"
exit "$status"

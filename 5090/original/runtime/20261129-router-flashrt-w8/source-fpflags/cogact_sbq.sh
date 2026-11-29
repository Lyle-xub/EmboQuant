#!/usr/bin/env bash
set -euo pipefail

run=${1:?comparison run root}
attempt=${2:?new CogACT attempt name}
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
source "$HOME/Code/docs/operations/paths.sh"
source "$VLA_SHARED_ROOT/humming_lab/activate.sh"
west="$VLA_CURRENT_ROOT/west-a16-matched-side-20261128"
study="$VLA_FLASHSLICE_ROOT"
export PYTHONPATH="$west/runtime/FlashRT:$VLA_SHARED_ROOT/models_native:$VLA_ARCHIVE_ROOT/vla_native_kernels_20261126/mobi:$VLA_SLICEAWARE_V2_ROOT/humming-source:$VLA_SHARED_ROOT/humming_lab/env/lib/python3.11/site-packages"
export CUDA_HOME="$VLA_CUDA_HOME" CXX="$VLA_TOOLS_ROOT/envs/repro/bin/x86_64-conda-linux-gnu-g++"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export VLA_PREVIOUS="$VLA_SHARED_ROOT" HUMMING_USE_TORCH_STABLE_API=0 HUMMING_CACHE_DIR="$run/cache/cogact/humming"
export TORCH_EXTENSIONS_DIR="$run/cache/cogact/torch" TRITON_CACHE_DIR="$run/cache/cogact/triton"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false MAX_JOBS=2 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 NO_ALBUMENTATIONS_UPDATE=1
export FLASHRT_POLICY_KERNEL_LIB="$study/port-src/build/libflashrt_slice_policy.so"
export FLASHRT_FRAGMENT_CATALOG="$study/evidence/kernel/fragment-bias-tail/catalog.json"

mkdir -p "$run/arms/cogact" "$run/logs"
log="$run/logs/cogact-$attempt.log"
(
    set -o noclobber
    printf '%s\n' "CogACT SBQ $attempt queued at $(date --iso-8601=seconds)" > "$log"
)
exec >>"$log" 2>&1
python="$VLA_SHARED_ROOT/models_native/cogenv/bin/python"
exec flock "$VLA_SHARED_ROOT/gpu-bench.lock" flock "$VLA_NATIVE_RUNTIME/gpu.lock" \
    bash -ec '
      if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q "[0-9]"; then
          printf "A CUDA process outside the shared locks is active.\n" >&2
          exit 75
      fi
      date --iso-8601=seconds
      exec "$@"
    ' bash "$python" -u "$here/cogact_sbq.py" --inputs "$run/inputs/requests.npz" --out "$run/arms/cogact/$attempt"

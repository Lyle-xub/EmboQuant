#!/usr/bin/env bash
set -euo pipefail

arm=${1:?CogACT arm (A, B, fp32, bf16, checkpoint)}
run=${2:?comparison run root}
attempt=${3:?new CogACT attempt name}
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
if [[ -n "${QMQ_ENV_FILE:-}" ]]; then source "$QMQ_ENV_FILE"; fi
source "${QMQ_HUMMING_ACTIVATE:-${VLA_SHARED_ROOT:?set VLA_SHARED_ROOT}/humming_lab/activate.sh}"
export QMQ_COGACT_MODELS_ROOT="${QMQ_COGACT_MODELS_ROOT:-$VLA_SHARED_ROOT/models_native}"
export CUDA_HOME="$VLA_CUDA_HOME"
export CXX="$VLA_TOOLS_ROOT/envs/repro/bin/x86_64-conda-linux-gnu-g++"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$here/../dependencies:$VLA_SHARED_ROOT/humming_lab/env/lib/python3.11/site-packages"
export HUMMING_USE_TORCH_STABLE_API=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MAX_JOBS=2 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 NO_ALBUMENTATIONS_UPDATE=1 TOKENIZERS_PARALLELISM=false
export TORCHINDUCTOR_COMPILE_THREADS=2 TORCHINDUCTOR_CACHE_DIR="$run/cache/cogact/inductor"
export HUMMING_CACHE_DIR="$run/cache/cogact/humming" TORCH_EXTENSIONS_DIR="$run/cache/cogact/torch"
export TRITON_CACHE_DIR="$run/cache/cogact/triton"

mkdir -p "$run/arms/cogact" "$run/logs"
log="$run/logs/cogact-$attempt.log"
(
    set -o noclobber
    printf '%s\n' "CogACT $arm $attempt at $(date --iso-8601=seconds)" > "$log"
)
exec >>"$log" 2>&1

python="${QMQ_COGACT_PYTHON:-$QMQ_COGACT_MODELS_ROOT/cogenv/bin/python}"
case "$arm" in
    A|B|checkpoint) script="$here/cogact.py" ;;
    fp32|bf16) script="$here/graph_only.py" ;;
    *) printf 'Unknown CogACT baseline %s\n' "$arm" >&2; exit 2 ;;
esac
args=("$python" -u "$script" "$arm" --inputs "$run/inputs/requests.npz" \
      --out "$run/arms/cogact/$attempt")
if [[ $arm == checkpoint ]]; then
    exec "${args[@]}"
fi

exec flock "$VLA_SHARED_ROOT/gpu-bench.lock" flock "$VLA_NATIVE_RUNTIME/gpu.lock" \
    bash -ec '
      if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q "[0-9]"; then
          printf "A CUDA process outside the shared locks is active.\n" >&2
          exit 75
      fi
      date --iso-8601=seconds
      exec "$@"
    ' bash "${args[@]}"

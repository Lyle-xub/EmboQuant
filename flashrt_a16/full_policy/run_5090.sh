#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
workspace=$(cd -- "${1:?usage: run_5090.sh WORKSPACE ARTIFACTS MODEL OUT}" && pwd -P)
artifacts=${2:?path to build output}
model=${3:?pi05, groot or cogact}
out=${4:?new output path}
source "$workspace/docs/operations/paths.sh"
source "$VLA_SHARED_ROOT/humming_lab/activate.sh"
case "$model" in
    pi05) envdir=routing_lab/env ;;
    groot) envdir=models_native/grenv ;;
    cogact) envdir=models_native/cogenv ;;
    *) exit 2 ;;
esac
export CUDA_HOME="$VLA_CUDA_HOME"
export CXX="$VLA_TOOLS_ROOT/envs/repro/bin/x86_64-conda-linux-gnu-g++"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$workspace/dependencies/mobiquant-vla/humming_lab/env/lib/python3.11/site-packages"
export HUMMING_USE_TORCH_STABLE_API=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MAX_JOBS=2 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 NO_ALBUMENTATIONS_UPDATE=1 TOKENIZERS_PARALLELISM=false
export HUMMING_CACHE_DIR="$artifacts/cache/humming" TORCH_EXTENSIONS_DIR="$artifacts/cache/torch"
mkdir -p "$HUMMING_CACHE_DIR" "$TORCH_EXTENSIONS_DIR"
exec flock -n -E 75 "$VLA_SHARED_ROOT/gpu-bench.lock" flock -n -E 75 "$VLA_NATIVE_RUNTIME/gpu.lock" \
  bash -ec '
    if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q "[0-9]"; then
      printf "Another CUDA process is active.\n" >&2
      exit 75
    fi
    exec "$@"
  ' bash "$VLA_SHARED_ROOT/$envdir/bin/python" -u "$here/launch.py" "$model" \
  --workspace "$workspace" --artifacts "$artifacts" --out "$out"

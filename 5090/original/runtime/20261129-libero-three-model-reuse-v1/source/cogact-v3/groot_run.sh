#!/usr/bin/env bash
set -euo pipefail

run=$(cd -- "${1:?new experiment root}" && pwd -P)
arm=${2:?A, B, C or D}
attempt=${3:?new attempt name}
shift 3
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
source "$HOME/Code/docs/operations/paths.sh"
source "$VLA_SHARED_ROOT/humming_lab/activate.sh"
export CUDA_HOME="$VLA_CUDA_HOME"
export CXX="$VLA_TOOLS_ROOT/envs/repro/bin/x86_64-conda-linux-gnu-g++"
export PATH="$VLA_TOOLS_ROOT/envs/repro/bin:$PATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HUMMING_USE_TORCH_STABLE_API=0
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 NO_ALBUMENTATIONS_UPDATE=1
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false MAX_JOBS=2

out="$run/arms/groot/$attempt"
mkdir "$out"
mkdir -p "$run/arms/groot/cache/"{torch,inductor,triton,humming}
export TORCH_EXTENSIONS_DIR="$run/arms/groot/cache/torch"
export TORCHINDUCTOR_CACHE_DIR="$run/arms/groot/cache/inductor"
export TRITON_CACHE_DIR="$run/arms/groot/cache/triton"
export HUMMING_CACHE_DIR="$run/arms/groot/cache/humming"
exec >"$out/run.log" 2>&1

begin=$(date --iso-8601=seconds)
printf 'waiting for frozen input and pinned checkpoint at %s\n' "$begin"
while [[ ! -r "$run/checkpoints/groot-libero_10/manifest.json" || ! -r "$run/inputs/requests.npz" ]]; do
    sleep 15
done
printf 'waiting for Xubo GPU locks at %s\n' "$(date --iso-8601=seconds)"
if [[ "$arm" == C ]]; then
    ready="$run/provenance/flashrt-upstream/build.ready"
    source_path="$run/provenance/flashrt-upstream/source-path.txt"
    printf 'waiting for the exact public FlashRT CUDA build at %s\n' "$(date --iso-8601=seconds)"
    while [[ ! -r "$ready" || ! -r "$source_path" ]]; do
        sleep 15
    done
    cmd=("$here/groot_upstream.py" "$run" "$out" --checkout "$(cat "$source_path")")
else
    if [[ "$arm" == D ]]; then
        export PYTHONPATH="$VLA_SHARED_ROOT/humming_lab/env/lib/python3.11/site-packages:$PYTHONPATH"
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
        printf "started with both Xubo GPU locks at %s\n" "$(date --iso-8601=seconds)"
        nvidia-smi --query-gpu=name,uuid,pci.bus_id,driver_version,clocks.current.sm,temperature.gpu --format=csv
        exec "$@"
    ' bash "$VLA_SHARED_ROOT/models_native/grenv/bin/python" -u "${cmd[@]}" "$@"
result=$?
set -e
printf '%s\n' "$result" >"$out/exit-code"
printf 'finished with status %s at %s\n' "$result" "$(date --iso-8601=seconds)"
exit "$result"

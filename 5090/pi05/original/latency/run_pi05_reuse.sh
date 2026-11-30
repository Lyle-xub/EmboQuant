#!/usr/bin/env bash
set -euo pipefail
run=$(cd -- "${1:?comparison run root}" && pwd -P)
attempt=${2:?new π0.5 attempt name}
runtime=${QMQ_RUNTIME_ROOT:-${run%/*}}
anchor="$runtime/20261129-pi05-qg128-gate-band"
runtime_source=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
upstream=${QMQ_PI05_FLASHRT_ROOT:?set QMQ_PI05_FLASHRT_ROOT to the matched FlashRT checkout}
west=${QMQ_PI05_MODEL_ROOT:?set QMQ_PI05_MODEL_ROOT to the matched π0.5 model assets}
kit=${CUDA_HOME:?set CUDA_HOME to the CUDA Toolkit}
python=${QMQ_PI05_PYTHON:-python3}
: "${PI05_PLANES_ROOT:?set PI05_PLANES_ROOT to the MoBiQuant plane module and exports}"
build="$run/build/pi05"
mkdir -p "$build" "$run/arms/pi05"
out="$run/arms/pi05/$attempt"
mkdir "$out"
if [[ -z ${QMQ_SESSION_SPEC:-} ]]; then exec >"$out/run.log" 2>&1; fi
if [[ -n ${QMQ_PI05_RELEASE_CHECKPOINT:-} ]]; then
    checkpoint=$(realpath -e -- "$QMQ_PI05_RELEASE_CHECKPOINT")
    weights=$(realpath -e -- "$west/downloads/pi05")
    if [[ $checkpoint != "$weights" && $checkpoint != "$weights/model.safetensors" ]]; then
        printf 'The QMQ π0.5 runtime uses the matching checkpoint at %s\n' "$weights" >&2
        exit 2
    fi
fi

for file in "$anchor/source/"*.py "$anchor/source/mlp-weights.npz" "$anchor/calibration/calibration.npz"; do
    name=${file##*/}
    [[ -e "$runtime_source/$name" ]] || cp -L "$file" "$runtime_source/$name"
done
if [[ ${QMQ_BACKEND:-nvfp4} == fragment ]]; then
    export QMQ_FRAGMENT_LIBRARY=${QMQ_FRAGMENT_LIBRARY:-"$west/runtime/FlashRT/flash_rt/libflashrt_fragment_sm120.so"}
    export FLASHRT_FRAGMENT_CATALOG=${QMQ_FRAGMENT_CATALOG_OVERRIDE:-"$VLA_NATIVE_RUNTIME/matched-platform/fragment-plus/catalog.json"}
fi
for file in "$anchor/build/"*.so; do
    dest="$build/${file##*/}"
    [[ -e "$dest" ]] || ln -s "$file" "$dest"
done
residual="$west/runtime/FlashRT/flash_rt/libflashrt_slice_residual.so"
[[ -r "$residual" ]]
[[ -e "$build/libflashrt_slice_residual.so" ]] || ln -s "$residual" "$build/libflashrt_slice_residual.so"

export PYTHONPATH="$runtime_source:$upstream:$west/pi05/matched${QMQ_KERNEL_ROOT:+:$QMQ_KERNEL_ROOT/bindings}" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PI05_PLANES_ROOT
export CUDA_HOME="$kit" LD_LIBRARY_PATH="$kit/lib64:${LD_LIBRARY_PATH:-}" CUDA_VISIBLE_DEVICES=0
export FVK_PI05_RTX_FORCE_BF16=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TRITON_CACHE_DIR="$run/cache/pi05-triton"
export PI05_QG128_STREAM=1 PI05_QG128_PREFETCH=1 PI05_QG128_GATE_BAND=1
export PI05_QG128_GATE_EPILOGUE=1 PI05_QG128_PREFIX_OPT=1 PI05_QG128_TILE_FFN=0

gpu_lock=${QMQ_GPU_LOCK:-${XDG_RUNTIME_DIR:-/tmp}/qmq-rtx5090.lock}
locks=(flock -w 3600 -E 75 "$gpu_lock")
if [[ -n ${QMQ_GPU_LOCK_SECONDARY:-} && $QMQ_GPU_LOCK_SECONDARY != "$gpu_lock" ]]; then
    locks+=(flock -w 3600 -E 75 "$QMQ_GPU_LOCK_SECONDARY")
fi
if [[ -n ${QMQ_SESSION_SPEC:-} ]]; then
    launch=("$python" -B "${QMQ_SESSION_WORKER:?session worker}" "$QMQ_SESSION_SPEC" "$runtime_source/pi05_dynamic_router.py")
else
    launch=("$python" -u "$runtime_source/pi05_dynamic_router.py" "$run" "$out" "$west")
fi
exec "${locks[@]}" \
    bash -ec '
        if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q "[0-9]"; then exit 75; fi
        nvidia-smi --query-gpu=name,compute_cap --format=csv >&2
        exec "$@"
    ' bash "${launch[@]}"

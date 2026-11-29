#!/usr/bin/env bash
set -euo pipefail
run=$(cd -- "${1:?comparison run root}" && pwd -P)
attempt=${2:?new π0.5 attempt name}
if [[ -n ${QMQ_ENV_FILE:-} ]]; then source "$QMQ_ENV_FILE"; fi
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
exec >"$out/run.log" 2>&1

printf '%s  %s\n' cf339eb3536d32fccc42bea3ac484b0f5c2f3edb571cb13167f053e3a9ef9c5f "$run/inputs/requests.npz" | sha256sum -c
for file in "$anchor/source/"*.py "$anchor/source/mlp-weights.npz" "$anchor/calibration/calibration.npz"; do
    name=${file##*/}
    [[ -e "$runtime_source/$name" ]] || cp -L "$file" "$runtime_source/$name"
done
if [[ ! -f "$runtime_source/pi05_dynamic_router.anchor.py" ]]; then
    cp "$runtime_source/pi05_dynamic_router.py" "$runtime_source/pi05_dynamic_router.anchor.py"
fi
"$python" "$runtime_source/patch_pi05_anchor.py" "$runtime_source/pi05_dynamic_router.anchor.py" "$runtime_source/pi05_dynamic_router.py"
for file in "$anchor/build/"*.so; do
    dest="$build/${file##*/}"
    [[ -e "$dest" ]] || ln -s "$file" "$dest"
done
residual="$west/runtime/FlashRT/flash_rt/libflashrt_slice_residual.so"
printf '%s  %s\n' ae1c6bed4f40d6b5e9ae24d0789132b6cab86c081cc26f3adae67a1095e602d6 "$residual" | sha256sum -c
[[ -e "$build/libflashrt_slice_residual.so" ]] || ln -s "$residual" "$build/libflashrt_slice_residual.so"
sha256sum "$runtime_source/"*.py "$runtime_source/"*.npz "$build/"*.so >"$out/source-build-sha256.txt"
sha256sum "$anchor/source/pi05_dynamic_router.py" "$anchor/arms/pi05/paired-v2/actual-config.json" >"$out/anchor-sha256.txt"
sha256sum "$run/inputs/"* >"$out/frozen-sha256.txt"

export PYTHONPATH="$runtime_source:$upstream:$west/pi05/matched" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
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
exec "${locks[@]}" \
    bash -ec '
        if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q "[0-9]"; then exit 75; fi
        nvidia-smi --query-gpu=name,compute_cap --format=csv
        exec "$@"
    ' bash "$python" -u "$runtime_source/pi05_dynamic_router.py" "$run" "$out" "$west"

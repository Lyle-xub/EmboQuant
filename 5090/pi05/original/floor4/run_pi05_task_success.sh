#!/usr/bin/env bash
set -euo pipefail
run=$(cd -- "${1:?comparison run root}" && pwd -P)
attempt=${2:?new π0.5 rollout attempt name}
if [[ -n ${QMQ_ENV_FILE:-} ]]; then source "$QMQ_ENV_FILE"; fi
runtime=${QMQ_RUNTIME_ROOT:-${run%/*}}
anchor="$runtime/20261129-pi05-qg128-gate-band"
paired="$runtime/20261129-libero-three-model-reuse-v1"
source_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
sim=${QMQ_PI05_SIM_ROOT:?set QMQ_PI05_SIM_ROOT to the LIBERO simulator assets}
upstream=${QMQ_PI05_FLASHRT_ROOT:?set QMQ_PI05_FLASHRT_ROOT to the matched FlashRT checkout}
west=${QMQ_PI05_MODEL_ROOT:?set QMQ_PI05_MODEL_ROOT to the matched π0.5 model assets}
kit=${CUDA_HOME:?set CUDA_HOME to the CUDA Toolkit}
python=${QMQ_PI05_PYTHON:-python3}
nvcc=${QMQ_NVCC:-"$kit/bin/nvcc"}
compiler=()
if [[ -n ${QMQ_CXX:-} ]]; then compiler=(-ccbin "$QMQ_CXX"); fi
: "${PI05_PLANES_ROOT:?set PI05_PLANES_ROOT to the MoBiQuant plane module and exports}"
runtime_source="$source_dir/$attempt"
build="$run/build/pi05"
out="$run/arms/pi05/$attempt"
mkdir -p "$build" "$run/inputs" "$run/arms/pi05"
mkdir "$out" "$runtime_source"
exec >"$out/run.log" 2>&1

cp -L "$paired/source/pi05/v2/"*.py "$paired/source/pi05/v2/"*.npz "$runtime_source/"
cp -L "$anchor/source/router.cu" "$runtime_source/"
cp "$source_dir/"*.py "$runtime_source/"
cp "$source_dir/pi05_graph_cleanup.cu" "$source_dir/run_pi05_task_success.sh" "$runtime_source/"
for name in requests.npz manifest.json; do
    [[ -f "$run/inputs/$name" ]] || cp -L "$paired/inputs/$name" "$run/inputs/$name"
done
printf '%s  %s\n' cf339eb3536d32fccc42bea3ac484b0f5c2f3edb571cb13167f053e3a9ef9c5f "$run/inputs/requests.npz" | sha256sum -c
"$python" "$runtime_source/patch_pi05_rollout.py" "$runtime_source"
"$python" "$runtime_source/patch_pi05_vlm_floor.py" "$runtime_source"
for file in "$paired/build/pi05/"*.so; do
    dest="$build/${file##*/}"
    [[ -e "$dest" ]] || ln -s "$file" "$dest"
done
if [[ ! -f "$build/libpi05_graph_cleanup.so" ]]; then
    "$nvcc" "${compiler[@]}" \
        -std=c++17 -arch=sm_120a -O3 -shared -cudart shared -Xcompiler=-fPIC \
        "$runtime_source/pi05_graph_cleanup.cu" -o "$build/libpi05_graph_cleanup.so"
fi
if [[ ! -f "$build/librouter_floor4.so" ]]; then
    "$nvcc" "${compiler[@]}" \
        -std=c++17 -arch=sm_120a -O3 -shared -cudart shared -Xcompiler=-fPIC \
        "$runtime_source/router_vlm_floor4.cu" -o "$build/librouter_floor4.so"
fi
sha256sum "$runtime_source/"*.py "$runtime_source/"*.cu "$build/"*.so "$sim/config/config.yaml" >"$out/source-build-sha256.txt"

export PYTHONPATH="$runtime_source:$upstream:$west/pi05/matched:$sim/LIBERO${PYTHONPATH:+:$PYTHONPATH}${QMQ_KERNEL_ROOT:+:$QMQ_KERNEL_ROOT/bindings}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 LIBERO_CONFIG_PATH="$sim/config"
export MUJOCO_GL="${MUJOCO_GL:-egl}" PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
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
        for task in 9 0; do
            task_out="$1/task$task"
            mkdir "$task_out"
            set +e
            PI05_TASK_ID="$task" "$2" -u "$3/pi05_dynamic_router.py" "$4" "$task_out" "$5" >"$task_out/run.log" 2>&1
            code=$?
            set -e
            printf "%s\n" "$code" >"$task_out/exit-status.txt"
            printf "task %s status %s\n" "$task" "$code"
        done
    ' bash "$out" "$python" "$runtime_source" "$run" "$west"

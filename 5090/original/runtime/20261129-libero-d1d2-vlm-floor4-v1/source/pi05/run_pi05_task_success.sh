#!/usr/bin/env bash
set -euo pipefail
run=${1:?comparison run root}
attempt=${2:?new π0.5 rollout attempt name}
parent=${run%/*}
anchor="$parent/20261129-pi05-qg128-gate-band"
paired="$parent/20261129-libero-three-model-reuse-v1"
source_dir="$run/source/pi05"
sim=/home/xubo/Code/experiments/current/vla_sliceaware_v3_20261127/sim
source "$sim/env.sh"
upstream=$(cat "$parent/20261128-v1/provenance/flashrt-upstream/source-path.txt")
west="$VLA_CURRENT_ROOT/west-a16-matched-side-20261128"
kit="$VLA_NATIVE_RUNTIME/matched-platform/cuda-toolkit"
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
    "$VLA_CUDA_HOME/bin/nvcc" -ccbin "$VLA_TOOLS_ROOT/envs/repro/bin/x86_64-conda-linux-gnu-g++" \
        -std=c++17 -arch=sm_120a -O3 -shared -cudart shared -Xcompiler=-fPIC \
        "$runtime_source/pi05_graph_cleanup.cu" -o "$build/libpi05_graph_cleanup.so"
fi
if [[ ! -f "$build/librouter_floor4.so" ]]; then
    "$VLA_CUDA_HOME/bin/nvcc" -ccbin "$VLA_TOOLS_ROOT/envs/repro/bin/x86_64-conda-linux-gnu-g++" \
        -std=c++17 -arch=sm_120a -O3 -shared -cudart shared -Xcompiler=-fPIC \
        "$runtime_source/router_vlm_floor4.cu" -o "$build/librouter_floor4.so"
fi
sha256sum "$runtime_source/"*.py "$runtime_source/"*.cu "$build/"*.so "$sim/config/config.yaml" >"$out/source-build-sha256.txt"

export PYTHONPATH="$runtime_source:$upstream:$west/pi05/matched:$sim/LIBERO:$PYTHONPATH"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 LIBERO_CONFIG_PATH="$sim/config"
export VLA_PREVIOUS="$VLA_SHARED_ROOT" PI05_PLANES_ROOT="$VLA_ARCHIVE_ROOT/vla_native_kernels_20261126/mobi"
export CUDA_HOME="$kit" LD_LIBRARY_PATH="$kit/lib64:${LD_LIBRARY_PATH:-}" CUDA_VISIBLE_DEVICES=0
export FVK_PI05_RTX_FORCE_BF16=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TRITON_CACHE_DIR="$run/cache/pi05-triton"
export PI05_QG128_STREAM=1 PI05_QG128_PREFETCH=1 PI05_QG128_GATE_BAND=1
export PI05_QG128_GATE_EPILOGUE=1 PI05_QG128_PREFIX_OPT=1 PI05_QG128_TILE_FFN=0

printf '%s\n' "$VLA_SHARED_ROOT/gpu-bench.lock" "$VLA_NATIVE_RUNTIME/gpu.lock" >"$out/gpu-locks.txt"
exec flock -w 3600 -E 75 "$VLA_SHARED_ROOT/gpu-bench.lock" flock -w 3600 -E 75 "$VLA_NATIVE_RUNTIME/gpu.lock" \
    bash -ec '
        if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q "[0-9]"; then exit 75; fi
        hostname
        nvidia-smi --query-gpu=name,uuid,driver_version,pci.bus_id --format=csv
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

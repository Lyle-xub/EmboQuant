#!/usr/bin/env bash
set -euo pipefail
run=$(cd -- "${1:?isolated Xubo rollout root}" && pwd -P)
attempt=${2:?new GR00T attempt}
task=${3:?LIBERO-10 task ID}
shift 3
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
anchor="$run/../20261129-router-flashrt-w8"
dispatch="$run/../20261129-qg128-router-dispatch"
sim=/home/xubo/Code/experiments/current/vla_sliceaware_v3_20261127/sim

source "$HOME/Code/docs/operations/paths.sh"
source "$VLA_SHARED_ROOT/humming_lab/activate.sh"
west="$VLA_CURRENT_ROOT/west-a16-matched-side-20261128"
matched="$VLA_NATIVE_RUNTIME/matched-platform"
root="$run/arms/groot/$attempt"
printf -v name 'task-%02d' "$task"
mkdir -p "$root/cache/groot/"{torch,triton,humming}
out="$root/$name"
mkdir "$out"

export QG128_PORT="$anchor" QG128_PORT_MODE=full QG128_PORT_CALIBRATE=1 QG128_ROUTER_GROUP_CONTROL=0
export QG128_PORT_FUSIONS=1 QG128_PORT_GROUP_GATE=1 QG128_HYBRID_ACTION=1 QG128_BAND_GATE=1
export QG128_ROUTER_LOCKED_ONLY=0 QG128_ROUTER_DISPATCH=preferred QG128_HYBRID_FUSE_CHAIN=1
export QG128_DENOISE_TIMING=0 QG128_PREFETCH_SCOPE=all QG128_DENOISE_MODE=merge QG128_WEIGHT_PREFETCH=1
export QG128_GROOT_QKV_PACKET=1 QG128_GROOT_BF16_RESNORM=1
export QG128_GROOT_VLM_FLOOR4=1
export QG128_ACTION_CHAIN_LIBRARY="$dispatch/build/libqg128_action_packet.so"
export QG128_ROUTER_GRAPH_LIBRARY="$dispatch/build/libqg128_port_graph_tail.so"
export QG128_WEIGHT_TRANSCODE_LIBRARY="$anchor/build/libqg128_weight_vector_fpflags.so"
export QG128_GROOT_BF16_RESNORM_LIBRARY="$anchor/build/libqg128_bf16_resnorm_fpflags.so"
unset QG128_PORT_SKINNY_TABLE QG128_GROOT_QUERY_CROSS_KV

export PYTHONPATH="$west/runtime/FlashRT:$VLA_SHARED_ROOT/models_native:$VLA_SHARED_ROOT/models_native/Isaac-GR00T:$VLA_ARCHIVE_ROOT/vla_native_kernels_20261126/mobi:$VLA_SHARED_ROOT/shared:$VLA_SLICEAWARE_V2_ROOT/humming-source:$VLA_SHARED_ROOT/humming_lab/env/lib/python3.11/site-packages:$sim/LIBERO:$sim/vendor"
export LIBERO_CONFIG_PATH="$sim/config" VLA_GROOT_SIM_SITE="$VLA_SHARED_ROOT/routing_lab/env/lib/python3.11/site-packages"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export VLA_PREVIOUS="$VLA_SHARED_ROOT"
export CUDA_HOME="$VLA_CUDA_HOME" CXX="$VLA_TOOLS_ROOT/envs/repro/bin/x86_64-conda-linux-gnu-g++"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false NO_ALBUMENTATIONS_UPDATE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MAX_JOBS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONFAULTHANDLER=1
export FLASHRT_FRAGMENT_CATALOG="$matched/fragment-plus/catalog.json" HUMMING_USE_TORCH_STABLE_API=0
export TORCH_EXTENSIONS_DIR="$root/cache/groot/torch"
export TRITON_CACHE_DIR="$root/cache/groot/triton"
export HUMMING_CACHE_DIR="$root/cache/groot/humming"

env | LC_ALL=C sort | grep '^QG128_' >"$out/exact-v8-env.txt"
sha256sum "$here/"*.py "$here/run.sh" "$here/mlp-weights.npz" "$anchor/experiments-v8.sh" \
    "$QG128_ACTION_CHAIN_LIBRARY" "$QG128_ROUTER_GRAPH_LIBRARY" "$QG128_WEIGHT_TRANSCODE_LIBRARY" \
    "$QG128_GROOT_BF16_RESNORM_LIBRARY" "$anchor/build/"{libqg128_native_port.so,libpi05_denoise_consumers.so,libpi05_qg128_stream.so,libqg128_port_banded_gate.so,libqg128_port_consumers.so,upstream.so} \
    "$sim/config/config.yaml" >"$out/source-runtime-sha256.txt"
exec >"$out/run.log" 2>&1
printf 'Waiting for the original Xubo GPU locks at %s\n' "$(date --iso-8601=seconds)"
set +e
flock "$VLA_SHARED_ROOT/gpu-bench.lock" flock "$VLA_NATIVE_RUNTIME/gpu.lock" \
    bash -c '
        if nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | grep -q "[0-9]"; then
            nvidia-smi
            printf "Another CUDA compute process is active.\n" >&2
            exit 75
        fi
        printf "Started with both original Xubo GPU locks at %s\n" "$(date --iso-8601=seconds)"
        nvidia-smi --query-gpu=name,uuid,pci.bus_id,driver_version --format=csv
        exec "$@"
    ' bash "$VLA_SHARED_ROOT/models_native/grenv/bin/python" -u "$here/rollout.py" "$task" "$out" \
    "$anchor/arms/groot/router-exact-v8" "$@"
status=$?
printf '%s\n' "$status" >"$out/exit-code"
printf 'Finished with status %s at %s\n' "$status" "$(date --iso-8601=seconds)"
exit "$status"

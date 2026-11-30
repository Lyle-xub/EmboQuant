#!/usr/bin/env bash
set -euo pipefail
run=$(cd -- "${1:?isolated rollout root}" && pwd -P)
attempt=${2:?new GR00T attempt}
task=${3:?LIBERO-10 task ID}
shift 3
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
runtime=${QMQ_RUNTIME_ROOT:-"$run/.."}
anchor="$runtime/20261129-router-flashrt-w8"
dispatch="$runtime/20261129-qg128-router-dispatch"

if [[ -n ${QMQ_ENV_FILE:-} ]]; then source "$QMQ_ENV_FILE"; fi
shared=${VLA_SHARED_ROOT:?set VLA_SHARED_ROOT}
if [[ -f "$shared/humming_lab/activate.sh" ]]; then source "$shared/humming_lab/activate.sh"; fi
models=${VLA_GROOT_MODEL_ROOT:-"$shared/models_native"}
python=${VLA_GROOT_PYTHON:-"$models/grenv/bin/python"}
export VLA_GROOT_MODEL_ROOT="$models"
sim=${VLA_LIBERO_SIM_ROOT:?set VLA_LIBERO_SIM_ROOT for closed-loop runs}
west=${VLA_GROOT_MATCHED_ROOT:-"${VLA_CURRENT_ROOT:?set VLA_CURRENT_ROOT or VLA_GROOT_MATCHED_ROOT}/west-a16-matched-side-20261128"}
export VLA_GROOT_MATCHED_ROOT="$west"
export VLA_GROOT_CHECKPOINT=${VLA_GROOT_CHECKPOINT:-"$run/checkpoints/groot-libero_10"}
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

mobi=${VLA_GROOT_MOBIQUANT_SOURCE:-"${VLA_ARCHIVE_ROOT:?set VLA_ARCHIVE_ROOT or VLA_GROOT_MOBIQUANT_SOURCE}/vla_native_kernels_20261126/mobi"}
export PYTHONPATH="$west/runtime/FlashRT:$models:$models/Isaac-GR00T:$mobi:$VLA_SHARED_ROOT/shared:$VLA_SLICEAWARE_V2_ROOT/humming-source:$VLA_SHARED_ROOT/humming_lab/env/lib/python3.11/site-packages:$sim/LIBERO:$sim/vendor${QMQ_KERNEL_ROOT:+:$QMQ_KERNEL_ROOT/bindings}"
export LIBERO_CONFIG_PATH="$sim/config" VLA_GROOT_SIM_SITE="$VLA_SHARED_ROOT/routing_lab/env/lib/python3.11/site-packages"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export VLA_PREVIOUS="$VLA_SHARED_ROOT"
export CUDA_HOME=${VLA_CUDA_HOME:-"${CUDA_HOME:?set VLA_CUDA_HOME or CUDA_HOME}"}
default_cxx=c++
if [[ -n ${VLA_TOOLS_ROOT:-} ]]; then default_cxx="$VLA_TOOLS_ROOT/envs/repro/bin/x86_64-conda-linux-gnu-g++"; fi
export CXX=${QMQ_CXX:-${CXX:-$default_cxx}}
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false NO_ALBUMENTATIONS_UPDATE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MAX_JOBS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONFAULTHANDLER=1
export FLASHRT_FRAGMENT_CATALOG=${FLASHRT_FRAGMENT_CATALOG:-"$VLA_NATIVE_RUNTIME/matched-platform/fragment-plus/catalog.json"}
export HUMMING_USE_TORCH_STABLE_API=0
export TORCH_EXTENSIONS_DIR="$root/cache/groot/torch"
export TRITON_CACHE_DIR="$root/cache/groot/triton"
export HUMMING_CACHE_DIR="$root/cache/groot/humming"

env | LC_ALL=C sort | grep '^QG128_' >"$out/exact-v8-env.txt"
sha256sum "$here/"*.py "$here/run.sh" "$here/mlp-weights.npz" "$anchor/experiments-v8.sh" \
    "$QG128_ACTION_CHAIN_LIBRARY" "$QG128_ROUTER_GRAPH_LIBRARY" "$QG128_WEIGHT_TRANSCODE_LIBRARY" \
    "$QG128_GROOT_BF16_RESNORM_LIBRARY" "$anchor/build/"{libqg128_native_port.so,libpi05_denoise_consumers.so,libpi05_qg128_stream.so,libqg128_port_banded_gate.so,libqg128_port_consumers.so,upstream.so} \
    "$sim/config/config.yaml" >"$out/source-runtime-sha256.txt"
exec >"$out/run.log" 2>&1
printf 'Waiting for the original GPU locks at %s\n' "$(date --iso-8601=seconds)"
set +e
flock "$VLA_SHARED_ROOT/gpu-bench.lock" flock "$VLA_NATIVE_RUNTIME/gpu.lock" \
    bash -c '
        if nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits | grep -q "[0-9]"; then
            nvidia-smi
            printf "Another CUDA compute process is active.\n" >&2
            exit 75
        fi
        printf "Started with both GPU locks at %s\n" "$(date --iso-8601=seconds)"
        nvidia-smi --query-gpu=name,driver_version --format=csv
        exec "$@"
    ' bash "$python" -u "$here/rollout.py" "$task" "$out" \
    "$anchor/arms/groot/router-exact-v8" "$@"
status=$?
printf '%s\n' "$status" >"$out/exit-code"
printf 'Finished with status %s at %s\n' "$status" "$(date --iso-8601=seconds)"
exit "$status"

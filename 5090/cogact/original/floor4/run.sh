#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "${1:?new task success run root}" && pwd -P)
attempt=${2:?unique CogACT task success attempt}
shift 2
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
parent=${root%/*}
anchor="$parent/20261129-router-flashrt-w8"
previous="$parent/20261129-qg128-router-dispatch"
runtime="$root/cogact-runtime-$attempt"
if [[ -n "${QMQ_ENV_FILE:-}" ]]; then source "$QMQ_ENV_FILE"; fi
source "${QMQ_HUMMING_ACTIVATE:-${VLA_SHARED_ROOT:?set VLA_SHARED_ROOT}/humming_lab/activate.sh}"
export QMQ_COGACT_MODELS_ROOT="${QMQ_COGACT_MODELS_ROOT:-$VLA_SHARED_ROOT/models_native}"
export QMQ_COGACT_WEST_ROOT="${QMQ_COGACT_WEST_ROOT:-${VLA_CURRENT_ROOT:?set QMQ_COGACT_WEST_ROOT or VLA_CURRENT_ROOT}/west-a16-matched-side-20261128}"
west="$QMQ_COGACT_WEST_ROOT"
sim="${QMQ_LIBERO_SIM_ROOT:-${VLA_CURRENT_ROOT:?set QMQ_LIBERO_SIM_ROOT or VLA_CURRENT_ROOT}/vla_sliceaware_v3_20261127/sim}"

mkdir -p "$runtime" "$root/provenance/cogact" "$root/logs" "$root/arms/cogact"
[[ -e "$runtime/build" ]] || ln -s "$anchor/build" "$runtime/build"
[[ -e "$runtime/source" ]] || ln -s "$here" "$runtime/source"

export PYTHONPATH="$west/runtime/FlashRT:$QMQ_COGACT_MODELS_ROOT:$VLA_ARCHIVE_ROOT/vla_native_kernels_20261126/mobi:$VLA_SLICEAWARE_V2_ROOT/humming-source:$sim/vendor:$sim/LIBERO:$VLA_SHARED_ROOT/humming_lab/env/lib/python3.11/site-packages${QMQ_KERNEL_ROOT:+:$QMQ_KERNEL_ROOT/bindings}"
export CUDA_HOME="$VLA_CUDA_HOME" CXX="$VLA_TOOLS_ROOT/envs/repro/bin/x86_64-conda-linux-gnu-g++"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export VLA_PREVIOUS="$VLA_SHARED_ROOT" HUMMING_USE_TORCH_STABLE_API=0 HUMMING_CACHE_DIR="$root/cache/cogact/humming"
export TORCH_EXTENSIONS_DIR="$root/cache/cogact/torch" TRITON_CACHE_DIR="$root/cache/cogact/triton"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false MAX_JOBS=2 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NO_ALBUMENTATIONS_UPDATE=1
export FLASHRT_POLICY_KERNEL_LIB="$VLA_FLASHSLICE_ROOT/port-src/build/libflashrt_slice_policy.so"
export FLASHRT_FRAGMENT_CATALOG="$VLA_FLASHSLICE_ROOT/evidence/kernel/fragment-bias-tail/catalog.json"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH="$sim/config" COGACT_LIBERO_SOURCE="$sim/LIBERO"
export COGACT_LIBERO_DEPENDENCIES="$VLA_SHARED_ROOT/routing_lab/env/lib/python3.11/site-packages"

export QG128_PORT="$runtime" QG128_PORT_MODE=full QG128_PORT_CALIBRATE=0
export QG128_COGACT_BASELINE_ROUTER="$parent/20261129-libero-three-model-reuse-v1/arms/cogact/reuse-pair-v3/D2/router-replay-audit.json"
export QG128_ROUTER_LOCKED_ONLY=1 QG128_ROUTER_DISPATCH=preferred QG128_ROUTER_GROUP_CONTROL=0
export QG128_PORT_FUSIONS=1 QG128_PORT_GROUP_GATE=1 QG128_HYBRID_ACTION=1 QG128_BAND_GATE=1
export QG128_HYBRID_FUSE_CHAIN=1 QG128_DENOISE_MODE=tune QG128_DENOISE_TIMING=0
export QG128_PREFETCH_SCOPE=all QG128_WEIGHT_PREFETCH=0 PYTHONFAULTHANDLER=1 QG128_FP8_GEMM_ALGOS=20
export QG128_ACTION_CHAIN_LIBRARY="$previous/build/libqg128_action_packet.so"
export QG128_ROUTER_GRAPH_LIBRARY="$previous/build/libqg128_port_graph_tail.so"
export QG128_WEIGHT_TRANSCODE_LIBRARY="$anchor/build/libqg128_weight_vector_fpflags.so"
export QG128_PORT_SKINNY_TABLE="$parent/20261129-qg128-denoise-split-fusion/arms/cogact/tune-v3-native/QG128-fused/denoise-optimization.json"
unset QG128_GROOT_QKV_PACKET QG128_GROOT_BF16_RESNORM QG128_COGACT_DEVICE_DEPTH
unset QG128_COGACT_MATCHED_STATIC QG128_COGACT_TEST_PARTITIONS QG128_COGACT_PREFIX_EVENTS QG128_PORT_REPEAT_PROBE

(
    set -o noclobber
    sha256sum "$here/"*.py "$here/run.sh" "$here/mlp-weights.npz" "$here/router-calibration-exact-v8.json" \
        "$QG128_ACTION_CHAIN_LIBRARY" "$QG128_ROUTER_GRAPH_LIBRARY" "$QG128_WEIGHT_TRANSCODE_LIBRARY" \
        "$QG128_PORT_SKINNY_TABLE" "$QG128_COGACT_BASELINE_ROUTER" "$sim/config/config.yaml" \
        "$runtime/build/"{upstream,libpi05_denoise_consumers,libpi05_qg128_stream,libqg128_native_port,libqg128_port_banded_gate,libqg128_port_consumers}.so \
        >"$root/provenance/cogact/sha256-$attempt.txt"
    env | LC_ALL=C sort | awk '/^(QG128_|MUJOCO_GL=|PYOPENGL_PLATFORM=|LIBERO_CONFIG_PATH=|COGACT_LIBERO_)/' \
        >"$root/provenance/cogact/runtime-$attempt.txt"
)
log="$root/logs/cogact-$attempt.log"
(set -o noclobber; printf 'Queued %s\n' "$(date --iso-8601=seconds)" >"$log")
exec >>"$log" 2>&1
exec flock "$VLA_SHARED_ROOT/gpu-bench.lock" flock "$VLA_NATIVE_RUNTIME/gpu.lock" bash -ec '
    if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q "[0-9]"; then
        printf "A CUDA process outside the shared locks is active.\n" >&2
        exit 75
    fi
    date --iso-8601=seconds
    exec "$@"
' bash "${QMQ_COGACT_PYTHON:-$QMQ_COGACT_MODELS_ROOT/cogenv/bin/python}" -u "$here/rollout_zero_shot.py" \
    --out "$root/arms/cogact/$attempt" "$@"

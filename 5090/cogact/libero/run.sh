#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf '%s\n' 'Usage: run.sh hybrid|reference OUTPUT [--fixtures PATH] [--repetitions N] [--stage-only]'
}

if [[ ${1:-} == -h || ${1:-} == --help ]]; then usage; exit 0; fi
mode=${1:?choose hybrid or reference}
out=${2:?choose a fresh output directory}
shift 2
case "$mode" in hybrid|reference) ;; *) usage >&2; exit 2 ;; esac

here=$(cd -- "$(dirname -- "$0")" && pwd -P)
root=$(cd -- "$here/.." && pwd -P)
runtime="${QMQ_RUNTIME_ROOT:-$root/original/runtime}"
anchor="$runtime/20261129-router-flashrt-w8/build"
previous="$runtime/20261129-qg128-router-dispatch"
router="$runtime/20261129-pi05-dynamic-router/source"
fixtures="$root/evidence/cogact-libero/inputs/frozen-sequences.npz"
repetitions=5
stage_only=false
while (($#)); do
    case "$1" in
        --fixtures) fixtures=${2:?expected path after --fixtures}; shift 2 ;;
        --repetitions) repetitions=${2:?expected count after --repetitions}; shift 2 ;;
        --stage-only) stage_only=true; shift ;;
        *) usage >&2; exit 2 ;;
    esac
done
mkdir -p -- "$(dirname -- "$out")"
mkdir -- "$out"
out=$(cd -- "$out" && pwd -P)
mkdir "$out/logs" "$out/build"
if [[ -z "${QMQ_SESSION_SPEC:-}" ]]; then
    [[ "$repetitions" =~ ^[0-9]+$ ]] && ((repetitions >= 3)) || { printf 'Use at least three paired repetitions.\n' >&2; exit 2; }
    fixtures=$(realpath -e -- "$fixtures")
    printf 'mode=%s\ninput=%s\nrepetitions=%s\n' "$mode" "$fixtures" "$repetitions" >"$out/run-plan.txt"
fi
if "$stage_only"; then
    python3 "$here/smoke.py" --fixtures "$fixtures"
    printf 'CPU-only staging complete: %s\n' "$out"
    exit 0
fi

if [[ -n "${QMQ_ENV_FILE:-}" ]]; then source "$QMQ_ENV_FILE" >&2; fi
source "${QMQ_HUMMING_ACTIVATE:-${VLA_SHARED_ROOT:?set VLA_SHARED_ROOT}/humming_lab/activate.sh}" >&2
export QMQ_COGACT_MODELS_ROOT="${QMQ_COGACT_MODELS_ROOT:-$VLA_SHARED_ROOT/models_native}"
export QMQ_COGACT_WEST_ROOT="${QMQ_COGACT_WEST_ROOT:-${VLA_CURRENT_ROOT:?set QMQ_COGACT_WEST_ROOT or VLA_CURRENT_ROOT}/west-a16-matched-side-20261128}"
models="$QMQ_COGACT_MODELS_ROOT"
west="$QMQ_COGACT_WEST_ROOT"
export QMQ_COGACT_LIBERO_BUNDLE="${QMQ_COGACT_LIBERO_BUNDLE:-$models/weights/cogact-libero-guanweifan}"
test -f "$QMQ_COGACT_LIBERO_BUNDLE/checkpoints/cogact-libero.pt"
test -f "$QMQ_COGACT_LIBERO_BUNDLE/SHA256SUMS"
py="${QMQ_COGACT_PYTHON:-$models/cogenv/bin/python}"
test -x "$py"
export PYTHONPATH="$here/src:$west/runtime/FlashRT:$models:$VLA_SLICEAWARE_V2_ROOT/humming-source:$VLA_SHARED_ROOT/humming_lab/env/lib/python3.11/site-packages${QMQ_KERNEL_ROOT:+:$QMQ_KERNEL_ROOT/bindings}"
export CUDA_VISIBLE_DEVICES=0 CUDA_HOME="$VLA_CUDA_HOME" CXX="${QMQ_CXX:-$VLA_TOOLS_ROOT/envs/repro/bin/x86_64-conda-linux-gnu-g++}"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export NO_ALBUMENTATIONS_UPDATE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MAX_JOBS=2
export TORCHINDUCTOR_COMPILE_THREADS=2 TORCHINDUCTOR_CACHE_DIR="$out/cache/inductor"
export TRITON_CACHE_DIR="$out/cache/triton" TORCH_EXTENSIONS_DIR="$out/cache/torch"
export FLASHRT_POLICY_KERNEL_LIB="$VLA_FLASHSLICE_ROOT/port-src/build/libflashrt_slice_policy.so"
export FLASHRT_FRAGMENT_CATALOG="$VLA_FLASHSLICE_ROOT/evidence/kernel/fragment-bias-tail/catalog.json"
export VLA_PREVIOUS="$VLA_SHARED_ROOT" HUMMING_USE_TORCH_STABLE_API=0 HUMMING_CACHE_DIR="$out/cache/humming"
export QMQ_COGACT_ROUTER_CALIBRATION="$here/src/router-calibration-exact-v8.json"
unset QG128_GROOT_QKV_PACKET QG128_GROOT_BF16_RESNORM QG128_COGACT_DEVICE_DEPTH QG128_COGACT_MATCHED_STATIC
unset QG128_COGACT_TEST_PARTITIONS QG128_COGACT_PREFIX_EVENTS QG128_PORT_REPEAT_PROBE QG128_PREFIX_DISPATCH

if [[ "$mode" == hybrid ]]; then
    export QG128_PORT="$out/port" QG128_PORT_MODE=full QG128_PORT_CALIBRATE=0
    mkdir -p "$QG128_PORT/source"
    ln -s -- "$anchor" "$QG128_PORT/build"
    ln -s -- "$here/src/mlp-weights.npz" "$QG128_PORT/source/mlp-weights.npz"
    export QG128_ROUTER_LOCKED_ONLY=0 QG128_ROUTER_DISPATCH=preferred QG128_ROUTER_GROUP_CONTROL=0
    export QG128_PORT_FUSIONS=1 QG128_PORT_GROUP_GATE=1 QG128_HYBRID_ACTION=1 QG128_BAND_GATE=1
    export QG128_HYBRID_FUSE_CHAIN=1 QG128_DENOISE_MODE=tune QG128_DENOISE_TIMING=0
    export QG128_PREFETCH_SCOPE=all QG128_WEIGHT_PREFETCH=0 QG128_FP8_GEMM_ALGOS=20 PYTHONFAULTHANDLER=1
    export QG128_ACTION_CHAIN_LIBRARY="$previous/build/libqg128_action_packet.so"
    export QG128_WEIGHT_TRANSCODE_LIBRARY="$anchor/libqg128_weight_vector_fpflags.so"
    export QG128_PORT_SKINNY_TABLE="$runtime/20261129-qg128-denoise-split-fusion/arms/cogact/tune-v3-native/QG128-fused/denoise-optimization.json"
    export QG128_ROUTER_GRAPH_LIBRARY="$out/build/libcogact_hybrid_router.so"
    cc_source="$previous/source-confirm/qg128_port_graph.cu"
    sha256sum "$here/src/hybrid_router.cu" "$cc_source" "$router/router.cu" >"$out/build/hybrid-router-inputs.sha256"
    "${QMQ_NVCC:-$CUDA_HOME/bin/nvcc}" -O3 -std=c++17 -arch=sm_120a --shared -Xcompiler=-fPIC -ccbin "$CXX" \
        -I"$(dirname -- "$cc_source")" -I"$router" "$here/src/hybrid_router.cu" -o "$QG128_ROUTER_GRAPH_LIBRARY" \
        >"$out/logs/build.log" 2>&1
    sha256sum "$QG128_ROUTER_GRAPH_LIBRARY" >"$out/build/hybrid-router.sha256"
    script="$here/src/measure_hybrid.py"
    loader="$here/src/hybrid_runtime.py"
else
    unset QG128_PORT QG128_PORT_MODE
    script="$here/src/measure_reference.py"
    loader="$here/src/reference_support.py"
fi

printf '%s\n' "$VLA_SHARED_ROOT/gpu-bench.lock" "$VLA_NATIVE_RUNTIME/gpu.lock" >"$out/logs/gpu-locks.txt"
env | LC_ALL=C sort | awk '/^(QG128_|QMQ_COGACT_|FLASHRT_|CUDA_VISIBLE_DEVICES=)/' >"$out/logs/runtime.env"
guard=(flock -w 3600 -E 75 "$VLA_SHARED_ROOT/gpu-bench.lock" flock -w 3600 -E 75 "$VLA_NATIVE_RUNTIME/gpu.lock" bash -ec '
    if nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q "[0-9]"; then exit 75; fi
    nvidia-smi --query-gpu=name,driver_version --format=csv >&2
    exec "$@"
' bash)
if [[ -n "${QMQ_SESSION_SPEC:-}" ]]; then
    exec "${guard[@]}" "$py" -B "${QMQ_SESSION_WORKER:?}" "$QMQ_SESSION_SPEC" "$loader" 2>>"$out/logs/run.log"
fi
code=0
"${guard[@]}" "$py" -u "$script" --run "$out" --out "$out/results" --model libero --fixtures "$fixtures" --repetitions "$repetitions" \
    >"$out/logs/run.log" 2>&1 || code=$?
printf '%s\n' "$code" >"$out/logs/exit-status.txt"
cat "$out/logs/run.log"
exit "$code"

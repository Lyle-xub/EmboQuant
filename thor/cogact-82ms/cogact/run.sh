#!/usr/bin/env bash
set -euo pipefail
runner_dir=$(cd "$(dirname "$0")" && pwd -P)
src=${COGACT_CAMPAIGN_SOURCE:-$runner_dir}
code=${COGACT_CODE:-$runner_dir}
xubo=$(cd "$src/../.." && pwd -P)
base="$xubo/vla-full-query-20261128"
cmp="$base/Results/comparison-thor"
label=${1:?new attempt name}; mode=${2:-stream}
[[ "$label" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || { echo "Expected a new arm directory name" >&2; exit 2; }
out="$src/$label"
mkdir "$out"
exec > >(tee "$out/run.log") 2>&1
trap 'echo $? > "$out/exit-status"' EXIT
cp "$code/run_model.py" "$out/run_model.py"
cp "$code/slices.cu" "$out/slices.cu"
if [[ "$mode" == *stricttiers* ]]; then cp "$code"/{strict_padding.py,strict_padding.cu,strict_qualify.py} "$out/"; fi
if [[ "$mode" == *skinny* ]]; then cp "$code/strict_skinny.py" "$out/"; fi
cp "$0" "$out/launcher.sh"
if [[ "${COGACT_PROFILE:-0}" == 1 ]]; then cp "$code/profile_trace.py" "$out/"; fi
if [[ "$mode" == *fastblocks* ]]; then cp "$code/full_tokens.py" "$out/"; fi
if [[ "$mode" == *front* ]]; then cp "$code/front.py" "$out/"; fi
if [[ "$mode" == *preferred* || "$mode" == *mixed* || "$mode" == *-d1 ]]; then
    cp "$code"/{preferred.py,qg128_port_graph.py,router_helpers.py,residual.py} "$out/"
    mkdir "$out/runtime"
    ln -s "$src" "$out/runtime/source"
fi
work="$base/a16-gr-cog-optin-20261128"
overlay="$cmp/20261129-thor-gr-cog-single-v7/cogact/qkvo/port-setup/flashrt-opt-in"
sbq="$cmp/20261128-sbq-v2/source/cogact-sbq-sm110a-matched-v3"
mkdir -p "$src/build"
nvcc=/usr/local/cuda-13.0/bin/nvcc
if [[ ! -f "$src/build/router.so" ]]; then
    "$nvcc" -O3 -arch=sm_110a -rdc=true -shared -Xcompiler=-fPIC "$src/graph_compat.cu" -o "$out/router.so"
    ln "$out/router.so" "$src/build/router.so"
fi
"$nvcc" -O3 -arch=sm_110a -shared -Xcompiler=-fPIC "$out/slices.cu" -o "$out/slices.so"
if [[ "$mode" == *stricttiers* ]]; then
    "$nvcc" -O3 -arch=sm_110a -shared -Xcompiler=-fPIC "$out/strict_padding.cu" -o "$out/strict-padding.so"
fi
if [[ "$mode" == *-d1 ]]; then
    cp "$code/reuse.cu" "$out/reuse.cu"
    "$nvcc" -I"$src" -O3 -arch=sm_110a -rdc=true -shared -Xcompiler=-fPIC "$out/reuse.cu" -o "$out/reuse.so"
fi
if [[ "$mode" == *-rtx* || "$mode" == *-chain* ]]; then
    cp "$code"/{action_chain.py,qg128_port_model_fusions.py,qg128_action_chain.cu} "$out/"
    "$nvcc" -O3 -arch=sm_110a -shared -Xcompiler=-fPIC "$out/qg128_action_chain.cu" -o "$out/action-chain.so"
fi
if [[ "$mode" == *fusedgate* ]]; then
    cp "$code"/{gate.py,build_gate.py} "$out/"
    python3 "$out/build_gate.py" "$cmp/20261128-v1/source" "$out"
fi
if [[ "$mode" == *actgroup* ]]; then
    cp "$code"/{action_group.py,action_group.cu} "$out/"
    cp "$src/../groot/residual.cu" "$out/capture-condition.cu"
    "$nvcc" -O3 -arch=sm_110a -I"$src/../groot" -shared -Xcompiler=-fPIC "$out/action_group.cu" -o "$out/action-group.so"
fi
sha256sum "$src"/{router.cu,qg128_port_graph.cu,graph_compat.cu,router-calibration-exact-v8.json,mlp-weights.npz} "$out"/{slices.cu,slices.so,run_model.py} "$src/build/router.so" > "$out/sha256.txt"
guard="$cmp/20261129-pi05-live-router-d-v3"
flock /tmp/xubo-live-slices-r1.lock bash "$guard/source/gpu-guard.sh" "$guard" "$xubo/bin/ngc" cogact env \
  "PYTHONPATH=$src:$src/..:$sbq:$overlay:$work/capsule/adapters:$work/capsule/quantization/shared:$work" \
  "COGACT_CAMPAIGN_SOURCE=$src" "COGACT_PROFILE=${COGACT_PROFILE:-0}" "QG128_PORT=$out/runtime" "VLA_PREVIOUS=$work/capsule/quantization" "FLASHRT_POLICY_KERNEL_LIB=$work/libflashrt_slice_policy_sm110a.so" \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 \
  .venv/bin/python -u "$out/run_model.py" "$xubo" "$out" "$mode"

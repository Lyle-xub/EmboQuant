#!/usr/bin/env bash
set -euo pipefail
src=$(cd "$(dirname "$0")/kernels" && pwd -P)
pkg=$(dirname "$src")
r=$(realpath "${1:?fresh runtime directory}")
out=$(realpath "${2:?fresh attempt directory}")
flash=$(realpath "${3:?pinned FlashRT checkout}")
cutlass=$(realpath "${4:?pinned CUTLASS checkout}")
nvcc=${NVCC:-/usr/local/cuda-13.0/bin/nvcc}
flags=(-O3 -std=c++17 -arch=sm_110a -shared -Xcompiler=-fPIC)
headers=(--expt-relaxed-constexpr "-I$cutlass/include" "-I$cutlass/tools/util/include")
tc=("${headers[@]}" --use_fast_math -DNDEBUG -DCUTLASS_ARCH_MMA_SM100_SUPPORTED=1 "-I$flash/csrc")
a16=(--ftz=true --prec-div=false --prec-sqrt=false "-I$src")
b="$r/build"
s="$r/source"
for dir in "$b" "$s" "$out"; do
    [[ -d "$dir" ]] || exit 2
    if compgen -G "$dir/*.so" >/dev/null; then echo "Native output already exists in $dir" >&2; exit 2; fi
done
for unit in action_cast bank_fast single_bank router_fp16 live_route pack_nk_window; do
    "$nvcc" "${flags[@]}" "$src/$unit.cu" -o "$b/lib$unit.so"
done
for unit in dense_2sm gemm_window visual_up visual_tail; do
    "$nvcc" "${flags[@]}" "${tc[@]}" "$src/$unit.cu" -o "$b/lib$unit.so"
done
"$nvcc" "${flags[@]}" "${tc[@]}" -DTHOR_COMPACT_SCALAR_STORE=1 "$src/compact_gate.cu" -o "$b/libcompact_gate_scalar.so"
"$nvcc" "${flags[@]}" "${headers[@]}" -DTHOR_NVFP4_TWO_BIT_PALETTE=1 "$src/prefix_qg128_nvfp4.cu" -o "$b/libprefix_qg128_nvfp4_palette.so"
"$nvcc" "${flags[@]}" --ftz=true --prec-div=false "$src/pack_fp8_thor.cu" -o "$s/libthor_pack_e4m3.so"
"$nvcc" "${flags[@]}" --ftz=true --prec-div=false "$src/gate_pack_tiled.cu" -o "$s/libthor_gate_pack_tiled.so"
"$nvcc" "${flags[@]}" "${a16[@]}" "$src/skinny_slice_a16_sm120.cu" -o "$s/libthor_skinny_a16.so"
"$nvcc" "${flags[@]}" "${a16[@]}" -DTHOR_ACTION_GROUPED=1 -DTHOR_ACTION_SHARED_A=1 "$src/action_register_sm110.cu" -o "$s/libthor_action_register.so"
python3 "$pkg/tools/action_prepare.py" "$src/action_register_sm110.cu" "$b/action_register_io.generated.cu"
"$nvcc" "${flags[@]}" "${a16[@]}" -DTHOR_ACTION_GROUPED=1 -DTHOR_ACTION_SHARED_A=1 "$b/action_register_io.generated.cu" -o "$b/libaction_io.so"
"$nvcc" "${flags[@]}" "$src/prefix_cache.cu" -o "$out/prefix-cache.so"

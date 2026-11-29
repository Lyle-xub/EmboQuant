#!/usr/bin/env bash
set -euo pipefail
pkg=$(cd "$(dirname "$0")" && pwd -P)
src="$pkg/kernels"
core=$(cd "$pkg/../core/kernels" && pwd -P)
native=$(realpath "${1:?fresh native output directory}")
flash=$(realpath "${2:?FlashRT source directory}")
cutlass=$(realpath "${3:?CUTLASS headers directory}")
nvcc=${NVCC:-nvcc}
flags=(-O3 -std=c++17 -arch=sm_110a -shared -Xcompiler=-fPIC)
headers=(--expt-relaxed-constexpr "-I$core" "-I$cutlass/include" "-I$cutlass/tools/util/include")
tc=("${headers[@]}" --use_fast_math -DNDEBUG -DCUTLASS_ARCH_MMA_SM100_SUPPORTED=1 "-I$flash/csrc")
a16=(--ftz=true --prec-div=false --prec-sqrt=false "-I$src")
if compgen -G "$native/*.so" >/dev/null; then echo "Native output already exists in $native" >&2; exit 2; fi
for unit in action_cast router_fp16 live_route; do
    "$nvcc" "${flags[@]}" "$src/$unit.cu" -o "$native/lib$unit.so"
done
for unit in bank_fast single_bank pack_nk_window; do
    "$nvcc" "${flags[@]}" "$core/$unit.cu" -o "$native/lib$unit.so"
done
"$nvcc" "${flags[@]}" "${tc[@]}" "$core/dense_2sm.cu" -o "$native/libdense_2sm.so"
for unit in gemm_window visual_up visual_tail; do
    "$nvcc" "${flags[@]}" "${tc[@]}" "$src/$unit.cu" -o "$native/lib$unit.so"
done
"$nvcc" "${flags[@]}" "${tc[@]}" -DTHOR_COMPACT_SCALAR_STORE=1 "$src/compact_gate.cu" -o "$native/libcompact_gate_scalar.so"
"$nvcc" "${flags[@]}" "${headers[@]}" -DTHOR_NVFP4_TWO_BIT_PALETTE=1 "$src/prefix_qg128_nvfp4.cu" -o "$native/libprefix_qg128_nvfp4_palette.so"
"$nvcc" "${flags[@]}" --ftz=true --prec-div=false "$src/pack_fp8_thor.cu" -o "$native/libthor_pack_e4m3.so"
"$nvcc" "${flags[@]}" --ftz=true --prec-div=false "$src/gate_pack_tiled.cu" -o "$native/libthor_gate_pack_tiled.so"
"$nvcc" "${flags[@]}" "${a16[@]}" "$src/skinny_slice_a16_sm120.cu" -o "$native/libthor_skinny_a16.so"
"$nvcc" "${flags[@]}" "${a16[@]}" -DTHOR_ACTION_GROUPED=1 -DTHOR_ACTION_SHARED_A=1 "$src/action_register_sm110.cu" -o "$native/libthor_action_register.so"
python3 "$pkg/tools/action_prepare.py" "$src/action_register_sm110.cu" "$native/action_register_io.generated.cu"
"$nvcc" "${flags[@]}" "${a16[@]}" -DTHOR_ACTION_GROUPED=1 -DTHOR_ACTION_SHARED_A=1 "$native/action_register_io.generated.cu" -o "$native/libaction_io.so"
"$nvcc" "${flags[@]}" "$src/prefix_cache.cu" -o "$native/prefix-cache.so"

#!/usr/bin/env bash
set -euo pipefail
work=$(realpath "${1:?staged work directory}")
xubo=$(realpath "${2:?installed Xubo root}")
src="$work/code/kernels"
build="$work/build"
mkdir "$build"
nvcc=${NVCC:-/usr/local/cuda-13.0/bin/nvcc}
flash="$xubo/vla-full-query-20261128/Results/comparison-thor/20261128-v1/source/FlashRT-upstream"
cutlass=${CUTLASS_DIR:-$(sed -n 's/^CUTLASS_DIR:PATH=//p' "$flash/build/CMakeCache.txt")}
test -d "$cutlass/include"
flags=(-std=c++17 -O3 -arch=sm_110a -shared -Xcompiler=-fPIC)
headers=(--expt-relaxed-constexpr --use_fast_math -DNDEBUG -DCUTLASS_ARCH_MMA_SM100_SUPPORTED=1
    "-I$cutlass/include" "-I$cutlass/tools/util/include")
for stem in pixels groot_fused_io groot_prefix_quant pack_nk_window single_bank bank_fast; do
    "$nvcc" "${flags[@]}" "$src/$stem.cu" -o "$build/lib$stem.so"
done
for stem in cross_cache groot_graph; do
    "$nvcc" "${flags[@]}" -rdc=true "$src/$stem.cu" -o "$build/lib$stem.so"
done
for stem in dense_2sm groot_prefix_epilogue; do
    "$nvcc" "${flags[@]}" "${headers[@]}" "$src/$stem.cu" -o "$build/lib$stem.so"
done
"$nvcc" "${flags[@]}" --ftz=true --prec-div=false --prec-sqrt=false -cudart shared \
    "$src/qg128_action_chain.cu" -o "$build/libqg128_action_chain.so"

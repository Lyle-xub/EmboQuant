#!/usr/bin/env bash
set -euo pipefail
work=$(realpath "${1:?work directory}")
cutlass=$(realpath "${2:?CUTLASS checkout}")
nvcc=${3:-${NVCC:-nvcc}}
model=$(cd "$(dirname "$0")" && pwd -P)
src="$model/kernels"
core="$model/../../Kernal/kernels"
build="$work/build"
mkdir "$build"
test -f "$cutlass/include/cutlass/cutlass.h"
flags=(-std=c++17 -O3 -arch=sm_110a -shared -Xcompiler=-fPIC)
headers=(--expt-relaxed-constexpr --use_fast_math -DNDEBUG -DCUTLASS_ARCH_MMA_SM100_SUPPORTED=1
    "-I$cutlass/include" "-I$cutlass/tools/util/include")
for stem in pixels groot_fused_io groot_prefix_quant; do
    "$nvcc" "${flags[@]}" "$src/$stem.cu" -o "$build/lib$stem.so"
done
for stem in pack_nk_window single_bank bank_fast; do
    "$nvcc" "${flags[@]}" "$core/$stem.cu" -o "$build/lib$stem.so"
done
for stem in cross_cache groot_graph; do
    "$nvcc" "${flags[@]}" -rdc=true "$src/$stem.cu" -o "$build/lib$stem.so"
done
"$nvcc" "${flags[@]}" "${headers[@]}" "$core/dense_2sm.cu" -o "$build/libdense_2sm.so"
"$nvcc" "${flags[@]}" "${headers[@]}" "$src/groot_prefix_epilogue.cu" -o "$build/libgroot_prefix_epilogue.so"
"$nvcc" "${flags[@]}" --ftz=true --prec-div=false --prec-sqrt=false -cudart shared \
    "$core/qg128_action_chain.cu" -o "$build/libqg128_action_chain.so"

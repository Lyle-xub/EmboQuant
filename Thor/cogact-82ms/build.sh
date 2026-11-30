#!/usr/bin/env bash
set -euo pipefail
rel=$(cd "$(dirname "$0")" && pwd -P)
core=$(cd "$rel/../../Kernal" && pwd -P)
build=$(realpath "${1:?fresh build directory}")
flash=$(realpath "${2:?FlashRT source directory}")
cutlass=$(realpath "${3:?CUTLASS source directory}")
nvcc=${NVCC:-nvcc}
arch=(-O3 -std=c++17 -arch=sm_110a -shared -Xcompiler=-fPIC)
rtxarch=(-O3 -std=c++17 -gencode=arch=compute_110a,code=sm_110a -shared -Xcompiler=-fPIC)
headers=(--expt-relaxed-constexpr "-I$cutlass/include" "-I$cutlass/tools/util/include")
common_kernels="-I$core/kernels"
ffn="$rel/cogact_ffn"
fusion="$rel/cogact_fp8_fusion"
donor="$rel/donors"
model="$rel/cogact"
"$nvcc" "${arch[@]}" "$ffn/qg128_native.cu" -o "$build/liblive_qg128.so"
"$nvcc" "${arch[@]}" "$ffn/activation_vec.cu" -o "$build/libactivation_vec.so"
"$nvcc" "${arch[@]}" "${headers[@]}" --use_fast_math "-I$donor" "$ffn/nvfp4.cu" -o "$build/liblive_nvfp4.so"
"$nvcc" "${rtxarch[@]}" "${headers[@]}" --ftz=true --prec-div=false --prec-sqrt=false "-I$donor" "$common_kernels" "-I$flash/csrc" \
  "$ffn/rtx_low.cu" "$flash/csrc/kernels/nvfp4_prefill_sm120.cu" -o "$build/liblow.so"
"$nvcc" "${rtxarch[@]}" "${headers[@]}" --use_fast_math -DCUTLASS_ARCH_MMA_SM100_SUPPORTED=1 "-I$flash/csrc" \
  "$ffn/rtx_bias.cu" -o "$build/libbias.so"
"$nvcc" "${arch[@]}" "${headers[@]}" --use_fast_math -DNDEBUG -DCUTLASS_ARCH_MMA_SM100_SUPPORTED=1 "-I$flash/csrc" \
  "$ffn/fp4_tiles.cu" -o "$build/libfp4_tiles.so"
"$nvcc" "${arch[@]}" "$donor/cogact_opt.cu" -o "$build/libcogact_opt.so"
"$nvcc" "${arch[@]}" "${headers[@]}" --use_fast_math -DNDEBUG -DCUTLASS_ARCH_MMA_SM100_SUPPORTED=1 \
  "$donor/cogact_qkvo_gemm.cu" -o "$build/libcogact_qkvo_gemm.so"
"$nvcc" "${arch[@]}" "$core/kernels/slice_policy.cu" -o "$build/libqmq_slice_policy_sm110a.so"
"$nvcc" "${arch[@]}" "$rel/cogact_lt/tune.cpp" -lcublasLt -o "$build/lt.so"
"$nvcc" "${arch[@]}" "$rel/cogact_pixels/bicubic.cu" -o "$build/libpix.so"
"$nvcc" "${arch[@]}" "$fusion/norm.cu" -o "$build/norm.so"
"$nvcc" "${arch[@]}" --ftz=true --prec-div=false --prec-sqrt=false "$common_kernels" "$fusion/gate.cu" -o "$build/gate.so"
"$nvcc" "${arch[@]}" "-I$flash/csrc/kernels" "$donor/original_norm_quant.cu" -o "$build/norm-oracle.so"
"$nvcc" "${arch[@]}" -rdc=true "$common_kernels" "$model/graph_compat.cu" -o "$build/router.so"
"$nvcc" "${arch[@]}" "$model/slices.cu" -o "$build/slices.so"
"$nvcc" "${arch[@]}" "$model/strict_padding.cu" -o "$build/strict-padding.so"
"$nvcc" "${arch[@]}" "$core/kernels/qg128_action_chain.cu" -o "$build/action-chain.so"

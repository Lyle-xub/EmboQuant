#!/usr/bin/env bash
set -euo pipefail
rel=$(cd "$(dirname "$0")" && pwd -P)
runtime=$(realpath "${1:?freshly staged campaign directory}")
flash=$(realpath "${2:?FlashRT source directory}")
cutlass=$(realpath "${3:?CUTLASS source directory}")
arch=(-O3 -std=c++17 -arch=sm_110a -shared -Xcompiler=-fPIC)
rtxarch=(-O3 -std=c++17 -gencode=arch=compute_110a,code=sm_110a -shared -Xcompiler=-fPIC)
headers=(--expt-relaxed-constexpr "-I$cutlass/include" "-I$cutlass/tools/util/include")
nvcc=${NVCC:-/usr/local/cuda-13.0/bin/nvcc}
ffn="$runtime/cogact_ffn"
fusion="$runtime/cogact_fp8_fusion/build-01"
low="$ffn/rtx-low-02"
donor="$rel/donors"
legacy="$runtime/platform-kernels"
mkdir -p "$fusion" "$low" "$legacy"
"$nvcc" "${arch[@]}" "$ffn/qg128_native.cu" -o "$ffn/liblive_qg128.so"
"$nvcc" "${arch[@]}" "$ffn/activation_vec.cu" -o "$ffn/libactivation_vec.so"
"$nvcc" "${arch[@]}" "${headers[@]}" --use_fast_math "-I$donor" "$ffn/nvfp4.cu" -o "$ffn/liblive_nvfp4.so"
"$nvcc" "${rtxarch[@]}" "${headers[@]}" --ftz=true --prec-div=false --prec-sqrt=false "-I$donor" "-I$flash/csrc" \
    "$ffn/rtx_low.cu" "$flash/csrc/kernels/nvfp4_prefill_sm120.cu" -o "$low/liblow.so"
"$nvcc" "${rtxarch[@]}" "${headers[@]}" --use_fast_math -DCUTLASS_ARCH_MMA_SM100_SUPPORTED=1 "-I$flash/csrc" \
    "$ffn/rtx_bias.cu" -o "$low/libbias.so"
"$nvcc" "${arch[@]}" "${headers[@]}" --use_fast_math -DNDEBUG -DCUTLASS_ARCH_MMA_SM100_SUPPORTED=1 "-I$flash/csrc" \
    "$ffn/fp4_tiles.cu" -o "$ffn/libfp4_tiles.so"
"$nvcc" "${arch[@]}" "$donor/cogact_opt.cu" -o "$legacy/libcogact_opt.so"
"$nvcc" "${arch[@]}" "${headers[@]}" --use_fast_math -DNDEBUG -DCUTLASS_ARCH_MMA_SM100_SUPPORTED=1 \
    "$donor/cogact_qkvo_gemm.cu" -o "$legacy/libcogact_qkvo_gemm.so"
"$nvcc" "${arch[@]}" "$donor/slice_policy.cu" -o "$legacy/libflashrt_slice_policy_sm110a.so"
"$nvcc" "${arch[@]}" "$runtime/cogact_lt/tune.cpp" -lcublasLt -o "$runtime/cogact_lt/lt.so"
"$nvcc" "${arch[@]}" "$runtime/cogact_pixels/bicubic.cu" -o "$runtime/cogact_pixels/libpix.so"
cp "$donor/qg128_port_consumers.cu" "$fusion/"
"$nvcc" "${arch[@]}" "$runtime/cogact_fp8_fusion/norm.cu" -o "$fusion/norm.so"
"$nvcc" "${arch[@]}" --ftz=true --prec-div=false --prec-sqrt=false "-I$fusion" \
    "$runtime/cogact_fp8_fusion/gate.cu" -o "$fusion/gate.so"
"$nvcc" "${arch[@]}" "-I$flash/csrc/kernels" "$donor/original_norm_quant.cu" -o "$fusion/norm-oracle.so"

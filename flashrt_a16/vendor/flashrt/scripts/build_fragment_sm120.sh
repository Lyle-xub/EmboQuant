#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
cuda=${CUDA_HOME:-/usr/local/cuda}
host=(); if test -n "${CUDAHOSTCXX:-}"; then host=(-ccbin "$CUDAHOSTCXX"); fi
"$cuda/bin/nvcc" "${host[@]}" -std=c++17 -O3 -Xcompiler=-fPIC --shared -gencode=arch=compute_120,code=sm_120 \
    "$root/csrc/gemm/slice_fragment_pack.cu" "$root/csrc/gemm/slice_fragment_driver.cpp" \
    -L"$cuda/lib64/stubs" -lcuda -o "$root/flash_rt/libflashrt_fragment_sm120.so.tmp"
mv "$root/flash_rt/libflashrt_fragment_sm120.so.tmp" "$root/flash_rt/libflashrt_fragment_sm120.so"

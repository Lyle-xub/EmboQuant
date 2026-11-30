#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
output=${1:?output path for libqmq_fragment_sm120.so}
cuda=${CUDA_HOME:-/usr/local/cuda}
host=()
if [[ -n ${CUDAHOSTCXX:-} ]]; then host=(-ccbin "$CUDAHOSTCXX"); fi
"$cuda/bin/nvcc" "${host[@]}" -std=c++17 -O3 -Xcompiler=-fPIC --shared -gencode=arch=compute_120,code=sm_120 \
    "$here/pack.cu" "$here/driver.cpp" -L"$cuda/lib64/stubs" -lcuda -o "$output"

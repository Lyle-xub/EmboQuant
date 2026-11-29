#!/usr/bin/env bash
set -euo pipefail

out=${1:?output file}
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
if [[ -n ${QMQ_ENV_FILE:-} ]]; then source "$QMQ_ENV_FILE"; fi
nvcc=${QMQ_NVCC:-${CUDA_HOME:+$CUDA_HOME/bin/}nvcc}
compiler=()
if [[ -n ${QMQ_CXX:-} ]]; then compiler=(-ccbin "$QMQ_CXX"); fi
"$nvcc" "${compiler[@]}" -O3 -std=c++17 -arch=sm_120a -shared -cudart shared -Xcompiler=-fPIC \
    "$here/pi05_pai_consumer.cu" -o "$out"

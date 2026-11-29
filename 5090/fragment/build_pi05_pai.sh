#!/usr/bin/env bash
set -euo pipefail

out=${1:?output file}
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
source "$HOME/Code/docs/operations/paths.sh"
nvcc=${QMQ_CUDA_NVCC:-"$VLA_CUDA_HOME/bin/nvcc"}
cxx=${QMQ_CUDA_CXX:-"$VLA_TOOLS_ROOT/envs/repro/bin/x86_64-conda-linux-gnu-g++"}
"$nvcc" -ccbin "$cxx" -O3 -std=c++17 -arch=sm_120a -shared -cudart shared -Xcompiler=-fPIC \
    "$here/pi05_pai_consumer.cu" -o "$out"

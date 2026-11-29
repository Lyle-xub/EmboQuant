#!/usr/bin/env bash
set -euo pipefail

output=${1:?provide a new output directory}
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
reference="$here/runtime/20261129-pi05-dynamic-router/source"
dispatch="$here/runtime/20261129-qg128-router-dispatch/source-confirm"
nvcc=${QMQ_NVCC:-nvcc}

if [[ -n "${QMQ_CXX:-}" ]]; then
    compiler=(-ccbin "$QMQ_CXX")
else
    compiler=()
fi

mkdir -- "$output"
common=("${compiler[@]}" -O3 -std=c++17 -arch=sm_120a --shared -cudart shared -Xcompiler=-fPIC)
"$nvcc" "${common[@]}" "$reference/router.cu" -o "$output/librouter.so"
"$nvcc" "${common[@]}" -rdc=true -I"$reference" "$dispatch/qg128_port_graph.cu" \
    -o "$output/libqg128_port_graph_tail.so"
sha256sum "$output/"*.so > "$output/sha256.txt"

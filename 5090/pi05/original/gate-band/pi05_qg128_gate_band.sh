#!/usr/bin/env bash
set -euo pipefail
run=$(cd -- "${1:?isolated run directory}" && pwd -P)
attempt=${2:?new attempt name}
if [[ -n ${QMQ_ENV_FILE:-} ]]; then source "$QMQ_ENV_FILE"; fi
old=${QMQ_PI05_GATE_EPILOGUE_ROOT:?set QMQ_PI05_GATE_EPILOGUE_ROOT to the archived gate epilogue source}
nvcc=${QMQ_NVCC:-${CUDA_HOME:+$CUDA_HOME/bin/}nvcc}
compiler=()
if [[ -n ${QMQ_CXX:-} ]]; then compiler=(-ccbin "$QMQ_CXX"); fi
mkdir -p "$run/build"
for file in "$old/source/"*.py; do
    dest="$run/source/${file##*/}"
    [[ -e "$dest" ]] || ln -s "$file" "$dest"
done
if [[ ! -r "$run/build/libpi05_qg128_gate_band.so" ]]; then
    "$nvcc" "${compiler[@]}" \
        -std=c++17 -arch=sm_120a -O3 -shared -cudart shared -Xcompiler=-fPIC \
        --ftz=true --prec-div=false --prec-sqrt=false \
        "$run/source/pi05_qg128_gate_band.cu" -o "$run/build/libpi05_qg128_gate_band.so" >"$run/build/bands.log" 2>&1
fi
PI05_QG128_GATE_BAND=1 bash "$old/source/pi05_qg128_gate_epilogue.sh" "$run" "$attempt"

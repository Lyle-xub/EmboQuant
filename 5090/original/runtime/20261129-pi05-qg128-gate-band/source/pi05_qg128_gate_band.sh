#!/usr/bin/env bash
set -euo pipefail
run=${1:?isolated Xubo run directory}
attempt=${2:?new attempt name}
parent=${run%/*}
old="$parent/20261129-pi05-qg128-gate-epilogue"
source "$HOME/Code/docs/operations/paths.sh"
source "$VLA_SHARED_ROOT/humming_lab/activate.sh"
mkdir -p "$run/build"
for file in "$old/source/"*.py; do
    dest="$run/source/${file##*/}"
    [[ -e "$dest" ]] || ln -s "$file" "$dest"
done
if [[ ! -r "$run/build/libpi05_qg128_gate_band.so" ]]; then
    "$VLA_CUDA_HOME/bin/nvcc" -ccbin "$VLA_TOOLS_ROOT/envs/repro/bin/x86_64-conda-linux-gnu-g++" \
        -std=c++17 -arch=sm_120a -O3 -shared -cudart shared -Xcompiler=-fPIC \
        --ftz=true --prec-div=false --prec-sqrt=false \
        "$run/source/pi05_qg128_gate_band.cu" -o "$run/build/libpi05_qg128_gate_band.so" >"$run/build/bands.log" 2>&1
fi
PI05_QG128_GATE_BAND=1 bash "$old/source/pi05_qg128_gate_epilogue.sh" "$run" "$attempt"

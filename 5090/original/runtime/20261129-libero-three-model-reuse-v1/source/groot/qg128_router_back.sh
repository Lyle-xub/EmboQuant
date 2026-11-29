#!/usr/bin/env bash
set -euo pipefail
run=$(cd -- "${1:?isolated Xubo result directory}" && pwd -P)
attempt=${2:?new attempt}
shift 2
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
parent=${run%/*}
best="$parent/20261129-qg128-flashrt-pipeline"
archive="$parent/20261129-pi05-dynamic-router/source"
full="$parent/20261129-qg128-full-port/build"

mkdir -p "$run/build"
[[ -e "$run/inputs" ]] || ln -s "$best/inputs" "$run/inputs"
for name in libqg128_native_port.so libpi05_denoise_consumers.so libpi05_qg128_stream.so upstream.so \
    libqg128_port_banded_gate.so libqg128_port_consumers.so; do
    [[ -e "$run/build/$name" ]] || ln -s "$best/build/$name" "$run/build/$name"
done
[[ -e "$run/build/libqg128_port_graph.so" ]] ||
    ln -s "$full/libqg128_port_graph.so" "$run/build/libqg128_port_graph.so"
for name in router_helpers.py mlp-weights.npz; do
    [[ -e "$here/$name" ]] || ln -s "$archive/$name" "$here/$name"
done
sha256sum "$run/build/"*.so "$here/mlp-weights.npz" >"$run/build/sha256-$attempt.txt"

export QG128_PORT="$run" QG128_PORT_FUSIONS=1 QG128_PORT_GROUP_GATE=1 QG128_HYBRID_ACTION=1 QG128_BAND_GATE=1
export QG128_ROUTER_LOCKED_ONLY=${QG128_ROUTER_LOCKED_ONLY:-1}
export QG128_DENOISE_TIMING=0 QG128_PREFETCH_SCOPE=all PYTHONFAULTHANDLER=1
status=0
for task in "$@"; do
    model=${task%:*}; arm=${task#*:}
    export QG128_PORT_MODE=native QG128_PORT_CALIBRATE=0 QG128_ROUTER_GROUP_CONTROL=0
    case "$arm" in
        router) export QG128_PORT_MODE=full QG128_PORT_CALIBRATE=1 ;;
        static) ;;
        grouped) [[ "$model" == groot ]] || exit 2; export QG128_ROUTER_GROUP_CONTROL=1 ;;
        *) printf 'Invalid mode %s\n' "$arm" >&2; exit 2 ;;
    esac
    case "$model" in
        groot) export QG128_DENOISE_MODE=merge QG128_WEIGHT_PREFETCH=1; unset QG128_PORT_SKINNY_TABLE ;;
        cogact) export QG128_DENOISE_MODE=tune QG128_WEIGHT_PREFETCH=0
                export QG128_PORT_SKINNY_TABLE="$parent/20261129-qg128-denoise-split-fusion/arms/cogact/tune-v3-native/QG128-fused/denoise-optimization.json" ;;
        *) printf 'Invalid model %s\n' "$model" >&2; exit 2 ;;
    esac
    if bash "$here/${model}_sbq.sh" "$run" "$arm-$attempt"; then
        printf 'PASS %s %s\n' "$model" "$arm"
    else
        printf 'FAIL %s %s\n' "$model" "$arm"
        status=1
    fi
done
exit "$status"

#!/usr/bin/env bash
set -euo pipefail

run=$(cd -- "${1:?new comparison run root}" && pwd -P)
attempt=${2:?unique CogACT attempt}
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
parent=${run%/*}
anchor="$parent/20261129-router-flashrt-w8"
previous="$parent/20261129-qg128-router-dispatch"
runtime="$run/cogact-runtime-$attempt"
mkdir -p "$runtime" "$run/provenance/cogact"
[[ -e "$runtime/build" ]] || ln -s "$anchor/build" "$runtime/build"
[[ -e "$runtime/source" ]] || ln -s "$here" "$runtime/source"

export QG128_PORT="$runtime" QG128_PORT_MODE=full QG128_PORT_CALIBRATE=0
export QG128_ROUTER_LOCKED_ONLY=1 QG128_ROUTER_DISPATCH=preferred QG128_ROUTER_GROUP_CONTROL=0
export QG128_PORT_FUSIONS=1 QG128_PORT_GROUP_GATE=1 QG128_HYBRID_ACTION=1 QG128_BAND_GATE=1
export QG128_HYBRID_FUSE_CHAIN=1 QG128_DENOISE_MODE=tune QG128_DENOISE_TIMING=0
export QG128_PREFETCH_SCOPE=all QG128_WEIGHT_PREFETCH=0 PYTHONFAULTHANDLER=1
export QG128_COGACT_AUDIT_VECTOR=1 QG128_FP8_GEMM_ALGOS=20
export QG128_COGACT_REFERENCE_ROOT="$anchor/arms/cogact/router-exact-v8/QG128-full"
export QG128_ACTION_CHAIN_LIBRARY="$previous/build/libqg128_action_packet.so"
export QG128_ROUTER_GRAPH_LIBRARY="$previous/build/libqg128_port_graph_tail.so"
export QG128_WEIGHT_TRANSCODE_LIBRARY="$anchor/build/libqg128_weight_vector_fpflags.so"
export QG128_PORT_SKINNY_TABLE="$parent/20261129-qg128-denoise-split-fusion/arms/cogact/tune-v3-native/QG128-fused/denoise-optimization.json"
unset QG128_GROOT_QKV_PACKET QG128_GROOT_BF16_RESNORM QG128_COGACT_DEVICE_DEPTH
unset QG128_COGACT_MATCHED_STATIC QG128_COGACT_TEST_PARTITIONS QG128_COGACT_PREFIX_EVENTS QG128_PORT_REPEAT_PROBE

(
    set -o noclobber
    sha256sum "$run/inputs/requests.npz" "$anchor/experiments-v8.sh" "$here/"*.py \
        "$here/"*.sh "$here/"*.npz "$here/router-calibration-exact-v8.json" \
        "$QG128_ACTION_CHAIN_LIBRARY" "$QG128_ROUTER_GRAPH_LIBRARY" "$QG128_WEIGHT_TRANSCODE_LIBRARY" \
        "$QG128_PORT_SKINNY_TABLE" "$runtime/build/"{upstream,libpi05_denoise_consumers,libpi05_qg128_stream,libqg128_native_port,libqg128_port_banded_gate,libqg128_port_consumers}.so \
        >"$run/provenance/cogact/sha256-$attempt.txt"
    env | LC_ALL=C sort | awk '/^QG128_/' >"$run/provenance/cogact/config-$attempt.txt"
)
exec bash "$here/cogact_sbq.sh" "$run" "$attempt"

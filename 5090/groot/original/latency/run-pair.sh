#!/usr/bin/env bash
set -euo pipefail
run=$(cd -- "${1:?isolated result root}" && pwd -P)
attempt=${2:?new GR00T attempt name}
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
runtime=${QMQ_RUNTIME_ROOT:-"$run/.."}
anchor="$runtime/20261129-router-flashrt-w8"
dispatch="$runtime/20261129-qg128-router-dispatch"

export QG128_PORT="$anchor" QG128_PORT_MODE=full QG128_PORT_CALIBRATE=1 QG128_ROUTER_GROUP_CONTROL=0
export QG128_PORT_FUSIONS=1 QG128_PORT_GROUP_GATE=1 QG128_HYBRID_ACTION=1 QG128_BAND_GATE=1
export QG128_ROUTER_LOCKED_ONLY=0 QG128_ROUTER_DISPATCH=preferred QG128_HYBRID_FUSE_CHAIN=1
export QG128_DENOISE_TIMING=0 QG128_PREFETCH_SCOPE=all QG128_DENOISE_MODE=merge QG128_WEIGHT_PREFETCH=1
export QG128_GROOT_QKV_PACKET=1 QG128_GROOT_BF16_RESNORM=1 QG128_GROOT_AUDIT_VECTOR=1
export QG128_ACTION_CHAIN_LIBRARY="$dispatch/build/libqg128_action_packet.so"
export QG128_ROUTER_GRAPH_LIBRARY="$dispatch/build/libqg128_port_graph_tail.so"
export QG128_WEIGHT_TRANSCODE_LIBRARY="$anchor/build/libqg128_weight_vector_fpflags.so"
export QG128_GROOT_BF16_RESNORM_LIBRARY="$anchor/build/libqg128_bf16_resnorm_fpflags.so"
export PYTHONFAULTHANDLER=1
unset QG128_PORT_SKINNY_TABLE QG128_GROOT_QUERY_CROSS_KV

set -o noclobber
env | LC_ALL=C sort | grep '^QG128_' >"$run/provenance/groot-$attempt-env.txt"
sha256sum "$here/"*.py "$here/"*.sh "$here/mlp-weights.npz" "$anchor/experiments-v8.sh" \
    "$QG128_ACTION_CHAIN_LIBRARY" "$QG128_ROUTER_GRAPH_LIBRARY" "$QG128_WEIGHT_TRANSCODE_LIBRARY" \
    "$QG128_GROOT_BF16_RESNORM_LIBRARY" "$anchor/build/"{libqg128_native_port.so,libpi05_denoise_consumers.so,libpi05_qg128_stream.so,libqg128_port_banded_gate.so,libqg128_port_consumers.so,upstream.so} \
    >"$run/provenance/groot-$attempt-sha256.txt"
bash "$here/groot_sbq.sh" "$run" "$attempt"

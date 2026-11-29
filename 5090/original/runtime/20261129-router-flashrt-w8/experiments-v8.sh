#!/usr/bin/env bash
previous="${PWD%/*}/20261129-qg128-router-dispatch"
export QG128_ROUTER_LOCKED_ONLY=0 QG128_ROUTER_DISPATCH=preferred QG128_HYBRID_FUSE_CHAIN=1
export QG128_ACTION_CHAIN_LIBRARY="$previous/build/libqg128_action_packet.so"
export QG128_ROUTER_GRAPH_LIBRARY="$previous/build/libqg128_port_graph_tail.so"
export QG128_WEIGHT_TRANSCODE_LIBRARY="$PWD/build/libqg128_weight_vector_fpflags.so"
export QG128_GROOT_BF16_RESNORM_LIBRARY="$PWD/build/libqg128_bf16_resnorm_fpflags.so"
export QG128_GROOT_QKV_PACKET=1 QG128_GROOT_BF16_RESNORM=1
if QG128_GROOT_AUDIT_VECTOR=1 bash source-fpflags/qg128_router_back.sh "$PWD" exact-v8 groot:router; then
    bash source-fpflags/qg128_router_back.sh "$PWD" exact-v8 groot:static
fi
unset QG128_GROOT_QKV_PACKET QG128_GROOT_BF16_RESNORM
if ! QG128_COGACT_AUDIT_VECTOR=1 QG128_COGACT_MATCHED_STATIC=1 QG128_FP8_GEMM_ALGOS=20 bash source-fpflags/qg128_router_back.sh "$PWD" exact-v8 cogact:router; then
    unset QG128_WEIGHT_TRANSCODE_LIBRARY
    QG128_COGACT_MATCHED_STATIC=1 QG128_FP8_GEMM_ALGOS=20 bash source-fpflags/qg128_router_back.sh "$PWD" exact-tune-v8 cogact:router
fi

#!/usr/bin/env bash
set -euo pipefail

run=${1:?new CogACT run root}
export CUDA_VISIBLE_DEVICES=0
for precision in fp32 bf16; do
    rc=0
    bash "$run/source/run_graph_only.sh" "$precision" "$run" "graph-only-$precision" || rc=$?
    printf '%s %s exit=%s\n' "$(date --iso-8601=seconds)" "$precision" "$rc" | tee -a "$run/run-status.txt"
done
date --iso-8601=seconds > "$run/complete.txt"

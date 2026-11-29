#!/usr/bin/env bash
set -euo pipefail

lock=${1:?path to the shared GPU lock}
shift
deadline=$((SECONDS+600))
while (( SECONDS < deadline )); do
    status=0
    flock -w 15 -E 75 "$lock" bash -c '
        set -eu
        apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
        if [[ "$apps" =~ [[:digit:]] ]]; then exit 75; fi
        exec "$@"
    ' gpu-idle "$@" || status=$?
    if (( status != 75 )); then exit "$status"; fi
    sleep 4
done
exit 75

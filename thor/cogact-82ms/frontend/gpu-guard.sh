#!/usr/bin/env bash
set -euo pipefail
r=$1; shift
x=$(dirname "$(realpath "$r/../../..")")
# Wait with a finite deadline and release the lock again whenever an unrelated CUDA app is active.
deadline=$((SECONDS+600))
rc=75
while (( SECONDS < deadline )); do
    set +e
    flock -w 15 -E 75 "$x/profiling-v3/gpu.lock" bash -c '
      set -eu
      apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
      if [[ "$apps" =~ [[:digit:]] ]]; then exit 75; fi
      exec "$@"
    ' gpu-idle "$@"
    rc=$?
    set -e
    if ((rc != 75)); then exit "$rc"; fi
    sleep 4
done
exit "$rc"

#!/usr/bin/env bash
# Run in the current Python environment or an optionally configured model environment.
set -euo pipefail
cd "$(dirname "$0")/.."
exec python3 -B -m emboquant.launch "$@"

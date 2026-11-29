
set -eu
r=$1
base=${r%/*}/20261128-v1
export CUDA_VISIBLE_DEVICES=0
rc=0
bash "$base/source/cogact-v5/cogact.sh" B "$r/native" B-retry || rc=$?
printf '%s cogact-B-retry exit=%s\n' "$(date --iso-8601=seconds)" "$rc" >> "$r/run-status.txt"

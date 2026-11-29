
set -eu
r=$1
base=${r%/*}/20261128-v1
dir="$r/pi05-fixed"
export CUDA_VISIBLE_DEVICES=0
ln -s "$r/native/inputs" "$dir/inputs"
for arm in A B; do
    rc=0
    bash "$base/source/pi05_native.sh" "$HOME/Code" "$dir" "$arm" "$arm" denoise || rc=$?
    printf '%s pi05-%s-strict-load exit=%s\n' "$(date --iso-8601=seconds)" "$arm" "$rc" >> "$r/run-status.txt"
done


set -eu
r=$1
base=${r%/*}/20261128-v1
export CUDA_VISIBLE_DEVICES=0
mkdir "$r/native/source"
ln -s "$base/source/pi05_native.py" "$r/native/source/pi05_native.py"
for arm in A B; do
    rc=0
    bash "$base/source/pi05_native.sh" "$HOME/Code" "$r/native" "$arm" "$arm-retry" denoise || rc=$?
    printf '%s pi05-%s-retry exit=%s\n' "$(date --iso-8601=seconds)" "$arm" "$rc" >> "$r/run-status.txt"
done

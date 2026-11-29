#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
cuda=${CUDA_HOME:-/usr/local/cuda}
out="$root/flash_rt/libflashrt_slice_sm120.so"
work=$(mktemp -d "$root/flash_rt/.build-slice.XXXXXXXX")
inspector=${CUOBJDUMP:-$cuda/bin/cuobjdump}
trap 'rm -rf "$work"' EXIT
host_flags=()
if test -n "${CUDAHOSTCXX:-}"; then host_flags=(-ccbin "$CUDAHOSTCXX"); fi
"$cuda/bin/nvcc" "${host_flags[@]}" -std=c++17 -O3 -Xcompiler=-fPIC -Xptxas=-v --shared -gencode=arch=compute_120,code=sm_120 \
    "$root/csrc/gemm/slice_aware_sm120.cu" -o "$work/kernel.so"
(cd "$work"; "$inspector" -xelf all kernel.so)
shopt -s nullglob
bins=()
for bin in "$work"/*.cubin; do
    if "$inspector" --dump-elf-symbols "$bin" |grep -q 'slice_mma_sm120'; then bins+=("$bin"); fi
done
test "${#bins[@]}" = 1
mv "${bins[0]}" "${out%.so}.cubin"
mv "$work/kernel.so" "$out"
sha256sum "$out" "${out%.so}.cubin"

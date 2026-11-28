#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
a16="$here/.."
vendor="$a16/vendor/flashrt"
out=${1:?usage: build.sh NEW_OUTPUT_DIR}
mkdir "$out"
out=$(cd -- "$out" && pwd -P)
: "${CUDA_HOME:?Set CUDA_HOME to the CUDA 12.8 Toolkit}"
export CUOBJDUMP=${CUOBJDUMP:-$CUDA_HOME/bin/cuobjdump}
if [[ ! -x "$CUOBJDUMP" ]]; then
    printf 'Set CUOBJDUMP to the CUDA 12.8 cuobjdump executable.\n' >&2
    exit 2
fi
arch=$(uname -m)
if [[ "$arch" != x86_64 ]]; then
    printf 'The packaged original A16 full-policy build targets Linux x86_64 and SM120.\n' >&2
    exit 2
fi
bash "$vendor/scripts/build_slice_sm120.sh"
bash "$vendor/scripts/build_fragment_sm120.sh"
for file in libflashrt_slice_sm120.so libflashrt_slice_sm120.cubin libflashrt_fragment_sm120.so; do
    cp "$vendor/flash_rt/$file" "$out/$file"
done
python "$a16/rebuild_fragments.py" --full --out "$out/fragments"
study=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["study"])' "$here/layout.json")
host_flags=()
if [[ -n "${CUDAHOSTCXX:-}" ]]; then host_flags=(-ccbin "$CUDAHOSTCXX"); fi
"$CUDA_HOME/bin/nvcc" "${host_flags[@]}" -O3 -arch=sm_120 -shared -Xcompiler=-fPIC \
    "$here/runtime/$study/port-src/csrc/kernels/slice_policy.cu" -o "$out/libflashrt_slice_policy.so"

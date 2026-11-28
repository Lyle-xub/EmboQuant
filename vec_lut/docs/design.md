# GPU Vec-LUT design

## Contract and representation

`X[N,K]` is contiguous FP32. `W[M,K]` contains int8 -1/0/+1.
`P[G,M]`, G=ceil(K/g), is contiguous uint8:
`P[t,m] = sum((W[m,t*g+j]+1)*3**j)`, g=3/4/5.
Missing weights are zero (digit **1**) and missing activations are zero.
The all-zero code is `(3**g-1)/2`, not byte zero. Example `[-1,0,1,1,-1]`
encodes as 75. Optional `alpha[M]` multiplies each output once, after accumulation.
All API outputs are contiguous FP32 `[N,M]`, except explicitly named raw layout APIs.
Training/autograd, per-group scale, GGUF compatibility and quantization training
are outside this operator's contract.

## Backends and safety

P1–P3 support a PyTorch CUDAExtension (`bindings.cpp`/`launchers.cu`) and the same
device source through NVRTC. `GPU_VEC_LUT_BACKEND=extension|nvrtc|auto` controls
those stages; auto prefers a successfully imported extension. P4's compile-time
tile experiments intentionally use NVRTC. AOT build must be tested on a machine
with nvcc and a compatible host compiler; NVRTC execution does not validate pybind.

Python and C++ validate metadata before launching. C++ uses CUDAGuard, current
Torch CUDA stream, and launch error checks. NVRTC uses a device guard and current
Torch stream handle, and checks every driver status. No synchronization occurs
inside inference. Pack and explicit `packed.validate()` may synchronize for value
validation. Treat packed storage as immutable; arbitrary external serialized
bytes must be explicitly validated. Kernels also guard index ranges and produce
NaN for invalid mutation rather than dereferencing outside a table.

## Implementations

| Variant | Input/output compute layout | Computation |
|---|---|---|
| torch_fp32_gemm | NK / NM | Cached expanded FP32 weights, TF32 disabled |
| direct_naive | NK / NM | One output/thread, decode packed bytes, add/subtract |
| direct_tiled | NK / NM | 128 channels × 4 tokens, reuse decoded byte, adjacent packed loads |
| global_lut | NK / NM | Build `[G,Q,N]`, then look up; capacity limit before allocation |
| fused_v1 | KN / MN | Shared `[Q,32]`, 4 warps, M_tile=16 |
| fused_tiled | KN / MN | Compile-time tile and cached group activation registers |
| fused_s2 | KN / MN | Two group tables per barrier pair |
| fused_topo | KN / MN | In-place base-3 partial-sum expansion |
| fused_staged | NK / NM | Coalesced feature segments staged in shared, no standalone transpose |
| fused_fp16lut | KN / MN | FP16 storage only; FP32 X, accumulation and output |

`fused` aliases the stable `fused_v1`; there is no unmeasured automatic dispatcher.
`FusedConfig` independently controls N_tile, M_tile, groups/tile, builder, layout,
and table dtype. Supported N_tile=8/16/32/64 and M_tile=4/8/16/32/64/128.

## Synchronization and ownership

For N_tile=32, warp lanes are consecutive tokens. Generalized variants use
`token=threadIdx.x % N_tile`, and outputs `linear=threadIdx.x+r*128`.
Each output has exactly one owner. Invalid N/M lanes remain in all barriers.
Enumeration builds the whole S-table set, synchronizes, reads all assigned
outputs, then synchronizes before reuse. No atomics are needed.

Topology maintains an existing slice of width w. It writes the digit-1 and
digit-2 slices using the old slice, synchronizes, changes the original slice to
digit-0 (subtract X), and synchronizes again. Thus no in-place source value is
overwritten before all consumers finish. It performs about `1+2*g+1` barriers
per S-group batch, versus 2 for enumeration. Fewer arithmetic operations can
still lose to synchronization; the benchmark decides.

FP32 shared bytes are `S*3**g*N_tile*4`; FP16 uses half this, and row staging adds
`S*g*N_tile*4`. Hardware limits are checked; >48 KiB uses CUDA opt-in. Topology
currently rejects FP16 intermediate storage, so half-table error is isolated.

## Costs and interpretation

Each `(token tile, output tile)` CTA rebuilds its own tables. Enlarging M_tile
reduces duplicate builds but increases accumulators and can reduce SM coverage.
S=2 halves barrier-pair frequency, increases shared memory, and may reduce
resident blocks. Global LUT represents the explicit cross-CTA reuse branch:
it avoids duplicate builds but spends global storage/bandwidth and another launch.

Kernel-only fused timing assumes XT already exists and returns YT. End-to-end
timing includes XT and YT conversions, but not one-time weight packing.
Phase medians are measured independently and are **not additive**. Event
launch-included intervals can include host launch gaps; matched CUDA Graph
replay timings are provided separately. CUDA Graphs are captured after warmup.

FP32 tolerance is rtol=atol=1e-3, with exact small-integer tests. FP16 LUT
experiments use separately documented tolerances and retain max_abs/max_rel/RMSE.
The original FP32 activation/weight arithmetic never silently changes precision.

## Reference provenance

- [Vec-LUT paper](https://arxiv.org/html/2512.06443): conceptual vector table layout
  and partial-sum reuse; this package is an independent GPU adaptation.
- [CUDA SIMT programming guide](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html):
  synchronization and memory programming model.
- [PyTorch C++ extensions](https://docs.pytorch.org/docs/stable/cpp_extension.html):
  standard CUDAExtension build entry point.

No CPU paper speedup is claimed as a GPU measurement.

## Version 0.2: factorized shared tables and Split-K

In version 0.2, the default `fused` selected `fused_fast`; the earlier discussion of XT/YT
layouts applies to explicit `fused_v1` / P4 variants. V2 reads X[N,K] and writes
Y[N,M] directly. All storage/arithmetic remains FP32.

For a=floor(g/2), the original byte i decomposes into i%3^a and i/3^a.
Tables A[3^a] and B[3^(g-a)] store the contributions of disjoint K positions;
A+B is the group contribution. This reduces table rows from 27/81/243 to
12/18/36 without changing packed bytes. FP32 addition order changes, so
equivalence is tolerance based for real inputs and exact for the bounded integer
tests. Zero tail activations keep all padded trits neutral.

A CTA builds SG groups, synchronizes, reads the tables for multiple outputs,
then synchronizes before reuse. Cooperative construction uses a whole warp,
loads g adjacent activations, broadcasts with shuffle, and writes two shared
tables. All lanes in a participating warp execute each shuffle; every CTA
thread reaches the block barriers, including N/M/K tails.

Split-K partitions groups into contiguous chunks. The first kernel writes
FP32 partial[splits,N,M]; a second kernel sums splits in fixed order and applies
alpha once. There are no atomics or hidden host synchronizations. With one split,
the first kernel writes the final result directly. The CUDA current stream and
device guard are used by both launches.

`V2Config` exposes each experimental choice. The default is a fixed heuristic
from this GPU's recorded scans, not an online search or best-result oracle.
Large tiles, S=16 and coalesced channel mapping are not universally beneficial;
rejected/slow configurations remain in the measurements.

V2 `kernel_only` includes partial computation **and reduction**, and is
equivalent to its end-to-end CUDA work because there are no layout copies.
Partial workspace and extra launch are counted. Direct uses the identical packed
bytes and independently tuned split/token parameters, with no lookup table.

## Version 0.3: index reuse and vector memory instructions

`fused_reuse` changes group/channel/token loop ordering: each packed byte is
loaded and decoded once and reused by the token accumulators. The mathematical
table decomposition is unchanged.

`fused_vector` stores shared `[SG,QA+QB,NT]`, where NT is divisible by four.
An aligned float4 load reads four token values. It still computes every sum in
FP32; vectorization is an access width, not reduced precision.

`fused_word` assigns four adjacent channels to a thread (MT=512, 128 threads).
It reads four existing adjacent uint8 indices as uint32, extracts each byte and
reuses its two subtable indices for four tokens. A float4 output store covers four
adjacent channels. P address alignment and M divisibility are checked in-device;
scalar loads/stores handle tails and nonzero unaligned storage offsets. The
alpha pointer need not be float4 aligned. No new packing or transpose is required.

Every CTA thread still participates in both barriers, including N/M tails;
builder entries for padded N/K are initialized to zero. Subtable addresses for
invalid external codes are clamped before reading and output NaN. Valid packed
objects retain the original mathematical contract.

Final large-N heuristic: NT=4, MT=512, SG=1, split=16 (clamped to G), and
cooperative builder only for g=5. Default selection is restricted to N>=32,
M>=512, K>=512, g in {4,5}; other cases retain V2. `fused_fast` explicitly retains
the V2 implementation. New kernels and reduction are both included in e2e and
kernel-only timings, and partial workspace is included in memory measurements.

## Version 0.4: shared cross-CTA tables and 16-token reuse

`fused_n128` accepts V4Config; default dispatch is N=128, M/K>=2048, g=4/5.
Other cases retain the V3 dispatcher, frozen as `fused_auto_v3` for regressions.
The selected configuration is NT=16, MT=256, two output channels per thread,
128 threads, eight K splits; SG=4 for g=4 and SG=2 for g=5.

Build `[G,ceil(N/NT),NT/4,QA+QB,4]` once per inference in global FP32 memory.
Each warp cooperatively reads activations and generates a float4 at each row,
sharing the ternary decoding across four tokens. The table is never cached
across inputs. The last N/K tile is zero-filled. In CUDA Graphs, the builder is
captured and runs again on replay. A configurable 256 MiB allocation cap and
32-bit scalar-index limit are checked before allocation.

Within each vector block, the row stride remains four regardless of NT.
This avoids the old layout's shrinking set of reachable bank bases as NT grows;
the actual bank-conflict counts are unavailable, so only layout arithmetic and
measured ablations support the performance interpretation. Packed bytes are
decoded once for 16 tokens. MT decreases from 512 to 256, making reuse of the
global table essential: shared staging still occurs in each of 16 M CTAs.

Two 4,608-byte shared buffers alternate. `cp.async` prefetches the next SG chunk
while the current chunk is looked up. At the next iteration, wait_group 0 and
a block barrier ensure both the arriving data and previous readers are done
before a buffer is reused. Out-of-range SG groups use zero-filled copies from
a valid source address. All threads participate, including output tails.
SM80+ is required for the async option; the explicit new API uses synchronous
staging on earlier devices. Their performance has not been measured.

All arithmetic, LUT storage, accumulators, partials, scale and outputs are FP32.
The original packed `[G,M]` is unchanged; Direct uses the exact same object.
There is no Tensor Core/TF32 path, no GEMM substitution and no inference-time
autotuning. Both e2e and kernel-only include build + lookup + reduction.
Workspace includes the global LUT plus the eight partial outputs: 25.00 MiB
(g=4) and 30.41 MiB (g=5) at the primary shape.

Experimental switches retain two-dimensional lane mapping, half-table symmetry,
shared replication, and synchronous or local construction. `register_lut.py`
retains the rejected warp-register alternative. They are not silently selected.

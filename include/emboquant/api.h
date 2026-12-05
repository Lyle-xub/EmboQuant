#ifndef EMBOQUANT_API_H
#define EMBOQUANT_API_H

#include <stdint.h>
#include "runtime_api.h"

#ifdef __cplusplus
extern "C" {
#endif

// MsGemm/MsProducer descriptors are host objects copied at enqueue. Their
// pointer fields and all pack buffers are device addresses on the current GPU.
// Matrices are contiguous. Each call enqueues work on stream and returns
// a cudaError_t as an int; retain all buffers through the last replay.
// Use the natural alignment of each type, with additional minima of 16 B
// for GEMM planes/packed FP4, 16 B for fragment FP8 (4 B for row FP8),
// 4 B for SFA, 2 B for producer FP4 and 8 B for producer workspace.
// Order dependencies across streams with CUDA events before consuming data.
uint32_t ms_abi_version(void);
const char *ms_error_string(int code);

// dtype: 0 = float32, 1 = float16, 2 = bfloat16. Source [rows,k] starts
// at logical row 'first'. A last chunk also initializes padded tail rows.
// An optional zero-initialized device status receives bit 0 for nonfinite input
// and bit 1 for an affine offset outside finite FP16 range, over all chunks.
int ms_pack(const void *src, void *planes, void *scales, void *neg_sz,
            void *palette, int32_t *status, int n, int k, int first, int rows, int dtype,
            void *stream);
// Set the QG128 range multiplier explicitly. Use 1 for the full group range.
int ms_pack_with_clip(const void *src, void *planes, void *scales, void *neg_sz,
                      void *palette, int32_t *status, int n, int k, int first, int rows, int dtype,
                      float clip, void *stream);
// Apply an optional signed normalized block Walsh-Hadamard transform (`hadamard_block` in {0, 16, 32, 128})
// along input axis K before packing into the single QG128 progressive slice bank.
int ms_pack_transformed(const void *src, void *planes, void *scales, void *neg_sz,
                        void *palette, int32_t *status, int n, int k, int first, int rows, int dtype,
                        float clip, int hadamard_block, void *stream);

// planes: [4,ceil(n/8),ceil(k/128),256] uint8, low digit first in byte.
// scales, neg_sz: [Npad,Kgroups] float16; palette: [Npad,Kgroups,3]
// bytes = packed E2M1 digits 0/1, digits 2/3, UE4M3 dequant scale.
// A FP4 [m,Kpad/2] bytes; row_scale [m] float32. FP8 layout 0 is row-major
// [m,Kpad]. Layout 1 is [ceil(m/16),Kpad/32,32,16] bytes, with a 16-byte
// A fragment per MMA lane (four consecutive .b32 registers). Within each
// K32 fragment the low/high K register contains the four even/odd elements
// of one logical K8 chunk, respectively. Layout 1 uses
// float32 fp8_group_sums[m,Kpad/128], summed in the unscaled E4M3 domain.
// FP8 layout 2 uses signed INT8 quanta with scale = row_amax/127 for Humming IMMA.
// Layout 3 is row-major signed INT8 for UMMA. Layout 4 uses a transposed
// K16 and MMA fragment order for INT8. Layout 5 uses the same K16 transpose
// in a row-major INT8 buffer for UMMA. Optional fp4_group_sums stores
// per-QG128 sums of the actual block-scaled E2M1 activation.
// SFA is CUTLASS interleaved 128 rows x 4 scale columns, block size 16.
// Bias [n], residual [m,n], output [m,n] are BF16; bias/residual may be null.
// The skinny workspace must be zeroed once before the first launch and sized
// by ms_skinny_workspace. Engines 56, 59, 61 and 62 use 16-byte aligned, uninitialized
// partial-output buffers sized by ms_stream_k_workspace. Each concurrent
// stream needs its own workspace.
// Engine IDs: 0 auto, 1 skinny, 2 UMMA, 3 Humming WS, 4 TMA UMMA,
// 5 Humming UMMA, 6 persistent NVFP4, 7 centered NVFP4, 8 row-scaled
// INT8 UMMA, 9 centered MXFP8, 10 INT8 quad IMMA, 11 persistent INT8,
// 12 register-fed centered NVFP4 with a residual term for W4..W8,
// 13 split-K quad IMMA, 14 split-K Humming IMMA, 15 wide register-fed
// NVFP4, 16 single-panel register-fed NVFP4, 17 transposed quad IMMA
// (1 <= M <= 64, N divisible by 16, CTA group 1), including partial K groups.
// Common action rows have fixed warp and K-group schedules.
// 18 centered NVFP4 with direct TMA staging of active bit planes (CTA groups 1 and 2).
// 19 NVFP4 with independent weight/activation TMA producers;
// 20 direct vector stores (M >= 64 and K <= 1152, either CTA group);
// 21 persistent K256 NVFP4, 22 paired token panels (CTA group 2);
// 23 wide transposed INT8 action tiles (1 <= M <= 64, N divisible by 32);
// 25 full-K NVFP4 (9 groups); 26 persistent E0M3. The persistent register
// schedules 21/22 use up to 32 even groups. 26 also pages 34..128 even groups on two SMs.
// 27 persistent token-major NVFP4, 28 its E0M3 variant, 29 its single-panel
// group-2 schedule, 30 clustered 1-SM multicast. These require M=149/287/512,
// K=2048/4096, N divisible by 8, and TMA-aligned (16-byte) operand pointers.
// Group 1 is supported only by 27/28 with M=287.
// 31 streaming E0M3, 32 its single-panel schedule (M>=64, K<=1152).
// 31 supports longer K on either CTA group with M >= 64 and N divisible by 8.
// 33 batches SigLIP loads (M>=64, nine QG128 groups).
// 34 persistent token-major panel ring, 35 persistent weight-major asynchronous
// decode (M149/K2048 or M287/K4096, N divisible by 8), 36 clustered SigLIP
// split decode (M256/512, K1152, N divisible by 128, one-SM MMA), and
// 37 persistent clustered split decode (group 2 launch, one-SM MMA).
// 38 overlaps SigLIP correction and panel stores, with the same shape limits as 36.
// 39 uses a K128 stage in the group-2 panel ring (M512/K2048).
// 40 prefetches active planes for 35, 41 uses a deeper raw-plane fetch in 34,
// and 42 overlaps the first SigLIP group with one TMA per active plane.
// 43 uses 256+32 token panels for M287/K4096, 44 uses a 208-channel tile
// for M149/512 K2048, 45 keeps the M149/K2048 activation tile on chip.
// 46 transposes the final 32-token MMA on M287/K4096 and group-1 M149/K2048.
// 47 prefetches SigLIP plane stripes in registers, with the shape limits of 36.
// 48 streams active planes into a group-2 panel ring. 49 uses one 128-token
// panel at M256 (group 1) and paired panels at M512 (group 2) for SigLIP.
// 50 drains M149/287 panels through a transposed TMA epilogue (group 2).
// 51 and 52 rotate the first physical K tile across workers in 40 and 48.
// 53 uses register lookahead in the panels of 49. 54 primes the first two
// active weight chunks during startup on the one- or two-SM SigLIP schedule.
// 55 increases raw-plane lookahead for M149/K2048. 56 splits the tail wave
// of M287/N4096/K4096 over K. 57 uses two 208-column accumulators for
// M512/K2048. All three require CTA group 2 and N divisible by 8.
// 58 increases the operand-stage depth of group-2 SigLIP engine 54.
// 59 balances the 56 tail across ten clusters using fourteen BF16 partials.
// 60 fetches the first SigLIP K group into registers before cluster synchronization.
// 61 splits the exact 256-channel token-major tiles on M287/N4096/K4096 over K (group 2).
// 62 splits the last eight tiles of M149/N12288/K2048 over K (group 2).
// 63 overlaps metadata loads with TMEM allocation (M256/K1152, N divisible by 128, group 1).
// 64 supports M256/512, K1152, N divisible by 128 and group 1. It consumes BF16 sums
// from the 16-byte aligned output of ms_produce_siglip.
// 65 stages all sixteen activation-scale groups for the narrow W2/W4 path
// at M512/N6144/K2048, group 2. 66 is paged K256 E0M3; 67 is scale-lifted streaming E0M3.
// activation selects 0=identity, 1=GELU, 2=SiLU, 4=tanh GELU. Accurate TC and
// transposed QUAD also accept 3 to round the branch to BF16 before residual add.
enum { MS_EPILOGUE_BF16_RESIDUAL = 3, MS_EPILOGUE_GELU_TANH = 4 };
typedef struct {
    const void *fp8, *row_scale, *fp4, *sfa;
    const void *planes, *scales, *neg_sz, *palette;
    const int32_t *route;
    const void *bias, *residual;
    void *out, *workspace;
    uint64_t workspace_bytes;
    int32_t m, n, k, engine, cta_group, activation;
    const void *fp8_group_sums;
    int32_t fp8_layout;
    int32_t plane_rows;
    const float *fp4_group_sums;
} MsGemm;

uint64_t ms_skinny_workspace(int m, int n, int k);
uint64_t ms_stream_k_workspace(int m, int n, int k, int engine);
int ms_gemm(const MsGemm *args, void *stream);
int ms_gemm_round_residual(const MsGemm *args, void *stream);

// Inputs are BF16. Per-feature weight/bias [k]. AdaLN shift, modulation
// scale and gate have mod_rows=1 or m rows. Gated activations use aux [m,k].
// Workspace must be zeroed once, sized by ms_producer_workspace(m), and
// private to each concurrently executing producer.
// mode: identity, RMSNorm, LayerNorm, AdaLN, GeGLU, SwiGLU, GELU,
//       tanh GeGLU, tanh GELU, SiLU, interleaved SwiGLU, interleaved tanh GeGLU (0..11).
typedef struct {
    const void *x, *aux, *weight, *bias, *shift, *mod_scale, *gate;
    void *fp8, *row_scale, *fp4, *sfa, *value_out, *gate_out;
    const float *thresholds;
    const int32_t *forced_bits;  // Positive width forces it. Negative width sets a floor.
    int32_t *route;
    void *workspace;
    int32_t m, k, mode, mod_rows;
    float eps;
    void *fp8_group_sums;
    int32_t fp8_layout;
    // BF16 source row strides in elements. Zero denotes a contiguous row.
    int64_t x_stride, aux_stride;
    int32_t min_bits;
    int32_t hadamard_block;
    // ms_produce: optional FP32 [m,Kpad/128] sums of dequantized E2M1 * UE4M3 values.
    // ms_produce_siglip: this slot holds a 16-byte aligned BF16 [m,16] output.
    float *fp4_group_sums;
    const float *crest_weight;
} MsProducer;

// Gate/up bank order is [64 gate,64 up] for each physical 128-row stripe.
// The token-major E0M3 epilogue writes a full QG128 per CTA row. The router
// workspace contains float2 summaries and one 32-bit arrival counter. Engine 76
// uses 2 * ceil(m/256) * (n/256) summaries, engine 77 uses 2 * min(10,n/256).
int ms_gate_up(const MsGemm *g, const MsProducer *output, void *stream);

uint64_t ms_producer_workspace(int m);
int ms_produce(const MsProducer *args, void *stream);
// For M=256 or 512 and K=1152. Writes BF16 sums at [r, group ^ ((r & 4) * 2)]
// and fills the seven padded groups with zero on every invocation.
int ms_produce_siglip(const MsProducer *args, void *stream);
// Model A4 producer: norms use an m-summary workspace; pointwise inputs need
// ms_producer_workspace(m * ceil(k/2048)). Packed sums use the SigLIP layout.
int ms_produce_model_fp4(const MsProducer *args, int packed_sums, void *stream);
// Persistent register-resident BF16-to-A4 or packed-A8 model producers.
// The workspace holds one summary per scheduled CTA (20, 40, or 60,
// capped at m). M50 packed-A8 expert projections use 50 summaries.
int ms_produce_model_rows(const MsProducer *args, int packed_sums, void *stream);
// Inference may bypass the score workspace when a positive route is forced.
int ms_produce_model_rows_inference(const MsProducer *args, int packed_sums, void *stream);

#ifdef __cplusplus
}
#endif
#endif

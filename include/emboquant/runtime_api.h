#ifndef EMBOQUANT_RUNTIME_API_H
#define EMBOQUANT_RUNTIME_API_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
    const void *q, *k, *v;
    void *out;
    float *lse;
    void *workspace;
    size_t workspace_bytes;
    int batch, sq, sk, hq, hk, dim, dtype, causal;
    int q_stride, k_stride, q_batch_stride, k_batch_stride, device, sms;
} MsAttention;
// LIBERO RGB uint8 [2,256,256,3] -> Qwen merged BF16 [512,1536].
int ms_groot_pixels(const void *pixels, void *out, void *stream);
// SmolVLA fixed LIBERO shapes. All tensors are contiguous.
int ms_smolvla_patch(const void *pixels, const void *weight, const void *bias,
                     const void *position, void *out, void *stream);
// [2,256,256,3] uint8 to [2,512,512,3] BF16, both physically NHWC.
int ms_smolvla_resize_channels_last(const void *pixels, void *out, void *stream);
int ms_smolvla_vision_shuffle(const void *x, const void *weight, const void *bias,
                              void *out, void *stream);
int ms_smolvla_action_euler(const void *x, const void *norm, const void *weight,
                            const void *bias, const void *sample, void *out, void *stream);
int ms_smolvla_action_embed(const void *sample, const void *weight, const void *bias,
                            const void *time, void *out, void *stream);
// A non-null workspace_size queries the required allocation before graph capture.
// The SM110a BF16 schedule (dtype=2) accepts a null lse for output-only attention.
int ms_fmha(const MsAttention *args, size_t *workspace_size, void *stream);
int ms_rope_kv(const void *q, const void *k, const void *v, const void *cos, const void *sin,
               void *qout, void *kc, void *vc, int rows, int qh, int kh, int dim, int offset,
               int capacity, int interleaved, int qrs, int krs, int vrs, int ors, void *stream);
int ms_tail_rope_attention(const void *q, const void *k, const void *v, const void *cos,
                           const void *sin, const int64_t *query_pos, void *out, int rows, int qh,
                           int kh, int dim, int qrs, int krs, int vrs, void *stream);
// SmolVLA packed BF16 GQA. Modes 0/1 append prefix/suffix K,V. Mode 2 reads
// the projected prefix cache and accepts null K,V inputs.
int ms_smolvla_attention(const void *q, const void *k, const void *v, const float *cos,
                         const float *sin, const void *valid, void *kc, void *vc, void *out,
                         int mode, int qrs, int krs, int vrs, void *stream);
int ms_smolvla_prefix_rope(const void *q, const void *k, const void *v, const float *cos,
                          const float *sin, void *kc, void *vc, void *out, int qrs, int krs,
                          int vrs, void *stream);
// Also write expanded K,V as contiguous [15, 177, 64] BF16 inputs for masked SDPA.
int ms_smolvla_prefix_rope_expand(const void *q, const void *k, const void *v, const float *cos,
                                 const float *sin, void *kc, void *vc, void *out,
                                 void *expanded_k, void *expanded_v, int qrs, int krs, int vrs,
                                 void *stream);
int ms_resize_normalize(const void *pixels, void *out, int views, int h, int w, int oh, int ow,
                        int bicubic, void *stream);
int ms_reuse_store(const void *x, const void *gate, const void *branch, void *out, void *cache,
                   float *scale, int m, int d, int gate_rows, void *stream);
int ms_reuse_gated_residual(const void *x, const void *ga, const void *gb, const void *ba,
                            const void *bb, const float *sa, const float *sb, void *out, int m,
                            int d, int ga_rows, int gb_rows, void *stream);
int ms_capture_id(void *stream, uint64_t *id);
int ms_flat_graph_nodes(void *graph, size_t *count);
int ms_graph_topology(void *graph, size_t *count, size_t *forks, size_t *joins);
int ms_cogact_pixels(const void *in, const int *coeffs, void *dino, void *siglip, void *stream);
int ms_qwen_qk_rope(const void *q, const void *k, const void *v, const void *qw,
                    const void *kw, const void *cos, const void *sin, void *out, void *kc,
                    void *vc, int rows, int qrs, int krs, int vrs, void *stream);
int ms_cogact_ddim(const void *eps, const float *sample, float *out, float inv,
                   float inv_minus_one, float sqrt_prev, float sigma_prev, void *stream);
int ms_bf16_scaled_residual(const void *x, const void *branch, const void *gamma,
                            void *out, int rows, int width, void *stream);
int ms_l2_setup(size_t requested, size_t *reserved, size_t *window_max);
int ms_l2_mark(void *stream, void **node);
int ms_l2_set_nodes(void *stream, void *mark, void *base, size_t bytes, float ratio);
#ifdef __cplusplus
}
#endif
#endif

/* nc_model.h -- weight loader and forward primitives for NemoChonk-Nano
 * (Mistral Large 5 hybrid: GDP linear attention + DSA sparse attention,
 * three-stream wide residual, 512 MXFP4 routed experts, Pixtral vision).
 *
 * Storage stays quantized: the four consolidated shards are mmap'd through
 * cwick_safetensors and never expanded in RAM.  Attention / vision / GDP
 * weights are released as BF16 and used directly.  Routed experts are MXFP4
 * (U8 packed nibbles + U8 E8M0 scales, 32 values per scale) and are
 * dequantized one row at a time to a caller scratch buffer at compute time.
 */
#ifndef CWICK_NC_MODEL_H
#define CWICK_NC_MODEL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "cwick.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct nc_model {
    cwick_safetensors saf;
    cwick_model_spec spec;
    char root[1024];
    bool opened;
    uint64_t resident_bytes;
    /* Optional page-aligned BF16 copies of the GEMM-eligible decoder weights,
     * indexed by tensor index (NULL where not repacked). Populated by
     * nc_model_repack_aligned() so the zero-copy Metal MMA can bind them (the
     * consolidated shards pack many tensors at only 2-byte alignment). */
    void **aligned;
    uint64_t aligned_bytes;
} nc_model;

/* Open all consolidated shards, validate the geometry against the weight
 * table, and report the byte size that will be held resident. */
int nc_model_open(nc_model *m, const char *root, const cwick_model_spec *spec,
                  cwick_error *err);
void nc_model_close(nc_model *m);

/* Copy the GEMM-eligible BF16 decoder weights into page-aligned buffers and
 * register them as resident GPU views. Returns the bytes added (0 if nothing
 * qualified or Metal is off). Call only under an explicit `--backend metal`:
 * it costs ~6.3 GiB of extra resident memory. */
uint64_t nc_model_repack_aligned(nc_model *m);

/* Look up a raw tensor by its on-disk name (borrowed, valid until close). */
const cwick_st_tensor *nc_weight(const nc_model *m, const char *name);

/* ---- dequantization primitives (pure C; reuse the validated DS LUTs) ---- */

/* BF16 row -> f32. */
void nc_bf16_row(const uint16_t *src, float *dst, int64_t n);
/* FP8 E4M3 row -> f32 (with the paired F32 scale_inv applied when given). */
void nc_fp8_row(const uint8_t *src, const float *scale_inv, float *dst, int64_t n);
/* MXFP4 (packed E2M1 nibbles + E8M0 scale, one scale per 32 values) -> f32.
 * `n` is the number of logical values; `packed` has n/2 bytes, `scale` has
 * ceil(n/32) bytes. */
void nc_mxfp4_row(const uint8_t *packed, const uint8_t *scale, float *dst,
                  int64_t n);

/* MXFP8: activations are quantized per 32 values with an E8M0 exponent;
 * weights ship as BF16 plus a paired F32 power-of-two scale and are converted
 * on the fly to E4M3 with the same block grid. Scalar helpers return
 * dequantized f32 values so the matvec stays a plain f32 dot product. */
void nc_mxfp8_quant_act(const float *x, uint8_t *codes, uint8_t *exponents,
                        int64_t n);
void nc_mxfp8_dequant_act(const uint8_t *codes, const uint8_t *exponents,
                          float *dst, int64_t n);
void nc_mxfp8_dequant_row(const uint16_t *w, const float *wscale, float *dst,
                          int64_t n);

/* ---- forward primitives ---- */

/* Round a float to the BF16 grid the checkpoint linears operate on. */
float nc_bf(float v);
void nc_bf_vec(float *x, int64_t n);
/* RMSNorm: out = x / sqrt(mean(x^2) + eps) * weight. */
void nc_rmsnorm(const float *x, const uint16_t *w, float *out, int64_t n,
                float eps);
/* Dot product of a BF16 weight row with an f32 activation vector. */
float nc_bf16_dot(const uint16_t *w, const float *x, int64_t n);
/* y = W x for a BF16 matrix W[rows][cols] (row-major), x[cols]. The normal
 * entry point rounds each output to BF16 like the checkpoint's linears; the
 * `_f32` variant keeps the accumulator for F32-only projections (routing). */
void nc_bf16_matvec(const uint16_t *w, const float *x, float *y,
                    int64_t rows, int64_t cols);
void nc_bf16_matvec_f32(const uint16_t *w, const float *x, float *y,
                        int64_t rows, int64_t cols);

/* k-row GEMV: y[j][r] = W[r] . x[j] for j in [0,k). Each output element is
 * accumulated in the SAME scalar f32 order as nc_bf16_dot (c = 0..cols-1), so
 * it is bit-identical to k separate scalar matvecs while reading each weight
 * row once (the amortisation speculative verify needs). */
void nc_bf16_set_scalar(int on);
int  nc_bf16_scalar_mode(void);

void nc_bf16_matvec_k(const uint16_t *w, const float *const *xs,
                      float *const *ys, int64_t k, int64_t rows, int64_t cols);

/* Wide-residual read: mix = sum_s sigmoid(read_logit[s]) * stream[s],
 * streams layout [num_residuals][hidden]. Returns the mixed vector. */
void nc_wide_read(const float *streams, const float *read_logit,
                  int64_t num_residuals, int64_t hidden, float *mix);
/* Wide-residual write: for each stream
 *   s = s * (1 - max_forget*sigmoid(-retention_logit[s]))
 *       + update * 2*sigmoid(write_logit[s]). */
void nc_wide_write(float *streams, const float *update,
                   const float *write_logit, const float *retention_logit,
                   int64_t num_residuals, int64_t hidden, float max_forget);

#ifdef __cplusplus
}
#endif
#endif /* CWICK_NC_MODEL_H */

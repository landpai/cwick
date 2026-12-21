/* nc_model.c -- see nc_model.h.  Pure C; no reference to any other engine's
 * private layout.  Dequantization reuses the validated scalar LUTs in ds.h. */
#include "nc_model.h"
#include "ds.h"
#include "util.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

static int g_gemv_scalar = 0;
void nc_bf16_set_scalar(int on) { g_gemv_scalar = on ? 1 : 0; }
int nc_bf16_scalar_mode(void) { return g_gemv_scalar; }

int nc_model_open(nc_model *m, const char *root, const cwick_model_spec *spec,
                  cwick_error *err) {
    memset(m, 0, sizeof(*m));
    cwick_status st = cwick_safetensors_open(root, &m->saf, err);
    if (st != CWICK_OK) return (int)st;
    if (root) snprintf(m->root, sizeof(m->root), "%s", root);
    m->spec = *spec;
    /* The spec owns these heap arrays; the model keeps its own copies so its
     * lifetime is independent of the caller's spec. */
    if (spec->layers) {
        m->spec.layers = cwick_xmalloc((size_t)spec->num_hidden_layers *
                                       sizeof(cwick_layer_kind));
        memcpy(m->spec.layers, spec->layers,
               (size_t)spec->num_hidden_layers * sizeof(cwick_layer_kind));
    }
    if (spec->mlp_dense) {
        m->spec.mlp_dense = cwick_xmalloc((size_t)spec->num_hidden_layers *
                                          sizeof(bool));
        memcpy(m->spec.mlp_dense, spec->mlp_dense,
               (size_t)spec->num_hidden_layers * sizeof(bool));
    }
    if (spec->layer_pattern) m->spec.layer_pattern = cwick_strdup(spec->layer_pattern);

    /* Fail closed on the tensors every forward touches, so a partial or
     * mislabeled checkpoint is rejected at load, not halfway through a turn. */
    const char *required[] = {
        "tok_embeddings.weight", "output.weight", "norm.weight",
        "layers.0.attention.wq.weight",
    };
    for (size_t i = 0; i < sizeof(required) / sizeof(required[0]); i++) {
        cwick_st_tensor t;
        cwick_error e;
        if (cwick_safetensors_get(&m->saf, required[i], &t, &e) != CWICK_OK) {
            cwick_error_set(err, CWICK_ERR_CONTRACT,
                            "NemoChonk checkpoint is missing %s", required[i]);
            nc_model_close(m);
            return CWICK_ERR_CONTRACT;
        }
    }
    m->resident_bytes = cwick_safetensors_total_bytes(&m->saf);
    m->opened = true;
    return 0;
}

void nc_model_close(nc_model *m) {
    if (!m) return;
    if (m->opened) cwick_safetensors_close(&m->saf);
    if (m->aligned) {
        for (size_t i = 0; i < m->saf.tensor_count; i++) free(m->aligned[i]);
        free(m->aligned);
    }
    free(m->spec.layers);
    free(m->spec.mlp_dense);
    free(m->spec.layer_pattern);
    memset(m, 0, sizeof(*m));
}

/* A decoder linear the Metal SIMD-matrix kernel can serve: BF16, rows % 64 == 0
 * and cols % 128 == 0 (the kernel's tile shape). Embeddings / lm_head are row
 * lookups or m=1 GEMVs and are not included; conv1d and norm vectors are not
 * GEMMs at all. */
static int nc_aligned_wanted(const char *name, int64_t rows, int64_t cols,
                             cwick_st_dtype dt) {
    if (dt != CWICK_ST_BF16) return 0;
    if (rows <= 0 || cols <= 0) return 0;
    if ((rows & 63) != 0 || (cols & 127) != 0) return 0;
    if (strncmp(name, "layers.", 7) != 0) return 0;
    if (!strstr(name, ".weight")) return 0;
    if (strstr(name, "conv1d") || strstr(name, "o_norm")) return 0;
    return 1;
}

uint64_t nc_model_repack_aligned(nc_model *m) {
    if (!m || !m->opened) return 0;
    cwick_safetensors *saf = &m->saf;
    if (!m->aligned) {
        m->aligned = (void **)calloc(saf->tensor_count, sizeof(void *));
        if (!m->aligned) return 0;
    }
    const size_t page = 4096;
    uint64_t added = 0;
    for (size_t i = 0; i < saf->tensor_count; i++) {
        cwick_st_tensor *t = &saf->tensors[i];
        if (m->aligned[i]) continue;
        if (!nc_aligned_wanted(t->name, t->rows, t->cols, t->dtype)) continue;
        size_t bytes = (size_t)t->rows * (size_t)t->cols * sizeof(uint16_t);
        size_t alloc = (bytes + page - 1) & ~(page - 1);
        void *p = NULL;
        if (posix_memalign(&p, page, alloc) != 0 || !p) continue;
        memcpy(p, t->data, bytes);
        m->aligned[i] = p;
        added += bytes;
        if (cwick_metal_explicit()) cwick_metal_adopt(p, alloc);
    }
    m->aligned_bytes = added;
    return added;
}

const cwick_st_tensor *nc_weight(const nc_model *m, const char *name) {
    if (!m || !m->opened) return NULL;
    cwick_safetensors *saf = (cwick_safetensors *)&m->saf;
    size_t lo = 0, hi = saf->tensor_count;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        int64_t idx = saf->order[mid];
        int c = strcmp(saf->tensors[idx].name, name);
        if (c == 0) {
            if (m->aligned && m->aligned[idx]) {
                /* Return a per-thread view whose data points at the aligned
                 * copy; every other field is the mapped tensor's. */
                static _Thread_local cwick_st_tensor view;
                view = saf->tensors[idx];
                view.data = m->aligned[idx];
                return &view;
            }
            return &saf->tensors[idx];
        }
        if (c < 0) lo = mid + 1;
        else hi = mid;
    }
    return NULL;
}

/* ---- dequantization ---- */

void nc_bf16_row(const uint16_t *src, float *dst, int64_t n) {
    for (int64_t i = 0; i < n; i++) dst[i] = cwick_bf16_to_f32(src[i]);
}

void nc_fp8_row(const uint8_t *src, const float *scale_inv, float *dst,
                int64_t n) {
    for (int64_t i = 0; i < n; i++) dst[i] = ds_e4m3_to_f32(src[i]);
    if (scale_inv) for (int64_t i = 0; i < n; i++) dst[i] *= scale_inv[i];
}

void nc_mxfp4_row(const uint8_t *packed, const uint8_t *scale, float *dst,
                  int64_t n) {
    /* ds_fp4_row expects the DS convention: one E8M0 scale per 32 values,
     * packed nibbles (low nibble first).  This is exactly the released MXFP4
     * layout (block_size_in = 32). */
    ds_fp4_row(packed, scale, n, dst);
}

/* ceil(log2(max/448)) expressed as an E8M0 byte, using the same bit test as
 * the fused read kernel: exp is the biased exponent of max/448 and any
 * non-power-of-two mantissa rounds the exponent up. */
static uint8_t nc_e8m0_from_amax(float amax) {
    union { float f; uint32_t u; } c;
    c.f = amax * (1.0f / 448.0f);
    uint32_t exp = (c.u >> 23) & 0xFFu;
    uint32_t mant = c.u & 0x7FFFFFu;
    uint32_t round_up = (mant != 0u) && (exp != 0u || mant > 0x400000u);
    uint32_t e = exp + round_up;
    return (uint8_t)(e > 254u ? 254u : e);
}

void nc_mxfp8_quant_act(const float *x, uint8_t *codes, uint8_t *exponents,
                        int64_t n) {
    for (int64_t base = 0; base < n; base += 32) {
        int64_t end = base + 32 < n ? base + 32 : n;
        float amax = 0.0f;
        for (int64_t j = base; j < end; j++) {
            /* The fused read writes the normed row in BF16 before quantizing. */
            float v = cwick_bf16_to_f32(cwick_f32_to_bf16(x[j]));
            float a = v < 0.0f ? -v : v;
            if (a > amax) amax = a;
        }
        uint8_t e = nc_e8m0_from_amax(amax);
        exponents[base / 32] = e;
        float scale = e ? ldexpf(1.0f, (int)e - 127) : 0.0f;
        for (int64_t j = base; j < end; j++) {
            float v = cwick_bf16_to_f32(cwick_f32_to_bf16(x[j]));
            if (scale != 0.0f) v /= scale;
            else v = 0.0f;
            if (v > 448.0f) v = 448.0f;
            if (v < -448.0f) v = -448.0f;
            codes[j] = ds_f32_to_e4m3(v);
        }
    }
}

void nc_mxfp8_dequant_act(const uint8_t *codes, const uint8_t *exponents,
                          float *dst, int64_t n) {
    for (int64_t base = 0; base < n; base += 32) {
        int64_t end = base + 32 < n ? base + 32 : n;
        uint8_t e = exponents[base / 32];
        float scale = e ? ldexpf(1.0f, (int)e - 127) : 0.0f;
        for (int64_t j = base; j < end; j++)
            dst[j] = ds_e4m3_to_f32(codes[j]) * scale;
    }
}

void nc_mxfp8_dequant_row(const uint16_t *w, const float *wscale, float *dst,
                          int64_t n) {
    for (int64_t base = 0; base < n; base += 32) {
        int64_t end = base + 32 < n ? base + 32 : n;
        float scale = wscale[base / 32];
        for (int64_t j = base; j < end; j++) {
            float v = cwick_bf16_to_f32(w[j]) / scale;
            if (v > 448.0f) v = 448.0f;
            if (v < -448.0f) v = -448.0f;
            dst[j] = ds_e4m3_to_f32(ds_f32_to_e4m3(v)) * scale;
        }
    }
}

/* ---- forward primitives ---- */

float nc_bf(float v) {
    return cwick_bf16_to_f32(cwick_f32_to_bf16(v));
}

#if defined(__aarch64__)
/* Vector twin of nc_bf: round-to-nearest-even to BF16 and back. For finite
 * normal values (all forward activations) this is bit-identical to nc_bf. */
static inline float32x4_t nc_bf_vec4(float32x4_t v) {
    uint32x4_t u = vreinterpretq_u32_f32(v);
    uint32x4_t lsb = vandq_u32(vshrq_n_u32(u, 16), vdupq_n_u32(1u));
    u = vaddq_u32(vaddq_u32(u, vdupq_n_u32(0x7fffu)), lsb);
    return vreinterpretq_f32_u32(vandq_u32(u, vdupq_n_u32(0xffff0000u)));
}
#endif

void nc_bf_vec(float *x, int64_t n) {
#if defined(__aarch64__)
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        float32x4_t a = nc_bf_vec4(vld1q_f32(x + i));
        float32x4_t b = nc_bf_vec4(vld1q_f32(x + i + 4));
        vst1q_f32(x + i, a);
        vst1q_f32(x + i + 4, b);
    }
    for (; i + 4 <= n; i += 4)
        vst1q_f32(x + i, nc_bf_vec4(vld1q_f32(x + i)));
    for (; i < n; i++) x[i] = nc_bf(x[i]);
#else
    for (int64_t i = 0; i < n; i++) x[i] = nc_bf(x[i]);
#endif
}

/* Sum of squares of (bf16-rounded) values, accumulated in double. */
static double nc_bf_sumsq(const float *x, int64_t n) {
    double ss = 0.0;
    int64_t i = 0;
#if defined(__aarch64__)
    float64x2_t s0 = vdupq_n_f64(0.0), s1 = vdupq_n_f64(0.0);
    for (; i + 4 <= n; i += 4) {
        float32x4_t v = nc_bf_vec4(vld1q_f32(x + i));
        float64x2_t d0 = vcvt_f64_f32(vget_low_f32(v));
        float64x2_t d1 = vcvt_f64_f32(vget_high_f32(v));
        s0 = vfmaq_f64(s0, d0, d0);
        s1 = vfmaq_f64(s1, d1, d1);
    }
    ss = vaddvq_f64(vaddq_f64(s0, s1));
#endif
    for (; i < n; i++) { float v = nc_bf(x[i]); ss += (double)v * v; }
    return ss;
}

void nc_rmsnorm(const float *x, const uint16_t *w, float *out, int64_t n,
                float eps) {
    double ss = nc_bf_sumsq(x, n);
    float inv = 1.0f / sqrtf((float)(ss / (double)n) + eps);
#if defined(__aarch64__)
    float32x4_t iv = vdupq_n_f32(inv);
    int64_t i = 0;
    if (!w) {
        for (; i + 4 <= n; i += 4) {
            float32x4_t v = nc_bf_vec4(vld1q_f32(x + i));
            vst1q_f32(out + i, nc_bf_vec4(vmulq_f32(v, iv)));
        }
        for (; i < n; i++) out[i] = nc_bf(nc_bf(x[i]) * inv);
        return;
    }
    for (; i + 4 <= n; i += 4) {
        float32x4_t v = nc_bf_vec4(vld1q_f32(x + i));
        uint16x4_t wl = vld1_u16(w + i);
        float32x4_t wf = vreinterpretq_f32_u32(vshll_n_u16(wl, 16));
        vst1q_f32(out + i, nc_bf_vec4(vmulq_f32(vmulq_f32(v, iv), wf)));
    }
    for (; i < n; i++)
        out[i] = nc_bf(nc_bf(x[i]) * inv * cwick_bf16_to_f32(w[i]));
#else
    if (!w) { for (int64_t i = 0; i < n; i++) out[i] = nc_bf(nc_bf(x[i]) * inv); return; }
    for (int64_t i = 0; i < n; i++)
        out[i] = nc_bf(nc_bf(x[i]) * inv * cwick_bf16_to_f32(w[i]));
#endif
}

float nc_bf16_dot(const uint16_t *w, const float *x, int64_t n) {
    float acc = 0.0f;
    for (int64_t i = 0; i < n; i++)
        /* Checkpoint linears take a BF16 activation; rounding here is
         * idempotent for vectors that already came out of a BF16 op. */
        acc += cwick_bf16_to_f32(w[i]) * nc_bf(x[i]);
    return acc;
}

/* Small projections pay more in pool dispatch than they save; the 512-expert
 * MoE and the GDP/DSA linears are large enough that the NEON/pool GEMV cuts a
 * decode step by an order of magnitude. Keep the same BF16 activation and
 * output rounding so the numerics stay identical to the validated path. */
void nc_bf16_matvec(const uint16_t *w, const float *x, float *y,
                    int64_t rows, int64_t cols) {
    if (rows <= 0 || cols <= 0) return;
    /* Scalar mode (set once from CWICK_NC_GEMV_SCALAR) forces the f32 reduction
     * for every size so the decode path shares one exact accumulation order with
     * the k-row verify GEMV. Default off (NEON stays the fast path). */
    if (g_gemv_scalar) {
        for (int64_t r = 0; r < rows; r++)
            y[r] = nc_bf(nc_bf16_dot(w + r * cols, x, cols));
        return;
    }
    if (rows * cols < 4096) {
        for (int64_t r = 0; r < rows; r++)
            y[r] = nc_bf(nc_bf16_dot(w + r * cols, x, cols));
        return;
    }
    static _Thread_local float *xb = NULL;
    static _Thread_local int64_t xcap = 0;
    if (xcap < cols) {
        float *p = (float *)realloc(xb, (size_t)cols * sizeof(float));
        if (!p) abort();
        xb = p; xcap = cols;
    }
    for (int64_t j = 0; j < cols; j++) xb[j] = nc_bf(x[j]);
    cwick_gemv_bf16(y, cols, rows, xb, w);
    for (int64_t r = 0; r < rows; r++) y[r] = nc_bf(y[r]);
}

void nc_bf16_matvec_f32(const uint16_t *w, const float *x, float *y,
                        int64_t rows, int64_t cols) {
    for (int64_t r = 0; r < rows; r++)
        y[r] = nc_bf16_dot(w + r * cols, x, cols);
}

void nc_bf16_matvec_k(const uint16_t *w, const float *const *xs,
                      float *const *ys, int64_t k, int64_t rows, int64_t cols) {
    if (!w || !xs || !ys || k <= 0 || rows <= 0 || cols <= 0) return;
    float stack[64];
    float *acc = (k <= 64) ? stack : (float *)malloc((size_t)k * sizeof(float));
    if (!acc) return;
    for (int64_t r = 0; r < rows; r++) {
        for (int64_t j = 0; j < k; j++) acc[j] = 0.0f;
        const uint16_t *wr = w + r * cols;
        for (int64_t c = 0; c < cols; c++) {
            float wv = cwick_bf16_to_f32(wr[c]);
            for (int64_t j = 0; j < k; j++)
                acc[j] += wv * nc_bf(xs[j][c]);
        }
        for (int64_t j = 0; j < k; j++) ys[j][r] = nc_bf(acc[j]);
    }
    if (acc != stack) free(acc);
}

void nc_wide_read(const float *streams, const float *read_logit,
                  int64_t num_residuals, int64_t hidden, float *mix) {
    for (int64_t j = 0; j < hidden; j++) mix[j] = 0.0f;
#if defined(__aarch64__)
    for (int64_t s = 0; s < num_residuals; s++) {
        float factor = 1.0f / (1.0f + expf(-read_logit[s]));
        float32x4_t fv = vdupq_n_f32(factor);
        const float *st = streams + s * hidden;
        int64_t j = 0;
        for (; j + 4 <= hidden; j += 4)
            vst1q_f32(mix + j, vfmaq_f32(vld1q_f32(mix + j), fv, vld1q_f32(st + j)));
        for (; j < hidden; j++) mix[j] += factor * st[j];
    }
#else
    for (int64_t s = 0; s < num_residuals; s++) {
        float factor = 1.0f / (1.0f + expf(-read_logit[s]));
        const float *st = streams + s * hidden;
        for (int64_t j = 0; j < hidden; j++) mix[j] += factor * st[j];
    }
#endif
}

void nc_wide_write(float *streams, const float *update,
                   const float *write_logit, const float *retention_logit,
                   int64_t num_residuals, int64_t hidden, float max_forget) {
    for (int64_t s = 0; s < num_residuals; s++) {
        float write = 2.0f / (1.0f + expf(-write_logit[s]));
        float retention = 1.0f - max_forget / (1.0f + expf(retention_logit[s]));
        float *st = streams + s * hidden;
#if defined(__aarch64__)
        float32x4_t rv = vdupq_n_f32(retention), wv = vdupq_n_f32(write);
        int64_t j = 0;
        for (; j + 4 <= hidden; j += 4)
            vst1q_f32(st + j, vfmaq_f32(vmulq_f32(vld1q_f32(st + j), rv),
                                        vld1q_f32(update + j), wv));
        for (; j < hidden; j++) st[j] = st[j] * retention + update[j] * write;
#else
        for (int64_t j = 0; j < hidden; j++)
            st[j] = st[j] * retention + update[j] * write;
#endif
    }
}
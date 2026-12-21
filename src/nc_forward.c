/* nc_forward.c -- see nc_forward.h.  Pure C, correctness-first decode path.
 *
 * Each decoder block = one mixer (GDP gated-delta or DSA sparse attention)
 * followed optionally by an FFN (dense squared-ReLU or latent routed MoE),
 * with the residual carried in `num_residuals` parallel streams combined by
 * per-stream write/read/retention logits (wide residual).
 *
 * Weight storage stays quantized; attention/GDP/vision weights are BF16 and
 * used directly, MXFP4 experts are dequantized one row at a time.
 */
#include "nc_forward.h"
#include "ds.h"
#include "util.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#define NC_CONV_K 4
static long g_nc_gpu_gemms = 0, g_nc_cpu_gemms = 0;
static double g_prof_gpu_ms = 0, g_prof_cpu_ms = 0, g_prof_mix_ms = 0, g_prof_ffn_ms = 0;
static double g_prof_conv_ms = 0, g_prof_delta_ms = 0, g_prof_dsa_ms = 0;
static double g_prof_batch_ms = 0, g_prof_expert_ms = 0, g_prof_wide_ms = 0;
static long g_prof_batch_n = 0, g_prof_batch_fail = 0;
static long g_prof_grp_ng = 0, g_prof_grp_maxk = 0, g_prof_grp_jobs = 0;
static long g_prof_relu_ns = 0;
static double g_prof_relu_ms = 0, g_prof_gdpaux_ms = 0, g_prof_router_ms = 0, g_prof_reduce_ms = 0, g_prof_head_ms = 0, g_prof_seed_ms = 0, g_prof_round_ms = 0;
static double g_prof_mixb_ms = 0, g_prof_mixg_ms = 0, g_prof_dsab_ms = 0, g_prof_dsag_ms = 0;
static double g_prof_moea_ms = 0, g_prof_moeb_ms = 0, g_prof_dense_ms = 0;
static int nc_dump_pos0 = 0;  /* set by nc_forward_step for first-token dumps */

static int nc_dbg = -1;
static inline int nc_debug_on(void) {
    if (nc_dbg < 0) { const char *e = getenv("CWICK_NC_DEBUG"); nc_dbg = e && *e && *e != '0'; }
    return nc_dbg;
}

static float nc_softplus(float x) { return x > 20.0f ? x : logf(1.0f + expf(x)); }
static float nc_silu(float x) { return x / (1.0f + expf(-x)); }

/* ML5's activation is a *tanh*-clamped squared ReLU, not a hard clamp:
 * clamped = limit*tanh(x/limit); relu(clamped)^2.  The tanh matters well
 * inside +/-limit, so a hard clamp is not a benign approximation. */
#if defined(__APPLE__)
/* vForce vector tanh (avoid Accelerate/Accelerate.h here: its complex.h defines
 * `I`, which collides with the intermediate-size variable below). */
extern void vvtanhf(float *y, const float *x, const int *n);
#endif

/* Vectorized clamped squared-ReLU over an array: same formula, vForce tanh
 * over contiguous runs (this runs over every routed expert's 4096-wide
 * intermediate per token, so the scalar tanhf loop dominated the expert
 * stage). limit=16 makes the 1/limit scale an exact power of two. */
static void nc_relu2_vec(float *x, int64_t n, float limit) {
    if (n <= 0) return;
    const float inv = 1.0f / limit;
    int64_t i = 0;
#if defined(__aarch64__)
    float32x4_t iv = vdupq_n_f32(inv);
    for (; i + 4 <= n; i += 4)
        vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), iv));
#endif
    for (; i < n; i++) x[i] *= inv;
#if defined(__APPLE__)
    int64_t done = 0;
    while (done < n) {
        int64_t take = n - done > 65536 ? 65536 : n - done;
        int cnt = (int)take;
        vvtanhf(x + done, x + done, &cnt);
        done += take;
    }
#else
    for (int64_t k = 0; k < n; k++) x[k] = tanhf(x[k]);
#endif
    i = 0;
#if defined(__aarch64__)
    float32x4_t lv = vdupq_n_f32(limit), zv = vdupq_n_f32(0.0f);
    for (; i + 4 <= n; i += 4) {
        float32x4_t c = vmulq_f32(lv, vld1q_f32(x + i));
        float32x4_t sq = vmulq_f32(c, c);
        vst1q_f32(x + i, vbslq_f32(vcgtq_f32(c, zv), sq, zv));
    }
#endif
    for (; i < n; i++) {
        float c = limit * x[i];
        x[i] = c > 0.0f ? c * c : 0.0f;
    }
}

static int nc_nan_check(const float *v, int64_t n) {
    for (int64_t i = 0; i < n; i++) if (isnan(v[i]) || isinf(v[i])) return 1;
    return 0;
}

/* FLA's gated-delta kernel uses qk L2 normalisation (use_qk_l2norm_in_kernel).
 * Without it the delta state diverges once the key norm grows past ~1. */
static void nc_l2norm_inplace(float *v, int64_t n, float eps) {
    double ss = 0.0;
    int64_t i = 0;
#if defined(__aarch64__)
    float64x2_t s0 = vdupq_n_f64(0.0), s1 = vdupq_n_f64(0.0);
    for (; i + 4 <= n; i += 4) {
        float32x4_t x = vld1q_f32(v + i);
        float64x2_t d0 = vcvt_f64_f32(vget_low_f32(x));
        float64x2_t d1 = vcvt_f64_f32(vget_high_f32(x));
        s0 = vfmaq_f64(s0, d0, d0);
        s1 = vfmaq_f64(s1, d1, d1);
    }
    ss = vaddvq_f64(vaddq_f64(s0, s1));
#endif
    for (; i < n; i++) ss += (double)v[i] * v[i];
    float inv = 1.0f / sqrtf((float)ss + eps);
#if defined(__aarch64__)
    i = 0;
    float32x4_t iv = vdupq_n_f32(inv);
    for (; i + 4 <= n; i += 4)
        vst1q_f32(v + i, vmulq_f32(vld1q_f32(v + i), iv));
#endif
    for (; i < n; i++) v[i] *= inv;
}

/* Resolve the hybrid pattern into decoder blocks (mixer + its FFN). */
static void nc_blocks_build(nc_forward *f) {
    const cwick_model_spec *s = &f->m->spec;
    const char *p = s->layer_pattern;
    int64_t n = s->num_hidden_layers;
    f->desc = cwick_xmalloc((size_t)n * sizeof(nc_block_desc));
    int64_t nb = 0;
    for (int64_t i = 0; i < n; i++) {
        char c = p[i];
        if (c != 'M' && c != '*') continue;   /* '-'/'E' carry no weights */
        nc_block_desc *d = &f->desc[nb++];
        d->mixer_sub = i;
        d->mixer_kind = (c == 'M') ? 0 : 1;
        d->ffn_kind = 0;
        d->ffn_sub = -1;
        d->conn_ffn_sub = -1;
        if (i + 1 < n && (p[i + 1] == '-' || p[i + 1] == 'E')) {
            d->ffn_kind = (p[i + 1] == '-') ? 1 : 2;
            d->ffn_sub = i + 1;
            /* dense FFN: norm+connection live on the FFN sublayer; MoE:
             * they live on the mixer sublayer (same as the gate/experts). */
            d->conn_ffn_sub = (d->ffn_kind == 1) ? (i + 1) : i;
        }
    }
    f->n_blocks = nb;
}

int nc_forward_init(nc_forward *f, nc_model *m, int64_t capacity,
                    cwick_error *err) {
    (void)err;
    memset(f, 0, sizeof(*f));
    f->m = m;
    f->capacity = capacity > 0 ? capacity : 4096;
    nc_blocks_build(f);
    const cwick_model_spec *s = &m->spec;
    int64_t H = s->hidden_size;
    int64_t cap_inter = s->intermediate_size > s->moe_intermediate_size
                        ? s->intermediate_size : s->moe_intermediate_size;
    f->cap_inter = cap_inter;
    f->bs = cwick_xmalloc((size_t)f->n_blocks * sizeof(nc_block_state));
    f->streams = cwick_xmalloc((size_t)s->num_residuals * (size_t)H * sizeof(float));

    f->a = cwick_xmalloc((size_t)H * sizeof(float));
    f->b = cwick_xmalloc((size_t)cap_inter * sizeof(float));
    f->c = cwick_xmalloc((size_t)H * sizeof(float));
    f->q = cwick_xmalloc((size_t)s->gdp_qk_heads * s->gdp_qk_head_dim * sizeof(float));
    f->k = cwick_xmalloc((size_t)s->gdp_v_heads * s->num_householder *
                         s->gdp_qk_head_dim * sizeof(float));
    f->v = cwick_xmalloc((size_t)s->gdp_v_heads * s->num_householder *
                         s->gdp_v_head_dim * sizeof(float));
    f->dec = cwick_xmalloc((size_t)s->gdp_qk_heads * sizeof(float));
    f->bet = cwick_xmalloc((size_t)(size_t)s->gdp_qk_heads * s->num_householder * sizeof(float));
    f->gate = cwick_xmalloc((size_t)s->num_experts * sizeof(float));
    f->selbuf = cwick_xmalloc((size_t)f->capacity * sizeof(float));
    f->fout = cwick_xmalloc((size_t)H * sizeof(float));
    f->tmp = cwick_xmalloc((size_t)cap_inter * sizeof(float));
    f->acc = cwick_xmalloc((size_t)s->routed_expert_hidden_size * sizeof(float));
    f->sh = cwick_xmalloc((size_t)H * sizeof(float));
    f->xn = cwick_xmalloc((size_t)H * sizeof(float));
    f->fn = cwick_xmalloc((size_t)H * sizeof(float));
    f->sc = cwick_xmalloc((size_t)H * sizeof(float));
    f->dsa_o = cwick_xmalloc((size_t)cap_inter * sizeof(float));
    f->aq = cwick_xmalloc((size_t)cap_inter * sizeof(uint8_t));
    f->ae = cwick_xmalloc((size_t)(cap_inter / 32 + 1) * sizeof(uint8_t));
    f->adeq = cwick_xmalloc((size_t)cap_inter * sizeof(float));
    f->wdeq = cwick_xmalloc((size_t)cap_inter * sizeof(float));
    f->logits = cwick_xmalloc((size_t)s->vocab_size * sizeof(float));

    int64_t nq = s->gdp_qk_heads, nv = s->gdp_v_heads;
    int64_t dk = s->gdp_qk_head_dim, dv = s->gdp_v_head_dim;
    for (int64_t k = 0; k < f->n_blocks; k++) {
        nc_block_state *st = &f->bs[k];
        memset(st, 0, sizeof(*st));
        nc_block_desc *d = &f->desc[k];
        if (d->mixer_kind == 0) {
            st->ssm = cwick_xmalloc((size_t)nv * dv * dk * sizeof(float));
            int64_t HH = s->num_householder;
            int64_t kq = nq * dk, kv = nv * HH * dk, vv = nv * HH * dv;
            /* conv state: K vectors of width dim (one per conv tap). */
            st->conv_q = cwick_xmalloc((size_t)NC_CONV_K * kq * sizeof(float));
            st->conv_k = cwick_xmalloc((size_t)NC_CONV_K * kv * sizeof(float));
            st->conv_v = cwick_xmalloc((size_t)NC_CONV_K * vv * sizeof(float));
        } else {
            /* Main sparse attention K/V are one latent head (n_kv_heads=1);
             * size the cache by the real per-token kv width, not by the
             * indexer geometry. */
            int64_t kvw = s->head_dim * (s->num_key_value_heads > 0
                                         ? s->num_key_value_heads : 1);
            st->kcache = cwick_xmalloc((size_t)f->capacity * kvw * sizeof(float));
            st->vcache = cwick_xmalloc((size_t)f->capacity * kvw * sizeof(float));
        }
    }
    nc_forward_reset(f);
    f->ready = true;
    return 0;
}

void nc_forward_free(nc_forward *f) {
    if (!f->desc) return;
    for (int64_t k = 0; k < f->n_blocks; k++) {
        nc_block_state *st = &f->bs[k];
        free(st->ssm); free(st->conv_q); free(st->conv_k); free(st->conv_v);
        free(st->kcache); free(st->vcache);
    }
    free(f->bs); free(f->desc); free(f->streams);
    free(f->a); free(f->b); free(f->c); free(f->q); free(f->k); free(f->v);
    free(f->dec); free(f->bet); free(f->gate); free(f->selbuf); free(f->fout);
    free(f->tmp); free(f->acc); free(f->sh); free(f->xn); free(f->fn); free(f->sc);
    free(f->dsa_o); free(f->aq); free(f->ae); free(f->adeq); free(f->wdeq);
    free(f->logits); free(f->taps);
    memset(f, 0, sizeof(*f));
}

void nc_forward_set_taps(nc_forward *f, const int64_t *layers, int n) {
    if (!f || !f->m) return;
    free(f->taps); f->taps = NULL; f->n_taps = 0;
    if (!layers || n <= 0 || n > 8) return;
    const int64_t H = f->m->spec.hidden_size;
    f->taps = cwick_xmalloc((size_t)n * (size_t)H * sizeof(float));
    for (int i = 0; i < n; i++) f->tap_layers[i] = layers[i];
    f->n_taps = n;
}

/* Snapshot the cross-token state: per GDP block ssm + conv q/k/v, per DSA
 * block kv_len. Sizes mirror nc_forward_init / nc_forward_reset. */
size_t nc_forward_state_bytes(const nc_forward *f) {
    if (!f || !f->m) return 0;
    const cwick_model_spec *s = &f->m->spec;
    size_t b = 0;
    for (int64_t k = 0; k < f->n_blocks; k++) {
        if (f->desc[k].mixer_kind == 0) {
            int64_t nq = s->gdp_qk_heads, nv = s->gdp_v_heads;
            int64_t dk = s->gdp_qk_head_dim, dv = s->gdp_v_head_dim;
            int64_t HH = s->num_householder;
            b += (size_t)nv * dv * dk * sizeof(float);
            b += (size_t)NC_CONV_K * nq * dk * sizeof(float);
            b += (size_t)NC_CONV_K * nv * HH * dk * sizeof(float);
            b += (size_t)NC_CONV_K * nv * HH * dv * sizeof(float);
        } else {
            b += sizeof(int64_t);
        }
    }
    return b;
}

void nc_forward_state_save(const nc_forward *f, void *buf) {
    if (!f || !f->m || !buf) return;
    const cwick_model_spec *s = &f->m->spec;
    char *p = (char *)buf;
    for (int64_t k = 0; k < f->n_blocks; k++) {
        nc_block_state *st = &f->bs[k];
        if (f->desc[k].mixer_kind == 0) {
            int64_t nq = s->gdp_qk_heads, nv = s->gdp_v_heads;
            int64_t dk = s->gdp_qk_head_dim, dv = s->gdp_v_head_dim;
            int64_t HH = s->num_householder;
            size_t a = (size_t)nv * dv * dk * sizeof(float);
            size_t b = (size_t)NC_CONV_K * nq * dk * sizeof(float);
            size_t c = (size_t)NC_CONV_K * nv * HH * dk * sizeof(float);
            size_t d = (size_t)NC_CONV_K * nv * HH * dv * sizeof(float);
            memcpy(p, st->ssm, a); p += a;
            memcpy(p, st->conv_q, b); p += b;
            memcpy(p, st->conv_k, c); p += c;
            memcpy(p, st->conv_v, d); p += d;
        } else {
            memcpy(p, &st->kv_len, sizeof(int64_t)); p += sizeof(int64_t);
        }
    }
}

void nc_forward_state_restore(nc_forward *f, const void *buf) {
    if (!f || !f->m || !buf) return;
    const cwick_model_spec *s = &f->m->spec;
    const char *p = (const char *)buf;
    for (int64_t k = 0; k < f->n_blocks; k++) {
        nc_block_state *st = &f->bs[k];
        if (f->desc[k].mixer_kind == 0) {
            int64_t nq = s->gdp_qk_heads, nv = s->gdp_v_heads;
            int64_t dk = s->gdp_qk_head_dim, dv = s->gdp_v_head_dim;
            int64_t HH = s->num_householder;
            size_t a = (size_t)nv * dv * dk * sizeof(float);
            size_t b = (size_t)NC_CONV_K * nq * dk * sizeof(float);
            size_t c = (size_t)NC_CONV_K * nv * HH * dk * sizeof(float);
            size_t d = (size_t)NC_CONV_K * nv * HH * dv * sizeof(float);
            memcpy(st->ssm, p, a); p += a;
            memcpy(st->conv_q, p, b); p += b;
            memcpy(st->conv_k, p, c); p += c;
            memcpy(st->conv_v, p, d); p += d;
        } else {
            memcpy(&st->kv_len, p, sizeof(int64_t)); p += sizeof(int64_t);
        }
    }
}

void nc_forward_reset(nc_forward *f) {
    if (!f->desc) return;
    const cwick_model_spec *s = &f->m->spec;
    for (int64_t k = 0; k < f->n_blocks; k++) {
        nc_block_state *st = &f->bs[k];
        nc_block_desc *d = &f->desc[k];
        if (d->mixer_kind == 0) {
            memset(st->ssm, 0, (size_t)s->gdp_v_heads * s->gdp_v_head_dim *
                   s->gdp_qk_head_dim * sizeof(float));
            memset(st->conv_q, 0, (size_t)NC_CONV_K * s->gdp_qk_heads *
                   s->gdp_qk_head_dim * sizeof(float));
            memset(st->conv_k, 0, (size_t)NC_CONV_K * s->gdp_v_heads *
                   s->num_householder * s->gdp_qk_head_dim * sizeof(float));
            memset(st->conv_v, 0, (size_t)NC_CONV_K * s->gdp_v_heads *
                   s->num_householder * s->gdp_v_head_dim * sizeof(float));
        } else {
            st->kv_len = 0;
        }
    }
    memset(f->streams, 0, (size_t)s->num_residuals * s->hidden_size * sizeof(float));
}

/* ---- tensor helpers ---- */
static const uint16_t *wbf(const nc_model *m, const char *name) {
    const cwick_st_tensor *t = nc_weight(m, name);
    return t && t->dtype == CWICK_ST_BF16 ? (const uint16_t *)t->data : NULL;
}
static const float *wf32(const nc_model *m, const char *name) {
    const cwick_st_tensor *t = nc_weight(m, name);
    return t && t->dtype == CWICK_ST_F32 ? (const float *)t->data : NULL;
}

/* Projection matvec. The checkpoint ships these linears as BF16 plus an
 * optional per-32 F32 power-of-two scale (`qscale_weight`) that marks them as
 * MXFP8 at tensor-core time. Using the BF16 weights directly is a strictly
 * higher-precision read of the same tensor and turns every projection into
 * one pooled BF16 GEMV instead of a per-row E4M3 round-trip; it is both faster
 * and never a precision reduction. */
static void nc_proj_matvec(nc_forward *f, const char *wname, const float *x,
                           float *y, int64_t rows, int64_t cols) {
    const uint16_t *w = wbf(f->m, wname);
    if (!w) { memset(y, 0, (size_t)rows * sizeof(float)); return; }
    nc_bf16_matvec(w, x, y, rows, cols);
}

/* Depthwise causal conv1d over the last K tokens for one projection.
 * `state` is [K][dim] (K slots: K-1 history + 1 newest). On each call it
 * shifts in `x`, then writes the convolution to `out`. */
static void conv1d_step(const uint16_t *w, int64_t dim, float *state,
                        const float *x, float *out) {
    const int K = NC_CONV_K;
    /* Shift history left by one, newest x goes to slot K-1. */
    memmove(state, state + dim, (size_t)(K - 1) * (size_t)dim * sizeof(float));
    memcpy(state + (K - 1) * dim, x, (size_t)dim * sizeof(float));
#if defined(__aarch64__)
    /* 8 outputs per step: vld4 deinterleaves the [dim][K] BF16 taps, the state
     * rows are contiguous, and the SiLU is finished scalar (no vector exp). */
    int64_t d = 0;
    for (; d + 8 <= dim; d += 8) {
        uint16x8x4_t wq = vld4q_u16(w + (size_t)d * K);
        float32x4_t alo = vdupq_n_f32(0.0f), ahi = vdupq_n_f32(0.0f);
        for (int j = 0; j < K; j++) {
            const float *sj = state + (size_t)j * dim + d;
            float32x4_t wlo = vreinterpretq_f32_u32(
                vshll_n_u16(vget_low_u16(wq.val[j]), 16));
            float32x4_t whi = vreinterpretq_f32_u32(
                vshll_high_n_u16(wq.val[j], 16));
            alo = vfmaq_f32(alo, wlo, vld1q_f32(sj));
            ahi = vfmaq_f32(ahi, whi, vld1q_f32(sj + 4));
        }
        float t[8];
        vst1q_f32(t, alo); vst1q_f32(t + 4, ahi);
        for (int i = 0; i < 8; i++) out[d + i] = nc_silu(t[i]);
    }
    for (; d < dim; d++) {
        float acc = 0.0f;
        for (int j = 0; j < K; j++)
            acc += cwick_bf16_to_f32(w[(size_t)d * K + j]) * state[(size_t)j * dim + d];
        out[d] = nc_silu(acc);
    }
#else
    for (int64_t d = 0; d < dim; d++) {
        float acc = 0.0f;
        for (int j = 0; j < K; j++)
            acc += cwick_bf16_to_f32(w[(size_t)d * K + j]) * state[(size_t)j * dim + d];
        /* causal_conv1d runs with activation="silu" in the reference GDP mixer:
         * SiLU is applied to every convolved q/k/v row before L2 norm. */
        out[d] = nc_silu(acc);
    }
#endif
}

/* GPU engine Stage 1 self-test: run one conv step on the GPU and compare to the
 * CPU conv1d_step (same w, state, x). Logs cos and maxabs; used only under
 * CWICK_NC_GPU_ENGINE to reject the GPU path when it does not match. */
void nc_gpu_selftest(void) {
    if (!cwick_metal_explicit()) return;
    const int64_t dim = 3072, K = NC_CONV_K;
    uint16_t *w = (uint16_t *)malloc((size_t)dim * K * sizeof(uint16_t));
    float *s0 = (float *)malloc((size_t)K * dim * sizeof(float));
    float *sc = (float *)malloc((size_t)K * dim * sizeof(float));
    float *sg = (float *)malloc((size_t)K * dim * sizeof(float));
    float *x = (float *)malloc((size_t)dim * sizeof(float));
    float *oc = (float *)malloc((size_t)dim * sizeof(float));
    float *og = (float *)malloc((size_t)dim * sizeof(float));
    if (!w || !s0 || !sc || !sg || !x || !oc || !og) goto done;
    for (int64_t i = 0; i < dim * K; i++) w[i] = cwick_f32_to_bf16(0.05f * (float)((i % 7) - 3));
    for (int64_t i = 0; i < K * dim; i++) s0[i] = 0.1f * (float)((i % 11) - 5);
    for (int64_t i = 0; i < dim; i++) x[i] = 0.2f * (float)((i % 13) - 6);
    memcpy(sc, s0, (size_t)K * dim * sizeof(float));
    memcpy(sg, s0, (size_t)K * dim * sizeof(float));
    conv1d_step(w, dim, sc, x, oc);
    if (!cwick_metal_nc_conv_run(w, sg, x, og, dim, K)) {
        fprintf(stderr, "nc-gpu selftest: conv bridge unavailable\n");
        goto done;
    }
    double dot = 0, n1 = 0, n2 = 0, mx = 0;
    for (int64_t i = 0; i < dim; i++) {
        dot += (double)oc[i] * og[i];
        n1 += (double)oc[i] * oc[i];
        n2 += (double)og[i] * og[i];
        double ad = fabs((double)oc[i] - og[i]);
        if (ad > mx) mx = ad;
    }
    double scos = dot / sqrt(n1 * n2 + 1e-30);
    double smx = 0;
    for (int64_t i = 0; i < K * dim; i++) {
        double ad = fabs((double)sc[i] - sg[i]);
        if (ad > smx) smx = ad;
    }
    fprintf(stderr, "nc-gpu selftest conv: cos=%.6f maxabs=%.3g state_maxabs=%.3g %s\n",
            scos, mx, smx, (scos > 0.9999 && mx < 1e-3) ? "OK" : "FAIL");

    /* ---- delta recurrence self-test ---- */
    {
        const int64_t nq = 24, nv = 24, HH = 3, dk = 128, dv = 64;
        uint16_t *al = (uint16_t *)malloc((size_t)nv * 2);
        uint16_t *dtb2 = (uint16_t *)malloc((size_t)nv * 2);
        float *q = (float *)malloc((size_t)nq * dk * sizeof(float));
        float *kk = (float *)malloc((size_t)nv * HH * dk * sizeof(float));
        float *vv = (float *)malloc((size_t)nv * HH * dv * sizeof(float));
        float *dec = (float *)malloc((size_t)nq * sizeof(float));
        float *bet = (float *)malloc((size_t)nq * HH * sizeof(float));
        float *s0d = (float *)malloc((size_t)nv * dv * dk * sizeof(float));
        float *s_c = (float *)malloc((size_t)nv * dv * dk * sizeof(float));
        float *s_g = (float *)malloc((size_t)nv * dv * dk * sizeof(float));
        float *a_c = (float *)malloc((size_t)nv * dv * sizeof(float));
        float *a_g = (float *)malloc((size_t)nv * dv * sizeof(float));
        if (al && dtb2 && q && kk && vv && dec && bet && s0d && s_c && s_g && a_c && a_g) {
            for (int64_t i = 0; i < nv; i++) { al[i] = cwick_f32_to_bf16(0.5f); dtb2[i] = cwick_f32_to_bf16(0.1f * (float)(i % 3)); }
            for (int64_t i = 0; i < nq * dk; i++) q[i] = 0.1f * (float)((i % 9) - 4);
            for (int64_t i = 0; i < nv * HH * dk; i++) kk[i] = 0.05f * (float)((i % 7) - 3);
            for (int64_t i = 0; i < nv * HH * dv; i++) vv[i] = 0.2f * (float)((i % 5) - 2);
            for (int64_t i = 0; i < nq; i++) dec[i] = 0.3f * (float)((i % 4) - 1);
            for (int64_t i = 0; i < nq * HH; i++) bet[i] = 0.4f * (float)((i % 3) - 1);
            for (int64_t i = 0; i < nv * dv * dk; i++) s0d[i] = 0.01f * (float)((i % 11) - 5);
            memcpy(s_c, s0d, (size_t)nv * dv * dk * sizeof(float));
            memcpy(s_g, s0d, (size_t)nv * dv * dk * sizeof(float));
            /* CPU replica (one token, per (vh,jj) row). */
            for (int64_t vh = 0; vh < nv; vh++) {
                int64_t kh = vh;
                float a_log = cwick_bf16_to_f32(al[vh]);
                float dt = cwick_bf16_to_f32(dtb2[vh]);
                float g = -expf(a_log) * nc_softplus(dec[vh] + dt);
                float decay = expf(g);
                for (int64_t jj = 0; jj < dv; jj++) {
                    float *S = s_c + vh * dv * dk + jj * dk;
                    for (int64_t h = 0; h < HH; h++) {
                        const float *krow = kk + (kh * HH + h) * dk;
                        float val = vv[(vh * HH + h) * dv + jj];
                        float beta = 1.0f / (1.0f + expf(-bet[vh * HH + h]));
                        float dcy = (h == 0) ? decay : 1.0f;
                        float d = 0.0f;
                        for (int64_t i = 0; i < dk; i++) { S[i] *= dcy; d += S[i] * krow[i]; }
                        float del = beta * (val - d);
                        for (int64_t i = 0; i < dk; i++) S[i] += krow[i] * del;
                    }
                    float accv = 0.0f;
                    for (int64_t i = 0; i < dk; i++) accv += S[i] * q[kh * dk + i];
                    a_c[vh * dv + jj] = accv;
                }
            }
            int ok2 = cwick_metal_nc_delta_run(s_g, a_g, q, kk, vv, dec, bet, al, dtb2,
                                               nq, nv, HH, dk, dv);
            if (ok2) {
                double dd = 0, m1 = 0, m2 = 0, amx = 0, smx2 = 0;
                for (int64_t i = 0; i < nv * dv; i++) {
                    dd += (double)a_c[i] * a_g[i]; m1 += (double)a_c[i] * a_c[i]; m2 += (double)a_g[i] * a_g[i];
                    double ad = fabs((double)a_c[i] - a_g[i]); if (ad > amx) amx = ad;
                }
                for (int64_t i = 0; i < nv * dv * dk; i++) { double ad = fabs((double)s_c[i] - s_g[i]); if (ad > smx2) smx2 = ad; }
                double dcos = dd / sqrt(m1 * m2 + 1e-30);
                fprintf(stderr, "nc-gpu selftest delta: cos=%.6f acc_maxabs=%.3g state_maxabs=%.3g %s\n",
                        dcos, amx, smx2, (dcos > 0.9999 && amx < 1e-3) ? "OK" : "FAIL");
            } else {
                fprintf(stderr, "nc-gpu selftest delta: bridge unavailable\n");
            }
        }
        free(al); free(dtb2); free(q); free(kk); free(vv); free(dec); free(bet);
        free(s0d); free(s_c); free(s_g); free(a_c); free(a_g);
    }
    /* ---- l2norm / gate / gated-rmsnorm self-tests ---- */
    {
        const int64_t heads = 8, hd = 128, nv = 8, dv = 64;
        const float eps = 1e-5f, qscale = 1.0f / sqrtf(128.0f);
        float *v0 = (float *)malloc((size_t)heads * hd * sizeof(float));
        float *vc = (float *)malloc((size_t)heads * hd * sizeof(float));
        float *ac = (float *)malloc((size_t)nv * dv * sizeof(float));
        float *ag = (float *)malloc((size_t)nv * dv * sizeof(float));
        float *tc = (float *)malloc((size_t)nv * dv * sizeof(float));
        float *gg = (float *)malloc((size_t)nv * dv * sizeof(float));
        uint16_t *on = (uint16_t *)malloc((size_t)nv * dv * 2);
        if (v0 && vc && ac && ag && tc && gg && on) {
            for (int64_t i = 0; i < heads * hd; i++) v0[i] = 0.1f * (float)((i % 9) - 4);
            for (int64_t i = 0; i < nv * dv; i++) { ac[i] = 0.1f * (float)((i % 7) - 3); tc[i] = ac[i]; gg[i] = 0.3f * (float)((i % 5) - 2); on[i] = cwick_f32_to_bf16(0.5f + 0.01f * (float)(i % 4)); }
            /* l2norm */
            memcpy(vc, v0, (size_t)heads * hd * sizeof(float));
            for (int64_t h = 0; h < heads; h++) {
                float *v = vc + h * hd; double ss = 0; for (int64_t i = 0; i < hd; i++) ss += (double)v[i] * v[i];
                float inv = (float)(qscale / sqrt(ss + eps)); for (int64_t i = 0; i < hd; i++) v[i] *= inv;
            }
            double mx = 0;
            if (cwick_metal_nc_l2norm_run(v0, heads, hd, eps, qscale)) {
                for (int64_t i = 0; i < heads * hd; i++) { double ad = fabs((double)vc[i] - v0[i]); if (ad > mx) mx = ad; }
                fprintf(stderr, "nc-gpu selftest l2norm: maxabs=%.3g %s\n", mx, mx < 1e-4 ? "OK" : "FAIL");
            }
            /* gate */
            for (int64_t i = 0; i < nv * dv; i++) { float x = gg[i]; tc[i] = ac[i] * (x / (1.0f + expf(-x))); }
            float *tg = (float *)malloc((size_t)nv * dv * sizeof(float));
            memcpy(tg, ac, (size_t)nv * dv * sizeof(float));
            if (cwick_metal_nc_gate_run(tg, gg, nv * dv)) {
                mx = 0; for (int64_t i = 0; i < nv * dv; i++) { double ad = fabs((double)tc[i] - tg[i]); if (ad > mx) mx = ad; }
                fprintf(stderr, "nc-gpu selftest gate: maxabs=%.3g %s\n", mx, mx < 1e-5 ? "OK" : "FAIL");
            }
            free(tg);
            /* gated rmsnorm */
            memcpy(ag, ac, (size_t)nv * dv * sizeof(float));
            for (int64_t vh = 0; vh < nv; vh++) {
                float *a = ac + vh * dv; double ss = 0; for (int64_t j = 0; j < dv; j++) ss += (double)a[j] * a[j];
                float inv = (float)(1.0 / sqrt(ss / dv + eps));
                for (int64_t j = 0; j < dv; j++) a[j] = a[j] * inv * cwick_bf16_to_f32(on[vh * dv + j]);
            }
            if (cwick_metal_nc_grmsnorm_run(ag, on, nv, dv, eps)) {
                mx = 0; for (int64_t i = 0; i < nv * dv; i++) { double ad = fabs((double)ac[i] - ag[i]); if (ad > mx) mx = ad; }
                fprintf(stderr, "nc-gpu selftest grmsnorm: maxabs=%.3g %s\n", mx, mx < 1e-4 ? "OK" : "FAIL");
            }
        }
        free(v0); free(vc); free(ac); free(ag); free(tc); free(gg); free(on);
    }
    /* ---- plain rmsnorm: GPU vs CPU ---- */
    {
        const int64_t nvec = 2, H = 256; const float eps = 1e-5f;
        float *x = (float *)malloc((size_t)nvec*H*4), *oc = (float *)malloc((size_t)nvec*H*4), *og = (float *)malloc((size_t)nvec*H*4);
        uint16_t *w = (uint16_t *)malloc((size_t)H*2);
        if (x&&oc&&og&&w) {
            for (int64_t i=0;i<nvec*H;i++) x[i]=0.1f*(float)((i%9)-4);
            for (int64_t i=0;i<H;i++) w[i]=cwick_f32_to_bf16(0.5f+0.01f*(float)(i%4));
            for (int64_t v=0;v<nvec;v++) nc_rmsnorm(x+v*H, w, oc+v*H, H, eps);
            if (cwick_metal_nc_rmsnorm(x, w, og, nvec, H, eps)) {
                double mx=0; for(int64_t i=0;i<nvec*H;i++){double a=fabs((double)oc[i]-og[i]); if(a>mx)mx=a;}
                fprintf(stderr, "nc-gpu rmsnorm: maxabs=%.3g %s\n", mx, mx<1e-4?"OK":"FAIL");
            }
        }
        free(x);free(oc);free(og);free(w);
    }
    /* ---- wide read/write: GPU vs CPU ---- */
    {
        const int64_t nres = 3, H = 256; const float mf = 0.1f;
        float *stm = (float *)malloc((size_t)nres*H*4), *rl = (float *)malloc((size_t)nres*4);
        float *wl = (float *)malloc((size_t)nres*4), *rtl = (float *)malloc((size_t)nres*4);
        float *upd = (float *)malloc((size_t)H*4), *mc = (float *)malloc((size_t)H*4), *mg = (float *)malloc((size_t)H*4);
        float *sr_c = (float *)malloc((size_t)nres*H*4), *sr_g = (float *)malloc((size_t)nres*H*4);
        if (stm&&rl&&wl&&rtl&&upd&&mc&&mg&&sr_c&&sr_g) {
            for (int64_t i=0;i<nres*H;i++) stm[i]=0.1f*(float)((i%9)-4);
            for (int64_t i=0;i<nres;i++){rl[i]=0.5f*(float)i-0.5f;wl[i]=0.3f*(float)i;rtl[i]=-0.2f*(float)i;}
            for (int64_t i=0;i<H;i++) upd[i]=0.2f*(float)((i%7)-3);
            nc_wide_read(stm, rl, nres, H, mc);
            if (cwick_metal_nc_wide_read(stm, nres, H, rl, mg)) {
                double mx=0; for(int64_t i=0;i<H;i++){double a=fabs((double)mc[i]-mg[i]); if(a>mx)mx=a;}
                fprintf(stderr, "nc-gpu wide_read: maxabs=%.3g %s\n", mx, mx<1e-5?"OK":"FAIL");
            }
            memcpy(sr_c,stm,(size_t)nres*H*4); memcpy(sr_g,stm,(size_t)nres*H*4);
            nc_wide_write(sr_c, upd, wl, rtl, nres, H, mf);
            if (cwick_metal_nc_wide_write(sr_g, nres, H, upd, wl, rtl, mf)) {
                double mx=0; for(int64_t i=0;i<nres*H;i++){double a=fabs((double)sr_c[i]-sr_g[i]); if(a>mx)mx=a;}
                fprintf(stderr, "nc-gpu wide_write: maxabs=%.3g %s\n", mx, mx<1e-5?"OK":"FAIL");
            }
        }
        free(stm);free(rl);free(wl);free(rtl);free(upd);free(mc);free(mg);free(sr_c);free(sr_g);
    }
    /* ---- MoE router: GPU top-k vs CPU replica ---- */
    {
        const int64_t E = 512, topk = 10; const float rs = 3.16f;
        float *gate = (float *)malloc((size_t)E * 4), *bias = (float *)malloc((size_t)E * 4);
        int *idg = (int *)malloc((size_t)topk * 4), *idc = (int *)malloc((size_t)topk * 4);
        float *wg = (float *)malloc((size_t)topk * 4), *wc = (float *)malloc((size_t)topk * 4);
        if (gate && bias && idg && idc && wg && wc) {
            for (int64_t e = 0; e < E; e++) { gate[e] = 3.0f * (float)((e * 37 % 101) - 50) / 50.0f; bias[e] = 0.2f * (float)((e * 53 % 17) - 8) / 8.0f; }
            /* CPU replica */
            float key[512], sc[512];
            for (int64_t e = 0; e < E; e++) { sc[e] = 1.0f/(1.0f+expf(-gate[e])); key[e] = sc[e] + bias[e]; }
            for (int64_t t = 0; t < topk; t++) { float bv=-1e30f; int bi=0; for (int64_t e=0;e<E;e++){ bool u=false; for(int64_t q=0;q<t;q++) if(idc[q]==e){u=true;break;} if(u)continue; if(key[e]>bv){bv=key[e];bi=(int)e;} } idc[t]=bi; }
            float tot=0; for (int64_t t=0;t<topk;t++) tot+=sc[idc[t]]; if(tot<=0)tot=1; for(int64_t t=0;t<topk;t++) wc[t]=sc[idc[t]]/tot*rs;
            if (cwick_metal_nc_router(gate, bias, idg, wg, E, topk, rs)) {
                int match = 1; for (int64_t t=0;t<topk;t++) if (idg[t]!=idc[t]) { match=0; break; }
                double dot=0,n1=0,n2=0; for(int64_t t=0;t<topk;t++){dot+=(double)wc[t]*wg[t];n1+=(double)wc[t]*wc[t];n2+=(double)wg[t]*wg[t];}
                double c=dot/sqrt(n1*n2+1e-30);
                fprintf(stderr, "nc-gpu router: ids %s, weights cos=%.6f %s\n", match?"MATCH":"DIFF", c, (match&&c>0.999)? "OK":"FAIL");
            }
        }
        free(gate); free(bias); free(idg); free(idc); free(wg); free(wc);
    }
    /* ---- MXFP4 expert GEMV: GPU vs CPU correctness + timing ---- */
    {
        const int64_t n = 4096, k = 768;
        size_t pb = (size_t)n * (k / 2), sb = (size_t)n * (k / 32);
        uint8_t *pack = (uint8_t *)malloc(pb), *scl = (uint8_t *)malloc(sb);
        float *xm = (float *)malloc((size_t)k * 4), *oc = (float *)malloc((size_t)n * 4), *og = (float *)malloc((size_t)n * 4);
        if (pack && scl && xm && oc && og) {
            for (size_t i = 0; i < pb; i++) pack[i] = (uint8_t)((i * 73u + 11u) & 0xffu);
            for (size_t i = 0; i < sb; i++) scl[i] = (uint8_t)(127 + (int)(i % 7) - 3);
            for (int64_t i = 0; i < k; i++) xm[i] = 0.1f * (float)((i % 9) - 4);
            mxfp4_gemv_rows(pack, scl, xm, oc, 0, (int)n, (int)k);
            if (cwick_metal_nc_mxfp4_rows(pack, scl, xm, og, n, k)) {
                double dot=0,n1=0,n2=0,mx=0; for (int64_t i=0;i<n;i++){dot+=(double)oc[i]*og[i];n1+=(double)oc[i]*oc[i];n2+=(double)og[i]*og[i];double ad=fabs((double)oc[i]-og[i]);if(ad>mx)mx=ad;}
                double c=dot/sqrt(n1*n2+1e-30);
                const int N=20; uint64_t t0;
                t0=cwick_prof_ns(); for(int it=0;it<N;it++) mxfp4_gemv_rows(pack,scl,xm,oc,0,(int)n,(int)k);
                double cpu_ms=(double)(cwick_prof_ns()-t0)/1e6/N;
                t0=cwick_prof_ns(); for(int it=0;it<N;it++) cwick_metal_nc_mxfp4_rows(pack,scl,xm,og,n,k);
                double gpu_ms=(double)(cwick_prof_ns()-t0)/1e6/N;
                fprintf(stderr, "nc-gpu MXFP4 expert[4096x768]: cos=%.6f | CPU %.3f ms vs GPU %.3f ms %s\n",
                        c, cpu_ms, gpu_ms, (c>0.999 && gpu_ms<cpu_ms)?"GPU-WINS":"cpu-faster");
            }
        }
        free(pack); free(scl); free(xm); free(oc); free(og);
    }
    /* ---- BF16 GEMV self-test vs nc_bf16_matvec ---- */
    {
        const int64_t cols = 512, k = 256;
        uint16_t *w = (uint16_t *)malloc((size_t)cols * k * 2);
        float *x = (float *)malloc((size_t)k * sizeof(float));
        float *oc = (float *)malloc((size_t)cols * sizeof(float));
        float *og = (float *)malloc((size_t)cols * sizeof(float));
        if (w && x && oc && og) {
            for (int64_t i = 0; i < cols * k; i++) w[i] = cwick_f32_to_bf16(0.02f * (float)((i % 7) - 3));
            for (int64_t i = 0; i < k; i++) x[i] = 0.1f * (float)((i % 9) - 4);
            nc_bf16_matvec(w, x, oc, cols, k);
            if (cwick_metal_nc_gemv_run(w, x, og, k, cols)) {
                double dot = 0, n1 = 0, n2 = 0, mx = 0;
                for (int64_t i = 0; i < cols; i++) {
                    dot += (double)oc[i] * og[i]; n1 += (double)oc[i] * oc[i]; n2 += (double)og[i] * og[i];
                    double ad = fabs((double)oc[i] - og[i]); if (ad > mx) mx = ad;
                }
                double c = dot / sqrt(n1 * n2 + 1e-30);
                fprintf(stderr, "nc-gpu selftest gemv: cos=%.6f maxabs=%.3g %s\n", c, mx, (c > 0.9999 && mx < 1e-3) ? "OK" : "FAIL");
            }
        }
        free(w); free(x); free(oc); free(og);
    }
done:
    free(w); free(s0); free(sc); free(sg); free(x); free(oc); free(og);
}

static void gdp_mixer(nc_forward *f, nc_block_state *st, int64_t sub,
                      const float *x, float *out);
static void dense_ffn(nc_forward *f, int64_t sub, const float *x, float *out);

/* Whole GDP-mixer on the GPU kernels (composition), mirroring gdp_mixer's order.
 * Host-chained via the verified run functions; consumes cq/ck/cv/ssm state. */
static void nc_gpu_mixer_gpu(nc_forward *f, int64_t sub, const float *x,
                             float *mo, float *ssm, float *cq, float *ck,
                             float *cv) {
    const cwick_model_spec *s = &f->m->spec;
    const int64_t H = s->hidden_size, nq = s->gdp_qk_heads, nv = s->gdp_v_heads;
    const int64_t dk = s->gdp_qk_head_dim, dv = s->gdp_v_head_dim, HH = s->num_householder;
    const int64_t qdim = nq * dk, kdim = nv * HH * dk, vdim = nv * HH * dv;
    const float eps = s->rms_norm_eps_f, qscale = 1.0f / sqrtf((float)dk);
    char nm[192];
#define WB(sfx) (snprintf(nm, sizeof(nm), "layers.%lld.attention." sfx, (long long)sub), wbf(f->m, nm))
    const uint16_t *wq = WB("wq.weight"), *wk = WB("wk.weight"), *wv = WB("wv.weight");
    const uint16_t *wo = WB("wo.weight"), *wog = WB("wo_gate.weight"), *onorm = WB("o_norm.weight");
    const uint16_t *wdec = WB("w_decay.weight"), *wbeta = WB("w_beta.weight");
    const uint16_t *wqc = WB("q_conv1d.weight"), *wkc = WB("k_conv1d.weight"), *wvc = WB("v_conv1d.weight");
    const uint16_t *Alog = WB("decay.A_log"), *dtb = WB("decay.dt_bias");
#undef WB
    float *q = (float *)malloc((size_t)qdim * 4), *k = (float *)malloc((size_t)kdim * 4);
    float *v = (float *)malloc((size_t)vdim * 4), *dec = (float *)malloc((size_t)nq * 4);
    float *bet = (float *)malloc((size_t)nq * HH * 4), *gacc = (float *)malloc((size_t)nv * dv * 4);
    float *acc = (float *)malloc((size_t)nv * dv * 4);
    if (!q || !k || !v || !dec || !bet || !gacc || !acc) goto done;
    cwick_metal_nc_gemv_run(wq, x, q, H, qdim);
    if (wqc) cwick_metal_nc_conv_run(wqc, cq, q, q, qdim, NC_CONV_K);
    cwick_metal_nc_gemv_run(wk, x, k, H, kdim);
    if (wkc) cwick_metal_nc_conv_run(wkc, ck, k, k, kdim, NC_CONV_K);
    cwick_metal_nc_gemv_run(wv, x, v, H, vdim);
    if (wvc) cwick_metal_nc_conv_run(wvc, cv, v, v, vdim, NC_CONV_K);
    if (wdec) cwick_metal_nc_gemv_run(wdec, x, dec, H, nq); else memset(dec, 0, (size_t)nq * 4);
    if (wbeta) cwick_metal_nc_gemv_run(wbeta, x, bet, H, nq * HH); else memset(bet, 0, (size_t)nq * HH * 4);
    cwick_metal_nc_l2norm_run(q, nq, dk, eps, qscale);
    cwick_metal_nc_l2norm_run(k, nv * HH, dk, eps, 1.0f);
    cwick_metal_nc_delta_run(ssm, acc, q, k, v, dec, bet, Alog, dtb,
                             nq, nv, HH, dk, dv);
    if (wog) { cwick_metal_nc_gemv_run(wog, x, gacc, H, nv * dv); cwick_metal_nc_gate_run(acc, gacc, nv * dv); }
    cwick_metal_nc_grmsnorm_run(acc, onorm, nv, dv, eps);
    cwick_metal_nc_gemv_run(wo, acc, mo, nv * dv, H);
done:
    free(q); free(k); free(v); free(dec); free(bet); free(gacc); free(acc);
}

/* Whole-block compare: gdp_mixer (CPU) vs the GPU-kernel composition, on a
 * matched zero state and the same x. Logs cos/maxabs of the mixer output. */
void nc_gpu_verify_mixer(nc_forward *f) {
    if (!cwick_metal_explicit() && !getenv("CWICK_NC_GPU_ENGINE")) return;
    const cwick_model_spec *s = &f->m->spec;
    const int64_t H = s->hidden_size, nv = s->gdp_v_heads, dv = s->gdp_v_head_dim;
    const int64_t dk = s->gdp_qk_head_dim, HH = s->num_householder;
    const int64_t qdim = s->gdp_qk_heads * dk, kdim = nv * HH * dk, vdim = nv * HH * dv;
    const int64_t sub = 0;
    float *x = (float *)malloc((size_t)H * 4), *mo_c = (float *)malloc((size_t)H * 4);
    float *mo_g = (float *)malloc((size_t)H * 4);
    float *cq = (float *)calloc((size_t)NC_CONV_K * qdim, 4);
    float *ck = (float *)calloc((size_t)NC_CONV_K * kdim, 4);
    float *cv = (float *)calloc((size_t)NC_CONV_K * vdim, 4);
    float *ssm_c = (float *)calloc((size_t)nv * dv * dk, 4);
    float *ssm_g = (float *)calloc((size_t)nv * dv * dk, 4);
    nc_block_state st; memset(&st, 0, sizeof(st));
    st.ssm = ssm_c; st.conv_q = cq; st.conv_k = ck; st.conv_v = cv;
    /* separate GPU conv-state copies so CPU and GPU both start from zero */
    float *cq2 = (float *)calloc((size_t)NC_CONV_K * qdim, 4);
    float *ck2 = (float *)calloc((size_t)NC_CONV_K * kdim, 4);
    float *cv2 = (float *)calloc((size_t)NC_CONV_K * vdim, 4);
    if (!x || !mo_c || !mo_g || !cq || !ck || !cv || !ssm_c || !ssm_g || !cq2 || !ck2 || !cv2) goto done;
    for (int64_t i = 0; i < H; i++) x[i] = 0.1f * (float)((i % 9) - 4);
    gdp_mixer(f, &st, sub, x, mo_c);
    nc_gpu_mixer_gpu(f, sub, x, mo_g, ssm_g, cq2, ck2, cv2);
    {
        double dot = 0, n1 = 0, n2 = 0, mx = 0;
        for (int64_t i = 0; i < H; i++) {
            dot += (double)mo_c[i] * mo_g[i]; n1 += (double)mo_c[i] * mo_c[i]; n2 += (double)mo_g[i] * mo_g[i];
            double ad = fabs((double)mo_c[i] - mo_g[i]); if (ad > mx) mx = ad;
        }
        double c = dot / sqrt(n1 * n2 + 1e-30);
        fprintf(stderr, "nc-gpu mixer (whole block) vs CPU: cos=%.6f maxabs=%.3g %s\n",
                c, mx, (c > 0.9999 && mx < 1e-2) ? "OK" : "FAIL");
    }
    /* Stage 5: single-command-buffer device mixer vs CPU, cos + timing. */
    {
        char nm[192];
#define MW(sfx) (snprintf(nm, sizeof(nm), "layers.0.attention." sfx), wbf(f->m, nm))
        cwick_nc_mixer_weights mw = {0};
        mw.wq = MW("wq.weight"); mw.wk = MW("wk.weight"); mw.wv = MW("wv.weight");
        mw.wo = MW("wo.weight"); mw.wog = MW("wo_gate.weight");
        mw.wdec = MW("w_decay.weight"); mw.wbeta = MW("w_beta.weight");
        mw.wqc = MW("q_conv1d.weight"); mw.wkc = MW("k_conv1d.weight"); mw.wvc = MW("v_conv1d.weight");
        mw.onorm = MW("o_norm.weight"); mw.Alog = MW("decay.A_log"); mw.dtb = MW("decay.dt_bias");
#undef MW
        const float eps2 = s->rms_norm_eps_f, qs = 1.0f / sqrtf((float)dk);
        void *eng = cwick_metal_nc_engine_open(s->num_hidden_layers, H, qdim, kdim,
                                               vdim, s->gdp_qk_heads, s->gdp_v_heads,
                                               s->num_householder, dk, dv);
        if (eng && mw.wq && mw.wk && mw.wv && mw.wo) {
            float *mo_d = (float *)malloc((size_t)H * 4);
            if (mo_d && cwick_metal_nc_gdp_mixer(eng, 0, &mw, eps2, qs, x, mo_d)) {
                double dot = 0, n1 = 0, n2 = 0, mx = 0;
                for (int64_t i = 0; i < H; i++) {
                    dot += (double)mo_c[i] * mo_d[i]; n1 += (double)mo_c[i] * mo_c[i];
                    n2 += (double)mo_d[i] * mo_d[i];
                    double ad = fabs((double)mo_c[i] - mo_d[i]); if (ad > mx) mx = ad;
                }
                double c2 = dot / sqrt(n1 * n2 + 1e-30);
                fprintf(stderr, "nc-gpu mixer (dev, 1 cmd buf) vs CPU: cos=%.6f maxabs=%.3g %s\n",
                        c2, mx, (c2 > 0.9999 && mx < 1e-2) ? "OK" : "FAIL");
                /* timing */
                nc_block_state stt; memset(&stt, 0, sizeof(stt));
                float *c_q = (float *)calloc((size_t)NC_CONV_K * qdim, 4);
                float *c_k = (float *)calloc((size_t)NC_CONV_K * kdim, 4);
                float *c_v = (float *)calloc((size_t)NC_CONV_K * vdim, 4);
                float *s_s = (float *)calloc((size_t)nv * dv * dk, 4);
                stt.ssm = s_s; stt.conv_q = c_q; stt.conv_k = c_k; stt.conv_v = c_v;
                const int N = 30;
                uint64_t t0 = cwick_prof_ns();
                for (int it = 0; it < N; it++) gdp_mixer(f, &stt, 0, x, mo_d);
                double cpu_ms = (double)(cwick_prof_ns() - t0) / 1e6 / N;
                t0 = cwick_prof_ns();
                for (int it = 0; it < N; it++) cwick_metal_nc_gdp_mixer(eng, 0, &mw, eps2, qs, x, mo_d);
                double gpu_ms = (double)(cwick_prof_ns() - t0) / 1e6 / N;
                fprintf(stderr, "nc-gpu mixer timing: CPU %.2f ms/block vs GPU-dev %.2f ms/block\n",
                        cpu_ms, gpu_ms);
                free(c_q); free(c_k); free(c_v); free(s_s);
            }
            free(mo_d);
        }
        /* ---- Step 2 slice: whole GDP block in ONE command buffer vs split ---- */
        if (eng && mw.wq && mw.wk && mw.wv && mw.wo) {
            const int64_t nres = s->num_residuals; const float mf2 = s->residual_max_forget;
            char nm2[192];
#define WB2(sfx) (snprintf(nm2,sizeof(nm2),"layers.0." sfx), wbf(f->m,nm2))
            const uint16_t *rl = WB2("attention_connection.reader.read_logit");
            const uint16_t *an = WB2("attention_norm.weight");
            const uint16_t *wlw = WB2("attention_connection.writer.write_logit");
            const uint16_t *rtw = WB2("attention_connection.writer.discount.retention_logit");
#undef WB2
            if (rl && an && wlw && rtw) {
                float *s0 = (float *)malloc((size_t)nres*H*4);
                float *rlf = (float *)malloc((size_t)nres*4), *wlf = (float *)malloc((size_t)nres*4), *rtf = (float *)malloc((size_t)nres*4);
                float *mo_d = (float *)malloc((size_t)H*4), *mo_c = (float *)malloc((size_t)H*4);
                float *xn_c = (float *)malloc((size_t)H*4), *devs = (float *)malloc((size_t)nres*H*4), *s_c = (float *)malloc((size_t)nres*H*4);
                if (s0&&rlf&&wlf&&rtf&&mo_d&&mo_c&&xn_c&&devs&&s_c) {
                    for (int64_t i=0;i<nres*H;i++) s0[i]=0.1f*(float)((i%9)-4);
                    for (int64_t i=0;i<nres;i++){ rlf[i]=cwick_bf16_to_f32(rl[i]); wlf[i]=cwick_bf16_to_f32(wlw[i]); rtf[i]=cwick_bf16_to_f32(rtw[i]); }
                    /* correctness: clean state, one device block vs CPU reference */
                    cwick_metal_nc_engine_reset(eng);
                    cwick_metal_nc_set_streams(eng, nres, s0);
                    int okb = cwick_metal_nc_gdp_block(eng, 0, &mw, rl, an, wlw, rtw, eps2, qs, mf2, mo_d);
                    cwick_metal_nc_get_streams(eng, devs);
                    nc_block_state stb; memset(&stb,0,sizeof(stb));
                    stb.conv_q=(float*)calloc((size_t)NC_CONV_K*qdim,4); stb.conv_k=(float*)calloc((size_t)NC_CONV_K*kdim,4);
                    stb.conv_v=(float*)calloc((size_t)NC_CONV_K*vdim,4); stb.ssm=(float*)calloc((size_t)nv*dv*dk,4);
                    memcpy(s_c, s0, (size_t)nres*H*4);
                    nc_wide_read(s_c, rlf, nres, H, xn_c); nc_rmsnorm(xn_c, an, xn_c, H, eps2);
                    gdp_mixer(f, &stb, 0, xn_c, mo_c); nc_wide_write(s_c, mo_c, wlf, rtf, nres, H, mf2);
                    double dot=0,n1=0,n2=0,mx=0; for(int64_t i=0;i<H;i++){dot+=(double)mo_c[i]*mo_d[i];n1+=(double)mo_c[i]*mo_c[i];n2+=(double)mo_d[i]*mo_d[i];double ad=fabs((double)mo_c[i]-mo_d[i]);if(ad>mx)mx=ad;}
                    double mc=dot/sqrt(n1*n2+1e-30);
                    double smx=0; for(int64_t i=0;i<nres*H;i++){double ad=fabs((double)s_c[i]-devs[i]);if(ad>smx)smx=ad;}
                    fprintf(stderr, "nc-gpu gdp BLOCK (1 cmd buf) vs CPU: mo cos=%.6f maxabs=%.3g | streams maxabs=%.3g %s\n",
                            mc, mx, smx, (mc>0.9999&&smx<1e-2&&okb)?"OK":"FAIL");
                    /* timing */
                    int N=30; uint64_t t0;
                    cwick_metal_nc_engine_reset(eng); cwick_metal_nc_set_streams(eng,nres,s0);
                    t0=cwick_prof_ns(); for(int it=0;it<N;it++) cwick_metal_nc_gdp_block(eng,0,&mw,rl,an,wlw,rtw,eps2,qs,mf2,mo_d);
                    double dblk=(double)(cwick_prof_ns()-t0)/1e6/N;
                    /* split: CPU wide+norm + device mixer(host x) + CPU wide_write */
                    float *sx=(float*)malloc((size_t)nres*H*4); memcpy(sx,s0,(size_t)nres*H*4);
                    t0=cwick_prof_ns();
                    for(int it=0;it<N;it++){
                        nc_wide_read(sx, rlf, nres, H, xn_c); nc_rmsnorm(xn_c, an, xn_c, H, eps2);
                        cwick_metal_nc_gdp_mixer(eng, 0, &mw, eps2, qs, xn_c, mo_c);
                        nc_wide_write(sx, mo_c, wlf, rtf, nres, H, mf2);
                    }
                    double split=(double)(cwick_prof_ns()-t0)/1e6/N;
                    fprintf(stderr, "nc-gpu gdp block timing: split(CPU wide+device mixer) %.2f ms vs device-1cmd %.2f ms\n", split, dblk);
                    free(sx);
                    free(stb.conv_q);free(stb.conv_k);free(stb.conv_v);free(stb.ssm);
                }
                free(s0);free(rlf);free(wlf);free(rtf);free(mo_d);free(mo_c);free(xn_c);free(devs);free(s_c);
            }
        }
        cwick_metal_nc_engine_close(eng);
    }
    /* dense FFN device vs CPU */
    {
        int64_t dsub = -1;
        for (int64_t k = 0; k < f->n_blocks; k++) if (f->desc[k].ffn_kind == 1) { dsub = f->desc[k].ffn_sub; break; }
        if (dsub >= 0) {
            float *x2 = (float *)malloc((size_t)H * 4), *oc = (float *)malloc((size_t)H * 4), *og = (float *)malloc((size_t)H * 4);
            if (x2 && oc && og) {
                for (int64_t i = 0; i < H; i++) x2[i] = 0.1f * (float)((i % 9) - 4);
                void *save = f->gpu_eng; f->gpu_eng = NULL; dense_ffn(f, dsub, x2, oc);
                f->gpu_eng = (void *)1;
                char w1n[192], w2n[192];
                snprintf(w1n, sizeof(w1n), "layers.%lld.ffn.ffn.w1.weight", (long long)dsub);
                snprintf(w2n, sizeof(w2n), "layers.%lld.ffn.ffn.w2.weight", (long long)dsub);
                const uint16_t *gw1 = wbf(f->m, w1n), *gw2 = wbf(f->m, w2n);
                const int64_t I = s->intermediate_size;
                if (gw1 && gw2 && cwick_metal_nc_dense_ffn(gw1, gw2, x2, og, H, I)) {
                    double dot=0,n1=0,n2=0,mx=0;
                    for (int64_t i=0;i<H;i++){ dot+=(double)oc[i]*og[i]; n1+=(double)oc[i]*oc[i]; n2+=(double)og[i]*og[i]; double ad=fabs((double)oc[i]-og[i]); if(ad>mx)mx=ad; }
                    double c=dot/sqrt(n1*n2+1e-30);
                    fprintf(stderr, "nc-gpu dense FFN vs CPU: cos=%.6f maxabs=%.3g %s\n", c, mx, (c>0.9999&&mx<5e-2)?"OK":"FAIL");
                }
                f->gpu_eng = save;
            }
            free(x2); free(oc); free(og);
        }
    }
done:
    free(x); free(mo_c); free(mo_g); free(cq); free(ck); free(cv);
    free(ssm_c); free(ssm_g); free(cq2); free(ck2); free(cv2);
}


/* Wide-residual read + RMSNorm: mix streams with sigmoid(read_logit). */
static void wide_read_norm(nc_forward *f, const uint16_t *read_logit_bf,
                           const uint16_t *norm_w, float *out) {
    const cwick_model_spec *s = &f->m->spec;
    float rl[8];
    for (int i = 0; i < s->num_residuals; i++)
        rl[i] = read_logit_bf ? cwick_bf16_to_f32(read_logit_bf[i]) : 0.0f;
    nc_wide_read(f->streams, rl, s->num_residuals, s->hidden_size, f->a);
    nc_rmsnorm(f->a, norm_w, out, s->hidden_size, s->rms_norm_eps_f);
}

/* ---- GDP mixer: gated delta net, num_householder steps per token ---- */
typedef struct {
    nc_forward *f;
    nc_block_state *st;
    int64_t nq, nv, HH, dk, dv;
    const uint16_t *Alog, *dtb;
    float *acc;
} nc_gdp_job;

static void nc_gdp_delta_range(void *argp, int64_t lo, int64_t hi) {
    nc_gdp_job *a = (nc_gdp_job *)argp;
    for (int64_t vh = lo; vh < hi; vh++) {
        int64_t kh = (a->nq == a->nv) ? vh : vh / (a->nv / a->nq);
        float a_log = cwick_bf16_to_f32(a->Alog[vh]);
        float dt = cwick_bf16_to_f32(a->dtb[vh]);
        float g = -expf(a_log) * nc_softplus(a->f->dec[vh] + dt);
        float decay = expf(g);
        float *S = a->st->ssm + (size_t)vh * a->dv * a->dk;
        for (int64_t j = 0; j < a->dv; j++) {
            float *sj = S + (size_t)j * a->dk;
            for (int64_t h = 0; h < a->HH; h++) {
                /* Checkpoint (Mistral Large 5 format) stores k/v/beta in
                 * head-major order [head][householder][dim], matching the
                 * reference mixer's view(T, heads, num_householder, dim) and
                 * beta.unflatten(-1, (heads, num_householder)). */
                const float *krow = a->f->k + (size_t)(kh * a->HH + h) * a->dk;
                const float val = a->f->v[(size_t)(vh * a->HH + h) * a->dv + j];
                float beta = 1.0f / (1.0f + expf(-a->f->bet[vh * a->HH + h]));
                float dcy = (h == 0) ? decay : 1.0f;
                float dot = 0.0f;
                for (int64_t i = 0; i < a->dk; i++) { sj[i] *= dcy; dot += sj[i] * krow[i]; }
                float delta = beta * (val - dot);
                for (int64_t i = 0; i < a->dk; i++) sj[i] += krow[i] * delta;
            }
            float acc = 0.0f;
            for (int64_t i = 0; i < a->dk; i++) acc += sj[i] * a->f->q[kh * a->dk + i];
            a->acc[vh * a->dv + j] = acc;
        }
    }
}

static void gdp_mixer(nc_forward *f, nc_block_state *st, int64_t sub,
                      const float *x, float *out) {
    const cwick_model_spec *s = &f->m->spec;
    const int64_t H = s->hidden_size;
    const int64_t nq = s->gdp_qk_heads, nv = s->gdp_v_heads;
    const int64_t dk = s->gdp_qk_head_dim, dv = s->gdp_v_head_dim;
    const int64_t HH = s->num_householder;
    char nm[192];
#define WBUF(sfx) (snprintf(nm, sizeof(nm), "layers.%lld.attention." sfx, (long long)sub), wbf(f->m, nm))
    const uint16_t *wq = WBUF("wq.weight"), *wk = WBUF("wk.weight");
    const uint16_t *wv = WBUF("wv.weight"), *wo = WBUF("wo.weight");
    const uint16_t *wog = WBUF("wo_gate.weight"), *onorm = WBUF("o_norm.weight");
    const uint16_t *wdec = WBUF("w_decay.weight"), *wbeta = WBUF("w_beta.weight");
    const uint16_t *wqc = WBUF("q_conv1d.weight"), *wkc = WBUF("k_conv1d.weight");
    const uint16_t *wvc = WBUF("v_conv1d.weight");
    const uint16_t *Alog = WBUF("decay.A_log"), *dtb = WBUF("decay.dt_bias");
#undef WBUF
    if (!wq || !wk || !wv || !wo) { memset(out, 0, (size_t)H * sizeof(float)); return; }

    const int64_t kdim = nv * HH * dk;   /* 9216 */
    const int64_t vdim = nv * HH * dv;   /* 4608 */
    const int64_t qdim = nq * dk;        /* 3072 */

    /* Project then causal-convolve q/k/v. */
    nc_bf16_matvec(wq, x, f->b, qdim, H);
    if (wqc) conv1d_step(wqc, qdim, st->conv_q, f->b, f->q);
    else memcpy(f->q, f->b, (size_t)qdim * sizeof(float));
    nc_bf16_matvec(wk, x, f->b, kdim, H);
    if (wkc) conv1d_step(wkc, kdim, st->conv_k, f->b, f->k);
    else memcpy(f->k, f->b, (size_t)kdim * sizeof(float));
    nc_bf16_matvec(wv, x, f->b, vdim, H);
    if (wvc) conv1d_step(wvc, vdim, st->conv_v, f->b, f->v);
    else memcpy(f->v, f->b, (size_t)vdim * sizeof(float));

    /* decay[nq], beta[nq*HH] projections. */
    if (wdec) nc_bf16_matvec(wdec, x, f->dec, nq, H); else memset(f->dec, 0, (size_t)nq * sizeof(float));
    if (wbeta) nc_bf16_matvec(wbeta, x, f->bet, nq * HH, H); else memset(f->bet, 0, (size_t)nq * HH * sizeof(float));
    if (nc_debug_on() && (nc_nan_check(f->q, qdim) || nc_nan_check(f->k, kdim) ||
                          nc_nan_check(f->v, vdim) || nc_nan_check(f->dec, nq) ||
                          nc_nan_check(f->bet, nq * HH)))
        fprintf(stderr, "nc GDP sub=%lld NaN in q/k/v/dec/bet projection (Alog=%p dtb=%p wdec=%p wbeta=%p)\n",
                (long long)sub, (void*)Alog, (void*)dtb, (void*)wdec, (void*)wbeta);
    if (nc_debug_on() && sub == 0 && Alog && dtb) {
        float a = cwick_bf16_to_f32(Alog[0]), dt = cwick_bf16_to_f32(dtb[0]);
        float g = -expf(a) * nc_softplus(f->dec[0] + dt);
        fprintf(stderr, "nc GDP L0 A_log=%.3f dt_bias=%.3f dec0=%.3f g=%.3f decay=%.4f beta0=%.3f\n",
                a, dt, f->dec[0], g, expf(g), 1.0f/(1.0f+expf(-f->bet[0])));
    }

    {
        const char *dd = getenv("NC_DUMPDIR");
        const char *dtag = getenv("NC_DUMPTAG");
        if (dd && sub == 0 && (nc_dump_pos0 || (dtag && atoi(dtag) >= 0))) {
            char p[512]; FILE *fp; char suf[64];
            snprintf(suf,sizeof(suf),"%s",dtag?dtag:"t0");
            snprintf(p,sizeof(p),"%s/gdp_q_pre_%s.bin",dd,suf); fp=fopen(p,"wb"); if(fp){fwrite(f->q,sizeof(float),qdim,fp);fclose(fp);}
            snprintf(p,sizeof(p),"%s/gdp_k_pre_%s.bin",dd,suf); fp=fopen(p,"wb"); if(fp){fwrite(f->k,sizeof(float),kdim,fp);fclose(fp);}
            snprintf(p,sizeof(p),"%s/gdp_v_pre_%s.bin",dd,suf); fp=fopen(p,"wb"); if(fp){fwrite(f->v,sizeof(float),vdim,fp);fclose(fp);}
            snprintf(p,sizeof(p),"%s/gdp_dec_%s.bin",dd,suf); fp=fopen(p,"wb"); if(fp){fwrite(f->dec,sizeof(float),nq,fp);fclose(fp);}
            snprintf(p,sizeof(p),"%s/gdp_bet_%s.bin",dd,suf); fp=fopen(p,"wb"); if(fp){fwrite(f->bet,sizeof(float),nq*HH,fp);fclose(fp);}
            snprintf(p,sizeof(p),"%s/gdp_ssm_%s.bin",dd,suf); fp=fopen(p,"wb"); if(fp){fwrite(st->ssm,sizeof(float),(size_t)nv*dv*dk,fp);fclose(fp);}
        }
        if (dd && nc_dump_pos0 && getenv("NC_DUMP_ALL")) {
            char p[512]; FILE *fp;
            snprintf(p,sizeof(p),"%s/gdp_q_s%02lld.bin",dd,(long long)sub); fp=fopen(p,"wb"); if(fp){fwrite(f->q,sizeof(float),qdim,fp);fclose(fp);}
            snprintf(p,sizeof(p),"%s/gdp_k_s%02lld.bin",dd,(long long)sub); fp=fopen(p,"wb"); if(fp){fwrite(f->k,sizeof(float),kdim,fp);fclose(fp);}
            snprintf(p,sizeof(p),"%s/gdp_v_s%02lld.bin",dd,(long long)sub); fp=fopen(p,"wb"); if(fp){fwrite(f->v,sizeof(float),vdim,fp);fclose(fp);}
            snprintf(p,sizeof(p),"%s/gdp_dec_s%02lld.bin",dd,(long long)sub); fp=fopen(p,"wb"); if(fp){fwrite(f->dec,sizeof(float),nq,fp);fclose(fp);}
            snprintf(p,sizeof(p),"%s/gdp_bet_s%02lld.bin",dd,(long long)sub); fp=fopen(p,"wb"); if(fp){fwrite(f->bet,sizeof(float),nq*HH,fp);fclose(fp);}
        }
    }

    /* q/k L2 normalisation per key head (and per Householder step for k),
     * matching the FLA gated-delta kernel. q additionally scales by 1/sqrt(dk). */
    const float qscale = 1.0f / sqrtf((float)dk);
    for (int64_t h = 0; h < nq; h++) {
        nc_l2norm_inplace(f->q + h * dk, dk, s->rms_norm_eps_f);
        for (int64_t j = 0; j < dk; j++) f->q[h * dk + j] *= qscale;
    }
    for (int64_t i = 0; i < nv * HH; i++)
        nc_l2norm_inplace(f->k + i * dk, dk, s->rms_norm_eps_f);

    /* Delta rule per value head (disjoint state/acc per head). */
    float *acc = f->tmp;   /* [nv][dv] = 1536 */
    nc_gdp_job gj = { f, st, nq, nv, HH, dk, dv, Alog, dtb, acc };
    cwick_pool_for_items(nv, &gj, nc_gdp_delta_range);
    if (nc_debug_on() && nc_nan_check(acc, nv * dv))
        fprintf(stderr, "nc GDP sub=%lld NaN in delta acc\n", (long long)sub);
    {
        const char *dd = getenv("NC_DUMPDIR");
        if (dd && nc_dump_pos0 && getenv("NC_DUMP_ALL")) {
            char p[512]; FILE *fp;
            snprintf(p,sizeof(p),"%s/gdp_acc_pre_s%02lld.bin",dd,(long long)sub);
            fp=fopen(p,"wb"); if(fp){fwrite(acc,sizeof(float),nv*dv,fp);fclose(fp);}
        }
    }

    /* RMSNormGated(norm_before_gate=False, activation=silu): the reference
     * computes norm(x * silu(z)) per value-head group.  Gating BEFORE the
     * per-head RMSNorm; gating afterwards is a different operator. */
    if (wog) {
        nc_bf16_matvec(wog, x, f->b, nv * dv, H);
        {
            const char *dd = getenv("NC_DUMPDIR");
            if (dd && nc_dump_pos0 && getenv("NC_DUMP_ALL")) {
                char p[512]; FILE *fp;
                snprintf(p,sizeof(p),"%s/gdp_gate_s%02lld.bin",dd,(long long)sub);
                fp=fopen(p,"wb"); if(fp){fwrite(f->b,sizeof(float),nv*dv,fp);fclose(fp);}
            }
        }
        for (int64_t i = 0; i < nv * dv; i++) acc[i] *= nc_silu(f->b[i]);
        {
            const char *dd = getenv("NC_DUMPDIR");
            if (dd && nc_dump_pos0 && getenv("NC_DUMP_ALL")) {
                char p[512]; FILE *fp;
                snprintf(p,sizeof(p),"%s/gdp_acc_gated_s%02lld.bin",dd,(long long)sub);
                fp=fopen(p,"wb"); if(fp){fwrite(acc,sizeof(float),nv*dv,fp);fclose(fp);}
            }
        }
    }
    for (int64_t vh = 0; vh < nv; vh++) {
        float *t = acc + vh * dv;
        double ss = 0.0; for (int64_t j = 0; j < dv; j++) ss += (double)t[j] * t[j];
        float inv = 1.0f / sqrtf((float)(ss / dv) + s->rms_norm_eps_f);
        for (int64_t j = 0; j < dv; j++)
            t[j] = t[j] * inv * (onorm ? cwick_bf16_to_f32(onorm[vh * dv + j]) : 1.0f);
    }
    memset(out, 0, (size_t)H * sizeof(float));
    nc_bf16_matvec(wo, acc, out, H, nv * dv);
    if (nc_debug_on() && nc_nan_check(out, H))
        fprintf(stderr, "nc GDP sub=%lld NaN in output\n", (long long)sub);
    {
        const char *dd = getenv("NC_DUMPDIR");
        if (dd && sub == 0 && nc_dump_pos0) {
            char p[512]; FILE *fp;
            snprintf(p,sizeof(p),"%s/gdp_acc_post.bin",dd); fp=fopen(p,"wb"); if(fp){fwrite(acc,sizeof(float),nv*dv,fp);fclose(fp);}
        }
        if (dd && nc_dump_pos0 && getenv("NC_DUMP_ALL")) {
            char p[512]; FILE *fp;
            snprintf(p,sizeof(p),"%s/gdp_acc_s%02lld.bin",dd,(long long)sub);
            fp=fopen(p,"wb"); if(fp){fwrite(acc,sizeof(float),nv*dv,fp);fclose(fp);}
        }
    }
}

/* ---- dense FFN: squared-ReLU (clamped) ---- */
static void dense_ffn(nc_forward *f, int64_t sub, const float *x, float *out) {
    const cwick_model_spec *s = &f->m->spec;
    const int64_t H = s->hidden_size, I = s->intermediate_size;
    char w1n[192], w2n[192];
    snprintf(w1n, sizeof(w1n), "layers.%lld.ffn.ffn.w1.weight", (long long)sub);
    snprintf(w2n, sizeof(w2n), "layers.%lld.ffn.ffn.w2.weight", (long long)sub);
    if (!nc_weight(f->m, w1n) || !nc_weight(f->m, w2n)) {
        memset(out, 0, (size_t)H * sizeof(float)); return;
    }
    if (f->gpu_eng) {
        const uint16_t *gw1 = wbf(f->m, w1n), *gw2 = wbf(f->m, w2n);
        if (gw1 && gw2 && cwick_metal_nc_dense_ffn(gw1, gw2, x, out, H, I)) return;
    }
    nc_proj_matvec(f, w1n, x, f->b, I, H);
    nc_relu2_vec(f->b, I, 16.0f);
    nc_proj_matvec(f, w2n, f->b, out, H, I);
}

/* ---- latent routed MoE ----
 * Two distinct wide-residual reads feed this block (see reference input_reads):
 *   `x`       = ffn_norm(ffn_connection.reader read)   -> shared experts only
 *   `shortcut`= shortcut_moe_pre_norm(shortcut read)   -> router gate + down_proj
 * The routed path is latent: down_proj H->L, MXFP4 experts L->ei->L,
 * routed_expert_norm, up_proj L->H.  The two outputs are summed.
 */
typedef struct {
    nc_forward *f;
    int64_t sub;
    const float *lat;
    const int64_t *sel;
    float total, routed_scale;
    int64_t L, ei;
    float *partial;
} nc_moe_job;

/* Each selected expert dequantizes ~6M MXFP4 values. With ten experts per
 * token this is the dominant decode cost, so hand disjoint experts to the
 * pool and reduce their latent contributions afterwards. Scratch is per
 * worker; `partial` slots are keyed by the worker's first expert index.
 *
 * The weight math runs through the fused NEON MXFP4 GEMV (mxfp4_gemv_rows):
 * one pass decodes the packed nibbles, applies the E8M0 block scale and
 * accumulates the f32 activation, so no per-row dequantized copy is built.
 * The released layout (packed E2M1, one E8M0 scale per 32 values) is exactly
 * what that kernel consumes. */
static void nc_moe_experts_range(void *argp, int64_t lo, int64_t hi) {
    nc_moe_job *a = (nc_moe_job *)argp;
    static _Thread_local float *b = NULL;
    static _Thread_local int64_t cap = 0;
    if (cap < a->ei) {
        float *p = (float *)realloc(b, (size_t)a->ei * sizeof(float));
        if (!p) abort();
        b = p; cap = a->ei;
    }
    for (int64_t t = lo; t < hi; t++) {
        int64_t e = a->sel[t];
        char wn[192];
        snprintf(wn, sizeof(wn), "layers.%lld.experts.%lld.w1.weight", (long long)a->sub, (long long)e);
        const cwick_st_tensor *we1 = nc_weight(a->f->m, wn);
        snprintf(wn, sizeof(wn), "layers.%lld.experts.%lld.w1.weight_scale", (long long)a->sub, (long long)e);
        const cwick_st_tensor *ws1 = nc_weight(a->f->m, wn);
        snprintf(wn, sizeof(wn), "layers.%lld.experts.%lld.w2.weight", (long long)a->sub, (long long)e);
        const cwick_st_tensor *we2 = nc_weight(a->f->m, wn);
        snprintf(wn, sizeof(wn), "layers.%lld.experts.%lld.w2.weight_scale", (long long)a->sub, (long long)e);
        const cwick_st_tensor *ws2 = nc_weight(a->f->m, wn);
        if (!we1 || !we2 || !ws1 || !ws2) continue;
        /* b[ei] = W1 (ei x L) @ lat (L) */
        mxfp4_gemv_rows((const uint8_t *)we1->data, (const uint8_t *)ws1->data,
                        a->lat, b, 0, (int)a->ei, (int)a->L);
        nc_relu2_vec(b, a->ei, 16.0f);
        float factor = (a->f->gate[e] / a->total) * a->routed_scale;
        float *out = a->partial + (size_t)t * (size_t)a->L;
        /* out[L] = W2 (L x ei) @ b (ei) */
        mxfp4_gemv_rows((const uint8_t *)we2->data, (const uint8_t *)ws2->data,
                        b, out, 0, (int)a->L, (int)a->ei);
        for (int64_t r = 0; r < a->L; r++) out[r] *= factor;
    }
}

static void moe_ffn(nc_forward *f, int64_t sub, const float *x,
                    const float *shortcut) {
    const cwick_model_spec *s = &f->m->spec;
    const int64_t H = s->hidden_size, E = s->num_experts;
    const int64_t topk = s->num_experts_per_token, L = s->routed_expert_hidden_size;
    const int64_t ei = s->moe_intermediate_size;   /* 4096 */
    char nm[192];
#define WBUF(sfx) (snprintf(nm,sizeof(nm),"layers.%lld." sfx,(long long)sub), wbf(f->m,nm))
    const uint16_t *gate = WBUF("gate.weight");
    const uint16_t *rn = WBUF("routed_expert_norm.weight");
    const uint16_t *up = WBUF("routed_expert_up_proj.weight");    /* [H, L] */
    const uint16_t *down = WBUF("routed_expert_down_proj.weight");/* [L, H] */
    const uint16_t *sw1 = WBUF("shared_experts.w1.weight");
    const uint16_t *sw2 = WBUF("shared_experts.w2.weight");
#undef WBUF
    char sw1n[192], sw2n[192];
    snprintf(sw1n, sizeof(sw1n), "layers.%lld.shared_experts.w1.weight",
             (long long)sub);
    snprintf(sw2n, sizeof(sw2n), "layers.%lld.shared_experts.w2.weight",
             (long long)sub);
    const float *bias = (snprintf(nm,sizeof(nm),"layers.%lld.router_biases",(long long)sub), wf32(f->m,nm));
    memset(f->fout, 0, (size_t)H * sizeof(float));
    if (!gate || !up || !down) return;

    /* Reference sigmoid_bias_routing with router_bias_space="score":
     *   score = sigmoid(logit); key = score + bias;  topk BY key;
     *   weight = score[selected] / sum(scores) * routed_scale.
     * Note the bias affects selection but NOT the stored score. */
    int64_t si_tail = s->moe_intermediate_size * (s->num_shared_experts > 0
                                                  ? s->num_shared_experts : 1);
    int gpuA = 0;
    if (f->gpu_eng && gate && down && up)
        gpuA = cwick_metal_nc_moe_phaseA(gate, down, sw1, shortcut, x,
                                         f->gate, f->xn, H, E, L, si_tail);
    if (!gpuA) nc_bf16_matvec(gate, shortcut, f->gate, E, H);
    for (int64_t e = 0; e < E; e++) {
        float score = 1.0f / (1.0f + expf(-f->gate[e]));
        f->selbuf[e] = score + (bias ? bias[e] : 0.0f);
        f->gate[e] = score;
    }
    int64_t sel[16];
    if (topk > 16) return;   /* contract: topk == 10 */
    for (int64_t t = 0; t < topk; t++) {
        int64_t best = 0; float bv = -1e30f;
        for (int64_t e = 0; e < E; e++) {
            bool used = false;
            for (int64_t u = 0; u < t; u++) if (sel[u] == e) { used = true; break; }
            if (!used && f->selbuf[e] > bv) { bv = f->selbuf[e]; best = e; }
        }
        sel[t] = best;
    }
    float total = 0.0f; for (int64_t t = 0; t < topk; t++) total += f->gate[sel[t]];
    if (total <= 0) total = 1.0f;

    /* down_proj: [L, H] maps hidden -> latent. */
    float *lat = f->xn;   /* H capacity >= L */
    if (!gpuA) nc_bf16_matvec(down, shortcut, lat, L, H);
    float *acc = f->acc;
    memset(acc, 0, (size_t)L * sizeof(float));
    nc_moe_job mj;
    mj.f = f; mj.sub = sub; mj.lat = lat; mj.sel = sel;
    mj.total = total; mj.routed_scale = s->routed_scale;
    mj.L = L; mj.ei = ei; mj.partial = (float *)cwick_xmalloc(
        (size_t)topk * (size_t)L * sizeof(float));
    memset(mj.partial, 0, (size_t)topk * (size_t)L * sizeof(float));
    cwick_pool_for_items(topk, &mj, nc_moe_experts_range);
    for (int64_t t = 0; t < topk; t++)
        for (int64_t r = 0; r < L; r++) acc[r] += mj.partial[t * L + r];
    free(mj.partial);
    if (nc_debug_on() && nc_nan_check(acc, L))
        fprintf(stderr, "nc MoE sub=%lld NaN in acc (expert stage)\n", (long long)sub);
    /* routed_expert_norm on the latent sum, then up_proj [H, L] -> hidden. */
    if (rn) nc_rmsnorm(acc, rn, acc, L, s->rms_norm_eps_f);
    if (gpuA) {
        const void *sw2p = (sw1 && sw2) ? (const void *)sw2 : NULL;
        if (cwick_metal_nc_moe_phaseB(up, sw2p, acc, f->fout, H, L, si_tail)) return;
    }
    nc_bf16_matvec(up, acc, f->fout, H, L);
    /* Shared expert (BF16 clamped relu2), fed by the ffn read.  Its width is
     * moe_intermediate_size * num_shared_experts (=4096 here), NOT the dense
     * FFN's intermediate_size (12288). */
    if (sw1 && sw2) {
        int64_t si = s->moe_intermediate_size * (s->num_shared_experts > 0
                                                  ? s->num_shared_experts : 1);
        nc_proj_matvec(f, sw1n, x, f->b, si, H);
        nc_relu2_vec(f->b, si, 16.0f);
        nc_proj_matvec(f, sw2n, f->b, f->sh, H, si);
        for (int64_t i = 0; i < H; i++) f->fout[i] += f->sh[i];
    }
    if (nc_debug_on() && nc_nan_check(f->fout, H))
        fprintf(stderr, "nc MoE sub=%lld NaN in output\n", (long long)sub);
}

/* ---- DSA full attention (dense form; top-k sparsity is an optimisation) ---- */
static void dsa_mixer(nc_forward *f, nc_block_state *st, int64_t sub,
                      const float *x, int64_t pos, float *out) {
    const cwick_model_spec *s = &f->m->spec;
    const int64_t H = s->hidden_size;
    char nm[192];
    const uint16_t *wq = (snprintf(nm,sizeof(nm),"layers.%lld.attention.wq.weight",(long long)sub), wbf(f->m,nm));
    const uint16_t *wk = (snprintf(nm,sizeof(nm),"layers.%lld.attention.wk.weight",(long long)sub), wbf(f->m,nm));
    const uint16_t *wv = (snprintf(nm,sizeof(nm),"layers.%lld.attention.wv.weight",(long long)sub), wbf(f->m,nm));
    const uint16_t *wo = (snprintf(nm,sizeof(nm),"layers.%lld.attention.wo.weight",(long long)sub), wbf(f->m,nm));
    if (!wq || !wk || !wv || !wo) { memset(out,0,(size_t)H*sizeof(float)); return; }
    char qn[192]; snprintf(qn,sizeof(qn),"layers.%lld.attention.wq.weight",(long long)sub);
    int64_t dim_q = nc_weight(f->m, qn)->rows;
    snprintf(qn,sizeof(qn),"layers.%lld.attention.wk.weight",(long long)sub);
    int64_t dim_kv = nc_weight(f->m, qn)->rows;
    /* Main sparse attention uses the model's n_heads/head_dim, NOT the
     * indexer geometry (index_n_heads/index_head_dim belong to the top-k
     * selector).  Checkpoint wq=4096=16*256, wk/wv=256=1*256. */
    int64_t nh = s->num_attention_heads > 0 ? s->num_attention_heads : 16;
    int64_t hd = dim_q / nh;
    if (hd <= 0) hd = s->head_dim;

    char wn[192];
    snprintf(wn, sizeof(wn), "layers.%lld.attention.wq.weight", (long long)sub);
    nc_proj_matvec(f, wn, x, f->b, dim_q, H);
    snprintf(wn, sizeof(wn), "layers.%lld.attention.wk.weight", (long long)sub);
    nc_proj_matvec(f, wn, x, f->c, dim_kv, H);
    snprintf(wn, sizeof(wn), "layers.%lld.attention.wv.weight", (long long)sub);
    nc_proj_matvec(f, wn, x, f->tmp, dim_kv, H);
    memcpy(st->kcache + (size_t)pos * dim_kv, f->c, (size_t)dim_kv * sizeof(float));
    memcpy(st->vcache + (size_t)pos * dim_kv, f->tmp, (size_t)dim_kv * sizeof(float));
    if (pos + 1 > st->kv_len) st->kv_len = pos + 1;

    if (dim_q > f->cap_inter) return;   /* contract: 4096 <= cap_inter */
    float *o = f->dsa_o; memset(o, 0, (size_t)dim_q * sizeof(float));
    int64_t nkv = s->num_key_value_heads > 0 ? s->num_key_value_heads : 1;
    /* MLA/GQA: all q heads share the single latent K/V row of width dim_kv. */
    for (int64_t h = 0; h < nh; h++) {
        const float *qh = f->b + h * hd;
        int64_t kh = (nkv == 1) ? 0 : h / (nh / nkv);
        float mx = -1e30f;
        for (int64_t t = 0; t <= pos; t++) {
            const float *kt = st->kcache + (size_t)t * dim_kv + kh * hd;
            float d = 0.0f;
            for (int64_t i = 0; i < hd && i < dim_kv; i++) d += qh[i] * kt[i];
            d /= sqrtf((float)hd);
            f->selbuf[t] = d; if (d > mx) mx = d;
        }
        float z = 0.0f;
        for (int64_t t = 0; t <= pos; t++) { f->selbuf[t] = expf(f->selbuf[t] - mx); z += f->selbuf[t]; }
        for (int64_t j = 0; j < hd && j < dim_kv; j++) {
            float a = 0.0f;
            for (int64_t t = 0; t <= pos; t++)
                a += f->selbuf[t] / z * st->vcache[(size_t)t * dim_kv + kh * hd + j];
            o[h * hd + j] = a;
        }
    }
    snprintf(wn, sizeof(wn), "layers.%lld.attention.wo.weight", (long long)sub);
    nc_proj_matvec(f, wn, o, out, H, dim_q);
}

/* ===================== batched (chunked) prefill ===================== */
/* The projections and the dense/shared FFN are read once per chunk and run as
 * GEMMs over the chunk's `P` tokens; the GDP recurrence, the causal conv and
 * the DSA attention stay sequential in token order because they carry state.
 * Streams are per-token, exactly as the single-token path rebuilds them each
 * step, so the state left behind matches a per-token prefill. */

static void ncb_gemm(const nc_model *m, const char *name, const float *x,
                     float *y, int64_t P, int64_t k, int64_t cols) {
    const uint16_t *w = wbf(m, name);
    if (!w) { memset(y, 0, (size_t)P * (size_t)cols * sizeof(float)); return; }
    /* Prefill GEMM on the Metal SIMD-matrix kernel when the shape suits it
     * (k%128==0, cols%64==0, m>=16, both buffers aligned). The bridge reads the
     * adopted shard view zero-copy and returns 0 for anything else, so a shape
     * it cannot serve simply falls through to the cache-tiled CPU path. */
    if (!getenv("CWICK_NC_NO_GPU")) {
        uint64_t _g0 = cwick_prof_ns();
        int _ok = cwick_metal_gemm_bf16(w, x, y, (uint32_t)k, (uint32_t)cols, (uint32_t)P);
        if (_ok) {
            g_prof_gpu_ms += (double)(cwick_prof_ns() - _g0) / 1e6;
            g_nc_gpu_gemms++;
            { uint64_t _rr = cwick_prof_ns();
              nc_bf_vec(y, P * cols);
              g_prof_round_ms += (double)(cwick_prof_ns() - _rr) / 1e6; }
            return;
        }
    }
    g_nc_cpu_gemms++;
    /* A small dequant tile keeps the f32 working copy in L2, so the GEMM reads
     * each BF16 weight once from DRAM (2 bytes) instead of paying a 4-byte
     * write + 4-byte read for a tile that spills. The default tile of the
     * shared helper (256 columns) is far too big for these k values. */
    int64_t tile = 256;
    const char *te = getenv("CWICK_NC_DEQTILE");
    if (te && *te) tile = strtoll(te, NULL, 0);
    if (tile < 1) tile = 1;
    uint64_t _c0 = cwick_prof_ns();
    cwick_gemm_bf16_tile(y, P, k, cols, x, w, tile);
    g_prof_cpu_ms += (double)(cwick_prof_ns() - _c0) / 1e6;
    /* The checkpoint's linears land in BF16; rounding the GEMM output keeps the
     * chunked path on the same grid as the per-token GEMV (which rounds each
     * row with nc_bf), so a chunk and a token walk produce the same logits. */
    nc_bf_vec(y, P * cols);
}

static void ncb_gemm(const nc_model *m, const char *name, const float *x,
                     float *y, int64_t P, int64_t k, int64_t cols);

/* Independent BF16 GEMMs sharing one GPU command buffer (one commit+wait).
 * Rounds each output to BF16 on success like ncb_gemm's GPU path. Returns 0
 * without writing on any ineligibility so callers can fall back to ncb_gemm. */
typedef struct {
    const char *name;
    const float *x;
    float *y;
    int64_t k, cols;
} ncb_gemm_item;

static int ncb_gemm_batchn(const nc_model *m, const ncb_gemm_item *items,
                           int n, int64_t P) {
    if (n <= 0 || n > 8) return 0;
    const uint16_t *w[8];
    for (int i = 0; i < n; i++) {
        w[i] = wbf(m, items[i].name);
        if (!w[i]) return 0;
    }
    uint64_t _b0 = cwick_prof_ns();
    void *gb = cwick_metal_gemm_bf16_batch_begin();
    if (!gb) return 0;
    int ok = 1;
    for (int i = 0; i < n && ok; i++)
        ok = cwick_metal_gemm_bf16_batch_add(gb, w[i], items[i].x, items[i].y,
                                             (uint32_t)items[i].k,
                                             (uint32_t)items[i].cols,
                                             (uint32_t)P) != 0;
    ok = ok && cwick_metal_gemm_bf16_batch_end(gb);
    g_prof_batch_ms += (double)(cwick_prof_ns() - _b0) / 1e6;
    g_prof_batch_n++;
    if (!ok) { g_prof_batch_fail++; return 0; }
    { uint64_t _rr = cwick_prof_ns();
      for (int i = 0; i < n; i++) nc_bf_vec(items[i].y, P * items[i].cols);
      g_prof_round_ms += (double)(cwick_prof_ns() - _rr) / 1e6; }
    return 1;
}

static void ncb_read_norm(const float *streams, int64_t P, int64_t nres,
                          int64_t H, const uint16_t *read_logit,
                          const uint16_t *norm_w, float *out, float eps) {
    float rl[8];
    for (int i = 0; i < nres; i++)
        rl[i] = read_logit ? cwick_bf16_to_f32(read_logit[i]) : 0.0f;
    for (int64_t t = 0; t < P; t++) {
        float *o = out + (size_t)t * H;
        nc_wide_read(streams + (size_t)t * nres * H, rl, nres, H, o);
        nc_rmsnorm(o, norm_w, o, H, eps);
    }
}

static void ncb_wide_write(float *streams, int64_t P, int64_t nres, int64_t H,
                           const float *upd, const uint16_t *wl,
                           const uint16_t *rt, float max_forget) {
    float wlv[8], rlv[8];
    for (int i = 0; i < nres; i++) {
        wlv[i] = wl ? cwick_bf16_to_f32(wl[i]) : 0.0f;
        rlv[i] = rt ? cwick_bf16_to_f32(rt[i]) : 0.0f;
    }
    for (int64_t t = 0; t < P; t++)
        nc_wide_write(streams + (size_t)t * nres * H, upd + (size_t)t * H,
                      wlv, rlv, nres, H, max_forget);
}

typedef struct {
    int64_t nq, nv, HH, dk, dv, qdim, kdim, vdim;
    int64_t P;
    const float *qraw, *kraw, *vraw, *dec, *bet;
    float *acc;
    const uint16_t *Alog, *dtb;
    float *ssm;
} ncb_delta_job;

/* One job owns one (value head, value row) recurrence and walks every token in
 * order: the SSM state row is per (head,row), so the tokens are sequential but
 * the nv*dv rows run in parallel. The previous version parallelised over
 * (token,head) and raced many tokens onto the same per-head state -- this is the
 * correct shape and is also faster (fewer, longer jobs). */
static void ncb_delta_range(void *argp, int64_t lo, int64_t hi) {
    ncb_delta_job *a = (ncb_delta_job *)argp;
    for (int64_t jp = lo; jp < hi; jp++) {
        int64_t vh = jp / a->dv, jj = jp % a->dv;
        int64_t kh = (a->nq == a->nv) ? vh : vh / (a->nv / a->nq);
        float a_log = cwick_bf16_to_f32(a->Alog[vh]);
        float dt = cwick_bf16_to_f32(a->dtb[vh]);
        float *s = a->ssm + (size_t)vh * a->dv * a->dk + (size_t)jj * a->dk;
        for (int64_t t = 0; t < a->P; t++) {
            const float *qb = a->qraw + (size_t)t * a->qdim;
            const float *kb = a->kraw + (size_t)t * a->kdim;
            const float *vb = a->vraw + (size_t)t * a->vdim;
            const float *db = a->dec + (size_t)t * a->nq;
            const float *bb = a->bet + (size_t)t * a->nq * a->HH;
            float g = -expf(a_log) * nc_softplus(db[vh] + dt);
            float decay = expf(g);
            for (int64_t h = 0; h < a->HH; h++) {
                const float *krow = kb + (size_t)(kh * a->HH + h) * a->dk;
                float val = vb[(size_t)(vh * a->HH + h) * a->dv + jj];
                float beta = 1.0f / (1.0f + expf(-bb[vh * a->HH + h]));
                float dcy = (h == 0) ? decay : 1.0f;
                float dot = 0.0f;
                for (int64_t i = 0; i < a->dk; i++) { s[i] *= dcy; dot += s[i] * krow[i]; }
                float delta = beta * (val - dot);
                for (int64_t i = 0; i < a->dk; i++) s[i] += krow[i] * delta;
            }
            float accv = 0.0f;
            for (int64_t i = 0; i < a->dk; i++) accv += s[i] * qb[kh * a->dk + i];
            a->acc[(size_t)t * (a->nv * a->dv) + vh * a->dv + jj] = accv;
        }
    }
}

typedef struct {
    nc_forward *f;
    int64_t sub, ei, L, E, topk;
    const int64_t *sel;
    const int32_t *jobt;
    const float *lat, *gatesc, *total;
    float *partial;
    float routed_scale;
} ncb_moe_job;

static void ncb_moe_range(void *argp, int64_t lo, int64_t hi) {
    ncb_moe_job *a = (ncb_moe_job *)argp;
    static _Thread_local float *b = NULL;
    static _Thread_local int64_t cap = 0;
    if (cap < a->ei) {
        float *p = (float *)realloc(b, (size_t)a->ei * sizeof(float));
        if (!p) abort();
        b = p; cap = a->ei;
    }
    for (int64_t j = lo; j < hi; j++) {
        int64_t t = a->jobt[j], e = a->sel[j];
        char wn[192];
        snprintf(wn, sizeof(wn), "layers.%lld.experts.%lld.w1.weight", (long long)a->sub, (long long)e);
        const cwick_st_tensor *we1 = nc_weight(a->f->m, wn);
        snprintf(wn, sizeof(wn), "layers.%lld.experts.%lld.w1.weight_scale", (long long)a->sub, (long long)e);
        const cwick_st_tensor *ws1 = nc_weight(a->f->m, wn);
        snprintf(wn, sizeof(wn), "layers.%lld.experts.%lld.w2.weight", (long long)a->sub, (long long)e);
        const cwick_st_tensor *we2 = nc_weight(a->f->m, wn);
        snprintf(wn, sizeof(wn), "layers.%lld.experts.%lld.w2.weight_scale", (long long)a->sub, (long long)e);
        const cwick_st_tensor *ws2 = nc_weight(a->f->m, wn);
        if (!we1 || !we2 || !ws1 || !ws2) continue;
        mxfp4_gemv_rows((const uint8_t *)we1->data, (const uint8_t *)ws1->data,
                        a->lat + (size_t)t * a->L, b, 0, (int)a->ei, (int)a->L);
        { uint64_t _rl = cwick_prof_ns(); nc_relu2_vec(b, a->ei, 16.0f); __sync_fetch_and_add(&g_prof_relu_ns, (long)(cwick_prof_ns() - _rl)); }
        float factor = (a->gatesc[(size_t)t * a->E + e] / a->total[t]) * a->routed_scale;
        float *out = a->partial + (size_t)j * a->L;
        mxfp4_gemv_rows((const uint8_t *)we2->data, (const uint8_t *)ws2->data,
                        b, out, 0, (int)a->L, (int)a->ei);
        for (int64_t r = 0; r < a->L; r++) out[r] *= factor;
    }
}

/* Grouped expert path: sort the chunk's (token,expert) jobs by expert so each
 * expert's MXFP4 matrices are read once for all tokens routed to it. A chunk
 * of P=128 with topk=10 touches ~470 of 512 experts, so the reuse factor is
 * ~2.7x in weight bytes (and far more at larger chunks). */
typedef struct {
    nc_forward *f;
    int64_t sub, ei, L, E;
    const int32_t *jobt;      /* job -> token */
    const int32_t *order;     /* grouped order: job indices */
    const int64_t *jexp;      /* expert per work item */
    const int32_t *js0;       /* start into order */
    const int32_t *jk;        /* tokens per item (1..4) */
    const float *lat, *gatesc, *totv;
    float *partial;
    float routed_scale;
} ncb_moe_gjob;

static void ncb_moe_group_range(void *argp, int64_t lo, int64_t hi) {
    ncb_moe_gjob *a = (ncb_moe_gjob *)argp;
    static _Thread_local float *xb = NULL, *bb = NULL, *yb = NULL;
    static _Thread_local int64_t capk = 0, cape = 0;
    for (int64_t ji = lo; ji < hi; ji++) {
        int64_t e = a->jexp[ji];
        int64_t s0 = a->js0[ji];
        int64_t K = a->jk[ji];
        if (K <= 0) continue;
        if (K > capk) {
            float *p1 = (float *)realloc(xb, (size_t)K * (size_t)a->L * sizeof(float));
            float *p2 = (float *)realloc(yb, (size_t)K * (size_t)a->L * sizeof(float));
            if (!p1 || !p2) abort();
            xb = p1; yb = p2; capk = K;
        }
        if (K * a->ei > cape) {
            float *p3 = (float *)realloc(bb, (size_t)K * (size_t)a->ei * sizeof(float));
            if (!p3) abort();
            bb = p3; cape = K * a->ei;
        }
        for (int64_t q = 0; q < K; q++) {
            int64_t t = a->jobt[a->order[s0 + q]];
            memcpy(xb + (size_t)q * (size_t)a->L,
                   a->lat + (size_t)t * (size_t)a->L,
                   (size_t)a->L * sizeof(float));
        }
        char wn[192];
        snprintf(wn, sizeof(wn), "layers.%lld.experts.%lld.w1.weight", (long long)a->sub, (long long)e);
        const cwick_st_tensor *we1 = nc_weight(a->f->m, wn);
        snprintf(wn, sizeof(wn), "layers.%lld.experts.%lld.w1.weight_scale", (long long)a->sub, (long long)e);
        const cwick_st_tensor *ws1 = nc_weight(a->f->m, wn);
        snprintf(wn, sizeof(wn), "layers.%lld.experts.%lld.w2.weight", (long long)a->sub, (long long)e);
        const cwick_st_tensor *we2 = nc_weight(a->f->m, wn);
        snprintf(wn, sizeof(wn), "layers.%lld.experts.%lld.w2.weight_scale", (long long)a->sub, (long long)e);
        const cwick_st_tensor *ws2 = nc_weight(a->f->m, wn);
        if (!we1 || !we2 || !ws1 || !ws2) continue;
        mxfp4_gemv_rows_k((const uint8_t *)we1->data, (const uint8_t *)ws1->data,
                          xb, bb, 0, (int)a->ei, (int)a->L, (int)K);
        { uint64_t _rl = cwick_prof_ns(); nc_relu2_vec(bb, K * a->ei, 16.0f); __sync_fetch_and_add(&g_prof_relu_ns, (long)(cwick_prof_ns() - _rl)); }
        mxfp4_gemv_rows_k((const uint8_t *)we2->data, (const uint8_t *)ws2->data,
                          bb, yb, 0, (int)a->L, (int)a->ei, (int)K);
        for (int64_t q = 0; q < K; q++) {
            int64_t j = a->order[s0 + q];
            int64_t t = a->jobt[j];
            float factor = (a->gatesc[(size_t)t * a->E + e] / a->totv[t]) *
                           a->routed_scale;
            float *out = a->partial + (size_t)j * (size_t)a->L;
            const float *src = yb + (size_t)q * (size_t)a->L;
#if defined(__aarch64__)
            int64_t r = 0;
            float32x4_t fv = vdupq_n_f32(factor);
            for (; r + 4 <= a->L; r += 4)
                vst1q_f32(out + r, vmulq_f32(vld1q_f32(src + r), fv));
            for (; r < a->L; r++) out[r] = src[r] * factor;
#else
            for (int64_t r = 0; r < a->L; r++) out[r] = src[r] * factor;
#endif
        }
    }
}

/* GPU MXFP4 expert stage for one MoE block: two packed-expert batches (w1, then
 * w2 after the clamped-ReLU), each landed once per group of <=128 (token,expert)
 * items. Returns 1 when every item ran on the GPU, 0 to let the caller run the
 * CPU NEON kernel (nothing is written on 0). `Bbuf` is [P*topk][ei] scratch. */
static int ncb_moe_gpu(nc_forward *f, int64_t sub, int64_t ei, int64_t L,
                       int64_t E, int64_t topk, const int64_t *sel,
                       const int32_t *jobt, const float *lat,
                       const float *gatesc, const float *totv, float *partial,
                       float *Bbuf, int64_t P) {
    if (!getenv("CWICK_NC_GPU_EXPERT") || !cwick_metal_ik_packed_ready())
        return 0;
    const int64_t NJ = P * topk;
    for (int64_t g0 = 0; g0 < NJ;) {
        void *bb = cwick_metal_ik_packed_batch_begin();
        if (!bb) return 0;
        int64_t g1 = g0; int64_t cnt = 0;
        while (g1 < NJ && cnt < 128) {
            int64_t t = jobt[g1], e = sel[g1];
            char wn[192];
            snprintf(wn, sizeof(wn), "layers.%lld.experts.%lld.w1.weight", (long long)sub, (long long)e);
            const cwick_st_tensor *we1 = nc_weight(f->m, wn);
            snprintf(wn, sizeof(wn), "layers.%lld.experts.%lld.w1.weight_scale", (long long)sub, (long long)e);
            const cwick_st_tensor *ws1 = nc_weight(f->m, wn);
            if (!we1 || !ws1) goto fail;
            if (!cwick_metal_ik_packed_batch_add(bb, we1->data, ws1->data, 1.0f,
                                                 lat + t * L, Bbuf + g1 * ei,
                                                 (uint32_t)L, (uint32_t)ei, 0, 3))
                goto fail_add;
            g1++; cnt++;
        }
        if (!cwick_metal_ik_packed_batch_end(bb)) goto fail_end;
        g0 = g1;
    }
    for (int64_t j = 0; j < NJ; j++) {
        float *b = Bbuf + j * ei;
        nc_relu2_vec(b, ei, 16.0f);
    }
    for (int64_t g0 = 0; g0 < NJ;) {
        void *bb = cwick_metal_ik_packed_batch_begin();
        if (!bb) return 0;
        int64_t g1 = g0; int64_t cnt = 0;
        while (g1 < NJ && cnt < 128) {
            int64_t e = sel[g1];
            char wn[192];
            snprintf(wn, sizeof(wn), "layers.%lld.experts.%lld.w2.weight", (long long)sub, (long long)e);
            const cwick_st_tensor *we2 = nc_weight(f->m, wn);
            snprintf(wn, sizeof(wn), "layers.%lld.experts.%lld.w2.weight_scale", (long long)sub, (long long)e);
            const cwick_st_tensor *ws2 = nc_weight(f->m, wn);
            if (!we2 || !ws2 ||
                !cwick_metal_ik_packed_batch_add(bb, we2->data, ws2->data, 1.0f,
                                                 Bbuf + g1 * ei, partial + g1 * L,
                                                 (uint32_t)ei, (uint32_t)L, 0, 3))
                return 0;
            g1++; cnt++;
        }
        if (!cwick_metal_ik_packed_batch_end(bb)) return 0;
        g0 = g1;
    }
    for (int64_t j = 0; j < NJ; j++) {
        int64_t t = jobt[j], e = sel[j];
        float factor = (gatesc[(size_t)t * E + e] / totv[t]) * f->m->spec.routed_scale;
        float *o = partial + j * L;
        for (int64_t r = 0; r < L; r++) o[r] *= factor;
    }
    return 1;
fail_add:
fail_end:
fail:
    return 0;
}

static void ncb_gdp_mixer(nc_forward *f, nc_block_state *st, int64_t sub,
                          const float *xs, float *mo, int64_t P,
                          float *qraw, float *kraw, float *vraw, float *dec,
                          float *bet, float *gacc, float *acc) {
    const cwick_model_spec *s = &f->m->spec;
    const int64_t H = s->hidden_size;
    const int64_t nq = s->gdp_qk_heads, nv = s->gdp_v_heads;
    const int64_t dk = s->gdp_qk_head_dim, dv = s->gdp_v_head_dim;
    const int64_t HH = s->num_householder;
    char nm[192];
#define NB(sfx) (snprintf(nm, sizeof(nm), "layers.%lld.attention." sfx, (long long)sub), wbf(f->m, nm))
    const uint16_t *wq = NB("wq.weight"), *wk = NB("wk.weight");
    const uint16_t *wv = NB("wv.weight");
    const uint16_t *wog = NB("wo_gate.weight"), *onorm = NB("o_norm.weight");
    const uint16_t *wdec = NB("w_decay.weight"), *wbeta = NB("w_beta.weight");
    const uint16_t *wqc = NB("q_conv1d.weight"), *wkc = NB("k_conv1d.weight");
    const uint16_t *wvc = NB("v_conv1d.weight");
    const uint16_t *Alog = NB("decay.A_log"), *dtb = NB("decay.dt_bias");
#undef NB
    const int64_t kdim = nv * HH * dk, vdim = nv * HH * dv, qdim = nq * dk;
    /* q/k/v + gate all read xs, so they share one GPU command buffer (Step 2:
     * batched MMA). On any ineligibility the batch is discarded and each runs
     * through ncb_gemm (which itself tries the single GPU GEMM then the CPU). */
    bool gb_ok = false;
    uint64_t _mb0 = cwick_prof_ns();
    {
        void *gb = cwick_metal_gemm_bf16_batch_begin();
        if (gb && wq && wk && wv) {
            bool a = cwick_metal_gemm_bf16_batch_add(gb, wq, xs, qraw, H, qdim, P) != 0;
            bool b2 = cwick_metal_gemm_bf16_batch_add(gb, wk, xs, kraw, H, kdim, P) != 0;
            bool c = cwick_metal_gemm_bf16_batch_add(gb, wv, xs, vraw, H, vdim, P) != 0;
            bool d3 = !wog || cwick_metal_gemm_bf16_batch_add(gb, wog, xs, gacc, H, nv * dv, P) != 0;
            uint64_t _b0 = cwick_prof_ns();
            bool be = a && b2 && c && d3 && cwick_metal_gemm_bf16_batch_end(gb);
            g_prof_batch_ms += (double)(cwick_prof_ns() - _b0) / 1e6;
            g_prof_batch_n++;
            if (be) gb_ok = true; else g_prof_batch_fail++;
        }
    }
    g_prof_mixb_ms += (double)(cwick_prof_ns() - _mb0) / 1e6;
    if (gb_ok) {
        uint64_t _r0 = cwick_prof_ns();
        nc_bf_vec(qraw, P * qdim);
        nc_bf_vec(kraw, P * kdim);
        nc_bf_vec(vraw, P * vdim);
        if (wog) nc_bf_vec(gacc, P * nv * dv);
        g_prof_round_ms += (double)(cwick_prof_ns() - _r0) / 1e6;
    } else {
        snprintf(nm, sizeof(nm), "layers.%lld.attention.wq.weight", (long long)sub);
        ncb_gemm(f->m, nm, xs, qraw, P, H, qdim);
        snprintf(nm, sizeof(nm), "layers.%lld.attention.wk.weight", (long long)sub);
        ncb_gemm(f->m, nm, xs, kraw, P, H, kdim);
        snprintf(nm, sizeof(nm), "layers.%lld.attention.wv.weight", (long long)sub);
        ncb_gemm(f->m, nm, xs, vraw, P, H, vdim);
        if (wog) {
            snprintf(nm, sizeof(nm), "layers.%lld.attention.wo_gate.weight", (long long)sub);
            ncb_gemm(f->m, nm, xs, gacc, P, H, nv * dv);
        }
    }
    uint64_t _mg0 = cwick_prof_ns();
    snprintf(nm, sizeof(nm), "layers.%lld.attention.w_decay.weight", (long long)sub);
    if (wdec) ncb_gemm(f->m, nm, xs, dec, P, H, nq);
    else memset(dec, 0, (size_t)P * nq * sizeof(float));
    snprintf(nm, sizeof(nm), "layers.%lld.attention.w_beta.weight", (long long)sub);
    if (wbeta) ncb_gemm(f->m, nm, xs, bet, P, H, nq * HH);
    else memset(bet, 0, (size_t)P * nq * HH * sizeof(float));
    g_prof_mixg_ms += (double)(cwick_prof_ns() - _mg0) / 1e6;
    const float qscale = 1.0f / sqrtf((float)dk);
    uint64_t _cv = cwick_prof_ns();
    for (int64_t t = 0; t < P; t++) {
        float *qb = qraw + (size_t)t * qdim;
        float *kb = kraw + (size_t)t * kdim;
        float *vb = vraw + (size_t)t * vdim;
        if (wqc) conv1d_step(wqc, qdim, st->conv_q, qb, qb);
        if (wkc) conv1d_step(wkc, kdim, st->conv_k, kb, kb);
        if (wvc) conv1d_step(wvc, vdim, st->conv_v, vb, vb);
        for (int64_t h = 0; h < nq; h++) {
            nc_l2norm_inplace(qb + h * dk, dk, s->rms_norm_eps_f);
            for (int64_t i = 0; i < dk; i++) qb[h * dk + i] *= qscale;
        }
        for (int64_t i = 0; i < nv * HH; i++)
            nc_l2norm_inplace(kb + i * dk, dk, s->rms_norm_eps_f);
    }
    g_prof_conv_ms += (double)(cwick_prof_ns() - _cv) / 1e6;
    ncb_delta_job dj = { nq, nv, HH, dk, dv, qdim, kdim, vdim, P,
                         qraw, kraw, vraw, dec, bet, acc, Alog, dtb, st->ssm };
    { uint64_t _dl = cwick_prof_ns();
      cwick_pool_for_items(nv * dv, &dj, ncb_delta_range);
      g_prof_delta_ms += (double)(cwick_prof_ns() - _dl) / 1e6; }
    {
    uint64_t _ga = cwick_prof_ns();
    for (int64_t t = 0; t < P; t++) {
        float *a2 = acc + (size_t)t * nv * dv;
        float *g2 = gacc + (size_t)t * nv * dv;
        if (wog) {
            const int64_t nd = nv * dv;
#if defined(__APPLE__)
            if (nd <= 8192) {
                float xneg[8192];
                int64_t i = 0;
#if defined(__aarch64__)
                for (; i + 4 <= nd; i += 4)
                    vst1q_f32(xneg + i, vnegq_f32(vld1q_f32(g2 + i)));
#endif
                for (; i < nd; i++) xneg[i] = -g2[i];
                int cnt = (int)nd;
                extern void vvexpf(float *, const float *, const int *);
                vvexpf(xneg, xneg, &cnt);
#if defined(__aarch64__)
                float32x4_t one = vdupq_n_f32(1.0f);
                i = 0;
                for (; i + 4 <= nd; i += 4) {
                    float32x4_t g = vld1q_f32(g2 + i);
                    float32x4_t e = vld1q_f32(xneg + i);
                    float32x4_t silu = vdivq_f32(g, vaddq_f32(one, e));
                    vst1q_f32(a2 + i, vmulq_f32(vld1q_f32(a2 + i), silu));
                }
#endif
                for (; i < nd; i++) a2[i] *= g2[i] / (1.0f + xneg[i]);
            } else
#endif
            for (int64_t i = 0; i < nv * dv; i++) a2[i] *= nc_silu(g2[i]);
        }
        for (int64_t vh = 0; vh < nv; vh++) {
            float *tp = a2 + vh * dv;
            double ss = 0.0;
            for (int64_t j = 0; j < dv; j++) ss += (double)tp[j] * tp[j];
            float inv = 1.0f / sqrtf((float)(ss / dv) + s->rms_norm_eps_f);
            for (int64_t j = 0; j < dv; j++) {
                tp[j] = tp[j] * inv * (onorm ? cwick_bf16_to_f32(onorm[vh * dv + j]) : 1.0f);
                tp[j] = nc_bf(tp[j]);
            }
        }
    }
    g_prof_gdpaux_ms += (double)(cwick_prof_ns() - _ga) / 1e6;
    }
    { uint64_t _mg1 = cwick_prof_ns();
      snprintf(nm, sizeof(nm), "layers.%lld.attention.wo.weight", (long long)sub);
      ncb_gemm(f->m, nm, acc, mo, P, nv * dv, H);
      g_prof_mixg_ms += (double)(cwick_prof_ns() - _mg1) / 1e6; }
}

static void ncb_dsa_mixer(nc_forward *f, nc_block_state *st, int64_t sub,
                          const float *xs, int64_t pos0, float *mo, int64_t P,
                          float *dqb, float *dkv, float *dvv, float *dout) {
    const cwick_model_spec *s = &f->m->spec;
    const int64_t H = s->hidden_size;
    char nm[192];
    snprintf(nm, sizeof(nm), "layers.%lld.attention.wq.weight", (long long)sub);
    int64_t dim_q = nc_weight(f->m, nm)->rows;
    snprintf(nm, sizeof(nm), "layers.%lld.attention.wk.weight", (long long)sub);
    int64_t dim_kv = nc_weight(f->m, nm)->rows;
    int64_t nh = s->num_attention_heads > 0 ? s->num_attention_heads : 16;
    int64_t hd = dim_q / nh;
    if (hd <= 0) hd = s->head_dim;
    snprintf(nm, sizeof(nm), "layers.%lld.attention.wq.weight", (long long)sub);
    /* q/k/v read xs, so one GPU command buffer for the three (batched MMA). */
    char dqn[192], dkn[192], dvn[192];
    snprintf(dqn, sizeof(dqn), "layers.%lld.attention.wq.weight", (long long)sub);
    snprintf(dkn, sizeof(dkn), "layers.%lld.attention.wk.weight", (long long)sub);
    snprintf(dvn, sizeof(dvn), "layers.%lld.attention.wv.weight", (long long)sub);
    const uint16_t *dwq = wbf(f->m, dqn), *dwk = wbf(f->m, dkn), *dwv = wbf(f->m, dvn);
    bool dsa_gb = false;
    uint64_t _db0 = cwick_prof_ns();
    {
        void *gb = cwick_metal_gemm_bf16_batch_begin();
        if (gb && dwq && dwk && dwv) {
            bool a = cwick_metal_gemm_bf16_batch_add(gb, dwq, xs, dqb, H, dim_q, P) != 0;
            bool b2 = cwick_metal_gemm_bf16_batch_add(gb, dwk, xs, dkv, H, dim_kv, P) != 0;
            bool c = cwick_metal_gemm_bf16_batch_add(gb, dwv, xs, dvv, H, dim_kv, P) != 0;
            uint64_t _b0 = cwick_prof_ns();
            bool be = a && b2 && c && cwick_metal_gemm_bf16_batch_end(gb);
            g_prof_batch_ms += (double)(cwick_prof_ns() - _b0) / 1e6;
            g_prof_batch_n++;
            if (be) dsa_gb = true; else g_prof_batch_fail++;
        }
    }
    g_prof_dsab_ms += (double)(cwick_prof_ns() - _db0) / 1e6;
    if (dsa_gb) {
        nc_bf_vec(dqb, P * dim_q);
        nc_bf_vec(dkv, P * dim_kv);
        nc_bf_vec(dvv, P * dim_kv);
    } else {
        ncb_gemm(f->m, dqn, xs, dqb, P, H, dim_q);
        ncb_gemm(f->m, dkn, xs, dkv, P, H, dim_kv);
        ncb_gemm(f->m, dvn, xs, dvv, P, H, dim_kv);
    }
    for (int64_t t = 0; t < P; t++) {
        int64_t p = pos0 + t;
        memcpy(st->kcache + (size_t)p * dim_kv, dkv + (size_t)t * dim_kv,
               (size_t)dim_kv * sizeof(float));
        memcpy(st->vcache + (size_t)p * dim_kv, dvv + (size_t)t * dim_kv,
               (size_t)dim_kv * sizeof(float));
    }
    if (pos0 + P > st->kv_len) st->kv_len = pos0 + P;
    int64_t nkv = s->num_key_value_heads > 0 ? s->num_key_value_heads : 1;
    /* Attention over the chunk is O(n^2); run it as BLAS GEMMs (score and
     * output) instead of the scalar loop when the geometry allows it (one KV
     * head whose width equals the head dim, which is this checkpoint's DSA
     * layout). This is what keeps a 1.4K-token image prefill from spending
     * minutes in the sparse-attention layers. */
    if (nkv == 1 && dim_kv == hd) {
        const int64_t L = pos0 + P;
        const float scale = 1.0f / sqrtf((float)hd);
        uint64_t _ds = cwick_prof_ns();
        float *qh_buf = (float *)cwick_xmalloc((size_t)P * hd * sizeof(float));
        float *oh_buf = (float *)cwick_xmalloc((size_t)P * hd * sizeof(float));
        float *scores = (float *)cwick_xmalloc((size_t)P * (size_t)L * sizeof(float));
        for (int64_t h = 0; h < nh; h++) {
            for (int64_t t = 0; t < P; t++)
                memcpy(qh_buf + (size_t)t * hd, dqb + (size_t)t * dim_q + h * hd,
                       (size_t)hd * sizeof(float));
            /* scores[P][L] = Qh[P][hd] @ K[L][hd]^T */
            cwick_gemm_f32(scores, P, hd, L, qh_buf, st->kcache);
            for (int64_t t = 0; t < P; t++) {
                int64_t pos = pos0 + t;
                float *sc = scores + (size_t)t * L;
                float mx = -1e30f;
                for (int64_t j = 0; j < L; j++) {
                    if (j <= pos) { sc[j] *= scale; if (sc[j] > mx) mx = sc[j]; }
                    else sc[j] = -1e30f;
                }
                double z = 0.0;
                for (int64_t j = 0; j <= pos; j++) { sc[j] = expf(sc[j] - mx); z += sc[j]; }
                float inv = (float)(1.0 / (z > 0.0 ? z : 1.0));
                for (int64_t j = 0; j <= pos; j++) sc[j] *= inv;
                /* The output GEMM sums over all L columns, so the masked tail
                 * must be zeroed, not left at -1e30. */
                for (int64_t j = pos + 1; j < L; j++) sc[j] = 0.0f;
            }
            /* out_h[P][hd] = scores[P][L] @ V[L][hd]  (V row-major [L][hd]) */
            cwick_gemm_f32_nn(oh_buf, P, L, hd, scores, st->vcache);
            for (int64_t t = 0; t < P; t++)
                memcpy(dout + (size_t)t * dim_q + h * hd,
                       oh_buf + (size_t)t * hd, (size_t)hd * sizeof(float));
        }
        free(qh_buf); free(oh_buf); free(scores);
        g_prof_dsa_ms += (double)(cwick_prof_ns() - _ds) / 1e6;
    } else {
    for (int64_t t = 0; t < P; t++) {
        int64_t pos = pos0 + t;
        const float *qb = dqb + (size_t)t * dim_q;
        float *o = dout + (size_t)t * dim_q;
        for (int64_t h = 0; h < nh; h++) {
            const float *qh = qb + h * hd;
            int64_t kh = (nkv == 1) ? 0 : h / (nh / nkv);
            float mx = -1e30f;
            for (int64_t tt = 0; tt <= pos; tt++) {
                const float *kt = st->kcache + (size_t)tt * dim_kv + kh * hd;
                float d = 0.0f;
                for (int64_t i = 0; i < hd && i < dim_kv; i++) d += qh[i] * kt[i];
                d /= sqrtf((float)hd);
                f->selbuf[tt] = d; if (d > mx) mx = d;
            }
            float z = 0.0f;
            for (int64_t tt = 0; tt <= pos; tt++) { f->selbuf[tt] = expf(f->selbuf[tt] - mx); z += f->selbuf[tt]; }
            for (int64_t j = 0; j < hd && j < dim_kv; j++) {
                float a = 0.0f;
                for (int64_t tt = 0; tt <= pos; tt++)
                    a += f->selbuf[tt] / z * st->vcache[(size_t)tt * dim_kv + kh * hd + j];
                o[h * hd + j] = a;
            }
        }
    }
    }
    { uint64_t _dg0 = cwick_prof_ns();
      snprintf(nm, sizeof(nm), "layers.%lld.attention.wo.weight", (long long)sub);
      ncb_gemm(f->m, nm, dout, mo, P, dim_q, H);
      g_prof_dsag_ms += (double)(cwick_prof_ns() - _dg0) / 1e6; }
}

cwick_status nc_forward_prefill(nc_forward *f, const uint32_t *tokens, int64_t n,
                                int64_t pos0, const float *img_embeds,
                                int64_t img_tokens, int64_t *img_used,
                                uint32_t image_token_id, float *logits_last,
                                cwick_error *err) {
    (void)err;
    g_prof_gpu_ms = 0; g_prof_cpu_ms = 0; g_prof_mix_ms = 0; g_prof_ffn_ms = 0; g_prof_conv_ms = 0; g_prof_delta_ms = 0; g_prof_dsa_ms = 0;
    g_prof_batch_ms = 0; g_prof_expert_ms = 0; g_prof_wide_ms = 0; g_prof_batch_n = 0; g_prof_batch_fail = 0;
    g_prof_grp_ng = 0; g_prof_grp_maxk = 0; g_prof_grp_jobs = 0;
    g_prof_relu_ns = 0; g_prof_relu_ms = 0; g_prof_gdpaux_ms = 0; g_prof_router_ms = 0; g_prof_reduce_ms = 0; g_prof_head_ms = 0; g_prof_seed_ms = 0; g_prof_round_ms = 0;
    g_prof_mixb_ms = 0; g_prof_mixg_ms = 0; g_prof_dsab_ms = 0; g_prof_dsag_ms = 0;
    g_prof_moea_ms = 0; g_prof_moeb_ms = 0; g_prof_dense_ms = 0;
    cwick_metal_gpu_busy_reset();
    if (!f || !f->ready || !tokens || n <= 0) return CWICK_ERR_CONTRACT;
    const cwick_model_spec *s = &f->m->spec;
    const int64_t H = s->hidden_size;
    const int64_t nres = s->num_residuals;
    int64_t P = n;
    const int64_t cap_inter = s->intermediate_size > s->moe_intermediate_size
                              ? s->intermediate_size : s->moe_intermediate_size;
    const int64_t cap_l = s->routed_expert_hidden_size;
    const int64_t cap_g = s->num_experts;
    const int64_t topk = s->num_experts_per_token;
    const int64_t qcap = s->gdp_qk_heads * s->gdp_qk_head_dim;
    const int64_t kcap = s->gdp_v_heads * s->num_householder * s->gdp_qk_head_dim;
    const int64_t vcap = s->gdp_v_heads * s->num_householder * s->gdp_v_head_dim;
    const int64_t dqcap = s->num_attention_heads * s->head_dim > 0
                          ? s->num_attention_heads * s->head_dim : H;
    const int64_t dkvcap = s->head_dim * (s->num_key_value_heads > 0
                                          ? s->num_key_value_heads : 1);
    size_t fsz = (size_t)P * (size_t)H;
    float *xs = cwick_xmalloc(fsz * sizeof(float));
    float *sc = cwick_xmalloc(fsz * sizeof(float));
    float *fn = cwick_xmalloc(fsz * sizeof(float));
    float *mo = cwick_xmalloc(fsz * sizeof(float));
    float *fout = cwick_xmalloc(fsz * sizeof(float));
    float *sh = cwick_xmalloc(fsz * sizeof(float));
    float *streams = cwick_xmalloc((size_t)P * nres * H * sizeof(float));
    float *qraw = cwick_xmalloc((size_t)P * qcap * sizeof(float));
    float *kraw = cwick_xmalloc((size_t)P * kcap * sizeof(float));
    float *vraw = cwick_xmalloc((size_t)P * vcap * sizeof(float));
    float *dec = cwick_xmalloc((size_t)P * s->gdp_qk_heads * sizeof(float));
    float *bet = cwick_xmalloc((size_t)P * s->gdp_qk_heads * s->num_householder * sizeof(float));
    float *gacc = cwick_xmalloc((size_t)P * s->gdp_v_heads * s->gdp_v_head_dim * sizeof(float));
    float *acc = cwick_xmalloc((size_t)P * s->gdp_v_heads * s->gdp_v_head_dim * sizeof(float));
    float *bb = cwick_xmalloc((size_t)P * cap_inter * sizeof(float));
    float *lat = cwick_xmalloc((size_t)P * cap_l * sizeof(float));
    float *routacc = cwick_xmalloc((size_t)P * cap_l * sizeof(float));
    float *gatesc = cwick_xmalloc((size_t)P * cap_g * sizeof(float));
    float *totv = cwick_xmalloc((size_t)P * sizeof(float));
    float *dqb = cwick_xmalloc((size_t)P * dqcap * sizeof(float));
    float *dkv = cwick_xmalloc((size_t)P * dkvcap * sizeof(float));
    float *dvv = cwick_xmalloc((size_t)P * dkvcap * sizeof(float));
    float *dout = cwick_xmalloc((size_t)P * dqcap * sizeof(float));
    int64_t *sel = cwick_xmalloc((size_t)P * topk * sizeof(int64_t));
    int32_t *jobt = cwick_xmalloc((size_t)P * topk * sizeof(int32_t));
    float *partial = cwick_xmalloc((size_t)P * topk * cap_l * sizeof(float));
    int32_t *ge_cnt = cwick_xmalloc((size_t)(cap_g + 1) * sizeof(int32_t));
    int32_t *ge_off = cwick_xmalloc((size_t)(cap_g + 1) * sizeof(int32_t));
    int32_t *ge_cur = cwick_xmalloc((size_t)(cap_g + 1) * sizeof(int32_t));
    int32_t *ge_ord = cwick_xmalloc((size_t)P * topk * sizeof(int32_t));
    int32_t *ge_gof = cwick_xmalloc((size_t)(cap_g + 1) * sizeof(int32_t));
    int64_t *ge_exp = cwick_xmalloc((size_t)(cap_g + 1) * sizeof(int64_t));
    int64_t *ge_jexp = cwick_xmalloc((size_t)P * topk * sizeof(int64_t));
    int32_t *ge_js0 = cwick_xmalloc((size_t)P * topk * sizeof(int32_t));
    int32_t *ge_jk = cwick_xmalloc((size_t)P * topk * sizeof(int32_t));
    float *Bbuf = getenv("CWICK_NC_GPU_EXPERT")
        ? cwick_xmalloc((size_t)P * topk * (size_t)s->moe_intermediate_size * sizeof(float))
        : NULL;
    const float eps = s->rms_norm_eps_f;
    const float mf = s->residual_max_forget;
    const cwick_st_tensor *emb = nc_weight(f->m, "tok_embeddings.weight");
    cwick_status status = CWICK_OK;
    if (!emb) { status = CWICK_ERR_CONTRACT; goto out; }

    /* Seed each token's streams from its embedding (image tokens take the
     * vision adapter vector instead, consumed in order). */
    uint64_t _sd0 = cwick_prof_ns();
    for (int64_t t = 0; t < P; t++) {
        float *e = xs + (size_t)t * H;
        nc_bf16_row((const uint16_t *)emb->data + (size_t)tokens[t] * H, e, H);
        if (img_embeds && img_used && *img_used < img_tokens &&
            tokens[t] == image_token_id) {
            memcpy(e, img_embeds + (size_t)(*img_used) * H, (size_t)H * sizeof(float));
            (*img_used)++;
        }
        for (int64_t ss2 = 0; ss2 < nres; ss2++)
            memcpy(streams + ((size_t)t * nres + ss2) * H, e, (size_t)H * sizeof(float));
    }
    g_prof_seed_ms += (double)(cwick_prof_ns() - _sd0) / 1e6;

    for (int64_t k = 0; k < f->n_blocks; k++) {
        nc_block_desc *d = &f->desc[k];
        nc_block_state *st = &f->bs[k];
        char nm[192];
        snprintf(nm, sizeof(nm), "layers.%lld.attention_norm.weight", (long long)d->mixer_sub);
        const uint16_t *attn_norm = wbf(f->m, nm);
        snprintf(nm, sizeof(nm), "layers.%lld.attention_connection.reader.read_logit", (long long)d->mixer_sub);
        uint64_t _rn0 = cwick_prof_ns();
        ncb_read_norm(streams, P, nres, H, wbf(f->m, nm), attn_norm, xs, eps);
        g_prof_wide_ms += (double)(cwick_prof_ns() - _rn0) / 1e6;
        /* Verify taps: xs now holds the post-block readout of block k-1 for
         * every row; capture it when that block is a configured tap. */
        if (f->n_taps && f->vfy_taps && k > 0) {
            for (int ti = 0; ti < f->n_taps; ti++) {
                if (f->tap_layers[ti] != k - 1) continue;
                for (int64_t t = 0; t < P; t++)
                    memcpy(f->vfy_taps + ((size_t)t * f->n_taps + ti) * H,
                           xs + (size_t)t * H, (size_t)H * sizeof(float));
            }
        }
        if (d->ffn_kind == 2) {
            snprintf(nm, sizeof(nm), "layers.%lld.shortcut_moe_reader.read_logit", (long long)d->mixer_sub);
            const uint16_t *srl = wbf(f->m, nm);
            snprintf(nm, sizeof(nm), "layers.%lld.shortcut_moe_pre_norm.weight", (long long)d->mixer_sub);
            ncb_read_norm(streams, P, nres, H, srl, wbf(f->m, nm), sc, eps);
        }
        uint64_t _mt = cwick_prof_ns();
        if (d->mixer_kind == 0)
            ncb_gdp_mixer(f, st, d->mixer_sub, xs, mo, P, qraw, kraw, vraw,
                          dec, bet, gacc, acc);
        else
            ncb_dsa_mixer(f, st, d->mixer_sub, xs, pos0, mo, P, dqb, dkv, dvv, dout);
        g_prof_mix_ms += (double)(cwick_prof_ns() - _mt) / 1e6;
        snprintf(nm, sizeof(nm), "layers.%lld.attention_connection.writer.write_logit", (long long)d->mixer_sub);
        const uint16_t *wl = wbf(f->m, nm);
        snprintf(nm, sizeof(nm), "layers.%lld.attention_connection.writer.discount.retention_logit", (long long)d->mixer_sub);
        { uint64_t _w0 = cwick_prof_ns();
          ncb_wide_write(streams, P, nres, H, mo, wl, wbf(f->m, nm), mf);
          g_prof_wide_ms += (double)(cwick_prof_ns() - _w0) / 1e6; }
        if (d->ffn_kind) {
            uint64_t _ft = cwick_prof_ns();
            snprintf(nm, sizeof(nm), "layers.%lld.ffn_connection.reader.read_logit", (long long)d->conn_ffn_sub);
            const uint16_t *frl = wbf(f->m, nm);
            snprintf(nm, sizeof(nm), "layers.%lld.ffn_norm.weight", (long long)d->conn_ffn_sub);
            { uint64_t _w0 = cwick_prof_ns();
              ncb_read_norm(streams, P, nres, H, frl, wbf(f->m, nm), fn, eps);
              g_prof_wide_ms += (double)(cwick_prof_ns() - _w0) / 1e6; }
            if (d->ffn_kind == 1) {
                int64_t I = s->intermediate_size;
                uint64_t _dn0 = cwick_prof_ns();
                snprintf(nm, sizeof(nm), "layers.%lld.ffn.ffn.w1.weight", (long long)d->ffn_sub);
                ncb_gemm(f->m, nm, fn, bb, P, H, I);
                g_prof_dense_ms += (double)(cwick_prof_ns() - _dn0) / 1e6;
                { uint64_t _rl = cwick_prof_ns(); nc_relu2_vec(bb, P * I, 16.0f); g_prof_relu_ms += (double)(cwick_prof_ns() - _rl) / 1e6; }
                nc_bf_vec(bb, P * I);
                _dn0 = cwick_prof_ns();
                snprintf(nm, sizeof(nm), "layers.%lld.ffn.ffn.w2.weight", (long long)d->ffn_sub);
                ncb_gemm(f->m, nm, bb, fout, P, I, H);
                g_prof_dense_ms += (double)(cwick_prof_ns() - _dn0) / 1e6;
            } else {
                const int64_t sub = d->mixer_sub, E = cap_g, L = cap_l;
                const int64_t ei = s->moe_intermediate_size;
                char gate_name[192], down_name[192], upn[192], sw1n[192], sw2n[192];
                snprintf(gate_name, sizeof(gate_name), "layers.%lld.gate.weight", (long long)sub);
                snprintf(down_name, sizeof(down_name), "layers.%lld.routed_expert_down_proj.weight", (long long)sub);
                snprintf(upn, sizeof(upn), "layers.%lld.routed_expert_up_proj.weight", (long long)sub);
                snprintf(sw1n, sizeof(sw1n), "layers.%lld.shared_experts.w1.weight", (long long)sub);
                snprintf(sw2n, sizeof(sw2n), "layers.%lld.shared_experts.w2.weight", (long long)sub);
                int has_shared = nc_weight(f->m, sw1n) && nc_weight(f->m, sw2n);
                int64_t si = s->moe_intermediate_size * (s->num_shared_experts > 0 ? s->num_shared_experts : 1);
                /* Batch A: gate + down (read sc) and shared w1 (reads fn); all
                 * independent, so they share one GPU command buffer. */
                {
                    uint64_t _ma0 = cwick_prof_ns();
                    ncb_gemm_item itA[3];
                    itA[0].name = gate_name; itA[0].x = sc; itA[0].y = gatesc;
                    itA[0].k = H; itA[0].cols = E;
                    itA[1].name = down_name; itA[1].x = sc; itA[1].y = lat;
                    itA[1].k = H; itA[1].cols = L;
                    int na = 2;
                    if (has_shared) {
                        itA[2].name = sw1n; itA[2].x = fn; itA[2].y = bb;
                        itA[2].k = H; itA[2].cols = si;
                        na = 3;
                    }
                    if (!ncb_gemm_batchn(f->m, itA, na, P)) {
                        ncb_gemm(f->m, gate_name, sc, gatesc, P, H, E);
                        ncb_gemm(f->m, down_name, sc, lat, P, H, L);
                        if (has_shared) ncb_gemm(f->m, sw1n, fn, bb, P, H, si);
                    }
                    g_prof_moea_ms += (double)(cwick_prof_ns() - _ma0) / 1e6;
                }
                const float *bias = (snprintf(nm, sizeof(nm), "layers.%lld.router_biases", (long long)sub), wf32(f->m, nm));
                uint64_t _rt0 = cwick_prof_ns();
                for (int64_t t = 0; t < P; t++) {
                    float *g = gatesc + (size_t)t * E;
                    for (int64_t e = 0; e < E; e++)
                        g[e] = 1.0f / (1.0f + expf(-g[e]));
                    if (E > 1024) { status = CWICK_ERR_CONTRACT; goto out; }
                    float kvbuf[1024];
                    for (int64_t e = 0; e < E; e++) kvbuf[e] = g[e] + (bias ? bias[e] : 0.0f);
                    for (int64_t q = 0; q < topk; q++) {
                        int64_t best = 0; float bv = -1e30f;
                        for (int64_t e = 0; e < E; e++) {
                            bool used = false;
                            for (int64_t u = 0; u < q; u++) if (sel[t * topk + u] == e) { used = true; break; }
                            if (!used && kvbuf[e] > bv) { bv = kvbuf[e]; best = e; }
                        }
                        sel[t * topk + q] = best;
                        jobt[t * topk + q] = (int32_t)t;
                    }
                    float tot = 0.0f;
                    for (int64_t q = 0; q < topk; q++) tot += g[sel[t * topk + q]];
                    totv[t] = tot > 0.0f ? tot : 1.0f;
                }
                g_prof_router_ms += (double)(cwick_prof_ns() - _rt0) / 1e6;
                int did_gpu = Bbuf && ncb_moe_gpu(f, sub, ei, L, E, topk, sel,
                                                  jobt, lat, gatesc, totv,
                                                  partial, Bbuf, P);
                uint64_t _ex0 = cwick_prof_ns();
                const char *genv = getenv("CWICK_NC_MOE_GROUP");
                int use_group = !(genv && *genv == '0');
                if (!did_gpu && use_group) {
                    const int64_t nj = P * topk;
                    memset(ge_cnt, 0, (size_t)cap_g * sizeof(int32_t));
                    for (int64_t j = 0; j < nj; j++) ge_cnt[sel[j]]++;
                    ge_off[0] = 0;
                    for (int64_t e = 0; e < cap_g; e++) {
                        ge_off[e + 1] = ge_off[e] + ge_cnt[e];
                        ge_cur[e] = ge_off[e];
                    }
                    for (int64_t j = 0; j < nj; j++) {
                        int64_t e = sel[j];
                        ge_ord[ge_cur[e]++] = (int32_t)j;
                    }
                    int64_t ng = 0;
                    for (int64_t e = 0; e < cap_g; e++)
                        if (ge_cnt[e] > 0) {
                            ge_exp[ng] = e;
                            ge_gof[ng] = ge_off[e];
                            ng++;
                        }
                    ge_gof[ng] = (int32_t)nj;
                    g_prof_grp_ng += ng;
                    g_prof_grp_jobs += nj;
                    /* Work items: each expert group split into token tiles of
                     * up to 4 so a hot expert cannot serialize one thread and
                     * every tile amortises the weight decode over 4 tokens. */
                    int64_t nw = 0;
                    for (int64_t gi = 0; gi < ng; gi++) {
                        int64_t kk = ge_gof[gi + 1] - ge_gof[gi];
                        if (kk > g_prof_grp_maxk) g_prof_grp_maxk = kk;
                        for (int64_t q = 0; q < kk; q += 4) {
                            ge_jexp[nw] = ge_exp[gi];
                            ge_js0[nw] = ge_gof[gi] + (int32_t)q;
                            ge_jk[nw] = (int32_t)(kk - q < 4 ? kk - q : 4);
                            nw++;
                        }
                    }
                    ncb_moe_gjob gj = { f, sub, ei, L, E, jobt, ge_ord, ge_jexp,
                                        ge_js0, ge_jk, lat, gatesc, totv,
                                        partial, s->routed_scale };
                    cwick_pool_for_items(nw, &gj, ncb_moe_group_range);
                } else if (!did_gpu) {
                    ncb_moe_job mj = { f, sub, ei, L, E, topk, sel, jobt, lat,
                                       gatesc, totv, partial, s->routed_scale };
                    cwick_pool_for_items(P * topk, &mj, ncb_moe_range);
                }
                g_prof_expert_ms += (double)(cwick_prof_ns() - _ex0) / 1e6;
                uint64_t _rd0 = cwick_prof_ns();
                memset(routacc, 0, (size_t)P * L * sizeof(float));
                for (int64_t j = 0; j < P * topk; j++) {
                    int64_t t = jobt[j];
                    for (int64_t r = 0; r < L; r++)
                        routacc[t * L + r] += partial[(size_t)j * L + r];
                }
                const uint16_t *rn = (snprintf(nm, sizeof(nm), "layers.%lld.routed_expert_norm.weight", (long long)sub), wbf(f->m, nm));
                for (int64_t t = 0; t < P; t++) {
                    float *ra = routacc + (size_t)t * L;
                    if (rn) nc_rmsnorm(ra, rn, ra, L, eps);
                }
                g_prof_reduce_ms += (double)(cwick_prof_ns() - _rd0) / 1e6;
                if (has_shared) {
                    { uint64_t _rl = cwick_prof_ns(); nc_relu2_vec(bb, P * si, 16.0f); g_prof_relu_ms += (double)(cwick_prof_ns() - _rl) / 1e6; }
                    nc_bf_vec(bb, P * si);
                }
                /* Batch B: up_proj (routacc) and shared w2 (bb) are independent. */
                {
                    uint64_t _mb0 = cwick_prof_ns();
                    ncb_gemm_item itB[2];
                    itB[0].name = upn; itB[0].x = routacc; itB[0].y = fout;
                    itB[0].k = L; itB[0].cols = H;
                    itB[1].name = sw2n; itB[1].x = bb; itB[1].y = sh;
                    itB[1].k = si; itB[1].cols = H;
                    if (!(has_shared && ncb_gemm_batchn(f->m, itB, 2, P))) {
                        ncb_gemm(f->m, upn, routacc, fout, P, L, H);
                        if (has_shared) ncb_gemm(f->m, sw2n, bb, sh, P, si, H);
                    }
                    g_prof_moeb_ms += (double)(cwick_prof_ns() - _mb0) / 1e6;
                }
                if (has_shared) {
#if defined(__aarch64__)
                    { int64_t i = 0;
                      for (; i + 4 <= P * H; i += 4)
                          vst1q_f32(fout + i, vaddq_f32(vld1q_f32(fout + i),
                                                        vld1q_f32(sh + i)));
                      for (; i < P * H; i++) fout[i] += sh[i]; }
#else
                    for (int64_t i = 0; i < P * H; i++) fout[i] += sh[i];
#endif
                }
            }
            snprintf(nm, sizeof(nm), "layers.%lld.ffn_connection.writer.write_logit", (long long)d->conn_ffn_sub);
            const uint16_t *fw = wbf(f->m, nm);
            snprintf(nm, sizeof(nm), "layers.%lld.ffn_connection.writer.discount.retention_logit", (long long)d->conn_ffn_sub);
            const uint16_t *frt = wbf(f->m, nm);
            if (fw && frt) {
                uint64_t _w0 = cwick_prof_ns();
                ncb_wide_write(streams, P, nres, H, fout, fw, frt, mf);
                g_prof_wide_ms += (double)(cwick_prof_ns() - _w0) / 1e6;
            }
            g_prof_ffn_ms += (double)(cwick_prof_ns() - _ft) / 1e6;
        }
    }
    /* Final readout + norm + lm_head. The normal path emits only the last
     * token's logits; a verify pass (f->vfy_logits set) emits every row's
     * logits and the last-block taps. */
    {
        uint64_t _hd0 = cwick_prof_ns();
        const uint16_t *ro = wbf(f->m, "wide_residual_readout.read_logit");
        float rr[8];
        for (int i = 0; i < nres; i++) rr[i] = ro ? cwick_bf16_to_f32(ro[i]) : 0.0f;
        const cwick_st_tensor *outw = nc_weight(f->m, "output.weight");
        const uint16_t *fnorm = wbf(f->m, "norm.weight");
        if (f->vfy_logits) {
            for (int64_t t = 0; t < P; t++) {
                nc_wide_read(streams + (size_t)t * nres * H, rr, nres, H, f->a);
                nc_rmsnorm(f->a, fnorm, f->a, H, eps);
                if (f->n_taps && f->vfy_taps)
                    for (int ti = 0; ti < f->n_taps; ti++)
                        if (f->tap_layers[ti] == f->n_blocks - 1)
                            memcpy(f->vfy_taps + ((size_t)t * f->n_taps + ti) * H,
                                   f->a, (size_t)H * sizeof(float));
                nc_bf16_matvec((const uint16_t *)outw->data, f->a,
                               f->vfy_logits + (size_t)t * s->vocab_size,
                               s->vocab_size, H);
            }
            memcpy(logits_last, f->vfy_logits + (size_t)(P - 1) * s->vocab_size,
                   (size_t)s->vocab_size * sizeof(float));
        } else {
            const int64_t t = P - 1;
            nc_wide_read(streams + (size_t)t * nres * H, rr, nres, H, f->a);
            nc_rmsnorm(f->a, fnorm, f->a, H, eps);
            if (f->n_taps && f->vfy_taps)
                for (int ti = 0; ti < f->n_taps; ti++)
                    if (f->tap_layers[ti] == f->n_blocks - 1)
                        memcpy(f->vfy_taps + ((size_t)t * f->n_taps + ti) * H,
                               f->a, (size_t)H * sizeof(float));
            int lm_done = 0;
            void *lb = cwick_metal_bf16_batch_begin();
            if (lb) {
                int ok = cwick_metal_bf16_batch_add(lb, outw->data, f->a,
                                                    logits_last, H, s->vocab_size);
                if (ok && cwick_metal_bf16_batch_end(lb)) {
                    lm_done = 1;
                    for (int64_t i = 0; i < s->vocab_size; i++)
                        logits_last[i] = nc_bf(logits_last[i]);
                }
            }
            if (!lm_done)
                nc_bf16_matvec((const uint16_t *)outw->data, f->a, logits_last,
                               s->vocab_size, H);
        }
        g_prof_head_ms += (double)(cwick_prof_ns() - _hd0) / 1e6;
    }

    if (getenv("CWICK_NC_GEMV_STATS"))
        fprintf(stderr, "nc-prefill P=%lld gemm gpu=%.0f cpu=%.0f | mix=%.0f ffn=%.0f | conv=%.0f delta=%.0f dsa=%.0f | batch=%.0f(%ld/%ldfail) expert=%.0f wide=%.0f ms\n",
                (long long)P, g_prof_gpu_ms, g_prof_cpu_ms, g_prof_mix_ms, g_prof_ffn_ms,
                g_prof_conv_ms, g_prof_delta_ms, g_prof_dsa_ms,
                g_prof_batch_ms, g_prof_batch_n, g_prof_batch_fail,
                g_prof_expert_ms, g_prof_wide_ms);
    if (getenv("CWICK_NC_GEMV_STATS"))
        fprintf(stderr, "nc-prefill groups ng=%ld jobs=%ld maxk=%ld\n",
                g_prof_grp_ng, g_prof_grp_jobs, g_prof_grp_maxk);
    g_prof_relu_ms += (double)g_prof_relu_ns / 1e6;
    if (getenv("CWICK_NC_GEMV_STATS"))
        fprintf(stderr, "nc-prefill cpu relu=%.0f gdpaux=%.0f router=%.0f reduce=%.0f head=%.0f seed=%.0f round=%.0f ms\n",
                g_prof_relu_ms, g_prof_gdpaux_ms, g_prof_router_ms, g_prof_reduce_ms,
                g_prof_head_ms, g_prof_seed_ms, g_prof_round_ms);
    if (getenv("CWICK_NC_GEMV_STATS"))
        fprintf(stderr, "nc-prefill proj mixb=%.0f mixg=%.0f dsab=%.0f dsag=%.0f moea=%.0f moeb=%.0f dense=%.0f gpu=%.0f(single=%.0f batch=%.0f) host conv=%.0f enc=%.0f wait=%.0f copy=%.0f ms\n",
                g_prof_mixb_ms, g_prof_mixg_ms, g_prof_dsab_ms, g_prof_dsag_ms,
                g_prof_moea_ms, g_prof_moeb_ms, g_prof_dense_ms,
                cwick_metal_gpu_busy_ms(), cwick_metal_gpu_busy_single_ms(),
                cwick_metal_gpu_busy_batch_ms(),
                cwick_metal_gemm_host_ms(0), cwick_metal_gemm_host_ms(1),
                cwick_metal_gemm_host_ms(2), cwick_metal_gemm_host_ms(3));
out:
    free(xs); free(sc); free(fn); free(mo); free(fout); free(sh); free(streams);
    free(qraw); free(kraw); free(vraw); free(dec); free(bet); free(gacc); free(acc);
    free(bb); free(lat); free(routacc); free(gatesc); free(totv);
    free(dqb); free(dkv); free(dvv); free(dout);
    free(sel); free(jobt); free(partial); free(Bbuf);
    free(ge_cnt); free(ge_off); free(ge_cur); free(ge_ord); free(ge_gof); free(ge_exp);
    free(ge_jexp); free(ge_js0); free(ge_jk);
    return status;
}

cwick_status nc_forward_verify(nc_forward *f, const uint32_t *tokens, int64_t k,
                               int64_t pos0, float *logits_all, float *taps_all,
                               cwick_error *err) {
    if (!f || !f->ready || !tokens || k <= 0 || !logits_all)
        return CWICK_ERR_CONTRACT;
    f->vfy_logits = logits_all;
    f->vfy_taps = taps_all;
    float *last = logits_all + (size_t)(k - 1) * f->m->spec.vocab_size;
    cwick_status st = nc_forward_prefill(f, tokens, k, pos0, NULL, 0, NULL, 0,
                                         last, err);
    f->vfy_logits = NULL;
    f->vfy_taps = NULL;
    return st;
}

/* ===================== MTP drafter (measurement only) ===================== */
/* Faithful to the reference MTP: norm_e(embed)+norm_h(hidden) -> mtp_linear ->
 * one DSA+MoE block (single residual stream) -> mtp_norm -> lm_head. One MTP
 * layer, own KV cache. Used only under CWICK_NC_MTP to measure accept rate; it
 * never touches the production decode path. */
static float *g_mtp_kc = NULL, *g_mtp_vc = NULL;
static int64_t g_mtp_cap = 0;

static int nc_argmax(const float *v, int64_t n) {
    int bi = 0; float bv = -1e30f;
    for (int64_t i = 0; i < n; i++) if (v[i] > bv) { bv = v[i]; bi = (int)i; }
    return bi;
}

/* returns 0 on success; writes draft token id and next-depth hidden. */
static int nc_mtp_forward(nc_forward *f, uint32_t token, const float *hidden,
                          int64_t pos, float *out_hidden) {
    const cwick_model_spec *s = &f->m->spec;
    const int64_t H = s->hidden_size, V = s->vocab_size;
    const int64_t nh = s->num_attention_heads > 0 ? s->num_attention_heads : 16;
    const int64_t dim_kv = s->head_dim > 0 ? s->head_dim : 256;
    const int64_t dim_q = nh * dim_kv;
    const int64_t E = s->num_experts, topk = s->num_experts_per_token;
    const int64_t L = s->routed_expert_hidden_size, ei = s->moe_intermediate_size;
    const int64_t si = s->moe_intermediate_size * (s->num_shared_experts > 0 ? s->num_shared_experts : 1);
    const float eps = s->rms_norm_eps_f;
    if (g_mtp_cap < f->capacity) {
        g_mtp_cap = f->capacity;
        g_mtp_kc = (float *)realloc(g_mtp_kc, (size_t)g_mtp_cap * dim_kv * sizeof(float));
        g_mtp_vc = (float *)realloc(g_mtp_vc, (size_t)g_mtp_cap * dim_kv * sizeof(float));
        if (!g_mtp_kc || !g_mtp_vc) return -1;
    }
    const cwick_st_tensor *emb = nc_weight(f->m, "tok_embeddings.weight");
    const uint16_t *wlin = wbf(f->m, "mtp_linear.weight");
    const uint16_t *ne = wbf(f->m, "mtp_norm_e.weight"), *nhn = wbf(f->m, "mtp_norm_h.weight");
    const uint16_t *an = wbf(f->m, "mtp_layers.0.attention_norm.weight");
    const uint16_t *wq = wbf(f->m, "mtp_layers.0.attention.wq.weight");
    const uint16_t *wk = wbf(f->m, "mtp_layers.0.attention.wk.weight");
    const uint16_t *wv = wbf(f->m, "mtp_layers.0.attention.wv.weight");
    const uint16_t *wo = wbf(f->m, "mtp_layers.0.attention.wo.weight");
    const uint16_t *fnn = wbf(f->m, "mtp_layers.0.ffn_norm.weight");
    const uint16_t *scn = wbf(f->m, "mtp_layers.0.shortcut_moe_pre_norm.weight");
    const uint16_t *gate = wbf(f->m, "mtp_layers.0.gate.weight");
    const uint16_t *sw1 = wbf(f->m, "mtp_layers.0.shared_experts.w1.weight");
    const uint16_t *sw2 = wbf(f->m, "mtp_layers.0.shared_experts.w2.weight");
    const uint16_t *down = wbf(f->m, "mtp_layers.0.routed_expert_down_proj.weight");
    const uint16_t *up = wbf(f->m, "mtp_layers.0.routed_expert_up_proj.weight");
    const uint16_t *rn = wbf(f->m, "mtp_layers.0.routed_expert_norm.weight");
    const uint16_t *mn = wbf(f->m, "mtp_norm.weight");
    const cwick_st_tensor *outw = nc_weight(f->m, "output.weight");
    const float *bias = wf32(f->m, "mtp_layers.0.router_biases");
    if (!emb || !wlin || !ne || !nhn || !an || !wq || !wk || !wv || !wo || !fnn ||
        !scn || !gate || !sw1 || !sw2 || !down || !up || !mn || !outw) return -1;

    float *e = (float *)malloc((size_t)H * 4), *h = (float *)malloc((size_t)H * 4);
    float *cat = (float *)malloc((size_t)2 * H * 4), *x = (float *)malloc((size_t)H * 4);
    float *normed = (float *)malloc((size_t)H * 4);
    float *q = (float *)malloc((size_t)dim_q * 4), *kk = (float *)malloc((size_t)dim_kv * 4), *vv = (float *)malloc((size_t)dim_kv * 4);
    float *attno = (float *)malloc((size_t)dim_q * 4), *attH = (float *)malloc((size_t)H * 4);
    float *resid = (float *)malloc((size_t)H * 4), *routed_in = (float *)malloc((size_t)H * 4);
    float *gscore = (float *)malloc((size_t)E * 4), *b = (float *)malloc((size_t)ei * 4);
    float *acc = (float *)malloc((size_t)L * 4), *part = (float *)malloc((size_t)L * 4);
    float *fout = (float *)malloc((size_t)H * 4), *shb = (float *)malloc((size_t)si * 4);
    float *sh = (float *)malloc((size_t)H * 4), *fin = (float *)malloc((size_t)H * 4);
    int rc = -1;
    if (!e||!h||!cat||!x||!normed||!q||!kk||!vv||!attno||!attH||!resid||!routed_in||!gscore||!b||!acc||!part||!fout||!shb||!sh||!fin) goto out;
    /* fusion */
    nc_bf16_row((const uint16_t *)emb->data + (size_t)token * H, e, H);
    nc_rmsnorm(e, ne, e, H, eps);
    nc_rmsnorm(hidden, nhn, h, H, eps);
    memcpy(cat, e, (size_t)H * 4); memcpy(cat + H, h, (size_t)H * 4);
    nc_bf16_matvec(wlin, cat, x, H, 2 * H);
    /* attention (dense over MTP KV 0..pos) */
    nc_rmsnorm(x, an, normed, H, eps);
    nc_bf16_matvec(wq, normed, q, dim_q, H);
    nc_bf16_matvec(wk, normed, kk, dim_kv, H);
    nc_bf16_matvec(wv, normed, vv, dim_kv, H);
    memcpy(g_mtp_kc + (size_t)pos * dim_kv, kk, (size_t)dim_kv * 4);
    memcpy(g_mtp_vc + (size_t)pos * dim_kv, vv, (size_t)dim_kv * 4);
    int64_t hd = dim_kv; float scale = 1.0f / sqrtf((float)hd);
    for (int64_t hh = 0; hh < nh; hh++) {
        const float *qh = q + hh * hd; float mx = -1e30f;
        for (int64_t t = 0; t <= pos; t++) {
            const float *kt = g_mtp_kc + t * dim_kv; float d = 0;
            for (int64_t i = 0; i < hd; i++) d += qh[i] * kt[i];
            d *= scale; f->selbuf[t] = d; if (d > mx) mx = d;
        }
        float z = 0; for (int64_t t = 0; t <= pos; t++) { f->selbuf[t] = expf(f->selbuf[t] - mx); z += f->selbuf[t]; }
        for (int64_t j = 0; j < hd; j++) {
            float a = 0; for (int64_t t = 0; t <= pos; t++) a += f->selbuf[t] / z * g_mtp_vc[t * dim_kv + j];
            attno[hh * hd + j] = a;
        }
    }
    nc_bf16_matvec(wo, attno, attH, H, dim_q);
    for (int64_t i = 0; i < H; i++) resid[i] = x[i] + attH[i];
    nc_rmsnorm(x, scn, routed_in, H, eps);
    nc_rmsnorm(resid, fnn, normed, H, eps);
    /* MoE routed */
    nc_bf16_matvec(gate, routed_in, gscore, E, H);
    int64_t sel[16];
    for (int64_t t = 0; t < topk && t < 16; t++) {
        float bv = -1e30f; int64_t bi = 0;
        for (int64_t ee = 0; ee < E; ee++) {
            float sc = 1.0f / (1.0f + expf(-gscore[ee]));
            float key = sc + (bias ? bias[ee] : 0.0f);
            bool used = false; for (int64_t u = 0; u < t; u++) if (sel[u] == ee) { used = true; break; }
            if (!used && key > bv) { bv = key; bi = ee; }
        }
        sel[t] = bi;
    }
    float total = 0; for (int64_t t = 0; t < topk && t < 16; t++) total += 1.0f/(1.0f+expf(-gscore[sel[t]]));
    if (total <= 0) total = 1;
    memset(acc, 0, (size_t)L * 4);
    /* down output into a temp, then per-expert */
    { float *dl = (float *)malloc((size_t)L * 4); nc_bf16_matvec(down, routed_in, dl, L, H);
      for (int64_t t = 0; t < topk && t < 16; t++) {
        int64_t ee = sel[t]; char wn[192];
        snprintf(wn,sizeof(wn),"mtp_layers.0.experts.%lld.w1.weight",(long long)ee);
        const cwick_st_tensor *we1=nc_weight(f->m,wn);
        snprintf(wn,sizeof(wn),"mtp_layers.0.experts.%lld.w1.weight_scale",(long long)ee);
        const cwick_st_tensor *ws1=nc_weight(f->m,wn);
        snprintf(wn,sizeof(wn),"mtp_layers.0.experts.%lld.w2.weight",(long long)ee);
        const cwick_st_tensor *we2=nc_weight(f->m,wn);
        snprintf(wn,sizeof(wn),"mtp_layers.0.experts.%lld.w2.weight_scale",(long long)ee);
        const cwick_st_tensor *ws2=nc_weight(f->m,wn);
        if(!we1||!ws1||!we2||!ws2) continue;
        mxfp4_gemv_rows((const uint8_t*)we1->data,(const uint8_t*)ws1->data,dl,b,0,(int)ei,(int)L);
        nc_relu2_vec(b, ei, 16.0f);
        mxfp4_gemv_rows((const uint8_t*)we2->data,(const uint8_t*)ws2->data,b,part,0,(int)L,(int)ei);
        float sc=1.0f/(1.0f+expf(-gscore[ee])); float fct=(sc/total)*s->routed_scale;
        for(int64_t r=0;r<L;r++) acc[r]+=part[r]*fct;
      }
      free(dl);
    }
    if (rn) nc_rmsnorm(acc, rn, acc, L, eps);
    nc_bf16_matvec(up, acc, fout, H, L);
    /* shared */
    nc_bf16_matvec(sw1, normed, shb, si, H);
    nc_relu2_vec(shb, si, 16.0f);
    nc_bf16_matvec(sw2, shb, sh, H, si);
    for (int64_t i = 0; i < H; i++) fout[i] += sh[i];
    /* final norm (x + attn + ffn) */
    for (int64_t i = 0; i < H; i++) fin[i] = resid[i] + fout[i];
    nc_rmsnorm(fin, mn, fin, H, eps);
    memcpy(out_hidden, fin, (size_t)H * 4);
    /* lm_head for measurement: write draft logits into f->gpu? reuse out_hidden to caller computes */
    rc = 0;
out:
    free(e);free(h);free(cat);free(x);free(normed);free(q);free(kk);free(vv);free(attno);free(attH);
    free(resid);free(routed_in);free(gscore);free(b);free(acc);free(part);free(fout);free(shb);free(sh);free(fin);
    (void)V; (void)outw;
    return rc;
}

/* Measurement: token-by-token greedy; at each position run the MTP drafter with
 * a full-context KV and compare its draft to the main model's next greedy token. */
void nc_mtp_measure(nc_forward *f, const uint32_t *prompt, int64_t n, int gen) {
    if (!f || !f->ready) return;
    nc_forward_reset(f);
    float *lg = (float *)malloc((size_t)f->m->spec.vocab_size * 4);
    float *dh = (float *)malloc((size_t)f->m->spec.hidden_size * 4);
    float *dlog = (float *)malloc((size_t)f->m->spec.vocab_size * 4);
    if (!lg || !dh || !dlog) { free(lg); free(dh); free(dlog); return; }
    const cwick_st_tensor *outw = nc_weight(f->m, "output.weight");
    cwick_error err; cwick_error_clear(&err);
    int64_t pos = 0; int64_t draft = -1; int acc = 0, att = 0;
    for (int64_t i = 0; i < n; i++) {
        nc_forward_step(f, prompt[i], pos++, NULL, lg, &err);
        if (nc_mtp_forward(f, prompt[i], f->a, pos - 1, dh) == 0) {
            nc_bf16_matvec((const uint16_t *)outw->data, dh, dlog, f->m->spec.vocab_size, f->m->spec.hidden_size);
            draft = nc_argmax(dlog, f->m->spec.vocab_size);
        }
    }
    uint32_t cur = (uint32_t)nc_argmax(lg, f->m->spec.vocab_size);
    for (int step = 0; step < gen; step++) {
        if (draft >= 0) { att++; if ((uint32_t)draft == cur) acc++; }
        nc_forward_step(f, cur, pos, NULL, lg, &err);
        if (nc_mtp_forward(f, cur, f->a, pos, dh) == 0) {
            nc_bf16_matvec((const uint16_t *)outw->data, dh, dlog, f->m->spec.vocab_size, f->m->spec.hidden_size);
            draft = nc_argmax(dlog, f->m->spec.vocab_size);
        } else draft = -1;
        pos++;
        cur = (uint32_t)nc_argmax(lg, f->m->spec.vocab_size);
    }
    if (att > 0)
        fprintf(stderr, "nc-mtp measure: draft accept %d/%d = %.3f (single-step)\n", acc, att, (double)acc / att);
    free(lg); free(dh); free(dlog);
}

/* Complete speculative decode (MTP draft-3 + verify), output == greedy. It is
 * exact by construction: every emitted token is the main model's own argmax; a
 * draft is only "accepted" when it equals that argmax. Drafts never change output.
 * Measures baseline vs spec wall time. Gated by CWICK_NC_MTP (measurement only). */
void nc_mtp_spec_measure(nc_forward *f, const uint32_t *prompt, int64_t n, int gen) {
    if (!f || !f->ready || gen <= 0) return;
    const int64_t V = f->m->spec.vocab_size, H = f->m->spec.hidden_size;
    const cwick_st_tensor *outw = nc_weight(f->m, "output.weight");
    float *lg = (float *)malloc((size_t)V * 4), *dlog = (float *)malloc((size_t)V * 4);
    float *hst = (float *)malloc((size_t)4 * H * 4);
    uint32_t *tb = (uint32_t *)malloc((size_t)gen * 4), *ts = (uint32_t *)malloc((size_t)gen * 4);
    if (!lg || !dlog || !hst || !tb || !ts) { free(lg);free(dlog);free(hst);free(tb);free(ts); return; }
    cwick_error err;
    /* ---- baseline greedy ---- */
    nc_forward_reset(f); cwick_error_clear(&err);
    int64_t pos = 0;
    for (int64_t i = 0; i < n; i++) nc_forward_step(f, prompt[i], pos++, NULL, lg, &err);
    uint64_t t0 = cwick_prof_ns();
    for (int g = 0; g < gen; g++) { int cur = nc_argmax(lg, V); tb[g] = (uint32_t)cur; nc_forward_step(f, (uint32_t)cur, pos++, NULL, lg, &err); }
    double base_ms = (double)(cwick_prof_ns() - t0) / 1e6 / gen;
    /* ---- spec ---- */
    nc_forward_reset(f); cwick_error_clear(&err);
    pos = 0;
    for (int64_t i = 0; i < n; i++) { nc_forward_step(f, prompt[i], pos++, NULL, lg, &err); nc_mtp_forward(f, prompt[i], f->a, pos - 1, hst); }
    uint32_t prevtok = prompt[n - 1];
    int produced = 0, acc = 0, dr = 0;
    t0 = cwick_prof_ns();
    while (produced < gen) {
        uint32_t drafts[3]; int nd = 0;
        /* draft up to 3: predict pos from (hidden@pos-1=f->a, token@pos-1=prevtok) */
        memcpy(hst, f->a, (size_t)H * 4);
        { uint32_t d = prevtok; const float *hp = hst;
          for (int i = 0; i < 3 && pos + i < f->capacity; i++) {
              if (nc_mtp_forward(f, d, hp, pos + i, hst + (size_t)(i + 1) * H) != 0) break;
              nc_bf16_matvec((const uint16_t *)outw->data, hst + (size_t)(i + 1) * H, dlog, V, H);
              drafts[nd] = (uint32_t)nc_argmax(dlog, V); d = drafts[nd]; hp = hst + (size_t)(i + 1) * H; nd++;
          }
        }
        /* verify sequentially: emit main's argmax, accept while it equals the draft */
        int emitted = 0;
        for (int i = 0; i < nd && produced < gen; i++) {
            int mtok = nc_argmax(lg, V); dr++;
            int ok = ((uint32_t)mtok == drafts[i]); if (ok) acc++;
            nc_forward_step(f, (uint32_t)mtok, pos++, NULL, lg, &err);
            ts[produced] = (uint32_t)mtok; produced++; emitted++; prevtok = (uint32_t)mtok;
            if (!ok) break;
        }
        if (emitted == 0) { int mtok = nc_argmax(lg, V); nc_forward_step(f, (uint32_t)mtok, pos++, NULL, lg, &err); ts[produced] = (uint32_t)mtok; produced++; prevtok = (uint32_t)mtok; }
    }
    double spec_ms = (double)(cwick_prof_ns() - t0) / 1e6 / produced;
    int same = 1; for (int g = 0; g < gen; g++) if (tb[g] != ts[g]) { same = 0; break; }
    fprintf(stderr, "nc-mtp spec: baseline %.1f ms/tok (%.1f tok/s) | spec %.1f ms/tok (%.1f tok/s) | accept %d/%d=%.3f | output %s\n",
            base_ms, 1000.0/base_ms, spec_ms, 1000.0/spec_ms, acc, dr, dr? (double)acc/dr:0.0, same?"IDENTICAL":"DIFF");
    free(lg);free(dlog);free(hst);free(tb);free(ts);
}

cwick_status nc_forward_step(nc_forward *f, uint32_t token, int64_t pos,
                             const float *image_embed, float *logits_out,
                             cwick_error *err) {
    (void)err;
    const cwick_model_spec *s = &f->m->spec;
    const int64_t H = s->hidden_size;
    (void)pos;
    const cwick_st_tensor *emb = nc_weight(f->m, "tok_embeddings.weight");
    if (!emb) return CWICK_ERR_CONTRACT;
    nc_bf16_row((const uint16_t *)emb->data + (size_t)token * H, f->a, H);
    /* The vision adapter output replaces the [IMG] token embedding; the
     * reference multimodal path supplies one embedding per placeholder. */
    if (image_embed) memcpy(f->a, image_embed, (size_t)H * sizeof(float));
    const char *dumpdir = getenv("NC_DUMPDIR");
    nc_dump_pos0 = (dumpdir && pos == 0) ? 1 : 0;
    if (dumpdir && pos == 0) {
        char p[512]; FILE *fp;
        snprintf(p,sizeof(p),"%s/emb.bin",dumpdir); fp=fopen(p,"wb"); if(fp){fwrite(f->a,sizeof(float),H,fp);fclose(fp);}
        const cwick_st_tensor *wd = nc_weight(f->m, "layers.0.attention.w_decay.weight");
        if (wd) { snprintf(p,sizeof(p),"%s/wdec_c.bin",dumpdir); fp=fopen(p,"wb"); if(fp){fwrite(wd->data,2,(size_t)wd->rows*wd->cols,fp);fclose(fp);} }
    }
    /* Wide residual streams start from the token embedding replicated across
     * every stream. The cross-token history lives in ssm/conv/KV state, not
     * in the streams. */
    for (int st = 0; st < s->num_residuals; st++)
        memcpy(f->streams + (size_t)st * H, f->a, (size_t)H * sizeof(float));

    int dbg = nc_debug_on();
    const bool prof = getenv("NC_PROFILE") != NULL;
    double t_mix = 0.0, t_ffn = 0.0, t_head = 0.0;
    uint64_t tp = prof ? cwick_prof_ns() : 0;
    for (int64_t k = 0; k < f->n_blocks; k++) {
        nc_block_desc *d = &f->desc[k];
        nc_block_state *st = &f->bs[k];
        char nm[192];
        /* Each block reads and norms with ITS OWN layer weights. */
        snprintf(nm,sizeof(nm),"layers.%lld.attention_norm.weight",(long long)d->mixer_sub);
        const uint16_t *attn_norm = wbf(f->m,nm);
        /* Read mixer input from wide streams. */
        snprintf(nm,sizeof(nm),"layers.%lld.attention_connection.reader.read_logit",(long long)d->mixer_sub);
        wide_read_norm(f, wbf(f->m,nm), attn_norm, f->c);
        memcpy(f->xn, f->c, (size_t)H * sizeof(float));
        /* DFlash2 tap: f->c here is the post-block readout of block k-1 (the
         * normalized mixer input feeding block k). */
        if (f->n_taps && k > 0)
            for (int t = 0; t < f->n_taps; t++)
                if (f->tap_layers[t] == k - 1)
                    memcpy(f->taps + (size_t)t * H, f->c, (size_t)H * sizeof(float));
        if (dumpdir && pos == 0 && getenv("NC_DUMP_ALL")) {
            char p[512]; FILE *fp;
            snprintf(p,sizeof(p),"%s/xn_b%02lld.bin",dumpdir,(long long)k);
            fp=fopen(p,"wb"); if(fp){fwrite(f->xn,sizeof(float),H,fp);fclose(fp);}
        }
        const char *dtag1 = getenv("NC_DUMPTAG");
        if (dumpdir && k == 0 && ((pos == 0) || (dtag1 && pos == atoi(dtag1)))) {
            char p[512]; FILE *fp; char tg[32];
            snprintf(tg,sizeof(tg),"t%lld",(long long)pos);
            snprintf(p,sizeof(p),"%s/mixer_in_%s.bin",dumpdir,tg); fp=fopen(p,"wb"); if(fp){fwrite(f->xn,sizeof(float),H,fp);fclose(fp);}
            snprintf(p,sizeof(p),"%s/emb_%s.bin",dumpdir,tg); fp=fopen(p,"wb"); if(fp){fwrite(emb->data+(size_t)token*H*0,sizeof(uint16_t),0,fp);fclose(fp);}
        }
        if (dumpdir && k == 0 && (pos == 0)) {
            char p[512]; FILE *fp;
            snprintf(p,sizeof(p),"%s/mixer_in0.bin",dumpdir); fp=fopen(p,"wb"); if(fp){fwrite(f->xn,sizeof(float),H,fp);fclose(fp);}
        }
        /* MoE shortcut is read from the SAME (pre-mixer-write) streams. */
        if (d->ffn_kind == 2) {
            snprintf(nm,sizeof(nm),"layers.%lld.shortcut_moe_reader.read_logit",(long long)d->mixer_sub);
            const uint16_t *srl = wbf(f->m,nm);
            snprintf(nm,sizeof(nm),"layers.%lld.shortcut_moe_pre_norm.weight",(long long)d->mixer_sub);
            wide_read_norm(f, srl, wbf(f->m,nm), f->sc);
        }
        float *mo = f->a;
        uint64_t t1 = prof ? cwick_prof_ns() : 0;
        if (d->mixer_kind == 0) {
            cwick_nc_mixer_weights *gw = (cwick_nc_mixer_weights *)f->gpu_w;
            if (f->gpu_eng && gw)
                cwick_metal_nc_gdp_mixer(f->gpu_eng, k, &gw[k],
                                         s->rms_norm_eps_f,
                                         1.0f / sqrtf((float)s->gdp_qk_head_dim),
                                         f->xn, mo);
            else
                gdp_mixer(f, st, d->mixer_sub, f->xn, mo);
        } else dsa_mixer(f, st, d->mixer_sub, f->xn, pos, mo);
        if (prof) t_mix += (double)(cwick_prof_ns() - t1) / 1e6;
        if (dumpdir && pos == 0 && getenv("NC_DUMP_ALL")) {
            char p[512]; FILE *fp;
            snprintf(p,sizeof(p),"%s/mix_b%02lld.bin",dumpdir,(long long)k);
            fp=fopen(p,"wb"); if(fp){fwrite(mo,sizeof(float),H,fp);fclose(fp);}
        }
        if (dumpdir && pos == 0 && k == 0) {
            char p[512]; FILE *fp;
            snprintf(p,sizeof(p),"%s/mixer_out0.bin",dumpdir); fp=fopen(p,"wb"); if(fp){fwrite(mo,sizeof(float),H,fp);fclose(fp);}
        }
        const char *dtag2 = getenv("NC_DUMPTAG");
        if (dumpdir && k == 0 && dtag2 && pos == atoi(dtag2)) {
            char p[512]; FILE *fp;
            snprintf(p,sizeof(p),"%s/mixer_out_t%lld.bin",dumpdir,(long long)pos); fp=fopen(p,"wb"); if(fp){fwrite(mo,sizeof(float),H,fp);fclose(fp);}
        }
        /* Wide write (attention connection). */
        snprintf(nm,sizeof(nm),"layers.%lld.attention_connection.writer.write_logit",(long long)d->mixer_sub);
        const uint16_t *wl = wbf(f->m,nm);
        snprintf(nm,sizeof(nm),"layers.%lld.attention_connection.writer.discount.retention_logit",(long long)d->mixer_sub);
        const uint16_t *rt = wbf(f->m,nm);
        float wls[8], rls[8];
        for (int i=0;i<s->num_residuals;i++){ wls[i]=wl?cwick_bf16_to_f32(wl[i]):0; rls[i]=rt?cwick_bf16_to_f32(rt[i]):0; }
        if (dbg && k==0) fprintf(stderr, "nc L0 write_logits=%.3f,%.3f,%.3f retention=%.3f,%.3f,%.3f\n",
                                 wls[0],wls[1],wls[2],rls[0],rls[1],rls[2]);
        nc_wide_write(f->streams, mo, wls, rls, s->num_residuals, H, s->residual_max_forget);
        if (dbg) {
            float mx = 0; for (int i=0;i<H;i++){ float a=mo[i]<0?-mo[i]:mo[i]; if(a>mx)mx=a; }
            double sn = 0; for(int st=0;st<s->num_residuals*H;st++) sn+=f->streams[st]*f->streams[st];
            fprintf(stderr, "nc k=%lld sub=%lld mix=%s mo_max=%.4g stream_norm=%.4g wlog=%s rlog=%s\n",
                    (long long)k,(long long)d->mixer_sub,
                    d->mixer_kind==0?"GDP":"DSA", mx, sqrt(sn),
                    wl?"set":"NULL", rt?"set":"NULL");
        }

        if (d->ffn_kind) {
            /* ffn read (shared experts / dense FFN) */
            snprintf(nm,sizeof(nm),"layers.%lld.ffn_connection.reader.read_logit",(long long)d->conn_ffn_sub);
            const uint16_t *frl = wbf(f->m,nm);
            snprintf(nm,sizeof(nm),"layers.%lld.ffn_norm.weight",(long long)d->conn_ffn_sub);
            wide_read_norm(f, frl, wbf(f->m,nm), f->c);
            memcpy(f->fn, f->c, (size_t)H * sizeof(float));
            uint64_t t2 = prof ? cwick_prof_ns() : 0;
            if (d->ffn_kind == 1) {
                dense_ffn(f, d->ffn_sub, f->fn, f->fout);
            } else {
                /* f->sc was read before the mixer write, as in the reference. */
                moe_ffn(f, d->mixer_sub, f->fn, f->sc);
            }
            if (prof) t_ffn += (double)(cwick_prof_ns() - t2) / 1e6;
            snprintf(nm,sizeof(nm),"layers.%lld.ffn_connection.writer.write_logit",(long long)d->conn_ffn_sub);
            const uint16_t *fw = wbf(f->m,nm);
            snprintf(nm,sizeof(nm),"layers.%lld.ffn_connection.writer.discount.retention_logit",(long long)d->conn_ffn_sub);
            const uint16_t *frt = wbf(f->m,nm);
            if (dumpdir && pos == 0 && getenv("NC_DUMP_ALL")) {
                char p[512]; FILE *fp;
                snprintf(p,sizeof(p),"%s/ffn_b%02lld.bin",dumpdir,(long long)k);
                fp=fopen(p,"wb"); if(fp){fwrite(f->fout,sizeof(float),H,fp);fclose(fp);}
            }
            if (fw && frt) {
                float fwl[8], frls[8];
                for (int i=0;i<s->num_residuals;i++){ fwl[i]=cwick_bf16_to_f32(fw[i]); frls[i]=cwick_bf16_to_f32(frt[i]); }
                nc_wide_write(f->streams, f->fout, fwl, frls, s->num_residuals, H, s->residual_max_forget);
            }
        }
        const char *dtag3 = getenv("NC_DUMPTAG");
        if (dumpdir && k == 0 && dtag3 && pos == atoi(dtag3)) {
            char p[512]; FILE *fp;
            snprintf(p,sizeof(p),"%s/streams_after_b0_t%lld.bin",dumpdir,(long long)pos); fp=fopen(p,"wb"); if(fp){fwrite(f->streams,sizeof(float),(size_t)s->num_residuals*H,fp);fclose(fp);}
            snprintf(p,sizeof(p),"%s/ssm_after_b0_t%lld.bin",dumpdir,(long long)pos); fp=fopen(p,"wb"); if(fp){fwrite(st->ssm,sizeof(float),(size_t)s->gdp_v_heads*s->gdp_v_head_dim*s->gdp_qk_head_dim,fp);fclose(fp);}
        }
        if (dumpdir && pos == 0 && getenv("NC_DUMP_ALL")) {
            char p[512]; FILE *fp;
            snprintf(p,sizeof(p),"%s/streams_b%02lld.bin",dumpdir,(long long)k);
            fp=fopen(p,"wb"); if(fp){fwrite(f->streams,sizeof(float),(size_t)s->num_residuals*H,fp);fclose(fp);}
        }
    }
    /* Final readout + norm + lm head. */
    const uint16_t *ro = wbf(f->m, "wide_residual_readout.read_logit");
    float rr[8]; for (int i=0;i<s->num_residuals;i++) rr[i]=ro?cwick_bf16_to_f32(ro[i]):0;
    nc_wide_read(f->streams, rr, s->num_residuals, H, f->a);
    nc_rmsnorm(f->a, wbf(f->m,"norm.weight"), f->a, H, s->rms_norm_eps_f);
    /* DFlash2 tap: the final hidden (post-norm) is the last target tap. */
    if (f->n_taps)
        for (int t = 0; t < f->n_taps; t++)
            if (f->tap_layers[t] == f->n_blocks - 1)
                memcpy(f->taps + (size_t)t * H, f->a, (size_t)H * sizeof(float));
    const char *dumpfinal = getenv("NC_DUMP_FINAL");
    if (dumpfinal) {
        char p[512]; FILE *fp;
        snprintf(p, sizeof(p), "%s/h_%lld.bin", dumpfinal, (long long)pos);
        fp = fopen(p, "wb"); if (fp) { fwrite(f->a, sizeof(float), (size_t)H, fp); fclose(fp); }
    }
    const cwick_st_tensor *outw = nc_weight(f->m, "output.weight");
    uint64_t t3 = prof ? cwick_prof_ns() : 0;
    {
        int lm_done = 0;
        void *lb = cwick_metal_bf16_batch_begin();
        if (lb) {
            int ok = cwick_metal_bf16_batch_add(lb, outw->data, f->a, logits_out, H, s->vocab_size);
            if (ok && cwick_metal_bf16_batch_end(lb)) {
                lm_done = 1;
                for (int64_t i = 0; i < s->vocab_size; i++) logits_out[i] = nc_bf(logits_out[i]);
            }
        }
        if (!lm_done)
            nc_bf16_matvec((const uint16_t *)outw->data, f->a, logits_out, s->vocab_size, H);
    }
    if (prof) {
        t_head = (double)(cwick_prof_ns() - t3) / 1e6;
        fprintf(stderr, "ncprof pos=%lld total=%.1fms mixer=%.1f ffn=%.1f head=%.1f other=%.1f\n",
                (long long)pos, (double)(cwick_prof_ns() - tp) / 1e6,
                t_mix, t_ffn, t_head,
                (double)(cwick_prof_ns() - tp) / 1e6 - t_mix - t_ffn - t_head);
    }
    if (dumpfinal) {
        char p[512]; FILE *fp;
        snprintf(p, sizeof(p), "%s/logits_%lld.bin", dumpfinal, (long long)pos);
        fp = fopen(p, "wb"); if (fp) { fwrite(logits_out, sizeof(float), (size_t)s->vocab_size, fp); fclose(fp); }
    }
    return CWICK_OK;
}

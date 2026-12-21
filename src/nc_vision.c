/* nc_vision.c -- NemoChonk's Pixtral-style image tower, pure C.
 *
 * Reference contract (verified against the checkpoint's tensor names and the
 * shipped vLLM model definition):
 *
 *   patches (C,14,14) -> linear patch_conv -> RMSNorm(ln_pre)
 *   30 x [ RMSNorm(attn_norm) -> wq/wk/wv -> 2D RoPE -> full attention -> wo
 *          + residual; RMSNorm(ffn_norm) -> silu(w1 x)*w3 x -> w2 + residual ]
 *   RMSNorm(proj_norm) -> 2x2 patch merger (channel-major groups of four)
 *   -> w_in -> GELU(tanh) -> w_out -> language hidden.
 *
 * Pixel inputs are normalised to [-1,1] (0.5/0.5) and resized to a multiple
 * of patch_size * spatial_merge_size, matching the processor's grid rule.
 * Storage stays BF16; each linear consumes the mapped tensor directly.
 */
#include "nc_vision.h"

#include "cwick.h"
#include "h3.h"
#include "json.h"
#include "log.h"
#include "nc_model.h"
#include "util.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NCV_ATTN_BLOCK 64

static double ncv_now_ms(void) { return (double)cwick_prof_ns() / 1e6; }

typedef struct {
    nc_vision *v;
    int64_t n;
    int64_t heads;
    int64_t hd;
    const float *q;
    const float *k;
    const float *value;
    float *out;
    float *scores;      /* [heads][n_block_max][n] */
    float *probs;
    float *qblock;
    float *oblock;
    int64_t n_blocks;
    float scale;
} ncv_attn_job;

static float ncv_silu(float x) { return x / (1.0f + expf(-x)); }

static float ncv_gelu_tanh(float x) {
    const float k = 0.7978845608028654f; /* sqrt(2/pi) */
    return 0.5f * x * (1.0f + tanhf(k * (x + 0.044715f * x * x * x)));
}

static const uint16_t *ncv_weight(nc_vision *v, const char *name,
                                  int64_t r, int64_t c, cwick_error *err) {
    const cwick_st_tensor *t = nc_weight(v->m, name);
    /* 1-D safetensors entries are stored as [1, n]; validate by element count
     * so vector norms and matrices share one loader. */
    if (!t || t->dtype != CWICK_ST_BF16 || (r * c && t->rows * t->cols != r * c)) {
        cwick_error_set(err, CWICK_ERR_CONTRACT,
                        "NemoChonk vision tensor %s missing or wrong shape",
                        name);
        return NULL;
    }
    return (const uint16_t *)t->data;
}

static int64_t ncv_cfg_i(json_value *root, const char *group, const char *key,
                         int64_t fallback) {
    json_value *g = (group && *group) ? cwick_json_get(root, (char *)group) : root;
    json_value *v = g ? cwick_json_get(g, (char *)key) : NULL;
    return (v && v->kind == JSON_NUMBER) ? v->integer : fallback;
}

static double ncv_cfg_f(json_value *root, const char *group, const char *key,
                        double fallback) {
    json_value *g = (group && *group) ? cwick_json_get(root, (char *)group) : root;
    json_value *v = g ? cwick_json_get(g, (char *)key) : NULL;
    return (v && v->kind == JSON_NUMBER) ? v->number : fallback;
}

int nc_vision_open(nc_vision *v, nc_model *m, cwick_error *err) {
    cwick_error_clear(err);
    if (!v || !m || !m->opened) {
        cwick_error_set(err, CWICK_ERR_STATE, "vision tower needs an open model");
        return -1;
    }
    memset(v, 0, sizeof(*v));
    v->m = m;

    char path[1200], *text = NULL;
    size_t len = 0;
    snprintf(path, sizeof(path), "%s/params.json", m->root);
    if (cwick_read_file(path, &text, &len) != 0 || !text) {
        cwick_error_set(err, CWICK_ERR_IO, "cannot read %s", path);
        free(text);
        return -1;
    }
    json_value *root = cwick_json_parse(text, len, err);
    free(text);
    if (!root) return -1;

    v->hidden = ncv_cfg_i(root, "vision_encoder", "hidden_size", 2048);
    v->inter = ncv_cfg_i(root, "vision_encoder", "intermediate_size", 6144);
    v->layers = ncv_cfg_i(root, "vision_encoder", "num_hidden_layers", 30);
    v->heads = ncv_cfg_i(root, "vision_encoder", "num_attention_heads", 16);
    v->patch = ncv_cfg_i(root, "vision_encoder", "patch_size", 14);
    v->merge = ncv_cfg_i(root, "vision_encoder", "spatial_merge_size", 2);
    v->image_size = ncv_cfg_i(root, "vision_encoder", "image_size", 1540);
    v->rope_theta = (float)ncv_cfg_f(root, "vision_encoder", "rope_theta", 10000.0);
    v->image_token_id = ncv_cfg_i(root, "vision_encoder", "image_token_id", 10);
    v->image_break_id = ncv_cfg_i(root, "vision_encoder", "image_break_token_id", 12);
    v->image_end_id = ncv_cfg_i(root, "vision_encoder", "image_end_token_id", 13);
    json_value *ve = cwick_json_get(root, (char *)"vision_encoder");
    v->eps = (float)ncv_cfg_f(root, "vision_encoder", "rms_norm_eps",
                              ncv_cfg_f(root, NULL, "norm_eps", 1e-5));
    (void)ve;
    v->text_hidden = m->spec.hidden_size;
    v->head_dim = v->hidden / v->heads;
    cwick_json_free(root);

    if (v->hidden <= 0 || v->heads <= 0 || v->head_dim % 2 != 0 ||
        v->patch <= 0 || v->merge <= 0 || v->layers <= 0 ||
        v->text_hidden <= 0) {
        cwick_error_set(err, CWICK_ERR_CONTRACT, "invalid vision geometry");
        return -1;
    }

    v->ln_pre = ncv_weight(v, "vision_encoder.ln_pre.weight", v->hidden, 0, err);
    v->patch_conv = ncv_weight(v, "vision_encoder.patch_conv.weight",
                               v->hidden, 3 * v->patch * v->patch, err);
    v->proj_norm = ncv_weight(v, "pre_mm_projector_norm.weight", v->hidden, 0, err);
    v->merge_w = ncv_weight(v, "patch_merger.merging_layer.weight",
                            v->hidden, v->hidden * v->merge * v->merge, err);
    v->w_in = ncv_weight(v, "vision_language_adapter.w_in.weight",
                         v->text_hidden, v->hidden, err);
    v->w_out = ncv_weight(v, "vision_language_adapter.w_out.weight",
                          v->text_hidden, v->text_hidden, err);
    if (!v->ln_pre || !v->patch_conv || !v->proj_norm || !v->merge_w ||
        !v->w_in || !v->w_out) return -1;

    v->layer = (nc_vision_layer *)calloc((size_t)v->layers, sizeof(*v->layer));
    if (!v->layer) {
        cwick_error_set(err, CWICK_ERR_MEMORY, "vision layer table allocation failed");
        return -1;
    }
    char name[256];
    for (int64_t i = 0; i < v->layers; i++) {
        nc_vision_layer *l = &v->layer[i];
#define NCV_LW(field, fmt, r, c)                                               \
        snprintf(name, sizeof(name), fmt, (long long)i);                       \
        l->field = ncv_weight(v, name, (r), (c), err);                         \
        if (!l->field) return -1;
        NCV_LW(wq, "vision_encoder.transformer.layers.%lld.attention.wq.weight",
               v->hidden, v->hidden)
        NCV_LW(wk, "vision_encoder.transformer.layers.%lld.attention.wk.weight",
               v->hidden, v->hidden)
        NCV_LW(wv, "vision_encoder.transformer.layers.%lld.attention.wv.weight",
               v->hidden, v->hidden)
        NCV_LW(wo, "vision_encoder.transformer.layers.%lld.attention.wo.weight",
               v->hidden, v->hidden)
        NCV_LW(attn_norm, "vision_encoder.transformer.layers.%lld.attention_norm.weight",
               v->hidden, 0)
        NCV_LW(ffn_norm, "vision_encoder.transformer.layers.%lld.ffn_norm.weight",
               v->hidden, 0)
        NCV_LW(w1, "vision_encoder.transformer.layers.%lld.feed_forward.w1.weight",
               v->inter, v->hidden)
        NCV_LW(w2, "vision_encoder.transformer.layers.%lld.feed_forward.w2.weight",
               v->hidden, v->inter)
        NCV_LW(w3, "vision_encoder.transformer.layers.%lld.feed_forward.w3.weight",
               v->inter, v->hidden)
#undef NCV_LW
    }

    /* precompute_freqs_cis_2d: even dims carry row frequencies, odd dims
     * carry column frequencies, concatenated into head_dim/2 angles. */
    v->rope_side = v->image_size / v->patch;
    int64_t half = v->head_dim / 2, nh = half / 2;
    size_t tab = (size_t)v->rope_side * (size_t)v->rope_side * (size_t)half;
    v->rope_cos = (float *)cwick_xmalloc(tab * sizeof(float));
    v->rope_sin = (float *)cwick_xmalloc(tab * sizeof(float));
    /* 2D RoPE (reference precompute_freqs_cis_2d): freqs = 1/theta^(2k/dim)
     * for k in 0..half-1; row pairs take the even entries (k = 2i), column
     * pairs the odd entries (k = 2i+1). The exponent is therefore 4i/dim for
     * rows and (4i+2)/dim for columns -- not 2i/dim. */
    for (int64_t i = 0; i < nh; i++) {
        double freq = 1.0 / pow((double)v->rope_theta,
                               (double)(4 * i) / (double)v->head_dim);
        double freq_w = 1.0 / pow((double)v->rope_theta,
                                 (double)(4 * i + 2) / (double)v->head_dim);
        for (int64_t r = 0; r < v->rope_side; r++)
            for (int64_t c = 0; c < v->rope_side; c++) {
                size_t base = ((size_t)r * (size_t)v->rope_side + (size_t)c) *
                              (size_t)half;
                v->rope_cos[base + i] = (float)cos((double)r * freq);
                v->rope_sin[base + i] = (float)sin((double)r * freq);
                v->rope_cos[base + nh + i] = (float)cos((double)c * freq_w);
                v->rope_sin[base + nh + i] = (float)sin((double)c * freq_w);
            }
    }
    v->opened = true;
    return 0;
}

void nc_vision_close(nc_vision *v) {
    if (!v || !v->opened) return;
    free(v->layer);
    free(v->rope_cos);
    free(v->rope_sin);
    memset(v, 0, sizeof(*v));
}

static void ncv_resize_rgb(const float *src, int64_t sw, int64_t sh,
                           float *dst, int64_t dw, int64_t dh) {
    for (int64_t y = 0; y < dh; y++) {
        double sy = (double)(y + 0.5) * (double)sh / (double)dh - 0.5;
        if (sy < 0) sy = 0;
        if (sy > sh - 1) sy = sh - 1;
        int64_t y0 = (int64_t)sy, y1 = y0 + 1 < sh ? y0 + 1 : y0;
        double fy = sy - y0;
        for (int64_t x = 0; x < dw; x++) {
            double sx = (double)(x + 0.5) * (double)sw / (double)dw - 0.5;
            if (sx < 0) sx = 0;
            if (sx > sw - 1) sx = sw - 1;
            int64_t x0 = (int64_t)sx, x1 = x0 + 1 < sw ? x0 + 1 : x0;
            double fx = sx - x0;
            for (int64_t ch = 0; ch < 3; ch++) {
                double p00 = src[((y0 * sw) + x0) * 3 + ch];
                double p01 = src[((y0 * sw) + x1) * 3 + ch];
                double p10 = src[((y1 * sw) + x0) * 3 + ch];
                double p11 = src[((y1 * sw) + x1) * 3 + ch];
                double top = p00 + (p01 - p00) * fx;
                double bot = p10 + (p11 - p10) * fx;
                dst[((y * dw) + x) * 3 + ch] = (float)(top + (bot - top) * fy);
            }
        }
    }
}

static void ncv_rope(float *q, float *k, int64_t n, int64_t hidden,
                     int64_t head_dim, const nc_vision *v,
                     const int64_t *row, const int64_t *col) {
    int64_t half = head_dim / 2;
    for (int64_t t = 0; t < n; t++) {
        int64_t r = row[t], c = col[t];
        if (r < 0) r = 0;
        if (c < 0) c = 0;
        if (r >= v->rope_side) r = v->rope_side - 1;
        if (c >= v->rope_side) c = v->rope_side - 1;
        size_t base = ((size_t)r * (size_t)v->rope_side + (size_t)c) *
                      (size_t)half;
        const float *cs = v->rope_cos + base;
        const float *sn = v->rope_sin + base;
        for (int64_t h = 0; h < hidden / head_dim; h++) {
            float *qv = q + (size_t)t * hidden + (size_t)h * head_dim;
            float *kv = k + (size_t)t * hidden + (size_t)h * head_dim;
            for (int64_t i = 0; i < half; i++) {
                int64_t a = 2 * i, b = 2 * i + 1;
                float qa = qv[a], qb = qv[b], ka = kv[a], kb = kv[b];
                qv[a] = qa * cs[i] - qb * sn[i];
                qv[b] = qa * sn[i] + qb * cs[i];
                kv[a] = ka * cs[i] - kb * sn[i];
                kv[b] = ka * sn[i] + kb * cs[i];
            }
        }
    }
}

static void ncv_attn_range(void *arg, int64_t lo, int64_t hi) {
    ncv_attn_job *a = (ncv_attn_job *)arg;
    const int64_t n = a->n, hd = a->hd, heads = a->heads, H = a->v->hidden;
    for (int64_t h = lo; h < hi && h < heads; h++) {
        float *scores = a->scores + (size_t)h * (size_t)a->n_blocks *
                        (size_t)NCV_ATTN_BLOCK * (size_t)n;
        for (int64_t b = 0; b < n; b += NCV_ATTN_BLOCK) {
            int64_t bb = n - b < NCV_ATTN_BLOCK ? n - b : NCV_ATTN_BLOCK;
            const float *qb = a->q + b * a->v->hidden + h * hd;
            const float *kh = a->k + h * hd;
            const float *vh = a->value + h * hd;
            /* q/k/v are token-major [n][H]; each head slice has row stride H. */
            cwick_gemm_f32_strided(scores, bb, hd, n, qb, H, kh, H, n, 1);
            for (int64_t i = 0; i < bb; i++)
                for (int64_t j = 0; j < n; j++) scores[i * n + j] *= a->scale;
            for (int64_t i = 0; i < bb; i++) {
                float *p = scores + i * n;
                float mx = p[0];
                for (int64_t j = 1; j < n; j++) if (p[j] > mx) mx = p[j];
                double sum = 0.0;
                for (int64_t j = 0; j < n; j++) {
                    p[j] = (float)exp((double)(p[j] - mx));
                    sum += p[j];
                }
                float inv = (float)(1.0 / sum);
                for (int64_t j = 0; j < n; j++) p[j] *= inv;
            }
            float *ob = a->out + b * a->v->hidden + h * hd;
            cwick_gemm_f32_strided(ob, bb, n, hd, scores, n, vh, H, H, 0);
        }
    }
}

int nc_vision_embed_rgb(nc_vision *v, const float *rgb, int64_t height,
                        int64_t width, float **embeds, int64_t *n_tokens,
                        int64_t *rows, int64_t *cols, cwick_error *err) {
    cwick_error_clear(err);
    if (embeds) *embeds = NULL;
    if (n_tokens) *n_tokens = 0;
    if (rows) *rows = 0;
    if (cols) *cols = 0;
    if (!v || !v->opened || !rgb || height <= 0 || width <= 0 || !embeds) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT, "invalid vision input");
        return -1;
    }
    const int64_t step = v->patch * v->merge;
    double scale = 1.0;
    if (width > v->image_size || height > v->image_size)
        scale = (double)v->image_size / (double)(width > height ? width : height);
    int64_t sw = (int64_t)(width * scale + 0.5), sh = (int64_t)(height * scale + 0.5);
    if (sw < step) sw = step;
    if (sh < step) sh = step;
    sw = ((sw + step - 1) / step) * step;
    sh = ((sh + step - 1) / step) * step;
    float *img = NULL;
    if (sw == width && sh == height) {
        img = (float *)cwick_xmalloc((size_t)sw * (size_t)sh * 3 * sizeof(float));
        memcpy(img, rgb, (size_t)sw * (size_t)sh * 3 * sizeof(float));
    } else {
        img = (float *)cwick_xmalloc((size_t)sw * (size_t)sh * 3 * sizeof(float));
        ncv_resize_rgb(rgb, width, height, img, sw, sh);
    }
    for (size_t i = 0; i < (size_t)sw * (size_t)sh * 3; i++)
        img[i] = 2.0f * img[i] - 1.0f;

    int64_t prow = sh / v->patch, pcol = sw / v->patch;
    int64_t n = prow * pcol;
    int64_t pdim = 3 * v->patch * v->patch;
    if (n > 16384) {
        free(img);
        cwick_error_set(err, CWICK_ERR_ARGUMENT, "image produces too many patches");
        return -1;
    }
    float *patches = (float *)cwick_xmalloc((size_t)n * (size_t)pdim * sizeof(float));
    int64_t *prow_of = (int64_t *)cwick_xmalloc((size_t)n * sizeof(int64_t));
    int64_t *pcol_of = (int64_t *)cwick_xmalloc((size_t)n * sizeof(int64_t));
    for (int64_t pr = 0; pr < prow; pr++)
        for (int64_t pc = 0; pc < pcol; pc++) {
            int64_t t = pr * pcol + pc;
            prow_of[t] = pr; pcol_of[t] = pc;
            for (int64_t ch = 0; ch < 3; ch++)
                for (int64_t py = 0; py < v->patch; py++)
                    for (int64_t px = 0; px < v->patch; px++)
                        patches[t * pdim + (ch * v->patch + py) * v->patch + px] =
                            img[(((pr * v->patch + py) * sw) + pc * v->patch + px) *
                                3 + ch];
        }
    free(img);

    const int64_t H = v->hidden, I = v->inter, D = v->head_dim;
    float *x = (float *)cwick_xmalloc((size_t)n * (size_t)H * sizeof(float));
    float *nx = (float *)cwick_xmalloc((size_t)n * (size_t)H * sizeof(float));
    float *q = (float *)cwick_xmalloc((size_t)n * (size_t)H * sizeof(float));
    float *k = (float *)cwick_xmalloc((size_t)n * (size_t)H * sizeof(float));
    float *vv = (float *)cwick_xmalloc((size_t)n * (size_t)H * sizeof(float));
    float *gate = (float *)cwick_xmalloc((size_t)n * (size_t)I * sizeof(float));
    float *up = (float *)cwick_xmalloc((size_t)n * (size_t)I * sizeof(float));
    float *act = (float *)cwick_xmalloc((size_t)n * (size_t)I * sizeof(float));
    float *down = (float *)cwick_xmalloc((size_t)n * (size_t)H * sizeof(float));
    double t0 = ncv_now_ms();

    cwick_gemm_bf16(x, n, pdim, H, patches, v->patch_conv);
    free(patches);
    for (int64_t t = 0; t < n; t++)
        nc_rmsnorm(x + t * H, v->ln_pre, x + t * H, H, v->eps);

    int64_t nb = (n + NCV_ATTN_BLOCK - 1) / NCV_ATTN_BLOCK;
    ncv_attn_job job;
    memset(&job, 0, sizeof(job));
    job.v = v; job.n = n; job.heads = v->heads; job.hd = D;
    job.q = q; job.k = k; job.value = vv; job.out = nx;
    job.n_blocks = nb;
    job.scale = 1.0f / sqrtf((float)D);
    job.scores = (float *)cwick_xmalloc(
        (size_t)v->heads * (size_t)nb * (size_t)NCV_ATTN_BLOCK *
        (size_t)n * sizeof(float));
    for (int64_t l = 0; l < v->layers; l++) {
        nc_vision_layer *wl = &v->layer[l];
        for (int64_t t = 0; t < n; t++)
            nc_rmsnorm(x + t * H, wl->attn_norm, nx + t * H, H, v->eps);
        cwick_gemm_bf16(q, n, H, H, nx, wl->wq);
        cwick_gemm_bf16(k, n, H, H, nx, wl->wk);
        cwick_gemm_bf16(vv, n, H, H, nx, wl->wv);
        ncv_rope(q, k, n, H, D, v, prow_of, pcol_of);
        cwick_pool_for_items(v->heads, &job, ncv_attn_range);
        cwick_gemm_bf16(down, n, H, H, nx, wl->wo);
        for (int64_t t = 0; t < n; t++)
            for (int64_t d = 0; d < H; d++) x[t * H + d] += down[t * H + d];

        for (int64_t t = 0; t < n; t++)
            nc_rmsnorm(x + t * H, wl->ffn_norm, nx + t * H, H, v->eps);
        cwick_gemm_bf16(gate, n, H, I, nx, wl->w1);
        cwick_gemm_bf16(up, n, H, I, nx, wl->w3);
        for (int64_t i = 0; i < n * I; i++)
            act[i] = ncv_silu(gate[i]) * up[i];
        cwick_gemm_bf16(down, n, I, H, act, wl->w2);
        for (int64_t t = 0; t < n; t++)
            for (int64_t d = 0; d < H; d++) x[t * H + d] += down[t * H + d];
        if (getenv("CWICK_NC_VISION_VERBOSE") && l % 10 == 0)
            CWICK_INFO("nc-vision", "layer %lld/%lld %.0f ms",
                       (long long)l, (long long)v->layers, ncv_now_ms() - t0);
    }
    free(job.scores);
    free(q); free(k); free(vv); free(nx); free(gate); free(up); free(act); free(down);
    free(prow_of); free(pcol_of);

    for (int64_t t = 0; t < n; t++)
        nc_rmsnorm(x + t * H, v->proj_norm, x + t * H, H, v->eps);

    /* Patch merger: torch.unfold groups per-channel, in (dy,dx) order. */
    int64_t mr = prow / v->merge, mc = pcol / v->merge;
    int64_t mcount = mr * mc;
    int64_t mwidth = H * v->merge * v->merge;
    float *merged = (float *)cwick_xmalloc((size_t)mcount * (size_t)mwidth * sizeof(float));
    for (int64_t r = 0; r < mr; r++)
        for (int64_t c = 0; c < mc; c++) {
            float *dst = merged + (size_t)(r * mc + c) * (size_t)mwidth;
            for (int64_t d = 0; d < H; d++) {
                size_t o = (size_t)d * (size_t)(v->merge * v->merge);
                dst[o + 0] = x[((r * v->merge) * pcol + c * v->merge) * H + d];
                dst[o + 1] = x[((r * v->merge) * pcol + c * v->merge + 1) * H + d];
                dst[o + 2] = x[(((r * v->merge + 1) * pcol) + c * v->merge) * H + d];
                dst[o + 3] = x[(((r * v->merge + 1) * pcol) + c * v->merge + 1) * H + d];
            }
        }
    free(x);

    float *proj = (float *)cwick_xmalloc((size_t)mcount * (size_t)v->text_hidden *
                                         sizeof(float));
    cwick_gemm_bf16(proj, mcount, mwidth, H, merged, v->merge_w);
    free(merged);
    cwick_gemm_bf16(x = (float *)cwick_xmalloc((size_t)mcount *
                                               (size_t)v->text_hidden * sizeof(float)),
                    mcount, H, v->text_hidden, proj, v->w_in);
    free(proj);
    for (int64_t i = 0; i < mcount * v->text_hidden; i++)
        x[i] = ncv_gelu_tanh(x[i]);
    float *out = (float *)cwick_xmalloc((size_t)mcount * (size_t)v->text_hidden *
                                        sizeof(float));
    cwick_gemm_bf16(out, mcount, v->text_hidden, v->text_hidden, x, v->w_out);
    free(x);

    *embeds = out;
    *n_tokens = mcount;
    *rows = mr;
    *cols = mc;
    CWICK_INFO("nc-vision", "image %lldx%lld -> %lldx%lld patches, %lld tokens, %.0f ms",
               (long long)width, (long long)height, (long long)prow, (long long)pcol,
               (long long)mcount, ncv_now_ms() - t0);
    return 0;
}

int nc_vision_embed(nc_vision *v, const uint8_t *data, size_t len,
                    float **embeds, int64_t *n_tokens, int64_t *rows,
                    int64_t *cols, cwick_error *err) {
    float *rgb = NULL;
    int w = 0, h = 0;
    if (!v || !v->opened || !data || !len) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT, "invalid image bytes");
        return -1;
    }
    if (!h3_png_decode(data, len, &rgb, &w, &h, err)) return -1;
    (void)h;
    int r = nc_vision_embed_rgb(v, rgb, (int64_t)h, (int64_t)w, embeds, n_tokens, rows, cols, err);
    free(rgb);
    return r;
}

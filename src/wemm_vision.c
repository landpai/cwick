/* wemm_vision.c — complete WeMM ViT: patch embed, learned interpolated 2-D
 * positions, full-resolution 2-D RoPE, 27 non-causal transformer blocks, and
 * the pre-shuffle-norm four-patch merger.
 *
 * Checkpoint matrices stay in their mapped BF16/F32 representation and run
 * through cwick_gemm_bf16 / cwick_gemm_f32. Activations and reductions are FP32;
 * this widens the published BF16 weights but never reduces their precision.
 */
#include "wemm_vision.h"

#include <Accelerate/Accelerate.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "json.h"
#include "log.h"
#include "util.h"

#define WV_D 1152
#define WV_HEADS 16
#define WV_HD (WV_D / WV_HEADS)
#define WV_LAYERS 27
#define WV_INTER 4304
#define WV_PATCH 16
#define WV_TEMPORAL 2
#define WV_MERGE 2
#define WV_PATCH_DIM (3 * WV_TEMPORAL * WV_PATCH * WV_PATCH)
#define WV_MERGED_D (WV_D * WV_MERGE * WV_MERGE)
#define WV_POS_SIDE 48
#define WV_POS_ROWS (WV_POS_SIDE * WV_POS_SIDE)
#define WV_OUT WEMM_VISION_OUTPUT_DIM
#define WV_PREFIX "model.visual."

typedef struct {
    const void *data;
    cwick_st_dtype dtype;
    int64_t rows, cols;
} wv_matrix;

typedef struct {
    float *weight;
    float *bias;
    int64_t n;
} wv_norm;

typedef struct {
    wv_norm norm1, norm2;
    wv_matrix qkv, proj, fc1, fc2;
    float *qkv_bias, *proj_bias, *fc1_bias, *fc2_bias;
} wv_layer;

struct wemm_vision {
    const cwick_safetensors *saf;
    wv_matrix patch, merger_fc1, merger_fc2;
    float *patch_bias, *merger_fc1_bias, *merger_fc2_bias;
    wv_norm merger_norm;
    float *pos_embed; /* [2304][1152], widened once for interpolation */
    wv_layer *layers;
    float mean[3], std[3];
};

static float *wv_alloc(size_t n) {
    if (n > SIZE_MAX / sizeof(float)) return NULL;
    return (float *)calloc(n ? n : 1, sizeof(float));
}

static bool wv_matrix_bind(const cwick_safetensors *saf, const char *name,
                           int64_t rows, int64_t cols, wv_matrix *m,
                           cwick_error *err) {
    cwick_st_tensor t;
    if (cwick_safetensors_get(saf, name, &t, err) != CWICK_OK) return false;
    if ((t.dtype != CWICK_ST_BF16 && t.dtype != CWICK_ST_F32) ||
        t.rows != rows || t.cols != cols) {
        cwick_error_set(err, CWICK_ERR_CONTRACT,
                        "%s is %lldx%lld dtype %d, expected %lldx%lld BF16/F32",
                        name, (long long)t.rows, (long long)t.cols, (int)t.dtype,
                        (long long)rows, (long long)cols);
        return false;
    }
    m->data = t.data;
    m->dtype = t.dtype;
    m->rows = rows;
    m->cols = cols;
    return true;
}

static float *wv_vector_bind(const cwick_safetensors *saf, const char *name,
                             int64_t n, cwick_error *err) {
    cwick_st_tensor t;
    if (cwick_safetensors_get(saf, name, &t, err) != CWICK_OK) return NULL;
    if ((t.dtype != CWICK_ST_BF16 && t.dtype != CWICK_ST_F32) ||
        t.rows != 1 || t.cols != n) {
        cwick_error_set(err, CWICK_ERR_CONTRACT,
                        "%s is %lldx%lld dtype %d, expected vector[%lld] BF16/F32",
                        name, (long long)t.rows, (long long)t.cols, (int)t.dtype,
                        (long long)n);
        return NULL;
    }
    float *v = wv_alloc((size_t)n);
    if (!v) {
        cwick_error_set(err, CWICK_ERR_MEMORY, "cannot allocate %s", name);
        return NULL;
    }
    if (t.dtype == CWICK_ST_F32) {
        memcpy(v, t.data, (size_t)n * sizeof(float));
    } else {
        const uint16_t *p = (const uint16_t *)t.data;
        for (int64_t i = 0; i < n; i++) v[i] = cwick_bf16_fast(p[i]);
    }
    return v;
}

static bool wv_norm_bind(const cwick_safetensors *saf, const char *prefix,
                         int64_t n, wv_norm *norm, cwick_error *err) {
    char name[256];
    snprintf(name, sizeof(name), "%s.weight", prefix);
    norm->weight = wv_vector_bind(saf, name, n, err);
    if (!norm->weight) return false;
    snprintf(name, sizeof(name), "%s.bias", prefix);
    norm->bias = wv_vector_bind(saf, name, n, err);
    if (!norm->bias) return false;
    norm->n = n;
    return true;
}

static void wv_norm_free(wv_norm *n) {
    free(n->weight);
    free(n->bias);
    memset(n, 0, sizeof(*n));
}

static json_value *wv_config_read(const char *root, cwick_error *err) {
    char path[1152];
    cwick_path_join(path, sizeof(path), root, "config.json");
    char *text = NULL;
    size_t len = 0;
    if (cwick_read_file(path, &text, &len) != 0) {
        cwick_error_set(err, CWICK_ERR_IO, "cannot read %s", path);
        return NULL;
    }
    json_value *v = cwick_json_parse(text, len, err);
    free(text);
    if (!v || v->kind != JSON_OBJECT) {
        if (v) cwick_json_free(v);
        cwick_error_set(err, CWICK_ERR_PARSE, "%s is not a JSON object", path);
        return NULL;
    }
    return v;
}

static bool wv_expect_int(json_value *obj, const char *key, int64_t want,
                          cwick_error *err) {
    json_value *v = cwick_json_get(obj, key);
    if (!v || v->kind != JSON_NUMBER || cwick_json_int(v, -1) != want) {
        cwick_error_set(err, CWICK_ERR_CONTRACT,
                        "vision config %s must be %lld", key, (long long)want);
        return false;
    }
    return true;
}

static bool wv_expect_str(json_value *obj, const char *key, const char *want,
                          cwick_error *err) {
    const char *s = cwick_json_str(cwick_json_get(obj, key));
    if (!s || strcmp(s, want) != 0) {
        cwick_error_set(err, CWICK_ERR_CONTRACT,
                        "vision config %s must be %s", key, want);
        return false;
    }
    return true;
}

static bool wv_processor_read(const char *root, wemm_vision *v,
                              cwick_error *err) {
    char path[1152];
    cwick_path_join(path, sizeof(path), root, "preprocessor_config.json");
    char *text = NULL;
    size_t len = 0;
    if (cwick_read_file(path, &text, &len) != 0) {
        cwick_error_set(err, CWICK_ERR_IO, "cannot read %s", path);
        return false;
    }
    json_value *cfg = cwick_json_parse(text, len, err);
    free(text);
    if (!cfg || cfg->kind != JSON_OBJECT) {
        if (cfg) cwick_json_free(cfg);
        cwick_error_set(err, CWICK_ERR_PARSE, "bad image processor config");
        return false;
    }
    bool ok = wv_expect_int(cfg, "patch_size", WV_PATCH, err) &&
              wv_expect_int(cfg, "temporal_patch_size", WV_TEMPORAL, err) &&
              wv_expect_int(cfg, "merge_size", WV_MERGE, err);
    json_value *mean = cwick_json_get(cfg, "image_mean");
    json_value *std = cwick_json_get(cfg, "image_std");
    if (!mean || mean->kind != JSON_ARRAY || cwick_json_array_len(mean) != 3 ||
        !std || std->kind != JSON_ARRAY || cwick_json_array_len(std) != 3) {
        cwick_error_set(err, CWICK_ERR_CONTRACT,
                        "image processor needs three image_mean/image_std values");
        ok = false;
    } else {
        for (int i = 0; i < 3; i++) {
            v->mean[i] = (float)cwick_json_num(cwick_json_array_at(mean, (size_t)i), NAN);
            v->std[i] = (float)cwick_json_num(cwick_json_array_at(std, (size_t)i), NAN);
            if (!isfinite(v->mean[i]) || !isfinite(v->std[i]) || v->std[i] <= 0.0f)
                ok = false;
        }
        if (!ok)
            cwick_error_set(err, CWICK_ERR_CONTRACT,
                            "image processor mean/std must be finite, std positive");
    }
    cwick_json_free(cfg);
    return ok;
}

static bool wv_layer_bind(const cwick_safetensors *saf, int index,
                          wv_layer *l, cwick_error *err) {
    char p[256];
#define WV_LAYER_MAT(field, suffix, rows, cols)                              \
    do {                                                                     \
        snprintf(p, sizeof(p), WV_PREFIX "blocks.%d.%s", index, suffix);      \
        if (!wv_matrix_bind(saf, p, rows, cols, &l->field, err)) return false; \
    } while (0)
    WV_LAYER_MAT(qkv, "attn.qkv.weight", 3 * WV_D, WV_D);
    WV_LAYER_MAT(proj, "attn.proj.weight", WV_D, WV_D);
    WV_LAYER_MAT(fc1, "mlp.linear_fc1.weight", WV_INTER, WV_D);
    WV_LAYER_MAT(fc2, "mlp.linear_fc2.weight", WV_D, WV_INTER);
#undef WV_LAYER_MAT
#define WV_LAYER_VEC(field, suffix, n)                                       \
    do {                                                                     \
        snprintf(p, sizeof(p), WV_PREFIX "blocks.%d.%s", index, suffix);      \
        l->field = wv_vector_bind(saf, p, n, err);                            \
        if (!l->field) return false;                                         \
    } while (0)
    WV_LAYER_VEC(qkv_bias, "attn.qkv.bias", 3 * WV_D);
    WV_LAYER_VEC(proj_bias, "attn.proj.bias", WV_D);
    WV_LAYER_VEC(fc1_bias, "mlp.linear_fc1.bias", WV_INTER);
    WV_LAYER_VEC(fc2_bias, "mlp.linear_fc2.bias", WV_D);
#undef WV_LAYER_VEC
    snprintf(p, sizeof(p), WV_PREFIX "blocks.%d.norm1", index);
    if (!wv_norm_bind(saf, p, WV_D, &l->norm1, err)) return false;
    snprintf(p, sizeof(p), WV_PREFIX "blocks.%d.norm2", index);
    if (!wv_norm_bind(saf, p, WV_D, &l->norm2, err)) return false;
    return true;
}

/* Both WeMM and Qwen4 ship a byte-identical Qwen-ViT tower (1152/16/27,
 * patch 16 / temporal 2 / merge 2, BF16 weights, 2048 output). Only the
 * checkpoint's top-level model_type and the presence of a `dtype` field in
 * vision_config differ. `want_type` selects the accepted model_type; the
 * geometry checks below are shared and strict for both. */
wemm_vision *wemm_vision_open_typed(const char *root,
                                    const cwick_safetensors *saf,
                                    const char *want_type, cwick_error *err) {
    cwick_error_clear(err);
    if (!saf || (!root && !saf->root)) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT, "vision needs a checkpoint root and safetensors");
        return NULL;
    }
    if (!root) root = saf->root;
    json_value *cfg = wv_config_read(root, err);
    if (!cfg) return NULL;
    json_value *vc = cwick_json_get(cfg, "vision_config");
    bool ok = wv_expect_str(cfg, "model_type", want_type, err);
    if (!vc || vc->kind != JSON_OBJECT) {
        cwick_error_set(err, CWICK_ERR_CONTRACT, "missing vision_config");
        ok = false;
    } else {
        ok = ok && wv_expect_int(vc, "depth", WV_LAYERS, err) &&
             wv_expect_int(vc, "hidden_size", WV_D, err) &&
             wv_expect_int(vc, "num_heads", WV_HEADS, err) &&
             wv_expect_int(vc, "intermediate_size", WV_INTER, err) &&
             wv_expect_int(vc, "in_channels", 3, err) &&
             wv_expect_int(vc, "num_position_embeddings", WV_POS_ROWS, err) &&
             wv_expect_int(vc, "out_hidden_size", WV_OUT, err) &&
             wv_expect_int(vc, "patch_size", WV_PATCH, err) &&
             wv_expect_int(vc, "temporal_patch_size", WV_TEMPORAL, err) &&
             wv_expect_int(vc, "spatial_merge_size", WV_MERGE, err) &&
             wv_expect_str(vc, "hidden_act", "gelu_pytorch_tanh", err);
        /* Qwen4 omits `dtype` in vision_config; WeMM states bfloat16. Check it
         * only when the field is present, so both pass on their own terms. */
        json_value *dt = cwick_json_get(vc, "dtype");
        if (dt) ok = ok && wv_expect_str(vc, "dtype", "bfloat16", err);
    }
    cwick_json_free(cfg);
    if (!ok) return NULL;

    wemm_vision *v = (wemm_vision *)calloc(1, sizeof(*v));
    if (!v) {
        cwick_error_set(err, CWICK_ERR_MEMORY, "cannot allocate vision tower");
        return NULL;
    }
    v->saf = saf;
    if (!wv_processor_read(root, v, err) ||
        !wv_matrix_bind(saf, WV_PREFIX "patch_embed.proj.weight",
                        WV_D, WV_PATCH_DIM, &v->patch, err) ||
        !wv_matrix_bind(saf, WV_PREFIX "merger.linear_fc1.weight",
                        WV_MERGED_D, WV_MERGED_D, &v->merger_fc1, err) ||
        !wv_matrix_bind(saf, WV_PREFIX "merger.linear_fc2.weight",
                        WV_OUT, WV_MERGED_D, &v->merger_fc2, err) ||
        !wv_norm_bind(saf, WV_PREFIX "merger.norm", WV_D, &v->merger_norm, err)) {
        wemm_vision_close(v);
        return NULL;
    }
    v->patch_bias = wv_vector_bind(saf, WV_PREFIX "patch_embed.proj.bias", WV_D, err);
    v->merger_fc1_bias = wv_vector_bind(saf, WV_PREFIX "merger.linear_fc1.bias",
                                        WV_MERGED_D, err);
    v->merger_fc2_bias = wv_vector_bind(saf, WV_PREFIX "merger.linear_fc2.bias",
                                        WV_OUT, err);
    if (!v->patch_bias || !v->merger_fc1_bias || !v->merger_fc2_bias) {
        wemm_vision_close(v);
        return NULL;
    }
    cwick_st_tensor pos;
    if (cwick_safetensors_get(saf, WV_PREFIX "pos_embed.weight", &pos, err) != CWICK_OK) {
        wemm_vision_close(v);
        return NULL;
    }
    if ((pos.dtype != CWICK_ST_BF16 && pos.dtype != CWICK_ST_F32) ||
        pos.rows != WV_POS_ROWS || pos.cols != WV_D) {
        cwick_error_set(err, CWICK_ERR_CONTRACT,
                        "visual position embedding is not %dx%d BF16/F32",
                        WV_POS_ROWS, WV_D);
        wemm_vision_close(v);
        return NULL;
    }
    v->pos_embed = wv_alloc((size_t)WV_POS_ROWS * WV_D);
    if (!v->pos_embed) {
        cwick_error_set(err, CWICK_ERR_MEMORY, "cannot widen visual positions");
        wemm_vision_close(v);
        return NULL;
    }
    if (pos.dtype == CWICK_ST_F32) {
        memcpy(v->pos_embed, pos.data, (size_t)WV_POS_ROWS * WV_D * sizeof(float));
    } else {
        const uint16_t *p = (const uint16_t *)pos.data;
        for (size_t i = 0; i < (size_t)WV_POS_ROWS * WV_D; i++)
            v->pos_embed[i] = cwick_bf16_fast(p[i]);
    }
    v->layers = (wv_layer *)calloc((size_t)WV_LAYERS, sizeof(*v->layers));
    if (!v->layers) {
        cwick_error_set(err, CWICK_ERR_MEMORY, "cannot allocate vision layers");
        wemm_vision_close(v);
        return NULL;
    }
    for (int i = 0; i < WV_LAYERS; i++) {
        if (!wv_layer_bind(saf, i, &v->layers[i], err)) {
            wemm_vision_close(v);
            return NULL;
        }
    }
    return v;
}

wemm_vision *wemm_vision_open(const char *root, const cwick_safetensors *saf,
                              cwick_error *err) {
    return wemm_vision_open_typed(root, saf, "wemm_qwen3_5_moe", err);
}

void wemm_vision_close(wemm_vision *v) {
    if (!v) return;
    free(v->patch_bias);
    free(v->merger_fc1_bias);
    free(v->merger_fc2_bias);
    wv_norm_free(&v->merger_norm);
    free(v->pos_embed);
    if (v->layers) {
        for (int i = 0; i < WV_LAYERS; i++) {
            wv_layer *l = &v->layers[i];
            free(l->qkv_bias); free(l->proj_bias);
            free(l->fc1_bias); free(l->fc2_bias);
            wv_norm_free(&l->norm1); wv_norm_free(&l->norm2);
        }
    }
    free(v->layers);
    free(v);
}

int wemm_vision_token_count(int width, int height) {
    if (width <= 0 || height <= 0 || (width % 32) || (height % 32)) return -1;
    int64_t gw = width / WV_PATCH, gh = height / WV_PATCH;
    int64_t n = (gw / WV_MERGE) * (gh / WV_MERGE);
    return n <= INT_MAX ? (int)n : -1;
}

static void wv_linear(float *out, const float *in, int64_t rows,
                      const wv_matrix *m, const float *bias) {
    if (m->dtype == CWICK_ST_F32)
        cwick_gemm_f32(out, rows, m->cols, m->rows, in, (const float *)m->data);
    else
        cwick_gemm_bf16(out, rows, m->cols, m->rows, in, m->data);
    if (bias) {
        for (int64_t r = 0; r < rows; r++) {
            float *dst = out + (size_t)r * (size_t)m->rows;
            for (int64_t j = 0; j < m->rows; j++) dst[j] += bias[j];
        }
    }
}

static void wv_layer_norm(float *out, const float *in, const wv_norm *norm,
                          float eps) {
    const int64_t n = norm->n;
    double mean = 0.0;
    for (int64_t i = 0; i < n; i++) mean += in[i];
    mean /= (double)n;
    double var = 0.0;
    for (int64_t i = 0; i < n; i++) {
        double d = (double)in[i] - mean;
        var += d * d;
    }
    float inv = (float)(1.0 / sqrt(var / (double)n + (double)eps));
    for (int64_t i = 0; i < n; i++)
        out[i] = ((float)((double)in[i] - mean) * inv) * norm->weight[i] + norm->bias[i];
}

static void wv_norm_rows(float *out, const float *in, int64_t rows,
                         const wv_norm *norm, float eps) {
    for (int64_t r = 0; r < rows; r++)
        wv_layer_norm(out + (size_t)r * (size_t)norm->n,
                      in + (size_t)r * (size_t)norm->n, norm, eps);
}

static void wv_gelu_tanh(float *x, size_t n) {
    const float k = 0.7978845608028654f;
    for (size_t i = 0; i < n; i++) {
        float v = x[i];
        x[i] = 0.5f * v * (1.0f + tanhf(k * (v + 0.044715f * v * v * v)));
    }
}

static void wv_gelu_erf(float *x, size_t n) {
    for (size_t i = 0; i < n; i++) {
        float v = x[i];
        x[i] = 0.5f * v * (1.0f + erff(v * 0.7071067811865476f));
    }
}

/* One non-causal attention batch. Q/K/V are [seq][heads*hd]. */
static bool wv_attention(float *out, const float *q, const float *k,
                         const float *v, int seq, int heads, int hd,
                         float scale, cwick_error *err) {
    size_t score_n = (size_t)seq * (size_t)seq;
    size_t head_n = (size_t)seq * (size_t)hd;
    float *scores = wv_alloc(score_n);
    float *head = wv_alloc(head_n);
    if (!scores || !head) {
        free(scores); free(head);
        cwick_error_set(err, CWICK_ERR_MEMORY, "cannot allocate vision attention");
        return false;
    }
    const int dim = heads * hd;
    for (int h = 0; h < heads; h++) {
        const float *qh = q + h * hd;
        const float *kh = k + h * hd;
        const float *vh = v + h * hd;
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    seq, seq, hd, 1.0f, qh, dim, kh, dim, 0.0f, scores, seq);
        /* Row softmax, vectorised. The scalar version called expf 16.7M times
         * per head and accumulated each row in double; at 4096 patches that
         * was 16.4 s of the tower's 20.7 s. vDSP/vForce run the same
         * subtract-max stabiliser at vector width, so the only numeric change
         * is a float row sum instead of a double one. */
        {
            const int n = seq;
            for (int i = 0; i < seq; i++) {
                float *row = scores + (size_t)i * (size_t)seq;
                float mx = 0.0f, sum = 0.0f;
                vDSP_maxv(row, 1, &mx, (vDSP_Length)n);
                mx *= scale;
                {
                    const float negmx = -mx;
                    vDSP_vsmsa(row, 1, &scale, &negmx, row, 1, (vDSP_Length)n);
                }
                vvexpf(row, row, &n);
                vDSP_sve(row, 1, &sum, (vDSP_Length)n);
                if (sum > 0.0f) {
                    const float inv = 1.0f / sum;
                    vDSP_vsmul(row, 1, &inv, row, 1, (vDSP_Length)n);
                }
            }
        }
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    seq, hd, seq, 1.0f, scores, seq, vh, dim,
                    0.0f, head, hd);
        for (int i = 0; i < seq; i++)
            memcpy(out + (size_t)i * (size_t)dim + (size_t)h * (size_t)hd,
                   head + (size_t)i * (size_t)hd, (size_t)hd * sizeof(float));
    }
    free(scores);
    free(head);
    return true;
}

/* VisionRotaryEmbedding(72/2) yields 18 frequencies. Its 36 row/column
 * frequencies are concatenated, then duplicated to cover rotate_half's two
 * 36-wide halves. */
static void wv_rope(float *q, float *k, int seq, int grid_w,
                    const float *inv) {
    const int half = WV_HD / 2;
    const int axes = half / 2;
    for (int t = 0; t < seq; t++) {
        int block = t / 4, intra = t % 4;
        int blocks_per_row = grid_w / 2;
        int row = (block / blocks_per_row) * 2 + intra / 2;
        int col = (block % blocks_per_row) * 2 + intra % 2;
        for (int h = 0; h < WV_HEADS; h++) {
            size_t base = ((size_t)t * WV_HEADS + (size_t)h) * (size_t)WV_HD;
            for (int j = 0; j < axes; j++) {
                int wj = j + axes;
                float ch = cosf((float)row * inv[j]), sh = sinf((float)row * inv[j]);
                float cw = cosf((float)col * inv[j]), sw = sinf((float)col * inv[j]);
                float *qj = q + base, *kj = k + base;
                float qa = qj[j], qb = qj[j + half];
                float ka = kj[j], kb = kj[j + half];
                qj[j] = qa * ch - qb * sh;
                qj[j + half] = qb * ch + qa * sh;
                kj[j] = ka * ch - kb * sh;
                kj[j + half] = kb * ch + ka * sh;
                qa = qj[wj]; qb = qj[wj + half];
                ka = kj[wj]; kb = kj[wj + half];
                qj[wj] = qa * cw - qb * sw;
                qj[wj + half] = qb * cw + qa * sw;
                kj[wj] = ka * cw - kb * sw;
                kj[wj + half] = kb * cw + ka * sw;
            }
        }
    }
}

static float wv_linspace(int index, int count) {
    if (count <= 1) return 0.0f;
    float step = (float)(WV_POS_SIDE - 1) / (float)(count - 1);
    return (float)index * step;
}

/* CWICK_WV_PROF=1 prints where one image's tower time goes. The patch builder
 * is scalar over every pixel, RoPE is per-token transcendental work, and the
 * rest is GEMM; without this split "the tower is slow" is only a guess. */
static bool wv_prof_on(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("CWICK_WV_PROF");
        v = (e && *e && *e != '0') ? 1 : 0;
    }
    return v != 0;
}

static double wv_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static cwick_status wemm_vision_embed_frames(wemm_vision *v, const uint8_t *rgb,
                                             const uint8_t *rgb2,
                                             int width, int height, float **out,
                                             int *grid_w, int *grid_h,
                                             cwick_error *err) {
    cwick_error_clear(err);
    if (out) *out = NULL;
    if (grid_w) *grid_w = 0;
    if (grid_h) *grid_h = 0;
    if (!v || !rgb || !out) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT, "vision embed needs tower, RGB, and output");
        return CWICK_ERR_ARGUMENT;
    }
    int tokens = wemm_vision_token_count(width, height);
    if (tokens <= 0) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT,
                        "RGB dimensions must be positive multiples of 32");
        return CWICK_ERR_ARGUMENT;
    }
    int gw = width / WV_PATCH, gh = height / WV_PATCH;
    int seq = gw * gh;
    float rope_inv[WV_HD / 4];
    for (int j = 0; j < WV_HD / 4; j++)
        rope_inv[j] = 1.0f / powf(10000.0f,
                                  2.0f * (float)j / (float)(WV_HD / 2));
    if ((uint64_t)width * (uint64_t)height > (uint64_t)(SIZE_MAX / 3) ||
        seq > INT_MAX) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT, "RGB frame is too large");
        return CWICK_ERR_ARGUMENT;
    }
    size_t sn = (size_t)seq;
    float *patches = wv_alloc(sn * WV_PATCH_DIM);
    float *x = wv_alloc(sn * WV_D);
    float *norm = wv_alloc(sn * WV_D);
    float *qkv = wv_alloc(sn * 3 * WV_D);
    float *q = wv_alloc(sn * WV_D);
    float *k = wv_alloc(sn * WV_D);
    float *value = wv_alloc(sn * WV_D);
    float *attn = wv_alloc(sn * WV_D);
    float *tmp = wv_alloc(sn * WV_D);
    float *up = wv_alloc(sn * WV_INTER);
    float *shuffle = wv_alloc((size_t)tokens * WV_MERGED_D);
    float *mid = wv_alloc((size_t)tokens * WV_MERGED_D);
    float *result = wv_alloc((size_t)tokens * WV_OUT);
    if (!patches || !x || !norm || !qkv || !q || !k || !value || !attn ||
        !tmp || !up || !shuffle || !mid || !result) {
        cwick_error_set(err, CWICK_ERR_MEMORY, "cannot allocate vision workspace");
        goto fail;
    }

    /* Qwen patchify order: merge-block row, merge-block column, intra-block
     * row, intra-block column; within a patch [C][T][H][W]. A still image is
     * duplicated over temporal_patch_size=2 by the image processor. */
    const bool wvprof = wv_prof_on();
    double tp_patch = 0, tp_pos = 0, tp_qkv = 0, tp_rope = 0, tp_attn = 0,
           tp_mlp = 0, tp_merge = 0;
    double tp_t0 = wvprof ? wv_now_ms() : 0.0;
    int p = 0;
    for (int by = 0; by < gh / WV_MERGE; by++) {
        for (int bx = 0; bx < gw / WV_MERGE; bx++) {
            for (int iy = 0; iy < WV_MERGE; iy++) {
                for (int ix = 0; ix < WV_MERGE; ix++, p++) {
                    int py0 = (by * WV_MERGE + iy) * WV_PATCH;
                    int px0 = (bx * WV_MERGE + ix) * WV_PATCH;
                    size_t z = 0;
                    for (int c = 0; c < 3; c++) {
                        for (int t = 0; t < WV_TEMPORAL; t++) {
                            const uint8_t *frame = t == 0 ? rgb : (rgb2 ? rgb2 : rgb);
                            for (int y = 0; y < WV_PATCH; y++) {
                                for (int xx = 0; xx < WV_PATCH; xx++, z++) {
                                    size_t si = ((size_t)(py0 + y) * (size_t)width +
                                                 (size_t)(px0 + xx)) * 3 + (size_t)c;
                                    float f = ((float)frame[si] * (1.0f / 255.0f) -
                                               v->mean[c]) / v->std[c];
                                    patches[(size_t)p * WV_PATCH_DIM + z] =
                                        cwick_bf16_fast(cwick_f32_to_bf16(f));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    wv_linear(x, patches, seq, &v->patch, v->patch_bias);
    if (wvprof) { tp_patch = wv_now_ms() - tp_t0; tp_t0 = wv_now_ms(); }
    /* fast_pos_embed_interpolate uses torch.linspace's default
     * align_corners=True, then permutes positions into merge-block order. */
    int pp = 0;
    for (int by = 0; by < gh / WV_MERGE; by++) {
        for (int bx = 0; bx < gw / WV_MERGE; bx++) {
            for (int iy = 0; iy < WV_MERGE; iy++) {
                for (int ix = 0; ix < WV_MERGE; ix++, pp++) {
                    int row = by * WV_MERGE + iy;
                    int col = bx * WV_MERGE + ix;
                    float h = wv_linspace(row, gh);
                    int h0 = (int)floorf(h), h1 = h0 + 1 < WV_POS_SIDE ? h0 + 1 : h0;
                    float dh = h - (float)h0;
                    float w = wv_linspace(col, gw);
                    int w0 = (int)floorf(w), w1 = w0 + 1 < WV_POS_SIDE ? w0 + 1 : w0;
                    float dw = w - (float)w0;
                    size_t i00 = ((size_t)h0 * WV_POS_SIDE + (size_t)w0) * WV_D;
                    size_t i01 = ((size_t)h0 * WV_POS_SIDE + (size_t)w1) * WV_D;
                    size_t i10 = ((size_t)h1 * WV_POS_SIDE + (size_t)w0) * WV_D;
                    size_t i11 = ((size_t)h1 * WV_POS_SIDE + (size_t)w1) * WV_D;
                    size_t dst = (size_t)pp * WV_D;
                    for (int d = 0; d < WV_D; d++) {
                        float a = v->pos_embed[i00 + d] * ((1.0f - dh) * (1.0f - dw));
                        float b = v->pos_embed[i01 + d] * ((1.0f - dh) * dw);
                        float c = v->pos_embed[i10 + d] * (dh * (1.0f - dw));
                        float e = v->pos_embed[i11 + d] * (dh * dw);
                        x[dst + d] += ((a + b) + c) + e;
                    }
                }
            }
        }
    }

    if (wvprof) { tp_pos = wv_now_ms() - tp_t0; tp_t0 = wv_now_ms(); }

    for (int layer = 0; layer < WV_LAYERS; layer++) {
        const wv_layer *l = &v->layers[layer];
        double tl = wvprof ? wv_now_ms() : 0.0;
        wv_norm_rows(norm, x, seq, &l->norm1, 1e-6f);
        wv_linear(qkv, norm, seq, &l->qkv, l->qkv_bias);
        if (wvprof) { double n = wv_now_ms(); tp_qkv += n - tl; tl = n; }
        for (int t = 0; t < seq; t++) {
            memcpy(q + (size_t)t * WV_D, qkv + (size_t)t * 3 * WV_D,
                   (size_t)WV_D * sizeof(float));
            memcpy(k + (size_t)t * WV_D, qkv + (size_t)t * 3 * WV_D + WV_D,
                   (size_t)WV_D * sizeof(float));
            memcpy(value + (size_t)t * WV_D, qkv + (size_t)t * 3 * WV_D + 2 * WV_D,
                   (size_t)WV_D * sizeof(float));
        }
        /* One frame means one attention chunk: no causal or cross-frame mask. */
        wv_rope(q, k, seq, gw, rope_inv);
        if (wvprof) { double n = wv_now_ms(); tp_rope += n - tl; tl = n; }
        if (!wv_attention(attn, q, k, value, seq, WV_HEADS, WV_HD,
                          1.0f / sqrtf((float)WV_HD), err)) goto fail;
        if (wvprof) { double n = wv_now_ms(); tp_attn += n - tl; tl = n; }
        wv_linear(tmp, attn, seq, &l->proj, l->proj_bias);
        for (size_t i = 0; i < sn * WV_D; i++) x[i] += tmp[i];

        wv_norm_rows(norm, x, seq, &l->norm2, 1e-6f);
        wv_linear(up, norm, seq, &l->fc1, l->fc1_bias);
        wv_gelu_tanh(up, sn * WV_INTER);
        wv_linear(tmp, up, seq, &l->fc2, l->fc2_bias);
        for (size_t i = 0; i < sn * WV_D; i++) x[i] += tmp[i];
        if (wvprof) tp_mlp += wv_now_ms() - tl;
    }
    if (wvprof) tp_t0 = wv_now_ms();

    /* use_postshuffle_norm=False: normalize each 1152-D patch first, then
     * concatenate each adjacent four-patch merge block. */
    wv_norm_rows(norm, x, seq, &v->merger_norm, 1e-6f);
    for (int t = 0; t < tokens; t++)
        memcpy(shuffle + (size_t)t * WV_MERGED_D,
               norm + (size_t)t * 4 * WV_D,
               (size_t)WV_MERGED_D * sizeof(float));
    wv_linear(mid, shuffle, tokens, &v->merger_fc1, v->merger_fc1_bias);
    /* The merger constructs nn.GELU() directly: exact erf, not the block MLP's
     * gelu_pytorch_tanh activation. */
    wv_gelu_erf(mid, (size_t)tokens * WV_MERGED_D);
    wv_linear(result, mid, tokens, &v->merger_fc2, v->merger_fc2_bias);
    if (wvprof) {
        tp_merge = wv_now_ms() - tp_t0;
        CWICK_INFO("vision", "%dx%d seq=%d tokens=%d: patch %.0f + pos %.0f + "
                   "qkv %.0f + rope %.0f + attn %.0f + mlp %.0f + merger %.0f "
                   "= %.0f ms", width, height, seq, tokens, tp_patch, tp_pos,
                   tp_qkv, tp_rope, tp_attn, tp_mlp, tp_merge,
                   tp_patch + tp_pos + tp_qkv + tp_rope + tp_attn + tp_mlp +
                       tp_merge);
    }

    free(patches); free(x); free(norm); free(qkv); free(q); free(k);
    free(value); free(attn); free(tmp); free(up); free(shuffle); free(mid);
    if (grid_w) *grid_w = gw;
    if (grid_h) *grid_h = gh;
    *out = result;
    return CWICK_OK;
fail:
    free(patches); free(x); free(norm); free(qkv); free(q); free(k);
    free(value); free(attn); free(tmp); free(up); free(shuffle); free(mid);
    free(result);
    return err->status ? err->status : CWICK_ERR_MEMORY;
}

cwick_status wemm_vision_embed_rgb(wemm_vision *v, const uint8_t *rgb,
                                   int width, int height, float **out,
                                   int *grid_w, int *grid_h, cwick_error *err) {
    return wemm_vision_embed_frames(v, rgb, NULL, width, height, out,
                                    grid_w, grid_h, err);
}

cwick_status wemm_vision_embed_pair_rgb(wemm_vision *v, const uint8_t *rgb1,
                                        const uint8_t *rgb2, int width, int height,
                                        float **out, int *grid_w, int *grid_h,
                                        cwick_error *err) {
    if (!rgb2) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT,
                        "vision pair embedding needs two RGB frames");
        return CWICK_ERR_ARGUMENT;
    }
    return wemm_vision_embed_frames(v, rgb1, rgb2, width, height, out,
                                    grid_w, grid_h, err);
}

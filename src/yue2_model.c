#include "yue2.h"

#include <Accelerate/Accelerate.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "cwick.h"
#include "h3v_gpu.h"
#include "json.h"
#include "log.h"
#include "mem.h"
#include "util.h"

#define YUE2_Q_WIDTH (YUE2_HEADS * YUE2_HEAD_DIM)
#define YUE2_KV_WIDTH (YUE2_KV_HEADS * YUE2_HEAD_DIM)
#define YUE2_ROPE_PAIRS (YUE2_HEAD_DIM / 2)
#define YUE2_TIME_WIDTH 256
#define YUE2_TENSOR_COUNT 628
#define YUE2_WEIGHT_BYTES UINT64_C(7261368448)
#define YUE2_FILE_BYTES UINT64_C(7261441640)
#define YUE2_AR_CHUNK 4096

typedef struct {
    const uint16_t *data;
    int64_t rows, cols;
} yue2_mat;

typedef struct {
    yue2_mat q, k, v, o;
    float *q_norm, *k_norm;
} yue2_attention_weights;

typedef struct {
    yue2_mat gate, up, down;
} yue2_mlp_weights;

typedef struct {
    float *input_norm, *nar_input_norm;
    float *post_norm, *nar_post_norm;
    yue2_attention_weights ar, nar;
    yue2_mlp_weights ar_mlp, nar_mlp;
} yue2_layer;

typedef struct {
    float *k, *v;
    float *k_base, *v_base;
    int64_t len, cap;
} yue2_cache_layer;

typedef struct {
    yue2_cache_layer layer[YUE2_LAYERS];
} yue2_cache;

typedef struct {
    float *x, *xn, *q, *k, *v, *att, *gate, *up, *tmp;
    float *q_base, *k_base, *v_base;
    float *cos, *sin;
    int64_t rows;
} yue2_workspace;

typedef struct {
    float *latent;
    float *cos, *sin;
    float *packed_k, *packed_v;
    int64_t rows, kv_rows;
} yue2_nar_workspace;

struct yue2_model {
    pthread_mutex_t lock;
    bool lock_ready, saf_open, gpu;
    char *root;
    cwick_safetensors saf;
    uint64_t weight_bytes, resident_bytes;
    cwick_model_fit fit;

    yue2_mat embed, head, pos_embed;
    yue2_mat vae2llm, llm2vae;
    yue2_mat time0, time2;
    float *final_norm;
    float *vae2llm_bias, *llm2vae_bias;
    float *time0_bias, *time2_bias;
    yue2_layer layers[YUE2_LAYERS];
    float inv_freq[YUE2_ROPE_PAIRS];

    yue2_cache positive, negative;
    yue2_workspace work;
};

static bool size_ok(uint64_t n, uint64_t elem, size_t *out) {
    if (elem && n > SIZE_MAX / elem) return false;
    *out = (size_t)(n * elem);
    return true;
}

static float *float_alloc(uint64_t n) {
    size_t bytes;
    if (!size_ok(n, sizeof(float), &bytes)) return NULL;
    return (float *)malloc(bytes);
}

static uint16_t bf16_round(float x) {
    return cwick_f32_to_bf16(x);
}

static int yue2_fp32_activations = 1;

static float bf16_value(float x) {
    return yue2_fp32_activations ? x : cwick_bf16_fast(bf16_round(x));
}

static bool vec_finite(const float *x, int64_t n) {
    for (int64_t i = 0; i < n; i++) if (!isfinite(x[i])) return false;
    return true;
}

static float vec_max_abs(const float *x, int64_t n) {
    float m = 0.0f;
    for (int64_t i = 0; i < n; i++) {
        float a = fabsf(x[i]);
        if (a > m) m = a;
    }
    return m;
}

static void rms_norm(float *out, const float *in, int64_t n,
                     const float *weight, float eps) {
    float sum = 0.0f;
    for (int64_t i = 0; i < n; i++) sum += in[i] * in[i];
    float inv = bf16_value(1.0f / sqrtf(sum / (float)n + eps));
    for (int64_t i = 0; i < n; i++)
        out[i] = bf16_value(bf16_value(in[i] * inv) * weight[i]);
}

static void rope_tables(const float *inv_freq, int64_t pos,
                        float *cos, float *sin) {
    for (int i = 0; i < YUE2_ROPE_PAIRS; i++) {
        float angle = (float)pos * inv_freq[i];
        cos[i] = cosf(angle);
        sin[i] = sinf(angle);
    }
}

static void rope_apply(float *x, int64_t heads, const float *cos,
                       const float *sin) {
    for (int64_t h = 0; h < heads; h++) {
        float *v = x + h * YUE2_HEAD_DIM;
        for (int i = 0; i < YUE2_ROPE_PAIRS; i++) {
            float a = v[i], b = v[i + YUE2_ROPE_PAIRS];
            float c = bf16_value(cos[i]), s = bf16_value(sin[i]);
            float ac = bf16_value(a * c), bs = bf16_value(b * s);
            float bc = bf16_value(b * c), as = bf16_value(a * s);
            v[i] = bf16_value(ac - bs);
            v[i + YUE2_ROPE_PAIRS] = bf16_value(bc + as);
        }
    }
}

static bool json_exact_int(json_value *obj, const char *key, int64_t value,
                           cwick_error *err) {
    json_value *v = cwick_json_get(obj, key);
    if (!v || v->kind != JSON_NUMBER || v->number != (double)value) {
        cwick_error_set(err, CWICK_ERR_CONTRACT, "yue2 config %s must be %lld",
                        key, (long long)value);
        return false;
    }
    return true;
}

static bool json_exact_num(json_value *obj, const char *key, double value,
                           cwick_error *err) {
    json_value *v = cwick_json_get(obj, key);
    if (!v || v->kind != JSON_NUMBER || v->number != value) {
        cwick_error_set(err, CWICK_ERR_CONTRACT, "yue2 config %s must be %.17g",
                        key, value);
        return false;
    }
    return true;
}

static bool json_exact_str(json_value *obj, const char *key, const char *value,
                           cwick_error *err) {
    const char *s = cwick_json_str(cwick_json_get(obj, key));
    if (!s || strcmp(s, value) != 0) {
        cwick_error_set(err, CWICK_ERR_CONTRACT, "yue2 config %s must be %s",
                        key, value);
        return false;
    }
    return true;
}

static bool read_config(const char *root, cwick_error *err) {
    char path[1200];
    snprintf(path, sizeof(path), "%s/config.json", root);
    char *text = NULL;
    size_t len = 0;
    if (cwick_read_file(path, &text, &len) != 0) {
        cwick_error_set(err, CWICK_ERR_IO, "cannot read %s", path);
        return false;
    }
    json_value *o = cwick_json_parse(text, len, err);
    free(text);
    if (!o) return false;
    bool ok = o->kind == JSON_OBJECT;
    if (!ok) cwick_error_set(err, CWICK_ERR_PARSE, "yue2 config is not an object");
    ok = ok && json_exact_str(o, "model_type", "yue2", err);
    ok = ok && json_exact_str(o, "dtype", "bfloat16", err);
    json_value *arch = cwick_json_get(o, "architectures");
    const char *architecture = arch && arch->kind == JSON_ARRAY && arch->count == 1
        ? cwick_json_str(cwick_json_array_at(arch, 0)) : NULL;
    if (ok && (!architecture || strcmp(architecture, "YuE2ForCausalLM") != 0)) {
        cwick_error_set(err, CWICK_ERR_CONTRACT,
                        "yue2 architectures must be [YuE2ForCausalLM]");
        ok = false;
    }
    json_value *tied = cwick_json_get(o, "tie_word_embeddings");
    ok = ok && tied && tied->kind == JSON_BOOL && !tied->boolean;
    if (ok && (!tied || tied->kind != JSON_BOOL || tied->boolean))
        cwick_error_set(err, CWICK_ERR_CONTRACT,
                        "yue2 requires untied embeddings and lm_head");
    ok = ok && json_exact_int(o, "hidden_size", YUE2_HIDDEN, err);
    ok = ok && json_exact_int(o, "num_hidden_layers", YUE2_LAYERS, err);
    ok = ok && json_exact_int(o, "num_attention_heads", YUE2_HEADS, err);
    ok = ok && json_exact_int(o, "num_key_value_heads", YUE2_KV_HEADS, err);
    ok = ok && json_exact_int(o, "head_dim", YUE2_HEAD_DIM, err);
    ok = ok && json_exact_int(o, "intermediate_size", YUE2_INTER, err);
    ok = ok && json_exact_int(o, "vocab_size", YUE2_VOCAB, err);
    ok = ok && json_exact_int(o, "max_position_embeddings", YUE2_CONTEXT, err);
    ok = ok && json_exact_int(o, "latent_dim", YUE2_LATENT_DIM, err);
    ok = ok && json_exact_int(o, "max_latent_frames", YUE2_CONTEXT, err);
    ok = ok && json_exact_num(o, "rms_norm_eps", 1e-6, err);
    ok = ok && json_exact_num(o, "rope_theta", 1e6, err);
    ok = ok && json_exact_num(o, "timestep_shift", 1.0, err);
    ok = ok && json_exact_str(o, "latent_type", "vae", err);
    cwick_json_free(o);
    return ok;
}

static bool read_manifest(const char *root, cwick_error *err) {
    char path[1200];
    snprintf(path, sizeof(path), "%s/weights_manifest.json", root);
    char *text = NULL;
    size_t len = 0;
    if (cwick_read_file(path, &text, &len) != 0) {
        cwick_error_set(err, CWICK_ERR_IO, "cannot read %s", path);
        return false;
    }
    json_value *o = cwick_json_parse(text, len, err);
    free(text);
    if (!o) return false;
    bool ok = o->kind == JSON_OBJECT && json_exact_int(o, "schema", 1, err);
    json_value *files = cwick_json_get(o, "files");
    json_value *f = files && files->kind == JSON_OBJECT
                        ? cwick_json_get(files, "model.safetensors") : NULL;
    if (!f || f->kind != JSON_OBJECT || files->count != 1) {
        cwick_error_set(err, CWICK_ERR_CONTRACT,
                        "yue2 manifest must contain only model.safetensors");
        ok = false;
    } else {
        json_value *bytes = cwick_json_get(f, "bytes");
        json_value *sha = cwick_json_get(f, "sha256");
        const char *digest = cwick_json_str(sha);
        if (!bytes || bytes->kind != JSON_NUMBER ||
            bytes->number != (double)YUE2_FILE_BYTES) {
            cwick_error_set(err, CWICK_ERR_CONTRACT,
                            "yue2 manifest model.safetensors byte size mismatch");
            ok = false;
        }
        if (!digest || strlen(digest) != 64 ||
            strcmp(digest, "1d55c42c1a9875c34f5d736e15078449992b044e807ce2a138e6cf289a1e59e9") != 0) {
            cwick_error_set(err, CWICK_ERR_CONTRACT,
                            "yue2 manifest model.safetensors digest mismatch");
            ok = false;
        }
    }
    cwick_json_free(o);
    if (!ok) return false;

    snprintf(path, sizeof(path), "%s/model.safetensors", root);
    struct stat st;
    if (stat(path, &st) != 0 || st.st_size != (off_t)YUE2_FILE_BYTES) {
        cwick_error_set(err, CWICK_ERR_IO,
                        "yue2 model.safetensors size does not match manifest");
        return false;
    }
    return true;
}

static bool bind_mat(yue2_model *m, yue2_mat *out, const char *name,
                     int64_t rows, int64_t cols, cwick_error *err) {
    cwick_st_tensor t;
    if (cwick_safetensors_get(&m->saf, name, &t, err) != CWICK_OK) return false;
    if (t.dtype != CWICK_ST_BF16 || t.rows != rows || t.cols != cols ||
        t.data_bytes != (uint64_t)rows * (uint64_t)cols * 2u) {
        cwick_error_set(err, CWICK_ERR_CONTRACT,
                        "%s is not BF16 [%lld,%lld]", name,
                        (long long)rows, (long long)cols);
        return false;
    }
    out->data = (const uint16_t *)t.data;
    out->rows = rows;
    out->cols = cols;
    return true;
}

static float *bind_vec(yue2_model *m, const char *name, int64_t n,
                       cwick_error *err) {
    cwick_st_tensor t;
    if (cwick_safetensors_get(&m->saf, name, &t, err) != CWICK_OK) return NULL;
    if (t.dtype != CWICK_ST_BF16 || t.rows * t.cols != n ||
        t.data_bytes != (uint64_t)n * 2u) {
        cwick_error_set(err, CWICK_ERR_CONTRACT,
                        "%s is not BF16 [%lld]", name, (long long)n);
        return NULL;
    }
    float *v = float_alloc((uint64_t)n);
    if (!v) {
        cwick_error_set(err, CWICK_ERR_MEMORY, "out of memory binding %s", name);
        return NULL;
    }
    const uint16_t *src = (const uint16_t *)t.data;
    for (int64_t i = 0; i < n; i++) v[i] = cwick_bf16_fast(src[i]);
    return v;
}

static bool bind_attention(yue2_model *m, yue2_attention_weights *a,
                           const char *prefix, cwick_error *err) {
    char name[320];
#define BIND_ATTN(field, suffix, r, c)                                           \
    do {                                                                         \
        snprintf(name, sizeof(name), "%s.%s", prefix, suffix);                    \
        if (!bind_mat(m, &a->field, name, (r), (c), err)) return false;           \
    } while (0)
    BIND_ATTN(q, "q_proj.weight", YUE2_Q_WIDTH, YUE2_HIDDEN);
    BIND_ATTN(k, "k_proj.weight", YUE2_KV_WIDTH, YUE2_HIDDEN);
    BIND_ATTN(v, "v_proj.weight", YUE2_KV_WIDTH, YUE2_HIDDEN);
    BIND_ATTN(o, "o_proj.weight", YUE2_HIDDEN, YUE2_Q_WIDTH);
#undef BIND_ATTN
    snprintf(name, sizeof(name), "%s.q_norm.weight", prefix);
    a->q_norm = bind_vec(m, name, YUE2_HEAD_DIM, err);
    if (!a->q_norm) return false;
    snprintf(name, sizeof(name), "%s.k_norm.weight", prefix);
    a->k_norm = bind_vec(m, name, YUE2_HEAD_DIM, err);
    return a->k_norm != NULL;
}

static bool bind_mlp(yue2_model *m, yue2_mlp_weights *w,
                     const char *prefix, cwick_error *err) {
    char name[320];
#define BIND_MLP(field, suffix, r, c)                                            \
    do {                                                                         \
        snprintf(name, sizeof(name), "%s.%s", prefix, suffix);                    \
        if (!bind_mat(m, &w->field, name, (r), (c), err)) return false;           \
    } while (0)
    BIND_MLP(gate, "gate_proj.weight", YUE2_INTER, YUE2_HIDDEN);
    BIND_MLP(up, "up_proj.weight", YUE2_INTER, YUE2_HIDDEN);
    BIND_MLP(down, "down_proj.weight", YUE2_HIDDEN, YUE2_INTER);
#undef BIND_MLP
    return true;
}

static bool bind_weights(yue2_model *m, cwick_error *err) {
    if (m->saf.tensor_count != YUE2_TENSOR_COUNT) {
        cwick_error_set(err, CWICK_ERR_CONTRACT,
                        "yue2 checkpoint has %zu tensors, expected %d",
                        m->saf.tensor_count, YUE2_TENSOR_COUNT);
        return false;
    }
    uint64_t bytes = cwick_safetensors_bytes_under(&m->saf, NULL);
    if (bytes != YUE2_WEIGHT_BYTES || m->saf.total_bytes != YUE2_FILE_BYTES) {
        cwick_error_set(err, CWICK_ERR_CONTRACT,
                        "yue2 checkpoint byte totals do not match the manifest");
        return false;
    }
    if (!bind_mat(m, &m->embed, "model.embed_tokens.weight",
                  YUE2_VOCAB, YUE2_HIDDEN, err) ||
        !bind_mat(m, &m->head, "lm_head.weight",
                  YUE2_VOCAB, YUE2_HIDDEN, err) ||
        !bind_mat(m, &m->pos_embed, "latent_pos_embed.pe",
                  YUE2_CONTEXT, YUE2_HIDDEN, err) ||
        !bind_mat(m, &m->vae2llm, "vae2llm.weight",
                  YUE2_HIDDEN, YUE2_LATENT_DIM, err) ||
        !bind_mat(m, &m->llm2vae, "llm2vae.weight",
                  YUE2_LATENT_DIM, YUE2_HIDDEN, err) ||
        !bind_mat(m, &m->time0, "time_embedder.mlp.0.weight",
                  YUE2_HIDDEN, YUE2_TIME_WIDTH, err) ||
        !bind_mat(m, &m->time2, "time_embedder.mlp.2.weight",
                  YUE2_HIDDEN, YUE2_HIDDEN, err))
        return false;
    m->final_norm = bind_vec(m, "model.norm.weight", YUE2_HIDDEN, err);
    m->vae2llm_bias = bind_vec(m, "vae2llm.bias", YUE2_HIDDEN, err);
    m->llm2vae_bias = bind_vec(m, "llm2vae.bias", YUE2_LATENT_DIM, err);
    m->time0_bias = bind_vec(m, "time_embedder.mlp.0.bias", YUE2_HIDDEN, err);
    m->time2_bias = bind_vec(m, "time_embedder.mlp.2.bias", YUE2_HIDDEN, err);
    if (!m->final_norm || !m->vae2llm_bias || !m->llm2vae_bias ||
        !m->time0_bias || !m->time2_bias) return false;

    for (int l = 0; l < YUE2_LAYERS; l++) {
        yue2_layer *L = &m->layers[l];
        char p[256], name[384];
        snprintf(p, sizeof(p), "model.layers.%d", l);
        snprintf(name, sizeof(name), "%s.input_layernorm.weight", p);
        L->input_norm = bind_vec(m, name, YUE2_HIDDEN, err);
        snprintf(name, sizeof(name), "%s.nar_input_layernorm.weight", p);
        L->nar_input_norm = bind_vec(m, name, YUE2_HIDDEN, err);
        snprintf(name, sizeof(name), "%s.post_attention_layernorm.weight", p);
        L->post_norm = bind_vec(m, name, YUE2_HIDDEN, err);
        snprintf(name, sizeof(name), "%s.nar_pre_mlp_layernorm.weight", p);
        L->nar_post_norm = bind_vec(m, name, YUE2_HIDDEN, err);
        if (!L->input_norm || !L->nar_input_norm || !L->post_norm ||
            !L->nar_post_norm) return false;
        snprintf(name, sizeof(name), "%s.self_attn", p);
        if (!bind_attention(m, &L->ar, name, err)) return false;
        snprintf(name, sizeof(name), "%s.nar_self_attn", p);
        if (!bind_attention(m, &L->nar, name, err)) return false;
        snprintf(name, sizeof(name), "%s.mlp", p);
        if (!bind_mlp(m, &L->ar_mlp, name, err)) return false;
        snprintf(name, sizeof(name), "%s.nar_mlp", p);
        if (!bind_mlp(m, &L->nar_mlp, name, err)) return false;
    }
    return true;
}

static void linear(yue2_model *m, float *out, const float *x,
                   const yue2_mat *w, int64_t rows, const float *bias) {
    if (m->gpu && rows >= 16 &&
        h3v_gpu_gemm_bf16(x, w->data, out, (int)rows, (int)w->cols,
                          (int)w->rows, (int)w->cols, (int)w->rows))
        goto bias;
    if (rows == 1)
        cwick_gemv_bf16(out, w->cols, w->rows, x, w->data);
    else
        cwick_gemm_bf16(out, rows, w->cols, w->rows, x, w->data);
bias:
    if (bias)
        for (int64_t r = 0; r < rows; r++)
            for (int64_t j = 0; j < w->rows; j++)
                out[(size_t)r * w->rows + j] += bias[j];
    for (int64_t i = 0; i < rows * w->rows; i++) out[i] = bf16_value(out[i]);
}

static void linear_triplet(yue2_model *m,
                           float *oq, const yue2_mat *q,
                           float *ok, const yue2_mat *k,
                           float *ov, const yue2_mat *v,
                           const float *x, int64_t rows) {
    if (m->gpu && rows >= 16) {
        h3v_gpu_bf16_item items[3] = {
            {x, q->data, oq, (int)rows, (int)q->cols, (int)q->rows,
             (int)q->cols, (int)q->rows},
            {x, k->data, ok, (int)rows, (int)k->cols, (int)k->rows,
             (int)k->cols, (int)k->rows},
            {x, v->data, ov, (int)rows, (int)v->cols, (int)v->rows,
             (int)v->cols, (int)v->rows},
        };
        if (h3v_gpu_gemm_bf16_batch(items, 3)) return;
    }
    linear(m, oq, x, q, rows, NULL);
    linear(m, ok, x, k, rows, NULL);
    linear(m, ov, x, v, rows, NULL);
}

static void project_qkv(yue2_model *m, const yue2_attention_weights *a,
                        const float *x, int64_t rows, const float *cos,
                        const float *sin, float *q, float *k, float *v) {
    linear_triplet(m, q, &a->q, k, &a->k, v, &a->v, x, rows);
    for (int64_t r = 0; r < rows; r++) {
        for (int h = 0; h < YUE2_HEADS; h++)
            rms_norm(q + (size_t)r * YUE2_Q_WIDTH + h * YUE2_HEAD_DIM,
                     q + (size_t)r * YUE2_Q_WIDTH + h * YUE2_HEAD_DIM,
                     YUE2_HEAD_DIM, a->q_norm, 1e-6f);
        for (int h = 0; h < YUE2_KV_HEADS; h++)
            rms_norm(k + (size_t)r * YUE2_KV_WIDTH + h * YUE2_HEAD_DIM,
                     k + (size_t)r * YUE2_KV_WIDTH + h * YUE2_HEAD_DIM,
                     YUE2_HEAD_DIM, a->k_norm, 1e-6f);
        rope_apply(q + (size_t)r * YUE2_Q_WIDTH, YUE2_HEADS,
                   cos + (size_t)r * YUE2_ROPE_PAIRS,
                   sin + (size_t)r * YUE2_ROPE_PAIRS);
        rope_apply(k + (size_t)r * YUE2_KV_WIDTH, YUE2_KV_HEADS,
                   cos + (size_t)r * YUE2_ROPE_PAIRS,
                   sin + (size_t)r * YUE2_ROPE_PAIRS);
    }
}

static void mlp(yue2_model *m, float *out, const float *x,
                const yue2_mlp_weights *w, int64_t rows,
                float *gate, float *up) {
    if (m->gpu && rows >= 16) {
        h3v_gpu_bf16_item items[2] = {
            {x, w->gate.data, gate, (int)rows, (int)w->gate.cols,
             (int)w->gate.rows, (int)w->gate.cols, (int)w->gate.rows},
            {x, w->up.data, up, (int)rows, (int)w->up.cols,
             (int)w->up.rows, (int)w->up.cols, (int)w->up.rows},
        };
        if (!h3v_gpu_gemm_bf16_batch(items, 2)) {
            linear(m, gate, x, &w->gate, rows, NULL);
            linear(m, up, x, &w->up, rows, NULL);
        }
    } else {
        linear(m, gate, x, &w->gate, rows, NULL);
        linear(m, up, x, &w->up, rows, NULL);
    }
    for (int64_t i = 0; i < rows * YUE2_INTER; i++) {
        float g = gate[i];
        float silu = bf16_value(g / (1.0f + expf(-g)));
        gate[i] = bf16_value(silu * up[i]);
    }
    linear(m, out, gate, &w->down, rows, NULL);
}

static void residual(float *x, const float *y, int64_t n) {
    for (int64_t i = 0; i < n; i++) x[i] = bf16_value(x[i] + y[i]);
}

static inline double attention_dot(const float *a, const float *b) {
#if defined(__aarch64__)
    float64x2_t s0 = vdupq_n_f64(0.0), s1 = s0, s2 = s0, s3 = s0;
    int d = 0;
    for (; d + 8 <= YUE2_HEAD_DIM; d += 8) {
        s0 = vfmaq_f64(s0, vcvt_f64_f32(vld1_f32(a + d)),
                       vcvt_f64_f32(vld1_f32(b + d)));
        s1 = vfmaq_f64(s1, vcvt_f64_f32(vld1_f32(a + d + 2)),
                       vcvt_f64_f32(vld1_f32(b + d + 2)));
        s2 = vfmaq_f64(s2, vcvt_f64_f32(vld1_f32(a + d + 4)),
                       vcvt_f64_f32(vld1_f32(b + d + 4)));
        s3 = vfmaq_f64(s3, vcvt_f64_f32(vld1_f32(a + d + 6)),
                       vcvt_f64_f32(vld1_f32(b + d + 6)));
    }
    double sum = vgetq_lane_f64(s0, 0) + vgetq_lane_f64(s0, 1) +
                 vgetq_lane_f64(s1, 0) + vgetq_lane_f64(s1, 1) +
                 vgetq_lane_f64(s2, 0) + vgetq_lane_f64(s2, 1) +
                 vgetq_lane_f64(s3, 0) + vgetq_lane_f64(s3, 1);
    for (; d < YUE2_HEAD_DIM; d++) sum += (double)a[d] * (double)b[d];
    return sum;
#else
    double sum = 0.0;
    for (int d = 0; d < YUE2_HEAD_DIM; d++)
        sum += (double)a[d] * (double)b[d];
    return sum;
#endif
}

typedef struct {
    const float *q, *ka, *va, *kn, *vn;
    float *out;
    int64_t nq, nka, nkn, pos0;
    bool causal;
} attention_arg;

static void attention_head(void *argp, int64_t lo, int64_t hi) {
    attention_arg *a = (attention_arg *)argp;
    int64_t keys = a->nka + a->nkn;
    for (int64_t h = lo; h < hi; h++) {
        int kvh = (int)(h / (YUE2_HEADS / YUE2_KV_HEADS));
        float *scores = float_alloc((uint64_t)keys);
        if (!scores) abort();
        for (int64_t r = 0; r < a->nq; r++) {
            const float *qh = a->q + (size_t)r * YUE2_Q_WIDTH + h * YUE2_HEAD_DIM;
            for (int64_t j = 0; j < keys; j++) {
                const float *kj = j < a->nka
                    ? a->ka + (size_t)j * YUE2_KV_WIDTH + kvh * YUE2_HEAD_DIM
                    : a->kn + (size_t)(j - a->nka) * YUE2_KV_WIDTH + kvh * YUE2_HEAD_DIM;
                double dot = attention_dot(qh, kj);
                scores[j] = (a->causal && j > a->pos0 + r)
                    ? -INFINITY : (float)(dot * 0.08838834764831844);
            }
            float maximum = scores[0];
            for (int64_t j = 1; j < keys; j++) if (scores[j] > maximum) maximum = scores[j];
            double sum = 0.0;
            for (int64_t j = 0; j < keys; j++) {
                scores[j] = expf(scores[j] - maximum);
                sum += scores[j];
            }
            for (int64_t j = 0; j < keys; j++) scores[j] = (float)(scores[j] / sum);
            float *out = a->out + (size_t)r * YUE2_Q_WIDTH + h * YUE2_HEAD_DIM;
            for (int d0 = 0; d0 < YUE2_HEAD_DIM; d0 += 16) {
                double acc[16] = {0};
                for (int64_t j = 0; j < keys; j++) {
                    const float *vj = j < a->nka
                        ? a->va + (size_t)j * YUE2_KV_WIDTH + kvh * YUE2_HEAD_DIM
                        : a->vn + (size_t)(j - a->nka) * YUE2_KV_WIDTH + kvh * YUE2_HEAD_DIM;
                    float weight = scores[j];
                    for (int d = 0; d < 16; d++)
                        acc[d] += (double)weight * (double)vj[d0 + d];
                }
                for (int d = 0; d < 16; d++)
                    out[d0 + d] = bf16_value((float)acc[d]);
            }
        }
        free(scores);
    }
}

typedef struct {
    float *scores;
    int64_t keys, pos0;
    bool causal;
} blas_softmax_arg;

static void blas_softmax_rows(void *argp, int64_t lo, int64_t hi) {
    blas_softmax_arg *a = (blas_softmax_arg *)argp;
    for (int64_t r = lo; r < hi; r++) {
        float *row = a->scores + r * a->keys;
        if (a->causal)
            for (int64_t j = a->pos0 + r + 1; j < a->keys; j++) row[j] = -INFINITY;
        float maximum = row[0];
        for (int64_t j = 1; j < a->keys; j++) if (row[j] > maximum) maximum = row[j];
#if defined(__aarch64__)
        float32x4_t shift = vdupq_n_f32(maximum);
        int64_t j = 0;
        for (; j + 4 <= a->keys; j += 4)
            vst1q_f32(row + j, vsubq_f32(vld1q_f32(row + j), shift));
        for (; j < a->keys; j++) row[j] -= maximum;
        int count = (int)a->keys;
        vvexpf(row, row, &count);
        float sum = 0.0f;
        vDSP_sve(row, 1, &sum, count);
        float inv = 1.0f / sum;
        vDSP_vsmul(row, 1, &inv, row, 1, count);
#else
        float sum = 0.0f;
        for (int64_t j = 0; j < a->keys; j++) {
            row[j] = expf(row[j] - maximum);
            sum += row[j];
        }
        float inv = 1.0f / sum;
        for (int64_t j = 0; j < a->keys; j++) row[j] *= inv;
#endif
    }
}

static void attend_blas(const float *q, int64_t nq,
                        const float *ka, const float *va, int64_t nka,
                        const float *kn, const float *vn, int64_t nkn,
                        bool causal, int64_t pos0, float *out) {
    int64_t keys = nka + nkn;
    float *scores = float_alloc((uint64_t)nq * (uint64_t)keys);
    float *tail = float_alloc((uint64_t)nq * YUE2_HEAD_DIM);
    if (!scores || !tail) abort();
    for (int h = 0; h < YUE2_HEADS; h++) {
        int kvh = h / (YUE2_HEADS / YUE2_KV_HEADS);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    (int)nq, (int)keys, YUE2_HEAD_DIM,
                    0.08838834764831844f,
                    q + h * YUE2_HEAD_DIM, YUE2_Q_WIDTH,
                    ka + kvh * YUE2_HEAD_DIM, YUE2_KV_WIDTH,
                    0.0f, scores, (int)keys);
        if (nkn)
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                        (int)nq, (int)nkn, YUE2_HEAD_DIM,
                        0.08838834764831844f,
                        q + h * YUE2_HEAD_DIM, YUE2_Q_WIDTH,
                        kn + kvh * YUE2_HEAD_DIM, YUE2_KV_WIDTH,
                        0.0f, scores + nka, (int)keys);
        blas_softmax_arg softmax = {scores, keys, pos0, causal};
        cwick_pool_init();
        cwick_pool_for_items(nq, &softmax, blas_softmax_rows);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    (int)nq, YUE2_HEAD_DIM, (int)nka,
                    1.0f, scores, (int)keys,
                    va + kvh * YUE2_HEAD_DIM, YUE2_KV_WIDTH,
                    0.0f, out + h * YUE2_HEAD_DIM, YUE2_Q_WIDTH);
        if (nkn) {
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        (int)nq, YUE2_HEAD_DIM, (int)nkn,
                        1.0f, scores + nka, (int)keys,
                        vn + kvh * YUE2_HEAD_DIM, YUE2_KV_WIDTH,
                        0.0f, tail, YUE2_HEAD_DIM);
            for (int64_t r = 0; r < nq; r++)
                for (int d = 0; d < YUE2_HEAD_DIM; d++)
                    out[(size_t)r * YUE2_Q_WIDTH + h * YUE2_HEAD_DIM + d] +=
                        tail[(size_t)r * YUE2_HEAD_DIM + d];
        }
        for (int64_t r = 0; r < nq; r++)
            for (int d = 0; d < YUE2_HEAD_DIM; d++) {
                float *value = out + (size_t)r * YUE2_Q_WIDTH +
                               h * YUE2_HEAD_DIM + d;
                *value = bf16_value(*value);
            }
    }
    free(scores);
    free(tail);
}

static void attend_cpu(const float *q, int64_t nq,
                       const float *ka, const float *va, int64_t nka,
                       const float *kn, const float *vn, int64_t nkn,
                       bool causal, int64_t pos0, float *out) {
    attention_arg a = {q, ka, va, kn, vn, out, nq, nka, nkn, pos0, causal};
    cwick_pool_init();
    cwick_pool_for_items(YUE2_HEADS, &a, attention_head);
}

static void attend(const float *q, int64_t nq,
                   const float *ka, const float *va, int64_t nka,
                   const float *kn, const float *vn, int64_t nkn,
                   bool causal, int64_t pos0, float *out) {
    if (!getenv("CWICK_YUE2_ATTN_CPU")) {
        attend_blas(q, nq, ka, va, nka, kn, vn, nkn, causal, pos0, out);
        return;
    }
    attend_cpu(q, nq, ka, va, nka, kn, vn, nkn, causal, pos0, out);
}

static bool workspace_reserve(yue2_workspace *w, int64_t rows) {
    if (w->rows >= rows) return true;
    const int64_t dims[] = {YUE2_HIDDEN, YUE2_HIDDEN, YUE2_Q_WIDTH + 64,
                            YUE2_KV_WIDTH + 64, YUE2_KV_WIDTH + 64,
                            YUE2_Q_WIDTH, YUE2_INTER, YUE2_INTER,
                            YUE2_HIDDEN, YUE2_ROPE_PAIRS, YUE2_ROPE_PAIRS};
    float **slots[] = {&w->x, &w->xn, &w->q, &w->k, &w->v, &w->att,
                       &w->gate, &w->up, &w->tmp, &w->cos, &w->sin};
    float *next[11], *bases[11] = {0};
    for (int i = 0; i < 11; i++) {
        uint64_t count = (uint64_t)rows * (uint64_t)dims[i];
        if (i == 2 || i == 3 || i == 4) count += 512;
        bases[i] = float_alloc(count);
        if (!bases[i]) {
            for (int j = 0; j < i; j++) free(bases[j]);
            return false;
        }
        next[i] = bases[i] + ((i == 2 || i == 3 || i == 4) ? 256 : 0);
    }
    free(w->q_base); free(w->k_base); free(w->v_base);
    w->q_base = bases[2]; w->k_base = bases[3]; w->v_base = bases[4];
    for (int i = 0; i < 11; i++) {
        if (i != 2 && i != 3 && i != 4) free(*slots[i]);
        *slots[i] = next[i];
    }
    w->rows = rows;
    return true;
}

static void workspace_free(yue2_workspace *w) {
    free(w->x); free(w->xn); free(w->q_base); free(w->k_base); free(w->v_base);
    free(w->att); free(w->gate); free(w->up); free(w->tmp);
    free(w->cos); free(w->sin);
    memset(w, 0, sizeof(*w));
}

static bool cache_reserve_layer(yue2_cache_layer *c, int64_t cap) {
    if (c->cap >= cap) return true;
    size_t bytes;
    if (!size_ok((uint64_t)cap * YUE2_KV_WIDTH + 512, sizeof(float), &bytes)) return false;
    float *k_base = (float *)malloc(bytes);
    float *v_base = (float *)malloc(bytes);
    float *k = k_base ? k_base + 256 : NULL;
    float *v = v_base ? v_base + 256 : NULL;
    if (!k || !v) {
        free(k_base); free(v_base);
        return false;
    }
    if (c->len && c->k) memcpy(k, c->k, (size_t)c->len * YUE2_KV_WIDTH * sizeof(float));
    if (c->len && c->v) memcpy(v, c->v, (size_t)c->len * YUE2_KV_WIDTH * sizeof(float));
    free(c->k_base); free(c->v_base);
    c->k_base = k_base; c->v_base = v_base;
    c->k = k; c->v = v; c->cap = cap;
    return true;
}

static bool cache_reserve(yue2_cache *c, int64_t cap) {
    for (int l = 0; l < YUE2_LAYERS; l++)
        if (!cache_reserve_layer(&c->layer[l], cap)) return false;
    return true;
}

static void cache_clear(yue2_cache *c) {
    for (int l = 0; l < YUE2_LAYERS; l++) c->layer[l].len = 0;
}

static void cache_free(yue2_cache *c) {
    for (int l = 0; l < YUE2_LAYERS; l++) {
        free(c->layer[l].k_base);
        free(c->layer[l].v_base);
        memset(&c->layer[l], 0, sizeof(c->layer[l]));
    }
}

static bool ids_valid(const uint32_t *ids, size_t count, uint32_t limit) {
    if (!ids || !count) return false;
    for (size_t i = 0; i < count; i++)
        if (ids[i] >= limit) return false;
    return true;
}

static int64_t acoustic_chunk_size(size_t prefix_count) {
    if (prefix_count > YUE2_CONTEXT - 3) return 0;
    int64_t size = (YUE2_CONTEXT - (int64_t)prefix_count - 3) / 2;
    if (size > YUE2_CONTEXT) size = YUE2_CONTEXT;
    const char *env = getenv("CWICK_YUE2_NAR_CHUNK");
    if (env && *env) {
        long requested = strtol(env, NULL, 10);
        if (requested > 0 && requested < size) size = requested;
    }
    return size;
}

static bool ar_forward_chunk(yue2_model *m, yue2_cache *cache,
                             const uint32_t *ids, int64_t count, int64_t pos0,
                             bool exact, float *logits, cwick_error *err) {
    if (count < 1 || count > YUE2_AR_CHUNK || pos0 < 0 ||
        pos0 + count > YUE2_CONTEXT || cache->layer[0].len != pos0) {
        cwick_error_set(err, CWICK_ERR_STATE, "invalid yue2 AR chunk");
        return false;
    }
    if (!cache_reserve(cache, pos0 + count)) {
        cwick_error_set(err, CWICK_ERR_MEMORY, "out of memory for yue2 KV cache");
        return false;
    }
    if (!workspace_reserve(&m->work, count)) {
        cwick_error_set(err, CWICK_ERR_MEMORY, "out of memory for yue2 workspace");
        return false;
    }
    yue2_workspace *w = &m->work;
    for (int64_t r = 0; r < count; r++) {
        const uint16_t *src = m->embed.data + (size_t)ids[r] * YUE2_HIDDEN;
        for (int j = 0; j < YUE2_HIDDEN; j++) w->x[(size_t)r * YUE2_HIDDEN + j] =
            cwick_bf16_fast(src[j]);
        rope_tables(m->inv_freq, pos0 + r,
                    w->cos + (size_t)r * YUE2_ROPE_PAIRS,
                    w->sin + (size_t)r * YUE2_ROPE_PAIRS);
    }
    for (int l = 0; l < YUE2_LAYERS; l++) {
        yue2_layer *L = &m->layers[l];
        for (int64_t r = 0; r < count; r++)
            rms_norm(w->xn + (size_t)r * YUE2_HIDDEN,
                     w->x + (size_t)r * YUE2_HIDDEN, YUE2_HIDDEN,
                     L->input_norm, 1e-6f);
        project_qkv(m, &L->ar, w->xn, count, w->cos, w->sin, w->q, w->k, w->v);
        if (!vec_finite(w->q, count * YUE2_Q_WIDTH) ||
            !vec_finite(w->k, count * YUE2_KV_WIDTH) ||
            !vec_finite(w->v, count * YUE2_KV_WIDTH)) {
            cwick_error_set(err, CWICK_ERR_STATE,
                            "yue2 AR layer %d QKV produced non-finite values", l);
            return false;
        }
        yue2_cache_layer *C = &cache->layer[l];
        memcpy(C->k + (size_t)pos0 * YUE2_KV_WIDTH, w->k,
               (size_t)count * YUE2_KV_WIDTH * sizeof(float));
        memcpy(C->v + (size_t)pos0 * YUE2_KV_WIDTH, w->v,
               (size_t)count * YUE2_KV_WIDTH * sizeof(float));
        C->len = pos0 + count;
        if (!exact && count > 1)
            attend_blas(w->q, count, C->k, C->v, C->len, NULL, NULL, 0,
                        true, pos0, w->att);
        else
            attend_cpu(w->q, count, C->k, C->v, C->len, NULL, NULL, 0,
                       true, pos0, w->att);
        if (!vec_finite(w->att, count * YUE2_Q_WIDTH)) {
            cwick_error_set(err, CWICK_ERR_STATE,
                            "yue2 AR layer %d attention produced non-finite values", l);
            return false;
        }
        linear(m, w->tmp, w->att, &L->ar.o, count, NULL);
        residual(w->x, w->tmp, count * YUE2_HIDDEN);
        if (!vec_finite(w->x, count * YUE2_HIDDEN)) {
            cwick_error_set(err, CWICK_ERR_STATE,
                            "yue2 AR layer %d attention residual produced non-finite values", l);
            return false;
        }
        for (int64_t r = 0; r < count; r++)
            rms_norm(w->xn + (size_t)r * YUE2_HIDDEN,
                     w->x + (size_t)r * YUE2_HIDDEN, YUE2_HIDDEN,
                     L->post_norm, 1e-6f);
        mlp(m, w->tmp, w->xn, &L->ar_mlp, count, w->gate, w->up);
        residual(w->x, w->tmp, count * YUE2_HIDDEN);
        if (!vec_finite(w->x, count * YUE2_HIDDEN)) {
            cwick_error_set(err, CWICK_ERR_STATE,
                            "yue2 AR layer %d MLP residual produced non-finite values "
                            "(x=%g xn=%g gate=%g up=%g tmp=%g)",
                            l, vec_max_abs(w->x, count * YUE2_HIDDEN),
                            vec_max_abs(w->xn, count * YUE2_HIDDEN),
                            vec_max_abs(w->gate, count * YUE2_INTER),
                            vec_max_abs(w->up, count * YUE2_INTER),
                            vec_max_abs(w->tmp, count * YUE2_HIDDEN));
            return false;
        }
    }
    if (logits) {
        const float *last = w->x + (size_t)(count - 1) * YUE2_HIDDEN;
        rms_norm(w->xn, last, YUE2_HIDDEN, m->final_norm, 1e-6f);
        linear(m, logits, w->xn, &m->head, 1, NULL);
        for (int64_t i = 0; i < YUE2_VOCAB; i++) logits[i] = bf16_value(logits[i]);
    }
    return true;
}

static bool ar_prefill(yue2_model *m, yue2_cache *cache, const uint32_t *ids,
                       size_t count, bool exact, float *logits,
                       const _Atomic int *cancel, cwick_error *err) {
    if (!ids_valid(ids, count, YUE2_VOCAB) || count > YUE2_CONTEXT) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT, "invalid yue2 AR token sequence");
        return false;
    }
    cache_clear(cache);
    int64_t extra = logits ? (count < 1024 ? 1024 : count) : 0;
    if (extra > YUE2_CONTEXT - (int64_t)count) extra = YUE2_CONTEXT - (int64_t)count;
    int64_t cap = (int64_t)count + extra;
    if (!cache_reserve(cache, cap)) {
        cwick_error_set(err, CWICK_ERR_MEMORY, "out of memory for yue2 KV cache");
        return false;
    }
    const char *cache_dump = getenv("CWICK_YUE2_CACHE_PREFIX");
    for (size_t off = 0; off < count; off += YUE2_AR_CHUNK) {
        if (cancel && atomic_load_explicit(cancel, memory_order_acquire)) {
            cwick_error_set(err, CWICK_ERR_STATE, "yue2 generation cancelled");
            cache_clear(cache);
            return false;
        }
        int64_t n = (int64_t)(count - off);
        if (n > YUE2_AR_CHUNK) n = YUE2_AR_CHUNK;
        if (!ar_forward_chunk(m, cache, ids + off, n, (int64_t)off, exact,
                              logits && off + (size_t)n == count ? logits : NULL,
                              err)) {
            cache_clear(cache);
            return false;
        }
    }
    if (cache_dump && *cache_dump) {
        char path[1152];
        snprintf(path, sizeof(path), "%s-k.bin", cache_dump);
        cwick_write_file(path, cache->layer[0].k,
                         (size_t)count * YUE2_KV_WIDTH * sizeof(float));
        snprintf(path, sizeof(path), "%s-v.bin", cache_dump);
        cwick_write_file(path, cache->layer[0].v,
                         (size_t)count * YUE2_KV_WIDTH * sizeof(float));
    }
    return true;
}

static bool cache_grow_for_step(yue2_cache *cache, cwick_error *err) {
    for (int l = 0; l < YUE2_LAYERS; l++) {
        yue2_cache_layer *C = &cache->layer[l];
        if (C->len >= C->cap) {
            int64_t cap = C->cap ? C->cap * 2 : YUE2_AR_CHUNK;
            if (cap < C->len + 1) cap = C->len + 1;
            if (cap > YUE2_CONTEXT) cap = YUE2_CONTEXT;
            if (!cache_reserve_layer(C, cap)) {
                cwick_error_set(err, CWICK_ERR_MEMORY,
                                "out of memory for yue2 KV cache");
                return false;
            }
        }
    }
    return true;
}

static bool timestep_embedding(yue2_model *m, double raw_t, float *out) {
    float sig = 1.0f / (1.0f + expf(-(float)raw_t));
    sig = bf16_value(sig);
    float freq[YUE2_TIME_WIDTH / 2], input[YUE2_TIME_WIDTH];
    float hidden[YUE2_HIDDEN];
    for (int i = 0; i < YUE2_TIME_WIDTH / 2; i++)
        freq[i] = expf(-logf(10000.0f) * (float)i /
                       (float)(YUE2_TIME_WIDTH / 2));
    for (int i = 0; i < YUE2_TIME_WIDTH / 2; i++) {
        float angle = sig * freq[i];
        input[i] = bf16_value(cosf(angle));
        input[i + YUE2_TIME_WIDTH / 2] = bf16_value(sinf(angle));
    }
    linear(m, hidden, input, &m->time0, 1, m->time0_bias);
    for (int i = 0; i < YUE2_HIDDEN; i++)
        hidden[i] = bf16_value(hidden[i] / (1.0f + expf(-hidden[i])));
    linear(m, out, hidden, &m->time2, 1, m->time2_bias);
    return true;
}

static bool nar_workspace_reserve(yue2_nar_workspace *w, int64_t rows,
                                  int64_t kv_rows) {
    if (w->rows >= rows && w->kv_rows >= kv_rows) return true;
    float *latent = float_alloc((uint64_t)rows * YUE2_LATENT_DIM);
    float *cos = float_alloc((uint64_t)rows * YUE2_ROPE_PAIRS);
    float *sin = float_alloc((uint64_t)rows * YUE2_ROPE_PAIRS);
    float *packed_k = float_alloc((uint64_t)kv_rows * YUE2_KV_WIDTH);
    float *packed_v = float_alloc((uint64_t)kv_rows * YUE2_KV_WIDTH);
    if (!latent || !cos || !sin || !packed_k || !packed_v) {
        free(latent); free(cos); free(sin); free(packed_k); free(packed_v);
        return false;
    }
    free(w->latent); free(w->cos); free(w->sin);
    free(w->packed_k); free(w->packed_v);
    w->latent = latent; w->cos = cos; w->sin = sin;
    w->packed_k = packed_k; w->packed_v = packed_v;
    w->rows = rows; w->kv_rows = kv_rows;
    return true;
}

static void nar_workspace_free(yue2_nar_workspace *w) {
    free(w->latent); free(w->cos); free(w->sin);
    free(w->packed_k); free(w->packed_v);
    memset(w, 0, sizeof(*w));
}

static bool nar_velocity(yue2_model *m, const yue2_cache *cache,
                         const float *state, int64_t frames, double raw_t,
                         yue2_workspace *work, yue2_nar_workspace *nw,
                         float *out, const _Atomic int *cancel,
                         cwick_error *err) {
    int64_t rows = frames + 2;
    int64_t kv_rows = cache->layer[0].len + rows;
    const int profile = getenv("CWICK_YUE2_PROFILE") != NULL;
    uint64_t profile_started = profile ? cwick_prof_ns() : 0;
    double qkv_ms = 0.0, attention_ms = 0.0, mlp_ms = 0.0;
    if (!workspace_reserve(work, rows) ||
        !nar_workspace_reserve(nw, rows, kv_rows)) {
        cwick_error_set(err, CWICK_ERR_MEMORY, "out of memory for yue2 NAR workspace");
        return false;
    }
    memset(nw->latent, 0, (size_t)rows * YUE2_LATENT_DIM * sizeof(float));
    memcpy(nw->latent + YUE2_LATENT_DIM, state,
           (size_t)frames * YUE2_LATENT_DIM * sizeof(float));
    linear(m, work->x, nw->latent, &m->vae2llm, rows, m->vae2llm_bias);
    if (!vec_finite(work->x, rows * YUE2_HIDDEN)) {
        cwick_error_set(err, CWICK_ERR_STATE, "yue2 NAR vae2llm produced non-finite values");
        return false;
    }
    float time[YUE2_HIDDEN];
    timestep_embedding(m, raw_t, time);
    for (int64_t r = 0; r < rows; r++) {
        for (int j = 0; j < YUE2_HIDDEN; j++)
            work->x[(size_t)r * YUE2_HIDDEN + j] = bf16_value(
                work->x[(size_t)r * YUE2_HIDDEN + j] + time[j]);
        const uint16_t *pe = m->pos_embed.data + (size_t)r * YUE2_HIDDEN;
        for (int j = 0; j < YUE2_HIDDEN; j++)
            work->x[(size_t)r * YUE2_HIDDEN + j] = bf16_value(
                work->x[(size_t)r * YUE2_HIDDEN + j] + cwick_bf16_fast(pe[j]));
        rope_tables(m->inv_freq, cache->layer[0].len + r,
                    nw->cos + (size_t)r * YUE2_ROPE_PAIRS,
                    nw->sin + (size_t)r * YUE2_ROPE_PAIRS);
    }
    for (int l = 0; l < YUE2_LAYERS; l++) {
        if (cancel && atomic_load_explicit(cancel, memory_order_acquire)) {
            cwick_error_set(err, CWICK_ERR_STATE, "yue2 generation cancelled");
            return false;
        }
        yue2_layer *L = &m->layers[l];
        uint64_t stage_started = profile ? cwick_prof_ns() : 0;
        for (int64_t r = 0; r < rows; r++)
            rms_norm(work->xn + (size_t)r * YUE2_HIDDEN,
                     work->x + (size_t)r * YUE2_HIDDEN, YUE2_HIDDEN,
                     L->nar_input_norm, 1e-6f);
        project_qkv(m, &L->nar, work->xn, rows, nw->cos, nw->sin,
                    work->q, work->k, work->v);
        if (!vec_finite(work->q, rows * YUE2_Q_WIDTH) ||
            !vec_finite(work->k, rows * YUE2_KV_WIDTH) ||
            !vec_finite(work->v, rows * YUE2_KV_WIDTH)) {
            cwick_error_set(err, CWICK_ERR_STATE,
                            "yue2 NAR layer %d QKV produced non-finite values", l);
            return false;
        }
        const yue2_cache_layer *C = &cache->layer[l];
        if (!vec_finite(C->k, C->len * YUE2_KV_WIDTH) ||
            !vec_finite(C->v, C->len * YUE2_KV_WIDTH)) {
            cwick_error_set(err, CWICK_ERR_STATE,
                            "yue2 NAR layer %d AR cache contains non-finite values", l);
            return false;
        }
        memcpy(nw->packed_k, C->k,
               (size_t)C->len * YUE2_KV_WIDTH * sizeof(float));
        memcpy(nw->packed_v, C->v,
               (size_t)C->len * YUE2_KV_WIDTH * sizeof(float));
        memcpy(nw->packed_k + (size_t)C->len * YUE2_KV_WIDTH,
               work->k, (size_t)rows * YUE2_KV_WIDTH * sizeof(float));
        memcpy(nw->packed_v + (size_t)C->len * YUE2_KV_WIDTH,
               work->v, (size_t)rows * YUE2_KV_WIDTH * sizeof(float));
        if (profile) qkv_ms += (double)(cwick_prof_ns() - stage_started) / 1e6;
        stage_started = profile ? cwick_prof_ns() : 0;
        attend(work->q, rows, nw->packed_k, nw->packed_v, kv_rows,
               NULL, NULL, 0, false, 0, work->att);
        if (profile) attention_ms += (double)(cwick_prof_ns() - stage_started) / 1e6;
        if (!vec_finite(work->att, rows * YUE2_Q_WIDTH)) {
            cwick_error_set(err, CWICK_ERR_STATE,
                            "yue2 NAR layer %d attention produced non-finite values "
                            "(q=%g k=%g v=%g ar_v=%g keys=%lld)",
                            l, vec_max_abs(work->q, rows * YUE2_Q_WIDTH),
                            vec_max_abs(work->k, rows * YUE2_KV_WIDTH),
                            vec_max_abs(work->v, rows * YUE2_KV_WIDTH),
                            vec_max_abs(C->v, C->len * YUE2_KV_WIDTH),
                            (long long)(C->len + rows));
            return false;
        }
        stage_started = profile ? cwick_prof_ns() : 0;
        linear(m, work->tmp, work->att, &L->nar.o, rows, NULL);
        residual(work->x, work->tmp, rows * YUE2_HIDDEN);
        if (!vec_finite(work->x, rows * YUE2_HIDDEN)) {
            cwick_error_set(err, CWICK_ERR_STATE,
                            "yue2 NAR layer %d attention residual produced non-finite values", l);
            return false;
        }
        for (int64_t r = 0; r < rows; r++)
            rms_norm(work->xn + (size_t)r * YUE2_HIDDEN,
                     work->x + (size_t)r * YUE2_HIDDEN, YUE2_HIDDEN,
                     L->nar_post_norm, 1e-6f);
        mlp(m, work->tmp, work->xn, &L->nar_mlp, rows, work->gate, work->up);
        residual(work->x, work->tmp, rows * YUE2_HIDDEN);
        if (!vec_finite(work->x, rows * YUE2_HIDDEN)) {
            cwick_error_set(err, CWICK_ERR_STATE,
                            "yue2 NAR layer %d MLP residual produced non-finite values", l);
            return false;
        }
        if (profile) mlp_ms += (double)(cwick_prof_ns() - stage_started) / 1e6;
    }
    for (int64_t r = 0; r < rows; r++)
        rms_norm(work->xn + (size_t)r * YUE2_HIDDEN,
                 work->x + (size_t)r * YUE2_HIDDEN, YUE2_HIDDEN,
                 m->final_norm, 1e-6f);
    linear(m, nw->latent, work->xn, &m->llm2vae, rows, m->llm2vae_bias);
    if (!vec_finite(nw->latent, rows * YUE2_LATENT_DIM)) {
        cwick_error_set(err, CWICK_ERR_STATE, "yue2 NAR llm2vae produced non-finite values");
        return false;
    }
    memcpy(out, nw->latent + YUE2_LATENT_DIM,
           (size_t)frames * YUE2_LATENT_DIM * sizeof(float));
    if (profile)
        CWICK_INFO("music", "YuE2 NAR velocity profile: frames=%lld total_ms=%.1f "
                           "qkv_ms=%.1f attention_ms=%.1f mlp_ms=%.1f",
                   (long long)frames,
                   (double)(cwick_prof_ns() - profile_started) / 1e6,
                   qkv_ms, attention_ms, mlp_ms);
    return true;
}

typedef bool (*yue2_velocity_fn)(void *ctx, const float *state, double raw_t,
                                 float *out, cwick_error *err);
typedef bool (*yue2_step_fn)(void *ctx, int64_t done, int64_t total);

static double raw_timestep(double t) {
    if (t <= 0.0) return -20.0;
    if (t >= 1.0) return 20.0;
    double raw = log(t / (1.0 - t));
    return raw < -20.0 ? -20.0 : (raw > 20.0 ? 20.0 : raw);
}

static bool midpoint_solve(float *state, int64_t count, int steps,
                           yue2_velocity_fn velocity, void *velocity_ctx,
                           float *mid, float *out,
                           const _Atomic int *cancel,
                           yue2_step_fn on_step, void *step_ctx,
                           cwick_error *err) {
    double dt = 1.0 / (double)steps;
    for (int step = 0; step < steps; step++) {
        if (cancel && atomic_load_explicit(cancel, memory_order_acquire)) {
            cwick_error_set(err, CWICK_ERR_STATE, "yue2 generation cancelled");
            return false;
        }
        double t = 1.0 - (double)step * dt;
        if (!velocity(velocity_ctx, state, raw_timestep(t), out, err)) return false;
        for (int64_t i = 0; i < count; i++)
            mid[i] = bf16_value(state[i] - bf16_value(out[i] * (float)(dt / 2.0)));
        if (cancel && atomic_load_explicit(cancel, memory_order_acquire)) {
            cwick_error_set(err, CWICK_ERR_STATE, "yue2 generation cancelled");
            return false;
        }
        if (!velocity(velocity_ctx, mid, raw_timestep(t - dt / 2.0), out, err)) return false;
        for (int64_t i = 0; i < count; i++)
            state[i] = bf16_value(state[i] - bf16_value(out[i] * (float)dt));
        if (on_step && !on_step(step_ctx, step + 1, steps)) {
            cwick_error_set(err, CWICK_ERR_STATE, "yue2 progress callback failed");
            return false;
        }
    }
    return true;
}

static uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += UINT64_C(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}

static float gaussian(uint64_t *state, bool *second, float *saved) {
    if (*second) {
        *second = false;
        return *saved;
    }
    double u1 = (double)(splitmix64(state) >> 11) * 0x1.0p-53;
    double u2 = (double)(splitmix64(state) >> 11) * 0x1.0p-53;
    if (u1 < 1e-15) u1 = 1e-15;
    double r = sqrt(-2.0 * log(u1));
    *saved = (float)(r * sin(2.0 * acos(-1.0) * u2));
    *second = true;
    return (float)(r * cos(2.0 * acos(-1.0) * u2));
}

typedef struct {
    yue2_model *model;
    const yue2_cache *cache;
    int64_t frames;
    yue2_workspace *work;
    yue2_nar_workspace *nar_work;
    float *velocity;
    const _Atomic int *cancel;
} nar_velocity_ctx;

static bool nar_velocity_adapter(void *ctxp, const float *state, double raw_t,
                                 float *out, cwick_error *err) {
    nar_velocity_ctx *ctx = (nar_velocity_ctx *)ctxp;
    if (!nar_velocity(ctx->model, ctx->cache, state, ctx->frames, raw_t,
                      ctx->work, ctx->nar_work, ctx->velocity, ctx->cancel,
                      err)) return false;
    memcpy(out, ctx->velocity,
           (size_t)ctx->frames * YUE2_LATENT_DIM * sizeof(float));
    const char *dump = getenv("CWICK_YUE2_VELOCITY_FILE");
    if (dump && *dump && raw_t == 20.0)
        cwick_write_file(dump, out,
                         (size_t)ctx->frames * YUE2_LATENT_DIM * sizeof(float));
    return true;
}

typedef struct {
    yue2_progress_fn progress;
    void *progress_ctx;
    int64_t chunk, chunks, steps, frames;
    uint64_t step_started_ns;
} yue2_progress_ctx;

static bool progress_step(void *ctxp, int64_t done, int64_t total) {
    yue2_progress_ctx *ctx = (yue2_progress_ctx *)ctxp;
    uint64_t now = cwick_prof_ns();
    CWICK_INFO("music", "yue2 NAR chunk %lld/%lld step %lld/%lld frames=%lld step_ms=%.0f",
               (long long)(ctx->chunk + 1), (long long)ctx->chunks,
               (long long)done, (long long)total, (long long)ctx->frames,
               (double)(now - ctx->step_started_ns) / 1e6);
    ctx->step_started_ns = now;
    if (ctx->progress) {
        int64_t all_done = ctx->chunk * ctx->steps + done;
        int64_t all_total = ctx->chunks * ctx->steps;
        ctx->progress(ctx->progress_ctx, "nar", all_done, all_total,
                      (double)all_done / (double)all_total);
    }
    return true;
}

bool yue2_model_open(yue2_model **out, const char *root, cwick_error *err) {
    if (!out || !root || !*root) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT, "yue2_model_open needs output and root");
        return false;
    }
    *out = NULL;
    yue2_fp32_activations = getenv("CWICK_YUE2_BF16_ACT") == NULL;
    yue2_model *m = (yue2_model *)calloc(1, sizeof(*m));
    if (!m) {
        cwick_error_set(err, CWICK_ERR_MEMORY, "out of memory opening yue2");
        return false;
    }
    if (pthread_mutex_init(&m->lock, NULL) != 0) {
        free(m);
        cwick_error_set(err, CWICK_ERR_STATE, "cannot initialize yue2 model lock");
        return false;
    }
    m->lock_ready = true;
    m->root = cwick_strdup(root);
    if (!read_config(root, err) || !read_manifest(root, err)) goto fail;
    if (cwick_safetensors_open(root, &m->saf, err) != CWICK_OK) goto fail;
    m->saf_open = true;
    if (!bind_weights(m, err)) goto fail;
    m->weight_bytes = YUE2_WEIGHT_BYTES;
    for (int i = 0; i < YUE2_ROPE_PAIRS; i++)
        m->inv_freq[i] = 1.0f / powf(1e6f, (2.0f * i) / (float)YUE2_HEAD_DIM);

    cwick_mem_fit_model(m->weight_bytes, 0, 0, &m->fit);
    if (m->fit.fits) {
        uint64_t t0 = cwick_prof_ns();
        uint64_t got = cwick_safetensors_make_resident(&m->saf, NULL, m->fit.wire);
        m->resident_bytes = got;
        double ms = (double)(cwick_prof_ns() - t0) / 1e6;
        CWICK_INFO("init", "yue2 weights: %.2f GiB %s in %.0f ms; ceiling %.2f GiB",
                   cwick_gib(got), m->saf.pinned_wired ? "faulted and wired" :
                   (got == m->weight_bytes ? "faulted" : "partially faulted"),
                   ms, cwick_gib(m->fit.target_bytes));
    } else {
        CWICK_INFO("init", "yue2 weights: %.2f GiB left SSD demand-paged; ceiling %.2f GiB",
                   cwick_gib(m->weight_bytes), cwick_gib(m->fit.target_bytes));
    }
    m->gpu = h3v_gpu_on() != 0 && !getenv("CWICK_YUE2_MODEL_CPU");
    if (m->gpu && m->resident_bytes == m->weight_bytes)
        for (size_t i = 0; i < m->saf.map_count; i++)
            h3v_gpu_adopt(m->saf.maps[i], m->saf.map_lens[i]);
    *out = m;
    return true;
fail:
    yue2_model_close(m);
    return false;
}

void yue2_model_close(yue2_model *m) {
    if (!m) return;
    if (m->lock_ready) pthread_mutex_lock(&m->lock);
    h3v_gpu_views_release();
    if (m->saf_open || m->saf.root) {
        cwick_safetensors_release_residency(&m->saf);
        cwick_safetensors_close(&m->saf);
        m->saf_open = false;
    }
    cache_free(&m->positive);
    cache_free(&m->negative);
    workspace_free(&m->work);
    free(m->final_norm);
    free(m->vae2llm_bias); free(m->llm2vae_bias);
    free(m->time0_bias); free(m->time2_bias);
    for (int l = 0; l < YUE2_LAYERS; l++) {
        yue2_layer *L = &m->layers[l];
        free(L->input_norm); free(L->nar_input_norm);
        free(L->post_norm); free(L->nar_post_norm);
        free(L->ar.q_norm); free(L->ar.k_norm);
        free(L->nar.q_norm); free(L->nar.k_norm);
    }
    free(m->root);
    if (m->lock_ready) pthread_mutex_unlock(&m->lock);
    if (m->lock_ready) pthread_mutex_destroy(&m->lock);
    free(m);
}

uint64_t yue2_model_weight_bytes(const yue2_model *m) {
    return m ? m->weight_bytes : 0;
}

bool yue2_model_resident(const yue2_model *m) {
    return m && m->saf.pinned_count > 0 &&
           m->saf.pinned_bytes == m->weight_bytes;
}

bool yue2_model_ar_begin(yue2_model *m, const uint32_t *ids, size_t count,
                         float *logits, cwick_error *err) {
    if (!m || !logits) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT, "yue2_model_ar_begin needs model and logits");
        return false;
    }
    pthread_mutex_lock(&m->lock);
    bool ok = ar_prefill(m, &m->positive, ids, count, true, logits, NULL, err);
    pthread_mutex_unlock(&m->lock);
    return ok;
}

bool yue2_model_ar_negative_begin(yue2_model *m, const uint32_t *ids, size_t count,
                                  float *logits, cwick_error *err) {
    if (!m || !logits) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT,
                        "yue2_model_ar_negative_begin needs model and logits");
        return false;
    }
    pthread_mutex_lock(&m->lock);
    bool ok = ar_prefill(m, &m->negative, ids, count, true, logits, NULL, err);
    pthread_mutex_unlock(&m->lock);
    return ok;
}

bool yue2_model_ar_step(yue2_model *m, uint32_t token, float *conditional,
                        float *unconditional, cwick_error *err) {
    if (!m || (!conditional && !unconditional) || token >= YUE2_VOCAB) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT, "invalid yue2 AR step arguments");
        return false;
    }
    pthread_mutex_lock(&m->lock);
    bool want_positive = conditional != NULL, want_negative = unconditional != NULL;
    int64_t pp = m->positive.layer[0].len;
    int64_t np = m->negative.layer[0].len;
    if ((want_positive && pp < 1) || (want_negative && np < 1)) {
        cwick_error_set(err, CWICK_ERR_STATE,
                        "yue2_model_ar_step needs each requested AR branch cached");
        pthread_mutex_unlock(&m->lock);
        return false;
    }
    if ((want_positive && !cache_grow_for_step(&m->positive, err)) ||
        (want_negative && !cache_grow_for_step(&m->negative, err))) {
        pthread_mutex_unlock(&m->lock);
        return false;
    }
    if ((want_positive && pp >= YUE2_CONTEXT) ||
        (want_negative && np >= YUE2_CONTEXT)) {
        cwick_error_set(err, CWICK_ERR_STATE, "yue2 AR context exhausted");
        pthread_mutex_unlock(&m->lock);
        return false;
    }
    bool ok = !want_positive ||
              ar_forward_chunk(m, &m->positive, &token, 1, pp, true, conditional, err);
    if (ok && want_negative)
        ok = ar_forward_chunk(m, &m->negative, &token, 1, np, true, unconditional, err);
    if (!ok) {
        for (int l = 0; l < YUE2_LAYERS; l++) {
            if (want_positive) m->positive.layer[l].len = pp;
            if (want_negative) m->negative.layer[l].len = np;
        }
    }
    pthread_mutex_unlock(&m->lock);
    return ok;
}

bool yue2_model_synthesize(yue2_model *m, const uint32_t *prefix,
                           size_t prefix_count, const uint32_t *codec,
                           size_t codec_count, uint64_t seed, int steps,
                           float **latents, int64_t *frames,
                           yue2_progress_fn progress, void *progress_ctx,
                           const _Atomic int *cancel, cwick_error *err) {
    if (latents) *latents = NULL;
    if (frames) *frames = 0;
    if (!m || !latents || !frames || steps < 0 || !prefix_count ||
        prefix_count > YUE2_CONTEXT || !codec_count ||
        codec_count > (uint64_t)INT64_MAX ||
        !ids_valid(prefix, prefix_count, YUE2_VOCAB) ||
        !ids_valid(codec, codec_count, YUE2_CODEC_SIZE)) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT, "invalid yue2 synthesis arguments");
        return false;
    }
    if (steps == 0) steps = 32;
    pthread_mutex_lock(&m->lock);
    bool gpu = m->gpu;
    if (getenv("CWICK_YUE2_NAR_CPU")) m->gpu = 0;
    bool ok = false;
    float *noise = NULL, *result = NULL, *state = NULL, *mid = NULL, *velocity = NULL;
    uint32_t *ids = NULL;
    yue2_cache cache;
    yue2_workspace work;
    yue2_nar_workspace nar_work;
    memset(&cache, 0, sizeof(cache));
    memset(&work, 0, sizeof(work));
    memset(&nar_work, 0, sizeof(nar_work));
    if (cancel && atomic_load_explicit(cancel, memory_order_acquire)) {
        cwick_error_set(err, CWICK_ERR_STATE, "yue2 generation cancelled");
        goto done;
    }

    int64_t chunk_size = acoustic_chunk_size(prefix_count);
    if (chunk_size < 1) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT,
                        "yue2 prefix leaves no bounded acoustic chunk");
        goto done;
    }
    int64_t chunks = 1 + ((int64_t)codec_count - 1) / chunk_size;
    size_t noise_n, state_n;
    if ((uint64_t)codec_count > UINT64_MAX / YUE2_LATENT_DIM ||
        (uint64_t)steps > (uint64_t)INT64_MAX / (uint64_t)chunks ||
        !size_ok((uint64_t)codec_count * YUE2_LATENT_DIM, sizeof(float), &noise_n) ||
        !size_ok((uint64_t)chunk_size * YUE2_LATENT_DIM, sizeof(float), &state_n) ||
        (uint64_t)prefix_count + (uint64_t)chunk_size + 1 > SIZE_MAX / sizeof(uint32_t)) {
        cwick_error_set(err, CWICK_ERR_MEMORY, "yue2 synthesis size overflow");
        goto done;
    }
    noise = (float *)malloc(noise_n);
    result = (float *)malloc(noise_n);
    state = (float *)malloc(state_n);
    mid = (float *)malloc(state_n);
    velocity = (float *)malloc(state_n);
    ids = (uint32_t *)malloc(((size_t)prefix_count + (size_t)chunk_size + 1) *
                             sizeof(uint32_t));
    if (!noise || !result || !state || !mid || !velocity || !ids) {
        cwick_error_set(err, CWICK_ERR_MEMORY, "out of memory for yue2 synthesis");
        goto done;
    }
    const char *noise_file = getenv("CWICK_YUE2_NOISE_FILE");
    if (noise_file && *noise_file) {
        char *data = NULL;
        size_t bytes = 0;
        if (cwick_read_file(noise_file, &data, &bytes) != 0 || bytes < noise_n) {
            free(data);
            cwick_error_set(err, CWICK_ERR_IO, "invalid forced YuE2 noise file");
            goto done;
        }
        memcpy(noise, data, noise_n);
        free(data);
    } else {
        uint64_t rng = seed;
        bool second = false;
        float saved = 0.0f;
        for (size_t i = 0; i < noise_n / sizeof(float); i++) {
            if ((i & 4095u) == 0 && cancel &&
                atomic_load_explicit(cancel, memory_order_acquire)) {
                cwick_error_set(err, CWICK_ERR_STATE, "yue2 generation cancelled");
                goto done;
            }
            noise[i] = gaussian(&rng, &second, &saved);
        }
    }

    for (int64_t chunk = 0; chunk < chunks; chunk++) {
        if (cancel && atomic_load_explicit(cancel, memory_order_acquire)) {
            cwick_error_set(err, CWICK_ERR_STATE, "yue2 generation cancelled");
            goto done;
        }
        int64_t a = chunk * chunk_size;
        int64_t b = a + chunk_size;
        if (b > (int64_t)codec_count) b = (int64_t)codec_count;
        int64_t nf = b - a;
        memcpy(ids, prefix, (size_t)prefix_count * sizeof(uint32_t));
        for (int64_t i = a; i < b; i++)
            ids[prefix_count + (size_t)(i - a)] = codec[i] + YUE2_CODEC_OFFSET;
        ids[prefix_count + (size_t)nf] = YUE2_MUSIC_END;
        int64_t ar_len = (int64_t)prefix_count + nf + 1;
        cache_clear(&cache);
        if (!ar_prefill(m, &cache, ids, (size_t)ar_len, false, NULL, cancel, err)) {
            fprintf(stderr, "yue2 synth ar_prefill failed: %s\n", cwick_error_message(err));
            goto done;
        }
        if (progress)
            progress(progress_ctx, "ar-prefill", chunk + 1, chunks,
                     (double)(chunk + 1) / (double)chunks);
        for (int64_t i = 0; i < nf * YUE2_LATENT_DIM; i++)
            state[i] = bf16_value(noise[(size_t)a * YUE2_LATENT_DIM + (size_t)i]);
        nar_velocity_ctx vc = {m, &cache, nf, &work, &nar_work, velocity, cancel};
        yue2_progress_ctx pc = {progress, progress_ctx, chunk, chunks, steps,
                                nf, cwick_prof_ns()};
        if (!midpoint_solve(state, nf * YUE2_LATENT_DIM, steps,
                            nar_velocity_adapter, &vc, mid, velocity, cancel,
                            progress_step, &pc, err)) {
            fprintf(stderr, "yue2 synth midpoint failed: %s\n", cwick_error_message(err));
            goto done;
        }
        for (int64_t i = 0; i < nf * YUE2_LATENT_DIM; i++) {
            if (!isfinite(state[i])) {
                fprintf(stderr, "yue2 synth state non-finite at %lld\n", (long long)i);
                cwick_error_set(err, CWICK_ERR_STATE,
                                "yue2 flow matching produced non-finite latents");
                goto done;
            }
        }
        memcpy(result + (size_t)a * YUE2_LATENT_DIM, state,
               (size_t)nf * YUE2_LATENT_DIM * sizeof(float));
    }
    *latents = result;
    *frames = (int64_t)codec_count;
    result = NULL;
    ok = true;
done:
    free(noise); free(result); free(state); free(mid); free(velocity); free(ids);
    cache_free(&cache);
    workspace_free(&work);
    nar_workspace_free(&nar_work);
    m->gpu = gpu;
    pthread_mutex_unlock(&m->lock);
    fprintf(stderr, "yue2_model_synthesize return ok=%d error=%s\n",
            ok, cwick_error_message(err));
    return ok;
}

typedef struct {
    float value;
    int64_t calls;
} test_velocity_ctx;

typedef struct {
    int64_t calls;
    _Atomic int *cancel;
} test_cancel_ctx;

static bool test_cancel_velocity(void *ctxp, const float *state, double raw_t,
                                 float *out, cwick_error *err) {
    (void)state; (void)raw_t; (void)err;
    test_cancel_ctx *ctx = (test_cancel_ctx *)ctxp;
    ctx->calls++;
    for (int i = 0; i < 4; i++) out[i] = 1.0f;
    atomic_store_explicit(ctx->cancel, 1, memory_order_release);
    return true;
}

static bool test_constant_velocity(void *ctxp, const float *state, double raw_t,
                                   float *out, cwick_error *err) {
    (void)state; (void)raw_t; (void)err;
    test_velocity_ctx *ctx = (test_velocity_ctx *)ctxp;
    ctx->calls++;
    for (int i = 0; i < 4; i++) out[i] = ctx->value;
    return true;
}

bool yue2_model_selftest(void) {
    bool ok = true;
    float x[4] = {3, 4, 0, 0}, w[4] = {1, 2, 1, 1}, y[4];
    rms_norm(y, x, 4, w, 0.0f);
    float inv = 1.0f / sqrtf(6.25f);
    ok = ok && fabsf(y[0] - 3 * inv) < 1e-6f &&
         fabsf(y[1] - 8 * inv) < 1e-6f && y[2] == 0 && y[3] == 0;
    if (!ok) fprintf(stderr, "yue2_model_selftest: rms norm failed\n");

    float inv_freq[YUE2_ROPE_PAIRS];
    for (int i = 0; i < YUE2_ROPE_PAIRS; i++)
        inv_freq[i] = 1.0f / powf(1e6f, (2.0f * i) / (float)YUE2_HEAD_DIM);
    float cos[YUE2_ROPE_PAIRS], sin[YUE2_ROPE_PAIRS], v[YUE2_HEAD_DIM];
    for (int i = 0; i < YUE2_HEAD_DIM; i++) v[i] = (float)(i + 1) / 17.0f;
    float original[YUE2_HEAD_DIM];
    memcpy(original, v, sizeof(v));
    rope_tables(inv_freq, 0, cos, sin);
    ok = ok && cos[0] == 1 && sin[0] == 0;
    rope_tables(inv_freq, 1, cos, sin);
    ok = ok && fabsf(cos[0] - cosf(1.0f)) < 1e-6f &&
         fabsf(sin[YUE2_ROPE_PAIRS - 1] -
               sinf(powf(1e6f, -(2.0f * (YUE2_ROPE_PAIRS - 1)) /
                         (float)YUE2_HEAD_DIM))) < 1e-6f;
    rope_apply(v, 1, cos, sin);
    double before = 0, after = 0;
    for (int i = 0; i < YUE2_HEAD_DIM; i++) {
        before += (double)original[i] * original[i];
        after += (double)v[i] * v[i];
    }
    ok = ok && fabs(before - after) < 1e-3 &&
         fabsf(v[0] - (original[0] * cos[0] -
                      original[YUE2_ROPE_PAIRS] * sin[0])) < 1e-6f;
    if (!ok) fprintf(stderr, "yue2_model_selftest: rope failed\n");

    float qh[2 * YUE2_HEAD_DIM], kh[2 * YUE2_HEAD_DIM];
    float qn[YUE2_HEAD_DIM] = {0}, kn[YUE2_HEAD_DIM] = {0};
    for (int i = 0; i < YUE2_HEAD_DIM; i++) {
        qn[i] = kn[i] = 1.0f;
        qh[i] = qh[YUE2_HEAD_DIM + i] = (float)(i + 1);
        kh[i] = kh[YUE2_HEAD_DIM + i] = (float)(2 * i + 1);
    }
    rms_norm(qh, qh, YUE2_HEAD_DIM, qn, 0.0f);
    rms_norm(qh + YUE2_HEAD_DIM, qh + YUE2_HEAD_DIM, YUE2_HEAD_DIM, qn, 0.0f);
    rms_norm(kh, kh, YUE2_HEAD_DIM, kn, 0.0f);
    rms_norm(kh + YUE2_HEAD_DIM, kh + YUE2_HEAD_DIM, YUE2_HEAD_DIM, kn, 0.0f);
    double qss = 0, kss = 0;
    for (int i = 0; i < YUE2_HEAD_DIM; i++) {
        qss += (double)qh[i] * qh[i] + (double)qh[YUE2_HEAD_DIM + i] * qh[YUE2_HEAD_DIM + i];
        kss += (double)kh[i] * kh[i] + (double)kh[YUE2_HEAD_DIM + i] * kh[YUE2_HEAD_DIM + i];
    }
    ok = ok && fabs(qss / YUE2_HEAD_DIM - 2.0) < 1e-4 &&
         fabs(kss / YUE2_HEAD_DIM - 2.0) < 1e-4;
    if (!ok) fprintf(stderr, "yue2_model_selftest: qk norm failed\n");
    double dot_ref = 0.0;
    for (int i = 0; i < YUE2_HEAD_DIM; i++)
        dot_ref += (double)qh[i] * (double)kh[i];
    ok = ok && fabs(attention_dot(qh, kh) - dot_ref) < 1e-12;
    if (!ok) fprintf(stderr, "yue2_model_selftest: attention dot failed\n");

    float q[YUE2_HEADS * YUE2_HEAD_DIM + 64];
    float ka[YUE2_KV_HEADS * YUE2_HEAD_DIM + 64];
    float va[YUE2_KV_HEADS * YUE2_HEAD_DIM + 64];
    float out[YUE2_HEADS * YUE2_HEAD_DIM];
    memset(q, 0, sizeof(q)); memset(ka, 0, sizeof(ka));
    for (int h = 0; h < YUE2_KV_HEADS; h++)
        for (int d = 0; d < YUE2_HEAD_DIM; d++)
            va[h * YUE2_HEAD_DIM + d] = (float)(h * 10 + d);
    attend(q, 1, ka, va, 1, NULL, NULL, 0, false, 0, out);
    for (int h = 0; h < YUE2_HEADS; h++)
        for (int d = 0; d < YUE2_HEAD_DIM; d++)
            ok = ok && fabsf(out[h * YUE2_HEAD_DIM + d] -
                             va[(h / 2) * YUE2_HEAD_DIM + d]) < 1e-5f;
    if (!ok) fprintf(stderr, "yue2_model_selftest: single-key GQA failed\n");

    float cq_store[2 * YUE2_Q_WIDTH + 512] = {0};
    float ck_store[2 * YUE2_KV_WIDTH + 512] = {0};
    float cv_store[2 * YUE2_KV_WIDTH + 512] = {0};
    float *cq = cq_store + 256, *ck = ck_store + 256, *cv = cv_store + 256;
    float co[2 * YUE2_Q_WIDTH];
    for (int h = 0; h < YUE2_KV_HEADS; h++) {
        cv[h * YUE2_HEAD_DIM] = 2;
        cv[YUE2_KV_WIDTH + h * YUE2_HEAD_DIM] = 6;
    }
    attend(cq, 2, ck, cv, 2, NULL, NULL, 0, true, 0, co);
    for (int h = 0; h < YUE2_HEADS; h++) {
        ok = ok && fabsf(co[h * YUE2_HEAD_DIM] - 2.0f) < 1e-5f;
        ok = ok && fabsf(co[YUE2_Q_WIDTH + h * YUE2_HEAD_DIM] - 4.0f) < 1e-5f;
    }
    if (!ok) fprintf(stderr, "yue2_model_selftest: causal attention failed\n");
    float nq_store[2 * YUE2_Q_WIDTH + 512] = {0};
    float nk_store[4 * YUE2_KV_WIDTH + 512] = {0};
    float nv_store[4 * YUE2_KV_WIDTH + 512] = {0};
    float *nq = nq_store + 256, *nk = nk_store + 256, *nv = nv_store + 256;
    float no[2 * YUE2_Q_WIDTH];
    for (int h = 0; h < YUE2_KV_HEADS; h++) {
        nv[h * YUE2_HEAD_DIM] = 2;
        nv[YUE2_KV_WIDTH + h * YUE2_HEAD_DIM] = 4;
        nv[2 * YUE2_KV_WIDTH + h * YUE2_HEAD_DIM] = 6;
        nv[3 * YUE2_KV_WIDTH + h * YUE2_HEAD_DIM] = 8;
    }
    attend(nq, 2, nk, nv, 2, nk + 2 * YUE2_KV_WIDTH,
           nv + 2 * YUE2_KV_WIDTH, 2, false, 0, no);
    for (int r = 0; r < 2; r++)
        for (int h = 0; h < YUE2_HEADS; h++)
            ok = ok && fabsf(no[r * YUE2_Q_WIDTH + h * YUE2_HEAD_DIM] - 5.0f) < 1e-5f;
    if (!ok) fprintf(stderr, "yue2_model_selftest: bidirectional attention failed\n");

    attend_blas(q, 1, ka, va, 1, NULL, NULL, 0, false, 0, out);
    for (int h = 0; h < YUE2_HEADS; h++)
        for (int d = 0; d < YUE2_HEAD_DIM; d++)
            ok = ok && fabsf(out[h * YUE2_HEAD_DIM + d] -
                             va[(h / 2) * YUE2_HEAD_DIM + d]) < 1e-5f;
    attend_blas(cq, 2, ck, cv, 2, NULL, NULL, 0, true, 0, co);
    for (int h = 0; h < YUE2_HEADS; h++) {
        ok = ok && fabsf(co[h * YUE2_HEAD_DIM] - 2.0f) < 1e-5f;
        ok = ok && fabsf(co[YUE2_Q_WIDTH + h * YUE2_HEAD_DIM] - 4.0f) < 1e-5f;
    }
    attend_blas(nq, 2, nk, nv, 2, nk + 2 * YUE2_KV_WIDTH,
                nv + 2 * YUE2_KV_WIDTH, 2, false, 0, no);
    for (int r = 0; r < 2; r++)
        for (int h = 0; h < YUE2_HEADS; h++)
            ok = ok && fabsf(no[r * YUE2_Q_WIDTH + h * YUE2_HEAD_DIM] - 5.0f) < 1e-5f;
    if (!ok) fprintf(stderr, "yue2_model_selftest: BLAS small attention failed\n");

    float *bq_base = float_alloc(16 * YUE2_Q_WIDTH + 512);
    float *bk_base = float_alloc(32 * YUE2_KV_WIDTH + 512);
    float *bv_base = float_alloc(32 * YUE2_KV_WIDTH + 512);
    float *bo = float_alloc(16 * YUE2_Q_WIDTH);
    if (!bq_base || !bk_base || !bv_base || !bo) abort();
    float *bq = bq_base + 256, *bk = bk_base + 256, *bv = bv_base + 256;
    memset(bq_base, 0, (16 * YUE2_Q_WIDTH + 512) * sizeof(float));
    memset(bk_base, 0, (32 * YUE2_KV_WIDTH + 512) * sizeof(float));
    memset(bv, 0, 32 * YUE2_KV_WIDTH * sizeof(float));
    for (int j = 0; j < 32; j++)
        for (int h = 0; h < YUE2_KV_HEADS; h++)
            bv[j * YUE2_KV_WIDTH + h * YUE2_HEAD_DIM] = (float)(2 * (j + 1));
    attend(bq, 16, bk, bv, 16, NULL, NULL, 0, true, 0, bo);
    for (int r = 0; r < 16; r++)
        for (int h = 0; h < YUE2_HEADS; h++)
            ok = ok && fabsf(bo[r * YUE2_Q_WIDTH + h * YUE2_HEAD_DIM] - (r + 2)) < 1e-4f;
    attend(bq, 16, bk, bv, 16, bk + 16 * YUE2_KV_WIDTH,
           bv + 16 * YUE2_KV_WIDTH, 16, false, 0, bo);
    for (int r = 0; r < 16; r++)
        for (int h = 0; h < YUE2_HEADS; h++)
            ok = ok && fabsf(bo[r * YUE2_Q_WIDTH + h * YUE2_HEAD_DIM] - 33.0f) < 1e-4f;
    attend_blas(bq, 16, bk, bv, 16, NULL, NULL, 0, true, 0, bo);
    for (int r = 0; r < 16; r++)
        for (int h = 0; h < YUE2_HEADS; h++)
            ok = ok && fabsf(bo[r * YUE2_Q_WIDTH + h * YUE2_HEAD_DIM] - (r + 2)) < 1e-4f;
    attend_blas(bq, 16, bk, bv, 16, bk + 16 * YUE2_KV_WIDTH,
                bv + 16 * YUE2_KV_WIDTH, 16, false, 0, bo);
    for (int r = 0; r < 16; r++)
        for (int h = 0; h < YUE2_HEADS; h++)
            ok = ok && fabsf(bo[r * YUE2_Q_WIDTH + h * YUE2_HEAD_DIM] - 33.0f) < 1e-4f;
    free(bq_base); free(bk_base); free(bv_base); free(bo);
    if (!ok) fprintf(stderr, "yue2_model_selftest: BLAS attention failed\n");

    int64_t large_nq = 4503, large_keys = 9096;
    size_t large_qn = (size_t)large_nq * YUE2_Q_WIDTH;
    size_t large_kn = (size_t)large_keys * YUE2_KV_WIDTH;
    float *large_q = float_alloc(large_qn), *large_k = float_alloc(large_kn);
    float *large_v = float_alloc(large_kn), *large_o = float_alloc(large_qn);
    if (!large_q || !large_k || !large_v || !large_o) abort();
    for (size_t i = 0; i < large_qn; i++) large_q[i] = sinf((float)i * 0.011f) * 0.1f;
    for (size_t i = 0; i < large_kn; i++) {
        large_k[i] = cosf((float)i * 0.013f) * 0.1f;
        large_v[i] = sinf((float)i * 0.007f) * 0.5f;
    }
    attend_blas(large_q, large_nq, large_k, large_v, large_keys,
                NULL, NULL, 0, false, 0, large_o);
    for (size_t i = 0; i < large_qn; i++)
        ok = ok && isfinite(large_o[i]) && fabsf(large_o[i]) <= 1.0f;
    free(large_q); free(large_k); free(large_v); free(large_o);
    if (!ok) fprintf(stderr, "yue2_model_selftest: large BLAS attention failed\n");

    test_velocity_ctx vc = {1.0f, 0};
    float state[4] = {0}, mid[4], vel[4];
    ok = ok && midpoint_solve(state, 4, 4, test_constant_velocity, &vc,
                              mid, vel, NULL, NULL, NULL, NULL);
    for (int i = 0; i < 4; i++) ok = ok && fabsf(state[i] + 1.0f) < 1e-6f;
    ok = ok && vc.calls == 8;
    vc.value = 0; vc.calls = 0;
    for (int i = 0; i < 4; i++) state[i] = (float)i;
    ok = ok && midpoint_solve(state, 4, 32, test_constant_velocity, &vc,
                              mid, vel, NULL, NULL, NULL, NULL);
    ok = ok && vc.calls == 64 && state[0] == 0 && state[1] == 1 &&
         state[2] == 2 && state[3] == 3;
    if (!ok) fprintf(stderr, "yue2_model_selftest: midpoint solver failed\n");
    cwick_error solve_err;
    cwick_error_clear(&solve_err);
    _Atomic int cancelled = 0;
    test_cancel_ctx cc = {0, &cancelled};
    ok = ok && !midpoint_solve(state, 4, 4, test_cancel_velocity, &cc,
                               mid, vel, &cancelled, NULL, NULL, &solve_err);
    ok = ok && cc.calls == 1 && atomic_load_explicit(&cancelled, memory_order_acquire);
    ok = ok && raw_timestep(1.0) == 20.0 && raw_timestep(0.0) == -20.0 &&
         fabs(raw_timestep(0.5)) < 1e-12;
    ok = ok && (yue2_fp32_activations
                  ? bf16_value(1.003f) == 1.003f
                  : bf16_value(1.003f) == cwick_bf16_fast(cwick_f32_to_bf16(1.003f)));
    ok = ok && acoustic_chunk_size(1) >= 250;
    int64_t bounded = acoustic_chunk_size(12000);
    ok = ok && bounded > 0 && 12000 + bounded + 1 + bounded + 2 <= YUE2_CONTEXT;
    ok = ok && 12 + YUE2_LAYERS * 22 == YUE2_TENSOR_COUNT;
    if (!ok) fprintf(stderr, "yue2_model_selftest: invariant failure\n");
    return ok;
}

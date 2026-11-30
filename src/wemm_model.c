/*
 * wemm_model.c -- independent BF16 text forward for WeMM-Video-35BA3B.
 *
 * Checkpoint names and shapes were verified against all seventeen shard
 * headers. In particular, the shared expert is singular
 * (`mlp.shared_expert.*`), routed experts are `mlp.experts.N.*`, and the
 * DeltaNet gated norm is F32 while its matrices are BF16.
 *
 * Chunk prefill uses independent BF16 Metal projection batches when available.
 * Single-token decode groups independent CPU GEMVs to reduce pool dispatches;
 * optional Metal masks cover attention mixers, MoE projections and lm_head.
 * The Qwen3.5 whole-step GPU adapter remains unused because it assumes a dense
 * MLP and has no MoE routing. CWICK_WEMM_PREFILL_GPU=0 forces CPU prefill,
 * CWICK_WEMM_GPU=0 forces CPU decode, and CWICK_WEMM_PROF=1 reports phase times.
 */
#include "wemm.h"

#include <math.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#if defined(__APPLE__)
#include <Accelerate/Accelerate.h>
#ifdef I
#undef I
#endif
#endif

#include "json.h"
#include "log.h"
#include "mem.h"
#include "mm.h"
#include "util.h"
#include "h3v_gpu.h"

#define WEMM_TEXT_PREFIX "model.language_model."

static inline float wemm_bf(const uint16_t *p) {
    return cwick_bf16_to_f32(*p);
}

static inline float wemm_silu(float x) {
    return x / (1.0f + expf(-x));
}

static inline float wemm_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static inline float wemm_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
}

static void *wemm_calloc(size_t n, size_t sz) {
    void *p = cwick_xmalloc(n * sz);
    memset(p, 0, n * sz);
    return p;
}

static int wemm_prof_on(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("CWICK_WEMM_PROF");
        v = e && *e && *e != '0';
    }
    return v;
}

/* The Metal facade also owns --backend selection: after cwick_metal_force(0)
 * its probe is permanently unavailable, so an explicit CPU backend cannot be
 * overridden here. CWICK_WEMM_GPU is an opt-in bitmask: 1 batches attention
 * mixers, 2 batches MoE projections, 4 batches lm_head. The default uses only
 * lm_head on Metal; the other batches measured slower than the CPU pool. */
static int wemm_gpu_decode_enabled(void) {
    const char *e = getenv("CWICK_WEMM_GPU");
    if (!e || !*e) return cwick_metal_backend_active() ? 4 : 0;
    int mask = atoi(e);
    if (mask <= 0) return 0;
    const char *batch = getenv("CWICK_METAL_BF16_BATCH");
    if (batch && (strcmp(batch, "0") == 0 || strcmp(batch, "off") == 0))
        return 0;
    return cwick_metal_backend_active() ? mask : 0;
}

static int wemm_gpu_prefill_enabled(void) {
    const char *e = getenv("CWICK_WEMM_PREFILL_GPU");
    if (e && *e && !cwick_env_true("CWICK_WEMM_PREFILL_GPU")) return 0;
    if (!cwick_metal_backend_active()) return 0;
    const char *batch = getenv("CWICK_METAL_BF16_BATCH");
    if (batch && (strcmp(batch, "0") == 0 || strcmp(batch, "off") == 0))
        return 0;
    return h3v_gpu_ready();
}

/* The batch API is all-or-nothing at the command-buffer level, but a failed
 * command can still have written individual outputs. Callers must rerun the
 * complete group on the CPU before consuming any of those outputs. */
static int wemm_gpu_batch(const h3v_gpu_bf16_item *items, int n) {
    if (n <= 0 || n > 64 || !h3v_gpu_on()) return 0;
    if (h3v_gpu_gemm_bf16_batch(items, n)) return 1;
    static atomic_int warned = 0;
    if (!atomic_exchange(&warned, 1))
        CWICK_INFO("wemm", "Metal batch failed; using CPU for the group");
    return 0;
}

static double wemm_prof_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
}

static double p_gemm, p_delta, p_delta_conv, p_delta_prep, p_delta_rec;
static double p_attn, p_moe, p_act, p_head;

/* Plain Qwen3.5 RMSNorm weights are offsets from one. */
static void wemm_rms(float *out, const float *in, int n, const float *w,
                     float eps) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += in[i] * in[i];
    float rstd = 1.0f / sqrtf(ss / (float)n + eps);
    if (w) {
        for (int i = 0; i < n; i++) out[i] = in[i] * rstd * (1.0f + w[i]);
    } else {
        for (int i = 0; i < n; i++) out[i] = in[i] * rstd;
    }
}

/* The DeltaNet norm is initialized at one, not zero: no `1 +` here. */
static void wemm_rms_gated(float *out, const float *in, const float *gate,
                           const float *w, int n, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += in[i] * in[i];
    float rstd = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = 0; i < n; i++)
        out[i] = in[i] * rstd * w[i] * wemm_silu(gate[i]);
}

static void wemm_l2(float *v, int n, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += v[i] * v[i];
    /* The checkpoint/reference applies epsilon to the sum, before rsqrt. */
    float inv = 1.0f / sqrtf(ss + eps);
    for (int i = 0; i < n; i++) v[i] *= inv;
}

static int64_t wemm_int(json_value *o, const char *k, int64_t d) {
    json_value *v = cwick_json_get(o, k);
    return v && v->kind == JSON_NUMBER ? v->integer : d;
}

static double wemm_num(json_value *o, const char *k, double d) {
    json_value *v = cwick_json_get(o, k);
    return v && v->kind == JSON_NUMBER ? v->number : d;
}

static int wemm_read_config(wemm_config *c, const char *root, cwick_error *err) {
    char path[1200];
    snprintf(path, sizeof(path), "%s/config.json", root);
    char *text = NULL;
    size_t len = 0;
    if (cwick_read_file(path, &text, &len) != 0) {
        cwick_error_set(err, CWICK_ERR_IO, "cannot read %s", path);
        return -1;
    }
    cwick_error je;
    cwick_error_clear(&je);
    json_value *root_v = cwick_json_parse(text, len, &je);
    free(text);
    if (!root_v) {
        cwick_error_set(err, CWICK_ERR_PARSE, "config.json is not JSON: %s",
                        cwick_error_message(&je));
        return -1;
    }
    const char *model_type = cwick_json_str(cwick_json_get(root_v, "model_type"));
    json_value *tc = cwick_json_get(root_v, "text_config");
    if (!model_type || strcmp(model_type, "wemm_qwen3_5_moe") != 0 ||
        !tc || tc->kind != JSON_OBJECT) {
        cwick_error_set(err, CWICK_ERR_CONTRACT,
                        "expected model_type wemm_qwen3_5_moe with text_config");
        cwick_json_free(root_v);
        return -1;
    }
    const char *text_type = cwick_json_str(cwick_json_get(tc, "model_type"));
    if (!text_type || (strcmp(text_type, "qwen3_5_moe_text") != 0 &&
                       strcmp(text_type, "qwen3_5_moe") != 0)) {
        cwick_error_set(err, CWICK_ERR_CONTRACT,
                        "unsupported WeMM text_config model_type '%s'",
                        text_type ? text_type : "(missing)");
        cwick_json_free(root_v);
        return -1;
    }

    c->dim = (int)wemm_int(tc, "hidden_size", 0);
    c->n_layers = (int)wemm_int(tc, "num_hidden_layers", 0);
    c->n_heads = (int)wemm_int(tc, "num_attention_heads", 0);
    c->n_kv_heads = (int)wemm_int(tc, "num_key_value_heads", 0);
    c->head_dim = (int)wemm_int(tc, "head_dim", 0);
    c->vocab_size = (int)wemm_int(tc, "vocab_size", 0);
    c->max_seq_len = (int)wemm_int(tc, "max_position_embeddings", 262144);
    c->lin_k_heads = (int)wemm_int(tc, "linear_num_key_heads", 0);
    c->lin_v_heads = (int)wemm_int(tc, "linear_num_value_heads", 0);
    c->lin_k_dim = (int)wemm_int(tc, "linear_key_head_dim", 0);
    c->lin_v_dim = (int)wemm_int(tc, "linear_value_head_dim", 0);
    c->conv_kernel = (int)wemm_int(tc, "linear_conv_kernel_dim", 4);
    c->n_experts = (int)wemm_int(tc, "num_experts", 0);
    c->top_k = (int)wemm_int(tc, "num_experts_per_tok", 0);
    c->expert_inter = (int)wemm_int(tc, "moe_intermediate_size", 0);
    c->shared_inter = (int)wemm_int(tc, "shared_expert_intermediate_size", 0);
    c->rms_eps = (float)wemm_num(tc, "rms_norm_eps", 1e-6);
    c->l2_eps = 1e-6f;

    json_value *rp = cwick_json_get(tc, "rope_parameters");
    c->rope_theta = rp ? wemm_num(rp, "rope_theta", 1e7) : 1e7;
    double partial = rp ? wemm_num(rp, "partial_rotary_factor", 0.25) : 0.25;
    c->rotary_dim = (int)((double)c->head_dim * partial);
    if (c->rotary_dim <= 0 || c->rotary_dim > c->head_dim)
        c->rotary_dim = c->head_dim;
    c->rotary_dim &= ~1;
    json_value *sec = rp ? cwick_json_get(rp, "mrope_section") : NULL;
    if (sec && sec->kind == JSON_ARRAY && sec->count == 3) {
        for (int i = 0; i < 3; i++)
            c->mrope_section[i] = (int)cwick_json_int(cwick_json_array_at(sec, i), 0);
    } else {
        c->mrope_section[0] = c->mrope_section[1] = 11;
        c->mrope_section[2] = 10;
    }
    json_value *mi = rp ? cwick_json_get(rp, "mrope_interleaved") : NULL;
    c->mrope_interleaved = !mi || mi->kind != JSON_BOOL || mi->boolean;
    json_value *ag = cwick_json_get(tc, "attn_output_gate");
    c->attn_gate = !ag || ag->kind != JSON_BOOL || ag->boolean;

    if (c->dim <= 0 || c->n_layers <= 0 || c->n_layers > WEMM_MAX_LAYERS ||
        c->n_heads <= 0 || c->n_kv_heads <= 0 || c->n_heads % c->n_kv_heads ||
        c->head_dim <= 0 || c->vocab_size <= 0 || c->n_experts <= 0 ||
        c->top_k <= 0 || c->top_k > c->n_experts || c->expert_inter <= 0 ||
        c->shared_inter <= 0 || c->lin_k_heads <= 0 || c->lin_v_heads <= 0 ||
        c->lin_k_dim <= 0 || c->lin_v_dim <= 0 || c->conv_kernel <= 1 ||
        c->lin_v_heads % c->lin_k_heads || c->mrope_section[0] < 0 ||
        c->mrope_section[1] < 0 || c->mrope_section[2] < 0 ||
        c->mrope_section[0] + c->mrope_section[1] + c->mrope_section[2] !=
            c->rotary_dim / 2) {
        cwick_error_set(err, CWICK_ERR_CONTRACT,
                        "invalid WeMM Qwen3.5-MoE text geometry");
        cwick_json_free(root_v);
        return -1;
    }
    c->lin_group = c->lin_v_heads / c->lin_k_heads;
    c->is_linear = wemm_calloc((size_t)c->n_layers, 1);
    json_value *lt = cwick_json_get(tc, "layer_types");
    if (lt && lt->kind == JSON_ARRAY && (int)lt->count == c->n_layers) {
        for (int i = 0; i < c->n_layers; i++) {
            const char *s = cwick_json_str(cwick_json_array_at(lt, i));
            if (!s || (strcmp(s, "linear_attention") != 0 &&
                       strcmp(s, "full_attention") != 0)) {
                cwick_error_set(err, CWICK_ERR_CONTRACT,
                                "unknown WeMM layer_types[%d]", i);
                cwick_json_free(root_v);
                return -1;
            }
            c->is_linear[i] = strcmp(s, "linear_attention") == 0;
        }
    } else {
        int interval = (int)wemm_int(tc, "full_attention_interval", 4);
        if (interval <= 0) interval = 4;
        for (int i = 0; i < c->n_layers; i++)
            c->is_linear[i] = (i + 1) % interval != 0;
    }
    for (int i = 0; i < c->n_layers; i++)
        if (c->is_linear[i]) c->n_lin_layers++;
    c->n_full_layers = c->n_layers - c->n_lin_layers;
    cwick_json_free(root_v);
    return 0;
}

static const uint16_t *wemm_mat(wemm_model *m, const char *name, int64_t rows,
                                int64_t cols, cwick_error *err) {
    cwick_st_tensor t;
    if (cwick_safetensors_get(&m->saf, name, &t, err) != CWICK_OK) return NULL;
    if (t.dtype != CWICK_ST_BF16 || t.rows != rows || t.cols != cols) {
        cwick_error_set(err, CWICK_ERR_CONTRACT,
                        "%s is dtype=%d [%lld,%lld], expected BF16 [%lld,%lld]",
                        name, (int)t.dtype, (long long)t.rows, (long long)t.cols,
                        (long long)rows, (long long)cols);
        return NULL;
    }
    return (const uint16_t *)t.data;
}

/* Norms and DeltaNet parameters may be BF16 or F32. Widening once keeps the
 * conversion out of the recurrence and costs only a few hundred KiB. */
static float *wemm_vec(wemm_model *m, const char *name, int64_t n,
                       cwick_error *err) {
    cwick_st_tensor t;
    if (cwick_safetensors_get(&m->saf, name, &t, err) != CWICK_OK) return NULL;
    if ((t.dtype != CWICK_ST_BF16 && t.dtype != CWICK_ST_F32) ||
        t.rows * t.cols != n) {
        cwick_error_set(err, CWICK_ERR_CONTRACT,
                        "%s is dtype=%d with %lld values, expected BF16/F32 %lld",
                        name, (int)t.dtype, (long long)(t.rows * t.cols),
                        (long long)n);
        return NULL;
    }
    float *out = cwick_xmalloc((size_t)n * sizeof(float));
    if (t.dtype == CWICK_ST_F32) {
        memcpy(out, t.data, (size_t)n * sizeof(float));
    } else {
        const uint16_t *src = (const uint16_t *)t.data;
        for (int64_t i = 0; i < n; i++) out[i] = wemm_bf(src + i);
    }
    return out;
}

static float *wemm_conv(wemm_model *m, const char *name, int channels, int taps,
                        cwick_error *err) {
    cwick_st_tensor t;
    if (cwick_safetensors_get(&m->saf, name, &t, err) != CWICK_OK) return NULL;
    if (t.dtype != CWICK_ST_BF16 || t.rows != channels || t.cols != taps) {
        cwick_error_set(err, CWICK_ERR_CONTRACT,
                        "%s is dtype=%d [%lld,%lld], expected BF16 [%d,%d]",
                        name, (int)t.dtype, (long long)t.rows, (long long)t.cols,
                        channels, taps);
        return NULL;
    }
    const uint16_t *src = (const uint16_t *)t.data;
    float *w = cwick_xmalloc((size_t)taps * (size_t)channels * sizeof(float));
    for (int ch = 0; ch < channels; ch++)
        for (int k = 0; k < taps; k++)
            w[(size_t)k * channels + ch] = wemm_bf(src + (size_t)ch * taps + k);
    return w;
}

static int wemm_bind_expert(wemm_model *m, wemm_expert *e, const char *base,
                            int inter, cwick_error *err) {
    char name[320];
#define WMAT(field, suffix, rows, cols)                                          \
    do {                                                                         \
        snprintf(name, sizeof(name), "%s.%s", base, suffix);                     \
        e->field = wemm_mat(m, name, (rows), (cols), err);                        \
        if (!e->field) return -1;                                                 \
    } while (0)
    WMAT(gate, "gate_proj.weight", inter, m->cfg.dim);
    WMAT(up, "up_proj.weight", inter, m->cfg.dim);
    WMAT(down, "down_proj.weight", m->cfg.dim, inter);
#undef WMAT
    return 0;
}

static int wemm_bind_layer(wemm_model *m, int l, cwick_error *err) {
    const wemm_config *c = &m->cfg;
    wemm_layer *L = &m->layers[l];
    char base[192], name[320];
    L->is_linear = c->is_linear[l];
    snprintf(base, sizeof(base), WEMM_TEXT_PREFIX "layers.%d", l);

#define WNAME(field, suffix, n)                                                  \
    do {                                                                         \
        snprintf(name, sizeof(name), "%s.%s", base, suffix);                     \
        L->field = wemm_vec(m, name, (n), err);                                   \
        if (!L->field) return -1;                                                 \
    } while (0)
    WNAME(in_norm, "input_layernorm.weight", c->dim);
    WNAME(post_norm, "post_attention_layernorm.weight", c->dim);
#undef WNAME

#define WLAYER(field, suffix, rows, cols)                                        \
    do {                                                                         \
        snprintf(name, sizeof(name), "%s.%s", base, suffix);                     \
        L->field = wemm_mat(m, name, (rows), (cols), err);                        \
        if (!L->field) return -1;                                                 \
    } while (0)
    WLAYER(router, "mlp.gate.weight", c->n_experts, c->dim);
    WLAYER(shared_gate, "mlp.shared_expert_gate.weight", 1, c->dim);
#undef WLAYER
    snprintf(name, sizeof(name), "%s.mlp.shared_expert", base);
    if (wemm_bind_expert(m, &L->shared, name, c->shared_inter, err) != 0)
        return -1;
    L->experts = wemm_calloc((size_t)c->n_experts, sizeof(wemm_expert));
    for (int e = 0; e < c->n_experts; e++) {
        snprintf(name, sizeof(name), "%s.mlp.experts.%d", base, e);
        if (wemm_bind_expert(m, &L->experts[e], name, c->expert_inter, err) != 0)
            return -1;
    }

    if (L->is_linear) {
        int kd = c->lin_k_heads * c->lin_k_dim;
        int vd = c->lin_v_heads * c->lin_v_dim;
        int qkv = 2 * kd + vd;
#define WLIN(field, suffix, rows, cols)                                          \
        do {                                                                     \
            snprintf(name, sizeof(name), "%s.linear_attn.%s", base, suffix);     \
            L->lin.field = wemm_mat(m, name, (rows), (cols), err);               \
            if (!L->lin.field) return -1;                                        \
        } while (0)
        WLIN(qkv, "in_proj_qkv.weight", qkv, c->dim);
        WLIN(z, "in_proj_z.weight", vd, c->dim);
        WLIN(a, "in_proj_a.weight", c->lin_v_heads, c->dim);
        WLIN(b, "in_proj_b.weight", c->lin_v_heads, c->dim);
        WLIN(o, "out_proj.weight", c->dim, vd);
#undef WLIN
        snprintf(name, sizeof(name), "%s.linear_attn.conv1d.weight", base);
        L->lin.conv = wemm_conv(m, name, qkv, c->conv_kernel, err);
        if (!L->lin.conv) return -1;
        snprintf(name, sizeof(name), "%s.linear_attn.A_log", base);
        L->lin.a_log = wemm_vec(m, name, c->lin_v_heads, err);
        if (!L->lin.a_log) return -1;
        snprintf(name, sizeof(name), "%s.linear_attn.dt_bias", base);
        L->lin.dt_bias = wemm_vec(m, name, c->lin_v_heads, err);
        if (!L->lin.dt_bias) return -1;
        snprintf(name, sizeof(name), "%s.linear_attn.norm.weight", base);
        L->lin.norm = wemm_vec(m, name, c->lin_v_dim, err);
        if (!L->lin.norm) return -1;
    } else {
        int qdim = c->n_heads * c->head_dim;
        int kv = c->n_kv_heads * c->head_dim;
#define WATTN(field, suffix, rows, cols)                                         \
        do {                                                                     \
            snprintf(name, sizeof(name), "%s.self_attn.%s", base, suffix);       \
            L->attn.field = wemm_mat(m, name, (rows), (cols), err);              \
            if (!L->attn.field) return -1;                                       \
        } while (0)
        WATTN(q, "q_proj.weight", qdim * (1 + c->attn_gate), c->dim);
        WATTN(k, "k_proj.weight", kv, c->dim);
        WATTN(v, "v_proj.weight", kv, c->dim);
        WATTN(o, "o_proj.weight", c->dim, qdim);
#undef WATTN
        snprintf(name, sizeof(name), "%s.self_attn.q_norm.weight", base);
        L->attn.q_norm = wemm_vec(m, name, c->head_dim, err);
        if (!L->attn.q_norm) return -1;
        snprintf(name, sizeof(name), "%s.self_attn.k_norm.weight", base);
        L->attn.k_norm = wemm_vec(m, name, c->head_dim, err);
        if (!L->attn.k_norm) return -1;
    }
    return 0;
}

static size_t wemm_kv_layer_bytes(const wemm_config *c) {
    return (size_t)c->max_seq_len * (size_t)c->n_kv_heads * c->head_dim *
           sizeof(float);
}

static size_t wemm_conv_layer_bytes(const wemm_config *c) {
    int kd = c->lin_k_heads * c->lin_k_dim;
    int vd = c->lin_v_heads * c->lin_v_dim;
    return (size_t)(c->conv_kernel - 1) * (size_t)(2 * kd + vd) * sizeof(float);
}

static size_t wemm_ssm_layer_bytes(const wemm_config *c) {
    return (size_t)c->lin_v_heads * c->lin_k_dim * c->lin_v_dim * sizeof(float);
}

static uint64_t wemm_state_bytes(const wemm_config *c) {
    return (uint64_t)c->n_full_layers * 2 * wemm_kv_layer_bytes(c) +
           (uint64_t)c->n_lin_layers *
               (wemm_conv_layer_bytes(c) + wemm_ssm_layer_bytes(c));
}

uint64_t wemm_cache_bytes(const wemm_model *m) {
    return m ? wemm_state_bytes(&m->cfg) : 0;
}

int wemm_model_chunk(const wemm_model *m) {
    (void)m;
    /* Larger batches change near-tie expert routes and diverge from the
     * reference; 128 is the fastest chunk that preserved the anchor. */
    const char *e = getenv("CWICK_WEMM_CHUNK");
    if (!e || !*e) return 128;
    int n = atoi(e);
    if (n < 1) n = 1;
    if (n > WEMM_CHUNK) n = WEMM_CHUNK;
    return n;
}

static uint64_t wemm_lock_state(wemm_model *m) {
    const wemm_config *c = &m->cfg;
    uint64_t bytes = 0;
    for (int l = 0; l < c->n_layers; l++) {
        if (m->kcache[l]) {
            cwick_mem_lock_range(m->kcache[l], wemm_kv_layer_bytes(c), "wemm KV");
            bytes += wemm_kv_layer_bytes(c);
        }
        if (m->vcache[l]) {
            cwick_mem_lock_range(m->vcache[l], wemm_kv_layer_bytes(c), "wemm KV");
            bytes += wemm_kv_layer_bytes(c);
        }
        if (m->conv_state[l]) {
            cwick_mem_lock_range(m->conv_state[l], wemm_conv_layer_bytes(c),
                                 "wemm conv");
            bytes += wemm_conv_layer_bytes(c);
        }
        if (m->ssm_state[l]) {
            cwick_mem_lock_range(m->ssm_state[l], wemm_ssm_layer_bytes(c),
                                 "wemm DeltaNet");
            bytes += wemm_ssm_layer_bytes(c);
        }
    }
    return bytes;
}

static void wemm_build_rope(wemm_model *m) {
    const wemm_config *c = &m->cfg;
    int pairs = c->rotary_dim / 2;
    size_t n = (size_t)c->max_seq_len * pairs;
    m->rope_cos = cwick_xmalloc(n * sizeof(float));
    m->rope_sin = cwick_xmalloc(n * sizeof(float));
    double *inv = cwick_xmalloc((size_t)pairs * sizeof(double));
    for (int i = 0; i < pairs; i++)
        inv[i] = 1.0 / pow(c->rope_theta, (double)(2 * i) / c->rotary_dim);
    for (int p = 0; p < c->max_seq_len; p++)
        for (int i = 0; i < pairs; i++) {
            double a = (double)p * inv[i];
            m->rope_cos[(size_t)p * pairs + i] = (float)cos(a);
            m->rope_sin[(size_t)p * pairs + i] = (float)sin(a);
        }
    free(inv);
}

/* Frequency i uses T except for the interleaved H/W slots from the reference:
 * H owns indices 1,4,7,... and W owns 2,5,8,... . */
static int wemm_rope_axis(const wemm_config *c, int i) {
    if (!c->mrope_interleaved) {
        int a = i < c->mrope_section[0] ? 0 :
                i < c->mrope_section[0] + c->mrope_section[1] ? 1 : 2;
        return a;
    }
    if (i % 3 == 1 && i < c->mrope_section[1] * 3) return 1;
    if (i % 3 == 2 && i < c->mrope_section[2] * 3) return 2;
    return 0;
}

static void wemm_rope_positions(wemm_model *m, int64_t pos, int n,
                                const wemm_position_grid *grid,
                                int64_t *temporal, int64_t *height,
                                int64_t *width) {
    const wemm_config *c = &m->cfg;
    for (int t = 0; t < n; t++) {
        int64_t p = pos + t;
        temporal[t] = grid && grid->temporal ? grid->temporal[t] : p;
        height[t] = grid && grid->height ? grid->height[t] : p;
        width[t] = grid && grid->width ? grid->width[t] : p;
    }
    (void)c;
}

static void wemm_rope_apply(float *v, int64_t p, int rotary,
                            const wemm_position_grid *grid, int row,
                            wemm_model *m, const int64_t *tp, const int64_t *hp,
                            const int64_t *wp) {
    const wemm_config *c = &m->cfg;
    int pairs = rotary / 2;
    if (!grid) {
        const float *cs = m->rope_cos + (size_t)p * pairs;
        const float *sn = m->rope_sin + (size_t)p * pairs;
        for (int i = 0; i < pairs; i++) {
            float a = v[i], b = v[i + pairs];
            v[i] = a * cs[i] - b * sn[i];
            v[i + pairs] = b * cs[i] + a * sn[i];
        }
        return;
    }
    int64_t axes[3] = {tp[row], hp[row], wp[row]};
    for (int i = 0; i < pairs; i++) {
        double inv = pow(c->rope_theta, -(double)(2 * i) / c->rotary_dim);
        double a = (double)axes[wemm_rope_axis(c, i)] * inv;
        float cs = (float)cos(a), sn = (float)sin(a);
        float x = v[i], y = v[i + pairs];
        v[i] = x * cs - y * sn;
        v[i + pairs] = y * cs + x * sn;
    }
}

cwick_status wemm_spec_fill(void *root, void *cfg, const char *dir,
                           cwick_model_spec *spec, cwick_error *err) {
    (void)root;
    json_value *o = (json_value *)cfg;
    spec->quant = CWICK_QUANT_BF16;
    snprintf(spec->dtype, sizeof(spec->dtype), "bfloat16");
#define WREQ(key, field)                                                         \
    do {                                                                         \
        int64_t v = wemm_int(o, key, -1);                                         \
        if (v < 0) {                                                             \
            cwick_error_set(err, CWICK_ERR_CONTRACT,                              \
                            "WeMM text config missing %s", key);                 \
            return CWICK_ERR_CONTRACT;                                            \
        }                                                                        \
        spec->field = v;                                                         \
    } while (0)
    WREQ("hidden_size", hidden_size);
    WREQ("num_hidden_layers", num_hidden_layers);
    WREQ("vocab_size", vocab_size);
    WREQ("max_position_embeddings", max_position_embeddings);
    WREQ("num_attention_heads", num_attention_heads);
    WREQ("num_key_value_heads", num_key_value_heads);
    WREQ("num_experts", num_experts);
    WREQ("num_experts_per_token", num_experts_per_token);
    WREQ("moe_intermediate_size", moe_intermediate_size);
#undef WREQ
    spec->head_dim = wemm_int(o, "head_dim", spec->hidden_size /
                                           spec->num_attention_heads);
    spec->qk_head_dim = spec->head_dim;
    json_value *rp = cwick_json_get(o, "rope_parameters");
    spec->qk_rope_head_dim = rp
        ? (int64_t)(spec->head_dim * wemm_num(rp, "partial_rotary_factor", 0.25))
        : spec->head_dim;
    spec->qk_nope_head_dim = spec->head_dim - spec->qk_rope_head_dim;
    spec->value_head_dim = spec->head_dim;
    spec->intermediate_size = wemm_int(o, "shared_expert_intermediate_size", 0);
    spec->num_shared_experts = 1;
    spec->moe_renormalize = true;
    spec->norm_topk_prob = true;
    snprintf(spec->scoring_func, sizeof(spec->scoring_func), "softmax");
    spec->act_silu = true;
    spec->rms_norm_eps_f = (float)wemm_num(o, "rms_norm_eps", 1e-6);
    spec->layers = wemm_calloc((size_t)spec->num_hidden_layers,
                               sizeof(cwick_layer_kind));
    spec->mlp_dense = wemm_calloc((size_t)spec->num_hidden_layers, sizeof(bool));
    json_value *lt = cwick_json_get(o, "layer_types");
    int64_t interval = wemm_int(o, "full_attention_interval", 4);
    for (int64_t i = 0; i < spec->num_hidden_layers; i++) {
        const char *kind = lt && lt->kind == JSON_ARRAY &&
                           (int64_t)lt->count == spec->num_hidden_layers
                               ? cwick_json_str(cwick_json_array_at(lt, i))
                               : NULL;
        int lin = kind ? strstr(kind, "linear") != NULL
                       : (i + 1) % interval != 0;
        spec->layers[i] = lin ? CWICK_LAYER_KDA : CWICK_LAYER_GQA;
        spec->mlp_dense[i] = false;
        if (lin) spec->kda_layers++; else spec->mla_layers++;
    }
    spec->n_sparse_layers = spec->num_hidden_layers;
    spec->bos_token_id = wemm_int(o, "bos_token_id", 248044);
    spec->eos_token_id = wemm_int(o, "eos_token_id", 248044);
    spec->pad_token_id = wemm_int(o, "pad_token_id", spec->eos_token_id);
    char gp[1200];
    snprintf(gp, sizeof(gp), "%s/generation_config.json", dir);
    char *text = NULL;
    size_t len = 0;
    if (cwick_read_file(gp, &text, &len) == 0) {
        json_value *g = cwick_json_parse(text, len, err);
        if (g) {
            json_value *eos = cwick_json_get(g, "eos_token_id");
            if (eos && eos->kind == JSON_ARRAY) {
                spec->n_eos = 0;
                for (size_t i = 0; i < eos->count && spec->n_eos < 8; i++)
                    spec->eos_ids[spec->n_eos++] =
                        cwick_json_int(cwick_json_array_at(eos, i), -1);
            }
            cwick_json_free(g);
        }
        free(text);
    }
    if (!spec->n_eos) spec->eos_ids[spec->n_eos++] = spec->eos_token_id;
    return CWICK_OK;
}

/* Map every indexed shard read-only, including the media towers and the inert
 * I64 Q-Former position table. The backend binds only the tensors it executes. */
static const cwick_safetensors *wemm_sort_saf;

static int wemm_cmp_tensor(const void *a, const void *b) {
    int64_t ia = *(const int64_t *)a, ib = *(const int64_t *)b;
    return strcmp(wemm_sort_saf->tensors[ia].name,
                  wemm_sort_saf->tensors[ib].name);
}

static cwick_status wemm_safetensors_open(const char *root,
                                          cwick_safetensors *saf,
                                          cwick_error *err) {
    memset(saf, 0, sizeof(*saf));
    saf->root = cwick_strdup(root);
    char idxpath[1200];
    cwick_path_join(idxpath, sizeof(idxpath), root, "model.safetensors.index.json");
    char *text = NULL;
    size_t len = 0;
    if (cwick_read_file(idxpath, &text, &len) != 0) {
        cwick_error_set(err, CWICK_ERR_IO, "cannot read %s", idxpath);
        cwick_safetensors_close(saf);
        return CWICK_ERR_IO;
    }
    json_value *index = cwick_json_parse(text, len, err);
    free(text);
    if (!index) {
        cwick_safetensors_close(saf);
        return CWICK_ERR_PARSE;
    }
    json_value *wm = cwick_json_get(index, "weight_map");
    if (!wm || wm->kind != JSON_OBJECT) {
        cwick_error_set(err, CWICK_ERR_CONTRACT,
                        "WeMM safetensors index missing weight_map");
        cwick_json_free(index);
        cwick_safetensors_close(saf);
        return CWICK_ERR_CONTRACT;
    }
    char **shards = NULL;
    size_t shard_count = 0;
    for (size_t i = 0; i < wm->count; i++) {
        const char *sh = cwick_json_str(wm->members[i].value);
        if (!sh) continue;
        int dup = 0;
        for (size_t j = 0; j < shard_count; j++)
            if (strcmp(shards[j], sh) == 0) { dup = 1; break; }
        if (dup) continue;
        shards = cwick_xrealloc(shards, (shard_count + 1) * sizeof(char *));
        shards[shard_count++] = cwick_strdup(sh);
    }
    cwick_json_free(index);

    for (size_t si = 0; si < shard_count; si++) {
        char path[1200];
        cwick_path_join(path, sizeof(path), root, shards[si]);
        size_t file_len = 0;
        const uint8_t *base = (const uint8_t *)cwick_mmap_file(path, &file_len);
        if (!base || file_len < 8) {
            cwick_error_set(err, CWICK_ERR_IO, "cannot map WeMM shard %s", path);
            goto fail;
        }
        saf->maps = cwick_xrealloc(saf->maps, (saf->map_count + 1) * sizeof(void *));
        saf->map_lens = cwick_xrealloc(saf->map_lens,
                                       (saf->map_count + 1) * sizeof(size_t));
        saf->shard_names = cwick_xrealloc(saf->shard_names,
                                          (saf->shard_count + 1) * sizeof(char *));
        saf->maps[saf->map_count] = (void *)base;
        saf->map_lens[saf->map_count] = file_len;
        saf->shard_names[saf->shard_count] = shards[si];
        shards[si] = NULL;
        int64_t shard_index = (int64_t)saf->shard_count;
        saf->map_count++;
        saf->shard_count++;
        saf->total_bytes += file_len;

        uint64_t hlen64;
        memcpy(&hlen64, base, 8);
        if (hlen64 > file_len - 8) {
            cwick_error_set(err, CWICK_ERR_IO, "bad WeMM shard header %s", path);
            goto fail;
        }
        size_t hlen = (size_t)hlen64;
        json_value *header = cwick_json_parse((const char *)base + 8, hlen, err);
        if (!header || header->kind != JSON_OBJECT) {
            cwick_error_set(err, CWICK_ERR_PARSE, "bad WeMM shard JSON %s", path);
            if (header) cwick_json_free(header);
            goto fail;
        }
        for (size_t i = 0; i < header->count; i++) {
            const char *name = header->members[i].key;
            if (name[0] == '_' && name[1] == '_') continue;
            json_value *d = header->members[i].value;
            json_value *dt = cwick_json_get(d, "dtype");
            json_value *shape = cwick_json_get(d, "shape");
            json_value *offs = cwick_json_get(d, "data_offsets");
            const char *dtype = cwick_json_str(dt);
            if (!dtype || !shape || shape->kind != JSON_ARRAY || !offs ||
                offs->kind != JSON_ARRAY || offs->count != 2 ||
                (strcmp(dtype, "BF16") != 0 && strcmp(dtype, "F32") != 0 &&
                 strcmp(dtype, "I64") != 0)) {
                cwick_error_set(err, CWICK_ERR_CONTRACT,
                                "WeMM tensor %s must be BF16, F32 or I64", name);
                cwick_json_free(header);
                goto fail;
            }
            int64_t rows = 1, cols = 1;
            if (shape->count == 1) {
                cols = cwick_json_int(cwick_json_array_at(shape, 0), -1);
            } else {
                for (size_t k = 0; k < shape->count; k++) {
                    int64_t n = cwick_json_int(cwick_json_array_at(shape, k), -1);
                    if (n <= 0) {
                        cwick_error_set(err, CWICK_ERR_CONTRACT,
                                        "bad shape for WeMM tensor %s", name);
                        cwick_json_free(header);
                        goto fail;
                    }
                    if (!k) rows = n; else cols *= n;
                }
            }
            if (rows <= 0 || cols <= 0) {
                cwick_error_set(err, CWICK_ERR_CONTRACT,
                                "bad shape for WeMM tensor %s", name);
                cwick_json_free(header);
                goto fail;
            }
            int64_t beg = cwick_json_int(cwick_json_array_at(offs, 0), -1);
            int64_t end = cwick_json_int(cwick_json_array_at(offs, 1), -1);
            size_t elem = strcmp(dtype, "BF16") == 0 ? 2 :
                          strcmp(dtype, "F32") == 0 ? 4 : 8;
            if (beg < 0 || end < beg || (uint64_t)end > file_len - 8 - hlen ||
                (uint64_t)(end - beg) != (uint64_t)rows * cols * elem) {
                cwick_error_set(err, CWICK_ERR_CONTRACT,
                                "bad WeMM tensor shape/offsets: %s", name);
                cwick_json_free(header);
                goto fail;
            }
            saf->tensors = cwick_xrealloc(saf->tensors,
                                          (saf->tensor_count + 1) *
                                              sizeof(cwick_st_tensor));
            cwick_st_tensor *t = &saf->tensors[saf->tensor_count++];
            memset(t, 0, sizeof(*t));
            t->rows = rows;
            t->cols = cols;
            t->dtype = strcmp(dtype, "BF16") == 0 ? CWICK_ST_BF16 :
                       strcmp(dtype, "F32") == 0 ? CWICK_ST_F32 : CWICK_ST_I64;
            t->data = base + 8 + hlen + (size_t)beg;
            t->data_bytes = (size_t)(end - beg);
            t->shard = cwick_strdup(saf->shard_names[shard_index]);
            t->shard_index = shard_index;
            t->data_offset = (uint64_t)(8 + hlen + beg);
            snprintf(t->name, sizeof(t->name), "%s", name);
        }
        cwick_json_free(header);
    }
    for (size_t i = 0; i < shard_count; i++) free(shards[i]);
    free(shards);
    saf->order = cwick_xmalloc(saf->tensor_count * sizeof(int64_t));
    for (size_t i = 0; i < saf->tensor_count; i++) saf->order[i] = (int64_t)i;
    wemm_sort_saf = saf;
    qsort(saf->order, saf->tensor_count, sizeof(int64_t), wemm_cmp_tensor);
    return CWICK_OK;

fail:
    for (size_t i = 0; i < shard_count; i++) free(shards[i]);
    free(shards);
    cwick_safetensors_close(saf);
    return err->status;
}

int wemm_model_open(wemm_model *m, const char *root, int max_seq,
                    cwick_error *err) {
    memset(m, 0, sizeof(*m));
    if (wemm_read_config(&m->cfg, root, err) != 0) return -1;
    m->gpu_decode = wemm_gpu_decode_enabled();
    if (max_seq > 0 && max_seq < m->cfg.max_seq_len)
        m->cfg.max_seq_len = max_seq;
    if (wemm_safetensors_open(root, &m->saf, err) != CWICK_OK) return -1;
    m->gpu_prefill = wemm_gpu_prefill_enabled();
    const wemm_config *c = &m->cfg;

    m->embed = wemm_mat(m, WEMM_TEXT_PREFIX "embed_tokens.weight",
                        c->vocab_size, c->dim, err);
    if (!m->embed) goto fail;
    m->head = wemm_mat(m, "lm_head.weight", c->vocab_size, c->dim, err);
    if (!m->head) goto fail;
    m->final_norm = wemm_vec(m, WEMM_TEXT_PREFIX "norm.weight", c->dim, err);
    if (!m->final_norm) goto fail;
    for (int l = 0; l < c->n_layers; l++)
        if (wemm_bind_layer(m, l, err) != 0) goto fail;
    m->vision = wemm_vision_open(root, &m->saf, err);
    if (!m->vision) goto fail;
    m->audio = wemm_audio_open(root, &m->saf, err);
    if (!m->audio) goto fail;

    m->checkpoint_bytes = cwick_safetensors_total_bytes(&m->saf);
    m->text_bytes = cwick_safetensors_bytes_under(&m->saf, WEMM_TEXT_PREFIX);
    cwick_st_tensor ht;
    if (cwick_safetensors_get(&m->saf, "lm_head.weight", &ht, err) != CWICK_OK)
        goto fail;
    m->text_bytes += ht.data_bytes;
    m->expert_bytes = (uint64_t)c->n_layers * c->n_experts * 3ull *
                      (uint64_t)c->expert_inter * c->dim * sizeof(uint16_t);
    m->state_bytes = wemm_state_bytes(c);

    /* Budget the complete checkpoint plus state, scratch and host reserve. */
    int ew = c->expert_inter > c->shared_inter ? c->expert_inter : c->shared_inter;
    uint64_t decode_scratch =
        (uint64_t)(c->top_k + 1) * 2ull *
            (c->expert_inter > c->shared_inter
                 ? c->expert_inter : c->shared_inter) * sizeof(float) +
        (uint64_t)(c->top_k + 1) * c->dim * sizeof(float);
    uint64_t scratch = (uint64_t)WEMM_CHUNK * 16ull * c->dim * sizeof(float) +
                       (uint64_t)WEMM_CHUNK * 6ull * c->expert_inter *
                           sizeof(float) + decode_scratch +
                       (uint64_t)WEMM_CHUNK * c->top_k *
                           (sizeof(int) + sizeof(float) + sizeof(int)) +
                       (uint64_t)c->n_experts * c->dim * sizeof(float) +
                       (uint64_t)WEMM_ATTN_Q * c->max_seq_len * sizeof(float) +
                       (uint64_t)16 * c->n_heads * c->head_dim * sizeof(float) +
                       (uint64_t)c->vocab_size * sizeof(float) +
                       (uint64_t)c->max_seq_len * (c->rotary_dim / 2) *
                           2ull * sizeof(float);
    if (m->gpu_prefill) {
        scratch += (uint64_t)WEMM_CHUNK * 2ull * ew * sizeof(float) +
                   (uint64_t)WEMM_CHUNK * c->dim * sizeof(float) +
                   (uint64_t)WEMM_CHUNK * c->top_k * c->dim * sizeof(float) +
                   (uint64_t)2 * c->n_experts * sizeof(int);
    }
    cwick_model_fit fit;
    cwick_mem_fit_model(m->checkpoint_bytes, m->state_bytes + scratch, 0, &fit);
    if (fit.fits) {
        uint64_t t0 = cwick_prof_ns();
        /* One NULL-prefix pass covers the complete text and media checkpoint. */
        uint64_t got = cwick_safetensors_make_resident(&m->saf, NULL, fit.wire);
        double ms = (double)(cwick_prof_ns() - t0) / 1e6;
        m->resident = got != 0;
        m->resident_wired = fit.wire && got != 0;
        m->resident_bytes = got;
        CWICK_INFO("init", "wemm checkpoint residency: %.2f/%.2f GiB %s, %.0f ms; "
                   "text %.2f GiB, routed experts %.2f GiB; state %.2f GiB; "
                   "scratch %.2f GiB; ceiling %.2f GiB",
                   cwick_gib(got), cwick_gib(m->checkpoint_bytes),
                   m->resident_wired ? "wired" : "faulted in",
                   ms, cwick_gib(m->text_bytes),
                   cwick_gib(m->expert_bytes), cwick_gib(m->state_bytes),
                   cwick_gib(scratch), cwick_gib(fit.target_bytes));
    } else {
        CWICK_INFO("init", "wemm residency: checkpoint %.2f GiB + state %.2f GiB + "
                   "scratch %.2f GiB exceeds %.2f GiB ceiling; checkpoint "
                   "%.2f GiB across %lld shards stays mapped for SSD demand paging, "
                   "routed experts %.2f GiB are not pinned",
                   cwick_gib(m->checkpoint_bytes), cwick_gib(m->state_bytes),
                   cwick_gib(scratch), cwick_gib(fit.target_bytes),
                   cwick_gib(m->checkpoint_bytes),
                   (long long)cwick_safetensors_count_shards(&m->saf),
                   cwick_gib(m->expert_bytes));
    }

    if (m->gpu_prefill) {
        /* Adopt after the residency pass so wrapping the no-copy shard views
         * does not fault the complete checkpoint a second time. */
        for (size_t i = 0; i < m->saf.map_count; i++)
            h3v_gpu_adopt(m->saf.maps[i], m->saf.map_lens[i]);
    }

    wemm_build_rope(m);
    m->kcache = wemm_calloc((size_t)c->n_layers, sizeof(float *));
    m->vcache = wemm_calloc((size_t)c->n_layers, sizeof(float *));
    m->conv_state = wemm_calloc((size_t)c->n_layers, sizeof(float *));
    m->ssm_state = wemm_calloc((size_t)c->n_layers, sizeof(float *));
    for (int l = 0; l < c->n_layers; l++) {
        if (c->is_linear[l]) {
            m->conv_state[l] = wemm_calloc(1, wemm_conv_layer_bytes(c));
            m->ssm_state[l] = wemm_calloc(1, wemm_ssm_layer_bytes(c));
        } else {
            m->kcache[l] = wemm_calloc(1, wemm_kv_layer_bytes(c));
            m->vcache[l] = wemm_calloc(1, wemm_kv_layer_bytes(c));
        }
    }
    cwick_memory_set_runtime_state(m->state_bytes + scratch);

    size_t chunk = WEMM_CHUNK;
    size_t f = sizeof(float);
    int kd = c->lin_k_heads * c->lin_k_dim;
    int vd = c->lin_v_heads * c->lin_v_dim;
    int qkv = 2 * kd + vd;
    int qdim = c->n_heads * c->head_dim;
    int qwidth = qdim * (1 + c->attn_gate);
    int mixw = qkv > qwidth ? qkv : qwidth;
    m->x = cwick_xmalloc(chunk * c->dim * f);
    m->xn = cwick_xmalloc(chunk * c->dim * f);
    m->mix = cwick_xmalloc(chunk * mixw * f);
    m->gate = cwick_xmalloc(chunk * ew * f);
    m->up = cwick_xmalloc(chunk * qkv * f);
    m->down = cwick_xmalloc(chunk * c->dim * f);
    m->att = cwick_xmalloc(chunk * qdim * f);
    m->qb = cwick_xmalloc(chunk * qdim * f);
    m->kb = cwick_xmalloc(chunk * c->n_kv_heads * c->head_dim * f);
    m->vb = cwick_xmalloc(chunk * c->n_kv_heads * c->head_dim * f);
    m->lin_o = cwick_xmalloc(chunk * vd * f);
    m->araw = cwick_xmalloc(chunk * c->lin_v_heads * f);
    m->braw = cwick_xmalloc(chunk * c->lin_v_heads * f);
    m->router = cwick_xmalloc(chunk * c->n_experts * f);
    m->route_id = cwick_xmalloc(chunk * c->top_k * sizeof(int));
    m->route_weight = cwick_xmalloc(chunk * c->top_k * f);
    m->route_tok = cwick_xmalloc(chunk * c->top_k * sizeof(int));
    m->route_selected = cwick_xmalloc(chunk * c->top_k * f);
    m->expert_in = cwick_xmalloc(chunk * c->dim * f);
    m->expert_gate = cwick_xmalloc(chunk * ew * f);
    m->expert_up = cwick_xmalloc(chunk * ew * f);
    m->expert_down = cwick_xmalloc(chunk * c->dim * f);
    m->shared_gate_out = cwick_xmalloc(chunk * f);
    if (m->gpu_prefill) {
        m->moe_prefill_gate = cwick_xmalloc(chunk * ew * f);
        m->moe_prefill_up = cwick_xmalloc(chunk * ew * f);
        m->moe_prefill_down = cwick_xmalloc(chunk * c->dim * f);
        m->route_in = cwick_xmalloc((size_t)chunk * c->top_k * c->dim * f);
        m->route_begin = cwick_xmalloc((size_t)c->n_experts * sizeof(int));
        m->route_count = cwick_xmalloc((size_t)c->n_experts * sizeof(int));
    }
    {
        size_t slots = (size_t)c->top_k + 1;
        m->moe_decode_gate = cwick_xmalloc(slots * ew * f);
        m->moe_decode_up = cwick_xmalloc(slots * ew * f);
        m->moe_decode_down = cwick_xmalloc(slots * c->dim * f);
    }
    m->attn_s_cap = (size_t)c->n_heads * WEMM_ATTN_Q * c->max_seq_len;
    m->attn_s = cwick_xmalloc(m->attn_s_cap * f);
    m->dec_out = cwick_xmalloc((size_t)16 * qdim * f);
    m->logits = cwick_xmalloc((size_t)c->vocab_size * f);
    if (m->resident_wired) m->state_locked_bytes = wemm_lock_state(m);
    m->loaded = 1;
    CWICK_INFO("init", "wemm ready: %d layers (%d DeltaNet + %d GQA), "
               "%d experts top-%d, dim=%d vocab=%d context=%d; %s BF16 "
               "forward (q35 whole-step GPU disabled for MoE)",
               c->n_layers, c->n_lin_layers, c->n_full_layers, c->n_experts,
               c->top_k, c->dim, c->vocab_size, c->max_seq_len,
               m->gpu_prefill ? "Metal-batched n>1 prefill" :
               m->gpu_decode ? "grouped CPU decode + Metal lm_head"
                             : "grouped CPU decode");
    return 0;

fail:
    wemm_model_close(m);
    return -1;
}

void wemm_model_close(wemm_model *m) {
    if (!m) return;
    const wemm_config *c = &m->cfg;
    for (int l = 0; l < c->n_layers && l < WEMM_MAX_LAYERS; l++) {
        wemm_layer *L = &m->layers[l];
        if (m->state_locked_bytes) {
            if (m->kcache && m->kcache[l])
                cwick_mem_unlock_range(m->kcache[l], wemm_kv_layer_bytes(c));
            if (m->vcache && m->vcache[l])
                cwick_mem_unlock_range(m->vcache[l], wemm_kv_layer_bytes(c));
            if (m->conv_state && m->conv_state[l])
                cwick_mem_unlock_range(m->conv_state[l], wemm_conv_layer_bytes(c));
            if (m->ssm_state && m->ssm_state[l])
                cwick_mem_unlock_range(m->ssm_state[l], wemm_ssm_layer_bytes(c));
        }
        free(L->in_norm); free(L->post_norm); free(L->experts);
        free(L->lin.conv); free(L->lin.a_log); free(L->lin.dt_bias);
        free(L->lin.norm); free(L->attn.q_norm); free(L->attn.k_norm);
    }
    if (m->kcache) for (int l = 0; l < c->n_layers; l++) free(m->kcache[l]);
    if (m->vcache) for (int l = 0; l < c->n_layers; l++) free(m->vcache[l]);
    if (m->conv_state) for (int l = 0; l < c->n_layers; l++) free(m->conv_state[l]);
    if (m->ssm_state) for (int l = 0; l < c->n_layers; l++) free(m->ssm_state[l]);
    free(m->kcache); free(m->vcache); free(m->conv_state); free(m->ssm_state);
    free(m->final_norm); free(m->rope_cos); free(m->rope_sin);
    free(m->cfg.is_linear);
    free(m->x); free(m->xn); free(m->mix); free(m->gate); free(m->up);
    free(m->down); free(m->att); free(m->qb); free(m->kb); free(m->vb);
    free(m->lin_o); free(m->araw); free(m->braw); free(m->router);
    free(m->route_id); free(m->route_weight); free(m->route_tok);
    free(m->route_selected);
    free(m->expert_in); free(m->expert_gate); free(m->expert_up);
    free(m->expert_down); free(m->shared_gate_out);
    free(m->moe_prefill_gate); free(m->moe_prefill_up);
    free(m->moe_prefill_down); free(m->route_in);
    free(m->route_begin); free(m->route_count);
    free(m->moe_decode_gate); free(m->moe_decode_up); free(m->moe_decode_down);
    free(m->attn_s);
    free(m->dec_out); free(m->logits);
    wemm_audio_close(m->audio);
    wemm_vision_close(m->vision);
    /* Drop all no-copy Metal views while every shard mapping is still alive. */
    if (m->saf.root) {
        h3v_gpu_views_release();
        cwick_safetensors_close(&m->saf);
    }
    if (m->loaded) cwick_memory_set_runtime_state(0);
    m->loaded = 0;
    memset(m, 0, sizeof(*m));
}

/* ------------------------------------------------------------------ */
/* Gated DeltaNet                                                      */
/* ------------------------------------------------------------------ */

typedef struct {
    wemm_model *m;
    const wemm_layer *L;
    int l, n, nh, head_k, head_v, key_dim, val_dim, qkv_dim;
} wemm_rec_arg;

static void wemm_rec_heads(void *argp, int64_t vh0, int64_t vh1) {
    wemm_rec_arg *a = (wemm_rec_arg *)argp;
    wemm_model *m = a->m;
    const wemm_config *c = &m->cfg;
    const wemm_layer *L = a->L;
    float *tmp = cwick_xmalloc((size_t)a->head_v * sizeof(float));
    for (int64_t vh = vh0; vh < vh1; vh++) {
        int kh = (int)(vh / c->lin_group);
        float *S = m->ssm_state[a->l] + (size_t)vh * a->head_v * a->head_k;
        for (int t = 0; t < a->n; t++) {
            const float *row = m->up + (size_t)t * a->qkv_dim;
            const float *q = row + (size_t)kh * a->head_k;
            const float *k = row + a->key_dim + (size_t)kh * a->head_k;
            const float *v = row + 2ull * a->key_dim + (size_t)vh * a->head_v;
            float g = -expf(L->lin.a_log[vh]) *
                      wemm_softplus(m->araw[(size_t)t * a->nh + vh] +
                                    L->lin.dt_bias[vh]);
            float decay = expf(g);
            float beta = wemm_sigmoid(m->braw[(size_t)t * a->nh + vh]);
            for (int j = 0; j < a->head_v; j++) {
                float *sj = S + (size_t)j * a->head_k;
                float dot = 0.0f;
                for (int i = 0; i < a->head_k; i++) {
                    sj[i] *= decay;
                    dot += sj[i] * k[i];
                }
                float delta = beta * (v[j] - dot);
                float acc = 0.0f;
                for (int i = 0; i < a->head_k; i++) {
                    sj[i] += k[i] * delta;
                    acc += sj[i] * q[i];
                }
                tmp[j] = acc;
            }
            const float *z = m->gate + (size_t)t * a->val_dim +
                             (size_t)vh * a->head_v;
            float *out = m->lin_o + (size_t)t * a->val_dim +
                         (size_t)vh * a->head_v;
            wemm_rms_gated(out, tmp, z, L->lin.norm, a->head_v, c->rms_eps);
        }
    }
    free(tmp);
}

typedef struct {
    wemm_model *m;
    const wemm_layer *L;
    int l, n, qkv, taps;
} wemm_conv_arg;

static void wemm_conv_channels(void *argp, int64_t ch0, int64_t ch1) {
    wemm_conv_arg *a = (wemm_conv_arg *)argp;
    wemm_model *m = a->m;
    const float *state = m->conv_state[a->l];
    for (int64_t ch = ch0; ch < ch1; ch++) {
        for (int t = 0; t < a->n; t++) {
            float acc = 0.0f;
            for (int k = 0; k < a->taps; k++) {
                int src = t + k - (a->taps - 1);
                float x = src >= 0 ? m->mix[(size_t)src * a->qkv + ch]
                                   : state[(size_t)(src + a->taps - 1) * a->qkv + ch];
                acc += a->L->lin.conv[(size_t)k * a->qkv + ch] * x;
            }
            m->up[(size_t)t * a->qkv + ch] = wemm_silu(acc);
        }
    }
}

static void wemm_linear(wemm_model *m, int l, int n, int decode) {
    const wemm_config *c = &m->cfg;
    const wemm_layer *L = &m->layers[l];
    int kd = c->lin_k_heads * c->lin_k_dim;
    int vd = c->lin_v_heads * c->lin_v_dim;
    int qkv = 2 * kd + vd;
    double t0 = wemm_prof_on() ? wemm_prof_ms() : 0.0;
    int projected = 0;
    if ((n > 1 && m->gpu_prefill) ||
        (decode && n == 1 && (m->gpu_decode & 1))) {
        h3v_gpu_bf16_item items[] = {
            {m->xn, L->lin.qkv, m->mix, n, c->dim, qkv, c->dim, qkv},
            {m->xn, L->lin.z, m->gate, n, c->dim, vd, c->dim, vd},
            {m->xn, L->lin.a, m->araw, n, c->dim, c->lin_v_heads,
             c->dim, c->lin_v_heads},
            {m->xn, L->lin.b, m->braw, n, c->dim, c->lin_v_heads,
             c->dim, c->lin_v_heads},
        };
        if (n > 1) {
            projected = wemm_gpu_batch(items, 4);
        } else {
            /* Decode keeps its original two-projection batch policy. */
            projected = h3v_gpu_gemm_bf16_batch(items, 2);
        }
    }
    if (!projected) {
        if (n == 1) {
            cwick_gemv_bf16_group((cwick_gemv_bf16_item[]){
                {m->mix, c->dim, qkv, m->xn, L->lin.qkv},
                {m->gate, c->dim, vd, m->xn, L->lin.z},
                {m->araw, c->dim, c->lin_v_heads, m->xn, L->lin.a},
                {m->braw, c->dim, c->lin_v_heads, m->xn, L->lin.b},
            }, 4);
        } else {
            cwick_gemm_bf16(m->mix, n, c->dim, qkv, m->xn, L->lin.qkv);
            cwick_gemm_bf16(m->gate, n, c->dim, vd, m->xn, L->lin.z);
            cwick_gemm_bf16(m->araw, n, c->dim, c->lin_v_heads, m->xn, L->lin.a);
            cwick_gemm_bf16(m->braw, n, c->dim, c->lin_v_heads, m->xn, L->lin.b);
        }
    }
    if (wemm_prof_on()) p_gemm += wemm_prof_ms() - t0;
    t0 = wemm_prof_on() ? wemm_prof_ms() : 0.0;

    float *st = m->conv_state[l];
    int taps = c->conv_kernel;
    wemm_conv_arg ca = {m, L, l, n, qkv, taps};
    if (n > 1) cwick_pool_for_items(qkv, &ca, wemm_conv_channels);
    else wemm_conv_channels(&ca, 0, qkv);
    int keep = taps - 1 - n;
    if (keep > 0) {
        for (int j = 0; j < keep; j++)
            memmove(st + (size_t)j * qkv, st + (size_t)(j + n) * qkv,
                    (size_t)qkv * sizeof(float));
    } else {
        keep = 0;
    }
    for (int t = 0; t < n && keep + t < taps - 1; t++)
        memcpy(st + (size_t)(keep + t) * qkv,
               m->mix + (size_t)t * qkv, (size_t)qkv * sizeof(float));
    if (n >= taps - 1)
        memcpy(st, m->mix + (size_t)(n - (taps - 1)) * qkv,
               (size_t)(taps - 1) * qkv * sizeof(float));
    if (wemm_prof_on()) {
        double elapsed = wemm_prof_ms() - t0;
        p_delta_conv += elapsed; p_delta += elapsed;
    }
    t0 = wemm_prof_on() ? wemm_prof_ms() : 0.0;

    float qscale = 1.0f / sqrtf((float)c->lin_k_dim);
    for (int t = 0; t < n; t++) {
        float *row = m->up + (size_t)t * qkv;
        for (int h = 0; h < c->lin_k_heads; h++) {
            float *q = row + (size_t)h * c->lin_k_dim;
            float *k = row + kd + (size_t)h * c->lin_k_dim;
            wemm_l2(q, c->lin_k_dim, c->l2_eps);
            wemm_l2(k, c->lin_k_dim, c->l2_eps);
            for (int i = 0; i < c->lin_k_dim; i++) q[i] *= qscale;
        }
    }
    if (wemm_prof_on()) {
        double elapsed = wemm_prof_ms() - t0;
        p_delta_prep += elapsed; p_delta += elapsed;
    }
    t0 = wemm_prof_on() ? wemm_prof_ms() : 0.0;
    wemm_rec_arg ra = {m, L, l, n, c->lin_v_heads, c->lin_k_dim,
                       c->lin_v_dim, kd, vd, qkv};
    cwick_pool_for_items(c->lin_v_heads, &ra, wemm_rec_heads);
    if (wemm_prof_on()) {
        double elapsed = wemm_prof_ms() - t0;
        p_delta_rec += elapsed; p_delta += elapsed;
    }
    t0 = wemm_prof_on() ? wemm_prof_ms() : 0.0;
    cwick_gemm_bf16(m->down, n, vd, c->dim, m->lin_o, L->lin.o);
    if (wemm_prof_on()) p_gemm += wemm_prof_ms() - t0;
}

/* ------------------------------------------------------------------ */
/* Full GQA with partial interleaved MRoPE and output gate              */
/* ------------------------------------------------------------------ */

static inline float wemm_dot(const float *a, const float *b, int n) {
#if defined(__aarch64__)
    float32x4_t s0 = vdupq_n_f32(0), s1 = s0, s2 = s0, s3 = s0;
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        s2 = vfmaq_f32(s2, vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
        s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    float32x4_t s = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
    float acc = vgetq_lane_f32(s, 0) + vgetq_lane_f32(s, 1) +
                vgetq_lane_f32(s, 2) + vgetq_lane_f32(s, 3);
    for (; i < n; i++) acc += a[i] * b[i];
    return acc;
#else
    float s = 0.0f;
    for (int i = 0; i < n; i++) s += a[i] * b[i];
    return s;
#endif
}

typedef struct {
    const float *q, *k;
    float *s;
    int64_t keys;
    int kv, hd, kvh, group;
    float scale;
} wemm_score_arg;

static void wemm_scores(void *argp, int64_t p0, int64_t p1) {
    wemm_score_arg *a = (wemm_score_arg *)argp;
    int H = a->kvh * a->group;
    for (int64_t p = p0; p < p1; p++) {
        for (int h = 0; h < H; h++) {
            int kh = h / a->group;
            a->s[(size_t)h * a->keys + p] =
                wemm_dot(a->q + (size_t)h * a->hd,
                         a->k + (size_t)p * a->kv + (size_t)kh * a->hd,
                         a->hd) * a->scale;
        }
    }
}

typedef struct {
    float *s;
    int64_t keys, pos;
    int t0, n, H;
} wemm_sm_arg;

static void wemm_softmax(void *argp, int64_t q0, int64_t q1) {
    wemm_sm_arg *a = (wemm_sm_arg *)argp;
    for (int64_t t = q0; t < q1; t++) {
        int64_t valid = a->pos + a->t0 + t + 1;
        for (int h = 0; h < a->H; h++) {
            float *row = a->s + (size_t)h * a->keys + (size_t)a->t0;
            float mx = -INFINITY;
            for (int64_t k = 0; k < valid; k++)
                if (row[k] > mx) mx = row[k];
            float sum = 0.0f;
            for (int64_t k = 0; k < valid; k++) {
                row[k] = expf(row[k] - mx);
                sum += row[k];
            }
            float inv = 1.0f / sum;
            for (int64_t k = 0; k < valid; k++) row[k] *= inv;
        }
    }
}

typedef struct {
    const float *v, *s;
    float *out;
    int64_t keys;
    int kv, hd, H, group, slices;
} wemm_av_arg;

static void wemm_av_slices(void *argp, int64_t sl0, int64_t sl1) {
    wemm_av_arg *a = (wemm_av_arg *)argp;
    for (int64_t sl = sl0; sl < sl1; sl++) {
        int64_t lo = a->keys * sl / a->slices;
        int64_t hi = a->keys * (sl + 1) / a->slices;
        for (int h = 0; h < a->H; h++) {
            float *out = a->out + ((size_t)sl * a->H + h) * a->hd;
            int kh = h / a->group;
            for (int64_t p = lo; p < hi; p++) {
                float w = a->s[(size_t)h * a->keys + p];
                const float *v = a->v + (size_t)p * a->kv +
                                 (size_t)kh * a->hd;
                for (int i = 0; i < a->hd; i++) out[i] += w * v[i];
            }
        }
    }
}

typedef struct {
    wemm_model *m;
    int l, h_begin, h_end, group, kv, hd, qdim;
    int64_t pos;
    int n;
    float scale;
} wemm_prefill_attn_arg;

static void wemm_prefill_attn_heads(void *argp, int64_t h0, int64_t h1) {
    wemm_prefill_attn_arg *a = (wemm_prefill_attn_arg *)argp;
    wemm_model *m = a->m;
    for (int h = (int)h0; h < (int)h1; h++) {
        int kh = h / a->group;
        const float *qh = m->qb + (size_t)h * a->hd;
        const float *khs = m->kcache[a->l] + (size_t)kh * a->hd;
        const float *vh = m->vcache[a->l] + (size_t)kh * a->hd;
        float *scores = m->attn_s + (size_t)h * WEMM_ATTN_Q * m->cfg.max_seq_len;
        for (int t = 0; t < a->n; t++) {
            int64_t valid = a->pos + t + 1;
            const float *q = qh + (size_t)t * a->qdim;
            float mx = -INFINITY;
            for (int64_t k = 0; k < valid; k++) {
                float score = wemm_dot(q, khs + (size_t)k * a->kv, a->hd) * a->scale;
                scores[k] = score;
                if (score > mx) mx = score;
            }
            float sum = 0.0f;
            for (int64_t k = 0; k < valid; k++) {
                scores[k] = expf(scores[k] - mx);
                sum += scores[k];
            }
            float *out = m->att + (size_t)t * a->qdim + (size_t)h * a->hd;
            memset(out, 0, (size_t)a->hd * sizeof(float));
            for (int64_t k = 0; k < valid; k++) {
                float weight = scores[k] / sum;
                const float *value = vh + (size_t)k * a->kv;
                for (int i = 0; i < a->hd; i++) out[i] += weight * value[i];
            }
        }
    }
}

static void wemm_attention(wemm_model *m, int l, int n, int64_t pos,
                           const wemm_position_grid *grid,
                           const int64_t *tp, const int64_t *hp,
                           const int64_t *wp, int decode) {
    const wemm_config *c = &m->cfg;
    const wemm_layer *L = &m->layers[l];
    int H = c->n_heads, KV = c->n_kv_heads, HD = c->head_dim;
    int qdim = H * HD, kv = KV * HD, group = H / KV;
    int qwidth = qdim * (1 + c->attn_gate);
    double t0 = wemm_prof_on() ? wemm_prof_ms() : 0.0;
    int projected = 0;
    if ((n > 1 && m->gpu_prefill) ||
        (decode && n == 1 && (m->gpu_decode & 1))) {
        h3v_gpu_bf16_item items[] = {
            {m->xn, L->attn.q, m->mix, n, c->dim, qwidth, c->dim, qwidth},
            {m->xn, L->attn.k, m->kb, n, c->dim, kv, c->dim, kv},
            {m->xn, L->attn.v, m->vb, n, c->dim, kv, c->dim, kv},
        };
        if (n > 1) {
            projected = wemm_gpu_batch(items, 3);
        } else {
            void *bb = cwick_metal_bf16_batch_begin();
            if (bb) {
                projected = cwick_metal_bf16_batch_add(bb, L->attn.q, m->xn,
                                                       m->mix, c->dim, qwidth) &&
                            cwick_metal_bf16_batch_add(bb, L->attn.k, m->xn,
                                                       m->kb, c->dim, kv) &&
                            cwick_metal_bf16_batch_add(bb, L->attn.v, m->xn,
                                                       m->vb, c->dim, kv);
                if (!cwick_metal_bf16_batch_end(bb)) projected = 0;
            }
        }
    }
    if (!projected) {
        if (n == 1) {
            cwick_gemv_bf16_group((cwick_gemv_bf16_item[]){
                {m->mix, c->dim, qwidth, m->xn, L->attn.q},
                {m->kb, c->dim, kv, m->xn, L->attn.k},
                {m->vb, c->dim, kv, m->xn, L->attn.v},
            }, 3);
        } else {
            cwick_gemm_bf16(m->mix, n, c->dim, qwidth, m->xn, L->attn.q);
            cwick_gemm_bf16(m->kb, n, c->dim, kv, m->xn, L->attn.k);
            cwick_gemm_bf16(m->vb, n, c->dim, kv, m->xn, L->attn.v);
        }
    }
    if (wemm_prof_on()) p_gemm += wemm_prof_ms() - t0;
    t0 = wemm_prof_on() ? wemm_prof_ms() : 0.0;

    for (int t = 0; t < n; t++) {
        int64_t p = pos + t;
        float *qg = m->mix + (size_t)t * qwidth;
        for (int h = 0; h < H; h++) {
            float *q = qg + (size_t)h * HD * (1 + c->attn_gate);
            wemm_rms(q, q, HD, L->attn.q_norm, c->rms_eps);
            wemm_rope_apply(q, p, c->rotary_dim, grid, t, m, tp, hp, wp);
            memcpy(m->qb + (size_t)t * qdim + (size_t)h * HD, q,
                   (size_t)HD * sizeof(float));
        }
        float *k = m->kb + (size_t)t * kv;
        for (int h = 0; h < KV; h++) {
            float *kh = k + (size_t)h * HD;
            wemm_rms(kh, kh, HD, L->attn.k_norm, c->rms_eps);
            wemm_rope_apply(kh, p, c->rotary_dim, grid, t, m, tp, hp, wp);
        }
        memcpy(m->kcache[l] + (size_t)p * kv, k, (size_t)kv * sizeof(float));
        memcpy(m->vcache[l] + (size_t)p * kv, m->vb + (size_t)t * kv,
               (size_t)kv * sizeof(float));
    }
    float scale = 1.0f / sqrtf((float)HD);
    int64_t total_keys = pos + n;
    if (n == 1) {
        wemm_score_arg sa = {m->qb, m->kcache[l], m->attn_s, total_keys,
                             kv, HD, KV, group, scale};
        cwick_pool_for_items(total_keys, &sa, wemm_scores);
        wemm_sm_arg sm = {m->attn_s, total_keys, pos, 0, 1, H};
        cwick_pool_for_items(1, &sm, wemm_softmax);
        memset(m->dec_out, 0, (size_t)16 * qdim * sizeof(float));
        wemm_av_arg av = {m->vcache[l], m->attn_s, m->dec_out, total_keys,
                          kv, HD, H, group, 16};
        cwick_pool_for_items(16, &av, wemm_av_slices);
        for (int h = 0; h < H; h++) {
            float *out = m->att + (size_t)h * HD;
            memcpy(out, m->dec_out + (size_t)h * HD, (size_t)HD * sizeof(float));
            for (int sl = 1; sl < 16; sl++) {
                const float *part = m->dec_out + ((size_t)sl * H + h) * HD;
                for (int i = 0; i < HD; i++) out[i] += part[i];
            }
        }
    } else {
        wemm_prefill_attn_arg arg = {m, l, 0, H, group, kv, HD, qdim,
                                     pos, n, scale};
        cwick_pool_for_items(H, &arg, wemm_prefill_attn_heads);
    }
    if (c->attn_gate) {
        for (int t = 0; t < n; t++) {
            const float *qg = m->mix + (size_t)t * qwidth;
            float *out = m->att + (size_t)t * qdim;
            for (int h = 0; h < H; h++) {
                const float *g = qg + (size_t)h * HD * 2 + HD;
                float *oh = out + (size_t)h * HD;
                for (int i = 0; i < HD; i++) oh[i] *= wemm_sigmoid(g[i]);
            }
        }
    }
    if (wemm_prof_on()) p_attn += wemm_prof_ms() - t0;
    t0 = wemm_prof_on() ? wemm_prof_ms() : 0.0;
    cwick_gemm_bf16(m->up, n, qdim, c->dim, m->att, L->attn.o);
    memcpy(m->down, m->up, (size_t)n * c->dim * sizeof(float));
    if (wemm_prof_on()) p_gemm += wemm_prof_ms() - t0;
}

/* ------------------------------------------------------------------ */
/* Sparse MoE: softmax router, top-8 renormalization, sigmoid shared gate */
/* ------------------------------------------------------------------ */

static void wemm_swiglu(float *out, const float *gate, const float *up, int n) {
    for (int i = 0; i < n; i++) out[i] = wemm_silu(gate[i]) * up[i];
}

/* Gather active routes in ascending expert order, preserving the original
 * scatter's addition order per token. Projection groups contain at most 64
 * independent GEMMs and at most WEMM_CHUNK activation rows, so the existing
 * expert scratch remains bounded by the prefill chunk. The first down group
 * also carries the shared expert, initializing the residual before any routed
 * output is scattered. */
static int wemm_moe_prefill_routed(wemm_model *m, int l, int n) {
    const wemm_config *c = &m->cfg;
    const wemm_layer *L = &m->layers[l];
    int D = c->dim, I = c->expert_inter;
    int total = 0;
    for (int e = 0; e < c->n_experts; e++) {
        int begin = total;
        for (int t = 0; t < n; t++) {
            const int *ids = m->route_id + (size_t)t * c->top_k;
            for (int j = 0; j < c->top_k; j++) {
                if (ids[j] != e) continue;
                memcpy(m->route_in + (size_t)total * D,
                       m->xn + (size_t)t * D, (size_t)D * sizeof(float));
                m->route_tok[total] = t;
                m->route_selected[total] =
                    m->route_weight[(size_t)t * c->top_k + j];
                total++;
            }
        }
        m->route_begin[e] = begin;
        m->route_count[e] = total - begin;
    }
    if (total != n * c->top_k) return 0;

    for (int first = 0; first < c->n_experts; ) {
        h3v_gpu_bf16_item items[64];
        int expert_ids[32], counts[32], ne = 0, rows = 0, nitems = 0;
        int e = first;
        int include_shared = first == 0;
        for (; e < c->n_experts; e++) {
            int count = m->route_count[e];
            if (!count) continue;
            if (rows + count > WEMM_CHUNK || ne == 32) break;
            expert_ids[ne] = e;
            counts[ne] = count;
            ne++;
            rows += count;
            const float *in = m->route_in + (size_t)m->route_begin[e] * D;
            float *gate = m->expert_gate + (size_t)(rows - count) * I;
            float *up = m->expert_up + (size_t)(rows - count) * I;
            items[nitems++] = (h3v_gpu_bf16_item){
                in, L->experts[e].gate, gate, count, D, I, D, I};
            items[nitems++] = (h3v_gpu_bf16_item){
                in, L->experts[e].up, up, count, D, I, D, I};
        }
        if (ne == 0) { first = e + 1; continue; }
        first = e;

        int projected = wemm_gpu_batch(items, nitems);
        if (!projected) {
            int row = 0;
            for (int j = 0; j < ne; j++) {
                const wemm_expert *ex = &L->experts[expert_ids[j]];
                const float *in = m->route_in +
                                  (size_t)m->route_begin[expert_ids[j]] * D;
                float *gate = m->expert_gate + (size_t)row * I;
                float *up = m->expert_up + (size_t)row * I;
                if (counts[j] == 1) {
                    cwick_gemv_bf16(gate, D, I, in, ex->gate);
                    cwick_gemv_bf16(up, D, I, in, ex->up);
                } else {
                    cwick_gemm_bf16(gate, counts[j], D, I, in, ex->gate);
                    cwick_gemm_bf16(up, counts[j], D, I, in, ex->up);
                }
                row += counts[j];
            }
        }
        wemm_swiglu(m->expert_gate, m->expert_gate, m->expert_up, rows * I);

        nitems = 0;
        if (include_shared)
            items[nitems++] = (h3v_gpu_bf16_item){
                m->moe_prefill_gate, L->shared.down, m->moe_prefill_down,
                n, c->shared_inter, D, c->shared_inter, D};
        for (int j = 0; j < ne; j++) {
            int row = 0;
            for (int k = 0; k < j; k++) row += counts[k];
            items[nitems++] = (h3v_gpu_bf16_item){
                m->expert_gate + (size_t)row * I,
                L->experts[expert_ids[j]].down,
                m->expert_down + (size_t)row * D,
                counts[j], I, D, I, D};
        }
        projected = wemm_gpu_batch(items, nitems);
        if (!projected) {
            if (include_shared)
                cwick_gemm_bf16(m->moe_prefill_down, n, c->shared_inter, D,
                                m->moe_prefill_gate, L->shared.down);
            int row = 0;
            for (int j = 0; j < ne; j++) {
                const wemm_expert *ex = &L->experts[expert_ids[j]];
                const float *gate = m->expert_gate + (size_t)row * I;
                float *down = m->expert_down + (size_t)row * D;
                if (counts[j] == 1)
                    cwick_gemv_bf16(down, I, D, gate, ex->down);
                else
                    cwick_gemm_bf16(down, counts[j], I, D, gate, ex->down);
                row += counts[j];
            }
        }
        if (include_shared) {
            for (int t = 0; t < n; t++) {
                float sg = wemm_sigmoid(m->shared_gate_out[t]);
                for (int k = 0; k < D; k++)
                    m->down[(size_t)t * D + k] =
                        m->moe_prefill_down[(size_t)t * D + k] * sg;
            }
        }
        int row = 0;
        for (int j = 0; j < ne; j++) {
            for (int r = 0; r < counts[j]; r++, row++) {
                int tok = m->route_tok[m->route_begin[expert_ids[j]] + r];
                float w = m->route_selected[m->route_begin[expert_ids[j]] + r];
                for (int k = 0; k < D; k++)
                    m->down[(size_t)tok * D + k] +=
                        w * m->expert_down[(size_t)row * D + k];
            }
        }
    }
    return 1;
}

/* n==1 decode: the shared expert and all selected routed experts are independent
 * GEMVs of the same normalized token. Keep every result in its own slot so a
 * failed batch can be redone wholesale on the CPU without partial state. */
static void wemm_moe_decode(wemm_model *m, int l) {
    const wemm_config *c = &m->cfg;
    const wemm_layer *L = &m->layers[l];
    int D = c->dim, I = c->expert_inter, SI = c->shared_inter;
    int stride = I > SI ? I : SI;
    float *gates = m->moe_decode_gate;
    float *ups = m->moe_decode_up;
    float *downs = m->moe_decode_down;

    double t0 = wemm_prof_on() ? wemm_prof_ms() : 0.0;
    cwick_gemv_bf16_group((cwick_gemv_bf16_item[]){
        {m->router, D, c->n_experts, m->xn, L->router},
        {m->shared_gate_out, D, 1, m->xn, L->shared_gate},
    }, 2);
    if (wemm_prof_on()) p_gemm += wemm_prof_ms() - t0;

    float *prob = m->router;
    float mx = -INFINITY;
    for (int e = 0; e < c->n_experts; e++) if (prob[e] > mx) mx = prob[e];
    float sum = 0.0f;
    for (int e = 0; e < c->n_experts; e++) {
        prob[e] = expf(prob[e] - mx);
        sum += prob[e];
    }
    float normalizer = 1.0f / sum;
    for (int e = 0; e < c->n_experts; e++) prob[e] *= normalizer;
    int *ids = m->route_id;
    float *weights = m->route_weight;
    for (int j = 0; j < c->top_k; j++) {
        int best = -1;
        float bv = -INFINITY;
        for (int e = 0; e < c->n_experts; e++) {
            if (prob[e] > bv) { bv = prob[e]; best = e; }
        }
        ids[j] = best;
        weights[j] = bv;
        prob[best] = -INFINITY;
    }
    float selected = 0.0f;
    for (int j = 0; j < c->top_k; j++) selected += weights[j];
    float inv = 1.0f / selected;
    for (int j = 0; j < c->top_k; j++) weights[j] *= inv;

    /* The original scatter visits experts in ascending id order. Preserve that
     * addition order even though routing naturally produced probability order. */
    for (int j = 1; j < c->top_k; j++) {
        int id = ids[j];
        float weight = weights[j];
        int k = j;
        while (k > 0 && ids[k - 1] > id) {
            ids[k] = ids[k - 1];
            weights[k] = weights[k - 1];
            k--;
        }
        ids[k] = id;
        weights[k] = weight;
    }

    t0 = wemm_prof_on() ? wemm_prof_ms() : 0.0;
    int projected = 0;
    if (m->gpu_decode & 2) {
        void *bb = cwick_metal_bf16_batch_begin();
        if (bb) {
            projected = cwick_metal_bf16_batch_add(bb, L->shared.gate, m->xn,
                                                   gates, D, SI) &&
                        cwick_metal_bf16_batch_add(bb, L->shared.up, m->xn,
                                                   ups, D, SI);
            for (int j = 0; projected && j < c->top_k; j++) {
                const wemm_expert *ex = &L->experts[ids[j]];
                float *gate = gates + (size_t)(j + 1) * stride;
                float *up = ups + (size_t)(j + 1) * stride;
                projected = cwick_metal_bf16_batch_add(bb, ex->gate, m->xn,
                                                       gate, D, I) &&
                            cwick_metal_bf16_batch_add(bb, ex->up, m->xn,
                                                       up, D, I);
            }
            if (!cwick_metal_bf16_batch_end(bb)) projected = 0;
        }
    }
    if (!projected) {
        cwick_gemv_bf16_item items[2 * (c->top_k + 1)];
        int count = 0;
        items[count++] = (cwick_gemv_bf16_item){
            gates, D, SI, m->xn, L->shared.gate};
        items[count++] = (cwick_gemv_bf16_item){
            ups, D, SI, m->xn, L->shared.up};
        for (int j = 0; j < c->top_k; j++) {
            const wemm_expert *ex = &L->experts[ids[j]];
            float *gate = gates + (size_t)(j + 1) * stride;
            float *up = ups + (size_t)(j + 1) * stride;
            items[count++] = (cwick_gemv_bf16_item){gate, D, I, m->xn, ex->gate};
            items[count++] = (cwick_gemv_bf16_item){up, D, I, m->xn, ex->up};
        }
        cwick_gemv_bf16_group(items, count);
    }
    if (wemm_prof_on()) p_gemm += wemm_prof_ms() - t0;

    wemm_swiglu(gates, gates, ups, SI);
    for (int j = 0; j < c->top_k; j++) {
        float *gate = gates + (size_t)(j + 1) * stride;
        const float *up = ups + (size_t)(j + 1) * stride;
        wemm_swiglu(gate, gate, up, I);
    }

    t0 = wemm_prof_on() ? wemm_prof_ms() : 0.0;
    projected = 0;
    if (m->gpu_decode & 2) {
        void *bb = cwick_metal_bf16_batch_begin();
        if (bb) {
            projected = cwick_metal_bf16_batch_add(bb, L->shared.down, gates,
                                                   downs, SI, D);
            for (int j = 0; projected && j < c->top_k; j++) {
                const wemm_expert *ex = &L->experts[ids[j]];
                const float *gate = gates + (size_t)(j + 1) * stride;
                float *down = downs + (size_t)(j + 1) * D;
                projected = cwick_metal_bf16_batch_add(bb, ex->down, gate,
                                                       down, I, D);
            }
            if (!cwick_metal_bf16_batch_end(bb)) projected = 0;
        }
    }
    if (!projected) {
        cwick_gemv_bf16_item items[c->top_k + 1];
        int count = 0;
        items[count++] = (cwick_gemv_bf16_item){downs, SI, D, gates, L->shared.down};
        for (int j = 0; j < c->top_k; j++) {
            const wemm_expert *ex = &L->experts[ids[j]];
            const float *gate = gates + (size_t)(j + 1) * stride;
            float *down = downs + (size_t)(j + 1) * D;
            items[count++] = (cwick_gemv_bf16_item){down, I, D, gate, ex->down};
        }
        cwick_gemv_bf16_group(items, count);
    }
    if (wemm_prof_on()) p_gemm += wemm_prof_ms() - t0;

    float sg = wemm_sigmoid(m->shared_gate_out[0]);
    for (int j = 0; j < D; j++) m->down[j] = downs[j] * sg;
    for (int j = 0; j < c->top_k; j++) {
        float weight = weights[j];
        const float *down = downs + (size_t)(j + 1) * D;
        for (int i = 0; i < D; i++) m->down[i] += weight * down[i];
    }
}

static void wemm_moe(wemm_model *m, int l, int n, int decode) {
    const wemm_config *c = &m->cfg;
    const wemm_layer *L = &m->layers[l];
    int D = c->dim, I = c->expert_inter, SI = c->shared_inter;
    double t0 = wemm_prof_on() ? wemm_prof_ms() : 0.0;
    if (decode && n == 1) {
        wemm_moe_decode(m, l);
        if (wemm_prof_on()) p_moe += wemm_prof_ms() - t0;
        return;
    }
    int gpu_prefill = n > 1 && m->gpu_prefill;
    float *shared_gate = gpu_prefill ? m->moe_prefill_gate : m->expert_gate;
    float *shared_up = gpu_prefill ? m->moe_prefill_up : m->expert_up;
    float *shared_down = gpu_prefill ? m->moe_prefill_down : m->expert_down;
    int projected = 0;
    if (gpu_prefill) {
        h3v_gpu_bf16_item items[] = {
            {m->xn, L->router, m->router, n, D, c->n_experts, D, c->n_experts},
            {m->xn, L->shared_gate, m->shared_gate_out, n, D, 1, D, 1},
            {m->xn, L->shared.gate, shared_gate, n, D, SI, D, SI},
            {m->xn, L->shared.up, shared_up, n, D, SI, D, SI},
        };
        projected = wemm_gpu_batch(items, 4);
    }
    if (!projected) {
        cwick_gemm_bf16(m->router, n, D, c->n_experts, m->xn, L->router);
        cwick_gemm_bf16(m->shared_gate_out, n, D, 1, m->xn, L->shared_gate);
        cwick_gemm_bf16(shared_gate, n, D, SI, m->xn, L->shared.gate);
        cwick_gemm_bf16(shared_up, n, D, SI, m->xn, L->shared.up);
    }
    if (wemm_prof_on()) p_gemm += wemm_prof_ms() - t0;
    t0 = wemm_prof_on() ? wemm_prof_ms() : 0.0;

    for (int t = 0; t < n; t++) {
        float *prob = m->router + (size_t)t * c->n_experts;
        float mx = -INFINITY;
        for (int e = 0; e < c->n_experts; e++) if (prob[e] > mx) mx = prob[e];
        float sum = 0.0f;
        for (int e = 0; e < c->n_experts; e++) {
            prob[e] = expf(prob[e] - mx);
            sum += prob[e];
        }
        float normalizer = 1.0f / sum;
        for (int e = 0; e < c->n_experts; e++) prob[e] *= normalizer;
        int *ids = m->route_id + (size_t)t * c->top_k;
        float *weights = m->route_weight + (size_t)t * c->top_k;
        for (int j = 0; j < c->top_k; j++) {
            int best = -1;
            float bv = -INFINITY;
            for (int e = 0; e < c->n_experts; e++) {
                if (prob[e] > bv) { bv = prob[e]; best = e; }
            }
            ids[j] = best;
            weights[j] = bv;
            prob[best] = -INFINITY;
        }
        float selected = 0.0f;
        for (int j = 0; j < c->top_k; j++) selected += weights[j];
        float inv = 1.0f / selected;
        for (int j = 0; j < c->top_k; j++) weights[j] *= inv;
        wemm_swiglu(shared_gate + (size_t)t * SI,
                    shared_gate + (size_t)t * SI,
                    shared_up + (size_t)t * SI, SI);
    }
    int routed = gpu_prefill && wemm_moe_prefill_routed(m, l, n);
    if (!routed) {
        cwick_gemm_bf16(shared_down, n, SI, D, shared_gate, L->shared.down);
        for (int t = 0; t < n; t++) {
            float sg = wemm_sigmoid(m->shared_gate_out[t]);
            for (int j = 0; j < D; j++)
                m->down[(size_t)t * D + j] =
                    shared_down[(size_t)t * D + j] * sg;
        }
    }
    /* Gather each active expert's tokens, run three BF16 projections, then
     * scatter weighted outputs. This preserves full top-8 and uses GEMM for
     * prefill instead of rereading an expert once per token. */
    if (!routed) for (int e = 0; e < c->n_experts; e++) {
        int count = 0;
        for (int t = 0; t < n; t++) {
            const int *ids = m->route_id + (size_t)t * c->top_k;
            for (int j = 0; j < c->top_k; j++) {
                if (ids[j] != e) continue;
                memcpy(m->expert_in + (size_t)count * D, m->xn + (size_t)t * D,
                       (size_t)D * sizeof(float));
                m->route_tok[count] = t;
                m->route_selected[count] =
                    m->route_weight[(size_t)t * c->top_k + j];
                count++;
            }
        }
        if (!count) continue;
        const wemm_expert *ex = &L->experts[e];
        if (count == 1) {
            cwick_gemv_bf16(m->expert_gate, D, I, m->expert_in, ex->gate);
            cwick_gemv_bf16(m->expert_up, D, I, m->expert_in, ex->up);
        } else {
            cwick_gemm_bf16(m->expert_gate, count, D, I, m->expert_in, ex->gate);
            cwick_gemm_bf16(m->expert_up, count, D, I, m->expert_in, ex->up);
        }
        wemm_swiglu(m->expert_gate, m->expert_gate, m->expert_up, count * I);
        if (count == 1) {
            cwick_gemv_bf16(m->expert_down, I, D, m->expert_gate, ex->down);
        } else {
            cwick_gemm_bf16(m->expert_down, count, I, D, m->expert_gate, ex->down);
        }
        for (int r = 0; r < count; r++) {
            int tok = m->route_tok[r];
            float w = m->route_selected[r];
            for (int j = 0; j < D; j++)
                m->down[(size_t)tok * D + j] +=
                    w * m->expert_down[(size_t)r * D + j];
        }
    }
    if (wemm_prof_on()) p_moe += wemm_prof_ms() - t0;
}

/* ------------------------------------------------------------------ */
/* forward                                                            */
/* ------------------------------------------------------------------ */

static int wemm_debug_on(void) {
    static int value = -1;
    if (value < 0) {
        const char *e = getenv("CWICK_WEMM_DEBUG");
        value = e && *e && strcmp(e, "0") != 0;
    }
    return value;
}

static void wemm_debug_stats(const char *stage, int layer, const float *x, int d) {
    if (!wemm_debug_on() || layer >= 4) return;
    double sum = 0.0;
    float peak = 0.0f;
    for (int i = 0; i < d; i++) {
        sum += x[i];
        if (fabsf(x[i]) > peak) peak = fabsf(x[i]);
    }
    CWICK_INFO("wemmdbg", "L%d %s mean=%.7g absmax=%.7g x=%.7g %.7g %.7g %.7g",
               layer, stage, sum / d, peak, x[0], x[1], x[2], x[3]);
}

static int wemm_forward_chunk(wemm_model *m, const int32_t *ids, int n,
                              int64_t pos, const wemm_position_grid *grid,
                              const wemm_embedding_span *spans, int n_spans,
                              int token_base, int decode, float *logits,
                              cwick_error *err) {
    const wemm_config *c = &m->cfg;
    int D = c->dim;
    int64_t *tp = cwick_xmalloc((size_t)n * sizeof(int64_t));
    int64_t *hp = cwick_xmalloc((size_t)n * sizeof(int64_t));
    int64_t *wp = cwick_xmalloc((size_t)n * sizeof(int64_t));
    wemm_rope_positions(m, pos, n, grid, tp, hp, wp);
    p_gemm = p_delta = p_delta_conv = p_delta_prep = p_delta_rec = 0.0;
    p_attn = p_moe = p_act = p_head = 0.0;
    double all0 = wemm_prof_on() ? wemm_prof_ms() : 0.0;
    for (int t = 0; t < n; t++) {
        if (ids[t] < 0 || ids[t] >= c->vocab_size) {
            cwick_error_set(err, CWICK_ERR_CONTRACT,
                            "token id %d is outside vocabulary %d", ids[t],
                            c->vocab_size);
            free(tp); free(hp); free(wp);
            return -1;
        }
        const float *media = NULL;
        for (int s = 0; s < n_spans; s++) {
            int at = token_base + t - spans[s].token_start;
            if (at >= 0 && at < spans[s].token_count) {
                media = spans[s].rows + (size_t)at * D;
                break;
            }
        }
        if (media) {
            for (int j = 0; j < D; j++)
                m->x[(size_t)t * D + j] =
                    cwick_bf16_to_f32(cwick_f32_to_bf16(media[j]));
        } else {
            const uint16_t *row = m->embed + (size_t)ids[t] * D;
            for (int j = 0; j < D; j++) m->x[(size_t)t * D + j] = wemm_bf(row + j);
        }
    }
    for (int l = 0; l < c->n_layers; l++) {
        const wemm_layer *L = &m->layers[l];
        for (int t = 0; t < n; t++)
            wemm_rms(m->xn + (size_t)t * D, m->x + (size_t)t * D, D,
                     L->in_norm, c->rms_eps);
        if (L->is_linear) wemm_linear(m, l, n, decode);
        else wemm_attention(m, l, n, pos, grid, tp, hp, wp, decode);
        for (int t = 0; t < n; t++)
            for (int j = 0; j < D; j++)
                m->x[(size_t)t * D + j] += m->down[(size_t)t * D + j];
        if (n > 0) wemm_debug_stats("post-mixer", l, m->x + (size_t)(n - 1) * D, D);
        for (int t = 0; t < n; t++)
            wemm_rms(m->xn + (size_t)t * D, m->x + (size_t)t * D, D,
                     L->post_norm, c->rms_eps);
        wemm_moe(m, l, n, decode);
        for (int t = 0; t < n; t++)
            for (int j = 0; j < D; j++)
                m->x[(size_t)t * D + j] += m->down[(size_t)t * D + j];
        if (n > 0) wemm_debug_stats("post-mlp", l, m->x + (size_t)(n - 1) * D, D);
        mm_prefill_progress_layer(pos, n, l + 1, c->n_layers);
    }
    wemm_rms(m->xn, m->x + (size_t)(n - 1) * D, D, m->final_norm, c->rms_eps);
    double t0 = wemm_prof_on() ? wemm_prof_ms() : 0.0;
    int head_ok = 0;
    if (decode && n == 1 && (m->gpu_decode & 4)) {
        void *bb = cwick_metal_bf16_batch_begin();
        if (bb) {
            head_ok = cwick_metal_bf16_batch_add(bb, m->head, m->xn, logits,
                                                 D, c->vocab_size);
            if (!cwick_metal_bf16_batch_end(bb)) head_ok = 0;
        }
    }
    if (!head_ok) cwick_gemv_bf16(logits, D, c->vocab_size, m->xn, m->head);
    if (wemm_prof_on()) {
        p_head = wemm_prof_ms() - t0;
        double total = wemm_prof_ms() - all0;
        CWICK_INFO("wemmprof", "chunk n=%d pos=%lld total %.0f ms — "
                   "gemm %.0f, delta %.0f (conv %.0f prep %.0f rec %.0f), "
                   "attention %.0f, moe %.0f, head %.0f ms", n,
                   (long long)pos, total, p_gemm, p_delta, p_delta_conv,
                   p_delta_prep, p_delta_rec, p_attn, p_moe, p_head);
    }
    free(tp); free(hp); free(wp);
    return 0;
}

static int wemm_forward_impl(wemm_model *m, const int32_t *ids, int n, int64_t pos,
                             const wemm_position_grid *grid,
                             const wemm_embedding_span *spans, int n_spans,
                             int decode, float *logits, cwick_error *err) {
    if (!m || !m->loaded || !logits || !ids || n <= 0 || pos < 0) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT, "invalid WeMM forward arguments");
        return -1;
    }
    if (pos + n > m->cfg.max_seq_len) {
        cwick_error_set(err, CWICK_ERR_STATE,
                        "WeMM context exhausted at position %lld", (long long)pos);
        return -1;
    }
    if (grid) {
        for (int a = 0; a < 3; a++) {
            const int64_t *v = a == 0 ? grid->temporal :
                               a == 1 ? grid->height : grid->width;
            if (!v) continue;
            for (int t = 0; t < n; t++) {
                if (v[t] < 0) {
                    cwick_error_set(err, CWICK_ERR_ARGUMENT,
                                    "negative MRoPE grid position");
                    return -1;
                }
            }
        }
    }
    int done = 0;
    while (done < n) {
        int limit = wemm_model_chunk(m);
        int chunk = n - done > limit ? limit : n - done;
        wemm_position_grid subgrid;
        if (grid) {
            subgrid.temporal = grid->temporal ? grid->temporal + done : NULL;
            subgrid.height = grid->height ? grid->height + done : NULL;
            subgrid.width = grid->width ? grid->width + done : NULL;
        }
        if (wemm_forward_chunk(m, ids + done, chunk, pos + done,
                               grid ? &subgrid : NULL, spans, n_spans, done,
                               decode, logits, err) != 0)
            return -1;
        done += chunk;
    }
    return 0;
}

int wemm_model_forward_grid(wemm_model *m, const int32_t *ids, int n, int64_t pos,
                            const wemm_position_grid *grid, float *logits,
                            cwick_error *err) {
    return wemm_forward_impl(m, ids, n, pos, grid, NULL, 0, 0, logits, err);
}

int wemm_model_forward_media(wemm_model *m, const int32_t *ids, int n,
                             int64_t pos, const wemm_position_grid *grid,
                             const wemm_embedding_span *spans, int n_spans,
                             float *logits, cwick_error *err) {
    if (n_spans < 0 || (n_spans && !spans)) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT, "invalid WeMM embedding spans");
        return -1;
    }
    for (int s = 0; s < n_spans; s++) {
        if (spans[s].token_start < 0 || spans[s].token_count <= 0 ||
            !spans[s].rows) {
            cwick_error_set(err, CWICK_ERR_ARGUMENT,
                            "WeMM embedding span %d [%d,%d] is outside prompt %d",
                            s, spans[s].token_start, spans[s].token_count, n);
            return -1;
        }
    }
    return wemm_forward_impl(m, ids, n, pos, grid, spans, n_spans, 0,
                             logits, err);
}

int wemm_model_forward(wemm_model *m, const int32_t *ids, int n, int64_t pos,
                       float *logits, cwick_error *err) {
    return wemm_forward_impl(m, ids, n, pos, NULL, NULL, 0, 1, logits, err);
}

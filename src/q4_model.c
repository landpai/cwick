/* q4_model.c — loader + forward for the Qwen4-MoE-FP8 checkpoint.
 *
 * See q4.h for the architecture. This file deliberately keeps every tensor
 * in its checkpoint precision: BF16 projections map straight from the shard,
 * FP8 experts keep their 128x128 block scales and are dequantized inside the
 * GEMM/GEMV kernels. Nothing is requantized, pruned, or duplicated in a
 * wider permanent copy.
 */
#include "q4.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "json.h"
#include "log.h"
#include "mem.h"
#include "metrics.h"
#include "util.h"

/* ---- small helpers ------------------------------------------------- */
static int64_t q4_int(json_value *o, const char *k, int64_t d) {
    json_value *v = o ? cwick_json_get(o, k) : NULL;
    return (v && (v->kind == JSON_NUMBER || v->kind == JSON_STRING))
               ? (int64_t)cwick_json_num(v, (double)d) : d;
}
static double q4_num(json_value *o, const char *k, double d) {
    json_value *v = o ? cwick_json_get(o, k) : NULL;
    return (v && (v->kind == JSON_NUMBER || v->kind == JSON_STRING))
               ? cwick_json_num(v, d) : d;
}
static __attribute__((unused)) const char *q4_str(json_value *o, const char *k) {
    json_value *v = o ? cwick_json_get(o, k) : NULL;
    return (v && v->kind == JSON_STRING) ? cwick_json_str(v) : NULL;
}
static __attribute__((unused)) float q4_bf(const uint16_t *p) { return cwick_bf16_to_f32(*p); }
static void *q4_calloc(size_t n, size_t sz) {
    void *p = cwick_xmalloc(n * sz);
    memset(p, 0, n * sz);
    return p;
}

static float *q4_vec_from_bf16(const cwick_st_tensor *t, const char *name,
                               cwick_error *err) {
    (void)name; (void)err;
    if (t->rows * t->cols <= 0) return NULL;
    int64_t n = t->rows * t->cols;
    float *out = (float *)cwick_xmalloc((size_t)n * sizeof(float));
    const uint16_t *src = (const uint16_t *)t->data;
    for (int64_t i = 0; i < n; i++) out[i] = cwick_bf16_to_f32(src[i]);
    return out;
}

/* Bind a dense BF16 matrix [rows][cols] by exact name. */
static int q4_bind_mat(q4_model *m, q4_mat *dst, const char *name,
                       int64_t rows, int64_t cols, cwick_error *err) {
    cwick_st_tensor t;
    memset(&t, 0, sizeof(t));
    if (cwick_safetensors_get(&m->saf, name, &t, err) != CWICK_OK) {
        cwick_error_set(err, CWICK_ERR_IO, "Qwen4: missing tensor %s", name);
        return -1;
    }
    if (t.rows != rows || t.cols != cols || t.dtype != CWICK_ST_BF16) {
        cwick_error_set(err, CWICK_ERR_CONTRACT,
                        "Qwen4 tensor %s is [%lld,%lld] %d, expected "
                        "[%lld,%lld] BF16", name, (long long)t.rows,
                        (long long)t.cols, (int)t.dtype, (long long)rows,
                        (long long)cols);
        return -1;
    }
    dst->w = (const uint16_t *)t.data;
    dst->rows = (int)rows; dst->cols = (int)cols;
    return 0;
}

/* Bind a BF16 vector and widen it to f32 once. */
static int q4_bind_vec(q4_model *m, q4_vec *dst, const char *name,
                       int64_t n, cwick_error *err) {
    cwick_st_tensor t;
    memset(&t, 0, sizeof(t));
    if (cwick_safetensors_get(&m->saf, name, &t, err) != CWICK_OK) {
        cwick_error_set(err, CWICK_ERR_IO, "Qwen4: missing tensor %s", name);
        return -1;
    }
    if (t.rows * t.cols != n || t.dtype != CWICK_ST_BF16) {
        cwick_error_set(err, CWICK_ERR_CONTRACT,
                        "Qwen4 tensor %s has %lld elems type %d, expected %lld BF16",
                        name, (long long)(t.rows * t.cols), (int)t.dtype,
                        (long long)n);
        return -1;
    }
    dst->v = q4_vec_from_bf16(&t, name, err);
    dst->n = (int)n;
    return 0;
}

/* ---- config -------------------------------------------------------- */
static int q4_read_config(q4_model *m, const char *root, cwick_error *err) {
    char path[1200];
    snprintf(path, sizeof(path), "%s/config.json", root);
    char *text = NULL;
    size_t len = 0;
    if (cwick_read_file(path, &text, &len) != 0) {
        cwick_error_set(err, CWICK_ERR_IO, "cannot read %s", path);
        return -1;
    }
    cwick_error jerr; cwick_error_clear(&jerr);
    json_value *root_v = cwick_json_parse(text, len, &jerr);
    free(text);
    if (!root_v) {
        cwick_error_set(err, CWICK_ERR_PARSE, "config.json: %s",
                        cwick_error_message(&jerr));
        return -1;
    }
    json_value *tc = cwick_json_get(root_v, "text_config");
    json_value *o = (tc && tc->kind == JSON_OBJECT) ? tc : root_v;
    q4_config *c = &m->cfg;

    c->dim = (int)q4_int(o, "hidden_size", 2048);
    c->n_layers = (int)q4_int(o, "num_hidden_layers", 40);
    c->vocab = (int)q4_int(o, "vocab_size", 248320);
    c->n_heads = (int)q4_int(o, "num_attention_heads", 16);
    c->n_kv_heads = (int)q4_int(o, "num_key_value_heads", 2);
    c->head_dim = (int)q4_int(o, "head_dim", 256);
    c->max_seq = (int)q4_int(o, "max_position_embeddings", 131072);
    c->lin_k_heads = (int)q4_int(o, "linear_num_key_heads", 16);
    c->lin_v_heads = (int)q4_int(o, "linear_num_value_heads", 32);
    c->lin_k_dim = (int)q4_int(o, "linear_key_head_dim", 128);
    c->lin_v_dim = (int)q4_int(o, "linear_value_head_dim", 128);
    c->conv_kernel = (int)q4_int(o, "linear_conv_kernel_dim", 4);
    c->hc_count = (int)q4_int(o, "hc_count", 4);
    c->hc_lowrank = (int)q4_int(o, "hc_lowrank", 256);
    c->n_experts = (int)q4_int(o, "num_experts", 256);
    c->top_k = (int)q4_int(o, "num_experts_per_tok", 8);
    c->expert_inter = (int)q4_int(o, "moe_intermediate_size", 512);
    c->shared_inter = (int)q4_int(o, "shared_expert_intermediate_size", 512);
    c->rms_eps = (float)q4_num(o, "rms_norm_eps", 1e-6);
    c->l2_eps = 1e-6f;

    json_value *rp = cwick_json_get(o, "rope_parameters");
    c->rope_theta = q4_num(rp ? rp : o, "rope_theta", 1e7);
    double prf = q4_num(rp ? rp : o, "partial_rotary_factor", 0.25);
    c->rotary_dim = (int)((double)c->head_dim * prf);
    if (c->rotary_dim <= 0 || c->rotary_dim > c->head_dim)
        c->rotary_dim = c->head_dim;
    if (c->rotary_dim % 2) c->rotary_dim--;

    json_value *ix = q4_int(o, "indexer_n_heads", 0) ? o : o;
    (void)ix;
    c->index_heads = (int)q4_int(o, "indexer_n_heads", 4);
    c->index_kv_heads = (int)q4_int(o, "indexer_kv_heads", 1);
    c->index_head_dim = (int)q4_int(o, "indexer_head_dim", 128);
    c->index_budget = (int)q4_int(o, "indexer_budget", 2048);
    c->index_compress = (int)q4_int(o, "indexer_compress_ratio", 4);

    /* layer_types: linear_attention vs full_attention */
    json_value *lt = cwick_json_get(o, "layer_types");
    if (lt && lt->kind == JSON_ARRAY) {
        for (int i = 0; i < c->n_layers && i < Q4_MAX_LAYERS; i++) {
            const char *s = cwick_json_str(lt->items[i]);
            c->is_linear[i] = (s && strstr(s, "linear") != NULL);
        }
    } else {
        /* default: every 4th layer full attention */
        for (int i = 0; i < c->n_layers && i < Q4_MAX_LAYERS; i++)
            c->is_linear[i] = ((i + 1) % 4 != 0);
    }
    /* PLE layer index: config lists 1-based ids; the checkpoint's only PLE
     * layer is layer 1 (0-based), i.e. ple_layer_ids == [2]. */
    json_value *pl = cwick_json_get(o, "ple_layer_ids");
    c->ple_layer = -1;
    if (pl && pl->kind == JSON_ARRAY && pl->count > 0) {
        c->ple_layer = (int)q4_int(pl->items[0], "x", 0); /* scalar element */
        /* json numbers in arrays are the item itself; re-read robustly */
        json_value *first = pl->items[0];
        if (first && (first->kind == JSON_NUMBER || first->kind == JSON_STRING))
            c->ple_layer = (int)cwick_json_num(first, 2) - 1;
    }
    if (c->ple_layer < 0) c->ple_layer = 1;
    c->ngram_parts = (int)q4_int(o, "split_ngram_parts", 128);
    if (c->ngram_parts <= 0) c->ngram_parts = 128;

    json_value *mtp = cwick_json_get(o, "mtp");
    c->has_mtp = (mtp && mtp->kind == JSON_OBJECT) ? 1 : 0;

    /* top-level multimodal token ids */
    json_value *tv = root_v;
    c->image_token_id = (int)q4_int(tv, "image_token_id", 248056);
    c->video_token_id = (int)q4_int(tv, "video_token_id", 248057);
    c->vision_start_id = (int)q4_int(tv, "vision_start_token_id", 248053);
    c->vision_end_id = (int)q4_int(tv, "vision_end_token_id", 248054);
    c->eos_id = (int)q4_int(o, "eos_token_id", 248044);

    cwick_json_free(root_v);

    if (c->dim <= 0 || c->n_layers <= 0 || c->n_layers > Q4_MAX_LAYERS ||
        c->vocab <= 0 || c->n_heads <= 0 || c->n_kv_heads <= 0) {
        cwick_error_set(err, CWICK_ERR_CONTRACT,
                        "Qwen4 config has invalid geometry (dim=%d layers=%d "
                        "vocab=%d heads=%d kv=%d)", c->dim, c->n_layers,
                        c->vocab, c->n_heads, c->n_kv_heads);
        return -1;
    }
    if (c->n_experts > Q4_MAX_EXPERTS || c->top_k <= 0 ||
        c->hc_count <= 0 || c->hc_count > Q4_HC_MAX) {
        cwick_error_set(err, CWICK_ERR_CONTRACT,
                        "Qwen4 config has unsupported MoE/HC geometry");
        return -1;
    }
    return 0;
}

/* Build f32 RoPE tables. Partial rotary rotates the first rotary_dim
 * channels with the half-cut convention (channel i pairs with i+half), one
 * distinct inverse frequency per pair. The earlier adjacent-pair layout
 * supplied freq[0],freq[0],freq[1],freq[1]... to a half-cut consumer and
 * therefore scrambled every head except position 0. Text tokens carry the
 * same position in all three mrope components. */
static void q4_build_rope(q4_model *m) {
    const q4_config *c = &m->cfg;
    const int half = c->rotary_dim / 2;
    size_t n = (size_t)c->max_seq * half;
    m->rope_cos = (float *)cwick_xmalloc(n * sizeof(float));
    m->rope_sin = (float *)cwick_xmalloc(n * sizeof(float));
    for (int p = 0; p < c->max_seq; p++) {
        for (int i = 0; i < half; i++) {
            double freq = pow(c->rope_theta, -2.0 * (double)i / (double)c->rotary_dim);
            double ang = (double)p * freq;
            m->rope_cos[(size_t)p * half + i] = (float)cos(ang);
            m->rope_sin[(size_t)p * half + i] = (float)sin(ang);
        }
    }
}

/* ---- weight binding ------------------------------------------------ */
static void q4_bind_expert_windows(q4_layer *L, const q4_config *c);

static int q4_get_fp8(q4_model *m, const char *name, const uint8_t **data,
                      const float **scale, int64_t *ncb, int64_t *shard,
                      int64_t rows, int64_t cols, cwick_error *err) {
    cwick_st_tensor t;
    memset(&t, 0, sizeof(t));
    if (cwick_safetensors_get(&m->saf, name, &t, err) != CWICK_OK ||
        t.dtype != CWICK_ST_F8_E4M3) {
        cwick_error_set(err, CWICK_ERR_IO, "Qwen4: missing FP8 tensor %s", name);
        return -1;
    }
    if (t.rows != rows || t.cols != cols) {
        cwick_error_set(err, CWICK_ERR_CONTRACT,
                        "Qwen4 FP8 %s is [%lld,%lld] expected [%lld,%lld]",
                        name, (long long)t.rows, (long long)t.cols,
                        (long long)rows, (long long)cols);
        return -1;
    }
    *data = (const uint8_t *)t.data;
    *scale = (const float *)t.scale_inv;
    *ncb = t.scale_inv_cols;
    if (shard) *shard = t.shard_index;
    return 0;
}

/* `prefix` is either "model.language_model.layers.N." or "mtp.layers.0.".
 * The MTP drafter's expert block is the same 256xFP8 topology as a trunk
 * layer, so binding it through the same code keeps dtype/scale checks exact. */
static int q4_bind_experts(q4_model *m, q4_layer *L, const char *prefix,
                           cwick_error *err) {
    const q4_config *c = &m->cfg;
    char name[256];
    L->experts = (q4_expert *)q4_calloc((size_t)c->n_experts, sizeof(q4_expert));
    for (int e = 0; e < c->n_experts; e++) {
        q4_expert *x = &L->experts[e];
        snprintf(name, sizeof(name),
                 "%smlp.experts.%d.gate_proj.weight", prefix, e);
        if (q4_get_fp8(m, name, &x->gate, &x->gate_s, &x->ncb,
                       &x->gate_shard,
                       c->expert_inter, c->dim, err)) return -1;
        snprintf(name, sizeof(name),
                 "%smlp.experts.%d.up_proj.weight", prefix, e);
        if (q4_get_fp8(m, name, &x->up, &x->up_s, &x->ncb,
                       &x->up_shard,
                       c->expert_inter, c->dim, err)) return -1;
        snprintf(name, sizeof(name),
                 "%smlp.experts.%d.down_proj.weight", prefix, e);
        if (q4_get_fp8(m, name, &x->down, &x->down_s, &x->down_ncb,
                       &x->down_shard,
                       c->dim, c->expert_inter, err)) return -1;
    }
    q4_bind_expert_windows(L, c);
    return 0;
}

/* Span of a set of same-shape tensors inside one shard, as one Metal buffer.
 * The checkpoint interleaves projections (and sometimes neighbouring layers)
 * inside a shard, so the window is deliberately wider than one projection's
 * tensors; the GPU table uses byte offsets and pays nothing for that.
 *
 * Weights and scales get their own span. They were one span until a residency
 * measurement showed why that is wrong: a checkpoint keeps the FP8 bytes and
 * the block-scale floats in different regions of a shard, so a single min..max
 * over both families covers everything in between. For Qwen4 that summed to
 * 183 GiB of window over a 56 GiB checkpoint -- 3x overlap, a residency set
 * that could never fit the working set, and a per-commit page-table walk the
 * driver charged 45 ms a layer for. */
static int q4_span_window(const uint8_t **wp, const float **sp, int n,
                          size_t wb, size_t sb, q4_expert_window *out) {
    memset(out, 0, sizeof(*out));
    if (n <= 0) return 0;
    uintptr_t wlo = UINTPTR_MAX, whi = 0, slo = UINTPTR_MAX, shi = 0;
    for (int i = 0; i < n; i++) {
        if (wp && wp[i]) {
            uintptr_t a = (uintptr_t)wp[i];
            if (a < wlo) wlo = a;
            if (a + wb > whi) whi = a + wb;
        }
        if (sp && sp[i]) {
            uintptr_t a = (uintptr_t)sp[i];
            if (a < slo) slo = a;
            if (a + sb > shi) shi = a + sb;
        }
    }
    if (whi > wlo) {
        out->w = (const uint8_t *)wlo;
        out->wlen = (size_t)(whi - wlo);
    }
    if (shi > slo) {
        out->s = (const float *)slo;
        out->slen = (size_t)(shi - slo);
    }
    return (out->wlen || out->slen) ? 1 : 0;
}

/* gate and up share a shard (interleaved per expert); down can live in the
 * next shard, so it gets its own window. One window per group keeps every
 * pointer inside a single mmap, which is what a no-copy Metal buffer needs. */
static void q4_bind_expert_windows(q4_layer *L, const q4_config *c) {
    const int n = c->n_experts;
    memset(L->moe_win, 0, sizeof(L->moe_win));
    if (n <= 0 || n > Q4_MAX_EXPERTS) return;
    const q4_expert *x = L->experts;
    const uint8_t *wp[2 * Q4_MAX_EXPERTS];
    const float *sp[2 * Q4_MAX_EXPERTS];
    const size_t wb = (size_t)c->expert_inter * c->dim;
    const size_t sb = (size_t)(c->expert_inter / 128) * (c->dim / 128) *
                      sizeof(float);
    int p = 0;
    for (int e = 0; e < n; e++) {
        if (x[e].gate_shard != x[e].up_shard) return;
        wp[p] = x[e].gate; sp[p++] = x[e].gate_s;
        wp[p] = x[e].up;   sp[p++] = x[e].up_s;
    }
    if (q4_span_window(wp, sp, p, wb, sb, &L->moe_win[0]))
        L->moe_win[1] = L->moe_win[0];
    p = 0;
    for (int e = 0; e < n; e++) {
        wp[p] = x[e].down; sp[p++] = x[e].down_s;
    }
    q4_span_window(wp, sp, p, wb, sb, &L->moe_win[2]);
}

/* Bind the n-gram embedding table. The checkpoint splits ONE logical table
 * into N contiguous row ranges, each [rows][head_dim] FP8. A hashed head row
 * already contains its global head offset, so it may cross a shard boundary;
 * caching shard pointers here is what makes that lookup possible. */
static int q4_bind_ngram(q4_model *m, q4_layer *L, cwick_error *err) {
    char name[256];
    const int hd = L->ngram_head_dim;
    const int parts = m->cfg.ngram_parts;
    cwick_st_tensor t;

    snprintf(name, sizeof(name),
             "model.language_model.layers.%d.ple.ple_embedding."
             "ngram_embedding.shard_0.weight", m->cfg.ple_layer);
    memset(&t, 0, sizeof(t));
    if (cwick_safetensors_get(&m->saf, name, &t, err) != CWICK_OK ||
        t.dtype != CWICK_ST_F8_E4M3) {
        cwick_error_set(err, CWICK_ERR_IO, "Qwen4: missing n-gram shard 0");
        return -1;
    }
    L->ngram_rows = t.rows;
    if ((int)t.cols != hd) {
        cwick_error_set(err, CWICK_ERR_CONTRACT,
                        "Qwen4 n-gram head dim %lld != %d",
                        (long long)t.cols, hd);
        return -1;
    }
    L->ngram_shards = (const uint8_t **)cwick_xmalloc(
        (size_t)parts * sizeof(*L->ngram_shards));
    memset(L->ngram_shards, 0, (size_t)parts * sizeof(*L->ngram_shards));
    for (int i = 0; i < parts; i++) {
        snprintf(name, sizeof(name),
                 "model.language_model.layers.%d.ple.ple_embedding."
                 "ngram_embedding.shard_%d.weight", m->cfg.ple_layer, i);
        memset(&t, 0, sizeof(t));
        if (cwick_safetensors_get(&m->saf, name, &t, err) != CWICK_OK ||
            t.dtype != CWICK_ST_F8_E4M3 || t.rows != L->ngram_rows ||
            (int)t.cols != hd) {
            cwick_error_set(err, CWICK_ERR_IO,
                            "Qwen4: missing or mismatched n-gram shard %d", i);
            return -1;
        }
        L->ngram_shards[i] = (const uint8_t *)t.data;
    }
    snprintf(name, sizeof(name),
             "model.language_model.layers.%d.ple.ple_embedding."
             "ngram_embedding.weight_scale", m->cfg.ple_layer);
    memset(&t, 0, sizeof(t));
    L->ngram_scale = 1.0f;
    if (cwick_safetensors_get(&m->saf, name, &t, NULL) == CWICK_OK && t.data)
        L->ngram_scale = cwick_bf16_to_f32(((const uint16_t *)t.data)[0]);
    return 0;
}

/* Bind one transformer layer from `b` (a tensor-name prefix ending in '.').
 * Trunk layers pass "model.language_model.layers.N."; the MTP drafter passes
 * "mtp.layers.0.". `is_linear` and `has_ple` are explicit because the drafter
 * is a single full-attention layer with no PLE table. */
static int q4_bind_layer_pref(q4_model *m, q4_layer *L, const char *b,
                              int is_linear, int has_ple, cwick_error *err) {
    const q4_config *c = &m->cfg;
    const int D = c->dim, HC = c->hc_count, HDIM = D * HC;
    const int RANK = c->hc_lowrank;
    char name[256];

    L->is_linear = is_linear;

    /* Hyper-connection mixers (per layer, attention + MLP). */
#define BIND_HC(tag, field_norm, field_down, field_up, field_inj)              \
    do {                                                                        \
        snprintf(name, sizeof(name), "%s" tag ".hc_norm.weight", b);            \
        if (q4_bind_vec(m, &L->field_norm, name, HDIM, err)) return -1;          \
        snprintf(name, sizeof(name), "%s" tag ".input_mix_weight_down.weight", b);\
        if (q4_bind_mat(m, &L->field_down, name, RANK, HDIM, err)) return -1;    \
        snprintf(name, sizeof(name), "%s" tag ".input_mix_weight_up.weight", b); \
        if (q4_bind_mat(m, &L->field_up, name, HDIM, RANK, err)) return -1;      \
        snprintf(name, sizeof(name), "%s" tag ".block_inject_weight.weight", b); \
        if (q4_bind_mat(m, &L->field_inj, name, HC, HDIM, err)) return -1;       \
    } while (0)
    BIND_HC("attn_hyper_connection", hc_attn_norm, hc_attn_down,
            hc_attn_up, hc_attn_inj);
    BIND_HC("mlp_hyper_connection", hc_ffn_norm, hc_ffn_down,
            hc_ffn_up, hc_ffn_inj);
#undef BIND_HC

    if (L->is_linear) {
        int kd = c->lin_k_heads * c->lin_k_dim;
        int vd = c->lin_v_heads * c->lin_v_dim;
        int qkv = 2 * kd + vd;
        snprintf(name, sizeof(name), "%slinear_attn.in_proj_qkv.weight", b);
        if (q4_bind_mat(m, &L->lin_qkv, name, qkv, D, err)) return -1;
        snprintf(name, sizeof(name), "%slinear_attn.in_proj_z.weight", b);
        if (q4_bind_mat(m, &L->lin_z, name, vd, D, err)) return -1;
        snprintf(name, sizeof(name), "%slinear_attn.in_proj_a.weight", b);
        if (q4_bind_mat(m, &L->lin_a, name, c->lin_v_heads, D, err)) return -1;
        snprintf(name, sizeof(name), "%slinear_attn.in_proj_b.weight", b);
        if (q4_bind_mat(m, &L->lin_b, name, c->lin_v_heads, D, err)) return -1;
        snprintf(name, sizeof(name), "%slinear_attn.out_proj.weight", b);
        if (q4_bind_mat(m, &L->lin_o, name, D, vd, err)) return -1;
        snprintf(name, sizeof(name), "%slinear_attn.A_log", b);
        if (q4_bind_vec(m, &L->lin_a_log, name, c->lin_v_heads, err)) return -1;
        snprintf(name, sizeof(name), "%slinear_attn.dt_bias", b);
        if (q4_bind_vec(m, &L->lin_dt_bias, name, c->lin_v_heads, err)) return -1;
        snprintf(name, sizeof(name), "%slinear_attn.norm.weight", b);
        if (q4_bind_vec(m, &L->lin_norm, name, c->lin_v_dim, err)) return -1;
        snprintf(name, sizeof(name), "%slinear_attn.conv1d.weight", b);
        if (q4_bind_vec(m, &L->lin_conv, name,
                        (int64_t)c->conv_kernel * qkv, err)) return -1;
    } else {
        int qdim = c->n_heads * c->head_dim;
        int kvdim = c->n_kv_heads * c->head_dim;
        snprintf(name, sizeof(name), "%sself_attn.q_proj.weight", b);
        if (q4_bind_mat(m, &L->attn_q, name, 2 * qdim, D, err)) return -1;
        snprintf(name, sizeof(name), "%sself_attn.k_proj.weight", b);
        if (q4_bind_mat(m, &L->attn_k, name, kvdim, D, err)) return -1;
        snprintf(name, sizeof(name), "%sself_attn.v_proj.weight", b);
        if (q4_bind_mat(m, &L->attn_v, name, kvdim, D, err)) return -1;
        snprintf(name, sizeof(name), "%sself_attn.o_proj.weight", b);
        if (q4_bind_mat(m, &L->attn_o, name, D, qdim, err)) return -1;
        snprintf(name, sizeof(name), "%sself_attn.q_norm.weight", b);
        if (q4_bind_vec(m, &L->attn_q_norm, name, c->head_dim, err)) return -1;
        snprintf(name, sizeof(name), "%sself_attn.k_norm.weight", b);
        if (q4_bind_vec(m, &L->attn_k_norm, name, c->head_dim, err)) return -1;
        int idx_dim = (c->index_heads + c->index_kv_heads) * c->index_head_dim;
        snprintf(name, sizeof(name), "%sself_attn.indexer.index_qk_proj.weight", b);
        if (q4_bind_mat(m, &L->idx_qk, name, idx_dim, D, err)) return -1;
        snprintf(name, sizeof(name), "%sself_attn.indexer.q_layernorm.weight", b);
        if (q4_bind_vec(m, &L->idx_q_norm, name, c->index_head_dim, err)) return -1;
        snprintf(name, sizeof(name), "%sself_attn.indexer.k_layernorm.weight", b);
        if (q4_bind_vec(m, &L->idx_k_norm, name, c->index_head_dim, err)) return -1;
    }

    /* MoE: router + FP8 experts + shared (BF16) */
    snprintf(name, sizeof(name), "%smlp.gate.weight", b);
    /* Router is consumed by cwick_gemv_bf16, which reads raw BF16 bit
     * patterns. Binding it as a widened f32 q4_vec made the GEMV reinterpret
     * decoded floats as BF16 and produced near-uniform routing logits. */
    if (q4_bind_mat(m, &L->router, name, (int64_t)c->n_experts, D, err))
        return -1;
    if (q4_bind_experts(m, L, b, err)) return -1;
    snprintf(name, sizeof(name), "%smlp.shared_expert.gate_proj.weight", b);
    if (q4_bind_mat(m, &L->shared_gate, name, c->shared_inter, D, err)) return -1;
    snprintf(name, sizeof(name), "%smlp.shared_expert.up_proj.weight", b);
    if (q4_bind_mat(m, &L->shared_up, name, c->shared_inter, D, err)) return -1;
    snprintf(name, sizeof(name), "%smlp.shared_expert.down_proj.weight", b);
    if (q4_bind_mat(m, &L->shared_down, name, D, c->shared_inter, err)) return -1;
    snprintf(name, sizeof(name), "%smlp.shared_expert_gate.weight", b);
    if (q4_bind_vec(m, &L->shared_gate_w, name, D, err)) return -1;

    /* PLE on the designated layer */
    if (has_ple) {
        L->has_ple = 1;
        const int ngram = 3;
        const int per = 8;
        L->n_ple_heads = (ngram - 1) * per;
        L->ngram_head_dim = c->dim / L->n_ple_heads;   /* ple_embed_dim = dim */
        snprintf(name, sizeof(name), "%sple.key_proj.weight", b);
        if (q4_bind_mat(m, &L->ple_key, name, HDIM, c->dim, err)) return -1;
        snprintf(name, sizeof(name), "%sple.value_proj.weight", b);
        if (q4_bind_mat(m, &L->ple_value, name, c->dim, c->dim, err)) return -1;
        snprintf(name, sizeof(name), "%sple.norm_key.weight", b);
        if (q4_bind_vec(m, &L->ple_key_norm, name, HDIM, err)) return -1;
        snprintf(name, sizeof(name), "%sple.norm_query.weight", b);
        if (q4_bind_vec(m, &L->ple_query_norm, name, HDIM, err)) return -1;
        snprintf(name, sizeof(name), "%sple.norm_conv.weight", b);
        if (q4_bind_vec(m, &L->ple_conv_norm, name, HDIM, err)) return -1;
        snprintf(name, sizeof(name), "%sple.conv1d.weight", b);
        if (q4_bind_vec(m, &L->ple_conv, name, (int64_t)HDIM * 4, err)) return -1;

        /* Read the I64 hashing constants from the checkpoint. */
        cwick_st_tensor ti;
        memset(&ti, 0, sizeof(ti));
        snprintf(name, sizeof(name),
                 "%sple.ple_embedding.layer_multipliers", b);
        if (cwick_safetensors_get(&m->saf, name, &ti, err) == CWICK_OK) {
            const int64_t *v = (const int64_t *)ti.data;
            for (int i = 0; i < 3 && i < ti.rows * ti.cols; i++)
                L->ple_multipliers[i] = v[i];
        } else {
            L->ple_multipliers[0] = 1000003;
            L->ple_multipliers[1] = 1000033;
            L->ple_multipliers[2] = 1000037;
        }
        snprintf(name, sizeof(name),
                 "%sple.ple_embedding.ngram_heads_vocab_sizes", b);
        if (cwick_safetensors_get(&m->saf, name, &ti, err) == CWICK_OK)
            L->ple_head_vocab = (int64_t *)ti.data;
        snprintf(name, sizeof(name),
                 "%sple.ple_embedding.ngram_heads_offsets", b);
        if (cwick_safetensors_get(&m->saf, name, &ti, err) == CWICK_OK)
            L->ple_head_offset = (int64_t *)ti.data;
        if (q4_bind_ngram(m, L, err)) return -1;
    }
    return 0;
}

static int q4_bind_layer(q4_model *m, q4_layer *L, int l, cwick_error *err) {
    char p[256];
    snprintf(p, sizeof(p), "model.language_model.layers.%d.", l);
    return q4_bind_layer_pref(m, L, p, m->cfg.is_linear[l],
                              l == m->cfg.ple_layer, err);
}

/* ---- optional trained MTP drafter ---------------------------------- */
/* CWICK_Q4_MTP=1 loads the checkpoint's own one-layer MTP head. The tensors
 * are already covered by make_resident (same shard set), so this adds no
 * weight traffic — only a one-layer KV cache and a few BF16 vectors widened
 * once. Gate it so the default binary/checkpoint behaviour is untouched. */
static int q4_bind_mtp(q4_model *m, cwick_error *err) {
    const q4_config *c = &m->cfg;
    struct q4_mtp *mtp = &m->mtp;
    const int D = c->dim, HDIM = D * c->hc_count, RANK = c->hc_lowrank;
    const char *e = getenv("CWICK_Q4_MTP");
    if (!e || !*e || *e == '0') return 0;
    if (!c->has_mtp) {
        CWICK_INFO("q4", "MTP requested but config has no MTP head");
        return 0;
    }
    /* The drafter layer is full-attention with no PLE. */
    if (q4_bind_layer_pref(m, &mtp->layer, "mtp.layers.0.", 0, 0, err)) return -1;
    if (q4_bind_mat(m, &mtp->fc_embedding, "mtp.fc_embedding.weight",
                    D, D, err)) return -1;
    if (q4_bind_mat(m, &mtp->fc_hidden, "mtp.fc_hidden.weight",
                    D, D, err)) return -1;
    if (q4_bind_vec(m, &mtp->pre_fc_norm_embedding,
                    "mtp.pre_fc_norm_embedding.weight", D, err)) return -1;
    if (q4_bind_vec(m, &mtp->pre_fc_norm_hidden,
                    "mtp.pre_fc_norm_hidden.weight", HDIM, err)) return -1;
    if (q4_bind_vec(m, &mtp->head_norm,
                    "mtp.hyper_connection_mixer.hc_norm.weight", HDIM, err))
        return -1;
    if (q4_bind_mat(m, &mtp->head_down,
                    "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
                    RANK, HDIM, err)) return -1;
    if (q4_bind_mat(m, &mtp->head_up,
                    "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
                    HDIM, RANK, err)) return -1;
    size_t kv = (size_t)c->max_seq * c->n_kv_heads * c->head_dim;
    mtp->kcache = (float *)q4_calloc(kv, sizeof(float));
    mtp->vcache = (float *)q4_calloc(kv, sizeof(float));
    mtp->draft_logits = (float *)cwick_xmalloc((size_t)c->vocab * sizeof(float));
    m->mtp_state_out = (float *)cwick_xmalloc((size_t)HDIM * sizeof(float));
    mtp->loaded = 1;
    CWICK_INFO("q4", "MTP drafter loaded: 1 full-attn layer + %d experts, "
               "%.2f GiB own KV cache", c->n_experts,
               cwick_gib((uint64_t)kv * 2 * sizeof(float)));
    return 0;
}

/* ---- open / close -------------------------------------------------- */
/* Allocate the scratch buffers plus the recurrent/KV/PLE state for the
 * single decode slot. */
static int q4_state_init(q4_model *m) {
    const q4_config *c = &m->cfg;
    int qkv = 2 * c->lin_k_heads * c->lin_k_dim +
              c->lin_v_heads * c->lin_v_dim;
    int wide = qkv > c->dim ? qkv : c->dim;
    size_t csz = (size_t)Q4_CHUNK * wide;
    m->x = (float *)cwick_xmalloc((size_t)Q4_CHUNK * c->dim * sizeof(float));
    m->R = (float *)cwick_xmalloc((size_t)Q4_CHUNK * c->dim * c->hc_count * sizeof(float));
    m->mixed = (float *)cwick_xmalloc((size_t)Q4_CHUNK * c->dim * sizeof(float));
    m->blk = (float *)cwick_xmalloc((size_t)Q4_CHUNK * c->dim * sizeof(float));
    m->inj = (float *)cwick_xmalloc((size_t)Q4_CHUNK * c->hc_count * sizeof(float));
    m->xn = (float *)cwick_xmalloc((size_t)Q4_CHUNK * c->dim * c->hc_count * sizeof(float));
    m->scratch_a = (float *)cwick_xmalloc(csz * sizeof(float));
    m->scratch_b = (float *)cwick_xmalloc(csz * sizeof(float));
    m->scratch_c = (float *)cwick_xmalloc(csz * sizeof(float));
    m->logits = (float *)cwick_xmalloc((size_t)c->vocab * sizeof(float));
    /* One softmax row per attention head, sized to the context so the scoring
     * loop never allocates while it runs. 16 heads x 500K tokens is 32 MiB
     * against a 56 GiB checkpoint. */
    m->attn_p_cap = (int64_t)c->max_seq + 1;
    m->attn_p = (float *)cwick_xmalloc((size_t)c->n_heads *
                                       (size_t)m->attn_p_cap * sizeof(float));

    int kd = c->lin_k_heads * c->lin_k_dim;
    int vd = c->lin_v_heads * c->lin_v_dim;
    m->ssm_state = (float **)cwick_xmalloc((size_t)c->n_layers * sizeof(float *));
    m->conv_state = (float **)cwick_xmalloc((size_t)c->n_layers * sizeof(float *));
    m->kcache = (float **)cwick_xmalloc((size_t)c->n_layers * sizeof(float *));
    m->vcache = (float **)cwick_xmalloc((size_t)c->n_layers * sizeof(float *));
    m->idxcache = (float **)cwick_xmalloc((size_t)c->n_layers * sizeof(float *));
    m->idxblk = (float **)cwick_xmalloc((size_t)c->n_layers * sizeof(float *));
    for (int l = 0; l < c->n_layers; l++)
        m->idxcache[l] = m->idxblk[l] = NULL;
    uint64_t state = 0;
    for (int l = 0; l < c->n_layers; l++) {
        if (c->is_linear[l]) {
            size_t ssm = (size_t)c->lin_v_heads * c->lin_v_dim * c->lin_k_dim;
            /* conv_kernel rows, not conv_kernel-1. The CPU path only ever
             * reads and writes the first K-1 of them, so this changes no
             * arithmetic there; the GPU conv kernel rotates the window by
             * writing row K-1 as well, and giving it that row here is what
             * lets the two paths share one state buffer instead of copying
             * 96 KiB per layer per token. The prefix snapshot keeps its
             * K-1-row format (q4_prefix_conv_bytes). */
            size_t conv = (size_t)c->conv_kernel * (2 * kd + vd);
            m->ssm_state[l] = (float *)q4_calloc(ssm, sizeof(float));
            m->conv_state[l] = (float *)q4_calloc(conv, sizeof(float));
            state += (uint64_t)(ssm + conv) * sizeof(float);
        } else {
            size_t kv = (size_t)c->max_seq * c->n_kv_heads * c->head_dim;
            m->kcache[l] = (float *)q4_calloc(kv, sizeof(float));
            m->vcache[l] = (float *)q4_calloc(kv, sizeof(float));
            state += (uint64_t)kv * 2 * sizeof(float);
            /* QSA indexer: raw key per position plus one pooled block key per
             * `index_compress` tokens. Block count rounds up so the partial
             * tail block always has a slot once it completes. */
            int comp = c->index_compress > 0 ? c->index_compress : 4;
            size_t idim = (size_t)(c->index_head_dim > 0 ? c->index_head_dim : 128);
            size_t idx = (size_t)c->max_seq * idim;
            size_t nblk = (size_t)(c->max_seq / comp) + 2;
            m->idxcache[l] = (float *)q4_calloc(idx, sizeof(float));
            m->idxblk[l] = (float *)q4_calloc(nblk * idim, sizeof(float));
            state += (uint64_t)(idx + nblk * idim) * sizeof(float);
        }
    }
    m->ple_prev = (int *)q4_calloc(2, sizeof(int));
    m->ple_prev[0] = c->eos_id;
    m->ple_prev[1] = c->eos_id;
    size_t hist = (size_t)(4 - 1) * 3 * c->dim * c->hc_count;
    m->ple_hist = (float *)q4_calloc(hist, sizeof(float));
    state += (uint64_t)hist * sizeof(float);
    m->state_bytes = state;
    return 0;
}

int q4_model_open(q4_model *m, const char *root, int max_seq, cwick_error *err) {
    memset(m, 0, sizeof(*m));
    if (q4_read_config(m, root, err)) return -1;
    if (max_seq > 0 && max_seq < m->cfg.max_seq) m->cfg.max_seq = max_seq;
    if (m->cfg.max_seq > 262144) m->cfg.max_seq = 262144;

    cwick_status st = cwick_safetensors_open(root, &m->saf, err);
    if (st != CWICK_OK) return -1;
    m->checkpoint_bytes = cwick_safetensors_total_bytes(&m->saf);

    CWICK_INFO("q4", "loading Qwen4-MoE: dim=%d layers=%d vocab=%d "
               "experts=%d top%d hc=%d/%d checkpoint=%.1f GiB",
               m->cfg.dim, m->cfg.n_layers, m->cfg.vocab, m->cfg.n_experts,
               m->cfg.top_k, m->cfg.hc_count, m->cfg.hc_lowrank,
               cwick_gib(m->checkpoint_bytes));

    q4_build_rope(m);

    /* embeddings + final norm + output hyper-connection mixer */
    if (q4_bind_mat(m, &m->embed, "model.language_model.embed_tokens.weight",
                    m->cfg.vocab, m->cfg.dim, err)) return -1;
    if (q4_bind_mat(m, &m->head, "lm_head.weight",
                    m->cfg.vocab, m->cfg.dim, err)) return -1;
    if (q4_bind_vec(m, &m->final_norm,
                    "model.language_model.hyper_connection_mixer.hc_norm.weight",
                    (int64_t)m->cfg.dim * m->cfg.hc_count, err)) return -1;
    if (q4_bind_mat(m, &m->out_hc_down,
                    "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
                    m->cfg.hc_lowrank, (int64_t)m->cfg.dim * m->cfg.hc_count,
                    err)) return -1;
    if (q4_bind_mat(m, &m->out_hc_up,
                    "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
                    (int64_t)m->cfg.dim * m->cfg.hc_count, m->cfg.hc_lowrank,
                    err)) return -1;

    for (int l = 0; l < m->cfg.n_layers; l++)
        if (q4_bind_layer(m, &m->layers[l], l, err)) return -1;
    if (q4_bind_mtp(m, err)) return -1;

    if (q4_state_init(m) != 0) return -1;

    /* The checkpoint is 56 GiB; fault it all in when the machine has room.
     * make_resident uses the same 80% ceiling as the other backends. */
    {
        uint64_t weights = cwick_safetensors_bytes_under(&m->saf, NULL);
        uint64_t host = cwick_host_memory_bytes();
        double frac = CWICK_MEM_DEFAULT_FRACTION;
        uint64_t limit = 0;
        cwick_memory_policy(&frac, &limit);
        uint64_t ceiling = host ? (uint64_t)((double)host * frac) : 0;
        if (limit && (!ceiling || limit < ceiling)) ceiling = limit;
        int want = (weights + m->state_bytes <= ceiling) || ceiling == 0;
        if (want) {
            uint64_t got = cwick_safetensors_make_resident(&m->saf, NULL,
                                                          cwick_memory_noswap());
            if (got) { m->resident = 1; }
        }
    }
    /* Hand the mapped shards to Metal once, so a decode batch can bind an
     * expert's FP8 bytes and block scales as no-copy views into the mapping
     * instead of copying 1 MiB per matrix into a staging buffer. Done after
     * the residency pass: view_of() faults one page per 4 KiB while wrapping,
     * and those pages are already resident here. */
    if (cwick_metal_backend_active()) {
        for (size_t i = 0; i < m->saf.map_count; i++)
            cwick_metal_adopt(m->saf.maps[i], m->saf.map_lens[i]);
    }
    CWICK_INFO("q4", "Qwen4 ready: %.1f GiB weights, %.1f GiB state, "
               "residency=%s", cwick_gib(m->checkpoint_bytes),
               cwick_gib(m->state_bytes), m->resident ? "resident" : "mapped");
    /* Publish residency so /v1/metrics matches what the loader just did.
     * Without this the gauge stays 0 (only ik/h3v set it) and an operator
     * reads an unwired model in metrics while the log says "resident". */
    cwick_metrics_set_model_residency(m->checkpoint_bytes,
                                      m->resident ? m->checkpoint_bytes : 0,
                                      m->checkpoint_bytes + m->state_bytes,
                                      m->resident && cwick_memory_noswap());
    m->loaded = 1;
    return 0;
}

void q4_model_reset(q4_model *m) {
    if (!m || !m->loaded) return;
    const q4_config *c = &m->cfg;
    int kd = c->lin_k_heads * c->lin_k_dim;
    int vd = c->lin_v_heads * c->lin_v_dim;
    for (int l = 0; l < c->n_layers; l++) {
        if (c->is_linear[l]) {
            size_t ssm = (size_t)c->lin_v_heads * c->lin_v_dim * c->lin_k_dim;
            size_t conv = (size_t)c->conv_kernel * (2 * kd + vd);
            memset(m->ssm_state[l], 0, ssm * sizeof(float));
            memset(m->conv_state[l], 0, conv * sizeof(float));
        } else {
            /* KV cache is written at every absolute position; a fresh turn
             * re-prefills from position 0, so stale keys are overwritten. */
        }
    }
    if (m->ple_prev) {
        m->ple_prev[0] = c->eos_id;
        m->ple_prev[1] = c->eos_id;
    }
    if (m->ple_hist) {
        size_t hist = (size_t)(4 - 1) * 3 * c->dim * c->hc_count;
        memset(m->ple_hist, 0, hist * sizeof(float));
    }
}

uint64_t q4_model_state_bytes(const q4_model *m) { return m->state_bytes; }

void q4_model_close(q4_model *m) {
    if (!m->loaded) return;
    for (int l = 0; l < m->cfg.n_layers; l++) {
        free(m->ssm_state[l]); free(m->conv_state[l]);
        free(m->kcache[l]); free(m->vcache[l]);
        free(m->idxcache[l]); free(m->idxblk[l]);
        m->ssm_state[l] = NULL; m->conv_state[l] = NULL;
        m->kcache[l] = NULL; m->vcache[l] = NULL;
        m->idxcache[l] = NULL; m->idxblk[l] = NULL;
    }
    free(m->ssm_state); free(m->conv_state); free(m->kcache); free(m->vcache);
    free(m->idxcache); free(m->idxblk);
    free(m->ple_prev); free(m->ple_hist);
    free(m->x); free(m->R); free(m->mixed); free(m->blk);
    free(m->inj); free(m->xn);
    free(m->scratch_a); free(m->scratch_b); free(m->scratch_c);
    free(m->logits); free(m->attn_p);
    m->ssm_state = m->conv_state = m->kcache = m->vcache = NULL;
    m->idxcache = m->idxblk = NULL;
    m->ple_prev = NULL; m->ple_hist = NULL;
    m->x = m->R = m->mixed = m->blk = NULL;
    m->inj = m->xn = NULL;
    m->scratch_a = m->scratch_b = m->scratch_c = NULL;
    m->logits = NULL; m->attn_p = NULL; m->attn_p_cap = 0;
    free(m->rope_cos); free(m->rope_sin);
    /* Free widened f32 vectors. */
    for (int l = 0; l < m->cfg.n_layers; l++) {
        q4_layer *L = &m->layers[l];
        q4_vec *vs[] = {&L->hc_attn_norm, &L->hc_ffn_norm, &L->lin_a_log,
                        &L->lin_dt_bias, &L->lin_norm, &L->lin_conv,
                        &L->attn_q_norm, &L->attn_k_norm, &L->idx_q_norm,
                        &L->idx_k_norm, &L->shared_gate_w,
                        &L->ple_key_norm, &L->ple_query_norm,
                        &L->ple_conv_norm, &L->ple_conv};
        for (size_t i = 0; i < sizeof(vs) / sizeof(vs[0]); i++) {
            free(vs[i]->v); vs[i]->v = NULL;
        }
        free((void *)L->ngram_shards); L->ngram_shards = NULL;
        free(L->experts); L->experts = NULL;
    }
    q4_vec *gv[] = {&m->final_norm};
    for (size_t i = 0; i < sizeof(gv) / sizeof(gv[0]); i++) {
        free(gv[i]->v); gv[i]->v = NULL;
    }
    if (m->mtp.loaded) {
        q4_layer *L = &m->mtp.layer;
        q4_vec *vs[] = {&L->hc_attn_norm, &L->hc_ffn_norm,
                        &L->attn_q_norm, &L->attn_k_norm,
                        &L->idx_q_norm, &L->idx_k_norm, &L->shared_gate_w,
                        &m->mtp.pre_fc_norm_embedding, &m->mtp.pre_fc_norm_hidden,
                        &m->mtp.head_norm};
        for (size_t i = 0; i < sizeof(vs) / sizeof(vs[0]); i++) {
            free(vs[i]->v); vs[i]->v = NULL;
        }
        free(L->experts); L->experts = NULL;
        free(m->mtp.kcache); free(m->mtp.vcache); free(m->mtp.draft_logits);
        free(m->mtp_state_out); m->mtp_state_out = NULL;
        m->mtp.loaded = 0;
    }
    cwick_safetensors_close(&m->saf);
    m->loaded = 0;
}

/* ---- spec fill ----------------------------------------------------- */
cwick_status q4_spec_fill(void *root, void *cfg, const char *dir,
                          cwick_model_spec *spec, cwick_error *err) {
    (void)root; (void)dir; (void)err;
    json_value *o = (json_value *)cfg;
    memset(spec, 0, sizeof(*spec));
    snprintf(spec->model_type, sizeof(spec->model_type), "qwen4_moe");
    snprintf(spec->dtype, sizeof(spec->dtype), "bfloat16");
    spec->quant = CWICK_QUANT_FP8_E4M3;   /* routed experts are FP8 on disk */

    spec->hidden_size = q4_int(o, "hidden_size", 2048);
    spec->num_hidden_layers = q4_int(o, "num_hidden_layers", 40);
    spec->vocab_size = q4_int(o, "vocab_size", 248320);
    spec->max_position_embeddings = q4_int(o, "max_position_embeddings", 131072);
    spec->num_attention_heads = q4_int(o, "num_attention_heads", 16);
    spec->num_key_value_heads = q4_int(o, "num_key_value_heads", 2);
    spec->head_dim = (int)q4_int(o, "head_dim", 256);
    spec->qk_head_dim = spec->head_dim;
    spec->value_head_dim = spec->head_dim;
    spec->kv_lora_rank = 0;              /* plain GQA cache */
    spec->intermediate_size = q4_int(o, "shared_expert_intermediate_size", 512);
    spec->moe_intermediate_size = q4_int(o, "moe_intermediate_size", 512);
    spec->num_experts = q4_int(o, "num_experts", 256);
    spec->num_experts_per_token = q4_int(o, "num_experts_per_tok", 8);
    spec->num_shared_experts = 1;
    spec->act_silu = true;
    spec->norm_topk_prob = (bool)q4_int(o, "norm_topk_prob", 0);

    json_value *rp = cwick_json_get(o, "rope_parameters");
    double prf = q4_num(rp ? rp : o, "partial_rotary_factor", 0.25);
    int rot = (int)((double)spec->head_dim * prf);
    if (rot <= 0 || rot > spec->head_dim) rot = (int)spec->head_dim;
    if (rot % 2) rot--;
    spec->qk_rope_head_dim = rot;
    spec->qk_nope_head_dim = spec->head_dim - rot;
    spec->rms_norm_eps_f = (float)q4_num(o, "rms_norm_eps", 1e-6);
    spec->rms_norm_eps = (int64_t)spec->rms_norm_eps_f;

    /* layer schedule */
    spec->layers = cwick_xmalloc((size_t)spec->num_hidden_layers *
                                 sizeof(cwick_layer_kind));
    spec->mlp_dense = cwick_xmalloc((size_t)spec->num_hidden_layers * sizeof(bool));
    json_value *lt = cwick_json_get(o, "layer_types");
    int64_t lin = 0;
    for (int64_t i = 0; i < spec->num_hidden_layers; i++) {
        bool is_lin = false;
        if (lt && lt->kind == JSON_ARRAY && (int64_t)lt->count == spec->num_hidden_layers) {
            const char *s = cwick_json_str(cwick_json_array_at(lt, i));
            is_lin = s && strstr(s, "linear") != NULL;
        } else {
            is_lin = ((i + 1) % 4) != 0;
        }
        spec->layers[i] = is_lin ? CWICK_LAYER_KDA : CWICK_LAYER_MLA;
        spec->mlp_dense[i] = false;      /* every layer has a sparse MoE block */
        if (is_lin) lin++;
    }
    spec->kda_layers = lin;
    spec->mla_layers = spec->num_hidden_layers - lin;
    spec->dsa_layers = 0;
    spec->n_sparse_layers = spec->num_hidden_layers;
    spec->n_dense_layers = 0;
    spec->first_k_dense_replace = 0;

    /* Hyper-connection geometry (the spine can report it in metrics). */
    spec->hc_mult = q4_int(o, "hc_count", 4);
    spec->hc_eps = spec->rms_norm_eps_f;
    spec->mhc = spec->hc_mult > 1;

    /* EOS: config, then 248046 (<|im_end|>) closes the chat turn. */
    json_value *eos = cwick_json_get(o, "eos_token_id");
    int64_t eos_id = 248044;
    if (eos && eos->kind == JSON_NUMBER) eos_id = (int64_t)cwick_json_num(eos, 248044);
    else if (eos && eos->kind == JSON_ARRAY && eos->count > 0)
        eos_id = (int64_t)cwick_json_num(eos->items[0], 248044);
    spec->eos_token_id = eos_id;
    spec->bos_token_id = eos_id;
    spec->pad_token_id = eos_id;
    spec->n_eos = 0;
    spec->eos_ids[spec->n_eos++] = eos_id;
    spec->eos_ids[spec->n_eos++] = 248046;
    return CWICK_OK;
}

/* The forward implementation lives in q4_forward.c, included by the build. */

/* ------------------------------------------------------------------ */
/* Prefix snapshots.                                                    */
/* The live recurrent state (GDN ssm + depthwise conv) is f32 and the KV
 * cache is f32; both are copied verbatim. goal.md forbids precision
 * reduction, so unlike the bf16-narrowed Qwen3.5 snapshot these rows stay
 * f32. The PLE n-gram ring and conv history are part of the state too:
 * omitting them would change the next token whenever a PLE layer is
 * active. Layout: [per-linear-layer ssm][conv] then, for every full layer,
 * [K][V] rows and the raw QSA indexer keys for `pos` rows, then the PLE ring
 * (2 ints) and conv history. The pooled block keys are derived from the raw
 * keys on restore, so they are not stored.                              */
static size_t q4_prefix_ssm_bytes(const q4_config *c) {
    return (size_t)c->lin_v_heads * c->lin_v_dim * c->lin_k_dim * sizeof(float);
}
static size_t q4_prefix_conv_bytes(const q4_config *c) {
    int kd = c->lin_k_heads * c->lin_k_dim;
    int vd = c->lin_v_heads * c->lin_v_dim;
    return (size_t)(c->conv_kernel - 1) * (2 * kd + vd) * sizeof(float);
}
static size_t q4_prefix_kv_row(const q4_config *c) {
    return (size_t)c->n_kv_heads * c->head_dim * sizeof(float);
}
static size_t q4_prefix_idx_row(const q4_config *c) {
    int idim = c->index_head_dim > 0 ? c->index_head_dim : 128;
    return (size_t)idim * sizeof(float);
}
static size_t q4_prefix_ple_bytes(const q4_config *c) {
    return 2 * sizeof(int) +
           (size_t)(4 - 1) * 3 * c->dim * c->hc_count * sizeof(float);
}

size_t q4_prefix_bytes(const q4_model *m, int64_t pos) {
    const q4_config *c = &m->cfg;
    if (pos < 0) pos = 0;
    if (pos > c->max_seq) pos = c->max_seq;
    size_t n = 0;
    for (int l = 0; l < c->n_layers; l++)
        n += c->is_linear[l]
                 ? (q4_prefix_ssm_bytes(c) + q4_prefix_conv_bytes(c))
                 : (size_t)pos * (2 * q4_prefix_kv_row(c) + q4_prefix_idx_row(c));
    return n + q4_prefix_ple_bytes(c);
}

int q4_prefix_pack(const q4_model *m, int64_t pos, void *buf, size_t cap) {
    if (!m || !m->loaded || !buf || pos < 0) return -1;
    const q4_config *c = &m->cfg;
    if (pos > c->max_seq || cap < q4_prefix_bytes(m, pos)) return -1;
    uint8_t *o = (uint8_t *)buf;
    const size_t ssm = q4_prefix_ssm_bytes(c), conv = q4_prefix_conv_bytes(c);
    const size_t row = q4_prefix_kv_row(c);
    const size_t irow = q4_prefix_idx_row(c);
    /* Two passes, grouped by layer kind, because that is the layout
     * q4_prefix_bytes(q4_prefix_apply) work in: every recurrent layer's state
     * first, then every full-attention layer's rows, then PLE. The layer
     * pattern is not contiguous (a full layer sits every fourth position), so
     * writing the same thing in layer order would interleave the two regions
     * and hand apply the wrong bytes for everything after the first full
     * layer -- which reads as a snapshot that restores and then answers
     * nonsense rather than as a layout bug. */
    for (int l = 0; l < c->n_layers; l++) {
        if (!c->is_linear[l]) continue;
        memcpy(o, m->ssm_state[l], ssm); o += ssm;
        memcpy(o, m->conv_state[l], conv); o += conv;
    }
    for (int l = 0; l < c->n_layers; l++) {
        if (c->is_linear[l]) continue;
        memcpy(o, m->kcache[l], (size_t)pos * row); o += (size_t)pos * row;
        memcpy(o, m->vcache[l], (size_t)pos * row); o += (size_t)pos * row;
        memcpy(o, m->idxcache[l], (size_t)pos * irow); o += (size_t)pos * irow;
    }
    memcpy(o, m->ple_prev, 2 * sizeof(int)); o += 2 * sizeof(int);
    memcpy(o, m->ple_hist, q4_prefix_ple_bytes(c) - 2 * sizeof(int));
    return 0;
}

int q4_prefix_apply(q4_model *m, const void *buf, size_t len, int64_t want,
                    int64_t *pos_out) {
    if (!m || !m->loaded || !buf || !pos_out) return -1;
    const q4_config *c = &m->cfg;
    const size_t ssm = q4_prefix_ssm_bytes(c), conv = q4_prefix_conv_bytes(c);
    const size_t row = q4_prefix_kv_row(c), ple = q4_prefix_ple_bytes(c);
    const size_t irow = q4_prefix_idx_row(c);
    /* pack layout: [recurrence][KV+index rows for every full layer][PLE].
     * bytes(0) = recurrence + PLE, so the KV region starts at fixed - ple. */
    const size_t fixed = q4_prefix_bytes(m, 0);
    const size_t kv_base = fixed - ple;
    (void)kv_base;
    int n_full = 0;
    for (int l = 0; l < c->n_layers; l++) if (!c->is_linear[l]) n_full++;
    const size_t stride = (2 * row + irow) * (size_t)(n_full > 0 ? n_full : 1);
    if (len < fixed || (len - fixed) % stride != 0) return -1;
    int64_t have = (int64_t)((len - fixed) / stride);
    if (have <= 0 || have > c->max_seq) return -1;
    int64_t pos = have;
    if (want > 0 && want < pos) pos = want;
    const uint8_t *i = (const uint8_t *)buf;
    for (int l = 0; l < c->n_layers; l++) {
        if (c->is_linear[l]) {
            memcpy(m->ssm_state[l], i, ssm); i += ssm;
            memcpy(m->conv_state[l], i, conv); i += conv;
        }
    }
    /* Non-linear layers: the blob strides by `have` rows per cache, while
     * only `pos` rows are written (a truncated replay). */
    for (int l = 0; l < c->n_layers; l++) {
        if (c->is_linear[l]) continue;
        memcpy(m->kcache[l], i, (size_t)pos * row); i += (size_t)have * row;
        memcpy(m->vcache[l], i, (size_t)pos * row); i += (size_t)have * row;
        memcpy(m->idxcache[l], i, (size_t)pos * irow); i += (size_t)have * irow;
        int comp = c->index_compress > 0 ? c->index_compress : 4;
        for (int64_t b = 0; b < pos / comp; b++)
            q4_idx_block_build(m, &m->layers[l], l, b);
    }
    memcpy(m->ple_prev, i, 2 * sizeof(int)); i += 2 * sizeof(int);
    memcpy(m->ple_hist, i, ple - 2 * sizeof(int));
    *pos_out = pos;
    return 0;
}

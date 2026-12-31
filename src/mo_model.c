/* mo_model.c — MiniMind-O Thinker: loader and text(+image) forward pass. */
#include "mo.h"

#include <math.h>
#include <stdio.h>

#include <Accelerate/Accelerate.h>
#include <pthread.h>
#if defined(__APPLE__)
#include <pthread/qos.h>
#include <sys/sysctl.h>
#endif
#include <stdlib.h>
#include <string.h>

#include "json.h"
#include "log.h"
#include "metrics.h"
#include "mm.h"
#include "util.h"

static int64_t j_int(json_value *v, const char *k, int64_t d) {
    return cwick_json_int(cwick_json_get(v, k), d);
}
static double j_num(json_value *v, const char *k, double d) {
    return cwick_json_num(cwick_json_get(v, k), d);
}
static const char *j_str(json_value *v, const char *k) {
    return cwick_json_str(cwick_json_get(v, k));
}

static uint64_t g_pf_proj, g_pf_attn, g_pf_moe;
static int g_pf_batch_ok, g_pf_batch_fail, g_pf_active;
static uint64_t g_pf_gather, g_pf_gu, g_pf_silu, g_pf_down, g_pf_scat;
static void mo_pool_start(void);
static void mo_pool_stop(void);

cwick_status mo_spec_fill(void *rootv, void *cfgv, const char *dir,
                          cwick_model_spec *spec, cwick_error *err) {
    json_value *root = (json_value *)rootv;
    json_value *cfg = (json_value *)cfgv;
    (void)dir;
    if (!root || !cfg || !spec) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT, "minimind: bad config");
        return CWICK_ERR_ARGUMENT;
    }
    memset(spec, 0, sizeof(*spec));
    snprintf(spec->model_type, sizeof(spec->model_type), "%s",
             j_str(root, "model_type") ? j_str(root, "model_type") : "minimind-o");
    snprintf(spec->dtype, sizeof(spec->dtype), "bfloat16");
    spec->quant = CWICK_QUANT_BF16;
    spec->hidden_size = j_int(cfg, "hidden_size", 768);
    spec->intermediate_size = j_int(cfg, "intermediate_size", 2432);
    spec->num_hidden_layers = j_int(cfg, "num_hidden_layers", 8);
    spec->vocab_size = j_int(cfg, "vocab_size", 6400);
    spec->max_position_embeddings = j_int(cfg, "max_position_embeddings", 32768);
    spec->num_attention_heads = j_int(cfg, "num_attention_heads", 8);
    spec->num_key_value_heads = j_int(cfg, "num_key_value_heads", 4);
    spec->head_dim = j_int(cfg, "head_dim",
                           spec->num_attention_heads
                               ? spec->hidden_size / spec->num_attention_heads
                               : 96);
    spec->qk_head_dim = spec->head_dim;
    spec->value_head_dim = spec->head_dim;
    spec->rms_norm_eps_f = (float)j_num(cfg, "rms_norm_eps", 1e-6);
    spec->rms_norm_eps = (int64_t)spec->rms_norm_eps_f;
    spec->num_experts = j_int(cfg, "num_experts", 4);
    spec->num_experts_per_token = j_int(cfg, "num_experts_per_tok", 1);
    spec->moe_intermediate_size = j_int(cfg, "moe_intermediate_size",
                                        spec->intermediate_size);
    spec->norm_topk_prob = true;
    spec->act_silu = true;
    spec->bos_token_id = j_int(cfg, "bos_token_id", 1);
    spec->eos_token_id = j_int(cfg, "eos_token_id", 2);
    spec->pad_token_id = spec->eos_token_id;
    spec->eos_ids[0] = 2;      /* <|im_end|> */
    spec->eos_ids[1] = 0;      /* <|endoftext|> */
    spec->n_eos = 2;
    spec->n_dense_layers = 0;
    spec->n_sparse_layers = spec->num_hidden_layers;
    spec->vision_layers = 12;
    spec->vision_hidden = 768;
    spec->vision_inter = 3072;
    spec->vision_heads = 12;
    spec->vision_patch_size = 32;
    spec->vision_image_size = 256;
    spec->vision_image_token_id = j_int(cfg, "image_ids", 12);
    return CWICK_OK;
}

static const void *mo_tensor(mo_model *m, cwick_safetensors *saf,
                             const char *name, int64_t *rows, int64_t *cols,
                             cwick_error *err) {
    (void)m;
    cwick_st_tensor t;
    cwick_status st = cwick_safetensors_get(saf, name, &t, err);
    if (st != CWICK_OK) return NULL;
    if (rows) *rows = t.rows;
    if (cols) *cols = t.cols;
    return t.data;
}

static float *mo_f32(mo_model *m, cwick_safetensors *saf, const char *name,
                     int64_t n, cwick_error *err) {
    (void)m;
    cwick_st_tensor t;
    cwick_status st = cwick_safetensors_get(saf, name, &t, err);
    if (st != CWICK_OK) return NULL;
    int64_t count = t.rows > 0 && t.cols > 0 ? t.rows * t.cols : t.rows;
    if (count < 0) count = n;
    if (n > 0 && count != n) {
        cwick_error_set(err, CWICK_ERR_CONTRACT,
                        "minimind: %s has %lld values, expected %lld", name,
                        (long long)count, (long long)n);
        return NULL;
    }
    float *out = (float *)cwick_xmalloc((size_t)(count > 0 ? count : 1) * sizeof(float));
    if (t.dtype == CWICK_ST_F32) {
        memcpy(out, t.data, (size_t)count * sizeof(float));
    } else if (t.dtype == CWICK_ST_BF16) {
        const uint16_t *p = (const uint16_t *)t.data;
        for (int64_t i = 0; i < count; i++) out[i] = cwick_bf16_to_f32(p[i]);
    } else {
        free(out);
        cwick_error_set(err, CWICK_ERR_CONTRACT,
                        "minimind: %s has unsupported dtype", name);
        return NULL;
    }
    return out;
}

static void mo_rope_init(mo_model *m) {
    const int hd = m->c.hd, half = hd / 2;
    size_t n = (size_t)m->capacity * (size_t)half;
    m->rope_cos = (float *)cwick_xmalloc(n * sizeof(float));
    m->rope_sin = (float *)cwick_xmalloc(n * sizeof(float));
    for (int64_t t = 0; t < m->capacity; t++) {
        for (int i = 0; i < half; i++) {
            double ang = (double)t *
                         pow(m->c.rope_theta, -(double)(2 * i) / (double)hd);
            m->rope_cos[t * half + i] = (float)cos(ang);
            m->rope_sin[t * half + i] = (float)sin(ang);
        }
    }
}

int mo_model_open(mo_model *m, const char *root, int64_t capacity,
                  cwick_error *err) {
    memset(m, 0, sizeof(*m));
    char cfgp[1152];
    if (snprintf(cfgp, sizeof(cfgp), "%s/config.json", root) >= (int)sizeof(cfgp)) {
        cwick_error_set(err, CWICK_ERR_IO, "minimind: path too long");
        return -1;
    }
    char *text = NULL;
    size_t len = 0;
    if (cwick_read_file(cfgp, &text, &len) != 0) {
        cwick_error_set(err, CWICK_ERR_IO, "minimind: cannot read %s", cfgp);
        return -1;
    }
    cwick_error je;
    cwick_error_clear(&je);
    json_value *cfg = cwick_json_parse(text, len, &je);
    free(text);
    if (!cfg) {
        cwick_error_set(err, CWICK_ERR_PARSE, "minimind: config.json is not JSON");
        return -1;
    }
    mo_cfg *c = &m->c;
    c->H = (int)j_int(cfg, "hidden_size", 768);
    c->L = (int)j_int(cfg, "num_hidden_layers", 8);
    c->n_heads = (int)j_int(cfg, "num_attention_heads", 8);
    c->n_kv = (int)j_int(cfg, "num_key_value_heads", 4);
    c->hd = (int)j_int(cfg, "head_dim", c->H / c->n_heads);
    c->inter = (int)j_int(cfg, "moe_intermediate_size",
                          j_int(cfg, "intermediate_size", 2432));
    c->vocab = (int)j_int(cfg, "vocab_size", 6400);
    c->experts = (int)j_int(cfg, "num_experts", 4);
    c->topk = (int)j_int(cfg, "num_experts_per_tok", 1);
    c->max_seq = (int)j_int(cfg, "max_position_embeddings", 32768);
    c->image_tokens = (int)j_int(cfg, "image_token_len", 64);
    c->image_token_id = (int)j_int(cfg, "image_ids", 12);
    c->eps = (float)j_num(cfg, "rms_norm_eps", 1e-6);
    c->rope_theta = j_num(cfg, "rope_theta", 1e6);
    c->vH = (int)j_int(cfg, "image_hidden_size", 768);
    c->vL = 12;
    c->vHeads = 12;
    c->vInter = 3072;
    c->vPatch = 32;
    c->vImage = 256;
    c->v_eps = 1e-5f;
    cwick_json_free(cfg);
    if (c->L <= 0 || c->L > MO_MAX_LAYERS || c->experts <= 0 ||
        c->experts > MO_MAX_EXPERTS || c->hd <= 0 || c->n_heads <= 0 ||
        c->n_kv <= 0 || c->H != c->n_heads * c->hd) {
        cwick_error_set(err, CWICK_ERR_CONTRACT, "minimind: bad geometry");
        return -1;
    }
    if (capacity <= 0 || capacity > c->max_seq) capacity = c->max_seq;
    m->capacity = capacity;

    if (cwick_safetensors_open(root, &m->saf, err) != CWICK_OK) {
        { CWICK_INFO("minimind","load failed at line %d: %s",__LINE__,cwick_error_message(err)); mo_model_close(m); }
        return -1;
    }
    /* The vision tower is a sibling checkpoint, referenced from config.json
     * when present and otherwise looked up next to the text model. */
    char vroot[1152];
    if (snprintf(vroot, sizeof(vroot), "%s/../siglip2-base-p32-256-ve", root) >=
        (int)sizeof(vroot)) {
        cwick_error_set(err, CWICK_ERR_IO, "minimind: vision path too long");
        { CWICK_INFO("minimind","load failed at line %d: %s",__LINE__,cwick_error_message(err)); mo_model_close(m); }
        return -1;
    }
    if (cwick_safetensors_open(vroot, &m->vsaf, err) != CWICK_OK) {
        CWICK_INFO("minimind", "vision tower not found at %s; text-only mode", vroot);
        cwick_error_clear(err);
        memset(&m->vsaf, 0, sizeof(m->vsaf));
    }

    m->embed = (const uint16_t *)mo_tensor(m, &m->saf, "model.embed_tokens.weight",
                                           NULL, NULL, err);
    m->head = (const uint16_t *)mo_tensor(m, &m->saf, "lm_head.weight",
                                          NULL, NULL, err);
    m->final_norm = mo_f32(m, &m->saf, "model.norm.weight", c->H, err);
    if (!m->embed || !m->head || !m->final_norm) {
        { CWICK_INFO("minimind","load failed at line %d: %s",__LINE__,cwick_error_message(err)); mo_model_close(m); }
        return -1;
    }
    for (int l = 0; l < c->L; l++) {
        mo_layer *L = &m->layers[l];
        const char *p = "model.layers.%d.";
        char name[192];
#define LN(field, fmt, ...) \
        snprintf(name, sizeof(name), fmt, __VA_ARGS__); \
        L->field = (const uint16_t *)mo_tensor(m, &m->saf, name, NULL, NULL, err); \
        if (!L->field) { cwick_error_set(err, CWICK_ERR_CONTRACT, \
                          "minimind: missing %s", name); { CWICK_INFO("minimind","load failed at line %d: %s",__LINE__,cwick_error_message(err)); mo_model_close(m); } return -1; }
        snprintf(name, sizeof(name), "model.layers.%d.self_attn.q_proj.weight", l);
        L->wq = (const uint16_t *)mo_tensor(m, &m->saf, name, NULL, NULL, err);
        snprintf(name, sizeof(name), "model.layers.%d.self_attn.k_proj.weight", l);
        L->wk = (const uint16_t *)mo_tensor(m, &m->saf, name, NULL, NULL, err);
        snprintf(name, sizeof(name), "model.layers.%d.self_attn.v_proj.weight", l);
        L->wv = (const uint16_t *)mo_tensor(m, &m->saf, name, NULL, NULL, err);
        snprintf(name, sizeof(name), "model.layers.%d.self_attn.o_proj.weight", l);
        L->wo = (const uint16_t *)mo_tensor(m, &m->saf, name, NULL, NULL, err);
        snprintf(name, sizeof(name), "model.layers.%d.mlp.gate.weight", l);
        L->router = (const uint16_t *)mo_tensor(m, &m->saf, name, NULL, NULL, err);
        L->router_f32 = mo_f32(m, &m->saf, name, (int64_t)c->experts * c->H, err);
        for (int e = 0; e < c->experts; e++) {
            snprintf(name, sizeof(name),
                     "model.layers.%d.mlp.experts.%d.gate_proj.weight", l, e);
            L->eg[e] = (const uint16_t *)mo_tensor(m, &m->saf, name, NULL, NULL, err);
            snprintf(name, sizeof(name),
                     "model.layers.%d.mlp.experts.%d.up_proj.weight", l, e);
            L->eu[e] = (const uint16_t *)mo_tensor(m, &m->saf, name, NULL, NULL, err);
            snprintf(name, sizeof(name),
                     "model.layers.%d.mlp.experts.%d.down_proj.weight", l, e);
            L->ed[e] = (const uint16_t *)mo_tensor(m, &m->saf, name, NULL, NULL, err);
            if (!L->eg[e] || !L->eu[e] || !L->ed[e]) {
                cwick_error_set(err, CWICK_ERR_CONTRACT,
                                "minimind: layer %d expert %d incomplete", l, e);
                { CWICK_INFO("minimind","load failed at line %d: %s",__LINE__,cwick_error_message(err)); mo_model_close(m); }
                return -1;
            }
        }
        snprintf(name, sizeof(name), "model.layers.%d.self_attn.q_proj.weight", l);
        L->fq = mo_f32(m, &m->saf, name, (int64_t)(c->n_heads * c->hd) * c->H, err);
        snprintf(name, sizeof(name), "model.layers.%d.self_attn.k_proj.weight", l);
        L->fk = mo_f32(m, &m->saf, name, (int64_t)(c->n_kv * c->hd) * c->H, err);
        snprintf(name, sizeof(name), "model.layers.%d.self_attn.v_proj.weight", l);
        L->fv = mo_f32(m, &m->saf, name, (int64_t)(c->n_kv * c->hd) * c->H, err);
        snprintf(name, sizeof(name), "model.layers.%d.self_attn.o_proj.weight", l);
        L->fo = mo_f32(m, &m->saf, name, (int64_t)c->H * (c->n_heads * c->hd), err);
        for (int e = 0; e < c->experts; e++) {
            snprintf(name, sizeof(name),
                     "model.layers.%d.mlp.experts.%d.down_proj.weight", l, e);
            L->fed[e] = mo_f32(m, &m->saf, name,
                               (int64_t)c->H * c->inter, err);
            if (!L->fed[e]) {
                cwick_error_set(err, CWICK_ERR_CONTRACT,
                                "minimind: layer %d down f32 incomplete", l);
                mo_model_close(m);
                return -1;
            }
        }
        snprintf(name, sizeof(name), "model.layers.%d.self_attn.q_norm.weight", l);
        L->q_norm = mo_f32(m, &m->saf, name, c->hd, err);
        snprintf(name, sizeof(name), "model.layers.%d.self_attn.k_norm.weight", l);
        L->k_norm = mo_f32(m, &m->saf, name, c->hd, err);
        snprintf(name, sizeof(name), "model.layers.%d.input_layernorm.weight", l);
        L->in_norm = mo_f32(m, &m->saf, name, c->H, err);
        snprintf(name, sizeof(name), "model.layers.%d.post_attention_layernorm.weight", l);
        L->post_norm = mo_f32(m, &m->saf, name, c->H, err);
        if (!L->wq || !L->wk || !L->wv || !L->wo || !L->router ||
            !L->router_f32 || !L->fq || !L->fk || !L->fv || !L->fo ||
            !L->q_norm || !L->k_norm || !L->in_norm || !L->post_norm) {
            { CWICK_INFO("minimind","load failed at line %d: %s",__LINE__,cwick_error_message(err)); mo_model_close(m); }
            return -1;
        }
#undef LN
        (void)p;
    }

    /* ---- vision tower ---- */
    if (m->vsaf.tensor_count > 0) {
        m->vpatch_w = (const uint16_t *)mo_tensor(m, &m->vsaf,
            "vision_model.embeddings.patch_embedding.weight", NULL, NULL, err);
        m->vpos_w = (const uint16_t *)mo_tensor(m, &m->vsaf,
            "vision_model.embeddings.position_embedding.weight", NULL, NULL, err);
        m->vpatch_b = mo_f32(m, &m->vsaf,
            "vision_model.embeddings.patch_embedding.bias", c->vH, err);
        m->v_post_w = mo_f32(m, &m->vsaf, "vision_model.post_layernorm.weight", c->vH, err);
        m->v_post_b = mo_f32(m, &m->vsaf, "vision_model.post_layernorm.bias", c->vH, err);
        m->proj_ln_w = mo_f32(m, &m->saf, "vision_proj.mlp.0.weight", c->H, err);
        m->proj_ln_b = mo_f32(m, &m->saf, "vision_proj.mlp.0.bias", c->H, err);
        m->proj1_w = (const uint16_t *)mo_tensor(m, &m->saf,
            "vision_proj.mlp.1.weight", NULL, NULL, err);
        m->proj1_b = mo_f32(m, &m->saf, "vision_proj.mlp.1.bias", c->H, err);
        m->proj2_w = (const uint16_t *)mo_tensor(m, &m->saf,
            "vision_proj.mlp.3.weight", NULL, NULL, err);
        m->proj2_b = mo_f32(m, &m->saf, "vision_proj.mlp.3.bias", c->H, err);
        for (int l = 0; l < c->vL; l++) {
            mo_vlayer *L = &m->vlayers[l];
            char n[192];
            const char *base = "vision_model.encoder.layers.%d.";
#define VS(field, fmt, ...) \
            snprintf(n, sizeof(n), fmt, __VA_ARGS__); \
            L->field = (const uint16_t *)mo_tensor(m, &m->vsaf, n, NULL, NULL, err); \
            if (!L->field) { cwick_error_set(err, CWICK_ERR_CONTRACT, \
                              "minimind: missing %s", n); { CWICK_INFO("minimind","load failed at line %d: %s",__LINE__,cwick_error_message(err)); mo_model_close(m); } return -1; }
            snprintf(n, sizeof(n), "vision_model.encoder.layers.%d.self_attn.q_proj.weight", l);
            L->q = (const uint16_t *)mo_tensor(m, &m->vsaf, n, NULL, NULL, err);
            snprintf(n, sizeof(n), "vision_model.encoder.layers.%d.self_attn.k_proj.weight", l);
            L->k = (const uint16_t *)mo_tensor(m, &m->vsaf, n, NULL, NULL, err);
            snprintf(n, sizeof(n), "vision_model.encoder.layers.%d.self_attn.v_proj.weight", l);
            L->v = (const uint16_t *)mo_tensor(m, &m->vsaf, n, NULL, NULL, err);
            snprintf(n, sizeof(n), "vision_model.encoder.layers.%d.self_attn.out_proj.weight", l);
            L->o = (const uint16_t *)mo_tensor(m, &m->vsaf, n, NULL, NULL, err);
            snprintf(n, sizeof(n), "vision_model.encoder.layers.%d.mlp.fc1.weight", l);
            L->fc1 = (const uint16_t *)mo_tensor(m, &m->vsaf, n, NULL, NULL, err);
            snprintf(n, sizeof(n), "vision_model.encoder.layers.%d.mlp.fc2.weight", l);
            L->fc2 = (const uint16_t *)mo_tensor(m, &m->vsaf, n, NULL, NULL, err);
            snprintf(n, sizeof(n), "vision_model.encoder.layers.%d.layer_norm1.weight", l);
            L->ln1_w = mo_f32(m, &m->vsaf, n, c->vH, err);
            snprintf(n, sizeof(n), "vision_model.encoder.layers.%d.layer_norm1.bias", l);
            L->ln1_b = mo_f32(m, &m->vsaf, n, c->vH, err);
            snprintf(n, sizeof(n), "vision_model.encoder.layers.%d.layer_norm2.weight", l);
            L->ln2_w = mo_f32(m, &m->vsaf, n, c->vH, err);
            snprintf(n, sizeof(n), "vision_model.encoder.layers.%d.layer_norm2.bias", l);
            L->ln2_b = mo_f32(m, &m->vsaf, n, c->vH, err);
            snprintf(n, sizeof(n), "vision_model.encoder.layers.%d.self_attn.q_proj.bias", l);
            L->q_b = mo_f32(m, &m->vsaf, n, c->vH, err);
            snprintf(n, sizeof(n), "vision_model.encoder.layers.%d.self_attn.k_proj.bias", l);
            L->k_b = mo_f32(m, &m->vsaf, n, c->vH, err);
            snprintf(n, sizeof(n), "vision_model.encoder.layers.%d.self_attn.v_proj.bias", l);
            L->v_b = mo_f32(m, &m->vsaf, n, c->vH, err);
            snprintf(n, sizeof(n), "vision_model.encoder.layers.%d.self_attn.out_proj.bias", l);
            L->o_b = mo_f32(m, &m->vsaf, n, c->vH, err);
            snprintf(n, sizeof(n), "vision_model.encoder.layers.%d.mlp.fc1.bias", l);
            L->fc1_b = mo_f32(m, &m->vsaf, n, c->vInter, err);
            snprintf(n, sizeof(n), "vision_model.encoder.layers.%d.mlp.fc2.bias", l);
            L->fc2_b = mo_f32(m, &m->vsaf, n, c->vH, err);
#undef VS
            (void)base;
            if (!L->q || !L->k || !L->v || !L->o || !L->fc1 || !L->fc2 ||
                !L->ln1_w || !L->ln1_b || !L->ln2_w || !L->ln2_b ||
                !L->q_b || !L->k_b || !L->v_b || !L->o_b ||
                !L->fc1_b || !L->fc2_b) {
                CWICK_INFO("minimind","vision layer %d missing q=%d k=%d v=%d o=%d fc1=%d fc2=%d ln1w=%d ln1b=%d ln2w=%d ln2b=%d qb=%d kb=%d vb=%d ob=%d f1b=%d f2b=%d", l,
                    !L->q,!L->k,!L->v,!L->o,!L->fc1,!L->fc2,!L->ln1_w,!L->ln1_b,!L->ln2_w,!L->ln2_b,!L->q_b,!L->k_b,!L->v_b,!L->o_b,!L->fc1_b,!L->fc2_b);
                { CWICK_INFO("minimind","load failed at line %d: %s",__LINE__,cwick_error_message(err)); mo_model_close(m); }
                return -1;
            }
        }
        if (!m->vpatch_w || !m->vpos_w || !m->vpatch_b || !m->v_post_w ||
            !m->v_post_b || !m->proj_ln_w || !m->proj_ln_b || !m->proj1_w ||
            !m->proj1_b || !m->proj2_w || !m->proj2_b) {
            CWICK_INFO("minimind","vision root missing patch=%d pos=%d pb=%d postw=%d postb=%d lnw=%d lnb=%d p1=%d p1b=%d p2=%d p2b=%d",
                       !m->vpatch_w,!m->vpos_w,!m->vpatch_b,!m->v_post_w,!m->v_post_b,
                       !m->proj_ln_w,!m->proj_ln_b,!m->proj1_w,!m->proj1_b,!m->proj2_w,!m->proj2_b);
            { CWICK_INFO("minimind","load failed at line %d: %s",__LINE__,cwick_error_message(err)); mo_model_close(m); }
            return -1;
        }
    }

    /* ---- caches and scratch ---- */
    size_t kvrow = (size_t)c->n_kv * (size_t)c->hd;
    m->kcache = (float **)cwick_xmalloc((size_t)c->L * sizeof(float *));
    m->vcache = (float **)cwick_xmalloc((size_t)c->L * sizeof(float *));
    for (int l = 0; l < c->L; l++) {
        m->kcache[l] = (float *)cwick_xmalloc((size_t)capacity * kvrow * sizeof(float));
        m->vcache[l] = (float *)cwick_xmalloc((size_t)capacity * kvrow * sizeof(float));
    }
    size_t rows = (size_t)MO_CHUNK;
    m->x = (float *)cwick_xmalloc(rows * (size_t)c->H * sizeof(float));
    m->xn = (float *)cwick_xmalloc(rows * (size_t)c->H * sizeof(float));
    m->q = (float *)cwick_xmalloc(rows * (size_t)(c->n_heads * c->hd) * sizeof(float));
    m->kv = (float *)cwick_xmalloc(rows * 2 * kvrow * sizeof(float));
    m->att = (float *)cwick_xmalloc(rows * (size_t)(c->n_heads * c->hd) * sizeof(float));
    m->proj = (float *)cwick_xmalloc(rows * (size_t)c->H * sizeof(float));
    m->mlp = (float *)cwick_xmalloc(rows * (size_t)c->inter * sizeof(float));
    m->mlp2 = (float *)cwick_xmalloc(rows * (size_t)c->inter * sizeof(float));
    m->act = (float *)cwick_xmalloc(rows * (size_t)c->inter * sizeof(float));
    m->scores = (float *)cwick_xmalloc((size_t)capacity * sizeof(float));
    m->attn_s = (float *)cwick_xmalloc((size_t)MO_CHUNK * (size_t)capacity *
                                       sizeof(float));
    m->logits = (float *)cwick_xmalloc((size_t)c->vocab * sizeof(float));
    mo_rope_init(m);
    mo_pool_start();

    uint64_t weights = cwick_safetensors_total_bytes(&m->saf) +
                       (m->vsaf.tensor_count ? cwick_safetensors_total_bytes(&m->vsaf) : 0);
    uint64_t runtime = (uint64_t)c->L * 2u * (uint64_t)capacity * kvrow * 4u +
                       (uint64_t)rows * (uint64_t)c->H * 8u * 4u + (2u << 20);
    cwick_mem_fit_model(weights, runtime, 0, &m->fit);
    m->resident_bytes = cwick_safetensors_make_resident(&m->saf, NULL, m->fit.wire);
    if (m->vsaf.tensor_count)
        m->resident_bytes += cwick_safetensors_make_resident(&m->vsaf, NULL,
                                                             m->fit.wire);
    cwick_metrics_set_model_residency(m->fit.weight_bytes, m->resident_bytes,
                                      m->fit.target_bytes, m->fit.wire);
    CWICK_INFO("mem", "MiniMind-O: %.2f GiB weights + %.2f GiB state, ceiling "
               "%.2f GiB (%.0f%% of %.2f GiB host) - %s %.2f GiB (%s)",
               cwick_gib(m->fit.weight_bytes), cwick_gib(runtime),
               cwick_gib(m->fit.target_bytes),
               m->fit.host_bytes && m->fit.target_bytes
                   ? (double)m->fit.target_bytes / (double)m->fit.host_bytes * 100.0
                   : 0.0,
               cwick_gib(m->fit.host_bytes),
               m->fit.wire ? "wire resident" : "stream from SSD",
               cwick_gib(m->resident_bytes),
               m->fit.wire ? "locked, no swap" : "lazy mapping");
    m->opened = 1;
    return 0;
}

void mo_model_close(mo_model *m) {
    if (!m) return;
    mo_pool_stop();
    if (m->saf.tensor_count) cwick_safetensors_close(&m->saf);
    if (m->vsaf.tensor_count) cwick_safetensors_close(&m->vsaf);
    if (m->kcache) {
        for (int l = 0; l < m->c.L; l++) { free(m->kcache[l]); free(m->vcache[l]); }
    }
    free(m->kcache); free(m->vcache);
    free(m->x); free(m->xn); free(m->q); free(m->kv); free(m->att);
    free(m->proj); free(m->mlp); free(m->mlp2); free(m->act); free(m->scores);
    free(m->attn_s); free(m->logits);
    free(m->rope_cos); free(m->rope_sin);
    if (m->img_embeds) free(m->img_embeds);
    for (int l = 0; l < m->c.L; l++) {
        free(m->layers[l].q_norm); free(m->layers[l].k_norm);
        free(m->layers[l].in_norm); free(m->layers[l].post_norm);
        free(m->layers[l].router_f32);
        free(m->layers[l].fq); free(m->layers[l].fk);
        free(m->layers[l].fv); free(m->layers[l].fo);
        for (int e = 0; e < m->c.experts; e++) free(m->layers[l].fed[e]);
    }
    free(m->final_norm);
    for (int l = 0; l < m->c.vL; l++) {
        mo_vlayer *L = &m->vlayers[l];
        free(L->q_b); free(L->k_b); free(L->v_b); free(L->o_b);
        free(L->fc1_b); free(L->fc2_b);
        free(L->ln1_w); free(L->ln1_b); free(L->ln2_w); free(L->ln2_b);
    }
    free(m->vpatch_b); free(m->v_post_w); free(m->v_post_b);
    free(m->proj_ln_w); free(m->proj_ln_b); free(m->proj1_b); free(m->proj2_b);
    memset(m, 0, sizeof(*m));
}

void mo_model_reset(mo_model *m) {
    if (!m || !m->opened) return;
    m->pos = 0;
    m->img_used = 0;
}

/* ---- kernels ------------------------------------------------------- */

static void mo_round(float *x, int64_t n) {
    for (int64_t i = 0; i < n; i++) {
        uint16_t h = cwick_f32_to_bf16(x[i]);
        x[i] = cwick_bf16_to_f32(h);
    }
}

/* SiLU(g)*u with a vector tanh. expf() in this loop dominated the small MoE:
 * 1.6M scalar exp calls over an 84-token prefill measured tens of ms. */
static void mo_silu_mul(float *g, const float *u, int64_t n, float *scratch) {
    for (int64_t i = 0; i < n; i++) scratch[i] = 0.5f * g[i];
    int32_t cnt = (int32_t)n;
    vvtanhf(scratch, scratch, &cnt);
    for (int64_t i = 0; i < n; i++)
        g[i] = g[i] * u[i] * (0.5f + 0.5f * scratch[i]);
}

static void mo_rmsnorm(float *out, const float *x, const float *w, int n,
                       float eps) {
    double ss = 0.0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * (double)x[i];
    float scale = 1.0f / sqrtf((float)(ss / (double)n) + eps);
    for (int i = 0; i < n; i++) out[i] = x[i] * scale * w[i];
    mo_round(out, n);
}

/* A one-row projection needs a fixed, small pool. The global pool has 12
 * workers and a dispatch waits for all of them even when only six slices
 * exist, which measured 275 tok/s; a dedicated 5-thread pool reaches 430-450.
 * Decode is bandwidth-bound, so fewer workers with longer contiguous rows beat
 * a wide fork/join. */
#define MO_DECODE_MAX 8
typedef struct {
    pthread_t th[MO_DECODE_MAX];
    int n;
    pthread_mutex_t mtx, done_mtx;
    pthread_cond_t cv, done_cv;
    _Atomic int gen, done, stop;
    const cwick_gemv_bf16_item *items;
    int nitems;
    int64_t prefix[MO_DECODE_MAX + 1];
    int64_t total;
    int64_t slices;
} mo_pool;
static mo_pool g_mo_pool;

static void mo_pool_work(int64_t c0, int64_t c1) {
    int i = 0;
    while (i + 1 < g_mo_pool.nitems && g_mo_pool.prefix[i + 1] <= c0) i++;
    while (c0 < c1 && i < g_mo_pool.nitems) {
        int64_t lo = g_mo_pool.prefix[i], hi = g_mo_pool.prefix[i + 1];
        int64_t take = c1 < hi ? c1 : hi;
        if (take > c0) {
            int64_t at = c0 - lo;
            cwick_gemv_bf16_serial(g_mo_pool.items[i].out + at,
                                   g_mo_pool.items[i].k, take - c0,
                                   g_mo_pool.items[i].in,
                                   (const uint16_t *)g_mo_pool.items[i].w_bf16 +
                                       (size_t)at * (size_t)g_mo_pool.items[i].k);
            c0 = take;
        }
        if (c0 >= hi) i++;
    }
}

static void *mo_pool_worker(void *arg) {
    long self = (long)arg;
    int seen = 0;
    for (;;) {
        int g = atomic_load_explicit(&g_mo_pool.gen, memory_order_acquire);
        if (g == seen && !atomic_load_explicit(&g_mo_pool.stop, memory_order_relaxed)) {
            uint64_t t0 = cwick_prof_ns();
            while ((g = atomic_load_explicit(&g_mo_pool.gen, memory_order_acquire)) == seen &&
                   !atomic_load_explicit(&g_mo_pool.stop, memory_order_relaxed) &&
                   cwick_prof_ns() - t0 < 50000)
                #if defined(__aarch64__)
                __asm__ __volatile__("yield" ::: "memory");
#else
                __asm__ __volatile__("pause" ::: "memory");
#endif
            if (g == seen) {
                pthread_mutex_lock(&g_mo_pool.mtx);
                if (atomic_load_explicit(&g_mo_pool.gen, memory_order_acquire) == seen &&
                    !atomic_load_explicit(&g_mo_pool.stop, memory_order_relaxed))
                    pthread_cond_wait(&g_mo_pool.cv, &g_mo_pool.mtx);
                pthread_mutex_unlock(&g_mo_pool.mtx);
                continue;
            }
        }
        if (atomic_load_explicit(&g_mo_pool.stop, memory_order_relaxed)) break;
        seen = g;
        int64_t total = g_mo_pool.total, slices = g_mo_pool.slices;
        int64_t c0 = total * (self + 1) / slices;
        int64_t c1 = total * (self + 2) / slices;
        mo_pool_work(c0, c1);
        if (atomic_fetch_add_explicit(&g_mo_pool.done, 1, memory_order_release) + 1 ==
            g_mo_pool.n) {
            pthread_mutex_lock(&g_mo_pool.done_mtx);
            pthread_cond_signal(&g_mo_pool.done_cv);
            pthread_mutex_unlock(&g_mo_pool.done_mtx);
        }
    }
    return NULL;
}

static void mo_pool_start(void) {
    /* Five workers plus the caller measured best on Apple Silicon performance
     * cores. On a 2-physical-core x86_64 host the same 6-way split
     * oversubscribes: 81 tok/s at 5 workers vs 133 tok/s at 2 workers with
     * the AVX2 kernel (same 64-token decode, same output). */
#if defined(__aarch64__)
    int want = 5;
#else
    int want = 2;
#endif
    const char *e = getenv("CWICK_MO_DECODE_THREADS");
    if (e && *e) {
        int v = atoi(e);
        if (v >= 1 && v <= MO_DECODE_MAX) want = v;
    }
    memset(&g_mo_pool, 0, sizeof(g_mo_pool));
    pthread_mutex_init(&g_mo_pool.mtx, NULL);
    pthread_mutex_init(&g_mo_pool.done_mtx, NULL);
    pthread_cond_init(&g_mo_pool.cv, NULL);
    pthread_cond_init(&g_mo_pool.done_cv, NULL);
#if defined(__APPLE__)
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_set_qos_class_np(&attr, QOS_CLASS_USER_INITIATED, 0);
#endif
    int started = 0;
    for (int i = 0; i < want; i++) {
#if defined(__APPLE__)
        if (pthread_create(&g_mo_pool.th[i], &attr, mo_pool_worker,
                           (void *)(long)i) != 0) break;
#else
        if (pthread_create(&g_mo_pool.th[i], NULL, mo_pool_worker,
                           (void *)(long)i) != 0) break;
#endif
        started++;
    }
#if defined(__APPLE__)
    pthread_attr_destroy(&attr);
#endif
    g_mo_pool.n = started;
}

static void mo_pool_stop(void) {
    if (g_mo_pool.n <= 0) return;
    pthread_mutex_lock(&g_mo_pool.mtx);
    atomic_store_explicit(&g_mo_pool.stop, 1, memory_order_release);
    pthread_cond_broadcast(&g_mo_pool.cv);
    pthread_mutex_unlock(&g_mo_pool.mtx);
    for (int i = 0; i < g_mo_pool.n; i++) pthread_join(g_mo_pool.th[i], NULL);
    pthread_mutex_destroy(&g_mo_pool.mtx);
    pthread_mutex_destroy(&g_mo_pool.done_mtx);
    pthread_cond_destroy(&g_mo_pool.cv);
    pthread_cond_destroy(&g_mo_pool.done_cv);
    g_mo_pool.n = 0;
}

static void mo_gemv_slices(const cwick_gemv_bf16_item *items, int n) {
    if (!items || n <= 0) return;
    int64_t total = 0;
    for (int i = 0; i < n; i++) {
        g_mo_pool.prefix[i] = total;
        total += items[i].cols;
    }
    g_mo_pool.prefix[n] = total;
    g_mo_pool.items = items;
    g_mo_pool.nitems = n;
    g_mo_pool.total = total;
    if (g_mo_pool.n <= 0) {
        for (int i = 0; i < n; i++)
            cwick_gemv_bf16_serial(items[i].out, items[i].k, items[i].cols,
                                   items[i].in, items[i].w_bf16);
        return;
    }
    /* The caller is idle while the workers run, so it takes slice 0; workers
     * take 1..n. Six effective workers measured faster than five. */
    int64_t slices = g_mo_pool.n + 1;
    if (slices > total) slices = total;
    g_mo_pool.slices = slices;
    atomic_store_explicit(&g_mo_pool.done, 0, memory_order_relaxed);
    pthread_mutex_lock(&g_mo_pool.mtx);
    atomic_store_explicit(&g_mo_pool.gen,
                          atomic_load_explicit(&g_mo_pool.gen, memory_order_relaxed) + 1,
                          memory_order_release);
    if (atomic_load_explicit(&g_mo_pool.stop, memory_order_relaxed) == 0)
        pthread_cond_broadcast(&g_mo_pool.cv);
    pthread_mutex_unlock(&g_mo_pool.mtx);
    mo_pool_work(total * 0 / slices, total * 1 / slices);
    uint64_t t0 = cwick_prof_ns();
    while (atomic_load_explicit(&g_mo_pool.done, memory_order_acquire) < g_mo_pool.n &&
           cwick_prof_ns() - t0 < 200000)
        #if defined(__aarch64__)
                __asm__ __volatile__("yield" ::: "memory");
#else
                __asm__ __volatile__("pause" ::: "memory");
#endif
    if (atomic_load_explicit(&g_mo_pool.done, memory_order_acquire) < g_mo_pool.n) {
        pthread_mutex_lock(&g_mo_pool.done_mtx);
        while (atomic_load_explicit(&g_mo_pool.done, memory_order_acquire) < g_mo_pool.n)
            pthread_cond_wait(&g_mo_pool.done_cv, &g_mo_pool.done_mtx);
        pthread_mutex_unlock(&g_mo_pool.done_mtx);
    }
}

/* Rows x dims -> cols. GPU batch when available, Accelerate otherwise. */
static void mo_linear(float *out, int64_t rows, int64_t k, int64_t cols,
                      const float *in, const uint16_t *w) {
    if (rows == 1) {
        cwick_gemv_bf16_item one = {out, k, cols, in, w};
        mo_gemv_slices(&one, 1);
        mo_round(out, cols);
        return;
    }
    int done = 0;
    if (cwick_metal_backend_active() && (k % 128) == 0)
        done = cwick_metal_gemm_bf16(w, in, out, (uint32_t)k, (uint32_t)cols,
                                     (uint32_t)rows);
    if (!done) cwick_gemm_bf16(out, rows, k, cols, in, w);
    mo_round(out, rows * cols);
}

/* A dependent group: caller provides up to 4 independent projections that
 * share the input row stack. GPU batch, else serial. */
static void mo_linear_group(int n, float *const *out, const int64_t *cols,
                            int64_t rows, int64_t k, const float *in,
                            const uint16_t *const *w) {
    if (rows > 1 && cwick_metal_backend_active() && (k % 128) == 0) {
        void *vb = cwick_metal_gemm_bf16_batch_begin();
        bool bad = vb == NULL;
        for (int i = 0; i < n && !bad; i++)
            if (!cwick_metal_gemm_bf16_batch_add(vb, w[i], in, out[i], k,
                                                 cols[i], rows))
                bad = true;
        if (!bad && cwick_metal_gemm_bf16_batch_end(vb)) {
            for (int i = 0; i < n; i++) mo_round(out[i], rows * cols[i]);
            return;
        }
    } else if (rows == 1 && getenv("CWICK_MO_METAL_DECODE") &&
               cwick_metal_backend_active()) {
        /* A one-row GEMM batch is a Metal round trip per projection: measured
         * 173 tok/s against 419 on the CPU pool, because each of the 32 commits
         * per step costs more than the 768x2432 kernel it carries. Prefill
         * (rows > 1) keeps the GPU, where the matrix units do pay. */
        void *vb = cwick_metal_bf16_batch_begin();
        bool bad = vb == NULL;
        for (int i = 0; i < n && !bad; i++)
            if (!cwick_metal_bf16_batch_add(vb, w[i], in, out[i], k, cols[i]))
                bad = true;
        if (!bad && cwick_metal_bf16_batch_end(vb)) {
            for (int i = 0; i < n; i++) mo_round(out[i], cols[i]);
            return;
        }
    } else if (rows == 1) {
        /* Independent one-row projections share one pool dispatch. Calling
         * cwick_gemv_bf16 once per item left q/k/v and gate/up on separate
         * fork/join rounds (and k/v below the pool threshold, i.e. one core). */
        cwick_gemv_bf16_item items[4];
        for (int i = 0; i < n; i++) {
            items[i].out = out[i];
            items[i].k = k;
            items[i].cols = cols[i];
            items[i].in = in;
            items[i].w_bf16 = w[i];
        }
        mo_gemv_slices(items, n);
        for (int i = 0; i < n; i++) mo_round(out[i], cols[i]);
        return;
    }
    for (int i = 0; i < n; i++)
        mo_linear(out[i], rows, k, cols[i], in, w[i]);
}

/* Apply RoPE given the row of cos/sin for this position. */
static void mo_rope_row(float *vech, int hd, const float *cosr,
                        const float *sinr) {
    const int half = hd / 2;
    for (int i = 0; i < half; i++) {
        float x0 = vech[i], x1 = vech[i + half];
        vech[i] = x0 * cosr[i] - x1 * sinr[i];
        vech[i + half] = x1 * cosr[i] + x0 * sinr[i];
    }
}

/* Row softmax with Accelerate's vector exponential: attention at 32K keys
 * spends more time in exp() than in the dot products. */
static void mo_softmax(float *v, int64_t n) {
    float mx = 0.0f;
    vDSP_maxv(v, 1, &mx, (vDSP_Length)n);
    float neg = -mx;
    vDSP_vsadd(v, 1, &neg, v, 1, (vDSP_Length)n);
    int32_t cnt = (int32_t)n;
    vvexpf(v, v, &cnt);
    float sum = 0.0f;
    vDSP_sve(v, 1, &sum, (vDSP_Length)n);
    if (!(sum > 0.0f)) sum = 1.0f;
    float inv = 1.0f / sum;
    vDSP_vsmul(v, 1, &inv, v, 1, (vDSP_Length)n);
}

/* Small-prefill MoE: run every expert on every token, then keep only the
 * router's chosen output. It computes 4x the sparse arithmetic, but each GEMM
 * has M=n instead of M=n/4 and the whole layer is two command buffers; at
 * n<256 that measured faster than per-expert GEMMs padded from 21 rows to 64. */
static void mo_moe_dense_all(mo_model *m, mo_layer *L, int n, const int *pick) {
    const mo_cfg *c = &m->c;
    const int H = c->H, IN = c->inter, EX = c->experts;
    float *g = (float *)cwick_xmalloc((size_t)EX * n * IN * sizeof(float));
    float *u = (float *)cwick_xmalloc((size_t)EX * n * IN * sizeof(float));
    float *d = (float *)cwick_xmalloc((size_t)EX * n * H * sizeof(float));
    void *vb = cwick_metal_gemm_bf16_batch_begin();
    int ok = vb != NULL;
    for (int e = 0; e < EX && ok; e++) {
        float *ge = g + (size_t)e * n * IN;
        float *ue = u + (size_t)e * n * IN;
        if (!cwick_metal_gemm_bf16_batch_add(vb, L->eg[e], m->xn, ge, H, IN, n) ||
            !cwick_metal_gemm_bf16_batch_add(vb, L->eu[e], m->xn, ue, H, IN, n))
            ok = 0;
    }
    if (ok && cwick_metal_gemm_bf16_batch_end(vb)) {
        for (int e = 0; e < EX; e++)
            mo_silu_mul(g + (size_t)e * n * IN, u + (size_t)e * n * IN,
                        (int64_t)n * IN, m->act);
        mo_round(g, (int64_t)EX * n * IN);
        vb = cwick_metal_gemm_bf16_batch_begin();
        ok = vb != NULL;
        for (int e = 0; e < EX && ok; e++)
            if (!cwick_metal_gemm_bf16_batch_add(vb, L->ed[e],
                    g + (size_t)e * n * IN, d + (size_t)e * n * H, IN, H, n))
                ok = 0;
        if (ok && cwick_metal_gemm_bf16_batch_end(vb)) {
            mo_round(d, (int64_t)EX * n * H);
            for (int r = 0; r < n; r++) {
                int e = pick[r];
                const float *dr = d + ((size_t)e * n + r) * H;
                for (int i = 0; i < H; i++) m->x[(size_t)r * H + i] += dr[i];
                mo_round(m->x + (size_t)r * H, H);
            }
            free(g); free(u); free(d);
            return;
        }
    }
    /* Fallback (GPU unavailable): per-expert CPU GEMMs on the same buffers. */
    for (int e = 0; e < EX; e++) {
        float *ge = g + (size_t)e * n * IN;
        float *ue = u + (size_t)e * n * IN;
        cwick_gemm_bf16(ge, n, H, IN, m->xn, L->eg[e]);
        cwick_gemm_bf16(ue, n, H, IN, m->xn, L->eu[e]);
        mo_silu_mul(ge, ue, (int64_t)n * IN, m->act);
        mo_round(ge, (int64_t)n * IN);
        cwick_gemm_bf16(d + (size_t)e * n * H, n, IN, H, ge, L->ed[e]);
    }
    for (int r = 0; r < n; r++) {
        int e = pick[r];
        const float *dr = d + ((size_t)e * n + r) * H;
        for (int i = 0; i < H; i++) m->x[(size_t)r * H + i] += dr[i];
        mo_round(m->x + (size_t)r * H, H);
    }
    free(g); free(u); free(d);
}

/* One decoder layer over `n` rows. `pos` is the absolute position of row 0. */
static void mo_layer_forward(mo_model *m, int l, int n, int64_t pos) {
    const mo_cfg *c = &m->c;
    const int H = c->H, qdim = c->n_heads * c->hd, kvrow = c->n_kv * c->hd;
    const float scale = 1.0f / sqrtf((float)c->hd);
    mo_layer *L = &m->layers[l];
    uint64_t _t0 = cwick_prof_ns();
    for (int r = 0; r < n; r++)
        mo_rmsnorm(m->xn + (size_t)r * H, m->x + (size_t)r * H, L->in_norm, H, c->eps);

    float *qo = m->q;
    float *ko = m->kv;
    float *vo = m->kv + (size_t)MO_CHUNK * kvrow;
    float *outs[3] = {qo, ko, vo};
    int64_t cols[3] = {qdim, kvrow, kvrow};
    const uint16_t *ws[3] = {L->wq, L->wk, L->wv};
    if (n > 1) {
        const float *fw[3] = {L->fq, L->fk, L->fv};
        for (int i = 0; i < 3; i++) {
            cwick_gemm_f32(outs[i], n, H, cols[i], m->xn, fw[i]);
            if (n == 1) mo_round(outs[i], cols[i]);
        }
    } else {
        mo_linear_group(3, outs, cols, n, H, m->xn, ws);
    }

    for (int r = 0; r < n; r++) {
        int64_t p = pos + r;
        const float *cosr = m->rope_cos + (size_t)p * (c->hd / 2);
        const float *sinr = m->rope_sin + (size_t)p * (c->hd / 2);
        float *qr = qo + (size_t)r * qdim;
        float *kr = ko + (size_t)r * kvrow;
        float *vr = vo + (size_t)r * kvrow;
        for (int h = 0; h < c->n_heads; h++) {
            float *x = qr + h * c->hd;
            mo_rmsnorm(x, x, L->q_norm, c->hd, c->eps);
            mo_rope_row(x, c->hd, cosr, sinr);
        }
        for (int h = 0; h < c->n_kv; h++) {
            float *x = kr + h * c->hd;
            mo_rmsnorm(x, x, L->k_norm, c->hd, c->eps);
            mo_rope_row(x, c->hd, cosr, sinr);
        }
        memcpy(m->kcache[l] + (size_t)p * kvrow, kr, (size_t)kvrow * sizeof(float));
        memcpy(m->vcache[l] + (size_t)p * kvrow, vr, (size_t)kvrow * sizeof(float));
    }

    g_pf_proj += cwick_prof_ns() - _t0;
    _t0 = cwick_prof_ns();
    /* Attention. Every row and head is a BLAS call: a scalar dot per key
     * measured 132 tok/s at a 4.3K prompt; the GEMM/GEMV path is bounded by
     * the same O(n^2) arithmetic but runs it at matrix-unit rate. */
    if (n == 1 && pos + 1 <= 512) {
        /* At short context the 128 sgemv calls per token cost more than the
         * dots they perform; a scalar sweep with a vectorised softmax is the
         * faster path up to ~512 keys (measured 400+ tok/s against ~250). */
        const int64_t keys = pos + 1;
        float *sc = m->scores;
        for (int h = 0; h < c->n_heads; h++) {
            int kh = h * c->n_kv / c->n_heads;
            const float *qh = m->q + h * c->hd;
            const float *kbase = m->kcache[l] + kh * c->hd;
            const float *vbase = m->vcache[l] + kh * c->hd;
            for (int64_t t = 0; t < keys; t++) {
                const float *kr = kbase + (size_t)t * kvrow;
                float acc = 0.0f;
                for (int i = 0; i < c->hd; i++) acc += qh[i] * kr[i];
                sc[t] = acc * scale;
            }
            mo_softmax(sc, keys);
            float *oh = m->att + h * c->hd;
            memset(oh, 0, (size_t)c->hd * sizeof(float));
            for (int64_t t = 0; t < keys; t++) {
                const float *vr = vbase + (size_t)t * kvrow;
                float w = sc[t];
                for (int i = 0; i < c->hd; i++) oh[i] += w * vr[i];
            }
        }
        mo_round(m->att, qdim);
    } else if (n == 1) {
        const int64_t keys = pos + 1;
        float *sc = m->scores;
        for (int h = 0; h < c->n_heads; h++) {
            int kh = h * c->n_kv / c->n_heads;
            const float *qh = m->q + h * c->hd;
            const float *kbase = m->kcache[l] + kh * c->hd;
            const float *vbase = m->vcache[l] + kh * c->hd;
            cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)keys, c->hd, scale,
                        kbase, kvrow, qh, 1, 0.0f, sc, 1);
            mo_softmax(sc, keys);
            float *oh = m->att + h * c->hd;
            cblas_sgemv(CblasRowMajor, CblasTrans, (int)keys, c->hd, 1.0f,
                        vbase, kvrow, sc, 1, 0.0f, oh, 1);
        }
        mo_round(m->att, qdim);
    } else {
        const int64_t keys = pos + n;
        float *S = m->attn_s;
        for (int h = 0; h < c->n_heads; h++) {
            int kh = h * c->n_kv / c->n_heads;
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                        (int)n, (int)keys, c->hd, scale,
                        m->q + h * c->hd, qdim,
                        m->kcache[l] + kh * c->hd, kvrow,
                        0.0f, S, (int)keys);
            for (int r = 0; r < n; r++) {
                float *row = S + (size_t)r * keys;
                int64_t seen = pos + r + 1;
                for (int64_t t = seen; t < keys; t++) row[t] = -INFINITY;
                mo_softmax(row, keys);
            }
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        (int)n, c->hd, (int)keys, 1.0f,
                        S, (int)keys,
                        m->vcache[l] + kh * c->hd, kvrow,
                        0.0f, m->att + h * c->hd, qdim);
        }
        for (int r = 0; r < n; r++)
            mo_round(m->att + (size_t)r * qdim, qdim);
    }
    g_pf_attn += cwick_prof_ns() - _t0;
    _t0 = cwick_prof_ns();
    if (n > 1 || getenv("CWICK_MO_O_CPU")) {
        cwick_gemm_f32(m->proj, n, qdim, H, m->att, L->fo);
        if (n == 1) mo_round(m->proj, H);
    } else {
        mo_linear(m->proj, n, qdim, H, m->att, L->wo);
    }
    for (int r = 0; r < n; r++) {
        for (int i = 0; i < H; i++)
            m->x[(size_t)r * H + i] += m->proj[(size_t)r * H + i];
        mo_round(m->x + (size_t)r * H, H);
    }

    /* MoE: softmax router, top-1 (num_experts_per_tok=1). */
    for (int r = 0; r < n; r++)
        mo_rmsnorm(m->xn + (size_t)r * H, m->x + (size_t)r * H, L->post_norm, H, c->eps);
    int pick_one[1];
    float wgt_one[1];
    int *pick = n == 1 ? pick_one : (int *)cwick_xmalloc((size_t)n * sizeof(int));
    float *wgt = n == 1 ? wgt_one : (float *)cwick_xmalloc((size_t)n * sizeof(float));
    for (int r = 0; r < n; r++) {
        const float *xr = m->xn + (size_t)r * H;
        float logits[MO_MAX_EXPERTS];
        float mx = -INFINITY;
        for (int e = 0; e < c->experts; e++) {
            const float *row = L->router_f32 + (size_t)e * H;
            float s = 0.0f;
            for (int i = 0; i < H; i++) s += xr[i] * row[i];
            logits[e] = s;
            if (s > mx) mx = s;
        }
        float sum = 0.0f;
        for (int e = 0; e < c->experts; e++) {
            logits[e] = expf(logits[e] - mx);
            sum += logits[e];
        }
        int best = 0;
        for (int e = 1; e < c->experts; e++)
            if (logits[e] > logits[best]) best = e;
        pick[r] = best;
        /* norm_topk_prob renormalises the chosen experts: for top-1 that is
         * exactly 1.0, not the softmax probability. Using the raw probability
         * scales the whole MLP branch by ~0.25. */
        wgt[r] = 1.0f;
        (void)sum;
    }
    if (n == 1) {
        int e = pick[0];
        float *g = m->mlp;
        float *u = m->mlp2;
        float *outs2[2] = {g, u};
        int64_t cols2[2] = {c->inter, c->inter};
        const uint16_t *ws2[2] = {L->eg[e], L->eu[e]};
        mo_linear_group(2, outs2, cols2, 1, H, m->xn, ws2);
        mo_silu_mul(g, u, c->inter, m->act);
        mo_round(g, c->inter);
        mo_linear(m->proj, 1, c->inter, H, g, L->ed[e]);
        for (int i = 0; i < H; i++) m->x[i] += m->proj[i];
        mo_round(m->x, H);
    } else if (n < 256 && getenv("CWICK_MO_DENSE_MOE") &&
               cwick_metal_backend_active()) {
        mo_moe_dense_all(m, L, n, pick);
    } else {
        /* Allocate each routed expert's rows once, then put every expert's
         * gate/up into one GPU command buffer and every down projection into
         * a second. Before this, each expert paid two Metal commits and the
         * MoE was 66 ms of an 83 ms 84-token prefill. */
        uint64_t _m0 = cwick_prof_ns();
        int e_rows[MO_MAX_EXPERTS];
        int *e_map[MO_MAX_EXPERTS];
        float *e_gin[MO_MAX_EXPERTS], *e_g[MO_MAX_EXPERTS];
        float *e_u[MO_MAX_EXPERTS], *e_d[MO_MAX_EXPERTS];
        int active = 0;
        for (int e = 0; e < c->experts; e++) {
            e_map[e] = NULL; e_gin[e] = e_g[e] = e_u[e] = e_d[e] = NULL;
            int rows = 0;
            for (int r = 0; r < n; r++) if (pick[r] == e) rows++;
            e_rows[e] = rows;
            if (!rows) continue;
            active++;
            e_gin[e] = (float *)cwick_xmalloc((size_t)rows * H * sizeof(float));
            e_g[e] = (float *)cwick_xmalloc((size_t)rows * c->inter * sizeof(float));
            e_u[e] = (float *)cwick_xmalloc((size_t)rows * c->inter * sizeof(float));
            e_d[e] = (float *)cwick_xmalloc((size_t)rows * H * sizeof(float));
            e_map[e] = (int *)cwick_xmalloc((size_t)rows * sizeof(int));
            int at = 0;
            for (int r = 0; r < n; r++) {
                if (pick[r] != e) continue;
                memcpy(e_gin[e] + (size_t)at * H, m->xn + (size_t)r * H,
                       (size_t)H * sizeof(float));
                e_map[e][at++] = r;
            }
        }
        g_pf_active += active;
        g_pf_gather += cwick_prof_ns() - _m0;
        _m0 = cwick_prof_ns();
        int batched = 0;
        if (active > 1 && !getenv("CWICK_MO_MOE_CPU") &&
            cwick_metal_backend_active() && (H % 128) == 0) {
            void *vb = cwick_metal_gemm_bf16_batch_begin();
            bool bad = vb == NULL;
            for (int e = 0; e < c->experts && !bad; e++) {
                if (!e_rows[e]) continue;
                if (!cwick_metal_gemm_bf16_batch_add(vb, L->eg[e], e_gin[e],
                        e_g[e], H, c->inter, e_rows[e])) bad = true;
                if (!bad && !cwick_metal_gemm_bf16_batch_add(vb, L->eu[e],
                        e_gin[e], e_u[e], H, c->inter, e_rows[e])) bad = true;
            }
            if (!bad && cwick_metal_gemm_bf16_batch_end(vb)) batched = 1;
            if (batched) g_pf_batch_ok++; else g_pf_batch_fail++;
        }
        g_pf_gu += cwick_prof_ns() - _m0;
        _m0 = cwick_prof_ns();
        for (int e = 0; e < c->experts; e++) {
            if (!e_rows[e]) continue;
            if (!batched) {
                float *outs2[2] = {e_g[e], e_u[e]};
                int64_t cols2[2] = {c->inter, c->inter};
                const uint16_t *ws2[2] = {L->eg[e], L->eu[e]};
                mo_linear_group(2, outs2, cols2, e_rows[e], H, e_gin[e], ws2);
            }
            for (int r = 0; r < e_rows[e]; r++) {
                float *gr = e_g[e] + (size_t)r * c->inter;
                float *ur = e_u[e] + (size_t)r * c->inter;
                mo_silu_mul(gr, ur, c->inter, m->act);
            }
        }
        g_pf_silu += cwick_prof_ns() - _m0;
        _m0 = cwick_prof_ns();
        int down_batched = 0;
        if (active > 1 && !getenv("CWICK_MO_MOE_CPU") &&
            cwick_metal_backend_active() && (c->inter % 128) == 0) {
            void *vb = cwick_metal_gemm_bf16_batch_begin();
            bool bad = vb == NULL;
            for (int e = 0; e < c->experts && !bad; e++) {
                if (!e_rows[e]) continue;
                if (!cwick_metal_gemm_bf16_batch_add(vb, L->ed[e], e_g[e],
                        e_d[e], c->inter, H, e_rows[e])) bad = true;
            }
            if (!bad && cwick_metal_gemm_bf16_batch_end(vb)) down_batched = 1;
        }
        g_pf_down += cwick_prof_ns() - _m0;
        _m0 = cwick_prof_ns();
        for (int e = 0; e < c->experts; e++) {
            if (!e_rows[e]) continue;
            if (getenv("CWICK_MO_DOWN_CPU")) {
                cwick_gemm_f32(e_d[e], e_rows[e], c->inter, H, e_g[e], L->fed[e]);
                mo_round(e_d[e], (int64_t)e_rows[e] * H);
            } else if (!down_batched) {
                mo_linear(e_d[e], e_rows[e], c->inter, H, e_g[e], L->ed[e]);
            }
            for (int r = 0; r < e_rows[e]; r++) {
                int src = e_map[e][r];
                for (int i = 0; i < H; i++)
                    m->x[(size_t)src * H + i] += e_d[e][(size_t)r * H + i];
                if (n == 1) mo_round(m->x + (size_t)src * H, H);
            }
            free(e_gin[e]); free(e_g[e]); free(e_u[e]); free(e_d[e]);
            free(e_map[e]);
        }
        g_pf_scat += cwick_prof_ns() - _m0;
    }
    if (n != 1) { free(pick); free(wgt); }
    g_pf_moe += cwick_prof_ns() - _t0;
}

size_t mo_prefix_bytes(const mo_model *m, int64_t pos) {
    if (!m || pos <= 0) return 0;
    size_t kvrow = (size_t)m->c.n_kv * (size_t)m->c.hd;
    return (size_t)m->c.L * (size_t)pos * 2 * kvrow * sizeof(float);
}

int mo_prefix_pack(const mo_model *m, int64_t pos, void *buf, size_t cap) {
    size_t kvrow = (size_t)m->c.n_kv * (size_t)m->c.hd;
    size_t need = mo_prefix_bytes(m, pos);
    if (!buf || cap < need || pos > m->capacity) return -1;
    uint8_t *p = (uint8_t *)buf;
    for (int l = 0; l < m->c.L; l++) {
        size_t n = (size_t)pos * kvrow * sizeof(float);
        memcpy(p, m->kcache[l], n); p += n;
        memcpy(p, m->vcache[l], n); p += n;
    }
    return 0;
}

int mo_prefix_apply(mo_model *m, const void *buf, size_t len, int64_t want,
                    int64_t *pos_out) {
    if (!m || !buf || len == 0) return -1;
    size_t kvrow = (size_t)m->c.n_kv * (size_t)m->c.hd;
    size_t per = 2 * kvrow * sizeof(float);
    int64_t pos = (int64_t)(len / (per * (size_t)m->c.L));
    if (pos <= 0 || pos > m->capacity) return -1;
    if (want > 0 && want < pos) pos = want;
    const uint8_t *p = (const uint8_t *)buf;
    for (int l = 0; l < m->c.L; l++) {
        size_t n = (size_t)pos * kvrow * sizeof(float);
        memcpy(m->kcache[l], p, n); p += (size_t)m->capacity * kvrow * sizeof(float);
        memcpy(m->vcache[l], p, n); p += (size_t)m->capacity * kvrow * sizeof(float);
    }
    m->pos = pos;
    if (pos_out) *pos_out = pos;
    return 0;
}

int mo_model_forward(mo_model *m, const int32_t *ids, int n, int64_t pos,
                     float *logits, cwick_error *err) {
    if (!m || !m->opened || !ids || n <= 0 || n > MO_CHUNK ||
        pos < 0 || pos + n > m->capacity) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT, "minimind: bad forward window");
        return -1;
    }
    const mo_cfg *c = &m->c;
    if (n > 1) { g_pf_proj = g_pf_attn = g_pf_moe = 0; g_pf_batch_ok = g_pf_batch_fail = g_pf_active = 0;
        g_pf_gather = g_pf_gu = g_pf_silu = g_pf_down = g_pf_scat = 0; cwick_metal_gpu_busy_reset(); }
    for (int r = 0; r < n; r++) {
        int id = ids[r];
        float *xr = m->x + (size_t)r * c->H;
        if (id < 0 || id >= c->vocab) {
            memset(xr, 0, (size_t)c->H * sizeof(float));
            continue;
        }
        if (id == c->image_token_id && m->img_used < m->img_tokens) {
            memcpy(xr, m->img_embeds + (size_t)m->img_used * c->H,
                   (size_t)c->H * sizeof(float));
            m->img_used++;
        } else {
            const uint16_t *row = m->embed + (size_t)id * c->H;
            for (int i = 0; i < c->H; i++) xr[i] = cwick_bf16_to_f32(row[i]);
        }
    }
    for (int l = 0; l < c->L; l++) {
        mo_layer_forward(m, l, n, pos);
        if (n > 1) mm_prefill_progress_layer(pos, n, l + 1, c->L);
    }
    if (logits) {
        int r = n - 1;
        mo_rmsnorm(m->xn, m->x + (size_t)r * c->H, m->final_norm, c->H, c->eps);
        mo_linear(m->logits, 1, c->H, c->vocab, m->xn, m->head);
        memcpy(logits, m->logits, (size_t)c->vocab * sizeof(float));
    }
    if (n > 1 && getenv("CWICK_MO_PROF"))
        CWICK_INFO("mo", "prefill %d: proj %.1f ms, attn %.1f ms, moe %.1f ms (batch ok/fail %d/%d, experts/layer %.2f)",
                   n, (double)g_pf_proj / 1e6, (double)g_pf_attn / 1e6,
                   (double)g_pf_moe / 1e6, g_pf_batch_ok, g_pf_batch_fail,
                   (double)g_pf_active / (double)c->L);
    if (n > 1 && getenv("CWICK_MO_PROF"))
        CWICK_INFO("mo", "prefill %d: gpu batch %.1f ms, host %.1f ms", n,
                   cwick_metal_gpu_busy_batch_ms(),
                   cwick_metal_gemm_host_ms(0) + cwick_metal_gemm_host_ms(1));
    if (n > 1 && getenv("CWICK_MO_PROF"))
        CWICK_INFO("mo", "prefill %d: moe gather %.1f gu %.1f silu %.1f down %.1f scatter %.1f ms",
                   n, (double)g_pf_gather/1e6, (double)g_pf_gu/1e6,
                   (double)g_pf_silu/1e6, (double)g_pf_down/1e6,
                   (double)g_pf_scat/1e6);
    m->pos = pos + n;
    return 0;
}

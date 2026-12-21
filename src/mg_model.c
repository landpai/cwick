/* mg_model.c — Muse-Glimmer-1.5-30B loader and dense decoder forward.
 *
 * The decoder is plain BF16 throughout; every projection is a row-major
 * [out, in] matrix, so the shared cwick GEMM/GEMV kernels serve it directly.
 * What is not plain is the attention shell: three sliding-window layers
 * (2048 keys) followed by a full-attention layer with RoPE disabled, per-head
 * Q/K RMS normalisation, an output gate, and "centred" decoder norms
 * (x * (1 + w)). Those are reproduced here exactly; DECISIONS records why each
 * one is silent when wrong.
 */
#include "mg.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "json.h"
#include "log.h"
#include "util.h"

#include <Accelerate/Accelerate.h>
#include <time.h>
#include <sys/mman.h>
#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define MG_NEON 1
#endif
#include "q35_gpu.h"

static double mg_now(void){struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts); return ts.tv_sec + ts.tv_nsec*1e-9;}
static int mg_prof_on(void){static int on=-1; if(on<0){const char*e=getenv("CWICK_MG_PROF"); on=e&&*e&&*e!='0';} return on;}

/* Page-aligned host scratch for the prefill GEMM output arrays: the Metal
 * bridge can then adopt them once as no-copy buffers and the kernels store
 * straight into them instead of staging + memcpy. */
static void *mg_palloc(size_t bytes) {
    size_t len = (bytes + 4095u) & ~(size_t)4095u;
    void *p = NULL;
    if (posix_memalign(&p, 4096, len) != 0) return NULL;
    return p;
}

/* Device decode helpers are defined at the end (they need the CPU layer
 * arithmetic above them for reference). */
static void mg_gd_open(mg_model *m);
static void mg_gd_close(mg_model *m);
static int mg_gd_step(mg_model *m, uint32_t id, int64_t pos, float *logits);

/* ---- weight lookup ---------------------------------------------------- */
/* CWICK_MG_GPU=0 keeps every projection on the CPU path: the A/B arm for a
 * numerical complaint that only appears with the device kernels. */
static int mg_gpu_enabled(void) {
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("CWICK_MG_GPU");
        on = !(e && *e && *e == '0');
    }
    return on;
}



static const void *mg_w(mg_model *m, const char *fmt, ...) {
    char name[256];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(name, sizeof(name), fmt, ap);
    va_end(ap);
    cwick_st_tensor t;
    cwick_error e;
    cwick_error_clear(&e);
    if (cwick_safetensors_get(&m->saf, name, &t, &e) != CWICK_OK) {
        cwick_error_set(&e, CWICK_ERR_CONTRACT, "Muse-Glimmer: missing %s", name);
        CWICK_INFO("init", "Muse-Glimmer: missing tensor %s", name);
        return NULL;
    }
    return t.data;
}

/* BF16 vector -> f32, for the handful of small norm weights that are used as
 * f32 by the norm kernels. */
static float *mg_f32_vec(mg_model *m, const char *fmt, ...) {
    char name[256];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(name, sizeof(name), fmt, ap);
    va_end(ap);
    cwick_st_tensor t;
    cwick_error e;
    cwick_error_clear(&e);
    if (cwick_safetensors_get(&m->saf, name, &t, &e) != CWICK_OK) {
        CWICK_INFO("init", "Muse-Glimmer: missing tensor %s", name);
        return NULL;
    }
    size_t n = (size_t)(t.rows * t.cols);
    float *v = (float *)calloc(n ? n : 1, sizeof(float));
    if (!v) return NULL;
    const uint16_t *src = (const uint16_t *)t.data;
    for (size_t i = 0; i < n; i++) v[i] = cwick_bf16_to_f32(src[i]);
    return v;
}

/* Centred norm weights: 1 + f32(bf16(w)), converted once at load. */
static float *mg_f32_centered(mg_model *m, const char *fmt, ...) {
    char name[256];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(name, sizeof(name), fmt, ap);
    va_end(ap);
    cwick_st_tensor t;
    cwick_error e;
    cwick_error_clear(&e);
    if (cwick_safetensors_get(&m->saf, name, &t, &e) != CWICK_OK) {
        CWICK_INFO("init", "Muse-Glimmer: missing tensor %s", name);
        return NULL;
    }
    size_t n = (size_t)(t.rows * t.cols);
    float *v = (float *)cwick_xmalloc((n ? n : 1) * sizeof(float));
    const uint16_t *src = (const uint16_t *)t.data;
    for (size_t i = 0; i < n; i++)
        v[i] = 1.0f + cwick_bf16_to_f32(src[i]);
    return v;
}

/* ---- config ---------------------------------------------------------- */

static const json_value *jget(const json_value *o, const char *k) {
    return cwick_json_get((json_value *)o, k);
}
static int64_t jint(const json_value *o, const char *k, int64_t d) {
    return cwick_json_int((json_value *)jget(o, k), d);
}
static double jnum(const json_value *o, const char *k, double d) {
    return cwick_json_num((json_value *)jget(o, k), d);
}
static const char *jstr(const json_value *o, const char *k) {
    return cwick_json_str((json_value *)jget(o, k));
}

cwick_status mg_spec_fill(void *rootv, void *cfgv, const char *dir,
                          cwick_model_spec *spec, cwick_error *err) {
    json_value *root = (json_value *)rootv;
    json_value *cfg = (json_value *)cfgv;
    if (!root || !cfg || !spec) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT, "muse: bad config");
        return CWICK_ERR_ARGUMENT;
    }
    if (!jstr(root, "architectures") && !jget(root, "text_config")) {
        cwick_error_set(err, CWICK_ERR_CONTRACT, "muse: not a Muse-Glimmer config");
        return CWICK_ERR_CONTRACT;
    }
    memset(spec, 0, sizeof(*spec));
    snprintf(spec->model_type, sizeof(spec->model_type), "%s",
             jstr(root, "model_type") ? jstr(root, "model_type") : "muse_glimmer");
    snprintf(spec->dtype, sizeof(spec->dtype), "%s",
             jstr(root, "dtype") ? jstr(root, "dtype") : "bfloat16");
    spec->quant = CWICK_QUANT_BF16;
    spec->hidden_size = jint(cfg, "hidden_size", 6656);
    spec->intermediate_size = jint(cfg, "intermediate_size", 19968);
    spec->num_hidden_layers = jint(cfg, "num_hidden_layers", 52);
    spec->vocab_size = jint(cfg, "vocab_size", 202048);
    spec->max_position_embeddings = jint(cfg, "max_position_embeddings", 1048576);
    spec->num_attention_heads = jint(cfg, "num_attention_heads", 32);
    spec->num_key_value_heads = jint(cfg, "num_key_value_heads", 2);
    spec->head_dim = jint(cfg, "head_dim",
                          spec->num_attention_heads > 0
                              ? spec->hidden_size / spec->num_attention_heads
                              : 128);
    spec->qk_head_dim = spec->head_dim;
    spec->rms_norm_eps_f = (float)jnum(cfg, "rms_norm_eps", 1e-5);
    spec->bos_token_id = jint(cfg, "bos_token_id", MG_TOK_BOS);
    spec->eos_token_id = jint(cfg, "eos_token_id",
                              jget(cfg, "eos_token_id") &&
                              cwick_json_array_len((json_value *)jget(cfg, "eos_token_id"))
                                  ? cwick_json_int(cwick_json_array_at(
                                        (json_value *)jget(cfg, "eos_token_id"), 0), MG_TOK_EOS)
                                  : MG_TOK_EOS);
    spec->pad_token_id = jint(cfg, "pad_token_id", MG_TOK_PAD);
    spec->eos_ids[0] = MG_TOK_EOS;
    spec->eos_ids[1] = MG_TOK_EOT;
    spec->n_eos = 2;
    spec->act_silu = true;
    spec->num_experts = 0;
    spec->num_experts_per_token = 0;
    spec->layers = NULL;
    /* vision */
    json_value *vc = (json_value *)jget(root, "vision_config");
    spec->vision_hidden = jint(vc, "hidden_size", 1536);
    spec->vision_inter = jint(vc, "intermediate_size", 8960);
    spec->vision_layers = jint(vc, "num_hidden_layers", 50);
    spec->vision_heads = jint(vc, "num_attention_heads", 16);
    spec->vision_patch_size = jint(vc, "patch_size", 14);
    spec->vision_merge = jint(vc, "merge_size", 2);
    spec->vision_image_size = jint(vc, "max_position_embeddings", 1024);
    spec->vision_image_token_id = jint(root, "image_token_id", MG_TOK_PATCH);
    (void)dir;
    return CWICK_OK;
}

/* ---- open / close ---------------------------------------------------- */

static int mg_load_text(mg_model *m, cwick_error *err) {
    const char *base = "model.language_model";
    m->embed = (const uint16_t *)mg_w(m, "%s.embed_tokens.weight", base);
    m->head = (const uint16_t *)mg_w(m, "lm_head.weight");
    m->final_norm = mg_f32_vec(m, "%s.norm.weight", base);
    if (!m->embed || !m->head || !m->final_norm) {
        cwick_error_set(err, CWICK_ERR_CONTRACT, "Muse-Glimmer: text weights incomplete");
        return -1;
    }
    for (int64_t l = 0; l < m->L; l++) {
        mg_layer *L = &m->layers[l];
        L->q = (const uint16_t *)mg_w(m, "%s.layers.%lld.self_attn.q_proj.weight", base, (long long)l);
        L->k = (const uint16_t *)mg_w(m, "%s.layers.%lld.self_attn.k_proj.weight", base, (long long)l);
        L->v = (const uint16_t *)mg_w(m, "%s.layers.%lld.self_attn.v_proj.weight", base, (long long)l);
        L->o = (const uint16_t *)mg_w(m, "%s.layers.%lld.self_attn.o_proj.weight", base, (long long)l);
        L->gate = (const uint16_t *)mg_w(m, "%s.layers.%lld.self_attn.gate_proj.weight", base, (long long)l);
        L->mlp_gate = (const uint16_t *)mg_w(m, "%s.layers.%lld.mlp.gate_proj.weight", base, (long long)l);
        L->mlp_up = (const uint16_t *)mg_w(m, "%s.layers.%lld.mlp.up_proj.weight", base, (long long)l);
        L->mlp_down = (const uint16_t *)mg_w(m, "%s.layers.%lld.mlp.down_proj.weight", base, (long long)l);
        L->in_norm = (const uint16_t *)mg_w(m, "%s.layers.%lld.input_layernorm.weight", base, (long long)l);
        L->post_attn_norm = (const uint16_t *)mg_w(m, "%s.layers.%lld.post_attention_layernorm.weight", base, (long long)l);
        L->pre_ff_norm = (const uint16_t *)mg_w(m, "%s.layers.%lld.pre_feedforward_layernorm.weight", base, (long long)l);
        L->post_ff_norm = (const uint16_t *)mg_w(m, "%s.layers.%lld.post_feedforward_layernorm.weight", base, (long long)l);
        L->in_norm_c = mg_f32_centered(m, "%s.layers.%lld.input_layernorm.weight", base, (long long)l);
        L->post_attn_norm_c = mg_f32_centered(m, "%s.layers.%lld.post_attention_layernorm.weight", base, (long long)l);
        L->pre_ff_norm_c = mg_f32_centered(m, "%s.layers.%lld.pre_feedforward_layernorm.weight", base, (long long)l);
        L->post_ff_norm_c = mg_f32_centered(m, "%s.layers.%lld.post_feedforward_layernorm.weight", base, (long long)l);
        if (!L->q || !L->k || !L->v || !L->o || !L->gate || !L->mlp_gate ||
            !L->mlp_up || !L->mlp_down || !L->in_norm || !L->post_attn_norm ||
            !L->pre_ff_norm || !L->post_ff_norm || !L->in_norm_c ||
            !L->post_attn_norm_c || !L->pre_ff_norm_c || !L->post_ff_norm_c) {
            cwick_error_set(err, CWICK_ERR_CONTRACT,
                            "Muse-Glimmer: layer %lld weights incomplete",
                            (long long)l);
            return -1;
        }
    }
    return 0;
}

static int mg_load_vision(mg_model *m, cwick_error *err) {
    m->v_patch_embed = (const uint16_t *)mg_w(m, "model.vision_tower.patch_embedder.patch_embedding.weight");
    m->v_pos_embed = (const uint16_t *)mg_w(m, "model.vision_tower.patch_embedder.position_embedding_table.weight");
    m->v_adapter_fc1 = (const uint16_t *)mg_w(m, "model.vision_adapter.fc1.weight");
    m->v_adapter_fc2 = (const uint16_t *)mg_w(m, "model.vision_adapter.fc2.weight");
    m->v_proj = (const uint16_t *)mg_w(m, "model.vision_projection.weight");
    m->v_ln_pre_w = (const uint16_t *)mg_w(m, "model.vision_tower.ln_pre.weight");
    m->v_ln_pre_b = (const uint16_t *)mg_w(m, "model.vision_tower.ln_pre.bias");
    m->v_ln_post_w = (const uint16_t *)mg_w(m, "model.vision_tower.ln_post.weight");
    m->v_ln_post_b = (const uint16_t *)mg_w(m, "model.vision_tower.ln_post.bias");
    if (!m->v_patch_embed || !m->v_pos_embed || !m->v_adapter_fc1 ||
        !m->v_adapter_fc2 || !m->v_proj || !m->v_ln_pre_w || !m->v_ln_pre_b ||
        !m->v_ln_post_w || !m->v_ln_post_b) {
        cwick_error_set(err, CWICK_ERR_CONTRACT, "Muse-Glimmer: vision weights incomplete");
        return -1;
    }
    for (int64_t l = 0; l < m->vLayers; l++) {
        mg_vlayer *L = &m->vlayers[l];
        const char *p = "model.vision_tower.layers.%lld.";
        L->q = (const uint16_t *)mg_w(m, "model.vision_tower.layers.%lld.attn.q_proj.weight", (long long)l);
        L->k = (const uint16_t *)mg_w(m, "model.vision_tower.layers.%lld.attn.k_proj.weight", (long long)l);
        L->v = (const uint16_t *)mg_w(m, "model.vision_tower.layers.%lld.attn.v_proj.weight", (long long)l);
        L->o = (const uint16_t *)mg_w(m, "model.vision_tower.layers.%lld.attn.proj.weight", (long long)l);
        L->fc1 = (const uint16_t *)mg_w(m, "model.vision_tower.layers.%lld.mlp.fc1.weight", (long long)l);
        L->fc2 = (const uint16_t *)mg_w(m, "model.vision_tower.layers.%lld.mlp.fc2.weight", (long long)l);
        L->qb = (const uint16_t *)mg_w(m, "model.vision_tower.layers.%lld.attn.q_proj.bias", (long long)l);
        L->kb = (const uint16_t *)mg_w(m, "model.vision_tower.layers.%lld.attn.k_proj.bias", (long long)l);
        L->vb = (const uint16_t *)mg_w(m, "model.vision_tower.layers.%lld.attn.v_proj.bias", (long long)l);
        L->ob = (const uint16_t *)mg_w(m, "model.vision_tower.layers.%lld.attn.proj.bias", (long long)l);
        L->fc1b = (const uint16_t *)mg_w(m, "model.vision_tower.layers.%lld.mlp.fc1.bias", (long long)l);
        L->fc2b = (const uint16_t *)mg_w(m, "model.vision_tower.layers.%lld.mlp.fc2.bias", (long long)l);
        L->n1w = mg_f32_vec(m, "model.vision_tower.layers.%lld.norm1.weight", (long long)l);
        L->n1b = mg_f32_vec(m, "model.vision_tower.layers.%lld.norm1.bias", (long long)l);
        L->n2w = mg_f32_vec(m, "model.vision_tower.layers.%lld.norm2.weight", (long long)l);
        L->n2b = mg_f32_vec(m, "model.vision_tower.layers.%lld.norm2.bias", (long long)l);
        if (!L->q || !L->k || !L->v || !L->o || !L->fc1 || !L->fc2 ||
            !L->qb || !L->kb || !L->vb || !L->ob || !L->fc1b || !L->fc2b ||
            !L->n1w || !L->n1b || !L->n2w || !L->n2b) {
            cwick_error_set(err, CWICK_ERR_CONTRACT,
                            "Muse-Glimmer: vision layer %lld incomplete",
                            (long long)l);
            (void)p;
            return -1;
        }
    }
    return 0;
}

static void mg_rope_build(mg_model *m) {
    int64_t half = m->hd / 2;
    m->rope_cos = (float *)cwick_xmalloc((size_t)m->cap * (size_t)half * sizeof(float));
    m->rope_sin = (float *)cwick_xmalloc((size_t)m->cap * (size_t)half * sizeof(float));
    for (int64_t p = 0; p < m->cap; p++) {
        for (int64_t i = 0; i < half; i++) {
            double inv = 1.0 / pow((double)m->rope_theta,
                                   (double)(2 * i) / (double)m->hd);
            double f = (double)p * inv;
            m->rope_cos[p * half + i] = (float)cos(f);
            m->rope_sin[p * half + i] = (float)sin(f);
        }
    }
}

int mg_model_open(mg_model *m, const char *root, int64_t capacity,
                  cwick_error *err) {
    memset(m, 0, sizeof(*m));
    snprintf(m->root, sizeof(m->root), "%s", root ? root : "");
    if (cwick_safetensors_open(root, &m->saf, err) != CWICK_OK) return -1;

    char path[1200];
    snprintf(path, sizeof(path), "%s/config.json", root);
    char *text = NULL;
    size_t len = 0;
    if (cwick_read_file(path, &text, &len) != 0) {
        cwick_error_set(err, CWICK_ERR_IO, "Muse-Glimmer: cannot read %s", path);
        cwick_safetensors_close(&m->saf);
        return -1;
    }
    cwick_error e;
    cwick_error_clear(&e);
    json_value *cfgroot = cwick_json_parse(text, len, &e);
    free(text);
    if (!cfgroot) {
        cwick_error_set(err, CWICK_ERR_PARSE, "Muse-Glimmer: config.json is not valid JSON");
        cwick_safetensors_close(&m->saf);
        return -1;
    }
    json_value *tc = (json_value *)jget(cfgroot, "text_config");
    if (!tc) tc = cfgroot;
    json_value *vc = (json_value *)jget(cfgroot, "vision_config");

    m->H = jint(tc, "hidden_size", 6656);
    m->inter = jint(tc, "intermediate_size", 19968);
    m->L = jint(tc, "num_hidden_layers", 52);
    m->V = jint(tc, "vocab_size", 202048);
    m->n_heads = jint(tc, "num_attention_heads", 32);
    m->n_kv = jint(tc, "num_key_value_heads", 2);
    m->hd = jint(tc, "head_dim", m->n_heads ? m->H / m->n_heads : 128);
    m->rms_eps = (float)jnum(tc, "rms_norm_eps", 1e-5);
    m->post_eps = (float)jnum(tc, "post_norm_eps", 1e-8);
    m->rope_theta = (float)jnum(tc, "rope_parameters", 0.0);
    if (m->rope_theta <= 0.0f) {
        json_value *rp = (json_value *)jget(tc, "rope_parameters");
        m->rope_theta = (float)(rp ? jnum(rp, "rope_theta", 500000.0) : 500000.0);
    }
    m->qk_scale = (float)jnum(tc, "qk_scale_factor", 3.87);
    m->logit_mult = (float)jnum(tc, "output_multiplier", 0.19611613513818404);
    m->logit_softcap = (float)jnum(tc, "final_logit_softcapping", 20.0);
    m->window = jint(tc, "sliding_window", 2048);

    m->vH = jint(vc, "hidden_size", 1536);
    m->vI = jint(vc, "intermediate_size", 8960);
    m->vLayers = jint(vc, "num_hidden_layers", 50);
    m->vHeads = jint(vc, "num_attention_heads", 16);
    m->vhd = m->vHeads ? m->vH / m->vHeads : 96;
    m->vPatch = jint(vc, "patch_size", 14);
    m->vTemporal = jint(vc, "patch_temporal", 2);
    m->vMerge = jint(vc, "merge_size", 2);
    m->vPosSide = jint(vc, "pos_emb_height", 32);
    m->vWindowPatch = jint(vc, "pos_emb_height", 32);
    m->vOut = jint(cfgroot, "out_hidden_size", 6144);
    m->vProj = jint(cfgroot, "projector_hidden_size", 4096);

    /* Per-layer schedule. The published pattern is three sliding layers then
     * one full (NoPE) layer; read it rather than assume the stride. */
    json_value *lt = (json_value *)jget(tc, "layer_types");
    json_value *lrt = (json_value *)jget(tc, "layer_rope_theta");
    for (int64_t l = 0; l < m->L; l++) {
        const char *ty = cwick_json_str(cwick_json_array_at(lt, (size_t)l));
        m->layers[l].sliding = ty && strcmp(ty, "sliding_attention") == 0;
        double theta = cwick_json_num(cwick_json_array_at(lrt, (size_t)l), 500000.0);
        m->layers[l].nope = theta == 0.0;
    }
    cwick_json_free(cfgroot);

    if (m->L <= 0 || m->L > MG_MAX_LAYERS || m->vLayers <= 0 ||
        m->vLayers > MG_MAX_VLAYERS) {
        cwick_error_set(err, CWICK_ERR_CONTRACT, "Muse-Glimmer: unsupported layer count");
        cwick_safetensors_close(&m->saf);
        return -1;
    }

    if (mg_load_text(m, err) != 0 || mg_load_vision(m, err) != 0) {
        cwick_safetensors_close(&m->saf);
        return -1;
    }

    int64_t cap = capacity > 0 ? capacity : 32768;
    if (cap > 131072) cap = 131072;   /* KV is held in f32 for cblas */
    m->cap = cap;
    m->kv_layer_bytes = (int64_t)m->n_kv * cap * m->hd;
    /* Each K and V layer starts on its own page and the arena is page
     * aligned, so the device decode path can wrap every layer as one
     * no-copy Metal buffer without sharing a page with its neighbour. */
    size_t kv_slot = ((size_t)m->kv_layer_bytes * sizeof(float) + 4095u) &
                     ~(size_t)4095u;
    size_t arena = (size_t)m->L * 2u * kv_slot;
    size_t map_bytes = (arena + 4095u) & ~(size_t)4095u;
    void *map = mmap(NULL, map_bytes, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (map != MAP_FAILED) {
        m->kv_map = map;
        m->kv_map_bytes = map_bytes;
        m->kv_arena = (float *)map;
    } else {
        m->kv_arena = (float *)cwick_xmalloc(arena);
    }
    m->kc = (float **)calloc((size_t)m->L, sizeof(float *));
    m->vc = (float **)calloc((size_t)m->L, sizeof(float *));
    if (!m->kv_arena || !m->kc || !m->vc) {
        cwick_error_set(err, CWICK_ERR_MEMORY, "Muse-Glimmer: KV cache allocation failed");
        mg_model_close(m);
        return -1;
    }
    for (int64_t l = 0; l < m->L; l++) {
        size_t slot_f = kv_slot / sizeof(float);
        m->kc[l] = m->kv_arena + (size_t)(2u * (size_t)l) * slot_f;
        m->vc[l] = m->kc[l] + slot_f;
    }
    mg_rope_build(m);

    size_t row = (size_t)m->H;
    size_t int_row = (size_t)m->inter;
    size_t qrow = (size_t)m->n_heads * (size_t)m->hd;
    m->x = (float *)cwick_xmalloc((size_t)MG_CHUNK * row * sizeof(float));
    m->xn = (float *)cwick_xmalloc((size_t)MG_CHUNK * row * sizeof(float));
    m->q = (float *)mg_palloc((size_t)MG_CHUNK * qrow * sizeof(float));
    m->kg = (float *)mg_palloc((size_t)MG_CHUNK * (size_t)m->n_kv * (size_t)m->hd * sizeof(float));
    m->vg = (float *)mg_palloc((size_t)MG_CHUNK * (size_t)m->n_kv * (size_t)m->hd * sizeof(float));
    m->att = (float *)cwick_xmalloc((size_t)MG_CHUNK * qrow * sizeof(float));
    m->gate = (float *)mg_palloc((size_t)MG_CHUNK * qrow * sizeof(float));
    m->mlp_g = (float *)mg_palloc((size_t)MG_CHUNK * int_row * sizeof(float));
    m->mlp_u = (float *)mg_palloc((size_t)MG_CHUNK * int_row * sizeof(float));
    m->mlp_d = (float *)mg_palloc((size_t)MG_CHUNK * row * sizeof(float));
    m->score = (float *)cwick_xmalloc((size_t)128u * (size_t)cap * sizeof(float));
    m->logits = (float *)cwick_xmalloc((size_t)m->V * sizeof(float));
    m->vexp = (float *)cwick_xmalloc((size_t)int_row * sizeof(float));
    if (!m->x || !m->xn || !m->q || !m->kg || !m->vg || !m->att || !m->gate ||
        !m->mlp_g || !m->mlp_u || !m->mlp_d || !m->score || !m->logits ||
        !m->vexp) {
        cwick_error_set(err, CWICK_ERR_MEMORY, "Muse-Glimmer: scratch allocation failed");
        mg_model_close(m);
        return -1;
    }
    {
        const char *e = getenv("CWICK_MG_OUT_MAP");
        int mgo = !(e && *e && *e == '0');
        if (mgo) {
            const size_t chunk_q = (size_t)MG_CHUNK * qrow * sizeof(float);
            const size_t chunk_kv = (size_t)MG_CHUNK * (size_t)m->n_kv *
                                    (size_t)m->hd * sizeof(float);
            const size_t chunk_h = (size_t)MG_CHUNK * row * sizeof(float);
            const size_t chunk_i = (size_t)MG_CHUNK * int_row * sizeof(float);
            cwick_metal_mg_out_register(m->q, chunk_q);
            cwick_metal_mg_out_register(m->kg, chunk_kv);
            cwick_metal_mg_out_register(m->vg, chunk_kv);
            cwick_metal_mg_out_register(m->gate, chunk_q);
            cwick_metal_mg_out_register(m->mlp_g, chunk_i);
            cwick_metal_mg_out_register(m->mlp_u, chunk_i);
            cwick_metal_mg_out_register(m->mlp_d, chunk_h);
        }
    }
    m->opened = true;
    return 0;
}

void mg_model_close(mg_model *m) {
    if (!m) return;
    mg_gd_close(m);
    free(m->final_norm); m->final_norm = NULL;
    for (int64_t l = 0; l < m->L && l < MG_MAX_LAYERS; l++) {
        free(m->layers[l].in_norm_c);
        free(m->layers[l].post_attn_norm_c);
        free(m->layers[l].pre_ff_norm_c);
        free(m->layers[l].post_ff_norm_c);
        m->layers[l].in_norm_c = m->layers[l].post_attn_norm_c = NULL;
        m->layers[l].pre_ff_norm_c = m->layers[l].post_ff_norm_c = NULL;
    }
    for (int64_t l = 0; l < m->vLayers && l < MG_MAX_VLAYERS; l++) {
        free(m->vlayers[l].n1w); free(m->vlayers[l].n1b);
        free(m->vlayers[l].n2w); free(m->vlayers[l].n2b);
    }
    if (m->kv_map) munmap(m->kv_map, m->kv_map_bytes);
    else free(m->kv_arena);
    m->kv_map = NULL; m->kv_map_bytes = 0; m->kv_arena = NULL;
    free(m->kc); free(m->vc); m->kc = m->vc = NULL;
    free(m->rope_cos); free(m->rope_sin); m->rope_cos = m->rope_sin = NULL;
    cwick_metal_mg_out_unregister(m->q);
    cwick_metal_mg_out_unregister(m->kg);
    cwick_metal_mg_out_unregister(m->vg);
    cwick_metal_mg_out_unregister(m->gate);
    cwick_metal_mg_out_unregister(m->mlp_g);
    cwick_metal_mg_out_unregister(m->mlp_u);
    cwick_metal_mg_out_unregister(m->mlp_d);
    free(m->x); free(m->xn); free(m->q); free(m->kg); free(m->vg);
    free(m->att); free(m->gate); free(m->mlp_g); free(m->mlp_u);
    free(m->mlp_d); free(m->score); free(m->logits); free(m->vexp);
    m->x = m->xn = m->q = m->kg = m->vg = m->att = m->gate = NULL;
    m->mlp_g = m->mlp_u = m->mlp_d = m->score = m->logits = m->vexp = NULL;
    if (m->saf.tensor_count) cwick_safetensors_close(&m->saf);
    m->opened = false;
}

void mg_model_reset(mg_model *m) {
    if (!m) return;
    m->pos = 0;
}

/* ---- numerics -------------------------------------------------------- */

static int mg_num_old(void) {
    static int m = -1;
    if (m < 0) {
        const char *e = getenv("CWICK_MG_OLDNUM");
        m = e && *e ? atoi(e) : 0;
    }
    return m;
}
static inline float mg_bf_slow(float v) {
    return cwick_bf16_to_f32(cwick_f32_to_bf16(v));
}

static inline float mg_bf(float v) {
    uint32_t u;
    memcpy(&u, &v, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    u &= 0xffff0000u;
    float out;
    memcpy(&out, &u, 4);
    return out;
}

#ifdef MG_NEON
/* Exact vector twin of cwick_f32_to_bf16: round-to-nearest-even to the top
 * 16 bits, leaving the result as f32 with the low half cleared. */
static inline float32x4_t mg_bfv(float32x4_t v) {
    uint32x4_t u = vreinterpretq_u32_f32(v);
    uint32x4_t one = vdupq_n_u32(1);
    uint32x4_t rnd = vaddq_u32(vdupq_n_u32(0x7fffu),
                               vandq_u32(vshrq_n_u32(u, 16), one));
    u = vandq_u32(vaddq_u32(u, rnd), vdupq_n_u32(0xffff0000u));
    return vreinterpretq_f32_u32(u);
}
static inline float mg_sumsq(const float *x, int64_t n) {
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        float32x4_t x0 = vld1q_f32(x + i);
        float32x4_t x1 = vld1q_f32(x + i + 4);
        float32x4_t x2 = vld1q_f32(x + i + 8);
        float32x4_t x3 = vld1q_f32(x + i + 12);
        a0 = vfmaq_f32(a0, x0, x0);
        a1 = vfmaq_f32(a1, x1, x1);
        a2 = vfmaq_f32(a2, x2, x2);
        a3 = vfmaq_f32(a3, x3, x3);
    }
    float32x4_t s = vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3));
    float sum = vaddvq_f32(s);
    for (; i < n; i++) sum += x[i] * x[i];
    return sum;
}
#endif

/* Centred RMSNorm (MuseGlimmerTextCenteredRMSNorm): f32, x * (1 + w).
 * w is the precomputed f32 centred weight. */
static void mg_cnorm_row(float *dst, const float *src, int64_t n,
                         const float *w, float eps) {
    if (mg_num_old() & 1) {
        double ss = 0.0;
        for (int64_t i = 0; i < n; i++) ss += (double)src[i] * (double)src[i];
        float inv = (float)(1.0 / sqrt(ss / (double)n + (double)eps));
        for (int64_t i = 0; i < n; i++) dst[i] = mg_bf_slow(src[i] * inv * w[i]);
        return;
    }
#ifdef MG_NEON
    float ss = mg_sumsq(src, n);
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    float32x4_t vinv = vdupq_n_f32(inv);
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        float32x4_t x0 = vmulq_f32(vmulq_f32(vld1q_f32(src + i), vinv),
                                   vld1q_f32(w + i));
        float32x4_t x1 = vmulq_f32(vmulq_f32(vld1q_f32(src + i + 4), vinv),
                                   vld1q_f32(w + i + 4));
        float32x4_t x2 = vmulq_f32(vmulq_f32(vld1q_f32(src + i + 8), vinv),
                                   vld1q_f32(w + i + 8));
        float32x4_t x3 = vmulq_f32(vmulq_f32(vld1q_f32(src + i + 12), vinv),
                                   vld1q_f32(w + i + 12));
        vst1q_f32(dst + i, mg_bfv(x0));
        vst1q_f32(dst + i + 4, mg_bfv(x1));
        vst1q_f32(dst + i + 8, mg_bfv(x2));
        vst1q_f32(dst + i + 12, mg_bfv(x3));
    }
    for (; i < n; i++) dst[i] = mg_bf(src[i] * inv * w[i]);
#else
    float ss = 0.0f;
    for (int64_t i = 0; i < n; i++) ss += src[i] * src[i];
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    for (int64_t i = 0; i < n; i++) dst[i] = mg_bf(src[i] * inv * w[i]);
#endif
}

/* Plain RMSNorm with an optional f32 weight (the final norm and the
 * weightless embed norm). */
static void mg_rms_row(float *dst, const float *src, int64_t n,
                       const float *w, float eps) {
    if (mg_num_old() & 1) {
        double ss = 0.0;
        for (int64_t i = 0; i < n; i++) ss += (double)src[i] * (double)src[i];
        float inv = (float)(1.0 / sqrt(ss / (double)n + (double)eps));
        if (w)
            for (int64_t i = 0; i < n; i++) dst[i] = mg_bf_slow(src[i] * inv * w[i]);
        else
            for (int64_t i = 0; i < n; i++) dst[i] = mg_bf_slow(src[i] * inv);
        return;
    }
#ifdef MG_NEON
    float ss = mg_sumsq(src, n);
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    float32x4_t vinv = vdupq_n_f32(inv);
    int64_t i = 0;
    if (w) {
        for (; i + 16 <= n; i += 16) {
            float32x4_t x0 = vmulq_f32(vmulq_f32(vld1q_f32(src + i), vinv),
                                       vld1q_f32(w + i));
            float32x4_t x1 = vmulq_f32(vmulq_f32(vld1q_f32(src + i + 4), vinv),
                                       vld1q_f32(w + i + 4));
            float32x4_t x2 = vmulq_f32(vmulq_f32(vld1q_f32(src + i + 8), vinv),
                                       vld1q_f32(w + i + 8));
            float32x4_t x3 = vmulq_f32(vmulq_f32(vld1q_f32(src + i + 12), vinv),
                                       vld1q_f32(w + i + 12));
            vst1q_f32(dst + i, mg_bfv(x0));
            vst1q_f32(dst + i + 4, mg_bfv(x1));
            vst1q_f32(dst + i + 8, mg_bfv(x2));
            vst1q_f32(dst + i + 12, mg_bfv(x3));
        }
        for (; i < n; i++) dst[i] = mg_bf(src[i] * inv * w[i]);
    } else {
        for (; i + 16 <= n; i += 16) {
            float32x4_t x0 = vmulq_f32(vld1q_f32(src + i), vinv);
            float32x4_t x1 = vmulq_f32(vld1q_f32(src + i + 4), vinv);
            float32x4_t x2 = vmulq_f32(vld1q_f32(src + i + 8), vinv);
            float32x4_t x3 = vmulq_f32(vld1q_f32(src + i + 12), vinv);
            vst1q_f32(dst + i, mg_bfv(x0));
            vst1q_f32(dst + i + 4, mg_bfv(x1));
            vst1q_f32(dst + i + 8, mg_bfv(x2));
            vst1q_f32(dst + i + 12, mg_bfv(x3));
        }
        for (; i < n; i++) dst[i] = mg_bf(src[i] * inv);
    }
#else
    float ss = 0.0f;
    for (int64_t i = 0; i < n; i++) ss += src[i] * src[i];
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    if (w)
        for (int64_t i = 0; i < n; i++) dst[i] = mg_bf(src[i] * inv * w[i]);
    else
        for (int64_t i = 0; i < n; i++) dst[i] = mg_bf(src[i] * inv);
#endif
}

/* One head of per-head Q/K RMSNorm, rounded to BF16. */
static void mg_head_norm(float *x, int64_t hd, float scale, float eps) {
    if (mg_num_old() & 1) {
        double ss = 0.0;
        for (int64_t d = 0; d < hd; d++) ss += (double)x[d] * x[d];
        float inv = (float)(1.0 / sqrt(ss / (double)hd + (double)eps));
        for (int64_t d = 0; d < hd; d++)
            x[d] = mg_bf_slow(x[d] * inv * scale);
        return;
    }
#ifdef MG_NEON
    float ss = mg_sumsq(x, hd);
    float inv = 1.0f / sqrtf(ss / (float)hd + eps);
    float32x4_t vinv = vdupq_n_f32(inv);
    float32x4_t vsc = vdupq_n_f32(scale);
    int64_t d = 0;
    for (; d + 8 <= hd; d += 8) {
        float32x4_t a = vmulq_f32(vmulq_f32(vld1q_f32(x + d), vinv), vsc);
        float32x4_t b = vmulq_f32(vmulq_f32(vld1q_f32(x + d + 4), vinv), vsc);
        vst1q_f32(x + d, mg_bfv(a));
        vst1q_f32(x + d + 4, mg_bfv(b));
    }
    for (; d < hd; d++) x[d] = mg_bf(x[d] * inv * scale);
#else
    float ss = 0.0f;
    for (int64_t d = 0; d < hd; d++) ss += x[d] * x[d];
    float inv = 1.0f / sqrtf(ss / (float)hd + eps);
    for (int64_t d = 0; d < hd; d++) x[d] = mg_bf(x[d] * inv * scale);
#endif
}

static void mg_rope_vec(float *v, int64_t heads, int64_t hd,
                        const float *cos, const float *sin) {
    int64_t half = hd / 2;
    int old = mg_num_old() & 2;
    for (int64_t h = 0; h < heads; h++) {
        float *x = v + h * hd;
        int64_t i = 0;
        if (old) {
            for (; i < half; i++) {
                float a = x[i], b = x[i + half];
                x[i] = a * cos[i] - b * sin[i];
                x[i + half] = b * cos[i] + a * sin[i];
            }
            continue;
        }
#ifdef MG_NEON
        for (; i + 8 <= half; i += 8) {
            float32x4_t a0 = vld1q_f32(x + i);
            float32x4_t a1 = vld1q_f32(x + i + 4);
            float32x4_t b0 = vld1q_f32(x + i + half);
            float32x4_t b1 = vld1q_f32(x + i + half + 4);
            float32x4_t c0 = vld1q_f32(cos + i), c1 = vld1q_f32(cos + i + 4);
            float32x4_t s0 = vld1q_f32(sin + i), s1 = vld1q_f32(sin + i + 4);
            vst1q_f32(x + i, vsubq_f32(vmulq_f32(a0, c0), vmulq_f32(b0, s0)));
            vst1q_f32(x + i + 4, vsubq_f32(vmulq_f32(a1, c1), vmulq_f32(b1, s1)));
            vst1q_f32(x + i + half, vaddq_f32(vmulq_f32(b0, c0), vmulq_f32(a0, s0)));
            vst1q_f32(x + i + half + 4, vaddq_f32(vmulq_f32(b1, c1), vmulq_f32(a1, s1)));
        }
#endif
        for (; i < half; i++) {
            float a = x[i], b = x[i + half];
            x[i] = a * cos[i] - b * sin[i];
            x[i + half] = b * cos[i] + a * sin[i];
        }
    }
}

/* In-place BF16 rounding of a plain f32 buffer. */
static void mg_round_bf(float *v, int64_t n) {
    int64_t i = 0;
    if (mg_num_old() & 4) {
        for (; i < n; i++) v[i] = mg_bf_slow(v[i]);
        return;
    }
#ifdef MG_NEON
    for (; i + 16 <= n; i += 16) {
        vst1q_f32(v + i, mg_bfv(vld1q_f32(v + i)));
        vst1q_f32(v + i + 4, mg_bfv(vld1q_f32(v + i + 4)));
        vst1q_f32(v + i + 8, mg_bfv(vld1q_f32(v + i + 8)));
        vst1q_f32(v + i + 12, mg_bfv(vld1q_f32(v + i + 12)));
    }
#endif
    for (; i < n; i++) v[i] = mg_bf(v[i]);
}

/* One projection: rows x k -> rows x cols, rounding each output to BF16 the
 * way the checkpoint's BF16 linears do. */
static void mg_proj(float *out, int64_t rows, int64_t k, int64_t cols,
                    const float *in, const uint16_t *w) {
    cwick_gemm_bf16(out, rows, k, cols, in, w);
    mg_round_bf(out, rows * cols);
}

/* One projection through the device when it is eligible, else the CPU GEMM.
 * Rounding to BF16 happens here either way, matching the checkpoint linears. */
static void mg_linear(float *out, int64_t rows, int64_t k, int64_t cols,
                      const float *in, const uint16_t *w, bool allow_gpu) {
    if (allow_gpu && rows >= 16) {
        void *vb = cwick_metal_gemm_bf16_batch_begin();
        if (vb) cwick_metal_gemm_bf16_batch_set_round(vb, 1);
        if (vb && cwick_metal_gemm_bf16_batch_add(vb, w, in, out, k, cols, rows) &&
            cwick_metal_gemm_bf16_batch_end(vb)) {
            return;   /* rounded on the device in the same command buffer */
        }
    }
    if (allow_gpu && rows == 1) {
        void *b = cwick_metal_bf16_batch_begin();
        if (b && cwick_metal_bf16_batch_add(b, w, in, out, k, cols) &&
            cwick_metal_bf16_batch_end(b)) {
            mg_round_bf(out, cols);
            return;
        }
    }
    cwick_gemm_bf16(out, rows, k, cols, in, w);
    mg_round_bf(out, rows * cols);
}

typedef struct {
    float *out;
    int64_t k;
    int64_t cols;
    const float *in;
    const uint16_t *w;
} mg_gemv_item;

static void mg_proj_group(float *out0, const uint16_t *w0,
                          float *out1, const uint16_t *w1,
                          float *out2, const uint16_t *w2,
                          float *out3, const uint16_t *w3,
                          int64_t k, const float *in,
                          int64_t c0, int64_t c1, int64_t c2, int64_t c3) {
    cwick_gemv_bf16_item it[4];
    memset(it, 0, sizeof(it));
    int n = 0;
    it[n].out = out0; it[n].k = k; it[n].cols = c0; it[n].in = in; it[n].w_bf16 = w0; n++;
    it[n].out = out1; it[n].k = k; it[n].cols = c1; it[n].in = in; it[n].w_bf16 = w1; n++;
    if (w2) { it[n].out = out2; it[n].k = k; it[n].cols = c2; it[n].in = in; it[n].w_bf16 = w2; n++; }
    if (w3) { it[n].out = out3; it[n].k = k; it[n].cols = c3; it[n].in = in; it[n].w_bf16 = w3; n++; }
    /* One Metal command buffer for the whole sublayer when eligible. */
    void *gb = mg_gpu_enabled() ? cwick_metal_bf16_batch_begin() : NULL;
    int gpu_done = 0;
    if (gb) {
        int ok = 1;
        for (int j = 0; j < n; j++)
            if (!cwick_metal_bf16_batch_add(gb, it[j].w_bf16, it[j].in,
                                            it[j].out, it[j].k, it[j].cols))
                ok = 0;
        gpu_done = ok && cwick_metal_bf16_batch_end(gb);
    }
    if (!gpu_done) cwick_gemv_bf16_group(it, n);
    float *outs[4] = {out0, out1, out2, out3};
    int64_t cs[4] = {c0, c1, c2, c3};
    for (int j = 0; j < n; j++) mg_round_bf(outs[j], cs[j]);
}

/* Prefill GEMM batch: rows >= 16 and an output width that is a multiple of
 * 64, which every projection in this checkpoint satisfies. Returns a batch
 * whose end() decides whether the GPU wrote the results. */
typedef struct {
    void *batch;
    int ok;
} mg_gpu_batch;

static int mg_gpu_gemm_enabled(void) {
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("CWICK_MG_GPU_GEMM");
        on = !(e && *e && *e == '0');
    }
    return on;
}

static void mg_gpu_gemm_begin(mg_gpu_batch *g, bool allow) {
    g->batch = (allow && mg_gpu_enabled() && mg_gpu_gemm_enabled())
                   ? cwick_metal_gemm_bf16_batch_begin() : NULL;
    if (g->batch) cwick_metal_gemm_bf16_batch_set_round(g->batch, 1);
    g->ok = g->batch != NULL;
}
static void mg_gpu_gemm_add(mg_gpu_batch *g, const void *w, const float *x,
                            float *out, int64_t k, int64_t cols, int64_t rows) {
    if (g->ok && !cwick_metal_gemm_bf16_batch_add(g->batch, w, x, out, k, cols,
                                                  rows))
        g->ok = 0;
}

/* Softmax over scores[0..n). */
static void mg_softmax(float *s, int64_t n) {
    float mx = -1e30f;
    for (int64_t i = 0; i < n; i++) if (s[i] > mx) mx = s[i];
    double sum = 0.0;
    for (int64_t i = 0; i < n; i++) {
        float e = expf(s[i] - mx);
        s[i] = e;
        sum += e;
    }
    float inv = (float)(1.0 / sum);
    for (int64_t i = 0; i < n; i++) s[i] *= inv;
}

/* Attention for one layer over `rows` queries at positions pos0..pos0+rows-1.
 * Q/att are [rows][n_heads*hd]; K/V are the layer cache [n_kv][cap][hd].
 * The score and output products are GEMMs (Q and the head's K/V are regular
 * matrices with a row stride), because the scalar walk was 6x slower on the
 * prefill shapes. */
static void mg_attention(mg_model *m, int64_t l, int64_t rows, int64_t pos0) {
    const int64_t nh = m->n_heads, nkv = m->n_kv, hd = m->hd;
    const int64_t group = nh / nkv;
    const int64_t qstride = nh * hd;
    const int64_t khi = pos0 + rows;              /* exclusive */
    int64_t klo = 0;
    if (m->layers[l].sliding && m->window > 0) {
        klo = pos0 - (m->window - 1);
        if (klo < 0) klo = 0;
    }
    const int64_t nk = khi - klo;
    const float scale = 1.0f / sqrtf((float)hd);
    /* GPU flash-attention path for prefill chunks; CWICK_MG_ATTN_GPU=0 keeps
     * the CPU tiles for A/B and for a numerical complaint. */
    static int attn_gpu = -1;
    if (attn_gpu < 0) {
        const char *e = getenv("CWICK_MG_ATTN_GPU");
        attn_gpu = !(e && *e && *e == '0');
    }
    if (attn_gpu && rows >= 8 &&
        cwick_metal_mg_attn(m->q, m->kc[l], m->vc[l], m->att, rows, pos0,
                            m->cap, (int)nh, (int)nkv, (int)hd,
                            (m->layers[l].sliding && m->window > 0)
                                ? (int)m->window : 0,
                            scale))
        return;
    float *kc = m->kc[l];
    float *vc = m->vc[l];
    /* Query tiles keep the score matrix at 128 x keys regardless of the
     * prefill chunk, which is what lets a large chunk stay affordable at a
     * 128K context. */
    const int64_t QT = 128;
    for (int64_t h = 0; h < nh; h++) {
        int64_t kvh = h / group;
        float *K = kc + (size_t)kvh * (size_t)m->cap * (size_t)hd;
        float *V = vc + (size_t)kvh * (size_t)m->cap * (size_t)hd;
        float *S = m->score;
        for (int64_t q0 = 0; q0 < rows; q0 += QT) {
            int64_t qn = rows - q0 < QT ? rows - q0 : QT;
            if (qn > 1) {
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                            (int)qn, (int)nk, (int)hd, scale,
                            m->q + q0 * qstride + h * hd, (int)qstride,
                            K + (size_t)klo * (size_t)hd, (int)hd,
                            0.0f, S, (int)nk);
            } else {
                const float *q = m->q + q0 * qstride + h * hd;
                for (int64_t j = 0; j < nk; j++) {
                    const float *k = K + (size_t)(klo + j) * (size_t)hd;
                    float acc = 0.0f;
                    for (int64_t d = 0; d < hd; d++) acc += q[d] * k[d];
                    S[j] = acc * scale;
                }
            }
            for (int64_t r = 0; r < qn; r++) {
                int64_t absp = pos0 + q0 + r;
                float *sr = S + r * nk;
                for (int64_t j = 0; j < nk; j++) {
                    int64_t kp = klo + j;
                    if (kp > absp || (m->layers[l].sliding && m->window > 0 &&
                                      absp - kp >= m->window))
                        sr[j] = -1e30f;
                }
                mg_softmax(sr, nk);
            }
            if (qn > 1) {
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                            (int)qn, (int)hd, (int)nk, 1.0f,
                            S, (int)nk,
                            V + (size_t)klo * (size_t)hd, (int)hd,
                            0.0f, m->att + q0 * qstride + h * hd, (int)qstride);
            } else {
                float *out = m->att + q0 * qstride + h * hd;
                for (int64_t d = 0; d < hd; d++) out[d] = 0.0f;
                for (int64_t j = 0; j < nk; j++) {
                    float p = S[j];
                    if (p == 0.0f) continue;
                    const float *v = V + (size_t)(klo + j) * (size_t)hd;
                    for (int64_t d = 0; d < hd; d++) out[d] += p * v[d];
                }
            }
        }
    }
}

/* ---- forward --------------------------------------------------------- */

static int mg_forward_chunk(mg_model *m, const uint32_t *ids, int64_t rows,
                            int64_t pos0, float *const *embeds,
                            float *logits_out, cwick_error *err,
                            bool want_logits) {
    const int64_t H = m->H, inter = m->inter, nh = m->n_heads, nkv = m->n_kv, hd = m->hd;
    /* The MMA prefill kernel's accumulation is close enough for text but
     * visibly degrades large-magnitude vision rows (an image description went
     * from correct to "distorted ghosting" with it on). Media chunks stay on
     * the CPU GEMM; text chunks keep the GPU. */
    bool has_media = false;
    for (int64_t r = 0; r < rows; r++)
        if (embeds && embeds[r]) has_media = true;
    /* Vision chunks use the same MMA kernel as text (verified against a known
     * image); CWICK_MG_GPU_MEDIA=0 keeps them on the CPU for an A/B. */
    static int gpu_media = -1;
    if (gpu_media < 0) {
        const char *e = getenv("CWICK_MG_GPU_MEDIA");
        gpu_media = !(e && *e && *e == '0');
    }
    if (gpu_media) has_media = false;
    const int64_t qrow = nh * hd, kvrow = nkv * hd, half = hd / 2;
    const int64_t pos_end = pos0 + rows;

    int prof = mg_prof_on();
    double pt[16]; for (int i = 0; i < 16; i++) pt[i] = 0;
    double t0 = prof ? mg_now() : 0;
    for (int64_t r = 0; r < rows; r++) {
        float *x = m->x + r * H;
        const float *row;
        if (embeds && embeds[r]) {
            row = embeds[r];
            memcpy(x, row, (size_t)H * sizeof(float));
        } else {
            const uint16_t *er = m->embed + (size_t)ids[r] * (size_t)H;
#ifdef MG_NEON
            int64_t j = 0;
            for (; j + 8 <= H; j += 8) {
                uint16x8_t h = vld1q_u16(er + j);
                vst1q_f32(x + j, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h), 16)));
                vst1q_f32(x + j + 4, vreinterpretq_f32_u32(vshll_high_n_u16(h, 16)));
            }
            for (; j < H; j++) x[j] = cwick_bf16_to_f32(er[j]);
#else
            for (int64_t j = 0; j < H; j++) x[j] = cwick_bf16_to_f32(er[j]);
#endif
        }
        mg_rms_row(x, x, H, NULL, m->rms_eps);
    }
    if (prof) { double t = mg_now(); pt[0] += t - t0; t0 = t; }

    for (int64_t l = 0; l < m->L; l++) {
        mg_layer *L = &m->layers[l];
        /* input norm */
        for (int64_t r = 0; r < rows; r++)
            mg_cnorm_row(m->xn + r * H, m->x + r * H, H, L->in_norm_c, m->rms_eps);
        if (prof) { double t = mg_now(); pt[1] += t - t0; t0 = t; }
        /* q/k/v/gate */
        if (rows == 1) {
            mg_proj_group(m->q, L->q, m->kg, L->k, m->vg, L->v, m->gate, L->gate,
                          H, m->xn, qrow, kvrow, kvrow, qrow);
        } else {
            mg_gpu_batch gb;
            mg_gpu_gemm_begin(&gb, !has_media);
            if (gb.ok) {
                mg_gpu_gemm_add(&gb, L->q, m->xn, m->q, H, qrow, rows);
                mg_gpu_gemm_add(&gb, L->k, m->xn, m->kg, H, kvrow, rows);
                mg_gpu_gemm_add(&gb, L->v, m->xn, m->vg, H, kvrow, rows);
                mg_gpu_gemm_add(&gb, L->gate, m->xn, m->gate, H, qrow, rows);
            }
            int gpu_done = gb.ok &&
                           cwick_metal_gemm_bf16_batch_end(gb.batch);
            if (!gpu_done) {
                mg_proj(m->q, rows, H, qrow, m->xn, L->q);
                mg_proj(m->kg, rows, H, kvrow, m->xn, L->k);
                mg_proj(m->vg, rows, H, kvrow, m->xn, L->v);
                mg_proj(m->gate, rows, H, qrow, m->xn, L->gate);
            }
        }
        if (prof) { double t = mg_now(); pt[2] += t - t0; t0 = t; }
        /* per-head Q/K RMS norm + qk scale, then RoPE unless NoPE */
        for (int64_t r = 0; r < rows; r++) {
            int64_t p = pos0 + r;
            float *q = m->q + r * qrow;
            float *k = m->kg + r * kvrow;
            for (int64_t h = 0; h < nh; h++)
                mg_head_norm(q + h * hd, hd, m->qk_scale, m->rms_eps);
            for (int64_t h = 0; h < nkv; h++)
                mg_head_norm(k + h * hd, hd, 1.0f, m->rms_eps);
            if (!L->nope) {
                const float *cs = m->rope_cos + (size_t)p * (size_t)half;
                const float *sn = m->rope_sin + (size_t)p * (size_t)half;
                mg_rope_vec(q, nh, hd, cs, sn);
                mg_rope_vec(k, nkv, hd, cs, sn);
            }
            /* store K/V for this position */
            for (int64_t h = 0; h < nkv; h++) {
                float *K = m->kc[l] + (size_t)h * (size_t)m->cap * (size_t)hd +
                           (size_t)p * (size_t)hd;
                float *V = m->vc[l] + (size_t)h * (size_t)m->cap * (size_t)hd +
                           (size_t)p * (size_t)hd;
                memcpy(K, m->kg + r * kvrow + h * hd, (size_t)hd * sizeof(float));
                memcpy(V, m->vg + r * kvrow + h * hd, (size_t)hd * sizeof(float));
            }
        }
        if (prof) { double t = mg_now(); pt[3] += t - t0; t0 = t; }
        mg_attention(m, l, rows, pos0);
        if (prof) { double t = mg_now(); pt[4] += t - t0; t0 = t; }
        /* output gate, then o_proj */
        int old_gate = mg_num_old() & 8;
        for (int64_t r = 0; r < rows; r++) {
            float *a = m->att + r * qrow;
            float *g = m->gate + r * qrow;
            if (old_gate) {
                for (int64_t j = 0; j < qrow; j++) {
                    float s = 1.0f / (1.0f + expf(-g[j]));
                    a[j] = mg_bf_slow(a[j] * s);
                }
                continue;
            }
            int nq = (int)qrow;
            for (int64_t j = 0; j < qrow; j++) m->vexp[j] = -g[j];
            vvexpf(m->vexp, m->vexp, &nq);
            int64_t j = 0;
#ifdef MG_NEON
            float32x4_t one = vdupq_n_f32(1.0f);
            for (; j + 16 <= qrow; j += 16) {
                float32x4_t e0 = vld1q_f32(m->vexp + j);
                float32x4_t e1 = vld1q_f32(m->vexp + j + 4);
                float32x4_t e2 = vld1q_f32(m->vexp + j + 8);
                float32x4_t e3 = vld1q_f32(m->vexp + j + 12);
                float32x4_t s0 = vdivq_f32(vld1q_f32(a + j), vaddq_f32(one, e0));
                float32x4_t s1 = vdivq_f32(vld1q_f32(a + j + 4), vaddq_f32(one, e1));
                float32x4_t s2 = vdivq_f32(vld1q_f32(a + j + 8), vaddq_f32(one, e2));
                float32x4_t s3 = vdivq_f32(vld1q_f32(a + j + 12), vaddq_f32(one, e3));
                vst1q_f32(a + j, mg_bfv(s0));
                vst1q_f32(a + j + 4, mg_bfv(s1));
                vst1q_f32(a + j + 8, mg_bfv(s2));
                vst1q_f32(a + j + 12, mg_bfv(s3));
            }
#endif
            for (; j < qrow; j++)
                a[j] = mg_bf(a[j] / (1.0f + m->vexp[j]));
        }
        if (prof) { double t = mg_now(); pt[5] += t - t0; t0 = t; }
        mg_linear(m->mlp_d, rows, qrow, H, m->att, L->o,
                  mg_gpu_enabled() && !has_media);
        if (prof) { double t = mg_now(); pt[6] += t - t0; t0 = t; }
        /* residual + post_attention_norm */
        for (int64_t r = 0; r < rows; r++) {
            float *x = m->x + r * H;
            mg_cnorm_row(m->xn, m->mlp_d + r * H, H, L->post_attn_norm_c, m->post_eps);
            int64_t j = 0;
#ifdef MG_NEON
            for (; j + 8 <= H; j += 8) {
                vst1q_f32(x + j, mg_bfv(vaddq_f32(vld1q_f32(x + j),
                                                   vld1q_f32(m->xn + j))));
                vst1q_f32(x + j + 4, mg_bfv(vaddq_f32(vld1q_f32(x + j + 4),
                                                       vld1q_f32(m->xn + j + 4))));
            }
            for (; j + 4 <= H; j += 4)
                vst1q_f32(x + j, mg_bfv(vaddq_f32(vld1q_f32(x + j),
                                                   vld1q_f32(m->xn + j))));
#endif
            for (; j < H; j++) x[j] = mg_bf(x[j] + m->xn[j]);
        }
        /* pre-ff norm */
        for (int64_t r = 0; r < rows; r++)
            mg_cnorm_row(m->xn + r * H, m->x + r * H, H, L->pre_ff_norm_c, m->rms_eps);
        if (prof) { double t = mg_now(); pt[7] += t - t0; t0 = t; }
        int mlp_fused = 0;
        if (rows > 1 && !has_media && mg_gpu_enabled() &&
            mg_gpu_gemm_enabled() &&
            cwick_metal_mg_mlp(m->mlp_d, L->mlp_gate, L->mlp_up, L->mlp_down,
                               m->xn, H, inter, rows))
            mlp_fused = 1;
        if (mlp_fused) {
            if (prof) { double t = mg_now(); pt[8] += t - t0; t0 = t; }
        } else {
        if (rows == 1) {
            mg_proj_group(m->mlp_g, L->mlp_gate, m->mlp_u, L->mlp_up,
                          NULL, NULL, NULL, NULL, H, m->xn, inter, inter, 0, 0);
        } else {
            mg_gpu_batch gb;
            mg_gpu_gemm_begin(&gb, !has_media);
            if (gb.ok) {
                mg_gpu_gemm_add(&gb, L->mlp_gate, m->xn, m->mlp_g, H, inter, rows);
                mg_gpu_gemm_add(&gb, L->mlp_up, m->xn, m->mlp_u, H, inter, rows);
            }
            int gpu_done = gb.ok &&
                           cwick_metal_gemm_bf16_batch_end(gb.batch);
            if (!gpu_done) {
                mg_proj(m->mlp_g, rows, H, inter, m->xn, L->mlp_gate);
                mg_proj(m->mlp_u, rows, H, inter, m->xn, L->mlp_up);
            }
        }
        if (prof) { double t = mg_now(); pt[8] += t - t0; t0 = t; }
        int old_silu = mg_num_old() & 8;
        for (int64_t r = 0; r < rows; r++) {
            const float *g = m->mlp_g + r * inter;
            float *u = m->mlp_u + r * inter;
            if (old_silu) {
                for (int64_t j = 0; j < inter; j++)
                    u[j] = mg_bf_slow((g[j] / (1.0f + expf(-g[j]))) * u[j]);
                continue;
            }
            int n = (int)inter;
            for (int64_t j = 0; j < inter; j++) m->vexp[j] = -g[j];
            vvexpf(m->vexp, m->vexp, &n);
            int64_t j = 0;
#ifdef MG_NEON
            float32x4_t one = vdupq_n_f32(1.0f);
            for (; j + 16 <= inter; j += 16) {
                float32x4_t g0 = vld1q_f32(g + j), g1 = vld1q_f32(g + j + 4);
                float32x4_t g2 = vld1q_f32(g + j + 8), g3 = vld1q_f32(g + j + 12);
                float32x4_t y0 = vdivq_f32(g0, vaddq_f32(one, vld1q_f32(m->vexp + j)));
                float32x4_t y1 = vdivq_f32(g1, vaddq_f32(one, vld1q_f32(m->vexp + j + 4)));
                float32x4_t y2 = vdivq_f32(g2, vaddq_f32(one, vld1q_f32(m->vexp + j + 8)));
                float32x4_t y3 = vdivq_f32(g3, vaddq_f32(one, vld1q_f32(m->vexp + j + 12)));
                vst1q_f32(u + j, mg_bfv(vmulq_f32(y0, vld1q_f32(u + j))));
                vst1q_f32(u + j + 4, mg_bfv(vmulq_f32(y1, vld1q_f32(u + j + 4))));
                vst1q_f32(u + j + 8, mg_bfv(vmulq_f32(y2, vld1q_f32(u + j + 8))));
                vst1q_f32(u + j + 12, mg_bfv(vmulq_f32(y3, vld1q_f32(u + j + 12))));
            }
#endif
            for (; j < inter; j++)
                u[j] = mg_bf((g[j] / (1.0f + m->vexp[j])) * u[j]);
        }
        if (prof) { double t = mg_now(); pt[9] += t - t0; t0 = t; }
        mg_linear(m->mlp_d, rows, inter, H, m->mlp_u, L->mlp_down,
                  mg_gpu_enabled() && !has_media);
        if (prof) { double t = mg_now(); pt[10] += t - t0; t0 = t; }
        }
        for (int64_t r = 0; r < rows; r++) {
            float *x = m->x + r * H;
            mg_cnorm_row(m->xn, m->mlp_d + r * H, H, L->post_ff_norm_c, m->post_eps);
            int64_t j = 0;
#ifdef MG_NEON
            for (; j + 8 <= H; j += 8) {
                vst1q_f32(x + j, mg_bfv(vaddq_f32(vld1q_f32(x + j),
                                                   vld1q_f32(m->xn + j))));
                vst1q_f32(x + j + 4, mg_bfv(vaddq_f32(vld1q_f32(x + j + 4),
                                                       vld1q_f32(m->xn + j + 4))));
            }
            for (; j + 4 <= H; j += 4)
                vst1q_f32(x + j, mg_bfv(vaddq_f32(vld1q_f32(x + j),
                                                   vld1q_f32(m->xn + j))));
#endif
            for (; j < H; j++) x[j] = mg_bf(x[j] + m->xn[j]);
        }
        if (prof) { double t = mg_now(); pt[11] += t - t0; t0 = t; }
        (void)pos_end;
    }

    if (prof) {
        double tot = pt[0]+pt[1]+pt[2]+pt[3]+pt[4]+pt[5]+pt[6]+pt[7]+pt[8]+pt[9]+pt[10]+pt[11];
        CWICK_INFO("muse-prof", "rows=%lld total=%.0fms embed=%.0f cnorm=%.0f qkvg=%.0f qknorm=%.0f attn=%.0f gate=%.0f oproj=%.0f preff=%.0f mlpup=%.0f silu=%.0f mlpdn=%.0f postff=%.0f",
            (long long)rows, tot*1e3, pt[0]*1e3,pt[1]*1e3,pt[2]*1e3,pt[3]*1e3,pt[4]*1e3,pt[5]*1e3,pt[6]*1e3,pt[7]*1e3,pt[8]*1e3,pt[9]*1e3,pt[10]*1e3,pt[11]*1e3);
        t0 = mg_now();
    }
    if (want_logits && logits_out) {
        float *last = m->x + (rows - 1) * H;
        mg_rms_row(m->xn, last, H, m->final_norm, m->rms_eps);
        mg_linear(m->logits, 1, H, m->V, m->xn, m->head, mg_gpu_enabled());
        const float mult = m->logit_mult / m->logit_softcap;
        const float cap = m->logit_softcap;
        for (int64_t i = 0; i < m->V; i++) {
            float v = m->logits[i] * mult;
            m->logits[i] = cap * tanhf(v);
        }
        memcpy(logits_out, m->logits, (size_t)m->V * sizeof(float));
    }
    (void)err;
    return 0;
}

int mg_model_forward(mg_model *m, const uint32_t *ids, int64_t n, int64_t pos0,
                     float *const *embeds, float *logits_out,
                     cwick_error *err) {
    if (!m || !m->opened) {
        cwick_error_set(err, CWICK_ERR_STATE, "Muse-Glimmer engine is not open");
        return -1;
    }
    if (n <= 0) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT, "Muse-Glimmer: empty forward");
        return -1;
    }
    if (pos0 + n > m->cap) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT,
                        "Muse-Glimmer: window %lld..%lld exceeds context %lld",
                        (long long)pos0, (long long)(pos0 + n), (long long)m->cap);
        return -1;
    }
    if (n == 1 && m->gdec && m->gdec->on &&
        (!embeds || !embeds[0]) && mg_gd_step(m, ids[0], pos0, logits_out)) {
        m->pos = pos0 + 1;
        return 0;
    }
    int64_t done = 0;
    while (done < n) {
        int64_t rows = n - done < MG_CHUNK ? n - done : MG_CHUNK;
        bool last = done + rows == n;
        float *const *emb_slice = embeds ? embeds + done : NULL;
        if (mg_forward_chunk(m, ids + done, rows, pos0 + done, emb_slice,
                             logits_out, err, last) != 0)
            return -1;
        done += rows;
    }
    m->pos = pos0 + n;
    return 0;
}

/* ---- device single-row decode (whole-step q35m) ---------------------- *
 * One decode token is encoded into the q35m command buffer: embedding norm,
 * every projection, Q/K norm + RoPE, KV append, attention, gated residual,
 * SwiGLU, final norm, LM head and the tanh softcap. Only the logits vector
 * crosses back to the host. The slow part of a 30B BF16 step is weight
 * bandwidth (~55.5 GiB per token), so the schedule is split every `split`
 * layers purely to stay inside the driver's per-command-buffer resource
 * budget; a boundary commits asynchronously and costs one wait at the end.
 * CWICK_MG_GDEC=0 keeps the CPU path (the A/B arm).
 */
enum { GD_Q, GD_K, GD_V, GD_O, GD_GATE, GD_MG, GD_MU, GD_MD, GD_N };

static int mg_gd_split(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("CWICK_MG_GDEC_SPLIT");
        v = e && *e ? atoi(e) : 13;
        if (v < 1) v = 0;
    }
    return v;
}

static int mg_gd_resolve(mg_gbuf *g, const void *p, int64_t rows, int64_t cols) {
    if (!g || !p) return 0;
    size_t bytes = (size_t)rows * (size_t)cols * sizeof(uint16_t);
    return q35m_resolve(p, bytes, &g->b, &g->o);
}

static void mg_gd_close(mg_model *m) {
    if (!m || !m->gdec) return;
    mg_gdec *g = m->gdec;
    if (g->arena) q35m_free(g->arena);
    if (g->normbuf) q35m_free(g->normbuf);
    if (g->ropebuf) q35m_free(g->ropebuf);
    int owned = g->owned;
    free(g);
    m->gdec = NULL;
    if (owned) q35m_shutdown();
}

static size_t mg_gd_off(size_t *cur, size_t bytes) {
    size_t o = (*cur + 255u) & ~(size_t)255u;
    *cur = o + bytes;
    return o;
}

static void mg_gd_open(mg_model *m) {
    const char *e = getenv("CWICK_MG_GDEC");
    if (e && *e && *e == '0') return;
    int owned = q35m_init();
    if (!owned && q35m_max_buffer() == 0) return;   /* no Metal device */
    if (!q35m_mg_init()) {
        if (owned) q35m_shutdown();
        return;
    }
    mg_gdec *g = (mg_gdec *)calloc(1, sizeof(*g));
    if (!g) {
        if (owned) q35m_shutdown();
        return;
    }
    g->owned = owned;
    int64_t qrow = m->n_heads * m->hd, kvrow = m->n_kv * m->hd;
    int64_t half = m->hd / 2;
    int ok = 1;
    for (int64_t l = 0; l < m->L && ok; l++) {
        const mg_layer *L = &m->layers[l];
        ok &= mg_gd_resolve(&g->w[l][GD_Q], L->q, qrow, m->H);
        ok &= mg_gd_resolve(&g->w[l][GD_K], L->k, kvrow, m->H);
        ok &= mg_gd_resolve(&g->w[l][GD_V], L->v, kvrow, m->H);
        ok &= mg_gd_resolve(&g->w[l][GD_O], L->o, m->H, qrow);
        ok &= mg_gd_resolve(&g->w[l][GD_GATE], L->gate, qrow, m->H);
        ok &= mg_gd_resolve(&g->w[l][GD_MG], L->mlp_gate, m->inter, m->H);
        ok &= mg_gd_resolve(&g->w[l][GD_MU], L->mlp_up, m->inter, m->H);
        ok &= mg_gd_resolve(&g->w[l][GD_MD], L->mlp_down, m->H, m->inter);
        ok &= q35m_resolve(m->kc[l], (size_t)m->kv_layer_bytes * sizeof(float),
                           &g->kc[l].b, &g->kc[l].o);
        ok &= q35m_resolve(m->vc[l], (size_t)m->kv_layer_bytes * sizeof(float),
                           &g->vc[l].b, &g->vc[l].o);
    }
    ok &= mg_gd_resolve(&g->embed, m->embed, m->V, m->H);
    ok &= mg_gd_resolve(&g->head, m->head, m->V, m->H);
    if (!ok) { m->gdec = g; mg_gd_close(m); return; }

    /* Norm weights in one shared buffer, 256-byte aligned slots. */
    size_t nslot = ((size_t)m->H * sizeof(float) + 255u) & ~(size_t)255u;
    size_t nbytes = ((size_t)(4 * m->L + 1) * nslot + 255u) & ~(size_t)255u;
    void *nh = NULL;
    g->normbuf = q35m_alloc(nbytes, 1, &nh);
    if (!g->normbuf) { m->gdec = g; mg_gd_close(m); return; }
    size_t cur = 0;
    for (int64_t l = 0; l < m->L; l++) {
        const mg_layer *L = &m->layers[l];
        g->n_in[l].b = g->normbuf; g->n_in[l].o = mg_gd_off(&cur, nslot);
        memcpy((char *)nh + g->n_in[l].o, L->in_norm_c, (size_t)m->H * 4);
        g->n_pa[l].b = g->normbuf; g->n_pa[l].o = mg_gd_off(&cur, nslot);
        memcpy((char *)nh + g->n_pa[l].o, L->post_attn_norm_c, (size_t)m->H * 4);
        g->n_pf[l].b = g->normbuf; g->n_pf[l].o = mg_gd_off(&cur, nslot);
        memcpy((char *)nh + g->n_pf[l].o, L->pre_ff_norm_c, (size_t)m->H * 4);
        g->n_po[l].b = g->normbuf; g->n_po[l].o = mg_gd_off(&cur, nslot);
        memcpy((char *)nh + g->n_po[l].o, L->post_ff_norm_c, (size_t)m->H * 4);
    }
    g->n_final.b = g->normbuf; g->n_final.o = mg_gd_off(&cur, nslot);
    memcpy((char *)nh + g->n_final.o, m->final_norm, (size_t)m->H * 4);

    /* RoPE tables in one shared buffer: [cap][half] cos then sin. */
    size_t rslot = (size_t)m->cap * (size_t)half * sizeof(float);
    size_t rbytes = 2u * rslot;
    void *rh = NULL;
    g->ropebuf = q35m_alloc(rbytes, 1, &rh);
    if (!g->ropebuf) { m->gdec = g; mg_gd_close(m); return; }
    memcpy(rh, m->rope_cos, rslot);
    memcpy((char *)rh + rslot, m->rope_sin, rslot);
    g->rope_cos.b = g->ropebuf; g->rope_cos.o = 0;
    g->rope_sin.b = g->ropebuf; g->rope_sin.o = rslot;

    /* One shared activation arena. */
    cur = 0;
    g->o_x = mg_gd_off(&cur, (size_t)m->H * 4);
    g->o_xn = mg_gd_off(&cur, (size_t)m->H * 4);
    g->o_q = mg_gd_off(&cur, (size_t)qrow * 4);
    g->o_kg = mg_gd_off(&cur, (size_t)kvrow * 4);
    g->o_vg = mg_gd_off(&cur, (size_t)kvrow * 4);
    g->o_gate = mg_gd_off(&cur, (size_t)qrow * 4);
    g->o_att = mg_gd_off(&cur, (size_t)qrow * 4);
    g->o_down = mg_gd_off(&cur, (size_t)m->H * 4);
    g->o_mg = mg_gd_off(&cur, (size_t)m->inter * 4);
    g->o_mu = mg_gd_off(&cur, (size_t)m->inter * 4);
    g->o_score = mg_gd_off(&cur, (size_t)m->n_heads * (size_t)m->cap * 4);
    g->o_part = mg_gd_off(&cur, (size_t)64 * (size_t)m->n_heads *
                                 (size_t)m->hd * 4);
    g->o_logits = mg_gd_off(&cur, (size_t)m->V * 4);
    g->arena_bytes = cur;
    g->arena = q35m_alloc(g->arena_bytes, 1, (void **)&g->arena_h);
    if (!g->arena) { m->gdec = g; mg_gd_close(m); return; }
    g->on = 1;
    m->gdec = g;
    CWICK_INFO("init", "Muse-Glimmer device decode: whole-step q35m, %lld "
               "layers, split=%d, arena %.1f MiB, %d Metal buffers",
               (long long)m->L, mg_gd_split(),
               (double)g->arena_bytes / (1024.0 * 1024.0), q35m_keep_count());
}

/* One token through the whole-step device schedule. Returns 1 with logits. */
static int mg_gd_step(mg_model *m, uint32_t id, int64_t pos, float *logits) {
    mg_gdec *g = m->gdec;
    const int64_t nh = m->n_heads, nkv = m->n_kv, hd = m->hd;
    const int64_t qrow = nh * hd, kvrow = nkv * hd, inter = m->inter;
    const int64_t cap = m->cap;
    const uint32_t H = (uint32_t)m->H, QR = (uint32_t)qrow;
    const uint32_t KVR = (uint32_t)kvrow, IN = (uint32_t)inter;
    const uint32_t V = (uint32_t)m->V, HD = (uint32_t)hd;
    const uint32_t NH = (uint32_t)nh, NKV = (uint32_t)nkv;
    const size_t half = (size_t)hd / 2;
    const uint32_t group = (uint32_t)(nh / nkv);
    const float att_scale = 1.0f / sqrtf((float)hd);
    const int split = mg_gd_split();
    void *ar = g->arena;
    float eps = m->rms_eps;

    if (!q35m_begin()) return 0;
    if (!q35m_embed(g->embed.b, g->embed.o, ar, g->o_x, H, id))
        goto fail;
    if (!q35m_mg_norm(ar, g->o_x, NULL, 0, ar, g->o_x, H, eps, 0))
        goto fail;

    for (int64_t l = 0; l < m->L; l++) {
        const mg_layer *L = &m->layers[l];
        if (!q35m_mg_norm(ar, g->o_x, g->normbuf, g->n_in[l].o,
                          ar, g->o_xn, H, eps, 1)) goto fail;
        if (!q35m_mg_gemv(g->w[l][GD_Q].b, g->w[l][GD_Q].o, H, QR,
                          ar, g->o_xn, ar, g->o_q)) goto fail;
        if (!q35m_mg_gemv(g->w[l][GD_K].b, g->w[l][GD_K].o, H, KVR,
                          ar, g->o_xn, ar, g->o_kg)) goto fail;
        if (!q35m_mg_gemv(g->w[l][GD_V].b, g->w[l][GD_V].o, H, KVR,
                          ar, g->o_xn, ar, g->o_vg)) goto fail;
        if (!q35m_mg_gemv(g->w[l][GD_GATE].b, g->w[l][GD_GATE].o, H, QR,
                          ar, g->o_xn, ar, g->o_gate)) goto fail;
        size_t roff = L->nope ? 0 : (size_t)pos * half * sizeof(float);
        if (!q35m_mg_qk(ar, g->o_q, ar, g->o_kg,
                        g->rope_cos.b, g->rope_cos.o + roff,
                        g->rope_sin.b, g->rope_sin.o + roff,
                        NH, NKV, HD, eps, m->qk_scale, L->nope ? 0u : 1u))
            goto fail;
        if (!q35m_mg_kv_store(ar, g->o_kg, ar, g->o_vg,
                              g->kc[l].b, g->kc[l].o,
                              g->vc[l].b, g->vc[l].o,
                              KVR, (uint32_t)cap, (uint32_t)pos, HD))
            goto fail;
        uint32_t keys, kstart;
        if (L->sliding && m->window > 0) {
            int64_t kk = pos + 1;
            if (kk > m->window) kk = m->window;
            keys = (uint32_t)kk;
            kstart = (uint32_t)(pos + 1 - kk);
        } else {
            keys = (uint32_t)(pos + 1);
            kstart = 0;
        }
        uint32_t chunk = keys < 256u ? keys : 256u;
        uint32_t nchunks = (keys + chunk - 1u) / chunk;
        if (nchunks > 64u) {
            nchunks = 64u;
            chunk = (keys + 63u) / 64u;
        }
        if (!q35m_mg_scores(ar, g->o_q, g->kc[l].b, g->kc[l].o,
                            ar, g->o_score, NH, HD, (uint32_t)cap,
                            keys, kstart, group, att_scale)) goto fail;
        if (!q35m_mg_softmax(ar, g->o_score, NH, keys)) goto fail;
        if (!q35m_mg_av(ar, g->o_score, g->vc[l].b, g->vc[l].o,
                        ar, g->o_part, NH, HD, (uint32_t)cap, keys, kstart,
                        group, chunk, nchunks)) goto fail;
        if (!q35m_mg_combine_gate(ar, g->o_part, ar, g->o_gate,
                                  ar, g->o_att, nchunks, NH, HD)) goto fail;
        if (!q35m_mg_gemv(g->w[l][GD_O].b, g->w[l][GD_O].o, QR, H,
                          ar, g->o_att, ar, g->o_down)) goto fail;
        if (!q35m_mg_cnorm_res(ar, g->o_down, g->normbuf, g->n_pa[l].o,
                               ar, g->o_x, H, m->post_eps)) goto fail;
        if (!q35m_mg_norm(ar, g->o_x, g->normbuf, g->n_pf[l].o,
                          ar, g->o_xn, H, eps, 1)) goto fail;
        if (!q35m_mg_gemv(g->w[l][GD_MG].b, g->w[l][GD_MG].o, H, IN,
                          ar, g->o_xn, ar, g->o_mg)) goto fail;
        if (!q35m_mg_gemv(g->w[l][GD_MU].b, g->w[l][GD_MU].o, H, IN,
                          ar, g->o_xn, ar, g->o_mu)) goto fail;
        if (!q35m_mg_silu_mul(ar, g->o_mg, ar, g->o_mu, IN)) goto fail;
        if (!q35m_mg_gemv(g->w[l][GD_MD].b, g->w[l][GD_MD].o, IN, H,
                          ar, g->o_mg, ar, g->o_down)) goto fail;
        if (!q35m_mg_cnorm_res(ar, g->o_down, g->normbuf, g->n_po[l].o,
                               ar, g->o_x, H, m->post_eps)) goto fail;
        if (split && ((l + 1) % split) == 0 && l + 1 < m->L) {
            if (!q35m_flush_async()) goto fail;
            if (!q35m_begin()) goto fail;
        }
    }
    if (!q35m_mg_norm(ar, g->o_x, g->normbuf, g->n_final.o,
                      ar, g->o_xn, H, eps, 1)) goto fail;
    if (!q35m_mg_gemv(g->head.b, g->head.o, H, V,
                      ar, g->o_xn, ar, g->o_logits)) goto fail;
    if (!q35m_mg_softcap(ar, g->o_logits, V,
                         m->logit_mult / m->logit_softcap,
                         m->logit_softcap)) goto fail;
    if (!q35m_flush()) goto fail;
    memcpy(logits, g->arena_h + g->o_logits / sizeof(float),
           (size_t)m->V * sizeof(float));
    return 1;
fail:
    q35m_abort();
    return 0;
}

/* Adopt the loaded weights and the KV arena into no-copy Metal buffers. Kept
 * separate from mg_model_open so the engine can wire the checkpoint first:
 * touching every page here before mlock() makes startup pay the SSD read in
 * one serial pass instead of the parallel wiring path. */
void mg_model_open_device(mg_model *m) {
    if (!m || !m->opened || m->gdec) return;
    mg_gd_open(m);
}

/* Force the residency set to commit after the checkpoint is wired, so the
 * first decode step does not pay the driver's one-time page-table attach. */
int mg_model_warm_device(mg_model *m) {
    if (!m || !m->opened || !m->gdec || !m->gdec->on) return 0;
    if (!q35m_begin()) return 0;
    if (q35m_flush()) return 1;
    q35m_abort();
    return 0;
}

/* ---- prefix snapshot ------------------------------------------------- */

size_t mg_prefix_bytes(const mg_model *m, int64_t pos) {
    if (!m || pos < 0) return 0;
    if (pos > m->cap) pos = m->cap;
    return (size_t)m->L * 2u * (size_t)m->n_kv * (size_t)pos * (size_t)m->hd *
           sizeof(uint16_t);
}

int mg_prefix_pack(const mg_model *m, int64_t pos, void *buf, size_t cap) {
    if (!m || !buf || pos < 0 || pos > m->cap) return -1;
    size_t need = mg_prefix_bytes(m, pos);
    if (cap < need) return -1;
    uint16_t *o = (uint16_t *)buf;
    for (int64_t l = 0; l < m->L; l++) {
        for (int which = 0; which < 2; which++) {
            const float *base = which ? m->vc[l] : m->kc[l];
            for (int64_t h = 0; h < m->n_kv; h++) {
                const float *src = base + (size_t)h * (size_t)m->cap * (size_t)m->hd;
                for (int64_t p = 0; p < pos; p++)
                    for (int64_t d = 0; d < m->hd; d++)
                        *o++ = cwick_f32_to_bf16(src[p * m->hd + d]);
            }
        }
    }
    return 0;
}

int mg_prefix_apply(mg_model *m, const void *buf, size_t len, int64_t want,
                    int64_t *pos_out) {
    if (!m || !buf || !pos_out) return -1;
    size_t per = (size_t)m->L * 2u * (size_t)m->n_kv * (size_t)m->hd *
                 sizeof(uint16_t);
    if (per == 0 || len == 0 || len % per) return -1;
    int64_t have = (int64_t)(len / per);
    if (have <= 0 || have > m->cap) return -1;
    int64_t pos = have;
    if (want > 0 && want < pos) pos = want;
    const uint16_t *i = (const uint16_t *)buf;
    for (int64_t l = 0; l < m->L; l++) {
        for (int which = 0; which < 2; which++) {
            float *base = which ? m->vc[l] : m->kc[l];
            for (int64_t h = 0; h < m->n_kv; h++) {
                float *dst = base + (size_t)h * (size_t)m->cap * (size_t)m->hd;
                for (int64_t p = 0; p < pos; p++)
                    for (int64_t d = 0; d < m->hd; d++)
                        dst[p * m->hd + d] = cwick_bf16_to_f32(*i++);
            }
            /* skip rows beyond the truncation point */
            i += (size_t)(have - pos) * (size_t)m->hd;
        }
    }
    m->pos = pos;
    *pos_out = pos;
    return 0;
}

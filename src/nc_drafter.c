/* nc_drafter.c -- DFlash2 drafter loader. See nc_drafter.h.
 *
 * Phase 1: load + geometry + tensor resolution (fail closed). The block
 * forward and selector live below (nc_drafter_draft / nc_drafter_absorb); they
 * return 0 until the forward is implemented, which keeps the flag inert. */
#include "nc_drafter.h"
#include "json.h"
#include "log.h"
#include "util.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int dr_get(const cwick_safetensors *saf, const char *name,
                  cwick_st_tensor *out, cwick_error *err) {
    cwick_error e;
    if (cwick_safetensors_get(saf, name, out, &e) != CWICK_OK) {
        cwick_error_set(err, CWICK_ERR_CONTRACT,
                        "DFlash2 drafter is missing tensor %s", name);
        return -1;
    }
    if (out->dtype != CWICK_ST_BF16 && out->dtype != CWICK_ST_F32) {
        cwick_error_set(err, CWICK_ERR_CONTRACT,
                        "DFlash2 tensor %s is not BF16/F32", name);
        return -1;
    }
    return 0;
}

static int64_t jint(json_value *o, const char *k, int64_t d) {
    return cwick_json_int(cwick_json_get(o, k), d);
}

static float dr_f32_at(const cwick_st_tensor *t, size_t i) {
    if (t->dtype == CWICK_ST_F32) return ((const float *)t->data)[i];
    return cwick_bf16_to_f32(((const uint16_t *)t->data)[i]);
}

int nc_drafter_open(nc_drafter *d, const char *root, const nc_model *target,
                    int64_t capacity, cwick_error *err) {
    memset(d, 0, sizeof(*d));
    d->capacity = capacity > 0 ? capacity : 4096;
    if (!root || !*root) {
        cwick_error_set(err, CWICK_ERR_CONTRACT, "no drafter directory given");
        return -1;
    }
    cwick_status st = cwick_safetensors_open(root, &d->saf, err);
    if (st != CWICK_OK) return -1;
    snprintf(d->root, sizeof(d->root), "%s", root);
    d->target = target;

    /* config.json: top-level model facts + the nested dflash_config. */
    char path[1280], *text = NULL;
    size_t len = 0;
    cwick_path_join(path, sizeof(path), root, "config.json");
    if (cwick_read_file(path, &text, &len) != 0 || !text) {
        cwick_error_set(err, CWICK_ERR_CONTRACT,
                        "DFlash2 drafter has no config.json under %s", root);
        cwick_safetensors_close(&d->saf);
        return -1;
    }
    cwick_error e; cwick_error_clear(&e);
    json_value *cfg = cwick_json_parse(text, len, &e);
    free(text);
    if (!cfg || cfg->kind != JSON_OBJECT) {
        cwick_error_set(err, CWICK_ERR_CONTRACT, "DFlash2 config.json is not JSON");
        cwick_json_free(cfg);
        cwick_safetensors_close(&d->saf);
        return -1;
    }
    d->H        = jint(cfg, "hidden_size", 0);
    d->FFN      = jint(cfg, "intermediate_size", 0);
    d->heads    = jint(cfg, "num_attention_heads", 0);
    d->kv_heads = jint(cfg, "num_key_value_heads", 0);
    d->hd       = jint(cfg, "head_dim", 0);
    d->vocab    = jint(cfg, "vocab_size", 0);
    d->n_layers = jint(cfg, "num_hidden_layers", 0);
    double eps  = cwick_json_num(cwick_json_get(cfg, "rms_norm_eps"), 1e-6);
    d->eps = (float)eps;
    json_value *rope = cwick_json_get(cfg, "rope_parameters");
    d->rope_theta = (float)cwick_json_num(cwick_json_get(rope, "rope_theta"), 10000.0);
    json_value *dflash = cwick_json_get(cfg, "dflash_config");
    d->block      = jint(dflash, "block_size", 16);
    d->mask_id    = jint(dflash, "mask_token_id", 999);
    d->conv_k     = jint(dflash, "conv_kernel_size", 4);
    d->conv_group = jint(dflash, "conv_group_size", 16);
    d->sel_rank   = jint(dflash, "selector_rank", 256);
    d->sel_topk   = jint(dflash, "selector_top_k", 32);
    d->window     = jint(cfg, "sliding_window", 4096);
    d->window_full = d->window;  /* overwritten below if full layer is wider */

    if (d->H <= 0 || d->FFN <= 0 || d->heads <= 0 || d->kv_heads <= 0 ||
        d->hd <= 0 || d->vocab <= 0 || d->n_layers <= 0 ||
        d->n_layers > NC_DR_MAX_LAYERS) {
        cwick_error_set(err, CWICK_ERR_CONTRACT,
                        "DFlash2 geometry unsupported (H=%lld L=%lld)",
                        (long long)d->H, (long long)d->n_layers);
        cwick_json_free(cfg); cwick_safetensors_close(&d->saf);
        return -1;
    }

    /* target_layer_ids (taps). */
    json_value *taps = cwick_json_get(dflash, "target_layer_ids");
    d->n_taps = (int64_t)cwick_json_array_len(taps);
    if (d->n_taps <= 0 || d->n_taps > NC_DR_MAX_TAPS) {
        cwick_error_set(err, CWICK_ERR_CONTRACT,
                        "DFlash2 dflash_config.target_layer_ids missing");
        cwick_json_free(cfg); cwick_safetensors_close(&d->saf);
        return -1;
    }
    for (int64_t i = 0; i < d->n_taps; i++)
        d->taps[i] = cwick_json_int(cwick_json_array_at(taps, (size_t)i), 0);

    /* layer_types -> is_global; no_rope_layers -> use_rope. */
    for (int64_t i = 0; i < d->n_layers; i++) { d->use_rope[i] = 1; }
    json_value *lt = cwick_json_get(cfg, "layer_types");
    for (size_t i = 0; i < cwick_json_array_len(lt); i++) {
        const char *s = cwick_json_str(cwick_json_array_at(lt, i));
        if (s && strcmp(s, "full_attention") == 0 && (int64_t)i < d->n_layers)
            d->is_global[i] = 1;
    }
    json_value *nor = cwick_json_get(cfg, "no_rope_layers");
    for (size_t i = 0; i < cwick_json_array_len(nor); i++) {
        int64_t idx = cwick_json_int(cwick_json_array_at(nor, i), -1);
        if (idx >= 0 && idx < d->n_layers) d->use_rope[idx] = 0;
    }
    /* The full-attention layer watches a wider window; the checkpoint states it
     * through max_position_embeddings / block. Take the window from the config
     * when a full layer exists (reference: 16384 for the NemoChonk drafter). */
    if (cwick_json_get(cfg, "max_position_embeddings")) {
        int64_t mp = jint(cfg, "max_position_embeddings", 0);
        if (mp > d->window) d->window_full = d->window > 0 ? d->window : mp;
    }
    /* NemoChonk drafter ships a 16384 full-layer span even though the base
     * window is 4096; keep the checkpoint-specific value when present. */
    {
        json_value *wf = cwick_json_get(dflash, "full_window");
        if (wf) d->window_full = jint(dflash, "full_window", d->window);
        else if (d->window_full <= d->window) d->window_full = 4 * d->window;
    }
    cwick_json_free(cfg);

    /* Resolve shared tensors. */
    struct { const char *n; cwick_st_tensor *t; } shared[] = {
        { "fc.weight", &d->fc },
        { "hidden_norm.weight", &d->hidden_norm },
        { "norm.weight", &d->final_norm },
        { "candidate_selector.hidden_projection.weight", &d->sel_hidden },
        { "candidate_selector.predecessor_codebook", &d->sel_pred },
        { "candidate_selector.successor_codebook", &d->sel_succ },
    };
    for (size_t i = 0; i < sizeof(shared) / sizeof(shared[0]); i++)
        if (dr_get(&d->saf, shared[i].n, shared[i].t, err) != 0) goto fail;

    /* Resolve per-layer tensors. */
    for (int64_t l = 0; l < d->n_layers; l++) {
        nc_drafter_layer *L = &d->layer[l];
        char nm[192];
#define DR(name, field) \
        do { snprintf(nm, sizeof(nm), "layers.%lld." name, (long long)l); \
             if (dr_get(&d->saf, nm, &L->field, err) != 0) goto fail; } while (0)
        DR("input_layernorm.weight", in_norm);
        DR("post_attention_layernorm.weight", post_norm);
        DR("self_attn.q_proj.weight", q);
        DR("self_attn.k_proj.weight", k);
        DR("self_attn.v_proj.weight", v);
        DR("self_attn.o_proj.weight", o);
        DR("self_attn.q_norm.weight", q_norm);
        DR("self_attn.k_norm.weight", k_norm);
        DR("mlp.gate_proj.weight", gate);
        DR("mlp.up_proj.weight", up);
        DR("mlp.down_proj.weight", down);
        DR("attention_conv.base_kernel", attn_base);
        DR("attention_conv.kernel_projection.weight", attn_kp);
        DR("mlp_conv.base_kernel", mlp_base);
        DR("mlp_conv.kernel_projection.weight", mlp_kp);
#undef DR
        size_t nb = (size_t)2 * (size_t)d->conv_k * (size_t)d->H;
        L->attn_base_f = (float *)cwick_xmalloc(nb * sizeof(float));
        L->mlp_base_f = (float *)cwick_xmalloc(nb * sizeof(float));
        for (size_t i = 0; i < nb; i++) {
            L->attn_base_f[i] = dr_f32_at(&L->attn_base, i);
            L->mlp_base_f[i] = dr_f32_at(&L->mlp_base, i);
        }
    }

    d->resident_bytes = cwick_safetensors_total_bytes(&d->saf);

    /* Forward state: per-layer KV rings sized to the layer's window + block,
     * capped to the context so a small --context does not over-allocate. */
    d->kvw = d->kv_heads * d->hd;
    for (int64_t l = 0; l < d->n_layers; l++) {
        int64_t span = d->is_global[l] ? d->window_full : d->window;
        if (span <= 0) span = 4096;
        int64_t ring = span + d->block;
        int64_t cap = d->capacity + d->block;
        if (ring > cap) ring = cap;
        if (ring < d->block + 1) ring = d->block + 1;
        d->span[l] = span;
        d->ring_len[l] = ring;
        d->ring_k[l] = (float *)cwick_xmalloc((size_t)ring * (size_t)d->kvw * sizeof(float));
        d->ring_v[l] = (float *)cwick_xmalloc((size_t)ring * (size_t)d->kvw * sizeof(float));
        memset(d->ring_k[l], 0, (size_t)ring * (size_t)d->kvw * sizeof(float));
        memset(d->ring_v[l], 0, (size_t)ring * (size_t)d->kvw * sizeof(float));
        d->ring_floor[l] = 0;
    }
    d->pos = 0;

    d->opened = true;
    CWICK_INFO("drafter", "DFlash2: %lld layers, H=%lld FFN=%lld, block=%lld "
               "mask=%lld, %lld taps, selector %lldx%lld, %.2f GiB",
               (long long)d->n_layers, (long long)d->H, (long long)d->FFN,
               (long long)d->block, (long long)d->mask_id, (long long)d->n_taps,
               (long long)d->sel_rank, (long long)d->sel_topk,
               (double)d->resident_bytes / (1024.0 * 1024 * 1024));
    return 0;
fail:
    cwick_safetensors_close(&d->saf);
    memset(d, 0, sizeof(*d));
    return -1;
}

void nc_drafter_close(nc_drafter *d) {
    if (!d) return;
    for (int64_t l = 0; l < d->n_layers; l++) {
        free(d->ring_k[l]); free(d->ring_v[l]);
        free(d->layer[l].attn_base_f); free(d->layer[l].mlp_base_f);
    }
    if (d->opened) cwick_safetensors_close(&d->saf);
    memset(d, 0, sizeof(*d));
}

void nc_drafter_reset(nc_drafter *d) {
    if (!d || !d->opened) return;
    for (int64_t l = 0; l < d->n_layers; l++) {
        memset(d->ring_k[l], 0, (size_t)d->ring_len[l] * (size_t)d->kvw * sizeof(float));
        memset(d->ring_v[l], 0, (size_t)d->ring_len[l] * (size_t)d->kvw * sizeof(float));
        d->ring_floor[l] = 0;
    }
    d->pos = 0;
}

/* ---- small helpers ---- */
static const uint16_t *b16(const cwick_st_tensor *t) { return (const uint16_t *)t->data; }

static void dr_rope(float *x, int64_t hd, int64_t pos, float theta) {
    int64_t half = hd / 2;
    for (int64_t i = 0; i < half; i++) {
        double freq = pow((double)theta, -2.0 * (double)i / (double)hd);
        double ang = (double)pos * freq;
        float c = (float)cos(ang), s = (float)sin(ang);
        float a = x[i], b = x[i + half];
        x[i] = a * c - b * s;
        x[i + half] = a * s + b * c;
    }
}

/* side 0 or 1 conv: Y[r,ch] = sum_{tap<=r} (base[side,tap,ch]+dyn[r,side,tap,g]) * X[r-tap,ch] */
static void dr_conv(float *Y, const float *X, const float *dyn,
                    const float *base, int side, int64_t rows, int64_t H,
                    int64_t conv_k, int64_t group) {
    int64_t G = H / group;
    int64_t dynW = 2 * conv_k * G;
    for (int64_t r = 0; r < rows; r++) {
        for (int64_t ch = 0; ch < H; ch++) {
            double acc = 0;
            int64_t g = ch / group;
            for (int64_t tap = 0; tap < conv_k && tap <= r; tap++) {
                float b = base[((size_t)side * conv_k + tap) * H + ch];
                float dv = dyn[r * dynW + ((size_t)side * conv_k + tap) * G + g];
                acc += (double)(b + dv) * X[(size_t)(r - tap) * H + ch];
            }
            Y[r * H + ch] = (float)acc;
        }
    }
}

static void dr_topk(const float *v, int64_t n, int K, int *idx, float *val) {
    for (int j = 0; j < K; j++) { idx[j] = -1; val[j] = -INFINITY; }
    for (int64_t i = 0; i < n; i++) {
        if (v[i] <= val[K - 1]) continue;
        int j = K - 1;
        while (j > 0 && v[i] > val[j - 1]) {
            val[j] = val[j - 1]; idx[j] = idx[j - 1]; j--;
        }
        val[j] = v[i]; idx[j] = (int)i;
    }
}

/* lm_head GEMV: on an explicit --backend metal route it through the same
 * one-command-buffer BF16 batch bridge the target uses; otherwise CPU. */
static void dr_lmhead(const cwick_st_tensor *w, const float *x, float *y,
                      int64_t rows, int64_t cols) {
    if (cwick_metal_explicit()) {
        void *lb = cwick_metal_bf16_batch_begin();
        if (lb) {
            int ok = cwick_metal_bf16_batch_add(lb, w->data, x, y, cols, rows);
            if (ok && cwick_metal_bf16_batch_end(lb)) {
                for (int64_t i = 0; i < rows; i++) y[i] = nc_bf(y[i]);
                return;
            }
        }
    }
    nc_bf16_matvec((const uint16_t *)w->data, x, y, rows, cols);
}

int nc_drafter_absorb(nc_drafter *d, const float *taps, int64_t pos) {
    if (!d || !d->opened || !taps) return 0;
    const int64_t H = d->H;
    float *ctx = (float *)malloc((size_t)H * sizeof(float));
    float *k = (float *)malloc((size_t)d->kvw * sizeof(float));
    float *v = (float *)malloc((size_t)d->kvw * sizeof(float));
    if (!ctx || !k || !v) { free(ctx); free(k); free(v); return -1; }
    nc_bf16_matvec(b16(&d->fc), taps, ctx, H, d->n_taps * H);
    nc_rmsnorm(ctx, b16(&d->hidden_norm), ctx, H, d->eps);
    for (int64_t l = 0; l < d->n_layers; l++) {
        nc_drafter_layer *L = &d->layer[l];
        nc_bf16_matvec(b16(&L->k), ctx, k, d->kvw, H);
        nc_bf16_matvec(b16(&L->v), ctx, v, d->kvw, H);
        for (int64_t h = 0; h < d->kv_heads; h++) {
            nc_rmsnorm(k + h * d->hd, b16(&L->k_norm), k + h * d->hd, d->hd, d->eps);
            if (d->use_rope[l]) dr_rope(k + h * d->hd, d->hd, pos, d->rope_theta);
        }
        int64_t slot = ((pos % d->ring_len[l]) + d->ring_len[l]) % d->ring_len[l];
        memcpy(d->ring_k[l] + slot * d->kvw, k, (size_t)d->kvw * sizeof(float));
        memcpy(d->ring_v[l] + slot * d->kvw, v, (size_t)d->kvw * sizeof(float));
    }
    if (pos + 1 > d->pos) d->pos = pos + 1;
    free(ctx); free(k); free(v);
    return 0;
}

int nc_drafter_draft(nc_drafter *d, const float *taps, uint32_t pending,
                     int64_t anchor, uint32_t *out, int max_out) {
    (void)taps;
    if (!d || !d->opened || !d->target || !out || max_out <= 0) return 0;
    const int64_t H = d->H, FFN = d->FFN, heads = d->heads, kvd = d->kv_heads;
    const int64_t hd = d->hd, qW = heads * hd, kvw = d->kvw;
    const int64_t B = d->block, rows = B;
    const int64_t G = H / d->conv_group, dynW = 2 * d->conv_k * G;
    const cwick_st_tensor *emb = nc_weight(d->target, "tok_embeddings.weight");
    const cwick_st_tensor *lmh = nc_weight(d->target, "output.weight");
    if (!emb || !lmh) return 0;

    size_t nb = (size_t)rows;
    float *resid = malloc(nb * H * 4), *x = malloc(nb * H * 4), *xc = malloc(nb * H * 4);
    float *dyn = malloc(nb * dynW * 4), *q = malloc(nb * qW * 4);
    float *k = malloc(nb * kvw * 4), *vv = malloc(nb * kvw * 4);
    float *attn = malloc(nb * qW * 4), *y = malloc(nb * H * 4), *y2 = malloc(nb * H * 4);
    float *g = malloc(nb * FFN * 4), *u = malloc(nb * FFN * 4), *act = malloc(nb * FFN * 4);
    float *logits = malloc((size_t)d->vocab * 4), *hid = malloc((size_t)d->sel_rank * 4);
    int64_t maxk = d->span[0] + B + 4096;
    for (int64_t l = 0; l < d->n_layers; l++) if (d->span[l] + B > maxk) maxk = d->span[l] + B;
    float *scores = malloc((size_t)(maxk + 8) * 4);
    float *ah = malloc((size_t)d->sel_rank * 4);
    int K = (int)d->sel_topk; if (K > 64) K = 64;
    int idx[64]; float val[64];
    int produced = 0;
    if (!resid || !x || !xc || !dyn || !q || !k || !vv || !attn || !y || !y2 ||
        !g || !u || !act || !logits || !hid || !scores || !ah) goto done;

    for (int64_t r = 0; r < rows; r++) {
        uint32_t tok = (r == 0) ? pending : (uint32_t)d->mask_id;
        nc_bf16_row((const uint16_t *)emb->data + (size_t)tok * H, resid + r * H, H);
    }
    for (int64_t r = 0; r < rows; r++)
        nc_rmsnorm(resid + r * H, b16(&d->layer[0].in_norm), x + r * H, H, d->eps);

    for (int64_t l = 0; l < d->n_layers; l++) {
        nc_drafter_layer *L = &d->layer[l];
        /* attention conv side 0 */
        for (int64_t r = 0; r < rows; r++)
            nc_bf16_matvec(b16(&L->attn_kp), x + r * H, dyn + r * dynW, dynW, H);
        dr_conv(xc, x, dyn, L->attn_base_f, 0, rows, H, d->conv_k, d->conv_group);
        for (int64_t r = 0; r < rows; r++) {
            nc_bf16_matvec(b16(&L->q), xc + r * H, q + r * qW, qW, H);
            nc_bf16_matvec(b16(&L->k), xc + r * H, k + r * kvw, kvw, H);
            nc_bf16_matvec(b16(&L->v), xc + r * H, vv + r * kvw, kvw, H);
        }
        for (int64_t r = 0; r < rows; r++) {
            int64_t pos = anchor + r;
            int64_t slot = ((pos % d->ring_len[l]) + d->ring_len[l]) % d->ring_len[l];
            for (int64_t h = 0; h < heads; h++) {
                nc_rmsnorm(q + r * qW + h * hd, b16(&L->q_norm), q + r * qW + h * hd, hd, d->eps);
                if (d->use_rope[l]) dr_rope(q + r * qW + h * hd, hd, pos, d->rope_theta);
            }
            for (int64_t h = 0; h < kvd; h++) {
                nc_rmsnorm(k + r * kvw + h * hd, b16(&L->k_norm), k + r * kvw + h * hd, hd, d->eps);
                if (d->use_rope[l]) dr_rope(k + r * kvw + h * hd, hd, pos, d->rope_theta);
            }
            memcpy(d->ring_k[l] + slot * kvw, k + r * kvw, (size_t)kvw * sizeof(float));
            memcpy(d->ring_v[l] + slot * kvw, vv + r * kvw, (size_t)kvw * sizeof(float));
        }
        /* attention (non-causal within the block) */
        int64_t grp = heads / kvd;
        float scale = 1.0f / (float)sqrt((double)hd);
        for (int64_t r = 0; r < rows; r++) {
            int64_t pos = anchor + r;
            int64_t lo = pos + 1 - d->span[l]; if (lo < 0) lo = 0;
            int64_t rl = anchor + rows - d->ring_len[l]; if (rl > lo) lo = rl;
            if (d->pos == 0 && lo < anchor) lo = anchor;
            int64_t hi = anchor + rows;
            for (int64_t qh = 0; qh < heads; qh++) {
                int64_t kh = qh / grp;
                const float *qrow = q + r * qW + qh * hd;
                float mx = -INFINITY;
                for (int64_t kp = lo; kp < hi; kp++) {
                    int64_t s2 = ((kp % d->ring_len[l]) + d->ring_len[l]) % d->ring_len[l];
                    const float *krow = d->ring_k[l] + s2 * kvw + kh * hd;
                    double dot = 0; for (int64_t i = 0; i < hd; i++) dot += (double)qrow[i] * krow[i];
                    float sc = (float)dot * scale;
                    scores[kp - lo] = sc; if (sc > mx) mx = sc;
                }
                double sum = 0;
                for (int64_t j = 0; j < hi - lo; j++) { scores[j] = expf(scores[j] - mx); sum += scores[j]; }
                float inv = sum > 0 ? (float)(1.0 / sum) : 0.0f;
                float *arow = attn + r * qW + qh * hd;
                for (int64_t i = 0; i < hd; i++) arow[i] = 0;
                for (int64_t kp = lo; kp < hi; kp++) {
                    float w = scores[kp - lo] * inv;
                    int64_t s2 = ((kp % d->ring_len[l]) + d->ring_len[l]) % d->ring_len[l];
                    const float *vrow = d->ring_v[l] + s2 * kvw + kh * hd;
                    for (int64_t i = 0; i < hd; i++) arow[i] += w * vrow[i];
                }
            }
        }
        for (int64_t r = 0; r < rows; r++)
            nc_bf16_matvec(b16(&L->o), attn + r * qW, y + r * H, H, qW);
        dr_conv(y2, y, dyn, L->attn_base_f, 1, rows, H, d->conv_k, d->conv_group);
        for (int64_t r = 0; r < rows; r++)
            for (int64_t i = 0; i < H; i++) resid[r * H + i] += y2[r * H + i];
        for (int64_t r = 0; r < rows; r++)
            nc_rmsnorm(resid + r * H, b16(&L->post_norm), x + r * H, H, d->eps);
        /* MLP conv side 0 + SiLU-gated MLP */
        for (int64_t r = 0; r < rows; r++)
            nc_bf16_matvec(b16(&L->mlp_kp), x + r * H, dyn + r * dynW, dynW, H);
        dr_conv(xc, x, dyn, L->mlp_base_f, 0, rows, H, d->conv_k, d->conv_group);
        for (int64_t r = 0; r < rows; r++) {
            nc_bf16_matvec(b16(&L->gate), xc + r * H, g + r * FFN, FFN, H);
            nc_bf16_matvec(b16(&L->up), xc + r * H, u + r * FFN, FFN, H);
            for (int64_t i = 0; i < FFN; i++) {
                float gv = g[r * FFN + i];
                float sig = 1.0f / (1.0f + expf(-gv));
                act[r * FFN + i] = (gv * sig) * u[r * FFN + i];
            }
        }
        for (int64_t r = 0; r < rows; r++)
            nc_bf16_matvec(b16(&L->down), act + r * FFN, y + r * H, H, FFN);
        dr_conv(y2, y, dyn, L->mlp_base_f, 1, rows, H, d->conv_k, d->conv_group);
        for (int64_t r = 0; r < rows; r++)
            for (int64_t i = 0; i < H; i++) resid[r * H + i] += y2[r * H + i];
        const uint16_t *nrm = (l + 1 < d->n_layers) ? b16(&d->layer[l + 1].in_norm)
                                                    : b16(&d->final_norm);
        for (int64_t r = 0; r < rows; r++)
            nc_rmsnorm(resid + r * H, nrm, x + r * H, H, d->eps);
    }

    /* lm_head on rows 1..15 + selector (linear chain, or Tree-DFlash2 best path) */
    int64_t nd = B - 1; if (nd > max_out) nd = max_out;
    int *cid = (int *)malloc((size_t)(nd > 0 ? nd : 1) * (size_t)K * sizeof(int));
    float *cval = (float *)malloc((size_t)(nd > 0 ? nd : 1) * (size_t)K * sizeof(float));
    float *hidall = (float *)malloc((size_t)(nd > 0 ? nd : 1) * (size_t)d->sel_rank * sizeof(float));
    float *logits_all = (float *)malloc((size_t)(nd > 0 ? nd : 1) * (size_t)d->vocab * sizeof(float));
    if (!cid || !cval || !hidall || !logits_all) {
        free(cid); free(cval); free(hidall); free(logits_all); free(logits_all); produced = 0; goto done;
    }
    if (nd > 0) {
        /* lm_head over the draft rows: one weight pass on CPU via the
         * scalar-order k-row GEMV, or the per-row Metal bridge. */
        if (cwick_metal_explicit() || !nc_bf16_scalar_mode()) {
            for (int64_t e = 0; e < nd; e++)
                dr_lmhead(lmh, x + (e + 1) * H, logits_all + (size_t)e * d->vocab, d->vocab, H);
        } else {
            const float **xs = (const float **)malloc((size_t)nd * sizeof(float *));
            float **ys = (float **)malloc((size_t)nd * sizeof(float *));
            if (xs && ys) {
                for (int64_t e = 0; e < nd; e++) {
                    xs[e] = x + (e + 1) * H;
                    ys[e] = logits_all + (size_t)e * d->vocab;
                }
                nc_bf16_matvec_k((const uint16_t *)lmh->data, xs, ys, nd, d->vocab, H);
            }
            free(xs); free(ys);
        }
        for (int64_t e = 0; e < nd; e++) {
            nc_bf16_matvec(b16(&d->sel_hidden), x + (e + 1) * H,
                           hidall + e * d->sel_rank, d->sel_rank, H);
            dr_topk(logits_all + (size_t)e * d->vocab, d->vocab, K, idx, val);
            for (int j = 0; j < K; j++) { cid[e * K + j] = idx[j]; cval[e * K + j] = val[j]; }
        }
    }
    if (getenv("CWICK_NC_TREE") && nd > 0) {
        typedef struct { uint32_t tok; int parent; int slot; double cp; } drn;
        int cap = 4 * (int)nd + 32;
        drn *nodes = (drn *)malloc((size_t)cap * sizeof(drn));
        int *front = (int *)malloc((size_t)cap * sizeof(int));
        if (!nodes || !front) { free(nodes); free(front); produced = 0; }
        else {
            int nn = 0, nf = 0, emitted = 0, best_node = 0;
            nodes[nn++] = (drn){ pending, -1, 0, 1.0 };
            int cur = 0;
            while (emitted < nd) {
                drn *cn = &nodes[cur];
                if (cn->slot >= nd) break;
                int e = cn->slot;
                for (int64_t r = 0; r < d->sel_rank; r++)
                    ah[r] = dr_f32_at(&d->sel_pred, (size_t)cn->tok * d->sel_rank + (size_t)r) * hidall[e * d->sel_rank + r];
                double sc[64], pv[64], mx = -INFINITY;
                for (int j = 0; j < K; j++) {
                    int c = cid[e * K + j];
                    const uint16_t *succ = (const uint16_t *)d->sel_succ.data + (size_t)c * d->sel_rank;
                    double pair = 0;
                    for (int64_t r = 0; r < d->sel_rank; r++) pair += (double)ah[r] * cwick_bf16_to_f32(succ[r]);
                    sc[j] = (double)cval[e * K + j] + pair; if (sc[j] > mx) mx = sc[j];
                }
                double z = 0;
                for (int j = 0; j < K; j++) { pv[j] = exp(sc[j] - mx); z += pv[j]; }
                if (z <= 0) z = 1;
                for (int j = 0; j < K; j++) pv[j] /= z;
                int bcap = (cn->parent < 0) ? 8 : 4; if (bcap > K) bcap = K;
                int chosen[64], nc2 = 0;
                for (int b = 0; b < bcap; b++) {
                    int bj = -1; double bp = -1;
                    for (int j = 0; j < K; j++) {
                        bool used = false;
                        for (int q = 0; q < nc2; q++) if (chosen[q] == j) { used = true; break; }
                        if (!used && pv[j] > bp) { bp = pv[j]; bj = j; }
                    }
                    if (bj < 0) break;
                    chosen[nc2++] = bj;
                    if (nn < cap) { nodes[nn] = (drn){ (uint32_t)cid[e * K + bj], cur, e + 1, cn->cp * pv[bj] }; front[nf++] = nn; nn++; }
                }
                if (nf == 0) break;
                int bi = 0;
                for (int q = 1; q < nf; q++) if (nodes[front[q]].cp > nodes[front[bi]].cp) bi = q;
                int nxt = front[bi]; front[bi] = front[--nf]; emitted++; cur = nxt;
                if (nodes[cur].slot >= nodes[best_node].slot) best_node = cur;
            }
            int path[64], pl = 0, x2 = best_node;
            while (x2 >= 0 && pl < 64) { path[pl++] = x2; x2 = nodes[x2].parent; }
            int oi = 0;
            for (int i = pl - 2; i >= 0 && oi < max_out; i--) out[oi++] = (uint32_t)nodes[path[i]].tok;
            produced = oi;
            free(nodes); free(front);
        }
    } else {
        uint32_t prev = pending;
        for (int64_t e = 0; e < nd; e++) {
            for (int64_t r = 0; r < d->sel_rank; r++)
                ah[r] = dr_f32_at(&d->sel_pred, (size_t)prev * d->sel_rank + (size_t)r) * hidall[e * d->sel_rank + r];
            double best = -INFINITY; int bestc = -1;
            for (int j = 0; j < K; j++) {
                int c = cid[e * K + j];
                const uint16_t *succ = (const uint16_t *)d->sel_succ.data + (size_t)c * d->sel_rank;
                double pair = 0;
                for (int64_t r = 0; r < d->sel_rank; r++) pair += (double)ah[r] * cwick_bf16_to_f32(succ[r]);
                double score = (double)cval[e * K + j] + pair;
                if (score > best) { best = score; bestc = c; }
            }
            if (bestc < 0) break;
            out[e] = (uint32_t)bestc; prev = (uint32_t)bestc;
        }
        produced = (int)nd;
    }
    free(cid); free(cval); free(hidall);
done:
    free(resid); free(x); free(xc); free(dyn); free(q); free(k); free(vv);
    free(attn); free(y); free(y2); free(g); free(u); free(act); free(logits);
    free(hid); free(scores); free(ah);
    return produced;
}

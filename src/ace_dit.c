/* ace_dit.c — ACE-Music-V1-Flash DiT checkpoint loader + structure validation.
 *
 * The forward (three towers, refiner, flow solver) is ported in later passes;
 * this file first opens the 5.5 GiB checkpoint and proves its layout so the
 * tower code can bind against a verified structure. */
#include "ace_dit.h"

#include "json.h"
#include "util.h"
#include "q35.h"

#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <Accelerate/Accelerate.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

struct ace_dit {
    cwick_safetensors saf;
    int saf_open;
    int bb_layers, prompt_layers, lyric_layers;
    int bb_dim, bb_inter, bb_heads, bb_kv, bb_hd;
    int tower_dim, tower_inter, tower_heads, tower_kv, tower_hd;
    double shift;
    int steps;
    float cfg;
    const float *silence;         /* [frames][128] f32 */
    int64_t silence_frames;
    const uint16_t *prompt_embed; /* [vocab][tower_dim] bf16 */
    const uint16_t *lyric_embed;
    int refiner_tensors;
    int tower_vocab;
    cwick_tokenizer *dtok;
    /* Audio-branch input projections / embedding tables (dit_model.forward). */
    const uint16_t *tgt_w, *tgt_b, *src_w, *src_b, *pin_w, *pin_b;
    const uint16_t *mask_e, *time_e, *m_emb, *m_proj;
    int mask_rows, time_rows, mrows, mwidth;
    q35_layer bb[24];
    const uint16_t *pj_w,*pj_b,*lj_w,*lj_b,*fh_w,*fh_b,*po_w,*po_b,*t0_w,*t0_b,*t2_w,*t2_b,*vocal;
    uint16_t *po_wt; /* proj_out weight transposed [out][in] */
    const uint16_t *ref_key[24], *ref_val[24];
    float ref_scale[24];
    const float *bb_norm;         /* model.final_norm.weight (widened) */
    int bb_lin, bb_full;
    int bb_gate;
    /* Widened f32 copies of the backbone projections: the flow loop re-reads
     * every layer 50 times per window, so paying the BF16 widen once keeps
     * cblas_sgemm fed without a per-call dequantise pass. */
    struct ace_bb_f32 {
        float *w_gate, *w_up, *w_down;
        float *w_qkv, *w_z, *w_o;
        float *wq, *wk, *wv, *wo;
    } bb_f32[24];
};

static float *widen_bf16(const uint16_t *src, int64_t n) {
    if (!src || n <= 0) return NULL;
    float *d = (float *)cwick_xmalloc((size_t)n * sizeof(float));
    if (!d) return NULL;
    for (int64_t i = 0; i < n; i++) d[i] = cwick_bf16_to_f32(src[i]);
    return d;
}

static int count_layer_prefix(const cwick_safetensors *saf, const char *prefix) {
    int maxl = -1;
    size_t pl = strlen(prefix);
    for (size_t i = 0; i < saf->tensor_count; i++) {
        const char *n = saf->tensors[i].name;
        if (strncmp(n, prefix, pl) != 0) continue;
        int l = atoi(n + pl);
        if (l > maxl) maxl = l;
    }
    return maxl + 1;
}

static uint8_t *wid(const uint16_t *src, int64_t n) {
    float *d = cwick_xmalloc((size_t)n * sizeof(float));
    for (int64_t i = 0; i < n; i++) d[i] = cwick_bf16_to_f32(src[i]);
    return (uint8_t *)d;
}
static const uint16_t *bb_mat(ace_dit *d, const char *pfx, const char *t, int64_t r, int64_t c, cwick_error *err) {
    char n[200]; snprintf(n, sizeof(n), "%s%s", pfx, t);
    cwick_st_tensor x;
    if (cwick_safetensors_get(&d->saf, n, &x, err) != CWICK_OK) return NULL;
    if (x.dtype != CWICK_ST_BF16 || x.rows != r || x.cols != c) {
        cwick_error_set(err, CWICK_ERR_CONTRACT, "ace dit bb: %s is %lldx%lld", n, (long long)x.rows, (long long)x.cols);
        return NULL;
    }
    return (const uint16_t *)x.data;
}
static float *bb_vec(ace_dit *d, const char *pfx, const char *t, int64_t n, cwick_error *err) {
    char nm[200]; snprintf(nm, sizeof(nm), "%s%s", pfx, t);
    cwick_st_tensor x;
    if (cwick_safetensors_get(&d->saf, nm, &x, err) != CWICK_OK) return NULL;
    if (x.dtype != CWICK_ST_BF16 || x.rows * x.cols != n) {
        cwick_error_set(err, CWICK_ERR_CONTRACT, "ace dit bb: %s count", nm); return NULL;
    }
    return (float *)wid((const uint16_t *)x.data, n);
}
static int bind_bb_layer(ace_dit *d, int l, cwick_error *err) {
    const int dim = 2048, heads = 8, kv = 2, hd = 256, inter = 6144;
    const int lkh = 16, lvh = 16, lkd = 128, lvd = 128, taps = 4;
    const int key_dim = lkh * lkd, val_dim = lvh * lvd, qkv_dim = 2 * key_dim + val_dim;
    int qwidth = heads * hd * (1 + d->bb_gate);
    char pfx[96]; snprintf(pfx, sizeof(pfx), "model.transformer.layers.%d.", l);
    q35_layer *L = &d->bb[l];
    /* layer_types: same 3-linear+1-full pattern as the LM. */
    L->is_linear = ((l + 1) % 4) ? 1 : 0;
    if (!(L->in_norm = bb_vec(d, pfx, "input_layernorm.weight", dim, err))) return -1;
    if (!(L->post_norm = bb_vec(d, pfx, "post_attention_layernorm.weight", dim, err))) return -1;
    if (!(L->w_gate = bb_mat(d, pfx, "mlp.gate_proj.weight", inter, dim, err))) return -1;
    if (!(L->w_up = bb_mat(d, pfx, "mlp.up_proj.weight", inter, dim, err))) return -1;
    if (!(L->w_down = bb_mat(d, pfx, "mlp.down_proj.weight", dim, inter, err))) return -1;
    if (L->is_linear) {
        if (!(L->lin.w_qkv = bb_mat(d, pfx, "linear_attn.in_proj_qkv.weight", qkv_dim, dim, err))) return -1;
        if (!(L->lin.w_z = bb_mat(d, pfx, "linear_attn.in_proj_z.weight", val_dim, dim, err))) return -1;
        if (!(L->lin.w_a = bb_mat(d, pfx, "linear_attn.in_proj_a.weight", lvh, dim, err))) return -1;
        if (!(L->lin.w_b = bb_mat(d, pfx, "linear_attn.in_proj_b.weight", lvh, dim, err))) return -1;
        if (!(L->lin.w_o = bb_mat(d, pfx, "linear_attn.out_proj.weight", dim, val_dim, err))) return -1;
        char cn[200]; snprintf(cn, sizeof(cn), "%slinear_attn.conv1d.weight", pfx);
        cwick_st_tensor cv;
        if (cwick_safetensors_get(&d->saf, cn, &cv, err) != CWICK_OK) return -1;
        if (cv.dtype != CWICK_ST_BF16 || cv.rows != qkv_dim || cv.cols != taps) { cwick_error_set(err,CWICK_ERR_CONTRACT,"bb conv"); return -1; }
        const uint16_t *src = (const uint16_t *)cv.data;
        float *cw = cwick_xmalloc((size_t)taps * qkv_dim * sizeof(float));
        for (int c = 0; c < qkv_dim; c++) for (int k = 0; k < taps; k++) cw[(size_t)k*qkv_dim+c] = cwick_bf16_to_f32(src[(size_t)c*taps+k]);
        L->lin.conv = cw;
        if (!(L->lin.a_log = bb_vec(d, pfx, "linear_attn.A_log", lvh, err))) return -1;
        if (!(L->lin.dt_bias = bb_vec(d, pfx, "linear_attn.dt_bias", lvh, err))) return -1;
        if (!(L->lin.norm = bb_vec(d, pfx, "linear_attn.norm.weight", lvd, err))) return -1;
        d->bb_lin++;
    } else {
        if (!(L->attn.wq = bb_mat(d, pfx, "self_attn.q_proj.weight", qwidth, dim, err))) return -1;
        if (!(L->attn.wk = bb_mat(d, pfx, "self_attn.k_proj.weight", kv*hd, dim, err))) return -1;
        if (!(L->attn.wv = bb_mat(d, pfx, "self_attn.v_proj.weight", kv*hd, dim, err))) return -1;
        if (!(L->attn.wo = bb_mat(d, pfx, "self_attn.o_proj.weight", dim, heads*hd, err))) return -1;
        if (!(L->attn.q_norm = bb_vec(d, pfx, "self_attn.q_norm.weight", hd, err))) return -1;
        if (!(L->attn.k_norm = bb_vec(d, pfx, "self_attn.k_norm.weight", hd, err))) return -1;
        d->bb_full++;
    }
    return 0;
}

ace_dit *ace_dit_open(const char *dir, cwick_error *err) {
    cwick_pool_init();
    ace_dit *d = (ace_dit *)calloc(1, sizeof(ace_dit));
    if (!d) { cwick_error_set(err, CWICK_ERR_MEMORY, "ace dit oom"); return NULL; }
    if (cwick_safetensors_open(dir, &d->saf, err) != CWICK_OK) { free(d); return NULL; }
    d->saf_open = 1;

    d->bb_layers = count_layer_prefix(&d->saf, "model.transformer.layers.");
    d->prompt_layers = count_layer_prefix(&d->saf, "prompt_encoder.transformer.layers.");
    d->lyric_layers = count_layer_prefix(&d->saf, "lyrics_encoder.transformer.layers.");
    if (d->bb_layers != 24 || d->prompt_layers != 24 || d->lyric_layers != 24) {
        cwick_error_set(err, CWICK_ERR_CONTRACT,
                        "ace dit: towers are %d/%d/%d layers, expected 24 each",
                        d->bb_layers, d->prompt_layers, d->lyric_layers);
        goto fail;
    }

    cwick_st_tensor t;
    if (cwick_safetensors_get(&d->saf, "silence_latents", &t, err) != CWICK_OK) goto fail;
    if (t.dtype != CWICK_ST_F32 || t.cols % 128 != 0) {
        cwick_error_set(err, CWICK_ERR_CONTRACT, "ace dit: silence_latents is %lldx%lld, expect [*][*][128]",
                        (long long)t.rows, (long long)t.cols);
        goto fail;
    }
    d->silence = (const float *)t.data;   /* [frames][128], frame-major */
    d->silence_frames = t.cols / 128;

    if (cwick_safetensors_get(&d->saf, "prompt_encoder.embed_tokens.weight", &t, err) != CWICK_OK) goto fail;
    d->prompt_embed = (const uint16_t *)t.data;
    d->tower_dim = (int)t.cols;
    d->tower_vocab = (int)t.rows;
    if (cwick_safetensors_get(&d->saf, "lyrics_encoder.embed_tokens.weight", &t, err) != CWICK_OK) goto fail;
    d->lyric_embed = (const uint16_t *)t.data;

#define BIND_W(name, field, r, c) do { \
    if (cwick_safetensors_get(&d->saf, name, &t, err) != CWICK_OK) goto fail; \
    if (t.dtype != CWICK_ST_BF16 || (r) * (c) != t.rows * t.cols) { \
        cwick_error_set(err, CWICK_ERR_CONTRACT, "ace dit: %s shape", name); goto fail; } \
    d->field = (const uint16_t *)t.data; } while (0)
    BIND_W("model.target_proj.weight", tgt_w, 2048, 128);
    BIND_W("model.target_proj.bias", tgt_b, 2048, 1);
    BIND_W("model.src_proj.weight", src_w, 2048, 128);
    BIND_W("model.src_proj.bias", src_b, 2048, 1);
    BIND_W("model.proj_in.weight", pin_w, 2048, 8192);
    BIND_W("model.proj_in.bias", pin_b, 2048, 1);
    BIND_W("model.embeddings.mask_embed.weight", mask_e, 2, 2048);
    BIND_W("model.embeddings.time_embed.weight", time_e, 4096, 2048);
    BIND_W("model.embeddings.ace_music_token_embed.weight", m_emb, 32768, 512);
    BIND_W("model.embeddings.ace_music_token_proj.weight", m_proj, 2048, 512);
#undef BIND_W
    d->mask_rows = 2; d->time_rows = 4096; d->mrows = 32768; d->mwidth = 512;
#define BW(name, field, r, c) do { if (cwick_safetensors_get(&d->saf, name, &t, err) != CWICK_OK) goto fail; \
    if (t.dtype != CWICK_ST_BF16 || t.rows * t.cols != (int64_t)(r) * (c)) { cwick_error_set(err, CWICK_ERR_CONTRACT, "ace dit: %s", name); goto fail; } \
    d->field = (const uint16_t *)t.data; } while (0)
    BW("model.prompt_proj.weight", pj_w, 2048, 1024); BW("model.prompt_proj.bias", pj_b, 2048, 1);
    BW("model.lyric_proj.weight", lj_w, 2048, 1024); BW("model.lyric_proj.bias", lj_b, 2048, 1);
    BW("model.flow_head.weight", fh_w, 128, 2048); BW("model.flow_head.bias", fh_b, 128, 1);
    BW("model.proj_out.weight", po_w, 2048, 2048); BW("model.proj_out.bias", po_b, 2048, 1);
    BW("model.t_embed.mlp.0.weight", t0_w, 2048, 256); BW("model.t_embed.mlp.0.bias", t0_b, 2048, 1);
    BW("model.t_embed.mlp.2.weight", t2_w, 2048, 2048); BW("model.t_embed.mlp.2.bias", t2_b, 2048, 1);
    BW("model.vocal_ref_encoder.null_token", vocal, 2048, 1);
#undef BW
    d->bb_gate = 1; /* attn_output_gate true in tower config */
    d->po_wt = malloc((size_t)2048 * 2048 * 2);
    if (!d->po_wt) { cwick_error_set(err, CWICK_ERR_MEMORY, "po_wt"); goto fail; }
    for (int o = 0; o < 2048; o++) for (int i = 0; i < 2048; i++) d->po_wt[(size_t)o*2048+i] = d->po_w[(size_t)i*2048+o];
    if (cwick_safetensors_get(&d->saf, "model.final_norm.weight", &t, err) != CWICK_OK) goto fail;
    if (t.dtype != CWICK_ST_BF16 || t.rows * t.cols != 2048) { cwick_error_set(err, CWICK_ERR_CONTRACT, "bb norm"); goto fail; }
    d->bb_norm = (const float *)wid((const uint16_t *)t.data, 2048);
    for (int l = 0; l < 24; l++) if (bind_bb_layer(d, l, err) != 0) goto fail;
    for (int l = 0; l < 24; l++) {
        q35_layer *L = &d->bb[l];
        struct ace_bb_f32 *F = &d->bb_f32[l];
        F->w_gate = widen_bf16(L->w_gate, (int64_t)6144 * 2048);
        F->w_up   = widen_bf16(L->w_up,   (int64_t)6144 * 2048);
        F->w_down = widen_bf16(L->w_down, (int64_t)2048 * 6144);
        if (L->is_linear) {
            F->w_qkv = widen_bf16(L->lin.w_qkv, (int64_t)6144 * 2048);
            F->w_z   = widen_bf16(L->lin.w_z,   (int64_t)2048 * 2048);
            F->w_o   = widen_bf16(L->lin.w_o,   (int64_t)2048 * 2048);
        } else {
            F->wq = widen_bf16(L->attn.wq, (int64_t)4096 * 2048);
            F->wk = widen_bf16(L->attn.wk, (int64_t)512 * 2048);
            F->wv = widen_bf16(L->attn.wv, (int64_t)512 * 2048);
            F->wo = widen_bf16(L->attn.wo, (int64_t)2048 * 4096);
        }
        if (!F->w_gate || !F->w_up || !F->w_down ||
            (L->is_linear && (!F->w_qkv || !F->w_z || !F->w_o)) ||
            (!L->is_linear && (!F->wq || !F->wk || !F->wv || !F->wo))) {
            cwick_error_set(err, CWICK_ERR_MEMORY, "ace dit: widen backbone weights");
            goto fail;
        }
    }

    if (cwick_safetensors_get(&d->saf, "model.prompt_proj.weight", &t, err) != CWICK_OK) goto fail;
    d->bb_dim = (int)t.rows; /* prompt_proj [hidden_backbone, tower_dim] */

    /* The refiner lives on backbone layers 18-23 (three tensors each). */
    for (int l = 18; l < 24; l++) {
        char n[128];
        snprintf(n, sizeof(n), "model.transformer.layers.%d.refiner_key", l);
        if (cwick_safetensors_get(&d->saf, n, &t, err) != CWICK_OK) goto fail;
        snprintf(n, sizeof(n), "model.transformer.layers.%d.refiner_value", l);
        if (cwick_safetensors_get(&d->saf, n, &t, err) != CWICK_OK) goto fail;
        snprintf(n, sizeof(n), "model.transformer.layers.%d.refiner_scale", l);
        if (cwick_safetensors_get(&d->saf, n, &t, err) != CWICK_OK) goto fail;
        d->refiner_tensors += 3;
        snprintf(n, sizeof(n), "model.transformer.layers.%d.refiner_key", l);
        if (cwick_safetensors_get(&d->saf, n, &t, err) != CWICK_OK || t.rows != 16 || t.cols != 2048) { cwick_error_set(err,CWICK_ERR_CONTRACT,"refiner_key"); goto fail; }
        d->ref_key[l] = (const uint16_t *)t.data;
        snprintf(n, sizeof(n), "model.transformer.layers.%d.refiner_value", l);
        if (cwick_safetensors_get(&d->saf, n, &t, err) != CWICK_OK || t.rows != 16 || t.cols != 2048) { cwick_error_set(err,CWICK_ERR_CONTRACT,"refiner_value"); goto fail; }
        d->ref_val[l] = (const uint16_t *)t.data;
        snprintf(n, sizeof(n), "model.transformer.layers.%d.refiner_scale", l);
        if (cwick_safetensors_get(&d->saf, n, &t, err) != CWICK_OK || t.dtype != CWICK_ST_F32 || t.rows*t.cols!=1) { cwick_error_set(err,CWICK_ERR_CONTRACT,"refiner_scale"); goto fail; }
        d->ref_scale[l] = ((const float*)t.data)[0];
    }

    /* Read geometry from config.json (sampler + tower dims). */
    {
        char p[1200];
        snprintf(p, sizeof(p), "%s/config.json", dir);
        char *text = NULL; size_t len = 0;
        if (cwick_read_file(p, &text, &len) == 0) {
            cwick_error je; cwick_error_clear(&je);
            json_value *root = cwick_json_parse(text, len, &je);
            free(text);
            if (root) {
                json_value *tow = cwick_json_get(root, "tower");
                json_value *smp = cwick_json_get(root, "sampler");
                if (tow && tow->kind == JSON_OBJECT) {
                    json_value *v;
                    if ((v = cwick_json_get(tow, "hidden_size")) && v->kind == JSON_NUMBER) d->bb_dim = (int)v->integer;
                    if ((v = cwick_json_get(tow, "intermediate_size")) && v->kind == JSON_NUMBER) d->bb_inter = (int)v->integer;
                    if ((v = cwick_json_get(tow, "num_attention_heads")) && v->kind == JSON_NUMBER) d->bb_heads = (int)v->integer;
                    if ((v = cwick_json_get(tow, "num_key_value_heads")) && v->kind == JSON_NUMBER) d->bb_kv = (int)v->integer;
                    if ((v = cwick_json_get(tow, "head_dim")) && v->kind == JSON_NUMBER) d->bb_hd = (int)v->integer;
                }
                if (smp && smp->kind == JSON_OBJECT) {
                    json_value *v;
                    if ((v = cwick_json_get(smp, "num_steps")) && v->kind == JSON_NUMBER) d->steps = (int)v->integer;
                    if ((v = cwick_json_get(smp, "cfg_scale")) && v->kind == JSON_NUMBER) d->cfg = (float)v->number;
                    if ((v = cwick_json_get(smp, "shift")) && v->kind == JSON_NUMBER) d->shift = v->number;
                }
                cwick_json_free(root);
            }
        }
    }
    {
        char tp[1200];
        snprintf(tp, sizeof(tp), "%s/tokenizer", dir);
        cwick_model_spec spec;
        memset(&spec, 0, sizeof(spec));
        snprintf(spec.model_type, sizeof(spec.model_type), "%s", "qwen3");
        spec.vocab_size = d->tower_vocab;
        if (cwick_tokenizer_load(tp, &spec, &d->dtok, err) != CWICK_OK) goto fail;
    }

    return d;
fail:
    ace_dit_close(d);
    return NULL;
}

void ace_dit_close(ace_dit *d) {
    if (!d) return;
    for (int l = 0; l < 24; l++) {
        free(d->bb[l].in_norm); free(d->bb[l].post_norm);
        free(d->bb[l].lin.a_log); free(d->bb[l].lin.dt_bias); free(d->bb[l].lin.norm); free(d->bb[l].lin.conv);
        free(d->bb[l].attn.q_norm); free(d->bb[l].attn.k_norm);
    }
    free((void *)d->bb_norm);
    free(d->po_wt);
    for (int l = 0; l < 24; l++) {
        struct ace_bb_f32 *F = &d->bb_f32[l];
        free(F->w_gate); free(F->w_up); free(F->w_down);
        free(F->w_qkv); free(F->w_z); free(F->w_o);
        free(F->wq); free(F->wk); free(F->wv); free(F->wo);
    }
    if (d->dtok) cwick_tokenizer_free(d->dtok);
    if (d->saf_open) cwick_safetensors_close(&d->saf);
    free(d);
}

void ace_dit_report(const ace_dit *d) {
    if (!d) return;
    printf("ACE DiT: backbone %dL dim=%d inter=%d heads=%d kv=%d hd=%d | towers %dL dim=%d | "
           "refiner=%d tensors | silence=%lldx128 | sampler steps=%d cfg=%.2f shift=%.2f\n",
           d->bb_layers, d->bb_dim, d->bb_inter, d->bb_heads, d->bb_kv, d->bb_hd,
           d->prompt_layers, d->tower_dim, d->refiner_tensors,
           (long long)d->silence_frames, d->steps, d->cfg, d->shift);
    printf("ACE DiT backbone bound: %d linear + %d full layers\n", d->bb_lin, d->bb_full);
}

bool ace_dit_tokenize(ace_dit *d, const char *text, uint32_t **ids, int64_t *n, cwick_error *err) {
    return cwick_tokenizer_encode(d->dtok, text, ids, n, err) == CWICK_OK;
}
const uint16_t *ace_dit_prompt_embed_row(const ace_dit *d, uint32_t id) {
    return d->prompt_embed + (size_t)id * (size_t)d->tower_dim;
}
int ace_dit_tower_dim(const ace_dit *d) { return d->tower_dim; }

/* Audio-branch input: target/value + source + mask + time-mark + music token,
 * projected through proj_in. Matches FlowText2Music.forward's audio frames. */
int ace_dit_audio_frames(ace_dit *d, const float *value, const float *source,
                         const int32_t *chunk_mask, const int32_t *codes, int F,
                         float *out) {
    const int H = d->bb_dim, MW = d->mwidth, FH = 4 * H;
    float *tgt = malloc((size_t)F * H * 4), *src = malloc((size_t)F * H * 4);
    float *cat = malloc((size_t)F * FH * 4), *aud = malloc((size_t)F * H * 4);
    float *mh = malloc((size_t)F * MW * 4), *mus = malloc((size_t)F * H * 4);
    if (!tgt || !src || !cat || !aud || !mh || !mus) { free(tgt);free(src);free(cat);free(aud);free(mh);free(mus); return -1; }
    cwick_gemm_bf16(tgt, F, 128, H, value, d->tgt_w);
    cwick_gemm_bf16(src, F, 128, H, source, d->src_w);
    for (int t = 0; t < F; t++) {
        for (int c = 0; c < H; c++) {
            tgt[(size_t)t * H + c] += cwick_bf16_to_f32(d->tgt_b[c]);
            src[(size_t)t * H + c] += cwick_bf16_to_f32(d->src_b[c]);
        }
        int mk = (chunk_mask[t] != 0) ? 1 : 0;
        if (mk >= d->mask_rows) mk = d->mask_rows - 1;
        int mark = (t % 5 == 0) ? (t / 5 + 1) : 0;
        if (mark >= d->time_rows) mark = d->time_rows - 1;
        float *row = cat + (size_t)t * FH;
        memcpy(row, tgt + (size_t)t * H, (size_t)H * 4);
        memcpy(row + H, src + (size_t)t * H, (size_t)H * 4);
        for (int c = 0; c < H; c++) {
            row[2 * H + c] = cwick_bf16_to_f32(d->mask_e[(size_t)mk * H + c]);
            row[3 * H + c] = cwick_bf16_to_f32(d->time_e[(size_t)mark * H + c]);
        }
        int code = codes[t];
        if (code < 0 || code >= d->mrows) code = 0;
        const uint16_t *erow = d->m_emb + (size_t)code * MW;
        for (int c = 0; c < MW; c++) mh[(size_t)t * MW + c] = cwick_bf16_to_f32(erow[c]);
    }
    cwick_gemm_bf16(aud, F, FH, H, cat, d->pin_w);
    cwick_gemm_bf16(mus, F, MW, H, mh, d->m_proj);
    for (int t = 0; t < F; t++)
        for (int c = 0; c < H; c++)
            out[(size_t)t * H + c] = aud[(size_t)t * H + c] + cwick_bf16_to_f32(d->pin_b[c]) +
                                     mus[(size_t)t * H + c];
    free(tgt); free(src); free(cat); free(aud); free(mh); free(mus);
    return 0;
}

/* ================= backbone forward (bidirectional) ================= */
#define BBD 2048
#define BBH 8
#define BBKV 2
#define BBHD 256
#define BBINT 6144
#define LKH 16
#define LVH 16
#define LKD 128
#define LVD 128
#define QKV (2 * LKH * LKD + LVH * LVD)
#define VAL (LVH * LVD)
#define TAPS 4
#define BBROT 64

static int prof_on(void) { const char *e = getenv("ACE_PROF"); return e && *e && *e != '0'; }
static double now_s(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
static double prof_t[16];

static float sp_f(float x){ return x > 20.f ? x : log1pf(expf(x)); }
static inline float bfh(const uint16_t *p){ return cwick_bf16_to_f32(*p); }

/* Qwen3.5 RMSNorm: weight stores the delta -> (1 + w). */
static void bnorm(float *out, const float *in, int n, const float *w) {
    float acc = 0.f;
    for (int i = 0; i < n; i++) acc += in[i] * in[i];
    float rstd = 1.f / sqrtf(acc / (float)n + 1e-6f);
    if (w) for (int i = 0; i < n; i++) out[i] = in[i] * rstd * (1.f + w[i]);
    else for (int i = 0; i < n; i++) out[i] = in[i] * rstd;
}
typedef struct { float *out; const float *in; int n, D; const float *w; } bnorm_rows_arg;
static void bnorm_rows_worker(void *ap, int64_t lo, int64_t hi) {
    bnorm_rows_arg *a = (bnorm_rows_arg *)ap;
    for (int t = (int)lo; t < (int)hi; t++)
        bnorm(a->out + (size_t)t * a->D, a->in + (size_t)t * a->D, a->D, a->w);
}
static void bnorm_rows(float *out, const float *in, int n, int D, const float *w) {
    bnorm_rows_arg a = { out, in, n, D, w };
    if (n < 512) { bnorm_rows_worker(&a, 0, n); return; }
    cwick_pool_for_items(n, &a, bnorm_rows_worker);
}

/* Rotate the first `2*nfreq` dims: each pair (i, i+nfreq) by its own angle
 * t*freqs[i]. (A single rope1(c,s) over all pairs is wrong: every pair has a
 * different frequency.) */
static void rope_pos(float *v, int t, const float *freqs, int nfreq) {
    for (int i = 0; i < nfreq; i++) {
        float a = (float)t * freqs[i];
        float c = cosf(a), s = sinf(a);
        float x0 = v[i], x1 = v[i + nfreq];
        v[i] = x0 * c - x1 * s; v[i + nfreq] = x1 * c + x0 * s;
    }
}

static int ace_metal_on(void) {
    static int v = -1;
    if (v < 0) v = cwick_metal_backend_active();
    return v;
}

typedef struct {
    const float *w, *in;
    float *out;
    int64_t rows, k, cols, tile;
} ace_f32_gemm_arg;

static void ace_f32_gemm_range(void *ap, int64_t t0, int64_t t1) {
    ace_f32_gemm_arg *a = (ace_f32_gemm_arg *)ap;
    int64_t c0 = t0 * a->tile, c1 = t1 * a->tile;
    if (c1 > a->cols) c1 = a->cols;
    if (c0 >= c1) return;
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                (int)a->rows, (int)(c1 - c0), (int)a->k,
                1.0f, a->in, (int)a->k, a->w + c0 * a->k, (int)a->k,
                0.0f, a->out + c0, (int)a->cols);
}

/* Pre-widened f32 weight GEMM over the same output-column tiling as
 * cwick_gemm_bf16, without the per-call BF16->F32 conversion. A NULL f32
 * weight pointer falls back to the BF16 tile path. */
static void ace_gemm_f32(float *out, int64_t rows, int64_t k, int64_t cols,
                         const float *in, const float *wf32, const void *wbf16) {
    if (!wf32) { cwick_gemm_bf16(out, rows, k, cols, in, wbf16); return; }
    int64_t tile = 256;
    if (tile > cols) tile = cols;
    int64_t ntiles = (cols + tile - 1) / tile;
    ace_f32_gemm_arg a;
    a.w = wf32; a.in = in; a.out = out; a.rows = rows; a.k = k;
    a.cols = cols; a.tile = tile;
    if (rows <= 16) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    (int)rows, (int)cols, (int)k,
                    1.0f, in, (int)k, wf32, (int)k,
                    0.0f, out, (int)cols);
        return;
    }
    cwick_pool_for(ntiles, &a, ace_f32_gemm_range);
    static int checked = 0;
    if (!checked && getenv("ACE_CHECK_GEMM")) {
        checked = 1;
        float *ref = malloc((size_t)rows * (size_t)cols * 4);
        cwick_gemm_bf16(ref, rows, k, cols, in, wbf16);
        float md = 0.f;
        for (int64_t i = 0; i < rows * cols; i++) {
            float dd = fabsf(ref[i] - out[i]);
            if (dd > md) md = dd;
        }
        fprintf(stderr, "[CHECK] %lldx%lldx%lld maxdiff %g out0 %g ref0 %g\n",
                (long long)rows, (long long)k, (long long)cols, md, out[0], ref[0]);
        free(ref);
    }
}

static void ace_gemm_bf16(float *out, int64_t rows, int64_t k, int64_t cols,
                          const float *in, const void *w) {
    /* The Metal BF16 GEMM is only numerically sound up to a few hundred rows;
     * a single 768-row window (the >=26 s case) it silently mis-computes and
     * the track comes out spectrally wrong. Chunk the row dimension back into
     * that verified range so a multi-window song keeps the speedup without the
     * corruption. If any chunk refuses, fall back to the whole CPU GEMM. */
    /* On by default wherever Metal is up; ACE_GEMM_GPU=0/off/false turns it
     * back to the CPU GEMM for A/B measurement. */
    const char *gpu_env = getenv("ACE_GEMM_GPU");
    bool gpu_on = !(gpu_env && *gpu_env &&
                    (gpu_env[0] == '0' || strcmp(gpu_env, "off") == 0 ||
                     strcmp(gpu_env, "false") == 0));
    if (gpu_on && cols >= 64 && (k % 128) == 0 &&
        (cols % 64) == 0 && ace_metal_on()) {
        const int64_t kGpuRows = 384;
        bool ok = true;
        for (int64_t r = 0; r < rows && ok; r += kGpuRows) {
            int64_t n = rows - r;
            if (n > kGpuRows) n = kGpuRows;
            if (n < 16 ||
                !cwick_metal_gemm_bf16(w, in + (size_t)r * (size_t)k,
                                       out + (size_t)r * (size_t)cols,
                                       (uint32_t)k, (uint32_t)cols, (uint32_t)n))
                ok = false;
        }
        if (ok) return;
    }
    cwick_gemm_bf16(out, rows, k, cols, in, w);
}

/* GDN mixer: xn[N][D] -> mixed[N][D]; also post-silu conv query -> qout[N][2000? =LVH*LKD]. */

typedef struct { const float *conv,*av,*bv; float *S,*o; const q35_layer *L; int N; } gdn_h_arg;
static void gdn_heads(void *ap, int64_t lo, int64_t hi) {
    gdn_h_arg *a=(gdn_h_arg*)ap;
    for (int vh=(int)lo; vh<(int)hi; vh++) {
        const int kh=vh;
        float *Sv = a->S + (size_t)vh*LKD*LVD;
        float alog=a->L->lin.a_log[vh], dtb=a->L->lin.dt_bias[vh];
        for (int t=0;t<a->N;t++) {
            const float *row=a->conv+(size_t)t*QKV;
            const float *q=row+(size_t)kh*LKD;
            const float *k=row+(size_t)LKH*LKD+(size_t)kh*LKD;
            const float *v=row+2*LKH*LKD+(size_t)vh*LVD;
            float g=-expf(alog)*sp_f(a->av[(size_t)t*LVH+vh]+dtb);
            float decay=expf(g), beta=1.f/(1.f+expf(-a->bv[(size_t)t*LVH+vh]));
            float qs=0.f,ks=0.f;
            for(int i=0;i<LKD;i++){qs+=q[i]*q[i];ks+=k[i]*k[i];}
            float qi=(1.f/fmaxf(sqrtf(qs),1e-6f))*(1.f/sqrtf((float)LKD)), ki=1.f/fmaxf(sqrtf(ks),1e-6f);
#if defined(__aarch64__)
            const float32x4_t vdecay = vdupq_n_f32(decay);
            float sk[LVD] __attribute__((aligned(16)));
            float tmp[LVD] __attribute__((aligned(16)));
            float od[LVD] __attribute__((aligned(16)));
            for (int c = 0; c < LVD; c += 4) vst1q_f32(sk + c, vdupq_n_f32(0.f));
            for (int r = 0; r < LKD; r++) {
                float kr = k[r] * ki;
                const float32x4_t vkr = vdupq_n_f32(kr);
                float *srow = Sv + (size_t)r * LVD;
                for (int c = 0; c < LVD; c += 4) {
                    float32x4_t sv = vld1q_f32(srow + c);
                    sv = vmulq_f32(sv, vdecay);
                    vst1q_f32(srow + c, sv);
                    vst1q_f32(sk + c, vmlaq_f32(vld1q_f32(sk + c), sv, vkr));
                }
            }
            const float32x4_t vbeta = vdupq_n_f32(beta);
            for (int c = 0; c < LVD; c += 4) {
                float32x4_t skv = vld1q_f32(sk + c);
                float32x4_t vv = vld1q_f32(v + c);
                vst1q_f32(tmp + c, vmulq_f32(vbeta, vsubq_f32(vv, skv)));
                vst1q_f32(od + c, vdupq_n_f32(0.f));
            }
            for (int r = 0; r < LKD; r++) {
                float kr = k[r] * ki;
                float qr = q[r] * qi;
                const float32x4_t vkr = vdupq_n_f32(kr);
                const float32x4_t vqr = vdupq_n_f32(qr);
                float *srow = Sv + (size_t)r * LVD;
                for (int c = 0; c < LVD; c += 4) {
                    float32x4_t sv = vld1q_f32(srow + c);
                    sv = vmlaq_f32(sv, vld1q_f32(tmp + c), vkr);
                    vst1q_f32(srow + c, sv);
                    vst1q_f32(od + c, vmlaq_f32(vld1q_f32(od + c), sv, vqr));
                }
            }
            float *dst = a->o + (size_t)t*VAL + (size_t)vh*LVD;
            for (int c = 0; c < LVD; c += 4) vst1q_f32(dst + c, vld1q_f32(od + c));
#else
            float tmp[LVD];
            for(int c=0;c<LVD;c++){float sk=0.f; for(int r=0;r<LKD;r++){Sv[(size_t)r*LVD+c]*=decay; sk+=Sv[(size_t)r*LVD+c]*(k[r]*ki);} tmp[c]=beta*(v[c]-sk);}
            for(int r=0;r<LKD;r++){float kr=k[r]*ki; for(int c=0;c<LVD;c++) Sv[(size_t)r*LVD+c]+=kr*tmp[c];}
            for(int c=0;c<LVD;c++){float od=0.f; for(int r=0;r<LKD;r++) od+=Sv[(size_t)r*LVD+c]*(q[r]*qi); a->o[(size_t)t*VAL+(size_t)vh*LVD+c]=od;}
#endif
        }
    }
}

typedef struct { const float *qkv, *cw; float *conv; int nrow, qcols, tapn; } ace_conv_arg;
static void ace_conv_worker(void *ap, int64_t lo, int64_t hi) {
    ace_conv_arg *a = (ace_conv_arg *)ap;
    const int qcols = a->qcols, tapn = a->tapn;
    for (int t = (int)lo; t < (int)hi; t++)
        for (int ch = 0; ch < qcols; ch++) {
            float acc = 0.f;
            for (int k = 0; k < tapn; k++) {
                int pos = t - (tapn - 1) + k;
                if (pos >= 0) acc += a->qkv[(size_t)pos * qcols + ch] *
                                       a->cw[(size_t)k * qcols + ch];
            }
            a->conv[(size_t)t * qcols + ch] = acc / (1.f + expf(-acc));
        }
}

typedef struct { float *o, *qout; const float *z, *conv, *norm; int nrow, vd, qcols; } ace_normz_arg;
static void ace_normz_worker(void *ap, int64_t lo, int64_t hi) {
    ace_normz_arg *a = (ace_normz_arg *)ap;
    for (int t = (int)lo; t < (int)hi; t++) {
        for (int vh = 0; vh < LVH; vh++) {
            float *oh = a->o + (size_t)t * a->vd + (size_t)vh * LVD;
            float acc = 0.f;
            for (int c = 0; c < LVD; c++) acc += oh[c] * oh[c];
            float rstd = 1.f / sqrtf(acc / LVD + 1e-6f);
            for (int c = 0; c < LVD; c++) {
                float nv = oh[c] * rstd * a->norm[c];
                float zz = a->z[(size_t)t * a->vd + (size_t)vh * LVD + c];
                oh[c] = nv * (zz / (1.f + expf(-zz)));
            }
            if (a->qout) {
                const float *cq = a->conv + (size_t)t * a->qcols + (size_t)vh * 128;
                memcpy(a->qout + (size_t)t * a->vd + (size_t)vh * 128, cq, 128 * sizeof(float));
            }
        }
    }
}

static void bb_gdn(ace_dit *d, q35_layer *L, const float *xn, int N, float *mixed, float *qout) {
    struct ace_bb_f32 *FW = &d->bb_f32[L - d->bb];
    const int D = BBD;
    float *qkv = malloc((size_t)N * QKV * 4), *z = malloc((size_t)N * VAL * 4);
    float *av = malloc((size_t)N * LVH * 4), *bv = malloc((size_t)N * LVH * 4);
    float *conv = malloc((size_t)N * QKV * 4), *o = malloc((size_t)N * VAL * 4);
    float *S = malloc((size_t)LVH * LKD * LVD * 4);
    if (!qkv || !z || !av || !bv || !conv || !o || !S) { free(qkv);free(z);free(av);free(bv);free(conv);free(o);free(S); return; }
    int pf = prof_on(); double t0 = pf ? now_s() : 0;
    ace_gemm_f32(qkv, N, D, QKV, xn, FW->w_qkv, L->lin.w_qkv);
    ace_gemm_f32(z, N, D, VAL, xn, FW->w_z, L->lin.w_z);
    ace_gemm_bf16(av, N, D, LVH, xn, L->lin.w_a);
    ace_gemm_bf16(bv, N, D, LVH, xn, L->lin.w_b);
    if (pf) { double t = now_s(); prof_t[1] += t - t0; t0 = t; }
    /* depthwise causal conv (taps 4) then SiLU */
    { ace_conv_arg ca = { qkv, L->lin.conv, conv, N, QKV, TAPS };
      if (N < 512) ace_conv_worker(&ca, 0, N);
      else cwick_pool_for_items(N, &ca, ace_conv_worker); }
    if (pf) { double t = now_s(); prof_t[2] += t - t0; t0 = t; }
    memset(S, 0, (size_t)LVH * LKD * LVD * 4);
    { gdn_h_arg ga; ga.conv=conv; ga.av=av; ga.bv=bv; ga.S=S; ga.o=o; ga.L=L; ga.N=N;
      cwick_pool_for_items(LVH, &ga, gdn_heads); }
    if (pf) { double t = now_s(); prof_t[3] += t - t0; t0 = t; }
    /* gated RMSNorm per value head + SiLU(z) gate; also capture post-silu conv q for refiner */
    { ace_normz_arg na = { o, qout, z, conv, L->lin.norm, N, VAL, QKV };
      if (N < 512) ace_normz_worker(&na, 0, N);
      else cwick_pool_for_items(N, &na, ace_normz_worker); }
    if (pf) { double t = now_s(); prof_t[4] += t - t0; t0 = t; }
    ace_gemm_f32(mixed, N, VAL, D, o, FW->w_o, L->lin.w_o);
    if (pf) prof_t[5] += now_s() - t0;
    free(qkv); free(z); free(av); free(bv); free(conv); free(o); free(S);
}

static void gemm_bias(float *out, int64_t rows, int64_t k, int64_t cols, const float *in,
                      const uint16_t *w, const uint16_t *b) {
    ace_gemm_bf16(out, rows, k, cols, in, w);
    if (b) for (int64_t r = 0; r < rows; r++) for (int64_t c = 0; c < cols; c++) out[r * cols + c] += bfh(b + c);
}

typedef struct {
    const float *qout, *kb, *vb, *qg, *sc;
    float *obuf;
    int N, h, ob, KV;
} attn_head_arg;

static void attn_head_worker(void *ap, int64_t lo, int64_t hi) {
    attn_head_arg *a = (attn_head_arg *)ap;
    const int N = a->N, HD = BBHD, ob = a->ob, QW = BBH * HD * 2;
    const int KV = a->KV;
    for (int h = (int)lo; h < (int)hi; h++) {
        const int kvh = h / (BBH / KV);
        const float *Q = a->qout + (size_t)h * HD;
        const float *K = a->kb + (size_t)kvh * HD;
        const float *V = a->vb + (size_t)kvh * HD;
        float *S = (float *)a->sc + (size_t)h * (size_t)N * (size_t)N;
        /* S[N,N] = (1/16) * Q[N,HD] * K[N,HD]^T */
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    N, N, HD, 0.0625f, Q, ob, K, KV * HD,
                    0.0f, S, N);
        for (int t = 0; t < N; t++) {
            float *row = S + (size_t)t * N;
            float mx = -1e30f;
            for (int j = 0; j < N; j++) if (row[j] > mx) mx = row[j];
            float sum = 0.f;
            for (int j = 0; j < N; j++) { float e = expf(row[j] - mx); row[j] = e; sum += e; }
            float inv = sum > 0.f ? 1.f / sum : 0.f;
            for (int j = 0; j < N; j++) row[j] *= inv;
        }
        /* obuf[N, ob] head slice = P[N,N] * V[N,HD] */
        float *O = a->obuf + (size_t)h * HD;
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    N, HD, N, 1.0f, S, N, V, KV * HD,
                    0.0f, O, ob);
        for (int t = 0; t < N; t++) {
            const float *gate = a->qg + (size_t)t * QW + (size_t)h * HD * 2 + HD;
            float *o = O + (size_t)t * ob;
            for (int i = 0; i < HD; i++)
                o[i] *= 1.f / (1.f + expf(-gate[i]));
        }
    }
}

static void bb_attn(ace_dit *d, q35_layer *L, const float *xn, int N, float *mixed, float *qout) {
    struct ace_bb_f32 *FW = &d->bb_f32[L - d->bb];
    const int D = BBD, H = BBH, KV = BBKV, HD = BBHD, QW = H * HD * 2, ob = H * HD;
    float *qg = malloc((size_t)N * QW * 4), *kb = malloc((size_t)N * KV * HD * 4),
          *vb = malloc((size_t)N * KV * HD * 4),
          *obuf = malloc((size_t)N * ob * 4);
    float *sc = NULL;
    int use_blas = !getenv("ACE_ATTN_SCALAR");
    if (use_blas && !(sc = malloc((size_t)H * (size_t)N * (size_t)N * 4))) use_blas = 0;
    float freqs[32];
    for (int i = 0; i < 32; i++) freqs[i] = powf(1e7f, -(float)(2 * i) / (float)BBROT);
    { static int fr=0; if(getenv("ACE_FREQ")&&!fr){fr=1; fprintf(stderr,"[F] freqs %.6f %.6f %.6f | cos(1*f) %.5f %.5f %.5f\n",freqs[0],freqs[1],freqs[2],cosf(freqs[0]),cosf(freqs[1]),cosf(freqs[2]));}}
    if (!qg || !kb || !vb || !obuf || (use_blas && !sc)) { free(qg); free(kb); free(vb); free(sc); free(obuf); return; }
    (void)D;
    int pf = prof_on(); double t0 = pf ? now_s() : 0;
    ace_gemm_f32(qg, N, D, QW, xn, FW->wq, L->attn.wq);
    ace_gemm_f32(kb, N, D, KV * HD, xn, FW->wk, L->attn.wk);
    ace_gemm_f32(vb, N, D, KV * HD, xn, FW->wv, L->attn.wv);
    if (pf) { double t = now_s(); prof_t[7] += t - t0; t0 = t; }
    for (int t = 0; t < N; t++) {
        for (int h = 0; h < H; h++) {
            float *qh = qg + (size_t)t * QW + (size_t)h * HD * 2;
            bnorm(qh, qh, HD, L->attn.q_norm);
            rope_pos(qh, t, freqs, BBROT / 2);
            memcpy(qout + (size_t)t * ob + (size_t)h * HD, qh, HD * 4);
        }
        for (int kh = 0; kh < KV; kh++) {
            float *k = kb + (size_t)t * (KV * HD) + (size_t)kh * HD;
            bnorm(k, k, HD, L->attn.k_norm);
            rope_pos(k, t, freqs, BBROT / 2);
        }
    }
    if (pf) { double t = now_s(); prof_t[8] += t - t0; t0 = t; }
    { static int f2=1; if(getenv("ACE_DUMP_QK")&&f2){ f2=0; FILE*fp=fopen("/tmp/q_c.f32","wb"); if(fp){fwrite(qout,4,(size_t)N*ob,fp);fclose(fp);} fp=fopen("/tmp/k_c.f32","wb"); if(fp){fwrite(kb,4,(size_t)N*KV*HD,fp);fclose(fp);} fp=fopen("/tmp/v_c.f32","wb"); if(fp){fwrite(vb,4,(size_t)N*KV*HD,fp);fclose(fp);} } }
    if (use_blas) {
        attn_head_arg ah;
        ah.qout = qout; ah.kb = kb; ah.vb = vb; ah.qg = qg; ah.sc = sc;
        ah.obuf = obuf; ah.N = N; ah.ob = ob; ah.KV = KV;
        cwick_pool_for_items(H, &ah, attn_head_worker);
    } else {
        for (int h = 0; h < H; h++) {
            const int kvh = h / (H / KV);
            for (int t = 0; t < N; t++) {
                const float *q = qout + (size_t)t * ob + (size_t)h * HD;
                float mx = -1e30f;
                for (int j = 0; j < N; j++) {
                    const float *k = kb + (size_t)j * (KV * HD) + (size_t)kvh * HD;
                    float s = 0.f; for (int i = 0; i < HD; i++) s += q[i] * k[i];
                    s *= 0.0625f; /* 1/sqrt(256) */
                    sc[j] = s; if (s > mx) mx = s;
                }
                float sum = 0.f;
                for (int j = 0; j < N; j++) { sc[j] = expf(sc[j] - mx); sum += sc[j]; }
                float inv = sum > 0 ? 1.f / sum : 0.f;
                float *o = obuf + (size_t)t * ob + (size_t)h * HD;
                float acc[256]; for (int i = 0; i < HD; i++) acc[i] = 0.f;
                for (int j = 0; j < N; j++) {
                    float p = sc[j] * inv;
                    const float *v = vb + (size_t)j * (KV * HD) + (size_t)kvh * HD;
                    for (int i = 0; i < HD; i++) acc[i] += p * v[i];
                }
                const float *gate = qg + (size_t)t * QW + (size_t)h * HD * 2 + HD;
                for (int i = 0; i < HD; i++) o[i] = acc[i] * (1.f / (1.f + expf(-gate[i])));
            }
        }
    }
    if (pf) { double t = now_s(); prof_t[9] += t - t0; t0 = t; }
    if (getenv("ACE_WOT")) {
        uint16_t *wt = malloc((size_t)D*ob*2);
        for (int o=0;o<D;o++) for (int i=0;i<ob;i++) wt[(size_t)o*ob+i]=L->attn.wo[(size_t)i*D+o];
        ace_gemm_bf16(mixed, N, ob, D, obuf, wt); free(wt);
    } else ace_gemm_f32(mixed, N, ob, D, obuf, FW->wo, L->attn.wo);
    if (pf) prof_t[10] += now_s() - t0;
    free(qg); free(kb); free(vb); free(sc); free(obuf);
}

typedef struct { const ace_dit *d; float *mixed; const float *qout;
    int l, N, audio_start, heads, width; float sc; } ace_ref_arg;
static void ace_ref_worker(void *ap, int64_t lo, int64_t hi) {
    ace_ref_arg *a = (ace_ref_arg *)ap;
    const int l = a->l, row = a->heads * a->width, width = a->width;
    float prob[16];
    for (int t = a->audio_start + (int)lo; t < a->audio_start + (int)hi; t++) {
        for (int h = 0; h < a->heads; h++) {
            const float *q = a->qout + (size_t)t * row + (size_t)h * width;
            float mx = -1e30f;
            for (int j = 0; j < 16; j++) {
                const uint16_t *kr = a->d->ref_key[l] + (size_t)j * 2048 + (size_t)h * width;
                float s = 0.f; for (int i = 0; i < width; i++) s += q[i] * bfh(kr + i);
                s /= sqrtf((float)width);
                prob[j] = s; if (s > mx) mx = s;
            }
            float sum = 0.f;
            for (int j = 0; j < 16; j++) { prob[j] = expf(prob[j] - mx); sum += prob[j]; }
            float inv = sum > 0 ? 1.f / sum : 0.f;
            float upd[256];
            for (int i = 0; i < width; i++) upd[i] = 0.f;
            for (int j = 0; j < 16; j++) {
                const uint16_t *vr = a->d->ref_val[l] + (size_t)j * 2048 + (size_t)h * width;
                float p = prob[j] * inv;
                for (int i = 0; i < width; i++) upd[i] += p * bfh(vr + i);
            }
            float *m = a->mixed + (size_t)t * row + (size_t)h * width;
            for (int i = 0; i < width; i++) m[i] += a->sc * upd[i];
        }
    }
}
static void bb_refiner(ace_dit *d, int l, float *mixed, const float *qout, int N, int audio_start, int heads, int width) {
    ace_ref_arg a = { d, mixed, qout, l, N, audio_start, heads, width, d->ref_scale[l] };
    int n = N - audio_start;
    if (n <= 0) return;
    if (n < 512) ace_ref_worker(&a, 0, n);
    else cwick_pool_for_items(n, &a, ace_ref_worker);
}

typedef struct { float *g; const float *u; int64_t n; } ace_glu_arg;
static void ace_glu_range(void *ap, int64_t lo, int64_t hi) {
    ace_glu_arg *a = (ace_glu_arg *)ap;
    for (int64_t i = lo; i < hi; i++)
        a->g[i] = (a->g[i] / (1.f + expf(-a->g[i]))) * a->u[i];
}

static void bb_backbone(ace_dit *d, float *x, int N, int audio_start) {
    const int D = BBD;
    int pf = prof_on();
    int norel = getenv("ACE_NOREF") != NULL;
    if (getenv("ACE_DUMP_PACK")) { FILE *fp=fopen("/tmp/pack_c.f32","wb"); if(fp){fwrite(x,4,(size_t)N*D,fp);fclose(fp);} }
    float *xn = malloc((size_t)N * D * 4), *mixed = malloc((size_t)N * D * 4),
          *qout = malloc((size_t)N * 2048 * 4), *rev = malloc((size_t)N * D * 4);
    if (!xn || !mixed || !qout || !rev) { free(xn); free(mixed); free(qout); free(rev); return; }
    for (int l = 0; l < 24; l++) {
        q35_layer *L = &d->bb[l];
        double t0 = pf ? now_s() : 0;
        bnorm_rows(xn, x, N, D, L->in_norm);
        if (pf) { double t = now_s(); prof_t[0] += t - t0; t0 = t; }
        if (L->is_linear) {
            int r = (l & 1);
            if (r) { for (int t = 0; t < N; t++) memcpy(rev + (size_t)t * D, xn + (size_t)(N - 1 - t) * D, D * 4);
                     bb_gdn(d, L, rev, N, mixed, qout);
                     for (int t = 0; t < N / 2; t++) {
                         for (int c = 0; c < D; c++) { float a = mixed[(size_t)t*D+c]; mixed[(size_t)t*D+c]=mixed[(size_t)(N-1-t)*D+c]; mixed[(size_t)(N-1-t)*D+c]=a; }
                         for (int c = 0; c < 2048; c++) { float a = qout[(size_t)t*2048+c]; qout[(size_t)t*2048+c]=qout[(size_t)(N-1-t)*2048+c]; qout[(size_t)(N-1-t)*2048+c]=a; }
                     } }
            else bb_gdn(d, L, xn, N, mixed, qout);
            if (pf) t0 = now_s();
            if (l >= 18 && !norel) bb_refiner(d, l, mixed, qout, N, audio_start, LVH, LKD);
            if (pf) prof_t[6] += now_s() - t0;
        } else {
            bb_attn(d, L, xn, N, mixed, qout);
            if (getenv("ACE_DUMP_ATTN") && l == 3) { FILE*fp=fopen("/tmp/attn_c.f32","wb"); if(fp){fwrite(mixed,4,(size_t)N*D,fp);fclose(fp);} }
            if (pf) t0 = now_s();
            if (l >= 18 && !norel) bb_refiner(d, l, mixed, qout, N, audio_start, BBH, BBHD);
            if (pf) prof_t[6] += now_s() - t0;
        }
        if (pf) t0 = now_s();
        for (int t = 0; t < N; t++) for (int c = 0; c < D; c++) x[(size_t)t*D+c] += mixed[(size_t)t*D+c];
        if (pf) prof_t[11] += now_s() - t0;
        t0 = pf ? now_s() : 0;
        bnorm_rows(xn, x, N, D, L->post_norm);
        if (pf) { double t = now_s(); prof_t[0] += t - t0; t0 = t; }
        {
            float *g = malloc((size_t)N * BBINT * 4), *u = malloc((size_t)N * BBINT * 4);
            struct ace_bb_f32 *FW = &d->bb_f32[l];
            ace_gemm_f32(g, N, D, BBINT, xn, FW->w_gate, L->w_gate);
            ace_gemm_f32(u, N, D, BBINT, xn, FW->w_up, L->w_up);
            { ace_glu_arg ga = { g, u, (int64_t)N * BBINT };
              if (ga.n < 512) ace_glu_range(&ga, 0, ga.n);
              else cwick_pool_for_items(ga.n, &ga, ace_glu_range); }
            ace_gemm_f32(mixed, N, BBINT, D, g, FW->w_down, L->w_down);
            free(g); free(u);
        }
        if (pf) prof_t[12] += now_s() - t0;
        t0 = pf ? now_s() : 0;
        for (int t = 0; t < N; t++) for (int c = 0; c < D; c++) x[(size_t)t*D+c] += mixed[(size_t)t*D+c];
        if (pf) prof_t[11] += now_s() - t0;
        { const char *st=getenv("ACE_STOP"); if(st && l==atoi(st)-1){ FILE*fp=fopen("/tmp/stop_c.f32","wb"); if(fp){fwrite(x,4,(size_t)N*D,fp);fclose(fp);} free(xn);free(mixed);free(qout);free(rev); return; } }
    }
    bnorm_rows(x, x, N, D, d->bb_norm);
    if (pf) { fprintf(stderr, "[ACE_PROF] N=%d in_norm=%.3f gdn_gemm=%.3f conv=%.3f gdn_core=%.3f normz=%.3f gdn_o=%.3f ref=%.3f attn_proj=%.3f rope=%.3f attn_core=%.3f attn_o=%.3f mlp=%.3f resid=%.3f\n",
        N, prof_t[0], prof_t[1], prof_t[2], prof_t[3], prof_t[4], prof_t[5], prof_t[6], prof_t[7], prof_t[8], prof_t[9], prof_t[10], prof_t[12], prof_t[11]);
        for (int i = 0; i < 16; i++) prof_t[i] = 0; }
    free(xn); free(mixed); free(qout); free(rev);
}

int ace_dit_velocity(ace_dit *d, const float *value, const float *source, const int32_t *chunk_mask,
                     const int32_t *codes, int F, float t, const float *prompt, int Np,
                     const float *lyric, int Nl, float *out) {
    const int D = BBD;
    double tv0 = prof_on() ? now_s() : 0;
    int N = Np + Nl + 2 + F, audio_start = N - F;
    float *x = malloc((size_t)N * D * 4);
    if (!x) return -1;
    /* prompt/lyric projections */
    gemm_bias(x, Np, 1024, D, prompt, d->pj_w, d->pj_b);
    gemm_bias(x + (size_t)Np * D, Nl, 1024, D, lyric, d->lj_w, d->lj_b);
    /* null vocal token */
    for (int c = 0; c < D; c++) x[(size_t)(Np + Nl) * D + c] = bfh(d->vocal + c);
    /* time token: sinusoid -> mlp0(SiLU) -> mlp2 */
    {
        float wave[256], tmp[2048];
        for (int i = 0; i < 128; i++) {
            float f = expf(-logf(10000.f) * (float)i / 128.f);
            wave[i] = cosf(t * f); wave[128 + i] = sinf(t * f);
        }
        gemm_bias(tmp, 1, 256, D, wave, d->t0_w, d->t0_b);
        for (int c = 0; c < D; c++) tmp[c] = tmp[c] / (1.f + expf(-tmp[c]));
        gemm_bias(x + (size_t)(Np + Nl + 1) * D, 1, D, D, tmp, d->t2_w, d->t2_b);
    }
    /* audio frames */
    if (ace_dit_audio_frames(d, value, source, chunk_mask, codes, F, x + (size_t)(Np + Nl + 2) * D) != 0) { free(x); return -1; }
    double tv1 = prof_on() ? now_s() : 0;
    if (prof_on()) fprintf(stderr, "[ACE_PROF] input=%.3f\n", tv1 - tv0);
    bb_backbone(d, x, N, audio_start);
    double tv2 = prof_on() ? now_s() : 0;
    /* audio segment -> proj_out -> flow_head */
    float *dep = malloc((size_t)F * D * 4);
    { FILE *fp = getenv("ACE_DUMP_HID") ? fopen("/tmp/hid_c.f32","wb") : NULL; if (fp) { fwrite(x + (size_t)audio_start*D, 4, (size_t)F*D, fp); fclose(fp); } }
    gemm_bias(dep, F, D, D, x + (size_t)audio_start * D, d->po_wt, d->po_b);
    gemm_bias(out, F, D, 128, dep, d->fh_w, d->fh_b);
    if (prof_on()) fprintf(stderr, "[ACE_PROF] out=%.3f total=%.3f\n", now_s() - tv2, now_s() - tv0);
    free(dep); free(x);
    return 0;
}

/* Flow generation: integrate the velocity field from seeded noise (Euler).
 * source = the checkpoint's silence prefix rows; all frames are active. */
/* Adams-Bashforth variable-step weights over [end,start]; nodes newest first. */
static void ab_weights(const float *nodes, int n, float start, float end, float *w) {
    float mid = (start + end) * 0.5f, half = (start - end) * 0.5f;
    float pts[2] = { mid - half / 1.7320508f, mid + half / 1.7320508f };
    for (int j = 0; j < n; j++) {
        float s = 0.f;
        for (int p = 0; p < 2; p++) {
            float b = 1.f;
            for (int k = 0; k < n; k++) if (k != j) b *= (pts[p] - nodes[k]) / (nodes[j] - nodes[k]);
            s += b;
        }
        w[j] = s * 0.5f;
    }
}

#define ACE_CONTEXT 256
#define ACE_HOP 512
#define ACE_REDO 16
#define ACE_WINDOW (ACE_CONTEXT + ACE_HOP)
#define ACE_NOISE_ROWS ACE_WINDOW

/* Closed-streaming window for the latest rendered prefix `prev` of F frames.
 * The first window covers the 256-frame context; later windows resume at
 * prev-overlap and end at prev+512 (or F), with at most 16 redo rows. */
static void ace_timeline_next(int prev, int F, int *start, int *end,
                              int *overlap, int *redo) {
    int ov = prev < ACE_CONTEXT ? prev : ACE_CONTEXT;
    int target = prev ? prev + ACE_HOP : ACE_CONTEXT;
    int e = F < target ? F : target;
    if (start) *start = prev - ov;
    if (end) *end = e;
    if (overlap) *overlap = ov;
    if (redo) *redo = ov < ACE_REDO ? ov : ACE_REDO;
}

typedef struct {
    void (*fn)(void *ctx, int64_t done, int64_t total);
    void *ctx;
    int64_t done, total;
} ace_flow_prog;

/* Threefry2x32-20 counter stream and normal quantile transform matching the
 * checkpoint's MLX-format float32 noise: the counter pair keys cover a full
 * 768-row window regardless of the current window's active frame count. */
static double ace_inv_norm_cdf(double p) {
    static const double a[6] = {
        -3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
        1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00
    };
    static const double b[5] = {
        -5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
        6.680131188771972e+01, -1.328068155288572e+01
    };
    static const double c[6] = {
        -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
        -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00
    };
    static const double d[4] = {
        7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
        3.754408661907416e+00
    };
    const double plow = 0.02425, phigh = 1.0 - plow;
    if (p < plow) {
        double q = sqrt(-2.0 * log(p));
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
               ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
    }
    if (p > phigh) {
        double q = sqrt(-2.0 * log(1.0 - p));
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
                ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
    }
    double q = p - 0.5, r = q * q;
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
           (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0);
}

static float ace_u32_normal(uint32_t v, float upper) {
    float u = (float)v * 2.3283064365386963e-10f;
    if (u > upper) u = upper;
    u = u * 2.0f - upper;
    double p = 0.5 * ((double)u + 1.0);
    if (p <= 0.0) p = 1e-300;
    if (p >= 1.0) p = 1.0 - 1e-15;
    return (float)ace_inv_norm_cdf(p);
}

static void ace_seeded_noise(float *out, int n, uint64_t seed) {
    if (n <= 0) return;
    const int half = (ACE_NOISE_ROWS * 128) / 2;
    const int need = n * 128;
    const int limit = need < half ? need : half;
    const uint32_t key_hi = (uint32_t)(seed >> 32);
    const uint32_t key_lo = (uint32_t)seed;
    const uint32_t keys[3] = {
        key_hi, key_lo, key_hi ^ key_lo ^ 0x1BD11BDAu
    };
    static const int rotations[2][4] = {
        {13, 15, 26, 6}, {17, 29, 16, 24}
    };
    const float upper = nextafterf(1.0f, 0.0f);
    for (int i = 0; i < limit; i++) {
        uint32_t left = (uint32_t)i + key_hi;
        uint32_t right = (uint32_t)(half + i) + key_lo;
        for (int block = 0; block < 5; block++) {
            for (int r = 0; r < 4; r++) {
                int shift = rotations[block & 1][r];
                left += right;
                right = left ^ ((right << shift) | (right >> (32 - shift)));
            }
            left += keys[(block + 1) % 3];
            right += keys[(block + 2) % 3] + (uint32_t)(block + 1);
        }
        if (i < need) out[i] = ace_u32_normal(left, upper);
        if (i + half < need) out[i + half] = ace_u32_normal(right, upper);
    }
}

static int flow_velocity(ace_dit *d, const float *x0, const float *eps,
                         const float *noise, int locked, const float *ref,
                         const float *src, const int32_t *mask, const int32_t *codes,
                         int n, float t, const float *prompt, int Np,
                         const float *lyric, int Nl, float *state, float *input,
                         float *v, ace_flow_prog *pr) {
    size_t N = (size_t)n * 128;
    for (size_t i = 0; i < N; i++) state[i] = (1.0f - t) * x0[i] + t * eps[i];
    memcpy(input, state, N * 4);
    if (locked > 0 && ref && noise) {
        for (int r = 0; r < locked; r++) {
            float *dst = input + (size_t)r * 128;
            const float *rf = ref + (size_t)r * 128;
            const float *ns = noise + (size_t)r * 128;
            for (int c = 0; c < 128; c++)
                dst[c] = (1.0f - t) * rf[c] + t * ns[c];
        }
    }
    if (ace_dit_velocity(d, input, src, mask, codes, n, t, prompt, Np, lyric, Nl, v) != 0)
        return -1;
    if (pr) {
        pr->done++;
        if (pr->fn) pr->fn(pr->ctx, pr->done, pr->total);
    }
    return 0;
}

/* AB3 flow on one closed-streaming window of `n` frames. The model input's
 * first `locked` rows follow the released continuation convention; the final
 * result copies the locked prefix and lerps the `redo` tail rows. */
static int flow_seg(ace_dit *d, const int32_t *codes, int n, float shift,
                    const float *prompt, int Np, const float *lyric, int Nl,
                    int steps, uint64_t seed, const float *ref, int ref_len, int redo,
                    float *out, ace_flow_prog *pr) {
    if (n <= 0 || n > ACE_WINDOW || steps < 1) return -1;
    if (shift <= 0.0f) shift = 1.0f;
    if (ref_len < 0) ref_len = 0;
    if (ref_len > n) ref_len = n;
    if (redo < 0) redo = 0;
    if (redo > ref_len) redo = ref_len;
    int locked = ref_len - redo;
    size_t N = (size_t)n * 128;
    float *x0 = NULL, *eps = NULL, *noise = NULL, *state = NULL, *state2 = NULL;
    float *input = NULL, *v = NULL, *hx = NULL, *he = NULL, *src = NULL;
    float *times = NULL;
    float *hist[3] = {NULL, NULL, NULL};
    int32_t *mask = NULL;
    int rc = -1;
    x0 = (float *)calloc(N, 4);
    eps = (float *)malloc(N * 4);
    noise = (float *)malloc(N * 4);
    state = (float *)malloc(N * 4);
    state2 = (float *)malloc(N * 4);
    input = (float *)malloc(N * 4);
    v = (float *)malloc(N * 4);
    hx = (float *)malloc(N * 4);
    he = (float *)malloc(N * 4);
    src = (float *)malloc(N * 4);
    times = (float *)malloc((size_t)(steps + 2) * 4);
    mask = (int32_t *)malloc((size_t)n * 4);
    for (int i = 0; i < 3; i++) hist[i] = (float *)malloc(N * 4);
    if (!x0 || !eps || !noise || !state || !state2 || !input || !v || !hx || !he ||
        !src || !times || !mask || !hist[0] || !hist[1] || !hist[2]) goto cleanup;

    ace_seeded_noise(noise, n, seed);
    memcpy(eps, noise, N * 4);
    if (!d->silence || d->silence_frames <= 0) goto cleanup;
    for (int i = 0; i < n; i++) {
        int64_t sr = (int64_t)i % d->silence_frames;
        memcpy(src + (size_t)i * 128, d->silence + (size_t)sr * 128, 128 * 4);
        mask[i] = 1;
    }
    int nodes = steps + 1;
    for (int k = 0; k < nodes; k++) {
        float u = 1.0f - (float)k / (float)(nodes - 1);
        times[k] = shift * u / (1.0f + (shift - 1.0f) * u);
    }
    float hn[3] = {0.0f, 0.0f, 0.0f};
    int nh = 0;
    for (int idx = 0; idx < nodes - 1; idx++) {
        float t = times[idx];
        float step = times[idx] - times[idx + 1];
        if (flow_velocity(d, x0, eps, noise, locked, ref, src, mask, codes, n, t,
                          prompt, Np, lyric, Nl, state, input, v, pr) != 0) goto cleanup;
        for (int j = 2; j > 0; j--) {
            if (j <= nh) {
                hn[j] = hn[j - 1];
                memcpy(hist[j], hist[j - 1], N * 4);
            }
        }
        hn[0] = t;
        memcpy(hist[0], v, N * 4);
        if (nh < 3) nh++;
        if (idx == 0) {
            for (size_t i = 0; i < N; i++) {
                hx[i] = state[i] - t * v[i];
                he[i] = state[i] + (1.0f - t) * v[i];
            }
            if (flow_velocity(d, hx, he, noise, locked, ref, src, mask, codes, n,
                              t - step * 0.5f, prompt, Np, lyric, Nl,
                              state2, input, v, pr) != 0) goto cleanup;
        } else {
            float w3[3];
            ab_weights(hn, nh, t, t - step, w3);
            for (size_t i = 0; i < N; i++) {
                float a = 0.0f;
                for (int j = 0; j < nh; j++) a += w3[j] * hist[j][i];
                v[i] = a;
            }
        }
        for (size_t i = 0; i < N; i++) {
            x0[i] = state[i] - t * v[i];
            eps[i] = state[i] + (1.0f - t) * v[i];
        }
    }
    memcpy(out, x0, N * 4);
    if (ref && ref_len > 0) {
        if (locked > 0)
            memcpy(out, ref, (size_t)locked * 128 * 4);
        for (int r = 0; r < redo; r++) {
            int row = locked + r;
            if (row >= ref_len || row >= n) break;
            float w = redo <= 1 ? 0.0f : (float)r / (float)(redo - 1);
            float *dst = out + (size_t)row * 128;
            const float *rf = ref + (size_t)row * 128;
            for (int c = 0; c < 128; c++) dst[c] = rf[c] + w * (dst[c] - rf[c]);
        }
    }
    rc = 0;

cleanup:
    free(x0); free(eps); free(noise); free(state); free(state2); free(input);
    free(v); free(hx); free(he); free(src); free(times); free(mask);
    for (int i = 0; i < 3; i++) free(hist[i]);
    return rc;
}

int ace_dit_generate_latents(ace_dit *d, const int32_t *codes, int F, float shift,
                             const float *prompt, int Np, const float *lyric, int Nl,
                             int steps, uint64_t seed, float *latents) {
    return ace_dit_generate_latents_ex(d, codes, F, shift, prompt, Np, lyric, Nl,
                                       steps, seed, latents, NULL, NULL);
}

int ace_dit_generate_latents_ex(ace_dit *d, const int32_t *codes, int F, float shift,
                                const float *prompt, int Np, const float *lyric, int Nl,
                                int steps, uint64_t seed, float *latents,
                                void (*progress)(void *ctx, int64_t done, int64_t total),
                                void *pctx) {
    if (F <= 0 || steps < 1) return -1;
    int windows = 0;
    for (int prev = 0; prev < F;) {
        int end = 0;
        ace_timeline_next(prev, F, NULL, &end, NULL, NULL);
        windows++;
        prev = end;
    }
    /* AB3 uses nfe = steps + 1 network forwards per window. */
    ace_flow_prog pr = { progress, pctx, 0, (int64_t)windows * (steps + 1) };
    int prev = 0;
    while (prev < F) {
        int start = 0, end = 0, overlap = 0, redo = 0;
        ace_timeline_next(prev, F, &start, &end, &overlap, &redo);
        int n = end - start;
        const float *ref = overlap > 0 ? latents + (size_t)start * 128 : NULL;
        float *seg = (float *)malloc((size_t)n * 128 * 4);
        if (!seg) return -1;
        if (flow_seg(d, codes + start, n, shift, prompt, Np, lyric, Nl,
                     steps, seed, ref, overlap, redo, seg, &pr) != 0) {
            free(seg);
            return -1;
        }
        memcpy(latents + (size_t)start * 128, seg, (size_t)n * 128 * 4);
        free(seg);
        prev = end;
    }
    return 0;
}

uint64_t ace_dit_make_resident(ace_dit *d) {
    if (!d) return 0;
    return cwick_safetensors_make_resident(&d->saf, NULL, 1);
}

bool ace_dit_selftest(void) {
    bool ok = true;
    /* Threefry noise with the fixed 768-row counter grid: the first values
     * match the checkpoint's MLX-format normal stream, and a shorter request
     * is an exact prefix of the full window. */
    float *all = (float *)malloc((size_t)ACE_NOISE_ROWS * 128 * sizeof(float));
    float *part = (float *)malloc((size_t)512 * 128 * sizeof(float));
    if (!all || !part) { free(all); free(part); return false; }
    ace_seeded_noise(all, ACE_NOISE_ROWS, 42);
    static const float first8[8] = {
        -0.044686794f, -0.44310877f, -0.56484497f, -2.1185925f,
        -1.0662845f, 0.9880875f, -0.39719355f, 2.1804583f
    };
    for (int i = 0; i < 8; i++) {
        if (!(fabsf(all[i] - first8[i]) <= 3e-5f)) ok = false;
    }
    ace_seeded_noise(part, 512, 42);
    if (memcmp(part, all, (size_t)512 * 128 * sizeof(float)) != 0) ok = false;
    ace_seeded_noise(part, 512, 42);
    if (memcmp(part, all, (size_t)512 * 128 * sizeof(float)) != 0) ok = false;
    free(all); free(part);

    /* Closed-streaming window geometry. */
    {
        int prev = 0, start = 0, end = 0, ov = 0, redo = 0, n = 0;
        int starts[2] = {0}, ends[2] = {0}, redos[2] = {0}, ovs[2] = {0};
        while (prev < 500 && n < 2) {
            ace_timeline_next(prev, 500, &start, &end, &ov, &redo);
            starts[n] = start; ends[n] = end; redos[n] = redo; ovs[n] = ov;
            n++; prev = end;
        }
        if (n != 2 || prev != 500) ok = false;
        if (starts[0] != 0 || ends[0] != 256 || ovs[0] != 0 || redos[0] != 0) ok = false;
        if (starts[1] != 0 || ends[1] != 500 || ovs[1] != 256 || redos[1] != 16) ok = false;
    }
    {
        static const int want_ends[10] = {256, 768, 1280, 1792, 2304, 2816, 3328, 3840, 4352, 4500};
        static const int want_starts[10] = {0, 0, 512, 1024, 1536, 2048, 2560, 3072, 3584, 4096};
        int prev = 0, n = 0;
        while (prev < 4500 && n < 10) {
            int start = 0, end = 0, ov = 0, redo = 0;
            ace_timeline_next(prev, 4500, &start, &end, &ov, &redo);
            if (start != want_starts[n] || end != want_ends[n]) ok = false;
            if (n > 0 && (ov != 256 || redo != 16 || ov - redo != 240)) ok = false;
            n++; prev = end;
        }
        if (n != 10 || prev != 4500) ok = false;
    }

    /* AB3 quadrature weights integrate constants and linear functions over
     * the variable-step interval [end, start]. */
    {
        const float nodes[3] = {0.9f, 0.5f, 0.1f};
        float w[3] = {0.0f, 0.0f, 0.0f};
        ab_weights(nodes, 3, 1.0f, 0.0f, w);
        double sum = 0.0, moment = 0.0;
        for (int j = 0; j < 3; j++) { sum += w[j]; moment += w[j] * nodes[j]; }
        if (fabs(sum - 1.0) > 1e-4) ok = false;
        if (fabs(moment - 0.5) > 1e-4) ok = false;
        float w1[1] = {0.0f};
        ab_weights(nodes, 1, 1.0f, 0.0f, w1);
        if (fabsf(w1[0] - 1.0f) > 1e-6f) ok = false;
    }
    return ok;
}

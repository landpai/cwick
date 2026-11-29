/* wemm_audio.c — complete WeMM audio tower.
 *
 * 16 kHz mono -> processor PCM16 -> 30 s Whisper log-mel -> two Conv1d layers
 * -> 32-layer non-causal Whisper encoder -> 5x5/stride-5 unfold -> two-layer
 * query-only BERT with cross-attention -> audio_proj [2048].
 *
 * The existing realtime frontend cannot be reused as a standalone function:
 * its log-mel entry point requires a fully opened, unrelated tower for its
 * filter/DFT tables. The compatible Slaney frontend is therefore implemented
 * here with the shipped WhisperFeatureExtractor conventions. Checkpoint
 * matrices remain mapped BF16/F32; all accumulation and activations are FP32.
 */
#include "wemm_audio.h"

#include <Accelerate/Accelerate.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "json.h"
#include "util.h"

#define WA_D 1280
#define WA_HEADS 20
#define WA_HD (WA_D / WA_HEADS)
#define WA_LAYERS 32
#define WA_FFN 5120
#define WA_MEL 128
#define WA_POS 1500
#define WA_MEL_FRAMES 3000
#define WA_N_FFT 400
#define WA_HOP 160
#define WA_FREQ (WA_N_FFT / 2 + 1)
#define WA_WINDOW_SAMPLES WEMM_AUDIO_WINDOW_SAMPLES
#define WA_UNFOLD_K 5
#define WA_UNFOLD_STEP 5
#define WA_UNFOLD_ROWS ((WA_POS - WA_UNFOLD_K) / WA_UNFOLD_STEP + 1)
#define WA_QD 4104
#define WA_QH 12
#define WA_QHD (WA_QD / WA_QH)
#define WA_QFFN 12288
#define WA_QLAYERS 2
#define WA_QLEN 1
#define WA_OUT WEMM_AUDIO_OUTPUT_DIM
#define WA_PREFIX "model.audio."

_Static_assert(WA_UNFOLD_ROWS == WEMM_AUDIO_TOKENS_PER_WINDOW,
               "audio unfold and public token accounting disagree");

typedef struct {
    const void *data;
    cwick_st_dtype dtype;
    int64_t rows, cols;
} wa_matrix;

typedef struct {
    float *weight;
    float *bias;
    int64_t n;
} wa_norm;

typedef struct {
    wa_norm attn_norm, ffn_norm;
    wa_matrix q, k, v, out, fc1, fc2;
    float *q_bias, *v_bias, *out_bias, *fc1_bias, *fc2_bias;
} wa_whisper_layer;

typedef struct {
    wa_norm norm;
    wa_matrix q, k, v, out;
    float *q_bias, *k_bias, *v_bias, *out_bias;
    int64_t kv_in;
} wa_qattn;

typedef struct {
    wa_norm attn_norm, cross_norm, ffn_norm;
    wa_qattn self, cross;
    wa_matrix intermediate, output;
    float *intermediate_bias, *output_bias;
} wa_qlayer;

struct wemm_audio {
    const cwick_safetensors *saf;
    wa_matrix conv1, conv2, audio_proj;
    float *conv1_bias, *conv2_bias, *audio_proj_bias;
    float *positions; /* [1500][1280] */
    wa_norm final_norm, embedding_norm;
    wa_whisper_layer *layers;
    wa_qlayer *qlayers;
    float *q_tokens;
    float *melmat;  /* [201][128], Slaney area-normalized */
    float *dftc, *dfts; /* [201][400] */
    float hann[WA_N_FFT];
};

static float *wa_alloc(size_t n) {
    if (n > SIZE_MAX / sizeof(float)) return NULL;
    return (float *)calloc(n ? n : 1, sizeof(float));
}

static void wa_frontend_tables(wemm_audio *a);

static bool wa_matrix_bind(const cwick_safetensors *saf, const char *name,
                           int64_t rows, int64_t cols, wa_matrix *m,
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

static float *wa_vector_bind(const cwick_safetensors *saf, const char *name,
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
    float *v = wa_alloc((size_t)n);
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

static bool wa_norm_bind(const cwick_safetensors *saf, const char *prefix,
                         const char *weight_name, const char *bias_name,
                         int64_t n, wa_norm *norm, cwick_error *err) {
    char name[256];
    snprintf(name, sizeof(name), "%s.%s", prefix, weight_name);
    norm->weight = wa_vector_bind(saf, name, n, err);
    if (!norm->weight) return false;
    snprintf(name, sizeof(name), "%s.%s", prefix, bias_name);
    norm->bias = wa_vector_bind(saf, name, n, err);
    if (!norm->bias) return false;
    norm->n = n;
    return true;
}

static void wa_norm_free(wa_norm *n) {
    free(n->weight);
    free(n->bias);
    memset(n, 0, sizeof(*n));
}

static json_value *wa_config_read(const char *root, cwick_error *err) {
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

static bool wa_expect_int(json_value *obj, const char *key, int64_t want,
                          cwick_error *err) {
    json_value *v = cwick_json_get(obj, key);
    if (!v || v->kind != JSON_NUMBER || cwick_json_int(v, -1) != want) {
        cwick_error_set(err, CWICK_ERR_CONTRACT,
                        "audio config %s must be %lld", key, (long long)want);
        return false;
    }
    return true;
}

static bool wa_expect_num(json_value *obj, const char *key, double want,
                          cwick_error *err) {
    double got = cwick_json_num(cwick_json_get(obj, key), NAN);
    if (!isfinite(got) || fabs(got - want) > 1e-9) {
        cwick_error_set(err, CWICK_ERR_CONTRACT,
                        "audio config %s must be %.9g", key, want);
        return false;
    }
    return true;
}

static bool wa_expect_str(json_value *obj, const char *key, const char *want,
                          cwick_error *err) {
    const char *s = cwick_json_str(cwick_json_get(obj, key));
    if (!s || strcmp(s, want) != 0) {
        cwick_error_set(err, CWICK_ERR_CONTRACT,
                        "audio config %s must be %s", key, want);
        return false;
    }
    return true;
}

static bool wa_whisper_bind(const cwick_safetensors *saf, int index,
                            wa_whisper_layer *l, cwick_error *err) {
    char p[256];
#define WA_WMAT(field, suffix, rows, cols)                                   \
    do {                                                                     \
        snprintf(p, sizeof(p), WA_PREFIX "layers.%d.%s", index, suffix);      \
        if (!wa_matrix_bind(saf, p, rows, cols, &l->field, err)) return false; \
    } while (0)
    WA_WMAT(q, "self_attn.q_proj.weight", WA_D, WA_D);
    WA_WMAT(k, "self_attn.k_proj.weight", WA_D, WA_D);
    WA_WMAT(v, "self_attn.v_proj.weight", WA_D, WA_D);
    WA_WMAT(out, "self_attn.out_proj.weight", WA_D, WA_D);
    WA_WMAT(fc1, "fc1.weight", WA_FFN, WA_D);
    WA_WMAT(fc2, "fc2.weight", WA_D, WA_FFN);
#undef WA_WMAT
#define WA_WVEC(field, suffix, n)                                            \
    do {                                                                     \
        snprintf(p, sizeof(p), WA_PREFIX "layers.%d.%s", index, suffix);      \
        l->field = wa_vector_bind(saf, p, n, err);                            \
        if (!l->field) return false;                                         \
    } while (0)
    /* Whisper k_proj is bias=False in the published model. */
    WA_WVEC(q_bias, "self_attn.q_proj.bias", WA_D);
    WA_WVEC(v_bias, "self_attn.v_proj.bias", WA_D);
    WA_WVEC(out_bias, "self_attn.out_proj.bias", WA_D);
    WA_WVEC(fc1_bias, "fc1.bias", WA_FFN);
    WA_WVEC(fc2_bias, "fc2.bias", WA_D);
#undef WA_WVEC
    snprintf(p, sizeof(p), WA_PREFIX "layers.%d.self_attn_layer_norm", index);
    if (!wa_norm_bind(saf, p, "weight", "bias", WA_D, &l->attn_norm, err)) return false;
    snprintf(p, sizeof(p), WA_PREFIX "layers.%d.final_layer_norm", index);
    if (!wa_norm_bind(saf, p, "weight", "bias", WA_D, &l->ffn_norm, err)) return false;
    return true;
}

static bool wa_qattn_bind(const cwick_safetensors *saf, const char *prefix,
                          int64_t kv_in, wa_qattn *a, cwick_error *err) {
    char p[256];
#define WA_QMAT(field, suffix, rows, cols)                                   \
    do {                                                                     \
        snprintf(p, sizeof(p), "%s.%s.weight", prefix, suffix);               \
        if (!wa_matrix_bind(saf, p, rows, cols, &a->field, err)) return false; \
    } while (0)
    WA_QMAT(q, "self.query", WA_QD, WA_QD);
    WA_QMAT(k, "self.key", WA_QD, kv_in);
    WA_QMAT(v, "self.value", WA_QD, kv_in);
    WA_QMAT(out, "output.dense", WA_QD, WA_QD);
#undef WA_QMAT
#define WA_QVEC(field, suffix, n)                                            \
    do {                                                                     \
        snprintf(p, sizeof(p), "%s.%s.bias", prefix, suffix);                 \
        a->field = wa_vector_bind(saf, p, n, err);                            \
        if (!a->field) return false;                                         \
    } while (0)
    WA_QVEC(q_bias, "self.query", WA_QD);
    WA_QVEC(k_bias, "self.key", WA_QD);
    WA_QVEC(v_bias, "self.value", WA_QD);
    WA_QVEC(out_bias, "output.dense", WA_QD);
#undef WA_QVEC
    a->kv_in = kv_in;
    return true;
}

static bool wa_qlayer_bind(const cwick_safetensors *saf, int index,
                           wa_qlayer *l, cwick_error *err) {
    char p[256];
    snprintf(p, sizeof(p), WA_PREFIX "qformer.bert.encoder.layer.%d.attention", index);
    if (!wa_qattn_bind(saf, p, WA_QD, &l->self, err) ||
        !wa_norm_bind(saf, p, "output.LayerNorm.gamma", "output.LayerNorm.beta",
                      WA_QD, &l->attn_norm, err)) return false;
    snprintf(p, sizeof(p), WA_PREFIX "qformer.bert.encoder.layer.%d.crossattention", index);
    if (!wa_qattn_bind(saf, p, WA_D, &l->cross, err) ||
        !wa_norm_bind(saf, p, "output.LayerNorm.gamma", "output.LayerNorm.beta",
                      WA_QD, &l->cross_norm, err)) return false;
    snprintf(p, sizeof(p), WA_PREFIX "qformer.bert.encoder.layer.%d.intermediate_query.dense.weight", index);
    if (!wa_matrix_bind(saf, p, WA_QFFN, WA_QD, &l->intermediate, err)) return false;
    snprintf(p, sizeof(p), WA_PREFIX "qformer.bert.encoder.layer.%d.intermediate_query.dense.bias", index);
    l->intermediate_bias = wa_vector_bind(saf, p, WA_QFFN, err);
    if (!l->intermediate_bias) return false;
    snprintf(p, sizeof(p), WA_PREFIX "qformer.bert.encoder.layer.%d.output_query.dense.weight", index);
    if (!wa_matrix_bind(saf, p, WA_QD, WA_QFFN, &l->output, err)) return false;
    snprintf(p, sizeof(p), WA_PREFIX "qformer.bert.encoder.layer.%d.output_query.dense.bias", index);
    l->output_bias = wa_vector_bind(saf, p, WA_QD, err);
    if (!l->output_bias) return false;
    snprintf(p, sizeof(p), WA_PREFIX "qformer.bert.encoder.layer.%d.output_query.LayerNorm", index);
    return wa_norm_bind(saf, p, "gamma", "beta", WA_QD, &l->ffn_norm, err);
}

wemm_audio *wemm_audio_open(const char *root, const cwick_safetensors *saf,
                            cwick_error *err) {
    cwick_error_clear(err);
    if (!saf || (!root && !saf->root)) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT, "audio needs a checkpoint root and safetensors");
        return NULL;
    }
    if (!root) root = saf->root;
    json_value *cfg = wa_config_read(root, err);
    if (!cfg) return NULL;
    json_value *ac = cwick_json_get(cfg, "audio_config");
    json_value *qc = ac ? cwick_json_get(ac, "qformer_config") : NULL;
    bool ok = wa_expect_str(cfg, "model_type", "wemm_qwen3_5_moe", err);
    if (!ac || ac->kind != JSON_OBJECT || !qc || qc->kind != JSON_OBJECT) {
        cwick_error_set(err, CWICK_ERR_CONTRACT, "missing audio_config/qformer_config");
        ok = false;
    } else {
        ok = ok && wa_expect_int(ac, "d_model", WA_D, err) &&
             wa_expect_int(ac, "encoder_layers", WA_LAYERS, err) &&
             wa_expect_int(ac, "encoder_attention_heads", WA_HEADS, err) &&
             wa_expect_int(ac, "encoder_ffn_dim", WA_FFN, err) &&
             wa_expect_int(ac, "num_mel_bins", WA_MEL, err) &&
             wa_expect_int(ac, "max_source_positions", WA_POS, err) &&
             wa_expect_int(ac, "num_hidden_layers", WA_LAYERS, err) &&
             wa_expect_num(ac, "second_per_window", 0.1, err) &&
             wa_expect_num(ac, "second_stride", 0.1, err) &&
             wa_expect_str(ac, "activation_function", "gelu", err) &&
             wa_expect_str(ac, "dtype", "bfloat16", err) &&
             wa_expect_int(qc, "hidden_size", WA_QD, err) &&
             wa_expect_int(qc, "num_attention_heads", WA_QH, err) &&
             wa_expect_int(qc, "num_hidden_layers", WA_QLAYERS, err) &&
             wa_expect_int(qc, "intermediate_size", WA_QFFN, err) &&
             wa_expect_int(qc, "encoder_width", WA_D, err) &&
             wa_expect_int(qc, "query_length", WA_QLEN, err) &&
             wa_expect_int(qc, "out_hidden_size", WA_OUT, err) &&
             wa_expect_num(qc, "layer_norm_eps", 1e-12, err) &&
             wa_expect_str(qc, "hidden_act", "gelu", err) &&
             wa_expect_str(qc, "position_embedding_type", "absolute", err);
        json_value *cross = cwick_json_get(qc, "add_cross_attention");
        json_value *freq = cwick_json_get(qc, "cross_attention_freq");
        if (!cross || cross->kind != JSON_BOOL || !cross->boolean ||
            !freq || freq->kind != JSON_NUMBER || cwick_json_int(freq, 0) != 1) {
            cwick_error_set(err, CWICK_ERR_CONTRACT,
                            "Q-Former needs cross-attention in every layer");
            ok = false;
        }
        json_value *scale = cwick_json_get(ac, "scale_embedding");
        if (!scale || scale->kind != JSON_BOOL || scale->boolean) {
            cwick_error_set(err, CWICK_ERR_CONTRACT,
                            "WeMM Whisper requires scale_embedding=false");
            ok = false;
        }
    }
    cwick_json_free(cfg);
    if (!ok) return NULL;

    wemm_audio *a = (wemm_audio *)calloc(1, sizeof(*a));
    if (!a) {
        cwick_error_set(err, CWICK_ERR_MEMORY, "cannot allocate audio tower");
        return NULL;
    }
    a->saf = saf;
    if (!wa_matrix_bind(saf, WA_PREFIX "conv1.weight", WA_D, WA_MEL * 3,
                        &a->conv1, err) ||
        !wa_matrix_bind(saf, WA_PREFIX "conv2.weight", WA_D, WA_D * 3,
                        &a->conv2, err) ||
        !wa_matrix_bind(saf, WA_PREFIX "audio_proj.weight", WA_OUT, WA_QD,
                        &a->audio_proj, err) ||
        !wa_norm_bind(saf, WA_PREFIX "layer_norm", "weight", "bias",
                      WA_D, &a->final_norm, err) ||
        !wa_norm_bind(saf, WA_PREFIX "qformer.bert.embeddings.LayerNorm",
                      "gamma", "beta", WA_QD, &a->embedding_norm, err)) {
        wemm_audio_close(a);
        return NULL;
    }
    a->conv1_bias = wa_vector_bind(saf, WA_PREFIX "conv1.bias", WA_D, err);
    a->conv2_bias = wa_vector_bind(saf, WA_PREFIX "conv2.bias", WA_D, err);
    a->audio_proj_bias = wa_vector_bind(saf, WA_PREFIX "audio_proj.bias", WA_OUT, err);
    a->q_tokens = wa_vector_bind(saf, WA_PREFIX "q_tokens", WA_QD, err);
    if (!a->conv1_bias || !a->conv2_bias || !a->audio_proj_bias || !a->q_tokens) {
        wemm_audio_close(a);
        return NULL;
    }
    cwick_st_tensor pos;
    if (cwick_safetensors_get(saf, WA_PREFIX "embed_positions.weight", &pos, err) != CWICK_OK) {
        wemm_audio_close(a);
        return NULL;
    }
    if ((pos.dtype != CWICK_ST_BF16 && pos.dtype != CWICK_ST_F32) ||
        pos.rows != WA_POS || pos.cols != WA_D) {
        cwick_error_set(err, CWICK_ERR_CONTRACT,
                        "Whisper positions are not %dx%d BF16/F32", WA_POS, WA_D);
        wemm_audio_close(a);
        return NULL;
    }
    a->positions = wa_alloc((size_t)WA_POS * WA_D);
    if (!a->positions) {
        cwick_error_set(err, CWICK_ERR_MEMORY, "cannot widen Whisper positions");
        wemm_audio_close(a);
        return NULL;
    }
    if (pos.dtype == CWICK_ST_F32) {
        memcpy(a->positions, pos.data, (size_t)WA_POS * WA_D * sizeof(float));
    } else {
        const uint16_t *p = (const uint16_t *)pos.data;
        for (size_t i = 0; i < (size_t)WA_POS * WA_D; i++)
            a->positions[i] = cwick_bf16_fast(p[i]);
    }
    a->layers = (wa_whisper_layer *)calloc((size_t)WA_LAYERS, sizeof(*a->layers));
    a->qlayers = (wa_qlayer *)calloc((size_t)WA_QLAYERS, sizeof(*a->qlayers));
    if (!a->layers || !a->qlayers) {
        cwick_error_set(err, CWICK_ERR_MEMORY, "cannot allocate audio layers");
        wemm_audio_close(a);
        return NULL;
    }
    for (int i = 0; i < WA_LAYERS; i++) {
        if (!wa_whisper_bind(saf, i, &a->layers[i], err)) {
            wemm_audio_close(a);
            return NULL;
        }
    }
    for (int i = 0; i < WA_QLAYERS; i++) {
        if (!wa_qlayer_bind(saf, i, &a->qlayers[i], err)) {
            wemm_audio_close(a);
            return NULL;
        }
    }
    a->melmat = wa_alloc((size_t)WA_FREQ * WA_MEL);
    a->dftc = wa_alloc((size_t)WA_FREQ * WA_N_FFT);
    a->dfts = wa_alloc((size_t)WA_FREQ * WA_N_FFT);
    if (!a->melmat || !a->dftc || !a->dfts) {
        cwick_error_set(err, CWICK_ERR_MEMORY, "cannot allocate log-mel tables");
        wemm_audio_close(a);
        return NULL;
    }
    wa_frontend_tables(a);
    return a;
}

void wemm_audio_close(wemm_audio *a) {
    if (!a) return;
    free(a->conv1_bias); free(a->conv2_bias); free(a->audio_proj_bias);
    free(a->positions); free(a->q_tokens);
    wa_norm_free(&a->final_norm); wa_norm_free(&a->embedding_norm);
    if (a->layers) {
        for (int i = 0; i < WA_LAYERS; i++) {
            wa_whisper_layer *l = &a->layers[i];
            free(l->q_bias); free(l->v_bias); free(l->out_bias);
            free(l->fc1_bias); free(l->fc2_bias);
            wa_norm_free(&l->attn_norm); wa_norm_free(&l->ffn_norm);
        }
    }
    if (a->qlayers) {
        for (int i = 0; i < WA_QLAYERS; i++) {
            wa_qlayer *l = &a->qlayers[i];
            free(l->self.q_bias); free(l->self.k_bias);
            free(l->self.v_bias); free(l->self.out_bias);
            free(l->cross.q_bias); free(l->cross.k_bias);
            free(l->cross.v_bias); free(l->cross.out_bias);
            free(l->intermediate_bias); free(l->output_bias);
            wa_norm_free(&l->attn_norm); wa_norm_free(&l->cross_norm);
            wa_norm_free(&l->ffn_norm);
        }
    }
    free(a->layers); free(a->qlayers);
    free(a->melmat); free(a->dftc); free(a->dfts);
    free(a);
}

int wemm_audio_token_count(size_t samples) {
    if (!samples) return -1;
    size_t windows = 1 + (samples - 1) / WA_WINDOW_SAMPLES;
    if (windows > (size_t)INT_MAX / WEMM_AUDIO_TOKENS_PER_WINDOW) return -1;
    return (int)(windows * WEMM_AUDIO_TOKENS_PER_WINDOW * WA_QLEN);
}

static void wa_linear(float *out, const float *in, int64_t rows,
                      const wa_matrix *m, const float *bias) {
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

static void wa_norm_one(float *out, const float *in, const wa_norm *norm,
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

static void wa_norm_rows(float *out, const float *in, int64_t rows,
                         const wa_norm *norm, float eps) {
    for (int64_t r = 0; r < rows; r++)
        wa_norm_one(out + (size_t)r * (size_t)norm->n,
                    in + (size_t)r * (size_t)norm->n, norm, eps);
}

static void wa_gelu(float *x, size_t n) {
    for (size_t i = 0; i < n; i++) {
        float v = x[i];
        x[i] = 0.5f * v * (1.0f + erff(v * 0.7071067811865476f));
    }
}

static bool wa_attention(float *out, const float *q, const float *k,
                         const float *v, int batch, int qlen, int klen,
                         int heads, int hd, float scale, cwick_error *err) {
    const int dim = heads * hd;
    size_t scores_per_head = (size_t)qlen * (size_t)klen;
    float *scores = wa_alloc((size_t)batch * (size_t)heads * scores_per_head);
    float *head = wa_alloc(scores_per_head > (size_t)qlen * (size_t)hd
                           ? scores_per_head : (size_t)qlen * (size_t)hd);
    if (!scores || !head) {
        free(scores); free(head);
        cwick_error_set(err, CWICK_ERR_MEMORY, "cannot allocate audio attention");
        return false;
    }
    for (int b = 0; b < batch; b++) {
        for (int h = 0; h < heads; h++) {
            const float *qb = q + ((size_t)b * (size_t)qlen * (size_t)dim +
                                   (size_t)h * (size_t)hd);
            const float *kb = k + ((size_t)b * (size_t)klen * (size_t)dim +
                                   (size_t)h * (size_t)hd);
            const float *vb = v + ((size_t)b * (size_t)klen * (size_t)dim +
                                   (size_t)h * (size_t)hd);
            float *sb = scores + ((size_t)b * (size_t)heads + (size_t)h) * scores_per_head;
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                        qlen, klen, hd, 1.0f, qb, dim, kb, dim, 0.0f, sb, klen);
            for (int i = 0; i < qlen; i++) {
                float *row = sb + (size_t)i * (size_t)klen;
                float mx = row[0] * scale;
                for (int j = 1; j < klen; j++) {
                    float s = row[j] * scale;
                    if (s > mx) mx = s;
                }
                double sum = 0.0;
                for (int j = 0; j < klen; j++) {
                    row[j] = expf(row[j] * scale - mx);
                    sum += row[j];
                }
                float inv = (float)(1.0 / sum);
                for (int j = 0; j < klen; j++) row[j] *= inv;
            }
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        qlen, hd, klen, 1.0f, sb, klen, vb, dim,
                        0.0f, head, hd);
            for (int i = 0; i < qlen; i++)
                memcpy(out + ((size_t)b * (size_t)qlen + (size_t)i) * (size_t)dim +
                               (size_t)h * (size_t)hd,
                       head + (size_t)i * (size_t)hd, (size_t)hd * sizeof(float));
        }
    }
    free(scores); free(head);
    return true;
}

/* Slaney mel scale and Slaney area normalization, matching the shipped
 * WhisperFeatureExtractor's mel_filter_bank call. */
static void wa_frontend_tables(wemm_audio *a) {
    const double min_log_hz = 1000.0;
    const double logstep = log(6.4) / 27.0;
    double edges[WA_MEL + 2];
    double mlo = 0.0, mhi = 15.0 + log(8000.0 / min_log_hz) / logstep;
    for (int i = 0; i < WA_MEL + 2; i++) {
        double mel = mlo + (mhi - mlo) * (double)i / (double)(WA_MEL + 1);
        edges[i] = mel < 15.0 ? (200.0 / 3.0) * mel
                              : min_log_hz * exp(logstep * (mel - 15.0));
    }
    for (int f = 0; f < WA_FREQ; f++) {
        double hz = 8000.0 * (double)f / (double)(WA_FREQ - 1);
        for (int m = 0; m < WA_MEL; m++) {
            double lower = (hz - edges[m]) / (edges[m + 1] - edges[m]);
            double upper = (edges[m + 2] - hz) / (edges[m + 2] - edges[m + 1]);
            double weight = lower < upper ? lower : upper;
            if (weight < 0.0) weight = 0.0;
            weight *= 2.0 / (edges[m + 2] - edges[m]);
            a->melmat[(size_t)f * WA_MEL + m] = (float)weight;
        }
    }
    const double pi = 3.141592653589793238462643383279502884;
    for (int i = 0; i < WA_N_FFT; i++)
        a->hann[i] = (float)(0.5 - 0.5 * cos(2.0 * pi * (double)i / (double)WA_N_FFT));
    for (int f = 0; f < WA_FREQ; f++) {
        for (int i = 0; i < WA_N_FFT; i++) {
            double angle = -2.0 * pi * (double)f * (double)i / (double)WA_N_FFT;
            a->dftc[(size_t)f * WA_N_FFT + i] = (float)cos(angle);
            a->dfts[(size_t)f * WA_N_FFT + i] = (float)sin(angle);
        }
    }
}

static float wa_reflect(const float *pcm, int n, int i) {
    while (i < 0 || i >= n) {
        if (i < 0) i = -i;
        if (i >= n) i = 2 * (n - 1) - i;
    }
    return pcm[i];
}

/* One zero-padded 480000-sample window -> [128][3000]. */
static bool wa_logmel(const wemm_audio *a, const float *pcm, float *out,
                      cwick_error *err) {
    const int frames = WA_MEL_FRAMES;
    float *frame = wa_alloc((size_t)WA_N_FFT * frames);
    float *re = wa_alloc((size_t)WA_FREQ * frames);
    float *power = wa_alloc((size_t)WA_FREQ * frames);
    float *mel = wa_alloc((size_t)WA_MEL * frames);
    if (!frame || !re || !power || !mel) {
        free(frame); free(re); free(power); free(mel);
        cwick_error_set(err, CWICK_ERR_MEMORY, "cannot allocate log-mel workspace");
        return false;
    }
    for (int t = 0; t < frames; t++) {
        int base = t * WA_HOP - WA_N_FFT / 2;
        for (int i = 0; i < WA_N_FFT; i++)
            frame[(size_t)i * frames + t] =
                wa_reflect(pcm, WA_WINDOW_SAMPLES, base + i) * a->hann[i];
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                WA_FREQ, frames, WA_N_FFT, 1.0f, a->dftc, WA_N_FFT,
                frame, frames, 0.0f, re, frames);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                WA_FREQ, frames, WA_N_FFT, 1.0f, a->dfts, WA_N_FFT,
                frame, frames, 0.0f, power, frames);
    for (size_t i = 0; i < (size_t)WA_FREQ * frames; i++)
        power[i] = re[i] * re[i] + power[i] * power[i];
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                WA_MEL, frames, WA_FREQ, 1.0f, a->melmat, WA_MEL,
                power, frames, 0.0f, mel, frames);
    free(frame); free(re); free(power);
    float mx = -INFINITY;
    for (size_t i = 0; i < (size_t)WA_MEL * frames; i++) {
        float v = mel[i] < 1e-10f ? 1e-10f : mel[i];
        mel[i] = log10f(v);
        if (mel[i] > mx) mx = mel[i];
    }
    float floor_db = mx - 8.0f;
    for (size_t i = 0; i < (size_t)WA_MEL * frames; i++) {
        float v = mel[i] > floor_db ? mel[i] : floor_db;
        out[i] = (v + 4.0f) / 4.0f;
    }
    free(mel);
    return true;
}

/* Conv1d over channel-major input, using an im2col GEMM. Checkpoint Conv1d
 * weights are [out][in][kernel], exactly the linear layout expected here. */
static bool wa_conv1d(const wa_matrix *w, const float *bias, const float *in,
                      int cin, int length, int cout, int stride, int pad,
                      float *out, int *out_len, float *col, cwick_error *err) {
    int ol = (length + 2 * pad - 3) / stride + 1;
    int kk = cin * 3;
    for (int t = 0; t < ol; t++) {
        float *row = col + (size_t)t * (size_t)kk;
        for (int c = 0; c < cin; c++) {
            for (int j = 0; j < 3; j++) {
                int src = t * stride + j - pad;
                row[c * 3 + j] = src >= 0 && src < length ? in[(size_t)c * length + src] : 0.0f;
            }
        }
    }
    float *tmp = wa_alloc((size_t)ol * (size_t)cout);
    if (!tmp) {
        cwick_error_set(err, CWICK_ERR_MEMORY, "cannot allocate audio convolution");
        return false;
    }
    wa_linear(tmp, col, ol, w, bias);
    for (int c = 0; c < cout; c++)
        for (int t = 0; t < ol; t++)
            out[(size_t)c * (size_t)ol + t] = tmp[(size_t)t * (size_t)cout + c];
    free(tmp);
    *out_len = ol;
    return true;
}

static bool wa_whisper(const wemm_audio *a, const float *mel, float *speech,
                       cwick_error *err) {
    float *cv1 = wa_alloc((size_t)WA_D * WA_MEL_FRAMES);
    float *cv2 = wa_alloc((size_t)WA_D * WA_POS);
    float *col1 = wa_alloc((size_t)WA_MEL_FRAMES * WA_MEL * 3);
    float *col2 = wa_alloc((size_t)WA_POS * WA_D * 3);
    float *x = wa_alloc((size_t)WA_POS * WA_D);
    float *norm = wa_alloc((size_t)WA_POS * WA_D);
    float *q = wa_alloc((size_t)WA_POS * WA_D);
    float *k = wa_alloc((size_t)WA_POS * WA_D);
    float *v = wa_alloc((size_t)WA_POS * WA_D);
    float *attn = wa_alloc((size_t)WA_POS * WA_D);
    float *tmp = wa_alloc((size_t)WA_POS * WA_D);
    float *up = wa_alloc((size_t)WA_POS * WA_FFN);
    int len1 = 0, len2 = 0;
    if (!cv1 || !cv2 || !col1 || !col2 || !x || !norm || !q || !k || !v ||
        !attn || !tmp || !up) {
        cwick_error_set(err, CWICK_ERR_MEMORY, "cannot allocate Whisper workspace");
        goto fail;
    }
    if (!wa_conv1d(&a->conv1, a->conv1_bias, mel, WA_MEL, WA_MEL_FRAMES,
                   WA_D, 1, 1, cv1, &len1, col1, err) || len1 != WA_MEL_FRAMES)
        goto fail;
    wa_gelu(cv1, (size_t)WA_D * WA_MEL_FRAMES);
    if (!wa_conv1d(&a->conv2, a->conv2_bias, cv1, WA_D, WA_MEL_FRAMES,
                   WA_D, 2, 1, cv2, &len2, col2, err) || len2 != WA_POS)
        goto fail;
    wa_gelu(cv2, (size_t)WA_D * WA_POS);
    for (int t = 0; t < WA_POS; t++)
        for (int c = 0; c < WA_D; c++)
            x[(size_t)t * WA_D + c] = cv2[(size_t)c * WA_POS + t] +
                                      a->positions[(size_t)t * WA_D + c];
    const float qscale = 1.0f / sqrtf((float)WA_HD);
    for (int layer = 0; layer < WA_LAYERS; layer++) {
        const wa_whisper_layer *l = &a->layers[layer];
        wa_norm_rows(norm, x, WA_POS, &l->attn_norm, 1e-5f);
        wa_linear(q, norm, WA_POS, &l->q, l->q_bias);
        wa_linear(k, norm, WA_POS, &l->k, NULL);
        wa_linear(v, norm, WA_POS, &l->v, l->v_bias);
        for (size_t i = 0; i < (size_t)WA_POS * WA_D; i++) q[i] *= qscale;
        if (!wa_attention(attn, q, k, v, 1, WA_POS, WA_POS,
                          WA_HEADS, WA_HD, 1.0f, err)) goto fail;
        wa_linear(tmp, attn, WA_POS, &l->out, l->out_bias);
        for (size_t i = 0; i < (size_t)WA_POS * WA_D; i++) x[i] += tmp[i];
        wa_norm_rows(norm, x, WA_POS, &l->ffn_norm, 1e-5f);
        wa_linear(up, norm, WA_POS, &l->fc1, l->fc1_bias);
        wa_gelu(up, (size_t)WA_POS * WA_FFN);
        wa_linear(tmp, up, WA_POS, &l->fc2, l->fc2_bias);
        for (size_t i = 0; i < (size_t)WA_POS * WA_D; i++) x[i] += tmp[i];
    }
    wa_norm_rows(speech, x, WA_POS, &a->final_norm, 1e-5f);
    free(cv1); free(cv2); free(col1); free(col2); free(x); free(norm);
    free(q); free(k); free(v); free(attn); free(tmp); free(up);
    return true;
fail:
    free(cv1); free(cv2); free(col1); free(col2); free(x); free(norm);
    free(q); free(k); free(v); free(attn); free(tmp); free(up);
    return false;
}

static bool wa_qformer(const wemm_audio *a, const float *speech, float *out,
                       cwick_error *err) {
    const int enc_rows = WA_UNFOLD_ROWS * WA_UNFOLD_K;
    const int rows = WA_UNFOLD_ROWS * WA_QLEN;
    float *enc = wa_alloc((size_t)enc_rows * WA_D);
    float *hidden = wa_alloc((size_t)rows * WA_QD);
    float *q = wa_alloc((size_t)rows * WA_QD);
    /* Cross-attention K/V have five rows per query batch, not one. */
    float *k = wa_alloc((size_t)enc_rows * WA_QD);
    float *v = wa_alloc((size_t)enc_rows * WA_QD);
    float *attn = wa_alloc((size_t)rows * WA_QD);
    float *tmp = wa_alloc((size_t)rows * WA_QD);
    float *up = wa_alloc((size_t)rows * WA_QFFN);
    if (!enc || !hidden || !q || !k || !v || !attn || !tmp || !up) {
        cwick_error_set(err, CWICK_ERR_MEMORY, "cannot allocate Q-Former workspace");
        goto fail;
    }
    /* F.unfold on [B][C][T][1], kernel (1,5), stride (1,5), then permute to
     * [B][L][5][C]. Each row below is one independent 0.1-second window. */
    for (int w = 0; w < WA_UNFOLD_ROWS; w++)
        for (int t = 0; t < WA_UNFOLD_K; t++)
            memcpy(enc + ((size_t)w * WA_UNFOLD_K + t) * WA_D,
                   speech + (size_t)(w * WA_UNFOLD_STEP + t) * WA_D,
                   (size_t)WA_D * sizeof(float));
    for (int b = 0; b < rows; b++)
        memcpy(hidden + (size_t)b * WA_QD, a->q_tokens, (size_t)WA_QD * sizeof(float));
    wa_norm_rows(hidden, hidden, rows, &a->embedding_norm, 1e-12f);
    const float scale = 1.0f / sqrtf((float)WA_QHD);
    for (int layer = 0; layer < WA_QLAYERS; layer++) {
        const wa_qlayer *l = &a->qlayers[layer];
        wa_linear(q, hidden, rows, &l->self.q, l->self.q_bias);
        wa_linear(k, hidden, rows, &l->self.k, l->self.k_bias);
        wa_linear(v, hidden, rows, &l->self.v, l->self.v_bias);
        if (!wa_attention(attn, q, k, v, rows, WA_QLEN, WA_QLEN,
                          WA_QH, WA_QHD, scale, err)) goto fail;
        wa_linear(tmp, attn, rows, &l->self.out, l->self.out_bias);
        for (size_t i = 0; i < (size_t)rows * WA_QD; i++) hidden[i] += tmp[i];
        wa_norm_rows(hidden, hidden, rows, &l->attn_norm, 1e-12f);

        wa_linear(q, hidden, rows, &l->cross.q, l->cross.q_bias);
        wa_linear(k, enc, enc_rows, &l->cross.k, l->cross.k_bias);
        wa_linear(v, enc, enc_rows, &l->cross.v, l->cross.v_bias);
        if (!wa_attention(attn, q, k, v, rows, WA_QLEN, WA_UNFOLD_K,
                          WA_QH, WA_QHD, scale, err)) goto fail;
        wa_linear(tmp, attn, rows, &l->cross.out, l->cross.out_bias);
        for (size_t i = 0; i < (size_t)rows * WA_QD; i++) hidden[i] += tmp[i];
        wa_norm_rows(hidden, hidden, rows, &l->cross_norm, 1e-12f);

        wa_linear(up, hidden, rows, &l->intermediate, l->intermediate_bias);
        wa_gelu(up, (size_t)rows * WA_QFFN);
        wa_linear(tmp, up, rows, &l->output, l->output_bias);
        for (size_t i = 0; i < (size_t)rows * WA_QD; i++) hidden[i] += tmp[i];
        wa_norm_rows(hidden, hidden, rows, &l->ffn_norm, 1e-12f);
    }
    wa_linear(out, hidden, rows, &a->audio_proj, a->audio_proj_bias);
    free(enc); free(hidden); free(q); free(k); free(v); free(attn); free(tmp); free(up);
    return true;
fail:
    free(enc); free(hidden); free(q); free(k); free(v); free(attn); free(tmp); free(up);
    return false;
}

static bool wa_window(wemm_audio *a, const float *pcm, float *out,
                      cwick_error *err) {
    float *mel = wa_alloc((size_t)WA_MEL * WA_MEL_FRAMES);
    float *speech = wa_alloc((size_t)WA_POS * WA_D);
    if (!mel || !speech) {
        free(mel); free(speech);
        cwick_error_set(err, CWICK_ERR_MEMORY, "cannot allocate audio window");
        return false;
    }
    if (!wa_logmel(a, pcm, mel, err)) goto fail;
    /* modeling_wemm_moe.get_audio_features casts input_features to the tower's
     * BF16 dtype before the encoder. */
    for (size_t i = 0; i < (size_t)WA_MEL * WA_MEL_FRAMES; i++)
        mel[i] = cwick_bf16_fast(cwick_f32_to_bf16(mel[i]));
    if (!wa_whisper(a, mel, speech, err) || !wa_qformer(a, speech, out, err)) goto fail;
    free(mel); free(speech);
    return true;
fail:
    free(mel); free(speech);
    return false;
}

cwick_status wemm_audio_embed_pcm_mode(wemm_audio *a, const float *pcm,
                                       size_t samples, bool pcm16,
                                       float **out, int *out_tokens,
                                       cwick_error *err) {
    cwick_error_clear(err);
    if (out) *out = NULL;
    if (out_tokens) *out_tokens = 0;
    if (!a || !pcm || !out || !samples) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT,
                        "audio embed needs a tower, nonempty PCM, and output");
        return CWICK_ERR_ARGUMENT;
    }
    int tokens = wemm_audio_token_count(samples);
    if (tokens <= 0) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT, "audio token count overflow");
        return CWICK_ERR_ARGUMENT;
    }
    float *result = wa_alloc((size_t)tokens * WA_OUT);
    float *window = wa_alloc(WA_WINDOW_SAMPLES);
    if (!result || !window) {
        free(result); free(window);
        cwick_error_set(err, CWICK_ERR_MEMORY, "cannot allocate audio output/window");
        return CWICK_ERR_MEMORY;
    }
    size_t windows = 1 + (samples - 1) / WA_WINDOW_SAMPLES;
    for (size_t w = 0; w < windows; w++) {
        size_t off = w * WA_WINDOW_SAMPLES;
        size_t n = samples - off < WA_WINDOW_SAMPLES ? samples - off : WA_WINDOW_SAMPLES;
        memset(window, 0, (size_t)WA_WINDOW_SAMPLES * sizeof(float));
        for (size_t i = 0; i < n; i++) {
            float f = pcm[off + i];
            if (!isfinite(f)) {
                cwick_error_set(err, CWICK_ERR_ARGUMENT,
                                "PCM contains a non-finite sample at %zu", off + i);
                free(result); free(window);
                return CWICK_ERR_ARGUMENT;
            }
            if (pcm16) {
                if (f > 1.0f) f = 1.0f;
                if (f < -1.0f) f = -1.0f;
                int q = (int)lrintf(f * 32768.0f);
                if (q > 32767) q = 32767;
                if (q < -32768) q = -32768;
                window[i] = (float)q / 32768.0f;
            } else {
                window[i] = f;
            }
        }
        if (!wa_window(a, window,
                       result + (size_t)w * WEMM_AUDIO_TOKENS_PER_WINDOW * WA_OUT,
                       err)) {
            free(result); free(window);
            return err->status ? err->status : CWICK_ERR_MEMORY;
        }
    }
    free(window);
    if (out_tokens) *out_tokens = tokens;
    *out = result;
    return CWICK_OK;
}

cwick_status wemm_audio_embed_pcm(wemm_audio *a, const float *pcm, size_t samples,
                                  float **out, int *out_tokens,
                                  cwick_error *err) {
    return wemm_audio_embed_pcm_mode(a, pcm, samples, true, out, out_tokens, err);
}

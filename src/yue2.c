#include "yue2.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "h3v_gpu.h"
#include "log.h"
#include "util.h"

struct yue2_pipeline {
    char *root;
    char *vae_root;
    yue2_tokenizer *tok;
    yue2_model *model;
    yue2_vae *vae;
    double load_ms;
};

static double yue2_ms(void) { return (double)cwick_prof_ns() / 1e6; }

static uint64_t yue2_hash_bytes(const void *data, size_t bytes) {
    const unsigned char *p = data;
    uint64_t hash = UINT64_C(1469598103934665603);
    for (size_t i = 0; i < bytes; i++) {
        hash ^= p[i];
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

static void yue2_log_codec_windows(const uint32_t *codec, size_t count) {
    const size_t window = 250;
    for (size_t start = 0; start < count; start += window) {
        size_t n = count - start;
        if (n > window) n = window;
        uint32_t seen[256];
        size_t unique = 0, repeats = 0, zeros = 0;
        uint32_t minimum = UINT32_MAX, maximum = 0;
        for (size_t i = 0; i < n; i++) {
            uint32_t token = codec[start + i];
            if (i && token == codec[start + i - 1]) repeats++;
            if (!token) zeros++;
            if (token < minimum) minimum = token;
            if (token > maximum) maximum = token;
            size_t j = 0;
            while (j < unique && seen[j] != token) j++;
            if (j == unique && unique < 256) seen[unique++] = token;
        }
        CWICK_INFO("music", "YuE2 codec window: start=%zu tokens=%zu unique=%zu "
                           "repeats=%zu zeros=%zu min=%u max=%u",
                   start, n, unique, repeats, zeros, minimum, maximum);
    }
}

static void yue2_dump(const char *name, const void *data, size_t bytes) {
    const char *dir = getenv("CWICK_YUE2_DUMP_DIR");
    if (!dir || !*dir) return;
    char *path = malloc(strlen(dir) + strlen(name) + 2);
    if (!path) return;
    cwick_path_join(path, strlen(dir) + strlen(name) + 2, dir, name);
    cwick_write_file(path, data, bytes);
    free(path);
}

static bool yue2_cancelled(const yue2_pipeline_request *req, cwick_error *err) {
    if (req->cancel && atomic_load_explicit(req->cancel, memory_order_acquire)) {
        cwick_error_set(err, CWICK_ERR_STATE, "YuE2 generation cancelled");
        return true;
    }
    return false;
}

static void yue2_report(const yue2_pipeline_request *req, const char *phase,
                        int64_t done, int64_t total) {
    if (!req->progress) return;
    double frac = total > 0 ? (double)done / (double)total : 0.0;
    if (frac < 0.0) frac = 0.0;
    if (frac > 1.0) frac = 1.0;
    req->progress(req->progress_ctx, phase, done, total, frac);
}

static void yue2_dispatch_progress(void *ctx, const char *phase,
                                   int64_t done, int64_t total, double frac) {
    (void)frac;
    yue2_report((const yue2_pipeline_request *)ctx, phase, done, total);
}

static char *yue2_instruction(yue2_cot cot) {
    if (cot == YUE2_COT_OFF)
        return strdup("Generate music with codec tokens from the given conditions.");
    if (cot == YUE2_COT_MELODY)
        return strdup("Generate a melody-only ABC transcription without chord symbols, then generate music with codec tokens from the given conditions.");
    return strdup("Generate a chord-annotated ABC transcription, then generate music with codec tokens from the given conditions.");
}

static bool yue2_append(uint32_t **ids, size_t *count, size_t *cap,
                        const uint32_t *src, size_t n, cwick_error *err) {
    if (!src && n) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT, "YuE2 null token source");
        return false;
    }
    if (n > SIZE_MAX - *count) {
        cwick_error_set(err, CWICK_ERR_MEMORY, "YuE2 token count overflow");
        return false;
    }
    size_t need = *count + n;
    if (need > *cap) {
        size_t next = *cap ? *cap : 64;
        while (next < need) {
            if (next > SIZE_MAX / 2) { next = need; break; }
            next *= 2;
        }
        uint32_t *p = realloc(*ids, next * sizeof(*p));
        if (!p) {
            cwick_error_set(err, CWICK_ERR_MEMORY, "out of memory building YuE2 prefix");
            return false;
        }
        *ids = p;
        *cap = next;
    }
    if (n) memcpy(*ids + *count, src, n * sizeof(*src));
    *count = need;
    return true;
}

static char *yue2_conditions(const char *instruction, const char *style,
                             const char *lyrics) {
    size_t size = strlen(instruction) + strlen(style) + strlen(lyrics) + 32;
    char *text = malloc(size);
    if (text)
        snprintf(text, size, "%s\n[Tags]\n%s\n[Lyrics]\n%s\n",
                 instruction, style, lyrics);
    return text;
}

static bool yue2_prefix(const uint32_t *conditions, size_t condition_count,
                        const uint32_t *abc, size_t abc_count,
                        uint32_t **out, size_t *out_count, cwick_error *err) {
    uint32_t *ids = NULL;
    size_t count = 0, cap = 0;
    uint32_t start = YUE2_EOD;
    uint32_t suffix[4];
    size_t suffix_count = 0;
    if (!yue2_append(&ids, &count, &cap, &start, 1, err) ||
        !yue2_append(&ids, &count, &cap, conditions, condition_count, err)) {
        free(ids);
        return false;
    }
    uint32_t abc_start = YUE2_ABC_START;
    if (!yue2_append(&ids, &count, &cap, &abc_start, 1, err)) {
        free(ids);
        return false;
    }
    if (abc_count && !yue2_append(&ids, &count, &cap, abc, abc_count, err)) {
        free(ids);
        return false;
    }
    suffix[suffix_count++] = YUE2_ABC_END;
    suffix[suffix_count++] = YUE2_MUSIC_START;
    if (!yue2_append(&ids, &count, &cap, suffix, suffix_count, err)) {
        free(ids);
        return false;
    }
    *out = ids;
    *out_count = count;
    return true;
}

static bool yue2_negative_prefix(const yue2_tokenizer *tok,
                                 const char *instruction, yue2_cot cot,
                                 const uint32_t *abc, size_t abc_count,
                                 uint32_t **out, size_t *out_count,
                                 cwick_error *err) {
    uint32_t *ids = NULL, *text = NULL;
    size_t count = 0, cap = 0, text_count = 0;
    uint32_t start = YUE2_EOD;
    bool ok = yue2_append(&ids, &count, &cap, &start, 1, err) &&
              yue2_tokenizer_encode(tok, instruction, &text, &text_count, err) &&
              yue2_append(&ids, &count, &cap, text, text_count, err);
    free(text);
    if (ok && cot != YUE2_COT_OFF) {
        uint32_t abc_start = YUE2_ABC_START;
        ok = yue2_append(&ids, &count, &cap, &abc_start, 1, err) &&
             yue2_append(&ids, &count, &cap, abc, abc_count, err);
    }
    if (ok) {
        uint32_t suffix[3];
        size_t n = 0;
        if (cot != YUE2_COT_OFF) suffix[n++] = YUE2_ABC_END;
        suffix[n++] = YUE2_MUSIC_START;
        ok = yue2_append(&ids, &count, &cap, suffix, n, err);
    }
    if (!ok) free(ids);
    else { *out = ids; *out_count = count; }
    return ok;
}

static bool yue2_plan_abc(const yue2_pipeline *p, const yue2_pipeline_request *req,
                          const uint32_t *text, size_t text_count,
                          uint32_t **abc, size_t *abc_count,
                          bool *truncated, cwick_error *err) {
    *abc = NULL;
    *abc_count = 0;
    *truncated = false;
    if (req->cot == YUE2_COT_OFF) return true;
    if (req->abc && *req->abc) {
        return yue2_tokenizer_encode(p->tok, req->abc, abc, abc_count, err);
    }
    uint32_t *prefix = NULL;
    size_t count = 0, cap = 0, abc_cap = 0;
    uint32_t start = YUE2_EOD;
    uint32_t abc_start = YUE2_ABC_START;
    if (!yue2_append(&prefix, &count, &cap, &start, 1, err) ||
        !yue2_append(&prefix, &count, &cap, text, text_count, err) ||
        !yue2_append(&prefix, &count, &cap, &abc_start, 1, err)) {
        free(prefix);
        return false;
    }
    float *logits = malloc(YUE2_VOCAB * sizeof(*logits));
    if (!logits) {
        free(prefix);
        cwick_error_set(err, CWICK_ERR_MEMORY, "out of memory for YuE2 logits");
        return false;
    }
    yue2_sampler sampler;
    if (!yue2_sampler_init(&sampler, YUE2_SAMPLE_ABC, &req->abc_sampling,
                           req->seed, 0, err)) {
        free(logits);
        free(prefix);
        return false;
    }
    if (!yue2_model_ar_begin(p->model, prefix, count, logits, err)) {
        yue2_sampler_close(&sampler);
        free(logits);
        free(prefix);
        return false;
    }
    bool ok = true;
    int max_tokens = req->abc_sampling.max_tokens;
    for (int step = 0; step < max_tokens; step++) {
        if (yue2_cancelled(req, err)) { ok = false; break; }
        uint32_t token;
        if (!yue2_sampler_next(&sampler, logits, &token, err)) { ok = false; break; }
        yue2_report(req, "abc", step + 1, max_tokens);
        if (token == YUE2_ABC_END) break;
        if (!yue2_append(abc, abc_count, &abc_cap, &token, 1, err)) { ok = false; break; }
        if (step + 1 < max_tokens &&
            !yue2_model_ar_step(p->model, token, logits, NULL, err)) {
            ok = false;
            break;
        }
        if (step + 1 == max_tokens) *truncated = true;
    }
    yue2_sampler_close(&sampler);
    free(logits);
    free(prefix);
    if (!ok) { free(*abc); *abc = NULL; *abc_count = 0; }
    return ok;
}

static bool yue2_write_wav(const float *audio, int64_t samples,
                           unsigned char **out, size_t *out_len,
                           cwick_error *err) {
    if (!audio || samples <= 0 || samples > (UINT32_MAX - 36) / 4) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT, "invalid YuE2 PCM size");
        return false;
    }
    uint32_t data_bytes = (uint32_t)(samples * 4);
    size_t bytes = data_bytes + 44;
    unsigned char *wav = malloc(bytes);
    if (!wav) {
        cwick_error_set(err, CWICK_ERR_MEMORY, "out of memory writing YuE2 WAV");
        return false;
    }
    memcpy(wav, "RIFF", 4);
    uint32_t u = bytes - 8;
    memcpy(wav + 4, &u, 4);
    memcpy(wav + 8, "WAVEfmt ", 8);
    u = 16; memcpy(wav + 16, &u, 4);
    uint16_t format = 1, channels = 2, bits = 16, align = 4;
    memcpy(wav + 20, &format, 2);
    memcpy(wav + 22, &channels, 2);
    u = YUE2_VAE_RATE; memcpy(wav + 24, &u, 4);
    u = YUE2_VAE_RATE * 4; memcpy(wav + 28, &u, 4);
    memcpy(wav + 32, &align, 2);
    memcpy(wav + 34, &bits, 2);
    memcpy(wav + 36, "data", 4);
    memcpy(wav + 40, &data_bytes, 4);
    for (int64_t i = 0; i < samples; i++) {
        for (int c = 0; c < 2; c++) {
            float x = audio[((size_t)i * 2) + (size_t)c];
            if (!isfinite(x)) {
                free(wav);
                cwick_error_set(err, CWICK_ERR_STATE, "YuE2 produced non-finite PCM");
                return false;
            }
            if (x > 1.0f) x = 1.0f;
            if (x < -1.0f) x = -1.0f;
            int16_t s = (int16_t)lrintf(x * 32767.0f);
            memcpy(wav + 44 + (size_t)i * 4 + (size_t)c * 2, &s, 2);
        }
    }
    *out = wav;
    *out_len = bytes;
    return true;
}

bool yue2_pipeline_open(yue2_pipeline **out, const char *root, const char *vae_root,
                        cwick_error *err) {
    if (!out || !root || !*root || !vae_root || !*vae_root) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT, "YuE2 model and VAE roots are required");
        return false;
    }
    yue2_pipeline *p = calloc(1, sizeof(*p));
    if (!p) {
        cwick_error_set(err, CWICK_ERR_MEMORY, "out of memory opening YuE2");
        return false;
    }
    p->root = strdup(root);
    p->vae_root = strdup(vae_root);
    double started = yue2_ms();
    if (!p->root || !p->vae_root ||
        !yue2_tokenizer_open(&p->tok, root, err) ||
        !yue2_model_open(&p->model, root, err) ||
        !yue2_vae_open(&p->vae, vae_root, err)) {
        yue2_pipeline_close(p);
        return false;
    }
    p->load_ms = yue2_ms() - started;
    *out = p;
    return true;
}

double yue2_pipeline_load_ms(const yue2_pipeline *p) {
    return p ? p->load_ms : 0.0;
}

void yue2_pipeline_close(yue2_pipeline *p) {
    if (!p) return;
    if (p->model) h3v_gpu_views_release();
    yue2_vae_close(p->vae);
    yue2_model_close(p->model);
    h3v_gpu_shutdown();
    yue2_tokenizer_close(p->tok);
    free(p->vae_root);
    free(p->root);
    free(p);
}

bool yue2_pipeline_generate(const yue2_pipeline *p,
                            const yue2_pipeline_request *input,
                            unsigned char **wav, size_t *wav_len,
                            yue2_timing *tim, cwick_error *err) {
    if (!p || !input || !wav || !wav_len || !tim || !input->style || !*input->style) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT, "invalid YuE2 generation request");
        return false;
    }
    yue2_pipeline_request request_copy = *input;
    yue2_pipeline_request *req = &request_copy;
    if (req->abc_sampling.max_tokens <= 0)
        req->abc_sampling = (yue2_sampling){0.7f, 0.9f, 30, 1.005f, 100, 32, 4096};
    if (req->semantic_sampling.max_tokens <= 0)
        req->semantic_sampling = (yue2_sampling){1.0f, 0.95f, 100, 1.2f, 50, 200, 9000};
    *wav = NULL;
    *wav_len = 0;
    memset(tim, 0, sizeof(*tim));
    tim->load_ms = p->load_ms;
    tim->output_rate = YUE2_VAE_RATE;
    double started = yue2_ms();
    yue2_report(req, "load", 1, 1);
    char *instruction = yue2_instruction(req->cot);
    char *condition_text = NULL, *abc_text = NULL;
    uint32_t *text = NULL, *abc = NULL, *prefix = NULL, *negative = NULL;
    uint32_t *codec = NULL;
    size_t text_count = 0, abc_count = 0, prefix_count = 0, negative_count = 0;
    size_t codec_count = 0;
    float *logits = NULL, *negative_logits = NULL, *combined = NULL, *latents = NULL, *audio = NULL;
    int64_t frames = 0, samples = 0;
    bool ok = false;
    yue2_sampler sampler;
    bool sampler_ready = false;

    if (!instruction) {
        cwick_error_set(err, CWICK_ERR_MEMORY, "out of memory building YuE2 instruction");
        goto done;
    }
    yue2_report(req, "tokenize", 0, 1);
    condition_text = yue2_conditions(instruction, req->style,
                                     req->instrumental ? "" : (req->lyrics ? req->lyrics : ""));
    if (!condition_text ||
        !yue2_tokenizer_encode(p->tok, condition_text, &text, &text_count, err)) {
        if (!condition_text)
            cwick_error_set(err, CWICK_ERR_MEMORY, "out of memory building YuE2 conditions");
        goto done;
    }
    yue2_report(req, "tokenize", 1, 1);
    tim->tokenize_ms = yue2_ms() - started;
    double stage = yue2_ms();
    bool abc_truncated = false;
    if (!yue2_plan_abc(p, req, text, text_count,
                       &abc, &abc_count, &abc_truncated, err)) goto done;
    tim->abc_truncated = abc_truncated;
    tim->abc_ms = yue2_ms() - stage;
    tim->abc_tokens = (int64_t)abc_count;
    if (abc_count && !yue2_tokenizer_decode(p->tok, abc, abc_count, &abc_text, err)) goto done;
    if (abc_text) {
        yue2_dump("abc.txt", abc_text, strlen(abc_text));
        CWICK_INFO("music", "ABC plan done: tokens=%lld truncated=%d text=%s",
                   (long long)abc_count, tim->abc_truncated, abc_text);
    }
    if (getenv("CWICK_YUE2_PLAN_ONLY")) {
        tim->total_ms = yue2_ms() - started + tim->load_ms;
        free(abc_text);
        yue2_report(req, "done", 1, 1);
        return true;
    }
    if (!yue2_prefix(text, text_count, abc, abc_count,
                     &prefix, &prefix_count, err)) goto done;
    tim->prompt_tokens = (int64_t)prefix_count;
    yue2_dump("prefix.bin", prefix, prefix_count * sizeof(*prefix));

    yue2_sampling semantic = req->semantic_sampling;
    if (semantic.max_tokens <= 0) semantic.max_tokens = 9000;
    if (req->seconds > 0 && !getenv("CWICK_YUE2_SEMANTIC_NATIVE")) {
        int64_t wanted = (int64_t)req->seconds * YUE2_VAE_RATE;
        tim->requested_frames = (wanted + YUE2_VAE_RATIO - 1) / YUE2_VAE_RATIO + 1;
        semantic.max_tokens = (int)tim->requested_frames;
        semantic.min_tokens = !req->instrumental && req->seconds > 60
            ? (semantic.min_tokens < semantic.max_tokens ? semantic.min_tokens
                                                         : semantic.max_tokens)
            : semantic.max_tokens;
        tim->semantic_truncated = 0;
    }
    codec = malloc((size_t)semantic.max_tokens * sizeof(*codec));
    if (!codec) {
        cwick_error_set(err, CWICK_ERR_MEMORY, "out of memory for YuE2 codec frames");
        goto done;
    }
    size_t semantic_budget = (size_t)semantic.max_tokens;
    const char *forced_semantic = getenv("CWICK_YUE2_SEMANTIC_FILE");
    if (forced_semantic && *forced_semantic) {
        char *data = NULL;
        size_t bytes = 0;
        if (cwick_read_file(forced_semantic, &data, &bytes) != 0 ||
            !bytes || bytes % sizeof(uint32_t)) {
            free(data);
            cwick_error_set(err, CWICK_ERR_IO, "invalid forced YuE2 semantic token file");
            goto done;
        }
        free(codec);
        codec = (uint32_t *)data;
        codec_count = bytes / sizeof(uint32_t);
        semantic_budget = codec_count;
        tim->semantic_tokens = (int64_t)codec_count;
        tim->semantic_truncated = 1;
        stage = yue2_ms();
        goto semantic_ready;
    }
    if (prefix_count + semantic_budget > YUE2_CONTEXT) {
        cwick_error_set(err, CWICK_ERR_STATE, "YuE2 prefix plus semantic budget exceeds 24576 tokens");
        goto done;
    }
    logits = malloc(YUE2_VOCAB * sizeof(*logits));
    combined = malloc(YUE2_VOCAB * sizeof(*combined));
    if (!logits || !combined) {
        cwick_error_set(err, CWICK_ERR_MEMORY, "out of memory for YuE2 logits");
        goto done;
    }
    float cfg = req->cfg_scale;
    if (cfg <= 0.0f) cfg = req->cot == YUE2_COT_OFF ? 1.01f : 1.0f;
    const char *cfg_env = getenv("CWICK_YUE2_CFG_SCALE");
    if (cfg_env && *cfg_env) {
        float requested = strtof(cfg_env, NULL);
        if (isfinite(requested) && requested > 0.0f && requested <= 20.0f)
            cfg = requested;
    }
    if (cfg != 1.0f) {
        if (!yue2_negative_prefix(p->tok, instruction, req->cot, abc, abc_count,
                                  &negative, &negative_count, err)) goto done;
        if (negative_count + semantic_budget > YUE2_CONTEXT) {
            cwick_error_set(err, CWICK_ERR_STATE, "YuE2 negative prefix plus semantic budget exceeds 24576 tokens");
            goto done;
        }
        negative_logits = malloc(YUE2_VOCAB * sizeof(*negative_logits));
        if (!negative_logits) {
            cwick_error_set(err, CWICK_ERR_MEMORY, "out of memory for YuE2 CFG logits");
            goto done;
        }
    }
    stage = yue2_ms();
    if (!yue2_model_ar_begin(p->model, prefix, prefix_count, logits, err) ||
        (negative_logits && !yue2_model_ar_negative_begin(p->model, negative,
                                                          negative_count,
                                                          negative_logits, err)) ||
        !yue2_sampler_init(&sampler, YUE2_SAMPLE_SEMANTIC,
                           &semantic, req->seed,
                           req->cot == YUE2_COT_OFF, err)) goto done;
    sampler_ready = true;
    int max_tokens = semantic.max_tokens;
    for (int step = 0; step < max_tokens; step++) {
        if (yue2_cancelled(req, err)) goto done;
        const float *scores = logits;
        if (negative_logits) {
            if (!yue2_sampler_combine(logits, negative_logits, YUE2_VOCAB,
                                      cfg, combined, err)) goto done;
            scores = combined;
        }
        uint32_t token;
        if (!yue2_sampler_next(&sampler, scores, &token, err)) goto done;
        yue2_report(req, "semantic", step + 1, max_tokens);
        if (token == YUE2_MUSIC_END) break;
        if (token < YUE2_CODEC_OFFSET || token >= YUE2_CODEC_OFFSET + YUE2_CODEC_SIZE) {
            cwick_error_set(err, CWICK_ERR_STATE, "YuE2 semantic sampler returned a non-codec token");
            goto done;
        }
        codec[codec_count++] = token - YUE2_CODEC_OFFSET;
        if (step + 1 < max_tokens &&
            !yue2_model_ar_step(p->model, token, logits, negative_logits, err)) goto done;
        if (step + 1 == max_tokens) tim->semantic_truncated = 1;
    }
semantic_ready:
    tim->semantic_ms = yue2_ms() - stage;
    tim->semantic_tokens = (int64_t)codec_count;
    yue2_dump("semantic.bin", codec, codec_count * sizeof(*codec));
    CWICK_INFO("music", "YuE2 semantic codec: tokens=%lld hash=%016llx",
               (long long)codec_count,
               (unsigned long long)yue2_hash_bytes(codec, codec_count * sizeof(*codec)));
    yue2_log_codec_windows(codec, codec_count);
    if (!codec_count) {
        cwick_error_set(err, CWICK_ERR_STATE, "YuE2 produced no codec frames");
        goto done;
    }
    if (tim->requested_frames && codec_count < (size_t)tim->requested_frames) {
        cwick_error_set(err, CWICK_ERR_STATE,
                        "YuE2 ended after %zu codec frames, requested %lld",
                        codec_count, (long long)tim->requested_frames);
        goto done;
    }
    if (getenv("CWICK_YUE2_SEMANTIC_ONLY")) {
        tim->total_ms = yue2_ms() - started;
        yue2_report(req, "done", 1, 1);
        ok = true;
        goto done;
    }

    stage = yue2_ms();
    const char *forced_latent = getenv("CWICK_YUE2_LATENT_FILE");
    if (forced_latent && *forced_latent) {
        char *data = NULL;
        size_t bytes = 0;
        if (cwick_read_file(forced_latent, &data, &bytes) != 0 || !bytes ||
            bytes % (YUE2_LATENT_DIM * sizeof(float))) {
            free(data);
            cwick_error_set(err, CWICK_ERR_IO, "invalid forced YuE2 latent file");
            goto done;
        }
        latents = (float *)data;
        frames = (int64_t)(bytes / (YUE2_LATENT_DIM * sizeof(float)));
    } else {
        if (!yue2_model_synthesize(p->model, prefix, prefix_count, codec, codec_count,
                                   req->seed, req->steps > 0 ? req->steps : 32,
                                   &latents, &frames, yue2_dispatch_progress, req,
                                   req->cancel, err)) {
            fprintf(stderr, "yue2 NAR failed: %s\n", cwick_error_message(err));
            goto done;
        }
    }
    tim->nar_ms = yue2_ms() - stage;
    tim->frames = frames;
    yue2_dump("latent.bin", latents, (size_t)frames * YUE2_LATENT_DIM * sizeof(float));
    CWICK_INFO("music", "YuE2 NAR latent: frames=%lld hash=%016llx",
               (long long)frames,
               (unsigned long long)yue2_hash_bytes(
                   latents, (size_t)frames * YUE2_LATENT_DIM * sizeof(float)));
    stage = yue2_ms();
    if (!yue2_vae_decode(p->vae, latents, frames, &audio, &samples,
                         yue2_dispatch_progress, req, req->cancel, err)) {
        fprintf(stderr, "yue2 VAE decode failed: %s\n", cwick_error_message(err));
        goto done;
    }
    tim->vae_ms = yue2_ms() - stage;
    fprintf(stderr, "yue2 VAE decoded samples=%lld\n", (long long)samples);
    CWICK_INFO("music", "YuE2 VAE audio: samples=%lld hash=%016llx",
               (long long)samples,
               (unsigned long long)yue2_hash_bytes(
                   audio, (size_t)samples * YUE2_VAE_CHANNELS * sizeof(float)));
    if (req->seconds > 0) {
        int64_t wanted = (int64_t)req->seconds * YUE2_VAE_RATE;
        if (samples < wanted) {
            cwick_error_set(err, CWICK_ERR_STATE,
                            "YuE2 decoded %lld samples, shorter than requested %lld",
                            (long long)samples, (long long)wanted);
            goto done;
        }
        samples = wanted;
        tim->cropped = 1;
    }
    stage = yue2_ms();
    if (!yue2_write_wav(audio, samples, wav, wav_len, err)) {
        fprintf(stderr, "yue2 WAV write failed: %s\n", cwick_error_message(err));
        goto done;
    }
    tim->wav_ms = yue2_ms() - stage;
    tim->output_samples = samples;
    tim->output_bytes = (int64_t)*wav_len;
    tim->total_ms = yue2_ms() - started;
    yue2_report(req, "done", 1, 1);
    ok = true;

done:
    if (sampler_ready) yue2_sampler_close(&sampler);
    free(audio);
    free(latents);
    free(negative_logits);
    free(combined);
    free(logits);
    free(codec);
    free(negative);
    free(prefix);
    free(abc);
    free(abc_text);
    free(text);
    free(condition_text);
    free(instruction);
    if (!ok) { free(*wav); *wav = NULL; *wav_len = 0; }
    return ok;
}

bool yue2_pipeline_selftest(void) {
    float pcm[200];
    for (size_t i = 0; i < 200; i++) pcm[i] = i < 100 ? 0.25f : -0.75f;
    unsigned char *wav = NULL;
    size_t len = 0;
    cwick_error err;
    cwick_error_clear(&err);
    bool ok = yue2_write_wav(pcm, 100, &wav, &len, &err) &&
              len == 44 + 100 * 4 && !memcmp(wav, "RIFF", 4) &&
              !memcmp(wav + 8, "WAVEfmt ", 8);
    free(wav);
    if (!ok) fprintf(stderr, "yue2_pipeline_selftest: WAV writer failed\n");
    return ok;
}


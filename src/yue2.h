#ifndef CWICK_YUE2_H
#define CWICK_YUE2_H

#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "cwick.h"

#define YUE2_MODEL_ID "YuE2-3B"
#define YUE2_VAE_ID "YuE2-Vae"
#define YUE2_HIDDEN 2048
#define YUE2_LAYERS 28
#define YUE2_HEADS 16
#define YUE2_KV_HEADS 8
#define YUE2_HEAD_DIM 128
#define YUE2_INTER 6144
#define YUE2_VOCAB 184704
#define YUE2_CONTEXT 24576
#define YUE2_LATENT_DIM 64
#define YUE2_CODEC_OFFSET 151853
#define YUE2_CODEC_SIZE 32768
#define YUE2_EOD 151643
#define YUE2_ABC_START 151847
#define YUE2_ABC_END 151848
#define YUE2_MUSIC_START 151851
#define YUE2_MUSIC_END 151852
#define YUE2_LATENT_START 184621
#define YUE2_LATENT_END 184622
#define YUE2_VAE_RATIO 1920
#define YUE2_VAE_RATE 48000
#define YUE2_VAE_CHANNELS 2

typedef void (*yue2_progress_fn)(void *ctx, const char *phase,
                                 int64_t done, int64_t total, double frac);

typedef enum {
    YUE2_COT_OFF = 0,
    YUE2_COT_MELODY = 1,
    YUE2_COT_FULL = 2,
} yue2_cot;

typedef struct {
    float temperature;
    float top_p;
    int top_k;
    float repetition_penalty;
    int penalty_window;
    int min_tokens;
    int max_tokens;
} yue2_sampling;

typedef struct yue2_tokenizer yue2_tokenizer;
bool yue2_tokenizer_open(yue2_tokenizer **out, const char *root, cwick_error *err);
void yue2_tokenizer_close(yue2_tokenizer *tok);
bool yue2_tokenizer_encode(const yue2_tokenizer *tok, const char *text,
                           uint32_t **ids, size_t *count, cwick_error *err);
bool yue2_tokenizer_decode(const yue2_tokenizer *tok, const uint32_t *ids,
                           size_t count, char **text, cwick_error *err);
size_t yue2_tokenizer_vocab_size(const yue2_tokenizer *tok);

typedef enum {
    YUE2_SAMPLE_ABC = 0,
    YUE2_SAMPLE_SEMANTIC = 1,
} yue2_sample_phase;

typedef struct {
    uint32_t state[624];
    int left;
    uint32_t next;
} yue2_mt19937;

typedef struct {
    yue2_sampling config;
    yue2_sample_phase phase;
    int legacy_off;
    yue2_mt19937 rng;
    uint32_t *history;
    size_t history_len;
    size_t history_cap;
    int step;
} yue2_sampler;

bool yue2_sampler_init(yue2_sampler *s, yue2_sample_phase phase,
                       const yue2_sampling *config, uint64_t seed,
                       int legacy_off, cwick_error *err);
void yue2_sampler_close(yue2_sampler *s);
bool yue2_sampler_combine(const float *conditional, const float *unconditional,
                          size_t count, float scale, float *out,
                          cwick_error *err);
bool yue2_sampler_next(yue2_sampler *s, const float *logits,
                       uint32_t *token, cwick_error *err);
bool yue2_sampler_selftest(void);

typedef struct yue2_model yue2_model;
bool yue2_model_open(yue2_model **out, const char *root, cwick_error *err);
void yue2_model_close(yue2_model *m);
uint64_t yue2_model_weight_bytes(const yue2_model *m);
bool yue2_model_resident(const yue2_model *m);
bool yue2_model_ar_begin(yue2_model *m, const uint32_t *ids, size_t count,
                         float *logits, cwick_error *err);
bool yue2_model_ar_negative_begin(yue2_model *m, const uint32_t *ids, size_t count,
                                  float *logits, cwick_error *err);
bool yue2_model_ar_step(yue2_model *m, uint32_t token, float *conditional,
                        float *unconditional, cwick_error *err);
bool yue2_model_synthesize(yue2_model *m, const uint32_t *prefix,
                           size_t prefix_count, const uint32_t *codec,
                           size_t codec_count, uint64_t seed, int steps,
                           float **latents, int64_t *frames,
                           yue2_progress_fn progress, void *progress_ctx,
                           const _Atomic int *cancel, cwick_error *err);
bool yue2_model_selftest(void);

typedef struct yue2_vae yue2_vae;
bool yue2_vae_open(yue2_vae **out, const char *root, cwick_error *err);
void yue2_vae_close(yue2_vae *vae);
bool yue2_vae_decode(const yue2_vae *vae, const float *latents, int64_t frames,
                     float **audio, int64_t *samples,
                     yue2_progress_fn progress, void *progress_ctx,
                     const _Atomic int *cancel, cwick_error *err);
bool yue2_vae_selftest(void);

typedef struct yue2_pipeline yue2_pipeline;

typedef struct {
    const char *style;
    const char *lyrics;
    const char *abc;
    yue2_cot cot;
    uint64_t seed;
    float cfg_scale;
    int steps;
    int seconds;
    int instrumental;
    yue2_sampling abc_sampling;
    yue2_sampling semantic_sampling;
    yue2_progress_fn progress;
    void *progress_ctx;
    const _Atomic int *cancel;
} yue2_pipeline_request;

typedef struct {
    double total_ms;
    double load_ms;
    double tokenize_ms;
    double abc_ms;
    double semantic_ms;
    double nar_ms;
    double vae_ms;
    double wav_ms;
    int64_t prompt_tokens;
    int64_t abc_tokens;
    int64_t semantic_tokens;
    int64_t frames;
    int64_t requested_frames;
    int64_t output_samples;
    int64_t output_rate;
    int abc_truncated;
    int semantic_truncated;
    int cropped;
    int64_t output_bytes;
} yue2_timing;

bool yue2_pipeline_open(yue2_pipeline **out, const char *root, const char *vae_root,
                        cwick_error *err);
void yue2_pipeline_close(yue2_pipeline *p);
double yue2_pipeline_load_ms(const yue2_pipeline *p);
bool yue2_pipeline_generate(const yue2_pipeline *p, const yue2_pipeline_request *req,
                            unsigned char **wav, size_t *wav_len,
                            yue2_timing *tim, cwick_error *err);
bool yue2_pipeline_selftest(void);

#endif

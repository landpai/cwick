/*
 * ace_lm.h — ACE-Music-V1-Flash looped Qwen3.5-2B driver: prompt, plan stage,
 * music-token stage and sampling, on top of the Qwen3.5 backend (src/q35.h,
 * which runs the looped forward when the checkpoint ships lm/loop).
 */
#ifndef CWICK_ACE_LM_H
#define CWICK_ACE_LM_H

#include <stdbool.h>
#include <stdint.h>

#include "cwick.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ace_lm ace_lm;

/* Per-stage sampling: the checkpoint's own temperature, top-k, top-p, repetition penalty and window per stage. */
typedef struct {
    float temperature;
    int top_k;
    float top_p;
    float penalty;
    int window;
} ace_sampling;

typedef struct {
    char *plan;              /* think text (YAML between the think markers) */
    int32_t *music;          /* music token ids, 0..32767 (offset removed) */
    int64_t music_count;
    double plan_seconds;
    double music_seconds;
} ace_lm_result;

ace_lm *ace_lm_open(const char *lm_dir, int max_seq, cwick_error *err);
void ace_lm_close(ace_lm *lm);

/* Progress for the two LM stages: stage 0 is the plan, stage 1 is music
 * tokens. `frac` is the stage-local fraction (plan has no fixed token total). */
typedef void (*ace_lm_progress_fn)(void *ctx, int stage, int64_t done,
                                  int64_t total, double frac);

/* Run the plan stage then the music stage for `seconds` of audio. `abc` is
 * false (the score stage is not used). music_cap bounds the decode for testing
 * (0 = full budget = seconds*25). Returns a malloc'd sound description in
 * res->plan and the music token ids in res->music. */
bool ace_lm_generate(ace_lm *lm, const char *caption, const char *lyrics,
                     int seconds, uint64_t seed, int music_cap,
                     ace_lm_result *res, cwick_error *err);
bool ace_lm_generate_ex(ace_lm *lm, const char *caption, const char *lyrics,
                        int seconds, uint64_t seed, int music_cap,
                        ace_lm_progress_fn progress, void *pctx,
                        ace_lm_result *res, cwick_error *err);

void ace_lm_result_free(ace_lm_result *res);

/* Build the DiT text conditions:
 * a "# Instruction/# Caption/# Metas" prompt from the plan's bpm, timesignature,
 * keyscale and duration, and a "# Languages/# Lyric" prompt. Caller frees both. */
void ace_condition_texts(const char *plan, const char *caption, const char *lyrics,
                         int seconds, char **prompt_out, char **lyric_out);

/* Prompt, plan-duration and text-condition regression checks. */
bool ace_lm_selftest(void);

#ifdef __cplusplus
}
#endif

#endif /* CWICK_ACE_LM_H */

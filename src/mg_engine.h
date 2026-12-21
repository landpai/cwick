/* mg_engine.h — Muse-Glimmer session: media plan, prefill, decode. */
#ifndef CWICK_MG_ENGINE_H
#define CWICK_MG_ENGINE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "cwick.h"
#include "mem.h"
#include "mg.h"
#include "mg_prompt.h"

typedef struct mg_plan_item {
    int kind;
    int64_t n_rows;
    float *rows;         /* [n_rows][H] */
    int64_t seq_len;
    uint32_t *seq;       /* expanded prompt tokens for this attachment */
    int32_t *seq_row;    /* [seq_len] embedding row or -1 */
    int64_t prompt_start;
} mg_plan_item;

typedef struct mg_engine {
    mg_model m;
    float *logits;
    cwick_model_fit fit;
    int64_t pos;
    int64_t capacity;
    bool opened;
    cwick_sampler_cfg smp;

    mg_plan_item *plan;
    int nplan;
    int64_t media_skip;

    /* Reasoning ceiling the renderer asked for (0 = the prompt opened the
     * answer record directly). */
    int64_t budget;
    bool thinking_open;
    uint32_t *close_ids;
    int close_n;

    int64_t prog_total, prog_next;
    double prog_t0;

    void (*on_prefill_done)(void *user, int64_t pos);
    void *on_prefill_done_user;
    void (*on_prefill_checkpoint)(void *user, int64_t pos);
    void *on_prefill_checkpoint_user;
    int64_t checkpoint_block;

    struct mg_ctx {
        volatile int *stop;
        bool (*abort_poll)(void *user);
        void *abort_poll_user;
        bool verbose;
        const char *tag;
        const cwick_model_spec *spec;
        const char *decode_phase;
        int64_t think_budget;
        int64_t think_open_id;
        int64_t think_close_id;
        bool think_open_at_start;
        bool think_closed_at_start;
    } ctx;
} mg_engine;

int mg_engine_open(mg_engine *me, const char *root, int64_t capacity,
                   cwick_error *err);
void mg_engine_close(mg_engine *me);
void mg_engine_reset(mg_engine *me);

/* Decode every attachment, run the vision tower, and build each one's prompt
 * token sequence. `strength` is the reasoning ceiling the renderer used. */
cwick_status mg_engine_set_media(mg_engine *me, const cwick_tokenizer *tok,
                                 const mg_media_src *media, size_t n,
                                 int strength, int budget, cwick_error *err);

/* Replace each <|image|>/<|video|> placeholder with its attachment's token
 * sequence and record where those tokens sit in the expanded prompt. */
cwick_status mg_engine_expand(mg_engine *me, const uint32_t *ids, int64_t n,
                              uint32_t **out, int64_t *n_out,
                              cwick_error *err);

cwick_status mg_engine_prefill(mg_engine *me, const uint32_t *ids, int64_t n,
                               cwick_error *err);

cwick_status mg_engine_prefill_logits(mg_engine *me, const uint32_t *ids,
                                      int64_t n, int64_t pos0, float *logits,
                                      cwick_error *err);

cwick_status mg_engine_generate(mg_engine *me, const uint32_t *prompt,
                                int64_t prompt_len, int64_t max_new,
                                bool keep_prompt, cwick_token_sink sink,
                                void *user, cwick_gen_result *result,
                                cwick_error *err);

#endif /* CWICK_MG_ENGINE_H */

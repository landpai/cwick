/* wemm_engine.h -- generation contract for the WeMM text backend. */
#ifndef CWICK_WEMM_ENGINE_H
#define CWICK_WEMM_ENGINE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "cwick.h"
#include "wemm.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct wemm_engine {
    wemm_model m;
    float *logits;
    int64_t pos;
    int64_t rope_pos;
    int64_t capacity;
    int opened;
    cwick_sampler_cfg smp;

    void (*on_prefill_done)(void *user, int64_t pos);
    void *on_prefill_done_user;
    void (*on_prefill_checkpoint)(void *user, int64_t pos);
    void *on_prefill_checkpoint_user;
    int64_t checkpoint_block;
    int64_t next_checkpoint;

    struct wemm_ctx {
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
} wemm_engine;

int wemm_engine_open(wemm_engine *we, const char *root, int64_t capacity,
                     cwick_error *err);
void wemm_engine_close(wemm_engine *we);

cwick_status wemm_engine_generate(wemm_engine *we, const uint32_t *prompt,
                                  int64_t prompt_len, int64_t max_new,
                                  bool keep_prompt, cwick_token_sink sink,
                                  void *user, cwick_gen_result *result,
                                  cwick_error *err);
cwick_status wemm_engine_generate_media(wemm_engine *we, const uint32_t *prompt,
                                        int64_t prompt_len, int64_t max_new,
                                        bool keep_prompt,
                                        const wemm_position_grid *grid,
                                        const wemm_embedding_span *spans,
                                        int n_spans, cwick_token_sink sink,
                                        void *user, cwick_gen_result *result,
                                        cwick_error *err);
int wemm_engine_prefill_logits_media(wemm_engine *we, const int32_t *ids,
                                     int n, const wemm_position_grid *grid,
                                     const wemm_embedding_span *spans,
                                     int n_spans, float *logits,
                                     cwick_error *err);

void wemm_engine_reset(wemm_engine *we);

#ifdef __cplusplus
}
#endif

#endif /* CWICK_WEMM_ENGINE_H */

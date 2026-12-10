/* q4_engine.h -- sampler/stop/thinking generation over the Qwen4 text model. */
#ifndef CWICK_Q4_ENGINE_H
#define CWICK_Q4_ENGINE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "cwick.h"
#include "q4.h"
#include "wemm.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct q4_engine {
    q4_model m;
    /* Qwen4's visual tower is byte-identical to WeMM's, so the media decode /
     * prompt-expansion pipeline is reused. `vision` borrows m.saf; `media_shim`
     * is the minimal wemm_model surface wemm_media_process() reads. */
    wemm_vision *vision;
    wemm_model *media_shim;
    float *logits;
    int64_t pos;
    int64_t capacity;
    int opened;
    cwick_sampler_cfg smp;

    void (*on_prefill_done)(void *user, int64_t pos);
    void *on_prefill_done_user;
    /* Prefix snapshot requested at an exact token position. The recurrent
     * (GDN/conv/PLE) state cannot be rewound, so it must be captured while
     * prefill is AT that position, not after the whole prompt -- the server
     * asks for twins/P-1 boundaries. -1 disables. */
    int64_t pfx_capture_at;
    struct cwick_prefix_state *pfx_capture_out;
    void (*pfx_capture_done)(void *user, struct cwick_prefix_state *s);
    void *pfx_capture_done_user;

    struct q4_ctx {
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
} q4_engine;

int q4_engine_open(q4_engine *e, const char *root, int64_t capacity,
                   cwick_error *err);
void q4_engine_close(q4_engine *e);
void q4_engine_reset(q4_engine *e);

cwick_status q4_engine_generate(q4_engine *e, const uint32_t *prompt,
                                int64_t prompt_len, int64_t max_new,
                                bool keep_prompt, cwick_token_sink sink,
                                void *user, cwick_gen_result *result,
                                cwick_error *err);
cwick_status q4_engine_generate_media(q4_engine *e, const uint32_t *prompt,
                                int64_t prompt_len, int64_t max_new,
                                bool keep_prompt,
                                const q4_embedding_span *spans, int n_spans,
                                cwick_token_sink sink, void *user,
                                cwick_gen_result *result, cwick_error *err);
int q4_engine_prefill_logits_media(q4_engine *e, const int32_t *ids, int n,
                                   const q4_embedding_span *spans, int n_spans,
                                   float *logits, cwick_error *err);

#ifdef __cplusplus
}
#endif
#endif /* CWICK_Q4_ENGINE_H */

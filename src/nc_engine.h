/* nc_engine.h -- engine backend for NemoChonk-Nano-95B-A7B-Uncensored.
 *
 * The model is served from the consolidated safetensors as-is: MXFP4 routed
 * experts stay packed and are dequantized one row at a time, dense / GDP /
 * DSA linears are BF16 (with an optional MXFP8 qscale).  State lives in the
 * 40 decoder blocks' GDP/KDA state and DSA KV caches; the wide residual is
 * re-derived from the current token embedding every step, as in the
 * reference top-level forward.
 *
 * This backend deliberately owns no spine and no expert stream: everything
 * needed by a step is in `nc_forward`, so the engine.c integration points
 * that exist for the streamed backends are no-ops here.
 */
#ifndef CWICK_NC_ENGINE_H
#define CWICK_NC_ENGINE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "cwick.h"
#include "mem.h"
#include "nc_forward.h"
#include "nc_vision.h"

#define NC_MAX_IMAGE_TOKENS 4096

typedef struct nc_engine {
    nc_model m;
    nc_forward f;
    nc_vision vision;
    float *logits;              /* [vocab] */
    cwick_model_fit fit;        /* 80%-host residency decision made at open */
    int64_t pos;
    int64_t capacity;
    bool opened;
    cwick_sampler_cfg smp;

    /* Optional DFlash2 speculative drafter (--drafter). NULL when off; the
     * whole speculative path is skipped and behavior matches the CPU baseline. */
    struct nc_drafter *drafter;
    int64_t spec_max;           /* CWICK_NC_SPEC: draft/verify rows, 0 = off */

    /* Optional vision-tower output, spliced into the first prompt token.
     * The checkpoint's [IMG] span still has to be rendered by the caller. */
    float *img_embeds;
    int64_t img_tokens;
    int64_t img_used;
    uint32_t image_token_id;
    uint32_t image_break_id;
    uint32_t image_end_id;

    /* Prefill heartbeat: while `prog_total > 0`, `nc_engine_step` emits one
     * progress line every `prog_every` positions so a multi-minute image
     * prefill is observable on stdout instead of one start/last line. */
    int64_t prog_total;
    int64_t prog_next;
    int64_t prog_every;
    double prog_t0;

    void (*on_prefill_done)(void *user, int64_t pos);
    void *on_prefill_done_user;
    void (*on_prefill_checkpoint)(void *user, int64_t pos);
    void *on_prefill_checkpoint_user;

    struct nc_ctx {
        volatile int *stop;
        bool (*abort_poll)(void *user);
        void *abort_poll_user;
        bool verbose;
        const char *tag;
        const cwick_model_spec *spec;
        const char *decode_phase;
        /* Thinking budget (see cwick_engine_set_think_budget). NemoChonk's
         * Tekken checkpoint writes [THINK]/[/THINK] itself, so the ceiling
         * must be enforced here in NC's own decode loop -- just like every
         * other backend that runs a private loop. Without it `thinking=关`
         * thought for the whole max_tokens and returned content=0. */
        int64_t think_budget;
        int64_t think_open_id;
        int64_t think_close_id;
        bool think_open_at_start;
        bool think_closed_at_start;
    } ctx;
} nc_engine;

int nc_engine_open(nc_engine *ne, const char *root, const char *drafter_root,
                   const cwick_model_spec *spec, int64_t capacity,
                   cwick_error *err);
void nc_engine_close(nc_engine *ne);
void nc_engine_reset(nc_engine *ne);

/* Attach a DFlash2 drafter checkpoint (borrowed: nc_engine takes ownership and
 * frees it in nc_engine_close). `root` NULL/empty is a no-op. */
int nc_engine_set_drafter(nc_engine *ne, const char *root, cwick_error *err);

cwick_status nc_engine_set_images(nc_engine *ne, const float *embeds,
                                  int64_t n_tokens, const int64_t *image_tokens,
                                  size_t n_images, cwick_error *err);
int nc_engine_vision_embed(nc_engine *ne, const uint8_t *data, size_t len,
                           float **embeds, int64_t *n_tokens, int64_t *rows,
                           int64_t *cols, cwick_error *err);
void nc_engine_image_ids(const nc_engine *ne, uint32_t *image,
                         uint32_t *break_id, uint32_t *end_id);

/* One forward step; injects the next image embedding when `tok` is [IMG].
 * Used by both the decode loop and the decision (prefill-only) path so image
 * consumption has a single implementation. */
cwick_status nc_engine_step(nc_engine *ne, uint32_t tok, cwick_error *err);

/* Prefill `n` prompt tokens from the current cursor, using the chunked GEMM
 * path (CWICK_NC_CHUNK tokens per pass, default 32; 1 falls back to the
 * per-token path). Consumes image embeddings in token order, advances ne->pos,
 * and leaves the last prompt token's logits in ne->logits. Emits the same
 * per-16-token heartbeat and metrics the single-token path does. */
cwick_status nc_engine_prefill(nc_engine *ne, const uint32_t *tokens, int64_t n,
                               cwick_error *err);

/* Arm the prefill heartbeat for a `total`-position prefill. Emits a progress
 * line every `every` positions (0 restores the default of 16); call with
 * total 0 when the prefill ends. Used by both the generation loop and the
 * decision (prefill-only) path so every endpoint reports the same progress. */
void nc_engine_begin_prefill(nc_engine *ne, int64_t total);
void nc_engine_end_prefill(nc_engine *ne);

cwick_status nc_engine_generate(nc_engine *ne, const uint32_t *prompt,
                                int64_t prompt_len, int64_t max_new,
                                bool keep_prompt, cwick_token_sink sink,
                                void *user, cwick_gen_result *result,
                                cwick_error *err);

#endif /* CWICK_NC_ENGINE_H */

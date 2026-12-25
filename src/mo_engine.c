/* mo_engine.c — MiniMind-O session: prefill, decode, streaming and metrics. */
#include "mo.h"

#include <stdlib.h>
#include <string.h>
#include <sys/time.h>

#include "log.h"
#include "mem.h"
#include "metrics.h"
#include "mm.h"
#include "sample.h"
#include "util.h"

static double mo_now_ms(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (double)tv.tv_sec * 1e3 + (double)tv.tv_usec / 1e3;
}

static bool mo_stopped(const struct mo_ctx *cx) {
    if (cx && cx->stop && *cx->stop) return true;
    if (cx && cx->abort_poll && cx->abort_poll(cx->abort_poll_user)) return true;
    return false;
}

static bool mo_is_eos(const cwick_model_spec *spec, uint32_t tok) {
    if (!spec) return false;
    for (int i = 0; i < spec->n_eos; i++)
        if ((int64_t)tok == spec->eos_ids[i]) return true;
    return (int64_t)tok == spec->eos_token_id;
}

static const char *mo_phase(const struct mo_ctx *cx) {
    return cx && cx->decode_phase && *cx->decode_phase ? cx->decode_phase : "content";
}

int mo_engine_open(mo_engine *me, const char *root, int64_t capacity,
                   cwick_error *err) {
    memset(me, 0, sizeof(*me));
    if (mo_model_open(&me->m, root, capacity, err) != 0) return -1;
    me->capacity = me->m.capacity;
    me->logits = (float *)cwick_xmalloc((size_t)me->m.c.vocab * sizeof(float));
    me->opened = true;
    return 0;
}

static void mo_images_clear(mo_engine *me) {
    if (me->img_owned) {
        if (me->img_locked)
            cwick_mem_unlock_range(me->img_embeds,
                (size_t)me->img_tokens * (size_t)me->m.c.H * sizeof(float));
        free(me->img_embeds);
    }
    me->img_embeds = NULL;
    me->img_owned = false;
    me->img_locked = false;
    me->img_tokens = 0;
    me->m.img_embeds = NULL;
    me->m.img_tokens = 0;
    me->m.img_used = 0;
}

void mo_engine_close(mo_engine *me) {
    if (!me) return;
    mo_images_clear(me);
    if (!me->opened) return;
    mo_model_close(&me->m);
    free(me->logits);
    me->logits = NULL;
    me->opened = false;
}

void mo_engine_reset(mo_engine *me) {
    if (!me || !me->opened) return;
    mo_images_clear(me);
    mo_model_reset(&me->m);
    me->pos = 0;
}

cwick_status mo_engine_set_images(mo_engine *me, const float *embeds,
                                  int64_t n_tokens, const int64_t *image_tokens,
                                  size_t n_images, cwick_error *err) {
    if (!me) return CWICK_ERR_ARGUMENT;
    mo_images_clear(me);
    int64_t sum = 0;
    for (size_t i = 0; i < n_images; i++) {
        if (!image_tokens || image_tokens[i] <= 0 ||
            sum > 64 * MO_MAX_IMAGES - image_tokens[i]) {
            cwick_error_set(err, CWICK_ERR_ARGUMENT, "bad image token span");
            return CWICK_ERR_ARGUMENT;
        }
        sum += image_tokens[i];
    }
    if (sum != n_tokens || !embeds || n_tokens <= 0) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT,
                        "image token spans do not match embeddings");
        return CWICK_ERR_ARGUMENT;
    }
    size_t n = (size_t)n_tokens * (size_t)me->m.c.H;
    me->img_embeds = (float *)cwick_xmalloc(n * sizeof(float));
    memcpy(me->img_embeds, embeds, n * sizeof(float));
    me->img_tokens = n_tokens;
    me->img_owned = true;
    me->m.img_embeds = me->img_embeds;
    me->m.img_tokens = n_tokens;
    if (cwick_memory_noswap())
        me->img_locked = cwick_mem_lock_range(me->img_embeds,
                                              n * sizeof(float),
                                              "MiniMind image embeddings");
    return CWICK_OK;
}

int mo_engine_vision_embed(mo_engine *me, const uint8_t *data, size_t len,
                           float **embeds, int64_t *n_tokens, int64_t *rows,
                           int64_t *cols, cwick_error *err) {
    if (!me || !me->opened) {
        cwick_error_set(err, CWICK_ERR_STATE, "MiniMind engine is not open");
        return -1;
    }
    return mo_vision_embed(&me->m, data, len, embeds, n_tokens, rows, cols, err);
}

cwick_status mo_engine_prefill_logits(mo_engine *me, const uint32_t *ids,
                                      int64_t n, int64_t pos0, float *logits,
                                      cwick_error *err) {
    if (!me || !me->opened) return CWICK_ERR_STATE;
    int32_t *buf = (int32_t *)cwick_xmalloc((size_t)(n > 0 ? n : 1) * sizeof(int32_t));
    for (int64_t i = 0; i < n; i++) buf[i] = (int32_t)ids[i];
    int64_t done = 0;
    while (done < n) {
        int take = (int)(n - done > MO_CHUNK ? MO_CHUNK : n - done);
        if (mo_model_forward(&me->m, buf + done, take, pos0 + done,
                             me->logits, err) != 0) {
            free(buf);
            return CWICK_ERR_STATE;
        }
        done += take;
    }
    if (n == 0) {
        int32_t pad = (int32_t)(me->ctx.spec && me->ctx.spec->pad_token_id >= 0
                                    ? me->ctx.spec->pad_token_id : 2);
        if (mo_model_forward(&me->m, &pad, 1, pos0, me->logits, err) != 0) {
            free(buf);
            return CWICK_ERR_STATE;
        }
    }
    if (logits) memcpy(logits, me->logits, (size_t)me->m.c.vocab * sizeof(float));
    me->pos = pos0 + (n > 0 ? n : 1);
    free(buf);
    return CWICK_OK;
}

/* Inject the trained close marker and push it through the model, so the next
 * sampled token is the first token of the answer. Returns 0 on success, 1 when
 * the budget is exhausted or the sink stopped, -1 on a forward failure. */
static int mo_force_close(mo_engine *me, cwick_sampler *smp, uint32_t *tokens,
                          int64_t collected, int64_t *gen, int64_t max_new,
                          cwick_token_sink sink, void *user, bool *sink_stopped,
                          int64_t *decode_steps, int32_t *ids, int64_t close_id,
                          cwick_error *err) {
    if (*gen >= max_new) return 1;
    uint32_t ct = (uint32_t)close_id;
    tokens[collected + (*gen)++] = ct;
    cwick_sampler_accept(smp, ct);
    if (sink && !sink(user, ct, *gen - 1)) { *sink_stopped = true; return 1; }
    if (*gen >= max_new) return 1;
    if (me->pos + 1 > me->capacity) return 1;
    ids[0] = (int32_t)ct;
    double t0 = mo_now_ms();
    if (mo_model_forward(&me->m, ids, 1, me->pos, me->logits, err) != 0)
        return -1;
    cwick_metrics_observe_decode_step((mo_now_ms() - t0) / 1000.0);
    me->pos++;
    (*decode_steps)++;
    return 0;
}

cwick_status mo_engine_generate(mo_engine *me, const uint32_t *prompt,
                                int64_t prompt_len, int64_t max_new,
                                bool keep_prompt, cwick_token_sink sink,
                                void *user, cwick_gen_result *result,
                                cwick_error *err) {
    cwick_error_clear(err);
    if (!me || !me->opened) {
        cwick_error_set(err, CWICK_ERR_STATE, "MiniMind engine is not open");
        return CWICK_ERR_STATE;
    }
    const struct mo_ctx *cx = &me->ctx;
    const cwick_model_spec *spec = cx ? cx->spec : NULL;
    const char *tag = (cx && cx->tag) ? cx->tag : "gen";
    const int64_t V = me->m.c.vocab;

    {
        const int64_t want = max_new;
        cwick_status wst = cwick_gen_window(me->pos, prompt_len, &max_new,
                                            me->capacity, err);
        if (wst != CWICK_OK) return wst;
        if (max_new != want)
            CWICK_INFO(tag, "max_tokens %lld clamped to %lld: prompt %lld at "
                       "position %lld leaves %lld of %lld positions",
                       (long long)want, (long long)max_new,
                       (long long)prompt_len, (long long)me->pos,
                       (long long)max_new, (long long)me->capacity);
    }
    me->m.img_used = 0;
    me->next_checkpoint = me->checkpoint_block > 0 ? me->checkpoint_block : 0;

    int32_t *ids = (int32_t *)cwick_xmalloc(
        (size_t)(prompt_len > 1 ? prompt_len : 1) * sizeof(int32_t));
    for (int64_t i = 0; i < prompt_len; i++) ids[i] = (int32_t)prompt[i];

    double prefill_ms = 0.0;
    int64_t done = 0;
    mm_prefill_progress_begin(prompt_len, me->m.c.L);
    while (done < prompt_len) {
        if (mo_stopped(cx)) {
            mm_prefill_progress_end();
            free(ids);
            cwick_error_set(err, CWICK_ERR_STATE, "interrupted during prefill");
            return CWICK_ERR_STATE;
        }
        int n = (int)(prompt_len - done);
        if (n > MO_CHUNK) n = MO_CHUNK;
        double t0 = mo_now_ms();
        if (mo_model_forward(&me->m, ids + done, n, me->pos, me->logits, err) != 0) {
            mm_prefill_progress_end();
            free(ids);
            return CWICK_ERR_STATE;
        }
        prefill_ms += mo_now_ms() - t0;
        me->pos += n;
        done += n;
        mm_prefill_progress_done(done);
        if (me->on_prefill_checkpoint && me->checkpoint_block > 0 &&
            me->pos >= me->next_checkpoint) {
            me->on_prefill_checkpoint(me->on_prefill_checkpoint_user, me->pos);
            me->next_checkpoint = me->pos + me->checkpoint_block;
        }
    }
    if (prompt_len == 0) {
        ids[0] = (int32_t)(spec && spec->pad_token_id >= 0 ? spec->pad_token_id : 2);
        double t0 = mo_now_ms();
        if (mo_model_forward(&me->m, ids, 1, me->pos, me->logits, err) != 0) {
            mm_prefill_progress_end();
            free(ids);
            return CWICK_ERR_STATE;
        }
        prefill_ms += mo_now_ms() - t0;
        me->pos += 1;
    }
    mm_prefill_progress_end();
    if (me->m.img_tokens > 0 && me->m.img_used != me->m.img_tokens) {
        free(ids);
        cwick_error_set(err, CWICK_ERR_ARGUMENT,
                        "image placeholders consumed %lld of %lld vectors",
                        (long long)me->m.img_used, (long long)me->m.img_tokens);
        return CWICK_ERR_ARGUMENT;
    }
    if (me->on_prefill_done) me->on_prefill_done(me->on_prefill_done_user, me->pos);

    int64_t collected = keep_prompt ? prompt_len : 0;
    uint32_t *tokens = (uint32_t *)cwick_xmalloc(
        (size_t)(collected + max_new + 8) * sizeof(uint32_t));
    if (keep_prompt && prompt_len > 0)
        memcpy(tokens, prompt, (size_t)prompt_len * sizeof(uint32_t));

    int64_t gen = 0, decode_steps = 0;
    bool hit_eos = false, interrupted = false, sink_stopped = false;
    bool loop_stopped = false;

    cwick_sampler smp;
    uint64_t seed = 0;
    const char *seed_env = getenv("CWICK_SEED");
    if (seed_env && *seed_env) seed = strtoull(seed_env, NULL, 0);
    cwick_sampler_init(&smp, &me->smp, V, seed);
    if (smp.counts)
        for (int64_t i = 0; i < prompt_len; i++) cwick_sampler_prime(&smp, prompt[i]);

    int64_t think_budget = cx ? cx->think_budget : -1;
    int64_t think_open_id = cx ? cx->think_open_id : -1;
    int64_t think_close_id = cx ? cx->think_close_id : -1;
    bool think_open = cx ? cx->think_open_at_start : false;
    bool think_closed = cx ? cx->think_closed_at_start : false;
    bool think_forced = false;
    if (think_budget > 120) {
        /* A 0.1B model thinks itself into an EOS long before a 32K ceiling,
         * and when it does the answer is empty. 120 measured tokens leaves
         * enough room for the closing marker plus a complete caption. */
        CWICK_INFO(tag, "thinking ceiling %lld clamped to 120 for MiniMind-O",
                   (long long)think_budget);
        think_budget = 120;
    }
    if (think_close_id >= 0 && think_budget == 0 && think_open && !think_closed) {
        int rc = mo_force_close(me, &smp, tokens, collected, &gen, max_new, sink,
                                user, &sink_stopped, &decode_steps, ids,
                                think_close_id, err);
        if (rc < 0) { cwick_sampler_free(&smp); free(tokens); free(ids); return CWICK_ERR_STATE; }
        think_closed = true;
        think_forced = true;
    }

    double decode_t0 = mo_now_ms();
    double last_log = decode_t0;
    for (int64_t k = 0; k < max_new; k++) {
        if (mo_stopped(cx)) { interrupted = true; break; }
        if (think_open && !think_closed && think_budget >= 0 && gen >= think_budget &&
            think_close_id >= 0) {
            CWICK_INFO(tag, "thinking budget: %lld tokens reached — closing the "
                       "block so the turn answers", (long long)think_budget);
            int rc = mo_force_close(me, &smp, tokens, collected, &gen, max_new,
                                    sink, user, &sink_stopped, &decode_steps,
                                    ids, think_close_id, err);
            if (rc < 0) { cwick_sampler_free(&smp); free(tokens); free(ids); return CWICK_ERR_STATE; }
            think_closed = true;
            think_forced = true;
            if (sink_stopped || gen >= max_new) break;
            continue;
        }
        uint32_t next = cwick_sampler_pick(&smp, me->logits, V);
        if (spec && mo_is_eos(spec, next)) {
            if (think_open && !think_closed && think_close_id >= 0) {
                CWICK_INFO(tag, "model ended the turn inside  thinking — forcing "
                           "</think> and continuing so the answer is not empty");
                int rc = mo_force_close(me, &smp, tokens, collected, &gen,
                                        max_new, sink, user, &sink_stopped,
                                        &decode_steps, ids, think_close_id, err);
                if (rc < 0) { cwick_sampler_free(&smp); free(tokens); free(ids); return CWICK_ERR_STATE; }
                think_closed = true;
                think_forced = true;
                if (sink_stopped || gen >= max_new) break;
                continue;
            }
            hit_eos = true;
            break;
        }
        tokens[collected + gen++] = next;
        cwick_sampler_accept(&smp, next);
        if ((int64_t)next == think_open_id) think_open = true;
        if ((int64_t)next == think_close_id) think_closed = true;
        int lp = 0;
        int64_t lr = 0;
        if (cwick_sampler_looped(&smp, &lp, &lr)) {
            gen--;
            CWICK_INFO(tag, "loop guard: period-%d block repeated %lld times — "
                       "stopping after %lld generated", lp,
                       (long long)(lr / (lp > 0 ? lp : 1) + 1), (long long)gen);
            loop_stopped = true;
            break;
        }
        if (sink && !sink(user, next, gen - 1)) { sink_stopped = true; break; }
        if (k + 1 >= max_new) break;
        if (me->pos + 1 > me->capacity) break;
        ids[0] = (int32_t)next;
        double step_t0 = mo_now_ms();
        if (mo_model_forward(&me->m, ids, 1, me->pos, me->logits, err) != 0) {
            cwick_sampler_free(&smp);
            free(tokens); free(ids);
            return CWICK_ERR_STATE;
        }
        cwick_metrics_observe_decode_step((mo_now_ms() - step_t0) / 1000.0);
        me->pos++;
        decode_steps++;
        if ((decode_steps % 16) == 0) {
            double now = mo_now_ms();
            double dt = (now - last_log) / 1000.0;
            last_log = now;
            CWICK_INFO(tag, "decode(%s) step=%lld phase=%s %.2f tok/s",
                       mo_phase(cx), (long long)decode_steps, mo_phase(cx),
                       dt > 0.0 ? 16.0 / dt : 0.0);
        }
    }
    double decode_ms = mo_now_ms() - decode_t0;
    {
        double tps = decode_ms > 0.0 ? (double)decode_steps * 1000.0 / decode_ms : 0.0;
        CWICK_INFO(tag, "decode(%s) done: %lld tokens in %.0f ms (%.2f tok/s), "
                   "prefill %.0f ms (%.2f tok/s) — %lld generated",
                   mo_phase(cx), (long long)decode_steps, decode_ms, tps,
                   prefill_ms,
                   prefill_ms > 0.0 ? (double)prompt_len * 1000.0 / prefill_ms : 0.0,
                   (long long)gen);
    }
    cwick_prof_report(tag, decode_ms);

    result->stop_reason_length =
        !hit_eos && !interrupted && !sink_stopped && !loop_stopped && gen == max_new;
    result->prefill_ms = prefill_ms;
    result->decode_ms = decode_ms;
    result->decode_steps = decode_steps;
    result->interrupted = interrupted;
    result->sink_stopped = sink_stopped;
    result->loop_stopped = loop_stopped;
    result->think_budget_hit = think_forced;
    result->think_budget_applied = think_budget;
    if (decode_steps > 0) cwick_metrics_add_decode_steps(decode_steps);
    if (gen > 0) cwick_metrics_add_generation_tokens(gen);
    me->ctx.decode_phase = NULL;
    result->tokens = tokens;
    result->n_tokens = collected + gen;
    cwick_sampler_free(&smp);
    free(ids);
    if (interrupted) {
        cwick_error_set(err, CWICK_ERR_STATE, "interrupted");
        return CWICK_ERR_STATE;
    }
    return CWICK_OK;
}

/* wemm_engine.c -- sampler/stop/thinking generation over the WeMM text model. */
#include "wemm_engine.h"

#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>

#include "log.h"
#include "mem.h"
#include "metrics.h"
#include "mm.h"
#include "sample.h"
#include "util.h"

static double wemm_now_ms(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (double)tv.tv_sec * 1e3 + (double)tv.tv_usec / 1e3;
}

static bool wemm_stopped(const struct wemm_ctx *cx) {
    return (cx->stop && *cx->stop) ||
           (cx->abort_poll && cx->abort_poll(cx->abort_poll_user));
}

static bool wemm_is_eos(const cwick_model_spec *spec, uint32_t tok) {
    if (!spec) return false;
    for (int i = 0; i < spec->n_eos; i++)
        if ((int64_t)tok == spec->eos_ids[i]) return true;
    return (int64_t)tok == spec->eos_token_id;
}

static uint64_t wemm_seed(void) {
    static uint64_t seed;
    static bool read;
    if (!read) {
        read = true;
        const char *e = getenv("CWICK_SEED");
        if (e && *e) seed = strtoull(e, NULL, 0);
    }
    return seed;
}

int wemm_engine_open(wemm_engine *we, const char *root, int64_t capacity,
                     cwick_error *err) {
    memset(we, 0, sizeof(*we));
    if (capacity <= 0) capacity = 4096;
    if (capacity > INT_MAX) capacity = INT_MAX;
    if (wemm_model_open(&we->m, root, (int)capacity, err) != 0) return -1;
    we->capacity = we->m.cfg.max_seq_len;
    we->logits = cwick_xmalloc((size_t)we->m.cfg.vocab_size * sizeof(float));
    we->pos = 0;
    we->opened = 1;
    cwick_sampler_cfg_default(&we->smp);
    cwick_sampler_cfg_from_checkpoint(root, &we->smp);
    we->ctx.think_budget = -1;
    we->ctx.think_open_id = -1;
    we->ctx.think_close_id = -1;
    return 0;
}

void wemm_engine_close(wemm_engine *we) {
    if (!we || !we->opened) return;
    free(we->logits);
    we->logits = NULL;
    wemm_model_close(&we->m);
    we->opened = 0;
}

static size_t wemm_reset_kv_bytes(const wemm_config *c);
static size_t wemm_reset_conv_bytes(const wemm_config *c);
static size_t wemm_reset_ssm_bytes(const wemm_config *c);

void wemm_engine_reset(wemm_engine *we) {
    if (!we || !we->opened) return;
    const wemm_config *c = &we->m.cfg;
    we->pos = 0;
    we->rope_pos = 0;
    for (int l = 0; l < c->n_layers; l++) {
        if (we->m.kcache[l])
            memset(we->m.kcache[l], 0, wemm_reset_kv_bytes(c));
        if (we->m.vcache[l])
            memset(we->m.vcache[l], 0, wemm_reset_kv_bytes(c));
        if (we->m.conv_state[l])
            memset(we->m.conv_state[l], 0, wemm_reset_conv_bytes(c));
        if (we->m.ssm_state[l])
            memset(we->m.ssm_state[l], 0, wemm_reset_ssm_bytes(c));
    }
}

/* State-size helpers are private to wemm_model.c; reset uses the public cache
 * total only for logging, so these local formulas deliberately mirror the
 * config geometry rather than exposing private allocation functions. */
static size_t wemm_reset_kv_bytes(const wemm_config *c) {
    return (size_t)c->max_seq_len * c->n_kv_heads * c->head_dim * sizeof(float);
}

static size_t wemm_reset_conv_bytes(const wemm_config *c) {
    int kd = c->lin_k_heads * c->lin_k_dim;
    int vd = c->lin_v_heads * c->lin_v_dim;
    return (size_t)(c->conv_kernel - 1) * (2 * kd + vd) * sizeof(float);
}

static size_t wemm_reset_ssm_bytes(const wemm_config *c) {
    return (size_t)c->lin_v_heads * c->lin_k_dim * c->lin_v_dim * sizeof(float);
}

static int wemm_decode_forward(wemm_engine *we, int32_t id, cwick_error *err) {
    int64_t p = we->rope_pos;
    wemm_position_grid grid = {&p, &p, &p};
    return wemm_model_forward_grid(&we->m, &id, 1, we->pos, &grid,
                                   we->logits, err);
}

static cwick_status wemm_engine_generate_impl(wemm_engine *we,
                                  const uint32_t *prompt,
                                  int64_t prompt_len, int64_t max_new,
                                  bool keep_prompt,
                                  const wemm_position_grid *grid,
                                  const wemm_embedding_span *spans,
                                  int n_spans, cwick_token_sink sink,
                                  void *user, cwick_gen_result *result,
                                  cwick_error *err) {
    cwick_error_clear(err);
    if (result) memset(result, 0, sizeof(*result));
    if (!we || !we->opened) {
        cwick_error_set(err, CWICK_ERR_STATE, "wemm engine is not open");
        return CWICK_ERR_STATE;
    }
    if (!result || prompt_len < 0 || max_new < 0 || (prompt_len && !prompt)) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT, "invalid WeMM generation arguments");
        return CWICK_ERR_ARGUMENT;
    }
    const struct wemm_ctx *cx = &we->ctx;
    const cwick_model_spec *spec = cx->spec;
    const char *tag = cx->tag ? cx->tag : "gen";
    const wemm_config *c = &we->m.cfg;
    int64_t wanted = max_new;
    cwick_status st = cwick_gen_window(we->pos, prompt_len, &max_new,
                                       we->capacity, err);
    if (st != CWICK_OK) return st;
    if (max_new != wanted)
        CWICK_INFO(tag, "max_tokens %lld clamped to %lld by %lld-position context",
                   (long long)wanted, (long long)max_new,
                   (long long)we->capacity);

    int32_t *ids = cwick_xmalloc((size_t)(prompt_len > 0 ? prompt_len : 1) *
                                 sizeof(int32_t));
    for (int64_t i = 0; i < prompt_len; i++) ids[i] = (int32_t)prompt[i];
    uint32_t *tokens = NULL;
    cwick_sampler smp;
    bool sampler_ready = false;
    double prefill_ms = 0.0, decode_ms = 0.0;
    int64_t decode_steps = 0, gen = 0;
    bool hit_eos = false, interrupted = false, sink_stopped = false;
    bool loop_stopped = false, think_budget_hit = false;
    int64_t think_budget = cx->think_budget;

    we->ctx.decode_phase = NULL;
    we->next_checkpoint = we->checkpoint_block > 0 ? we->checkpoint_block : 0;
    mm_prefill_progress_begin(prompt_len, c->n_layers);
    int64_t done = 0;
    if (grid || n_spans) {
        if (wemm_stopped(cx)) interrupted = true;
        if (!interrupted) {
            double t0 = wemm_now_ms();
            if (wemm_model_forward_media(&we->m, ids, (int)prompt_len, we->pos,
                                         grid, spans, n_spans, we->logits,
                                         err) != 0) {
                mm_prefill_progress_end();
                free(ids);
                return CWICK_ERR_STATE;
            }
            prefill_ms += wemm_now_ms() - t0;
            we->pos += prompt_len;
            done = prompt_len;
            mm_prefill_progress_done(done);
        }
    } else while (done < prompt_len) {
        if (wemm_stopped(cx)) { interrupted = true; break; }
        int n = (int)(prompt_len - done);
        int limit = wemm_model_chunk(&we->m);
        if (n > limit) n = limit;
        double t0 = wemm_now_ms();
        if (wemm_model_forward(&we->m, ids + done, n, we->pos, we->logits,
                               err) != 0) {
            mm_prefill_progress_end();
            free(ids);
            return CWICK_ERR_STATE;
        }
        prefill_ms += wemm_now_ms() - t0;
        we->pos += n;
        done += n;
        mm_prefill_progress_done(done);
        if (we->on_prefill_checkpoint && we->checkpoint_block > 0 &&
            we->pos >= we->next_checkpoint) {
            we->on_prefill_checkpoint(we->on_prefill_checkpoint_user, we->pos);
            we->next_checkpoint = we->pos + we->checkpoint_block;
        }
    }
    if (interrupted) {
        mm_prefill_progress_end();
        free(ids);
        cwick_error_set(err, CWICK_ERR_STATE, "interrupted during WeMM prefill");
        return CWICK_ERR_STATE;
    }
    if (prompt_len == 0) {
        ids[0] = 0;
        double t0 = wemm_now_ms();
        if (wemm_model_forward(&we->m, ids, 1, we->pos, we->logits, err) != 0) {
            mm_prefill_progress_end();
            free(ids);
            return CWICK_ERR_STATE;
        }
        prefill_ms += wemm_now_ms() - t0;
        we->pos++;
    }
    we->rope_pos = we->pos;
    if (grid) {
        int64_t peak = 0;
        for (int64_t i = 0; i < prompt_len; i++) {
            if (grid->temporal && grid->temporal[i] > peak) peak = grid->temporal[i];
            if (grid->height && grid->height[i] > peak) peak = grid->height[i];
            if (grid->width && grid->width[i] > peak) peak = grid->width[i];
        }
        we->rope_pos = peak + 1;
    }
    mm_prefill_progress_end();
    if (we->on_prefill_done) we->on_prefill_done(we->on_prefill_done_user, we->pos);
    if (getenv("CWICK_WEMM_DUMP_MEDIA")) {
        FILE *dump = fopen("/tmp/wemm-c-media-logits.txt", "w");
        if (dump) {
            int top[20];
            for (int k = 0; k < 20; k++) {
                top[k] = 0;
                for (int v = 1; v < c->vocab_size; v++) {
                    int seen = 0;
                    for (int j = 0; j < k; j++) if (top[j] == v) seen = 1;
                    if (!seen && we->logits[v] > we->logits[top[k]]) top[k] = v;
                }
                fprintf(dump, "%d %.9g\n", top[k], we->logits[top[k]]);
            }
            fclose(dump);
        }
    }

    int64_t collected = keep_prompt ? prompt_len : 0;
    tokens = cwick_xmalloc((size_t)(collected + max_new + 1) * sizeof(uint32_t));
    if (keep_prompt && prompt_len)
        memcpy(tokens, prompt, (size_t)prompt_len * sizeof(uint32_t));
    if (think_budget >= max_new) {
        int64_t room = max_new - CWICK_THINK_RESERVE;
        if (room < 0) room = max_new / 2;
        if (cx->verbose)
            CWICK_VERB(tag, "thinking budget %lld clamped to %lld",
                       (long long)think_budget, (long long)room);
        think_budget = room;
    }
    bool think_open = cx->think_open_at_start;
    bool think_closed = cx->think_closed_at_start;
    cwick_sampler_init(&smp, &we->smp, c->vocab_size, wemm_seed());
    sampler_ready = true;
    if (smp.counts)
        for (int64_t i = 0; i < prompt_len; i++)
            cwick_sampler_prime(&smp, prompt[i]);

    double decode_start = wemm_now_ms();
    int64_t steps_accounted = 0, gen_accounted = 0;
    for (int64_t k = 0; k < max_new; k++) {
        if (wemm_stopped(cx)) { interrupted = true; break; }
        if (think_budget >= 0 && !think_closed &&
            cx->think_open_id >= 0 && cx->think_close_id >= 0) {
            cwick_think_action act = cwick_think_plan(gen, think_budget,
                                                       think_open, false);
            if (act != CWICK_THINK_NONE) {
                uint32_t inj[2];
                int ninj = 0;
                if (act == CWICK_THINK_OPEN_CLOSE)
                    inj[ninj++] = (uint32_t)cx->think_open_id;
                inj[ninj++] = (uint32_t)cx->think_close_id;
                bool aborted = false;
                for (int i = 0; i < ninj && gen < max_new; i++) {
                    uint32_t tok = inj[i];
                    tokens[collected + gen++] = tok;
                    cwick_sampler_accept(&smp, tok);
                    if ((int64_t)tok == cx->think_open_id) think_open = true;
                    if ((int64_t)tok == cx->think_close_id) think_closed = true;
                    if (sink && !sink(user, tok, gen - 1)) {
                        sink_stopped = true;
                        aborted = true;
                        break;
                    }
                    if (k + 1 < max_new) {
                        ids[0] = (int32_t)tok;
                        if (wemm_decode_forward(we, (int32_t)tok, err) != 0) {
                            st = CWICK_ERR_STATE;
                            goto fail;
                        }
                        we->pos++;
                        we->rope_pos++;
                        decode_steps++;
                    }
                }
                think_budget_hit = true;
                CWICK_INFO(tag, "thinking budget: %lld tokens reached — "
                           "wrote </think>", (long long)think_budget);
                if (aborted || gen >= max_new) break;
                continue;
            }
        }

        uint32_t next = cwick_sampler_pick(&smp, we->logits, c->vocab_size);
        if (wemm_is_eos(spec, next)) { hit_eos = true; break; }
        tokens[collected + gen++] = next;
        cwick_sampler_accept(&smp, next);
        if ((int64_t)next == cx->think_open_id) think_open = true;
        if ((int64_t)next == cx->think_close_id) think_closed = true;
        int period = 0;
        int64_t run = 0;
        if (cwick_sampler_looped(&smp, &period, &run)) {
            gen--;
            CWICK_INFO(tag, "loop guard: period-%d block repeated %lld times — "
                       "stopping after %lld generated", period,
                       (long long)(run / (period > 0 ? period : 1) + 1),
                       (long long)gen);
            loop_stopped = true;
            break;
        }
        if (sink && !sink(user, next, gen - 1)) {
            sink_stopped = true;
            break;
        }
        if (k + 1 >= max_new) break;

        double step0 = wemm_now_ms();
        ids[0] = (int32_t)next;
        if (wemm_decode_forward(we, (int32_t)next, err) != 0) {
            st = CWICK_ERR_STATE;
            goto fail;
        }
        we->pos++;
        we->rope_pos++;
        decode_steps++;
        double step_ms = wemm_now_ms() - step0;
        const char *phase = we->ctx.decode_phase ? we->ctx.decode_phase : "content";
        if (cx->verbose)
            CWICK_VERB(tag, "decode(%s) forward %lld/%lld %.0f ms (%.3f tok/s)",
                       phase, (long long)decode_steps,
                       (long long)(max_new > 0 ? max_new - 1 : 0), step_ms,
                       step_ms > 0 ? 1000.0 / step_ms : 0.0);
        cwick_metrics_observe_decode_step(step_ms / 1000.0);
        cwick_metrics_observe_iteration_tokens(1);
        if ((decode_steps & 15) == 0) {
            cwick_metrics_add_decode_steps(decode_steps - steps_accounted);
            steps_accounted = decode_steps;
            if (gen > gen_accounted) {
                cwick_metrics_add_generation_tokens(gen - gen_accounted);
                gen_accounted = gen;
            }
        }
    }
    decode_ms = wemm_now_ms() - decode_start;
    if (decode_steps > steps_accounted)
        cwick_metrics_add_decode_steps(decode_steps - steps_accounted);
    if (gen > gen_accounted)
        cwick_metrics_add_generation_tokens(gen - gen_accounted);

    result->tokens = tokens;
    result->n_tokens = collected + gen;
    result->stop_reason_length = !hit_eos && !interrupted && !sink_stopped &&
                                 !loop_stopped && gen == max_new;
    result->prefill_ms = prefill_ms;
    result->decode_ms = decode_ms;
    result->decode_steps = decode_steps;
    result->interrupted = interrupted;
    result->sink_stopped = sink_stopped;
    result->loop_stopped = loop_stopped;
    result->think_budget_hit = think_budget_hit;
    result->think_budget_applied = think_budget;
    CWICK_INFO(tag, "prompt=%lld gen=%lld finish=%s prefill=%.0fms/%.3f "
               "tok/s decode=%.0fms/%lld passes %.3f tok/s mem=%.2fGiB "
               "state=%.2fGiB", (long long)prompt_len, (long long)gen,
               interrupted ? "interrupted" : loop_stopped ? "loop" :
               (hit_eos || sink_stopped) ? "stop" : "length", prefill_ms,
               prefill_ms > 0 ? (double)(prompt_len ? prompt_len : 1) * 1000.0 /
                                    prefill_ms : 0.0,
               decode_ms, (long long)decode_steps,
               decode_ms > 0 ? (double)decode_steps * 1000.0 / decode_ms : 0.0,
               cwick_gib(cwick_process_footprint_bytes()),
               cwick_gib(wemm_cache_bytes(&we->m)));
    cwick_sampler_free(&smp);
    free(ids);
    if (interrupted) {
        cwick_error_set(err, CWICK_ERR_STATE, "WeMM generation interrupted");
        return CWICK_ERR_STATE;
    }
    return CWICK_OK;

fail:
    if (sampler_ready) cwick_sampler_free(&smp);
    free(tokens);
    free(ids);
    return st;
}

cwick_status wemm_engine_generate(wemm_engine *we, const uint32_t *prompt,
                                  int64_t prompt_len, int64_t max_new,
                                  bool keep_prompt, cwick_token_sink sink,
                                  void *user, cwick_gen_result *result,
                                  cwick_error *err) {
    return wemm_engine_generate_impl(we, prompt, prompt_len, max_new,
                                     keep_prompt, NULL, NULL, 0, sink, user,
                                     result, err);
}

cwick_status wemm_engine_generate_media(wemm_engine *we, const uint32_t *prompt,
                                        int64_t prompt_len, int64_t max_new,
                                        bool keep_prompt,
                                        const wemm_position_grid *grid,
                                        const wemm_embedding_span *spans,
                                        int n_spans, cwick_token_sink sink,
                                        void *user, cwick_gen_result *result,
                                        cwick_error *err) {
    return wemm_engine_generate_impl(we, prompt, prompt_len, max_new,
                                     keep_prompt, grid, spans, n_spans, sink,
                                     user, result, err);
}

int wemm_engine_prefill_logits_media(wemm_engine *we, const int32_t *ids,
                                     int n, const wemm_position_grid *grid,
                                     const wemm_embedding_span *spans,
                                     int n_spans, float *logits,
                                     cwick_error *err) {
    if (!we || !we->opened || !ids || n <= 0 || !logits) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT, "invalid WeMM media prefill");
        return -1;
    }
    if (we->pos + n > we->capacity) {
        cwick_error_set(err, CWICK_ERR_STATE, "WeMM context exhausted");
        return -1;
    }
    if (wemm_model_forward_media(&we->m, ids, n, we->pos, grid, spans,
                                 n_spans, logits, err) != 0)
        return -1;
    we->pos += n;
    return 0;
}

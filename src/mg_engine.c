/* mg_engine.c — Muse-Glimmer generation and media planning.
 *
 * The engine owns the expanded prompt's embedding map: an image or video
 * attachment contributes a token sequence (start marker, patch placeholders,
 * end marker) and one decoder-width row per patch placeholder. Prefill walks
 * the prompt and substitutes those rows at their recorded positions, so the
 * attention graph sees the vision features exactly where the text prompt says
 * they are.
 *
 * The checkpoint writes its own `to=ROLE` records, so the engine never inserts
 * a fixed thinking marker. Thinking off is budget 0, and the first decode step
 * emits the trained close record (`<|eom|><|start|>assistant to=user<|message|>`)
 * before the answer; the segmenter in server.c treats that leading record as
 * framing, so the answer still streams per token instead of arriving in one
 * final delta.
 */
#include "mg_engine.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>

#include "log.h"
#include "metrics.h"
#include "sample.h"
#include "util.h"
#include "wemm_decode.h"

static double mg_now_ms(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (double)tv.tv_sec * 1e3 + (double)tv.tv_usec / 1e3;
}

static bool mg_stopped(const struct mg_ctx *cx) {
    if (cx && cx->stop && *cx->stop) return true;
    if (cx && cx->abort_poll && cx->abort_poll(cx->abort_poll_user)) return true;
    return false;
}

static bool mg_is_eos(const cwick_model_spec *spec, uint32_t tok) {
    if (!spec) return false;
    if ((int64_t)tok == MG_TOK_EOS || (int64_t)tok == MG_TOK_EOT) return true;
    if ((int64_t)tok == spec->eos_token_id) return true;
    for (int i = 0; i < spec->n_eos; i++)
        if ((int64_t)tok == spec->eos_ids[i]) return true;
    return false;
}

/* 0=thinking, 1=content, 2=tools */
static int mg_phase_idx(const char *p) {
    if (!p || !*p) return 1;
    if (strcmp(p, "thinking") == 0) return 0;
    if (strcmp(p, "tools") == 0) return 2;
    return 1;
}

static uint64_t mg_runtime_bytes(const cwick_model_spec *s, int64_t cap) {
    (void)s;
    /* KV: every layer keeps n_kv * hd floats per position per K and V. The
     * sliding layers could ring-buffer, but the full-attention layers already
     * need the whole window, and a uniform layout keeps the prefix snapshot a
     * single contiguous blob. */
    uint64_t kv = (uint64_t)52 * 2u * 2u * 128u * (uint64_t)cap * 4u;
    uint64_t scratch = (uint64_t)MG_CHUNK * 6656u * 8u * 4u +
                       (uint64_t)MG_CHUNK * 19968u * 2u * 4u +
                       (uint64_t)MG_CHUNK * (uint64_t)cap * 4u;
    uint64_t rope = (uint64_t)cap * 64u * 2u * 4u;
    uint64_t logits = 202048u * 4u;
    return kv + scratch + rope + logits + (2u << 20);
}

int mg_engine_open(mg_engine *me, const char *root, int64_t capacity,
                   cwick_error *err) {
    memset(me, 0, sizeof(*me));
    if (mg_model_open(&me->m, root, capacity, err) != 0) return -1;
    me->capacity = me->m.cap;
    me->logits = (float *)cwick_xmalloc((size_t)me->m.V * sizeof(float));

    /* 80%-of-host budget, no compressor and no swap: wire the whole
     * checkpoint when it fits, otherwise leave the mapping demand-paged. */
    uint64_t weights = cwick_safetensors_total_bytes(&me->m.saf);
    uint64_t runtime = mg_runtime_bytes(NULL, me->capacity);
    cwick_mem_fit_model(weights, runtime, 0, &me->fit);
    uint64_t resident = cwick_safetensors_make_resident(&me->m.saf, NULL,
                                                        me->fit.wire);
    me->m.resident_bytes = resident;
    cwick_metrics_set_model_residency(me->fit.weight_bytes, resident,
                                      me->fit.target_bytes, me->fit.wire);
    mg_model_open_device(&me->m);
    mg_model_warm_device(&me->m);
    CWICK_INFO("mem", "Muse-Glimmer: %.2f GiB weights + %.2f GiB state, ceiling "
               "%.2f GiB (%.0f%% of %.2f GiB host) - %s %.2f GiB (%s)",
               cwick_gib(me->fit.weight_bytes), cwick_gib(runtime),
               cwick_gib(me->fit.target_bytes),
               me->fit.host_bytes && me->fit.target_bytes
                   ? (double)me->fit.target_bytes / (double)me->fit.host_bytes * 100.0
                   : 0.0,
               cwick_gib(me->fit.host_bytes),
               me->fit.wire ? "wire resident" : "stream from SSD",
               cwick_gib(resident),
               me->fit.wire ? "locked, no swap" : "lazy mapping");
    me->opened = true;
    return 0;
}

void mg_engine_close(mg_engine *me) {
    if (!me || !me->opened) return;
    for (int i = 0; i < me->nplan; i++) {
        free(me->plan[i].rows);
        free(me->plan[i].seq);
        free(me->plan[i].seq_row);
    }
    free(me->plan);
    me->plan = NULL;
    me->nplan = 0;
    free(me->close_ids);
    me->close_ids = NULL;
    free(me->logits);
    me->logits = NULL;
    mg_model_close(&me->m);
    me->opened = false;
}

void mg_engine_reset(mg_engine *me) {
    if (!me || !me->opened) return;
    mg_model_reset(&me->m);
    me->pos = 0;
}

static void mg_plan_clear(mg_engine *me) {
    for (int i = 0; i < me->nplan; i++) {
        free(me->plan[i].rows);
        free(me->plan[i].seq);
        free(me->plan[i].seq_row);
    }
    free(me->plan);
    me->plan = NULL;
    me->nplan = 0;
}

static int mg_plan_push(mg_engine *me, mg_plan_item item) {
    mg_plan_item *p = (mg_plan_item *)realloc(me->plan,
                                              (size_t)(me->nplan + 1) * sizeof(*p));
    if (!p) return -1;
    me->plan = p;
    me->plan[me->nplan++] = item;
    return 0;
}

cwick_status mg_engine_set_media(mg_engine *me, const cwick_tokenizer *tok,
                                 const mg_media_src *media, size_t n,
                                 int strength, int budget, cwick_error *err) {
    if (!me || !me->opened) return CWICK_ERR_STATE;
    mg_plan_clear(me);
    (void)strength;   /* the renderer already wrote it into the system block */
    me->budget = budget;
    me->thinking_open = true;
    free(me->close_ids);
    me->close_ids = NULL;
    me->close_n = 0;
    if (tok) {
        cwick_error e;
        cwick_error_clear(&e);
        uint32_t *ids = NULL;
        int64_t nn = 0;
        if (cwick_tokenizer_encode(tok, "<|eom|><|start|>assistant to=user<|message|>",
                                   &ids, &nn, &e) == CWICK_OK && ids && nn > 0) {
            me->close_ids = ids;
            me->close_n = (int)nn;
        } else {
            free(ids);
        }
    }
    const char *tag = (me->ctx.tag && *me->ctx.tag) ? me->ctx.tag : "muse";
    for (size_t i = 0; i < n; i++) {
        size_t blen = 0;
        uint8_t *bytes = (uint8_t *)cwick_b64_decode(media[i].b64,
                                                     strlen(media[i].b64), &blen);
        if (!bytes) {
            cwick_error_set(err, CWICK_ERR_ARGUMENT,
                            "Muse-Glimmer: attachment %zu is not base64", i);
            return CWICK_ERR_ARGUMENT;
        }
        mg_plan_item item;
        memset(&item, 0, sizeof(item));
        item.kind = media[i].kind;
        item.prompt_start = -1;
        if (media[i].kind == MG_MEDIA_IMAGE) {
            int64_t rows = 0, gh = 0, gw = 0;
            double t0 = mg_now_ms();
            if (mg_vision_embed(&me->m, bytes, blen, &item.rows, &rows,
                                &gh, &gw, err) != 0) {
                free(bytes);
                return CWICK_ERR_STATE;
            }
            free(bytes);
            item.n_rows = rows;
            item.seq_len = rows + 2;
            item.seq = (uint32_t *)cwick_xmalloc((size_t)item.seq_len * sizeof(uint32_t));
            item.seq_row = (int32_t *)cwick_xmalloc((size_t)item.seq_len * sizeof(int32_t));
            item.seq[0] = MG_TOK_IMAGE_START;
            item.seq_row[0] = -1;
            for (int64_t r = 0; r < rows; r++) {
                item.seq[1 + r] = MG_TOK_PATCH;
                item.seq_row[1 + r] = (int32_t)r;
            }
            item.seq[rows + 1] = MG_TOK_IMAGE_END;
            item.seq_row[rows + 1] = -1;
            CWICK_INFO(tag, "vision: image %zu -> %lld tokens (%lldx%lld merged "
                       "grid) in %.1f ms", i, (long long)rows, (long long)gh,
                       (long long)gw, mg_now_ms() - t0);
        } else {
            wemm_decoded_video vid;
            memset(&vid, 0, sizeof(vid));
            if (wemm_decode_video_scaled(bytes, blen, &vid, 448, 32, err) != 0) {
                free(bytes);
                return CWICK_ERR_STATE;
            }
            free(bytes);
            int nf = vid.frame_count;
            if (nf < 2) {
                wemm_decoded_video_free(&vid);
                cwick_error_set(err, CWICK_ERR_ARGUMENT,
                                "Muse-Glimmer: video decoded %d frame(s)", nf);
                return CWICK_ERR_ARGUMENT;
            }
            /* Bound the tower's working set: 32 frames (16 temporal groups)
             * keeps the widest activation buffer under 2 GiB. */
            const int maxf = 32;
            int *pick = (int *)cwick_xmalloc((size_t)nf * sizeof(int));
            int np = 0;
            if (nf > maxf) {
                for (int k = 0; k < maxf; k++)
                    pick[np++] = (int)((int64_t)k * (nf - 1) / (maxf - 1));
            } else {
                for (int k = 0; k < nf; k++) pick[np++] = k;
            }
            if (np & 1) np--;
            int64_t fsz = (size_t)vid.frames[0].width * (size_t)vid.frames[0].height * 3u;
            uint8_t *stack = (uint8_t *)cwick_xmalloc((size_t)np * (size_t)fsz);
            for (int k = 0; k < np; k++)
                memcpy(stack + (size_t)k * (size_t)fsz, vid.frames[pick[k]].rgb,
                       (size_t)fsz);
            double t0 = mg_now_ms();
            int64_t groups = 0, gh = 0, gw = 0;
            double *times = (double *)cwick_xmalloc((size_t)np * sizeof(double));
            for (int k = 0; k < np; k++) times[k] = vid.frames[pick[k]].time_sec;
            int rc = mg_vision_embed_video(&me->m, stack, np,
                                           vid.frames[0].height,
                                           vid.frames[0].width, &item.rows,
                                           &groups, &gh, &gw, err);
            free(stack);
            free(pick);
            wemm_decoded_video_free(&vid);
            if (rc != 0) {
                free(times);
                return CWICK_ERR_STATE;
            }
            int64_t per = gh * gw;
            item.n_rows = groups * per;
            /* <|vid_start|> (Time: X.Xs <|video|>*per [<|vid_frame_separator|>])* <|vid_end|> */
            int64_t cap = 1 + groups * (per + 16) + 1;
            item.seq = (uint32_t *)cwick_xmalloc((size_t)cap * sizeof(uint32_t));
            item.seq_row = (int32_t *)cwick_xmalloc((size_t)cap * sizeof(int32_t));
            int64_t sp = 0, rr = 0;
            item.seq[sp] = MG_TOK_VID_START;
            item.seq_row[sp++] = -1;
            for (int64_t g = 0; g < groups; g++) {
                /* The reference marks each temporal group with the first
                 * frame's timestamp. */
                double ts = times[(size_t)(g * 2) < (size_t)np
                                      ? (size_t)(g * 2) : (size_t)(np - 1)];
                char tb[64];
                snprintf(tb, sizeof(tb), "Time: %.1fs", ts);
                uint32_t *tids = NULL;
                int64_t tn = 0;
                cwick_error e;
                cwick_error_clear(&e);
                if (cwick_tokenizer_encode(tok, tb, &tids, &tn, &e) != CWICK_OK) {
                    free(tids);
                    free(times);
                    cwick_error_set(err, CWICK_ERR_STATE,
                                    "Muse-Glimmer: cannot encode video timestamp");
                    return CWICK_ERR_STATE;
                }
                if (sp + tn + per + 1 > cap) {
                    free(tids);
                    free(times);
                    cwick_error_set(err, CWICK_ERR_STATE,
                                    "Muse-Glimmer: video sequence overflow");
                    return CWICK_ERR_STATE;
                }
                for (int64_t z = 0; z < tn; z++) {
                    item.seq[sp] = tids[z];
                    item.seq_row[sp++] = -1;
                }
                free(tids);
                for (int64_t z = 0; z < per; z++) {
                    item.seq[sp] = MG_TOK_VIDEO;
                    item.seq_row[sp++] = (int32_t)(rr++);
                }
                int last = g + 1 == groups;
                item.seq[sp] = last ? MG_TOK_VID_END : MG_TOK_VID_SEP;
                item.seq_row[sp++] = -1;
            }
            item.seq_len = sp;
            free(times);
            CWICK_INFO(tag, "vision: video %zu -> %lld frames, %lld groups, "
                       "%lld tokens (%lldx%lld per group) in %.1f ms", i,
                       (long long)np, (long long)groups, (long long)item.n_rows,
                       (long long)gh, (long long)gw, mg_now_ms() - t0);
        }
        if (mg_plan_push(me, item) != 0) {
            free(item.rows); free(item.seq); free(item.seq_row);
            cwick_error_set(err, CWICK_ERR_MEMORY, "Muse-Glimmer: media plan allocation failed");
            return CWICK_ERR_MEMORY;
        }
    }
    return CWICK_OK;
}

cwick_status mg_engine_expand(mg_engine *me, const uint32_t *ids, int64_t n,
                              uint32_t **out, int64_t *n_out,
                              cwick_error *err) {
    if (!me) return CWICK_ERR_STATE;
    int64_t need = n;
    for (int i = 0; i < me->nplan; i++) need += me->plan[i].seq_len;
    uint32_t *o = (uint32_t *)cwick_xmalloc((size_t)(need + 1) * sizeof(uint32_t));
    int64_t on = 0, item = 0;
    for (int64_t i = 0; i < n; i++) {
        if ((ids[i] == MG_TOK_IMAGE || ids[i] == MG_TOK_VIDEO) && item < me->nplan) {
            mg_plan_item *it = &me->plan[item];
            int want = ids[i] == MG_TOK_IMAGE ? MG_MEDIA_IMAGE : MG_MEDIA_VIDEO;
            if (it->kind != want) {
                free(o);
                cwick_error_set(err, CWICK_ERR_ARGUMENT,
                                "Muse-Glimmer: attachment order does not match placeholders");
                return CWICK_ERR_ARGUMENT;
            }
            it->prompt_start = on;
            memcpy(o + on, it->seq, (size_t)it->seq_len * sizeof(uint32_t));
            on += it->seq_len;
            item++;
        } else {
            o[on++] = ids[i];
        }
    }
    if (item != me->nplan) {
        free(o);
        cwick_error_set(err, CWICK_ERR_ARGUMENT,
                        "Muse-Glimmer: %d attachment(s) but %d placeholder(s)",
                        me->nplan, (int)item);
        return CWICK_ERR_ARGUMENT;
    }
    *out = o;
    *n_out = on;
    return CWICK_OK;
}

/* Row for an absolute prompt position, or NULL. */
static const float *mg_media_row(const mg_engine *me, int64_t pos) {
    for (int i = 0; i < me->nplan; i++) {
        const mg_plan_item *it = &me->plan[i];
        if (it->prompt_start < 0) continue;
        if (pos < it->prompt_start || pos >= it->prompt_start + it->seq_len)
            continue;
        int32_t r = it->seq_row[pos - it->prompt_start];
        if (r < 0) return NULL;
        return it->rows + (size_t)r * (size_t)me->m.H;
    }
    return NULL;
}

static void mg_prefill_progress(mg_engine *me, int64_t done, int64_t total,
                                const char *tag) {
    double el = mg_now_ms() - me->prog_t0;
    double rate = el > 0 ? (double)done / (el / 1000.0) : 0.0;
    CWICK_INFO(tag, "prefill: %lld/%lld tokens (%.1f s, %.2f tok/s)",
               (long long)done, (long long)total, el / 1000.0, rate);
}

cwick_status mg_engine_prefill(mg_engine *me, const uint32_t *ids, int64_t n,
                               cwick_error *err) {
    if (!me || !me->opened) {
        cwick_error_set(err, CWICK_ERR_STATE, "Muse-Glimmer engine is not open");
        return CWICK_ERR_STATE;
    }
    if (n <= 0) return CWICK_OK;
    const char *tag = (me->ctx.tag && *me->ctx.tag) ? me->ctx.tag : "muse";
    if (me->pos + n > me->capacity) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT,
                        "Muse-Glimmer: prefill %lld..%lld exceeds context %lld",
                        (long long)me->pos, (long long)(me->pos + n),
                        (long long)me->capacity);
        return CWICK_ERR_ARGUMENT;
    }
    const int64_t base = me->pos;
    float **map = (float **)cwick_xmalloc((size_t)n * sizeof(float *));
    for (int64_t i = 0; i < n; i++)
        map[i] = (float *)mg_media_row(me, base + i);
    me->prog_total = n;
    me->prog_next = MG_CHUNK;
    me->prog_t0 = mg_now_ms();
    int64_t done = 0;
    while (done < n) {
        if (mg_stopped(&me->ctx)) {
            free(map);
            return CWICK_ERR_STATE;
        }
        int64_t take = n - done < MG_CHUNK ? n - done : MG_CHUNK;
        float *lg = (done + take == n) ? me->logits : NULL;
        if (mg_model_forward(&me->m, ids + done, take, base + done,
                             map + done, lg, err) != 0) {
            free(map);
            return CWICK_ERR_STATE;
        }
        done += take;
        me->pos += take;
        if (me->pos >= me->prog_next) {
            mg_prefill_progress(me, done, n, tag);
            me->prog_next += MG_CHUNK;
        }
        cwick_metrics_set_prefill(done, n, 0, me->m.L);
    }
    free(map);
    me->prog_total = 0;
    cwick_metrics_set_prefill(0, 0, 0, 0);
    if (getenv("CWICK_MG_DEBUG"))
        CWICK_INFO(tag, "dbg prefill ids0=%u idslast=%u l328=%.4f l19669=%.4f",
                   ids[0], ids[n-1], me->logits[328], me->logits[19669]);
    return CWICK_OK;
}

cwick_status mg_engine_prefill_logits(mg_engine *me, const uint32_t *ids,
                                      int64_t n, int64_t pos0, float *logits,
                                      cwick_error *err) {
    if (!me || !me->opened) return CWICK_ERR_STATE;
    float **map = (float **)cwick_xmalloc((size_t)(n > 0 ? n : 1) * sizeof(float *));
    for (int64_t i = 0; i < n; i++) map[i] = (float *)mg_media_row(me, pos0 + i);
    if (n <= 0) {
        free(map);
        cwick_error_set(err, CWICK_ERR_ARGUMENT, "Muse-Glimmer: empty prefill");
        return CWICK_ERR_ARGUMENT;
    }
    const char *tag = (me->ctx.tag && *me->ctx.tag) ? me->ctx.tag : "muse";
    me->prog_t0 = mg_now_ms();
    int64_t done = 0;
    while (done < n) {
        int64_t take = n - done < MG_CHUNK ? n - done : MG_CHUNK;
        float *lg = (done + take == n) ? logits : NULL;
        if (mg_model_forward(&me->m, ids + done, take, pos0 + done,
                             map + done, lg, err) != 0) {
            free(map);
            return CWICK_ERR_STATE;
        }
        done += take;
        if ((done % (MG_CHUNK * 8)) == 0)
            mg_prefill_progress(me, done, n, tag);
    }
    free(map);
    me->pos = pos0 + n;
    return CWICK_OK;
}

static cwick_status mg_step(mg_engine *me, uint32_t tok, const float *row,
                            cwick_error *err) {
    float *map[1];
    map[0] = (float *)row;
    if (mg_model_forward(&me->m, &tok, 1, me->pos, map, me->logits, err) != 0)
        return CWICK_ERR_STATE;
    me->pos++;
    return CWICK_OK;
}

cwick_status mg_engine_generate(mg_engine *me, const uint32_t *prompt,
                                int64_t prompt_len, int64_t max_new,
                                bool keep_prompt, cwick_token_sink sink,
                                void *user, cwick_gen_result *result,
                                cwick_error *err) {
    cwick_error_clear(err);
    if (!me || !me->opened) {
        cwick_error_set(err, CWICK_ERR_STATE, "Muse-Glimmer engine is not open");
        return CWICK_ERR_STATE;
    }
    const cwick_model_spec *spec = me->ctx.spec;
    const int64_t vocab = me->m.V;
    const char *tag = (me->ctx.tag && *me->ctx.tag) ? me->ctx.tag : "muse";
    memset(result, 0, sizeof(*result));

    int64_t want = max_new;
    cwick_status wst = cwick_gen_window(me->pos, prompt_len, &max_new,
                                        me->capacity, err);
    if (wst != CWICK_OK) return wst;
    if (max_new != want)
        CWICK_INFO(tag, "max_tokens %lld clamped to %lld", (long long)want,
                   (long long)max_new);

    cwick_sampler sampler;
    uint64_t seed = 0;
    const char *seed_env = getenv("CWICK_SEED");
    if (seed_env && *seed_env) seed = strtoull(seed_env, NULL, 0);
    cwick_sampler_init(&sampler, &me->smp, vocab, seed);
    if (sampler.counts)
        for (int64_t i = 0; i < prompt_len; i++) cwick_sampler_prime(&sampler, prompt[i]);

    int64_t cap_tokens = prompt_len + max_new + 8;
    uint32_t *out = (uint32_t *)cwick_xmalloc((size_t)cap_tokens * sizeof(uint32_t));
    int64_t n_out = 0;
    int64_t ph_n[3] = {0, 0, 0};
    double t0 = mg_now_ms();
    CWICK_INFO(tag, "prefill: start prompt=%lld pos=%lld layers=%lld "
               "context=%lld media=%d",
               (long long)prompt_len, (long long)me->pos,
               (long long)me->m.L, (long long)me->capacity, me->nplan);

    if (prompt_len > 0) {
        cwick_status st = mg_engine_prefill(me, prompt, prompt_len, err);
        if (st != CWICK_OK) {
            if (mg_stopped(&me->ctx)) result->interrupted = true;
            free(out);
            cwick_sampler_free(&sampler);
            return st;
        }
        if (keep_prompt)
            for (int64_t i = 0; i < prompt_len; i++) out[n_out++] = prompt[i];
    }
    uint32_t seed_tok = 0;
    if (prompt_len > 0) {
        seed_tok = prompt[prompt_len - 1];
    } else {
        seed_tok = (uint32_t)(spec && spec->bos_token_id >= 0 ? spec->bos_token_id
                                                             : MG_TOK_BOS);
        if (mg_step(me, seed_tok, NULL, err) != CWICK_OK) {
            free(out); cwick_sampler_free(&sampler);
            return CWICK_ERR_STATE;
        }
        if (keep_prompt) out[n_out++] = seed_tok;
    }
    result->prefill_ms = mg_now_ms() - t0;
    cwick_metrics_set_prefill(0, 0, 0, 0);
    CWICK_INFO(tag, "prefill: done %.1f ms tokens=%lld (%.2f tok/s)",
               result->prefill_ms, (long long)prompt_len,
               result->prefill_ms > 0
                   ? (double)prompt_len * 1000.0 / result->prefill_ms : 0.0);
    if (me->on_prefill_done) me->on_prefill_done(me->on_prefill_done_user, me->pos);

    cwick_sampler_accept(&sampler, seed_tok);
    uint32_t cur = seed_tok;
    bool closed = me->ctx.think_closed_at_start || !me->thinking_open;
    int64_t budget = me->budget;
    if (me->ctx.think_budget >= 0 && me->thinking_open)
        budget = me->ctx.think_budget;
    bool budget_hit = false;
    int64_t gen = 0;
    double t1 = mg_now_ms();

    for (int64_t step = 0; step < max_new; step++) {
        if (mg_stopped(&me->ctx)) { result->interrupted = true; break; }
        /* Reasoning ceiling: write the trained close record so the turn
         * answers instead of thinking through max_tokens. */
        if (me->thinking_open && !closed && budget >= 0 && gen >= budget &&
            me->close_n > 0) {
            for (int k = 0; k < me->close_n && gen < max_new; k++) {
                if (n_out >= cap_tokens) break;
                uint32_t ct = me->close_ids[k];
                out[n_out++] = ct;
                gen++;
                result->decode_steps++;
                ph_n[mg_phase_idx(me->ctx.decode_phase)]++;
                cwick_sampler_accept(&sampler, ct);
                if (sink && !sink(user, ct, gen - 1)) {
                    result->sink_stopped = true;
                    break;
                }
                if (mg_step(me, ct, NULL, err) != CWICK_OK) goto fail;
                cwick_metrics_add_decode_steps(1);
            }
            closed = true;
            budget_hit = true;
            CWICK_INFO(tag, "thinking budget: %lld tokens reached — wrote the "
                       "answer record so the turn answers instead of thinking",
                       (long long)budget);
            if (result->sink_stopped) break;
            continue;
        }
        if (gen >= max_new) break;
        cur = cwick_sampler_pick(&sampler, me->logits, vocab);
        if (getenv("CWICK_MG_DEBUG") && gen < 4)
            CWICK_INFO(tag, "dbg pick step=%lld tok=%u pos=%lld l328=%.3f l19669=%.3f",
                       (long long)gen, cur, (long long)me->pos,
                       me->logits[328], me->logits[19669]);
        if (mg_is_eos(spec, cur)) {
            CWICK_INFO(tag, "decode: EOS at step %lld", (long long)gen);
            break;
        }
        if (n_out >= cap_tokens) break;
        out[n_out++] = cur;
        gen++;
        result->decode_steps++;
        ph_n[mg_phase_idx(me->ctx.decode_phase)]++;
        if (sink && !sink(user, cur, gen - 1)) { result->sink_stopped = true; break; }
        double step0 = mg_now_ms();
        if (mg_step(me, cur, NULL, err) != CWICK_OK) goto fail;
        cwick_metrics_observe_decode_step((mg_now_ms() - step0) / 1000.0);
        cwick_metrics_observe_iteration_tokens(1);
        cwick_metrics_add_decode_steps(1);
        cwick_metrics_add_generation_tokens(1);
        cwick_sampler_accept(&sampler, cur);
        int period = 0; int64_t run = 0;
        if (cwick_sampler_looped(&sampler, &period, &run)) {
            CWICK_INFO(tag, "decode: loop guard period=%d run=%lld", period,
                       (long long)run);
            result->loop_stopped = true;
            break;
        }
        if ((gen & 7) == 7 && me->ctx.verbose) {
            double el = (mg_now_ms() - t1) / 1000.0;
            CWICK_INFO(tag, "decode: step=%lld phase=%s elapsed=%.1fs %.2f tok/s",
                       (long long)gen,
                       me->ctx.decode_phase ? me->ctx.decode_phase : "content",
                       el, el > 0 ? (double)gen / el : 0.0);
        }
    }
    result->decode_ms = mg_now_ms() - t1;
    result->think_budget_hit = budget_hit;
    result->think_budget_applied = me->thinking_open ? budget : -1;
    CWICK_INFO(tag, "decode: done %.1f ms steps=%lld (thinking=%lld content=%lld "
               "tools=%lld) %.2f tok/s",
               result->decode_ms, (long long)result->decode_steps,
               (long long)ph_n[0], (long long)ph_n[1], (long long)ph_n[2],
               result->decode_ms > 0
                   ? (double)result->decode_steps * 1000.0 / result->decode_ms
                   : 0.0);
    result->tokens = (uint32_t *)malloc((size_t)(n_out > 0 ? n_out : 1) * sizeof(uint32_t));
    if (result->tokens)
        memcpy(result->tokens, out, (size_t)n_out * sizeof(uint32_t));
    result->n_tokens = n_out;
    free(out);
    cwick_sampler_free(&sampler);
    return CWICK_OK;

fail:
    free(out);
    cwick_sampler_free(&sampler);
    return CWICK_ERR_STATE;
}

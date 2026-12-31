/*
 * q4_engine.c -- sampler/stop/thinking generation over the Qwen4-MoE model.
 *
 * Same contract as the other backends: `ctx` carries the interrupt sources,
 * log tag, stop set and thinking budget the owner copies in before every turn;
 * a prefill-done hook drives the position/prefix cache. Media arrives as
 * embedding spans produced by the WeMM-compatible vision tower, spliced into
 * the token stream at the placeholder positions.
 */
#include "q4_engine.h"
#include "pfx.h"
#include "log.h"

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
#include "wemm_vision.h"

static double q4_now_ms(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (double)tv.tv_sec * 1e3 + (double)tv.tv_usec / 1e3;
}

static bool q4_stopped(const struct q4_ctx *cx) {
    if (cx && cx->stop && *cx->stop) return true;
    if (cx && cx->abort_poll && cx->abort_poll(cx->abort_poll_user)) return true;
    return false;
}

static bool q4_is_eos(const cwick_model_spec *spec, uint32_t tok) {
    if (!spec) return false;
    for (int i = 0; i < spec->n_eos; i++)
        if ((int64_t)tok == spec->eos_ids[i]) return true;
    return (int64_t)tok == spec->eos_token_id;
}

static const char *q4_phase_label(const struct q4_ctx *cx, char *buf,
                                  size_t cap) {
    if (cx && cx->decode_phase)
        snprintf(buf, cap, "decode(%s)", cx->decode_phase);
    else
        snprintf(buf, cap, "decode");
    return buf;
}

/* Periodic decode progress. The other backends print one INFO line every
 * CWICK_PROGRESS_MIN_MS (5 s default) with the phase label the server pushed
 * in -- thinking / content / tools -- and tokens over wall time. Qwen4 used
 * to print only the phase transitions and a single summary at the end, so a
 * long tool argument or a long answer looked like a hang in the log. Same
 * numbers and same throttle here; no per-step line unless --verbose. */
static double q4_progress_min_ms(void) {
    static double cached = -1.0;
    if (cached < 0.0) {
        const char *e = getenv("CWICK_PROGRESS_MIN_MS");
        double v = e ? atof(e) : 0.0;
        cached = v > 0.0 ? v : 5000.0;
    }
    return cached;
}

static void q4_report_progress(const struct q4_ctx *cx, const char *tag,
                               double decode_t0, double *last_rep,
                               int64_t gen, int64_t decode_steps,
                               int64_t total_new) {
    double now = q4_now_ms();
    if (now - *last_rep < q4_progress_min_ms()) return;
    *last_rep = now;
    double el = now - decode_t0;
    double per = decode_steps > 0 ? el / (double)decode_steps : 0.0;
    double tps = el > 0.0 ? (double)gen * 1000.0 / el : 0.0;
    char lab[48];
    q4_phase_label(cx, lab, sizeof(lab));
    if (total_new > 0) {
        double eta = tps > 0.0
                         ? (double)(total_new - 1 - gen) * 1000.0 / tps
                         : 0.0;
        CWICK_INFO(tag, "%s %lld/%lld tokens (%.1f%%) — %.0f ms/step, "
                   "%.3f tok/s, eta %.0fs", lab, (long long)gen,
                   (long long)total_new,
                   100.0 * (double)gen / (double)total_new, per, tps,
                   eta / 1000.0);
    } else {
        CWICK_INFO(tag, "%s %lld tokens (context cap) — %.0f ms/step, "
                   "%.3f tok/s", lab, (long long)gen, per, tps);
    }
}

int q4_engine_open(q4_engine *e, const char *root, int64_t capacity,
                   cwick_error *err) {
    memset(e, 0, sizeof(*e));
    if (q4_model_open(&e->m, root, (int)capacity, err) != 0) return -1;

    /* Qwen4 and WeMM carry a byte-identical Qwen-ViT tower. Bind it under
     * Qwen4's model_type and build the minimal wemm_model surface that the
     * shared media pipeline reads (cfg.max_seq_len / vision / audio). */
    e->vision = wemm_vision_open_typed(root, &e->m.saf, "qwen4_moe", err);
    if (!e->vision) {
        CWICK_INFO("q4", "vision tower unavailable: %s — text-only",
                   cwick_error_message(err));
        cwick_error_clear(err);
    }
    e->media_shim = (wemm_model *)calloc(1, sizeof(wemm_model));
    if (e->media_shim) {
        e->media_shim->cfg.max_seq_len = e->m.cfg.max_seq;
        e->media_shim->vision = e->vision;
        e->media_shim->audio = NULL;   /* Qwen4 has no audio tower */
    }

    e->logits = (float *)cwick_xmalloc((size_t)e->m.cfg.vocab * sizeof(float));
    if (!e->logits) {
        if (e->media_shim) free(e->media_shim);
        if (e->vision) wemm_vision_close(e->vision);
        q4_model_close(&e->m);
        cwick_error_set(err, CWICK_ERR_MEMORY, "logit buffer allocation failed");
        return -1;
    }
    e->capacity = e->m.cfg.max_seq;
    /* No forced thinking budget: the checkpoint emits <think> when asked. */
    e->ctx.think_budget = -1;
    e->opened = 1;
    CWICK_INFO("q4", "engine ready: capacity=%lld vocab=%d",
               (long long)e->capacity, e->m.cfg.vocab);
    return 0;
}

void q4_engine_close(q4_engine *e) {
    if (!e || !e->opened) return;
    if (e->media_shim) { free(e->media_shim); e->media_shim = NULL; }
    if (e->vision) { wemm_vision_close(e->vision); e->vision = NULL; }
    q4_model_close(&e->m);
    free(e->logits);
    e->logits = NULL;
    e->opened = 0;
}

void q4_engine_reset(q4_engine *e) {
    if (!e || !e->opened) return;
    q4_model_reset(&e->m);
    e->pos = 0;
}

/* Shared generation core. `spans`/`n_spans` are optional media overrides. */
static cwick_status q4_generate_core(q4_engine *e, const uint32_t *prompt,
                                     int64_t prompt_len, int64_t max_new,
                                     bool keep_prompt,
                                     const q4_embedding_span *spans, int n_spans,
                                     cwick_token_sink sink, void *user,
                                     cwick_gen_result *result, cwick_error *err) {
    cwick_error_clear(err);
    if (!e || !e->opened) {
        cwick_error_set(err, CWICK_ERR_STATE, "Qwen4 engine is not open");
        return CWICK_ERR_STATE;
    }
    const struct q4_ctx *cx = &e->ctx;
    const cwick_model_spec *spec = cx ? cx->spec : NULL;
    const char *tag = (cx && cx->tag) ? cx->tag : "gen";
    const int64_t V = e->m.cfg.vocab;

    e->ctx.decode_phase = NULL;

    /* max_new is a ceiling, not a demand */
    int64_t total_new = max_new;
    {
        const int64_t want = max_new;
        cwick_status wst = cwick_gen_window(e->pos, prompt_len, &max_new,
                                            e->capacity, err);
        if (wst != CWICK_OK) return wst;
        if (max_new != want) {
            total_new = 0;   /* context cap: no meaningful ETA */
            CWICK_INFO(tag, "max_tokens %lld clamped to %lld: prompt %lld at "
                       "position %lld leaves %lld of %lld positions",
                       (long long)want, (long long)max_new,
                       (long long)prompt_len, (long long)e->pos,
                       (long long)max_new, (long long)e->capacity);
        }
    }

    int32_t *ids = (int32_t *)cwick_xmalloc(
        (size_t)(prompt_len > 1 ? prompt_len : 1) * sizeof(int32_t));
    for (int64_t i = 0; i < prompt_len; i++) ids[i] = (int32_t)prompt[i];
    if (getenv("CWICK_Q4_DEBUG")) {
        CWICK_INFO(tag, "dbg prompt ids (%lld)", (long long)prompt_len);
        for (int64_t i = 0; i < prompt_len && i < 64; i++)
            CWICK_INFO(tag, "dbg id[%lld]=%u", (long long)i, prompt[i]);
    }

    /* ---- prefill (chunked; media spans are absolute indices in the prompt) ---- */
    double prefill_ms = 0.0;
    int64_t done = 0;
    int n_spans_consumed = 0;
    mm_prefill_progress_begin(prompt_len, e->m.cfg.n_layers);
    while (done < prompt_len) {
        if (q4_stopped(cx)) {
            mm_prefill_progress_end();
            free(ids);
            cwick_error_set(err, CWICK_ERR_STATE, "interrupted during prefill");
            return CWICK_ERR_STATE;
        }
        int n = (int)(prompt_len - done);
        if (n > Q4_CHUNK) n = Q4_CHUNK;
        /* Stop a chunk exactly at a requested snapshot position: the GDN
         * recurrence is only correct at that token, so it must end a forward
         * call. The next chunk resumes from there. */
        if (e->pfx_capture_out && e->pfx_capture_at > e->pos &&
            e->pfx_capture_at < e->pos + n)
            n = (int)(e->pfx_capture_at - e->pos);

        /* Select the spans overlapping this chunk, rebased to chunk offset 0.
         * Spans whose start is before `done` are clipped; ones fully past the
         * chunk are deferred. */
        q4_embedding_span chunk_spans[64];
        int ncs = 0;
        if (n_spans > 0) {
            for (int s = 0; s < n_spans && ncs < 64; s++) {
                const q4_embedding_span *sp = &spans[s];
                int lo = sp->token_start, hi = lo + sp->token_count;
                if (hi <= done || lo >= done + n) continue;
                int a = lo > done ? lo : done;
                int b = hi < done + n ? hi : done + n;
                chunk_spans[ncs].token_start = a - done;
                chunk_spans[ncs].token_count = b - a;
                chunk_spans[ncs].rows = sp->rows + (size_t)(a - lo) * e->m.cfg.dim;
                ncs++;
                if (sp->token_start + sp->token_count <= done + n) n_spans_consumed++;
            }
        }

        double t0 = q4_now_ms();
        int rc = q4_model_forward(&e->m, ids + done, n, e->pos,
                                  ncs ? chunk_spans : NULL, ncs,
                                  e->logits, err);
        if (rc != 0) {
            mm_prefill_progress_end();
            free(ids);
            return CWICK_ERR_STATE;
        }
        prefill_ms += q4_now_ms() - t0;
        /* Snapshot the recurrent state AT a requested position, before the
         * next token overwrites it. The generic post-prefill hook cannot do
         * this for a twin/P-1 boundary: by then the state has moved on. */
        if (e->pfx_capture_out && e->pfx_capture_at > e->pos &&
            e->pfx_capture_at <= e->pos + n) {
            int64_t at = e->pfx_capture_at;
            CWICK_INFO(tag, "q4 prefix capture-at %lld fired (pos %lld)",
                       (long long)at, (long long)e->pos);
            struct cwick_prefix_state *out = e->pfx_capture_out;
            e->pfx_capture_out = NULL;   /* one shot */
            out->blob_len = q4_prefix_bytes(&e->m, at);
            out->blob = cwick_xmalloc(out->blob_len);
            out->kind = 4;
            out->pos = at;
            if (out->blob &&
                q4_prefix_pack(&e->m, at, out->blob, out->blob_len) == 0 &&
                e->pfx_capture_done) {
                e->pfx_capture_done(e->pfx_capture_done_user, out); /* owns it */
            } else {
                CWICK_INFO(tag, "prefix capture at %lld failed", (long long)at);
                cwick_prefix_state_free(out);
            }
            e->pfx_capture_done = NULL;
            e->pfx_capture_done_user = NULL;
        }
        e->pos += n;
        done += n;
        mm_prefill_progress_done(done);
    }
    if (prompt_len == 0) {
        ids[0] = (int32_t)(spec && spec->pad_token_id >= 0
                               ? spec->pad_token_id : 0);
        double t0 = q4_now_ms();
        if (q4_model_forward(&e->m, ids, 1, e->pos, NULL, 0, e->logits, err) != 0) {
            mm_prefill_progress_end();
            free(ids);
            return CWICK_ERR_STATE;
        }
        prefill_ms += q4_now_ms() - t0;
        e->pos += 1;
    }
    mm_prefill_progress_end();
    if (n_spans > 0 && n_spans_consumed != n_spans) {
        free(ids);
        cwick_error_set(err, CWICK_ERR_ARGUMENT,
                        "media spans consumed %d of %d (prompt=%lld)",
                        n_spans_consumed, n_spans, (long long)prompt_len);
        return CWICK_ERR_ARGUMENT;
    }
    if (e->on_prefill_done) e->on_prefill_done(e->on_prefill_done_user, e->pos);

    int64_t collected = keep_prompt ? prompt_len : 0;
    uint32_t *tokens = (uint32_t *)cwick_xmalloc(
        (size_t)(collected + max_new + 1) * sizeof(uint32_t));
    if (keep_prompt && prompt_len > 0)
        memcpy(tokens, prompt, (size_t)prompt_len * sizeof(uint32_t));

    int64_t gen = 0, decode_steps = 0;
    bool hit_eos = false, interrupted = false, sink_stopped = false;
    bool loop_stopped = false, think_budget_hit = false;

    const int64_t think_open_id = cx ? cx->think_open_id : -1;
    const int64_t think_close_id = cx ? cx->think_close_id : -1;
    int64_t think_budget = cx ? cx->think_budget : -1;
    if (think_budget >= max_new) {
        int64_t room = max_new - CWICK_THINK_RESERVE;
        if (room < 0) room = max_new / 2;
        if (cx && cx->verbose)
            CWICK_VERB(tag, "thinking budget %lld clamped to %lld",
                       (long long)think_budget, (long long)room);
        think_budget = room;
    }
    bool think_open = cx ? cx->think_open_at_start : false;
    bool think_closed = cx ? cx->think_closed_at_start : false;

    cwick_sampler smp;
    uint64_t seed = 0;
    const char *seed_env = getenv("CWICK_SEED");
    if (seed_env && *seed_env) seed = strtoull(seed_env, NULL, 0);
    cwick_sampler_init(&smp, &e->smp, V, seed);
    if (smp.counts)
        for (int64_t i = 0; i < prompt_len; i++) cwick_sampler_prime(&smp, prompt[i]);

    double decode_t0 = q4_now_ms();
    double last_rep = decode_t0;
    double loop_gap_t0 = 0.0, loop_gap_ms = 0.0, fwd_ms = 0.0;
    double smp_ms = 0.0, sink_ms = 0.0;
    int64_t loop_gap_n = 0, fwd_n = 0;
    int64_t steps_accounted = 0, gen_accounted = 0;

    /* MTP acceptance probe (measurement only; the output is never changed).
     * CWICK_Q4_MTP=1 must be set so the drafter is loaded. At the top of each
     * step m->R is the wide residual from the token that produced e->logits,
     * and `next` (picked below) is the trunk's actual decision: a depth-1
     * draft succeeds iff it predicts that same token. */
    const int mtp_probe = e->m.mtp.loaded && getenv("CWICK_Q4_MTP_PROBE") != NULL;
    const int mtp_probe2 = mtp_probe && getenv("CWICK_Q4_MTP_PROBE2") != NULL;
    const int mtp_probe_vrow = mtp_probe && getenv("CWICK_Q4_MTP_VROW") != NULL;
    int64_t mtp_track_input = -1;   /* token whose forward produced e->logits */
    int mtp_pending2 = -1;          /* depth-2 proposal awaiting verification */
    int mtp_vrow_done = 0;          /* verify-row timing runs once */

    for (int64_t k = 0; k < max_new; k++) {
        if (q4_stopped(cx)) { interrupted = true; break; }
        /* Everything between the end of one step's forward and the start of the
         * next one: sampling, the accept bookkeeping, the loop guard, the sink
         * and the metrics writes. It is not part of decode_step_seconds, so a
         * per-step budget that only counts the forward silently loses it. */
        if (loop_gap_t0 > 0.0) {
            loop_gap_ms += q4_now_ms() - loop_gap_t0;
            loop_gap_n++;
        }

        /* Verify-row cost measurement, once, at a shallow position. Snapshot
         * the recurrent/KV state, time n=1/2/3 forwards from the same state,
         * and restore it so the real decode output is byte-identical. */
        if (mtp_probe_vrow && !mtp_vrow_done && e->pos > 0 && e->pos < 64) {
            mtp_vrow_done = 1;
            size_t snap_len = q4_prefix_bytes(&e->m, e->pos);
            void *snap = cwick_xmalloc(snap_len);
            if (q4_prefix_pack(&e->m, e->pos, snap, snap_len) == 0) {
                int32_t base_id = prompt_len > 0 ? (int32_t)prompt[prompt_len - 1] : 0;
                int32_t vids[3] = { base_id, base_id + 1, base_id + 2 };
                for (int nr = 1; nr <= 3; nr++) {
                    vids[1] = vids[0] + 1; vids[2] = vids[0] + 2;
                    int64_t restore = e->pos;
                    q4_prefix_apply(&e->m, snap, snap_len, e->pos, &restore);
                    double tv = q4_now_ms();
                    q4_model_forward(&e->m, vids, nr, e->pos, NULL, 0,
                                     e->logits, err);
                    double elapsed = q4_now_ms() - tv;
                    e->m.mtp.probe_vrow[nr] += elapsed;
                    e->m.mtp.probe_vrow_n[nr]++;
                }
                int64_t restore = e->pos;
                q4_prefix_apply(&e->m, snap, snap_len, e->pos, &restore);
                CWICK_INFO(tag, "Q4-MTP-VROW pos=%lld n1=%.2f n2=%.2f n3=%.2f ms",
                           (long long)e->pos, e->m.mtp.probe_vrow[1],
                           e->m.mtp.probe_vrow[2], e->m.mtp.probe_vrow[3]);
            }
            free(snap);
        }

        if (think_budget >= 0 && !think_closed) {
            cwick_think_action act =
                cwick_think_plan(gen, think_budget, think_open, false);
            if (act != CWICK_THINK_NONE) {
                uint32_t inj[2];
                int n_inj = 0;
                if (act == CWICK_THINK_OPEN_CLOSE)
                    inj[n_inj++] = (uint32_t)think_open_id;
                inj[n_inj++] = (uint32_t)think_close_id;
                bool aborted = false;
                int written = 0;
                for (int t = 0; t < n_inj && gen < max_new; t++) {
                    uint32_t ct = inj[t];
                    tokens[collected + gen++] = ct;
                    written++;
                    cwick_sampler_accept(&smp, ct);
                    if ((int64_t)ct == think_open_id) think_open = true;
                    if ((int64_t)ct == think_close_id) think_closed = true;
                    if (sink && !sink(user, ct, gen - 1)) {
                        sink_stopped = true;
                        aborted = true;
                        break;
                    }
                    if (k + 1 < max_new) {
                        ids[0] = (int32_t)ct;
                        if (q4_model_forward(&e->m, ids, 1, e->pos,
                                             NULL, 0, e->logits, err) != 0) {
                            cwick_sampler_free(&smp);
                            free(tokens); free(ids);
                            return CWICK_ERR_STATE;
                        }
                        e->pos++;
                        decode_steps++;
                    }
                }
                if (written) {
                    think_budget_hit = true;
                    CWICK_INFO(tag, "thinking budget: %lld tokens reached — "
                               "closed the block so the turn answers",
                               (long long)think_budget);
                }
                q4_report_progress(cx, tag, decode_t0, &last_rep, gen,
                                   decode_steps, total_new);
                if (aborted) break;
                if (gen >= max_new) break;
                continue;
            }
        }

        double smp_t0 = q4_now_ms();
        uint32_t next = cwick_sampler_pick(&smp, e->logits, V);
        smp_ms += q4_now_ms() - smp_t0;
        if (getenv("CWICK_Q4_GREEDY")) {
            int64_t best = 0;
            for (int64_t i = 1; i < V; i++)
                if (e->logits[i] > e->logits[best]) best = i;
            next = (uint32_t)best;
            CWICK_INFO(tag, "dbg greedy step=%lld id=%u", (long long)k, next);
            /* CWICK_Q4_TOPLOG=N prints the top-8 for the first N steps instead
             * of only step 0. The step where two builds' greedy picks diverge
             * is the one whose margin says whether a kernel is noisy or
             * biased, and step 0 is never that step. */
            static int toplog_n = -1;
            if (toplog_n < 0) {
                const char *e = getenv("CWICK_Q4_TOPLOG");
                toplog_n = (e && *e) ? atoi(e) : 1;
            }
            if (k < toplog_n) {
                /* CWICK_Q4_LOGITS_DUMP=<prefix> writes the whole logits vector
                 * for those same steps to <prefix>.<step>, so two builds can be
                 * diffed element by element: a value that moved to a different
                 * id is an indexing bug, a value that drifted is arithmetic. */
                const char *ld = getenv("CWICK_Q4_LOGITS_DUMP");
                if (ld && *ld) {
                    char lp[512];
                    snprintf(lp, sizeof(lp), "%s.%lld", ld, (long long)k);
                    FILE *lf = fopen(lp, "wb");
                    if (lf) {
                        fwrite(e->logits, sizeof(float), (size_t)V, lf);
                        fclose(lf);
                    }
                }
                int64_t pick[8]; float val[8];
                for (int q = 0; q < 8; q++) { pick[q] = -1; val[q] = -INFINITY; }
                for (int64_t i = 0; i < V; i++) {
                    if (e->logits[i] <= val[7]) continue;
                    int q = 7;
                    while (q > 0 && e->logits[i] > val[q - 1]) {
                        val[q] = val[q - 1]; pick[q] = pick[q - 1]; q--;
                    }
                    val[q] = e->logits[i]; pick[q] = i;
                }
                for (int q = 0; q < 8; q++)
                    CWICK_INFO(tag, "dbg top%d id=%lld logit=%.3f", q,
                               (long long)pick[q], val[q]);
            }
        }
        /* ---- MTP acceptance + draft-cost probe (no output change) ---- */
        /* Verify a pending depth-2 proposal from the previous step first. */
        if (mtp_pending2 >= 0) {
            e->m.mtp.probe_depth2_n++;
            if (mtp_pending2 == (int)next) e->m.mtp.probe_depth2_hit++;
            mtp_pending2 = -1;
        }
        if (mtp_probe && mtp_track_input >= 0) {
            int draft = -1;
            double t0 = q4_now_ms();
            /* h = m->R holds the residual from mtp_track_input's forward;
             * the draft predicts the token at that forward's output position. */
            int64_t dpos = e->pos - 1;
            if (q4_mtp_draft(&e->m, (int)mtp_track_input, e->m.R, dpos,
                             &draft) == 0) {
                double dt = q4_now_ms() - t0;
                e->m.mtp.probe_n++;
                e->m.mtp.probe_draft_ms += dt;
                if (draft == (int)next) {
                    e->m.mtp.probe_hit++;
                    e->m.mtp.probe_depth1_hit++;
                    /* First proposal accepted: chain a second from the draft's
                     * own updated residual, one position later. */
                    if (mtp_probe2) {
                        int draft2 = -1;
                        if (q4_mtp_draft(&e->m, draft, e->m.mtp_state_out,
                                         dpos + 1, &draft2) == 0)
                            mtp_pending2 = draft2;
                    }
                }
                e->m.mtp.probe_depth1_n++;
            }
        }
        mtp_track_input = (int64_t)next;

        if (spec && q4_is_eos(spec, next)) { hit_eos = true; break; }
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
        if (sink) {
            double sk_t0 = q4_now_ms();
            int sk_ok = sink(user, next, gen - 1);
            sink_ms += q4_now_ms() - sk_t0;
            if (!sk_ok) { sink_stopped = true; break; }
        }
        if (k + 1 >= max_new) break;

        if (e->pos + 1 > e->capacity) break;
        /* The generic engine observes both histograms on every decode step;
         * Qwen4 has its own loop and used to leave them at zero even while
         * generation_tokens_total counted thousands of steps, which left the
         * per-step curves in the console permanently empty. */
        double step_t0 = q4_now_ms();
        ids[0] = (int32_t)next;
        if (q4_model_forward(&e->m, ids, 1, e->pos, NULL, 0, e->logits, err) != 0) {
            cwick_sampler_free(&smp);
            free(tokens); free(ids);
            return CWICK_ERR_STATE;
        }
        e->pos++;
        decode_steps++;
        double step_ms = q4_now_ms() - step_t0;
        fwd_ms += step_ms; fwd_n++;
        cwick_metrics_observe_decode_step(step_ms / 1000.0);
        cwick_metrics_observe_iteration_tokens(1);
        /* Match the generic loop: a scrape mid-stream must already show what
         * this request produced. The every-16-steps cadence keeps atomic
         * traffic negligible; the post-loop flush below keeps totals exact.
         * Qwen4 used to leave both counters frozen until the turn ended. */
        if ((decode_steps & 15) == 0) {
            cwick_metrics_add_decode_steps(decode_steps - steps_accounted);
            steps_accounted = decode_steps;
            if (gen > gen_accounted) {
                cwick_metrics_add_generation_tokens(gen - gen_accounted);
                gen_accounted = gen;
            }
        }
        q4_report_progress(cx, tag, decode_t0, &last_rep, gen, decode_steps,
                           total_new);
        loop_gap_t0 = q4_now_ms();
    }

    if (getenv("CWICK_METAL_TIME") && loop_gap_n > 0)
        fprintf(stderr, "Tloop forward %.2fms host %.2fms per step "
                        "(%lld forwards, %lld gaps)\n",
                fwd_n ? fwd_ms / (double)fwd_n : 0.0,
                loop_gap_n ? loop_gap_ms / (double)loop_gap_n : 0.0,
                (long long)fwd_n, (long long)loop_gap_n);

    if (getenv("CWICK_Q4_LOOPTIME"))
        fprintf(stderr, "Tsplit fwd %.2fms smp %.2fms sink %.2fms per token\n",
                fwd_n ? fwd_ms / (double)fwd_n : 0.0,
                fwd_n ? smp_ms / (double)fwd_n : 0.0,
                fwd_n ? sink_ms / (double)fwd_n : 0.0);
    double decode_ms = q4_now_ms() - decode_t0;
    {
        char ph[48];
        double tps = decode_ms > 0.0 ? (double)decode_steps * 1000.0 / decode_ms : 0.0;
        CWICK_INFO(tag, "%s: %lld tokens in %.0f ms (%.2f tok/s), prefill %.0f ms"
                   " (%.2f tok/s) — %lld generated", q4_phase_label(cx, ph, sizeof(ph)),
                   (long long)decode_steps, decode_ms, tps, prefill_ms,
                   prefill_ms > 0.0 ? (double)prompt_len * 1000.0 / prefill_ms : 0.0,
                   (long long)gen);
    }
    if (mtp_probe && e->m.mtp.probe_n > 0) {
        struct q4_mtp *mtp = &e->m.mtp;
        double acc = (double)mtp->probe_hit / (double)mtp->probe_n;
        double dms = mtp->probe_draft_ms / (double)mtp->probe_n;
        CWICK_INFO(tag, "Q4-MTP-PROBE n=%llu depth1=%llu/%llu "
                   "accept=%.1f%% draft_ms=%.3f depth2=%llu/%llu",
                   (unsigned long long)mtp->probe_n,
                   (unsigned long long)mtp->probe_depth1_hit,
                   (unsigned long long)mtp->probe_depth1_n,
                   100.0 * acc, dms,
                   (unsigned long long)mtp->probe_depth2_hit,
                   (unsigned long long)mtp->probe_depth2_n);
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
    result->think_budget_hit = think_budget_hit;
    result->think_budget_applied = think_budget;
    if (decode_steps > steps_accounted)
        cwick_metrics_add_decode_steps(decode_steps - steps_accounted);
    if (gen > gen_accounted) cwick_metrics_add_generation_tokens(gen - gen_accounted);
    e->ctx.decode_phase = NULL;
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

cwick_status q4_engine_generate(q4_engine *e, const uint32_t *prompt,
                                int64_t prompt_len, int64_t max_new,
                                bool keep_prompt, cwick_token_sink sink,
                                void *user, cwick_gen_result *result,
                                cwick_error *err) {
    return q4_generate_core(e, prompt, prompt_len, max_new, keep_prompt,
                            NULL, 0, sink, user, result, err);
}

cwick_status q4_engine_generate_media(q4_engine *e, const uint32_t *prompt,
                                int64_t prompt_len, int64_t max_new,
                                bool keep_prompt,
                                const q4_embedding_span *spans, int n_spans,
                                cwick_token_sink sink, void *user,
                                cwick_gen_result *result, cwick_error *err) {
    return q4_generate_core(e, prompt, prompt_len, max_new, keep_prompt,
                            spans, n_spans, sink, user, result, err);
}

int q4_engine_prefill_logits_media(q4_engine *e, const int32_t *ids, int n,
                                   const q4_embedding_span *spans, int n_spans,
                                   float *logits, cwick_error *err) {
    if (!e || !e->opened || !ids || n <= 0 || !logits) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT, "invalid Qwen4 media prefill");
        return -1;
    }
    /* The decision endpoint reaches this path with the whole prompt at once.
     * Forwarding all of it in one call starved /v1/metrics and printed no
     * stage progress for minutes. Chunk it exactly like the generate path,
     * clipping media spans to each chunk and rebasing them to offset zero. */
    int64_t done = 0;
    mm_prefill_progress_begin((int64_t)n, e->m.cfg.n_layers);
    while (done < n) {
        int take = n - (int)done;
        if (take > Q4_CHUNK) take = Q4_CHUNK;

        q4_embedding_span chunk_spans[64];
        int ncs = 0;
        for (int s = 0; s < n_spans && ncs < 64; s++) {
            const q4_embedding_span *sp = &spans[s];
            int lo = sp->token_start, hi = lo + sp->token_count;
            if (hi <= done || lo >= done + take) continue;
            int a = lo > done ? lo : (int)done;
            int b = hi < done + take ? hi : (int)(done + take);
            chunk_spans[ncs].token_start = a - (int)done;
            chunk_spans[ncs].token_count = b - a;
            chunk_spans[ncs].rows = sp->rows + (size_t)(a - lo) * e->m.cfg.dim;
            ncs++;
        }

        if (q4_model_forward(&e->m, ids + done, take, e->pos,
                             ncs ? chunk_spans : NULL, ncs,
                             logits, err) != 0) {
            mm_prefill_progress_end();
            return -1;
        }
        e->pos += take;
        done += take;
        mm_prefill_progress_done(done);
    }
    mm_prefill_progress_end();
    return 0;
}

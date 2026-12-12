/* metrics.c — Prometheus registry for cwick (see metrics.h for the rationale).
 *
 * The registry is deliberately flat: one file, no registration API, no
 * samplers. A single-slot engine on one machine has a few dozen numbers, and
 * the interesting ones (expert cache recall, decode step latency, SSD bytes
 * per token) are all cheap enough to update on the hot path.
 *
 * Exposition is Prometheus text format v0.0.4:
 *   https://prometheus.io/docs/instrumenting/exposition_formats/
 * Histograms are rendered cumulatively over `le` buckets, which is what a
 * scraper expects even though the counters are stored per-bucket.
 */
#include "metrics.h"

#include <math.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "log.h"
#include "mem.h"
#include "util.h"

/* ------------------------------------------------------------------ */
/* Primitives                                                          */
/* ------------------------------------------------------------------ */
#define CWICK_MAX_BUCKETS 24

/* A double has no lock-free atomic arithmetic in the C11 sense on every
 * target, so gauges and histogram sums are stored as their IEEE-754 bit
 * pattern and updated with a compare-exchange loop. Contention is nil:
 * the only writer of any one gauge is a single thread. */
static uint64_t d2u(double d) { uint64_t u; memcpy(&u, &d, sizeof(u)); return u; }
static double u2d(uint64_t u) { double d; memcpy(&d, &u, sizeof(d)); return d; }

static double gauge_get(_Atomic uint64_t *p) {
    return u2d(atomic_load_explicit(p, memory_order_relaxed));
}
static void gauge_add(_Atomic uint64_t *p, double v) {
    uint64_t old = atomic_load_explicit(p, memory_order_relaxed);
    for (;;) {
        double d = u2d(old) + v;
        uint64_t nw = d2u(d);
        if (atomic_compare_exchange_weak_explicit(p, &old, nw,
                                                  memory_order_relaxed,
                                                  memory_order_relaxed))
            return;
    }
}
static void counter_add(_Atomic uint64_t *p, uint64_t v) {
    if (v) atomic_fetch_add_explicit(p, v, memory_order_relaxed);
}

typedef struct {
    const char *name;
    const char *help;
    const double *buckets;   /* upper bounds, ascending */
    int nbuckets;
    _Atomic uint64_t count[CWICK_MAX_BUCKETS];
    _Atomic uint64_t sum_bits;
    _Atomic uint64_t total;
} cwick_hist;

static void hist_observe(cwick_hist *h, double v) {
    if (isnan(v) || isinf(v)) return;            /* a NaN would fall through
                                                  * every bucket and inflate
                                                  * only `+Inf` */
    gauge_add(&h->sum_bits, v);
    atomic_fetch_add_explicit(&h->total, 1, memory_order_relaxed);
    for (int i = 0; i < h->nbuckets; i++) {
        if (v <= h->buckets[i]) {
            atomic_fetch_add_explicit(&h->count[i], 1, memory_order_relaxed);
            return;
        }
    }
}

/* ------------------------------------------------------------------ */
/* Histogram definitions (bucket sets copied from vLLM's documented ones) */
/* ------------------------------------------------------------------ */
static const double k_ttft[] = {
    0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.25, 0.5, 0.75,
    1.0, 2.5, 5.0, 7.5, 10.0, 20.0, 40.0, 80.0, 160.0, 640.0, 2560.0
};
static const double k_tpot[] = {
    0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 2.5
};
static const double k_e2e[] = {
    1.0, 2.0, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 60.0,
    120.0, 240.0, 480.0, 960.0, 1920.0, 7680.0
};
static const double k_queue[] = {
    0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.25, 0.5, 1.0, 5.0
};
/* vLLM's build_1_2_5_buckets(6): 1,2,5,10,... up to 1e6. */
static const double k_tokens[] = {
    1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000,
    20000, 50000, 100000, 200000, 500000, 1000000
};
static const double k_iter[] = {
    1, 2, 5, 8, 16, 32, 64, 128, 256, 512, 1024, 4096
};
/* cwick-specific: one decode step. Its mean is the reciprocal of tok/s, so
 * this is the histogram that actually answers "are we at 3 tok/s?". */
static const double k_step[] = {
    0.05, 0.1, 0.15, 0.2, 0.25, 0.333, 0.4, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0
};

#define HIST(name_, help_, buckets_) \
    { name_, help_, buckets_, (int)(sizeof(buckets_) / sizeof((buckets_)[0])), \
      {0}, 0, 0 }

enum {
    H_TTFT, H_TPOT, H_E2E, H_QUEUE, H_PREFILL, H_DECODE,
    H_PROMPT_TOKENS, H_GEN_TOKENS, H_MAX_GEN_TOKENS, H_ITER, H_STEP,
    H_COUNT
};

static cwick_hist g_hists[] = {
    HIST("vllm:time_to_first_token_seconds",
         "Histogram of time to first token in seconds.", k_ttft),
    HIST("vllm:time_per_output_token_seconds",
         "Histogram of time per output token in seconds.", k_tpot),
    HIST("vllm:e2e_request_latency_seconds",
         "Histogram of end to end request latency in seconds.", k_e2e),
    HIST("vllm:request_queue_time_seconds",
         "Histogram of time spent waiting for the generation slot.", k_queue),
    HIST("vllm:request_prefill_time_seconds",
         "Histogram of prefill (prompt) time in seconds.", k_e2e),
    HIST("vllm:request_decode_time_seconds",
         "Histogram of decode time in seconds.", k_e2e),
    HIST("vllm:request_prompt_tokens",
         "Histogram of prompt token counts.", k_tokens),
    HIST("vllm:request_generation_tokens",
         "Histogram of generated token counts.", k_tokens),
    HIST("vllm:request_max_num_generation_tokens",
         "Histogram of the requested generation-token ceiling.", k_tokens),
    HIST("vllm:iteration_tokens_total",
         "Histogram of tokens produced per engine iteration.", k_iter),
    HIST("cwick:decode_step_seconds",
         "Histogram of one decode step's wall time in seconds.", k_step),
};
/* Guard against reordering g_hists without renumbering the enum. */
_Static_assert(sizeof(g_hists) / sizeof(g_hists[0]) == H_COUNT,
               "cwick histogram table and H_* enum are out of sync");

/* ------------------------------------------------------------------ */
/* Counters and gauges                                                 */
/* ------------------------------------------------------------------ */
static _Atomic uint64_t m_prompt_tokens;
static _Atomic uint64_t m_generation_tokens;
static _Atomic uint64_t m_decode_steps;
static _Atomic uint64_t m_requests_total;
static _Atomic uint64_t m_requests_success;
static _Atomic uint64_t m_requests_failed;
static _Atomic uint64_t m_requests_aborted;
static _Atomic uint64_t m_requests_refused;
static _Atomic uint64_t m_finish_stop;
static _Atomic uint64_t m_finish_length;
static _Atomic uint64_t m_finish_abort;
static _Atomic uint64_t m_finish_loop;
static _Atomic uint64_t m_expert_hits;
static _Atomic uint64_t m_expert_misses;
static _Atomic uint64_t m_pfx_queries;
static _Atomic uint64_t m_pfx_hits;
static _Atomic uint64_t m_pfx_reused;    /* prompt tokens skipped by a hit */
static _Atomic uint64_t m_empty_answers; /* 200 OK, but nothing in `content` */

/* Realtime: cumulative stage seconds and token counts, plus the most recent
 * turn's numbers for a dashboard that wants this answer, not the average. */
static _Atomic uint64_t m_rt_sessions, m_rt_turns, m_rt_cancelled;
static _Atomic uint64_t m_rt_ear_bits, m_rt_prefill_bits, m_rt_decode_bits;
static _Atomic uint64_t m_rt_talker_bits, m_rt_turn_bits, m_rt_first_bits;
static _Atomic uint64_t m_rt_audio_in_bits, m_rt_audio_out_bits;
static _Atomic uint64_t m_rt_prompt_tokens, m_rt_reply_tokens;
static _Atomic uint64_t m_rt_speech_tokens, m_rt_audio_tokens, m_rt_out_samples;
static _Atomic uint64_t g_rt_last_turn_bits, g_rt_last_first_bits;
static _Atomic uint64_t g_rt_last_audio_out_bits;

/* Video jobs: cumulative stage seconds, last job's numbers for a dashboard,
 * and the live DiT step count. The DiT phase dominates a clip by two orders
 * of magnitude, so without `video_dit_steps_done` a scrape looks identical
 * for 30 seconds and 30 minutes into the same job. */
static _Atomic uint64_t m_video_jobs, m_video_succeeded, m_video_failed;
static _Atomic uint64_t m_video_first_frame, m_video_suspect_noise;
static _Atomic uint64_t m_video_text_bits, m_video_pack_bits, m_video_encode_bits;
static _Atomic uint64_t m_video_dit_bits, m_video_vae_bits, m_video_avae_bits;
static _Atomic uint64_t m_video_mux_bits, m_video_load_bits, m_video_total_bits;
static _Atomic uint64_t m_video_frames, m_video_bytes;
static _Atomic uint64_t m_video_video_tokens, m_video_audio_tokens;
static _Atomic uint64_t g_video_dit_done, g_video_dit_total, g_video_last_total_bits;

/* Music jobs: accepted at validation time, balanced by one terminal observer
 * from the worker. Stage counters are populated directly from music_timing. */
static _Atomic uint64_t m_music_accepted, m_music_completed;
static _Atomic uint64_t m_music_succeeded, m_music_failed, m_music_cancelled;
static _Atomic uint64_t m_music_ended_early, m_music_short;
static _Atomic uint64_t m_music_ar_retries;
static _Atomic uint64_t m_music_dense_lyrics;
static _Atomic uint64_t m_music_generate, m_music_cover;
static _Atomic uint64_t m_music_vocal, m_music_instrumental;
static _Atomic uint64_t m_music_load_bits, m_music_tokenize_bits;
static _Atomic uint64_t m_music_reference_bits, m_music_global_bits;
static _Atomic uint64_t m_music_depth_bits, m_music_condition_bits;
static _Atomic uint64_t m_music_flow_bits, m_music_vocoder_bits, m_music_wav_bits;
static _Atomic uint64_t m_music_total_bits;
static _Atomic uint64_t g_music_last_total_bits, g_music_last_seconds_bits, g_music_last_ratio_bits;
static _Atomic uint64_t g_music_last_frames, g_music_last_requested_frames;
static _Atomic uint64_t g_music_last_ar_attempts;
static _Atomic uint64_t m_music_audio_seconds_bits, m_music_samples, m_music_bytes;
static _Atomic uint64_t m_music_prompt_tokens, m_music_frames, m_music_steps;
static _Atomic uint64_t g_music_phase, g_music_done, g_music_total;
static _Atomic uint64_t g_music_frac_bits;
static _Atomic uint64_t m_music_model_completed[2];
static _Atomic uint64_t m_music_model_succeeded[2];
static _Atomic uint64_t m_music_model_failed[2];
static _Atomic uint64_t m_music_model_cancelled[2];
static _Atomic uint64_t m_music_model_stage_bits[2][14];

static _Atomic uint64_t m_expert_reads;
static _Atomic uint64_t m_expert_bytes;

static _Atomic uint64_t g_pf_done;      /* prefill tokens done (live) */
static _Atomic uint64_t g_pf_total;     /* prefill tokens in this request */
static _Atomic uint64_t g_pf_layer;     /* 1-based layer now running */
static _Atomic uint64_t g_pf_layers;    /* layers in the checkpoint */

static _Atomic uint64_t g_running;      /* requests holding the slot */
static _Atomic uint64_t g_waiting;      /* requests queued behind it */
static _Atomic uint64_t g_expert_used;
static _Atomic uint64_t g_expert_cap;
static _Atomic uint64_t g_rss;
static _Atomic uint64_t g_ceiling;
static _Atomic uint64_t g_context_window;
static _Atomic uint64_t g_model_weight_bytes, g_model_resident_bytes;
static _Atomic uint64_t g_model_target_bytes, g_model_wired;
static _Atomic uint64_t g_model_loaded;
static _Atomic uint64_t g_ik_gpu_calls;
static _Atomic uint64_t g_started_ns;

static const cwick_stream *g_stream;     /* sampled at render time */

static cwick_metrics_info g_info;
static bool g_initialised;

/* ------------------------------------------------------------------ */
/* Lifecycle                                                           */
/* ------------------------------------------------------------------ */
static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

void cwick_metrics_init(const cwick_metrics_info *info) {
    if (info) {
        g_info = *info;
        /* `model` is a pointer and the callers hand it stack buffers (the
         * startup path derives the served alias into a local). Copying the
         * struct therefore published a dangling pointer, and /v1/metrics
         * reported the model as whatever byte the stack slot held next --
         * observed as model="B" for a MiniMax run. */
        if (info->model) {
            static char model_buf[128];
            snprintf(model_buf, sizeof(model_buf), "%s", info->model);
            g_info.model = model_buf;
        }
        /* The denominator of the prefill progress bar is a property of the
         * checkpoint, not of a request: without this it reads 0 whenever the
         * engine is idle, and a dashboard computing done/total sees either 0/0
         * or a bar that jumps from "unknown" to "full" at the first token. */
        if (info->num_layers > 0) g_pf_layers = (uint64_t)info->num_layers;
    }
    g_started_ns = now_ns();
    g_initialised = true;
    /* init() is called with a loaded checkpoint's identity. */
    atomic_store_explicit(&g_model_loaded, 1, memory_order_relaxed);
}

/* See metrics.h: the live residency gauge, written by the model-switch path. */
void cwick_metrics_set_ik_gpu_calls(uint64_t calls) {
    atomic_store_explicit(&g_ik_gpu_calls, calls, memory_order_relaxed);
}

void cwick_metrics_set_model_loaded(bool loaded) {
    atomic_store_explicit(&g_model_loaded, loaded ? 1u : 0u,
                          memory_order_relaxed);
}

/* See metrics.h: identity change without touching the accumulators. */
void cwick_metrics_set_model_info(const cwick_metrics_info *info) {
    if (info) {
        g_info = *info;
        /* A model switch replaces the checkpoint, so the prefill denominator
         * has to follow it: leaving it at the previous checkpoint's layer
         * count makes the progress bar read 0/45 while a 40-layer model runs
         * (and never reach 100%). */
        if (info->num_layers > 0) g_pf_layers = (uint64_t)info->num_layers;
    }
    g_initialised = true;
    atomic_store_explicit(&g_model_loaded, 1, memory_order_relaxed);
}

uint64_t cwick_metrics_request_arrive(void) {
    counter_add(&m_requests_total, 1);
    counter_add(&g_waiting, 1);
    return atomic_load_explicit(&m_requests_total, memory_order_relaxed);
}

void cwick_metrics_request_admit(uint64_t rid, double queue_s) {
    (void)rid;
    if (atomic_load_explicit(&g_waiting, memory_order_relaxed) > 0)
        atomic_fetch_sub_explicit(&g_waiting, 1, memory_order_relaxed);
    counter_add(&g_running, 1);
    if (queue_s >= 0.0) hist_observe(&g_hists[H_QUEUE], queue_s);
}

void cwick_metrics_request_refuse(const char *reason) {
    (void)reason;
    if (atomic_load_explicit(&g_waiting, memory_order_relaxed) > 0)
        atomic_fetch_sub_explicit(&g_waiting, 1, memory_order_relaxed);
    counter_add(&m_requests_refused, 1);
}

void cwick_metrics_request_error(const char *kind) {
    if (atomic_load_explicit(&g_waiting, memory_order_relaxed) > 0)
        atomic_fetch_sub_explicit(&g_waiting, 1, memory_order_relaxed);
    counter_add(&m_requests_failed, 1);
    (void)kind;
}

/* Same as above, but for a request that already got a slot: every early
 * return in run_generation() has to release `running` as surely as the
 * success path's request_finish() does. Pre-admit refusals must NOT call
 * this -- they never incremented the gauge. */
void cwick_metrics_request_error_admitted(const char *kind) {
    if (atomic_load_explicit(&g_running, memory_order_relaxed) > 0)
        atomic_fetch_sub_explicit(&g_running, 1, memory_order_relaxed);
    cwick_metrics_request_error(kind);
}

void cwick_metrics_observe_ttft(double seconds) {
    hist_observe(&g_hists[H_TTFT], seconds);
}

void cwick_metrics_empty_answer(void) {
    counter_add(&m_empty_answers, 1);
}

void cwick_metrics_rt_session(void) { counter_add(&m_rt_sessions, 1); }

void cwick_metrics_rt_observe(const cwick_rt_turn_metrics *m) {
    if (!m) return;
    counter_add(&m_rt_turns, 1);
    if (m->cancelled) counter_add(&m_rt_cancelled, 1);
    gauge_add(&m_rt_ear_bits, m->ear_s);
    gauge_add(&m_rt_prefill_bits, m->prefill_s);
    gauge_add(&m_rt_decode_bits, m->decode_s);
    gauge_add(&m_rt_talker_bits, m->talker_s);
    gauge_add(&m_rt_turn_bits, m->turn_s);
    gauge_add(&m_rt_first_bits, m->first_audio_s);
    gauge_add(&m_rt_audio_in_bits, m->audio_in_s);
    gauge_add(&m_rt_audio_out_bits, m->audio_out_s);
    counter_add(&m_rt_prompt_tokens, m->prompt_tokens);
    counter_add(&m_rt_reply_tokens, m->reply_tokens);
    counter_add(&m_rt_speech_tokens, m->speech_tokens);
    counter_add(&m_rt_audio_tokens, m->audio_tokens);
    counter_add(&m_rt_out_samples, m->out_samples);
    atomic_store_explicit(&g_rt_last_turn_bits, d2u(m->turn_s), memory_order_relaxed);
    atomic_store_explicit(&g_rt_last_first_bits, d2u(m->first_audio_s),
                          memory_order_relaxed);
    atomic_store_explicit(&g_rt_last_audio_out_bits, d2u(m->audio_out_s),
                          memory_order_relaxed);
}

void cwick_metrics_video_start(int done, int total) {
    atomic_store_explicit(&g_video_dit_done, done > 0 ? (uint64_t)done : 0,
                          memory_order_relaxed);
    atomic_store_explicit(&g_video_dit_total, total > 0 ? (uint64_t)total : 0,
                          memory_order_relaxed);
}

void cwick_metrics_video_step(int done, int total) {
    if (done > 0)
        atomic_store_explicit(&g_video_dit_done, (uint64_t)done,
                              memory_order_relaxed);
    if (total > 0)
        atomic_store_explicit(&g_video_dit_total, (uint64_t)total,
                              memory_order_relaxed);
}

void cwick_metrics_video_observe(const cwick_video_job_metrics *m) {
    if (!m) return;
    /* Count jobs at completion, not at DiT entry: a text-encode failure never
     * reaches the sampler and would otherwise add to failed_total without
     * adding to jobs_total. */
    counter_add(&m_video_jobs, 1);
    atomic_store_explicit(&g_video_dit_done, 0, memory_order_relaxed);
    atomic_store_explicit(&g_video_dit_total, 0, memory_order_relaxed);
    atomic_store_explicit(&g_video_last_total_bits, d2u(m->total_s),
                          memory_order_relaxed);
    if (m->success) counter_add(&m_video_succeeded, 1);
    else counter_add(&m_video_failed, 1);
    if (m->first_frame) counter_add(&m_video_first_frame, 1);
    if (m->suspect_noise) counter_add(&m_video_suspect_noise, 1);
    gauge_add(&m_video_text_bits, m->text_s);
    gauge_add(&m_video_pack_bits, m->pack_s);
    gauge_add(&m_video_encode_bits, m->encode_s);
    gauge_add(&m_video_dit_bits, m->dit_s);
    gauge_add(&m_video_vae_bits, m->vae_s);
    gauge_add(&m_video_avae_bits, m->audio_vae_s);
    gauge_add(&m_video_mux_bits, m->mux_s);
    gauge_add(&m_video_load_bits, m->load_s);
    gauge_add(&m_video_total_bits, m->total_s);
    counter_add(&m_video_frames, m->frames);
    counter_add(&m_video_bytes, m->bytes);
    counter_add(&m_video_video_tokens, m->video_tokens);
    counter_add(&m_video_audio_tokens, m->audio_tokens);
}

static int music_phase_id(const char *phase) {
    static const char *const names[] = {
        "idle", MUSIC_PHASE_LOAD, MUSIC_PHASE_TOKENIZE, MUSIC_PHASE_REFERENCE,
        MUSIC_PHASE_GLOBAL, MUSIC_PHASE_DEPTH, MUSIC_PHASE_CONDITION,
        MUSIC_PHASE_FLOW, MUSIC_PHASE_VOCODER, MUSIC_PHASE_WAV,
        MUSIC_PHASE_ABC, MUSIC_PHASE_SEMANTIC, MUSIC_PHASE_NAR, MUSIC_PHASE_VAE,
        "done", "error"
    };
    for (int i = 0; i < (int)(sizeof(names) / sizeof(names[0])); i++)
        if (strcmp(phase ? phase : "", names[i]) == 0) return i;
    return -1;
}

void cwick_metrics_music_accept(bool cover, bool instrumental) {
    counter_add(&m_music_accepted, 1);
    counter_add(cover ? &m_music_cover : &m_music_generate, 1);
    counter_add(instrumental ? &m_music_instrumental : &m_music_vocal, 1);
}

void cwick_metrics_music_dense_lyrics(void) {
    counter_add(&m_music_dense_lyrics, 1);
}

void cwick_metrics_music_progress(const char *phase, int64_t done, int64_t total,
                                  double frac) {
    int id = music_phase_id(phase);
    if (id >= 0) atomic_store_explicit(&g_music_phase, (uint64_t)id,
                                      memory_order_relaxed);
    if (phase && (strcmp(phase, MUSIC_PHASE_FLOW) == 0 ||
                  strcmp(phase, MUSIC_PHASE_SEMANTIC) == 0 ||
                  strcmp(phase, MUSIC_PHASE_NAR) == 0 ||
                  strcmp(phase, MUSIC_PHASE_VAE) == 0)) {
        if (done >= 0) atomic_store_explicit(&g_music_done, (uint64_t)done,
                                            memory_order_relaxed);
        if (total >= 0) atomic_store_explicit(&g_music_total, (uint64_t)total,
                                              memory_order_relaxed);
    }
    if (isfinite(frac)) {
        if (frac < 0) frac = 0;
        if (frac > 1) frac = 1;
        atomic_store_explicit(&g_music_frac_bits, d2u(frac),
                              memory_order_relaxed);
    }
}

void cwick_metrics_music_observe(const music_timing *tim,
                                 cwick_music_outcome outcome) {
    if (!tim) return;
    counter_add(&m_music_completed, 1);
    int backend = tim->backend == MUSIC_BACKEND_YUE2 ? 1 : 0;
    counter_add(&m_music_model_completed[backend], 1);
    if (outcome == CWICK_MUSIC_SUCCEEDED) {
        counter_add(&m_music_succeeded, 1);
        counter_add(&m_music_model_succeeded[backend], 1);
    } else if (outcome == CWICK_MUSIC_CANCELLED) {
        counter_add(&m_music_cancelled, 1);
        counter_add(&m_music_model_cancelled[backend], 1);
    } else {
        counter_add(&m_music_failed, 1);
        counter_add(&m_music_model_failed[backend], 1);
    }
    if (tim->ended_early) counter_add(&m_music_ended_early, 1);
    if (tim->ar_attempts > 1)
        counter_add(&m_music_ar_retries, (uint64_t)(tim->ar_attempts - 1));
    atomic_store_explicit(&g_music_last_ar_attempts, tim->ar_attempts, memory_order_relaxed);

    gauge_add(&m_music_load_bits, tim->load_ms / 1000.0);
    gauge_add(&m_music_tokenize_bits, tim->tokenize_ms / 1000.0);
    gauge_add(&m_music_reference_bits, tim->reference_encode_ms / 1000.0);
    gauge_add(&m_music_global_bits, tim->global_lm_ms / 1000.0);
    gauge_add(&m_music_depth_bits, tim->depth_ms / 1000.0);
    gauge_add(&m_music_condition_bits, tim->condition_ms / 1000.0);
    gauge_add(&m_music_flow_bits, tim->flow_ms / 1000.0);
    gauge_add(&m_music_vocoder_bits, tim->vocoder_ms / 1000.0);
    gauge_add(&m_music_wav_bits, tim->wav_ms / 1000.0);
    gauge_add(&m_music_total_bits, tim->total_ms / 1000.0);
    {
        const double stages[] = {
            tim->load_ms, tim->tokenize_ms, tim->reference_encode_ms,
            tim->global_lm_ms, tim->depth_ms, tim->condition_ms,
            tim->flow_ms, tim->vocoder_ms, tim->wav_ms,
            tim->abc_ms, tim->semantic_ms, tim->nar_ms, tim->vae_ms,
            tim->total_ms
        };
        for (size_t i = 0; i < sizeof(stages) / sizeof(stages[0]); i++)
            gauge_add(&m_music_model_stage_bits[backend][i], stages[i] / 1000.0);
    }
    atomic_store_explicit(&g_music_last_total_bits, d2u(tim->total_ms / 1000.0),
                          memory_order_relaxed);

    double output_rate = tim->output_rate > 0 ? (double)tim->output_rate : MUSIC_SAMPLE_RATE;
    double seconds = output_rate > 0.0
                   ? (double)tim->audio_samples / output_rate : 0.0;
    atomic_store_explicit(&g_music_last_seconds_bits, d2u(seconds),
                          memory_order_relaxed);
    double requested_seconds = tim->requested_seconds > 0
                             ? (double)tim->requested_seconds
                             : (double)tim->requested_frames / 25.0;
    double duration_ratio = requested_seconds > 0.0 ? seconds / requested_seconds : 0.0;
    atomic_store_explicit(&g_music_last_ratio_bits, d2u(duration_ratio),
                          memory_order_relaxed);
    if (outcome == CWICK_MUSIC_SUCCEEDED && duration_ratio < 0.99)
        counter_add(&m_music_short, 1);
    gauge_add(&m_music_audio_seconds_bits, seconds);
    counter_add(&m_music_samples, tim->audio_samples);
    counter_add(&m_music_bytes, tim->output_bytes);
    counter_add(&m_music_prompt_tokens, tim->prompt_tokens);
    counter_add(&m_music_frames, tim->frames);
    counter_add(&m_music_steps, tim->flow_steps);
    atomic_store_explicit(&g_music_last_frames, tim->frames, memory_order_relaxed);
    atomic_store_explicit(&g_music_last_requested_frames, tim->requested_frames,
                          memory_order_relaxed);

    atomic_store_explicit(&g_music_done, 0, memory_order_relaxed);
    atomic_store_explicit(&g_music_total, 0, memory_order_relaxed);
    atomic_store_explicit(&g_music_phase,
                          (uint64_t)(outcome == CWICK_MUSIC_SUCCEEDED
                                     ? music_phase_id("done")
                                     : outcome == CWICK_MUSIC_CANCELLED
                                       ? music_phase_id("idle")
                                       : music_phase_id("error")),
                          memory_order_relaxed);
    atomic_store_explicit(&g_music_frac_bits, d2u(outcome == CWICK_MUSIC_SUCCEEDED
                                                  ? 1.0 : 0.0),
                          memory_order_relaxed);
}

void cwick_metrics_request_finish(int64_t prompt_tokens, int64_t gen_tokens,
                                 double prefill_s, double decode_s,
                                 double e2e_s, double ttft_s,
                                 double max_new_tokens,
                                 const char *finish_reason, bool success) {
    (void)ttft_s;   /* TTFT is observed at first-token time, not here */
    if (atomic_load_explicit(&g_running, memory_order_relaxed) > 0)
        atomic_fetch_sub_explicit(&g_running, 1, memory_order_relaxed);
    if (atomic_load_explicit(&g_waiting, memory_order_relaxed) > 0)
        atomic_fetch_sub_explicit(&g_waiting, 1, memory_order_relaxed);

    /* Failures are not all the same: a request the client abandoned counts
     * as aborted too (that is where requests_aborted_total is meant to be
     * visible), a genuine error does not. */
    if (!success) {
        counter_add(&m_requests_failed, 1);
        if (finish_reason && strcmp(finish_reason, "abort") == 0)
            counter_add(&m_requests_aborted, 1);
        return;
    }
    counter_add(&m_requests_success, 1);

    /* The prompt counter carries the *full* prompt the client sent (what
     * vLLM's prompt_tokens_total means), including the part a prefix hit
     * replayed. The engine's own per-prefill add only saw the tokens it
     * actually computed, so a 499-token request with 498 replayed used to
     * land here as "1". Histograms keep observing the same full number. */
    if (prompt_tokens > 0)
        counter_add(&m_prompt_tokens, (uint64_t)prompt_tokens);

    const char *reason = finish_reason ? finish_reason : "stop";
    if (strcmp(reason, "length") == 0) counter_add(&m_finish_length, 1);
    else if (strcmp(reason, "abort") == 0) { counter_add(&m_finish_abort, 1);
                                             counter_add(&m_requests_aborted, 1); }
    else if (strcmp(reason, "loop") == 0) counter_add(&m_finish_loop, 1);
    else counter_add(&m_finish_stop, 1);

    hist_observe(&g_hists[H_E2E], e2e_s);
    hist_observe(&g_hists[H_PREFILL], prefill_s);
    hist_observe(&g_hists[H_DECODE], decode_s);
    hist_observe(&g_hists[H_PROMPT_TOKENS], (double)prompt_tokens);
    hist_observe(&g_hists[H_GEN_TOKENS], (double)gen_tokens);
    hist_observe(&g_hists[H_MAX_GEN_TOKENS], max_new_tokens);
    /* TTFT is *not* observed here: the server records it at the moment the
     * first token reaches the client (see cwick_metrics_observe_ttft), which
     * keeps the histogram live for streams that run for minutes. `ttft_s` is
     * accepted only so the signature mirrors the engine's own timings. */
    /* TPOT: mean over the decode steps actually run, which is the number the
     * engine already divides by for its own tok/s line. */
    if (decode_s > 0.0 && gen_tokens > 1)
        hist_observe(&g_hists[H_TPOT], decode_s / (double)(gen_tokens - 1));
}

void cwick_metrics_add_prompt_tokens(int64_t n) {
    counter_add(&m_prompt_tokens, n > 0 ? (uint64_t)n : 0);
}
void cwick_metrics_add_generation_tokens(int64_t n) {
    counter_add(&m_generation_tokens, n > 0 ? (uint64_t)n : 0);
}
void cwick_metrics_undo_internal_tokens(int64_t gen_tokens) {
    /* Startup warmup goes through cwick_engine_generate, the same live path
     * as client traffic, so its tokens were added to generation_tokens_total.
     * They are not served to any client and must not appear in vLLM's counter.
     * Subtract exactly what was added, saturating at zero so a call with no
     * matching add (or a second call) can never wrap the counter to ~2^64.
     * Prompt tokens and histograms are untouched: warmup never reaches
     * request_finish, which is the only place those are recorded. */
    if (gen_tokens > 0) {
        uint64_t v = (uint64_t)gen_tokens, old = atomic_load_explicit(&m_generation_tokens, memory_order_relaxed);
        while (old > 0 && !atomic_compare_exchange_weak_explicit(
                   &m_generation_tokens, &old, old > v ? old - v : 0,
                   memory_order_relaxed, memory_order_relaxed)) {}
    }
}
void cwick_metrics_add_decode_steps(int64_t n) {
    counter_add(&m_decode_steps, n > 0 ? (uint64_t)n : 0);
}
void cwick_metrics_prefix_query(bool hit, int64_t reused) {
    counter_add(&m_pfx_queries, 1);
    if (hit) {
        counter_add(&m_pfx_hits, 1);
        if (reused > 0) counter_add(&m_pfx_reused, (uint64_t)reused);
    }
}

void cwick_metrics_observe_decode_step(double seconds) {
    hist_observe(&g_hists[H_STEP], seconds);
}

/* vLLM's iteration_tokens_total: one observation per engine iteration, with
 * the number of sequences (tokens) that iteration advanced. The single-slot
 * decode loop always passes 1; the batched path passes the live group size.
 * It used to be observed once per request in request_finish, which made the
 * histogram's count equal the request count rather than the step count. */
void cwick_metrics_observe_iteration_tokens(int64_t n) {
    if (n > 0) hist_observe(&g_hists[H_ITER], (double)n);
}

/* Mean seconds per decode step this process has measured, or 0 before there
 * is a single sample. Callers use it to turn a token budget into a wall-clock
 * estimate -- see the uncapped-max_tokens warning in engine.c, where a request
 * that omitted max_tokens is about to be handed a context-sized budget. */
double cwick_metrics_decode_step_mean_seconds(void) {
    cwick_hist *h = &g_hists[H_STEP];
    uint64_t n = atomic_load_explicit(&h->total, memory_order_relaxed);
    if (n == 0) return 0.0;
    double s = gauge_get(&h->sum_bits);
    return s > 0.0 ? s / (double)n : 0.0;
}

void cwick_metrics_set_stream(const cwick_stream *s) { g_stream = s; }
void cwick_metrics_set_memory_ceiling(uint64_t bytes) { g_ceiling = bytes; }
void cwick_metrics_set_model_residency(uint64_t weight_bytes,
                                       uint64_t resident_bytes,
                                       uint64_t target_bytes, int wired) {
    g_model_weight_bytes = weight_bytes;
    g_model_resident_bytes = resident_bytes;
    g_model_target_bytes = target_bytes;
    g_model_wired = wired ? 1 : 0;
}
void cwick_metrics_set_context_window(int64_t tokens) {
    g_context_window = tokens > 0 ? (uint64_t)tokens : 0;
}
void cwick_metrics_set_requests_running(int64_t n) {
    g_running = n > 0 ? (uint64_t)n : 0;
}

void cwick_metrics_set_prefill(int64_t done_tokens, int64_t total_tokens,
                              int64_t layer, int64_t nlayer) {
    g_pf_done   = done_tokens  > 0 ? (uint64_t)done_tokens  : 0;
    g_pf_total  = total_tokens > 0 ? (uint64_t)total_tokens : 0;
    g_pf_layer  = layer  > 0 ? (uint64_t)layer  : 0;
    /* nlayer is the checkpoint's layer count and is identical every time it is
     * passed; 0 means "not stated" (an idle tick), which must not erase the
     * value init already published. */
    if (nlayer > 0) g_pf_layers = (uint64_t)nlayer;
}

/* ------------------------------------------------------------------ */
/* Rendering                                                           */
/* ------------------------------------------------------------------ */
typedef struct { char *p; size_t len, cap; } cwick_buf;

static void buf_reserve(cwick_buf *b, size_t extra) {
    if (b->len + extra + 1 <= b->cap) return;
    size_t cap = b->cap ? b->cap : 4096;
    while (b->len + extra + 1 > cap) cap *= 2;
    char *np = realloc(b->p, cap);
    if (!np) return;                 /* out of memory: drop the tail silently */
    b->p = np;
    b->cap = cap;
}
static void buf_addf(cwick_buf *b, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    char tmp[512];
    int n = vsnprintf(tmp, sizeof(tmp), fmt, ap);
    va_end(ap);
    if (n <= 0) return;
    if ((size_t)n < sizeof(tmp)) {
        buf_reserve(b, (size_t)n);
        if (!b->p) return;
        memcpy(b->p + b->len, tmp, (size_t)n);
        b->len += (size_t)n;
        b->p[b->len] = '\0';
        return;
    }
    buf_reserve(b, (size_t)n + 1);
    if (!b->p) return;
    va_start(ap, fmt);
    vsnprintf(b->p + b->len, (size_t)n + 1, fmt, ap);
    va_end(ap);
    b->len += (size_t)n;
}

/* Prometheus label escaping: backslash, quote and newline, per the text
 * format spec. Everything else (including UTF-8 model names) passes through. */
static void buf_label_escape(cwick_buf *b, const char *s) {
    for (const char *c = s; *c; c++) {
        if (*c == '\\') buf_addf(b, "\\\\");
        else if (*c == '"') buf_addf(b, "\\\"");
        else if (*c == '\n') buf_addf(b, "\\n");
        else buf_addf(b, "%c", *c);
    }
}

static void emit_help_type(cwick_buf *b, const char *name, const char *help,
                           const char *type) {
    buf_addf(b, "# HELP %s %s\n# TYPE %s %s\n", name, help, name, type);
}
static void emit_counter(cwick_buf *b, const char *name, const char *help,
                         uint64_t v) {
    emit_help_type(b, name, help, "counter");
    buf_addf(b, "%s %llu\n", name, (unsigned long long)v);
}
static void emit_gauge(cwick_buf *b, const char *name, const char *help,
                       double v) {
    emit_help_type(b, name, help, "gauge");
    buf_addf(b, "%s %.6g\n", name, v);
}
static void emit_gauge_i(cwick_buf *b, const char *name, const char *help,
                         uint64_t v) {
    emit_help_type(b, name, help, "gauge");
    buf_addf(b, "%s %llu\n", name, (unsigned long long)v);
}
static void emit_info(cwick_buf *b, const char *name, const char *help,
                      const char *labels) {
    emit_help_type(b, name, help, "gauge");
    buf_addf(b, "%s{%s} 1\n", name, labels);
}

/* Pull the live numbers out of the stream before rendering: the expert cache
 * is the one thing that changes between scrapes without a request. */
static void sample_stream(void) {
    if (!g_stream) return;
    uint64_t bytes = 0, reads = 0, hits = 0, misses = 0;
    cwick_stream_stats(g_stream, &bytes, &reads, &hits, &misses);
    m_expert_bytes = bytes;
    m_expert_reads = reads;
    m_expert_hits = hits;
    m_expert_misses = misses;
    g_expert_used = cwick_stream_cache_used(g_stream);
    g_expert_cap = cwick_stream_cache_cap(g_stream);
}

char *cwick_metrics_render(size_t *out_len) {
    sample_stream();

    cwick_buf b;
    memset(&b, 0, sizeof(b));
    buf_reserve(&b, 8192);

    const char *model = g_info.model ? g_info.model : "unknown";
    /* Read the backend at scrape time, not just at init. The GPU path can be
     * turned off after startup (an explicit --backend arrives with the CLI, an
     * autotune can decide the CPU pool wins, a failed device drops the whole
     * path), and a dashboard that keeps reporting the value captured twenty
     * seconds into boot is worse than no label: a run observed at 1.3 tok/s
     * showed backend="cpu" while the same log said the Metal backend was up,
     * and there was no way to tell which of the two was stale. The predicate is
     * cached inside metal.c, so this costs a load, not a device probe. */
    const char *backend = (atomic_load_explicit(&g_ik_gpu_calls, memory_order_relaxed) > 0 ||
                           cwick_metal_gemv_on_gpu()) ? "metal" : "cpu";

    /* ---- static configuration (vLLM's *info* pattern) ---- */
    buf_reserve(&b, 1024);
    {
        cwick_buf lb;
        memset(&lb, 0, sizeof(lb));
        buf_addf(&lb, "model=\"");
        buf_label_escape(&lb, model);
        buf_addf(&lb, "\",backend=\"");
        buf_label_escape(&lb, backend);
        buf_addf(&lb, "\",spine=\"");
        buf_label_escape(&lb, g_info.spine ? g_info.spine : "bf16");
        buf_addf(&lb, "\",max_context=\"%lld\",num_layers=\"%lld\","
                      "num_experts=\"%lld\",experts_per_token=\"%lld\"",
                 (long long)g_info.max_context, (long long)g_info.num_layers,
                 (long long)g_info.num_experts,
                 (long long)g_info.experts_per_token);
        emit_info(&b, "cwick:model_info",
                  "Static description of the last successfully loaded checkpoint.", lb.p);
        free(lb.p);
    }
    /* A scraper that only reads model_info sees the previous checkpoint's
     * name forever, even after a failed switch left the instance answering
     * 503. Publishing the live bit next to it keeps that distinction visible
     * without renaming the older metric. */
    emit_help_type(&b, "cwick:model_loaded",
                   "1 when a checkpoint is resident and can serve requests; "
                   "0 when a model switch left no checkpoint loaded (503).",
                   "gauge");
    buf_addf(&b, "cwick:model_loaded{model=\"");
    buf_label_escape(&b, model);
    buf_addf(&b, "\"} %llu\n",
             (unsigned long long)atomic_load_explicit(&g_model_loaded,
                                                      memory_order_relaxed));

    /* ---- request counters (vLLM names) ---- */
    emit_counter(&b, "vllm:prompt_tokens_total",
                 "Number of prefill tokens processed.",
                 atomic_load_explicit(&m_prompt_tokens, memory_order_relaxed));
    emit_counter(&b, "vllm:generation_tokens_total",
                 "Number of generation tokens processed.",
                 atomic_load_explicit(&m_generation_tokens, memory_order_relaxed));
    emit_counter(&b, "vllm:request_success_total",
                 "Number of finished requests (all finish reasons).",
                 atomic_load_explicit(&m_requests_success, memory_order_relaxed));

    /* finish-reason breakdown, as vLLM labels it */
    emit_help_type(&b, "vllm:request_success_by_reason_total",
                   "Number of finished requests by finish reason.", "counter");
    buf_addf(&b, "vllm:request_success_by_reason_total{finished_reason=\"stop\"} %llu\n",
             (unsigned long long)atomic_load_explicit(&m_finish_stop,
                                                      memory_order_relaxed));
    buf_addf(&b, "vllm:request_success_by_reason_total{finished_reason=\"length\"} %llu\n",
             (unsigned long long)atomic_load_explicit(&m_finish_length,
                                                      memory_order_relaxed));
    buf_addf(&b, "vllm:request_success_by_reason_total{finished_reason=\"abort\"} %llu\n",
             (unsigned long long)atomic_load_explicit(&m_finish_abort,
                                                      memory_order_relaxed));
    /* loop is not in vLLM's vocabulary: it is the loop guard's early stop,
     * invisible as plain "stop" even though it is the quality signal that
     * matters most (a generation half wasted on a repetition). */
    buf_addf(&b, "vllm:request_success_by_reason_total{finished_reason=\"loop\"} %llu\n",
             (unsigned long long)atomic_load_explicit(&m_finish_loop,
                                                      memory_order_relaxed));

    emit_counter(&b, "vllm:request_failure_total",
                 "Number of requests that ended in an error.",
                 atomic_load_explicit(&m_requests_failed, memory_order_relaxed)
                 + atomic_load_explicit(&m_requests_refused, memory_order_relaxed));
    emit_counter(&b, "vllm:num_preemptions_total",
                 "Number of preemptions (always 0: cwick runs one request at a "
                 "time and never preempts).", 0);
    /* Real counters since the prefix cache landed (see src/pfx.c): every
     * request is looked up, and a hit skips the prefill of the matched
     * tokens. Names match vLLM so an existing dashboard panel works. */
    emit_counter(&b, "vllm:prefix_cache_queries_total",
                 "Prompt prefix lookups against the prefix cache.",
                 atomic_load_explicit(&m_pfx_queries, memory_order_relaxed));
    emit_counter(&b, "vllm:prefix_cache_hits_total",
                 "Lookups served by a cached prefix (those tokens were not "
                 "prefilled again).",
                 atomic_load_explicit(&m_pfx_hits, memory_order_relaxed));
    emit_counter(&b, "cwick:prefix_tokens_reused_total",
                 "Prompt tokens skipped because a cached prefix covered them.",
                 atomic_load_explicit(&m_pfx_reused, memory_order_relaxed));

    /* ---- expert residency: NOT a vLLM prefix/KV cache ----
     * These used to be emitted as `vllm:gpu_prefix_cache_*`, which made any
     * standard vLLM panel report the expert hit rate as "GPU prefix cache hit
     * rate" -- a number that has nothing to do with prompt-prefix reuse (that
     * is `vllm:prefix_cache_*` above). They are cwick-specific, so they are
     * named that way and no longer shadow a vLLM metric. */
    uint64_t hits = atomic_load_explicit(&m_expert_hits, memory_order_relaxed);
    uint64_t misses = atomic_load_explicit(&m_expert_misses, memory_order_relaxed);
    emit_counter(&b, "cwick:ik_gpu_linear_calls_total",
                 "Inkling linear projections completed by Metal.",
                 atomic_load_explicit(&g_ik_gpu_calls, memory_order_relaxed));
    emit_counter(&b, "cwick:expert_cache_queries_total",
                 "Expert-weight lookups (hits + misses).", hits + misses);
    emit_counter(&b, "cwick:expert_cache_hits_total",
                 "Expert matrices served from the pinned RAM cache.", hits);
    emit_counter(&b, "cwick:expert_cache_misses_total",
                 "Expert matrices read from SSD.", misses);
    emit_counter(&b, "cwick:expert_reads_total",
                 "Expert matrix reads issued.",
                 atomic_load_explicit(&m_expert_reads, memory_order_relaxed));
    emit_counter(&b, "cwick:expert_bytes_streamed_total",
                 "Bytes streamed off SSD for expert weights.",
                 atomic_load_explicit(&m_expert_bytes, memory_order_relaxed));
    emit_counter(&b, "cwick:decode_steps_total",
                 "Decode forward steps executed.",
                 atomic_load_explicit(&m_decode_steps, memory_order_relaxed));
    emit_counter(&b, "cwick:requests_refused_total",
                 "Requests refused while another generation was running.",
                 atomic_load_explicit(&m_requests_refused, memory_order_relaxed));
    emit_counter(&b, "cwick:requests_aborted_total",
                 "Requests abandoned by the client or stopped by Ctrl+C.",
                 atomic_load_explicit(&m_requests_aborted, memory_order_relaxed));
    /* The one failure mode that looks like a success on every other metric:
     * HTTP 200, finish_reason "stop", request_success_total +1, and an empty
     * `content`. A model that stops inside its thinking block lands here. */
    emit_counter(&b, "cwick:empty_answers_total",
                 "Requests that generated tokens but returned neither content "
                 "nor a tool call (the generation stopped inside the thinking "
                 "block, or ran out of budget there).",
                 atomic_load_explicit(&m_empty_answers, memory_order_relaxed));

    /* ---- realtime speech turns ---- */
    emit_counter(&b, "cwick:realtime_sessions_total",
                 "WebSocket sessions accepted on /v1/realtime.",
                 atomic_load_explicit(&m_rt_sessions, memory_order_relaxed));
    emit_counter(&b, "cwick:realtime_turns_total",
                 "Speech turns that reached a summary line.",
                 atomic_load_explicit(&m_rt_turns, memory_order_relaxed));
    emit_counter(&b, "cwick:realtime_cancelled_total",
                 "Speech turns cut short by barge-in or an explicit cancel.",
                 atomic_load_explicit(&m_rt_cancelled, memory_order_relaxed));
    emit_help_type(&b, "cwick:realtime_stage_seconds_total",
                   "Wall seconds accumulated per pipeline stage. `decode` "
                   "overlaps `talker` because synthesis runs inside the decode "
                   "loop at sentence boundaries.", "counter");
    {
        static const struct { const char *name; _Atomic uint64_t *p; } stage[] = {
            { "ear", &m_rt_ear_bits }, { "prefill", &m_rt_prefill_bits },
            { "decode", &m_rt_decode_bits }, { "talker", &m_rt_talker_bits },
            { "turn", &m_rt_turn_bits },
        };
        for (size_t i = 0; i < sizeof(stage) / sizeof(stage[0]); i++)
            buf_addf(&b, "cwick:realtime_stage_seconds_total{stage=\"%s\"} %.6g\n",
                     stage[i].name, gauge_get(stage[i].p));
    }
    emit_gauge(&b, "cwick:realtime_audio_in_seconds",
               "Cumulative 16 kHz audio accepted from clients, in seconds.",
               gauge_get(&m_rt_audio_in_bits));
    emit_gauge(&b, "cwick:realtime_audio_out_seconds",
               "Cumulative 24 kHz speech sent to clients, in seconds.",
               gauge_get(&m_rt_audio_out_bits));
    emit_counter(&b, "cwick:realtime_pcm_samples_total",
                 "24 kHz PCM samples sent to clients.",
                 atomic_load_explicit(&m_rt_out_samples, memory_order_relaxed));
    emit_counter(&b, "cwick:realtime_audio_tokens_total",
                 "Projected audio rows placed at <|audio|> positions.",
                 atomic_load_explicit(&m_rt_audio_tokens, memory_order_relaxed));
    emit_counter(&b, "cwick:realtime_prompt_tokens_total",
                 "Decoder positions prefilled for speech turns.",
                 atomic_load_explicit(&m_rt_prompt_tokens, memory_order_relaxed));
    emit_counter(&b, "cwick:realtime_reply_tokens_total",
                 "Decoder tokens sampled for speech turns.",
                 atomic_load_explicit(&m_rt_reply_tokens, memory_order_relaxed));
    emit_counter(&b, "cwick:realtime_speech_tokens_total",
                 "Talker LM tokens decoded for speech turns.",
                 atomic_load_explicit(&m_rt_speech_tokens, memory_order_relaxed));
    emit_gauge(&b, "cwick:realtime_last_turn_seconds",
               "Wall seconds of the most recent speech turn.",
               u2d(atomic_load_explicit(&g_rt_last_turn_bits, memory_order_relaxed)));
    emit_gauge(&b, "cwick:realtime_last_first_audio_seconds",
               "Commit-to-first-audio delay of the most recent speech turn.",
               u2d(atomic_load_explicit(&g_rt_last_first_bits, memory_order_relaxed)));
    emit_gauge(&b, "cwick:realtime_last_audio_out_seconds",
               "Spoken seconds in the most recent speech turn.",
               u2d(atomic_load_explicit(&g_rt_last_audio_out_bits, memory_order_relaxed)));
    {
        double turn = u2d(atomic_load_explicit(&g_rt_last_turn_bits,
                                               memory_order_relaxed));
        double out = u2d(atomic_load_explicit(&g_rt_last_audio_out_bits,
                                              memory_order_relaxed));
        emit_gauge(&b, "cwick:realtime_last_rtf",
                   "Real-time factor of the most recent turn: spoken seconds "
                   "divided by wall seconds. Below 1 means the answer took "
                   "longer to produce than to listen to.",
                   turn > 0 ? out / turn : 0.0);
    }

    /* ---- video generation jobs ---- */
    emit_counter(&b, "cwick:video_jobs_total",
                 "Video jobs that entered the sampling phase.",
                 atomic_load_explicit(&m_video_jobs, memory_order_relaxed));
    emit_counter(&b, "cwick:video_jobs_succeeded_total",
                 "Video jobs that produced an mp4.",
                 atomic_load_explicit(&m_video_succeeded, memory_order_relaxed));
    emit_counter(&b, "cwick:video_jobs_failed_total",
                 "Video jobs that failed after reaching the sampler.",
                 atomic_load_explicit(&m_video_failed, memory_order_relaxed));
    emit_counter(&b, "cwick:video_first_frame_jobs_total",
                 "Jobs whose uploaded image was encoded into latent step 0.",
                 atomic_load_explicit(&m_video_first_frame, memory_order_relaxed));
    emit_counter(&b, "cwick:video_suspect_noise_jobs_total",
                 "Jobs whose generated latent step stayed at white-noise-level "
                 "spatial correlation despite producing an mp4. A non-zero "
                 "value means the sampler, not the muxer, needs attention.",
                 atomic_load_explicit(&m_video_suspect_noise, memory_order_relaxed));
    emit_help_type(&b, "cwick:video_stage_seconds_total",
                   "Wall seconds accumulated per pipeline stage across all "
                   "finished jobs. `encode` is the reference-image VAE pass "
                   "and is zero for text-only jobs.", "counter");
    {
        static const struct { const char *name; _Atomic uint64_t *p; } stage[] = {
            { "text", &m_video_text_bits }, { "pack", &m_video_pack_bits },
            { "encode", &m_video_encode_bits }, { "dit", &m_video_dit_bits },
            { "vae", &m_video_vae_bits }, { "audio_vae", &m_video_avae_bits },
            { "mux", &m_video_mux_bits }, { "load", &m_video_load_bits },
            { "total", &m_video_total_bits },
        };
        for (size_t i = 0; i < sizeof(stage) / sizeof(stage[0]); i++)
            buf_addf(&b, "cwick:video_stage_seconds_total{stage=\"%s\"} %.6g\n",
                     stage[i].name, gauge_get(stage[i].p));
    }
    emit_gauge_i(&b, "cwick:video_dit_steps_done",
                 "Sampling steps completed in the current job; 0 when idle.",
                 atomic_load_explicit(&g_video_dit_done, memory_order_relaxed));
    emit_gauge_i(&b, "cwick:video_dit_steps_total",
                 "Sampling steps planned for the current job; 0 when idle.",
                 atomic_load_explicit(&g_video_dit_total, memory_order_relaxed));
    emit_gauge(&b, "cwick:video_last_total_seconds",
               "Wall seconds of the most recent finished job.",
               u2d(atomic_load_explicit(&g_video_last_total_bits,
                                        memory_order_relaxed)));
    emit_counter(&b, "cwick:video_frames_total",
                 "Frames emitted by finished jobs.",
                 atomic_load_explicit(&m_video_frames, memory_order_relaxed));
    emit_counter(&b, "cwick:video_bytes_total",
                 "Mp4 bytes produced by finished jobs.",
                 atomic_load_explicit(&m_video_bytes, memory_order_relaxed));
    emit_help_type(&b, "cwick:video_tokens_total",
                   "Transformer tokens by kind, summed over finished jobs.",
                   "counter");
    buf_addf(&b, "cwick:video_tokens_total{kind=\"video\"} %llu\n",
             (unsigned long long)atomic_load_explicit(&m_video_video_tokens,
                                                      memory_order_relaxed));
    buf_addf(&b, "cwick:video_tokens_total{kind=\"audio\"} %llu\n",
             (unsigned long long)atomic_load_explicit(&m_video_audio_tokens,
                                                      memory_order_relaxed));

    /* ---- music generation jobs ---- */
    emit_counter(&b, "cwick:music_jobs_accepted_total",
                 "Fully validated music jobs accepted by /v1/generate.",
                 atomic_load_explicit(&m_music_accepted, memory_order_relaxed));
    emit_counter(&b, "cwick:music_jobs_completed_total",
                 "Accepted music jobs that reached a terminal state.",
                 atomic_load_explicit(&m_music_completed, memory_order_relaxed));
    emit_counter(&b, "cwick:music_jobs_succeeded_total",
                 "Music jobs that produced a WAV.",
                 atomic_load_explicit(&m_music_succeeded, memory_order_relaxed));
    emit_counter(&b, "cwick:music_jobs_failed_total",
                 "Music jobs that failed.",
                 atomic_load_explicit(&m_music_failed, memory_order_relaxed));
    emit_counter(&b, "cwick:music_jobs_cancelled_total",
                 "Music jobs cancelled before completion.",
                 atomic_load_explicit(&m_music_cancelled, memory_order_relaxed));
    emit_counter(&b, "cwick:music_jobs_ended_early_total",
                 "Finished music jobs whose global LM stopped before the frame limit.",
                 atomic_load_explicit(&m_music_ended_early, memory_order_relaxed));
    emit_counter(&b, "cwick:music_ar_retries_total",
                 "Additional autoregressive attempts after an early audio-end token.",
                 atomic_load_explicit(&m_music_ar_retries, memory_order_relaxed));
    emit_counter(&b, "cwick:music_jobs_short_total",
                 "Successful music jobs that produced less than 75 percent of the requested duration.",
                 atomic_load_explicit(&m_music_short, memory_order_relaxed));
    emit_counter(&b, "cwick:music_dense_lyrics_total",
                 "Accepted vocal jobs exceeding six sung characters or words per second.",
                 atomic_load_explicit(&m_music_dense_lyrics, memory_order_relaxed));
    emit_help_type(&b, "cwick:music_tasks_total",
                   "Accepted music jobs by task.", "counter");
    buf_addf(&b, "cwick:music_tasks_total{task=\"generate\"} %llu\n",
             (unsigned long long)atomic_load_explicit(&m_music_generate,
                                                      memory_order_relaxed));
    buf_addf(&b, "cwick:music_tasks_total{task=\"cover\"} %llu\n",
             (unsigned long long)atomic_load_explicit(&m_music_cover,
                                                      memory_order_relaxed));
    emit_help_type(&b, "cwick:music_generation_modes_total",
                   "Accepted music jobs by requested vocal mode.", "counter");
    buf_addf(&b, "cwick:music_generation_modes_total{mode=\"vocal\"} %llu\n",
             (unsigned long long)atomic_load_explicit(&m_music_vocal,
                                                      memory_order_relaxed));
    buf_addf(&b, "cwick:music_generation_modes_total{mode=\"instrumental\"} %llu\n",
             (unsigned long long)atomic_load_explicit(&m_music_instrumental,
                                                      memory_order_relaxed));
    emit_help_type(&b, "cwick:music_stage_seconds_total",
                   "Wall seconds accumulated per music pipeline stage across "
                   "finished jobs.", "counter");
    {
        static const struct { const char *name; _Atomic uint64_t *p; } stage[] = {
            { "load", &m_music_load_bits }, { "tokenize", &m_music_tokenize_bits },
            { "reference_encode", &m_music_reference_bits },
            { "global_lm", &m_music_global_bits }, { "depth", &m_music_depth_bits },
            { "condition", &m_music_condition_bits }, { "flow", &m_music_flow_bits },
            { "vocoder", &m_music_vocoder_bits }, { "wav", &m_music_wav_bits },
            { "total", &m_music_total_bits },
        };
        for (size_t i = 0; i < sizeof(stage) / sizeof(stage[0]); i++)
            buf_addf(&b, "cwick:music_stage_seconds_total{stage=\"%s\"} %.6g\n",
                     stage[i].name, gauge_get(stage[i].p));
    }
    emit_gauge(&b, "cwick:music_last_total_seconds",
               "Wall seconds of the most recent finished music job.",
               u2d(atomic_load_explicit(&g_music_last_total_bits,
                                        memory_order_relaxed)));
    emit_gauge(&b, "cwick:music_last_output_seconds",
               "Audio duration of the most recent finished music job.",
               u2d(atomic_load_explicit(&g_music_last_seconds_bits,
                                        memory_order_relaxed)));
    emit_gauge(&b, "cwick:music_last_duration_ratio",
               "Produced audio duration divided by the requested duration.",
               u2d(atomic_load_explicit(&g_music_last_ratio_bits,
                                        memory_order_relaxed)));
    emit_gauge_i(&b, "cwick:music_last_frames",
                 "Global LM frames produced by the most recent finished music job.",
                 atomic_load_explicit(&g_music_last_frames, memory_order_relaxed));
    emit_gauge_i(&b, "cwick:music_last_requested_frames",
                 "Global LM frames requested by the most recent finished music job.",
                 atomic_load_explicit(&g_music_last_requested_frames, memory_order_relaxed));
    emit_gauge_i(&b, "cwick:music_last_ar_attempts",
                 "Autoregressive attempts used by the most recent finished music job.",
                 atomic_load_explicit(&g_music_last_ar_attempts, memory_order_relaxed));
    emit_gauge(&b, "cwick:music_progress",
               "Overall progress of the current music job, from 0 to 1.",
               u2d(atomic_load_explicit(&g_music_frac_bits,
                                        memory_order_relaxed)));
    emit_gauge_i(&b, "cwick:music_steps_done",
                 "Steps completed in the current music job; 0 when idle.",
                 atomic_load_explicit(&g_music_done, memory_order_relaxed));
    emit_gauge_i(&b, "cwick:music_steps_total",
                 "Steps planned in the current music job; 0 when idle.",
                 atomic_load_explicit(&g_music_total, memory_order_relaxed));
    {
        static const char *const phases[] = {
            "idle", MUSIC_PHASE_LOAD, MUSIC_PHASE_TOKENIZE, MUSIC_PHASE_REFERENCE,
            MUSIC_PHASE_GLOBAL, MUSIC_PHASE_DEPTH, MUSIC_PHASE_CONDITION,
            MUSIC_PHASE_FLOW, MUSIC_PHASE_VOCODER, MUSIC_PHASE_WAV,
            MUSIC_PHASE_ABC, MUSIC_PHASE_SEMANTIC, MUSIC_PHASE_NAR, MUSIC_PHASE_VAE,
            "done", "error"
        };
        uint64_t id = atomic_load_explicit(&g_music_phase, memory_order_relaxed);
        emit_help_type(&b, "cwick:music_phase_info",
                       "Current music pipeline phase.", "gauge");
        buf_addf(&b, "cwick:music_phase_info{phase=\"%s\"} 1\n",
                 phases[id < sizeof(phases) / sizeof(phases[0]) ? id : 0]);
    }
    emit_help_type(&b, "cwick:music_audio_seconds_total",
                   "Audio seconds produced by finished music jobs.", "counter");
    buf_addf(&b, "cwick:music_audio_seconds_total %.6g\n",
             gauge_get(&m_music_audio_seconds_bits));
    emit_counter(&b, "cwick:music_samples_total",
                 "Per-channel PCM samples produced by finished music jobs.",
                 atomic_load_explicit(&m_music_samples, memory_order_relaxed));
    emit_counter(&b, "cwick:music_bytes_total",
                 "WAV bytes produced by finished music jobs.",
                 atomic_load_explicit(&m_music_bytes, memory_order_relaxed));
    emit_counter(&b, "cwick:music_prompt_tokens_total",
                 "Text prompt tokens processed by finished music jobs.",
                 atomic_load_explicit(&m_music_prompt_tokens, memory_order_relaxed));
    emit_counter(&b, "cwick:music_frames_total",
                 "Audio frames processed by finished music jobs.",
                 atomic_load_explicit(&m_music_frames, memory_order_relaxed));
    emit_counter(&b, "cwick:music_steps_total",
                 "Flow steps performed by finished music jobs.",
                 atomic_load_explicit(&m_music_steps, memory_order_relaxed));
    emit_help_type(&b, "cwick:music_model_jobs_total",
                   "Terminal music jobs by model and outcome.", "counter");
    {
        static const char *const models[] = {MUSIC_SERVED_ID, MUSIC_YUE2_ID};
        for (int m = 0; m < 2; m++) {
            buf_addf(&b, "cwick:music_model_jobs_total{model=\"%s\",outcome=\"completed\"} %llu\n",
                     models[m], (unsigned long long)atomic_load_explicit(&m_music_model_completed[m], memory_order_relaxed));
            buf_addf(&b, "cwick:music_model_jobs_total{model=\"%s\",outcome=\"succeeded\"} %llu\n",
                     models[m], (unsigned long long)atomic_load_explicit(&m_music_model_succeeded[m], memory_order_relaxed));
            buf_addf(&b, "cwick:music_model_jobs_total{model=\"%s\",outcome=\"failed\"} %llu\n",
                     models[m], (unsigned long long)atomic_load_explicit(&m_music_model_failed[m], memory_order_relaxed));
            buf_addf(&b, "cwick:music_model_jobs_total{model=\"%s\",outcome=\"cancelled\"} %llu\n",
                     models[m], (unsigned long long)atomic_load_explicit(&m_music_model_cancelled[m], memory_order_relaxed));
        }
    }
    emit_help_type(&b, "cwick:music_model_stage_seconds_total",
                   "Wall seconds accumulated per music model and pipeline stage.",
                   "counter");
    {
        static const char *const stages[] = {
            "load", "tokenize", "reference_encode", "global_lm", "depth",
            "condition", "flow", "vocoder", "wav", "abc", "semantic",
            "nar", "vae", "total"
        };
        static const char *const models[] = {MUSIC_SERVED_ID, MUSIC_YUE2_ID};
        for (int m = 0; m < 2; m++)
            for (size_t s = 0; s < sizeof(stages) / sizeof(stages[0]); s++)
                buf_addf(&b, "cwick:music_model_stage_seconds_total{model=\"%s\",stage=\"%s\"} %.6g\n",
                         models[m], stages[s],
                         gauge_get(&m_music_model_stage_bits[m][s]));
    }

    /* ---- gauges ---- */
    uint64_t used = atomic_load_explicit(&g_expert_used, memory_order_relaxed);
    uint64_t cap = atomic_load_explicit(&g_expert_cap, memory_order_relaxed);
    emit_gauge_i(&b, "vllm:num_requests_running",
                 "Number of requests currently holding the generation slot.",
                 atomic_load_explicit(&g_running, memory_order_relaxed));
    emit_gauge_i(&b, "vllm:num_requests_waiting",
                 "Number of requests queued behind the generation slot.",
                 atomic_load_explicit(&g_waiting, memory_order_relaxed));
    emit_gauge_i(&b, "vllm:num_requests_swapped",
                 "Number of requests swapped out (always 0: no swapping).", 0);
    /* vLLM's `gpu_cache_usage_perc` is KV-cache occupancy; this is the pinned
     * expert arena, so it gets its own name instead of borrowing that one
     * (a vLLM panel would read 99.9% as "KV cache full, preemption imminent"). */
    emit_gauge(&b, "cwick:expert_cache_usage_perc",
               "Pinned expert-cache occupancy, 0..1.", cap ? (double)used / (double)cap : 0.0);
    emit_gauge_i(&b, "cwick:expert_cache_bytes",
                 "Bytes of expert weights currently pinned in RAM.", used);
    emit_gauge_i(&b, "cwick:expert_cache_cap_bytes",
                 "Expert-cache budget in bytes.", cap);
    emit_gauge_i(&b, "cwick:memory_ceiling_bytes",
                 "Hard ceiling cwick steers its RSS toward (--mem-fraction of "
                 "RAM). 0 means nothing is steered: no expert cache exists to "
                 "budget because the whole checkpoint is resident and wired.",
                 atomic_load_explicit(&g_ceiling, memory_order_relaxed));
    emit_gauge_i(&b, "cwick:model_weight_bytes",
                 "Weight bytes of the heaviest model stage currently mapped.",
                 atomic_load_explicit(&g_model_weight_bytes, memory_order_relaxed));
    emit_gauge_i(&b, "cwick:model_resident_bytes",
                 "Weight bytes faulted in and (when wired) pinned for the "
                 "heaviest stage.",
                 atomic_load_explicit(&g_model_resident_bytes, memory_order_relaxed));
    emit_gauge_i(&b, "cwick:model_target_bytes",
                 "Memory ceiling applied to the residency decision.",
                 atomic_load_explicit(&g_model_target_bytes, memory_order_relaxed));
    emit_gauge_i(&b, "cwick:model_wired",
                 "1 when the heaviest stage is wired against compression/swap.",
                 atomic_load_explicit(&g_model_wired, memory_order_relaxed));
    emit_gauge_i(&b, "cwick:context_window_tokens",
                 "Configured KV context window in tokens.",
                 atomic_load_explicit(&g_context_window, memory_order_relaxed));
    emit_gauge_i(&b, "cwick:prefill_tokens_total",
                 "Prompt tokens of the request currently prefilling (0 = idle).",
                 atomic_load_explicit(&g_pf_total, memory_order_relaxed));
    emit_gauge_i(&b, "cwick:prefill_tokens_done",
                 "Prompt tokens processed so far by the running prefill.",
                 atomic_load_explicit(&g_pf_done, memory_order_relaxed));
    emit_gauge_i(&b, "cwick:prefill_layer",
                 "1-based layer the running prefill is on (0 = idle).",
                 atomic_load_explicit(&g_pf_layer, memory_order_relaxed));
    emit_gauge_i(&b, "cwick:prefill_layers",
                 "Layers in the checkpoint (denominator for prefill_layer).",
                 atomic_load_explicit(&g_pf_layers, memory_order_relaxed));
    {
        uint64_t fp = cwick_process_footprint_bytes();
        g_rss = fp;
        emit_gauge_i(&b, "cwick:process_footprint_bytes",
                     "Physical footprint of the cwick process (resident + "
                     "compressed).", fp);
    }
    /* The memory plan promises the checkpoint's pages stay uncompressed and
     * unswapped. Startup logs that state once, but a scraper needs to keep
     * checking it for the whole lifetime of the process: swap can appear an
     * hour later, when another app on the same machine applies pressure.
     *
     * These are HOST-WIDE counters, not cwick's own -- vm.swapusage and
     * host_statistics64 have no per-process view. A nonzero swap_used on a
     * machine that already had swap before cwick started is not a violation;
     * what matters is the delta over a scrape window. The compressions and
     * swapouts counters are since boot, so read their slope, not their level. */
    {
        cwick_vm_state vm;
        if (cwick_vm_state_sample(&vm)) {
            emit_gauge_i(&b, "cwick:host_swap_used_bytes",
                         "Host-wide swap space in use (not attributable to "
                         "cwick alone). Watch the delta, not the level.",
                         vm.swap_used);
            emit_gauge_i(&b, "cwick:host_swap_total_bytes",
                         "Host-wide swap space configured.", vm.swap_total);
            emit_gauge_i(&b, "cwick:host_wired_bytes",
                         "Host-wide memory currently wired (includes the "
                         "checkpoint cwick pinned).", vm.wired);
            emit_gauge_i(&b, "cwick:host_compressions_total",
                         "Host-wide VM compressions since boot. A rising "
                         "slope during a run means the memory plan is "
                         "under pressure.", vm.compressions);
            emit_gauge_i(&b, "cwick:host_swapouts_total",
                         "Host-wide pages written to swap since boot.",
                         vm.swapouts);
        }
    }
    emit_gauge(&b, "cwick:uptime_seconds",
               "Seconds since cwick started.",
               g_initialised ? (double)(now_ns() - g_started_ns) / 1e9 : 0.0);

    /* ---- histograms ---- */
    for (int i = 0; i < H_COUNT; i++) {
        cwick_hist *h = &g_hists[i];
        emit_help_type(&b, h->name, h->help, "histogram");
        uint64_t running = 0;
        for (int k = 0; k < h->nbuckets; k++) {
            running += atomic_load_explicit(&h->count[k], memory_order_relaxed);
            double le = h->buckets[k];
            /* Whole-number bounds must not be emitted as 1e+06: some scrapers
             * match `le` as a string when joining across series. */
            if (le == floor(le) && le < 1e15)
                buf_addf(&b, "%s_bucket{le=\"%.0f\"} %llu\n", h->name, le,
                         (unsigned long long)running);
            else
                buf_addf(&b, "%s_bucket{le=\"%g\"} %llu\n", h->name, le,
                         (unsigned long long)running);
        }
        uint64_t total = atomic_load_explicit(&h->total, memory_order_relaxed);
        buf_addf(&b, "%s_bucket{le=\"+Inf\"} %llu\n", h->name,
                 (unsigned long long)total);
        buf_addf(&b, "%s_sum %.6g\n", h->name,
                 gauge_get(&h->sum_bits));
        buf_addf(&b, "%s_count %llu\n", h->name, (unsigned long long)total);
    }

    if (out_len) *out_len = b.len;
    if (!b.p) { b.p = calloc(1, 1); }
    return b.p;
}

const char *cwick_metrics_content_type(void) {
    /* Prometheus 3.x accepts this for UTF-8 names; 2.x ignores the version. */
    return "text/plain; version=0.0.4; charset=utf-8";
}

void cwick_metrics_log_summary(const char *tag) {
    sample_stream();
    uint64_t hits = atomic_load_explicit(&m_expert_hits, memory_order_relaxed);
    uint64_t misses = atomic_load_explicit(&m_expert_misses, memory_order_relaxed);
    uint64_t total = hits + misses;
    uint64_t steps = atomic_load_explicit(&m_decode_steps, memory_order_relaxed);
    double step_sum = gauge_get(&g_hists[H_STEP].sum_bits);
    uint64_t step_n = atomic_load_explicit(&g_hists[H_STEP].total,
                                           memory_order_relaxed);
    double e2e_sum = gauge_get(&g_hists[H_E2E].sum_bits);
    uint64_t e2e_n = atomic_load_explicit(&g_hists[H_E2E].total,
                                          memory_order_relaxed);

    CWICK_INFO(tag, "metrics: %llu request(s), %llu prompt + %llu generated tokens",
              (unsigned long long)atomic_load_explicit(&m_requests_success,
                                                       memory_order_relaxed),
              (unsigned long long)atomic_load_explicit(&m_prompt_tokens,
                                                       memory_order_relaxed),
              (unsigned long long)atomic_load_explicit(&m_generation_tokens,
                                                       memory_order_relaxed));
    if (step_n > 0)
        CWICK_INFO(tag, "metrics: decode step mean %.1f ms (%.3f tok/s) over "
                       "%llu step(s)",
                  step_sum * 1000.0 / (double)step_n,
                  step_sum > 0.0 ? (double)step_n / step_sum : 0.0,
                  (unsigned long long)step_n);
    if (e2e_n > 0)
        CWICK_INFO(tag, "metrics: e2e mean %.2f s over %llu request(s)",
                  e2e_sum / (double)e2e_n, (unsigned long long)e2e_n);
    if (total > 0)
        CWICK_INFO(tag, "metrics: expert cache %.1f%% (%llu/%llu), %.2f GiB "
                       "streamed, %llu decode step(s)",
                  100.0 * (double)hits / (double)total,
                  (unsigned long long)hits, (unsigned long long)total,
                  cwick_gib(atomic_load_explicit(&m_expert_bytes,
                                                memory_order_relaxed)),
                  (unsigned long long)steps);
    /* Only when it happened. A zero on every shutdown line would train the
     * reader to skip the one number that means "the model answered nothing",
     * and this failure looks like a success on every other line. */
    uint64_t empty = atomic_load_explicit(&m_empty_answers, memory_order_relaxed);
    if (empty > 0)
        CWICK_INFO(tag, "metrics: %llu empty answer(s) — turns that generated "
                       "tokens and returned neither content nor a tool call",
                  (unsigned long long)empty);
}

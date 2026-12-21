/* nc_engine.c -- generation for the NemoChonk-Nano backend.
 *
 * Stage logging here is intentionally explicit: the model has a 40-block
 * hybrid stack with two very different mixers and two FFN shapes, so a
 * request that stalls is much easier to place when prefill and decode report
 * their own timings and token counts on stdout.
 */
#include "nc_engine.h"
#include "nc_drafter.h"

#include <stdlib.h>
#include <string.h>
#include <sys/time.h>

#include "log.h"
#include "mem.h"
#include "metrics.h"
#include "sample.h"
#include "util.h"

static double nc_now_ms(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (double)tv.tv_sec * 1e3 + (double)tv.tv_usec / 1e3;
}

static bool nc_stopped(const struct nc_ctx *cx) {
    if (cx && cx->stop && *cx->stop) return true;
    if (cx && cx->abort_poll && cx->abort_poll(cx->abort_poll_user)) return true;
    return false;
}

static int nc_engine_argmax(const float *v, int64_t n) {
    int bi = 0; float bv = -1e30f;
    for (int64_t i = 0; i < n; i++) if (v[i] > bv) { bv = v[i]; bi = (int)i; }
    return bi;
}

/* 0=thinking, 1=content, 2=tools, from ctx.decode_phase. */
static int nc_phase_idx(const char *p) {
    if (!p || !*p) return 1;
    if (strcmp(p, "thinking") == 0) return 0;
    if (strcmp(p, "tools") == 0) return 2;
    return 1;
}

static bool nc_is_eos(const cwick_model_spec *spec, uint32_t tok) {
    if (!spec) return false;
    if ((int64_t)tok == spec->eos_token_id) return true;
    for (int i = 0; i < spec->n_eos; i++)
        if ((int64_t)tok == spec->eos_ids[i]) return true;
    return false;
}

/* Long-lived inference state the memory budget has to account for before it
 * decides whether the consolidated shards can be wired.  This mirrors the
 * allocations in nc_forward_init(); keeping it analytic means the decision is
 * made from the same spec the allocator uses, not from an after-the-fact RSS
 * sample that would already include the mapped weights. */
static uint64_t nc_runtime_bytes(const cwick_model_spec *s, int64_t cap) {
    if (!s) return 0;
    uint64_t b = 0;
    b += (uint64_t)s->num_residuals * (uint64_t)s->hidden_size * 4u; /* streams */
    const uint64_t nq = (uint64_t)s->gdp_qk_heads, nv = (uint64_t)s->gdp_v_heads;
    const uint64_t dk = (uint64_t)s->gdp_qk_head_dim, dv = (uint64_t)s->gdp_v_head_dim;
    const uint64_t hh = (uint64_t)s->num_householder;
    const uint64_t n_blocks = (uint64_t)s->num_hidden_layers / 2u;
    /* Upper bound: one GDP state per mixer block (DSA KV is cheaper at the
     * short context this engine targets, so the bound is conservative). */
    b += n_blocks * (nv * dv * dk * 4u +
                     4u * (nq * dk + nv * hh * (dk + dv)) * 4u);
    const uint64_t nkv = (uint64_t)(s->num_key_value_heads > 0
                                    ? s->num_key_value_heads : 1);
    b += n_blocks * 2u * (uint64_t)cap * (uint64_t)s->head_dim * nkv * 4u;
    b += (uint64_t)s->vocab_size * 4u; /* logits */
    b += (uint64_t)s->hidden_size * 10u * 4u;
    b += (uint64_t)s->num_experts * 4u * 2u;
    return b;
}

int nc_engine_open(nc_engine *ne, const char *root, const char *drafter_root,
                   const cwick_model_spec *spec, int64_t capacity,
                   cwick_error *err) {
    memset(ne, 0, sizeof(*ne));
    if (nc_model_open(&ne->m, root, spec, err) != 0) return -1;
    /* Under an explicit --backend metal, copy the GEMM-eligible BF16 decoder
     * weights into page-aligned resident buffers so the zero-copy SIMD-matrix
     * kernel can bind them (the shards pack ~75% of tensors at 2-byte
     * alignment, which that kernel rejects). Costs ~6.3 GiB, inside the 80%
     * ceiling; a no-op for a CPU run. Done after the shards are faulted in, so
     * the copy reads RAM instead of the SSD. */
    int64_t cap = capacity > 0 ? capacity : 4096;
    if (nc_forward_init(&ne->f, &ne->m, cap, err) != 0) {
        nc_model_close(&ne->m);
        return -1;
    }
    /* GPU engine Stage 1 gate: prove the GPU conv/mixer matches the CPU path
     * before any of it is used. Runs only when the opt-in device paths are
     * requested via CWICK_NC_GPU_ENGINE; the production --backend metal path is
     * the correct CPU forward (see the gate note below on why it is opt-in). */
    if (getenv("CWICK_NC_GPU_ENGINE")) {
        nc_gpu_selftest(); nc_gpu_verify_mixer(&ne->f);
    }
    if (getenv("CWICK_NC_MTP")) {
        static const uint32_t mpr[] = {'H'}; /* tiny prompt: drafter KV is then almost all generated context */
        uint32_t pr[8]; int64_t pn = 0;
        pr[pn++] = 1; /* bos-ish token id */
        (void)mpr;
        nc_mtp_measure(&ne->f, pr, pn, 120);
        nc_mtp_spec_measure(&ne->f, pr, pn, 60);
    }
    ne->logits = (float *)cwick_xmalloc((size_t)spec->vocab_size * sizeof(float));
    if (nc_vision_open(&ne->vision, &ne->m, err) != 0) {
        nc_forward_free(&ne->f);
        nc_model_close(&ne->m);
        free(ne->logits);
        return -1;
    }
    ne->image_token_id = (uint32_t)ne->vision.image_token_id;
    ne->image_break_id = (uint32_t)ne->vision.image_break_id;
    ne->image_end_id = (uint32_t)ne->vision.image_end_id;

    /* 80%-of-host budget, no compressor, no swap. When the whole checkpoint
     * fits we fault every shard in once and wire it; when it does not, the
     * mapping stays demand-paged so the VM reads pages straight from SSD
     * instead of compressing them. Either way the decision and its numbers
     * go to stdout -- "it should fit" is not evidence. */
    uint64_t state = nc_runtime_bytes(spec, cap);
    cwick_mem_fit_model(ne->m.resident_bytes, state, 0, &ne->fit);
    uint64_t resident = cwick_safetensors_make_resident(&ne->m.saf, NULL,
                                                        ne->fit.wire);
    cwick_metrics_set_model_residency(ne->m.resident_bytes, resident,
                                      ne->fit.target_bytes, ne->fit.wire);
    CWICK_INFO("mem", "NemoChonk: %.2f GiB weights + %.2f GiB state, ceiling %.2f GiB "
               "(%.0f%% of %.2f GiB host) - %s %.2f GiB (%s)",
               cwick_gib(ne->m.resident_bytes), cwick_gib(state),
               cwick_gib(ne->fit.target_bytes),
               ne->fit.host_bytes && ne->fit.target_bytes
                   ? (double)ne->fit.target_bytes / (double)ne->fit.host_bytes * 100.0
                   : 0.0,
               cwick_gib(ne->fit.host_bytes),
               ne->fit.wire ? "wire resident" : "stream from SSD",
               cwick_gib(resident),
               ne->fit.wire ? "locked, no swap" : "lazy mapping");

    /* Now the shards are resident, copy the GEMM-eligible BF16 decoder weights
     * into page-aligned resident buffers so the zero-copy SIMD-matrix kernel can
     * bind them. Done here (after fault-in) so the copy reads RAM, not the SSD.
     * ~6.3 GiB; a no-op unless Metal was explicitly selected. */
    /* Repack is only for the GPU prefill GEMM (opt-in): it costs 6.3 GiB and
     * the GPU MMA degrades the image prefill, so it is off unless requested. */
    if (cwick_metal_explicit() && !getenv("CWICK_NC_NO_GPU_GEMM") &&
        !getenv("CWICK_NC_NO_REPACK")) {
        uint64_t repacked = nc_model_repack_aligned(&ne->m);
        CWICK_INFO("mem", "NemoChonk: repacked %.2f GiB of BF16 weights into "
                   "GPU-aligned resident buffers", cwick_gib(repacked));
    }
    /* First dispatch of each Metal pipeline carries ~150-400 ms of driver
     * warm-up (measured: first lm_head batch waits 151 ms for a 7.8 ms GPU
     * kernel; the second waits 8.4 ms). Run one 16-token prefill here so the
     * first real request reports steady-state prefill latency, then reset the
     * recurrent state the dummy pass touched. */
    if (cwick_metal_explicit() && !getenv("CWICK_NC_NO_GPU") &&
        !getenv("CWICK_NC_NO_WARM")) {
        uint32_t wt[16];
        for (int i = 0; i < 16; i++) wt[i] = 1u;
        double t0 = nc_now_ms();
        cwick_error werr; cwick_error_clear(&werr);
        if (nc_forward_prefill(&ne->f, wt, 16, 0, NULL, 0, NULL, 0,
                               ne->logits, &werr) == CWICK_OK) {
            nc_forward_reset(&ne->f);
            CWICK_INFO("init", "NemoChonk: warmed Metal pipelines in %.0f ms",
                       nc_now_ms() - t0);
        } else {
            CWICK_INFO("init", "NemoChonk: Metal warm-up prefill failed: %s",
                       cwick_error_message(&werr));
        }
    }
    /* Device decode engine (GDP mixer / dense / MoE FFN) is OPT-IN only
     * (CWICK_NC_GPU_ENGINE). It owns its own conv/ssm state that the chunked
     * prefill (which updates f->bs) does not seed, so enabling it under plain
     * --backend metal made decode start from zero recurrent state and drop the
     * prompt: image descriptions degraded to noise, and long "thinking" runs
     * degenerated into numbered headings plus foreign text. The production
     * --backend metal path therefore keeps the correct CPU gdp_mixer; repack and
     * the GPU prefill GEMM are a separate, also opt-in knob (CWICK_NC_GPU_GEMM).
     * When forced on it cuts the MoE phase-A/B projections and the GDP mixer from
     * ~680 ms to ~47 ms per FFN step, but the device logits drift from the CPU
     * path on long generations, so it stays off by default. start.sh must NOT
     * export CWICK_NC_GPU_ENGINE. */
    const bool nc_gpu_on = getenv("CWICK_NC_GPU_ENGINE") != NULL &&
                           getenv("CWICK_NC_NO_GPU") == NULL;

    /* GPU MXFP4 experts bind the shard mappings directly (the packed experts are
     * not repacked: they total ~45 GiB). Adopt each shard once so the per-expert
     * view lookups hit a cached shard view instead of creating a no-copy buffer
     * per tensor. Pages are already wired, so the prefault touch is cheap. */
    if (nc_gpu_on && (cwick_metal_explicit() || getenv("CWICK_NC_GPU_EXPERT")))
        for (size_t i = 0; i < ne->m.saf.map_count; i++)
            cwick_metal_adopt(ne->m.saf.maps[i], ne->m.saf.map_lens[i]);

    /* Persistent device GDP mixer: per-block conv/ssm state in device buffers,
     * weights resolved once. Used by nc_forward_step. */
    if (nc_gpu_on) {
        const cwick_model_spec *sp = &ne->m.spec;
        int64_t H = sp->hidden_size, nq = sp->gdp_qk_heads, nv = sp->gdp_v_heads;
        int64_t dk = sp->gdp_qk_head_dim, dv = sp->gdp_v_head_dim, HH = sp->num_householder;
        ne->f.gpu_eng = cwick_metal_nc_engine_open(ne->f.n_blocks, H, nq * dk,
                                                   nv * HH * dk, nv * HH * dv,
                                                   nq, nv, HH, dk, dv);
        if (ne->f.gpu_eng) {
            cwick_nc_mixer_weights *gw = calloc((size_t)ne->f.n_blocks, sizeof(*gw));
            if (gw) {
                for (int64_t k = 0; k < ne->f.n_blocks; k++) {
                    if (ne->f.desc[k].mixer_kind != 0) continue;
                    int64_t sub = ne->f.desc[k].mixer_sub; char nm[192];
#define WQ(sfx) (snprintf(nm,sizeof(nm),"layers.%lld.attention." sfx,(long long)sub), \
                 (nc_weight(&ne->m,nm)?nc_weight(&ne->m,nm)->data:NULL))
                    gw[k].wq=WQ("wq.weight"); gw[k].wk=WQ("wk.weight"); gw[k].wv=WQ("wv.weight");
                    gw[k].wo=WQ("wo.weight"); gw[k].wog=WQ("wo_gate.weight");
                    gw[k].wdec=WQ("w_decay.weight"); gw[k].wbeta=WQ("w_beta.weight");
                    gw[k].wqc=WQ("q_conv1d.weight"); gw[k].wkc=WQ("k_conv1d.weight"); gw[k].wvc=WQ("v_conv1d.weight");
                    gw[k].onorm=WQ("o_norm.weight"); gw[k].Alog=WQ("decay.A_log"); gw[k].dtb=WQ("decay.dt_bias");
#undef WQ
                }
                ne->f.gpu_w = gw;
            }
        }
        CWICK_INFO("init", "NemoChonk GPU engine: %s",
                   ne->f.gpu_eng ? "device GDP mixer enabled" : "unavailable");
    }

    ne->capacity = cap;
    ne->opened = true;
    if (drafter_root && *drafter_root) {
        if (nc_engine_set_drafter(ne, drafter_root, err) != 0) {
            nc_engine_close(ne);
            return -1;
        }
    } else {
        CWICK_INFO("init", "NemoChonk drafter: none (speculative decoding off)");
    }
    return 0;
}

void nc_engine_close(nc_engine *ne) {
    if (!ne || !ne->opened) return;
    free(ne->img_embeds);
    ne->img_embeds = NULL;
    ne->img_tokens = 0;
    ne->img_used = 0;
    if (ne->drafter) { nc_drafter_close(ne->drafter); free(ne->drafter); ne->drafter = NULL; }
    nc_vision_close(&ne->vision);
    if (ne->f.gpu_eng) { cwick_metal_nc_engine_close(ne->f.gpu_eng); free(ne->f.gpu_w); ne->f.gpu_eng = NULL; ne->f.gpu_w = NULL; }
    nc_forward_free(&ne->f);
    nc_model_close(&ne->m);
    free(ne->logits);
    ne->logits = NULL;
    ne->opened = false;
}

void nc_engine_reset(nc_engine *ne) {
    if (!ne || !ne->opened) return;
    if (ne->drafter) nc_drafter_reset(ne->drafter);
    nc_forward_reset(&ne->f);
    if (ne->f.gpu_eng) cwick_metal_nc_engine_reset(ne->f.gpu_eng);
    ne->pos = 0;
    ne->img_used = 0;
}

int nc_engine_set_drafter(nc_engine *ne, const char *root, cwick_error *err) {
    if (!ne || !ne->opened) return -1;
    if (!root || !*root) return 0;
    nc_drafter *d = (nc_drafter *)calloc(1, sizeof(*d));
    if (!d) {
        cwick_error_set(err, CWICK_ERR_CONTRACT, "drafter allocation failed");
        return -1;
    }
    if (nc_drafter_open(d, root, &ne->m, ne->capacity, err) != 0) {
        free(d);
        return -1;
    }
    ne->drafter = d;
    nc_forward_set_taps(&ne->f, d->taps, (int)d->n_taps);
    { const char *sc = getenv("CWICK_NC_GEMV_SCALAR"); nc_bf16_set_scalar(sc && *sc && strcmp(sc, "0") != 0); }
    const char *s = getenv("CWICK_NC_SPEC");
    int64_t want = s ? (int64_t)atoll(s) : 0;
    if (want < 0) want = 0;
    if (want > d->block - 1) want = d->block - 1;
    /* The batched verify runs the prefill arithmetic, which is not bit-identical
     * to the per-token decode path, so speculative decoding here is NOT lossless
     * and measured slower. It only runs behind a second, explicit opt-in so a
     * plain CWICK_NC_SPEC cannot silently change the output. */
    const char *xp = getenv("CWICK_NC_SPEC_EXPERIMENTAL");
    if (want > 0 && !(xp && *xp && strcmp(xp, "0") != 0)) {
        CWICK_INFO("drafter", "CWICK_NC_SPEC=%lld ignored: the batched verify is not "
                   "bit-exact (needs CWICK_NC_SPEC_EXPERIMENTAL=1); running idle",
                   (long long)want);
        want = 0;
    }
    ne->spec_max = want;
    CWICK_INFO("drafter", "DFlash2 attached from %s (%s)", root,
               ne->spec_max > 0 ? "EXPERIMENTAL speculative decoding on" : "idle");
    if (ne->spec_max > 0)
        CWICK_INFO("drafter", "WARNING: speculative decoding is EXPERIMENTAL and NOT "
                   "lossless: verification uses the batched prefill arithmetic, which is "
                   "not bit-identical to the per-token decode path (argmax can flip near "
                   "ties) and measured slower on this machine. See docs/NEMOCHONK*.md §9.");
    return 0;
}

int nc_engine_vision_embed(nc_engine *ne, const uint8_t *data, size_t len,
                           float **embeds, int64_t *n_tokens, int64_t *rows,
                           int64_t *cols, cwick_error *err) {
    if (!ne || !ne->opened)
        return -1;
    return nc_vision_embed(&ne->vision, data, len, embeds, n_tokens,
                           rows, cols, err);
}

void nc_engine_image_ids(const nc_engine *ne, uint32_t *image,
                         uint32_t *break_id, uint32_t *end_id) {
    if (image) *image = ne ? ne->image_token_id : 10;
    if (break_id) *break_id = ne ? ne->image_break_id : 12;
    if (end_id) *end_id = ne ? ne->image_end_id : 13;
}

cwick_status nc_engine_set_images(nc_engine *ne, const float *embeds,
                                  int64_t n_tokens, const int64_t *image_tokens,
                                  size_t n_images, cwick_error *err) {
    if (!ne || !ne->opened) return CWICK_ERR_STATE;
    free(ne->img_embeds);
    ne->img_embeds = NULL;
    ne->img_tokens = 0;
    ne->img_used = 0;
    (void)image_tokens;
    (void)n_images;
    if (!embeds || n_tokens <= 0) return CWICK_OK;
    if (n_tokens > NC_MAX_IMAGE_TOKENS) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT,
                        "NemoChonk image span exceeds %d tokens", NC_MAX_IMAGE_TOKENS);
        return CWICK_ERR_ARGUMENT;
    }
    size_t n = (size_t)n_tokens * (size_t)ne->m.spec.hidden_size;
    ne->img_embeds = (float *)malloc(n * sizeof(float));
    if (!ne->img_embeds) {
        cwick_error_set(err, CWICK_ERR_MEMORY, "NemoChonk image embedding copy failed");
        return CWICK_ERR_MEMORY;
    }
    memcpy(ne->img_embeds, embeds, n * sizeof(float));
    ne->img_tokens = n_tokens;
    if (cwick_memory_noswap())
        cwick_mem_lock_range(ne->img_embeds, n * sizeof(float),
                             "NemoChonk image embeddings");
    return CWICK_OK;
}

void nc_engine_begin_prefill(nc_engine *ne, int64_t total) {
    if (!ne) return;
    ne->prog_total = total > 0 ? total : 0;
    ne->prog_every = 16;
    ne->prog_next = ne->prog_every;
    ne->prog_t0 = nc_now_ms();
}

void nc_engine_end_prefill(nc_engine *ne) {
    if (!ne) return;
    ne->prog_total = 0;
    ne->prog_next = 0;
}

cwick_status nc_engine_step(nc_engine *ne, uint32_t tok, cwick_error *err) {
    const float *img = NULL;
    if (ne->img_embeds && ne->img_used < ne->img_tokens &&
        tok == ne->image_token_id) {
        img = ne->img_embeds + (size_t)ne->img_used *
              (size_t)ne->m.spec.hidden_size;
        ne->img_used++;
    }
    cwick_status st = nc_forward_step(&ne->f, tok, ne->pos, img, ne->logits, err);
    ne->pos++;
    if (ne->prog_total > 0 && ne->pos >= ne->prog_next) {
        double el = nc_now_ms() - ne->prog_t0;
        double rate = el > 0 ? (double)ne->pos / (el / 1000.0) : 0.0;
        const char *tag = (ne->ctx.tag && *ne->ctx.tag) ? ne->ctx.tag : "nc";
        CWICK_INFO(tag, "prefill: %lld/%lld tokens (%.1f s, %.2f tok/s)",
                   (long long)ne->pos, (long long)ne->prog_total,
                   el / 1000.0, rate);
        ne->prog_next += ne->prog_every;
    }
    return st;
}

cwick_status nc_engine_prefill(nc_engine *ne, const uint32_t *tokens, int64_t n,
                               cwick_error *err) {
    if (!ne || !ne->opened) {
        cwick_error_set(err, CWICK_ERR_STATE, "NemoChonk engine is not open");
        return CWICK_ERR_STATE;
    }
    cwick_error_clear(err);
    int64_t chunk = 128;
    const char *env = getenv("CWICK_NC_CHUNK");
    if (env && *env) chunk = strtoll(env, NULL, 0);
    if (chunk <= 0) chunk = n > 0 ? n : 1;
    if (ne->pos + n > ne->capacity) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT,
                        "prefill window %lld..%lld exceeds context %lld",
                        (long long)ne->pos, (long long)(ne->pos + n),
                        (long long)ne->capacity);
        return CWICK_ERR_ARGUMENT;
    }
    const char *tag = (ne->ctx.tag && *ne->ctx.tag) ? ne->ctx.tag : "nc";
    const int64_t nlayer = ne->m.spec.num_hidden_layers;
    if (getenv("NCIMGDBG")) {
        int64_t m = 0; for (int64_t i = 0; i < n; i++) if (tokens[i] == ne->image_token_id) m++;
        fprintf(stderr, "NCIMGDBG prefill n=%lld img_tokens=%lld image_id=%u matched_img=%lld img_used_before=%lld\n",
                (long long)n, (long long)ne->img_tokens, ne->image_token_id, (long long)m, (long long)ne->img_used);
    }
    nc_engine_begin_prefill(ne, n);
    if (chunk <= 1) {
        /* Escape hatch: the original per-token path (CWICK_NC_CHUNK=1), kept
         * exact so a chunked-vs-token A/B needs no other switch. */
        for (int64_t i = 0; i < n; i++) {
            if (nc_stopped(&ne->ctx)) return CWICK_ERR_STATE;
            cwick_status st = nc_engine_step(ne, tokens[i], err);
            if (st != CWICK_OK) return st;
        }
        nc_engine_end_prefill(ne);
        cwick_metrics_set_prefill(0, 0, 0, 0);
        return CWICK_OK;
    }
    int64_t done = 0;
    while (done < n) {
        if (nc_stopped(&ne->ctx)) return CWICK_ERR_STATE;
        int64_t take = n - done < chunk ? n - done : chunk;
        cwick_status st = nc_forward_prefill(&ne->f, tokens + done, take, ne->pos,
                                             ne->img_embeds, ne->img_tokens,
                                             &ne->img_used, ne->image_token_id,
                                             ne->logits, err);
        if (st != CWICK_OK) return st;
        ne->pos += take;
        done += take;
        if (ne->prog_total > 0 && ne->pos >= ne->prog_next) {
            double el = nc_now_ms() - ne->prog_t0;
            double rate = el > 0 ? (double)ne->pos / (el / 1000.0) : 0.0;
            CWICK_INFO(tag, "prefill: %lld/%lld tokens (%.1f s, %.2f tok/s)",
                       (long long)ne->pos, (long long)ne->prog_total,
                       el / 1000.0, rate);
            ne->prog_next += ne->prog_every;
        }
        int64_t layer = nlayer > 0 ? done * nlayer / (n > 0 ? n : 1) : 0;
        cwick_metrics_set_prefill(done, n, layer, nlayer);
    }
    nc_engine_end_prefill(ne);
    cwick_metrics_set_prefill(0, 0, 0, 0);
    return CWICK_OK;
}

cwick_status nc_engine_generate(nc_engine *ne, const uint32_t *prompt,
                                int64_t prompt_len, int64_t max_new,
                                bool keep_prompt, cwick_token_sink sink,
                                void *user, cwick_gen_result *result,
                                cwick_error *err) {
    cwick_error_clear(err);
    if (!ne || !ne->opened) {
        cwick_error_set(err, CWICK_ERR_STATE, "NemoChonk engine is not open");
        return CWICK_ERR_STATE;
    }
    const char *tag = (ne->ctx.tag && *ne->ctx.tag) ? ne->ctx.tag : "nc";
    const cwick_model_spec *spec = &ne->m.spec;
    memset(result, 0, sizeof(*result));
    /* Speculative scratch, declared before any `goto fail` so the failure path
     * can free them safely. */
    float *spec_logits = NULL, *spec_taps = NULL;
    void *spec_snap = NULL;
    bool spec_on = false;

    int64_t want = max_new;
    cwick_status wst = cwick_gen_window(ne->pos, prompt_len, &max_new,
                                        ne->capacity, err);
    if (wst != CWICK_OK) return wst;
    if (max_new != want)
        CWICK_INFO(tag, "max_tokens %lld clamped to %lld",
                   (long long)want, (long long)max_new);

    cwick_sampler sampler;
    uint64_t seed = 0;
    const char *seed_env = getenv("CWICK_SEED");
    if (seed_env && *seed_env) seed = strtoull(seed_env, NULL, 0);
    cwick_sampler_init(&sampler, &ne->smp, spec->vocab_size, seed);
    if (sampler.counts)
        for (int64_t i = 0; i < prompt_len; i++) cwick_sampler_prime(&sampler, prompt[i]);

    int64_t cap_tokens = prompt_len + max_new + 1;
    uint32_t *out = (uint32_t *)cwick_xmalloc((size_t)cap_tokens * sizeof(uint32_t));
    int64_t n_out = 0;
    char drbuf[64];
    if (!ne->drafter) snprintf(drbuf, sizeof(drbuf), "none");
    else snprintf(drbuf, sizeof(drbuf), "DFlash2(%s)",
                  ne->spec_max > 0 ? "spec on" : "idle");
    int64_t ph_n[3] = {0, 0, 0};
    double t0 = nc_now_ms();
    CWICK_INFO(tag, "prefill: start prompt=%lld pos=%lld blocks=%lld drafter=%s",
               (long long)prompt_len, (long long)ne->pos,
               (long long)ne->f.n_blocks, drbuf);

    if (prompt_len > 0) {
        cwick_status st = nc_engine_prefill(ne, prompt, prompt_len, err);
        if (st != CWICK_OK) {
            if (nc_stopped(&ne->ctx)) result->interrupted = true;
            goto fail;
        }
        /* Only the caller that asked for the full transcript gets the prompt
         * back. Emitting the final prompt token here otherwise leaks it into
         * the answer: Tekken's chat template ends in `[/INST]`, so a normal
         * response began with a literal `[/INST][THINK]` before any generated
         * text. The shared generate_impl uses the same keep_prompt gate. */
        if (keep_prompt)
            for (int64_t i = 0; i < prompt_len; i++) out[n_out++] = prompt[i];
    }
    uint32_t seed_tok = 0;
    if (prompt_len > 0) {
        seed_tok = prompt[prompt_len - 1];
    } else {
        seed_tok = (uint32_t)(spec->bos_token_id >= 0 ? spec->bos_token_id : 1);
        cwick_status st = nc_engine_step(ne, seed_tok, err);
        if (st != CWICK_OK) goto fail;
        if (keep_prompt) out[n_out++] = seed_tok;
    }

    result->prefill_ms = nc_now_ms() - t0;
    cwick_metrics_set_prefill(0, 0, 0, 0);
    CWICK_INFO(tag, "prefill: done %.1f ms tokens=%lld (%.2f tok/s)",
               result->prefill_ms, (long long)prompt_len,
               result->prefill_ms > 0 ? (double)prompt_len * 1000.0 / result->prefill_ms : 0.0);
    if (ne->on_prefill_done)
        ne->on_prefill_done(ne->on_prefill_done_user, ne->pos);

    cwick_sampler_accept(&sampler, seed_tok);
    uint32_t cur = seed_tok;

    /* Thinking budget. NemoChonk writes [THINK]/[/THINK] itself; with
     * `thinking=关` (budget 0) the shared engines inject the pair so the very
     * next token is the answer. NC owns its decode loop, so it must apply the
     * same ceiling here (see ik_engine.c / engine.c). */
    const int64_t think_budget = ne->ctx.think_budget;
    const int64_t think_open_id = ne->ctx.think_open_id;
    const int64_t think_close_id = ne->ctx.think_close_id;
    bool think_open = ne->ctx.think_open_at_start;
    bool think_closed = ne->ctx.think_closed_at_start;
    bool think_budget_hit = false;
    int64_t gen = 0;   /* generated tokens (injected markers included) */

    /* DFlash2 speculative scratch (greedy only). Off unless a drafter is
     * attached and CWICK_NC_SPEC>0. */
    spec_on = ne->drafter && ne->spec_max > 0;
    uint32_t spec_drafts[20];
    uint32_t last_tok = seed_tok;
    bool taps_valid = false;
    int64_t spec_k = 0;
    if (spec_on) {
        spec_k = ne->spec_max + 1;
        if (spec_k > 16) spec_k = 16;
        int64_t nt = ne->f.n_taps > 0 ? ne->f.n_taps : 1;
        spec_logits = (float *)malloc((size_t)spec_k * (size_t)spec->vocab_size * sizeof(float));
        spec_taps = (float *)malloc((size_t)spec_k * (size_t)nt * (size_t)spec->hidden_size * sizeof(float));
        size_t sb = nc_forward_state_bytes(&ne->f);
        spec_snap = malloc(sb ? sb : 1);
        if (!spec_logits || !spec_taps || !spec_snap) spec_on = false;
    }

    double t1 = nc_now_ms();
    for (int64_t step = 0; step < max_new; step++) {
        if (nc_stopped(&ne->ctx)) { result->interrupted = true; break; }

        if (think_budget >= 0 && !think_closed && gen < max_new) {
            cwick_think_action act =
                cwick_think_plan(gen, think_budget, think_open, think_closed);
            if (act != CWICK_THINK_NONE) {
                uint32_t inj[2];
                int n_inj = 0;
                if (act == CWICK_THINK_OPEN_CLOSE)
                    inj[n_inj++] = (uint32_t)think_open_id;
                inj[n_inj++] = (uint32_t)think_close_id;
                bool aborted = false;
                for (int t = 0; t < n_inj && gen < max_new; t++) {
                    uint32_t ct = inj[t];
                    if (n_out >= cap_tokens) { aborted = true; break; }
                    out[n_out++] = ct;
                    gen++;
                    result->decode_steps++;
                    cwick_sampler_accept(&sampler, ct);
                    if ((int64_t)ct == think_open_id) think_open = true;
                    if ((int64_t)ct == think_close_id) think_closed = true;
                    if (sink && !sink(user, ct, gen - 1)) {
                        result->sink_stopped = true;
                        aborted = true;
                        break;
                    }
                    cwick_status st = nc_engine_step(ne, ct, err);
                    if (st != CWICK_OK) goto fail;
                    cwick_metrics_add_decode_steps(1);
                }
                if (think_closed) think_budget_hit = true;
                CWICK_INFO(tag, "thinking budget: %lld tokens reached — wrote "
                           "the %s marker so the turn answers instead of thinking",
                           (long long)think_budget,
                           act == CWICK_THINK_OPEN_CLOSE ? "[THINK][/THINK]"
                                                         : "[/THINK]");
                if (aborted) break;
                continue;   /* sample the first content token next */
            }
        }
        if (gen >= max_new) break;

        cur = cwick_sampler_pick(&sampler, ne->logits, spec->vocab_size);
        if (nc_is_eos(spec, cur)) {
            CWICK_INFO(tag, "decode: EOS at step %lld", (long long)step);
            break;
        }
        /* DFlash2 speculative round (greedy). Draft up to spec_max tokens,
         * verify the whole block in one weight pass, commit the accepted prefix
         * plus one correction. Every committed token is the target's own greedy
         * pick, so the output is identical to the non-spec path. */
        if (spec_on && taps_valid && ne->pos > 0) {
            int nd = nc_drafter_draft(ne->drafter, ne->f.taps, last_tok,
                                      ne->pos - 1, spec_drafts, (int)ne->spec_max);
            if (nd >= 2) {
                int kk = nd; if (kk > (int)spec_k) kk = (int)spec_k;
                if (kk >= 2) {
                    uint32_t v[20]; v[0] = cur;
                    for (int i = 1; i < kk; i++) v[i] = spec_drafts[i];
                    nc_forward_state_save(&ne->f, spec_snap);
                    cwick_error ve; cwick_error_clear(&ve);
                    bool ok = nc_forward_verify(&ne->f, v, kk, ne->pos,
                                                spec_logits, spec_taps, &ve) == CWICK_OK;
                    int ad = 0, corr = -1;
                    if (ok) {
                        for (int t = 0; t < kk - 1; t++) {
                            int pred = nc_engine_argmax(spec_logits + (size_t)t * spec->vocab_size, spec->vocab_size);
                            if ((uint32_t)pred == v[t + 1]) ad++;
                            else { corr = pred; break; }
                        }
                        if (corr < 0)
                            corr = nc_engine_argmax(spec_logits + (size_t)(kk - 1) * spec->vocab_size, spec->vocab_size);
                    }
                    if (ok) {
                        uint32_t commit[20]; int C = 0;
                        commit[C++] = v[0];
                        for (int i = 1; i <= ad; i++) commit[C++] = v[i];
                        commit[C++] = (uint32_t)corr;
                        nc_forward_state_restore(&ne->f, spec_snap);
                        ne->f.vfy_taps = spec_taps;   /* capture per-row taps on the re-forward */
                        ne->f.vfy_logits = NULL;
                        cwick_error er2; cwick_error_clear(&er2);
                        cwick_status ps = nc_forward_prefill(&ne->f, commit, C, ne->pos,
                                                             NULL, 0, NULL, 0, ne->logits, &er2);
                        ne->f.vfy_taps = NULL;
                        if (ps == CWICK_OK) {
                            ne->pos += C;
                            int64_t nt = ne->f.n_taps > 0 ? ne->f.n_taps : 0;
                            if (nt) {
                                for (int i = 0; i < C; i++)
                                    nc_drafter_absorb(ne->drafter,
                                        spec_taps + (size_t)i * nt * spec->hidden_size,
                                        ne->pos - C + i);
                                memcpy(ne->f.taps,
                                       spec_taps + (size_t)(C - 1) * nt * spec->hidden_size,
                                       (size_t)nt * spec->hidden_size * sizeof(float));
                            }
                            last_tok = commit[C - 1];
                            taps_valid = true;
                            bool brk = false;
                            for (int i = 0; i < C; i++) {
                                uint32_t ct = commit[i];
                                if (n_out >= cap_tokens) { brk = true; break; }
                                out[n_out++] = ct;
                                gen++; result->decode_steps++;
                                ph_n[nc_phase_idx(ne->ctx.decode_phase)]++;
                                cwick_sampler_accept(&sampler, ct);
                                if ((int64_t)ct == think_open_id) think_open = true;
                                if ((int64_t)ct == think_close_id) think_closed = true;
                                if (sink && !sink(user, ct, gen - 1)) { result->sink_stopped = true; brk = true; break; }
                                if (nc_is_eos(spec, ct)) {
                                    CWICK_INFO(tag, "decode: EOS at step %lld", (long long)gen);
                                    brk = true; break;
                                }
                            }
                            cwick_metrics_add_decode_steps(C);
                            cwick_metrics_add_generation_tokens(C);
                            cwick_metrics_observe_iteration_tokens(C);
                            int period = 0; int64_t run = 0;
                            if (cwick_sampler_looped(&sampler, &period, &run)) {
                                CWICK_INFO(tag, "decode: loop guard period=%d run=%lld", period, (long long)run);
                                result->loop_stopped = true; brk = true;
                            }
                            if (brk) break;
                            continue;
                        }
                        nc_forward_state_restore(&ne->f, spec_snap);
                    } else {
                        nc_forward_state_restore(&ne->f, spec_snap);
                    }
                }
            }
        }
        if (n_out >= cap_tokens) break;
        out[n_out++] = cur;
        gen++;
        result->decode_steps++;
        ph_n[nc_phase_idx(ne->ctx.decode_phase)]++;
        if (sink && !sink(user, cur, gen - 1)) { result->sink_stopped = true; break; }
        double step0 = nc_now_ms();
        cwick_status st = nc_engine_step(ne, cur, err);
        if (st != CWICK_OK) goto fail;
        cwick_metrics_observe_decode_step((nc_now_ms() - step0) / 1000.0);
        cwick_metrics_observe_iteration_tokens(1);
        cwick_metrics_add_decode_steps(1);
        cwick_metrics_add_generation_tokens(1);
        cwick_sampler_accept(&sampler, cur);
        if ((int64_t)cur == think_open_id) think_open = true;
        if ((int64_t)cur == think_close_id) think_closed = true;
        last_tok = cur;
        taps_valid = true;
        if (ne->drafter) nc_drafter_absorb(ne->drafter, ne->f.taps, ne->pos - 1);
        int period = 0; int64_t run = 0;
        if (cwick_sampler_looped(&sampler, &period, &run)) {
            CWICK_INFO(tag, "decode: loop guard period=%d run=%lld", period, (long long)run);
            result->loop_stopped = true;
            break;
        }
        if ((gen & 15) == 15 && ne->ctx.verbose) {
            double el = (nc_now_ms() - t1) / 1000.0;
            CWICK_INFO(tag, "decode: step=%lld phase=%s elapsed=%.1fs %.2f tok/s",
                       (long long)gen,
                       ne->ctx.decode_phase ? ne->ctx.decode_phase : "content",
                       el, el > 0 ? (double)gen / el : 0.0);
        }
    }
    result->decode_ms = nc_now_ms() - t1;
    result->think_budget_hit = think_budget_hit;
    result->think_budget_applied = think_budget;
    CWICK_INFO(tag, "decode: done %.1f ms steps=%lld (thinking=%lld content=%lld "
               "tools=%lld) %.2f tok/s drafter=%s",
               result->decode_ms, (long long)result->decode_steps,
               (long long)ph_n[0], (long long)ph_n[1], (long long)ph_n[2],
               result->decode_ms > 0
                   ? (double)result->decode_steps * 1000.0 / result->decode_ms : 0.0,
               drbuf);
    result->tokens = (uint32_t *)malloc((size_t)(n_out > 0 ? n_out : 1) * sizeof(uint32_t));
    memcpy(result->tokens, out, (size_t)n_out * sizeof(uint32_t));
    result->n_tokens = n_out;
    goto done;

fail:
    free(spec_logits); free(spec_taps); free(spec_snap);
    cwick_sampler_free(&sampler);
    free(out);
    return wst != CWICK_OK ? wst : CWICK_ERR_STATE;

done:
    free(spec_logits); free(spec_taps); free(spec_snap);
    cwick_sampler_free(&sampler);
    free(out);
    return CWICK_OK;
}

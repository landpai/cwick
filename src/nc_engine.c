/* nc_engine.c -- generation for the NemoChonk-Nano backend.
 *
 * Stage logging here is intentionally explicit: the model has a 40-block
 * hybrid stack with two very different mixers and two FFN shapes, so a
 * request that stalls is much easier to place when prefill and decode report
 * their own timings and token counts on stdout.
 */
#include "nc_engine.h"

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

int nc_engine_open(nc_engine *ne, const char *root,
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
    if (cwick_metal_explicit() && getenv("CWICK_NC_GPU_GEMM") && !getenv("CWICK_NC_NO_REPACK")) {
        uint64_t repacked = nc_model_repack_aligned(&ne->m);
        CWICK_INFO("mem", "NemoChonk: repacked %.2f GiB of BF16 weights into "
                   "GPU-aligned resident buffers", cwick_gib(repacked));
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
    return 0;
}

void nc_engine_close(nc_engine *ne) {
    if (!ne || !ne->opened) return;
    free(ne->img_embeds);
    ne->img_embeds = NULL;
    ne->img_tokens = 0;
    ne->img_used = 0;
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
    nc_forward_reset(&ne->f);
    if (ne->f.gpu_eng) cwick_metal_nc_engine_reset(ne->f.gpu_eng);
    ne->pos = 0;
    ne->img_used = 0;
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
    double t0 = nc_now_ms();
    CWICK_INFO(tag, "prefill: start prompt=%lld pos=%lld blocks=%lld",
               (long long)prompt_len, (long long)ne->pos,
               (long long)ne->f.n_blocks);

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
    CWICK_INFO(tag, "prefill: done %.1f ms tokens=%lld",
               result->prefill_ms, (long long)prompt_len);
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
        if (n_out >= cap_tokens) break;
        out[n_out++] = cur;
        gen++;
        result->decode_steps++;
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
        int period = 0; int64_t run = 0;
        if (cwick_sampler_looped(&sampler, &period, &run)) {
            CWICK_INFO(tag, "decode: loop guard period=%d run=%lld", period, (long long)run);
            result->loop_stopped = true;
            break;
        }
        if ((gen & 15) == 15 && ne->ctx.verbose)
            CWICK_INFO(tag, "decode: step=%lld phase=%s", (long long)gen,
                       ne->ctx.decode_phase ? ne->ctx.decode_phase : "content");
    }
    result->decode_ms = nc_now_ms() - t1;
    result->think_budget_hit = think_budget_hit;
    result->think_budget_applied = think_budget;
    CWICK_INFO(tag, "decode: done %.1f ms steps=%lld",
               result->decode_ms, (long long)result->decode_steps);
    result->tokens = (uint32_t *)malloc((size_t)(n_out > 0 ? n_out : 1) * sizeof(uint32_t));
    memcpy(result->tokens, out, (size_t)n_out * sizeof(uint32_t));
    result->n_tokens = n_out;
    goto done;

fail:
    cwick_sampler_free(&sampler);
    free(out);
    return wst != CWICK_OK ? wst : CWICK_ERR_STATE;

done:
    cwick_sampler_free(&sampler);
    free(out);
    return CWICK_OK;
}

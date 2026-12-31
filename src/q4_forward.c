/* q4_forward.c — forward pass for the Qwen4-MoE-FP8 backend.
 *
 * Math follows the checkpoint's reference implementation exactly:
 *   R (hc_count x dim) is the wide residual. Each sub-layer computes a
 *   low-rank mixture of the streams, runs the mixer on that dim-wide vector,
 *   then injects the result back with a learned per-stream gate.
 */
#include "q4.h"
#include "q4_gpu.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__aarch64__) && defined(__ARM_NEON__)
#include <arm_neon.h>
#endif

#include "log.h"
#include "ds.h"
#include "util.h"

static void *q4_calloc(size_t n, size_t sz) {
    void *p = cwick_xmalloc(n * sz); memset(p, 0, n * sz); return p;
}

/* CWICK_Q4_PROF=1 prints a phase breakdown at exit. Off by default; the
 * markers are a single monotonic read each and do not touch the math. */
static void q4_prof_dump(void);
static int q4_prof_on(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("CWICK_Q4_PROF");
        on = (v && *v && *v != '0') ? 1 : 0;
        if (on) atexit(q4_prof_dump);
    }
    return on;
}
static uint64_t qp_embed, qp_attn, qp_hc_attn, qp_mixer, qp_combine,
                qp_la_proj, qp_la_rec, qp_la_out,
                qp_ffn_mix, qp_routed, qp_shared, qp_head;
/* fine-grained hc_mix stages (all 80 calls/token folded into each) */
static uint64_t qp_hc_rms, qp_hc_down, qp_hc_up, qp_hc_gate, qp_hc_inj;
/* standalone stages that used to be folded into the next layer's hc label */
static uint64_t qp_ple, qp_moe, qp_ffn_combine, qp_step;
/* full-attention split for decode: the four projections vs the score loop */
static uint64_t qp_fa_proj, qp_fa_score;
static uint64_t qp_tokens;
/* The layer-major prefill walk shares only the coarse main-loop markers with
 * decode; its *_batch helpers carry no fine-grained marks. Before these were
 * split out, prefill and decode accumulated into the same counters and the
 * per-token numbers were a meaningless mix (§161). Separate token count and
 * coarse counters so prefill and decode can be read independently. */
static uint64_t qpf_ple, qpf_hc_attn, qpf_mixer, qpf_combine, qpf_ffn_mix,
                qpf_moe, qpf_head, qpf_tokens;
/* mixer is the largest prefill label, so its two halves (30 GDN layers and 10
 * full-attention layers) get split into their own stages. Without this the
 * only thing known about 8.6 ms/token was that it was "the mixer". */
static uint64_t qpf_la_proj, qpf_la_conv, qpf_la_rec, qpf_la_onorm, qpf_la_out,
                qpf_fa_proj, qpf_fa_rope, qpf_fa_score, qpf_fa_out;
/* The fa_score label covers one bridge call per layer; these count the calls
 * and time the bridge itself so a gap against tools/q4attn can be attributed
 * to the kernel rather than to the label. */
static uint64_t qpf_attn_calls, qpf_attn_ns, qpf_attn_cpu;
static uint64_t qpf_attn_max, qpf_attn_min, qpf_attn_first;
/* moe is the largest single prefill label; these split it into the router, the
 * top-k selection, the routed experts, the weighted combine and the shared
 * expert, which are five different optimisation problems. */
static uint64_t qpf_moe_router, qpf_moe_sel, qpf_moe_routed, qpf_moe_comb,
                qpf_moe_sh;
/* Where the grouped routed path spends its time: the permuted gather, the two
 * waves, the SiLU between them and the token-serial weighted sum. `routed`
 * alone cannot say whether a slow group is the leaf or the plumbing. */
static uint64_t qpf_moe_gather, qpf_moe_w1, qpf_moe_silu, qpf_moe_w2,
                qpf_moe_xcomb;
static void q4_prof_dump(void) {
    if (qpf_tokens) {
        double pfdiv = (double)qpf_tokens * 1e6;
        fprintf(stderr,
                "q4prof-prefill: %llu tokens — ple %.3f hc_attn %.3f mixer %.3f "
                "combine %.3f ffn_mix %.3f moe %.3f head %.3f ms/token "
                "(sum %.3f)\n",
                (unsigned long long)qpf_tokens,
                (double)qpf_ple / pfdiv, (double)qpf_hc_attn / pfdiv,
                (double)qpf_mixer / pfdiv, (double)qpf_combine / pfdiv,
                (double)qpf_ffn_mix / pfdiv, (double)qpf_moe / pfdiv,
                (double)qpf_head / pfdiv,
                (double)(qpf_ple + qpf_hc_attn + qpf_mixer + qpf_combine +
                         qpf_ffn_mix + qpf_moe + qpf_head) / pfdiv);
        fprintf(stderr,
                "q4prof-prefill-x: LA proj %.3f conv %.3f rec %.3f onorm %.3f "
                "out %.3f | FA proj %.3f rope %.3f score %.3f out %.3f ms/token\n",
                (double)qpf_la_proj / pfdiv, (double)qpf_la_conv / pfdiv,
                (double)qpf_la_rec / pfdiv, (double)qpf_la_onorm / pfdiv,
                (double)qpf_la_out / pfdiv, (double)qpf_fa_proj / pfdiv,
                (double)qpf_fa_rope / pfdiv, (double)qpf_fa_score / pfdiv,
                (double)qpf_fa_out / pfdiv);
        fprintf(stderr,
                "q4prof-moe: router %.3f topk %.3f routed %.3f combine %.3f "
                "shared %.3f ms/token\n",
                (double)qpf_moe_router / pfdiv, (double)qpf_moe_sel / pfdiv,
                (double)qpf_moe_routed / pfdiv, (double)qpf_moe_comb / pfdiv,
                (double)qpf_moe_sh / pfdiv);
        if (qpf_moe_gather)
            fprintf(stderr,
                    "q4prof-moe-xg: gather %.3f w1 %.3f silu %.3f w2 %.3f "
                    "combine %.3f ms/token (sum %.3f of routed)\n",
                    (double)qpf_moe_gather / pfdiv, (double)qpf_moe_w1 / pfdiv,
                    (double)qpf_moe_silu / pfdiv, (double)qpf_moe_w2 / pfdiv,
                    (double)qpf_moe_xcomb / pfdiv,
                    (double)(qpf_moe_gather + qpf_moe_w1 + qpf_moe_silu +
                             qpf_moe_w2 + qpf_moe_xcomb) / pfdiv);
        if (qpf_attn_calls) {
            uint64_t wall = 0, gpu = 0; long calls = 0;
            cwick_metal_q4_attn_prof(&wall, &gpu, &calls);
            fprintf(stderr,
                    "q4prof-attn: %llu calls (%llu fell back to cpu) — "
                    "%.3f ms/call, min %.3f first %.3f max %.3f, "
                    "%.3f ms/token in the bridge\n",
                    (unsigned long long)qpf_attn_calls,
                    (unsigned long long)qpf_attn_cpu,
                    (double)qpf_attn_ns / (double)qpf_attn_calls / 1e6,
                    (double)qpf_attn_min / 1e6, (double)qpf_attn_first / 1e6,
                    (double)qpf_attn_max / 1e6,
                    (double)qpf_attn_ns / pfdiv);
            if (calls > 0)
                fprintf(stderr,
                        "q4prof-attn-gpu: %.3f ms/call wall, %.3f ms/call gpu "
                        "(encode+wait %.3f), %.2f%% of the bridge is the kernel\n",
                        (double)wall / (double)calls / 1e6,
                        (double)gpu / (double)calls / 1e6,
                        (double)(wall - gpu) / (double)calls / 1e6,
                        wall ? 100.0 * (double)gpu / (double)wall : 0.0);
            {
                uint64_t view = 0, copy = 0, gap = 0;
                uint64_t enc_ns = 0, commit_ns = 0, wait_ns = 0;
                cwick_metal_q4_attn_prof2(&view, &copy, &gap);
                cwick_metal_q4_attn_prof3(&enc_ns, &commit_ns, &wait_ns);
                if (calls > 0)
                    fprintf(stderr,
                            "q4prof-attn-split: view %.3f copy %.3f "
                            "encode %.3f commit %.3f wait %.3f "
                            "commit->gpu %.3f ms/call\n",
                            (double)view / (double)calls / 1e6,
                            (double)copy / (double)calls / 1e6,
                            (double)enc_ns / (double)calls / 1e6,
                            (double)commit_ns / (double)calls / 1e6,
                            (double)wait_ns / (double)calls / 1e6,
                            (double)gap / (double)calls / 1e6);
            }
        }
    }
    if (!qp_tokens) return;
    double div = (double)qp_tokens * 1e6;   /* ns/token -> ms/token */
    fprintf(stderr,
            "q4prof: %llu tokens — embed %.3f attn %.3f (hc %.3f mixer %.3f "
            "combine %.3f; LA proj %.3f rec %.3f out %.3f) ffn_mix %.3f "
            "routed %.3f shared %.3f head %.3f ms/token (total %.3f)\n",
            (unsigned long long)qp_tokens,
            (double)qp_embed / div, (double)qp_attn / div,
            (double)qp_hc_attn / div, (double)qp_mixer / div,
            (double)qp_combine / div, (double)qp_la_proj / div,
            (double)qp_la_rec / div, (double)qp_la_out / div,
            (double)qp_ffn_mix / div, (double)qp_routed / div,
            (double)qp_shared / div, (double)qp_head / div,
            /* Every stage between the embed and the head must be in this
             * sum, or the printed total silently disagrees with `step`
             * below and the difference looks like an unexplained cost.
             * qp_moe already contains routed + shared + the router. */
            (double)(qp_embed + qp_attn + qp_ffn_mix + qp_moe + qp_ple +
                     qp_ffn_combine + qp_head) / div);
    fprintf(stderr,
            "q4prof-hc: rms %.3f down %.3f up %.3f gate %.3f inj %.3f "
            "ms/token (sum %.3f)\n",
            (double)qp_hc_rms / div, (double)qp_hc_down / div,
            (double)qp_hc_up / div, (double)qp_hc_gate / div,
            (double)qp_hc_inj / div,
            (double)(qp_hc_rms + qp_hc_down + qp_hc_up + qp_hc_gate +
                     qp_hc_inj) / div);
    fprintf(stderr,
            "q4prof-x: ple %.3f moe %.3f ffn_combine %.3f step %.3f | "
            "FA proj %.3f score %.3f ms/token\n",
            (double)qp_ple / div, (double)qp_moe / div,
            (double)qp_ffn_combine / div, (double)qp_step / div,
            (double)qp_fa_proj / div, (double)qp_fa_score / div);
}
static inline uint64_t q4_prof_mark(uint64_t *p, uint64_t t0) {
    uint64_t now = cwick_prof_ns();
    if (q4_prof_on()) __sync_fetch_and_add(p, now - t0);
    return now;
}

/* CWICK_Q4_DEBUG=1 dumps per-layer norms for the first prefill token. */
/* Set by the first single-token forward: whether the whole-step GPU path was
 * ever offered to this process, and whether it is still alive. */
static int q4_gpu_probed, q4_gpu_live;

static int q4_debug = -1;
static int q4_debug_on(void) {
    if (q4_debug < 0) {
        const char *v = getenv("CWICK_Q4_DEBUG");
        q4_debug = v && v[0] && v[0] != '0' ? 1 : 0;
    }
    return q4_debug;
}
static void q4_dbg_norm(const char *what, const float *v, int n) {
    double ss = 0.0; float mx = 0.0f;
    for (int i = 0; i < n; i++) { ss += (double)v[i] * v[i]; if (fabsf(v[i]) > mx) mx = fabsf(v[i]); }
    CWICK_INFO("q4", "dbg %-6s n=%d rms=%.5f max=%.5f", what, n,
               sqrt(ss / (double)n), mx);
}
/* Optional golden-vector dump: append each trunk layer's post-combine R for
 * the first token of the first prefill chunk. Off unless CWICK_Q4_DUMP is set. */
static void q4_dbg_dump_to(const char *env, float *v, int n, int *init, FILE **fp) {
    if (*init < 0) {
        const char *path = getenv(env);
        *init = path && path[0] ? 1 : 0;
        if (*init) *fp = fopen(path, "wb");
    }
    if (*init && *fp) fwrite(v, sizeof(float), (size_t)n, *fp);
}
static void q4_dbg_dump_layer(float *R, int n) {
    static int init = -1; static FILE *fp = NULL;
    q4_dbg_dump_to("CWICK_Q4_DUMP", R, n, &init, &fp);
}
static void q4_dbg_dump_blk(float *blk, int n) {
    static int init = -1; static FILE *fp = NULL;
    q4_dbg_dump_to("CWICK_Q4_DUMP_BLK", blk, n, &init, &fp);
}
static void q4_dbg_dump_moe(float *blk, int n) {
    static int init = -1; static FILE *fp = NULL;
    q4_dbg_dump_to("CWICK_Q4_DUMP_MOE", blk, n, &init, &fp);
}
static void q4_dbg_dump_amix(float *v, int n) {
    static int init = -1; static FILE *fp = NULL;
    q4_dbg_dump_to("CWICK_Q4_DUMP_AMIX", v, n, &init, &fp);
}
/* The PLE layer is the only layer whose arithmetic the GPU step does not run,
 * so when the residual diverges at exactly that layer the question is whether
 * the host half disagreed or the mixer after it did. This writes R on the way
 * out of ple_layer, on both paths. */
static void q4_dbg_dump_normw(const float *v, int n) {
    static int init = -1; static FILE *fp = NULL;
    q4_dbg_dump_to("CWICK_Q4_DUMP_NORMW", (float *)v, n, &init, &fp);
}
static void q4_dbg_dump_premix(const float *v, int n) {
    static int init = -1; static FILE *fp = NULL;
    q4_dbg_dump_to("CWICK_Q4_DUMP_PREMIX", (float *)v, n, &init, &fp);
}
static void q4_dbg_dump_ple(float *v, int n) {
    static int init = -1; static FILE *fp = NULL;
    q4_dbg_dump_to("CWICK_Q4_DUMP_PLE", v, n, &init, &fp);
}
static void q4_dbg_dump_r0(float *v, int n) {
    static int init = -1; static FILE *fp = NULL;
    q4_dbg_dump_to("CWICK_Q4_DUMP_R0", v, n, &init, &fp);
}
static void q4_dbg_dump_mixin(float *v, int n) {
    static int init = -1; static FILE *fp = NULL;
    q4_dbg_dump_to("CWICK_Q4_DUMP_MIXIN", v, n, &init, &fp);
}
/* Hyper-connection injection gate, two per layer (attn then ffn). Written
 * right after hc_mix so a residual that drifts while every mixer output still
 * agrees can be blamed on the gate rather than the expert path. */
static void q4_dbg_dump_inj(float *v, int n) {
    static int init = -1; static FILE *fp = NULL;
    q4_dbg_dump_to("CWICK_Q4_DUMP_INJ", v, n, &init, &fp);
}
/* Hyper-connection mix internals, for one layer at a time. */
static void q4_dbg_dump_hcx(const char *tag, float *v, int n) {
    static int init1 = -1, init2 = -1, init3 = -1;
    static FILE *f1 = NULL, *f2 = NULL, *f3 = NULL;
    if (!strcmp(tag, "xn")) q4_dbg_dump_to("CWICK_Q4_DUMP_HCXN", v, n, &init1, &f1);
    else if (!strcmp(tag, "gate")) q4_dbg_dump_to("CWICK_Q4_DUMP_HCGATE", v, n, &init2, &f2);
    else q4_dbg_dump_to("CWICK_Q4_DUMP_HCMIX", v, n, &init3, &f3);
}
static void q4_dbg_dump_sg(float *v, int n) {
    static int init = -1; static FILE *fp = NULL;
    q4_dbg_dump_to("CWICK_Q4_DUMP_SG", v, n, &init, &fp);
}
static void q4_dbg_dump_wgt(float *v, int n) {
    static int init = -1; static FILE *fp = NULL;
    q4_dbg_dump_to("CWICK_Q4_DUMP_WGT", v, n, &init, &fp);
}
static void q4_dbg_dump_ey(float *v, int n) {
    static int init = -1; static FILE *fp = NULL;
    q4_dbg_dump_to("CWICK_Q4_DUMP_EY", v, n, &init, &fp);
}
static void q4_dbg_dump_routed(float *v, int n) {
    static int init = -1; static FILE *fp = NULL;
    q4_dbg_dump_to("CWICK_Q4_DUMP_ROUTED", v, n, &init, &fp);
}
static void q4_dbg_dump_shared(float *v, int n) {
    static int init = -1; static FILE *fp = NULL;
    q4_dbg_dump_to("CWICK_Q4_DUMP_SHARED", v, n, &init, &fp);
}
static void q4_dbg_dump_router(float *v, int n) {
    static int init = -1; static FILE *fp = NULL;
    q4_dbg_dump_to("CWICK_Q4_DUMP_ROUTER", v, n, &init, &fp);
}
/* Grouped-expert permuted buffers. Written once, for the first layer of the
 * first chunk: the three of them are what separates "the gather is wrong"
 * from "the first wave is wrong" from "the second wave is wrong". */
static void q4_dbg_dump_xp(float *v, int n) {
    static int init = -1; static FILE *fp = NULL;
    q4_dbg_dump_to("CWICK_Q4_DUMP_XP", v, n, &init, &fp);
}
static void q4_dbg_dump_gp(float *v, int n) {
    static int init = -1; static FILE *fp = NULL;
    q4_dbg_dump_to("CWICK_Q4_DUMP_GP", v, n, &init, &fp);
}
static void q4_dbg_dump_yp(float *v, int n) {
    static int init = -1; static FILE *fp = NULL;
    q4_dbg_dump_to("CWICK_Q4_DUMP_YP", v, n, &init, &fp);
}
static void q4_dbg_dump_sel(const int *sel, int n) {
    static int init = -1; static FILE *fp = NULL;
    float tmp[Q4_MAX_EXPERTS];
    for (int i = 0; i < n; i++) tmp[i] = (float)sel[i];
    q4_dbg_dump_to("CWICK_Q4_DUMP_SEL", tmp, n, &init, &fp);
}
static __attribute__((unused)) void q4_dbg_dump_close(void) {
    static int done = 0;
    if (!done) { done = 1; /* flushed at process exit */ }
}
/* Decode-only Metal batch for the routed experts.
 *
 * A decode step issues 40 layers x 8 experts x 3 FP8 GEMVs = 960 separate
 * dispatches. Measured on this machine the FP8 kernel itself is ~12 us while
 * the fork/join around it is ~34 us, so dispatch dominates. The Metal batch
 * bridge already encodes a whole wave into one command buffer: gate+up for
 * the eight selected experts share `x` and are independent, down consumes
 * their SiLU product. That turns 24 round trips per layer into two.
 *
 * The switch is off by default until the A/B is recorded; --backend metal
 * alone must not silently change the answer. A rejected batch leaves every
 * output untouched (the bridge copies results only on success), so the CPU
 * group below is a complete fallback, not a partial repair. */
static int q4_expert_batch_wanted(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("CWICK_Q4_EXPERT_BATCH");
        on = (v && *v && *v != '0') ? 1 : 0;
    }
    return on && cwick_metal_backend_active();
}

/* Prefill runs one token at a time (the GDN/conv recurrence is sequential),
 * so each token's MoE is a batch=1 expert evaluation just like decode. The
 * scratch buffers are Q4_CHUNK-wide and reused per token, so the same expert
 * grouping decode uses is safe here. Historically prefill passed batch_ok=0,
 * forcing K serial GEMVs per layer; CWICK_Q4_PREFILL_GROUP=0 restores that. */
static int q4_prefill_group_wanted(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("CWICK_Q4_PREFILL_GROUP");
        on = (v && (*v == '0' || *v == 'o' || *v == 'O' || *v == 'f')) ? 0 : 1;
    }
    return on;
}

/* The CPU counterpart keeps the dispatch batching but not the GPU kernel.
 * It hands the flattened (expert, output row) space to one pool_for per
 * wave; every leaf is cwick_gemv_fp8_sub, the same column kernel the serial
 * path uses, so the dot product and its summation order are unchanged. */
static int q4_expert_group_wanted(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("CWICK_Q4_MOE_GROUP");
        on = (v && (*v == '0' || *v == 'o' || *v == 'O' || *v == 'f')) ? 0 : 1;
    }
    return on;
}

/* Layer-major prefill currently flattens (token, slot, column) into one pool
 * job. Each job is a one-token GEMV, so an expert selected by 16 tokens in a
 * chunk has its FP8 matrix walked 16 times. CWICK_Q4_PF_XGROUP=1 permutes the
 * token/slot assignments by expert first, then maps one worker to
 * (expert, column) and loops over that expert's tokens inside the leaf. Same
 * cwick_gemv_fp8_rows_range arithmetic, same number of dot products, far
 * better weight locality. Off until the greedy A/B is recorded. */
static int q4_pf_expert_group_wanted(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("CWICK_Q4_PF_XGROUP");
        on = (v && *v && *v != '0') ? 1 : 0;
    }
    return on;
}

/* Same idea for the resident BF16 projections: q/k/v, gate/up and the
 * hyper-connection down/inject pairs are independent and currently each pay
 * their own fork/join. cwick_gemv_bf16_group uses the same column kernel, so
 * every output row keeps its old summation order. */
static int q4_dense_group_wanted(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("CWICK_Q4_DENSE_GROUP");
        on = (v && (*v == '0' || *v == 'o' || *v == 'O' || *v == 'f')) ? 0 : 1;
    }
    return on;
}

/* One command buffer for a group of independent resident BF16 projections.
 * The bridge refuses anything it cannot serve without copying, so a failed
 * add/end leaves every output untouched and the caller redoes the group on
 * the CPU with cwick_gemv_bf16_group(). */
static int q4_metal_bf16_group(const cwick_gemv_bf16_item *items, int n) {
    if (!cwick_metal_backend_active()) return 0;
    void *b = cwick_metal_bf16_batch_begin();
    if (!b) return 0;
    int ok = 1;
    for (int i = 0; ok && i < n; i++)
        ok = cwick_metal_bf16_batch_add(b, items[i].w_bf16, items[i].in,
                                        items[i].out, items[i].k, items[i].cols);
    if (ok) ok = cwick_metal_bf16_batch_end(b);
    /* There is no explicit abort for the BF16 bridge: begin() resets every
     * per-window field, so a bad window is simply never consumed. */
    return ok;
}

static int q4_head_gpu_wanted(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("CWICK_Q4_HEAD_GPU");
        on = (v && (*v == '0' || *v == 'o' || *v == 'O' || *v == 'f')) ? 0 : 1;
    }
    return on;
}

static int q4_dense_gpu_wanted(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("CWICK_Q4_DENSE_GPU");
        on = (v && *v && *v != '0') ? 1 : 0;
    }
    return on;
}

/* One command buffer for a whole *group* of independent projections, instead
 * of one command buffer per projection (what CWICK_Q4_DENSE_GPU did in §152).
 * Each item still runs the same per-column bf16 kernel, so every output row
 * keeps its original summation order -- bit-for-bit identical to the CPU
 * group path. The point is to amortise the commit across k projections. */
static int q4_dense_batch_wanted(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("CWICK_Q4_DENSE_BATCH");
        on = (v && *v && *v != '0') ? 1 : 0;
    }
    return on && cwick_metal_backend_active();
}

static int q4_rec_scalar_wanted(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("CWICK_Q4_REC_SCALAR");
        v = (e && *e && *e != '0') ? 1 : 0;
    }
    return v;
}

/* The depthwise conv (8192 channels) and the GDN state update (32 value heads
 * x 128 rows) are per-element independent, but both used to run entirely on
 * the calling thread while eleven cores sat idle. Each output keeps exactly
 * the taps and the NEON block order it had, so the split is invisible to the
 * arithmetic. CWICK_Q4_LA_PARA=0 puts both back on the caller for the A/B. */
static int q4_la_para_wanted(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("CWICK_Q4_LA_PARA");
        v = (e && (*e == '0' || *e == 'o' || *e == 'O' || *e == 'f')) ? 0 : 1;
    }
    return v;
}
#define q4_conv_para_wanted() q4_la_para_wanted()
#define q4_rec_para_wanted()  q4_la_para_wanted()

static int q4_small_serial_wanted(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("CWICK_Q4_SMALL_SERIAL");
        v = (e && *e && *e != '0') ? 1 : 0;
    }
    return v;
}

static int q4_para_small_wanted(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("CWICK_Q4_PARA_SMALL");
        v = (e && *e && *e != '0') ? 1 : 0;
    }
    return v;
}

/* Parallelise only the HC down+inject group (256+4 rows), leaving the up
 * projection on its default path. CWICK_Q4_PARA_SMALL also forces up, which
 * is already parallel at 8192 rows and only adds a redundant dispatch. */
static int q4_hc_down_para_wanted(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("CWICK_Q4_HC_DOWN_PARA");
        v = (e && *e == '0') ? 0 : 1;   /* default on; =0 restores serial */
    }
    return v;
}

static inline float silu(float x) { return x / (1.0f + expf(-x)); }
static inline float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float softplus(float x) {
    return x > 20.0f ? x : log1pf(expf(x));
}

/* RMSNorm with an optional group size (grouped RMSNorm on the wide stream). */
static void rms_norm(float *out, const float *x, const float *w, int n, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float r = 1.0f / sqrtf(ss / (float)n + eps);
    if (w) for (int i = 0; i < n; i++) out[i] = x[i] * r * (1.0f + w[i]);
    else   for (int i = 0; i < n; i++) out[i] = x[i] * r;
}
static void grouped_rms(float *out, const float *x, const float *w,
                        int groups, int n, float eps) {
    for (int g = 0; g < groups; g++)
        rms_norm(out + (size_t)g * n, x + (size_t)g * n,
                 w ? w + (size_t)g * n : NULL, n, eps);
}
static void l2_norm(float *x, int n, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float r = 1.0f / sqrtf(ss + eps);
    for (int i = 0; i < n; i++) x[i] *= r;
}
static void rope_apply(float *v, int rd, const float *cos, const float *sin) {
    int half = rd / 2;
    for (int i = 0; i < half; i++) {
        float a = v[i], b = v[i + half];
        v[i] = a * cos[i] - b * sin[i];
        v[i + half] = a * sin[i] + b * cos[i];
    }
}

void q4_idx_block_build(q4_model *m, q4_layer *L, int l, int64_t b) {
    const q4_config *c = &m->cfg;
    const int idim = c->index_head_dim > 0 ? c->index_head_dim : 128;
    const int comp = c->index_compress > 0 ? c->index_compress : 4;
    if (idim <= 0 || idim > 512 || !m->idxcache[l] || !m->idxblk[l]) return;
    const float *raw = m->idxcache[l] + (size_t)(b * comp) * (size_t)idim;
    float *dst = m->idxblk[l] + (size_t)b * (size_t)idim;
    float tmp[512];
    for (int d = 0; d < idim; d++) {
        float s = 0.0f;
        for (int j = 0; j < comp; j++) s += raw[(size_t)j * idim + d];
        tmp[d] = s / (float)comp;
    }
    float ss = 0.0f;
    for (int d = 0; d < idim; d++) ss += tmp[d] * tmp[d];
    const float r = 1.0f / sqrtf(ss / (float)idim + c->rms_eps);
    const float *kw = L->idx_k_norm.v;
    for (int d = 0; d < idim; d++)
        dst[d] = tmp[d] * r * (kw ? (1.0f + kw[d]) : 1.0f);
    int rd = c->rotary_dim;
    if (rd > idim) rd = idim;
    if (rd >= 2 && m->rope_cos && m->rope_sin) {
        const float *rc = m->rope_cos + (size_t)(b * comp) * (size_t)(c->rotary_dim / 2);
        const float *rs = m->rope_sin + (size_t)(b * comp) * (size_t)(c->rotary_dim / 2);
        rope_apply(dst, rd, rc, rs);
    }
}

/* Gate reduction: mixed[d] = mean_s sigmoid(gate[s*E+d]) * xn[s*E+d].
 *
 * The only expensive part is 4 x E expf per call, and this runs twice per
 * layer, so it was 1.3 ms/token of single-threaded libm on an otherwise idle
 * machine. Output d depends on column d alone, and the per-d accumulation
 * order (s ascending, in double) is unchanged, so the split is invisible. */
typedef struct {
    const float *gate, *xn;
    float *mixed;
    int E, HC;
} q4_hcmixed_arg;

static void q4_hcmixed_range(void *argp, int64_t d0, int64_t d1) {
    q4_hcmixed_arg *a = (q4_hcmixed_arg *)argp;
    const int E = a->E, HC = a->HC;
    for (int64_t d = d0; d < d1; d++) {
        double acc = 0.0;
        for (int s = 0; s < HC; s++) {
            int j = s * E + (int)d;
            acc += (double)sigmoid(a->gate[j]) * a->xn[j];
        }
        a->mixed[d] = (float)(acc / HC);
    }
}

/* ------------------------------------------------------------------ */
/* Hyper-connection mixing                                             */
/* ------------------------------------------------------------------ */
/* mixed[d] = mean_s sigmoid(gate[s*E+d]) * xn[s*E+d]
 * inj[s]   = 2*sigmoid(inject[xn][s]/hc)  (computed in-place into inj) */
static void hc_mix(q4_model *m, const float *R,
                   const q4_vec *norm, const q4_mat *down, const q4_mat *up,
                   const q4_mat *inject, float *mixed, float *inj,
                   float *xn, float *lo, float *gate) {
    const q4_config *c = &m->cfg;
    const int E = c->dim, HC = c->hc_count, HD = E * HC, RANK = c->hc_lowrank;
    int inject_grouped = 0;
    uint64_t hmark = q4_prof_on() ? cwick_prof_ns() : 0;
    q4_dbg_dump_premix(R, HD);
    q4_dbg_dump_normw(norm->v, HD);
    grouped_rms(xn, R, norm->v, HC, E, c->rms_eps);
    q4_dbg_dump_hcx("xn", xn, HD);
    hmark = q4_prof_mark(&qp_hc_rms, hmark);
    /* down: [RANK, HD] * xn[HD] -> lo[RANK] */
    int down_on_gpu = 0;
    if (q4_small_serial_wanted()) {
        down_on_gpu = 1;   /* already computed; skip the pool/GPU branches */
        cwick_gemv_bf16_serial(lo, HD, RANK, xn, down->w);
        if (inject && inj) {
            cwick_gemv_bf16_serial(m->scratch_c, HD, HC, xn, inject->w);
            inject_grouped = 1;
        }
    } else if (q4_dense_gpu_wanted()) {
        cwick_gemv_bf16_item di = { lo, HD, RANK, xn, down->w };
        down_on_gpu = q4_metal_bf16_group(&di, 1);
    }
    if (!down_on_gpu && q4_dense_group_wanted() && inject && inj) {
        cwick_gemv_bf16_item gi[2] = {
            { lo, HD, RANK, xn, down->w },
            { m->scratch_c, HD, HC, xn, inject->w },
        };
        if (q4_dense_batch_wanted()) {
            if (!q4_metal_bf16_group(gi, 2)) {
                if (q4_para_small_wanted()) cwick_gemv_bf16_group_parallel(gi, 2);
                else                       cwick_gemv_bf16_group(gi, 2);
            }
            inject_grouped = 1;   /* both rows computed by either path */
        } else if (q4_para_small_wanted() || q4_hc_down_para_wanted())
            cwick_gemv_bf16_group_parallel(gi, 2);
        else                              cwick_gemv_bf16_group(gi, 2);
    } else if (!down_on_gpu) {
        cwick_gemv_bf16(lo, HD, RANK, xn, down->w);
    }
    hmark = q4_prof_mark(&qp_hc_down, hmark);
    for (int r = 0; r < RANK; r++) lo[r] = silu(lo[r] / (float)HC);
    /* up: [HD, RANK] * lo[RANK] -> gate[HD] */
    if (q4_small_serial_wanted()) {
        cwick_gemv_bf16_serial(gate, RANK, HD, lo, up->w);
    } else if (q4_para_small_wanted()) {
        cwick_gemv_bf16_parallel(gate, RANK, HD, lo, up->w);
    } else if (q4_dense_gpu_wanted()) {
        cwick_gemv_bf16_item ui = { gate, RANK, HD, lo, up->w };
        if (!q4_metal_bf16_group(&ui, 1))
            cwick_gemv_bf16(gate, RANK, HD, lo, up->w);
    } else {
        cwick_gemv_bf16(gate, RANK, HD, lo, up->w);
    }
    hmark = q4_prof_mark(&qp_hc_up, hmark);
    q4_dbg_dump_hcx("gate", gate, HD);
    q4_hcmixed_arg ma = { gate, xn, mixed, E, HC };
    if (q4_la_para_wanted()) cwick_pool_for(E, &ma, q4_hcmixed_range);
    else                     q4_hcmixed_range(&ma, 0, E);
    hmark = q4_prof_mark(&qp_hc_gate, hmark);
    if (inject && inj) {
        float *tmp = m->scratch_c;
        if (!inject_grouped)
            cwick_gemv_bf16(tmp, HD, HC, xn, inject->w);
        for (int s = 0; s < HC; s++) inj[s] = 2.0f * sigmoid(tmp[s] / (float)HC);
        q4_dbg_dump_inj(inj, HC);
    }
    q4_prof_mark(&qp_hc_inj, hmark);
}
static void hc_combine(q4_model *m, float *R, const float *out, const float *inj) {
    const q4_config *c = &m->cfg;
    const int E = c->dim, HC = c->hc_count;
    for (int s = 0; s < HC; s++) {
        float *dst = R + (size_t)s * E;
        for (int d = 0; d < E; d++) dst[d] += inj[s] * out[d];
    }
}

/* ------------------------------------------------------------------ */
/* PLE (hashed n-gram embedding) — one layer only                      */
/* ------------------------------------------------------------------ */
/* Hash the newest-first history `prev` and advance it. EOS cuts context. */
static void ple_step(q4_model *m, q4_layer *L, int token, int *prev,
                     uint32_t *rows) {
    const int ngram = 3, per = 8;
    const int eos = m->cfg.eos_id ? m->cfg.eos_id : 248044;
    int ctx[3];
    bool cut = false;
    ctx[0] = token;
    for (int s = 1; s < ngram; s++) {
        int t = cut ? eos : prev[s - 1];
        cut = cut || t == eos;
        ctx[s] = cut ? eos : t;
    }
    for (int n = 2; n <= ngram; n++) {
        uint64_t mixed = (uint64_t)(uint32_t)ctx[0] * (uint64_t)L->ple_multipliers[0];
        for (int j = 1; j < n; j++)
            mixed ^= (uint64_t)(uint32_t)ctx[j] * (uint64_t)L->ple_multipliers[j];
        for (int g = 0; g < per; g++) {
            int h = (n - 2) * per + g;
            uint64_t v = L->ple_head_vocab ? (uint64_t)L->ple_head_vocab[h] : 10000019u;
            uint64_t o = L->ple_head_offset ? (uint64_t)L->ple_head_offset[h] : 0;
            rows[h] = (uint32_t)(mixed % (v ? v : 10000019u)) + (uint32_t)o;
        }
    }
    for (int s = ngram - 1; s > 0; s--) prev[s] = prev[s - 1];
    prev[0] = token;
}

/* The n-gram shards are row ranges of one logical table, not one table per
 * head. A head's hashed row already carries its global offset and may cross
 * a shard boundary, so the shard is derived from the row, not the head. */
static const uint8_t *ngram_row(q4_model *m, q4_layer *L, uint32_t row) {
    if (!L->ngram_shards || L->ngram_rows <= 0) return NULL;
    int64_t shard = (int64_t)row / L->ngram_rows;
    int64_t within = (int64_t)row % L->ngram_rows;
    if (shard < 0 || shard >= m->cfg.ngram_parts) return NULL;
    return L->ngram_shards[shard] + (size_t)within * (size_t)L->ngram_head_dim;
}

static void ple_layer(q4_model *m, q4_layer *L, int l, int token, float *R) {
    (void)l;
    const int ptrace = getenv("CWICK_Q4_PLE_TRACE") != NULL;
    if (ptrace)
        fprintf(stderr, "q4: ple in  tok %d R %.6f %.6f %.6f\n", token,
                (double)R[0], (double)R[1], (double)R[2]);
    const q4_config *c = &m->cfg;
    const int E = c->dim, HC = c->hc_count, HD = E * HC;
    const int nh = L->n_ple_heads, hd = L->ngram_head_dim;
    /* emb is scratch_a[0..E]; gather 16 heads x hd into E floats. */
    float *emb = m->scratch_a;
    uint32_t rows[16];
    const int p0 = m->ple_prev[0], p1 = m->ple_prev[1];
    ple_step(m, L, token, m->ple_prev, rows);
    if (ptrace) {
        /* History is the one piece of PLE state that is not a function of this
         * token: if two runs agree on `rows` and disagree on the residual, the
         * conv ring is what drifted. Both are printed pre-update. */
        double hs = 0.0;
        const int hr = 9;
        for (size_t i = 0; i < (size_t)hr * HD; i++) hs += (double)m->ple_hist[i];
        fprintf(stderr, "q4: ple rows %u %u %u hist_sum %.4f prev %d %d\n",
                rows[0], rows[1], rows[2], hs, p0, p1);
    }
    /* Decode FP8 rows with the one shared BF16 scale. */
    for (int h = 0; h < nh; h++) {
        const uint8_t *row = ngram_row(m, L, rows[h]);
        if (!row) continue;
        for (int d = 0; d < hd; d++)
            emb[h * hd + d] = ds_e4m3_to_f32(row[d]) * L->ngram_scale;
    }

    float *key = m->scratch_b;     /* HD */
    float *keyn = m->scratch_c;    /* HD */
    float *query = m->xn;          /* reused, HD */
    cwick_gemv_bf16(key, E, HD, emb, L->ple_key.w);
    grouped_rms(keyn, key, L->ple_key_norm.v, HC, E, c->rms_eps);
    grouped_rms(query, R, L->ple_query_norm.v, HC, E, c->rms_eps);
    /* value = value_proj * emb (E x E). Use a fresh scratch region. */
    float *val = (float *)cwick_xmalloc((size_t)E * sizeof(float));
    cwick_gemv_bf16(val, E, E, emb, L->ple_value.w);
    float *gated = (float *)cwick_xmalloc((size_t)HD * sizeof(float));
    float *normed = (float *)cwick_xmalloc((size_t)HD * sizeof(float));
    for (int s = 0; s < HC; s++) {
        double dot = 0.0;
        for (int d = 0; d < E; d++)
            dot += (double)keyn[s * E + d] * query[s * E + d];
        float g = (float)(dot / sqrt((double)E));
        float mag = sqrtf(fmaxf(fabsf(g), 1e-6f));
        g = sigmoid(g > 0.0f ? mag : (g < 0.0f ? -mag : 0.0f));
        for (int d = 0; d < E; d++) gated[s * E + d] = g * val[d];
    }
    grouped_rms(normed, gated, L->ple_conv_norm.v, HC, E, c->rms_eps);
    /* depthwise conv, kernel 4 dilated by ngram=3 */
    const int conv = 4, hist_rows = (conv - 1) * 3;
    for (int ch = 0; ch < HD; ch++) {
        double acc = 0.0;
        for (int k = 0; k < conv; k++) {
            int back = (conv - 1 - k) * 3;
            float xk = back == 0 ? normed[ch]
                                 : m->ple_hist[(size_t)(hist_rows - back) * HD + ch];
            acc += (double)L->ple_conv.v[(size_t)ch * conv + k] * xk;
        }
        R[ch] += gated[ch] + silu((float)acc);
    }
    if (ptrace)
        fprintf(stderr, "q4: ple out tok %d R %.6f %.6f %.6f\n", token,
                (double)R[0], (double)R[1], (double)R[2]);
    memmove(m->ple_hist, m->ple_hist + HD, (size_t)(hist_rows - 1) * HD * sizeof(float));
    memcpy(m->ple_hist + (size_t)(hist_rows - 1) * HD, normed, (size_t)HD * sizeof(float));
    free(val); free(gated); free(normed);
}

/* Host-side half of the GPU PLE layer: hash the token history and gather the
 * n-gram embedding rows into a float vector the GPU projections read. The
 * projections, norms, gate and dilated conv all run in the GPU step. */
void q4_ple_emb_host(q4_model *m, q4_layer *L, int token, float *emb) {
    const int nh = L->n_ple_heads, hd = L->ngram_head_dim;
    uint32_t rows[16];
    static float lut[256];
    static int lut_ready;
    if (!lut_ready) {
        for (int i = 0; i < 256; i++) lut[i] = ds_e4m3_to_f32((uint8_t)i);
        lut_ready = 1;
    }
    ple_step(m, L, token, m->ple_prev, rows);
    const float sc = L->ngram_scale;
    for (int h = 0; h < nh; h++) {
        const uint8_t *row = ngram_row(m, L, rows[h]);
        if (!row) continue;
        float *dst = emb + (size_t)h * (size_t)hd;
        for (int d = 0; d < hd; d++) dst[d] = lut[row[d]] * sc;
    }
}

void q4_state_trace(q4_model *m, int64_t pos, const char *who) {
    if (!getenv("CWICK_Q4_STATE_TRACE")) return;
    const q4_config *c = &m->cfg;
    const int kd = c->lin_k_heads * c->lin_k_dim;
    const int vd = c->lin_v_heads * c->lin_v_dim;
    const size_t ssmn = (size_t)c->lin_v_heads * c->lin_v_dim * c->lin_k_dim;
    const size_t convn = (size_t)c->conv_kernel * (size_t)(2 * kd + vd);
    const size_t kvn = (size_t)(pos + 1) * c->n_kv_heads * c->head_dim;
    fprintf(stderr, "q4: state %s pos %lld", who, (long long)pos);
    for (int l = 0; l < c->n_layers && l < 8; l++) {
        double ss = 0.0, cs = 0.0, ks = 0.0, vs = 0.0;
        if (c->is_linear[l]) {
            for (size_t i = 0; i < ssmn; i++) ss += m->ssm_state[l][i];
            for (size_t i = 0; i < convn; i++) cs += m->conv_state[l][i];
            fprintf(stderr, "  L%d ssm %.6f conv %.6f", l, ss, cs);
        } else {
            const size_t row = (size_t)c->n_kv_heads * c->head_dim;
            for (size_t i = 0; i < kvn; i++) ks += m->kcache[l][i];
            for (size_t i = 0; i < kvn; i++) vs += m->vcache[l][i];
            double kn = 0.0, vn = 0.0;
            for (size_t i = 0; i < row; i++) {
                kn += m->kcache[l][(size_t)pos * row + i];
                vn += m->vcache[l][(size_t)pos * row + i];
            }
            fprintf(stderr, "  L%d kc %.6f vc %.6f [row %lld k %.6f v %.6f]",
                    l, ks, vs, (long long)pos, kn, vn);
        }
    }
    fprintf(stderr, "\n");
    fflush(stderr);
    const char *path = getenv("CWICK_Q4_STATE_DUMP");

    if (path && path[0]) {
        const size_t row = (size_t)c->n_kv_heads * c->head_dim;
        for (int l = 0; l < c->n_layers; l++) {
            char nm[600];
            if (c->is_linear[l]) {
                /* The conv window is the one recurrent state whose *shape* the
                 * two paths may legitimately disagree on (the CPU keeps K-1
                 * rows oldest-first; a kernel that rotates writes a spare
                 * K-th row), so it is dumped rather than summarised: the
                 * checksum of a rotated window differs even when the taps the
                 * conv actually reads are identical. */
                /* pos in the name: one file per step, so divergence between
                 * the two paths can be located to the step that caused it
                 * instead of only being visible in the final state. */
                snprintf(nm, sizeof(nm), "%s.%s%lld.L%d.cv", path, who,
                         (long long)pos, l);
                FILE *f = fopen(nm, "wb");
                if (f) {
                    fwrite(m->conv_state[l], sizeof(float), convn, f);
                    fclose(f);
                }
                snprintf(nm, sizeof(nm), "%s.%s%lld.L%d.ss", path, who,
                         (long long)pos, l);
                f = fopen(nm, "wb");
                if (f) {
                    fwrite(m->ssm_state[l], sizeof(float), ssmn, f);
                    fclose(f);
                }
                continue;
            }
            snprintf(nm, sizeof(nm), "%s.%s%lld.L%d.kc", path, who,
                     (long long)pos, l);
            FILE *f = fopen(nm, "wb");
            if (f) {
                fwrite(m->kcache[l], sizeof(float), (size_t)(pos + 1) * row, f);
                fclose(f);
            }
            snprintf(nm, sizeof(nm), "%s.%s%lld.L%d.vc", path, who,
                     (long long)pos, l);
            f = fopen(nm, "wb");
            if (f) {
                fwrite(m->vcache[l], sizeof(float), (size_t)(pos + 1) * row, f);
                fclose(f);
            }
        }
    }
}

/* The GPU step runs 39 of the 40 layers inside one command buffer and hands
 * this one back to the host: PLE hashes a ring of token ids, which is host
 * state rather than a tensor. Exposed here so q4_gpu.c can call exactly the
 * function the CPU path calls -- a second implementation would be a second
 * thing to keep in step. */
void q4_ple_layer_host(q4_model *m, q4_layer *L, int l, int token, float *R) {
    const int trace = getenv("CWICK_Q4_PLE_TRACE") != NULL;
    if (trace)
        fprintf(stderr, "q4: ple in  tok %d R %.6f %.6f %.6f\n", token,
                (double)R[0], (double)R[1], (double)R[2]);
    ple_layer(m, L, l, token, R);
    if (trace)
        fprintf(stderr, "q4: ple out tok %d R %.6f %.6f %.6f\n", token,
                (double)R[0], (double)R[1], (double)R[2]);
    q4_dbg_dump_ple(R, m->cfg.dim * m->cfg.hc_count);
}

/* ------------------------------------------------------------------ */
/* Gated DeltaNet (linear attention) — one token                       */
/* ------------------------------------------------------------------ */
/* The depthwise conv and the state update are the two places in a linear
 * layer where the work is neither a projection (pool-split already) nor a
 * handful of scalars. Both were running entirely on the calling thread:
 * 40 layers' worth measured 1.3 ms/token for the conv and 4.2 ms/token for
 * the recurrence, on a machine with twelve cores doing nothing. Every output
 * element is a function of its own channel (conv) or its own (value head,
 * value row) (recurrence), so splitting them changes no arithmetic at all --
 * same taps, same NEON block, same order inside each element. */
typedef struct {
    const float *w;      /* [qkv][K] depthwise taps */
    const float *hist;   /* [K-1][qkv], oldest first */
    const float *cur;    /* qkv projection output */
    float *conv;
    int qkv, K;
} q4_conv_arg;

static void q4_conv_range(void *argp, int64_t c0, int64_t c1) {
    q4_conv_arg *a = (q4_conv_arg *)argp;
    const int qkv = a->qkv, K = a->K;
    for (int64_t ch = c0; ch < c1; ch++) {
        double acc = (double)a->w[(size_t)ch * K + (K - 1)] * a->cur[ch];
        for (int k = 0; k + 1 < K; k++)
            acc += (double)a->w[(size_t)ch * K + k] * a->hist[(size_t)k * qkv + ch];
        a->conv[ch] = silu((float)acc);
    }
}

/* One item is half a value head's rows: 64 items over twelve workers keeps
 * the tail shorter than 32 whole heads would, and the per-head decay/beta
 * setup is two expf, which is noise next to dv*dk of arithmetic. */
typedef struct {
    const q4_layer *L;
    const float *q, *k, *v, *z, *gb, *ga;
    float *o;
    float *S;            /* [HV][dv][dk] */
    int dk, dv, group;
    int scalar;
} q4_gdn_arg;

static void q4_gdn_range(void *argp, int64_t i0, int64_t i1) {
    q4_gdn_arg *a = (q4_gdn_arg *)argp;
    const int dk = a->dk, dv = a->dv;
    for (int64_t i = i0; i < i1; i++) {
        int vh = (int)(i >> 1);
        int half = (int)(i & 1);
        int j0 = half ? dv / 2 : 0;
        int j1 = half ? dv : dv / 2;
        int kh = vh / a->group;
        const float *qh = a->q + (size_t)kh * dk;
        const float *kk = a->k + (size_t)kh * dk;
        const float *vv = a->v + (size_t)vh * dv;
        float a_log = a->L->lin_a_log.v[vh];
        float dt = a->L->lin_dt_bias.v[vh];
        float g = -expf(a_log) * softplus(a->ga[vh] + dt);
        float decay = expf(g);
        float bet = sigmoid(a->gb[vh]);
        float *S = a->S + (size_t)vh * dv * dk;   /* [dv][dk] */
        for (int j = j0; j < j1; j++) {
            float *sj = S + (size_t)j * dk;
            float dot = 0.0f;
#if defined(__aarch64__) && defined(__ARM_NEON__)
            if (!a->scalar) {
                float32x4_t vdec = vdupq_n_f32(decay), d0 = vdupq_n_f32(0.0f),
                            d1 = d0;
                for (int i2 = 0; i2 + 8 <= dk; i2 += 8) {
                    float32x4_t s0 = vmulq_f32(vld1q_f32(sj + i2), vdec);
                    float32x4_t s1 = vmulq_f32(vld1q_f32(sj + i2 + 4), vdec);
                    d0 = vfmaq_f32(d0, s0, vld1q_f32(kk + i2));
                    d1 = vfmaq_f32(d1, s1, vld1q_f32(kk + i2 + 4));
                    vst1q_f32(sj + i2, s0);
                    vst1q_f32(sj + i2 + 4, s1);
                }
                dot = vaddvq_f32(vaddq_f32(d0, d1));
                for (int i2 = dk - (dk & 7); i2 < dk; i2++) {
                    sj[i2] *= decay;
                    dot += sj[i2] * kk[i2];
                }
            } else
#endif
            {
                for (int i2 = 0; i2 < dk; i2++) {
                    sj[i2] *= decay;
                    dot += sj[i2] * kk[i2];
                }
            }
            float delta = bet * (vv[j] - dot);
            float acc = 0.0f;
#if defined(__aarch64__) && defined(__ARM_NEON__)
            if (!a->scalar) {
                float32x4_t vd = vdupq_n_f32(delta), e0 = vdupq_n_f32(0.0f),
                            e1 = e0;
                for (int i2 = 0; i2 + 8 <= dk; i2 += 8) {
                    float32x4_t s0 = vfmaq_f32(vld1q_f32(sj + i2),
                                               vld1q_f32(kk + i2), vd);
                    float32x4_t s1 = vfmaq_f32(vld1q_f32(sj + i2 + 4),
                                               vld1q_f32(kk + i2 + 4), vd);
                    e0 = vfmaq_f32(e0, s0, vld1q_f32(qh + i2));
                    e1 = vfmaq_f32(e1, s1, vld1q_f32(qh + i2 + 4));
                    vst1q_f32(sj + i2, s0);
                    vst1q_f32(sj + i2 + 4, s1);
                }
                acc = vaddvq_f32(vaddq_f32(e0, e1));
                for (int i2 = dk - (dk & 7); i2 < dk; i2++) {
                    sj[i2] += kk[i2] * delta;
                    acc += sj[i2] * qh[i2];
                }
            } else
#endif
            {
                for (int i2 = 0; i2 < dk; i2++) {
                    sj[i2] += kk[i2] * delta;
                    acc += sj[i2] * qh[i2];
                }
            }
            a->o[(size_t)vh * dv + j] = acc;
        }
    }
}

/* Chunked forms of the same kernels: one dispatch covers every token in the
 * chunk, with each channel (conv) or each (value head, row half) (recurrence)
 * walking the tokens in order inside its leaf. The sequential state update and
 * the per-element arithmetic order are unchanged, so the result stays
 * bit-identical to one dispatch per token; the only difference is that a
 * 512-token chunk costs one fork/join per layer instead of 512. */
typedef struct {
    const float *w, *hist;
    const float *qkv_all;
    float *conv_all;
    int qkv, K, n;
} q4_conv_batch_arg;

static void q4_conv_batch_range(void *argp, int64_t c0, int64_t c1) {
    q4_conv_batch_arg *a = (q4_conv_batch_arg *)argp;
    const int qkv = a->qkv, K = a->K, n = a->n;
    float *hist = (float *)a->hist;
    for (int64_t ch = c0; ch < c1; ch++) {
        for (int t = 0; t < n; t++) {
            double acc = (double)a->w[(size_t)ch * K + (K - 1)]
                       * a->qkv_all[(size_t)t * qkv + ch];
            for (int k = 0; k + 1 < K; k++) {
                int idx = t + k;
                float hv = idx < K - 1
                    ? hist[(size_t)idx * qkv + ch]
                    : a->qkv_all[(size_t)(idx - (K - 1)) * qkv + ch];
                acc += (double)a->w[(size_t)ch * K + k] * hv;
            }
            a->conv_all[(size_t)t * qkv + ch] = silu((float)acc);
        }
        for (int k = 0; k + 1 < K; k++) {
            int idx = n + k;
            float hv = idx < K - 1
                ? hist[(size_t)idx * qkv + ch]
                : a->qkv_all[(size_t)(idx - (K - 1)) * qkv + ch];
            hist[(size_t)k * qkv + ch] = hv;
        }
    }
}

typedef struct {
    const q4_layer *L;
    const float *conv_all, *z_all, *b_all, *a_all;
    float *o_all;
    float *S;
    int kd, qkv, vd, n, dk, dv, HV, group;
    int scalar;
} q4_gdn_batch_arg;

static void q4_gdn_batch_range(void *argp, int64_t i0, int64_t i1) {
    q4_gdn_batch_arg *a = (q4_gdn_batch_arg *)argp;
    const int dk = a->dk, dv = a->dv, n = a->n, qkv = a->qkv, vd = a->vd;
    for (int64_t i = i0; i < i1; i++) {
        int vh = (int)(i >> 1);
        int half = (int)(i & 1);
        int j0 = half ? dv / 2 : 0;
        int j1 = half ? dv : dv / 2;
        int kh = vh / a->group;
        float a_log = a->L->lin_a_log.v[vh];
        float dt = a->L->lin_dt_bias.v[vh];
        float *S = a->S + (size_t)vh * dv * dk;
        for (int t = 0; t < n; t++) {
            const float *conv = a->conv_all + (size_t)t * qkv;
            const float *qh = conv + (size_t)kh * dk;
            const float *kk = conv + a->kd + (size_t)kh * dk;
            const float *vv = conv + 2 * a->kd + (size_t)vh * dv;
            const float *z = a->z_all + (size_t)t * vd;
            const float *gb = a->b_all + (size_t)t * a->HV;
            const float *ga = a->a_all + (size_t)t * a->HV;
            float *o = a->o_all + (size_t)t * vd;
            float g = -expf(a_log) * softplus(ga[vh] + dt);
            float decay = expf(g);
            float bet = sigmoid(gb[vh]);
            (void)z;
            for (int j = j0; j < j1; j++) {
                float *sj = S + (size_t)j * dk;
                float dot = 0.0f;
#if defined(__aarch64__) && defined(__ARM_NEON__)
                if (!a->scalar) {
                    float32x4_t vdec = vdupq_n_f32(decay), d0 = vdupq_n_f32(0.0f),
                                d1 = d0;
                    for (int i2 = 0; i2 + 8 <= dk; i2 += 8) {
                        float32x4_t s0 = vmulq_f32(vld1q_f32(sj + i2), vdec);
                        float32x4_t s1 = vmulq_f32(vld1q_f32(sj + i2 + 4), vdec);
                        d0 = vfmaq_f32(d0, s0, vld1q_f32(kk + i2));
                        d1 = vfmaq_f32(d1, s1, vld1q_f32(kk + i2 + 4));
                        vst1q_f32(sj + i2, s0);
                        vst1q_f32(sj + i2 + 4, s1);
                    }
                    dot = vaddvq_f32(vaddq_f32(d0, d1));
                    for (int i2 = dk - (dk & 7); i2 < dk; i2++) {
                        sj[i2] *= decay;
                        dot += sj[i2] * kk[i2];
                    }
                } else
#endif
                {
                    for (int i2 = 0; i2 < dk; i2++) {
                        sj[i2] *= decay;
                        dot += sj[i2] * kk[i2];
                    }
                }
                float delta = bet * (vv[j] - dot);
                float acc = 0.0f;
#if defined(__aarch64__) && defined(__ARM_NEON__)
                if (!a->scalar) {
                    float32x4_t vd2 = vdupq_n_f32(delta), e0 = vdupq_n_f32(0.0f),
                                e1 = e0;
                    for (int i2 = 0; i2 + 8 <= dk; i2 += 8) {
                        float32x4_t s0 = vfmaq_f32(vld1q_f32(sj + i2),
                                                   vld1q_f32(kk + i2), vd2);
                        float32x4_t s1 = vfmaq_f32(vld1q_f32(sj + i2 + 4),
                                                   vld1q_f32(kk + i2 + 4), vd2);
                        e0 = vfmaq_f32(e0, s0, vld1q_f32(qh + i2));
                        e1 = vfmaq_f32(e1, s1, vld1q_f32(qh + i2 + 4));
                        vst1q_f32(sj + i2, s0);
                        vst1q_f32(sj + i2 + 4, s1);
                    }
                    acc = vaddvq_f32(vaddq_f32(e0, e1));
                    for (int i2 = dk - (dk & 7); i2 < dk; i2++) {
                        sj[i2] += kk[i2] * delta;
                        acc += sj[i2] * qh[i2];
                    }
                } else
#endif
                {
                    for (int i2 = 0; i2 < dk; i2++) {
                        sj[i2] += kk[i2] * delta;
                        acc += sj[i2] * qh[i2];
                    }
                }
                o[(size_t)vh * dv + j] = acc;
            }
        }
    }
}

typedef struct {
    const q4_layer *L;
    const float *z_all;
    float *o_all;
    int HV, vd, dv, n;
    float rms_eps;
} q4_pf_onorm_batch_arg;

static void q4_pf_onorm_batch_range(void *argp, int64_t t0, int64_t t1) {
    q4_pf_onorm_batch_arg *a = (q4_pf_onorm_batch_arg *)argp;
    for (int64_t t = t0; t < t1; t++) {
        float *o = a->o_all + (size_t)t * a->vd;
        const float *z = a->z_all + (size_t)t * a->vd;
        for (int vh = 0; vh < a->HV; vh++) {
            float *oh = o + (size_t)vh * a->dv;
            float ss = 0.0f;
            for (int j = 0; j < a->dv; j++) ss += oh[j] * oh[j];
            float r = 1.0f / sqrtf(ss / (float)a->dv + a->rms_eps);
            for (int j = 0; j < a->dv; j++) {
                float gz = z[(size_t)vh * a->dv + j];
                oh[j] = oh[j] * r * a->L->lin_norm.v[j] * sigmoid(gz);
            }
        }
    }
}

static void linear_attn(q4_model *m, q4_layer *L, int l,
                        const float *x, float *out, int64_t pos) {
    (void)pos;
    const q4_config *c = &m->cfg;
    const int D = c->dim;
    const int kd = c->lin_k_heads * c->lin_k_dim;
    const int vd = c->lin_v_heads * c->lin_v_dim;
    const int qkv = 2 * kd + vd;
    const int HK = c->lin_k_heads, HV = c->lin_v_heads;
    const int dk = c->lin_k_dim, dv = c->lin_v_dim, K = c->conv_kernel;
    uint64_t lprof = q4_prof_on() ? cwick_prof_ns() : 0;
    float *qkv_v = (float *)cwick_xmalloc((size_t)qkv * sizeof(float));
    float *z = (float *)cwick_xmalloc((size_t)vd * sizeof(float));
    float *b = (float *)cwick_xmalloc((size_t)HV * sizeof(float));
    float *a = (float *)cwick_xmalloc((size_t)HV * sizeof(float));
    float *o = (float *)cwick_xmalloc((size_t)vd * sizeof(float));
    int qkv_on_gpu = 0;
    if (q4_dense_gpu_wanted()) {
        cwick_gemv_bf16_item gi[2] = {
            { qkv_v, D, qkv, x, L->lin_qkv.w },
            { z, D, vd, x, L->lin_z.w },
        };
        qkv_on_gpu = q4_metal_bf16_group(gi, 2);
    }
    if (qkv_on_gpu) {
        cwick_gemv_bf16(b, D, HV, x, L->lin_b.w);
        cwick_gemv_bf16(a, D, HV, x, L->lin_a.w);
    } else if (q4_dense_group_wanted()) {
        cwick_gemv_bf16_item gi[4] = {
            { qkv_v, D, qkv, x, L->lin_qkv.w },
            { z, D, vd, x, L->lin_z.w },
            { b, D, HV, x, L->lin_b.w },
            { a, D, HV, x, L->lin_a.w },
        };
        if (!q4_dense_batch_wanted() || !q4_metal_bf16_group(gi, 4))
            cwick_gemv_bf16_group(gi, 4);
    } else {
        cwick_gemv_bf16(qkv_v, D, qkv, x, L->lin_qkv.w);
        cwick_gemv_bf16(z, D, vd, x, L->lin_z.w);
        cwick_gemv_bf16(b, D, HV, x, L->lin_b.w);
        cwick_gemv_bf16(a, D, HV, x, L->lin_a.w);
    }

    /* Causal depthwise conv: weights are [qkv][K], history is [K-1][qkv]
     * oldest first, and tap K-1 is the current sample. */
    lprof = q4_prof_mark(&qp_la_proj, lprof);
    float *conv = (float *)cwick_xmalloc((size_t)qkv * sizeof(float));
    const float *hist = m->conv_state[l];
    if (q4_conv_para_wanted()) {
        q4_conv_arg ca = { L->lin_conv.v, hist, qkv_v, conv, qkv, K };
        cwick_pool_for(qkv, &ca, q4_conv_range);
    } else {
        q4_conv_arg ca = { L->lin_conv.v, hist, qkv_v, conv, qkv, K };
        q4_conv_range(&ca, 0, qkv);
    }
    /* shift history: drop oldest, append current qkv */
    for (int j = 0; j < K - 2; j++)
        memmove((float *)(hist + (size_t)j * qkv), hist + (size_t)(j + 1) * qkv,
               (size_t)qkv * sizeof(float));
    if (K >= 2)
        memcpy((float *)(hist + (size_t)(K - 2) * qkv), qkv_v, (size_t)qkv * sizeof(float));

    /* split q/k/v; value heads tile the key heads with j % Hk */
    const float qscale = 1.0f / sqrtf((float)dk);
    for (int h = 0; h < HK; h++) {
        l2_norm(conv + (size_t)h * dk, dk, c->l2_eps);
        l2_norm(conv + kd + (size_t)h * dk, dk, c->l2_eps);
        for (int i = 0; i < dk; i++) conv[(size_t)h * dk + i] *= qscale;
    }
    float *q = conv, *k = conv + kd, *v = conv + 2 * kd;
    /* One dispatch over (value head, half) pairs: every (vh, j) entry owns a
     * disjoint slice of the state, so the split changes no arithmetic. */
    q4_gdn_arg ga = { L, q, k, v, z, b, a, o, m->ssm_state[l],
                      dk, dv, HV / HK, q4_rec_scalar_wanted() };
    if (q4_rec_para_wanted())
        cwick_pool_for_items((int64_t)HV * 2, &ga, q4_gdn_range);
    else
        q4_gdn_range(&ga, 0, (int64_t)HV * 2);

    lprof = q4_prof_mark(&qp_la_rec, lprof);
    /* gated RMSNorm per value head, then out_proj */
    for (int vh = 0; vh < HV; vh++) {
        float *oh = o + (size_t)vh * dv;
        float ss = 0.0f;
        for (int j = 0; j < dv; j++) ss += oh[j] * oh[j];
        float r = 1.0f / sqrtf(ss / (float)dv + c->rms_eps);
        for (int j = 0; j < dv; j++) {
            /* Qwen4 sets output_gate_type="sigmoid"; older Qwen3.8 used silu. */
            float gz = z[(size_t)vh * dv + j];
            oh[j] = oh[j] * r * L->lin_norm.v[j] * sigmoid(gz);
        }
    }
    if (q4_dense_gpu_wanted()) {
        cwick_gemv_bf16_item oi = { out, vd, D, o, L->lin_o.w };
        if (!q4_metal_bf16_group(&oi, 1))
            cwick_gemv_bf16(out, vd, D, o, L->lin_o.w);
    } else {
        cwick_gemv_bf16(out, vd, D, o, L->lin_o.w);
    }
    lprof = q4_prof_mark(&qp_la_out, lprof);
    free(qkv_v); free(z); free(b); free(a); free(o); free(conv);
}

/* Scored attention for one head at a time over the cached keys.
 *
 * Every head owns its own q slice, its own softmax row and its own output
 * slice, so one worker per head is the natural split and it needs no
 * reduction. The row comes from the model's resident scratch rather than a
 * per-call allocation, because sizing it per head (16 x context) inside the
 * layer loop would allocate tens of megabytes ten times per token at long
 * context. Per-head arithmetic and its order are unchanged. */
typedef struct {
    float *p;            /* [H][cap] */
    int64_t cap;
    float *o;
    const float *q, *gate, *kc, *vc;
    int H, group, HD, kvdim;
    int64_t pos;
    float scale;
} q4_attn_arg;

static void q4_attn_range(void *argp, int64_t h0, int64_t h1) {
    q4_attn_arg *a = (q4_attn_arg *)argp;
    const int HD = a->HD, kvdim = a->kvdim;
    const int64_t pos = a->pos;
    for (int64_t h = h0; h < h1; h++) {
        int kvh = (int)h / a->group;
        const float *qh = a->q + (size_t)h * HD;
        const float *gh = a->gate + (size_t)h * HD;
        float *p = a->p + (size_t)h * (size_t)a->cap;
        float mx = -INFINITY;
        for (int64_t t = 0; t <= pos; t++) {
            const float *kt = a->kc + (size_t)t * kvdim + (size_t)kvh * HD;
            float sc = 0.0f;
            for (int i = 0; i < HD; i++) sc += qh[i] * kt[i];
            p[t] = sc * a->scale;
            if (p[t] > mx) mx = p[t];
        }
        double sum = 0.0;
        for (int64_t t = 0; t <= pos; t++) { p[t] = expf(p[t] - mx); sum += p[t]; }
        float *oh = a->o + (size_t)h * HD;
        for (int64_t t = 0; t <= pos; t++) {
            const float *vt = a->vc + (size_t)t * kvdim + (size_t)kvh * HD;
            float wgt = (float)(p[t] / sum);
            for (int i = 0; i < HD; i++) oh[i] += wgt * vt[i];
        }
        for (int i = 0; i < HD; i++) oh[i] *= sigmoid(gh[i]);
    }
}

static int q4_attn_para_wanted(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("CWICK_Q4_ATTN_PARA");
        v = (e && (*e == '0' || *e == 'o' || *e == 'O' || *e == 'f')) ? 0 : 1;
    }
    return v;
}
/* Cached keys above which the per-head split pays for its dispatch.
 * CWICK_Q4_ATTN_PARA_MIN overrides it for A/B.
 *
 * The crossover used to be 512, from a measurement where the rest of the step
 * was still largely serial. With the step streamed down (§168, §172) a dispatch
 * is a much smaller fraction of a head's work, so the split wins from the first
 * token: at 335 prompt tokens it moved decode 13.19 -> 16.39 tok/s. */
static int64_t q4_attn_para_min(void) {
    static int64_t v = -1;
    if (v < 0) {
        const char *e = getenv("CWICK_Q4_ATTN_PARA_MIN");
        v = (e && *e) ? strtoll(e, NULL, 10) : 0;
        if (v < 0) v = 0;
    }
    return v;
}

/* ------------------------------------------------------------------ */
/* Full attention — one token, dense over cached keys (QSA indexer is
 * a sparse selection; dense attention is a strict superset and needs no
 * extra learned state at decode time).                                 */
/* ------------------------------------------------------------------ */
/* kc/vc: optional KV-cache override for the MTP drafter's own cache. NULL
 * uses the trunk cache m->kcache[l]/vcache[l]. The math is identical either
 * way, so the drafter's attention kernel is bit-for-bit the trunk kernel. */
static void full_attn(q4_model *m, q4_layer *L, int l,
                      const float *x, float *out, int64_t pos,
                      float *kc_override, float *vc_override) {
    const q4_config *c = &m->cfg;
    const int D = c->dim, H = c->n_heads, KVH = c->n_kv_heads;
    const int HD = c->head_dim, RD = c->rotary_dim;
    const int qdim = H * HD, kvdim = KVH * HD, group = H / KVH;
    float *kc = kc_override ? kc_override : m->kcache[l];
    float *vc = vc_override ? vc_override : m->vcache[l];
    float *qg = (float *)cwick_xmalloc((size_t)2 * qdim * sizeof(float));
    float *q = (float *)cwick_xmalloc((size_t)qdim * sizeof(float));
    float *gate = (float *)cwick_xmalloc((size_t)qdim * sizeof(float));
    float *k = (float *)cwick_xmalloc((size_t)kvdim * sizeof(float));
    float *v = (float *)cwick_xmalloc((size_t)kvdim * sizeof(float));
    uint64_t fmk = q4_prof_on() ? cwick_prof_ns() : 0;
    int qkv_on_gpu = 0;
    if (q4_dense_gpu_wanted()) {
        cwick_gemv_bf16_item gi[3] = {
            { qg, D, 2 * qdim, x, L->attn_q.w },
            { k, D, kvdim, x, L->attn_k.w },
            { v, D, kvdim, x, L->attn_v.w },
        };
        qkv_on_gpu = q4_metal_bf16_group(gi, 3);
    }
    if (!qkv_on_gpu && q4_dense_group_wanted()) {
        cwick_gemv_bf16_item gi[3] = {
            { qg, D, 2 * qdim, x, L->attn_q.w },
            { k, D, kvdim, x, L->attn_k.w },
            { v, D, kvdim, x, L->attn_v.w },
        };
        if (!q4_dense_batch_wanted() || !q4_metal_bf16_group(gi, 3))
            cwick_gemv_bf16_group(gi, 3);
    } else if (!qkv_on_gpu) {
        cwick_gemv_bf16(qg, D, 2 * qdim, x, L->attn_q.w);
        cwick_gemv_bf16(k, D, kvdim, x, L->attn_k.w);
        cwick_gemv_bf16(v, D, kvdim, x, L->attn_v.w);
    }
    /* q_proj interleaves [q_head | gate_head] per head, not two blocks. */
    for (int h = 0; h < H; h++) {
        memcpy(q + (size_t)h * HD, qg + (size_t)h * 2 * HD,
               (size_t)HD * sizeof(float));
        memcpy(gate + (size_t)h * HD, qg + (size_t)h * 2 * HD + HD,
               (size_t)HD * sizeof(float));
    }
    /* per-head q/k norm then RoPE */
    for (int h = 0; h < H; h++) {
        float *qh = q + (size_t)h * HD;
        float ss = 0.0f;
        for (int i = 0; i < HD; i++) ss += qh[i] * qh[i];
        float r = 1.0f / sqrtf(ss / (float)HD + c->rms_eps);
        for (int i = 0; i < HD; i++) qh[i] = qh[i] * r * (1.0f + L->attn_q_norm.v[i]);
    }
    for (int h = 0; h < KVH; h++) {
        float *kh = k + (size_t)h * HD;
        float ss = 0.0f;
        for (int i = 0; i < HD; i++) ss += kh[i] * kh[i];
        float r = 1.0f / sqrtf(ss / (float)HD + c->rms_eps);
        for (int i = 0; i < HD; i++) kh[i] = kh[i] * r * (1.0f + L->attn_k_norm.v[i]);
    }
    const float *rc = m->rope_cos + (size_t)pos * (RD / 2);
    const float *rs = m->rope_sin + (size_t)pos * (RD / 2);
    for (int h = 0; h < H; h++) rope_apply(q + (size_t)h * HD, RD, rc, rs);
    for (int h = 0; h < KVH; h++) rope_apply(k + (size_t)h * HD, RD, rc, rs);
    /* write current position into KV cache */
    memcpy(kc + (size_t)pos * kvdim, k, (size_t)kvdim * sizeof(float));
    memcpy(vc + (size_t)pos * kvdim, v, (size_t)kvdim * sizeof(float));
    /* QSA indexer raw key for this position (the drafter's own cache has no
     * indexer state and is skipped). */
    if (!kc_override && m->idxcache[l] && L->idx_qk.w) {
        const int idim = c->index_head_dim > 0 ? c->index_head_dim : 128;
        const int comp = c->index_compress > 0 ? c->index_compress : 4;
        const int ioff = c->index_heads * idim;
        if (idim > 0 && idim <= 512) {
            float kraw[512];
            cwick_gemv_bf16(kraw, D, idim, x,
                            (const uint16_t *)L->idx_qk.w + (size_t)ioff * D);
            memcpy(m->idxcache[l] + (size_t)pos * idim, kraw,
                   (size_t)idim * sizeof(float));
            if (((pos + 1) % comp) == 0)
                q4_idx_block_build(m, L, l, pos / comp);
        }
    }
    if (fmk) fmk = q4_prof_mark(&qp_fa_proj, fmk);

    float *o = (float *)q4_calloc(qdim, sizeof(float));
    /* One worker per head: heads share nothing but the KV cache, so the split
     * changes no arithmetic. At 2.8K tokens this loop was 81 ms of a 133 ms
     * decode step, entirely on the calling thread and entirely scalar. */
    q4_attn_arg aa = { m->attn_p, m->attn_p_cap, o, q, gate, kc, vc,
                       H, group, HD, kvdim, pos, 1.0f / sqrtf((float)HD) };
    /* A dispatch costs about what a head costs at ~200 cached keys, so short
     * contexts stay on the caller and long ones get the twelve cores. The
     * crossover moves whenever the rest of the step does, so it is settable. */
    if (q4_attn_para_wanted() && H > 1 && pos >= q4_attn_para_min())
        cwick_pool_for_items(H, &aa, q4_attn_range);
    else
        q4_attn_range(&aa, 0, H);
    if (fmk) fmk = q4_prof_mark(&qp_fa_score, fmk);
    if (q4_dense_gpu_wanted()) {
        cwick_gemv_bf16_item oi = { out, qdim, D, o, L->attn_o.w };
        if (!q4_metal_bf16_group(&oi, 1))
            cwick_gemv_bf16(out, qdim, D, o, L->attn_o.w);
    } else {
        cwick_gemv_bf16(out, qdim, D, o, L->attn_o.w);
    }
    if (fmk) q4_prof_mark(&qp_fa_proj, fmk);
    free(qg); free(q); free(gate); free(k); free(v); free(o);
}

/* ------------------------------------------------------------------ */
/* Sparse MoE: 256 experts, top-8, FP8 routed + BF16 shared            */
/* ------------------------------------------------------------------ */
/* Flattened (expert, row) workers. `_take` is clipped at an expert edge
 * so one worker never crosses into the next expert's matrix. The output
 * pointer is always the expert's slab base: cwick_gemv_fp8_sub writes
 * absolute column indexes, so advancing it by the worker's first row would
 * apply the offset twice. */
typedef struct {
    const q4_expert *ex[Q4_MAX_EXPERTS];
    const float *x;
    float *g, *u, *y;
    int E, F, K;
} q4_moe_group_arg;

#define Q4_FOR_EACH_ROW(i0, i1, ROWS)                                          \
    int _e = (int)((i0) / (ROWS)), _r = (int)((i0) % (ROWS));                  \
    int64_t _at = (i0), _take;                                                  \
    for (; _at < (i1); _at += _take) {                                          \
        _take = (ROWS) - _r;                                                    \
        if (_take > (i1) - _at) _take = (i1) - _at;

#define Q4_ROW_NEXT(ROWS)                                                      \
        _r += (int)_take;                                                       \
        if (_r >= (ROWS)) { _e++; _r = 0; }                                     \
    }

static void q4_moe_gu_range(void *argp, int64_t i0, int64_t i1) {
    q4_moe_group_arg *a = (q4_moe_group_arg *)argp;
    const int F = a->F;
    Q4_FOR_EACH_ROW(i0, i1, F)
        const q4_expert *ex = a->ex[_e];
        float *gp = a->g + (size_t)_e * F;
        float *up = a->u + (size_t)_e * F;
        cwick_gemv_fp8_sub(gp, a->E, F, _r, _r + (int)_take,
                           a->x, ex->gate, ex->gate_s, ex->ncb);
        cwick_gemv_fp8_sub(up, a->E, F, _r, _r + (int)_take,
                           a->x, ex->up, ex->up_s, ex->ncb);
        for (int f = _r; f < _r + (int)_take; f++) gp[f] = silu(gp[f]) * up[f];
    Q4_ROW_NEXT(F)
}

static void q4_moe_down_range(void *argp, int64_t i0, int64_t i1) {
    q4_moe_group_arg *a = (q4_moe_group_arg *)argp;
    const int E = a->E;
    Q4_FOR_EACH_ROW(i0, i1, E)
        const q4_expert *ex = a->ex[_e];
        cwick_gemv_fp8_sub(a->y + (size_t)_e * E, a->F, E, _r, _r + (int)_take,
                           a->g + (size_t)_e * a->F, ex->down, ex->down_s,
                           ex->down_ncb);
    Q4_ROW_NEXT(E)
}

static void q4_moe_group(q4_moe_group_arg *a) {
    /* Two pool dispatches per layer instead of 24. The gate/up wave also
     * folds the SiLU product into the worker that just produced the pair,
     * keeping the intermediates in L1. */
    cwick_pool_for((int64_t)a->K * a->F, a, q4_moe_gu_range);
    cwick_pool_for((int64_t)a->K * a->E, a, q4_moe_down_range);
}

static void moe_layer(q4_model *m, q4_layer *L, const float *x, float *out,
                      int batch_ok) {
    const q4_config *c = &m->cfg;
    const int E = c->dim, NE = c->n_experts, K = c->top_k;
    const int F = c->expert_inter, SF = c->shared_inter;
    float *logits = (float *)cwick_xmalloc((size_t)NE * sizeof(float));
    cwick_gemv_bf16(logits, E, NE, x, L->router.w);
    q4_dbg_dump_router(logits, NE);
    /* softmax then top-k */
    float mx = -INFINITY;
    for (int e = 0; e < NE; e++) if (logits[e] > mx) mx = logits[e];
    double sum = 0.0;
    for (int e = 0; e < NE; e++) { logits[e] = expf(logits[e] - mx); sum += logits[e]; }
    for (int e = 0; e < NE; e++) logits[e] = (float)(logits[e] / sum);
    int sel[Q4_MAX_EXPERTS];
    for (int i = 0; i < K; i++) {
        int best = -1;
        for (int e = 0; e < NE; e++) {
            bool used = false;
            for (int j = 0; j < i; j++) used |= sel[j] == e;
            if (!used && (best < 0 || logits[e] > logits[best])) best = e;
        }
        sel[i] = best;
    }
    q4_dbg_dump_sel(sel, K);
    double wsum = 0.0;
    for (int i = 0; i < K; i++) wsum += logits[sel[i]];
    {
        float wtmp[Q4_MAX_EXPERTS];
        for (int i = 0; i < K; i++)
            wtmp[i] = (float)(logits[sel[i]] / wsum);
        q4_dbg_dump_wgt(wtmp, K);
    }
    for (int d = 0; d < E; d++) out[d] = 0.0f;

    /* One expert's intermediates are at most top_k*F or top_k*E floats;
     * the model scratch is Q4_CHUNK-wide, so no per-token allocation is
     * needed. The hc_mix caller is finished with these buffers by now. */
    float *g = m->scratch_a, *u = m->scratch_b, *y = m->scratch_c;
    uint64_t mprof = q4_prof_on() ? cwick_prof_ns() : 0;
    int routed_done = 0, gate_up_on_gpu = 0, down_on_gpu = 0;
    if (batch_ok && q4_expert_group_wanted()) {
        q4_moe_group_arg ga;
        ga.x = x; ga.g = g; ga.u = u; ga.y = y;
        ga.E = E; ga.F = F; ga.K = K;
        for (int i = 0; i < K; i++) ga.ex[i] = &L->experts[sel[i]];
        q4_moe_group(&ga);
        routed_done = 1;   /* both waves, including the SiLU product */
    }
    if (!routed_done && batch_ok && q4_expert_batch_wanted()) {
        void *b = cwick_metal_batch_begin();
        int ok = b != NULL;
        for (int i = 0; ok && i < K; i++) {
            const q4_expert *ex = &L->experts[sel[i]];
            ok &= cwick_metal_batch_gemv(b, ex->gate, ex->gate_s, x,
                                         g + (size_t)i * F, E, F, ex->ncb, 1, 1);
            ok &= cwick_metal_batch_gemv(b, ex->up, ex->up_s, x,
                                         u + (size_t)i * F, E, F, ex->ncb, 1, 1);
        }
        if (ok) ok = cwick_metal_batch_end(b);
        if (!ok) { if (b) cwick_metal_batch_abort(b); }
        else     gate_up_on_gpu = 1;
    }
    if (!routed_done && !gate_up_on_gpu) {
        for (int i = 0; i < K; i++) {
            const q4_expert *ex = &L->experts[sel[i]];
            cwick_gemv_fp8(g + (size_t)i * F, E, F, x,
                           ex->gate, ex->gate_s, ex->ncb);
            cwick_gemv_fp8(u + (size_t)i * F, E, F, x,
                           ex->up, ex->up_s, ex->ncb);
        }
    }
    if (!routed_done)
        for (int i = 0; i < K; i++)
            for (int f = 0; f < F; f++) {
                float *gi = g + (size_t)i * F;
                gi[f] = silu(gi[f]) * u[(size_t)i * F + f];
            }
    if (gate_up_on_gpu) {
        void *b = cwick_metal_batch_begin();
        int ok = b != NULL;
        for (int i = 0; ok && i < K; i++) {
            const q4_expert *ex = &L->experts[sel[i]];
            ok &= cwick_metal_batch_gemv(b, ex->down, ex->down_s,
                                         g + (size_t)i * F,
                                         y + (size_t)i * E, F, E,
                                         ex->down_ncb, 1, 1);
        }
        if (ok) ok = cwick_metal_batch_end(b);
        if (!ok) { if (b) cwick_metal_batch_abort(b); }
        else     down_on_gpu = 1;
    }
    if (!routed_done && !down_on_gpu) {
        for (int i = 0; i < K; i++) {
            const q4_expert *ex = &L->experts[sel[i]];
            cwick_gemv_fp8(y + (size_t)i * E, F, E, g + (size_t)i * F,
                           ex->down, ex->down_s, ex->down_ncb);
        }
    }
    for (int i = 0; i < K; i++) {
        float wgt = (float)(logits[sel[i]] / wsum);
        const float *yi = y + (size_t)i * E;
        for (int d = 0; d < E; d++) out[d] += wgt * yi[d];
    }
    q4_dbg_dump_ey(y, K * E);
    q4_dbg_dump_routed(out, E);
    mprof = q4_prof_mark(&qp_routed, mprof);
    /* shared expert (BF16) */
    if (q4_dense_gpu_wanted()) {
        cwick_gemv_bf16_item gi[2] = {
            { g, E, SF, x, L->shared_gate.w },
            { u, E, SF, x, L->shared_up.w },
        };
        if (!q4_metal_bf16_group(gi, 2)) {
            cwick_gemv_bf16(g, E, SF, x, L->shared_gate.w);
            cwick_gemv_bf16(u, E, SF, x, L->shared_up.w);
        }
    } else if (q4_dense_group_wanted()) {
        cwick_gemv_bf16_item gi[2] = {
            { g, E, SF, x, L->shared_gate.w },
            { u, E, SF, x, L->shared_up.w },
        };
        if (!q4_dense_batch_wanted() || !q4_metal_bf16_group(gi, 2))
            cwick_gemv_bf16_group(gi, 2);
    } else {
        cwick_gemv_bf16(g, E, SF, x, L->shared_gate.w);
        cwick_gemv_bf16(u, E, SF, x, L->shared_up.w);
    }
    for (int f = 0; f < SF; f++) g[f] = silu(g[f]) * u[f];
    if (q4_dense_gpu_wanted()) {
        cwick_gemv_bf16_item di = { y, SF, E, g, L->shared_down.w };
        if (!q4_metal_bf16_group(&di, 1))
            cwick_gemv_bf16(y, SF, E, g, L->shared_down.w);
    } else {
        cwick_gemv_bf16(y, SF, E, g, L->shared_down.w);
    }
    float sg = 0.0f;
    for (int d = 0; d < E; d++) sg += x[d] * L->shared_gate_w.v[d];
    sg = sigmoid(sg);
    q4_dbg_dump_sg(&sg, 1);
    for (int d = 0; d < E; d++) out[d] += sg * y[d];
    q4_dbg_dump_shared(y, E);  /* shared contribution before gate scale */
    q4_prof_mark(&qp_shared, mprof);
    free(logits);
}

/* ------------------------------------------------------------------ */
/* Layer-major prefill (experimental, env-gated).                       */
/* ------------------------------------------------------------------ */
/* The default prefill walks for { for l }, so every token re-reads every
 * weight as a GEMV. A layer-major walk for l { for t } lets the dense
 * projections run as one GEMM over the whole chunk (weight read once).
 * GDN/conv/full-attn/MoE/PLE state updates stay per-token and in token
 * order, so the recurrence semantics are unchanged. Only the HC mixing
 * projections switch from column GEMV to cblas sgemm here; the acceptance
 * gate is a greedy A/B, since sgemm's summation order differs from GEMV. */
static int q4_prefill_layer_wanted(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("CWICK_Q4_PF_LAYER");
        v = (!e || !*e || *e != '0') ? 1 : 0;  /* default on; =0 restores token-major */
    }
    return v;
}

/* Media spans only change how each token's first embedding row is produced;
 * the rest of the layer-major walk never looks at token ids. Leaving image
 * prompts on the token-major path cost 4.6x (18.7 vs 87 tok/s), so the span
 * override rides the same batched walk. `=0` restores the old fallback. */
static int q4_prefill_layer_media_wanted(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("CWICK_Q4_PF_LAYER_MEDIA");
        v = (!e || !*e || *e != '0') ? 1 : 0;
    }
    return v;
}
static int q4_model_forward_prefill_layer(q4_model *m, const int32_t *ids, int n,
                                          int64_t pos,
                                          const q4_embedding_span *spans,
                                          int n_spans,
                                          float *logits, cwick_error *err);

/* A local millisecond clock: the step's own timers live in other units and
 * this is only here to attribute a forward's time to its two halves. */
static double fwd_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

/* ------------------------------------------------------------------ */
/* One token forward                                                   */
/* ------------------------------------------------------------------ */
int q4_model_forward(q4_model *m, const int32_t *ids, int n, int64_t pos,
                     const q4_embedding_span *spans, int n_spans,
                     float *logits, cwick_error *err) {
    if (!m || !m->loaded || !ids || n <= 0 || pos < 0) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT, "invalid Qwen4 forward arguments");
        return -1;
    }
    if (pos + n > m->cfg.max_seq) {
        cwick_error_set(err, CWICK_ERR_STATE, "Qwen4 context exhausted at %lld",
                        (long long)pos);
        return -1;
    }
    const int fwd_timed = getenv("CWICK_METAL_TIME") != NULL;
    const double fwd_entry = fwd_timed ? fwd_now_ms() : 0.0;
    if (n > 1 && q4_prefill_layer_wanted() &&
        (n_spans == 0 || q4_prefill_layer_media_wanted()))
        return q4_model_forward_prefill_layer(m, ids, n, pos, spans, n_spans,
                                              logits, err);
    /* Decode: one token, and the only shape the GPU step implements. A media
     * span would replace the embedding row, which the kernel gathers from the
     * token id instead, so those stay on the CPU (they only occur in the
     * first chunk of a media prompt, which is n > 1 anyway).
     *
     * A declined or failed step is not retried: q4_gpu_open() bails out on
     * the first layer it cannot bind, and a failed commit leaves the
     * recurrent state half-written, so the CPU path is the safe place to
     * stay for the rest of the run. */
    if (n == 1 && n_spans == 0) {
        if (!q4_gpu_probed) {
            q4_gpu_probed = 1;
            q4_gpu_live = q4_gpu_step_available() && q4_gpu_open(m);
        }
        if (q4_gpu_live) {
            if (q4_gpu_step(m, ids[0], pos, logits)) {
                if (fwd_timed)
                    fprintf(stderr, "Tfwd whole=%.2fms\n",
                            fwd_now_ms() - fwd_entry);
                return 0;
            }
            q4_gpu_live = 0;
            CWICK_INFO("q4", "the GPU step declined at %lld; the CPU pool "
                       "takes the rest of this run", (long long)pos);
        }
    }
    const q4_config *c = &m->cfg;
    const int D = c->dim, HC = c->hc_count, HD = D * HC;
    float *R = m->R;
    for (int t = 0; t < n; t++) {
        uint64_t mark = q4_prof_on() ? cwick_prof_ns() : 0;
        uint64_t tok0 = mark;
        int64_t p = pos + t;
        int id = ids[t];
        if (getenv("CWICK_Q4_STATE_TRACE"))
            fprintf(stderr, "q4: step cpu pos %lld id %d\n", (long long)p, id);
        if (id < 0 || id >= c->vocab) {
            cwick_error_set(err, CWICK_ERR_CONTRACT,
                            "Qwen4 token id %d outside vocabulary", id);
            return -1;
        }
        /* embedding (or media span override) replicated across streams */
        const float *emb = NULL;
        for (int s = 0; s < n_spans; s++) {
            int at = t - spans[s].token_start;
            if (at >= 0 && at < spans[s].token_count) {
                emb = spans[s].rows + (size_t)at * D;
                break;
            }
        }
        if (emb) {
            for (int s = 0; s < HC; s++)
                memcpy(R + (size_t)s * D, emb, (size_t)D * sizeof(float));
        } else {
            const uint16_t *row = m->embed.w + (size_t)id * D;
            for (int j = 0; j < D; j++) {
                float v = cwick_bf16_to_f32(row[j]);
                for (int s = 0; s < HC; s++) R[(size_t)s * D + j] = v;
            }
        }
        mark = q4_prof_mark(&qp_embed, mark);
        int n_layers = c->n_layers;
        if (q4_debug_on()) {
            const char *lim = getenv("CWICK_Q4_LAYERS");
            if (lim) {
                int v = atoi(lim);
                if (v >= 0 && v <= c->n_layers) n_layers = v;
            }
        }
        q4_dbg_dump_r0(R, HD);
        for (int l = 0; l < n_layers; l++) {
            uint64_t tmark = mark, layer_start = mark;
            q4_layer *L = &m->layers[l];
            tmark = q4_prof_on() ? cwick_prof_ns() : tmark;
            if (L->has_ple) {
                ple_layer(m, L, l, id, R);
                q4_dbg_dump_ple(R, HD);
            }
            tmark = q4_prof_mark(&qp_ple, tmark);
            hc_mix(m, R, &L->hc_attn_norm, &L->hc_attn_down,
                   &L->hc_attn_up, &L->hc_attn_inj,
                   m->mixed, m->inj, m->xn, m->scratch_a, m->scratch_b);
            q4_dbg_dump_amix(m->mixed, D);
            tmark = q4_prof_mark(&qp_hc_attn, tmark);
            if (L->is_linear)
                linear_attn(m, L, l, m->mixed, m->blk, p);
            else
                full_attn(m, L, l, m->mixed, m->blk, p, NULL, NULL);
            tmark = q4_prof_mark(&qp_mixer, tmark);
            q4_dbg_dump_blk(m->blk, D);  /* attn/mixer output (dim-wide) */
            hc_combine(m, R, m->blk, m->inj);
            tmark = q4_prof_mark(&qp_combine, tmark);
            q4_prof_mark(&qp_attn, layer_start);
            hc_mix(m, R, &L->hc_ffn_norm, &L->hc_ffn_down,
                   &L->hc_ffn_up, &L->hc_ffn_inj,
                   m->mixed, m->inj, m->xn, m->scratch_a, m->scratch_b);
            q4_dbg_dump_mixin(m->mixed, D);
            tmark = q4_prof_mark(&qp_ffn_mix, tmark);
            tmark = q4_prof_on() ? cwick_prof_ns() : tmark;
            moe_layer(m, L, m->mixed, m->blk, n == 1 || q4_prefill_group_wanted());
            tmark = q4_prof_mark(&qp_moe, tmark);
            q4_dbg_dump_moe(m->blk, D);
            hc_combine(m, R, m->blk, m->inj);
            tmark = q4_prof_mark(&qp_ffn_combine, tmark);
            q4_dbg_dump_layer(R, HD);
            mark = tmark;
            if (q4_debug_on() && t == 0 &&
                (l < 4 || l == c->ple_layer ||
                 l >= c->n_layers - 2)) {
                char nm[32];
                snprintf(nm, sizeof(nm), "L%d-mix", l);
                q4_dbg_norm(nm, m->mixed, D);
                snprintf(nm, sizeof(nm), "L%d-R", l);
                q4_dbg_norm(nm, R, HD);
                CWICK_INFO("q4", "dbg L%d inj %.3f/%.3f/%.3f/%.3f", l,
                           m->inj[0], m->inj[1], m->inj[2], m->inj[3]);
            }
        }
        /* output: final hyper-connection mixer (use_combine=False) → mixed */
        {
            float *lo = m->scratch_a;
            int RANK = c->hc_lowrank;
            grouped_rms(m->xn, R, m->final_norm.v, HC, D, c->rms_eps);
            if (q4_small_serial_wanted()) {
                cwick_gemv_bf16_serial(lo, HD, RANK, m->xn,
                                       m->out_hc_down.w);
            } else if (q4_para_small_wanted()) {
                cwick_gemv_bf16_parallel(lo, HD, RANK, m->xn,
                                         m->out_hc_down.w);
            } else if (q4_dense_gpu_wanted()) {
                cwick_gemv_bf16_item di = {
                    lo, HD, RANK, m->xn, m->out_hc_down.w
                };
                if (!q4_metal_bf16_group(&di, 1))
                    cwick_gemv_bf16(lo, HD, RANK, m->xn, m->out_hc_down.w);
            } else {
                cwick_gemv_bf16(lo, HD, RANK, m->xn, m->out_hc_down.w);
            }
            for (int r = 0; r < RANK; r++) lo[r] = silu(lo[r] / (float)HC);
            float *gate = m->scratch_b;
            if (q4_small_serial_wanted()) {
                cwick_gemv_bf16_serial(gate, RANK, HD, lo, m->out_hc_up.w);
            } else if (q4_para_small_wanted()) {
                cwick_gemv_bf16_parallel(gate, RANK, HD, lo, m->out_hc_up.w);
            } else if (q4_dense_gpu_wanted()) {
                cwick_gemv_bf16_item ui = {
                    gate, RANK, HD, lo, m->out_hc_up.w
                };
                if (!q4_metal_bf16_group(&ui, 1))
                    cwick_gemv_bf16(gate, RANK, HD, lo, m->out_hc_up.w);
            } else {
                cwick_gemv_bf16(gate, RANK, HD, lo, m->out_hc_up.w);
            }
            for (int d = 0; d < D; d++) {
                double acc = 0.0;
                for (int s = 0; s < HC; s++) {
                    int j = s * D + d;
                    acc += (double)sigmoid(gate[j]) * m->xn[j];
                }
                m->mixed[d] = (float)(acc / HC);
            }
        }
        if (q4_head_gpu_wanted()) {
            cwick_gemv_bf16_item hi = {
                logits, D, c->vocab, m->mixed, m->head.w
            };
            if (!q4_metal_bf16_group(&hi, 1))
                cwick_gemv_bf16(logits, D, c->vocab, m->mixed, m->head.w);
        } else {
            cwick_gemv_bf16(logits, D, c->vocab, m->mixed, m->head.w);
        }
        mark = q4_prof_mark(&qp_head, mark);
        q4_state_trace(m, pos + t, "cpu");
        if (q4_prof_on()) __sync_fetch_and_add(&qp_tokens, 1);
        q4_prof_mark(&qp_step, tok0);
        if (q4_debug_on() && t == 0) {
            q4_dbg_norm("final-mix", m->mixed, D);
            q4_dbg_norm("logits", logits, c->vocab);
            int best = 0;
            for (int i = 1; i < c->vocab; i++) if (logits[i] > logits[best]) best = i;
            CWICK_INFO("q4", "dbg argmax=%d logit=%.4f", best, logits[best]);
        }
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* Optional trained MTP drafter (CWICK_Q4_MTP=1)                        */
/* ------------------------------------------------------------------ */
/* Mirrors the checkpoint's own MTP graph:  h_fused = fc_embed(enorm(tok_emb))
 * + fc_hidden(hnorm(h)), then one full-attention + MoE layer whose residual
 * update is the next draft step's hidden, then the head HC mixer and the
 * SHARED vocabulary head. All projections are the same column GEMV kernels
 * the trunk uses; no requantisation, no pruning. Used only by the acceptance
 * probe and (if it measures fast enough) speculative verify. */
int q4_mtp_draft(q4_model *m, int prev_id, const float *h, int64_t pos,
                 int *draft_id) {
    struct q4_mtp *mtp = &m->mtp;
    if (!mtp->loaded || !h || pos < 0 || pos >= m->cfg.max_seq) return -1;
    const q4_config *c = &m->cfg;
    const int D = c->dim, HC = c->hc_count, HD = D * HC;
    const int qdim = c->n_heads * c->head_dim;
    const int kvdim = c->n_kv_heads * c->head_dim;
    const int RANK = c->hc_lowrank;
    if (prev_id < 0 || prev_id >= c->vocab) return -1;

    /* wide residual the draft layer mutates: fuse e_stream + h_stream */
    float *R = (float *)cwick_xmalloc((size_t)HD * sizeof(float));
    const uint16_t *emb = m->embed.w + (size_t)prev_id * D;
    /* enorm(tok_emb): plain RMS over D, broadcast to every HC stream. */
    float *en = (float *)cwick_xmalloc((size_t)D * sizeof(float));
    for (int j = 0; j < D; j++) en[j] = cwick_bf16_to_f32(emb[j]);
    rms_norm(en, en, mtp->pre_fc_norm_embedding.v, D, c->rms_eps);
    /* hnorm(h): grouped RMS over the HC streams of the wide residual. */
    float *hn = (float *)cwick_xmalloc((size_t)HD * sizeof(float));
    grouped_rms(hn, h, mtp->pre_fc_norm_hidden.v, HC, D, c->rms_eps);

    /* fc_embedding(en) is [D] -> broadcast; fc_hidden(hn) is [HD] -> [HD].
     * The reference concatenates [en;hn] then one [HD,2D] projection, which
     * is exactly the sum of these two matrices. */
    float *fe = (float *)cwick_xmalloc((size_t)D * sizeof(float));
    cwick_gemv_bf16(fe, D, D, en, mtp->fc_embedding.w);
    /* fc_hidden is [D,D] applied to EACH stream's [D] slice of hn, not one
     * [HD]-wide GEMV. Using cols=HD here reads 4x past the matrix. */
    for (int s = 0; s < HC; s++) {
        cwick_gemv_bf16(R + (size_t)s * D, D, D,
                        hn + (size_t)s * D, mtp->fc_hidden.w);
        for (int j = 0; j < D; j++) R[(size_t)s * D + j] += fe[j];
    }

    /* one MTP transformer layer: attention HC mix -> full attn (own KV) ->
     * combine -> ffn HC mix -> MoE -> combine */
    hc_mix(m, R, &mtp->layer.hc_attn_norm, &mtp->layer.hc_attn_down,
           &mtp->layer.hc_attn_up, &mtp->layer.hc_attn_inj,
           m->mixed, m->inj, m->xn, m->scratch_a, m->scratch_b);
    full_attn(m, &mtp->layer, 0, m->mixed, m->blk, pos,
              mtp->kcache, mtp->vcache);
    hc_combine(m, R, m->blk, m->inj);
    hc_mix(m, R, &mtp->layer.hc_ffn_norm, &mtp->layer.hc_ffn_down,
           &mtp->layer.hc_ffn_up, &mtp->layer.hc_ffn_inj,
           m->mixed, m->inj, m->xn, m->scratch_a, m->scratch_b);
    moe_layer(m, &mtp->layer, m->mixed, m->blk, 1);
    hc_combine(m, R, m->blk, m->inj);

    /* next draft step reads this updated residual as its h */
    if (m->mtp_state_out) memcpy(m->mtp_state_out, R, (size_t)HD * sizeof(float));

    /* head: HC mixer with no inject, then the SHARED vocabulary head */
    hc_mix(m, R, &mtp->head_norm, &mtp->head_down, &mtp->head_up,
           NULL, m->mixed, NULL, m->xn, m->scratch_a, m->scratch_b);
    if (q4_head_gpu_wanted()) {
        cwick_gemv_bf16_item hi = {
            mtp->draft_logits, D, c->vocab, m->mixed, m->head.w
        };
        if (!q4_metal_bf16_group(&hi, 1))
            cwick_gemv_bf16(mtp->draft_logits, D, c->vocab, m->mixed, m->head.w);
    } else {
        cwick_gemv_bf16(mtp->draft_logits, D, c->vocab, m->mixed, m->head.w);
    }
    int best = 0;
    for (int i = 1; i < c->vocab; i++)
        if (mtp->draft_logits[i] > mtp->draft_logits[best]) best = i;
    if (draft_id) *draft_id = best;
    free(fe); free(hn); free(en); free(R);
    (void)qdim; (void)kvdim; (void)RANK;
    return 0;
}

/* ------------------------------------------------------------------ */
/* Layer-major prefill helpers (CWICK_Q4_PF_LAYER, experimental)        */
/* ------------------------------------------------------------------ */
/* CWICK_Q4_PF_GEMM: use the real cblas sgemm for the BF16 dense
 * projections of the layer-major prefill walk (the same kernel WeMM uses).
 * Default off: sgemm accumulates in a different order than the column GEMV
 * the decode path uses, so greedy parity must be re-verified by A/B before
 * this is trusted. =0 restores the byte-identical group path. */
static int q4_pf_gemm_on(void) {
    const char *e = getenv("CWICK_Q4_PF_GEMM");
    return !e || !*e || *e != '0';   /* default on; =0 restores the group path */
}
/* CWICK_Q4_PF_GPUGEMM: run the dense BF16 projections of the prefill walk on
 * the GPU (cwick_metal_gemm_bf16) instead of dequantising a tile and calling
 * cblas_sgemm on the CPU pool. The CPU side measured 0.44 TFLOPS, 63% of this
 * cluster's fp32 peak, so it is the walk's ceiling and tidying cannot move it.
 * Default OFF: the kernel reduces with a lane-strided simd_sum, so every
 * element differs from the CPU tile in the last bits and greedy output can
 * diverge (§169/§170). =1 opts in. */
static int q4_pf_gpugemm_on(void) {
    const char *e = getenv("CWICK_Q4_PF_GPUGEMM");
    if (e && *e && *e == '0') return 0;       /* default on; =0 disables */
    return cwick_metal_backend_active();
}
/* One launch costs a commit+wait (~0.19 ms) per layer; below this many rows
 * the CPU loop over that many tokens is cheaper than ten round trips. */
#define Q4_PF_ATTN_GPU_MIN_ROWS 32
/* CWICK_Q4_PF_ATTN_GPU: run the prefill's full attention on the GPU.
 * Default ON because it is the only thing that puts a floor under a long
 * prompt: the CPU loop rescans the whole key history per (token, head) at
 * ~78 GFLOPS, so an 87K-token prompt decays to ~5 tok/s and takes hours,
 * while the kernel keeps the softmax state in registers and streams K/V
 * tiles from threadgroup memory (~2 TFLOP/s effective, measured 8.7x on the
 * attention phase). CWICK_Q4_PF_ATTN_GPU=0 restores the CPU loop bit for
 * bit; it is also the fallback whenever the kernel declines the shape. */
static int q4_pf_attn_gpu_on(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("CWICK_Q4_PF_ATTN_GPU");
        /* Default ON, so the polarity is the inverse of the other switches in
         * this file: only an explicit 0 disables it. */
        on = (v && *v && *v == '0') ? 0 : 1;
        /* State the choice once: every prefill switch in this file is env-only,
         * so without a line like this a slow run cannot be attributed from the
         * log afterwards. */
        CWICK_INFO("q4", "prefill attention path: %s", on ? "metal" : "cpu");
    }
    return on && cwick_metal_backend_active();
}
/* Below this many rows a launch costs more than the GEMM saves, and rows == 1
 * is cwick_gemm_bf16's tuned GEMV path anyway. The column bound matters more:
 * with fewer than a full tile of output rows the GPU runs one or two
 * threadgroups, and the HC inject (4 columns) and the GDN gate/proj (32
 * columns) measured 1.7-14 ms per call that way -- far worse than cblas. */
#define Q4_GPUGEMM_MIN_ROWS 8
#define Q4_GPUGEMM_MIN_COLS 512
static void q4_gemm_bf16(float *out, int64_t rows, int64_t k, int64_t cols,
                         const float *in, const void *w) {
    if (rows >= Q4_GPUGEMM_MIN_ROWS && cols >= Q4_GPUGEMM_MIN_COLS &&
        q4_pf_gpugemm_on() &&
        cwick_metal_gemm_bf16(w, in, out, (uint32_t)k, (uint32_t)cols,
                              (uint32_t)rows))
        return;
    cwick_gemm_bf16(out, rows, k, cols, in, w);
}
/* Batch HC mixing over n tokens. Each token's projection is the SAME column
 * kernel the serial path uses (gemv_bf16_one via cwick_gemv_bf16_group), just
 * dispatched together in one pool job instead of n jobs. That keeps the
 * result byte-for-byte identical to the token-major path — a plain sgemm
 * accumulates in a different order and changed the greedy answer in testing.
 * The elementwise gate/inject stages are unchanged in formula. */
/* Layer-major prefill batches n tokens per call, so the elementwise stages
 * inside the hyper-connection mix and the residual combine can run one dispatch
 * over tokens instead of a serial loop on the calling thread. Each output
 * element keeps the exact arithmetic and accumulation order of the serial
 * form (per-token grouped_rms, per-d s-ascending double sum), so the batched
 * walk stays bit-identical to the token-major path. */
typedef struct {
    const float *R, *normw;
    float *xn;
    int HD, E, HC;
    float eps;
} q4_pf_rms_batch_arg;

static void q4_pf_rms_batch_range(void *argp, int64_t t0, int64_t t1) {
    q4_pf_rms_batch_arg *a = (q4_pf_rms_batch_arg *)argp;
    for (int64_t t = t0; t < t1; t++)
        grouped_rms(a->xn + (size_t)t * a->HD, a->R + (size_t)t * a->HD,
                    a->normw, a->HC, a->E, a->eps);
}

typedef struct {
    float *lo;
    int64_t n;
} q4_pf_silu_range_arg;

static void q4_pf_silu_range(void *argp, int64_t i0, int64_t i1) {
    q4_pf_silu_range_arg *a = (q4_pf_silu_range_arg *)argp;
    for (int64_t i = i0; i < i1; i++)
        a->lo[i] = silu(a->lo[i] / (float)a->n);
}

typedef struct {
    const float *gate, *xn;
    float *mixed;
    int E, HC, n;
} q4_pf_hcmix_batch_arg;

static void q4_pf_hcmix_batch_range(void *argp, int64_t i0, int64_t i1) {
    q4_pf_hcmix_batch_arg *a = (q4_pf_hcmix_batch_arg *)argp;
    const int E = a->E, HC = a->HC;
    for (int64_t i = i0; i < i1; i++) {
        int t = (int)(i / E), d = (int)(i % E);
        const float *gt = a->gate + (size_t)t * (E * HC);
        const float *xt = a->xn + (size_t)t * (E * HC);
        double acc = 0.0;
        for (int s = 0; s < HC; s++) {
            int j = s * E + d;
            acc += (double)sigmoid(gt[j]) * xt[j];
        }
        a->mixed[(size_t)t * E + d] = (float)(acc / HC);
    }
}

typedef struct {
    const float *tmp;
    float *inj;
    int HC, n;
} q4_pf_inj_batch_arg;

static void q4_pf_inj_batch_range(void *argp, int64_t i0, int64_t i1) {
    q4_pf_inj_batch_arg *a = (q4_pf_inj_batch_arg *)argp;
    for (int64_t i = i0; i < i1; i++) {
        int t = (int)(i / a->HC), s = (int)(i % a->HC);
        a->inj[i] = 2.0f * sigmoid(a->tmp[(size_t)t * a->HC + s] / (float)a->HC);
    }
}

typedef struct {
    float *R;
    const float *out, *inj;
    int E, HC;
} q4_pf_combine_batch_arg;

static void q4_pf_combine_batch_range(void *argp, int64_t t0, int64_t t1) {
    q4_pf_combine_batch_arg *a = (q4_pf_combine_batch_arg *)argp;
    const int E = a->E, HC = a->HC;
    for (int64_t t = t0; t < t1; t++) {
        float *R = a->R + (size_t)t * (E * HC);
        const float *out = a->out + (size_t)t * E;
        const float *inj = a->inj + (size_t)t * HC;
        for (int s = 0; s < HC; s++) {
            float *dst = R + (size_t)s * E;
            float g = inj[s];
            for (int d = 0; d < E; d++) dst[d] += g * out[d];
        }
    }
}

static void hc_mix_batch(q4_model *m, const q4_vec *norm, const q4_mat *down,
                         const q4_mat *up, const q4_mat *inject,
                         int n, const float *R, float *mixed, float *inj,
                         float *xn, float *lo, float *gate, float *tmp) {
    const q4_config *c = &m->cfg;
    const int E = c->dim, HC = c->hc_count, HD = E * HC, RANK = c->hc_lowrank;
    (void)m;
    {
        q4_pf_rms_batch_arg ra = { R, norm->v, xn, HD, E, HC, c->rms_eps };
        cwick_pool_for(n, &ra, q4_pf_rms_batch_range);
    }
    if (q4_pf_gemm_on()) {
        q4_gemm_bf16(lo, n, HD, RANK, xn, down->w);
    } else {
        cwick_gemv_bf16_item items[Q4_CHUNK];
        for (int t = 0; t < n; t++) {
            items[t].out = lo + (size_t)t * RANK;
            items[t].in  = xn + (size_t)t * HD;
            items[t].w_bf16 = down->w; items[t].k = HD; items[t].cols = RANK;
        }
        cwick_gemv_bf16_group(items, n);
    }
    {
        q4_pf_silu_range_arg sa = { lo, HC };
        cwick_pool_for((int64_t)n * RANK, &sa, q4_pf_silu_range);
    }
    if (q4_pf_gemm_on()) {
        q4_gemm_bf16(gate, n, RANK, HD, lo, up->w);
    } else {
        cwick_gemv_bf16_item items[Q4_CHUNK];
        for (int t = 0; t < n; t++) {
            items[t].out = gate + (size_t)t * HD;
            items[t].in  = lo + (size_t)t * RANK;
            items[t].w_bf16 = up->w; items[t].k = RANK; items[t].cols = HD;
        }
        cwick_gemv_bf16_group(items, n);
    }
    {
        q4_pf_hcmix_batch_arg ma = { gate, xn, mixed, E, HC, n };
        cwick_pool_for((int64_t)n * E, &ma, q4_pf_hcmix_batch_range);
    }
    if (inject && inj) {
        if (q4_pf_gemm_on()) {
            q4_gemm_bf16(tmp, n, HD, HC, xn, inject->w);
        } else {
            cwick_gemv_bf16_item items[Q4_CHUNK];
            for (int t = 0; t < n; t++) {
                items[t].out = tmp + (size_t)t * HC;
                items[t].in  = xn + (size_t)t * HD;
                items[t].w_bf16 = inject->w; items[t].k = HD; items[t].cols = HC;
            }
            cwick_gemv_bf16_group(items, n);
        }
        {
            q4_pf_inj_batch_arg ia = { tmp, inj, HC, n };
            cwick_pool_for((int64_t)n * HC, &ia, q4_pf_inj_batch_range);
        }
    }
}

/* Batch the four dense projections of GDN over n tokens into one pool job,
 * then walk the causal conv + delta-rule recurrence in token order. Every
 * projection still uses the SAME column kernel as the serial path, so each
 * output element is byte-identical; only the dispatch count changes. */
static void linear_attn_batch(q4_model *m, q4_layer *L, int l,
                              const float *x, float *out, int64_t pos, int n) {
    const q4_config *c = &m->cfg;
    const int D = c->dim;
    const int kd = c->lin_k_heads * c->lin_k_dim;
    const int vd = c->lin_v_heads * c->lin_v_dim;
    const int qkv = 2 * kd + vd;
    const int HK = c->lin_k_heads, HV = c->lin_v_heads;
    const int dk = c->lin_k_dim, dv = c->lin_v_dim, K = c->conv_kernel;
    const size_t nb = (size_t)n;
    uint64_t mk = q4_prof_on() ? cwick_prof_ns() : 0;

    float *qkv_all = cwick_xmalloc(nb * qkv * sizeof(float));
    float *z_all   = cwick_xmalloc(nb * vd  * sizeof(float));
    float *b_all   = cwick_xmalloc(nb * HV  * sizeof(float));
    float *a_all   = cwick_xmalloc(nb * HV  * sizeof(float));
    float *o_all   = cwick_xmalloc(nb * vd  * sizeof(float));
    float *conv_all= cwick_xmalloc(nb * qkv * sizeof(float));
    if (q4_pf_gemm_on()) {
        q4_gemm_bf16(qkv_all, n, D, qkv, x, L->lin_qkv.w);
        q4_gemm_bf16(z_all,   n, D, vd,  x, L->lin_z.w);
        q4_gemm_bf16(b_all,   n, D, HV,  x, L->lin_b.w);
        q4_gemm_bf16(a_all,   n, D, HV,  x, L->lin_a.w);
    } else {
        cwick_gemv_bf16_item *items = cwick_xmalloc(nb * 4 * sizeof(*items));
        for (int t = 0; t < n; t++) {
            items[t * 4 + 0].out = qkv_all + (size_t)t * qkv;
            items[t * 4 + 0].in = x + (size_t)t * D;
            items[t * 4 + 0].w_bf16 = L->lin_qkv.w;
            items[t * 4 + 0].k = D; items[t * 4 + 0].cols = qkv;
            items[t * 4 + 1].out = z_all + (size_t)t * vd;
            items[t * 4 + 1].in = x + (size_t)t * D;
            items[t * 4 + 1].w_bf16 = L->lin_z.w;
            items[t * 4 + 1].k = D; items[t * 4 + 1].cols = vd;
            items[t * 4 + 2].out = b_all + (size_t)t * HV;
            items[t * 4 + 2].in = x + (size_t)t * D;
            items[t * 4 + 2].w_bf16 = L->lin_b.w;
            items[t * 4 + 2].k = D; items[t * 4 + 2].cols = HV;
            items[t * 4 + 3].out = a_all + (size_t)t * HV;
            items[t * 4 + 3].in = x + (size_t)t * D;
            items[t * 4 + 3].w_bf16 = L->lin_a.w;
            items[t * 4 + 3].k = D; items[t * 4 + 3].cols = HV;
        }
        cwick_gemv_bf16_group(items, n * 4);
        free(items);
    }

    if (mk) mk = q4_prof_mark(&qpf_la_proj, mk);
    const float qscale = 1.0f / sqrtf((float)dk);
    {
        const float *hist = m->conv_state[l];
        q4_conv_batch_arg cb = { L->lin_conv.v, hist, qkv_all, conv_all,
                                 qkv, K, n };
        if (q4_conv_para_wanted())
            cwick_pool_for(qkv, &cb, q4_conv_batch_range);
        else
            q4_conv_batch_range(&cb, 0, qkv);
    }
    for (int t = 0; t < n; t++) {
        float *conv = conv_all + (size_t)t * qkv;
        for (int h = 0; h < HK; h++) {
            l2_norm(conv + (size_t)h * dk, dk, c->l2_eps);
            l2_norm(conv + kd + (size_t)h * dk, dk, c->l2_eps);
            for (int i = 0; i < dk; i++) conv[(size_t)h * dk + i] *= qscale;
        }
    }
    if (mk) mk = q4_prof_mark(&qpf_la_conv, mk);
    {
        q4_gdn_batch_arg ga = { L, conv_all, z_all, b_all, a_all, o_all,
                                m->ssm_state[l], kd, qkv, vd, n, dk, dv,
                                HV, HV / HK, q4_rec_scalar_wanted() };
        if (q4_rec_para_wanted())
            cwick_pool_for_items((int64_t)HV * 2, &ga, q4_gdn_batch_range);
        else
            q4_gdn_batch_range(&ga, 0, (int64_t)HV * 2);
    }
    if (mk) mk = q4_prof_mark(&qpf_la_rec, mk);
    {
        q4_pf_onorm_batch_arg oa = { L, z_all, o_all, HV, vd, dv, n,
                                     c->rms_eps };
        cwick_pool_for(n, &oa, q4_pf_onorm_batch_range);
    }
    if (mk) mk = q4_prof_mark(&qpf_la_onorm, mk);
    (void)pos;   /* conv/state recurrences carry position implicitly */
    if (q4_pf_gemm_on()) {
        q4_gemm_bf16(out, n, vd, D, o_all, L->lin_o.w);
    } else {
        cwick_gemv_bf16_item *oi = cwick_xmalloc(nb * sizeof(*oi));
        for (int t = 0; t < n; t++) {
            oi[t].out = out + (size_t)t * D;
            oi[t].in = o_all + (size_t)t * vd;
            oi[t].w_bf16 = L->lin_o.w;
            oi[t].k = vd; oi[t].cols = D;
        }
        cwick_gemv_bf16_group(oi, n);
        free(oi);
    }
    if (mk) mk = q4_prof_mark(&qpf_la_out, mk);
    free(qkv_all); free(z_all); free(b_all); free(a_all);
    free(o_all); free(conv_all);
}

/* The attention half of a full-attention layer, split off so it can run on the
 * whole pool. Work for token t is (pos+t+1) key visits times H heads, so a
 * contiguous split by token would hand the last worker twice the average on a
 * cold chunk; the workers steal tokens from a shared counter instead, which
 * keeps the split proportional at any context length and lets the expensive
 * tail go to whoever is free. Each token owns its score vector and its own
 * slice of `o`, so the arithmetic of a (token, head) pair is exactly what the
 * serial loop did and the result does not depend on the split. */
typedef struct {
    q4_model *m;
    int l;
    float *qg_all;   /* q normalised + roped in place, gate in the odd slots */
    float *o_all;
    float *p;        /* one score vector per worker */
    int64_t pstride;
    int64_t pos;
    int n, H, group, HD, qdim;
    int64_t kvdim;
    float scale;
    int64_t next_t;
    int64_t next_slot;
} q4_fa_heads;

static void q4_fa_heads_range(void *arg, int64_t lo, int64_t hi) {
    (void)lo; (void)hi;   /* tokens are stolen from next_t, not sliced */
    q4_fa_heads *a = arg;
    const int H = a->H, HD = a->HD, group = a->group;
    const int64_t kvdim = a->kvdim;
    const int slot = (int)__atomic_fetch_add(&a->next_slot, 1, __ATOMIC_RELAXED);
    float *p = a->p + (size_t)slot * (size_t)a->pstride;
    const float *kc = a->m->kcache[a->l];
    const float *vc = a->m->vcache[a->l];
    int64_t t;
    while ((t = __atomic_fetch_add(&a->next_t, 1, __ATOMIC_RELAXED)) < a->n) {
        const int64_t ppos = a->pos + t;
        const float *qg = a->qg_all + (size_t)t * 2 * (size_t)a->qdim;
        float *o = a->o_all + (size_t)t * (size_t)a->qdim;
        for (int h = 0; h < H; h++) {
            const int kvh = h / group;
            const float *qh = qg + (size_t)h * 2 * HD;
            const float *gh = qh + HD;
            float mx = -INFINITY;
            for (int64_t i = 0; i <= ppos; i++) {
                const float *kt = kc + (size_t)i * kvdim + (size_t)kvh * HD;
                float sc = 0.0f;
                for (int j = 0; j < HD; j++) sc += qh[j] * kt[j];
                p[i] = sc * a->scale;
                if (p[i] > mx) mx = p[i];
            }
            double sum = 0.0;
            for (int64_t i = 0; i <= ppos; i++) { p[i] = expf(p[i] - mx); sum += p[i]; }
            float *oh = o + (size_t)h * HD;
            for (int64_t i = 0; i <= ppos; i++) {
                const float *vt = vc + (size_t)i * kvdim + (size_t)kvh * HD;
                const float wgt = (float)(p[i] / sum);
                for (int j = 0; j < HD; j++) oh[j] += wgt * vt[j];
            }
            for (int j = 0; j < HD; j++) oh[j] *= sigmoid(gh[j]);
        }
    }
}

/* Same idea for the 10 full-attention layers: batch q/k/v and out projections
 * over the chunk, keep RoPE, KV-cache writes and the score loop token-serial. */
static void full_attn_batch(q4_model *m, q4_layer *L, int l,
                            const float *x, float *out, int64_t pos, int n) {
    const q4_config *c = &m->cfg;
    const int D = c->dim, H = c->n_heads, KVH = c->n_kv_heads;
    const int HD = c->head_dim, RD = c->rotary_dim;
    const int qdim = H * HD, kvdim = KVH * HD, group = H / KVH;
    const size_t nb = (size_t)n;
    uint64_t mk = q4_prof_on() ? cwick_prof_ns() : 0;

    float *qg_all = cwick_xmalloc(nb * 2 * qdim * sizeof(float));
    float *k_all  = cwick_xmalloc(nb * kvdim * sizeof(float));
    float *v_all  = cwick_xmalloc(nb * kvdim * sizeof(float));
    float *o_all  = cwick_xmalloc(nb * qdim * sizeof(float));
    if (q4_pf_gemm_on()) {
        q4_gemm_bf16(qg_all, n, D, 2 * qdim, x, L->attn_q.w);
        q4_gemm_bf16(k_all,  n, D, kvdim,    x, L->attn_k.w);
        q4_gemm_bf16(v_all,  n, D, kvdim,    x, L->attn_v.w);
    } else {
        cwick_gemv_bf16_item *items = cwick_xmalloc(nb * 3 * sizeof(*items));
        for (int t = 0; t < n; t++) {
            items[t * 3 + 0].out = qg_all + (size_t)t * 2 * qdim;
            items[t * 3 + 0].in = x + (size_t)t * D;
            items[t * 3 + 0].w_bf16 = L->attn_q.w;
            items[t * 3 + 0].k = D; items[t * 3 + 0].cols = 2 * qdim;
            items[t * 3 + 1].out = k_all + (size_t)t * kvdim;
            items[t * 3 + 1].in = x + (size_t)t * D;
            items[t * 3 + 1].w_bf16 = L->attn_k.w;
            items[t * 3 + 1].k = D; items[t * 3 + 1].cols = kvdim;
            items[t * 3 + 2].out = v_all + (size_t)t * kvdim;
            items[t * 3 + 2].in = x + (size_t)t * D;
            items[t * 3 + 2].w_bf16 = L->attn_v.w;
            items[t * 3 + 2].k = D; items[t * 3 + 2].cols = kvdim;
        }
        cwick_gemv_bf16_group(items, n * 3);
        free(items);
    }

    if (mk) mk = q4_prof_mark(&qpf_fa_proj, mk);
    const float scale = 1.0f / sqrtf((float)HD);
    /* RoPE, the q/k normalisations and the KV-cache write stay token-serial,
     * but they no longer copy q out: it is normalised in place inside qg_all,
     * whose odd slots already hold the output gate the score phase reads. */
    for (int t = 0; t < n; t++) {
        const int64_t ppos = pos + t;
        float *qg = qg_all + (size_t)t * 2 * qdim;
        float *k = k_all + (size_t)t * kvdim;
        float *v = v_all + (size_t)t * kvdim;
        for (int h = 0; h < H; h++) {
            float *qh = qg + (size_t)h * 2 * HD;
            float ss = 0.0f;
            for (int i = 0; i < HD; i++) ss += qh[i] * qh[i];
            const float r = 1.0f / sqrtf(ss / (float)HD + c->rms_eps);
            for (int i = 0; i < HD; i++) qh[i] = qh[i] * r * (1.0f + L->attn_q_norm.v[i]);
        }
        for (int h = 0; h < KVH; h++) {
            float *kh = k + (size_t)h * HD;
            float ss = 0.0f;
            for (int i = 0; i < HD; i++) ss += kh[i] * kh[i];
            const float r = 1.0f / sqrtf(ss / (float)HD + c->rms_eps);
            for (int i = 0; i < HD; i++) kh[i] = kh[i] * r * (1.0f + L->attn_k_norm.v[i]);
        }
        const float *rc = m->rope_cos + (size_t)ppos * (RD / 2);
        const float *rs = m->rope_sin + (size_t)ppos * (RD / 2);
        for (int h = 0; h < H; h++) rope_apply(qg + (size_t)h * 2 * HD, RD, rc, rs);
        for (int h = 0; h < KVH; h++) rope_apply(k + (size_t)h * HD, RD, rc, rs);
        memcpy(m->kcache[l] + (size_t)ppos * kvdim, k, (size_t)kvdim * sizeof(float));
        memcpy(m->vcache[l] + (size_t)ppos * kvdim, v, (size_t)kvdim * sizeof(float));
    }
    /* QSA indexer raw keys: project the key half of index_qk_proj only. The
     * query half is only needed when selecting blocks, which the dense
     * prefill does not do; decode reads it from the cache. */
    if (m->idxcache[l] && L->idx_qk.w) {
        const int idim = c->index_head_dim > 0 ? c->index_head_dim : 128;
        const int comp = c->index_compress > 0 ? c->index_compress : 4;
        const int ioff = c->index_heads * idim;
        float *idxk_all = cwick_xmalloc(nb * (size_t)idim * sizeof(float));
        q4_gemm_bf16(idxk_all, n, D, idim, x,
                     (const uint16_t *)L->idx_qk.w + (size_t)ioff * D);
        for (int t = 0; t < n; t++)
            memcpy(m->idxcache[l] + (size_t)(pos + t) * idim,
                   idxk_all + (size_t)t * idim, (size_t)idim * sizeof(float));
        free(idxk_all);
        int64_t b0 = pos / comp;
        int64_t b1 = (pos + n) / comp - 1;
        for (int64_t b = b0; b <= b1; b++)
            if ((b + 1) * comp <= pos + n) q4_idx_block_build(m, L, l, b);
    }
    if (mk) mk = q4_prof_mark(&qpf_fa_rope, mk);
    /* GPU flash-attention over the same qg_all/o_all the CPU loop would read
     * and write, so nothing else in this function changes. It declines on a
     * shape it does not implement (head_dim != 256, odd head count, no
     * pipeline) and the CPU path then runs exactly as before. */
    {
        uint64_t t0 = q4_prof_on() ? cwick_prof_ns() : 0;
        const int gpu_ok = n >= Q4_PF_ATTN_GPU_MIN_ROWS && q4_pf_attn_gpu_on() &&
                           cwick_metal_q4_attn(qg_all, m->kcache[l], m->vcache[l],
                                               o_all, n, pos, c->max_seq,
                                               H, KVH, HD, scale);
        if (t0) {
            const uint64_t dt = cwick_prof_ns() - t0;
            __sync_fetch_and_add(&qpf_attn_ns, dt);
            const uint64_t idx = __sync_fetch_and_add(&qpf_attn_calls, 1);
            if (idx == 0) qpf_attn_first = dt;
            if (dt > qpf_attn_max) qpf_attn_max = dt;
            if (qpf_attn_min == 0 || dt < qpf_attn_min) qpf_attn_min = dt;
            if (!gpu_ok) __sync_fetch_and_add(&qpf_attn_cpu, 1);
        }
        if (!gpu_ok) {
            int nt = cwick_pool_threads();
            if (nt < 1) nt = 1;
            q4_fa_heads aa;
            memset(&aa, 0, sizeof aa);
            aa.m = m; aa.l = l; aa.qg_all = qg_all; aa.o_all = o_all;
            aa.pstride = pos + n; aa.pos = pos; aa.n = n;
            aa.H = H; aa.group = group; aa.HD = HD; aa.qdim = qdim;
            aa.kvdim = kvdim; aa.scale = scale;
            aa.p = cwick_xmalloc((size_t)nt * (size_t)aa.pstride * sizeof(float));
            cwick_pool_for_items(n, &aa, q4_fa_heads_range);
            free(aa.p);
        }
    }
    if (mk) mk = q4_prof_mark(&qpf_fa_score, mk);
    if (q4_pf_gemm_on()) {
        q4_gemm_bf16(out, n, qdim, D, o_all, L->attn_o.w);
    } else {
        cwick_gemv_bf16_item *oi = cwick_xmalloc(nb * sizeof(*oi));
        for (int t = 0; t < n; t++) {
            oi[t].out = out + (size_t)t * D;
            oi[t].in = o_all + (size_t)t * qdim;
            oi[t].w_bf16 = L->attn_o.w;
            oi[t].k = qdim; oi[t].cols = D;
        }
        cwick_gemv_bf16_group(oi, n);
        free(oi);
    }
    if (mk) mk = q4_prof_mark(&qpf_fa_out, mk);
    free(qg_all); free(k_all); free(v_all); free(o_all);
}

/* Batched MoE for the layer-major path. The router, routed experts and the
 * shared expert all use the same per-column kernels as the serial path; only
 * the dispatch grouping changes. Expert selection and the weighted sums stay
 * token-serial, so the arithmetic order is unchanged. */
typedef struct {
    const q4_expert **ex;   /* [n*K], selected expert per token/slot */
    const float **xs;       /* [n], token inputs */
    float *g, *u, *y;       /* [n*K*F], [n*K*F], [n*K*E] */
    int E, F, K, n;
} q4_moe_batch_arg;

static void q4_moe_batch_gu_range(void *argp, int64_t i0, int64_t i1) {
    q4_moe_batch_arg *a = (q4_moe_batch_arg *)argp;
    const int F = a->F, E = a->E, K = a->K;
    for (int64_t i = i0; i < i1;) {
        int t = (int)(i / ((int64_t)K * F));
        int k = (int)((i / F) % K);
        int f = (int)(i % F);
        int take = F - f;
        if ((int64_t)take > i1 - i) take = (int)(i1 - i);
        int tk = t * K + k;
        const q4_expert *ex = a->ex[tk];
        float *gp = a->g + (size_t)tk * F;
        float *up = a->u + (size_t)tk * F;
        cwick_gemv_fp8_sub(gp, E, F, f, f + take, a->xs[t],
                           ex->gate, ex->gate_s, ex->ncb);
        cwick_gemv_fp8_sub(up, E, F, f, f + take, a->xs[t],
                           ex->up, ex->up_s, ex->ncb);
        for (int r = f; r < f + take; r++) gp[r] = silu(gp[r]) * up[r];
        i += take;
    }
}

static void q4_moe_batch_down_range(void *argp, int64_t i0, int64_t i1) {
    q4_moe_batch_arg *a = (q4_moe_batch_arg *)argp;
    const int E = a->E, F = a->F, K = a->K;
    for (int64_t i = i0; i < i1;) {
        int t = (int)(i / ((int64_t)K * E));
        int k = (int)((i / E) % K);
        int d = (int)(i % E);
        int take = E - d;
        if ((int64_t)take > i1 - i) take = (int)(i1 - i);
        int tk = t * K + k;
        const q4_expert *ex = a->ex[tk];
        cwick_gemv_fp8_sub(a->y + (size_t)tk * E, F, E, d, d + take,
                           a->g + (size_t)tk * F, ex->down, ex->down_s,
                           ex->down_ncb);
        i += take;
    }
}

/* Expert-grouped prefill MoE. The permuted buffers are indexed by `p`, a
 * token/slot assignment sharing one expert; `idx[p]` is the original
 * (token*K+slot) and `inv[]` maps back for the token-serial weighted sum.
 * One worker owns a (selected expert, output column) pair and walks every
 * token of that expert through cwick_gemv_fp8_rows_sub(), so the FP8 weight
 * column crosses DRAM once per chunk instead of once per token. */
typedef struct {
    const q4_expert **act;   /* [A] active experts */
    const int *cnt, *poff;   /* [A], [A+1] */
    const float *xp;         /* [n*K, E] gathered token inputs */
    float *gp, *up, *yp;     /* [n*K, F], [n*K, F], [n*K, E] */
    const q4_expert_window *win; /* [3] shared (layer, projection) windows */
    int E, F, A;
} q4_moe_xarg;

static void q4_moe_xgu_range(void *argp, int64_t i0, int64_t i1) {
    q4_moe_xarg *a = (q4_moe_xarg *)argp;
    const int F = a->F, E = a->E;
    for (int64_t i = i0; i < i1;) {
        int ae = (int)(i / F);
        int f = (int)(i % F);
        int take = F - f;
        if ((int64_t)take > i1 - i) take = (int)(i1 - i);
        int p0 = a->poff[ae];
        int cnt = a->cnt[ae];
        const q4_expert *ex = a->act[ae];
        cwick_gemv_fp8_rows_sub(a->gp + (size_t)p0 * F, cnt, E, F, f, f + take,
                                a->xp + (size_t)p0 * E, ex->gate, ex->gate_s,
                                ex->ncb);
        cwick_gemv_fp8_rows_sub(a->up + (size_t)p0 * F, cnt, E, F, f, f + take,
                                a->xp + (size_t)p0 * E, ex->up, ex->up_s,
                                ex->ncb);
        for (int r = 0; r < cnt; r++) {
            float *g = a->gp + (size_t)(p0 + r) * F + f;
            const float *u = a->up + (size_t)(p0 + r) * F + f;
            for (int c = 0; c < take; c++) g[c] = silu(g[c]) * u[c];
        }
        i += take;
    }
}

static void q4_moe_xdown_range(void *argp, int64_t i0, int64_t i1) {
    q4_moe_xarg *a = (q4_moe_xarg *)argp;
    const int E = a->E, F = a->F;
    for (int64_t i = i0; i < i1;) {
        int ae = (int)(i / E);
        int d = (int)(i % E);
        int take = E - d;
        if ((int64_t)take > i1 - i) take = (int)(i1 - i);
        int p0 = a->poff[ae];
        int cnt = a->cnt[ae];
        const q4_expert *ex = a->act[ae];
        cwick_gemv_fp8_rows_sub(a->yp + (size_t)p0 * E, cnt, F, E, d, d + take,
                                a->gp + (size_t)p0 * F, ex->down, ex->down_s,
                                ex->down_ncb);
        i += take;
    }
}

/* Same grouping, but each expert's rows go through cwick_gemm_fp8: the FP8
 * weight tile is dequantised once and cblas_sgemm reuses it across all tokens
 * of that expert. This is the same mechanism §158 used for the BF16 dense
 * projections. Arithmetic order differs from the column kernel, so greedy
 * byte equality must be re-verified before it can become a default. */
static void q4_moe_xgu_expert(void *argp, int64_t i0, int64_t i1) {
    q4_moe_xarg *a = (q4_moe_xarg *)argp;
    const int E = a->E, F = a->F;
    for (int64_t ae = i0; ae < i1; ae++) {
        int p0 = a->poff[ae], cnt = a->cnt[ae];
        const q4_expert *ex = a->act[ae];
        float *gp = a->gp + (size_t)p0 * F, *up = a->up + (size_t)p0 * F;
        const float *xp = a->xp + (size_t)p0 * E;
        if (cnt == 1) {
            cwick_gemv_fp8_sub(gp, E, F, 0, F, xp, ex->gate, ex->gate_s, ex->ncb);
            cwick_gemv_fp8_sub(up, E, F, 0, F, xp, ex->up, ex->up_s, ex->ncb);
        } else {
            cwick_gemm_fp8(gp, cnt, E, F, xp, ex->gate, ex->gate_s, 0, ex->ncb);
            cwick_gemm_fp8(up, cnt, E, F, xp, ex->up, ex->up_s, 0, ex->ncb);
        }
        for (int r = 0; r < cnt; r++)
            for (int f = 0; f < F; f++) {
                float *g = gp + (size_t)r * F + f;
                *g = silu(*g) * up[(size_t)r * F + f];
            }
    }
}

static void q4_moe_xdown_expert(void *argp, int64_t i0, int64_t i1) {
    q4_moe_xarg *a = (q4_moe_xarg *)argp;
    const int E = a->E, F = a->F;
    for (int64_t ae = i0; ae < i1; ae++) {
        int p0 = a->poff[ae], cnt = a->cnt[ae];
        const q4_expert *ex = a->act[ae];
        float *yp = a->yp + (size_t)p0 * E, *gp = a->gp + (size_t)p0 * F;
        if (cnt == 1)
            cwick_gemv_fp8_sub(yp, F, E, 0, E, gp, ex->down, ex->down_s, ex->down_ncb);
        else
            cwick_gemm_fp8(yp, cnt, F, E, gp, ex->down, ex->down_s, 0, ex->down_ncb);
    }
}

static int q4_pf_expert_gemm_wanted(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("CWICK_Q4_PF_XGEMM");
        on = (v && *v && *v != '0') ? 1 : 0;
    }
    return on;
}

/* Grouped routed experts with a matrix-unit GEMM leaf. The grouping is what
 * pays here, not the leaf alone: a 512-token chunk assigns 4096 slots across
 * 256 experts, so an expert's FP8 matrix is chosen by about sixteen tokens.
 * Leaving the walk flat streams that matrix sixteen times; grouping streams
 * it once and gives the MMA sixteen rows to work with. §158-era attempts at
 * permuting the same single-row leaves, and at cblas on dequantised tiles,
 * both lost -- see q4_moe_xgu_range / q4_moe_xgu_expert for why.
 *
 * MEASURED (5,281-token prefill, same session, all with the dense projections
 * on the GPU, ms/token of routed):
 *   flat walk (no switch)        10.699   -> 50.8 tok/s end to end
 *   CWICK_Q4_PF_XGROUP=1         20.079   -> 34.4   (CPU column leaf loses)
 *   CWICK_Q4_PF_XGEMM_GPU=1       1.758   -> 98.4   (this path)
 * The grouped CPU leaf loses because it hands one worker an (expert, output
 * column) pair and re-reads that expert's sixteen gathered input rows for
 * every output column -- 131 KiB of x against 2 KiB of weight. The GPU leaf
 * dequantises a tile once for all sixteen rows, and tools/fp8blkmoe measures
 * it at 0.052-0.066 ms per 1 MiB expert matrix.
 *
 * Default off: it changes prefill's last bits (weight dequant rounds to half,
 * rms 1.6e-5 against a 9.3e-2 signal) so greedy output is no longer
 * byte-reproducible; see §176/§177. */
static int q4_pf_expert_xgpu_wanted(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("CWICK_Q4_PF_XGEMM_GPU");
        on = (v && *v && *v == '0') ? 0 : 1;   /* default on; =0 disables */
    }
    return on && cwick_metal_backend_active();
}

/* One batch per wave, both leaves in one command buffer. Returns 0 without
 * touching the caller's buffers when the bridge refuses a shape, so the
 * grouped CPU walk can take over unchanged. */
static int q4_moe_xgpu(q4_moe_xarg *a) {
    const int E = a->E, F = a->F;
    const int M = a->poff[a->A];
    uint64_t t0 = cwick_prof_ns();
    void *b = cwick_metal_batch_begin();
    if (!b) return 0;
    int ok = 1;
    for (int ae = 0; ae < a->A && ok; ae++) {
        const q4_expert *ex = a->act[ae];
        const int p0 = a->poff[ae], cnt = a->cnt[ae];
        const float *xp = a->xp + (size_t)p0 * E;
        ok = cwick_metal_batch_gemm_blk(b, ex->gate, ex->gate_s, xp,
                                       a->gp + (size_t)p0 * F,
                                       E, F, ex->ncb, cnt, E)
          && cwick_metal_batch_gemm_blk(b, ex->up, ex->up_s, xp,
                                       a->up + (size_t)p0 * F,
                                       E, F, ex->ncb, cnt, E);
    }
    if (ok) ok = cwick_metal_batch_end(b);
    if (!ok) { cwick_metal_batch_abort(b); return 0; }
    q4_prof_mark(&qpf_moe_w1, t0);

    t0 = cwick_prof_ns();
    for (int p = 0; p < M; p++) {
        float *g = a->gp + (size_t)p * F, *u = a->up + (size_t)p * F;
        for (int f = 0; f < F; f++) g[f] = silu(g[f]) * u[f];
    }
    q4_prof_mark(&qpf_moe_silu, t0);

    t0 = cwick_prof_ns();
    b = cwick_metal_batch_begin();
    if (!b) return 0;
    for (int ae = 0; ae < a->A && ok; ae++) {
        const q4_expert *ex = a->act[ae];
        const int p0 = a->poff[ae], cnt = a->cnt[ae];
        ok = cwick_metal_batch_gemm_blk(b, ex->down, ex->down_s,
                                       a->gp + (size_t)p0 * F,
                                       a->yp + (size_t)p0 * E,
                                       F, E, ex->down_ncb, cnt, F);
    }
    if (ok) ok = cwick_metal_batch_end(b);
    if (!ok) { cwick_metal_batch_abort(b); return 0; }
    q4_prof_mark(&qpf_moe_w2, t0);
    return 1;
}

/* grid.z form of the same two waves: one dispatch covers all active experts,
 * and the columns axis tiles the output. The earlier per-expert batch issued
 * 2*A dispatches per layer (A=256), each only cols/64 threadgroups wide. */
static int q4_pf_expert_zwanted(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("CWICK_Q4_PF_XGEMM_Z");
        on = (v && *v && *v != '0') ? 1 : 0;
    }
    return on && cwick_metal_backend_active();
}

static int q4_zdiag_on(void) {
    static int on = -1;
    if (on < 0) on = getenv("CWICK_Q4_ZDIAG") ? 1 : 0;
    return on;
}

static void q4_zdiag(const char *what, int v) {
    static int n;
    if (q4_zdiag_on() && n++ < 24) fprintf(stderr, "zdiag %s=%d\n", what, v);
}

static int q4_moe_xgpu_z(q4_moe_xarg *a) {
    const int E = a->E, F = a->F;
    const int M = a->poff[a->A];
    const q4_expert_window *win = a->win;
    if (q4_zdiag_on()) {
        static int diag;
        if (!diag++) fprintf(stderr,
            "q4 z-moe diag: A=%d M=%d win g=%p/%zu s=%p/%zu up=%p/%zu "
            "s=%p/%zu down=%p/%zu s=%p/%zu\n",
            a->A, a->poff[a->A],
            (const void *)(win ? win[0].w : NULL), win ? win[0].wlen : 0,
            (const void *)(win ? win[0].s : NULL), win ? win[0].slen : 0,
            (const void *)(win ? win[1].w : NULL), win ? win[1].wlen : 0,
            (const void *)(win ? win[1].s : NULL), win ? win[1].slen : 0,
            (const void *)(win ? win[2].w : NULL), win ? win[2].wlen : 0,
            (const void *)(win ? win[2].s : NULL), win ? win[2].slen : 0);
    }
    if (!win || !win[0].w || !win[1].w || !win[2].w) {
        q4_zdiag("window", 0);
        return 0;
    }
    cwick_metal_blk_desc *d = (cwick_metal_blk_desc *)
        cwick_xmalloc((size_t)a->A * 2 * sizeof(*d));
    uint64_t t0 = cwick_prof_ns();
    void *b = cwick_metal_batch_begin();
    if (!b) { q4_zdiag("begin1", 0); free(d); return 0; }
    int ok = 1;
    for (int ae = 0; ae < a->A && ok; ae++) {
        const q4_expert *ex = a->act[ae];
        const int p0 = a->poff[ae], cnt = a->cnt[ae];
        for (int j = 0; j < 2; j++) {
            cwick_metal_blk_desc *q = &d[(size_t)ae * 2 + j];
            q->w = j ? ex->up : ex->gate;
            q->s = j ? ex->up_s : ex->gate_s;
            q->k = (uint32_t)E; q->cols = (uint32_t)F;
            q->ncb = (uint32_t)ex->ncb;
            q->n_rows = (uint32_t)cnt; q->stride = (uint32_t)E;
            q->sel = (uint32_t)j;
            q->x_off = (uint32_t)((size_t)p0 * E);
            /* gp and up are two halves of one staging buffer. */
            q->o_off = (uint32_t)(((size_t)j * M + p0) * F);
        }
    }
    if (ok) ok = cwick_metal_batch_gemm_blk_x(
        b, win[0].w, win[0].wlen, win[0].s, win[0].slen,
        win[1].w, win[1].wlen, win[1].s, win[1].slen,
        a->xp, (size_t)M * E, a->gp, (size_t)M * 2 * F, d, a->A * 2);
    if (q4_zdiag_on()) {
        static int diag;
        if (!diag++) fprintf(stderr, "q4 z-moe diag: gate+up bridge=%d ok=%d\n",
                             (int)(ok != 0), (int)(b != NULL));
    }
    q4_zdiag("wave1", ok);
    if (ok) ok = cwick_metal_batch_end(b);
    q4_zdiag("end1", ok);
    if (!ok) { cwick_metal_batch_abort(b); free(d); return 0; }
    q4_prof_mark(&qpf_moe_w1, t0);

    t0 = cwick_prof_ns();
    for (int p = 0; p < M; p++) {
        float *g = a->gp + (size_t)p * F, *u = a->up + (size_t)p * F;
        for (int f = 0; f < F; f++) g[f] = silu(g[f]) * u[f];
    }
    q4_prof_mark(&qpf_moe_silu, t0);

    t0 = cwick_prof_ns();
    for (int ae = 0; ae < a->A; ae++) {
        const q4_expert *ex = a->act[ae];
        const int p0 = a->poff[ae], cnt = a->cnt[ae];
        cwick_metal_blk_desc *q = &d[ae];
        q->w = ex->down; q->s = ex->down_s;
        q->k = (uint32_t)F; q->cols = (uint32_t)E;
        q->ncb = (uint32_t)ex->down_ncb;
        q->n_rows = (uint32_t)cnt; q->stride = (uint32_t)F;
        q->sel = 0;
        q->x_off = (uint32_t)((size_t)p0 * F);
        q->o_off = (uint32_t)((size_t)p0 * E);
    }
    b = cwick_metal_batch_begin();
    if (!b) { q4_zdiag("begin2", 0); free(d); return 0; }
    ok = cwick_metal_batch_gemm_blk_x(
        b, win[2].w, win[2].wlen, win[2].s, win[2].slen,
        NULL, 0, NULL, 0,
        a->gp, (size_t)M * F, a->yp, (size_t)M * E, d, a->A);
    q4_zdiag("wave2", ok);
    if (ok) ok = cwick_metal_batch_end(b);
    q4_zdiag("end2", ok);
    if (!ok) { cwick_metal_batch_abort(b); free(d); return 0; }
    free(d);
    q4_prof_mark(&qpf_moe_w2, t0);
    return 1;
}

static void q4_moe_expert_group(q4_model *m, q4_layer *L, const float *x,
                                const int *sel, const float *wgt,
                                float *out, int n) {
    const q4_config *c = &m->cfg;
    const int E = c->dim, NE = c->n_experts, K = c->top_k;
    const int F = c->expert_inter;
    const int M = n * K;
    int *cnt = cwick_xmalloc((size_t)NE * sizeof(int));
    int *act = cwick_xmalloc((size_t)NE * sizeof(int));
    int *idx = cwick_xmalloc((size_t)M * sizeof(int));
    int *inv = cwick_xmalloc((size_t)M * sizeof(int));
    for (int e = 0; e < NE; e++) cnt[e] = 0;
    for (int i = 0; i < M; i++) cnt[sel[i]]++;
    int A = 0;
    for (int e = 0; e < NE; e++) if (cnt[e]) act[A++] = e;
    /* Workers see active-expert indices, not checkpoint expert IDs, so the
     * counts handed to them must be re-indexed by active slot. */
    int *acnt = cwick_xmalloc((size_t)A * sizeof(int));
    int *poff = cwick_xmalloc(((size_t)A + 1) * sizeof(int));
    int *cur = cwick_xmalloc((size_t)NE * sizeof(int));
    poff[0] = 0;
    for (int a = 0; a < A; a++) {
        acnt[a] = cnt[act[a]];
        poff[a + 1] = poff[a] + acnt[a];
        cur[act[a]] = poff[a];
    }
    for (int i = 0; i < M; i++) {
        int e = sel[i], p = cur[e]++;
        idx[p] = i; inv[i] = p;
    }
    float *xp = cwick_xmalloc((size_t)M * E * sizeof(float));
    /* gate and up are adjacent in one allocation so the grid.z dispatch can
     * write both with one out buffer; the CPU leaves keep their old views. */
    float *gu = cwick_xmalloc((size_t)M * 2 * F * sizeof(float));
    float *gp = gu, *up = gu + (size_t)M * F;
    float *yp = cwick_xmalloc((size_t)M * E * sizeof(float));
    uint64_t t_gather = cwick_prof_ns();
    for (int p = 0; p < M; p++) {
        const float *src = x + (size_t)(idx[p] / K) * E;
        float *dst = xp + (size_t)p * E;
        for (int d = 0; d < E; d++) dst[d] = src[d];
    }
    q4_prof_mark(&qpf_moe_gather, t_gather);
    q4_moe_xarg ga;
    ga.act = (const q4_expert **)cwick_xmalloc((size_t)A * sizeof(q4_expert *));
    for (int a = 0; a < A; a++) ga.act[a] = &L->experts[act[a]];
    ga.cnt = acnt; ga.poff = poff; ga.xp = xp; ga.gp = gp; ga.up = up; ga.yp = yp;
    ga.E = E; ga.F = F; ga.A = A; ga.win = L->moe_win;
    if (q4_pf_expert_zwanted() && q4_moe_xgpu_z(&ga)) {
        /* both waves done in two grid.z dispatches */
    } else if (q4_pf_expert_xgpu_wanted() && q4_moe_xgpu(&ga)) {
        /* both waves done on the matrix units */
    } else if (q4_pf_expert_gemm_wanted()) {
        cwick_pool_for(A, &ga, q4_moe_xgu_expert);
        cwick_pool_for(A, &ga, q4_moe_xdown_expert);
    } else {
        cwick_pool_for((int64_t)A * F, &ga, q4_moe_xgu_range);
        cwick_pool_for((int64_t)A * E, &ga, q4_moe_xdown_range);
    }

    {
        static int dumped = 0;
        if (!dumped) {
            dumped = 1;
            if (getenv("CWICK_Q4_DUMP_XP")) {
                /* The three permuted buffers plus the group table: with these
                 * a wrong grouped output is attributable to the gather, to one
                 * of the two waves, or to the weighted sum, without guessing.
                 * tools/f32rows shows where the exact zeros sit. */
                fprintf(stderr, "moe dump: M=%d A=%d E=%d F=%d\n", M, A, E, F);
                q4_dbg_dump_xp(xp, M * E);
                q4_dbg_dump_gp(gp, M * F);
                q4_dbg_dump_yp(yp, M * E);
                for (int a = 0; a < A; a++)
                    fprintf(stderr, "  g%-3d p0 %-5d cnt %d\n", a, poff[a], acnt[a]);
            }
        }
    }

    {
        uint64_t t_comb = cwick_prof_ns();
        for (int t = 0; t < n; t++) {
            float *ot = out + (size_t)t * E;
            for (int d = 0; d < E; d++) ot[d] = 0.0f;
            for (int k = 0; k < K; k++) {
                int tk = t * K + k;
                float w = wgt[tk];
                const float *yi = yp + (size_t)inv[tk] * E;
                for (int d = 0; d < E; d++) ot[d] += w * yi[d];
            }
        }
        q4_prof_mark(&qpf_moe_xcomb, t_comb);
    }
    free((void *)ga.act);
    free(yp); free(gu); free(xp);
    free(cur); free(poff); free(acnt); free(inv); free(idx); free(act); free(cnt);
}

/* Layer-major prefill streams each routed expert's FP8 matrix once per token
 * that selected it, so the wave is 2*n*K whole-matrix GEMVs at ~85 GB/s on the
 * CPU. A chunk is seconds long, which changes the economics of the Metal
 * bridge: one commit per wave per layer is ~0.2 ms against ~28 ms of GPU
 * streaming, whereas the same bridge is a wash for single-token decode
 * (§165/§168) where one layer's work is 0.3 ms. Default off until the greedy
 * A/B against the pool path is recorded. */
static int q4_pf_expert_gpu_wanted(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = getenv("CWICK_Q4_PF_XGPU");
        on = (v && *v && *v == '0') ? 0 : 1;   /* default on; =0 disables */
    }
    return on && cwick_metal_backend_active();
}

static void moe_layer_batch(q4_model *m, q4_layer *L, const float *x,
                            float *out, int n) {
    const q4_config *c = &m->cfg;
    const int E = c->dim, NE = c->n_experts, K = c->top_k;
    const int F = c->expert_inter, SF = c->shared_inter;
    const size_t nb = (size_t)n;
    uint64_t mk = q4_prof_on() ? cwick_prof_ns() : 0;

    float *logits = cwick_xmalloc(nb * NE * sizeof(float));
    if (q4_pf_gemm_on()) {
        q4_gemm_bf16(logits, n, E, NE, x, L->router.w);
    } else {
        cwick_gemv_bf16_item *ri = cwick_xmalloc(nb * sizeof(*ri));
        for (int t = 0; t < n; t++) {
            ri[t].out = logits + (size_t)t * NE;
            ri[t].in = x + (size_t)t * E;
            ri[t].w_bf16 = L->router.w;
            ri[t].k = E; ri[t].cols = NE;
        }
        cwick_gemv_bf16_group(ri, n);
        free(ri);
    }
    if (mk) mk = q4_prof_mark(&qpf_moe_router, mk);
    int *sel = cwick_xmalloc(nb * K * sizeof(int));
    float *wgt = cwick_xmalloc(nb * K * sizeof(float));
    for (int t = 0; t < n; t++) {        float *lg = logits + (size_t)t * NE;
        float mx = -INFINITY;
        for (int e = 0; e < NE; e++) if (lg[e] > mx) mx = lg[e];
        double sum = 0.0;
        for (int e = 0; e < NE; e++) { lg[e] = expf(lg[e] - mx); sum += lg[e]; }
        for (int e = 0; e < NE; e++) lg[e] = (float)(lg[e] / sum);
        int *st = sel + (size_t)t * K;
        for (int k = 0; k < K; k++) {
            int best = -1;
            for (int e = 0; e < NE; e++) {
                bool used = false;
                for (int j = 0; j < k; j++) used |= st[j] == e;
                if (!used && (best < 0 || lg[e] > lg[best])) best = e;
            }
            st[k] = best;
        }
        double ws = 0.0;
        for (int k = 0; k < K; k++) ws += lg[st[k]];
        for (int k = 0; k < K; k++) wgt[(size_t)t * K + k] = (float)(lg[st[k]] / ws);
    }

    if (mk) mk = q4_prof_mark(&qpf_moe_sel, mk);
    if ((q4_pf_expert_group_wanted() || q4_pf_expert_xgpu_wanted() ||
         q4_pf_expert_zwanted()) && n >= 4) {
        q4_moe_expert_group(m, L, x, sel, wgt, out, n);
        /* The grouped path does its own weighted sum, so without this mark its
         * whole cost -- gather, both waves and the combine -- lands in the
         * "combine" bucket and `routed` reads 0.000. That is how a 2x MoE win
         * could have been invisible in the profile it was found with. */
        if (mk) mk = q4_prof_mark(&qpf_moe_routed, mk);
    } else {
        q4_moe_batch_arg ba;
        ba.E = E; ba.F = F; ba.K = K; ba.n = n;
        ba.g = cwick_xmalloc(nb * K * F * sizeof(float));
        ba.u = cwick_xmalloc(nb * K * F * sizeof(float));
        ba.y = cwick_xmalloc(nb * K * E * sizeof(float));
        ba.ex = cwick_xmalloc(nb * K * sizeof(*ba.ex));
        ba.xs = cwick_xmalloc(nb * sizeof(*ba.xs));
        for (int t = 0; t < n; t++) {
            ba.xs[t] = x + (size_t)t * E;
            for (int k = 0; k < K; k++)
                ba.ex[(size_t)t * K + k] = &L->experts[sel[(size_t)t * K + k]];
        }
        int gpu_done = 0;
        if (q4_pf_expert_gpu_wanted()) {
            /* Wave 1: gate and up for every (token, slot) in one command
             * buffer. The kernel is the same column kernel the pool path
             * calls, so the outputs are bit-identical; only the silu product
             * has to move to the caller between the two waves, exactly as the
             * decode path does. */
            void *b = cwick_metal_batch_begin();
            int ok = b != NULL;
            for (int i = 0; ok && i < n * K; i++) {
                const q4_expert *ex = ba.ex[i];
                const float *xt = ba.xs[i / K];
                ok = cwick_metal_batch_gemv(b, ex->gate, ex->gate_s, xt,
                                            ba.g + (size_t)i * F, E, F,
                                            ex->ncb, 1, 1)
                  && cwick_metal_batch_gemv(b, ex->up, ex->up_s, xt,
                                            ba.u + (size_t)i * F, E, F,
                                            ex->ncb, 1, 1);
            }
            if (ok) ok = cwick_metal_batch_end(b);
            if (!ok) { if (b) cwick_metal_batch_abort(b); }
            else {
                for (int i = 0; i < n * K; i++)
                    for (int f = 0; f < F; f++) {
                        float *gi = ba.g + (size_t)i * F;
                        gi[f] = silu(gi[f]) * ba.u[(size_t)i * F + f];
                    }
                void *b2 = cwick_metal_batch_begin();
                int ok2 = b2 != NULL;
                for (int i = 0; ok2 && i < n * K; i++) {
                    const q4_expert *ex = ba.ex[i];
                    ok2 = cwick_metal_batch_gemv(b2, ex->down, ex->down_s,
                                                 ba.g + (size_t)i * F,
                                                 ba.y + (size_t)i * E, F, E,
                                                 ex->down_ncb, 1, 1);
                }
                if (ok2) ok2 = cwick_metal_batch_end(b2);
                if (!ok2) { if (b2) cwick_metal_batch_abort(b2); }
                else gpu_done = 1;
            }
        }
        if (!gpu_done) {
            cwick_pool_for((int64_t)n * K * F, &ba, q4_moe_batch_gu_range);
            cwick_pool_for((int64_t)n * K * E, &ba, q4_moe_batch_down_range);
        }

        for (int t = 0; t < n; t++) {
            float *ot = out + (size_t)t * E;
            for (int d = 0; d < E; d++) ot[d] = 0.0f;
            for (int k = 0; k < K; k++) {
                float w = wgt[(size_t)t * K + k];
                const float *yi = ba.y + (size_t)(t * K + k) * E;
                for (int d = 0; d < E; d++) ot[d] += w * yi[d];
            }
        }
        free(ba.xs); free(ba.ex); free(ba.y); free(ba.u); free(ba.g);
        if (mk) mk = q4_prof_mark(&qpf_moe_routed, mk);
    }

    /* shared expert: gate/up/down projections batched, gating token-serial */
    if (mk) mk = q4_prof_mark(&qpf_moe_comb, mk);
    float *sg = cwick_xmalloc(nb * SF * sizeof(float));
    float *su = cwick_xmalloc(nb * SF * sizeof(float));
    float *sy = cwick_xmalloc(nb * E * sizeof(float));
    if (q4_pf_gemm_on()) {
        q4_gemm_bf16(sg, n, E, SF, x, L->shared_gate.w);
        q4_gemm_bf16(su, n, E, SF, x, L->shared_up.w);
    } else {
        cwick_gemv_bf16_item *si = cwick_xmalloc(nb * 2 * sizeof(*si));
        for (int t = 0; t < n; t++) {
            si[t * 2 + 0].out = sg + (size_t)t * SF;
            si[t * 2 + 0].in = x + (size_t)t * E;
            si[t * 2 + 0].w_bf16 = L->shared_gate.w;
            si[t * 2 + 0].k = E; si[t * 2 + 0].cols = SF;
            si[t * 2 + 1].out = su + (size_t)t * SF;
            si[t * 2 + 1].in = x + (size_t)t * E;
            si[t * 2 + 1].w_bf16 = L->shared_up.w;
            si[t * 2 + 1].k = E; si[t * 2 + 1].cols = SF;
        }
        cwick_gemv_bf16_group(si, n * 2);
        free(si);
    }
    for (int t = 0; t < n; t++)
        for (int f = 0; f < SF; f++)
            sg[(size_t)t * SF + f] = silu(sg[(size_t)t * SF + f]) * su[(size_t)t * SF + f];
    if (q4_pf_gemm_on()) {
        q4_gemm_bf16(sy, n, SF, E, sg, L->shared_down.w);
    } else {
        cwick_gemv_bf16_item *di = cwick_xmalloc(nb * sizeof(*di));
        for (int t = 0; t < n; t++) {
            di[t].out = sy + (size_t)t * E;
            di[t].in = sg + (size_t)t * SF;
            di[t].w_bf16 = L->shared_down.w;
            di[t].k = SF; di[t].cols = E;
        }
        cwick_gemv_bf16_group(di, n);
        free(di);
    }
    for (int t = 0; t < n; t++) {
        const float *xt = x + (size_t)t * E;
        float gs = 0.0f;
        for (int d = 0; d < E; d++) gs += xt[d] * L->shared_gate_w.v[d];
        gs = sigmoid(gs);
        float *ot = out + (size_t)t * E;
        const float *st = sy + (size_t)t * E;
        for (int d = 0; d < E; d++) ot[d] += gs * st[d];
    }

    free(logits); free(sel); free(wgt); free(sg); free(su); free(sy);
    if (mk) q4_prof_mark(&qpf_moe_sh, mk);
    /* Golden vector for the numeric A/B: the routed+shared output of the first
     * token of the first layer is the only dump whose inputs are identical
     * across MoE paths, so it is the one worth writing. Later layers inherit
     * whatever the path did to its input and say nothing about the leaf. */
    {
        static int dumped = 0;
        if (!dumped && n > 0) { q4_dbg_dump_moe(out, E); dumped = 1; }
    }
}

static int q4_model_forward_prefill_layer(q4_model *m, const int32_t *ids, int n,
                                          int64_t pos,
                                          const q4_embedding_span *spans,
                                          int n_spans,
                                          float *logits, cwick_error *err) {
    if (n > Q4_CHUNK) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT, "Qwen4 layer prefill chunk too large");
        return -1;
    }
    const q4_config *c = &m->cfg;
    const int D = c->dim, HC = c->hc_count, HD = D * HC, RANK = c->hc_lowrank;
    float *R = m->R, *xn = m->xn, *mixed = m->mixed, *blk = m->blk, *inj = m->inj;
    float *lo = m->scratch_a, *gate = m->scratch_b, *tmp = m->scratch_c;

    for (int t = 0; t < n; t++) {
        int id = ids[t];
        if (id < 0 || id >= c->vocab) {
            cwick_error_set(err, CWICK_ERR_CONTRACT, "Qwen4 token id %d out of range", id);
            return -1;
        }
        /* A media span replaces this token's embedding with the vision row,
         * replicated across the HC streams -- same rule as the token-major
         * path, so the numerals are identical either way. */
        const float *emb = NULL;
        for (int s = 0; s < n_spans; s++) {
            int at = t - spans[s].token_start;
            if (at >= 0 && at < spans[s].token_count) {
                emb = spans[s].rows + (size_t)at * D;
                break;
            }
        }
        if (emb) {
            for (int s = 0; s < HC; s++)
                memcpy(R + (size_t)t * HD + (size_t)s * D, emb,
                       (size_t)D * sizeof(float));
            continue;
        }
        const uint16_t *row = m->embed.w + (size_t)id * D;
        for (int j = 0; j < D; j++) {
            float v = cwick_bf16_to_f32(row[j]);
            for (int s = 0; s < HC; s++)
                R[(size_t)t * HD + (size_t)s * D + j] = v;
        }
    }
    uint64_t pfmark = q4_prof_on() ? cwick_prof_ns() : 0;
    for (int l = 0; l < c->n_layers; l++) {
        q4_layer *L = &m->layers[l];
        if (L->has_ple) {
            for (int t = 0; t < n; t++)
                ple_layer(m, L, l, ids[t], R + (size_t)t * HD);
            pfmark = q4_prof_mark(&qpf_ple, pfmark);
        }
        hc_mix_batch(m, &L->hc_attn_norm, &L->hc_attn_down, &L->hc_attn_up,
                     &L->hc_attn_inj, n, R, mixed, inj, xn, lo, gate, tmp);
        pfmark = q4_prof_mark(&qpf_hc_attn, pfmark);
        if (L->is_linear)
            linear_attn_batch(m, L, l, mixed, blk, pos, n);
        else
            full_attn_batch(m, L, l, mixed, blk, pos, n);
        pfmark = q4_prof_mark(&qpf_mixer, pfmark);
        {
            q4_pf_combine_batch_arg ca = { R, blk, inj, D, HC };
            cwick_pool_for(n, &ca, q4_pf_combine_batch_range);
        }
        pfmark = q4_prof_mark(&qpf_combine, pfmark);
        hc_mix_batch(m, &L->hc_ffn_norm, &L->hc_ffn_down, &L->hc_ffn_up,
                     &L->hc_ffn_inj, n, R, mixed, inj, xn, lo, gate, tmp);
        pfmark = q4_prof_mark(&qpf_ffn_mix, pfmark);
        moe_layer_batch(m, L, mixed, blk, n);
        pfmark = q4_prof_mark(&qpf_moe, pfmark);
        {
            q4_pf_combine_batch_arg ca = { R, blk, inj, D, HC };
            cwick_pool_for(n, &ca, q4_pf_combine_batch_range);
        }
    }
    /* Only the last token's logits are consumed by the caller. */
    {
        uint64_t head_mark = q4_prof_on() ? cwick_prof_ns() : 0;
        const float *Rt = R + (size_t)(n - 1) * HD;
        grouped_rms(xn, Rt, m->final_norm.v, HC, D, c->rms_eps);
        cwick_gemv_bf16(lo, HD, RANK, xn, m->out_hc_down.w);
        for (int r = 0; r < RANK; r++) lo[r] = silu(lo[r] / (float)HC);
        cwick_gemv_bf16(gate, RANK, HD, lo, m->out_hc_up.w);
        for (int d = 0; d < D; d++) {
            double acc = 0.0;
            for (int s = 0; s < HC; s++) {
                int j = s * D + d;
                acc += (double)sigmoid(gate[j]) * xn[j];
            }
            mixed[d] = (float)(acc / HC);
        }
        cwick_gemv_bf16(logits, D, c->vocab, mixed, m->head.w);
        q4_prof_mark(&qpf_head, head_mark);
    }
    if (q4_prof_on()) __sync_fetch_and_add(&qpf_tokens, n);
    return 0;
}

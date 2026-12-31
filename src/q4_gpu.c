// q4_gpu.c — Qwen4's decode step as ONE Metal command buffer.
//
// Why this exists. A Qwen4 decode step costs about 62 ms on the CPU pool, and
// 5.17 GiB of the checkpoint has to cross the bus for every token. The pool
// reads at 85 GB/s effective against a 124 GB/s ceiling, so the step cannot get
// much below 42 ms there -- 24 tok/s -- no matter how the work is scheduled.
// The GPU reads at 285-329 GB/s, which puts the same bytes at 17-18 ms; the
// single-command-buffer step below measures 34.34-34.97 tok/s on that path.
//
// The GPU was already reachable: metal_objc.m has an FP8 expert batch and a
// BF16 projection batch, both of which put several dispatches in one command
// buffer. Measured here, those paths *lose* to the pool, and the reason is not
// the kernels -- it is the round trip. One commit+wait measures ~84 us on this
// machine, the hyper-connection mixers alone are 80 of them per token, and the
// expert batches add two per layer. At 40 layers the bill is 8-15 ms of pure
// latency, so a step built out of per-layer command buffers tops out near the
// CPU it was supposed to replace.
//
// So the whole step -- 40 layers, both attention kinds, the MoE, the output
// mixer and the vocabulary head -- is encoded into a *single* command buffer
// with a *serial* encoder: one commit, one wait, one 84 us. The intermediate
// activations never leave device memory; the only crossing is the logits
// vector at the end.
//
// That constraint has one hard consequence. The router's top-8 chooses which
// expert weights the next dispatch reads, so if the *host* computes it the
// command buffer has to be split at every layer. It therefore runs on the GPU
// (q4_router_topk) and publishes ids into a device buffer that the expert
// kernels index. Of the 40 layers exactly one needs the host mid-step: the PLE
// layer hashes the token history, which is host state and not a tensor, so the
// step is cut there and that layer's n-gram gather is left to the CPU.
//
// Gates:
//   CWICK_Q4_GPU_STEP=0   fall back to the CPU pool (the GPU step is the default)
//   CWICK_Q4_GPU_CHECK=1  run both paths and compare the readout
//   CWICK_Q4_GPU_TIME=1   print the command buffer's GPU time per step

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "cwick.h"
#include "log.h"
#include "util.h"
#include "q4.h"
#include "q4_gpu.h"
#include "q35_gpu.h"

/* The Qwen3.5 single-buffer runtime's primitives. They live in q35_gpu.m/.c
 * and are buffer-and-offset shaped, which is what lets Qwen4's schedule drive
 * them: the same kernel reads Qwen4's arena slice as it reads Qwen3.5's. */
int      q35m_init(void);
uint64_t q35m_max_buffer(void);
void    *q35m_alloc(size_t bytes, int shared, void **host);
int      q35m_resolve(const void *p, size_t len, void **buf, size_t *off);
int      q35m_begin(void);
int      q35m_flush(void);
/* Submit without waiting. The step uses this at its split boundaries so the
 * next group's encoding runs while the previous group is still executing; only
 * a consumer that reads the result on the host needs the blocking form. */
int      q35m_flush_async(void);
int      q35m_barrier(void);
int      q35m_sync(void);
void     q35m_abort(void);
int q35m_gemv(void *W, size_t woff, uint32_t k, uint32_t cols,
              void *X, size_t xoff, void *O, size_t ooff);
int q35m_embed(void *E, size_t eoff, void *X, size_t xoff, uint32_t dim,
               uint32_t tok);
int q35m_conv_silu(void *Mix, size_t moff, void *Conv, size_t coff,
                   void *St, size_t soff, void *Stp, size_t stpoff, void *Y,
                   size_t yoff, uint32_t qkv, uint32_t taps);
/* q35m_gdn is deliberately *not* declared here: Qwen4's recurrence differs in
 * the output gate (sigmoid, not SiLU) and in the norm (a plain multiplier, not
 * RMSNorm), so it has its own kernel (q4_gdn) rather than the shared one. */
int q35m_gdn_gates(void *A, size_t aoff, void *B, size_t boff, void *Alog,
                   size_t logoff, void *Dtb, size_t dtoff, void *Decay,
                   size_t decoff, void *Beta, size_t betoff, uint32_t nh);
int q35m_qk(void *Qsrc, size_t qso, void *Ksrc, size_t kso, void *Qout,
            size_t qoo, void *Krow, size_t kro, void *Qnw, size_t qno,
            void *Knw, size_t kno, void *Cos, size_t co, void *Sin, size_t so,
            uint32_t nq, uint32_t nkv, uint32_t hd, uint32_t rotary, float eps);
int q35m_kv_store(void *Src, size_t so, void *Dst, size_t doff, uint32_t n);
int q35m_scores(void *Q, size_t qo, void *Kc, size_t ko, void *S, size_t so,
                uint32_t heads, uint32_t hd, uint32_t kv, uint32_t keys,
                uint32_t group, float scale);
int q35m_softmax(void *S, size_t so, uint32_t heads, uint32_t keys);
int q35m_av(void *S, size_t so, void *Vc, size_t vo, void *Part, size_t po,
            uint32_t heads, uint32_t hd, uint32_t kv, uint32_t keys,
            uint32_t group, uint32_t chunk, uint32_t nchunks);
int q35m_av_combine(void *Part, size_t po, void *O, size_t oo,
                    uint32_t nchunks, uint32_t heads, uint32_t hd);
int q35m_attn_gate(void *O, size_t oo, void *Qg, size_t qo,
                   uint32_t nh, uint32_t hd);
int q35m_silu_mul(void *G, size_t go, void *U, size_t uo, uint32_t n);

/* ------------------------------------------------------------------ */
/* the encoder bridges (q4_gpu.m)                                      */
/* ------------------------------------------------------------------ */
int q4m_up(void);
int q4m_init(void);
int q4m_moe_gemv(void *w, size_t woff, void *sc, size_t scoff,
                 void *ids, size_t idoff, void *x, size_t xoff,
                 void *out, size_t ooff, void *woffs, size_t wfoff,
                 void *soffs, size_t sfoff, uint32_t k, uint32_t cols,
                 uint32_t srows, uint32_t ncb, uint32_t slots,
                 uint32_t xstride);
int q4m_router_topk(void *logits, size_t loff, void *ids, size_t ioff,
                    void *wts, size_t woff, void *selmap, size_t soff,
                    uint32_t ne, uint32_t topk);
int q4m_hc_rms(void *x, size_t xoff, void *w, size_t woff, void *out,
               size_t ooff, uint32_t n, uint32_t wstride, float eps,
               uint32_t rows);
int q4m_hc_gate(void *gate, size_t goff, void *xn, size_t xoff, void *mixed,
                size_t moff, uint32_t e, uint32_t hc);
int q4m_hc_inj(void *tmp, size_t toff, void *inj, size_t ioff, uint32_t hc);
int q4m_hc_combine(void *R, size_t roff, void *out, size_t ooff, void *inj,
                   size_t ioff, uint32_t e, uint32_t hc);
int q4m_silu_scale(void *v, size_t off, uint32_t n, uint32_t divisor);
int q4m_gdn(void *S, size_t soff, void *qkv, size_t qoff, void *z, size_t zoff,
            void *nw, size_t nwoff, void *decay, size_t decoff, void *beta,
            size_t betoff, void *out, size_t ooff, uint32_t hk, uint32_t hv,
            uint32_t key_dim, uint32_t val_dim, uint32_t group, float eps);
int q4m_l2norm(void *y, size_t off, uint32_t qheads, float eps, float qscale,
               uint32_t heads);
int q4m_moe_combine(void *y, size_t yoff, void *wts, size_t woff, void *shy,
                    size_t shoff, void *sg, size_t sgoff, void *out,
                    size_t ooff, uint32_t dim, uint32_t topk);
int q4m_dot(void *x, size_t xoff, void *v, size_t voff, void *out,
            size_t ooff, uint32_t n);
int q4m_gemv_multi(void *out, size_t ooff, void *x, size_t xoff,
                   void *w0, size_t w0o, uint32_t c0, size_t o0,
                   void *w1, size_t w1o, uint32_t c1, size_t o1,
                   void *w2, size_t w2o, uint32_t c2, size_t o2,
                   void *w3, size_t w3o, uint32_t c3, size_t o3,
                   uint32_t k, uint32_t actmask, float divisor);
int q4m_gemv2_gu(void *w0, size_t w0o, void *w1, size_t w1o,
                 void *x, size_t xoff, void *out, size_t ooff,
                 void *shin, size_t shino, void *shgw, size_t shgwo,
                 void *sgout, size_t sgo, uint32_t k, uint32_t cols,
                 uint32_t e);
int q4m_moe_gemv_gu(void *w, size_t woff, void *sc, size_t scoff,
                    void *ids, size_t idoff, void *x, size_t xoff,
                    void *out, size_t ooff,
                    void *wog, size_t wogoff, void *sog, size_t sogoff,
                    void *wou, size_t wouoff, void *sou, size_t souoff,
                    uint32_t k, uint32_t cols, uint32_t srows,
                    uint32_t ncb, uint32_t slots);
int q4m_hc_combine_rms(void *R, size_t roff, void *out, size_t ooff,
                       void *blk, size_t boff, void *inj, size_t ioff,
                       void *w, size_t woff, uint32_t e, uint32_t hc,
                       uint32_t wstride, float eps);
int q4m_hc_gate_inj(void *gate, size_t goff, void *xn, size_t xoff,
                    void *mixed, size_t moff, void *tmp, size_t toff,
                    void *inj, size_t ioff, uint32_t e, uint32_t hc);
int q4m_hc_up_gate_inj(void *w, size_t woff, void *x, size_t xoff,
                       void *xn, size_t xnoff, void *tmp, size_t tmpoff,
                       void *mixed, size_t moff, void *inj, size_t ioff,
                       uint32_t k, uint32_t e, uint32_t hc);
int q4m_gdn_fused(void *S, size_t soff, void *qkv, size_t qoff, void *z,
                  size_t zoff, void *nw, size_t nwoff, void *ga, size_t gaoff,
                  void *gb, size_t gboff, void *alog, size_t alooff, void *dtb,
                  size_t dtboff, void *out, size_t ooff,
                  uint32_t hk, uint32_t hv, uint32_t key_dim, uint32_t val_dim,
                  uint32_t group, float eps);
int q4m_moe_shared_combine(void *shg, size_t shgoff, void *shd, size_t shdoff,
                           void *mixed, size_t moff, void *shgw, size_t shgwoff,
                           void *y, size_t yoff, void *wts, size_t wtoff,
                           void *out, size_t ooff, uint32_t sf, uint32_t e,
                           uint32_t topk);
int q4m_conv_l2(void *mix, size_t moff, void *convT, size_t coff,
                void *st, size_t soff, void *stp, size_t stpoff,
                void *y, size_t yoff, uint32_t qkv, uint32_t taps,
                uint32_t nheads, uint32_t qheads, float eps, float qscale);
int q4m_attn_combine_gate(void *part, size_t po, void *o, size_t oo,
                          void *qg, size_t qo, uint32_t nchunks,
                          uint32_t heads, uint32_t hd);
int q4m_head_gemv16(void *w, size_t woff, void *x, size_t xoff, void *out,
                    size_t ooff, uint32_t k, uint32_t cols, uint32_t lead);
int q4m_attn_scores_gqa(void *q, size_t qo, void *kc, size_t ko,
                        void *s, size_t so, void *sel, size_t seloff,
                        uint32_t heads, uint32_t hd,
                        uint32_t kv, uint32_t keys, uint32_t group,
                        float scale, uint32_t idx);
int q4m_attn_av_gqa(void *s, size_t so, void *vc, size_t vo,
                    void *part, size_t po, void *sel, size_t seloff,
                    uint32_t heads, uint32_t hd,
                    uint32_t kv, uint32_t keys, uint32_t group,
                    uint32_t chunk, uint32_t nchunks, uint32_t idx);
int q4m_attn_flash_short(void *q, size_t qo, void *kc, size_t ko,
                         void *vc, size_t vo, void *qg, size_t qgo,
                         void *o, size_t oo, uint32_t heads, uint32_t hd,
                         uint32_t kv, uint32_t keys, uint32_t group,
                         float scale);
int q4m_qsa_qkn(void *qkraw, size_t qkoff, void *qout, size_t qooff,
                void *qnw, size_t qnoff, void *kc, size_t kcoff,
                void *cos, size_t co, void *sin, size_t so,
                uint32_t nq, uint32_t hd, uint32_t rotary, float eps);
int q4m_qsa_blockkey(void *raw, size_t rawoff, void *blk, size_t blkoff,
                     void *knw, size_t knoff, void *cos, size_t co,
                     void *sin, size_t so, uint32_t hd, uint32_t rotary,
                     uint32_t comp, float eps);
int q4m_qsa_scores(void *qidx, size_t qioff, void *blk, size_t blkoff,
                   void *scores, size_t soff, uint32_t nh, uint32_t hd,
                   uint32_t nblk, float scale);
int q4m_qsa_topk(void *scores, size_t soff, void *sel, size_t seloff,
                 uint32_t nblk, uint32_t k, uint32_t bs, uint32_t tail,
                 uint32_t limit);
int q4m_qsa_gather(void *sel, size_t seloff, void *kc, size_t kcoff,
                   void *vc, size_t vcoff, void *kbuf, size_t kboff,
                   void *vbuf, size_t vboff, uint32_t count, uint32_t kvdim);
int q4m_ple_gate(void *keyn, size_t koff, void *query, size_t qoff, void *val,
                 size_t voff, void *gated, size_t goff, uint32_t dim,
                 uint32_t hc);
int q4m_ple_conv(void *normed, size_t noff, void *cw, size_t coff, void *hist,
                 size_t hoff, void *gated, size_t goff, void *R, size_t roff,
                 uint32_t hd, uint32_t conv, uint32_t dil, uint32_t hrows);
int q4m_hc_down_silu(void *wd, size_t wdo, void *wi, size_t wio,
                     void *x, size_t xoff, void *lo, size_t looff,
                     void *tmp, size_t tmpoff, uint32_t rank, uint32_t hc,
                     uint32_t k);
int q4m_moe_shared_combine2(void *shg, size_t shgoff, void *shd, size_t shdoff,
                            void *mixed, size_t moff, void *shgw, size_t shgwoff,
                            void *out, size_t ooff, void *dw, size_t dwoff,
                            void *ds, size_t dsoff, void *ids, size_t idoff,
                            void *eg, size_t egoff, void *wod, size_t wodo,
                            void *sod, size_t sodo, void *wts, size_t wtoff,
                            uint32_t sf, uint32_t e, uint32_t topk,
                            uint32_t f, uint32_t ncb);

/* ------------------------------------------------------------------ */
/* gate                                                                */
/* ------------------------------------------------------------------ */
static int on_off_env(const char *name, int dflt) {
    const char *v = getenv(name);
    if (!v || !*v) return dflt;
    return !(*v == '0' || *v == 'o' || *v == 'O' || *v == 'f' || *v == 'F');
}
/* On by default: this is the decode path, not an experiment. Leaving it off
 * drops the whole step back to the CPU pool, which measures 164 ms/step
 * (6.1 tok/s) against 21 tok/s here -- a deployed server that never sets the
 * variable is the difference between the two, and that is exactly what
 * happened. CWICK_Q4_GPU_STEP=0 remains the way to get the CPU path back for
 * a side-by-side. */
int q4_gpu_step_available(void) { return on_off_env("CWICK_Q4_GPU_STEP", 1); }
/* The acceptance probe: print the GPU readout's top few logits so a
 * side-by-side run with CWICK_Q4_GPU_STEP=0 can be diffed without a second
 * copy of the model in memory. */
static int q4g_trace(void) { return on_off_env("CWICK_Q4_GPU_TRACE", 0); }

/* Fused dispatches are the default (they keep the same per-row arithmetic
 * and cut ~590 launches per step). Any diagnostic that reads an intermediate
 * buffer between the stages they merge switches back to the separate path, so
 * every existing A/B keeps working unchanged. CWICK_Q4_GPU_FUSE=0 forces it. */
static int q4g_fuse_on(void) {
    static int v = -1;
    if (v < 0) {
        v = on_off_env("CWICK_Q4_GPU_FUSE", 1);
        static const char *const dbg[] = {
            "CWICK_Q4_GPU_DUMP_STAGE", "CWICK_Q4_GPU_DUMP",
            "CWICK_Q4_GPU_MIXTRACE", "CWICK_Q4_GPU_NORMTRACE",
            "CWICK_Q4_GPU_STAGE", "CWICK_Q4_GPU_LAYERTRACE",
            "CWICK_Q4_GPU_ROUTERCHECK", "CWICK_Q4_GPU_MOECHECK",
            "CWICK_Q4_GPU_KCHECK", "CWICK_Q4_GPU_HCCPU",
            "CWICK_Q4_GPU_WONLY", "CWICK_Q4_GPU_WCHECK",
            "CWICK_Q4_GPU_PROJPROBE", "CWICK_Q4_GPU_CSTPROBE",
            "CWICK_Q4_GPU_STATE", "CWICK_Q4_STATE_TRACE",
        };
        for (size_t i = 0; v && i < sizeof(dbg) / sizeof(dbg[0]); i++)
            if (getenv(dbg[i])) v = 0;
    }
    return v;
}

/* Defined below; used by the encoding helpers. */
static int  g_sd_on = -1;
static void q4g_sdump(const char *tag, const float *p, int n);
/* Which layer the encoder is on. Only diagnostics read it: the per-dispatch
 * dumps are keyed by call order, and "call order" is exactly what a layer with
 * an extra or missing dispatch breaks. */
static int  g_cur_layer = -1;
static int g_last_ok;
int q4_gpu_last_ok(void) { return g_last_ok; }

/* Sum of one layer's widened norm vector, for bisecting a corruption of the
 * host-side weights: the value is fixed at load, so any change is a bug and
 * the point where it changes is the bug's address. */
static void q4g_normcheck(const q4_model *m, const char *tag, int upto) {
    (void)upto;
    /* Two gates: MIXTRACE (which flushes around every checkpoint) and
     * NORMTRACE, which is the one to reach for when the bug only appears
     * without those flushes. This check only reads host memory -- the norm
     * tensors are not touched by the GPU -- so it can run inline, mid-encode,
     * without changing the schedule it is measuring. */
    if (!getenv("CWICK_Q4_GPU_MIXTRACE") && !getenv("CWICK_Q4_GPU_NORMTRACE"))
        return;
    /* Every layer, not just the two this started on: the failure mode is a
     * tensor losing its contents between two dispatches, and which tensor that
     * is moves as soon as the first one is fixed. Only the anomalies print. */
    int bad = -1, nbad = 0;
    int n = m->layers[0].hc_attn_norm.n;
    for (int l = 0; l < m->cfg.n_layers; l++) {
        const float *a = m->layers[l].hc_attn_norm.v;
        const float *f = m->layers[l].hc_ffn_norm.v;
        double sa = 0.0, sf = 0.0;
        for (int i = 0; i < n; i++) { sa += a[i]; sf += f[i]; }
        if (sa == 0.0 || sf == 0.0) {
            if (bad < 0) bad = l;
            nbad++;
        }
    }
    if (nbad) {
        const float *a = m->layers[bad].hc_attn_norm.v;
        double sa = 0.0;
        for (int i = 0; i < n; i++) sa += a[i];
        fprintf(stderr, "q4g: normcheck %-14s WIPED %d layers, first L%d "
                        "(an %.6f fn %.6f)\n", tag, nbad, bad, sa,
                (double)m->layers[bad].hc_ffn_norm.v[0]);
    } else {
        fprintf(stderr, "q4g: normcheck %-14s ok\n", tag);
    }
    fflush(stderr);
}

/* ------------------------------------------------------------------ */
/* bound state                                                         */
/* ------------------------------------------------------------------ */
typedef struct { void *b; size_t o; const void *host; size_t bytes; } gb;

/* Small bound tensors are copies in their own Metal buffers (q35m_bind_copy),
 * and a copy that leaves the residency set reads back as zeros. Keep their
 * host sources so the step can re-write them before use. Large weights stay
 * zero-copy views and are never refreshed. */
static gb *g_small[2048];
static int g_nsmall;

typedef struct {
    gb hc_an, hc_ad, hc_au, hc_ai;      /* attention-stream mixer */
    gb hc_fn, hc_fd, hc_fu, hc_fi;      /* ffn-stream mixer */
    gb lqkv, lz, la, lb, lo;            /* GDN projections */
    gb lconv, lalog, ldt, lnorm;
    gb ssm, cst;                        /* GDN state */
    gb aq, ak, av, ao, aqn, akn;        /* full attention */
    gb akqk;                            /* QSA indexer projection */
    gb kc, vc, ic, ibc;                 /* KV + indexer raw/block caches */
    gb router, shg, shu, shd, shgw;     /* MoE dense parts */
    gb guw, gus, dw, ds;                /* expert windows (weights, scales) */
    gb wog, sou;                        /* per-expert byte offsets: gate */
    gb wou, sou2;                       /* ... up */
    gb wod, sod;                        /* ... down */
    gb pk, pv, pconv, phist;            /* PLE projections, conv, history */
    int ok;
} q4g_layer;

typedef struct {
    int ready;
    q4_model *m;
    const q4_config *c;

    void *arena;
    float *host;
    size_t a_top;                       /* floats used */
    size_t a_cap;

    /* arena offsets, in floats */
    size_t o_R, o_xn, o_mixed, o_blk, o_lo, o_gate, o_inj, o_tmp;
    size_t o_mixbase, o_outmix;   /* per-layer mix slots, final mixer */
    size_t o_qkv, o_conv, o_z, o_ga, o_gb, o_decay, o_beta, o_o;
    size_t o_qg, o_q, o_kraw, o_v, o_scores, o_part;
    size_t o_rlog, o_eg, o_eu, o_ey, o_shg, o_shu, o_shy, o_sgate, o_ple_key, o_ple_keyn, o_ple_query, o_ple_val, o_ple_gated, o_ple_normed;
    size_t o_logits;
    size_t o_idxqk, o_qidx, o_qsas, o_qsasel, o_qsak, o_qsav;
    size_t off_ple_kn, off_ple_qn, off_ple_cn;
    size_t off_idxqn, off_idxkn;

    void *buf_ids, *buf_wts, *buf_selmap;
    void *buf_xn;                       /* CPU-computed RMS output, shared */
    float *host_xn;
    void *buf_ple_emb;                  /* host-gathered n-gram embedding rows */
    float *host_ple_emb;
    void *buf_normall;                  /* all layer/final norms in one resident buffer */
    float *host_normall;
    size_t off_final_norm;
    int32_t *ids_host;
    float *wts_host;

    gb embed, head, final_norm, ohc_down, ohc_up, rope_cos, rope_sin;
    size_t rope_half;                    /* floats per position */

    q4g_layer *lay;
    int n_lay;
    uint64_t steps, gpu_ns;
    const q4_model *dbg_m;  /* for the host-side debug recomputes */
    int cur;                /* layer being encoded */
} q4g_state;

static q4g_state G;

/* Weights: zero-copy when they are big, by value when they are small. See
 * q35m_bind_copy -- the 32 KiB tensors lose their pages under a no-copy view,
 * and a norm that reads as zeros turns a layer into a no-op. */
static int q4g_bind(const void *p, size_t bytes, gb *out, const char *what) {
    if (!p || !bytes) {
        CWICK_INFO("q4gpu", "%s: nothing to bind", what);
        return 0;
    }
    /* Print before the call, not after: a bind that takes the process down
     * never reaches a line after it, so the last name here is the culprit. */
    if (getenv("CWICK_Q4_GPU_BINDTRACE"))
        fprintf(stderr, "q4g: bind %s p=%p bytes=%zu\n", what, p, bytes);
    if (!q35m_bind_copy(p, bytes, &out->b, &out->o)) {
        CWICK_INFO("q4gpu", "%s: Metal refused a view of %zu bytes",
                   what, bytes);
        return 0;
    }
    out->host = p;
    out->bytes = bytes;
    if (bytes <= (64u << 10) && g_nsmall < (int)(sizeof(g_small) / sizeof(g_small[0])))
        g_small[g_nsmall++] = out;
    return 1;
}

/* Re-write every small weight buffer from its host tensor. Called at the top
 * of a decode step when CWICK_Q4_GPU_WEIGHTREFRESH is set; the A/B tells us
 * whether a lost GPU view, rather than arithmetic, is what breaks the page. */
static void q4g_refresh_small(void) {
    for (int i = 0; i < g_nsmall; i++) {
        gb *g = g_small[i];
        if (g->host && g->b)
            q35m_buf_write(g->b, g->o, g->host, g->bytes);
    }
}
/* Recurrent state and caches: always a no-copy view, because the kernels write
 * them and the CPU reads the result. Every one of these is at least 128 KiB, so
 * the threshold above would not have copied them anyway; keeping the two paths
 * as two functions is what stops a future default from silently detaching a
 * state buffer from the host copy the CPU baseline and the prefix cache read. */
static int q4g_bind_state(const void *p, size_t bytes, gb *out, const char *what) {
    if (!p || !bytes) {
        CWICK_INFO("q4gpu", "%s: nothing to bind", what);
        return 0;
    }
    if (!q35m_resolve(p, bytes, &out->b, &out->o)) {
        CWICK_INFO("q4gpu", "%s: Metal refused a no-copy view of %zu bytes",
                   what, bytes);
        return 0;
    }
    return 1;
}
#define BIND_MAT(dst, mat, what) \
    q4g_bind((mat).w, (size_t)(mat).rows * (size_t)(mat).cols * 2u, &(dst), what)
#define BIND_VEC(dst, vec, what) \
    q4g_bind((vec).v, (size_t)(vec).n * sizeof(float), &(dst), what)

static size_t q4g_alloc(size_t n) {
    size_t o = G.a_top;
    G.a_top += (n + 63u) & ~(size_t)63u;   /* keep every slice 256B apart */
    return o;
}
#define BOFF(f) ((size_t)(f) * sizeof(float))

/* One buffer holding every per-expert byte offset, so the expert kernels never
 * have to assume how the checkpoint laid the shards out.
 *
 * All layers' tables live in one allocation, sliced by (layer, projection).
 * Six tables per layer would otherwise be six hundred small MTLBuffers, and a
 * command buffer has a resource budget it does not advertise -- see
 * q35m_resolve in q35_gpu.m for the measurement. */
static uint64_t *g_tab_host;
static void *g_tab_buf;
static size_t g_tab_stride;      /* uint64s per (layer, table) */

/* `unit` is the element size the kernel will add the offset to: the expert
 * kernels index the weight window as bytes (`uchar *`) and the scale window as
 * floats (`float *`), so a table for the scales has to hold a float count, not
 * a byte count. Storing bytes for both is what made the layer-0 gate max out
 * at 2e4 instead of O(10). */
static gb q4g_table(int layer, int which, const uint8_t *base,
                    const void *const *ptrs, int n, size_t unit) {
    gb r = { g_tab_buf, 0, NULL, 0 };
    uint64_t *v = g_tab_host + ((size_t)layer * 6u + (size_t)which) *
                               g_tab_stride;
    for (int i = 0; i < n; i++)
        v[i] = (uint64_t)(((const uint8_t *)ptrs[i] - base) / unit);
    r.o = (size_t)((const uint8_t *)v - (const uint8_t *)g_tab_host);
    return r;
}

/* ------------------------------------------------------------------ */
/* open                                                                */
/* ------------------------------------------------------------------ */
static int q4g_bind_layer(q4g_layer *B, q4_layer *L, const q4_config *c,
                          int l) {
    memset(B, 0, sizeof(*B));
    const int E = c->dim, HD = E * c->hc_count;

    if (!BIND_VEC(B->hc_an, L->hc_attn_norm, "hc_attn_norm") ||
        !BIND_MAT(B->hc_ad, L->hc_attn_down, "hc_attn_down") ||
        !BIND_MAT(B->hc_au, L->hc_attn_up, "hc_attn_up") ||
        !BIND_MAT(B->hc_ai, L->hc_attn_inj, "hc_attn_inj") ||
        !BIND_VEC(B->hc_fn, L->hc_ffn_norm, "hc_ffn_norm") ||
        !BIND_MAT(B->hc_fd, L->hc_ffn_down, "hc_ffn_down") ||
        !BIND_MAT(B->hc_fu, L->hc_ffn_up, "hc_ffn_up") ||
        !BIND_MAT(B->hc_fi, L->hc_ffn_inj, "hc_ffn_inj"))
        return 0;
    if (getenv("CWICK_Q4_GPU_BINDTRACE") && l < 4) {
        /* The binding can be right about which buffer a tensor lives in and
         * still hand the kernel the wrong bytes -- a window that starts at the
         * wrong page, or an offset in the wrong unit. A sum plus four samples
         * across the tensor is enough to catch a window that only covers its
         * first pages. */
        const float *hs = L->hc_attn_norm.v;
        const float *bs = (const float *)((const uint8_t *)q35m_contents(B->hc_an.b)
                                          + B->hc_an.o);
        int n = L->hc_attn_norm.n;
        double sh = 0.0, sb = 0.0;
        for (int i = 0; i < n; i++) { sh += hs[i]; sb += bs[i]; }
        fprintf(stderr, "q4g: bind L%d hc_an n %d buf %p off %zu  sum host "
                        "%.6f buf %.6f\n", l, n, B->hc_an.b, B->hc_an.o, sh, sb);
        fprintf(stderr, "q4g:   samples host %.6f %.6f %.6f %.6f | buf %.6f "
                        "%.6f %.6f %.6f\n",
                (double)hs[0], (double)hs[n / 4], (double)hs[n / 2],
                (double)hs[n - 1], (double)bs[0], (double)bs[n / 4],
                (double)bs[n / 2], (double)bs[n - 1]);
    }
    (void)HD;

    if (L->is_linear) {
        if (!BIND_MAT(B->lqkv, L->lin_qkv, "lin_qkv") ||
            !BIND_MAT(B->lz, L->lin_z, "lin_z") ||
            !BIND_MAT(B->la, L->lin_a, "lin_a") ||
            !BIND_MAT(B->lb, L->lin_b, "lin_b") ||
            !BIND_MAT(B->lo, L->lin_o, "lin_o") ||
            !BIND_VEC(B->lconv, L->lin_conv, "lin_conv") ||
            !BIND_VEC(B->lalog, L->lin_a_log, "lin_a_log") ||
            !BIND_VEC(B->ldt, L->lin_dt_bias, "lin_dt_bias") ||
            !BIND_VEC(B->lnorm, L->lin_norm, "lin_norm"))
            return 0;
    } else {
        if (!BIND_MAT(B->aq, L->attn_q, "attn_q") ||
            !BIND_MAT(B->ak, L->attn_k, "attn_k") ||
            !BIND_MAT(B->av, L->attn_v, "attn_v") ||
            !BIND_MAT(B->ao, L->attn_o, "attn_o") ||
            !BIND_VEC(B->aqn, L->attn_q_norm, "attn_q_norm") ||
            !BIND_VEC(B->akn, L->attn_k_norm, "attn_k_norm") ||
            !BIND_MAT(B->akqk, L->idx_qk, "idx_qk"))
            return 0;
    }

    if (!BIND_MAT(B->router, L->router, "router") ||
        !BIND_MAT(B->shg, L->shared_gate, "shared_gate") ||
        !BIND_MAT(B->shu, L->shared_up, "shared_up") ||
        !BIND_MAT(B->shd, L->shared_down, "shared_down") ||
        !BIND_VEC(B->shgw, L->shared_gate_w, "shared_gate_w"))
        return 0;

    /* The routed experts. Two windows cover the three projections: the first
     * spans every expert's gate and up, the second every expert's down. Both
     * were already computed by q4_bind_expert_windows for the grid.z probe. */
    const int ne = c->n_experts;
    if (!L->moe_win[0].wlen || !L->moe_win[2].wlen) {
        CWICK_INFO("q4gpu", "no expert window; the CPU keeps the MoE");
        return 0;
    }
    if (!q4g_bind(L->moe_win[0].w, L->moe_win[0].wlen, &B->guw, "exp gate/up w") ||
        !q4g_bind(L->moe_win[0].s, L->moe_win[0].slen, &B->gus, "exp gate/up s") ||
        !q4g_bind(L->moe_win[2].w, L->moe_win[2].wlen, &B->dw, "exp down w") ||
        !q4g_bind(L->moe_win[2].s, L->moe_win[2].slen, &B->ds, "exp down s"))
        return 0;

    const void *wp[Q4_MAX_EXPERTS], *up[Q4_MAX_EXPERTS], *dp[Q4_MAX_EXPERTS];
    const void *gs[Q4_MAX_EXPERTS], *us[Q4_MAX_EXPERTS], *dsx[Q4_MAX_EXPERTS];
    if (ne > Q4_MAX_EXPERTS) return 0;
    for (int e = 0; e < ne; e++) {
        wp[e] = L->experts[e].gate;
        up[e] = L->experts[e].up;
        dp[e] = L->experts[e].down;
        gs[e] = L->experts[e].gate_s;
        us[e] = L->experts[e].up_s;
        dsx[e] = L->experts[e].down_s;
    }
    B->wog = q4g_table(l, 0, L->moe_win[0].w, wp, ne, 1u);
    B->sou = q4g_table(l, 1, (const uint8_t *)L->moe_win[0].s, gs, ne, 4u);
    B->wou = q4g_table(l, 2, L->moe_win[0].w, up, ne, 1u);
    B->sou2 = q4g_table(l, 3, (const uint8_t *)L->moe_win[0].s, us, ne, 4u);
    B->wod = q4g_table(l, 4, L->moe_win[2].w, dp, ne, 1u);
    B->sod = q4g_table(l, 5, (const uint8_t *)L->moe_win[2].s, dsx, ne, 4u);
    if (L->has_ple) {
        if (!BIND_MAT(B->pk, L->ple_key, "ple_key") ||
            !BIND_MAT(B->pv, L->ple_value, "ple_value") ||
            !BIND_VEC(B->pconv, L->ple_conv, "ple_conv"))
            return 0;
        const size_t hist_bytes = (size_t)9 * (size_t)HD * sizeof(float);
        if (!q4g_bind_state(G.m->ple_hist, hist_bytes, &B->phist, "ple_hist"))
            return 0;
    }
    B->ok = 1;
    return 1;
}

static int q4_qsa_valid(const q4_config *c);

/* Kernel-level self-test for the QSA path: drives q4_qsa_qkn, blockkey,
 * scores, topk and gather on synthetic data and compares each against a scalar
 * reference written from the reference implementation's formulas. Run with
 * CWICK_Q4_QSA_CHECK=1; it overwrites one layer's index/KV state and block 0..7
 * raw rows, which the first prefill rewrites anyway. */
static void q4g_qsa_ref_rope(float *v, int rd, const float *cos,
                             const float *sin) {
    int half = rd / 2;
    for (int i = 0; i < half; i++) {
        float a = v[i], b = v[i + half];
        v[i] = a * cos[i] - b * sin[i];
        v[i + half] = a * sin[i] + b * cos[i];
    }
}

static void q4g_qsa_selftest(q4_model *m) {
    const q4_config *c = &m->cfg;
    int lf = -1;
    for (int l = 0; l < c->n_layers; l++)
        if (!c->is_linear[l]) { lf = l; break; }
    if (lf < 0 || !q4_qsa_valid(c)) {
        fprintf(stderr, "q4g: QSA selftest skipped (no full layer / shape)\n");
        return;
    }
    q4g_layer *B = &G.lay[lf];
    const int idim = c->index_head_dim, nh = c->index_heads;
    const int rd = c->rotary_dim, half = rd / 2;
    const float eps = c->rms_eps;
    float *qw = G.host_normall + G.off_idxqn + (size_t)lf * idim;
    float *kw = G.host_normall + G.off_idxkn + (size_t)lf * idim;
    int fails = 0;
    /* The test runs lazily at the first decode step, after prefill has built
     * the real state. Back up every row it overwrites and put them back so a
     * check run cannot change the generation it was attached to. */
    const int nblk_chk = 600, bs_chk = 4, tail_chk = 2;
    const int limit_chk = nblk_chk * bs_chk + tail_chk;
    const int kvdim_chk = c->n_kv_heads * c->head_dim;
    float *save_raw = (float *)malloc((size_t)(9) * (size_t)idim * sizeof(float));
    float *save_blk = (float *)malloc((size_t)2 * (size_t)idim * sizeof(float));
    float *save_k = (float *)malloc((size_t)limit_chk * (size_t)kvdim_chk * sizeof(float));
    float *save_v = (float *)malloc((size_t)limit_chk * (size_t)kvdim_chk * sizeof(float));
    if (!save_raw || !save_blk || !save_k || !save_v) {
        free(save_raw); free(save_blk); free(save_k); free(save_v);
        return;
    }
    for (int j = 0; j < 8; j++)
        memcpy(save_raw + (size_t)j * idim,
               m->idxcache[lf] + (size_t)j * idim, (size_t)idim * sizeof(float));
    memcpy(save_raw + (size_t)8 * idim,
           m->idxcache[lf] + (size_t)200 * idim, (size_t)idim * sizeof(float));
    memcpy(save_blk, m->idxblk[lf], (size_t)2 * (size_t)idim * sizeof(float));
    memcpy(save_k, m->kcache[lf], (size_t)limit_chk * (size_t)kvdim_chk * sizeof(float));
    memcpy(save_v, m->vcache[lf], (size_t)limit_chk * (size_t)kvdim_chk * sizeof(float));

    /* qkn at pos 200: random q/[raw key], norm+rope check and the verbatim
     * raw-key store. */
    const int qpos = 200;
    float qsrc[4 * 128], ksrc[128];
    for (int i = 0; i < nh * idim; i++)
        qsrc[i] = sinf(0.013f * (float)(i + 1)) * 1.7f;
    for (int i = 0; i < idim; i++)
        ksrc[i] = cosf(0.017f * (float)(i + 3)) * 0.9f;
    memcpy(G.host + G.o_idxqk, qsrc, sizeof(qsrc));
    memcpy(G.host + G.o_idxqk + nh * idim, ksrc, sizeof(ksrc));
    const size_t qn_off = BOFF((size_t)G.off_idxqn + (size_t)lf * idim);
    const size_t kn_off = BOFF((size_t)G.off_idxkn + (size_t)lf * idim);
    const size_t qrow = (size_t)qpos * (size_t)idim * sizeof(float);
    const size_t qroff = (size_t)qpos * G.rope_half * sizeof(float);
    if (!q35m_begin() ||
        !q4m_qsa_qkn(G.arena, BOFF(G.o_idxqk), G.arena, BOFF(G.o_qidx),
                     G.buf_normall, qn_off, B->ic.b, B->ic.o + qrow,
                     G.rope_cos.b, G.rope_cos.o + qroff, G.rope_sin.b,
                     G.rope_sin.o + qroff, (uint32_t)nh, (uint32_t)idim,
                     (uint32_t)rd, eps) || !q35m_flush()) {
        fprintf(stderr, "q4g: QSA selftest qkn dispatch failed\n");
        return;
    }
    double qerr = 0, kerr = 0;
    for (int h = 0; h < nh; h++) {
        float ref[128];
        for (int d = 0; d < idim; d++) ref[d] = qsrc[h * idim + d];
        double ss = 0;
        for (int d = 0; d < idim; d++) ss += (double)ref[d] * ref[d];
        float r = (float)(1.0 / sqrt(ss / idim + eps));
        for (int d = 0; d < idim; d++)
            ref[d] = ref[d] * r * (1.0f + qw[d]);
        q4g_qsa_ref_rope(ref, rd, m->rope_cos + (size_t)qpos * half,
                         m->rope_sin + (size_t)qpos * half);
        for (int d = 0; d < idim; d++) {
            double e = fabs((double)G.host[G.o_qidx + h * idim + d] - ref[d]);
            if (e > qerr) qerr = e;
        }
    }
    for (int d = 0; d < idim; d++)
        kerr = fmax(kerr, fabs((double)m->idxcache[lf][(size_t)qpos * idim + d] -
                               (double)ksrc[d]));
    if (qerr > 2e-5 || kerr > 0.0) {
        fprintf(stderr, "q4g: QSA selftest qkn FAIL qerr %.3g kerr %.3g\n",
                qerr, kerr);
        fails++;
    } else {
        fprintf(stderr, "q4g: QSA selftest qkn ok (qerr %.2g)\n", qerr);
    }

    /* Block keys: fill eight raw rows (two blocks), build block 0 and 1. */
    for (int p = 0; p < 8; p++)
        for (int d = 0; d < idim; d++)
            m->idxcache[lf][(size_t)p * idim + d] =
                sinf(0.031f * (float)(p * idim + d + 1)) * 1.1f;
    if (!q35m_begin()) return;
    for (int b = 0; b < 2; b++) {
        const size_t r0 = (size_t)(b * 4) * idim * sizeof(float);
        const size_t boff = (size_t)b * idim * sizeof(float);
        const size_t broff = (size_t)(b * 4) * G.rope_half * sizeof(float);
        if (!q4m_qsa_blockkey(B->ic.b, B->ic.o + r0, B->ibc.b, B->ibc.o + boff,
                              G.buf_normall, kn_off, G.rope_cos.b,
                              G.rope_cos.o + broff, G.rope_sin.b,
                              G.rope_sin.o + broff, (uint32_t)idim,
                              (uint32_t)rd, 4u, eps)) {
            fprintf(stderr, "q4g: QSA selftest blockkey dispatch failed\n");
            return;
        }
    }
    if (!q35m_flush()) return;
    double bkerr = 0;
    for (int b = 0; b < 2; b++) {
        float ref[128];
        for (int d = 0; d < idim; d++) {
            double s = 0;
            for (int j = 0; j < 4; j++)
                s += m->idxcache[lf][(size_t)(b * 4 + j) * idim + d];
            ref[d] = (float)(s / 4.0);
        }
        double ss = 0;
        for (int d = 0; d < idim; d++) ss += (double)ref[d] * ref[d];
        float r = (float)(1.0 / sqrt(ss / idim + eps));
        for (int d = 0; d < idim; d++) ref[d] = ref[d] * r * (1.0f + kw[d]);
        q4g_qsa_ref_rope(ref, rd, m->rope_cos + (size_t)(b * 4) * half,
                         m->rope_sin + (size_t)(b * 4) * half);
        for (int d = 0; d < idim; d++)
            bkerr = fmax(bkerr, fabs((double)m->idxblk[lf][(size_t)b * idim + d] -
                                     (double)ref[d]));
    }
    if (bkerr > 2e-5) {
        fprintf(stderr, "q4g: QSA selftest blockkey FAIL %.3g\n", bkerr);
        fails++;
    } else {
        fprintf(stderr, "q4g: QSA selftest blockkey ok (err %.2g)\n", bkerr);
    }

    /* Scores over the two blocks with the qidx from the qkn test. */
    if (!q35m_begin() ||
        !q4m_qsa_scores(G.arena, BOFF(G.o_qidx), B->ibc.b, B->ibc.o,
                        G.arena, BOFF(G.o_qsas), (uint32_t)nh, (uint32_t)idim,
                        2u, 1.0f / sqrtf((float)idim)) || !q35m_flush()) {
        fprintf(stderr, "q4g: QSA selftest scores dispatch failed\n");
        return;
    }
    double scerr = 0;
    for (int b = 0; b < 2; b++) {
        double tot = 0;
        for (int h = 0; h < nh; h++) {
            double dot = 0;
            for (int d = 0; d < idim; d++)
                dot += (double)G.host[G.o_qidx + h * idim + d] *
                       (double)m->idxblk[lf][(size_t)b * idim + d];
            if (dot > 0) tot += dot;
        }
        tot /= sqrt((double)idim);
        scerr = fmax(scerr, fabs((double)G.host[G.o_qsas + b] - tot));
    }
    if (scerr > 1e-4) {
        fprintf(stderr, "q4g: QSA selftest scores FAIL %.3g\n", scerr);
        fails++;
    } else {
        fprintf(stderr, "q4g: QSA selftest scores ok (err %.2g)\n", scerr);
    }

    /* Top-k over 600 synthetic scores (duplicates included). */
    const int nblk = 600, kblk = 512, bs = 4, tail = 2;
    const int limit = nblk * bs + tail;
    float *hs = G.host + G.o_qsas;
    int *sel = (int *)(G.host + G.o_qsasel);
    for (int i = 0; i < nblk; i++) hs[i] = (float)((i * 37 + 11) % 613) / 10.0f;
    float sorted[600];
    memcpy(sorted, hs, sizeof(sorted));
    for (int i = 1; i < nblk; i++)
        for (int j = i; j > 0 && sorted[j] > sorted[j - 1]; j--) {
            float t = sorted[j];
            sorted[j] = sorted[j - 1];
            sorted[j - 1] = t;
        }
    const float T = sorted[kblk - 1];
    int cnt_gt = 0;
    for (int i = 0; i < nblk; i++) if (hs[i] > T) cnt_gt++;
    if (!q35m_begin() ||
        !q4m_qsa_topk(G.arena, BOFF(G.o_qsas), G.arena, BOFF(G.o_qsasel),
                      (uint32_t)nblk, (uint32_t)kblk, (uint32_t)bs,
                      (uint32_t)tail, (uint32_t)limit) || !q35m_flush()) {
        fprintf(stderr, "q4g: QSA selftest topk dispatch failed\n");
        return;
    }
    int seen[600];
    memset(seen, 0, sizeof(seen));
    int sgt = 0, bad = 0, uniq = 0;
    for (int slot = 0; slot < kblk; slot++) {
        int b = sel[slot * bs] / bs;
        if (b < 0 || b >= nblk) { bad++; continue; }
        for (int j = 0; j < bs; j++)
            if (sel[slot * bs + j] != b * bs + j) bad++;
        if (!seen[b]) { seen[b] = 1; uniq++; }
        if (hs[b] > T) sgt++;
        if (hs[b] < T) bad++;
    }
    if (sel[kblk * bs] != nblk * bs || sel[kblk * bs + 1] != nblk * bs + 1)
        bad++;
    if (bad || uniq != kblk || sgt != cnt_gt) {
        fprintf(stderr, "q4g: QSA selftest topk FAIL bad=%d uniq=%d sgt=%d "
                        "exp_gt=%d T=%.2f\n", bad, uniq, sgt, cnt_gt, T);
        fails++;
    } else {
        fprintf(stderr, "q4g: QSA selftest topk ok (gt=%d tail ok)\n", sgt);
    }

    /* Gather selected rows from synthetic K/V caches. */
    const int kvdim = c->n_kv_heads * c->head_dim;
    const int selcount = kblk * bs + tail;
    for (int p = 0; p < limit; p++)
        for (int d = 0; d < kvdim; d++) {
            m->kcache[lf][(size_t)p * kvdim + d] =
                (float)p + 0.001f * (float)d;
            m->vcache[lf][(size_t)p * kvdim + d] =
                -(float)p - 0.001f * (float)d;
        }
    if (!q35m_begin() ||
        !q4m_qsa_gather(G.arena, BOFF(G.o_qsasel), B->kc.b, B->kc.o,
                        B->vc.b, B->vc.o, G.arena, BOFF(G.o_qsak), G.arena,
                        BOFF(G.o_qsav), (uint32_t)selcount,
                        (uint32_t)kvdim) || !q35m_flush()) {
        fprintf(stderr, "q4g: QSA selftest gather dispatch failed\n");
        return;
    }
    double gerr = 0;
    for (int r = 0; r < selcount; r++) {
        int p = sel[r];
        for (int d = 0; d < kvdim; d++) {
            gerr = fmax(gerr,
                        fabs((double)G.host[G.o_qsak + (size_t)r * kvdim + d] -
                             (double)m->kcache[lf][(size_t)p * kvdim + d]));
            gerr = fmax(gerr,
                        fabs((double)G.host[G.o_qsav + (size_t)r * kvdim + d] -
                             (double)m->vcache[lf][(size_t)p * kvdim + d]));
        }
    }
    if (gerr > 0.0) {
        fprintf(stderr, "q4g: QSA selftest gather FAIL %.3g\n", gerr);
        fails++;
    } else {
        fprintf(stderr, "q4g: QSA selftest gather ok (%d rows)\n", selcount);
    }
    fprintf(stderr, "q4g: QSA selftest %s\n", fails ? "FAILED" : "PASS");
    fflush(stderr);
    for (int j = 0; j < 8; j++)
        memcpy(m->idxcache[lf] + (size_t)j * idim,
               save_raw + (size_t)j * idim, (size_t)idim * sizeof(float));
    memcpy(m->idxcache[lf] + (size_t)200 * idim,
           save_raw + (size_t)8 * idim, (size_t)idim * sizeof(float));
    memcpy(m->idxblk[lf], save_blk, (size_t)2 * (size_t)idim * sizeof(float));
    memcpy(m->kcache[lf], save_k, (size_t)limit_chk * (size_t)kvdim_chk * sizeof(float));
    memcpy(m->vcache[lf], save_v, (size_t)limit_chk * (size_t)kvdim_chk * sizeof(float));
    free(save_raw); free(save_blk); free(save_k); free(save_v);
}

int q4_gpu_open(q4_model *m) {
    q4g_normcheck(m, "open-in", 2);
    if (G.ready) return G.m == m;
    if (!m || !m->loaded) return 0;
    const q4_config *c = &m->cfg;

    /* The GPU step is Qwen4's alone, and it reuses the Qwen3.5 runtime for the
     * kernels both models share -- so that runtime has to be up first. */
    if (!q35m_init()) {
        CWICK_INFO("q4gpu", "the shared Metal runtime did not come up");
        return 0;
    }
    if (!q4m_init()) return 0;

    memset(&G, 0, sizeof(G));
    G.m = m;
    G.c = c;
    const int E = c->dim, HC = c->hc_count, HD = E * HC, RANK = c->hc_lowrank;
    const int kd = c->lin_k_heads * c->lin_k_dim;
    const int vd = c->lin_v_heads * c->lin_v_dim;
    const int qkv = 2 * kd + vd;
    const int HV = c->lin_v_heads;
    const int dk = c->lin_k_dim, dv = c->lin_v_dim;
    const int H = c->n_heads, HDa = c->head_dim;
    const int qdim = H * HDa, kvdim = c->n_kv_heads * HDa;
    const int K = c->top_k, F = c->expert_inter, SF = c->shared_inter;
    const int NE = c->n_experts;

    /* ---- arena ---- */
    G.o_R = q4g_alloc((size_t)HD);
    G.o_xn = q4g_alloc((size_t)HD);
    G.o_mixed = q4g_alloc((size_t)E);
    /* One mix slot per layer, not one shared slot.
     *
     * Measured: with more than one layer in a command buffer, the second
     * layer's projections read the *previous* layer's mixer output from this
     * address, and a buffer-scope memory barrier, a resource fence and an
     * encoder boundary all leave it stale -- only ending the command buffer
     * clears it. Giving every layer its own address removes one instance of
     * that shape, but it is not sufficient on its own -- the residual bank is
     * the one that matters, and it is still shared. Keep the split at 1. */
    G.o_mixbase = q4g_alloc(2u * (size_t)c->n_layers * (size_t)E);
    G.o_outmix = q4g_alloc((size_t)E);
    G.o_blk = q4g_alloc((size_t)E);
    G.o_lo = q4g_alloc((size_t)RANK);
    G.o_gate = q4g_alloc((size_t)HD);
    G.o_inj = q4g_alloc((size_t)HC);
    G.o_tmp = q4g_alloc((size_t)HC);
    G.o_qkv = q4g_alloc((size_t)qkv);
    G.o_conv = q4g_alloc((size_t)qkv);
    G.o_z = q4g_alloc((size_t)vd);
    G.o_ga = q4g_alloc((size_t)HV);
    G.o_gb = q4g_alloc((size_t)HV);
    G.o_decay = q4g_alloc((size_t)HV);
    G.o_beta = q4g_alloc((size_t)HV);
    G.o_o = q4g_alloc((size_t)(qdim > vd ? qdim : vd));
    G.o_qg = q4g_alloc((size_t)(2 * qdim));
    G.o_q = q4g_alloc((size_t)qdim);
    G.o_kraw = q4g_alloc((size_t)kvdim);
    G.o_v = q4g_alloc((size_t)kvdim);
    G.o_scores = q4g_alloc((size_t)H * (size_t)c->max_seq);
    G.o_part = q4g_alloc((size_t)64 * (size_t)H * (size_t)HDa);
    {
        const int idim = c->index_head_dim > 0 ? c->index_head_dim : 128;
        const int comp = c->index_compress > 0 ? c->index_compress : 4;
        const int ibudget = c->index_budget > 0 ? c->index_budget : 2048;
        G.o_idxqk = q4g_alloc((size_t)(c->index_heads + c->index_kv_heads) *
                              (size_t)idim);
        G.o_qidx = q4g_alloc((size_t)c->index_heads * (size_t)idim);
        G.o_qsas = q4g_alloc((size_t)(c->max_seq / comp) + 8u);
        G.o_qsasel = q4g_alloc((size_t)(ibudget + comp + 8));
        G.o_qsak = q4g_alloc((size_t)(ibudget + comp) * (size_t)kvdim);
        G.o_qsav = q4g_alloc((size_t)(ibudget + comp) * (size_t)kvdim);
    }
    G.o_rlog = q4g_alloc((size_t)NE);
    G.o_eg = q4g_alloc((size_t)K * (size_t)F);
    G.o_eu = q4g_alloc((size_t)K * (size_t)F);
    G.o_ey = q4g_alloc((size_t)K * (size_t)E);
    G.o_shg = q4g_alloc((size_t)SF);
    G.o_shu = q4g_alloc((size_t)SF);
    G.o_shy = q4g_alloc((size_t)E);
    G.o_sgate = q4g_alloc((size_t)1);
    G.o_ple_key = q4g_alloc((size_t)HD);
    G.o_ple_keyn = q4g_alloc((size_t)HD);
    G.o_ple_query = q4g_alloc((size_t)HD);
    G.o_ple_val = q4g_alloc((size_t)E);
    G.o_ple_gated = q4g_alloc((size_t)HD);
    G.o_ple_normed = q4g_alloc((size_t)HD);
    G.o_logits = q4g_alloc((size_t)c->vocab);
    G.a_cap = G.a_top;

    void *host = NULL;
    G.arena = q35m_alloc(BOFF(G.a_cap), 1, &host);
    if (!G.arena || !host) {
        CWICK_INFO("q4gpu", "arena allocation failed (%.1f MiB)",
                   (double)BOFF(G.a_cap) / 1048576.0);
        return 0;
    }
    G.host = (float *)host;
    memset(G.host, 0, BOFF(G.a_cap));

    /* Shared, and the host pointer is kept: the router runs on the GPU, but
     * a diagnostic needs to see which experts it chose without a second
     * dispatch. */
    void *ids_host = NULL, *wts_host = NULL;
    G.buf_ids = q35m_alloc((size_t)K * sizeof(int32_t), 1, &ids_host);
    G.buf_wts = q35m_alloc((size_t)K * sizeof(float), 1, &wts_host);
    G.buf_selmap = q35m_alloc((size_t)NE * sizeof(int32_t), 1, NULL);
    G.buf_xn = q35m_alloc(BOFF((size_t)HD), 1, (void **)&G.host_xn);
    G.buf_ple_emb = q35m_alloc(BOFF((size_t)E), 1, (void **)&G.host_ple_emb);
    if (!G.buf_ids || !G.buf_wts || !G.buf_selmap ||
        !G.buf_xn || !G.host_xn || !G.buf_ple_emb || !G.host_ple_emb) return 0;
    /* Small copied norm buffers lose their contents between command buffers.
     * One combined >1 MiB allocation stays in the residency set and keeps the
     * exact same host bytes the CPU path uses. */
    G.n_lay = c->n_layers;
    G.off_final_norm = (size_t)2 * (size_t)HD * (size_t)G.n_lay;
    {
        int plel = -1;
        for (int l = 0; l < G.n_lay; l++)
            if (m->layers[l].has_ple) { plel = l; break; }
        size_t nn = G.off_final_norm + (size_t)HD;
        if (plel >= 0) {
            G.off_ple_kn = nn; nn += (size_t)HD;
            G.off_ple_qn = nn; nn += (size_t)HD;
            G.off_ple_cn = nn; nn += (size_t)HD;
        }
        const size_t idim = (size_t)(c->index_head_dim > 0
                                         ? c->index_head_dim : 128);
        G.off_idxqn = nn; nn += (size_t)G.n_lay * idim;
        G.off_idxkn = nn; nn += (size_t)G.n_lay * idim;
        void *h = NULL;
        G.buf_normall = q35m_alloc(BOFF(nn), 1, &h);
        if (!G.buf_normall || !h) return 0;
        G.host_normall = (float *)h;
        for (int l = 0; l < G.n_lay; l++) {
            memcpy(G.host_normall + (size_t)l * 2 * (size_t)HD,
                   m->layers[l].hc_attn_norm.v, (size_t)HD * sizeof(float));
            memcpy(G.host_normall + ((size_t)l * 2 + 1) * (size_t)HD,
                   m->layers[l].hc_ffn_norm.v, (size_t)HD * sizeof(float));
        }
        memcpy(G.host_normall + G.off_final_norm, m->final_norm.v,
               (size_t)HD * sizeof(float));
        if (plel >= 0) {
            memcpy(G.host_normall + G.off_ple_kn,
                   m->layers[plel].ple_key_norm.v, (size_t)HD * sizeof(float));
            memcpy(G.host_normall + G.off_ple_qn,
                   m->layers[plel].ple_query_norm.v, (size_t)HD * sizeof(float));
            memcpy(G.host_normall + G.off_ple_cn,
                   m->layers[plel].ple_conv_norm.v, (size_t)HD * sizeof(float));
        }
        memset(G.host_normall + G.off_idxqn, 0,
               (size_t)2 * (size_t)G.n_lay * idim * sizeof(float));
        for (int l = 0; l < G.n_lay; l++) {
            q4_layer *L = &m->layers[l];
            if (!L->is_linear && L->idx_q_norm.v &&
                L->idx_q_norm.n == (int)idim)
                memcpy(G.host_normall + G.off_idxqn + (size_t)l * idim,
                       L->idx_q_norm.v, idim * sizeof(float));
            if (!L->is_linear && L->idx_k_norm.v &&
                L->idx_k_norm.n == (int)idim)
                memcpy(G.host_normall + G.off_idxkn + (size_t)l * idim,
                       L->idx_k_norm.v, idim * sizeof(float));
        }
    }
    G.ids_host = (int32_t *)ids_host;
    G.wts_host = (float *)wts_host;

    /* ---- global weights ---- */
    if (!BIND_MAT(G.embed, m->embed, "embed") ||
        !BIND_MAT(G.head, m->head, "head") ||
        !BIND_VEC(G.final_norm, m->final_norm, "final_norm") ||
        !BIND_MAT(G.ohc_down, m->out_hc_down, "out_hc_down") ||
        !BIND_MAT(G.ohc_up, m->out_hc_up, "out_hc_up"))
        return 0;
    if (!m->rope_cos || !m->rope_sin) return 0;
    G.rope_half = (size_t)(c->rotary_dim / 2);
    if (!q4g_bind(m->rope_cos, (size_t)c->max_seq * G.rope_half * sizeof(float),
                  &G.rope_cos, "rope_cos") ||
        !q4g_bind(m->rope_sin, (size_t)c->max_seq * G.rope_half * sizeof(float),
                  &G.rope_sin, "rope_sin"))
        return 0;

    /* ---- per layer ---- */
    G.n_lay = c->n_layers;
    /* Every layer's six expert offset tables go into one allocation; see
     * q4g_table for why they are not six buffers per layer. */
    g_tab_stride = (size_t)Q4_MAX_EXPERTS;
    {
        void *host = NULL;
        const size_t n = (size_t)G.n_lay * 6u * g_tab_stride;
        g_tab_buf = q35m_alloc(n * sizeof(uint64_t), 1, &host);
        if (!g_tab_buf || !host) return 0;
        g_tab_host = (uint64_t *)host;
        memset(g_tab_host, 0, n * sizeof(uint64_t));
    }
    G.lay = (q4g_layer *)cwick_xmalloc((size_t)G.n_lay * sizeof(q4g_layer));
    for (int l = 0; l < G.n_lay; l++) {
        if (!q4g_bind_layer(&G.lay[l], &m->layers[l], c, l)) {
            CWICK_INFO("q4gpu", "layer %d could not be bound; the CPU keeps "
                       "this model", l);
            return 0;
        }
        if (m->layers[l].is_linear) {
            const size_t conv_bytes = (size_t)c->conv_kernel * (size_t)qkv *
                                      sizeof(float);
            /* One [dv][dk] matrix per value head, not one [vd][kd] matrix:
             * q4_gdn indexes it as vh*dv*dk and q4_model sizes it that way.
             * Wrapping it as vd*kd asked Metal for 16x the allocation, and a
             * no-copy view past the end of a heap block is not an error the
             * GPU reports -- it is a segfault inside objc_msgSend later. */
            const size_t ssm_bytes = (size_t)HV * (size_t)dv * (size_t)dk *
                                     sizeof(float);
            if (!q4g_bind_state(m->conv_state[l], conv_bytes, &G.lay[l].cst,
                                "conv_state") ||
                !q4g_bind_state(m->ssm_state[l], ssm_bytes, &G.lay[l].ssm,
                                "ssm_state"))
                return 0;
        } else {
            const size_t kv_bytes = (size_t)c->max_seq * (size_t)kvdim *
                                    sizeof(float);
            if (!q4g_bind_state(m->kcache[l], kv_bytes, &G.lay[l].kc, "kcache") ||
                !q4g_bind_state(m->vcache[l], kv_bytes, &G.lay[l].vc, "vcache"))
                return 0;
            const int comp = c->index_compress > 0 ? c->index_compress : 4;
            const size_t idim = (size_t)(c->index_head_dim > 0
                                             ? c->index_head_dim : 128);
            const size_t ic_bytes = (size_t)c->max_seq * idim * sizeof(float);
            const size_t ib_bytes = ((size_t)(c->max_seq / comp) + 2u) * idim *
                                    sizeof(float);
            if (!m->idxcache[l] || !m->idxblk[l] ||
                !q4g_bind_state(m->idxcache[l], ic_bytes, &G.lay[l].ic,
                                "idxcache") ||
                !q4g_bind_state(m->idxblk[l], ib_bytes, &G.lay[l].ibc,
                                "idxblk"))
                return 0;
        }
    }

    G.ready = 1;
    if (getenv("CWICK_Q4_QSA_CHECK")) q4g_qsa_selftest(m);
    if (getenv("CWICK_Q4_GPU_RMSTEST")) {
        float *x = G.host + G.o_R;
        float *y = G.host + G.o_xn;
        for (int i = 0; i < HD; i++)
            x[i] = 0.001f * (float)(i % 2048) - 1.0f +
                   0.25f * (float)(i / 2048);
        for (int l = 0; l < G.n_lay; l++) {
            const gb *norms[2] = { &G.lay[l].hc_an, &G.lay[l].hc_fn };
            for (int k = 0; k < 2; k++) {
                const gb *nb = norms[k];
                if (!q35m_begin()) return 0;
                if (!q4m_hc_rms(G.arena, BOFF(G.o_R), nb->b, nb->o, G.arena,
                                BOFF(G.o_xn), (uint32_t)E, (uint32_t)E,
                                c->rms_eps, (uint32_t)HC) ||
                    !q35m_flush()) return 0;
                double worst = 0.0;
                int wi = -1;
                const float *w = (const float *)nb->host;
                for (int g = 0; g < HC; g++) {
                    double ss = 0.0;
                    for (int i = 0; i < E; i++) ss += (double)x[g * E + i] * x[g * E + i];
                    float r = (float)(1.0 / sqrt(ss / E + c->rms_eps));
                    for (int i = 0; i < E; i++) {
                        double d = fabs((double)y[g * E + i] -
                                        (double)x[g * E + i] * r *
                                        (1.0 + (double)w[g * E + i]));
                        if (d > worst) { worst = d; wi = g * E + i; }
                    }
                }
                if (worst > 1e-4 || l < 3)
                    fprintf(stderr, "q4g: RMSTEST L%d %s worst %.6g at %d\n",
                            l, k ? "ffn" : "attn", worst, wi);
            }
        }
        fflush(stderr);
    }
    if (getenv("CWICK_Q4_GPU_MIXTRACE")) {
        /* Every no-copy window a layer owns, by host address. A state buffer
         * that resolved onto another tensor's page is the one shape of bug an
         * out-of-bounds GPU write turns into a corrupted weight, so the
         * addresses have to be visible next to the tensors they should hold. */
        for (int l = 0; l < 2 && l < G.n_lay; l++) {
            q4g_layer *B = &G.lay[l];
            const gb *f[] = {&B->cst, &B->ssm, &B->lconv, &B->lnorm, &B->ldt,
                             &B->hc_an, &B->hc_fn};
            const char *nm[] = {"cst", "ssm", "lconv", "lnorm", "ldt",
                                "hc_an", "hc_fn"};
            fprintf(stderr, "q4g: windows L%d", l);
            for (size_t i = 0; i < sizeof(f) / sizeof(f[0]); i++)
                fprintf(stderr, "  %s %p+%zu", nm[i],
                        (const void *)((const uint8_t *)q35m_contents(f[i]->b)
                                       + f[i]->o), f[i]->o);
            fprintf(stderr, "\n");
        }
        for (int l = 0; l < 2 && l < m->cfg.n_layers; l++)
            fprintf(stderr, "q4g: tensors L%d an %p fn %p\n", l,
                    (const void *)m->layers[l].hc_attn_norm.v,
                    (const void *)m->layers[l].hc_ffn_norm.v);
        fflush(stderr);
    }
    CWICK_INFO("q4gpu", "step up: %d layers, arena %.1f MiB, %d Metal buffers (%d wraps), "
               "one command buffer per step (%d experts, top %d)",
               G.n_lay, (double)BOFF(G.a_cap) / 1048576.0, q35m_keep_count(),
               q35m_wrap_count(), NE, K);
    {
        /* How much address space the expert windows claim. The expert payload
         * is 768 MiB per layer; anything above 40x that is span the window
         * covers without owning, and it is what the driver has to walk. */
        double win = 0.0;
        for (int l = 0; l < G.n_lay; l++)
            for (int k = 0; k < 3; k++)
                win += (double)m->layers[l].moe_win[k].wlen +
                       (double)m->layers[l].moe_win[k].slen;
        CWICK_INFO("q4gpu", "expert windows: %.1f GiB of span, %.1f MiB of "
                   "payload per layer", win / 1073741824.0,
                   (double)(3 * c->n_experts * (c->expert_inter *
                            (c->dim + 1))) / 1048576.0 / 3.0 * 3.0);
    }
    CWICK_INFO("q4gpu", "shapes: dim %d hc %d rank %d | lin %dk x %dv (dk %d "
               "dv %d qkv %d) | attn %dx%d kv %d | moe F %d SF %d | ctx %d",
               E, HC, RANK, c->lin_k_heads, c->lin_v_heads, c->lin_k_dim,
               c->lin_v_dim, qkv, c->n_heads, HDa, c->n_kv_heads, c->expert_inter,
               c->shared_inter, c->max_seq);
    q4g_normcheck(m, "open-out", 2);
    return 1;
}

void q4_gpu_close(void) {
    memset(&G, 0, sizeof(G));
}

/* ------------------------------------------------------------------ */
/* encode helpers                                                      */
/* ------------------------------------------------------------------ */
static int enc_hc_mix(const q4g_layer *B, const gb *norm, const gb *down,
                      const gb *up, const gb *injw, size_t o_xn, size_t o_mixed,
                      const q4_config *c, int fuse_prev) {
    const int E = c->dim, HC = c->hc_count, HD = E * HC, RANK = c->hc_lowrank;
    if (getenv("CWICK_Q4_GPU_MIXTRACE")) {
        /* Reading G.host without landing the buffer only shows the last host
         * write: the dispatches of this command buffer may not have run, so
         * the value in memory is still the one the PLE split copied in. The
         * flush is what makes this a measurement instead of a rumour. */
        if (!q35m_flush()) return 0;
        const float *R = G.host + G.o_R;
        fprintf(stderr, "q4g: L%d mix(%s) R %.6f %.6f %.6f\n",
                g_cur_layer, norm == &B->hc_an ? "attn" : "ffn",
                (double)R[0], (double)R[1], (double)R[2]);
        if (norm == &B->hc_an) {
            /* The tensor behind a no-copy window and the window itself are two
             * views of one page: if they disagree, the page was recycled
             * under the model and the weights are not what was loaded. */
            const float *hp = g_cur_layer >= 0 ? G.dbg_m->layers[g_cur_layer]
                                                 .hc_attn_norm.v : NULL;
            const float *bp = (const float *)
                ((const uint8_t *)q35m_contents(norm->b) + norm->o);
            double sh = 0.0, sb = 0.0;
            int n = hp ? G.dbg_m->layers[g_cur_layer].hc_attn_norm.n : 0;
            for (int i = 0; i < n; i++) { sh += hp[i]; sb += bp[i]; }
            fprintf(stderr, "q4g:   norm host %.6f[0]=%.6f  buf %.6f[0]=%.6f "
                            "n %d\n", sh, n ? (double)hp[0] : 0.0, sb,
                    n ? (double)bp[0] : 0.0, n);
        }
        fflush(stderr);
        q4g_sdump("premix", R, E * HC);
        if (!q35m_begin()) return 0;
    }
    /* Inline, no flush: reading the norm tensors does not need one, and the
     * point is to observe the schedule as it runs rather than as it runs with
     * every dispatch landed. */
    q4g_normcheck(G.dbg_m, "mix-in", 2);
    if ((g_sd_on || getenv("CWICK_Q4_GPU_DUMP_STAGE")) && G.dbg_m && g_cur_layer >= 0) {
        /* Host copy of the exact vector the RMS kernel was bound to. A gate
         * that drifts while the residual feeding it is byte-identical has to
         * come from the weights, not from the arithmetic. */
        const q4_vec *nv = (norm == &B->hc_an)
                               ? &G.dbg_m->layers[g_cur_layer].hc_attn_norm
                               : &G.dbg_m->layers[g_cur_layer].hc_ffn_norm;
        q4g_sdump(norm == &B->hc_an ? "nrma" : "nrmf", nv->v, (size_t)nv->n);
    }
    if (getenv("CWICK_Q4_GPU_NORMTRACE") && g_cur_layer <= 1)
        fprintf(stderr, "q4g: nrt L%d mix(%s) R %.6f %.6f %.6f  d %zu %zu\n",
                g_cur_layer, norm == &B->hc_an ? "attn" : "ffn",
                (double)G.host[G.o_R / 4], (double)G.host[G.o_R / 4 + 1],
                (double)G.host[G.o_R / 4 + 2], G.o_R, o_xn);
    /* Diagnostic: land everything before the RMS kernel. A step whose PLE
     * input is byte-identical on the host but whose xn is not has to be a
     * visibility/scheduling problem; this A/B says whether a command-buffer
     * boundary in front of the dispatch is what makes the write visible. */
    if (getenv("CWICK_Q4_GPU_HCFLUSH")) {
        if (!q35m_flush()) return 0;
        if (!q35m_begin()) return 0;
    }
    if (getenv("CWICK_Q4_GPU_NORMREFRESH") && G.dbg_m && g_cur_layer >= 0) {
        const q4_vec *nv = (norm == &B->hc_an)
                               ? &G.dbg_m->layers[g_cur_layer].hc_attn_norm
                               : &G.dbg_m->layers[g_cur_layer].hc_ffn_norm;
        q35m_buf_write(norm->b, norm->o, nv->v, (size_t)nv->n * sizeof(float));
    }
    if (g_sd_on || getenv("CWICK_Q4_GPU_DUMP_STAGE"))
        q4g_sdump("rpre", G.host + G.o_R, HD);
    /* Host fallback writes into a buffer only it owns, so no command-buffer
     * boundary is needed: the encoder sees the bytes when the downstream
     * dispatches are encoded. */
    void *xn_buf = G.arena;
    size_t xn_off = BOFF(o_xn);
    float *xn_host = G.host + o_xn;
    const size_t norm_off = BOFF(((size_t)g_cur_layer * 2u +
                                  (norm == &B->hc_fn ? 1u : 0u)) * (size_t)HD);
    if (q4g_fuse_on()) {
        if (fuse_prev) {
            if (!q4m_hc_combine_rms(G.arena, BOFF(G.o_R), G.arena, BOFF(o_xn),
                                    G.arena, BOFF(G.o_blk), G.arena,
                                    BOFF(G.o_inj), G.buf_normall, norm_off,
                                    (uint32_t)E, (uint32_t)HC, (uint32_t)E,
                                    c->rms_eps))
                return 0;
        } else if (!q4m_hc_rms(G.arena, BOFF(G.o_R), G.buf_normall, norm_off,
                               G.arena, BOFF(o_xn), (uint32_t)E, (uint32_t)E,
                               c->rms_eps, (uint32_t)HC))
            return 0;
        if (getenv("CWICK_Q4_NO_HCDOWN") ||
            !q4m_hc_down_silu(down->b, down->o, injw->b, injw->o,
                              G.arena, BOFF(o_xn), G.arena, BOFF(G.o_lo),
                              G.arena, BOFF(G.o_tmp), (uint32_t)RANK,
                              (uint32_t)HC, (uint32_t)HD)) {
            if (!q4m_gemv_multi(G.arena, 0, G.arena, BOFF(o_xn),
                                down->b, down->o, (uint32_t)RANK,
                                BOFF(G.o_lo), injw->b, injw->o, (uint32_t)HC,
                                BOFF(G.o_tmp), NULL, 0, 0, 0, NULL, 0, 0, 0,
                                (uint32_t)HD, 1u, (float)HC))
                return 0;
        }
        if (getenv("CWICK_Q4_NO_UGI")) {
            if (!q35m_gemv(up->b, up->o, (uint32_t)RANK, (uint32_t)HD,
                           G.arena, BOFF(G.o_lo), G.arena, BOFF(G.o_gate)))
                return 0;
            if (!q4m_hc_gate_inj(G.arena, BOFF(G.o_gate), G.arena,
                                 BOFF(o_xn), G.arena, BOFF(o_mixed), G.arena,
                                 BOFF(G.o_tmp), G.arena, BOFF(G.o_inj),
                                 (uint32_t)E, (uint32_t)HC))
                return 0;
        } else if (!q4m_hc_up_gate_inj(up->b, up->o, G.arena, BOFF(G.o_lo),
                                       G.arena, BOFF(o_xn), G.arena,
                                       BOFF(G.o_tmp), G.arena, BOFF(o_mixed),
                                       G.arena, BOFF(G.o_inj), (uint32_t)RANK,
                                       (uint32_t)E, (uint32_t)HC))
            return 0;
        return 1;
    }
    if (getenv("CWICK_Q4_GPU_HCCPU")) {
        const float *x = G.host + G.o_R;
        const float *w = (const float *)norm->host;
        for (int g = 0; g < HC; g++) {
            const size_t base = (size_t)g * (size_t)E;
            double ss = 0.0;
            for (int i = 0; i < E; i++) ss += (double)x[base + i] * x[base + i];
            const float r = (float)(1.0 / sqrt(ss / (double)E + c->rms_eps));
            for (int i = 0; i < E; i++)
                G.host_xn[base + i] = x[base + i] * r * (1.0f + w[base + i]);
        }
        xn_buf = G.buf_xn;
        xn_off = 0;
        xn_host = G.host_xn;
        /* A shared buffer written after the encoder was created is not seen
         * by that encoder on this driver. Reopening the encoder on the same
         * command buffer is enough; no wait is involved. */
        if (getenv("CWICK_Q4_GPU_HCREOPEN") && !q35m_reopen()) return 0;
    } else if (!q4m_hc_rms(G.arena, BOFF(G.o_R), G.buf_normall, norm_off,
                           G.arena, BOFF(o_xn), (uint32_t)E, (uint32_t)E,
                           c->rms_eps, (uint32_t)HC))
        return 0;
    if (g_sd_on || getenv("CWICK_Q4_GPU_DUMP_STAGE")) {
        if (!q35m_flush()) return 0;
        q4g_sdump("xn", xn_host, HD);
        if (g_cur_layer <= 1) q4g_normcheck(G.dbg_m, "post-rms", 2);
        if (!q35m_begin()) return 0;
    }
    if (!q35m_gemv(down->b, down->o, (uint32_t)HD, (uint32_t)RANK,
                   xn_buf, xn_off, G.arena, BOFF(G.o_lo)))
        return 0;
    if (!q35m_gemv(injw->b, injw->o, (uint32_t)HD, (uint32_t)HC,
                   xn_buf, xn_off, G.arena, BOFF(G.o_tmp)))
        return 0;
    if (!q4m_silu_scale(G.arena, BOFF(G.o_lo), (uint32_t)RANK, (uint32_t)HC))
        return 0;
    if (!q35m_gemv(up->b, up->o, (uint32_t)RANK, (uint32_t)HD,
                   G.arena, BOFF(G.o_lo), G.arena, BOFF(G.o_gate)))
        return 0;
    if (g_sd_on || getenv("CWICK_Q4_GPU_DUMP_STAGE")) {
        if (!q35m_flush()) return 0;
        q4g_sdump("gate", G.host + G.o_gate, HD);
        if (g_cur_layer <= 1) q4g_normcheck(G.dbg_m, "post-up", 2);
        if (!q35m_begin()) return 0;
    }
    if (!q4m_hc_gate(G.arena, BOFF(G.o_gate), xn_buf, xn_off, G.arena,
                     BOFF(o_mixed), (uint32_t)E, (uint32_t)HC))
        return 0;
    if (!q4m_hc_inj(G.arena, BOFF(G.o_tmp), G.arena, BOFF(G.o_inj),
                    (uint32_t)HC))
        return 0;
    if (g_sd_on || getenv("CWICK_Q4_GPU_DUMP_STAGE")) {
        if (!q35m_flush()) return 0;
        q4g_sdump("inj", G.host + G.o_inj, HC);
        if (!q35m_begin()) return 0;
    }
    return 1;
}

/* One command-buffer boundary plus a weight check, for bisecting a write that
 * cannot happen on the host. Returns 0 when the flush or the reopen fails, so
 * callers can `if (!q4g_wcheck(...)) return 0;`. */
static int q4g_wcheck(const q4_model *m, const char *tag) {
    if (getenv("CWICK_Q4_GPU_REOPEN")) {
        /* Same points, encoder boundary instead of a command-buffer boundary. */
        if (!q35m_reopen()) return 0;
        q4g_normcheck(m, tag, 2);
        return 1;
    }
    /* CWICK_Q4_GPU_WONLY=tag keeps exactly one of these boundaries, which is
     * how the one that actually matters gets isolated. */
    const char *only = getenv("CWICK_Q4_GPU_WONLY");
    const char *also = getenv("CWICK_Q4_GPU_WALSO");
    if (only) {
        if (strcmp(only, tag) != 0 && (!also || strcmp(also, tag) != 0)) return 1;
    } else if (!getenv("CWICK_Q4_GPU_WCHECK")) {
        return 1;
    }
    if (!q35m_flush()) return 0;
    q4g_normcheck(m, tag, 2);
    if (getenv("CWICK_Q4_GPU_PAGEPROBE") && !strcmp(tag, "lin-post-gdn")) {
        /* How far around the damaged tensor the zeros reach. A 32 KiB hole is
         * a targeted write; a multi-megabyte span is a state write that
         * landed on the wrong base. */
        const float *an = m->layers[1].hc_attn_norm.v;
        const uintptr_t pg = 4096;
        uintptr_t home = (uintptr_t)an & ~(pg - 1);
        uintptr_t lo = home, hi = home;
        for (int p = 1; p <= 2048; p++) {          /* -8 MiB */
            const float *q = (const float *)(home - (uintptr_t)p * pg);
            int nz = 0;
            for (int i = 0; i < (int)(pg / sizeof(float)); i++)
                if (q[i] != 0.0f) nz++;
            if (nz) { lo = home - (uintptr_t)(p - 1) * pg; break; }
        }
        for (int p = 1; p <= 2048; p++) {          /* +8 MiB */
            const float *q = (const float *)(home + (uintptr_t)p * pg);
            int nz = 0;
            for (int i = 0; i < (int)(pg / sizeof(float)); i++)
                if (q[i] != 0.0f) nz++;
            if (nz) { hi = home + (uintptr_t)(p - 1) * pg; break; }
        }
        fprintf(stderr, "q4g:   zero run %p .. %p (%.1f MiB), tensor %p\n",
                (const void *)lo, (const void *)hi,
                (double)(hi - lo + pg) / 1048576.0, (const void *)an);
        fflush(stderr);
    }
    return q35m_begin();
}

/* The mixer chain's own outputs, read back after a boundary so they are what
 * the projection is about to consume. This is what separates "the mixer wrote
 * the wrong vector" from "the projection read the wrong one". */
static void q4g_projprobe(const char *where) {
    if (!getenv("CWICK_Q4_GPU_PROJPROBE") || !G.dbg_m) return;
    const q4_config *c = &G.dbg_m->cfg;
    const int D = c->dim;
    const size_t r[5] = { G.o_R, G.o_xn, G.o_mixed, G.o_gate, G.o_lo };
    const int n[5] = { 2 * D, 2 * D, D, 2 * D, (int)c->hc_lowrank };
    const char *nm[5] = { "R", "xn", "mixed", "gate", "lo" };
    fprintf(stderr, "q4g: L%d %s", g_cur_layer, where);
    for (int i = 0; i < 5; i++) {
        const float *p = G.host + r[i];
        double ss = 0.0;
        for (int j = 0; j < n[i]; j++) ss += (double)p[j] * p[j];
        fprintf(stderr, " %s %.5f", nm[i], sqrt(ss / n[i]));
    }
    fprintf(stderr, "\n");
    fflush(stderr);
}

static int enc_linear(const q4g_layer *B, const q4_config *c, int64_t pos) {
    const int D = c->dim;
    const int kd = c->lin_k_heads * c->lin_k_dim;
    const int vd = c->lin_v_heads * c->lin_v_dim;
    const int qkv = 2 * kd + vd;
    const int HK = c->lin_k_heads, HV = c->lin_v_heads;
    const int dk = c->lin_k_dim, dv = c->lin_v_dim;
    (void)pos;

    if (!q4g_wcheck(G.dbg_m, "lin-pre-proj")) return 0;
    q4g_projprobe("pre-proj");
    if (q4g_fuse_on()) {
        if (!getenv("CWICK_Q4_GPU_SKIPPROJ") &&
            !q4m_gemv_multi(G.arena, 0, G.arena, BOFF(G.o_mixed),
                            B->lqkv.b, B->lqkv.o, (uint32_t)qkv,
                            BOFF(G.o_qkv),
                            B->lz.b, B->lz.o, (uint32_t)vd, BOFF(G.o_z),
                            B->la.b, B->la.o, (uint32_t)HV, BOFF(G.o_ga),
                            B->lb.b, B->lb.o, (uint32_t)HV, BOFF(G.o_gb),
                            (uint32_t)D, 0u, 1.0f))
            return 0;
    } else {
        if (!q35m_gemv(B->lqkv.b, B->lqkv.o, (uint32_t)D, (uint32_t)qkv,
                       G.arena, BOFF(G.o_mixed), G.arena, BOFF(G.o_qkv)))
            return 0;
        if (!q35m_gemv(B->lz.b, B->lz.o, (uint32_t)D, (uint32_t)vd,
                       G.arena, BOFF(G.o_mixed), G.arena, BOFF(G.o_z)))
            return 0;
        if (!q35m_gemv(B->la.b, B->la.o, (uint32_t)D, (uint32_t)HV,
                       G.arena, BOFF(G.o_mixed), G.arena, BOFF(G.o_ga)))
            return 0;
        if (!q35m_gemv(B->lb.b, B->lb.o, (uint32_t)D, (uint32_t)HV,
                       G.arena, BOFF(G.o_mixed), G.arena, BOFF(G.o_gb)))
            return 0;
    }
    if (!q4g_wcheck(G.dbg_m, "lin-pre-conv")) return 0;
    /* conv + SiLU, and the sliding window advances in place. The state is
     * bound at its own allocation, which q4_model sizes at conv_kernel rows so
     * that this kernel's redundant last row stays inside it. */
    if (q4g_fuse_on() && !getenv("CWICK_Q4_NO_CONVL2")) {
        if (!q4m_conv_l2(G.arena, BOFF(G.o_qkv), B->lconv.b, B->lconv.o,
                         B->cst.b, B->cst.o, B->cst.b, B->cst.o,
                         G.arena, BOFF(G.o_conv), (uint32_t)qkv,
                         (uint32_t)c->conv_kernel, (uint32_t)(2 * HK),
                         (uint32_t)HK, c->l2_eps,
                         1.0f / sqrtf((float)dk)))
            return 0;
    } else {
        if (!q35m_conv_silu(G.arena, BOFF(G.o_qkv), B->lconv.b, B->lconv.o,
                            B->cst.b, B->cst.o, B->cst.b, B->cst.o,
                            G.arena, BOFF(G.o_conv), (uint32_t)qkv,
                            (uint32_t)c->conv_kernel))
            return 0;
        if (!q4g_wcheck(G.dbg_m, "lin-post-conv")) return 0;
        if (!q4m_l2norm(G.arena, BOFF(G.o_conv), (uint32_t)HK, c->l2_eps,
                        1.0f / sqrtf((float)dk), (uint32_t)(2 * HK)))
            return 0;
        if (!q4g_wcheck(G.dbg_m, "lin-post-l2")) return 0;
    }
    if (q4g_fuse_on() && !getenv("CWICK_Q4_NO_GDNF") &&
        !getenv("CWICK_Q4_GPU_SKIPGDN")) {
        if (!q4m_gdn_fused(B->ssm.b, B->ssm.o, G.arena, BOFF(G.o_conv),
                           G.arena, BOFF(G.o_z), B->lnorm.b, B->lnorm.o,
                           G.arena, BOFF(G.o_ga), G.arena, BOFF(G.o_gb),
                           B->lalog.b, B->lalog.o, B->ldt.b, B->ldt.o,
                           G.arena, BOFF(G.o_o), (uint32_t)dk, (uint32_t)dv,
                           (uint32_t)kd, (uint32_t)vd,
                           (uint32_t)(HV / HK), c->rms_eps))
            return 0;
    } else {
        if (!q35m_gdn_gates(G.arena, BOFF(G.o_ga), G.arena, BOFF(G.o_gb),
                            B->lalog.b, B->lalog.o, B->ldt.b, B->ldt.o,
                            G.arena, BOFF(G.o_decay), G.arena, BOFF(G.o_beta),
                            (uint32_t)HV))
            return 0;
        if (!q4g_wcheck(G.dbg_m, "lin-post-gates")) return 0;
        if (!q4m_gdn(B->ssm.b, B->ssm.o, G.arena, BOFF(G.o_conv), G.arena,
                     BOFF(G.o_z), B->lnorm.b, B->lnorm.o, G.arena,
                     BOFF(G.o_decay), G.arena, BOFF(G.o_beta), G.arena,
                     BOFF(G.o_o), (uint32_t)dk, (uint32_t)dv, (uint32_t)kd,
                     (uint32_t)vd, (uint32_t)(HV / HK), c->rms_eps))
            return 0;
    }
    if (!q4g_wcheck(G.dbg_m, "lin-post-gdn")) return 0;
    if (!q35m_gemv(B->lo.b, B->lo.o, (uint32_t)vd, (uint32_t)D,
                   G.arena, BOFF(G.o_o), G.arena, BOFF(G.o_blk)))
        return 0;
    return 1;
}

/* QSA block-sparse decode: the checkpoint ships an indexer per full-attention
 * layer (4 query heads + 1 key head, head_dim 128) that selects at most
 * index_budget/compress blocks of `compress` tokens. Selection is exact top-k
 * as in the reference implementation; when the whole history fits in the
 * budget (the same condition as "all complete blocks selected") the dense path
 * is kept, so short contexts are byte-identical to it. CWICK_Q4_QSA=0 forces
 * the dense path for an A/B. */
static int q4_qsa_on(void) { return on_off_env("CWICK_Q4_QSA", 1); }
static int q4_qsa_valid(const q4_config *c) {
    return c->index_heads == 4 && c->index_head_dim == 128 &&
           c->index_kv_heads == 1 && c->index_compress == 4 &&
           c->index_budget > 0 && (c->index_budget % c->index_compress) == 0;
}

static int enc_full(const q4g_layer *B, const q4_config *c, int64_t pos) {
    const int D = c->dim, H = c->n_heads, KVH = c->n_kv_heads;
    const int HD = c->head_dim, RD = c->rotary_dim;
    const int qdim = H * HD, kvdim = KVH * HD;
    const uint32_t keys = (uint32_t)(pos + 1);

    if (q4g_fuse_on()) {
        if (!getenv("CWICK_Q4_GPU_SKIPPROJ") &&
            !q4m_gemv_multi(G.arena, 0, G.arena, BOFF(G.o_mixed),
                            B->aq.b, B->aq.o, (uint32_t)(2 * qdim),
                            BOFF(G.o_qg),
                            B->ak.b, B->ak.o, (uint32_t)kvdim,
                            BOFF(G.o_kraw),
                            B->av.b, B->av.o, (uint32_t)kvdim, BOFF(G.o_v),
                            NULL, 0, 0, 0,
                            (uint32_t)D, 0u, 1.0f))
            return 0;
    } else {
        if (!q35m_gemv(B->aq.b, B->aq.o, (uint32_t)D, (uint32_t)(2 * qdim),
                       G.arena, BOFF(G.o_mixed), G.arena, BOFF(G.o_qg)))
            return 0;
        if (!q35m_gemv(B->ak.b, B->ak.o, (uint32_t)D, (uint32_t)kvdim,
                       G.arena, BOFF(G.o_mixed), G.arena, BOFF(G.o_kraw)))
            return 0;
        if (!q35m_gemv(B->av.b, B->av.o, (uint32_t)D, (uint32_t)kvdim,
                       G.arena, BOFF(G.o_mixed), G.arena, BOFF(G.o_v)))
            return 0;
    }
    /* q/k norm + rotary, writing k straight into the cache row for this
     * position: the same trick q35_gpu.c uses to avoid a third buffer. */
    const size_t krow = B->kc.o + (size_t)pos * (size_t)kvdim * sizeof(float);
    const size_t vrow = B->vc.o + (size_t)pos * (size_t)kvdim * sizeof(float);
    const size_t roff = (size_t)pos * G.rope_half * sizeof(float);
    if (!q35m_qk(G.arena, BOFF(G.o_qg), G.arena, BOFF(G.o_kraw),
                 G.arena, BOFF(G.o_q), B->kc.b, krow, B->aqn.b, B->aqn.o,
                 B->akn.b, B->akn.o, G.rope_cos.b, G.rope_cos.o + roff,
                 G.rope_sin.b, G.rope_sin.o + roff, (uint32_t)H, (uint32_t)KVH,
                 (uint32_t)HD, (uint32_t)RD, c->rms_eps))
        return 0;
    if (!q35m_kv_store(G.arena, BOFF(G.o_v), B->vc.b, vrow, (uint32_t)kvdim))
        return 0;
    /* QSA indexer: project `mixed` through index_qk_proj, norm+rotate the four
     * query heads and stage the raw key row; on every fourth token also build
     * the pooled block key that the selector scores. */
    if (q4_qsa_on() && q4_qsa_valid(c)) {
        const int idim = c->index_head_dim;
        const int nh = c->index_heads;
        const int comp = c->index_compress;
        const int qkcols = (nh + c->index_kv_heads) * idim;
        if (!q35m_gemv(B->akqk.b, B->akqk.o, (uint32_t)D, (uint32_t)qkcols,
                       G.arena, BOFF(G.o_mixed), G.arena, BOFF(G.o_idxqk)))
            return 0;
        const size_t qn_off = BOFF((size_t)G.off_idxqn +
                                   (size_t)g_cur_layer * (size_t)idim);
        const size_t kn_off = BOFF((size_t)G.off_idxkn +
                                   (size_t)g_cur_layer * (size_t)idim);
        const size_t row_off = (size_t)pos * (size_t)idim * sizeof(float);
        if (!q4m_qsa_qkn(G.arena, BOFF(G.o_idxqk), G.arena, BOFF(G.o_qidx),
                         G.buf_normall, qn_off, B->ic.b, B->ic.o + row_off,
                         G.rope_cos.b, G.rope_cos.o + roff,
                         G.rope_sin.b, G.rope_sin.o + roff, (uint32_t)nh,
                         (uint32_t)idim, (uint32_t)RD, c->rms_eps) ||
            !q35m_barrier())
            return 0;
        if (((pos + 1) % comp) == 0) {
            const int64_t b = pos / comp;
            const size_t r0 = (size_t)(pos - (comp - 1)) *
                              (size_t)idim * sizeof(float);
            const size_t boff = (size_t)b * (size_t)idim * sizeof(float);
            const size_t broff = (size_t)(pos - (comp - 1)) *
                                 G.rope_half * sizeof(float);
            if (!q4m_qsa_blockkey(B->ic.b, B->ic.o + r0, B->ibc.b,
                                  B->ibc.o + boff, G.buf_normall, kn_off,
                                  G.rope_cos.b, G.rope_cos.o + broff,
                                  G.rope_sin.b, G.rope_sin.o + broff,
                                  (uint32_t)idim, (uint32_t)RD,
                                  (uint32_t)comp, c->rms_eps) ||
                !q35m_barrier())
                return 0;
        }
    }
    if (getenv("CWICK_Q4_GPU_KCHECK") && G.dbg_m) {
        /* Land the two state writes and read the row back before the rest of
         * the layer runs. A row that is right here and wrong at the end of the
         * layer was overwritten by a later dispatch of this same layer. */
        const q4_model *m = G.dbg_m;
        if (!q35m_flush()) return 0;
        const float *kr = m->kcache[g_cur_layer] + (size_t)pos * kvdim;
        const float *vr = m->vcache[g_cur_layer] + (size_t)pos * kvdim;
        double sk = 0.0, sv = 0.0;
        for (int i = 0; i < kvdim; i++) {
            sk += (double)kr[i] * kr[i];
            sv += (double)vr[i] * vr[i];
        }
        fprintf(stderr, "q4g: kcheck L%d pos %lld k %.5f v %.5f first %.6f\n",
                g_cur_layer, (long long)pos, sqrt(sk / kvdim),
                sqrt(sv / kvdim), (double)kr[0]);
        fflush(stderr);
        if (!q35m_begin()) return 0;
    }
    void *kcb = B->kc.b;
    size_t kco = B->kc.o;
    void *vcb = B->vc.b;
    size_t vco = B->vc.o;
    uint32_t akeys = keys;
    uint32_t idx_mode = 0;
    size_t seloff = 0;
    const int gq = KVH > 0 ? H / KVH : 0;
    int gqa_min = 512;
    if (getenv("CWICK_Q4_GQA_MIN"))
        gqa_min = atoi(getenv("CWICK_Q4_GQA_MIN"));
    const int gqa_ok_base = q4g_fuse_on() && !getenv("CWICK_Q4_NO_GQA") &&
                            KVH > 0 && (H % KVH) == 0 && gq == 8;
    if (q4_qsa_on() && q4_qsa_valid(c)) {
        const uint32_t comp = (uint32_t)c->index_compress;
        const uint32_t kblk = (uint32_t)(c->index_budget / c->index_compress);
        const uint32_t nfull = keys / comp;
        if (nfull > kblk) {
            /* Complete blocks exceed the budget: pick kblk blocks plus the
             * always-visible tail. The GQA kernels take the index list
             * directly, so no compact copy is made; the non-GQA fallback
             * gathers into contiguous rows first. */
            const uint32_t tail = keys - nfull * comp;
            const uint32_t selcount = kblk * comp + tail;
            const int idim = c->index_head_dim;
            const float qsc = 1.0f / sqrtf((float)idim);
            if (!q4m_qsa_scores(G.arena, BOFF(G.o_qidx), B->ibc.b, B->ibc.o,
                                G.arena, BOFF(G.o_qsas),
                                (uint32_t)c->index_heads, (uint32_t)idim,
                                nfull, qsc) || !q35m_barrier())
                return 0;
            if (!q4m_qsa_topk(G.arena, BOFF(G.o_qsas), G.arena,
                              BOFF(G.o_qsasel), nfull, kblk, comp, tail, keys) ||
                !q35m_barrier())
                return 0;
            if (gqa_ok_base && selcount >= (uint32_t)gqa_min) {
                idx_mode = 1;
                seloff = BOFF(G.o_qsasel);
            } else {
                if (!q4m_qsa_gather(G.arena, BOFF(G.o_qsasel), B->kc.b,
                                    B->kc.o, B->vc.b, B->vc.o, G.arena,
                                    BOFF(G.o_qsak), G.arena, BOFF(G.o_qsav),
                                    selcount, (uint32_t)kvdim))
                    return 0;
                kcb = G.arena;
                kco = BOFF(G.o_qsak);
                vcb = G.arena;
                vco = BOFF(G.o_qsav);
            }
            akeys = selcount;
        }
    }
    uint32_t achunk = 256u, anchunks;
    if (akeys < achunk) achunk = akeys;
    anchunks = (akeys + achunk - 1u) / achunk;
    if (anchunks > 64u) { anchunks = 64u; achunk = (akeys + 63u) / 64u; }
    if (q4g_fuse_on() && akeys <= 256u &&
        getenv("CWICK_Q4_USE_FLASH") &&
        q4m_attn_flash_short(G.arena, BOFF(G.o_q), kcb, kco,
                             vcb, vco, G.arena, BOFF(G.o_qg),
                             G.arena, BOFF(G.o_o), (uint32_t)H,
                             (uint32_t)HD, (uint32_t)kvdim, akeys,
                             (uint32_t)(H / KVH),
                             1.0f / sqrtf((float)HD))) {
        /* fused scores+softmax+av+gate done */
    } else {
        const int gqa = gqa_ok_base && akeys >= (uint32_t)gqa_min;
        if (gqa) {
            if (!q4m_attn_scores_gqa(G.arena, BOFF(G.o_q), kcb, kco,
                                     G.arena, BOFF(G.o_scores), G.arena,
                                     seloff, (uint32_t)H,
                                     (uint32_t)HD, (uint32_t)kvdim, akeys,
                                     (uint32_t)gq, 1.0f / sqrtf((float)HD),
                                     idx_mode))
                return 0;
        } else if (!q35m_scores(G.arena, BOFF(G.o_q), kcb, kco,
                                G.arena, BOFF(G.o_scores), (uint32_t)H,
                                (uint32_t)HD, (uint32_t)kvdim, akeys,
                                (uint32_t)(H / KVH), 1.0f / sqrtf((float)HD)))
            return 0;
        if (!q35m_softmax(G.arena, BOFF(G.o_scores), (uint32_t)H, akeys)) return 0;
        if (gqa) {
            if (!q4m_attn_av_gqa(G.arena, BOFF(G.o_scores), vcb, vco,
                                 G.arena, BOFF(G.o_part), G.arena, seloff,
                                 (uint32_t)H,
                                 (uint32_t)HD, (uint32_t)kvdim, akeys,
                                 (uint32_t)gq, achunk, anchunks, idx_mode))
                return 0;
        } else if (!q35m_av(G.arena, BOFF(G.o_scores), vcb, vco,
                            G.arena, BOFF(G.o_part), (uint32_t)H, (uint32_t)HD,
                            (uint32_t)kvdim, akeys, (uint32_t)(H / KVH),
                            achunk, anchunks))
            return 0;
        if (q4g_fuse_on()) {
            if (!q4m_attn_combine_gate(G.arena, BOFF(G.o_part), G.arena,
                                       BOFF(G.o_o), G.arena, BOFF(G.o_qg),
                                       anchunks, (uint32_t)H, (uint32_t)HD))
                return 0;
        } else {
            if (!q35m_av_combine(G.arena, BOFF(G.o_part), G.arena, BOFF(G.o_o),
                                 anchunks, (uint32_t)H, (uint32_t)HD))
                return 0;
            if (!q35m_attn_gate(G.arena, BOFF(G.o_o), G.arena, BOFF(G.o_qg),
                                (uint32_t)H, (uint32_t)HD))
                return 0;
        }
    }
    if (!q35m_gemv(B->ao.b, B->ao.o, (uint32_t)qdim, (uint32_t)D,
                   G.arena, BOFF(G.o_o), G.arena, BOFF(G.o_blk)))
        return 0;
    return 1;
}

/* Bisecting the expert block. Each part of enc_moe can be left out on its
 * own, which is the only way to say which dispatch holds the time: the whole
 * block is 15.5 ms of a 35.5 ms step, yet asking it for one expert instead of
 * eight does not change the step at all, so the bytes are not what it costs.
 * Values are cached because enc_moe runs 40 times per step. */
enum { Q4G_SKIP_GU = 1, Q4G_SKIP_DN = 2, Q4G_SKIP_SH = 4,
       Q4G_SKIP_CB = 8, Q4G_SKIP_RT = 16,
       Q4G_SKIP_RG = 32, Q4G_SKIP_RK = 64 };
static int q4g_moeskip(void) {
    static int v = -1;
    if (v < 0) {
        v = 0;
        const char *s = getenv("CWICK_Q4_MOE_SKIP");
        if (s) {
            if (strstr(s, "gu")) v |= Q4G_SKIP_GU;
            if (strstr(s, "dn")) v |= Q4G_SKIP_DN;
            if (strstr(s, "sh")) v |= Q4G_SKIP_SH;
            if (strstr(s, "cb")) v |= Q4G_SKIP_CB;
            if (strstr(s, "rt")) v |= Q4G_SKIP_RT;
            if (strstr(s, "rg")) v |= Q4G_SKIP_RG;
            if (strstr(s, "rk")) v |= Q4G_SKIP_RK;
        }
    }
    return v;
}

static int enc_moe(const q4g_layer *B0, const q4_config *c) {
    /* Timing-only diagnostic: every layer reads layer 0's expert windows and
     * tables, so the bound set is two big buffers instead of two per layer.
     * The step is wrong; it exists to separate "how many window buffers are
     * resident" from "how many bytes the kernels read". */
    const q4g_layer *B = getenv("CWICK_Q4_GPU_ONEWIN") ? &G.lay[0] : B0;
    const int E = c->dim, F = c->expert_inter, SF = c->shared_inter;
    const int K = c->top_k, NE = c->n_experts;
    const uint32_t srows_gu = (uint32_t)(F / 128), ncb_gu = (uint32_t)(E / 128);
    const uint32_t srows_d = (uint32_t)(E / 128), ncb_d = (uint32_t)(F / 128);

    const int sk = q4g_moeskip();
    if (!(sk & Q4G_SKIP_RT) && !(sk & Q4G_SKIP_RG)) {
        if (!q35m_gemv(B->router.b, B->router.o, (uint32_t)E, (uint32_t)NE,
                       G.arena, BOFF(G.o_mixed), G.arena, BOFF(G.o_rlog)))
            return 0;
    }
    if (!(sk & Q4G_SKIP_RT) && !(sk & Q4G_SKIP_RK)) {
        if (!q4m_router_topk(G.arena, BOFF(G.o_rlog), G.buf_ids, 0,
                             G.buf_wts, 0, G.buf_selmap, 0, (uint32_t)NE,
                             (uint32_t)K))
            return 0;
    }
    if (getenv("CWICK_Q4_GPU_ROUTERCHECK") && G.dbg_m) {
        /* Recompute this layer's router logits on the host from the arena's
         * own x and the checkpoint's own weights. Agreement means the kernel
         * is fine and the mismatch is in the data; disagreement means the
         * dispatch geometry is wrong for this shape. */
        const q4_mat *rw = &G.dbg_m->layers[G.cur].router;
        const float *xh = G.host + G.o_mixed;
        double worst = 0.0;
        int at = -1;
        if (!q35m_flush()) return 0;
        for (int e = 0; e < NE; e++) {
            double acc = 0.0;
            for (int j = 0; j < E; j++)
                acc += (double)cwick_bf16_to_f32(rw->w[(size_t)e * E + j]) *
                       (double)xh[j];
            double d = fabs(acc - (double)(G.host + G.o_rlog)[e]);
            if (d > worst) { worst = d; at = e; }
            if (e < 3 && G.cur == 0) {
                /* Same dot with the weight read column-major, which is what a
                 * transposed checkpoint layout would amount to. */
                double accT = 0.0;
                for (int j = 0; j < E; j++)
                    accT += (double)cwick_bf16_to_f32(rw->w[(size_t)j * NE + e]) *
                            (double)xh[j];
                fprintf(stderr, "q4g:   e%d gpu %.6f host %.6f transposed %.6f\n",
                        e, (double)(G.host + G.o_rlog)[e], acc, accT);
            }
        }
        fprintf(stderr, "q4g: routercheck L%d worst %.6f at %d (gpu %.6f host %.6f)\n",
                G.cur, worst, at, at >= 0 ? (double)(G.host + G.o_rlog)[at] : 0.0,
                at >= 0 ? (double)(G.host + G.o_rlog)[at] : 0.0);
        /* The kernel's own selection, against a host top-k over the logits the
         * GPU just produced. The logits comparison above cannot see this: the
         * selection is the part that was rewritten, and it is the part every
         * expert dispatch downstream depends on. Ids must match exactly, and
         * the weights to float precision. Ties go to the lower id, the same
         * rule the kernel keeps. */
        {
            const float *lg = G.host + G.o_rlog;
            double mx = -1e30;
            for (int e = 0; e < NE; e++) if ((double)lg[e] > mx) mx = (double)lg[e];
            double pr[256], pv[8];
            int pid[8], bad = 0;
            for (int e = 0; e < NE; e++) pr[e] = exp((double)lg[e] - mx);
            for (int k = 0; k < K && k < 8; k++) { pv[k] = -1.0; pid[k] = -1; }
            for (int e = 0; e < NE; e++) {
                if (pr[e] <= pv[K - 1]) continue;
                int p = K - 1;
                while (p > 0 && pr[e] > pv[p - 1]) { pv[p] = pv[p - 1]; pid[p] = pid[p - 1]; p--; }
                pv[p] = pr[e]; pid[p] = e;
            }
            double used = 0.0;
            for (int k = 0; k < K && k < 8; k++) used += pv[k];
            for (int k = 0; k < K && k < 8; k++) {
                if (G.ids_host[k] != pid[k]) bad++;
                const double want = used > 0.0 ? pv[k] / used : 0.0;
                if (fabs(want - (double)G.wts_host[k]) > 1e-6) bad++;
                if (bad && bad < 3)
                    fprintf(stderr, "q4g:   slot %d gpu id %d w %.6f  host id %d w %.6f\n",
                            k, G.ids_host[k], (double)G.wts_host[k], pid[k], want);
            }
            fprintf(stderr, "q4g: topkcheck L%d %s (K=%d, sum %.6f)\n",
                    G.cur, bad ? "MISMATCH" : "ok", K, used);
        }
        if (!q35m_begin()) return 0;
    }
    if (g_sd_on || getenv("CWICK_Q4_GPU_DUMP_STAGE")) {
        float idsf[64], wtsf[64];
        if (!q35m_flush()) return 0;
        q4g_sdump("rlog", G.host + G.o_rlog, NE);
        for (int i = 0; i < K && i < 64; i++) idsf[i] = (float)G.ids_host[i];
        for (int i = 0; i < K && i < 64; i++) wtsf[i] = G.wts_host[i];
        q4g_sdump("sel", idsf, K);
        q4g_sdump("wts", wtsf, K);
        if (!q35m_begin()) return 0;
    }
    const int fuse_gu = q4g_fuse_on() && !getenv("CWICK_Q4_MOE16") && !(sk & Q4G_SKIP_GU);
    if (!(sk & Q4G_SKIP_GU)) {
        if (fuse_gu) {
            if (!q4m_moe_gemv_gu(B->guw.b, B->guw.o, B->gus.b, B->gus.o,
                                 G.buf_ids, 0, G.arena, BOFF(G.o_mixed),
                                 G.arena, BOFF(G.o_eg),
                                 B->wog.b, B->wog.o, B->sou.b, B->sou.o,
                                 B->wou.b, B->wou.o, B->sou2.b, B->sou2.o,
                                 (uint32_t)E, (uint32_t)F, srows_gu, ncb_gu,
                                 (uint32_t)K))
                return 0;
        } else {
            if (!q4m_moe_gemv(B->guw.b, B->guw.o, B->gus.b, B->gus.o, G.buf_ids, 0,
                              G.arena, BOFF(G.o_mixed), G.arena, BOFF(G.o_eg),
                              B->wog.b, B->wog.o, B->sou.b, B->sou.o, (uint32_t)E,
                              (uint32_t)F, srows_gu, ncb_gu, (uint32_t)K, 0u))
                return 0;
            if (!q4m_moe_gemv(B->guw.b, B->guw.o, B->gus.b, B->gus.o, G.buf_ids, 0,
                              G.arena, BOFF(G.o_mixed), G.arena, BOFF(G.o_eu),
                              B->wou.b, B->wou.o, B->sou2.b, B->sou2.o, (uint32_t)E,
                              (uint32_t)F, srows_gu, ncb_gu, (uint32_t)K, 0u))
                return 0;
        }
    }
    if (getenv("CWICK_Q4_GPU_MOECHECK") && G.dbg_m) {
        const q4_layer *Lh = &G.dbg_m->layers[G.cur];
        float *dst = (float *)cwick_xmalloc((size_t)F * sizeof(float));
        const float *xh = G.host + G.o_mixed;
        if (!q35m_flush()) return 0;
        for (int i = 0; i < K; i++) {
            const q4_expert *ex = &Lh->experts[G.ids_host[i]];
            double acc = 0.0;
            cwick_gemv_fp8(dst, E, F, xh, ex->up, ex->up_s, ex->ncb);
            for (int f = 0; f < F; f++) {
                double d = fabs((double)dst[f] -
                                (double)(G.host + G.o_eu)[(size_t)i * F + f]);
                if (d > acc) acc = d;
            }
            fprintf(stderr, "q4g: upcheck  L%d slot %d id %d maxdiff %.6f\n",
                    G.cur, i, G.ids_host[i], acc);
        }
        free(dst);
        if (!q35m_begin()) return 0;
    }
    if (getenv("CWICK_Q4_GPU_MOECHECK") && G.dbg_m) {
        /* Host recompute of the gate projection for every slot, from the same
         * x and the same checkpoint tensors, to see whether the kernel picked
         * the expert the router asked for. */
        const q4_layer *Lh = &G.dbg_m->layers[G.cur];
        float *dst = (float *)cwick_xmalloc((size_t)F * sizeof(float));
        const float *xh = G.host + G.o_mixed;
        if (!q35m_flush()) return 0;
        for (int i = 0; i < K; i++) {
            const q4_expert *ex = &Lh->experts[G.ids_host[i]];
            double acc = 0.0;
            cwick_gemv_fp8(dst, E, F, xh, ex->gate, ex->gate_s, ex->ncb);
            for (int f = 0; f < F; f++) {
                double d = fabs((double)dst[f] -
                                (double)(G.host + G.o_eg)[(size_t)i * F + f]);
                if (d > acc) acc = d;
            }
            fprintf(stderr, "q4g: moecheck L%d slot %d id %d maxdiff %.6f\n",
                    G.cur, i, G.ids_host[i], acc);
        }
        free(dst);
        if (!q35m_begin()) return 0;
    }
    if (!fuse_gu && !(sk & Q4G_SKIP_GU) &&
        !q35m_silu_mul(G.arena, BOFF(G.o_eg), G.arena, BOFF(G.o_eu),
                       (uint32_t)(K * F)))
        return 0;
    const int fuse_sh2 = q4g_fuse_on() &&
                         !(sk & (Q4G_SKIP_CB | Q4G_SKIP_SH | Q4G_SKIP_DN)) &&
                         !getenv("CWICK_Q4_NO_SHC") &&
                         !getenv("CWICK_Q4_NO_SHCDOWN");
    if (!(sk & Q4G_SKIP_DN) && !fuse_sh2 &&
        !q4m_moe_gemv(B->dw.b, B->dw.o, B->ds.b, B->ds.o, G.buf_ids, 0,
                      G.arena, BOFF(G.o_eg), G.arena, BOFF(G.o_ey),
                      B->wod.b, B->wod.o, B->sod.b, B->sod.o, (uint32_t)F,
                      (uint32_t)E, srows_d, ncb_d, (uint32_t)K, (uint32_t)F))
        return 0;
    if (getenv("CWICK_Q4_GPU_MOECHECK") && G.dbg_m) {
        const q4_layer *Lh = &G.dbg_m->layers[G.cur];
        float *run = (float *)cwick_xmalloc((size_t)F * sizeof(float));
        float *dst = (float *)cwick_xmalloc((size_t)E * sizeof(float));
        if (!q35m_flush()) return 0;
        for (int i = 0; i < K; i++) {
            const q4_expert *ex = &Lh->experts[G.ids_host[i]];
            /* Drive the reference with the GPU's own post-SiLU input, so this
             * isolates the down projection from everything upstream. */
            memcpy(run, G.host + G.o_eg + (size_t)i * F, (size_t)F * sizeof(float));
            double acc = 0.0;
            cwick_gemv_fp8(dst, F, E, run, ex->down, ex->down_s, ex->down_ncb);
            for (int f = 0; f < E; f++) {
                double d = fabs((double)dst[f] -
                                (double)(G.host + G.o_ey)[(size_t)i * E + f]);
                if (d > acc) acc = d;
            }
            fprintf(stderr, "q4g: downcheck L%d slot %d id %d maxdiff %.6f\n",
                    G.cur, i, G.ids_host[i], acc);
        }
        free(run); free(dst);
        if (!q35m_begin()) return 0;
    }

    /* shared expert: bf16, and its scalar gate is a plain dot product */
    if (!(sk & Q4G_SKIP_SH)) {
        if (q4g_fuse_on()) {
            if (!q4m_gemv2_gu(B->shg.b, B->shg.o, B->shu.b, B->shu.o,
                              G.arena, BOFF(G.o_mixed), G.arena,
                              BOFF(G.o_shg), G.arena, BOFF(G.o_mixed),
                              B->shgw.b, B->shgw.o, G.arena, BOFF(G.o_sgate),
                              (uint32_t)E, (uint32_t)SF, (uint32_t)E))
                return 0;
        } else {
            if (!q35m_gemv(B->shg.b, B->shg.o, (uint32_t)E, (uint32_t)SF,
                           G.arena, BOFF(G.o_mixed), G.arena, BOFF(G.o_shg)))
                return 0;
            if (!q35m_gemv(B->shu.b, B->shu.o, (uint32_t)E, (uint32_t)SF,
                           G.arena, BOFF(G.o_mixed), G.arena, BOFF(G.o_shu)))
                return 0;
            if (!q35m_silu_mul(G.arena, BOFF(G.o_shg), G.arena, BOFF(G.o_shu),
                               (uint32_t)SF))
                return 0;
        }
        if (fuse_sh2) {
            if (!q4m_moe_shared_combine2(G.arena, BOFF(G.o_shg),
                                         B->shd.b, B->shd.o,
                                         G.arena, BOFF(G.o_mixed),
                                         G.arena, BOFF(G.o_sgate),
                                         G.arena, BOFF(G.o_blk),
                                         B->dw.b, B->dw.o, B->ds.b, B->ds.o,
                                         G.buf_ids, 0,
                                         G.arena, BOFF(G.o_eg),
                                         B->wod.b, B->wod.o,
                                         B->sod.b, B->sod.o, G.buf_wts, 0,
                                         (uint32_t)SF, (uint32_t)E,
                                         (uint32_t)K, (uint32_t)F,
                                         (uint32_t)ncb_d))
                return 0;
            return 1;
        }
        if (q4g_fuse_on() && !(sk & Q4G_SKIP_CB) && !getenv("CWICK_Q4_NO_SHC")) {
            if (!q4m_moe_shared_combine(G.arena, BOFF(G.o_shg),
                                        B->shd.b, B->shd.o,
                                        G.arena, BOFF(G.o_mixed),
                                        B->shgw.b, B->shgw.o,
                                        G.arena, BOFF(G.o_ey), G.buf_wts, 0,
                                        G.arena, BOFF(G.o_blk),
                                        (uint32_t)SF, (uint32_t)E,
                                        (uint32_t)K))
                return 0;
            return 1;
        }
        if (!q35m_gemv(B->shd.b, B->shd.o, (uint32_t)SF, (uint32_t)E,
                       G.arena, BOFF(G.o_shg), G.arena, BOFF(G.o_shy)))
            return 0;
        if (!q4m_dot(G.arena, BOFF(G.o_mixed), B->shgw.b, B->shgw.o, G.arena,
                     BOFF(G.o_sgate), (uint32_t)E))
            return 0;
    }
    if (g_sd_on || getenv("CWICK_Q4_GPU_DUMP_STAGE")) {
        if (!q35m_flush()) return 0;
        q4g_sdump("shy", G.host + G.o_shy, E);
        q4g_sdump("sgate", G.host + G.o_sgate, 1);
        q4g_sdump("ey", G.host + G.o_ey, K * E);
        if (!q35m_begin()) return 0;
    }
    if (!(sk & Q4G_SKIP_CB) &&
        !q4m_moe_combine(G.arena, BOFF(G.o_ey), G.buf_wts, 0, G.arena,
                         BOFF(G.o_shy), G.arena, BOFF(G.o_sgate), G.arena,
                         BOFF(G.o_blk), (uint32_t)E, (uint32_t)K))
        return 0;
    return 1;
}

/* The one place a step touches the host. PLE hashes the token history, which
 * is host state (a ring of ids and an EOS cut), so its n-gram rows are not
 * something the GPU can derive. The residual is copied out, the layer runs on
 * the CPU, and the copy goes back -- 64 KiB, twice per token. */
static int enc_ple_split(q4_model *m, q4_layer *L, int l, int32_t id) {
    if (!q35m_flush()) return 0;
    q4g_normcheck(m, "ple-pre", 2);
    const int HD = m->cfg.dim * m->cfg.hc_count;
    float *R = G.host + G.o_R;
    memcpy(m->R, R, (size_t)HD * sizeof(float));
    q4_ple_layer_host(m, L, l, id, m->R);
    q4g_normcheck(m, "ple-host", 2);
    memcpy(R, m->R, (size_t)HD * sizeof(float));
    q4g_sdump("ple2", R, HD);
    return q35m_begin();
}

/* GPU PLE layer: the host hashed the history and gathered the embedding rows
 * before the command buffer opened; here the two projections, three grouped
 * norms, the stream gate and the dilated conv run as ordinary dispatches in
 * the same buffer, so the layer never needs a flush or a host round trip. */
static int enc_ple_gpu(q4_model *m, int l) {
    const q4_config *c = &m->cfg;
    const int E = c->dim, HC = c->hc_count, HD = E * HC;
    const q4g_layer *B = &G.lay[l];
    if (!q4m_gemv_multi(G.arena, 0, G.buf_ple_emb, 0,
                        B->pk.b, B->pk.o, (uint32_t)HD, BOFF(G.o_ple_key),
                        B->pv.b, B->pv.o, (uint32_t)E, BOFF(G.o_ple_val),
                        NULL, 0, 0, 0, NULL, 0, 0, 0,
                        (uint32_t)E, 0u, 1.0f))
        return 0;
    if (!q4m_hc_rms(G.arena, BOFF(G.o_ple_key), G.buf_normall,
                    BOFF(G.off_ple_kn), G.arena, BOFF(G.o_ple_keyn),
                    (uint32_t)E, (uint32_t)E, c->rms_eps, (uint32_t)HC))
        return 0;
    if (!q4m_hc_rms(G.arena, BOFF(G.o_R), G.buf_normall,
                    BOFF(G.off_ple_qn), G.arena, BOFF(G.o_ple_query),
                    (uint32_t)E, (uint32_t)E, c->rms_eps, (uint32_t)HC))
        return 0;
    if (!q4m_ple_gate(G.arena, BOFF(G.o_ple_keyn), G.arena,
                      BOFF(G.o_ple_query), G.arena, BOFF(G.o_ple_val),
                      G.arena, BOFF(G.o_ple_gated), (uint32_t)E, (uint32_t)HC))
        return 0;
    if (!q4m_hc_rms(G.arena, BOFF(G.o_ple_gated), G.buf_normall,
                    BOFF(G.off_ple_cn), G.arena, BOFF(G.o_ple_normed),
                    (uint32_t)E, (uint32_t)E, c->rms_eps, (uint32_t)HC))
        return 0;
    if (!q4m_ple_conv(G.arena, BOFF(G.o_ple_normed),
                      B->pconv.b, B->pconv.o, B->phist.b, B->phist.o,
                      G.arena, BOFF(G.o_ple_gated), G.arena, BOFF(G.o_R),
                      (uint32_t)HD, 4u, 3u, 9u))
        return 0;
    return 1;
}

/* Health of the residual bank, read back through the shared arena. A step that
 * produces NaN logits gives no clue which layer did it, and the arena's
 * intermediate contents are only visible once a command buffer has landed --
 * so this is a helper for the split mode below, not something the step needs
 * in production. */
static void q4g_dump_R(const char *where, int l, int n) {
    const int HD = G.c->dim * G.c->hc_count;
    const float *R = G.host + G.o_R;
    int nans = 0, infs = 0;
    double maxabs = 0.0;
    for (int i = 0; i < HD; i++) {
        float v = R[i];
        if (v != v) nans++;
        else if (v > 3.4e38f || v < -3.4e38f) infs++;
        else if (fabs((double)v) > maxabs) maxabs = fabs((double)v);
    }
    fprintf(stderr, "q4g: %s layer %d/%d R: nan %d inf %d max|%g| first %.6f\n",
            where, l, n, nans, infs, maxabs, (double)R[0]);
    fflush(stderr);
}

/* Golden-vector dump for a layer-by-layer comparison against the CPU path.
 * The arena is shared memory, so a layer's residual is only readable once the
 * command buffer that wrote it has landed -- run with CWICK_Q4_GPU_SPLIT=1 so
 * every layer gets its own commit. */
static FILE *g_rdump;
static int   g_rdump_ready;
static void q4g_dump_write(const float *R, int n) {
    if (!g_rdump_ready) {
        g_rdump_ready = 1;
        const char *p = getenv("CWICK_Q4_GPU_DUMP");
        if (p && p[0]) g_rdump = fopen(p, "wb");
    }
    if (g_rdump) fwrite(R, sizeof(float), (size_t)n, g_rdump);
}

/* Per-stage golden dump, for pointing a CPU/GPU mismatch at one dispatch.
 * Files are named <prefix>.<tag> and each holds one block per layer. */
static struct { const char *tag; FILE *fp; int tried; } g_sd[24];
static void q4g_sdump(const char *tag, const float *p, int n) {
    if (g_sd_on < 0) {
        const char *pfx = getenv("CWICK_Q4_GPU_DUMP_STAGE");
        g_sd_on = pfx && pfx[0];
    }
    if (!g_sd_on) return;
    for (int i = 0; i < 24; i++) {
        if (g_sd[i].tag && strcmp(g_sd[i].tag, tag) != 0) continue;
        if (!g_sd[i].tag) {
            if (i == 23) return;
            const char *pfx = getenv("CWICK_Q4_GPU_DUMP_STAGE");
            char path[512];
            snprintf(path, sizeof(path), "%s.%s", pfx, tag);
            g_sd[i].tag = tag;
            g_sd[i].fp = fopen(path, "wb");
            if (!g_sd[i].fp) { g_sd[i].tried = 1; return; }
        }
        if (g_sd[i].fp) fwrite(p, sizeof(float), (size_t)n, g_sd[i].fp);
        return;
    }
}

/* One-shot stage dump for the first layer: a NaN anywhere in the step is
 * otherwise only visible after the head, and nothing upstream of it says
 * which of the twenty dispatches introduced it. */
static void q4g_dbg(const char *tag, const float *p, int n) {
    int nans = 0, infs = 0;
    float mx = 0.0f;
    for (int i = 0; i < n; i++) {
        float v = p[i];
        if (v != v) nans++;
        else {
            if (v > 3.4e38f || v < -3.4e38f) infs++;
            if (fabsf(v) > mx) mx = fabsf(v);
        }
    }
    fprintf(stderr, "q4g:   %-10s n=%-6d nan %d inf %d max|%g| first %.6f\n",
            tag, n, nans, infs, (double)mx, (double)p[0]);
    fflush(stderr);
}

/* Row-by-row summary of the conv windows of the first few layers, read at each
 * command-buffer boundary. The step's residual matches the CPU bit for bit
 * while a layer's conv window does not, which can only mean the window was
 * written after the kernels that read it -- so the question is *which*
 * boundary changes a row, and this answers that without a second dump path. */
static void q4g_cstprobe(q4_model *m, int l, int64_t pos) {
    if (!getenv("CWICK_Q4_GPU_CSTPROBE")) return;
    const q4_config *c = &m->cfg;
    const int qkv = 2 * c->lin_k_heads * c->lin_k_dim +
                    c->lin_v_heads * c->lin_v_dim;
    fprintf(stderr, "q4g: cst after L%d", l);
    for (int t = 0; t < 3 && t < c->n_layers; t++) {
        if (!c->is_linear[t]) continue;
        fprintf(stderr, " | L%d", t);
        for (int r = 0; r < c->conv_kernel; r++) {
            const float *p = m->conv_state[t] + (size_t)r * qkv;
            double ss = 0.0;
            for (int i = 0; i < qkv; i++) ss += (double)p[i] * p[i];
            fprintf(stderr, " %.5f", sqrt(ss / qkv));
        }
    }
    /* A full-attention layer's last written row: same question, different
     * buffer. Which boundary changes it separates "written wrong" from
     * "written right and then overwritten by a later dispatch". */
    if (getenv("CWICK_Q4_GPU_KCPROBE")) {
        const size_t row = (size_t)c->n_kv_heads * c->head_dim;
        for (int t = 0; t < c->n_layers; t++) {
            if (c->is_linear[t]) continue;
            const float *k = m->kcache[t] + (size_t)pos * row;
            const float *v = m->vcache[t] + (size_t)pos * row;
            double sk = 0.0, sv = 0.0;
            for (size_t i = 0; i < row; i++) {
                sk += (double)k[i] * k[i];
                sv += (double)v[i] * v[i];
            }
            fprintf(stderr, " | k%d %.5f/%.5f", t, sqrt(sk / row),
                    sqrt(sv / row));
        }
    }
    fprintf(stderr, "\n");
    fflush(stderr);
}

/* ------------------------------------------------------------------ */
/* the step                                                            */
/* ------------------------------------------------------------------ */
int q4_gpu_step(q4_model *m, int32_t id, int64_t pos, float *logits) {
    if (!G.ready || G.m != m || !logits) return 0;
    const q4_config *c = &m->cfg;
    if (id < 0 || id >= c->vocab) return 0;
    if (pos < 0 || pos >= c->max_seq) return 0;
    const int E = c->dim, HC = c->hc_count, HD = E * HC;
    G.dbg_m = m;
    if (getenv("CWICK_Q4_STATE_TRACE"))
        fprintf(stderr, "q4: step gpu pos %lld id %d\n", (long long)pos, id);
    q4g_normcheck(m, "step-in", 2);
    if (getenv("CWICK_Q4_GPU_WEIGHTREFRESH")) q4g_refresh_small();
    if (getenv("CWICK_Q4_GPU_WEIGHTREFRESH2")) {
        if (!q35m_sync()) return 0;
        q4g_refresh_small();
    }
    const int plel = c->ple_layer >= 0 && c->ple_layer < G.n_lay &&
                     m->layers[c->ple_layer].has_ple ? c->ple_layer : -1;
    const int gpu_ple = plel >= 0 && q4g_fuse_on() &&
                        !getenv("CWICK_Q4_GPU_NOPLE") &&
                        !getenv("CWICK_Q4_PLE_HOST");
    if (gpu_ple)
        q4_ple_emb_host(m, &m->layers[plel], id, G.host_ple_emb);

    if (!q35m_begin()) return 0;
    for (int s = 0; s < HC; s++) {
        if (!q35m_embed(G.embed.b, G.embed.o, G.arena,
                        BOFF(G.o_R + (size_t)s * E), (uint32_t)E,
                        (uint32_t)id)) {
            q35m_abort();
            return 0;
        }
    }
    if (g_sd_on || getenv("CWICK_Q4_GPU_DUMP_STAGE")) {
        if (!q35m_flush()) return 0;
        q4g_sdump("R0", G.host + G.o_R, E * HC);
        if (!q35m_begin()) return 0;
    }
    q4g_normcheck(m, "after-embed", 2);
    if (getenv("CWICK_Q4_GPU_LAYERTRACE")) {
        if (!q35m_flush()) return 0;
        q4g_dbg("embed", G.host + G.o_R, E * HC);
        if (!q35m_begin()) return 0;
    }

    int n_lay = G.n_lay;
    /* Bisecting aid: a partial depth is not a valid step (the head then reads
     * a residual that never finished), so this exists only to find which
     * layer first breaks an encode. Unset in production. */
    if (getenv("CWICK_Q4_GPU_LAYERS")) n_lay = atoi(getenv("CWICK_Q4_GPU_LAYERS"));
    if (n_lay > G.n_lay) n_lay = G.n_lay;
    /* Layer-granularity trace, for a crash that bisecting by depth only
     * narrows to a range: stderr is unbuffered, so the last line printed is
     * the layer the encode died in. */
    const int ltrace = getenv("CWICK_Q4_GPU_LAYERTRACE") != NULL;
    /* Landing the step every `split` layers.
     *
     * This is not a safety valve, it is the schedule. A command buffer has a
     * resource budget the driver does not publish, and 40 layers of Qwen4 bind
     * about 1300 distinct buffers -- the step was refused at commit
     * ("Insufficient Memory") at 28 layers and above, while 24 layers (800
     * buffers) committed fine. Ten layers per command buffer puts each one at
     * roughly 330, a third of the observed ceiling.
     *
     * What it costs is one commit+wait per boundary, and nothing else: the
     * arena and the caches are the same device buffers across the split, so no
     * data moves and no state is saved. A round trip on this machine measures
     * 84 us (see the file header), so four boundaries are ~0.3 ms against a
     * step that has to fit in 33 ms.
     *
     * CWICK_Q4_GPU_SPLIT=1 also makes the step a diagnostic: each layer's
     * residual becomes readable, which is how a NaN gets pinned to the layer
     * that introduced it. */
    /* Ten layers per command buffer. This used to be 1, on the belief that a
     * multi-layer grouping changed the arithmetic: a second layer in the same
     * command buffer read the residual bank as it was one layer earlier (8% of
     * the residual at layer 3, 16 units of 20 by layer 39). That symptom was
     * the wrap cache's absence, not the grouping -- two binds of the same
     * bytes produced two MTLBuffer objects, and Metal orders per object. With
     * wraps cached by address, every conv/SSM/KV snapshot of a 40-layer
     * single-command-buffer step is byte-identical to the CPU's, so the only
     * thing the split still buys is fewer commit+wait round trips: 40 of them
     * cost 0.2 ms each (8 ms on a 50 ms step). Ten puts ~330 dispatches per
     * command buffer against the driver's observed ceiling. */
    int split = 10;
    if (getenv("CWICK_Q4_GPU_SPLIT")) split = atoi(getenv("CWICK_Q4_GPU_SPLIT"));
    if (split < 1) split = 0;
    const char *sv = getenv("CWICK_Q4_GPU_STAGE");
    const int stage_at = sv ? atoi(sv) : -1;   /* which layer to dump */
    const int stage = stage_at >= 0;
    /* Timing-only diagnostic: skip the routed + shared expert block. The
     * step is then wrong, but it is the only way to measure what the
     * expert windows cost the driver without editing the schedule. */
    const int nomoe = getenv("CWICK_Q4_GPU_NOMOE") != NULL;
    const int skipp = getenv("CWICK_Q4_GPU_SKIPPART")
                          ? atoi(getenv("CWICK_Q4_GPU_SKIPPART")) : 0;
    const int vd_g = c->lin_v_heads * c->lin_v_dim;
    const int K_g = c->top_k;
    /* Where the step's time goes, in two numbers that the Tq lines cannot
     * separate: the host-side encoding of the whole step (t0..t1) and the wait
     * for the GPU plus the logits copy that follows it (t1..t2). Printed only
     * under CWICK_METAL_TIME. */
    struct timespec ts0, ts1, ts2;
    const int step_timed = getenv("CWICK_METAL_TIME") != NULL;
    if (step_timed) clock_gettime(CLOCK_MONOTONIC, &ts0);
    for (int l = 0; l < n_lay; l++) {
        q4g_layer *B = &G.lay[l];
        g_cur_layer = l;
        q4_layer *L = &m->layers[l];
        G.o_mixed = G.o_mixbase + (size_t)(2 * l) * (size_t)E;
        if (ltrace) {
            fprintf(stderr, "q4g: layer %d %s%s\n", l,
                    L->is_linear ? "linear" : "full", L->has_ple ? " ple" : "");
            fflush(stderr);
        }
        if (!B->ok) { q35m_abort(); return 0; }
        if (L->has_ple && !getenv("CWICK_Q4_GPU_NOPLE")) {
            if (gpu_ple) {
                if (!enc_ple_gpu(m, l)) { q35m_abort(); return 0; }
            } else if (!enc_ple_split(m, L, l, id)) {
                q35m_abort();
                return 0;
            }
        }
        if (getenv("CWICK_Q4_GPU_WONLY") &&
            !strcmp(getenv("CWICK_Q4_GPU_WONLY"), "layer-top") &&
            !q4g_wcheck(m, "layer-top")) return 0;
        if ((getenv("CWICK_Q4_GPU_WONLY") &&
             !strcmp(getenv("CWICK_Q4_GPU_WONLY"), "layer-top")) ||
            (getenv("CWICK_Q4_GPU_WALSO") &&
             !strcmp(getenv("CWICK_Q4_GPU_WALSO"), "layer-top")))
            q4g_projprobe("layer-top");
        if (l <= 1) { char tg[32]; snprintf(tg, sizeof(tg), "L%d-top", l);
                      q4g_normcheck(m, tg, 2); }
        /* attention stream */
        const int fuse_path = q4g_fuse_on();
        if (!(skipp & 1) &&
            !enc_hc_mix(B, &B->hc_an, &B->hc_ad, &B->hc_au, &B->hc_ai,
                        G.o_xn, G.o_mixed, c,
                        fuse_path && l > 0)) { q35m_abort(); return 0; }
        if (getenv("CWICK_Q4_GPU_MIXTRACE") && l <= 1) {
            if (!q35m_flush()) return 0;
            q4g_normcheck(m, "post-amix", 2);
            if (!q35m_begin()) return 0;
        }
        if (g_sd_on || getenv("CWICK_Q4_GPU_DUMP_STAGE")) {
            if (!q35m_flush()) return 0;
            q4g_sdump("amix", G.host + G.o_mixed, E);
            if (!q35m_begin()) return 0;
        }
        if (stage && l == stage_at) {
            if (!q35m_flush()) return 0;
            q4g_dbg("mix", G.host + G.o_mixed, E);
            q4g_dbg("xn", G.host + G.o_xn, E * HC);
            q4g_dbg("gate", G.host + G.o_gate, E * HC);
            if (!q35m_begin()) return 0;
        }
        if (L->is_linear) {
            if (!(skipp & 2) && !enc_linear(B, c, pos)) { q35m_abort(); return 0; }
            if (stage && l == stage_at) {
                if (!q35m_flush()) return 0;
                q4g_dbg("blk", G.host + G.o_blk, E);
                q4g_dbg("o", G.host + G.o_o, vd_g);
                if (!q35m_begin()) return 0;
            }
        } else {
            if (!(skipp & 2) && !getenv("CWICK_Q4_GPU_SKIPFULL") &&
                !enc_full(B, c, pos)) { q35m_abort(); return 0; }
            if (stage && l == stage_at) {
                if (!q35m_flush()) return 0;
                q4g_dbg("blk", G.host + G.o_blk, E);
                if (!q35m_begin()) return 0;
            }
        }
        if (getenv("CWICK_Q4_GPU_MIXTRACE") && l <= 1) {
            if (!q35m_flush()) return 0;
            q4g_normcheck(m, "post-lin", 2);
            if (!q35m_begin()) return 0;
        }
        if (g_sd_on || getenv("CWICK_Q4_GPU_DUMP_STAGE")) {
            if (!q35m_flush()) return 0;
            q4g_sdump("blk", G.host + G.o_blk, E);
            if (l <= 1) q4g_normcheck(m, "post-blk", 2);
            if (!q35m_begin()) return 0;
        }
        if (getenv("CWICK_Q4_GPU_MIXTRACE") && l <= 1) {
            if (!q35m_flush()) return 0;
            q4g_normcheck(m, "pre-comb", 2);
            if (!q35m_begin()) return 0;
        }
        if (!fuse_path &&
            !q4m_hc_combine(G.arena, BOFF(G.o_R), G.arena, BOFF(G.o_blk),
                            G.arena, BOFF(G.o_inj), (uint32_t)E,
                            (uint32_t)HC)) { q35m_abort(); return 0; }
        if (getenv("CWICK_Q4_GPU_MIXTRACE") && l <= 1) {
            if (!q35m_flush()) return 0;
            q4g_normcheck(m, "post-comb", 2);
            if (!q35m_begin()) return 0;
        }
        if (stage && l == stage_at) {
            if (!q35m_flush()) return 0;
            q4g_dbg("R1", G.host + G.o_R, E * HC);
            if (!q35m_begin()) return 0;
        }
        /* ffn stream: its own slot, for the same reason the attention stream
         * has one -- a second write to an address already read in this command
         * buffer is the shape that goes stale. */
        G.o_mixed = G.o_mixbase + (size_t)(2 * l + 1) * (size_t)E;
        if (!q4g_wcheck(m, "layer-mid")) { q35m_abort(); return 0; }
        if (!(skipp & 1) &&
            !enc_hc_mix(B, &B->hc_fn, &B->hc_fd, &B->hc_fu, &B->hc_fi,
                        G.o_xn, G.o_mixed, c, fuse_path)) { q35m_abort(); return 0; }
        if (g_sd_on || getenv("CWICK_Q4_GPU_DUMP_STAGE")) {
            if (!q35m_flush()) return 0;
            q4g_sdump("fmix", G.host + G.o_mixed, E);
            if (!q35m_begin()) return 0;
        }
        G.dbg_m = m; G.cur = l;
        q4g_normcheck(m, "pre-moe", 2);
        if (!nomoe && !enc_moe(B, c)) { q35m_abort(); return 0; }
        q4g_normcheck(m, "post-moe", 2);
        if (g_sd_on || getenv("CWICK_Q4_GPU_DUMP_STAGE")) {
            if (!q35m_flush()) return 0;
            q4g_sdump("moe", G.host + G.o_blk, E);
            if (!q35m_begin()) return 0;
        }
        if (stage && l == stage_at) {
            if (!q35m_flush()) return 0;
            q4g_dbg("moe", G.host + G.o_blk, E);
            q4g_dbg("eg", G.host + G.o_eg, K_g * c->expert_inter);
            q4g_dbg("eu", G.host + G.o_eu, K_g * c->expert_inter);
            fprintf(stderr, "q4g:   router ids");
            for (int i = 0; i < K_g; i++) fprintf(stderr, " %d", G.ids_host[i]);
            fprintf(stderr, " wts");
            for (int i = 0; i < K_g; i++) fprintf(stderr, " %.4f",
                    (double)G.wts_host[i]);
            fprintf(stderr, "\n");
            q4g_dbg("ey", G.host + G.o_ey, K_g * E);
            q4g_dbg("shy", G.host + G.o_shy, E);
            if (!q35m_begin()) return 0;
        }
        if (!fuse_path &&
            !q4m_hc_combine(G.arena, BOFF(G.o_R), G.arena, BOFF(G.o_blk),
                            G.arena, BOFF(G.o_inj), (uint32_t)E,
                            (uint32_t)HC)) { q35m_abort(); return 0; }
        if (g_sd_on || getenv("CWICK_Q4_GPU_DUMP_STAGE")) {
            if (!q35m_flush()) return 0;
            q4g_sdump("R", G.host + G.o_R, E * HC);
            if (!q35m_begin()) return 0;
        }
        if (split && ((l + 1) % split) == 0 && l + 1 < n_lay) {
            /* A boundary bounds how much one command buffer carries; it does
             * not need the result. Only the probes below read the arena on the
             * host, so the wait is taken only when one of them is armed --
             * otherwise the next group is encoded while this one executes. */
            const int probe = ltrace || q4g_trace() ||
                              getenv("CWICK_Q4_GPU_CSTPROBE") ||
                              getenv("CWICK_Q4_GPU_DUMP") ||
                              getenv("CWICK_Q4_GPU_DUMP_STAGE");
            if (!(probe ? q35m_flush() : q35m_flush_async())) return 0;
            q4g_cstprobe(m, l, pos);
            if (ltrace || q4g_trace()) q4g_dump_R("after", l + 1, n_lay);
            q4g_dump_write(G.host + G.o_R, E * HC);
            if (!q35m_begin()) return 0;
        }
    }

    G.o_mixed = G.o_outmix;
    if (!(skipp & 4)) {
    if (g_rdump || getenv("CWICK_Q4_GPU_DUMP")) {
        /* The mixer overwrites the residual buffers, so the last layer's R has
         * to be landed and copied out before it runs. */
        if (!q35m_flush()) return 0;
        q4g_dump_write(G.host + G.o_R, E * HC);
        if (!q35m_begin()) return 0;
    }

    /* output mixer: normalise the streams, project through the low rank, and
     * fold the streams together with the same sigmoid gate hc_mix uses. */
    if (q4g_fuse_on()) {
        if (!q4m_hc_combine_rms(G.arena, BOFF(G.o_R), G.arena, BOFF(G.o_xn),
                                G.arena, BOFF(G.o_blk), G.arena, BOFF(G.o_inj),
                                G.buf_normall, BOFF(G.off_final_norm),
                                (uint32_t)E, (uint32_t)HC, (uint32_t)E,
                                c->rms_eps)) { q35m_abort(); return 0; }
    } else {
        if (!q4m_hc_combine(G.arena, BOFF(G.o_R), G.arena, BOFF(G.o_blk),
                            G.arena, BOFF(G.o_inj), (uint32_t)E,
                            (uint32_t)HC)) { q35m_abort(); return 0; }
        if (!q4m_hc_rms(G.arena, BOFF(G.o_R), G.buf_normall,
                        BOFF(G.off_final_norm), G.arena, BOFF(G.o_xn),
                        (uint32_t)E, (uint32_t)E, c->rms_eps,
                        (uint32_t)HC)) { q35m_abort(); return 0; }
    }
    if (q4g_fuse_on()) {
        if (!q4m_gemv_multi(G.arena, 0, G.arena, BOFF(G.o_xn),
                            G.ohc_down.b, G.ohc_down.o,
                            (uint32_t)c->hc_lowrank, BOFF(G.o_lo),
                            NULL, 0, 0, 0, NULL, 0, 0, 0, NULL, 0, 0, 0,
                            (uint32_t)HD, 1u, (float)HC))
            { q35m_abort(); return 0; }
        if (!q4m_hc_up_gate_inj(G.ohc_up.b, G.ohc_up.o, G.arena, BOFF(G.o_lo),
                                G.arena, BOFF(G.o_xn), G.arena, BOFF(G.o_tmp),
                                G.arena, BOFF(G.o_mixed), G.arena,
                                BOFF(G.o_inj), (uint32_t)c->hc_lowrank,
                                (uint32_t)E, (uint32_t)HC))
            { q35m_abort(); return 0; }
    } else {
        if (!q35m_gemv(G.ohc_down.b, G.ohc_down.o, (uint32_t)HD,
                       (uint32_t)c->hc_lowrank, G.arena, BOFF(G.o_xn), G.arena,
                       BOFF(G.o_lo))) { q35m_abort(); return 0; }
        if (!q4m_silu_scale(G.arena, BOFF(G.o_lo), (uint32_t)c->hc_lowrank,
                            (uint32_t)HC)) { q35m_abort(); return 0; }
        if (!q35m_gemv(G.ohc_up.b, G.ohc_up.o, (uint32_t)c->hc_lowrank,
                       (uint32_t)HD, G.arena, BOFF(G.o_lo), G.arena,
                       BOFF(G.o_gate))) { q35m_abort(); return 0; }
        if (!q4m_hc_gate(G.arena, BOFF(G.o_gate), G.arena, BOFF(G.o_xn),
                         G.arena, BOFF(G.o_mixed), (uint32_t)E,
                         (uint32_t)HC)) {
            q35m_abort();
            return 0;
        }
    }
    if (stage) {
        if (!q35m_flush()) return 0;
        q4g_dbg("outmix", G.host + G.o_mixed, E);
        if (!q35m_begin()) return 0;
    }
    {
        const uint32_t ph = (uint32_t)(G.head.o & 15u);
        const uint32_t lead = (ph == 8u) ? 4u : (ph == 0u ? 0u : 99u);
        if (lead != 99u && (E % 8) == 0 &&
            getenv("CWICK_Q4_HEAD16") &&
            q4m_head_gemv16(G.head.b, G.head.o, G.arena, BOFF(G.o_mixed),
                            G.arena, BOFF(G.o_logits), (uint32_t)E,
                            (uint32_t)c->vocab, lead)) {
            /* wide 16-byte head gemv */
        } else if (!q35m_gemv(G.head.b, G.head.o, (uint32_t)E,
                              (uint32_t)c->vocab, G.arena, BOFF(G.o_mixed),
                              G.arena, BOFF(G.o_logits))) {
            q35m_abort();
            return 0;
        }
    }
    }
    if (ltrace) {
        fprintf(stderr, "q4g: %d layers encoded, committing\n", n_lay);
        fflush(stderr);
    }
    if (step_timed) clock_gettime(CLOCK_MONOTONIC, &ts1);
    if (!q35m_flush()) return 0;
    struct timespec ts1b;
    if (step_timed) clock_gettime(CLOCK_MONOTONIC, &ts1b);
    if (ltrace) {
        fprintf(stderr, "q4g: committed\n");
        fflush(stderr);
    }
    if (stage) q4g_dbg("logits", G.host + G.o_logits, c->vocab);
    memcpy(logits, G.host + G.o_logits, (size_t)c->vocab * sizeof(float));
    if (step_timed) {
        clock_gettime(CLOCK_MONOTONIC, &ts2);
        double a = (double)(ts1.tv_sec - ts0.tv_sec) +
                   (double)(ts1.tv_nsec - ts0.tv_nsec) * 1e-9;
        double w = (double)(ts1b.tv_sec - ts1.tv_sec) +
                   (double)(ts1b.tv_nsec - ts1.tv_nsec) * 1e-9;
        double b = (double)(ts2.tv_sec - ts1b.tv_sec) +
                   (double)(ts2.tv_nsec - ts1b.tv_nsec) * 1e-9;
        fprintf(stderr, "Tstep encode=%.1fms wait=%.1fms copy=%.1fms "
                        "total=%.1fms\n",
                a * 1e3, w * 1e3, b * 1e3, (a + w + b) * 1e3);
    }
    if (getenv("CWICK_Q4_GPU_QKVPROBE")) {
        /* What the last linear layer's projection actually left in the arena.
         * Comparing it with the conv window that layer wrote separates "the
         * projection was wrong" from "the conv read something else". */
        const int qkv = 2 * c->lin_k_heads * c->lin_k_dim +
                        c->lin_v_heads * c->lin_v_dim;
        double ss = 0.0;
        const float *q = G.host + G.o_qkv;
        for (int i = 0; i < qkv; i++) ss += (double)q[i] * q[i];
        fprintf(stderr, "q4g: qkvprobe arena rms %.5f first %.6f\n",
                sqrt(ss / qkv), (double)q[0]);
    }
    if (getenv("CWICK_Q4_GPU_CSTALL")) {
        /* Every linear layer's conv rows, as rms. A row that holds another
         * layer's qkv has that layer's magnitude, so the numbers identify the
         * writer when two windows disagree. */
        const int qkv = 2 * c->lin_k_heads * c->lin_k_dim +
                        c->lin_v_heads * c->lin_v_dim;
        fprintf(stderr, "q4g: cst-all pos %lld", (long long)pos);
        for (int t = 0; t < c->n_layers; t++) {
            if (!c->is_linear[t]) continue;
            fprintf(stderr, " %d:", t);
            for (int r = 0; r < c->conv_kernel; r++) {
                const float *p = m->conv_state[t] + (size_t)r * qkv;
                double ss = 0.0;
                for (int i = 0; i < qkv; i++) ss += (double)p[i] * p[i];
                fprintf(stderr, "%.4f%s", sqrt(ss / qkv), r + 1 < c->conv_kernel
                        ? "," : "");
            }
        }
        fprintf(stderr, "\n");
        fflush(stderr);
    }
    q4_state_trace(m, pos, "gpu");
    G.steps++;
    g_last_ok = 1;
    if (q4g_trace() && (G.steps <= 8 || (G.steps % 16) == 0)) {
        int best = 0;
        for (int i = 1; i < c->vocab; i++)
            if (logits[i] > logits[best]) best = i;
        CWICK_INFO("q4gpu", "step %llu pos %lld: argmax %d logit %.5f",
                   (unsigned long long)G.steps, (long long)pos, best,
                   (double)logits[best]);
    }
    return 1;
}

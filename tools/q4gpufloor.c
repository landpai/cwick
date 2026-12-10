/* GPU floor for one Qwen4 decode token.
 *
 * The whole-step Metal port is only worth writing if this device can stream one
 * token's weights far below the ~70 ms the CPU step costs today. This probe
 * does not implement the model: it binds the real tensors of every projection a
 * decode token touches, encodes them into command buffers with the existing
 * bridges, and reports GPU time. Data dependencies are ignored on purpose --
 * the result is a *lower bound* for any whole-step shader, not a claim about a
 * working path.
 *
 *   ./tools/q4gpufloor [model-root] [reps]
 *
 * Timed shapes:
 *   fused      every projection of the token, packed into as few command
 *              buffers as the bridges allow (BF16 chunks at 120 items, the FP8
 *              bridge takes all 960 in one).
 *   per-layer  BF16 projections + two FP8 waves per layer: 40 syncs, which is
 *              what a layer-serial shader that keeps CPU logic in the loop
 *              would pay.
 */
#include "cwick.h"
#include "q4.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
}

static int known_reject(const void *w);

typedef struct {
    int items, rejected, buffers;
    size_t bytes;
} batch_stat;

typedef struct {
    void *b;
    int n;
    size_t bytes;
    batch_stat st;
} pump;

/* Matrices the bridge refuses are the same pointers every rep. Remembering
 * them keeps one rejection from poisoning every later window: a refused item
 * makes the bridge mark the whole window bad, and a bad window commits
 * nothing. */
static const void *g_rej[512];
static int g_nrej;

static int known_reject(const void *w) {
    for (int i = 0; i < g_nrej; i++)
        if (g_rej[i] == w) return 1;
    return 0;
}

static void pump_flush(pump *p) {
    if (p->b) {
        int ok = p->n > 0 ? cwick_metal_bf16_batch_end(p->b) : 1;
        if (ok) {
            p->st.items += p->n;
            p->st.bytes += p->bytes;
            p->st.buffers++;
        } else {
            /* Nothing in this window was committed, so nothing was measured. */
            p->st.rejected++;
        }
    }
    p->b = NULL;
    p->n = 0;
    p->bytes = 0;
}

static int pump_add(pump *p, const q4_mat *mat, const float *x, float *out) {
    if (!mat->w || mat->rows <= 0 || mat->cols <= 0) return 1;
    if (known_reject(mat->w)) return 1;
    /* The BF16 bridge carries CWICK_BF16_BATCH_MAX = 128 item slots and marks
     * the whole batch bad past that, so chunk just below it. */
    if (!p->b || p->n >= 120) {
        pump_flush(p);
        p->b = cwick_metal_bf16_batch_begin();
        if (!p->b) return 0;
    }
    if (!cwick_metal_bf16_batch_add(p->b, mat->w, x, out, mat->cols, mat->rows)) {
        if (g_nrej < (int)(sizeof(g_rej) / sizeof(g_rej[0]))) g_rej[g_nrej++] = mat->w;
        p->st.rejected++;
        pump_flush(p);      /* this window is unusable; drop it */
        return 0;
    }
    p->n++;
    p->bytes += (size_t)mat->rows * (size_t)mat->cols * 2u;
    return 1;
}

/* Every staging pointer is sized to the widest shape in the model, so a wrong
 * guess about one projection's rows can never write past its buffer. */
typedef struct {
    float *x_d, *x_hd, *x_rank, *x_f, *x_sf;
    float *o_d, *o_hd, *o_rank, *o_f, *o_sf, *o_vocab;
} buffers;

static void note_mat(const q4_mat *mat, int *maxrows, int *maxcols) {
    if (mat->rows > *maxrows) *maxrows = mat->rows;
    if (mat->cols > *maxcols) *maxcols = mat->cols;
}

/* 0: shape check only.  2: list the matrices the bridge refused at runtime. */
static int g_report_mode;
static int g_skip_n;
static size_t g_skip_bytes;

/* The BF16 bridge refuses items whose k is not a multiple of 8 or whose weight
 * base is not 8-byte aligned. Those are exactly the shapes a whole-step port
 * has to special-case, so name them instead of only counting them. */
static int report_mat(const char *what, int l, const q4_mat *mat) {
    if (!mat->w || mat->rows <= 0 || mat->cols <= 0) return 0;
    if (g_report_mode == 2) {
        if (!known_reject(mat->w)) return 0;
        size_t b = (size_t)mat->rows * (size_t)mat->cols * 2u;
        g_skip_n++;
        g_skip_bytes += b;
        printf("  skip   L%-2d %-12s k=%-5d rows=%-6d %6.2f MiB  base&7=%d\n",
               l, what, mat->cols, mat->rows, (double)b / 1048576.0,
               (int)((uintptr_t)mat->w & 7u));
        return 0;
    }
    if (mat->cols % 8 == 0 && ((uintptr_t)mat->w & 7u) == 0) return 0;
    printf("  reject L%-2d %-12s k=%-5d rows=%-6d k%%8=%d base&7=%d\n",
           l, what, mat->cols, mat->rows, mat->cols % 8,
           (int)((uintptr_t)mat->w & 7u));
    return 1;
}

static int report_layer(const q4_layer *L, int l) {
    int n = 0;
    n += report_mat("hc_attn_down", l, &L->hc_attn_down);
    n += report_mat("hc_attn_up", l, &L->hc_attn_up);
    n += report_mat("hc_ffn_down", l, &L->hc_ffn_down);
    n += report_mat("hc_ffn_up", l, &L->hc_ffn_up);
    if (L->is_linear) {
        n += report_mat("lin_qkv", l, &L->lin_qkv);
        n += report_mat("lin_z", l, &L->lin_z);
        n += report_mat("lin_a", l, &L->lin_a);
        n += report_mat("lin_b", l, &L->lin_b);
        n += report_mat("lin_o", l, &L->lin_o);
    } else {
        n += report_mat("attn_q", l, &L->attn_q);
        n += report_mat("attn_k", l, &L->attn_k);
        n += report_mat("attn_v", l, &L->attn_v);
        n += report_mat("attn_o", l, &L->attn_o);
    }
    n += report_mat("router", l, &L->router);
    n += report_mat("shared_gate", l, &L->shared_gate);
    n += report_mat("shared_up", l, &L->shared_up);
    n += report_mat("shared_down", l, &L->shared_down);
    return n;
}

static void scan_layer(const q4_layer *L, int *maxrows, int *maxcols) {
    note_mat(&L->hc_attn_down, maxrows, maxcols);
    note_mat(&L->hc_attn_up, maxrows, maxcols);
    note_mat(&L->hc_ffn_down, maxrows, maxcols);
    note_mat(&L->hc_ffn_up, maxrows, maxcols);
    if (L->is_linear) {
        note_mat(&L->lin_qkv, maxrows, maxcols);
        note_mat(&L->lin_z, maxrows, maxcols);
        note_mat(&L->lin_a, maxrows, maxcols);
        note_mat(&L->lin_b, maxrows, maxcols);
        note_mat(&L->lin_o, maxrows, maxcols);
    } else {
        note_mat(&L->attn_q, maxrows, maxcols);
        note_mat(&L->attn_k, maxrows, maxcols);
        note_mat(&L->attn_v, maxrows, maxcols);
        note_mat(&L->attn_o, maxrows, maxcols);
    }
    note_mat(&L->router, maxrows, maxcols);
    note_mat(&L->shared_gate, maxrows, maxcols);
    note_mat(&L->shared_up, maxrows, maxcols);
    note_mat(&L->shared_down, maxrows, maxcols);
}

/* The BF16 projections of one layer, minus the experts (they are FP8). */
static void layer_bf16(q4_model *m, int l, pump *p, buffers *c) {
    const q4_layer *L = &m->layers[l];
    pump_add(p, &L->hc_attn_down, c->x_hd, c->o_rank);
    pump_add(p, &L->hc_attn_up, c->x_rank, c->o_hd);
    pump_add(p, &L->hc_ffn_down, c->x_hd, c->o_rank);
    pump_add(p, &L->hc_ffn_up, c->x_rank, c->o_hd);
    if (L->is_linear) {
        pump_add(p, &L->lin_qkv, c->x_d, c->o_d);
        pump_add(p, &L->lin_z, c->x_d, c->o_f);
        pump_add(p, &L->lin_a, c->x_d, c->o_sf);
        pump_add(p, &L->lin_b, c->x_d, c->o_sf);
        pump_add(p, &L->lin_o, c->x_f, c->o_d);
    } else {
        pump_add(p, &L->attn_q, c->x_d, c->o_d);
        pump_add(p, &L->attn_k, c->x_d, c->o_f);
        pump_add(p, &L->attn_v, c->x_d, c->o_f);
        pump_add(p, &L->attn_o, c->x_d, c->o_d);
    }
    pump_add(p, &L->router, c->x_d, c->o_rank);
    pump_add(p, &L->shared_gate, c->x_d, c->o_sf);
    pump_add(p, &L->shared_up, c->x_d, c->o_sf);
    pump_add(p, &L->shared_down, c->x_sf, c->o_d);
}

static q4_expert *pick_expert(q4_model *m, int l, int slot) {
    const q4_layer *L = &m->layers[l];
    if (m->cfg.n_experts <= 0) return NULL;
    /* Deterministic spread, so the probe reads different expert tensors. */
    int idx = (l * 37 + slot * 11 + 7) % m->cfg.n_experts;
    return &L->experts[idx];
}

/* One FP8 wave: gate+up for all top-k experts, or their down projections. */
static void expert_wave(q4_model *m, int l, void *b, buffers *c, int down,
                        batch_stat *st) {
    const int D = m->cfg.dim, F = m->cfg.expert_inter;
    for (int k = 0; k < m->cfg.top_k; k++) {
        q4_expert *ex = pick_expert(m, l, k);
        if (!ex) continue;
        if (!down) {
            if (cwick_metal_batch_gemv(b, ex->gate, ex->gate_s, c->x_d, c->o_f,
                                       D, F, ex->ncb, 1, 1)) {
                st->items++; st->bytes += (size_t)D * (size_t)F;
            } else st->rejected++;
            if (cwick_metal_batch_gemv(b, ex->up, ex->up_s, c->x_d, c->o_f,
                                       D, F, ex->ncb, 1, 1)) {
                st->items++; st->bytes += (size_t)D * (size_t)F;
            } else st->rejected++;
        } else {
            if (cwick_metal_batch_gemv(b, ex->down, ex->down_s, c->x_f, c->o_d,
                                       F, D, ex->down_ncb, 1, 1)) {
                st->items++; st->bytes += (size_t)D * (size_t)F;
            } else st->rejected++;
        }
    }
}

int main(int argc, char **argv) {
    const char *root = argc > 1 ? argv[1] : "./models/Qwen/Qwen4-35B-A3B-FP8";
    int reps = argc > 2 ? atoi(argv[2]) : 5;
    setvbuf(stdout, NULL, _IOLBF, 0);

    if (cwick_metal_force(1) != 0 || !cwick_metal_backend_active()) {
        fprintf(stderr, "q4gpufloor: Metal backend unavailable\n");
        return 2;
    }
    cwick_error err = {0};
    q4_model *m = (q4_model *)calloc(1, sizeof(q4_model));
    if (!m || q4_model_open(m, root, 8192, &err) != 0) {
        fprintf(stderr, "q4gpufloor: open failed: %s\n", cwick_error_message(&err));
        return 2;
    }
    const q4_config *cfg = &m->cfg;
    const int D = cfg->dim, HD = D * cfg->hc_count, RANK = cfg->hc_lowrank;
    const int F = cfg->expert_inter, SF = cfg->shared_inter;
    const int V = cfg->vocab, NE = cfg->n_experts;

    buffers c;
    memset(&c, 0, sizeof(c));
    int maxrows = V, maxcols = D;
    for (int l = 0; l < cfg->n_layers; l++)
        scan_layer(&m->layers[l], &maxrows, &maxcols);
    note_mat(&m->out_hc_down, &maxrows, &maxcols);
    note_mat(&m->out_hc_up, &maxrows, &maxcols);
    note_mat(&m->head, &maxrows, &maxcols);
    if (maxcols < F) maxcols = F;
    if (maxcols < SF) maxcols = SF;
    if (maxcols < HD) maxcols = HD;
    if (maxrows < F) maxrows = F;
    if (maxrows < SF) maxrows = SF;
    if (maxrows < HD) maxrows = HD;
    if (maxrows < NE) maxrows = NE;
    /* +64 floats of slack: an off-by-a-row guess must not touch the heap. */
    size_t xn = (size_t)maxcols + 64, on = (size_t)maxrows + 64;

#define ALLOC(ptr, n) do { (ptr) = calloc((n), sizeof(float)); } while (0)
    ALLOC(c.x_d, xn); ALLOC(c.x_hd, xn); ALLOC(c.x_rank, xn);
    ALLOC(c.x_f, xn); ALLOC(c.x_sf, xn);
    ALLOC(c.o_d, on); ALLOC(c.o_hd, on); ALLOC(c.o_rank, on);
    ALLOC(c.o_f, on); ALLOC(c.o_sf, on); ALLOC(c.o_vocab, on);
#undef ALLOC
    if (!c.x_d || !c.x_hd || !c.x_rank || !c.x_f || !c.x_sf || !c.o_d ||
        !c.o_hd || !c.o_rank || !c.o_f || !c.o_sf || !c.o_vocab) {
        fprintf(stderr, "q4gpufloor: out of memory\n");
        return 2;
    }
    for (size_t i = 0; i < xn; i++) {
        c.x_d[i] = 0.01f; c.x_hd[i] = 0.01f; c.x_rank[i] = 0.01f;
        c.x_f[i] = 0.01f; c.x_sf[i] = 0.01f;
    }

    printf("q4gpufloor: dim=%d hc=%d rank=%d F=%d SF=%d vocab=%d experts=%d "
           "top%d layers=%d  staging rows=%d cols=%d\n",
           D, HD, RANK, F, SF, V, NE, cfg->top_k, cfg->n_layers,
           maxrows, maxcols);

    int rej = 0;
    for (int l = 0; l < cfg->n_layers; l++) rej += report_layer(&m->layers[l], l);
    rej += report_mat("out_hc_down", -1, &m->out_hc_down);
    rej += report_mat("out_hc_up", -1, &m->out_hc_up);
    rej += report_mat("head", -1, &m->head);
    if (rej) printf("  %d bf16 matrices cannot be adopted by the bridge\n", rej);

    /* CWICK_FLOOR_ONLY=bf16|fp8|layer runs one phase, for isolating a fault. */
    const char *only = getenv("CWICK_FLOOR_ONLY");
    int doB = !only || strstr(only, "bf16") != NULL;
    int doF = !only || strstr(only, "fp8") != NULL;
    int doL = !only || strstr(only, "layer") != NULL;

    /* ---- fused: all BF16 projections in as few buffers as allowed ---- */
    batch_stat stB = { 0, 0, 0, 0 };
    double bestB = 1e9;
    for (int r = 0; doB && r < reps; r++) {
        pump p = { 0 };
        double t0 = now_ms();
        for (int l = 0; l < cfg->n_layers; l++) layer_bf16(m, l, &p, &c);
        pump_add(&p, &m->out_hc_down, c.x_hd, c.o_rank);
        pump_add(&p, &m->out_hc_up, c.x_rank, c.o_hd);
        pump_add(&p, &m->head, c.x_d, c.o_vocab);
        pump_flush(&p);
        double dt = now_ms() - t0;
        if (p.st.items && dt < bestB) bestB = dt;
        if (p.st.items) stB = p.st;
    }

    /* Name the matrices the bridge could not adopt, and how many bytes of the
     * token they represent: a whole-step port has to handle those separately
     * (copy them in, or pad k), so their weight matters to the estimate. */
    if (doB) {
        g_report_mode = 2;
        for (int l = 0; l < cfg->n_layers; l++) report_layer(&m->layers[l], l);
        report_mat("out_hc_down", -1, &m->out_hc_down);
        report_mat("out_hc_up", -1, &m->out_hc_up);
        report_mat("head", -1, &m->head);
        g_report_mode = 0;
        if (g_skip_n)
            printf("  skipped: %d bf16 matrices, %.2f MiB total\n",
                   g_skip_n, (double)g_skip_bytes / 1048576.0);
    }

    batch_stat stF = { 0, 0, 0, 0 };
    double bestF = 1e9;
    if (getenv("CWICK_FLOOR_TRACE"))
        fprintf(stderr, "trace: bf16 done (%d items), fp8 start\n", stB.items);
    for (int r = 0; doF && r < reps; r++) {
        if (getenv("CWICK_FLOOR_TRACE"))
            fprintf(stderr, "trace: fp8 rep %d begin\n", r);
        batch_stat st = { 0, 0, 0, 0 };
        double t0 = now_ms();
        void *b = cwick_metal_batch_begin();
        if (!b) { fprintf(stderr, "q4gpufloor: fp8 batch begin failed\n"); return 2; }
        for (int l = 0; l < cfg->n_layers; l++) {
            expert_wave(m, l, b, &c, 0, &st);
            expert_wave(m, l, b, &c, 1, &st);
        }
        int ok = cwick_metal_batch_end(b);
        double dt = now_ms() - t0;
        if (!ok) { fprintf(stderr, "q4gpufloor: fp8 batch end failed\n"); return 2; }
        st.buffers = 1;
        if (dt < bestF) bestF = dt;
        stF = st;
    }

    /* ---- per-layer: BF16 + two FP8 waves, 3 buffers per layer ---- */
    double bestL = 1e9;
    for (int r = 0; doL && r < reps; r++) {
        double t0 = now_ms();
        for (int l = 0; l < cfg->n_layers; l++) {
            pump p = { 0 };
            layer_bf16(m, l, &p, &c);
            pump_flush(&p);
            void *g = cwick_metal_batch_begin();
            batch_stat s2 = { 0, 0, 0, 0 };
            expert_wave(m, l, g, &c, 0, &s2);
            if (!cwick_metal_batch_end(g)) {
                fprintf(stderr, "q4gpufloor: layer up end failed\n");
                return 2;
            }
            void *dn = cwick_metal_batch_begin();
            batch_stat s3 = { 0, 0, 0, 0 };
            expert_wave(m, l, dn, &c, 1, &s3);
            if (!cwick_metal_batch_end(dn)) {
                fprintf(stderr, "q4gpufloor: layer down end failed\n");
                return 2;
            }
        }
        double dt = now_ms() - t0;
        if (dt < bestL) bestL = dt;
    }

    const double gb = 1073741824.0;
    double fused = bestB + bestF;
    size_t fused_bytes = stB.bytes + stF.bytes;
    printf("\nq4gpufloor: best of %d reps\n", reps);
    if (doB)
        printf("  bf16 fused : %8.2f ms  %4d items  %3d buffers  %5.2f GiB  %6.1f GB/s\n",
               bestB, stB.items, stB.buffers, stB.bytes / gb,
               stB.bytes / gb / (bestB / 1e3));
    if (doF)
        printf("  fp8  fused : %8.2f ms  %4d items  %3d buffers  %5.2f GiB  %6.1f GB/s\n",
               bestF, stF.items, stF.buffers, stF.bytes / gb,
               stF.bytes / gb / (bestF / 1e3));
    if (doB && doF)
        printf("  fused total: %8.2f ms (%.2f GiB, %.1f GB/s)\n", fused,
               fused_bytes / gb, fused_bytes / gb / (fused / 1e3));
    if (doL)
        printf("  per-layer  : %8.2f ms (120 command buffers)\n", bestL);
    if (stB.rejected || stF.rejected)
        printf("  rejected items: bf16 %d, fp8 %d\n", stB.rejected, stF.rejected);

    q4_model_close(m);
    free(m);
    return 0;
}

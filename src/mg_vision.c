/* mg_vision.c — Muse-Glimmer ViT-G/14 tower and media preprocessing.
 *
 * A 50-layer pre-LN ViT (1536 wide, 16 heads of 96) whose layers alternate
 * full attention over each frame with 32x32-patch window attention. Patches
 * are 14px with a temporal pair (2 frames) concatenated into one 1176-value
 * patch vector, the learned 32x32 position table is bilinearly resampled per
 * grid, and the rotation is axial (width then height, each 24 frequencies,
 * recomposed over the 96-wide head). After the tower a 2x2 pixel shuffle
 * merges four patches, a 6144->4096->4096 GELU adapter and a 4096->6656
 * projection lift the features to the decoder width.
 */
#include "mg.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include <Accelerate/Accelerate.h>
#include <sys/time.h>

#include "h3.h"
#include "log.h"
#include "util.h"
#include "wemm_decode.h"

#define MG_LN_EPS 1e-5f

static double mgv_ms(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (double)tv.tv_sec * 1e3 + (double)tv.tv_usec / 1e3;
}

typedef struct {
    float *rgb;      /* [h*w*3] f32 [0,1] */
    int w, h;
    double t;
} mg_frame;

/* ---- resize ---------------------------------------------------------- */

static double mg_lanczos(double x) {
    if (x == 0.0) return 1.0;
    if (x <= -3.0 || x >= 3.0) return 0.0;
    double px = M_PI * x;
    return (3.0 * sin(px) * sin(px / 3.0)) / (px * px);
}

/* Separable Lanczos-3 with antialias, matching the processor's LANCZOS
 * resample closely enough that the patch grid is identical. */
static void mg_resize_rgb(const float *src, int sw, int sh,
                          float *dst, int dw, int dh) {
    if (sw == dw && sh == dh) {
        memcpy(dst, src, (size_t)sw * (size_t)sh * 3u * sizeof(float));
        return;
    }
    const double sx = (double)sw / (double)dw;
    const double sy = (double)sh / (double)dh;
    const double fx = sx > 1.0 ? sx : 1.0;
    const double fy = sy > 1.0 ? sy : 1.0;
    const int rx = (int)ceil(3.0 * fx);
    const int ry = (int)ceil(3.0 * fy);
    float *tmp = (float *)cwick_xmalloc((size_t)dw * (size_t)sh * 3u * sizeof(float));
    /* horizontal pass */
    for (int y = 0; y < sh; y++) {
        for (int x = 0; x < dw; x++) {
            double cx = (x + 0.5) * sx - 0.5;
            int lo = (int)floor(cx) - rx + 1;
            int hi = (int)floor(cx) + rx;
            double wsum = 0.0;
            double acc[3] = {0, 0, 0};
            for (int i = lo; i <= hi; i++) {
                double w = mg_lanczos(((double)i - cx) / fx) / fx;
                if (w == 0.0) continue;
                int xi = i < 0 ? 0 : (i >= sw ? sw - 1 : i);
                const float *p = src + ((size_t)y * (size_t)sw + (size_t)xi) * 3u;
                acc[0] += p[0] * w;
                acc[1] += p[1] * w;
                acc[2] += p[2] * w;
                wsum += w;
            }
            float *o = tmp + ((size_t)y * (size_t)dw + (size_t)x) * 3u;
            double inv = wsum != 0.0 ? 1.0 / wsum : 0.0;
            o[0] = (float)(acc[0] * inv);
            o[1] = (float)(acc[1] * inv);
            o[2] = (float)(acc[2] * inv);
        }
    }
    /* vertical pass */
    for (int y = 0; y < dh; y++) {
        double cy = (y + 0.5) * sy - 0.5;
        int lo = (int)floor(cy) - ry + 1;
        int hi = (int)floor(cy) + ry;
        for (int x = 0; x < dw; x++) {
            double wsum = 0.0;
            double acc[3] = {0, 0, 0};
            for (int i = lo; i <= hi; i++) {
                double w = mg_lanczos(((double)i - cy) / fy) / fy;
                if (w == 0.0) continue;
                int yi = i < 0 ? 0 : (i >= sh ? sh - 1 : i);
                const float *p = tmp + ((size_t)yi * (size_t)dw + (size_t)x) * 3u;
                acc[0] += p[0] * w;
                acc[1] += p[1] * w;
                acc[2] += p[2] * w;
                wsum += w;
            }
            float *o = dst + ((size_t)y * (size_t)dw + (size_t)x) * 3u;
            double inv = wsum != 0.0 ? 1.0 / wsum : 0.0;
            o[0] = (float)(acc[0] * inv);
            o[1] = (float)(acc[1] * inv);
            o[2] = (float)(acc[2] * inv);
        }
    }
    free(tmp);
}

/* smart_resize from the processor: pick the integer 28px patch grid closest to
 * the input aspect ratio under the merged-token cap. */
static void mg_smart_resize(int h, int w, int unit, int max_tokens,
                            int *rh, int *rw) {
    double ih = (double)h / (double)unit;
    double iw = (double)w / (double)unit;
    double ratio = ih > 0.0 ? iw / ih : 1.0;
    if (ih * iw > (double)max_tokens) {
        ih = sqrt((double)max_tokens / ratio);
        iw = ih * ratio;
    }
    int ch[2] = {(int)floor(ih), (int)ceil(ih)};
    int cw[2] = {(int)floor(iw), (int)ceil(iw)};
    double best = 1e30;
    int bh = 1, bw = 1;
    bool found = false;
    for (int a = 0; a < 2; a++) {
        for (int b = 0; b < 2; b++) {
            int ph = ch[a], pw = cw[b];
            if (ph < 1 || pw < 1) continue;
            if (ph * pw > max_tokens) continue;
            double err = fabs((double)ph / (double)pw - (double)h / (double)w);
            if (!found || err < best) {
                best = err; bh = ph; bw = pw; found = true;
            }
        }
    }
    if (!found) {
        bh = (int)lround(ih); bw = (int)lround(iw);
        if (bh < 1) bh = 1;
        if (bw < 1) bw = 1;
    }
    *rh = bh * unit;
    *rw = bw * unit;
}

/* ---- generic helpers ------------------------------------------------- */

static void mg_layernorm(float *dst, const float *src, int64_t rows, int64_t n,
                         const float *w, const float *b) {
    for (int64_t r = 0; r < rows; r++) {
        const float *x = src + r * n;
        float *o = dst + r * n;
        double mean = 0.0;
        for (int64_t i = 0; i < n; i++) mean += x[i];
        mean /= (double)n;
        double var = 0.0;
        for (int64_t i = 0; i < n; i++) {
            double d = (double)x[i] - mean;
            var += d * d;
        }
        var /= (double)n;
        float inv = (float)(1.0 / sqrt(var + (double)MG_LN_EPS));
        for (int64_t i = 0; i < n; i++) {
            float v = ((float)((double)x[i] - mean)) * inv;
            if (w) v *= w[i];
            if (b) v += b[i];
            o[i] = cwick_bf16_to_f32(cwick_f32_to_bf16(v));
        }
    }
}

static void mg_gelu(float *v, int64_t n) {
    for (int64_t i = 0; i < n; i++) {
        float x = v[i];
        v[i] = cwick_bf16_to_f32(cwick_f32_to_bf16(
            0.5f * x * (1.0f + erff(x * 0.70710678f))));
    }
}

static int mg_vision_gpu(void) {
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("CWICK_MG_VISION_GPU");
        on = !(e && *e && *e == '0');
    }
    return on;
}

static void mg_linear_b(float *out, int64_t rows, int64_t k, int64_t cols,
                        const float *in, const uint16_t *w, const uint16_t *bias) {
    int gpu_done = 0;
    if (rows >= 16 && mg_vision_gpu()) {
        void *vb = cwick_metal_gemm_bf16_batch_begin();
        if (vb && cwick_metal_gemm_bf16_batch_add(vb, w, in, out, k, cols, rows) &&
            cwick_metal_gemm_bf16_batch_end(vb))
            gpu_done = 1;
    }
    if (!gpu_done) cwick_gemm_bf16(out, rows, k, cols, in, w);
    for (int64_t r = 0; r < rows; r++) {
        float *o = out + r * cols;
        for (int64_t j = 0; j < cols; j++) {
            float v = o[j];
            if (bias) v += cwick_bf16_to_f32(bias[j]);
            o[j] = cwick_bf16_to_f32(cwick_f32_to_bf16(v));
        }
    }
}

/* ---- axial vision RoPE ----------------------------------------------- */

static void mg_vision_rope_tables(int64_t *xs, int64_t *ys, int64_t n,
                                  float **cos_out, float **sin_out) {
    float inv[24];
    for (int i = 0; i < 24; i++)
        inv[i] = (float)(1.0 / pow(10000.0, (double)(2 * i) / 48.0));
    float *cs = (float *)cwick_xmalloc((size_t)n * 96u * sizeof(float));
    float *sn = (float *)cwick_xmalloc((size_t)n * 96u * sizeof(float));
    for (int64_t t = 0; t < n; t++) {
        float cw[24], sw[24], ch[24], sh[24];
        for (int i = 0; i < 24; i++) {
            double fw = (double)(xs[t] + 1) * inv[i];
            double fh = (double)(ys[t] + 1) * inv[i];
            cw[i] = (float)cos(fw); sw[i] = (float)sin(fw);
            ch[i] = (float)cos(fh); sh[i] = (float)sin(fh);
        }
        float *c = cs + t * 96, *s = sn + t * 96;
        for (int i = 0; i < 24; i++) {
            c[i] = cw[i];      s[i] = sw[i];
            c[24 + i] = ch[i]; s[24 + i] = sh[i];
        }
        for (int i = 0; i < 48; i++) {
            c[48 + i] = c[i];
            s[48 + i] = s[i];
        }
    }
    *cos_out = cs;
    *sin_out = sn;
}

static void mg_rope_axial(float *v, int64_t heads, int64_t hd,
                          const float *cos, const float *sin) {
    int64_t half = hd / 2;
    for (int64_t h = 0; h < heads; h++) {
        float *x = v + h * hd;
        for (int64_t i = 0; i < half; i++) {
            float a = x[i], b = x[i + half];
            x[i] = a * cos[i] - b * sin[i];
            x[i + half] = b * cos[i] + a * sin[i];
        }
    }
}

/* ---- tower ----------------------------------------------------------- */

typedef struct {
    int grid_t, grid_h, grid_w;
    int *win;            /* [N] window order -> raster index */
    int *win_start;      /* window segment starts (patch counts) */
    int win_n;
    int *frame_start;    /* [grid_t+1] full-attention segment bounds */
} mg_grid;

static void mg_grid_free(mg_grid *g) {
    free(g->win);
    free(g->win_start);
    free(g->frame_start);
    memset(g, 0, sizeof(*g));
}

static int mg_grid_build(mg_grid *g, int grid_t, int gh, int gw) {
    memset(g, 0, sizeof(*g));
    g->grid_t = grid_t;
    g->grid_h = gh;
    g->grid_w = gw;
    int64_t N = (int64_t)grid_t * gh * gw;
    g->win = (int *)cwick_xmalloc((size_t)N * sizeof(int));
    g->win_start = (int *)cwick_xmalloc(((size_t)N + 2) * sizeof(int));
    g->frame_start = (int *)cwick_xmalloc(((size_t)grid_t + 1) * sizeof(int));
    g->frame_start[0] = 0;
    for (int t = 0; t < grid_t; t++) g->frame_start[t + 1] = (t + 1) * gh * gw;
    int64_t pos = 0;
    int seg = 0;
    const int W = 32;
    for (int t = 0; t < grid_t; t++) {
        for (int by = 0; by < gh; by += W) {
            for (int bx = 0; bx < gw; bx += W) {
                g->win_start[seg++] = (int)pos;
                for (int y = by; y < by + W && y < gh; y++)
                    for (int x = bx; x < bx + W && x < gw; x++)
                        g->win[pos++] = (t * gh + y) * gw + x;
                g->win_start[seg] = (int)pos;
            }
        }
    }
    g->win_n = seg;
    if (pos != N) return -1;
    return 0;
}

/* Run the whole vision stack on resized frames (one entry for an image,
 * even count for video). Returns merged rows [n_tokens][H]. */
static int mg_vision_run(mg_model *m, mg_frame *frames, int n_frames,
                         cwick_error *err, float **embeds, int64_t *n_tokens,
                         int64_t *grid_t_out, int64_t *grid_h_out,
                         int64_t *grid_w_out) {
    int64_t P = m->vPatch, Tp = m->vTemporal, mg = m->vMerge;
    int64_t vH = m->vH, vI = m->vI, vheads = m->vHeads;
    int h = frames[0].h, w = frames[0].w;
    const bool still = n_frames == 1;
    int gt = still ? 1 : n_frames / (int)Tp;
    int gh = h / (int)P, gw = w / (int)P;
    int64_t N = (int64_t)gt * gh * gw;
    if (N <= 0) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT, "Muse-Glimmer: empty vision grid");
        return -1;
    }
    int pdim = (int)(Tp * 3 * P * P);
    float *patches = (float *)cwick_xmalloc((size_t)N * (size_t)pdim * sizeof(float));
    float *x = (float *)cwick_xmalloc((size_t)N * (size_t)(vI > vH ? vI : vH) * sizeof(float));
    float *xn = (float *)cwick_xmalloc((size_t)N * (size_t)(vI > vH ? vI : vH) * sizeof(float));
    float *qkv = (float *)cwick_xmalloc((size_t)N * 3u * (size_t)vH * sizeof(float));
    float *att = (float *)cwick_xmalloc((size_t)N * (size_t)vH * sizeof(float));
    float *tmp = (float *)cwick_xmalloc((size_t)N * (size_t)(vI > vH ? vI : vH) * sizeof(float));
    float *score = (float *)cwick_xmalloc((size_t)128u * (size_t)(gh * gw) * sizeof(float));
    if (!patches || !x || !xn || !qkv || !att || !tmp || !score) {
        cwick_error_set(err, CWICK_ERR_MEMORY, "Muse-Glimmer: vision scratch allocation failed");
        goto fail;
    }
    /* patchify: per temporal group, raster spatial patches, temporal outer */
    for (int t = 0; t < gt; t++) {
        for (int y = 0; y < gh; y++) {
            for (int xx = 0; xx < gw; xx++) {
                float *dst = patches + ((size_t)(t * gh + y) * gw + xx) * (size_t)pdim;
                for (int tt = 0; tt < (int)Tp; tt++) {
                    const mg_frame *fr = still ? &frames[0]
                                               : &frames[t * (int)Tp + tt];
                    for (int c = 0; c < 3; c++) {
                        for (int py = 0; py < (int)P; py++) {
                            for (int px = 0; px < (int)P; px++) {
                                size_t si = (((size_t)(y * (int)P + py) * (size_t)w +
                                              (size_t)(xx * (int)P + px)) * 3u + (size_t)c);
                                size_t di = ((size_t)tt * 3u * (size_t)P * (size_t)P) +
                                            ((size_t)c * (size_t)P + (size_t)py) * (size_t)P +
                                            (size_t)px;
                                dst[di] = 2.0f * fr->rgb[si] - 1.0f;
                            }
                        }
                    }
                }
            }
        }
    }
    cwick_gemm_bf16(x, N, pdim, vH, patches, m->v_patch_embed);
    for (int64_t i = 0; i < N * vH; i++)
        x[i] = cwick_bf16_to_f32(cwick_f32_to_bf16(x[i]));

    /* learned position table, bilinear with half-pixel centres and zero
     * padding; the table is indexed [width_tap * 32 + height_tap]. */
    {
        const int side = (int)m->vPosSide;
        for (int t = 0; t < gt; t++) {
            for (int y = 0; y < gh; y++) {
                float hc = (float)(((double)y + 0.5) * side / gh - 0.5);
                int h0 = (int)floorf(hc);
                float hf = hc - (float)h0;
                for (int xx = 0; xx < gw; xx++) {
                    float wc = (float)(((double)xx + 0.5) * side / gw - 0.5);
                    int w0 = (int)floorf(wc);
                    float wf = wc - (float)w0;
                    int64_t pi = (int64_t)(t * gh + y) * gw + xx;
                    float *row = x + pi * vH;
                    for (int a = 0; a < 2; a++) {
                        int wi = w0 + a;
                        if (wi < 0 || wi >= side) continue;
                        float ww = a ? wf : 1.0f - wf;
                        for (int b = 0; b < 2; b++) {
                            int hi = h0 + b;
                            if (hi < 0 || hi >= side) continue;
                            float hw = b ? hf : 1.0f - hf;
                            float f = ww * hw;
                            if (f == 0.0f) continue;
                            const uint16_t *prow =
                                m->v_pos_embed + ((size_t)wi * (size_t)side + (size_t)hi) * (size_t)vH;
                            for (int64_t d = 0; d < vH; d++)
                                row[d] += f * cwick_bf16_to_f32(prow[d]);
                        }
                    }
                    for (int64_t d = 0; d < vH; d++)
                        row[d] = cwick_bf16_to_f32(cwick_f32_to_bf16(row[d]));
                }
            }
        }
    }
    mg_layernorm(xn, x, N, vH, NULL, NULL);
    {
        /* ln_pre has weight+bias, convert on the fly from BF16 */
        for (int64_t r = 0; r < N; r++) {
            float *o = xn + r * vH;
            for (int64_t i = 0; i < vH; i++) {
                float v = o[i] * cwick_bf16_to_f32(m->v_ln_pre_w[i]) +
                          cwick_bf16_to_f32(m->v_ln_pre_b[i]);
                o[i] = cwick_bf16_to_f32(cwick_f32_to_bf16(v));
            }
        }
    }

    mg_grid g;
    if (mg_grid_build(&g, gt, gh, gw) != 0) {
        cwick_error_set(err, CWICK_ERR_STATE, "Muse-Glimmer: vision grid mismatch");
        goto fail;
    }
    /* reorder into window order */
    float *xp = (float *)cwick_xmalloc((size_t)N * (size_t)vH * sizeof(float));
    if (!xp) {
        mg_grid_free(&g);
        cwick_error_set(err, CWICK_ERR_MEMORY, "Muse-Glimmer: vision reorder failed");
        goto fail;
    }
    for (int64_t i = 0; i < N; i++)
        memcpy(xp + i * vH, xn + (int64_t)g.win[i] * vH, (size_t)vH * sizeof(float));

    int64_t *pxs = (int64_t *)cwick_xmalloc((size_t)N * sizeof(int64_t));
    int64_t *pys = (int64_t *)cwick_xmalloc((size_t)N * sizeof(int64_t));
    for (int64_t i = 0; i < N; i++) {
        int64_t r = g.win[i];
        int64_t t = r / ((int64_t)gh * gw);
        int64_t rem = r % ((int64_t)gh * gw);
        pys[i] = rem / gw;
        pxs[i] = rem % gw;
        (void)t;
    }
    float *vcos = NULL, *vsin = NULL;
    mg_vision_rope_tables(pxs, pys, N, &vcos, &vsin);
    free(pxs);
    free(pys);

    const int64_t seg_unit = vH / vheads;   /* 96 */
    for (int64_t l = 0; l < m->vLayers; l++) {
        mg_vlayer *L = &m->vlayers[l];
        /* attention half */
        mg_layernorm(xn, xp, N, vH, L->n1w, L->n1b);
        mg_linear_b(qkv, N, vH, vH, xn, L->q, L->qb);
        mg_linear_b(qkv + N * vH, N, vH, vH, xn, L->k, L->kb);
        mg_linear_b(qkv + 2 * N * vH, N, vH, vH, xn, L->v, L->vb);
        float *Q = qkv, *K = qkv + N * vH, *V = qkv + 2 * N * vH;
        for (int64_t i = 0; i < N; i++) {
            mg_rope_axial(Q + i * vH, vheads, seg_unit, vcos + i * seg_unit,
                          vsin + i * seg_unit);
            mg_rope_axial(K + i * vH, vheads, seg_unit, vcos + i * seg_unit,
                          vsin + i * seg_unit);
        }
        const float scale = 1.0f / sqrtf((float)seg_unit);
        /* The layer schedule is "window_attention" except every fourth layer. */
        const bool windowed = (l % 4) != 3;
        int nseg = windowed ? g.win_n : gt;
        for (int s = 0; s < nseg; s++) {
            int s0 = windowed ? g.win_start[s] : g.frame_start[s];
            int s1 = windowed ? g.win_start[s + 1] : g.frame_start[s + 1];
            int len = s1 - s0;
            if (len <= 0) continue;
            for (int64_t hh = 0; hh < vheads; hh++) {
                /* Query tiles: a full-attention segment spans one whole frame
                 * (up to 16K patches at the largest grid), so the score matrix
                 * is built in 128-row tiles instead of len x len. */
                for (int q0 = 0; q0 < len; q0 += 128) {
                    int qn = len - q0 < 128 ? len - q0 : 128;
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                                qn, len, (int)seg_unit, scale,
                                Q + (size_t)(s0 + q0) * vH + hh * seg_unit, (int)vH,
                                K + (size_t)s0 * vH + hh * seg_unit, (int)vH,
                                0.0f, score, len);
                    for (int r = 0; r < qn; r++) {
                        float *sr = score + (size_t)r * len;
                        float mx = -1e30f;
                        for (int j = 0; j < len; j++) if (sr[j] > mx) mx = sr[j];
                        double sum = 0.0;
                        for (int j = 0; j < len; j++) {
                            float e = expf(sr[j] - mx);
                            sr[j] = e;
                            sum += e;
                        }
                        float inv = (float)(1.0 / sum);
                        for (int j = 0; j < len; j++) sr[j] *= inv;
                    }
                    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                                qn, (int)seg_unit, len, 1.0f,
                                score, len,
                                V + (size_t)s0 * vH + hh * seg_unit, (int)vH,
                                0.0f, att + (size_t)(s0 + q0) * vH + hh * seg_unit,
                                (int)vH);
                }
            }
        }
        mg_linear_b(tmp, N, vH, vH, att, L->o, L->ob);
        for (int64_t i = 0; i < N * vH; i++)
            xp[i] = cwick_bf16_to_f32(cwick_f32_to_bf16(xp[i] + tmp[i]));
        /* mlp half */
        mg_layernorm(xn, xp, N, vH, L->n2w, L->n2b);
        double tt = mgv_ms();
        mg_linear_b(tmp, N, vH, vI, xn, L->fc1, L->fc1b);
        double t1 = mgv_ms();
        mg_gelu(tmp, N * vI);
        double t2 = mgv_ms();
        mg_linear_b(xn, N, vI, vH, tmp, L->fc2, L->fc2b);
        double t3 = mgv_ms();
        if (getenv("CWICK_MG_PROF"))
            CWICK_INFO("vision", "layer %lld: fc1 %.0f ms gelu %.0f ms fc2 %.0f ms",
                       (long long)l, t1 - tt, t2 - t1, t3 - t2);
        for (int64_t i = 0; i < N * vH; i++)
            xp[i] = cwick_bf16_to_f32(cwick_f32_to_bf16(xp[i] + xn[i]));
        if (getenv("CWICK_MG_PROF") && (l % 10) == 0)
            CWICK_INFO("vision", "Muse-Glimmer vision layer %lld/%lld: %lld patches",
                       (long long)l, (long long)m->vLayers, (long long)N);
    }
    free(vcos);
    free(vsin);

    /* reverse the window permutation and ln_post */
    for (int64_t i = 0; i < N; i++)
        memcpy(x + (int64_t)g.win[i] * vH, xp + i * vH, (size_t)vH * sizeof(float));
    mg_grid_free(&g);
    free(xp);
    xp = (float *)cwick_xmalloc((size_t)N * (size_t)vH * sizeof(float));
    if (!xp) {
        cwick_error_set(err, CWICK_ERR_MEMORY, "Muse-Glimmer: post-norm buffer failed");
        goto fail;
    }
    mg_layernorm(xp, x, N, vH, NULL, NULL);
    for (int64_t r = 0; r < N; r++) {
        float *o = xp + r * vH;
        for (int64_t i = 0; i < vH; i++) {
            float v = o[i] * cwick_bf16_to_f32(m->v_ln_post_w[i]) +
                      cwick_bf16_to_f32(m->v_ln_post_b[i]);
            o[i] = cwick_bf16_to_f32(cwick_f32_to_bf16(v));
        }
    }

    /* pixel shuffle 2x2, adapter, projection */
    int64_t mgh = gh / mg, mgw = gw / mg;
    int64_t mcount = (int64_t)gt * mgh * mgw;
    int64_t wide = vH * mg * mg;
    float *merged = (float *)cwick_xmalloc((size_t)mcount * (size_t)wide * sizeof(float));
    if (!merged) {
        cwick_error_set(err, CWICK_ERR_MEMORY, "Muse-Glimmer: merge buffer failed");
        goto fail_after_post;
    }
    for (int t = 0; t < gt; t++) {
        for (int64_t by = 0; by < mgh; by++) {
            for (int64_t bx = 0; bx < mgw; bx++) {
                int64_t oi = ((int64_t)t * mgh + by) * mgw + bx;
                float *dst = merged + oi * wide;
                /* The reference permutes (block, patch, dim) -> (block, dim,
                 * patch) before flattening, so the wide row interleaves the
                 * four patches per feature: d0p0,d0p1,d0p2,d0p3,d1p0,... */
                for (int64_t d = 0; d < vH; d++) {
                    for (int64_t yy = 0; yy < mg; yy++) {
                        for (int64_t xx = 0; xx < mg; xx++) {
                            int64_t patch = ((int64_t)t * gh + by * mg + yy) * gw + bx * mg + xx;
                            dst[d * mg * mg + (yy * mg + xx)] = xp[patch * vH + d];
                        }
                    }
                }
            }
        }
    }
    float *proj = (float *)cwick_xmalloc((size_t)mcount * (size_t)m->vProj * sizeof(float));
    float *feat = (float *)cwick_xmalloc((size_t)mcount * (size_t)m->vProj * sizeof(float));
    float *out = (float *)cwick_xmalloc((size_t)mcount * (size_t)m->H * sizeof(float));
    if (!proj || !feat || !out) {
        free(proj); free(feat); free(out); free(merged);
        cwick_error_set(err, CWICK_ERR_MEMORY, "Muse-Glimmer: adapter buffer failed");
        goto fail_after_post;
    }
    mg_linear_b(feat, mcount, wide, m->vProj, merged, m->v_adapter_fc1, NULL);
    mg_gelu(feat, mcount * m->vProj);
    mg_linear_b(proj, mcount, m->vProj, m->vProj, feat, m->v_adapter_fc2, NULL);
    mg_gelu(proj, mcount * m->vProj);
    mg_linear_b(out, mcount, m->vProj, m->H, proj, m->v_proj, NULL);
    /* weightless RMS normalisation of the projected rows */
    for (int64_t r = 0; r < mcount; r++) {
        float *o = out + r * m->H;
        double ss = 0.0;
        for (int64_t i = 0; i < m->H; i++) ss += (double)o[i] * o[i];
        float inv = (float)(1.0 / sqrt(ss / (double)m->H + (double)m->rms_eps));
        for (int64_t i = 0; i < m->H; i++)
            o[i] = cwick_bf16_to_f32(cwick_f32_to_bf16(o[i] * inv));
    }
    free(proj); free(feat); free(merged);
    free(patches); free(x); free(xn); free(qkv); free(att); free(tmp); free(score);
    free(xp);
    *embeds = out;
    *n_tokens = mcount;
    *grid_t_out = gt;
    *grid_h_out = mgh;
    *grid_w_out = mgw;
    return 0;

fail_after_post:
    free(xp);
fail:
    free(patches); free(x); free(xn); free(qkv); free(att); free(tmp); free(score);
    return -1;
}

int mg_vision_embed_rgb(mg_model *m, const float *rgb, int64_t height,
                        int64_t width, float **embeds, int64_t *n_tokens,
                        int64_t *grid_h, int64_t *grid_w, cwick_error *err) {
    if (!m || !rgb || height <= 0 || width <= 0) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT, "Muse-Glimmer: bad image");
        return -1;
    }
    int unit = (int)(m->vPatch * m->vMerge);
    int rh, rw;
    mg_smart_resize((int)height, (int)width, unit, 4096, &rh, &rw);
    float *resized = (float *)cwick_xmalloc((size_t)rh * (size_t)rw * 3u * sizeof(float));
    if (!resized) return -1;
    mg_resize_rgb(rgb, (int)width, (int)height, resized, rw, rh);
    mg_frame fr = {resized, rw, rh, 0.0};
    int64_t gt = 0, gh = 0, gw = 0;
    int rc = mg_vision_run(m, &fr, 1, err, embeds, n_tokens, &gt, &gh, &gw);
    free(resized);
    if (rc != 0) return -1;
    *grid_h = gh;
    *grid_w = gw;
    return 0;
}

int mg_vision_embed(mg_model *m, const uint8_t *data, size_t len,
                    float **embeds, int64_t *n_tokens, int64_t *grid_h,
                    int64_t *grid_w, cwick_error *err) {
    float *rgb = NULL;
    int w = 0, h = 0;
    if (!h3_png_decode(data, len, &rgb, &w, &h, err)) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT,
                        "Muse-Glimmer: image decode failed");
        return -1;
    }
    int rc = mg_vision_embed_rgb(m, rgb, h, w, embeds, n_tokens, grid_h, grid_w, err);
    free(rgb);
    return rc;
}

int mg_vision_embed_video(mg_model *m, const uint8_t *rgb, int64_t n_frames,
                          int64_t height, int64_t width, float **embeds,
                          int64_t *n_groups, int64_t *grid_h, int64_t *grid_w,
                          cwick_error *err) {
    if (!m || !rgb || n_frames < 2 || (n_frames & 1)) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT, "Muse-Glimmer: video needs an even frame count");
        return -1;
    }
    int unit = (int)(m->vPatch * m->vMerge);
    int rh, rw;
    mg_smart_resize((int)height, (int)width, unit, 256, &rh, &rw);
    size_t fsz = (size_t)rh * (size_t)rw * 3u;
    mg_frame *frames = (mg_frame *)calloc((size_t)n_frames, sizeof(mg_frame));
    if (!frames) return -1;
    int64_t total = 0;
    for (int64_t f = 0; f < n_frames; f++) {
        float *dst = (float *)cwick_xmalloc(fsz * sizeof(float));
        const uint8_t *src = rgb + (size_t)f * (size_t)height * (size_t)width * 3u;
        /* uint8 RGB -> f32 [0,1] then resize */
        float *raw = (float *)cwick_xmalloc((size_t)height * (size_t)width * 3u * sizeof(float));
        if (!dst || !raw) { free(dst); free(raw); total = -1; break; }
        for (size_t i = 0; i < (size_t)height * (size_t)width * 3u; i++)
            raw[i] = (float)src[i] / 255.0f;
        mg_resize_rgb(raw, (int)width, (int)height, dst, rw, rh);
        free(raw);
        frames[f].rgb = dst;
        frames[f].w = rw;
        frames[f].h = rh;
    }
    int64_t gt = 0, gh = 0, gw = 0;
    int rc = -1;
    if (total == 0)
        rc = mg_vision_run(m, frames, (int)n_frames, err, embeds, &total, &gt, &gh, &gw);
    for (int64_t f = 0; f < n_frames; f++) free(frames[f].rgb);
    free(frames);
    if (rc != 0) return -1;
    *n_groups = gt;
    *grid_h = gh;
    *grid_w = gw;
    return 0;
}

/* mo_vision.c — SigLIP2 base P32 256 vision tower + the MiniMind vision
 * projector. Produces one 768-wide row per 32x32 patch (64 rows). */
#include "mo.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include <CoreGraphics/CoreGraphics.h>
#include <ImageIO/ImageIO.h>

#include "log.h"
#include "util.h"

static void v_linear(float *out, int64_t rows, int64_t k, int64_t cols,
                     const float *in, const uint16_t *w) {
    if (cwick_metal_backend_active() && (k % 128) == 0 &&
        cwick_metal_gemm_bf16(w, in, out, (uint32_t)k, (uint32_t)cols,
                              (uint32_t)rows))
        return;
    cwick_gemm_bf16(out, rows, k, cols, in, w);
}

static void v_layer_norm(float *out, const float *x, const float *w,
                         const float *b, int n, float eps) {
    double sum = 0.0;
    for (int i = 0; i < n; i++) sum += x[i];
    float mean = (float)(sum / (double)n);
    double var = 0.0;
    for (int i = 0; i < n; i++) {
        double d = (double)x[i] - mean;
        var += d * d;
    }
    var /= (double)n;
    float inv = 1.0f / sqrtf((float)var + eps);
    for (int i = 0; i < n; i++) out[i] = (x[i] - mean) * inv * w[i] + b[i];
}

static void v_gelu_tanh(float *x, int64_t n) {
    const float k = 0.7978845608028654f;
    for (int64_t i = 0; i < n; i++) {
        float v = x[i];
        x[i] = 0.5f * v * (1.0f + tanhf(k * (v + 0.044715f * v * v * v)));
    }
}

static void v_gelu_erf(float *x, int64_t n) {
    const float k = 0.7071067811865476f;
    for (int64_t i = 0; i < n; i++)
        x[i] = 0.5f * x[i] * (1.0f + erff(x[i] * k));
}

static void v_add_bias(float *x, const float *b, int64_t rows, int64_t cols) {
    for (int64_t r = 0; r < rows; r++)
        for (int64_t c = 0; c < cols; c++)
            x[r * cols + c] += b[c];
}

static int decode_256(const uint8_t *data, size_t len, float **patches,
                      int64_t *rows_out, int64_t *cols_out, cwick_error *err) {
    if (!data || len < 16 || len > 32 * 1024 * 1024) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT,
                        "image must be between 16 bytes and 32 MiB");
        return -1;
    }
    const UInt8 *bytes = data;
    uint8_t *jpeg_tail = NULL;
    if (data[0] == 0xff && data[1] == 0xd8 &&
        !(data[len - 2] == 0xff && data[len - 1] == 0xd9)) {
        jpeg_tail = (uint8_t *)cwick_xmalloc(len + 2);
        memcpy(jpeg_tail, data, len);
        jpeg_tail[len] = 0xff;
        jpeg_tail[len + 1] = 0xd9;
        bytes = jpeg_tail;
    }
    CFDataRef src_data = CFDataCreate(kCFAllocatorDefault, bytes,
                                      (CFIndex)len + (jpeg_tail ? 2 : 0));
    free(jpeg_tail);
    CGImageSourceRef src = src_data ? CGImageSourceCreateWithData(src_data, NULL) : NULL;
    if (src_data) CFRelease(src_data);
    CGImageRef img = src ? CGImageSourceCreateImageAtIndex(src, 0, NULL) : NULL;
    if (src) CFRelease(src);
    if (!img) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT, "image decode failed");
        return -1;
    }
    const int S = 256;
    uint8_t *pixels = (uint8_t *)cwick_xmalloc((size_t)S * S * 4);
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    CGContextRef ctx = CGBitmapContextCreate(pixels, S, S, 8, (size_t)S * 4, cs,
                                             kCGImageAlphaNoneSkipLast);
    CGColorSpaceRelease(cs);
    if (!ctx) {
        CGImageRelease(img);
        free(pixels);
        cwick_error_set(err, CWICK_ERR_STATE, "image resize context failed");
        return -1;
    }
    CGContextSetInterpolationQuality(ctx, kCGInterpolationHigh);
    CGContextDrawImage(ctx, CGRectMake(0, 0, S, S), img);
    CGContextRelease(ctx);
    CGImageRelease(img);

    const int P = 32, G = S / P;   /* 8x8 patches */
    const int64_t npat = (int64_t)G * G;
    const int64_t pv = 3 * P * P;
    float *pat = (float *)cwick_xmalloc((size_t)npat * pv * sizeof(float));
    size_t idx = 0;
    for (int gy = 0; gy < G; gy++) {
        for (int gx = 0; gx < G; gx++, idx++) {
            float *dst = pat + idx * pv;
            int at = 0;
            for (int c = 0; c < 3; c++) {
                for (int y = 0; y < P; y++) {
                    for (int x = 0; x < P; x++) {
                        int sx = gx * P + x, sy = gy * P + y;
                        const uint8_t *px = pixels + ((size_t)sy * S + sx) * 4;
                        dst[at++] = (float)px[c] / 127.5f - 1.0f;
                    }
                }
            }
        }
    }
    free(pixels);
    *patches = pat;
    if (rows_out) *rows_out = G;
    if (cols_out) *cols_out = G;
    return 0;
}

int mo_vision_embed(mo_model *m, const uint8_t *data, size_t len,
                    float **embeds, int64_t *n_tokens, int64_t *rows,
                    int64_t *cols, cwick_error *err) {
    if (!m || !m->vsaf.tensor_count) {
        cwick_error_set(err, CWICK_ERR_STATE,
                        "MiniMind-O vision tower is not loaded");
        return -1;
    }
    const mo_cfg *c = &m->c;
    const int T = c->image_tokens;      /* 64 */
    const int VH = c->vH;               /* 768 */
    const int PI = c->vInter;           /* 3072 */
    const int HV = c->vHeads;           /* 12 */
    const int HD = VH / HV;             /* 64 */

    float *patches = NULL;
    int64_t gh = 0, gw = 0;
    if (decode_256(data, len, &patches, &gh, &gw, err) != 0) return -1;

    float *x = (float *)cwick_xmalloc((size_t)T * VH * sizeof(float));
    v_linear(x, T, 3 * 32 * 32, VH, patches, m->vpatch_w);
    v_add_bias(x, m->vpatch_b, T, VH);
    for (int t = 0; t < T; t++) {
        const uint16_t *p = m->vpos_w + (size_t)t * VH;
        for (int i = 0; i < VH; i++)
            x[(size_t)t * VH + i] += cwick_bf16_to_f32(p[i]);
    }
    free(patches);

    float *norm = (float *)cwick_xmalloc((size_t)T * VH * sizeof(float));
    float *q = (float *)cwick_xmalloc((size_t)T * VH * sizeof(float));
    float *k = (float *)cwick_xmalloc((size_t)T * VH * sizeof(float));
    float *v = (float *)cwick_xmalloc((size_t)T * VH * sizeof(float));
    float *att = (float *)cwick_xmalloc((size_t)T * VH * sizeof(float));
    float *prj = (float *)cwick_xmalloc((size_t)T * VH * sizeof(float));
    float *ff = (float *)cwick_xmalloc((size_t)T * PI * sizeof(float));
    float *sc = (float *)cwick_xmalloc((size_t)T * sizeof(float));
    float *tmp = (float *)cwick_xmalloc((size_t)T * VH * sizeof(float));
    const float scale = 1.0f / sqrtf((float)HD);
    for (int l = 0; l < c->vL; l++) {
        mo_vlayer *L = &m->vlayers[l];
        for (int t = 0; t < T; t++)
            v_layer_norm(norm + (size_t)t * VH, x + (size_t)t * VH,
                         L->ln1_w, L->ln1_b, VH, c->v_eps);
        v_linear(q, T, VH, VH, norm, L->q);
        v_linear(k, T, VH, VH, norm, L->k);
        v_linear(v, T, VH, VH, norm, L->v);
        v_add_bias(q, L->q_b, T, VH);
        v_add_bias(k, L->k_b, T, VH);
        v_add_bias(v, L->v_b, T, VH);
        for (int h = 0; h < HV; h++) {
            for (int t = 0; t < T; t++) {
                const float *qh = q + (size_t)t * VH + h * HD;
                float mx = -INFINITY;
                for (int s = 0; s < T; s++) {
                    const float *kh = k + (size_t)s * VH + h * HD;
                    float d = 0.0f;
                    for (int i = 0; i < HD; i++) d += qh[i] * kh[i];
                    d *= scale;
                    sc[s] = d;
                    if (d > mx) mx = d;
                }
                float sum = 0.0f;
                for (int s = 0; s < T; s++) {
                    float e = expf(sc[s] - mx);
                    sc[s] = e;
                    sum += e;
                }
                float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
                float *oh = att + (size_t)t * VH + h * HD;
                memset(oh, 0, (size_t)HD * sizeof(float));
                for (int s = 0; s < T; s++) {
                    const float *vh = v + (size_t)s * VH + h * HD;
                    float wgt = sc[s] * inv;
                    for (int i = 0; i < HD; i++) oh[i] += wgt * vh[i];
                }
            }
        }
        v_linear(prj, T, VH, VH, att, L->o);
        v_add_bias(prj, L->o_b, T, VH);
        for (int t = 0; t < T * VH; t++) x[t] += prj[t];

        for (int t = 0; t < T; t++)
            v_layer_norm(norm + (size_t)t * VH, x + (size_t)t * VH,
                         L->ln2_w, L->ln2_b, VH, c->v_eps);
        v_linear(ff, T, VH, PI, norm, L->fc1);
        v_add_bias(ff, L->fc1_b, T, PI);
        v_gelu_tanh(ff, (int64_t)T * PI);
        v_linear(prj, T, PI, VH, ff, L->fc2);
        v_add_bias(prj, L->fc2_b, T, VH);
        for (int t = 0; t < T * VH; t++) x[t] += prj[t];
    }
    /* post_layernorm, then the projector: LN -> Linear -> GELU -> Linear. */
    for (int t = 0; t < T; t++)
        v_layer_norm(tmp + (size_t)t * VH, x + (size_t)t * VH,
                     m->v_post_w, m->v_post_b, VH, c->v_eps);
    v_linear(norm, T, VH, VH, tmp, m->proj1_w);
    v_add_bias(norm, m->proj1_b, T, VH);
    v_gelu_erf(norm, (int64_t)T * VH);
    v_linear(tmp, T, VH, VH, norm, m->proj2_w);
    v_add_bias(tmp, m->proj2_b, T, VH);

    free(x); free(norm); free(q); free(k); free(v); free(att);
    free(prj); free(ff); free(sc);
    *embeds = tmp;
    *n_tokens = T;
    if (rows) *rows = gh;
    if (cols) *cols = gw;
    return 0;
}

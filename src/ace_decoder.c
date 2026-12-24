/*
 * ace_decoder.c — ACE-Music-V1-Flash audio decoder (see ace_decoder.h).
 *
 * All 2-D activation tensors follow the checkpoint layout: [channel][time]
 * [frequency], with frequency the faster (inner) axis — the same memory order
 * PyTorch uses for its [B, C, T, F] tensors. A 2-D convolution weight is
 * [out][time_tap][freq_tap][in] and runs with pad = 1, so the first kernel tap
 * pairs with time and the second with frequency, exactly as PyTorch's
 * [out, in, kH=time, kW=freq] does. The release's transposed convolutions are
 * stored [out][time_k][freq_k][in]; ace_fold rewrites one into the plain 3x3 or
 * 2x2 phase convolution the upsample needs.
 *
 * Per chunk of latent frames:
 *   bottleneck: snake -> 1x1 -> snake -> 1x1 (+1x1 shortcut)          [8192, T]
 *   reshape:    rows become 8 frequency bins of 1024 channels         [8, T, 1024] as [C,T,F]
 *   pre-split:  snake -> conv3x3 -> snake -> upsample -> +shortcut     [2048, T, 8]
 *   split:      first half -> left, second half -> right
 *   stream 0-6: snake -> conv3x3 -> snake -> upsample -> interleave
 *               -> +nearest-upsampled shortcut + bias                up to [128, 4T, 2048]
 *   output:     conv7x7 -> real/imag spectrum -> iSTFT                -> 48 kHz stereo
 */
#include "ace_decoder.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <pthread.h>

#include <Accelerate/Accelerate.h>

#include "cwick.h"
#include "log.h"

/* ---- inverse STFT ------------------------------------------------- */

typedef struct {
    int fft_size;
    int hop;
    double *window;
    double *tw_re, *tw_im;
    int *reversed;
} ace_istft;

static int ace_istft_init(ace_istft *s, int fft_size, int hop) {
    memset(s, 0, sizeof(*s));
    s->fft_size = fft_size;
    s->hop = hop;
    s->window = (double *)calloc((size_t)fft_size, sizeof(double));
    s->tw_re = (double *)calloc((size_t)(fft_size / 2), sizeof(double));
    s->tw_im = (double *)calloc((size_t)(fft_size / 2), sizeof(double));
    s->reversed = (int *)calloc((size_t)fft_size, sizeof(int));
    if (!s->window || !s->tw_re || !s->tw_im || !s->reversed) return 0;
    const double pi = acos(-1.0);
    for (int n = 0; n < fft_size; n++)
        s->window[n] = 0.5 - 0.5 * cos(2.0 * pi * (double)n / (double)fft_size);
    for (int k = 0; k < fft_size / 2; k++) {
        s->tw_re[k] = cos(2.0 * pi * (double)k / (double)fft_size);
        s->tw_im[k] = sin(2.0 * pi * (double)k / (double)fft_size);
    }
    int bits = 0;
    while ((1 << bits) < fft_size) bits++;
    for (int n = 0; n < fft_size; n++) {
        int r = 0;
        for (int b = 0; b < bits; b++) r |= ((n >> b) & 1) << (bits - 1 - b);
        s->reversed[n] = r;
    }
    return 1;
}

static void ace_istft_free(ace_istft *s) {
    free(s->window);
    free(s->tw_re);
    free(s->tw_im);
    free(s->reversed);
    memset(s, 0, sizeof(*s));
}

/* In-place inverse FFT without the 1/N factor (radix 2, decimation in time). */
static void ace_fft_inverse(const ace_istft *s, double *re, double *im) {
    const int n = s->fft_size;
    for (int i = 0; i < n; i++) {
        int j = s->reversed[i];
        if (i < j) {
            double tr = re[i], ti = im[i];
            re[i] = re[j]; im[i] = im[j];
            re[j] = tr; im[j] = ti;
        }
    }
    for (int half = 1; half < n; half *= 2) {
        const int step = n / (2 * half);
        for (int start = 0; start < n; start += 2 * half) {
            for (int k = 0; k < half; k++) {
                const int tw = k * step;
                const double wr = s->tw_re[tw], wi = s->tw_im[tw];
                const int a = start + k, b = start + k + half;
                const double xr = re[b] * wr - im[b] * wi;
                const double xi = re[b] * wi + im[b] * wr;
                re[b] = re[a] - xr; im[b] = im[a] - xi;
                re[a] = re[a] + xr; im[a] = im[a] + xi;
            }
        }
    }
}

/* spectrum is [frame][bin] real, then [frame][bin] imag; bins = fft_size/2.
 * Writes `samples` values to out[i*stride]; reproduces torch.istft(center=True). */
static void ace_istft_run(const ace_istft *s, const float *spectrum, int frames,
                          int samples, float *out, int stride) {
    const int n = s->fft_size;
    const int bins = n / 2;
    const float *real = spectrum;
    const float *imag = spectrum + (size_t)bins * (size_t)frames;
    const size_t span = (size_t)n + (size_t)s->hop * (size_t)(frames - 1);
    double *sum = (double *)calloc(span, sizeof(double));
    double *env = (double *)calloc(span, sizeof(double));
    double *fr = (double *)calloc((size_t)n, sizeof(double));
    double *fi = (double *)calloc((size_t)n, sizeof(double));
    if (!sum || !env || !fr || !fi) { free(sum); free(env); free(fr); free(fi); return; }
    for (int t = 0; t < frames; t++) {
        const float *re = real + (size_t)t * (size_t)bins;
        const float *im = imag + (size_t)t * (size_t)bins;
        memset(fr, 0, (size_t)n * sizeof(double));
        memset(fi, 0, (size_t)n * sizeof(double));
        fr[0] = re[0]; /* Nyquist (bin n/2) is zero */
        for (int k = 1; k < bins; k++) {
            fr[k] = re[k]; fi[k] = im[k];
            fr[n - k] = re[k]; fi[n - k] = -im[k];
        }
        ace_fft_inverse(s, fr, fi);
        double *dst = sum + (size_t)t * (size_t)s->hop;
        double *wgt = env + (size_t)t * (size_t)s->hop;
        for (int i = 0; i < n; i++) {
            dst[i] += fr[i] / (double)n * s->window[i];
            wgt[i] += s->window[i] * s->window[i];
        }
    }
    const double *centred = sum + n / 2;
    const double *weight = env + n / 2;
    for (int i = 0; i < samples; i++) {
        double w = weight[i];
        out[(size_t)i * (size_t)stride] = w > 1e-12 ? (float)(centred[i] / w) : 0.0f;
    }
    free(sum); free(env); free(fr); free(fi);
}

/* ---- primitives --------------------------------------------------- */

static double ace_now(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec*1e3+t.tv_nsec/1e6; }
static float *ace_f32(int64_t n) { return (float *)calloc((size_t)(n > 0 ? n : 1), sizeof(float)); }

/* Y[out][S] = W[out][in] * X[in][S], row-major. */
static void ace_matmul(const float *w, const float *x, float *y, int out, int in, int64_t S) {
    if (out <= 0 || in <= 0 || S <= 0) return;
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, out, (int)S, in, 1.0f, w, in, x, (int)S,
                0.0f, y, (int)S);
}

/* snake along the frequency axis (inner) of [ch][time][freq]. */
static void ace_snake2d(float *x, int ch, int time, int freq, const float *alpha, const float *beta) {
    for (int c = 0; c < ch; c++) {
        float *base = x + (size_t)c * (size_t)time * (size_t)freq;
        for (int t = 0; t < time; t++) {
            float *row = base + (size_t)t * (size_t)freq;
            for (int f = 0; f < freq; f++) {
                float sv = sinf(row[f] * alpha[f]);
                row[f] += beta[f] * sv * sv;
            }
        }
    }
}

/* snake along a single channel: x[c][time]. */
static void ace_snake1d(float *x, int ch, int time, const float *alpha, const float *beta) {
    for (int c = 0; c < ch; c++) {
        const float a = alpha[c], inv = beta[c];
        float *row = x + (size_t)c * (size_t)time;
        for (int t = 0; t < time; t++) {
            float sv = sinf(row[t] * a);
            row[t] += inv * sv * sv;
        }
    }
}

/* Padded (pad=1) 2-D convolution. x: [in][tin][fin], y: [out][tout][fout],
 * weight: [out][time_taps][freq_taps][in]. */
static void ace_conv2d(const float *x, int in, int tin, int fin,
                       const float *w, const float *bias, int out,
                       int kt, int kf, int tout, int fout, int pad, float *y) {
    const int K = kt * kf * in;
    int64_t budget = (int64_t)256 * 1024 * 1024 / 4;
    int tile = (int)(budget / ((int64_t)K * (fout > 0 ? fout : 1)));
    if (tile < 1) tile = 1;
    if (tile > tout) tile = tout;
    float *col = (float *)malloc((size_t)K * (size_t)fout * (size_t)tile * sizeof(float));
    float *yt = (float *)malloc((size_t)out * (size_t)fout * (size_t)tile * sizeof(float));
    if (!col || !yt) { free(col); free(yt); return; }
    const int tinstride = tin * fin;
    for (int t0 = 0; t0 < tout; t0 += tile) {
        int t1 = t0 + tile; if (t1 > tout) t1 = tout;
        const int span = t1 - t0;
        const int64_t S = (int64_t)fout * span;
        for (int k = 0; k < K; k++) {
            const int ti = k / (kf * in);   /* time tap */
            const int rem = k % (kf * in);
            const int tf = rem / in;         /* freq tap */
            const int i = rem % in;
            const float *src = x + (size_t)i * (size_t)tinstride;
            float *dst = col + (size_t)k * (size_t)S;
            for (int to = t0; to < t1; to++) {
                const int tt = to + ti - pad;
                for (int fo = 0; fo < fout; fo++) {
                    const int fi = fo + tf - pad;
                    float v = 0.0f;
                    if (tt >= 0 && tt < tin && fi >= 0 && fi < fin)
                        v = src[(size_t)tt * (size_t)fin + (size_t)fi];
                    dst[(size_t)((to - t0) * fout + fo)] = v;
                }
            }
        }
        ace_matmul(w, col, yt, out, K, S);
        for (int o = 0; o < out; o++) {
            float *dstrow = y + (size_t)o * (size_t)tout * (size_t)fout;
            const float b = bias ? bias[o] : 0.0f;
            for (int to = t0; to < t1; to++)
                for (int fo = 0; fo < fout; fo++)
                    dstrow[(size_t)to * (size_t)fout + (size_t)fo] =
                        yt[(size_t)o * (size_t)S + (size_t)((to - t0) * fout + fo)] + b;
        }
    }
    free(col);
    free(yt);
}

/* Nearest-neighbour upsample of a 1x1 shortcut result. */
static void ace_nearest_up(const float *x, int ch, int tin, int fin, int st, int sf, float *y) {
    const int tout = tin * st, fout = fin * sf;
    for (int c = 0; c < ch; c++) {
        const float *src = x + (size_t)c * (size_t)tin * (size_t)fin;
        float *dst = y + (size_t)c * (size_t)tout * (size_t)fout;
        for (int t = 0; t < tin; t++)
            for (int a = 0; a < st; a++)
                for (int f = 0; f < fin; f++) {
                    float v = src[(size_t)t * (size_t)fin + (size_t)f];
                    for (int b = 0; b < sf; b++)
                        dst[(size_t)(t * st + a) * (size_t)fout + (size_t)(f * sf + b)] = v;
                }
    }
}

/* ---- decoder ------------------------------------------------------ */

typedef struct {
    const float *conv1_w, *conv1_b;
    const float *proj_w;
    float *bias;
    int in_ch, out_ch;
    int st, sf;
    int ttaps, ftaps;         /* time / frequency tap counts of the folded kernel */
    float *fold;              /* [out*st*sf][ttaps][ftaps][fold_in] (fold_in == out_ch) */
} ace_block;

struct ace_decoder {
    cwick_safetensors saf;
    int saf_open;
    int width, latent_channels, fft_size, hop_size, samples_per_latent, chunk, overlap;
    const float *bn_alpha, *bn_beta, *bn_alpha2, *bn_beta2;
    const float *bn_c1w, *bn_c1b, *bn_c2w, *bn_c2b, *bn_scw, *bn_scb;
    ace_block pre;
    ace_block block[ACE_DEC_BLOCKS];
    const float *out_w, *out_b;
    ace_istft istft;
    double prof_bn, prof_pre, prof_streams, prof_out, prof_istft;
    double prof_snake, prof_conv1, prof_up, prof_proj, prof_merge, prof_outconv, prof_istft2;
    int prof_on;
    pthread_mutex_t prof_lock;
};

static void prof_add(ace_decoder *d, double *slot, double dt) {
    if (!d->prof_on) return;
    pthread_mutex_lock(&d->prof_lock);
    *slot += dt;
    pthread_mutex_unlock(&d->prof_lock);
}

/* Kernel indices for one phase of a transposed convolution along one axis. */
static void ace_axis_taps(int stride, int phase, int taps[3], int *count, int *slot) {
    if (stride == 1) { taps[0] = 2; taps[1] = 1; taps[2] = 0; *count = 3; *slot = 0; return; }
    const int pad = stride / 2;
    *slot = (phase + pad) % stride;
    *count = 2;
    if (phase < pad) { taps[0] = phase + pad + stride; taps[1] = phase + pad; }
    else { taps[0] = phase + pad; taps[1] = phase + pad - stride; }
}

static bool ace_get(const cwick_safetensors *saf, const char *name, int64_t rows, int64_t cols,
                    const float **out, cwick_error *err) {
    cwick_st_tensor t;
    if (cwick_safetensors_get(saf, name, &t, err) != CWICK_OK) return false;
    if (t.dtype != CWICK_ST_F32 || !t.data) {
        cwick_error_set(err, CWICK_ERR_CONTRACT, "ace decoder: %s is not float32", name);
        return false;
    }
    if (rows * cols > 0 && t.rows * t.cols != rows * cols) {
        cwick_error_set(err, CWICK_ERR_CONTRACT, "ace decoder: %s is %lldx%lld, expected %lldx%lld",
                        name, (long long)t.rows, (long long)t.cols, (long long)rows, (long long)cols);
        return false;
    }
    *out = (const float *)t.data;
    return true;
}

/* Build the folded upsampling kernel [out*st*sf][ttaps][ftaps][out] from the
 * stored [out][time_k][freq_k][in=out] transposed-conv tensor. */
static bool ace_fold(ace_block *b, const float *stored, int out, int time_k, int freq_k,
                     int st, int sf, cwick_error *err) {
    b->st = st; b->sf = sf;
    const int nt = st > 1 ? st : 1;
    const int nf = sf > 1 ? sf : 1;
    b->ttaps = st > 1 ? 2 : 3;
    b->ftaps = sf > 1 ? 2 : 3;
    const int fold_in = out;
    const int out2 = out * nt * nf;
    b->fold = ace_f32((int64_t)out2 * b->ttaps * b->ftaps * fold_in);
    if (!b->fold) { cwick_error_set(err, CWICK_ERR_IO, "ace: out of memory folding upsample"); return false; }
    for (int ph_t = 0; ph_t < nt; ph_t++) {
        int tt[3], ct, slot_t;
        ace_axis_taps(st, ph_t, tt, &ct, &slot_t);
        for (int ph_f = 0; ph_f < nf; ph_f++) {
            int tf[3], cf, slot_f;
            ace_axis_taps(sf, ph_f, tf, &cf, &slot_f);
            for (int c = 0; c < out; c++) {
                const int row = slot_f + sf * (slot_t + st * c);
                for (int a = 0; a < ct; a++) {          /* time tap */
                    for (int d = 0; d < cf; d++) {      /* freq tap */
                        const int idx_t = tt[a], idx_f = tf[d];
                        const float *src =
                            stored + ((((size_t)c * time_k + idx_t) * freq_k + idx_f) * fold_in);
                        float *dst = b->fold +
                                     ((((size_t)row * b->ttaps + a) * b->ftaps + d) * fold_in);
                        memcpy(dst, src, (size_t)fold_in * sizeof(float));
                    }
                }
            }
        }
    }
    return true;
}

static bool ace_block_open(ace_decoder *d, ace_block *b, const char *wpre,
                           int in_ch, int out_ch, int st, int sf, cwick_error *err) {
    char n[256];
    const float *c1b, *pw, *pb, *tb;
    cwick_st_tensor c1, up;
    snprintf(n, sizeof(n), "%s.conv1.weight", wpre);
    if (cwick_safetensors_get(&d->saf, n, &c1, err) != CWICK_OK) return false;
    if (c1.dtype != CWICK_ST_F32 || !c1.data) { cwick_error_set(err, CWICK_ERR_CONTRACT, "ace: %s f32", n); return false; }
    snprintf(n, sizeof(n), "%s.conv1.bias", wpre);
    if (!ace_get(&d->saf, n, out_ch, 1, &c1b, err)) return false;
    snprintf(n, sizeof(n), "%s.projection.weight", wpre);
    if (!ace_get(&d->saf, n, (int64_t)out_ch * in_ch, 1, &pw, err)) return false;
    snprintf(n, sizeof(n), "%s.projection.bias", wpre);
    if (!ace_get(&d->saf, n, out_ch, 1, &pb, err)) return false;
    snprintf(n, sizeof(n), "%s.transposed_conv.weight", wpre);
    if (cwick_safetensors_get(&d->saf, n, &up, err) != CWICK_OK) return false;
    if (up.dtype != CWICK_ST_F32 || !up.data) { cwick_error_set(err, CWICK_ERR_CONTRACT, "ace: %s f32", n); return false; }
    snprintf(n, sizeof(n), "%s.transposed_conv.bias", wpre);
    if (!ace_get(&d->saf, n, out_ch, 1, &tb, err)) return false;

    const int time_k = st > 1 ? 2 * st : 3;
    const int freq_k = sf > 1 ? 2 * sf : 3;
    if (c1.rows != out_ch || c1.cols != (int64_t)3 * 3 * in_ch) {
        cwick_error_set(err, CWICK_ERR_CONTRACT, "ace decoder: %s conv1 shape %lldx%lld", wpre,
                        (long long)c1.rows, (long long)c1.cols);
        return false;
    }
    if (up.rows != out_ch || up.cols != (int64_t)time_k * freq_k * out_ch) {
        cwick_error_set(err, CWICK_ERR_CONTRACT, "ace decoder: %s transposed shape %lldx%lld", wpre,
                        (long long)up.rows, (long long)up.cols);
        return false;
    }
    b->conv1_w = (const float *)c1.data;
    b->conv1_b = c1b;
    b->proj_w = pw;
    b->in_ch = in_ch;
    b->out_ch = out_ch;
    if (!ace_fold(b, (const float *)up.data, out_ch, time_k, freq_k, st, sf, err)) return false;
    b->bias = ace_f32(out_ch);
    if (!b->bias) { cwick_error_set(err, CWICK_ERR_IO, "ace: block bias alloc"); return false; }
    for (int i = 0; i < out_ch; i++) b->bias[i] = pb[i] + tb[i];
    return true;
}

bool ace_decoder_open(ace_decoder **out, const char *decoder_dir, cwick_error *err) {
    *out = NULL;
    ace_decoder *d = (ace_decoder *)calloc(1, sizeof(ace_decoder));
    if (!d) { cwick_error_set(err, CWICK_ERR_IO, "ace: out of memory"); return false; }
    pthread_mutex_init(&d->prof_lock, NULL);
    d->prof_on = getenv("ACE_DEC_PROF") != NULL;
    if (cwick_safetensors_open(decoder_dir, &d->saf, err) != CWICK_OK) {
        pthread_mutex_destroy(&d->prof_lock);
        free(d);
        return false;
    }
    d->saf_open = 1;
    d->width = 128;
    d->latent_channels = ACE_DEC_LATENT_CHANNELS;
    d->fft_size = 4096;
    d->hop_size = 480;
    d->samples_per_latent = ACE_DEC_SAMPLES_PER_LATENT;
    d->chunk = 128;
    d->overlap = 32;
#define ACE_LOAD(name, r, c, field) \
    do { if (!ace_get(&d->saf, name, r, c, &d->field, err)) goto fail; } while (0)
    ACE_LOAD("bottleneck_block.act.alpha", 128, 1, bn_alpha);
    ACE_LOAD("bottleneck_block.act.inverse_beta", 128, 1, bn_beta);
    ACE_LOAD("bottleneck_block.act2.alpha", 8192, 1, bn_alpha2);
    ACE_LOAD("bottleneck_block.act2.inverse_beta", 8192, 1, bn_beta2);
    ACE_LOAD("bottleneck_block.conv1.weight", 8192, 128, bn_c1w);
    ACE_LOAD("bottleneck_block.conv1.bias", 8192, 1, bn_c1b);
    ACE_LOAD("bottleneck_block.conv2.weight", 8192, 8192, bn_c2w);
    ACE_LOAD("bottleneck_block.conv2.bias", 8192, 1, bn_c2b);
    ACE_LOAD("bottleneck_block.shortcut.weight", 8192, 128, bn_scw);
    ACE_LOAD("bottleneck_block.shortcut.bias", 8192, 1, bn_scb);
#undef ACE_LOAD
    if (!ace_block_open(d, &d->pre, "pre_split_block", 1024, 2048, 1, 1, err)) goto fail;
    {
        static const int st[ACE_DEC_BLOCKS] = {2, 2, 1, 1, 1, 1, 1};
        static const int sf[ACE_DEC_BLOCKS] = {2, 2, 2, 2, 4, 2, 2};
        static const int ic[ACE_DEC_BLOCKS] = {1024, 1024, 512, 512, 512, 256, 256};
        static const int oc[ACE_DEC_BLOCKS] = {1024, 512, 512, 512, 256, 256, 128};
        for (int i = 0; i < ACE_DEC_BLOCKS; i++) {
            char wpre[64];
            snprintf(wpre, sizeof(wpre), "decoder_stream.%d", i);
            if (!ace_block_open(d, &d->block[i], wpre, ic[i], oc[i], st[i], sf[i], err)) goto fail;
        }
    }
    if (!ace_get(&d->saf, "output_conv.weight", 0, 0, &d->out_w, err)) goto fail;
    if (!ace_get(&d->saf, "output_conv.bias", 2, 1, &d->out_b, err)) goto fail;
    if (!ace_istft_init(&d->istft, d->fft_size, d->hop_size)) {
        cwick_error_set(err, CWICK_ERR_IO, "ace: iSTFT init failed");
        goto fail;
    }
    *out = d;
    return true;
fail:
    ace_decoder_close(d);
    return false;
}

void ace_decoder_close(ace_decoder *d) {
    if (!d) return;
    for (int i = 0; i < ACE_DEC_BLOCKS; i++) { free(d->block[i].fold); free(d->block[i].bias); }
    free(d->pre.fold);
    free(d->pre.bias);
    ace_istft_free(&d->istft);
    if (d->saf_open) cwick_safetensors_close(&d->saf);
    pthread_mutex_destroy(&d->prof_lock);
    free(d);
}

int ace_decoder_sample_rate(const ace_decoder *d) { return d ? ACE_DEC_SAMPLE_RATE : 0; }

/* Run one upsampling block. x: [in][time][freq]; returns [out][otime][ofreq]. */
static float *ace_run_block(ace_decoder *d, const ace_block *b, const char *wpre,
                            const float *x, int time, int freq, int *out_time, int *out_freq,
                            cwick_error *err) {
    char n[256];
    const float *alpha, *beta;
    snprintf(n, sizeof(n), "%s.act.alpha", wpre);
    if (!ace_get(&d->saf, n, 0, 0, &alpha, err)) return NULL;
    snprintf(n, sizeof(n), "%s.act.inverse_beta", wpre);
    if (!ace_get(&d->saf, n, 0, 0, &beta, err)) return NULL;
    const int in = b->in_ch, out = b->out_ch;
    const int64_t sp = (int64_t)time * freq;

    double _t = ace_now();
    float *h = (float *)malloc((size_t)in * (size_t)sp * sizeof(float));
    float *c1 = (float *)malloc((size_t)out * (size_t)sp * sizeof(float));
    if (!h || !c1) { free(h); free(c1); return NULL; }
    memcpy(h, x, (size_t)in * (size_t)sp * sizeof(float));
    ace_snake2d(h, in, time, freq, alpha, beta);
    double _t2 = ace_now(); prof_add(d, &d->prof_snake, _t2 - _t); _t = _t2;
    ace_conv2d(h, in, time, freq, b->conv1_w, b->conv1_b, out, 3, 3, time, freq, 1, c1);
    _t2 = ace_now(); prof_add(d, &d->prof_conv1, _t2 - _t); _t = _t2;
    ace_snake2d(c1, out, time, freq, alpha, beta);
    free(h);
    _t2 = ace_now(); prof_add(d, &d->prof_snake, _t2 - _t); _t = _t2;

    const int tout = time + (b->ttaps == 2 ? 1 : 0);
    const int fout = freq + (b->ftaps == 2 ? 1 : 0);
    const int out2 = out * (b->st > 1 ? b->st : 1) * (b->sf > 1 ? b->sf : 1);
    float *up = (float *)malloc((size_t)out2 * (size_t)tout * (size_t)fout * sizeof(float));
    if (!up) { free(c1); return NULL; }
    ace_conv2d(c1, out, time, freq, b->fold, NULL, out2, b->ttaps, b->ftaps, tout, fout, 1, up);
    free(c1);
    _t2 = ace_now(); prof_add(d, &d->prof_up, _t2 - _t); _t = _t2;

    const int TI = tout * b->st, FI = fout * b->sf;
    const int off_t = b->st / 2, off_f = b->sf / 2;
    const int otime = time * b->st, ofreq = freq * b->sf;
    float *inter = (float *)malloc((size_t)out * (size_t)TI * (size_t)FI * sizeof(float));
    float *y = (float *)malloc((size_t)out * (size_t)otime * (size_t)ofreq * sizeof(float));
    float *sc = (float *)malloc((size_t)out * (size_t)sp * sizeof(float));
    float *scu = (float *)malloc((size_t)out * (size_t)otime * (size_t)ofreq * sizeof(float));
    if (!inter || !y || !sc || !scu) { free(up); free(inter); free(y); free(sc); free(scu); return NULL; }
    for (int tt = 0; tt < tout; tt++)
        for (int fq = 0; fq < fout; fq++) {
            for (int c = 0; c < out; c++)
                for (int sl_t = 0; sl_t < b->st; sl_t++)
                    for (int sl_f = 0; sl_f < b->sf; sl_f++) {
                        const int chn = sl_f + b->sf * (sl_t + b->st * c);
                        /* `up` is [out2][tout][fout]; channel is the slowest axis. */
                        inter[((size_t)c * (size_t)TI + (size_t)(tt * b->st + sl_t)) * (size_t)FI +
                              (size_t)(fq * b->sf + sl_f)] =
                            up[((size_t)chn * (size_t)tout + (size_t)tt) * (size_t)fout + (size_t)fq];
                    }
        }
    free(up);
    ace_matmul(b->proj_w, x, sc, out, in, sp);
    ace_nearest_up(sc, out, time, freq, b->st, b->sf, scu);
    free(sc);
    _t2 = ace_now(); prof_add(d, &d->prof_proj, _t2 - _t); _t = _t2;
    for (int c = 0; c < out; c++)
        for (int t = 0; t < otime; t++)
            for (int f = 0; f < ofreq; f++) {
                size_t idx = ((size_t)c * (size_t)otime + (size_t)t) * (size_t)ofreq + (size_t)f;
                size_t sidx = ((size_t)c * (size_t)TI + (size_t)(t + off_t)) * (size_t)FI + (size_t)(f + off_f);
                y[idx] = inter[sidx] + scu[idx] + b->bias[c];
            }
    free(inter);
    free(scu);
    _t2 = ace_now(); prof_add(d, &d->prof_merge, _t2 - _t);
    *out_time = otime;
    *out_freq = ofreq;
    return y;
}


typedef struct {
    ace_decoder *d;
    const float *stream[2];
    int freq, time, frames;
    float *pcm;      /* interleaved stereo, stride 2, this worker writes its own channel */
    int ok;
} ace_side_ctx;

static void ace_side_worker(void *ap, int64_t lo, int64_t hi) {
    ace_side_ctx *c = (ace_side_ctx *)ap;
    ace_decoder *d = c->d;
    for (int s = (int)lo; s < (int)hi; s++) {
        cwick_error e = {0};
        float *cur = (float *)c->stream[s];
        int cf = c->freq, ct = c->time;
        for (int i = 0; i < ACE_DEC_BLOCKS; i++) {
            char wpre[64]; snprintf(wpre, sizeof(wpre), "decoder_stream.%d", i);
            int nf2, nt2;
            float *nxt = ace_run_block(d, &d->block[i], wpre, cur, ct, cf, &nt2, &nf2, &e);
            free(cur); cur = NULL;
            if (!nxt) { c->ok = 0; return; }
            cur = nxt; ct = nt2; cf = nf2;
        }
        float *o = (float *)malloc((size_t)2 * (size_t)ct * (size_t)cf * sizeof(float));
        if (!o) { free(cur); c->ok = 0; return; }
        ace_conv2d(cur, 128, ct, cf, d->out_w, d->out_b, 2, 7, 7, ct, cf, 3, o);
        free(cur);
        const int bins = cf;
        double _to1 = ace_now();
        float *sp = (float *)malloc((size_t)2 * (size_t)bins * (size_t)ct * sizeof(float));
        if (!sp) { free(o); c->ok = 0; return; }
        float *sreal = sp, *simag = sp + (size_t)bins * (size_t)ct;
        for (int t = 0; t < ct; t++)
            for (int f = 0; f < bins; f++) {
                sreal[(size_t)t * bins + f] = o[((size_t)t * cf) + (size_t)f];
                simag[(size_t)t * bins + f] = o[((size_t)ct * cf) + (size_t)t * cf + f];
            }
        free(o);
        double _to2 = ace_now(); prof_add(d, &d->prof_outconv, _to2 - _to1);
        ace_istft_run(&d->istft, sp, ct, c->frames * d->samples_per_latent, c->pcm + s, 2);
        prof_add(d, &d->prof_istft2, ace_now() - _to2);
        free(sp);
    }
}

static bool ace_decode_chunk(ace_decoder *d, const float *latent, int frames, float *pcm,
                             cwick_error *err) {
    double _t=ace_now();
    float *z = (float *)malloc((size_t)128 * (size_t)frames * sizeof(float));
    float *h = (float *)malloc((size_t)8192 * (size_t)frames * sizeof(float));
    float *h2 = (float *)malloc((size_t)8192 * (size_t)frames * sizeof(float));
    float *sc = (float *)malloc((size_t)8192 * (size_t)frames * sizeof(float));
    if (!z || !h || !h2 || !sc) { free(z); free(h); free(h2); free(sc); return false; }
    for (int t = 0; t < frames; t++)
        for (int c = 0; c < 128; c++) z[(size_t)c * frames + t] = latent[(size_t)t * 128 + c];
    ace_snake1d(z, 128, frames, d->bn_alpha, d->bn_beta);
    ace_matmul(d->bn_c1w, z, h, 8192, 128, frames);
    for (int64_t i = 0; i < (int64_t)8192 * frames; i++) h[i] += d->bn_c1b[i / frames];
    ace_snake1d(h, 8192, frames, d->bn_alpha2, d->bn_beta2);
    ace_matmul(d->bn_c2w, h, h2, 8192, 8192, frames);
    for (int64_t i = 0; i < (int64_t)8192 * frames; i++) h2[i] += d->bn_c2b[i / frames];
    ace_matmul(d->bn_scw, z, sc, 8192, 128, frames);
    for (int64_t i = 0; i < (int64_t)8192 * frames; i++) h2[i] += sc[i] + d->bn_scb[i / frames];
    free(z); free(h); free(sc);
    prof_add(d, &d->prof_bn, ace_now() - _t); _t = ace_now();

    /* reshape to [C=1024][T=frames][F=8]; row r -> channel r/8, freq r%8. */
    float *x = (float *)malloc((size_t)1024 * (size_t)frames * 8 * sizeof(float));
    if (!x) { free(h2); return false; }
    for (int r = 0; r < 8192; r++) {
        const int ch = r / 8, f = r % 8;
        for (int t = 0; t < frames; t++)
            x[((size_t)ch * frames + (size_t)t) * 8 + (size_t)f] = h2[(size_t)r * frames + t];
    }
    free(h2);

    int time = frames, freq = 8, ot, of;
    float *y = ace_run_block(d, &d->pre, "pre_split_block", x, time, freq, &ot, &of, err);
    free(x);
    if (!y) return false;
    prof_add(d, &d->prof_pre, ace_now() - _t); _t = ace_now();
    time = ot; freq = of;
    const int cside = 1024;
    float *stream[2] = {NULL, NULL};
    for (int s = 0; s < 2; s++) {
        stream[s] = (float *)malloc((size_t)cside * (size_t)time * (size_t)freq * sizeof(float));
        if (!stream[s]) { free(y); return false; }
        memcpy(stream[s], y + (size_t)s * cside * (size_t)time * (size_t)freq,
               (size_t)cside * (size_t)time * (size_t)freq * sizeof(float));
    }
    free(y);

    ace_side_ctx ctx;
    ctx.d = d; ctx.freq = freq; ctx.time = time; ctx.frames = frames; ctx.pcm = pcm; ctx.ok = 1;
    ctx.stream[0] = stream[0]; ctx.stream[1] = stream[1];
    ace_side_worker(&ctx, 0, 2);
    if (!ctx.ok) { cwick_error_set(err, CWICK_ERR_STATE, "ace decoder side failed"); return false; }
    prof_add(d, &d->prof_streams, ace_now() - _t);
    return true;
}

typedef struct {
    void (*fn)(void *ctx, int done, int total);
    void *ctx;
    int done, total;
    pthread_mutex_t lock;
} ace_dec_prog;

static void ace_prog_tick(ace_dec_prog *pg) {
    if (!pg || !pg->fn) return;
    pthread_mutex_lock(&pg->lock);
    pg->done++;
    pg->fn(pg->ctx, pg->done, pg->total);
    pthread_mutex_unlock(&pg->lock);
}

typedef struct {
    ace_decoder *d;
    const float *latent;
    float *out;
    int start, nframes, from_frame, add_frames;
    int64_t out_frame;
    int64_t spl;
    int ok;
    cwick_error err;
    ace_dec_prog *prog;
} ace_chunk_job;

static void ace_chunk_worker(void *ap, int64_t lo, int64_t hi) {
    ace_chunk_job *jobs = (ace_chunk_job *)ap;
    for (int k = (int)lo; k < (int)hi; k++) {
        ace_chunk_job *j = &jobs[k];
        ace_decoder *d = j->d;
        cwick_error e = {0};
        float *piece = (float *)malloc((size_t)j->nframes * (size_t)j->spl * 2 * sizeof(float));
        if (!piece || !ace_decode_chunk(d, j->latent + (size_t)j->start * d->latent_channels,
                                        j->nframes, piece, &e)) {
            free(piece);
            j->ok = 0;
            j->err = e;
            if (j->err.message[0] == 0) {
                cwick_error_set(&j->err, CWICK_ERR_IO, "ace: decode chunk failed");
            }
            ace_prog_tick(j->prog);
            continue;
        }
        memcpy(j->out + (size_t)j->out_frame * (size_t)j->spl * 2,
               piece + (size_t)j->from_frame * (size_t)j->spl * 2,
               (size_t)j->add_frames * (size_t)j->spl * 2 * sizeof(float));
        free(piece);
        ace_prog_tick(j->prog);
    }
}

bool ace_decoder_decode(ace_decoder *d, const float *latent, int frames,
                        float **pcm, int64_t *samples,
                        void (*progress)(void *ctx, int done, int total), void *ctx,
                        cwick_error *err) {
    *pcm = NULL;
    *samples = 0;
    if (frames <= 0) { cwick_error_set(err, CWICK_ERR_ARGUMENT, "ace: empty latent"); return false; }
    cwick_pool_init();
    const int spl = d->samples_per_latent;
    const int chunk = d->chunk;
    const int step = chunk - d->overlap;
    const int last = frames > chunk ? frames - chunk : 0;
    const int total_chunks = last == 0 ? 1 : (last + step - 1) / step + 1;
    ace_chunk_job *jobs = (ace_chunk_job *)calloc((size_t)total_chunks, sizeof(*jobs));
    float *out = (float *)malloc((size_t)frames * (size_t)spl * 2 * sizeof(float));
    if (!jobs || !out) {
        free(jobs); free(out);
        cwick_error_set(err, CWICK_ERR_IO, "ace: out of memory");
        return false;
    }
    ace_dec_prog prog;
    memset(&prog, 0, sizeof(prog));
    prog.fn = progress;
    prog.ctx = ctx;
    prog.total = total_chunks;
    pthread_mutex_init(&prog.lock, NULL);
    /* Lay out every chunk's stable output range up front: chunks overlap in
     * the latent window, and each contributes only its non-overlapping centre.
     * The ranges partition the final PCM, so all chunks can decode in
     * parallel and copy into disjoint slices without a merge pass. */
    int start = 0, pos = 0, n_jobs = 0;
    for (;;) {
        const int end = start + chunk < frames ? start + chunk : frames;
        const int nframes = end - start;
        const int stable_end = start == last ? end : end - d->overlap / 2;
        if (stable_end > pos) {
            ace_chunk_job *j = &jobs[n_jobs++];
            j->d = d;
            j->latent = latent;
            j->out = out;
            j->start = start;
            j->nframes = nframes;
            j->from_frame = pos - start;
            j->add_frames = stable_end - pos;
            j->out_frame = pos;
            j->spl = spl;
            j->ok = 1;
            j->prog = &prog;
            pos = stable_end;
        }
        if (start == last) break;
        start += step;
        if (start > last) start = last;
    }
    if (progress) progress(ctx, 0, total_chunks);
    if (n_jobs <= 1) {
        ace_chunk_worker(jobs, 0, n_jobs);
    } else {
        cwick_pool_for_items(n_jobs, jobs, ace_chunk_worker);
    }
    pthread_mutex_destroy(&prog.lock);
    for (int i = 0; i < n_jobs; i++) {
        if (!jobs[i].ok) {
            if (err) *err = jobs[i].err;
            free(jobs); free(out);
            return false;
        }
    }
    free(jobs);
    *pcm = out;
    *samples = (int64_t)frames * spl;
    if (d->prof_on)
        CWICK_INFO("acedec","prof: bn %.0f | pre %.0f | streams %.0f | outconv %.0f | istft %.0f ms (frames %d); sub: snake %.0f conv1 %.0f up %.0f proj %.0f merge %.0f out_conv %.0f istft %.0f",
            d->prof_bn, d->prof_pre, d->prof_streams - d->prof_out, d->prof_out, d->prof_istft, frames,
            d->prof_snake, d->prof_conv1, d->prof_up, d->prof_proj, d->prof_merge, d->prof_outconv, d->prof_istft2);
    return true;
}

/* ---- self checks --------------------------------------------------- */

bool ace_istft_selftest(void) {
    ace_istft s;
    if (!ace_istft_init(&s, 4096, 480)) return false;
    const int frames = 40;
    const int n = s.fft_size, bins = n / 2;
    const int len = (frames - 1) * s.hop + n;
    double *sig = (double *)calloc((size_t)len, sizeof(double));
    float *spec = (float *)calloc((size_t)2 * (size_t)bins * (size_t)frames, sizeof(float));
    float *rec = (float *)calloc((size_t)frames * (size_t)s.hop, sizeof(float));
    double *fr = (double *)calloc((size_t)n, sizeof(double));
    double *fi = (double *)calloc((size_t)n, sizeof(double));
    bool ok = sig && spec && rec && fr && fi;
    if (ok) {
        for (int i = 0; i < len; i++) {
            double t = (double)i / 48000.0;
            sig[i] = 0.3 * sin(2.0 * M_PI * 440.0 * t) + 0.2 * sin(2.0 * M_PI * 1234.0 * t);
        }
        for (int t = 0; t < frames; t++) {
            for (int i = 0; i < n; i++) {
                int idx = t * s.hop + i - n / 2;
                fr[i] = (idx >= 0 && idx < len) ? sig[idx] * s.window[i] : 0.0;
                fi[i] = 0.0;
            }
            for (int i = 0; i < n; i++) fi[i] = -fi[i];
            ace_fft_inverse(&s, fr, fi);
            for (int k = 0; k < bins; k++) {
                spec[(size_t)t * bins + k] = (float)fr[k];
                spec[(size_t)bins * frames + (size_t)t * bins + k] = (float)(-fi[k]);
            }
        }
        ace_istft_run(&s, spec, frames, frames * s.hop, rec, 1);
        double err = 0.0, ref = 0.0;
        for (int i = n; i < frames * s.hop - n; i++) {
            double got = rec[i];
            double want = sig[i];
            err += (got - want) * (got - want);
            ref += want * want;
        }
        ok = ref > 0.0 && err / ref < 1e-3;
    }
    free(sig); free(spec); free(rec); free(fr); free(fi);
    ace_istft_free(&s);
    return ok;
}

bool ace_decoder_selftest(const char *decoder_dir) {
    if (!decoder_dir) return true;
    cwick_error err = {0};
    ace_decoder *d = NULL;
    if (!ace_decoder_open(&d, decoder_dir, &err)) return false;
    enum { F = 8 };
    float latent[F * ACE_DEC_LATENT_CHANNELS];
    uint32_t s = 12345u;
    for (int i = 0; i < F * ACE_DEC_LATENT_CHANNELS; i++) {
        s = s * 1664525u + 1013904223u;
        latent[i] = ((float)((s >> 9) & 0x3ff) / 1023.0f - 0.5f) * 0.5f;
    }
    float *pcm = NULL;
    int64_t samples = 0;
    bool ok = ace_decoder_decode(d, latent, F, &pcm, &samples, NULL, NULL, &err);
    if (ok && pcm) {
        double energy = 0.0;
        int nonfinite = 0;
        for (int64_t i = 0; i < samples * 2; i++) {
            if (!isfinite(pcm[i])) { nonfinite++; continue; }
            energy += (double)pcm[i] * pcm[i];
        }
        ok = nonfinite == 0 && samples == (int64_t)F * ACE_DEC_SAMPLES_PER_LATENT && energy > 1e-9;
    } else {
        ok = false;
    }
    free(pcm);
    ace_decoder_close(d);
    return ok;
}

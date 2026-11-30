/* FP32 decoder-only audio VAE. Activations are time-major so each convolution
 * tap is one row-major GEMM; weights are repacked once into tap-major order. */
#include "yue2.h"

#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "h3v_gpu.h"
#include "json.h"
#include "log.h"
#include "mem.h"
#include "util.h"

#define Y2_BLOCKS 6
#define Y2_CORE 1024
#define Y2_HALO 16
#define Y2_RATIO YUE2_VAE_RATIO
#define Y2_TRIM 64
#define Y2_CONV_WORK (8 * 1024 * 1024)

static const int y2_channels[Y2_BLOCKS] = {64, 128, 256, 512, 1024, 2048};
static const int y2_strides[Y2_BLOCKS] = {2, 2, 4, 4, 5, 6};
static const int y2_dilations[3] = {1, 3, 9};

typedef struct {
    const float *w;                 /* [kernel][out_channels][in_channels] */
    const float *bias;
    int in, out, kernel, dilation;
} y2_conv;

typedef struct {
    const float *alpha;             /* exp(checkpoint parameter) */
    const float *inv_beta;          /* 1 / (exp(parameter) + 1e-9) */
    int channels;
} y2_snake;

typedef struct {
    y2_snake pre, post;
    y2_conv wide, point;
    int dilation;
} y2_residual;

typedef struct {
    y2_snake pre;
    y2_conv up;
    y2_residual residual[3];
} y2_block;

struct yue2_vae {
    cwick_safetensors saf;
    y2_conv input, output;
    y2_block blocks[Y2_BLOCKS];
    y2_snake final;
    int channels[Y2_BLOCKS];
    int strides[Y2_BLOCKS];
    int blocks_count;
    int latent_dim, out_channels, ratio, trim;
    int core, halo, required_halo;
    float *weights;
    size_t weight_bytes;
    void *locked;
    size_t locked_bytes;
    cwick_model_fit fit;
    int gpu;
};

typedef struct {
    yue2_vae *v;
    const cwick_safetensors *saf;
    unsigned char *seen;
    unsigned char *next;
    size_t remaining;
    cwick_error *err;
} y2_load;

typedef struct {
    int64_t low, high;
} y2_interval;

static bool y2_cancelled(const _Atomic int *cancel) {
    return cancel && atomic_load_explicit(cancel, memory_order_acquire) != 0;
}

static bool y2_finite(const float *p, size_t n) {
    for (size_t i = 0; i < n; i++) if (!isfinite(p[i])) return false;
    return true;
}

static void y2_dump(const char *name, const float *data, size_t count) {
    const char *dir = getenv("CWICK_YUE2_VAE_DUMP_DIR");
    if (!dir || !*dir) return;
    char *path = malloc(strlen(dir) + strlen(name) + 2);
    if (!path) return;
    cwick_path_join(path, strlen(dir) + strlen(name) + 2, dir, name);
    cwick_write_file(path, data, count * sizeof(float));
    free(path);
}

static bool y2_mul_size(size_t a, size_t b, size_t *out) {
    if (a && b > SIZE_MAX / a) return false;
    *out = a * b;
    return true;
}

static void *y2_alloc(size_t n) {
    return n ? malloc(n) : NULL;
}

static int64_t y2_floor_div(int64_t a, int64_t b) {
    int64_t q = a / b, r = a % b;
    if (r < 0) q--;
    return q;
}

static int64_t y2_ceil_div(int64_t a, int64_t b) {
    return -y2_floor_div(-a, b);
}

static int64_t y2_conv_length(int64_t n, int kernel, int stride, int padding,
                              int dilation) {
    return (n + 2 * (int64_t)padding - dilation * (kernel - 1) - 1) / stride + 1;
}

static int64_t y2_up_length(int64_t n, int stride) {
    int padding = (stride + 1) / 2;
    return (n - 1) * stride - 2 * (int64_t)padding + 2 * stride;
}

static int64_t y2_raw_length(const yue2_vae *v, int64_t frames) {
    int64_t n = y2_conv_length(frames, 7, 1, 3, 1);
    for (int i = 0; i < v->blocks_count; i++) n = y2_up_length(n, v->strides[i]);
    return y2_conv_length(n, 7, 1, 3, 1);
}

static int64_t y2_output_length(const yue2_vae *v, int64_t frames) {
    return y2_raw_length(v, frames);
}

static y2_interval y2_back_conv(y2_interval in, int kernel, int dilation) {
    int padding = dilation * (kernel - 1) / 2;
    in.low -= padding;
    in.high = in.high - padding + dilation * (kernel - 1);
    return in;
}

static y2_interval y2_back_up(y2_interval in, int stride) {
    int kernel = 2 * stride, padding = (stride + 1) / 2;
    in.low = y2_ceil_div(in.low + padding - (kernel - 1), stride);
    in.high = y2_floor_div(in.high + padding, stride);
    return in;
}

static y2_interval y2_interval_union(y2_interval a, y2_interval b) {
    y2_interval r = {a.low < b.low ? a.low : b.low,
                     a.high > b.high ? a.high : b.high};
    return r;
}

static int y2_support_halo(const yue2_vae *v, int core) {
    int64_t edge = (int64_t)core * v->ratio - 1;
    y2_interval in = y2_back_conv((y2_interval){0, edge}, 7, 1);
    for (int b = v->blocks_count - 1; b >= 0; b--) {
        for (int r = 2; r >= 0; r--) {
            y2_interval branch = in;
            branch = y2_back_conv(branch, 1, 1);
            branch = y2_back_conv(branch, 7, y2_dilations[r]);
            in = y2_interval_union(in, branch);
        }
        in = y2_back_up(in, v->strides[b]);
    }
    in = y2_back_conv(in, 7, 1);
    int64_t need = -in.low;
    int64_t right = in.high - edge;
    if (right > need) need = right;
    if (need < 0) need = 0;
    if (need > INT32_MAX) return -1;
    return (int)need;
}

static float y2_snake_value(float x, float alpha, float inv_beta) {
    float s = sinf(x * alpha);
    return x + inv_beta * s * s;
}

static bool y2_weight_norm_row(float *out, const float *v, const float *g,
                               size_t n) {
    double sum = 0.0;
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(v[i]) || !isfinite(g[0])) return false;
        sum += (double)v[i] * v[i];
    }
    double norm = sqrt(sum);
    if (!(norm > 0.0) || !isfinite(norm)) return false;
    float scale = (float)((double)g[0] / norm);
    if (!isfinite(scale)) return false;
    for (size_t i = 0; i < n; i++) {
        out[i] = v[i] * scale;
        if (!isfinite(out[i])) return false;
    }
    return true;
}

static bool y2_get_tensor(y2_load *l, const char *name, int64_t rows,
                          int64_t cols, cwick_st_tensor *out) {
    if (cwick_safetensors_get(l->saf, name, out, l->err) != CWICK_OK) return false;
    for (size_t i = 0; i < l->saf->tensor_count; i++) {
        if (strcmp(l->saf->tensors[i].name, name) == 0) {
            if (l->seen[i]) {
                cwick_error_set(l->err, CWICK_ERR_CONTRACT,
                                "duplicate decoder tensor %s", name);
                return false;
            }
            l->seen[i] = 1;
            break;
        }
    }
    if (out->dtype != CWICK_ST_F32 || out->rows != rows || out->cols != cols ||
        !out->data || out->data_bytes != (size_t)(rows * cols) * sizeof(float)) {
        cwick_error_set(l->err, CWICK_ERR_CONTRACT,
                        "decoder tensor %s must be FP32 [%lld,%lld]", name,
                        (long long)rows, (long long)cols);
        return false;
    }
    return true;
}

static bool y2_reserve(y2_load *l, size_t bytes, unsigned char **out) {
    size_t align = (size_t)((uintptr_t)l->next & 15u);
    if (align) {
        size_t pad = 16 - align;
        if (pad > l->remaining) return false;
        l->next += pad;
        l->remaining -= pad;
    }
    if (bytes > l->remaining) {
        cwick_error_set(l->err, CWICK_ERR_MEMORY, "decoder weight arena exhausted");
        return false;
    }
    *out = l->next;
    l->next += bytes;
    l->remaining -= bytes;
    return true;
}

static bool y2_load_snake(y2_load *l, const char *base, int channels,
                          y2_snake *s) {
    char name[256];
    cwick_st_tensor a, b;
    snprintf(name, sizeof(name), "%s.alpha", base);
    if (!y2_get_tensor(l, name, 1, channels, &a)) return false;
    snprintf(name, sizeof(name), "%s.beta", base);
    if (!y2_get_tensor(l, name, 1, channels, &b)) return false;
    const float *ap = a.data, *bp = b.data;
    if (!y2_finite(ap, (size_t)channels) || !y2_finite(bp, (size_t)channels)) {
        cwick_error_set(l->err, CWICK_ERR_CONTRACT,
                        "decoder activation %s contains non-finite values", base);
        return false;
    }
    unsigned char *alpha, *inv;
    size_t bytes = (size_t)channels * sizeof(float);
    if (!y2_reserve(l, bytes, &alpha) || !y2_reserve(l, bytes, &inv)) return false;
    for (int c = 0; c < channels; c++) {
        float av = expf(ap[c]);
        float denominator = expf(bp[c]) + 1e-9f;
        if (!isfinite(av) || !isfinite(denominator) || denominator <= 0.0f) {
            cwick_error_set(l->err, CWICK_ERR_CONTRACT,
                            "decoder activation %s overflows its log parameters", base);
            return false;
        }
        ((float *)alpha)[c] = av;
        ((float *)inv)[c] = 1.0f / denominator;
    }
    s->alpha = (const float *)alpha;
    s->inv_beta = (const float *)inv;
    s->channels = channels;
    return true;
}

static bool y2_load_conv(y2_load *l, const char *base, int in, int out,
                         int kernel, int bias, int transpose, y2_conv *c) {
    char name[256];
    cwick_st_tensor v, g, b;
    int norm_rows = transpose ? in : out;
    int64_t norm_cols = (int64_t)(transpose ? out : in) * kernel;
    snprintf(name, sizeof(name), "%s.weight_v", base);
    if (!y2_get_tensor(l, name, norm_rows, norm_cols, &v)) return false;
    snprintf(name, sizeof(name), "%s.weight_g", base);
    if (!y2_get_tensor(l, name, norm_rows, 1, &g)) return false;
    const float *vp = v.data, *gp = g.data;
    if (!y2_finite(gp, (size_t)norm_rows)) {
        cwick_error_set(l->err, CWICK_ERR_CONTRACT,
                        "decoder tensor %s.weight_g contains non-finite values", base);
        return false;
    }
    size_t plane, plane_bytes, bytes;
    if (!y2_mul_size((size_t)(transpose ? out : in), (size_t)kernel, &plane) ||
        !y2_mul_size(plane, sizeof(float), &plane_bytes) ||
        !y2_mul_size((size_t)norm_rows, plane_bytes, &bytes)) {
        cwick_error_set(l->err, CWICK_ERR_CONTRACT, "decoder tensor size overflow");
        return false;
    }
    unsigned char *w, *normalized;
    if (!y2_reserve(l, bytes, &w)) return false;
    normalized = y2_alloc(bytes);
    if (!normalized) {
        cwick_error_set(l->err, CWICK_ERR_MEMORY, "cannot normalize decoder tensor %s", base);
        return false;
    }
    float *wp = (float *)w, *np = (float *)normalized;
    for (int n = 0; n < norm_rows; n++) {
        if (!y2_weight_norm_row(np + (size_t)n * plane,
                                vp + (size_t)n * plane, gp + n, plane)) {
            free(normalized);
            cwick_error_set(l->err, CWICK_ERR_CONTRACT,
                            "invalid weight normalization in %s", base);
            return false;
        }
    }
    /* Conv1d stores [out][in][kernel], ConvTranspose1d stores
     * [in][out][kernel]. Both become tap-major [kernel][out][in]. */
    for (int k = 0; k < kernel; k++) {
        for (int o = 0; o < out; o++) {
            for (int i = 0; i < in; i++) {
                size_t source = transpose
                    ? ((size_t)i * out + o) * kernel + k
                    : ((size_t)o * in + i) * kernel + k;
                wp[((size_t)k * out + o) * in + i] = np[source];
            }
        }
    }
    free(normalized);
    c->w = wp;
    c->in = in;
    c->out = out;
    c->kernel = kernel;
    c->dilation = 1;
    c->bias = NULL;
    if (bias) {
        snprintf(name, sizeof(name), "%s.bias", base);
        if (!y2_get_tensor(l, name, 1, out, &b)) return false;
        if (!y2_finite((const float *)b.data, (size_t)out)) {
            cwick_error_set(l->err, CWICK_ERR_CONTRACT,
                            "decoder tensor %s.bias contains non-finite values", name);
            return false;
        }
        unsigned char *bp;
        if (!y2_reserve(l, (size_t)out * sizeof(float), &bp)) return false;
        memcpy(bp, b.data, (size_t)out * sizeof(float));
        c->bias = (const float *)bp;
    }
    return true;
}

static bool y2_load_residual(y2_load *l, const char *base, int channels,
                             int dilation, y2_residual *r) {
    char name[256];
    r->dilation = dilation;
    snprintf(name, sizeof(name), "%s.layers.0", base);
    if (!y2_load_snake(l, name, channels, &r->pre)) return false;
    snprintf(name, sizeof(name), "%s.layers.1", base);
    if (!y2_load_conv(l, name, channels, channels, 7, 1, 0, &r->wide)) return false;
    r->wide.dilation = dilation;
    snprintf(name, sizeof(name), "%s.layers.2", base);
    if (!y2_load_snake(l, name, channels, &r->post)) return false;
    snprintf(name, sizeof(name), "%s.layers.3", base);
    return y2_load_conv(l, name, channels, channels, 1, 1, 0, &r->point);
}

static bool y2_json_int(json_value *v, const char *name, int64_t expected,
                        cwick_error *err) {
    if (!v || v->kind != JSON_NUMBER || v->number != (double)expected) {
        cwick_error_set(err, CWICK_ERR_CONTRACT, "VAE config %s must be %lld",
                        name, (long long)expected);
        return false;
    }
    return true;
}

static bool y2_json_bool(json_value *v, const char *name, bool expected,
                         cwick_error *err) {
    if (!v || v->kind != JSON_BOOL || v->boolean != expected) {
        cwick_error_set(err, CWICK_ERR_CONTRACT, "VAE config %s must be %s",
                        name, expected ? "true" : "false");
        return false;
    }
    return true;
}

static bool y2_config(yue2_vae *v, const char *root, cwick_error *err) {
    char path[1152];
    cwick_path_join(path, sizeof(path), root, "config.json");
    char *text = NULL;
    size_t len = 0;
    if (cwick_read_file(path, &text, &len) != 0) {
        cwick_error_set(err, CWICK_ERR_IO, "cannot read %s", path);
        return false;
    }
    json_value *j = cwick_json_parse(text, len, err);
    free(text);
    if (!j) return false;
    bool ok = false;
    json_value *d = cwick_json_get(j, "decoder_config");
    const char *model_type = cwick_json_str(cwick_json_get(j, "model_type"));
    const char *dtype = cwick_json_str(cwick_json_get(j, "dtype"));
    const char *variant = cwick_json_str(cwick_json_get(j, "release_variant"));
    const char *snake = d ? cwick_json_str(cwick_json_get(d, "snake_type")) : NULL;
    if (!d || d->kind != JSON_OBJECT || !model_type || strcmp(model_type, "yue2_vae") ||
        !dtype || strcmp(dtype, "float32") || !variant || strcmp(variant, "standard") ||
        !snake || strcmp(snake, "vanilla")) {
        cwick_error_set(err, CWICK_ERR_CONTRACT,
                        "VAE config must describe the standard FP32 vanilla decoder");
        goto done;
    }
    ok = y2_json_int(cwick_json_get(j, "sample_rate"), "sample_rate", YUE2_VAE_RATE, err) &&
         y2_json_int(cwick_json_get(j, "latent_dim"), "latent_dim", YUE2_LATENT_DIM, err) &&
         y2_json_int(cwick_json_get(j, "downsampling_ratio"), "downsampling_ratio", Y2_RATIO, err) &&
         y2_json_int(cwick_json_get(j, "audio_channels"), "audio_channels", YUE2_VAE_CHANNELS, err) &&
         y2_json_int(cwick_json_get(j, "decode_core_frames"), "decode_core_frames", Y2_CORE, err) &&
         y2_json_int(cwick_json_get(j, "decode_halo_frames"), "decode_halo_frames", Y2_HALO, err) &&
         y2_json_int(cwick_json_get(d, "channels"), "decoder channels", 64, err) &&
         y2_json_int(cwick_json_get(d, "latent_dim"), "decoder latent_dim", YUE2_LATENT_DIM, err) &&
         y2_json_int(cwick_json_get(d, "out_channels"), "decoder out_channels", YUE2_VAE_CHANNELS, err) &&
         y2_json_bool(cwick_json_get(d, "use_snake"), "use_snake", true, err) &&
         y2_json_bool(cwick_json_get(d, "use_filter"), "use_filter", false, err) &&
         y2_json_bool(cwick_json_get(d, "final_tanh"), "final_tanh", false, err);
    json_value *mults = cwick_json_get(d, "c_mults");
    json_value *strides = cwick_json_get(d, "strides");
    if (!ok || !mults || mults->kind != JSON_ARRAY || mults->count != Y2_BLOCKS ||
        !strides || strides->kind != JSON_ARRAY || strides->count != Y2_BLOCKS) {
        if (ok) cwick_error_set(err, CWICK_ERR_CONTRACT, "VAE decoder geometry mismatch");
        goto done;
    }
    for (int i = 0; i < Y2_BLOCKS; i++) {
        int64_t m = 1 << i, s = y2_strides[i];
        if (!y2_json_int(cwick_json_array_at(mults, (size_t)i), "c_mults", m, err) ||
            !y2_json_int(cwick_json_array_at(strides, (size_t)i), "strides", s, err)) {
            ok = false;
            goto done;
        }
    }
    v->blocks_count = Y2_BLOCKS;
    memcpy(v->channels, y2_channels, sizeof(v->channels));
    for (int i = 0; i < Y2_BLOCKS; i++)
        v->strides[i] = y2_strides[Y2_BLOCKS - 1 - i];
    v->latent_dim = YUE2_LATENT_DIM;
    v->out_channels = YUE2_VAE_CHANNELS;
    v->ratio = Y2_RATIO;
    v->trim = Y2_TRIM;
    v->core = Y2_CORE;
    v->halo = Y2_HALO;
    v->required_halo = y2_support_halo(v, v->core);
    if (v->required_halo < 0 ||
        y2_raw_length(v, 1) != (int64_t)v->ratio - v->trim) {
        cwick_error_set(err, CWICK_ERR_CONTRACT,
                        "VAE decoder support/length mismatch: halo %d, raw %lld, expected %lld",
                        v->required_halo, (long long)y2_raw_length(v, 1),
                        (long long)((int64_t)v->ratio - v->trim));
        ok = false;
        goto done;
    }
done:
    cwick_json_free(j);
    return ok;
}

static bool y2_manifest(const char *root, uint64_t shard_bytes, cwick_error *err) {
    char path[1152];
    cwick_path_join(path, sizeof(path), root, "weights_manifest.json");
    char *text = NULL;
    size_t len = 0;
    if (cwick_read_file(path, &text, &len) != 0) {
        cwick_error_set(err, CWICK_ERR_IO, "cannot read %s", path);
        return false;
    }
    json_value *j = cwick_json_parse(text, len, err);
    free(text);
    if (!j) return false;
    json_value *files = cwick_json_get(j, "files");
    json_value *f = files ? cwick_json_get(files, "model.safetensors") : NULL;
    json_value *bytes = f ? cwick_json_get(f, "bytes") : NULL;
    bool ok = y2_json_int(cwick_json_get(j, "schema"), "manifest schema", 1, err) &&
              bytes && bytes->kind == JSON_NUMBER &&
              (uint64_t)bytes->number == shard_bytes;
    if (!ok && err->status == CWICK_OK)
        cwick_error_set(err, CWICK_ERR_CONTRACT, "VAE weights manifest size mismatch");
    cwick_json_free(j);
    return ok;
}

static int y2_block_out(const yue2_vae *v, int block) {
    return block + 1 < v->blocks_count ? v->channels[v->blocks_count - 2 - block]
                                      : v->channels[0];
}

static size_t y2_stage_capacity(const yue2_vae *v, int64_t frames) {
    size_t largest = 0;
    int64_t n = frames;
    int channels = v->channels[v->blocks_count - 1];
    size_t count;
    if (!y2_mul_size((size_t)n, (size_t)channels, &count)) return SIZE_MAX;
    largest = count;
    for (int b = 0; b < v->blocks_count; b++) {
        n = y2_up_length(n, v->strides[b]);
        channels = y2_block_out(v, b);
        if (!y2_mul_size((size_t)n, (size_t)channels, &count)) return SIZE_MAX;
        if (count > largest) largest = count;
    }
    if (largest > SIZE_MAX / sizeof(float)) return SIZE_MAX;
    return largest * sizeof(float);
}

static void y2_release(yue2_vae *v) {
    if (!v) return;
    if (v->gpu) h3v_gpu_views_release();
    if (v->locked) cwick_mem_unlock_range(v->locked, v->locked_bytes);
    free(v->weights);
    cwick_safetensors_close(&v->saf);
    free(v);
}

bool yue2_vae_open(yue2_vae **out, const char *root, cwick_error *err) {
    cwick_error_clear(err);
    if (!out || !root) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT, "VAE needs an output handle and root");
        return false;
    }
    *out = NULL;
    yue2_vae *v = calloc(1, sizeof(*v));
    if (!v) {
        cwick_error_set(err, CWICK_ERR_MEMORY, "cannot allocate VAE decoder");
        return false;
    }
    if (!y2_config(v, root, err)) goto fail;
    if (cwick_safetensors_open(root, &v->saf, err) != CWICK_OK) goto fail;
    if (!y2_manifest(root, v->saf.total_bytes, err)) goto fail;

    size_t bytes = 0, normalization_temp = 0;
    int decoder_tensors = 0;
    for (size_t i = 0; i < v->saf.tensor_count; i++) {
        cwick_st_tensor *t = &v->saf.tensors[i];
        if (strncmp(t->name, "decoder.", 8) != 0) continue;
        decoder_tensors++;
        if (t->dtype != CWICK_ST_F32) {
            cwick_error_set(err, CWICK_ERR_CONTRACT,
                            "decoder tensor %s is not FP32", t->name);
            goto fail;
        }
        size_t n = t->data_bytes / sizeof(float);
        if (!y2_finite((const float *)t->data, n)) {
            cwick_error_set(err, CWICK_ERR_CONTRACT,
                            "decoder tensor %s contains non-finite values", t->name);
            goto fail;
        }
        size_t add = t->data_bytes;
        size_t nl = strlen(t->name);
        if (nl >= 9 && strcmp(t->name + nl - 9, ".weight_g") == 0) add = 0;
        if (nl >= 9 && strcmp(t->name + nl - 9, ".weight_v") == 0 &&
            t->data_bytes > normalization_temp) normalization_temp = t->data_bytes;
        if (nl >= 5 && strcmp(t->name + nl - 5, ".beta") == 0) add = t->data_bytes;
        if (add > SIZE_MAX - bytes) {
            cwick_error_set(err, CWICK_ERR_CONTRACT, "decoder byte total overflow");
            goto fail;
        }
        bytes += add;
    }
    int tile_halo = v->required_halo > v->halo ? v->required_halo : v->halo;
    size_t scratch = y2_stage_capacity(v, (int64_t)v->core + 2 * tile_halo);
    if (scratch == SIZE_MAX || scratch > SIZE_MAX / 3 ||
        normalization_temp > SIZE_MAX - 3 * scratch || scratch > SIZE_MAX - bytes) {
        cwick_error_set(err, CWICK_ERR_MEMORY, "decoder workspace size overflow");
        goto fail;
    }
    cwick_mem_fit_model(bytes, 3 * scratch + normalization_temp, 0, &v->fit);
    if (!v->fit.fits) {
        cwick_error_set(err, CWICK_ERR_MEMORY,
                        "decoder weights and workspace need %.2f GiB; policy ceiling is %.2f GiB",
                        cwick_gib(bytes + 3 * scratch), cwick_gib(v->fit.target_bytes));
        goto fail;
    }
    v->weight_bytes = bytes;
    v->weights = y2_alloc(bytes);
    unsigned char *seen = calloc(v->saf.tensor_count ? v->saf.tensor_count : 1, 1);
    if (!v->weights || !seen) {
        free(seen);
        cwick_error_set(err, CWICK_ERR_MEMORY, "cannot allocate %.2f GiB decoder", cwick_gib(bytes));
        goto fail;
    }
    y2_load l = {v, &v->saf, seen, (unsigned char *)v->weights, bytes, err};
    int in = v->channels[Y2_BLOCKS - 1];
    if (!y2_load_conv(&l, "decoder.layers.0", v->latent_dim, in, 7, 1, 0, &v->input)) goto load_fail;
    for (int b = 0; b < Y2_BLOCKS; b++) {
        char base[80];
        int out_ch = y2_block_out(v, b);
        snprintf(base, sizeof(base), "decoder.layers.%d", b + 1);
        y2_block *block = &v->blocks[b];
        snprintf(base, sizeof(base), "decoder.layers.%d.layers.0", b + 1);
        if (!y2_load_snake(&l, base, in, &block->pre)) goto load_fail;
        snprintf(base, sizeof(base), "decoder.layers.%d.layers.1", b + 1);
        if (!y2_load_conv(&l, base, in, out_ch, 2 * v->strides[b], 1, 1, &block->up)) goto load_fail;
        for (int r = 0; r < 3; r++) {
            snprintf(base, sizeof(base), "decoder.layers.%d.layers.%d", b + 1, r + 2);
            if (!y2_load_residual(&l, base, out_ch, y2_dilations[r],
                                  &block->residual[r])) goto load_fail;
        }
        in = out_ch;
    }
    if (!y2_load_snake(&l, "decoder.layers.7", in, &v->final) ||
        !y2_load_conv(&l, "decoder.layers.8", in, v->out_channels, 7, 0, 0, &v->output)) goto load_fail;
    for (size_t i = 0; i < v->saf.tensor_count; i++) {
        if (strncmp(v->saf.tensors[i].name, "decoder.", 8) == 0 && !seen[i]) {
            cwick_error_set(err, CWICK_ERR_CONTRACT,
                            "unexpected decoder tensor %s", v->saf.tensors[i].name);
            goto load_fail;
        }
    }
    if (decoder_tensors != 217) {
        cwick_error_set(err, CWICK_ERR_CONTRACT,
                        "decoder tensor count %d does not match the 217-tensor contract",
                        decoder_tensors);
        goto load_fail;
    }
    free(seen);
    seen = NULL;
    cwick_safetensors_close(&v->saf);
    if (v->fit.wire) {
        long page = sysconf(_SC_PAGESIZE);
        size_t ps = page > 0 ? (size_t)page : 16384;
        uintptr_t lo = (uintptr_t)v->weights & ~(uintptr_t)(ps - 1);
        uintptr_t hi = ((uintptr_t)v->weights + bytes + ps - 1) & ~(uintptr_t)(ps - 1);
        v->locked = (void *)lo;
        v->locked_bytes = (size_t)(hi - lo);
        cwick_mem_lock_range(v->locked, v->locked_bytes, "audio decoder weights");
    }
    v->gpu = h3v_gpu_on() && !getenv("CWICK_YUE2_VAE_CPU");
    if (v->gpu) h3v_gpu_adopt(v->weights, bytes);
    CWICK_INFO("vae", "audio decoder resident: %.2f GiB weights, %.2f GiB workspace, "
                     "support halo %d frames (%s)", cwick_gib(bytes), cwick_gib(3 * scratch),
               v->required_halo, v->gpu ? "Metal FP32 GEMM" : "CPU FP32 GEMM");
    *out = v;
    return true;
load_fail:
    free(seen);
fail:
    y2_release(v);
    return false;
}

void yue2_vae_close(yue2_vae *v) {
    y2_release(v);
}

static bool y2_product(const float *a, const float *w, float *c,
                       int rows, int k, int cols, int lda, int ldc,
                       int first, int use_gpu) {
    if (rows <= 0) return true;
    if (use_gpu && rows >= 32 && (int64_t)rows * k * cols >= Y2_CONV_WORK) {
        if (first) {
            if (h3v_gpu_gemm_f32(a, w, c, rows, k, cols, lda, ldc)) return true;
        } else if (h3v_gpu_gemm_f32_accum(a, w, c, rows, k, cols, lda, ldc)) {
            return true;
        }
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, rows, cols, k,
                1.0f, a, lda, w, k, 1.0f, c, ldc);
    return true;
}

static bool y2_conv_apply(const float *x, float *y, int64_t length,
                          const y2_conv *c, int use_gpu,
                          const _Atomic int *cancel, cwick_error *err) {
    int padding = c->dilation * (c->kernel - 1) / 2;
    memset(y, 0, (size_t)length * c->out * sizeof(float));
    int wrote = 0;
    for (int k = 0; k < c->kernel; k++) {
        if (y2_cancelled(cancel)) goto cancelled;
        int64_t first = (int64_t)padding - (int64_t)k * c->dilation;
        int64_t x0 = first < 0 ? -first : 0;
        int64_t y0 = first > 0 ? first : 0;
        int64_t rows = length - (x0 > y0 ? x0 : y0);
        if (rows <= 0) continue;
        const float *a = x + (size_t)x0 * c->in;
        float *b = y + (size_t)y0 * c->out;
        const float *w = c->w + (size_t)k * c->out * c->in;
        if (!y2_product(a, w, b, (int)rows, c->in, c->out,
                        c->in, c->out, !wrote, use_gpu)) {
            cwick_error_set(err, CWICK_ERR_STATE, "decoder GEMM failed");
            return false;
        }
        wrote = 1;
    }
    if (c->bias) {
        for (int64_t t = 0; t < length; t++)
            for (int o = 0; o < c->out; o++) y[(size_t)t * c->out + o] += c->bias[o];
    }
    return true;
cancelled:
    cwick_error_set(err, CWICK_ERR_STATE, "audio decode cancelled");
    return false;
}

static bool y2_up_apply(const float *x, float *y, int64_t in_length,
                        int64_t out_length, const y2_conv *c, int use_gpu,
                        const _Atomic int *cancel, cwick_error *err) {
    int stride = c->kernel / 2;
    int padding = (stride + 1) / 2;
    memset(y, 0, (size_t)out_length * c->out * sizeof(float));
    int wrote = 0;
    for (int k = 0; k < c->kernel; k++) {
        if (y2_cancelled(cancel)) goto cancelled;
        int64_t start = (k - padding) % stride;
        if (start < 0) start += stride;
        int64_t input0 = (start + padding - k) / stride;
        int64_t skip = input0 < 0 ? -input0 : 0;
        int64_t t0 = start + skip * stride;
        int64_t rows = in_length - input0 - skip;
        if (t0 >= out_length || rows <= 0) continue;
        int64_t available = y2_ceil_div(out_length - t0, stride);
        if (available < rows) rows = available;
        const float *a = x + (size_t)(input0 + skip) * c->in;
        float *b = y + (size_t)t0 * c->out;
        const float *w = c->w + (size_t)k * c->out * c->in;
        if (!y2_product(a, w, b, (int)rows, c->in, c->out,
                        c->in, stride * c->out, !wrote, use_gpu)) {
            cwick_error_set(err, CWICK_ERR_STATE, "decoder transposed GEMM failed");
            return false;
        }
        wrote = 1;
    }
    if (c->bias) {
        for (int64_t t = 0; t < out_length; t++)
            for (int o = 0; o < c->out; o++) y[(size_t)t * c->out + o] += c->bias[o];
    }
    return true;
cancelled:
    cwick_error_set(err, CWICK_ERR_STATE, "audio decode cancelled");
    return false;
}

static bool y2_snake_apply(float *x, int64_t length, const y2_snake *s,
                           const _Atomic int *cancel, cwick_error *err) {
    for (int64_t t = 0; t < length; t++) {
        if ((t & 4095) == 0 && y2_cancelled(cancel)) {
            cwick_error_set(err, CWICK_ERR_STATE, "audio decode cancelled");
            return false;
        }
        float *row = x + (size_t)t * s->channels;
        for (int c = 0; c < s->channels; c++)
            row[c] = y2_snake_value(row[c], s->alpha[c], s->inv_beta[c]);
    }
    return true;
}

static bool y2_residual_apply(float *x, float *tmp, float *residual, int64_t length,
                              const y2_residual *r, int use_gpu,
                              const _Atomic int *cancel, cwick_error *err) {
    memcpy(residual, x, (size_t)length * r->wide.out * sizeof(float));
    if (!y2_snake_apply(x, length, &r->pre, cancel, err)) return false;
    if (r->dilation == 1 && r->wide.out == 1024) y2_dump("res_pre.bin", x, (size_t)length * r->wide.out);
    if (!y2_conv_apply(x, tmp, length, &r->wide, use_gpu, cancel, err)) return false;
    if (r->dilation == 1 && r->wide.out == 1024) y2_dump("res_wide.bin", tmp, (size_t)length * r->wide.out);
    if (!y2_snake_apply(tmp, length, &r->post, cancel, err)) return false;
    if (r->dilation == 1 && r->wide.out == 1024) y2_dump("res_post.bin", tmp, (size_t)length * r->wide.out);
    /* GEMM cannot alias its activation and result. Run the pointwise unit in
     * bounded row blocks and copy back, rather than keeping a third plane. */
    int64_t rows = length < 256 ? length : 256;
    size_t block_count;
    if (!y2_mul_size((size_t)rows, (size_t)r->point.out, &block_count) ||
        block_count > SIZE_MAX / sizeof(float)) {
        cwick_error_set(err, CWICK_ERR_MEMORY, "pointwise decoder workspace overflow");
        return false;
    }
    float *point_tmp = y2_alloc(block_count * sizeof(float));
    if (!point_tmp) {
        cwick_error_set(err, CWICK_ERR_MEMORY, "cannot allocate pointwise decoder workspace");
        return false;
    }
    bool ok = true;
    for (int64_t start = 0; start < length; start += rows) {
        int64_t count = length - start;
        if (count > rows) count = rows;
        if (!y2_conv_apply(tmp + (size_t)start * r->point.in, point_tmp, count,
                           &r->point, use_gpu, cancel, err)) { ok = false; break; }
        memcpy(tmp + (size_t)start * r->point.out, point_tmp,
               (size_t)count * r->point.out * sizeof(float));
    }
    if (r->dilation == 1 && r->wide.out == 1024) y2_dump("res_point.bin", tmp, (size_t)length * r->wide.out);
    free(point_tmp);
    if (!ok) return false;
    for (int64_t t = 0; t < length; t++)
        for (int c = 0; c < r->wide.out; c++) {
            size_t at = (size_t)t * r->wide.out + c;
            x[at] = residual[at] + tmp[at];
        }
    return true;
}

static bool y2_decode_tile(const yue2_vae *v, const float *latent, int64_t frames,
                           float *a, float *b, float *residual, float *out,
                           const _Atomic int *cancel, cwick_error *err) {
    int64_t n = frames;
    int channels = v->channels[v->blocks_count - 1];
    if (!y2_conv_apply(latent, a, n, &v->input, v->gpu, cancel, err)) return false;
    y2_dump("input.bin", a, (size_t)n * v->input.out);
    for (int block = 0; block < v->blocks_count; block++) {
        if (y2_cancelled(cancel)) {
            cwick_error_set(err, CWICK_ERR_STATE, "audio decode cancelled");
            return false;
        }
        const y2_block *d = &v->blocks[block];
        if (!y2_snake_apply(a, n, &d->pre, cancel, err)) return false;
        char pre_name[32];
        snprintf(pre_name, sizeof(pre_name), "pre%d.bin", block);
        y2_dump(pre_name, a, (size_t)n * channels);
        int64_t next = y2_up_length(n, v->strides[block]);
        /* Metal's no-copy GEMM wrapper cannot represent this strided output
           span safely across tiles; keep the transposed convolution on CPU. */
        if (!y2_up_apply(a, b, n, next, &d->up, 0, cancel, err)) return false;
        float *swap = a; a = b; b = swap;
        n = next;
        channels = d->up.out;
        char up_name[32];
        snprintf(up_name, sizeof(up_name), "up%d.bin", block);
        y2_dump(up_name, a, (size_t)n * channels);
        for (int r = 0; r < 3; r++) {
            if (!y2_residual_apply(a, b, residual, n, &d->residual[r], v->gpu, cancel, err)) return false;
            char residual_name[32];
            snprintf(residual_name, sizeof(residual_name), "res%d_%d.bin", block, r);
            y2_dump(residual_name, a, (size_t)n * channels);
        }
        size_t count = (size_t)n * channels;
        if (!y2_finite(a, count)) {
            cwick_error_set(err, CWICK_ERR_CONTRACT, "non-finite decoder block %d output", block);
            return false;
        }
        char name[32];
        snprintf(name, sizeof(name), "block%d.bin", block);
        y2_dump(name, a, count);
    }
    if (!y2_snake_apply(a, n, &v->final, cancel, err)) return false;
    y2_dump("final_snake.bin", a, (size_t)n * v->final.channels);
    if (!y2_conv_apply(a, out, n, &v->output, v->gpu, cancel, err)) return false;
    y2_dump("output.bin", out, (size_t)n * v->out_channels);
    size_t count = (size_t)n * v->out_channels;
    if (!y2_finite(out, count)) {
        cwick_error_set(err, CWICK_ERR_CONTRACT, "non-finite decoded audio");
        return false;
    }
    return true;
}

bool yue2_vae_decode(const yue2_vae *vae, const float *latents, int64_t frames,
                     float **audio, int64_t *samples, yue2_progress_fn progress,
                     void *progress_ctx, const _Atomic int *cancel, cwick_error *err) {
    cwick_error_clear(err);
    if (!vae || !latents || !audio || !samples || frames < 1 ||
        frames > (INT64_MAX - 64) / Y2_RATIO) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT, "invalid audio decoder arguments");
        return false;
    }
    *audio = NULL;
    *samples = 0;
    if (y2_cancelled(cancel)) {
        cwick_error_set(err, CWICK_ERR_STATE, "audio decode cancelled");
        return false;
    }
    size_t latent_count;
    if (!y2_mul_size((size_t)frames, (size_t)vae->latent_dim, &latent_count)) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT, "latent size overflow");
        return false;
    }
    for (size_t i = 0; i < latent_count; i++) {
        if ((i & ((1u << 20) - 1)) == 0 && y2_cancelled(cancel)) {
            cwick_error_set(err, CWICK_ERR_STATE, "audio decode cancelled");
            return false;
        }
        if (!isfinite(latents[i])) {
            cwick_error_set(err, CWICK_ERR_ARGUMENT, "latents contain non-finite values");
            return false;
        }
    }
    int64_t total = y2_output_length(vae, frames);
    y2_dump("input_weight.bin", vae->input.w,
            (size_t)vae->input.kernel * vae->input.out * vae->input.in);
    y2_dump("input_bias.bin", vae->input.bias, (size_t)vae->input.out);
    size_t output_count;
    if (!y2_mul_size((size_t)total, (size_t)vae->out_channels, &output_count) ||
        output_count > SIZE_MAX / sizeof(float)) {
        cwick_error_set(err, CWICK_ERR_MEMORY, "decoded audio size overflow");
        return false;
    }
    int64_t tiles = (frames + vae->core - 1) / vae->core;
    int tile_halo = vae->required_halo > vae->halo ? vae->required_halo : vae->halo;
    int64_t max_tile_frames = vae->core + 2 * tile_halo;
    size_t capacity = y2_stage_capacity(vae, max_tile_frames);
    size_t output_bytes = output_count * sizeof(float);
    size_t wave_count;
    int64_t raw_tile = y2_raw_length(vae, max_tile_frames);
    if (raw_tile < 0 || !y2_mul_size((size_t)raw_tile, (size_t)vae->out_channels,
                                    &wave_count) || wave_count > SIZE_MAX / sizeof(float)) {
        cwick_error_set(err, CWICK_ERR_MEMORY, "decoder tile output size overflow");
        return false;
    }
    size_t wave_bytes = wave_count * sizeof(float);
    if (capacity == SIZE_MAX || capacity > SIZE_MAX / 3 ||
        wave_bytes > SIZE_MAX - 3 * capacity ||
        output_bytes > SIZE_MAX - 3 * capacity - wave_bytes) {
        cwick_error_set(err, CWICK_ERR_MEMORY, "decoder workspace size overflow");
        return false;
    }
    size_t point_bytes = (size_t)256 * vae->channels[vae->blocks_count - 1] * sizeof(float);
    if (point_bytes > SIZE_MAX - 3 * capacity - wave_bytes - output_bytes) {
        cwick_error_set(err, CWICK_ERR_MEMORY, "decoder workspace size overflow");
        return false;
    }
    cwick_model_fit fit;
    cwick_mem_fit_model(vae->weight_bytes,
                        3 * capacity + wave_bytes + output_bytes + point_bytes, 0, &fit);
    if (!fit.fits) {
        cwick_error_set(err, CWICK_ERR_MEMORY,
                        "decode weights, workspace and output exceed the %.2f GiB policy",
                        cwick_gib(fit.target_bytes));
        return false;
    }
    float *a = y2_alloc(capacity), *b = y2_alloc(capacity);
    float *residual = y2_alloc(capacity);
    float *wave = y2_alloc(wave_bytes);
    float *result = y2_alloc(output_bytes);
    if (!a || !b || !residual || !wave || !result) {
        free(a); free(b); free(residual); free(wave); free(result);
        cwick_error_set(err, CWICK_ERR_MEMORY, "cannot allocate audio decode workspace/output");
        return false;
    }
    bool ok = true;
    if (progress) progress(progress_ctx, "vae", 0, tiles, 0.0);
    for (int64_t tile = 0; tile < tiles && ok; tile++) {
        int64_t start = tile * vae->core;
        int64_t end = start + vae->core;
        if (end > frames) end = frames;
        int64_t left = start - vae->halo;
        if (left < 0) left = 0;
        int64_t right = end + vae->halo;
        if (right > frames) right = frames;
        /* Keep the configured outer halo and any exact support requirement.
         * Every output core is copied directly, with no blending. */
        int64_t exact_left = start - vae->required_halo;
        int64_t exact_right = end + vae->required_halo;
        if (exact_left < 0) exact_left = 0;
        if (exact_right > frames) exact_right = frames;
        if (exact_left < left) left = exact_left;
        if (exact_right > right) right = exact_right;
        int64_t tile_frames = right - left;
        ok = y2_decode_tile(vae, latents + (size_t)left * vae->latent_dim,
                            tile_frames, a, b, residual, wave, cancel, err);
        if (!ok) break;
        int64_t out_start = start * vae->ratio;
        int64_t out_end = end * vae->ratio;
        if (out_end > total) out_end = total;
        int64_t crop = (start - left) * vae->ratio;
        int64_t count = out_end - out_start;
        if (crop < 0 || count < 0 || crop > y2_raw_length(vae, tile_frames) - count) {
            cwick_error_set(err, CWICK_ERR_CONTRACT, "decoder tile does not cover its core");
            ok = false;
            break;
        }
        for (int64_t i = 0; i < count; i++) {
            if ((i & 65535) == 0 && y2_cancelled(cancel)) {
                cwick_error_set(err, CWICK_ERR_STATE, "audio decode cancelled");
                ok = false;
                break;
            }
            for (int c = 0; c < vae->out_channels; c++)
                result[(size_t)(out_start + i) * vae->out_channels + c] =
                    wave[(size_t)(crop + i) * vae->out_channels + c];
        }
        if (ok && progress)
            progress(progress_ctx, "vae", tile + 1, tiles,
                     (double)(tile + 1) / (double)tiles);
    }
    free(a); free(b); free(residual); free(wave);
    if (!ok) free(result);
    else {
        *audio = result;
        *samples = total;
    }
    return ok;
}

static bool y2_close(float a, float b, float tol) {
    return fabsf(a - b) <= tol * (1.0f + fmaxf(fabsf(a), fabsf(b)));
}

static y2_conv y2_toy_conv(int in, int out, int kernel, float *w,
                           const float *bias, int identity_center) {
    memset(w, 0, (size_t)kernel * in * out * sizeof(float));
    if (identity_center) {
        int k = kernel / 2;
        for (int c = 0; c < in && c < out; c++)
            w[((size_t)k * out + c) * in + c] = 1.0f;
    }
    return (y2_conv){w, bias, in, out, kernel, 1};
}

bool yue2_vae_selftest(void) {
    bool ok = true;
    const int64_t lengths[] = {1, 2, 3, 1024, 1025};
    for (size_t i = 0; i < sizeof(lengths) / sizeof(lengths[0]); i++) {
        int64_t frames = lengths[i];
        int64_t n = frames;
        for (int b = 0; b < Y2_BLOCKS; b++)
            n = y2_up_length(n, y2_strides[Y2_BLOCKS - 1 - b]);
        int64_t expected = (int64_t)Y2_RATIO * frames - Y2_TRIM;
        if (n != expected || expected < 1) ok = false;
    }
    float av = expf(logf(2.0f)), bv = expf(logf(3.0f));
    for (int i = -4; i <= 4; i++) {
        float x = (float)i * 0.37f;
        double expected = x + sin(2.0 * x) * sin(2.0 * x) / (3.0 + 1e-9);
        if (!y2_close(y2_snake_value(x, av, 1.0f / (bv + 1e-9f)),
                      (float)expected, 2e-6f)) ok = false;
    }
    float vv[3] = {3.0f, 4.0f, 0.0f}, gg[1] = {2.0f}, ww[3];
    if (!y2_weight_norm_row(ww, vv, gg, 3) ||
        !y2_close(ww[0], 1.2f, 1e-6f) || !y2_close(ww[1], 1.6f, 1e-6f) ||
        fabsf(ww[2]) > 1e-7f) ok = false;
    float zero[3] = {0, 0, 0};
    if (y2_weight_norm_row(ww, zero, gg, 3)) ok = false;

    /* Compare both convolution forms with a direct scalar evaluation. This
     * pins tap order, transposed-conv phase and zero-padded boundary samples. */
    float nx[15], nw[2 * 3 * 7], ny[5 * 2], nb[2] = {0.125f, -0.25f};
    for (int i = 0; i < 15; i++) nx[i] = (float)((i * 7) % 11 - 5) * 0.11f;
    for (int i = 0; i < 2 * 3 * 7; i++) nw[i] = (float)((i * 5) % 13 - 6) * 0.03f;
    y2_conv nc = {nw, nb, 3, 2, 7, 1};
    cwick_error numerical_err;
    cwick_error_clear(&numerical_err);
    if (!y2_conv_apply(nx, ny, 5, &nc, 0, NULL, &numerical_err)) ok = false;
    for (int t = 0; t < 5; t++) for (int o = 0; o < 2; o++) {
        float acc = nb[o];
        for (int k = 0; k < 7; k++) for (int i = 0; i < 3; i++) {
            int at = t + k - 3;
            if (at >= 0 && at < 5) acc += nx[at * 3 + i] * nw[(k * 2 + o) * 3 + i];
        }
        if (!y2_close(ny[t * 2 + o], acc, 2e-6f)) ok = false;
    }
    const int check_strides[] = {2, 3, 5};
    for (size_t si = 0; si < sizeof(check_strides) / sizeof(check_strides[0]); si++) {
        int stride = check_strides[si], kernel = 2 * stride, padding = (stride + 1) / 2;
        float uw[10 * 2 * 3], uy[19 * 3];
        for (int i = 0; i < kernel * 2 * 3; i++) uw[i] = (float)((i * 3) % 9 - 4) * 0.02f;
        y2_conv uc = {uw, nb, 2, 3, kernel, 1};
        int64_t length = y2_up_length(4, stride);
        if (!y2_up_apply(nx, uy, 4, length, &uc, 0, NULL, &numerical_err)) { ok = false; continue; }
        for (int64_t t = 0; t < length; t++) for (int o = 0; o < 3; o++) {
            float acc = nb[o];
            for (int i = 0; i < 4; i++) for (int k = 0; k < kernel; k++)
                if (t == i * stride + k - padding)
                    acc += nx[i * 2] * uw[(k * 3 + o) * 2] +
                           nx[i * 2 + 1] * uw[(k * 3 + o) * 2 + 1];
            if (!y2_close(uy[t * 3 + o], acc, 2e-6f)) ok = false;
        }
    }

    yue2_vae toy;
    memset(&toy, 0, sizeof(toy));
    toy.blocks_count = 2;
    toy.channels[0] = 2; toy.channels[1] = 4;
    toy.strides[0] = 2; toy.strides[1] = 3;
    toy.latent_dim = 2; toy.out_channels = 2;
    toy.ratio = 6; toy.trim = 1; toy.core = 2; toy.halo = 1;
    toy.required_halo = y2_support_halo(&toy, toy.core);
    float *mem = calloc(4096, sizeof(float));
    if (!mem) return false;
    float *p = mem;
    toy.input = y2_toy_conv(2, 4, 7, p, NULL, 1); p += 7 * 2 * 4;
    for (int b = 0; b < 2; b++) {
        int in = b ? 2 : 4, out = 2;
        int stride = toy.strides[b];
        y2_block *block = &toy.blocks[b];
        block->pre = (y2_snake){p, p + in, in};
        for (int c = 0; c < in; c++) p[c] = p[in + c] = 1.0f;
        p += 2 * in;
        block->up = y2_toy_conv(in, out, 2 * stride, p, NULL, 1);
        p += 2 * stride * in * out;
        for (int r = 0; r < 3; r++) {
            y2_residual *rr = &block->residual[r];
            rr->dilation = y2_dilations[r];
            rr->pre = rr->post = (y2_snake){p, p + out, out};
            for (int c = 0; c < out; c++) p[c] = p[out + c] = 1.0f;
            p += 2 * out;
            rr->wide = y2_toy_conv(out, out, 7, p, NULL, 1);
            rr->wide.dilation = rr->dilation;
            p += 7 * out * out;
            rr->point = y2_toy_conv(out, out, 1, p, NULL, 1); p += out * out;
        }
    }
    toy.final = (y2_snake){p, p + 2, 2};
    p[0] = p[1] = p[2] = p[3] = 1.0f; p += 4;
    toy.output = y2_toy_conv(2, 2, 7, p, NULL, 1); p += 7 * 2 * 2;
    if ((size_t)(p - mem) > 4096) ok = false;
    float latent[140], full[1024], tiled[1024];
    for (int i = 0; i < 140; i++) latent[i] = (float)(i % 7 - 3) * 0.25f;
    int64_t full_n = y2_raw_length(&toy, 70);
    cwick_error err;
    cwick_error_clear(&err);
    float *a = calloc(1024, sizeof(float)), *b = calloc(1024, sizeof(float));
    float *residual = calloc(1024, sizeof(float));
    if (a && b && residual && y2_decode_tile(&toy, latent, 70, a, b, residual, full, NULL, &err)) {
        for (int core = 0; core < 70; core += toy.core) {
            int end = core + toy.core; if (end > 70) end = 70;
            int left = core - toy.halo; if (left < 0) left = 0;
            int right = end + toy.halo; if (right > 70) right = 70;
            int el = core - toy.required_halo; if (el < 0) el = 0;
            int er = end + toy.required_halo; if (er > 70) er = 70;
            if (el < left) left = el;
            if (er > right) right = er;
            if (!y2_decode_tile(&toy, latent + 2 * left, right - left,
                                a, b, residual, tiled, NULL, &err)) { ok = false; break; }
            int crop = (core - left) * toy.ratio;
            int count = end * toy.ratio > full_n ? full_n - core * toy.ratio : (end - core) * toy.ratio;
            for (int i = 0; i < count; i++)
                for (int c = 0; c < 2; c++)
                    if (tiled[(crop + i) * 2 + c] != full[(core * toy.ratio + i) * 2 + c])
                        ok = false;
        }
    } else ok = false;
    if (full_n != 419 || y2_output_length(&toy, 70) != 419) ok = false;
    free(a); free(b); free(residual); free(mem);
    return ok;
}

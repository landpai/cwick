/* Video DiT LoRA adapters -- see h3v_lora.h for the two on-disk layouts.
 *
 * Nothing is merged into the 62 GiB transformer: each projection gets a
 * two-GEMM activation-side delta, and with --backend metal both GEMMs run
 * against the mapped BF16 bytes. The mapping is registered as a no-copy
 * buffer so a 3.9 GB adapter does not get re-uploaded on every projection. */
#include "cwick.h"
#include "h3v_lora.h"
#include "h3v_gpu.h"
#include "json.h"
#include "log.h"
#include "util.h"

#include <Accelerate/Accelerate.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#define LORA_KIND_DIR    0
#define LORA_KIND_FUSED  1

typedef struct {
    char name[192];
    const void *data;
    int64_t rows, cols;
    int bf16;
} lora_tensor;

typedef struct {
    const void *map;
    size_t map_len;
    lora_tensor *tensors;
    size_t count, cap;
} lora_bank;

struct h3v_lora {
    lora_bank cold, warm;
    lora_bank *armed;
    int kind;
    float scale;                 /* directory layout: alpha / rank */
    char bank[64];               /* armed bank or fused file label */
};

static void bank_free(lora_bank *b) {
    if (b->map) cwick_munmap(b->map, b->map_len);
    free(b->tensors);
    memset(b, 0, sizeof(*b));
}

static int cmp_tensor(const void *a, const void *b) {
    return strcmp(((const lora_tensor *)a)->name, ((const lora_tensor *)b)->name);
}

static const lora_tensor *bank_find(const lora_bank *b, const char *name) {
    if (!b || !b->count) return NULL;
    size_t lo = 0, hi = b->count;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        int c = strcmp(b->tensors[mid].name, name);
        if (c == 0) return &b->tensors[mid];
        if (c < 0) lo = mid + 1;
        else hi = mid;
    }
    return NULL;
}

/* Map one safetensors file and index every tensor by name. F32 scalars
 * (the fused layout's per-projection alpha) have shape [] and are stored as
 * a 1x1 tensor. A dtype other than F32/BF16 is a contract failure, not a
 * silent skip. */
static bool bank_load(const char *path, lora_bank *b, cwick_error *err) {
    size_t len = 0;
    const void *base = cwick_mmap_file(path, &len);
    if (!base || len < 16) {
        cwick_error_set(err, CWICK_ERR_IO, "cannot map LoRA file %s", path);
        return false;
    }
    uint64_t hlen = 0;
    memcpy(&hlen, base, sizeof(hlen));   /* safetensors stores u64 little-endian */
    if (hlen == 0 || hlen > len - 8) {
        cwick_error_set(err, CWICK_ERR_PARSE, "bad LoRA header length in %s", path);
        cwick_munmap(base, len);
        return false;
    }
    char *hdr = (char *)cwick_xmalloc(hlen + 1);
    memcpy(hdr, (const char *)base + 8, hlen);
    hdr[hlen] = 0;
    cwick_error je;
    cwick_error_clear(&je);
    json_value *root = cwick_json_parse(hdr, hlen, &je);
    free(hdr);
    if (!root) {
        cwick_error_set(err, CWICK_ERR_PARSE, "bad LoRA JSON header in %s: %s",
                        path, cwick_error_message(&je));
        cwick_munmap(base, len);
        return false;
    }
    b->map = base;
    b->map_len = len;
    b->cap = root->count ? root->count : 1;
    b->tensors = cwick_xmalloc(b->cap * sizeof(lora_tensor));
    b->count = 0;
    for (size_t i = 0; i < root->count; i++) {
        const char *name = root->members[i].key;
        json_value *v = root->members[i].value;
        if (!name || strcmp(name, "__metadata__") == 0 || !v ||
            v->kind != JSON_OBJECT) continue;
        json_value *sv = cwick_json_get(v, "shape");
        json_value *ov = cwick_json_get(v, "data_offsets");
        const char *dt = cwick_json_str(cwick_json_get(v, "dtype"));
        if (!sv || !ov || !dt ||
            (strcmp(dt, "F32") != 0 && strcmp(dt, "BF16") != 0)) {
            cwick_error_set(err, CWICK_ERR_CONTRACT,
                            "LoRA %s: tensor %s has unsupported dtype", path, name);
            goto fail;
        }
        size_t nd = cwick_json_array_len(sv);
        int64_t r = 1, c = 1;
        if (nd == 0) {
            /* alpha scalar */
        } else if (nd == 2) {
            r = cwick_json_int(cwick_json_array_at(sv, 0), 0);
            c = cwick_json_int(cwick_json_array_at(sv, 1), 0);
        } else {
            cwick_error_set(err, CWICK_ERR_CONTRACT,
                            "LoRA %s: tensor %s needs a 0-D or 2-D shape", path, name);
            goto fail;
        }
        if (cwick_json_array_len(ov) != 2) {
            cwick_error_set(err, CWICK_ERR_CONTRACT,
                            "LoRA %s: tensor %s has bad data offsets", path, name);
            goto fail;
        }
        int64_t beg = cwick_json_int(cwick_json_array_at(ov, 0), -1);
        int64_t end = cwick_json_int(cwick_json_array_at(ov, 1), -1);
        int unit = strcmp(dt, "BF16") == 0 ? 2 : 4;
        if (r <= 0 || c <= 0 || beg < 0 || end < beg ||
            (uint64_t)(8 + hlen + end) > (uint64_t)len ||
            end - beg != r * c * unit) {
            cwick_error_set(err, CWICK_ERR_IO,
                            "LoRA %s: tensor %s offsets out of range", path, name);
            goto fail;
        }
        lora_tensor *t = &b->tensors[b->count++];
        snprintf(t->name, sizeof(t->name), "%s", name);
        t->data = (const char *)base + 8 + hlen + beg;
        t->rows = r;
        t->cols = c;
        t->bf16 = unit == 2;
    }
    qsort(b->tensors, b->count, sizeof(lora_tensor), cmp_tensor);
    cwick_json_free(root);
    CWICK_INFO("video", "LoRA %s: %zu tensors mapped on demand", path, b->count);
    /* Let the Metal GEMMs bind these bytes directly. The very first call
     * faults the mapping once; every projection after that is zero copy. */
    if (b->count) h3v_gpu_adopt(base, len);
    return true;
fail:
    cwick_json_free(root);
    bank_free(b);
    return false;
}

static bool file_exists(const char *path) {
    struct stat st;
    return stat(path, &st) == 0 && S_ISREG(st.st_mode);
}

/* Pick the fused file that matches the requested sampling budget. The
 * draft file is intentionally paired with 2 steps and the HD file with 8;
 * asking for any other budget falls back to the 4-step adapter, whose
 * trained grid is the middle of the ladder. */
static void fused_path(char *out, size_t cap, const char *root, int steps) {
    const char *file;
    bool lite = getenv("CWICK_H3V_LORA_LITE") &&
                strcmp(getenv("CWICK_H3V_LORA_LITE"), "1") == 0;
    if (steps == 2) file = "pika_h3_flex_turbo_2step_draft_ref2va.safetensors";
    else if (steps == 8) file = "pika_h3_flex_turbo_8step_hd_ref2va.safetensors";
    else if (lite) file = "pika_h3_flex_turbo_4step_ref2va_lite_r32.safetensors";
    else file = "pika_h3_flex_turbo_4step_ref2va.safetensors";
    cwick_path_join(out, cap, root, file);
    if (!file_exists(out) && lite) {
        cwick_path_join(out, cap, root, "pika_h3_flex_turbo_4step_ref2va.safetensors");
    }
}

static h3v_lora *fused_open(const char *root, int steps, cwick_error *err) {
    char path[1152];
    fused_path(path, sizeof(path), root, steps);
    h3v_lora *l = (h3v_lora *)cwick_xmalloc(sizeof(*l));
    memset(l, 0, sizeof(*l));
    l->kind = LORA_KIND_FUSED;
    if (!bank_load(path, &l->cold, err)) {
        free(l);
        return NULL;
    }
    l->armed = &l->cold;
    const char *base = strrchr(path, '/');
    snprintf(l->bank, sizeof(l->bank), "%s", base ? base + 1 : path);
    /* Trim the shared prefix so the log line stays readable. */
    const char *short_name = strstr(l->bank, "pika_h3_flex_turbo_");
    if (short_name) memmove(l->bank, short_name + 19, strlen(short_name + 19) + 1);
    CWICK_INFO("video", "LoRA fused adapter %s: %d-step grid", l->bank, steps);
    return l;
}

static h3v_lora *directory_open(const char *root, cwick_error *err) {
    char cfg[1152], cold[1152], warm[1152];
    cwick_path_join(cfg, sizeof(cfg), root, "config.json");
    cwick_path_join(cold, sizeof(cold), root, "cold/adapter_model.safetensors");
    cwick_path_join(warm, sizeof(warm), root, "warm/adapter_model.safetensors");
    char *txt = NULL;
    size_t len = 0;
    if (cwick_read_file(cfg, &txt, &len) != 0) {
        cwick_error_set(err, CWICK_ERR_IO, "cannot read LoRA config %s", cfg);
        return NULL;
    }
    cwick_error je;
    cwick_error_clear(&je);
    json_value *j = cwick_json_parse(txt, len, &je);
    free(txt);
    if (!j) {
        cwick_error_set(err, CWICK_ERR_PARSE, "bad LoRA config %s: %s",
                        cfg, cwick_error_message(&je));
        return NULL;
    }
    h3v_lora *l = (h3v_lora *)cwick_xmalloc(sizeof(*l));
    memset(l, 0, sizeof(*l));
    l->kind = LORA_KIND_DIR;
    int rank = (int)cwick_json_int(cwick_json_get(j, "rank"), 128);
    int alpha = (int)cwick_json_int(cwick_json_get(j, "alpha"), rank);
    l->scale = rank > 0 ? (float)alpha / (float)rank : 1.0f;
    cwick_json_free(j);
    if (rank <= 0) {
        cwick_error_set(err, CWICK_ERR_CONTRACT, "LoRA rank must be positive");
        free(l);
        return NULL;
    }
    if (!bank_load(cold, &l->cold, err) || !bank_load(warm, &l->warm, err)) {
        h3v_lora_close(l);
        return NULL;
    }
    l->armed = &l->cold;
    snprintf(l->bank, sizeof(l->bank), "cold");
    CWICK_INFO("video", "LoRA adapter %s: rank %d, alpha/rank scale %.3f",
               root, rank, l->scale);
    return l;
}

h3v_lora *h3v_lora_open_steps(const char *root, int steps, cwick_error *err) {
    if (!root || !*root) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT, "LoRA adapter root is required");
        return NULL;
    }
    char cfg[1152];
    cwick_path_join(cfg, sizeof(cfg), root, "config.json");
    if (file_exists(cfg)) return directory_open(root, err);
    return fused_open(root, steps, err);
}

h3v_lora *h3v_lora_open(const char *root, cwick_error *err) {
    return h3v_lora_open_steps(root, 4, err);
}

void h3v_lora_close(h3v_lora *l) {
    if (!l) return;
    bank_free(&l->cold);
    bank_free(&l->warm);
    free(l);
}

bool h3v_lora_ready(const h3v_lora *l) {
    return l && l->armed && l->armed->count > 0;
}

bool h3v_lora_use_bank(h3v_lora *l, const char *role) {
    if (!l) return false;
    if (l->kind == LORA_KIND_FUSED) {
        l->armed = &l->cold;
        return true;   /* keep the file label for the stage log */
    }
    if (!role || !*role || strcmp(role, "cold") == 0) {
        l->armed = &l->cold;
        snprintf(l->bank, sizeof(l->bank), "%s", "cold");
    } else if (strcmp(role, "warm") == 0) {
        l->armed = &l->warm;
        snprintf(l->bank, sizeof(l->bank), "%s", "warm");
    } else return false;
    return true;
}

const char *h3v_lora_kind(const h3v_lora *l) {
    return l && l->kind == LORA_KIND_FUSED ? "fused" : "directory";
}

const char *h3v_lora_bank(const h3v_lora *l) {
    return l && l->armed ? l->bank : "none";
}

/* Derive adapter tensor names from a DiT base weight name. The directory
 * layout stores `<stem>.lora_a/.lora_b` (no `.weight`); the fused layout uses
 * `<stem>.lora_A.weight/.lora_B.weight` under `diffusion_model.` plus an
 * F32 `.alpha` scalar carrying the composed scale. */
static void lora_names(const h3v_lora *l, const char *base,
                       char *a, char *an, char *b, char *bn, char *al, char *aln) {
    size_t n = strlen(base);
    const char *suffix = ".weight";
    size_t sl = strlen(suffix);
    if (n > sl && strcmp(base + n - sl, suffix) == 0) n -= sl;
    char stem[192];
    size_t copy = n < sizeof(stem) - 1 ? n : sizeof(stem) - 1;
    memcpy(stem, base, copy);
    stem[copy] = 0;
    if (l && l->kind == LORA_KIND_FUSED) {
        snprintf(a, 192, "diffusion_model.%s.lora_A.weight", stem);
        snprintf(b, 192, "diffusion_model.%s.lora_B.weight", stem);
        snprintf(al, 192, "diffusion_model.%s.alpha", stem);
    } else {
        snprintf(a, 192, "%s.lora_a", stem);
        snprintf(b, 192, "%s.lora_b", stem);
        al[0] = 0;
    }
    snprintf(an, 192, "%s", a);
    snprintf(bn, 192, "%s", b);
    snprintf(aln, 192, "%s", al);
}

static float lora_scale(const h3v_lora *l, const lora_tensor *A,
                        const char *alpha_name) {
    if (l->kind == LORA_KIND_FUSED) {
        const lora_tensor *al = bank_find(l->armed, alpha_name);
        if (al && al->data) return *(const float *)al->data / (float)A->rows;
        return 1.0f;
    }
    return l->scale;
}

static float *lora_dequant(const void *p, size_t n, int bf16) {
    float *v = (float *)cwick_xmalloc(n * sizeof(float));
    if (bf16) {
        const uint16_t *s = (const uint16_t *)p;
        for (size_t i = 0; i < n; i++) v[i] = cwick_bf16_fast(s[i]);
    } else {
        memcpy(v, p, n * sizeof(float));
    }
    return v;
}

/* out[n][rows] += scale * (x[n][in] @ A^T) @ B^T. A is [rank, in], B is
 * [rows, rank], and xstride allows fc2 to read the first half of a SwiGLU
 * row without copying it. The scale is folded into the small intermediate
 * so the second GEMM can accumulate straight into the base output. */
static void lora_accum(const lora_tensor *A, const lora_tensor *B,
                       float scale, float *out, float *q, float *k, float *v,
                       const float *x, int64_t xstride, int64_t n,
                       int64_t heads, int64_t hd) {
    const int64_t rank = A->rows, in = A->cols, rows = B->rows;
    /* fc2 reads the first half of a SwiGLU row: its storage stride is 2*F
     * while the adapter's inner dimension is F. A padded stride is legal;
     * only a stride shorter than the GEMM's K would read across rows. */
    if (rank != B->cols || in > xstride || rows <= 0 || rank <= 0) return;
    bool gpu = A->bf16 && B->bf16 && h3v_gpu_on();
    float *mid = (float *)cwick_xmalloc((size_t)n * (size_t)rank * sizeof(float));
    if (gpu && h3v_gpu_gemm_bf16(x, A->data, mid, (int)n, (int)in, (int)rank,
                                 (int)xstride, (int)rank)) {
        /* No scale field in the shader argument block; scaling the rank-wide
         * intermediate is a few MB and keeps one pipeline for every caller. */
        for (size_t i = 0; i < (size_t)n * (size_t)rank; i++) mid[i] *= scale;
    } else {
        float *a32 = lora_dequant(A->data, (size_t)rank * (size_t)in, A->bf16);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    (int)n, (int)rank, (int)in, scale,
                    x, (int)xstride, a32, (int)in,
                    0.0f, mid, (int)rank);
        free(a32);
        gpu = false;
    }
    if (q && k && v) {
        const int64_t cols = heads * hd;
        if (B->rows != 3 * cols) goto done;
        if (gpu && h3v_gpu_gemm_qkv3_accum(mid, B->data, q, k, v, (int)n,
                                           (int)rank, (int)cols, (int)B->rows,
                                           (int)rank, (int)cols, (int)hd)) goto done;
        float *b32 = lora_dequant(B->data, (size_t)rows * (size_t)rank, B->bf16);
        float *fused = (float *)cwick_xmalloc((size_t)n * (size_t)rows * sizeof(float));
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    (int)n, (int)rows, (int)rank, 1.0f,
                    mid, (int)rank, b32, (int)rank, 0.0f, fused, (int)rows);
        for (int64_t r = 0; r < n; r++) {
            const float *src = fused + r * rows;
            float *dq = q + r * cols, *dk = k + r * cols, *dv = v + r * cols;
            for (int64_t h = 0; h < heads; h++) {
                const float *s = src + h * 3 * hd;
                for (int64_t j = 0; j < hd; j++) {
                    dq[h * hd + j] += s[j];
                    dk[h * hd + j] += s[hd + j];
                    dv[h * hd + j] += s[2 * hd + j];
                }
            }
        }
        free(fused);
        free(b32);
    } else if (rows == B->rows) {
        if (gpu && h3v_gpu_gemm_bf16_accum(mid, B->data, out, (int)n,
                                           (int)rank, (int)rows,
                                           (int)rank, (int)rows)) goto done;
        float *b32 = lora_dequant(B->data, (size_t)rows * (size_t)rank, B->bf16);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                    (int)n, (int)rows, (int)rank, 1.0f,
                    mid, (int)rank, b32, (int)rank, 1.0f, out, (int)rows);
        free(b32);
    }
done:
    free(mid);
}

void h3v_lora_apply(h3v_lora *l, float *out, const float *x, int64_t xstride,
                    const char *name, int64_t n) {
    if (!h3v_lora_ready(l) || !name || !out || !x || n <= 0) return;
    char an[192], bn[192], at[192], bt[192], al[192], aln[192];
    lora_names(l, name, at, an, bt, bn, al, aln);
    const lora_tensor *A = bank_find(l->armed, an);
    const lora_tensor *B = bank_find(l->armed, bn);
    if (!A || !B) return;
    lora_accum(A, B, lora_scale(l, A, aln), out, NULL, NULL, NULL,
               x, xstride, n, 0, 0);
}

void h3v_lora_apply_qkv(h3v_lora *l, float *q, float *k, float *v,
                        const float *x, const char *name, int64_t n,
                        int64_t heads, int64_t hd) {
    if (!h3v_lora_ready(l) || !name || !x || n <= 0) return;
    char an[192], bn[192], at[192], bt[192], al[192], aln[192];
    lora_names(l, name, at, an, bt, bn, al, aln);
    const lora_tensor *A = bank_find(l->armed, an);
    const lora_tensor *B = bank_find(l->armed, bn);
    if (!A || !B || B->rows != 3 * heads * hd) return;
    lora_accum(A, B, lora_scale(l, A, aln), NULL, q, k, v,
               x, A->cols, n, heads, hd);
}

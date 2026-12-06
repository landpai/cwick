#include "wemm_media.h"
#include "wemm_prompt.h"
#include "wemm_vision.h"
#include "wemm_audio.h"
#include "wemm_decode.h"

#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>

#include "util.h"
#include "log.h"

static void media_error(cwick_error *err, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    char msg[512];
    vsnprintf(msg, sizeof(msg), fmt, ap);
    va_end(ap);
    cwick_error_set(err, CWICK_ERR_CONTRACT, "%s", msg);
}

void wemm_media_batch_init(wemm_media_batch *batch) {
    if (batch) memset(batch, 0, sizeof(*batch));
}

void wemm_media_batch_free(wemm_media_batch *batch) {
    if (!batch) return;
    for (int i = 0; i < batch->count; i++) {
        free(batch->items[i].data);
        free(batch->items[i].embeddings);
        free(batch->items[i].sequence_ids);
        free(batch->items[i].embedding_rows);
        free(batch->items[i].rope_t);
        free(batch->items[i].rope_h);
        free(batch->items[i].rope_w);
    }
    wemm_media_batch_init(batch);
}

static int kind_from_type(const char *type, wemm_media_kind *kind) {
    if (!type) return 0;
    if (strcmp(type, "image") == 0 || strcmp(type, "image_url") == 0 ||
        strcmp(type, "input_image") == 0) {
        *kind = WEMM_MEDIA_IMAGE;
        return 1;
    }
    if (strcmp(type, "audio") == 0 || strcmp(type, "audio_url") == 0 ||
        strcmp(type, "input_audio") == 0) {
        *kind = WEMM_MEDIA_AUDIO;
        return 1;
    }
    if (strcmp(type, "video") == 0 || strcmp(type, "video_url") == 0 ||
        strcmp(type, "input_video") == 0) {
        *kind = WEMM_MEDIA_VIDEO;
        return 1;
    }
    return 0;
}

static int mime_matches(const char *mime, wemm_media_kind kind) {
    if (!mime || !*mime) return 1;
    if (kind == WEMM_MEDIA_IMAGE) return strncmp(mime, "image/", 6) == 0;
    if (kind == WEMM_MEDIA_AUDIO) return strncmp(mime, "audio/", 6) == 0;
    return strncmp(mime, "video/", 6) == 0;
}

static int payload_add(wemm_media_batch *batch, wemm_media_kind kind,
                       const char *mime, const char *payload, size_t payload_len,
                       cwick_error *err) {
    if (batch->count >= WEMM_MAX_MEDIA) {
        media_error(err, "at most %d media attachments are supported",
                    WEMM_MAX_MEDIA);
        return -1;
    }
    if (!mime_matches(mime, kind)) {
        media_error(err, "media MIME type does not match its content part");
        return -1;
    }
    const char *b64 = payload;
    size_t full_len = payload_len ? payload_len : strlen(payload);
    size_t b64_len = full_len;
    char inferred[96] = "";
    if (b64_len >= 5 && strncmp(b64, "data:", 5) == 0) {
        const char *comma = memchr(b64, ',', b64_len);
        if (!comma) {
            media_error(err, "malformed media data URL");
            return -1;
        }
        size_t hlen = (size_t)(comma - b64);
        if (hlen >= sizeof(inferred)) {
            media_error(err, "media data URL header is too long");
            return -1;
        }
        memcpy(inferred, b64 + 5, hlen - 5);
        inferred[hlen - 5] = '\0';
        char *semi = strchr(inferred, ';');
        if (semi) *semi = '\0';
        if (strstr(b64, ";base64") == NULL ||
            (size_t)(b64 + b64_len - comma - 1) == 0) {
            media_error(err, "media data URLs must be nonempty base64");
            return -1;
        }
        if (!mime || !*mime) mime = inferred;
        b64 = comma + 1;
        b64_len = (size_t)(payload + full_len - b64);
    }
    if (!mime_matches(mime, kind)) {
        media_error(err, "media MIME type does not match its content part");
        return -1;
    }
    size_t bytes = 0;
    void *raw = cwick_b64_decode(b64, b64_len, &bytes);
    if (!raw || bytes == 0) {
        free(raw);
        media_error(err, "media attachment is not valid base64");
        return -1;
    }
    if (bytes > WEMM_MAX_MEDIA_BYTES) {
        free(raw);
        media_error(err, "media attachment exceeds %u bytes",
                    WEMM_MAX_MEDIA_BYTES);
        return -1;
    }
    wemm_media_item *item = &batch->items[batch->count];
    memset(item, 0, sizeof(*item));
    item->kind = kind;
    item->data = raw;
    item->bytes = bytes;
    if (mime && *mime) snprintf(item->mime, sizeof(item->mime), "%s", mime);
    batch->count++;
    return 0;
}

static int part_add(wemm_media_batch *batch, json_value *part,
                    wemm_media_kind kind, cwick_error *err) {
    json_value *source = cwick_json_get(part, "source");
    json_value *payload = cwick_json_get(part, "data");
    const char *mime = cwick_json_str(cwick_json_get(part, "media_type"));
    if (!payload && source && source->kind == JSON_OBJECT) {
        payload = cwick_json_get(source, "data");
        if (!mime) mime = cwick_json_str(cwick_json_get(source, "media_type"));
    }
    if (!payload) {
        const char *const keys[] = {"image", "audio", "video", "image_url",
                                    "audio_url", "video_url", "input_image",
                                    "input_audio", "input_video"};
        for (size_t i = 0; i < sizeof(keys) / sizeof(keys[0]) && !payload; i++) {
            json_value *v = cwick_json_get(part, keys[i]);
            if (!v) continue;
            if (v->kind == JSON_STRING) payload = v;
            else if (v->kind == JSON_OBJECT) {
                payload = cwick_json_get(v, "data");
                if (!payload) payload = cwick_json_get(v, "url");
                if (!mime) mime = cwick_json_str(cwick_json_get(v, "media_type"));
            }
        }
    }
    if (!payload || payload->kind != JSON_STRING || !payload->string) {
        media_error(err, "media part has no inline base64 payload");
        return -1;
    }
    char format_mime[96];
    if ((!mime || !*mime) &&
        cwick_json_str(cwick_json_get(part, "format"))) {
        const char *format = cwick_json_str(cwick_json_get(part, "format"));
        snprintf(format_mime, sizeof(format_mime), "%s/%s",
                 kind == WEMM_MEDIA_IMAGE ? "image" :
                 kind == WEMM_MEDIA_AUDIO ? "audio" : "video", format);
        mime = format_mime;
    }
    return payload_add(batch, kind, mime, payload->string, 0, err);
}

int wemm_media_batch_parse(json_value *messages, wemm_media_batch *batch,
                           cwick_error *err) {
    wemm_media_batch_init(batch);
    if (!messages || messages->kind != JSON_ARRAY) return 0;
    for (size_t i = 0; i < messages->count; i++) {
        json_value *message = cwick_json_array_at(messages, i);
        if (!message || message->kind != JSON_OBJECT) continue;
        const char *role = cwick_json_str(cwick_json_get(message, "role"));
        json_value *content = cwick_json_get(message, "content");
        if (!content || content->kind != JSON_ARRAY) continue;
        for (size_t j = 0; j < content->count; j++) {
            json_value *part = cwick_json_array_at(content, j);
            if (!part || part->kind != JSON_OBJECT) continue;
            const char *type = cwick_json_str(cwick_json_get(part, "type"));
            wemm_media_kind kind;
            if (!kind_from_type(type, &kind)) {
                if (cwick_json_get(part, "image") ||
                    cwick_json_get(part, "image_url")) kind = WEMM_MEDIA_IMAGE;
                else if (cwick_json_get(part, "audio") ||
                         cwick_json_get(part, "input_audio")) kind = WEMM_MEDIA_AUDIO;
                else if (cwick_json_get(part, "video") ||
                         cwick_json_get(part, "input_video")) kind = WEMM_MEDIA_VIDEO;
                else continue;
            }
            if (role && (strcmp(role, "system") == 0 ||
                         strcmp(role, "developer") == 0)) {
                media_error(err, "system messages cannot contain media");
                return -1;
            }
            if (part_add(batch, part, kind, err) != 0) return -1;
        }
    }
    return 0;
}

static int media_assign_positions(int32_t *ids, size_t n,
                                  const wemm_media_batch *batch,
                                  int64_t *rt, int64_t *rh, int64_t *rw,
                                  cwick_error *err) {
    int64_t next = 0;
    int media = 0;
    size_t i = 0;
    while (i < n) {
        const wemm_media_item *item = media < batch->count
                                          ? &batch->items[media] : NULL;
        int matches = item && item->sequence_count > 0 &&
                      i + (size_t)item->sequence_count <= n;
        if (matches) {
            for (int j = 0; j < item->sequence_count; j++)
                if (ids[i + (size_t)j] != item->sequence_ids[j]) {
                    matches = 0;
                    break;
                }
        }
        if (!matches) {
            rt[i] = rh[i] = rw[i] = next++;
            i++;
            continue;
        }
        int j = 0;
        while (j < item->sequence_count) {
            if (item->embedding_rows[j] >= 0 &&
                (item->sequence_ids[j] == WEMM_TOK_IMAGE_PAD ||
                 item->sequence_ids[j] == WEMM_TOK_VIDEO_PAD)) {
                int64_t base = next;
                int64_t peak = next;
                while (j < item->sequence_count &&
                       item->embedding_rows[j] >= 0 &&
                       (item->sequence_ids[j] == WEMM_TOK_IMAGE_PAD ||
                        item->sequence_ids[j] == WEMM_TOK_VIDEO_PAD)) {
                    size_t at = i + (size_t)j;
                    rt[at] = base;
                    rh[at] = base + item->rope_h[j];
                    rw[at] = base + item->rope_w[j];
                    if (rh[at] > peak) peak = rh[at];
                    if (rw[at] > peak) peak = rw[at];
                    j++;
                }
                next = peak + 1;
            } else {
                rt[i + (size_t)j] = next;
                rh[i + (size_t)j] = next;
                rw[i + (size_t)j] = next++;
                j++;
            }
        }
        media++;
        i += (size_t)item->sequence_count;
    }
    if (media != batch->count) {
        media_error(err, "media position assignment did not consume every attachment");
        return -1;
    }
    return 0;
}

int wemm_expand_tokens(const cwick_tokenizer *tok, const char *prompt,
                       const wemm_media_batch *batch, int32_t **out_ids,
                       int64_t **out_rope_t, int64_t **out_rope_h,
                       int64_t **out_rope_w, size_t *out_len,
                       cwick_error *err) {
    if (!tok || !prompt || !out_ids || !out_rope_t || !out_rope_h ||
        !out_rope_w || !out_len || !batch) {
        cwick_error_set(err, CWICK_ERR_CONTRACT, "invalid WeMM prompt expansion");
        return -1;
    }
    uint32_t *ids = NULL;
    int64_t n = 0;
    if (cwick_tokenizer_encode(tok, prompt, &ids, &n, err) != CWICK_OK)
        return -1;
    int pads = 0;
    for (int64_t i = 0; i < n; i++) {
        if (ids[i] == WEMM_TOK_IMAGE_PAD || ids[i] == WEMM_TOK_VIDEO_PAD ||
            ids[i] == WEMM_TOK_AUDIO_PAD) pads++;
    }
    if (pads != batch->count) {
        free(ids);
        media_error(err, "prompt has %d media placeholders but %d attachments",
                    pads, batch->count);
        return -1;
    }
    size_t total = (size_t)n;
    for (int i = 0; i < batch->count; i++) {
        const wemm_media_item *item = &batch->items[i];
        if (item->token_count <= 0 || item->sequence_count <= 0 ||
            !item->embeddings || !item->sequence_ids || !item->embedding_rows ||
            !item->rope_t || !item->rope_h || !item->rope_w) {
            free(ids);
            media_error(err, "media attachment %d has no processed token sequence", i);
            return -1;
        }
        total += (size_t)item->sequence_count - 1;
    }
    int32_t *expanded = malloc(total * sizeof(*expanded));
    int64_t *rt = malloc(total * sizeof(*rt));
    int64_t *rh = malloc(total * sizeof(*rh));
    int64_t *rw = malloc(total * sizeof(*rw));
    if (!expanded || !rt || !rh || !rw) {
        free(ids); free(expanded); free(rt); free(rh); free(rw);
        cwick_error_set(err, CWICK_ERR_MEMORY, "out of memory expanding media");
        return -1;
    }
    size_t out = 0;
    int media = 0;
    for (int64_t i = 0; i < n; i++) {
        uint32_t id = ids[i];
        if (id != WEMM_TOK_IMAGE_PAD && id != WEMM_TOK_VIDEO_PAD &&
            id != WEMM_TOK_AUDIO_PAD) {
            expanded[out] = (int32_t)id;
            rt[out] = rh[out] = rw[out] = 0;
            out++;
            continue;
        }
        const wemm_media_item *item = &batch->items[media++];
        for (int j = 0; j < item->sequence_count; j++) {
            expanded[out] = item->sequence_ids[j];
            rt[out] = rh[out] = rw[out] = 0;
            out++;
        }
    }
    free(ids);
    if (out != total || media != batch->count) {
        free(expanded); free(rt); free(rh); free(rw);
        media_error(err, "media placeholder expansion did not consume every attachment");
        return -1;
    }
    if (media_assign_positions(expanded, total, batch, rt, rh, rw, err) != 0) {
        free(expanded); free(rt); free(rh); free(rw);
        return -1;
    }
    *out_ids = expanded;
    *out_rope_t = rt;
    *out_rope_h = rh;
    *out_rope_w = rw;
    *out_len = total;
    return 0;
}

int wemm_media_locate_spans(const int32_t *ids, size_t n,
                            const wemm_media_batch *batch,
                            wemm_embedding_span *spans, int *n_spans,
                            cwick_error *err) {
    if ((!ids && n) || !batch || !spans || !n_spans) {
        cwick_error_set(err, CWICK_ERR_CONTRACT, "invalid WeMM media span input");
        return -1;
    }
    int media = 0, used = 0, span_media = -1, span_row = -1;
    size_t i = 0;
    while (i < n) {
        if (media >= batch->count) {
            if (ids[i] == WEMM_TOK_IMAGE_PAD || ids[i] == WEMM_TOK_VIDEO_PAD ||
                ids[i] == WEMM_TOK_AUDIO_PAD) {
                media_error(err, "more media placeholders than attachments");
                return -1;
            }
            i++;
            continue;
        }
        const wemm_media_item *item = &batch->items[media];
        int starts_sequence = item->sequence_count > 0 &&
                              ids[i] == item->sequence_ids[0];
        int is_pad = ids[i] == WEMM_TOK_IMAGE_PAD ||
                     ids[i] == WEMM_TOK_VIDEO_PAD ||
                     ids[i] == WEMM_TOK_AUDIO_PAD;
        if (!starts_sequence && !is_pad) {
            i++;
            continue;
        }
        if (item->sequence_count <= 0 ||
            i + (size_t)item->sequence_count > n) {
            media_error(err, "truncated media token sequence");
            return -1;
        }
        int matches = 1;
        for (int j = 0; j < item->sequence_count; j++) {
            if (ids[i + (size_t)j] != item->sequence_ids[j]) {
                matches = 0;
                break;
            }
        }
        if (!matches) {
            /* A media sequence's first token id can coincide with an ordinary
             * text token elsewhere in the prompt (long video sequences make
             * this likely). Treat that as a false start and keep scanning;
             * only an explicit, unexpanded pad that fails to match is a real
             * expansion error. */
            if (is_pad) {
                media_error(err, "media token sequence changed after expansion");
                return -1;
            }
            i++;
            continue;
        }
        for (int j = 0; j < item->sequence_count; j++) {
            if (item->embedding_rows[j] < 0) continue;
            if (used >= WEMM_MAX_EMBEDDING_SPANS) {
                media_error(err, "too many media embedding spans");
                return -1;
            }
            size_t token = i + (size_t)j;
            int row = item->embedding_rows[j];
            if (used == 0 || span_media != media || span_row + 1 != row ||
                spans[used - 1].token_start + spans[used - 1].token_count != (int)token) {
                wemm_embedding_span *fresh = &spans[used++];
                fresh->token_start = (int)token;
                fresh->token_count = 0;
                fresh->rows = item->embeddings + (size_t)row * WEMM_VISION_OUTPUT_DIM;
                span_media = media;
            }
            spans[used - 1].token_count++;
            span_row = row;
        }
        media++;
        i += (size_t)item->sequence_count;
    }
    if (media != batch->count) {
        media_error(err, "media placeholder count does not match attachments");
        return -1;
    }
    *n_spans = used;
    return 0;
}

/* The processor fixes these values in preprocessor_config.json,
 * video_preprocessor_config.json, and processor_config.json. */
#define WM_PATCH 16
#define WM_MERGE 2
#define WM_FACTOR (WM_PATCH * WM_MERGE)
#define WM_IMAGE_MIN_PIXELS 65536
#define WM_IMAGE_MAX_PIXELS 16777216
#define WM_VIDEO_MIN_PIXELS 4096
#define WM_VIDEO_MAX_PIXELS 25165824
#define WM_AUDIO_WINDOW 30.0
#define WM_VIDEO_AUDIO_WINDOW 0.2

static void media_item_clear_output(wemm_media_item *item) {
    free(item->embeddings);
    free(item->sequence_ids);
    free(item->embedding_rows);
    free(item->rope_t);
    free(item->rope_h);
    free(item->rope_w);
    item->token_count = 0;
    item->sequence_count = 0;
    item->embeddings = NULL;
    item->sequence_ids = NULL;
    item->embedding_rows = NULL;
    item->rope_t = item->rope_h = item->rope_w = NULL;
}

static void *media_array_alloc(size_t n, size_t size, cwick_error *err) {
    if (n && size > SIZE_MAX / n) {
        cwick_error_set(err, CWICK_ERR_MEMORY, "media array size overflow");
        return NULL;
    }
    void *p = calloc(n ? n : 1, size);
    if (!p) cwick_error_set(err, CWICK_ERR_MEMORY, "out of memory processing media");
    return p;
}

/* Python's round() is ties-to-even; C's round() is ties-away-from-zero. */
static double media_round_even(double x) {
    double lo = floor(x), frac = x - lo;
    if (frac < 0.5) return lo;
    if (frac > 0.5) return lo + 1.0;
    return fmod(lo, 2.0) == 0.0 ? lo : lo + 1.0;
}

static int media_smart_resize(int frames, int height, int width,
                              int min_pixels, int64_t max_pixels,
                              int *out_h, int *out_w, cwick_error *err) {
    if (frames <= 0 || height <= 0 || width <= 0) {
        media_error(err, "invalid media dimensions");
        return -1;
    }
    /* Qwen3-VL's video smart_resize first lifts a too-short side to one
     * patch, truncating the scaled dimensions before its aspect check. */
    if (frames > 1 && (height < WM_FACTOR || width < WM_FACTOR)) {
        double scale = fmax((double)WM_FACTOR / height,
                            (double)WM_FACTOR / width);
        if (height * scale > INT_MAX || width * scale > INT_MAX) {
            media_error(err, "media dimensions overflow during resize");
            return -1;
        }
        height = (int)(height * scale);
        width = (int)(width * scale);
    }
    int short_side = height < width ? height : width;
    int long_side = height > width ? height : width;
    if ((double)long_side / short_side > 200.0) {
        media_error(err, "media absolute aspect ratio exceeds 200");
        return -1;
    }
    int64_t h_bar = (int64_t)media_round_even((double)height / WM_FACTOR) * WM_FACTOR;
    int64_t w_bar = (int64_t)media_round_even((double)width / WM_FACTOR) * WM_FACTOR;
    int64_t t_bar = frames > 1
        ? (int64_t)media_round_even((double)frames / 2) * 2 : 1;
    int64_t pixels = (int64_t)height * width;
    if (t_bar * h_bar * w_bar > max_pixels) {
        double beta = sqrt((double)frames * pixels / (double)max_pixels);
        h_bar = (int64_t)floor(height / beta / WM_FACTOR) * WM_FACTOR;
        w_bar = (int64_t)floor(width / beta / WM_FACTOR) * WM_FACTOR;
        if (h_bar < WM_FACTOR) h_bar = WM_FACTOR;
        if (w_bar < WM_FACTOR) w_bar = WM_FACTOR;
    } else if (t_bar * h_bar * w_bar < min_pixels) {
        double beta = sqrt((double)min_pixels / ((double)frames * pixels));
        h_bar = (int64_t)ceil(height * beta / WM_FACTOR) * WM_FACTOR;
        w_bar = (int64_t)ceil(width * beta / WM_FACTOR) * WM_FACTOR;
    }
    if (h_bar <= 0 || w_bar <= 0 || h_bar > INT_MAX || w_bar > INT_MAX ||
        (uint64_t)h_bar > SIZE_MAX / (size_t)w_bar ||
        (uint64_t)h_bar * (uint64_t)w_bar > SIZE_MAX / 3) {
        media_error(err, "resized media dimensions are not representable");
        return -1;
    }
    *out_h = (int)h_bar;
    *out_w = (int)w_bar;
    return 0;
}

/* torchvision casts uint8 to float32 before interpolate(), so this is the
 * float32 separable antialiased path, not PyTorch's specialized uint8 path.
 * antialias=True uses Keys-Cubic with a=-0.5; a=-0.75 is only for aa=False. */
static float media_cubic(float x) {
    float a = fabsf(x);
    if (a < 1.0f) return ((1.5f * a - 2.5f) * a * a + 1.0f);
    if (a < 2.0f) return (((-0.5f * a + 2.5f) * a - 4.0f) * a + 2.0f);
    return 0.0f;
}

typedef struct {
    int *first;
    int *taps;
    float *weights;
    int stride;
} media_coeffs;

static int media_coeffs_build(media_coeffs *c, int src, int dst,
                              cwick_error *err) {
    memset(c, 0, sizeof(*c));
    float scale = (float)src / (float)dst;
    float support = 2.0f * fmaxf(scale, 1.0f);
    int stride = (int)ceilf(support) * 2 + 1;
    if (stride < 4 || dst > INT_MAX / stride) {
        media_error(err, "resize coefficient table is too large");
        return -1;
    }
    c->weights = media_array_alloc((size_t)dst * stride, sizeof(float), err);
    c->first = media_array_alloc((size_t)dst, sizeof(int), err);
    c->taps = media_array_alloc((size_t)dst, sizeof(int), err);
    if (!c->weights || !c->first || !c->taps) goto fail;
    c->stride = stride;
    for (int d = 0; d < dst; d++) {
        /* PyTorch's aa path measures center in edge coordinates, without the
         * -0.5 used by its non-antialiased path. */
        float center = scale * ((float)d + 0.5f);
        int first = (int)(center - support + 0.5f);
        if (first < 0) first = 0;
        int end = (int)(center + support + 0.5f);
        if (end > src) end = src;
        int taps = end - first;
        if (taps > stride) taps = stride;
        if (taps <= 0) {
            media_error(err, "invalid bicubic support");
            goto fail;
        }
        float invscale = scale >= 1.0f ? 1.0f / scale : 1.0f;
        float sum = 0.0f;
        for (int k = 0; k < taps; k++) {
            float w = media_cubic(((float)k + (float)first - center + 0.5f) * invscale);
            c->weights[(size_t)d * stride + k] = w;
            sum += w;
        }
        if (!(sum > 0.0f) || !isfinite(sum)) {
            media_error(err, "invalid bicubic normalization");
            goto fail;
        }
        /* Boundary taps are cropped, not folded into the nearest edge tap. */
        c->first[d] = first;
        c->taps[d] = taps;
        for (int k = 0; k < taps; k++)
            c->weights[(size_t)d * stride + k] /= sum;
    }
    return 0;
fail:
    free(c->weights); free(c->first); free(c->taps);
    memset(c, 0, sizeof(*c));
    return -1;
}

static uint8_t media_round_u8(float x) {
    /* torchvision clamps bicubic output to [0, 255], then torch.round() uses
     * ties-to-even before the uint8 cast. */
    if (x <= 0.0f) return 0;
    if (x >= 255.0f) return 255;
    return (uint8_t)nearbyintf(x);
}

static uint8_t *media_resize_rgb(const uint8_t *src, int sw, int sh,
                                 int dw, int dh, cwick_error *err) {
    if (!src || sw <= 0 || sh <= 0 || dw <= 0 || dh <= 0 ||
        (uint64_t)sw * sh > SIZE_MAX / 3 ||
        (uint64_t)dw * dh > SIZE_MAX / 3) {
        media_error(err, "invalid RGB resize dimensions");
        return NULL;
    }
    size_t count = (size_t)dw * dh;
    uint8_t *out = media_array_alloc(count, 3, err);
    if (!out) return NULL;
    if (sw == dw && sh == dh) {
        memcpy(out, src, count * 3);
        return out;
    }
    media_coeffs xc = {0}, yc = {0};
    if (media_coeffs_build(&xc, sw, dw, err) != 0 ||
        media_coeffs_build(&yc, sh, dh, err) != 0) {
        free(xc.weights); free(xc.first); free(xc.taps);
        free(yc.weights); free(yc.first); free(yc.taps);
        free(out);
        return NULL;
    }
    /* The horizontal intermediate remains float32. Only the final output is
     * clamped, rounded ties-to-even, and converted to uint8. */
    float *horizontal = sw == dw ? NULL :
        media_array_alloc((size_t)sh * dw, 3 * sizeof(float), err);
    if (sw != dw && !horizontal) goto fail;
    if (sw != dw) {
        for (int y = 0; y < sh; y++) {
            for (int x = 0; x < dw; x++) {
                float sum[3] = {0.0f, 0.0f, 0.0f};
                const float *weights = xc.weights + (size_t)x * xc.stride;
                for (int k = 0; k < xc.taps[x]; k++) {
                    const uint8_t *p = src + ((size_t)y * sw + xc.first[x] + k) * 3;
                    for (int c = 0; c < 3; c++) sum[c] += (float)p[c] * weights[k];
                }
                float *p = horizontal + ((size_t)y * dw + x) * 3;
                p[0] = sum[0]; p[1] = sum[1]; p[2] = sum[2];
            }
        }
    }
    const float *input = horizontal;
    int input_stride = dw;
    if (!input) {
        /* A vertical-only pass can consume the original bytes directly. */
        for (int y = 0; y < dh; y++) {
            const float *weights = yc.weights + (size_t)y * yc.stride;
            for (int x = 0; x < dw; x++) {
                float sum[3] = {0.0f, 0.0f, 0.0f};
                for (int k = 0; k < yc.taps[y]; k++) {
                    const uint8_t *p = src +
                        (((size_t)yc.first[y] + k) * sw + x) * 3;
                    for (int c = 0; c < 3; c++) sum[c] += (float)p[c] * weights[k];
                }
                uint8_t *p = out + ((size_t)y * dw + x) * 3;
                p[0] = media_round_u8(sum[0]);
                p[1] = media_round_u8(sum[1]);
                p[2] = media_round_u8(sum[2]);
            }
        }
    } else {
        for (int y = 0; y < dh; y++) {
            const float *weights = yc.weights + (size_t)y * yc.stride;
            for (int x = 0; x < dw; x++) {
                float sum[3] = {0.0f, 0.0f, 0.0f};
                for (int k = 0; k < yc.taps[y]; k++) {
                    const float *p = input +
                        (((size_t)yc.first[y] + k) * input_stride + x) * 3;
                    for (int c = 0; c < 3; c++) sum[c] += p[c] * weights[k];
                }
                uint8_t *p = out + ((size_t)y * dw + x) * 3;
                p[0] = media_round_u8(sum[0]);
                p[1] = media_round_u8(sum[1]);
                p[2] = media_round_u8(sum[2]);
            }
        }
    }
    free(horizontal);
    free(xc.weights); free(xc.first); free(xc.taps);
    free(yc.weights); free(yc.first); free(yc.taps);
    return out;
fail:
    free(horizontal);
    free(xc.weights); free(xc.first); free(xc.taps);
    free(yc.weights); free(yc.first); free(yc.taps);
    free(out);
    return NULL;
}

typedef struct {
    int32_t *ids;
    int *rows;
    int64_t *t, *h, *w;
    int n, cap, nrows;
} media_sequence;

static void media_sequence_free(media_sequence *s) {
    free(s->ids); free(s->rows); free(s->t); free(s->h); free(s->w);
    memset(s, 0, sizeof(*s));
}

static int media_sequence_reserve(media_sequence *s, int extra,
                                  cwick_error *err) {
    if (extra < 0 || extra > INT_MAX - s->n) {
        media_error(err, "media token count overflow");
        return -1;
    }
    int need = s->n + extra;
    if (need <= s->cap) return 0;
    int cap = s->cap ? s->cap : 64;
    while (cap < need) {
        if (cap > INT_MAX / 2) { cap = need; break; }
        cap *= 2;
    }
    int32_t *ids = realloc(s->ids, (size_t)cap * sizeof(*ids));
    int *rows = realloc(s->rows, (size_t)cap * sizeof(*rows));
    int64_t *t = realloc(s->t, (size_t)cap * sizeof(*t));
    int64_t *h = realloc(s->h, (size_t)cap * sizeof(*h));
    int64_t *w = realloc(s->w, (size_t)cap * sizeof(*w));
    if (!ids || !rows || !t || !h || !w) {
        /* realloc leaves every original allocation valid on failure. Assign
         * successful growth before returning so batch cleanup owns it. */
        if (ids) s->ids = ids;
        if (rows) s->rows = rows;
        if (t) s->t = t;
        if (h) s->h = h;
        if (w) s->w = w;
        cwick_error_set(err, CWICK_ERR_MEMORY, "out of memory building media tokens");
        return -1;
    }
    s->ids = ids; s->rows = rows; s->t = t; s->h = h; s->w = w;
    s->cap = cap;
    return 0;
}

static int media_sequence_add(media_sequence *s, int32_t id, int row,
                              int64_t t, int64_t h, int64_t w,
                              cwick_error *err) {
    if (row >= 0 && row != s->nrows) {
        media_error(err, "media embedding rows are not consumed in order");
        return -1;
    }
    if (media_sequence_reserve(s, 1, err) != 0) return -1;
    int n = s->n++;
    s->ids[n] = id;
    s->rows[n] = row;
    s->t[n] = t; s->h[n] = h; s->w[n] = w;
    if (row >= 0) s->nrows++;
    return 0;
}

static int media_sequence_marker(media_sequence *s, int32_t id,
                                 cwick_error *err) {
    return media_sequence_add(s, id, -1, s->n, s->n, s->n, err);
}

static int media_sequence_text(media_sequence *s, const cwick_tokenizer *tok,
                               double seconds, cwick_error *err) {
    char text[64];
    snprintf(text, sizeof(text), "<%.1f seconds>", seconds);
    uint32_t *ids = NULL;
    int64_t n = 0;
    if (cwick_tokenizer_encode(tok, text, &ids, &n, err) != CWICK_OK)
        return -1;
    if (n <= 0 || n > INT_MAX || media_sequence_reserve(s, (int)n, err) != 0) {
        free(ids);
        if (!err->status) media_error(err, "timestamp token count overflow");
        return -1;
    }
    for (int64_t i = 0; i < n; i++) {
        if (ids[i] > INT32_MAX) {
            free(ids);
            media_error(err, "timestamp token id exceeds int32");
            return -1;
        }
        if (media_sequence_add(s, (int32_t)ids[i], -1,
                               s->n, s->n, s->n, err) != 0) {
            free(ids);
            return -1;
        }
    }
    free(ids);
    return 0;
}

static int media_sequence_take(wemm_media_item *item, media_sequence *s,
                               cwick_error *err) {
    if (s->nrows != item->token_count) {
        media_error(err, "media placeholders and embedding rows differ");
        return -1;
    }
    item->sequence_ids = s->ids;
    item->embedding_rows = s->rows;
    item->rope_t = s->t;
    item->rope_h = s->h;
    item->rope_w = s->w;
    item->sequence_count = s->n;
    memset(s, 0, sizeof(*s));
    return 0;
}

static int media_check_rows(int rows, int max_seq, cwick_error *err) {
    if (rows <= 0 || rows > max_seq) {
        media_error(err, "media needs %d embedding rows, context limit is %d",
                    rows, max_seq);
        return -1;
    }
    return 0;
}

static int media_vision_frame(wemm_model *m, const uint8_t *rgb,
                              int width, int height, float *out, int offset,
                              int want_rows, int *grid_h, int *grid_w,
                              cwick_error *err) {
    float *frame = NULL;
    int gh = 0, gw = 0, rows = 0;
    if (wemm_vision_embed_rgb(m->vision, rgb, width, height,
                              &frame, &gw, &gh, err) != CWICK_OK)
        return -1;
    rows = wemm_vision_token_count(width, height);
    if (rows != want_rows || gh != *grid_h * 2 || gw != *grid_w * 2) {
        free(frame);
        media_error(err, "vision tower returned an unexpected merged grid");
        return -1;
    }
    memcpy(out + (size_t)offset * WEMM_VISION_OUTPUT_DIM, frame,
           (size_t)rows * WEMM_VISION_OUTPUT_DIM * sizeof(float));
    free(frame);
    return 0;
}

static int media_process_image(wemm_model *m, wemm_media_item *item,
                               cwick_error *err) {
    wemm_frame frame = {0};
    uint8_t *rgb = NULL;
    float *embeddings = NULL;
    media_sequence seq = {0};
    int height = 0, width = 0, rows = 0, gh = 0, gw = 0;
    if (wemm_decode_image(item->data, item->bytes, &frame, err) != 0) return -1;
    if (media_smart_resize(1, frame.height, frame.width,
                           WM_IMAGE_MIN_PIXELS, WM_IMAGE_MAX_PIXELS,
                           &height, &width, err) != 0) goto fail;
    rows = wemm_vision_token_count(width, height);
    if (media_check_rows(rows, m->cfg.max_seq_len - 2, err) != 0) goto fail;
    rgb = media_resize_rgb(frame.rgb, frame.width, frame.height,
                           width, height, err);
    if (!rgb) goto fail;
    if (getenv("CWICK_WEMM_DUMP_MEDIA")) {
        FILE *dump = fopen("/tmp/wemm-c-resized.rgb", "wb");
        if (dump) {
            fwrite(rgb, 1, (size_t)width * height * 3, dump);
            fclose(dump);
        }
    }
    embeddings = media_array_alloc((size_t)rows, WEMM_VISION_OUTPUT_DIM * sizeof(float), err);
    if (!embeddings) goto fail;
    gh = height / WM_FACTOR;
    gw = width / WM_FACTOR;
    if (media_vision_frame(m, rgb, width, height, embeddings, 0,
                           rows, &gh, &gw, err) != 0) goto fail;
    if (media_sequence_marker(&seq, WEMM_TOK_VISION_START, err) != 0) goto fail;
    for (int y = 0; y < gh; y++) {
        for (int x = 0; x < gw; x++) {
            int row = y * gw + x;
            if (media_sequence_add(&seq, WEMM_TOK_IMAGE_PAD, row,
                                   1, y, x, err) != 0) goto fail;
        }
    }
    if (media_sequence_marker(&seq, WEMM_TOK_VISION_END, err) != 0 ||
        seq.n > m->cfg.max_seq_len) {
        if (!err->status) media_error(err, "image exceeds the model context");
        goto fail;
    }
    item->token_count = rows;
    if (media_sequence_take(item, &seq, err) != 0) goto fail;
    item->embeddings = embeddings;
    embeddings = NULL;
    free(rgb); free(frame.rgb);
    return 0;
fail:
    free(rgb); free(frame.rgb); free(embeddings);
    media_sequence_free(&seq);
    return -1;
}

/* Exact audio_timestamp_groups() from the checkpoint's wemm_media.py. */
static int media_audio_groups(int count, double duration, int *sizes,
                              int *times, int *effective, cwick_error *err) {
    if (count <= 0 || !sizes || !times || !effective ||
        !isfinite(duration) || duration <= 0.0) {
        media_error(err, "invalid audio duration or token count");
        return -1;
    }
    double padded = count * WM_AUDIO_WINDOW;
    if (duration > padded) duration = padded;
    int eff = (int)ceil(duration / WM_AUDIO_WINDOW - 1e-9);
    if (eff < 1) eff = 1;
    if (eff > count) eff = count;
    int groups = (int)ceil(duration - 1e-9);
    if (groups < 1) groups = 1;
    int base = eff / groups, remainder = eff % groups;
    for (int i = 0; i < groups; i++) sizes[i] = base;
    double step = remainder ? (double)groups / remainder : 0.0;
    for (int i = 1; i <= remainder; i++) {
        int at = (int)floor(i * step) - 1;
        if (at < 0) at = 0;
        if (at > groups - 1) at = groups - 1;
        sizes[at]++;
    }
    sizes[groups - 1] += count - eff;
    for (int i = 0; i < groups; i++) times[i] = i;
    *effective = eff;
    return 0;
}

static int media_pad_audio(wemm_pcm *pcm, cwick_error *err) {
    if (pcm->sample_rate != WEMM_AUDIO_SAMPLE_RATE || !pcm->samples ||
        pcm->count <= 0) {
        media_error(err, "decoder did not return nonempty 16 kHz mono PCM");
        return -1;
    }
    if (pcm->count < WEMM_AUDIO_SAMPLE_RATE) {
        float *p = realloc(pcm->samples, (size_t)WEMM_AUDIO_SAMPLE_RATE * sizeof(float));
        if (!p) {
            cwick_error_set(err, CWICK_ERR_MEMORY, "could not pad short audio");
            return -1;
        }
        memset(p + pcm->count, 0,
               (size_t)(WEMM_AUDIO_SAMPLE_RATE - pcm->count) * sizeof(float));
        pcm->samples = p;
        pcm->count = WEMM_AUDIO_SAMPLE_RATE;
    }
    return 0;
}

static int media_process_audio(wemm_model *m, const cwick_tokenizer *tok,
                               wemm_media_item *item, cwick_error *err) {
    wemm_pcm pcm = {0};
    float *embeddings = NULL, *encoded = NULL;
    media_sequence seq = {0};
    double duration;
    int count = 0, groups = 0, effective = 0;
    int *sizes = NULL, *times = NULL;
    if (wemm_decode_audio(item->data, item->bytes, &pcm, err) != 0) return -1;
    duration = (double)pcm.count / WEMM_AUDIO_SAMPLE_RATE;
    if (media_pad_audio(&pcm, err) != 0) goto fail;
    count = wemm_audio_token_count((size_t)pcm.count);
    if (media_check_rows(count, m->cfg.max_seq_len, err) != 0) goto fail;
    groups = (int)ceil(duration - 1e-9);
    if (groups < 1) groups = 1;
    sizes = media_array_alloc((size_t)groups, sizeof(int), err);
    times = media_array_alloc((size_t)groups, sizeof(int), err);
    if (!sizes || !times || media_audio_groups(count, duration, sizes, times,
                                               &effective, err) != 0) goto fail;
    (void)effective;
    if (wemm_audio_embed_pcm_mode(m->audio, pcm.samples, (size_t)pcm.count,
                                  true, &encoded, &count, err) != CWICK_OK)
        goto fail;
    embeddings = encoded;
    encoded = NULL;
    if (media_sequence_marker(&seq, WEMM_TOK_AUDIO_START, err) != 0) goto fail;
    for (int g = 0; g < groups; g++) {
        if (media_sequence_text(&seq, tok, times[g], err) != 0) goto fail;
        for (int j = 0; j < sizes[g]; j++) {
            if (media_sequence_add(&seq, WEMM_TOK_AUDIO_PAD, seq.nrows,
                                   seq.n, seq.n, seq.n, err) != 0) goto fail;
        }
    }
    if (media_sequence_marker(&seq, WEMM_TOK_AUDIO_END, err) != 0 ||
        seq.n > m->cfg.max_seq_len) {
        if (!err->status) media_error(err, "audio exceeds the model context");
        goto fail;
    }
    item->token_count = count;
    if (media_sequence_take(item, &seq, err) != 0) goto fail;
    item->embeddings = embeddings;
    embeddings = NULL;
    free(sizes); free(times); free(pcm.samples);
    return 0;
fail:
    free(sizes); free(times); free(pcm.samples); free(embeddings);
    media_sequence_free(&seq);
    return -1;
}

static int media_video_groups(int frame_count, int audio_count,
                              double audio_duration, int *groups,
                              cwick_error *err) {
    int time = frame_count / 2;
    if (!groups || frame_count <= 0 || frame_count % 2 ||
        (audio_count && (!isfinite(audio_duration) || audio_duration <= 0.0))) {
        media_error(err, "invalid video audio grouping input");
        return -1;
    }
    if (!audio_count) {
        memset(groups, 0, (size_t)time * sizeof(int));
        return 0;
    }
    double sampled_fps = frame_count / audio_duration;
    double scale = 2.0 / sampled_fps / WM_VIDEO_AUDIO_WINDOW;
    int previous = 0;
    for (int i = 1; i < time; i++) {
        /* torch.arange(..., dtype=float32) multiplied by a Python scalar. */
        float boundary = (float)i * (float)scale;
        int value = (int)fminf((float)audio_count, fmaxf(0.0f, floorf(boundary)));
        groups[i - 1] = value - previous;
        previous = value;
    }
    groups[time - 1] = audio_count - previous;
    return 0;
}

static int media_process_video(wemm_model *m, const cwick_tokenizer *tok,
                               wemm_media_item *item, cwick_error *err) {
    wemm_decoded_video video = {0};
    media_sequence seq = {0};
    float *embeddings = NULL, *encoded = NULL;
    int *groups = NULL;
    int width = 0, height = 0, rows_per_frame = 0, gh = 0, gw = 0;
    int audio_rows = 0, visual_rows = 0, total_rows = 0, time = 0;
    int64_t maximum;
    double audio_duration = 0.0;
    if (wemm_decode_video(item->data, item->bytes, &video, err) != 0) return -1;
    if (video.frame_count < 4 || video.frame_count > 128 ||
        video.frame_count % 2 || !video.frames) {
        media_error(err, "video decoder must return 4..128 even sampled frames");
        goto fail;
    }
    for (int i = 0; i < video.frame_count; i++) {
        if (!video.frames[i].rgb || video.frames[i].width <= 0 ||
            video.frames[i].height <= 0) {
            media_error(err, "video decoder returned an invalid frame");
            goto fail;
        }
    }
    time = video.frame_count / 2;
    maximum = (int64_t)((double)WM_VIDEO_MAX_PIXELS / video.frame_count * 2.0);
    if (maximum > 768LL * WM_FACTOR * WM_FACTOR)
        maximum = 768LL * WM_FACTOR * WM_FACTOR;
    if (maximum < (int64_t)(WM_VIDEO_MIN_PIXELS * 1.05)) maximum = 4300;
    if (media_smart_resize(video.frame_count, video.frames[0].height,
                           video.frames[0].width, video.frame_count * WM_VIDEO_MIN_PIXELS,
                           video.frame_count * maximum, &height, &width, err) != 0)
        goto fail;
    rows_per_frame = wemm_vision_token_count(width, height);
    if (rows_per_frame <= 0 || time > (INT_MAX - 300) / rows_per_frame) {
        media_error(err, "video vision token count overflow");
        goto fail;
    }
    visual_rows = time * rows_per_frame;
    if (video.audio.samples && video.audio.count > 0) {
        if (!m->audio) {
            cwick_error_set(err, CWICK_ERR_UNSUPPORTED,
                            "WeMM audio tower is not initialized");
            goto fail;
        }
        audio_duration = (double)video.audio.count / WEMM_AUDIO_SAMPLE_RATE;
        if (media_pad_audio(&video.audio, err) != 0) goto fail;
        audio_rows = wemm_audio_token_count((size_t)video.audio.count);
    }
    if (audio_rows > INT_MAX - visual_rows) {
        media_error(err, "video embedding count overflow");
        goto fail;
    }
    total_rows = visual_rows + audio_rows;
    if (media_check_rows(total_rows, m->cfg.max_seq_len, err) != 0) goto fail;
    groups = media_array_alloc((size_t)time, sizeof(int), err);
    embeddings = media_array_alloc((size_t)total_rows,
                                   WEMM_VISION_OUTPUT_DIM * sizeof(float), err);
    if (!groups || !embeddings ||
        media_video_groups(video.frame_count, audio_rows, audio_duration,
                           groups, err) != 0) goto fail;
    gh = height / WM_FACTOR;
    gw = width / WM_FACTOR;
    for (int p = 0; p < time; p++) {
        uint8_t *rgb1 = media_resize_rgb(video.frames[p * 2].rgb,
                                         video.frames[p * 2].width,
                                         video.frames[p * 2].height,
                                         width, height, err);
        if (!rgb1) goto fail;
        uint8_t *rgb2 = media_resize_rgb(video.frames[p * 2 + 1].rgb,
                                         video.frames[p * 2 + 1].width,
                                         video.frames[p * 2 + 1].height,
                                         width, height, err);
        if (!rgb2) { free(rgb1); goto fail; }
        int rc = wemm_vision_embed_pair_rgb(m->vision, rgb1, rgb2,
                                            width, height, &encoded,
                                            &gw, &gh, err);
        free(rgb1);
        free(rgb2);
        if (rc != CWICK_OK) goto fail;
        if (gw != width / (WM_FACTOR / 2) ||
            gh != height / (WM_FACTOR / 2)) {
            media_error(err, "vision pair returned an unexpected grid");
            goto fail;
        }
        gw /= 2;
        gh /= 2;
        int preceding_audio = 0;
        for (int q = 0; q < p; q++) preceding_audio += groups[q];
        float *out = embeddings + (size_t)(p * rows_per_frame + preceding_audio) *
                     WEMM_VISION_OUTPUT_DIM;
        memcpy(out, encoded, (size_t)rows_per_frame * WEMM_VISION_OUTPUT_DIM *
                             sizeof(float));
        free(encoded);
        encoded = NULL;
    }
    if (audio_rows) {
        int want = audio_rows;
        if (wemm_audio_embed_pcm_mode(m->audio, video.audio.samples,
                                      (size_t)video.audio.count,
                                      false, &encoded, &audio_rows, err) != CWICK_OK)
            goto fail;
        if (audio_rows != want) {
            media_error(err, "audio tower returned an unexpected token count");
            goto fail;
        }
        int preceding_audio = 0, audio_read = 0;
        for (int p = 0; p < time; p++) {
            int storage = (p + 1) * rows_per_frame + preceding_audio;
            memcpy(embeddings + (size_t)storage,
                   encoded + (size_t)audio_read,
                   (size_t)groups[p] * WEMM_AUDIO_OUTPUT_DIM * sizeof(float));
            audio_read += groups[p];
            preceding_audio += groups[p];
        }
        free(encoded);
        encoded = NULL;
    }
    for (int p = 0; p < time; p++) {
        int left = p * 2, right = left + 1;
        if (!video.frame_indices || !isfinite(video.source_fps) ||
            video.source_fps <= 0.0) {
            media_error(err, "video decoder omitted source frame metadata");
            goto fail;
        }
        double seconds = ((double)video.frame_indices[left] / video.source_fps +
                          (double)video.frame_indices[right] / video.source_fps) / 2.0;
        if (media_sequence_text(&seq, tok, seconds, err) != 0 ||
            media_sequence_marker(&seq, WEMM_TOK_VISION_START, err) != 0)
            goto fail;
        int visual_base = seq.nrows;
        for (int y = 0; y < gh; y++) {
            for (int x = 0; x < gw; x++) {
                int row = visual_base + y * gw + x;
                if (media_sequence_add(&seq, WEMM_TOK_VIDEO_PAD, row,
                                       1, y, x, err) != 0) goto fail;
            }
        }
        for (int j = 0; j < groups[p]; j++) {
            if (media_sequence_add(&seq, WEMM_TOK_AUDIO_PAD, seq.nrows,
                                   seq.n, seq.n, seq.n, err) != 0) goto fail;
        }
        if (media_sequence_marker(&seq, WEMM_TOK_VISION_END, err) != 0)
            goto fail;
    }
    if (seq.n > m->cfg.max_seq_len) {
        media_error(err, "video exceeds the model context (%d > %d tokens)",
                    seq.n, m->cfg.max_seq_len);
        goto fail;
    }
    item->token_count = total_rows;
    if (media_sequence_take(item, &seq, err) != 0) goto fail;
    item->embeddings = embeddings;
    embeddings = NULL;
    free(groups);
    wemm_decoded_video_free(&video);
    return 0;
fail:
    free(groups); free(embeddings); free(encoded);
    media_sequence_free(&seq);
    wemm_decoded_video_free(&video);
    return -1;
}

int wemm_media_process(void *model, const cwick_tokenizer *tok,
                       wemm_media_batch *batch, cwick_error *err) {
    wemm_model *m = model;
    if (!m || !tok || !batch || batch->count < 0 || batch->count > WEMM_MAX_MEDIA) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT, "invalid WeMM media processing input");
        return -1;
    }
    batch->token_count = 0;
    for (int i = 0; i < batch->count; i++) media_item_clear_output(&batch->items[i]);
    if (m->cfg.max_seq_len <= 0) {
        media_error(err, "WeMM model has no usable context");
        return -1;
    }
    for (int i = 0; i < batch->count; i++) {
        wemm_media_item *item = &batch->items[i];
        if (!item->data || !item->bytes) {
            media_error(err, "media attachment %d has no data", i);
            goto fail;
        }
        uint64_t started = cwick_prof_ns();
        int rc;
        if (item->kind == WEMM_MEDIA_IMAGE) {
            if (!m->vision) {
                cwick_error_set(err, CWICK_ERR_UNSUPPORTED,
                                "WeMM vision tower is not initialized");
                goto fail;
            }
            rc = media_process_image(m, item, err);
        } else if (item->kind == WEMM_MEDIA_AUDIO) {
            if (!m->audio) {
                cwick_error_set(err, CWICK_ERR_UNSUPPORTED,
                                "WeMM audio tower is not initialized");
                goto fail;
            }
            rc = media_process_audio(m, tok, item, err);
        } else if (item->kind == WEMM_MEDIA_VIDEO) {
            if (!m->vision) {
                cwick_error_set(err, CWICK_ERR_UNSUPPORTED,
                                "WeMM vision tower is not initialized");
                goto fail;
            }
            rc = media_process_video(m, tok, item, err);
        } else {
            media_error(err, "media attachment %d has an unknown kind", i);
            goto fail;
        }
        if (rc != 0) goto fail;
        CWICK_INFO("media", "attachment %d/%d %s: %d embedding rows, %d sequence tokens, %.0f ms",
                   i + 1, batch->count,
                   item->kind == WEMM_MEDIA_IMAGE ? "image" :
                   item->kind == WEMM_MEDIA_AUDIO ? "audio" : "video",
                   item->token_count, item->sequence_count,
                   (double)(cwick_prof_ns() - started) / 1e6);
        if (getenv("CWICK_WEMM_DUMP_MEDIA")) {
            char path[128];
            snprintf(path, sizeof(path), "/tmp/wemm-c-item-%d.bin", i);
            FILE *dump = fopen(path, "wb");
            if (dump) {
                fwrite(item->embeddings, sizeof(float),
                       (size_t)item->token_count * WEMM_VISION_OUTPUT_DIM, dump);
                fclose(dump);
            }
        }
        if ((uint64_t)batch->token_count + (uint64_t)item->sequence_count >
            (uint64_t)m->cfg.max_seq_len) {
            media_error(err, "media batch exceeds the %d-position model context",
                        m->cfg.max_seq_len);
            goto fail;
        }
        batch->token_count += item->sequence_count;
    }
    return 0;
fail:
    for (int i = 0; i < batch->count; i++) media_item_clear_output(&batch->items[i]);
    batch->token_count = 0;
    return -1;
}

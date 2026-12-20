/* nc_prompt.c -- see nc_prompt.h. Pure C. */
#include "nc_prompt.h"

#include "json.h"
#include "util.h"

#include <ctype.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

typedef struct {
    char *s;
    size_t len, cap;
} ncp_str;

static int ncp_grow(ncp_str *b, size_t extra) {
    if (b->len + extra + 1 <= b->cap) return 0;
    size_t cap = b->cap ? b->cap : 128;
    while (cap < b->len + extra + 1) cap *= 2;
    char *p = (char *)realloc(b->s, cap);
    if (!p) return -1;
    b->s = p; b->cap = cap;
    return 0;
}

static void ncp_puts(ncp_str *b, const char *s) {
    if (!s) return;
    size_t n = strlen(s);
    if (ncp_grow(b, n) != 0) return;
    memcpy(b->s + b->len, s, n);
    b->len += n;
    b->s[b->len] = '\0';
}

void nc_prompt_free_images(char **images, size_t n) {
    if (!images) return;
    for (size_t i = 0; i < n; i++) free(images[i]);
    free(images);
}

static json_value *ncp_image_payload(json_value *part, unsigned depth) {
    if (!part || depth > 4) return NULL;
    if (part->kind == JSON_STRING) return part;
    if (part->kind != JSON_OBJECT) return NULL;
    json_value *im = cwick_json_get(part, "image_url");
    if (im) {
        if (im->kind == JSON_STRING) return im;
        if (im->kind == JSON_OBJECT) {
            json_value *url = cwick_json_get(im, "url");
            if (url && url->kind == JSON_STRING) return url;
        }
    }
    json_value *image = cwick_json_get(part, "image");
    if (image) {
        json_value *v = ncp_image_payload(image, depth + 1);
        if (v) return v;
    }
    json_value *src = cwick_json_get(part, "source");
    if (src && src->kind == JSON_OBJECT) {
        json_value *ty = cwick_json_get(src, "type");
        if (ty && ty->kind == JSON_STRING && strcmp(ty->string, "url") == 0) {
            json_value *url = cwick_json_get(src, "url");
            if (url && url->kind == JSON_STRING) return url;
        } else {
            json_value *data = cwick_json_get(src, "data");
            if (data && data->kind == JSON_STRING) return data;
        }
    }
    json_value *data = cwick_json_get(part, "data");
    if (!data) data = cwick_json_get(part, "b64_json");
    if (!data) data = cwick_json_get(part, "url");
    return data && data->kind == JSON_STRING ? data : NULL;
}

static char *ncp_image_b64(json_value *part, cwick_error *err) {
    json_value *v = ncp_image_payload(part, 0);
    if (!v || v->kind != JSON_STRING || !v->string || !*v->string) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT,
                        "nc_prompt: image must be base64 or a data URL");
        return NULL;
    }
    const char *s = v->string;
    while (isspace((unsigned char)*s)) s++;
    if (strstr(s, "://") == s || strncmp(s, "//", 2) == 0) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT,
                        "nc_prompt: remote image URLs are not supported");
        return NULL;
    }
    if (strncmp(s, "data:", 5) == 0) {
        const char *comma = strchr(s + 5, ',');
        bool base64 = false;
        for (const char *p = s + 5; comma && p + 7 <= comma; p++)
            if (strncasecmp(p, ";base64", 7) == 0) { base64 = true; break; }
        if (!comma || !base64) {
            cwick_error_set(err, CWICK_ERR_ARGUMENT,
                            "nc_prompt: image data URL must declare ;base64");
            return NULL;
        }
        s = comma + 1;
    } else if (strchr(s, ':')) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT,
                        "nc_prompt: remote image URLs are not supported");
        return NULL;
    }
    return *s ? cwick_strdup(s) : NULL;
}

static cwick_status ncp_add_image(char ***imgs, size_t *n, char *b64,
                                  cwick_error *err) {
    if (!b64) return CWICK_ERR_ARGUMENT;
    if (*n >= NC_MAX_IMAGES) {
        free(b64);
        cwick_error_set(err, CWICK_ERR_ARGUMENT,
                        "at most %d images are supported", NC_MAX_IMAGES);
        return CWICK_ERR_ARGUMENT;
    }
    char **p = (char **)realloc(*imgs, (*n + 1) * sizeof(char *));
    if (!p) { free(b64); abort(); }
    *imgs = p;
    (*imgs)[(*n)++] = b64;
    return CWICK_OK;
}

static bool ncp_is_image_part(json_value *part, const char **type_out) {
    *type_out = "text";
    if (!part || part->kind != JSON_OBJECT) return false;
    json_value *ty = cwick_json_get(part, "type");
    const char *t = ty && ty->kind == JSON_STRING ? ty->string : "text";
    *type_out = t;
    return strcmp(t, "image") == 0 || strcmp(t, "input_image") == 0 ||
           strcmp(t, "image_url") == 0;
}

cwick_status nc_prompt_encode(const cwick_tokenizer *tok,
                              const char *messages_json,
                              const char *tools_block,
                              const char *effort_level,
                              char ***images, size_t *n_images,
                              uint32_t **ids, int64_t *n_out,
                              cwick_error *err) {
    if (images) *images = NULL;
    if (n_images) *n_images = 0;
    if (ids) *ids = NULL;
    if (n_out) *n_out = 0;
    if (!tok || !messages_json || !images || !n_images || !ids || !n_out)
        return CWICK_ERR_ARGUMENT;

    cwick_error pe; cwick_error_clear(&pe);
    json_value *msgs = cwick_json_parse(messages_json, strlen(messages_json), &pe);
    if (!msgs || msgs->kind != JSON_ARRAY) {
        cwick_error_set(err, CWICK_ERR_PARSE, "nc_prompt: messages is not an array");
        cwick_json_free(msgs);
        return CWICK_ERR_PARSE;
    }
    cwick_chat_msg *rows = (cwick_chat_msg *)calloc(
        msgs->count ? msgs->count : 1, sizeof(*rows));
    ncp_str *contents = (ncp_str *)calloc(
        msgs->count ? msgs->count : 1, sizeof(*contents));
    char **calljson = (char **)calloc(
        msgs->count ? msgs->count : 1, sizeof(*calljson));
    if (!rows || !contents || !calljson) abort();

    size_t n_rows = msgs->count;
    cwick_status st = CWICK_OK;
    for (size_t i = 0; i < n_rows && st == CWICK_OK; i++) {
        json_value *m = msgs->items[i];
        json_value *rv = cwick_json_get(m, "role");
        rows[i].role = rv && rv->kind == JSON_STRING ? rv->string : "user";
        json_value *content = cwick_json_get(m, "content");
        if (content && content->kind == JSON_STRING) {
            ncp_puts(&contents[i], content->string);
        } else if (content && content->kind == JSON_ARRAY) {
            for (size_t j = 0; j < content->count && st == CWICK_OK; j++) {
                json_value *part = content->items[j];
                const char *type = NULL;
                (void)type;
                if (ncp_is_image_part(part, &type)) {
                    if (strcmp(rows[i].role, "user") != 0 &&
                        strcmp(rows[i].role, "tool") != 0) {
                        cwick_error_set(err, CWICK_ERR_ARGUMENT,
                                        "nc_prompt: images require user or tool role");
                        st = CWICK_ERR_ARGUMENT;
                        break;
                    }
                    char *b64 = ncp_image_b64(part, err);
                    if (!b64) { st = err->status != CWICK_OK ? err->status
                                                            : CWICK_ERR_ARGUMENT; break; }
                    st = ncp_add_image(images, n_images, b64, err);
                    if (st != CWICK_OK) break;
                    ncp_puts(&contents[i], "[IMG]");
                } else if (part && part->kind == JSON_OBJECT) {
                    json_value *text = cwick_json_get(part, "text");
                    if (text && text->kind == JSON_STRING)
                        ncp_puts(&contents[i], text->string);
                } else if (part && part->kind == JSON_STRING) {
                    ncp_puts(&contents[i], part->string);
                }
            }
        }
        json_value *calls = cwick_json_get(m, "tool_calls");
        if (calls && calls->kind == JSON_ARRAY && calls->count)
            calljson[i] = cwick_json_write(calls);
        rows[i].tool_calls_json = calljson[i];
        rows[i].content = contents[i].s ? contents[i].s : "";
    }
    if (st == CWICK_OK)
        st = cwick_chat_encode_messages(tok, rows, n_rows, tools_block,
                                        effort_level, ids, n_out, err);
    cwick_json_free(msgs);
    for (size_t i = 0; i < n_rows; i++) {
        free(contents[i].s);
        free(calljson[i]);
    }
    free(rows); free(contents); free(calljson);
    if (st != CWICK_OK && ids) { free(*ids); *ids = NULL; if (n_out) *n_out = 0; }
    return st;
}

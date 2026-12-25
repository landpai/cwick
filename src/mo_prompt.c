/* mo_prompt.c — ChatML rendering for MiniMind-O (text + image parts). */
#include "mo.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#include "json.h"
#include "tools.h"
#include "util.h"

typedef struct {
    char *p;
    size_t n, cap;
} mob;

static void mb_putn(mob *b, const char *s, size_t n) {
    if (!s || !n) return;
    if (b->n + n + 1 > b->cap) {
        size_t cap = b->cap ? b->cap : 512;
        while (cap < b->n + n + 1) cap *= 2;
        b->p = cwick_xrealloc(b->p, cap);
        b->cap = cap;
    }
    memcpy(b->p + b->n, s, n);
    b->n += n;
    b->p[b->n] = 0;
}
static void mb_puts(mob *b, const char *s) { if (s) mb_putn(b, s, strlen(s)); }
static void mb_putc(mob *b, char c) { mb_putn(b, &c, 1); }

static json_value *jget(json_value *v, const char *k) {
    return v && v->kind == JSON_OBJECT ? cwick_json_get(v, k) : NULL;
}
static const char *jstr(json_value *v, const char *k) {
    json_value *x = jget(v, k);
    return x && x->kind == JSON_STRING ? x->string : NULL;
}

static void mb_json(mob *b, json_value *v) {
    if (!v) { mb_puts(b, "null"); return; }
    switch (v->kind) {
    case JSON_NULL: mb_puts(b, "null"); break;
    case JSON_BOOL: mb_puts(b, v->boolean ? "true" : "false"); break;
    case JSON_NUMBER: {
        char num[64];
        if (v->number == (double)v->integer)
            snprintf(num, sizeof(num), "%lld", (long long)v->integer);
        else
            snprintf(num, sizeof(num), "%.17g", v->number);
        mb_puts(b, num);
        break;
    }
    case JSON_STRING: {
        char *e = cwick_json_stringify(v->string ? v->string : "");
        mb_puts(b, e);
        free(e);
        break;
    }
    case JSON_ARRAY:
        mb_putc(b, '[');
        for (size_t i = 0; i < v->count; i++) {
            if (i) mb_putc(b, ',');
            mb_json(b, v->items[i]);
        }
        mb_putc(b, ']');
        break;
    case JSON_OBJECT:
        mb_putc(b, '{');
        for (size_t i = 0; i < v->count; i++) {
            if (i) mb_putc(b, ',');
            char *k = cwick_json_stringify(v->members[i].key);
            mb_puts(b, k);
            free(k);
            mb_putc(b, ':');
            mb_json(b, v->members[i].value);
        }
        mb_putc(b, '}');
        break;
    }
}

static bool is_remote(const char *s) {
    return s && (strstr(s, "://") || strncmp(s, "//", 2) == 0);
}

static char *image_b64(json_value *part, cwick_error *err) {
    json_value *v = NULL;
    if (part && part->kind == JSON_STRING) {
        v = part;
        goto have_value;
    }
    json_value *iu = jget(part, "image_url");
    if (iu) {
        if (iu->kind == JSON_STRING) v = iu;
        else {
            const char *u = jstr(iu, "url");
            if (u) {
                json_value tmp;
                memset(&tmp, 0, sizeof(tmp));
                tmp.kind = JSON_STRING;
                tmp.string = (char *)u;
                return image_b64(&tmp, err);
            }
        }
    }
    if (!v) v = jget(part, "image");
    if (!v) v = jget(part, "data");
    if (!v) v = jget(part, "b64_json");
    json_value *src = jget(part, "source");
    if (!v && src) {
        const char *d = jstr(src, "data");
        const char *u = jstr(src, "url");
        if (d) v = jget(src, "data");
        else if (u && !is_remote(u)) {
            json_value tmp;
            memset(&tmp, 0, sizeof(tmp));
            tmp.kind = JSON_STRING;
            tmp.string = (char *)u;
            return image_b64(&tmp, err);
        }
    }
    if (!v && iu && iu->kind == JSON_STRING) v = iu;
have_value:
    if (!v || v->kind != JSON_STRING || !v->string || !*v->string) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT,
                        "image part needs base64 data or a data URL");
        return NULL;
    }
    const char *s = v->string;
    while (isspace((unsigned char)*s)) s++;
    if (is_remote(s)) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT,
                        "remote image URLs are not supported; use base64 or a data URL");
        return NULL;
    }
    if (strncmp(s, "data:", 5) == 0) {
        const char *comma = strchr(s + 5, ',');
        bool b64 = false;
        for (const char *p = s + 5; comma && p + 7 <= comma; p++)
            if (strncasecmp(p, ";base64", 7) == 0) { b64 = true; break; }
        if (!comma || !b64) {
            cwick_error_set(err, CWICK_ERR_ARGUMENT,
                            "image data URL must declare ;base64");
            return NULL;
        }
        s = comma + 1;
    }
    return *s ? cwick_strdup(s) : NULL;
}

static cwick_status add_image(char ***imgs, size_t *n, char *b64,
                              cwick_error *err) {
    if (!b64) return CWICK_OK;
    if (*n >= MO_MAX_IMAGES) {
        free(b64);
        cwick_error_set(err, CWICK_ERR_ARGUMENT, "at most %d images", MO_MAX_IMAGES);
        return CWICK_ERR_ARGUMENT;
    }
    char **p = cwick_xrealloc(*imgs, (*n + 1) * sizeof(char *));
    *imgs = p;
    p[(*n)++] = b64;
    return CWICK_OK;
}

/* Render a user/tool content value (string or parts) into the buffer. */
static cwick_status emit_content(mob *b, json_value *content, char ***imgs,
                                 size_t *nimg, bool allow_image,
                                 cwick_error *err) {
    if (!content || content->kind == JSON_NULL) return CWICK_OK;
    if (content->kind == JSON_STRING) {
        mb_puts(b, content->string ? content->string : "");
        return CWICK_OK;
    }
    if (content->kind != JSON_ARRAY) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT, "content must be a string or array");
        return CWICK_ERR_ARGUMENT;
    }
    for (size_t i = 0; i < content->count; i++) {
        json_value *part = content->items[i];
        if (part->kind == JSON_STRING) {
            mb_puts(b, part->string);
            continue;
        }
        const char *t = jstr(part, "type");
        if (!t) t = "text";
        if (strcmp(t, "text") == 0 || strcmp(t, "input_text") == 0) {
            const char *tx = jstr(part, "text");
            if (tx) mb_puts(b, tx);
        } else if (strcmp(t, "image") == 0 || strcmp(t, "image_url") == 0 ||
                   strcmp(t, "input_image") == 0) {
            if (!allow_image) {
                cwick_error_set(err, CWICK_ERR_ARGUMENT,
                                "images are only accepted from the user turn");
                return CWICK_ERR_ARGUMENT;
            }
            char *b64 = image_b64(part, err);
            if (!b64) return err->status != CWICK_OK ? err->status : CWICK_ERR_ARGUMENT;
            cwick_status st = add_image(imgs, nimg, b64, err);
            if (st != CWICK_OK) return st;
            mb_puts(b, "<|image_pad|>");
        } else {
            cwick_error_set(err, CWICK_ERR_ARGUMENT,
                            "unsupported content part type '%s'", t);
            return CWICK_ERR_ARGUMENT;
        }
    }
    return CWICK_OK;
}

static void emit_tools_block(mob *b, const char *tools_json) {
    cwick_error e;
    cwick_error_clear(&e);
    json_value *tools = cwick_json_parse(tools_json, strlen(tools_json), &e);
    if (!tools || tools->kind != JSON_ARRAY) {
        cwick_json_free(tools);
        return;
    }
    for (size_t i = 0; i < tools->count; i++) {
        json_value *tool = tools->items[i];
        json_value *fn = jget(tool, "function");
        if (!fn) fn = tool;
        const char *name = jstr(fn, "name");
        const char *desc = jstr(fn, "description");
        json_value *params = jget(fn, "parameters");
        mob one = {0};
        mb_putc(&one, '{');
        mb_puts(&one, "\"type\":\"function\",\"function\":{\"name\":");
        char *s = cwick_json_stringify(name ? name : "");
        mb_puts(&one, s);
        free(s);
        mb_puts(&one, ",\"description\":");
        s = cwick_json_stringify(desc ? desc : "");
        mb_puts(&one, s);
        free(s);
        mb_puts(&one, ",\"parameters\":");
        if (params) mb_json(&one, params);
        else mb_puts(&one, "{}");
        mb_puts(&one, "}}");
        mb_putc(b, '\n');
        mb_putn(b, one.p, one.n);
        free(one.p);
    }
    cwick_json_free(tools);
}

cwick_status mo_prompt_encode(const cwick_tokenizer *tok,
                              const char *messages_json, const char *tools_json,
                              const char *effort_level, char ***images,
                              size_t *n_images, uint32_t **ids, int64_t *n_out,
                              cwick_error *err) {
    if (images) *images = NULL;
    if (n_images) *n_images = 0;
    *ids = NULL;
    *n_out = 0;
    if (!messages_json) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT, "messages is empty");
        return CWICK_ERR_ARGUMENT;
    }
    cwick_error pe;
    cwick_error_clear(&pe);
    json_value *msgs = cwick_json_parse(messages_json, strlen(messages_json), &pe);
    if (!msgs || msgs->kind != JSON_ARRAY) {
        cwick_json_free(msgs);
        cwick_error_set(err, CWICK_ERR_PARSE, "messages is not an array");
        return CWICK_ERR_PARSE;
    }
    mob b = {0};
    bool have_tools = tools_json && *tools_json;
    cwick_status st = CWICK_OK;
    if (have_tools) {
        mb_puts(&b, "<|im_start|>system\n");
        json_value *first = msgs->count ? msgs->items[0] : NULL;
        if (first && (jstr(first, "role") && strcmp(jstr(first, "role"), "system") == 0)) {
            json_value *c = jget(first, "content");
            if (c && c->kind == JSON_STRING) {
                mb_puts(&b, c->string);
                mb_puts(&b, "\n\n");
            }
        }
        mb_puts(&b, "# Tools\n\nYou may call one or more functions to assist with "
                   "the user query.\n\nYou are provided with function signatures "
                   "within <tools></tools> XML tags:\n<tools>");
        emit_tools_block(&b, tools_json);
        mb_puts(&b, "\n</tools>\n\nFor each function call, return a json object "
                   "with function name and arguments within <tool_call></tool_call> "
                   "XML tags:\n<tool_call>\n{\"name\": <function-name>, "
                   "\"arguments\": <args-json-object>}\n</tool_call><|im_end|>\n");
    }
    size_t start = 0;
    if (msgs->count) {
        const char *role0 = jstr(msgs->items[0], "role");
        if (role0 && strcmp(role0, "system") == 0) {
            if (!have_tools) {
                mb_puts(&b, "<|im_start|>system\n");
                json_value *c = jget(msgs->items[0], "content");
                if (c && c->kind == JSON_STRING) mb_puts(&b, c->string);
                mb_puts(&b, "<|im_end|>\n");
            }
            start = 1;
        }
    }
    for (size_t i = start; i < msgs->count && st == CWICK_OK; i++) {
        json_value *m = msgs->items[i];
        const char *role = jstr(m, "role");
        if (!role) role = "user";
        json_value *content = jget(m, "content");
        if (strcmp(role, "system") == 0 || strcmp(role, "developer") == 0) {
            mb_puts(&b, "<|im_start|>user\n");
            st = emit_content(&b, content, images, n_images, false, err);
            mb_puts(&b, "<|im_end|>\n");
        } else if (strcmp(role, "assistant") == 0) {
            mb_puts(&b, "<|im_start|>assistant\n");
            const char *reason = jstr(m, "reasoning_content");
            mb_puts(&b, "\x3cthink\x3e\n");
            if (reason) mb_puts(&b, reason);
            mb_puts(&b, "\n\x3c/think\x3e\n\n");
            if (content && content->kind == JSON_STRING)
                mb_puts(&b, content->string ? content->string : "");
            else if (content && content->kind == JSON_ARRAY)
                st = emit_content(&b, content, images, n_images, false, err);
            json_value *calls = jget(m, "tool_calls");
            if (calls && calls->kind == JSON_ARRAY && calls->count) {
                for (size_t k = 0; k < calls->count; k++) {
                    json_value *tc = calls->items[k];
                    json_value *fn = jget(tc, "function");
                    if (!fn) fn = tc;
                    const char *name = jstr(fn, "name");
                    json_value *args = jget(fn, "arguments");
                    mb_puts(&b, "\n<tool_call>\n{\"name\": \"");
                    mb_puts(&b, name ? name : "");
                    mb_puts(&b, "\", \"arguments\": ");
                    if (args && args->kind == JSON_STRING) mb_puts(&b, args->string);
                    else if (args) mb_json(&b, args);
                    else mb_puts(&b, "{}");
                    mb_puts(&b, "}\n</tool_call>");
                }
            }
            mb_puts(&b, "<|im_end|>\n");
        } else if (strcmp(role, "tool") == 0) {
            mb_puts(&b, "<|im_start|>user\n<tool_response>\n");
            if (content && content->kind == JSON_STRING)
                mb_puts(&b, content->string);
            else
                st = emit_content(&b, content, images, n_images, false, err);
            mb_puts(&b, "\n</tool_response><|im_end|>\n");
        } else {
            mb_puts(&b, "<|im_start|>user\n");
            st = emit_content(&b, content, images, n_images, true, err);
            mb_puts(&b, "<|im_end|>\n");
        }
    }
    if (st == CWICK_OK) {
        bool open = true;
        if (effort_level && *effort_level &&
            (strcasecmp(effort_level, "none") == 0 ||
             strcmp(effort_level, "关") == 0 || strcmp(effort_level, "0") == 0))
            open = false;
        mb_puts(&b, "<|im_start|>assistant\n");
        mb_puts(&b, open ? "\x3cthink\x3e\n" : "\x3cthink\x3e\n\n\x3c/think\x3e\n\n");
        st = cwick_tokenizer_encode(tok, b.p ? b.p : "", ids, n_out, err);
    }
    cwick_json_free(msgs);
    free(b.p);
    if (st != CWICK_OK) {
        mo_prompt_free_images(images ? *images : NULL,
                              n_images ? *n_images : 0);
        if (images) *images = NULL;
        if (n_images) *n_images = 0;
    }
    return st;
}

void mo_prompt_free_images(char **images, size_t n) {
    if (!images) return;
    for (size_t i = 0; i < n; i++) free(images[i]);
    free(images);
}

cwick_status mo_prompt_image_token_id(const cwick_tokenizer *tok,
                                      uint32_t *id_out, cwick_error *err) {
    if (!tok || !id_out) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT, "no tokenizer");
        return CWICK_ERR_ARGUMENT;
    }
    uint32_t *ids = NULL;
    int64_t n = 0;
    cwick_status st = cwick_tokenizer_encode(tok, "<|image_pad|>", &ids, &n, err);
    if (st == CWICK_OK && (!ids || n != 1)) {
        cwick_error_set(err, CWICK_ERR_CONTRACT,
                        "tokenizer does not spell <|image_pad|> as one token");
        st = CWICK_ERR_CONTRACT;
    }
    if (st == CWICK_OK) *id_out = ids[0];
    free(ids);
    return st;
}

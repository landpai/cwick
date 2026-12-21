/* mg_prompt.c — see mg_prompt.h. Pure C. */
#include "mg_prompt.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <time.h>

#include "json.h"
#include "mg.h"
#include "tools.h"
#include "util.h"

typedef struct {
    char *s;
    size_t len, cap;
} mg_str;

static void mg_grow(mg_str *b, size_t extra) {
    if (b->len + extra + 1 <= b->cap) return;
    size_t cap = b->cap ? b->cap : 256;
    while (cap < b->len + extra + 1) cap *= 2;
    char *p = (char *)realloc(b->s, cap);
    if (!p) abort();
    b->s = p;
    b->cap = cap;
}

static void mg_put(mg_str *b, const char *s) {
    if (!s) return;
    size_t n = strlen(s);
    mg_grow(b, n);
    memcpy(b->s + b->len, s, n);
    b->len += n;
    b->s[b->len] = '\0';
}

static void mg_putn(mg_str *b, const char *s, size_t n) {
    mg_grow(b, n);
    memcpy(b->s + b->len, s, n);
    b->len += n;
    b->s[b->len] = '\0';
}

static void mg_putc(mg_str *b, char c) {
    mg_grow(b, 1);
    b->s[b->len++] = c;
    b->s[b->len] = '\0';
}

/* The template neutralises control sequences in caller text so a message
 * cannot introduce structure. */
static void mg_esc(mg_str *b, const char *s) {
    if (!s) return;
    for (const char *p = s; *p; p++) {
        if (p[0] == '<' && p[1] == '|') {
            mg_put(b, "< |");
            p++;
        } else if (strncmp(p, "<image>", 7) == 0) {
            mg_put(b, "< image>");
            p += 6;
        } else if (strncmp(p, "<video>", 7) == 0) {
            mg_put(b, "< video>");
            p += 6;
        } else {
            mg_putc(b, *p);
        }
    }
}

static void mg_esc_header(mg_str *b, const char *s) {
    if (!s) return;
    for (const char *p = s; *p; p++) {
        if (*p == '\r' || *p == '\n') mg_putc(b, ' ');
        else {
            const char one[2] = {*p, 0};
            mg_esc(b, one);
        }
    }
}

static void mg_esc_attr(mg_str *b, const char *s) {
    if (!s) return;
    for (const char *p = s; *p; p++) {
        switch (*p) {
        case '&': mg_put(b, "&amp;"); break;
        case '"': mg_put(b, "&quot;"); break;
        case '\'': mg_put(b, "&#39;"); break;
        case '<': mg_put(b, "&lt;"); break;
        case '>': mg_put(b, "&gt;"); break;
        case '\r': case '\n': mg_putc(b, ' '); break;
        default: mg_putc(b, *p); break;
        }
    }
}

int mg_effort_strength(const char *level) {
    /* The checkpoint was trained on 8/32/256/512 and its template rejects
     * anything else. "off" therefore still renders the smallest trained
     * strength; the engine closes the reasoning record immediately instead
     * (budget 0), which is what thinking off means on this model. */
    if (!level || !*level) return 8;
    if (strcmp(level, "关") == 0 || strcasecmp(level, "none") == 0 ||
        strcasecmp(level, "off") == 0) return 8;
    if (strcmp(level, "低") == 0 || strcasecmp(level, "low") == 0) return 8;
    if (strcmp(level, "中") == 0 || strcasecmp(level, "medium") == 0) return 32;
    if (strcmp(level, "高") == 0 || strcasecmp(level, "high") == 0) return 256;
    if (strcmp(level, "超高") == 0 || strcasecmp(level, "xhigh") == 0) return 512;
    if (strcmp(level, "极致") == 0 || strcasecmp(level, "max") == 0) return 1024;
    return 0;
}

/* ---- media ----------------------------------------------------------- */

static char *mg_image_b64(json_value *part) {
    json_value *v = NULL;
    if (part && part->kind == JSON_STRING) v = part;
    if (!v) {
        json_value *im = cwick_json_get(part, "image_url");
        if (im && im->kind == JSON_STRING) v = im;
        else if (im && im->kind == JSON_OBJECT) {
            json_value *u = cwick_json_get(im, "url");
            if (u && u->kind == JSON_STRING) v = u;
        }
    }
    if (!v) {
        json_value *im = cwick_json_get(part, "image");
        if (im && im->kind == JSON_STRING) v = im;
    }
    if (!v) {
        json_value *src = cwick_json_get(part, "source");
        if (src && src->kind == JSON_OBJECT) {
            json_value *data = cwick_json_get(src, "data");
            if (data && data->kind == JSON_STRING) v = data;
            else {
                json_value *u = cwick_json_get(src, "url");
                if (u && u->kind == JSON_STRING) v = u;
            }
        }
    }
    if (!v) {
        json_value *d = cwick_json_get(part, "data");
        if (!d) d = cwick_json_get(part, "b64_json");
        if (d && d->kind == JSON_STRING) v = d;
    }
    if (v) {
        /* Video payloads may sit under input_video / video_url. */
    } else {
        json_value *vv = cwick_json_get(part, "input_video");
        if (vv && vv->kind == JSON_OBJECT) {
            json_value *d = cwick_json_get(vv, "data");
            if (d && d->kind == JSON_STRING) v = d;
        }
    }
    if (!v && !part) return NULL;
    if (!v) {
        json_value *vv = cwick_json_get(part, "video_url");
        if (vv && vv->kind == JSON_STRING) v = vv;
        else if (vv && vv->kind == JSON_OBJECT) {
            json_value *u = cwick_json_get(vv, "url");
            if (u && u->kind == JSON_STRING) v = u;
        }
    }
    if (!v && !part) return NULL;
    if (!v) {
        json_value *vv = cwick_json_get(part, "video");
        if (vv && vv->kind == JSON_STRING) v = vv;
    }
    if (!v) return NULL;
    const char *s = v->string;
    if (!s) return NULL;
    while (isspace((unsigned char)*s)) s++;
    if (strncmp(s, "data:", 5) == 0) {
        const char *comma = strchr(s + 5, ',');
        if (!comma) return NULL;
        s = comma + 1;
    } else if (strstr(s, "://")) {
        return NULL;   /* remote URLs are refused by the server already */
    }
    return *s ? cwick_strdup(s) : NULL;
}

void mg_prompt_free_media(mg_media_src *media, size_t n) {
    if (!media) return;
    for (size_t i = 0; i < n; i++) free(media[i].b64);
    free(media);
}

static void mg_add_media(mg_media_src **arr, size_t *n, int kind, char *b64) {
    if (!b64) return;
    mg_media_src *p = (mg_media_src *)realloc(*arr, (*n + 1) * sizeof(**arr));
    if (!p) { free(b64); abort(); }
    p[*n].kind = kind;
    p[*n].b64 = b64;
    *n += 1;
    *arr = p;
}

static const char *part_type(json_value *part) {
    const char *ty = cwick_json_str(cwick_json_get(part, "type"));
    return ty ? ty : "";
}

/* Render one message content value (string or array of parts). Media parts
 * emit their placeholder and are appended to the media list in order. */
static void mg_render_content(mg_str *b, json_value *content,
                              mg_media_src **media, size_t *n_media) {
    if (!content) return;
    if (content->kind == JSON_STRING) {
        mg_esc(b, content->string);
        return;
    }
    if (content->kind != JSON_ARRAY) return;
    size_t n = cwick_json_array_len(content);
    for (size_t i = 0; i < n; i++) {
        json_value *part = cwick_json_array_at(content, i);
        if (!part || part->kind != JSON_OBJECT) {
            if (part && part->kind == JSON_STRING) mg_esc(b, part->string);
            continue;
        }
        const char *ty = part_type(part);
        if (strcmp(ty, "image") == 0 || strcmp(ty, "input_image") == 0 ||
            strcmp(ty, "image_url") == 0) {
            mg_add_media(media, n_media, MG_MEDIA_IMAGE, mg_image_b64(part));
            mg_put(b, "<|image|>");
        } else if (strcmp(ty, "video") == 0 || strcmp(ty, "input_video") == 0 ||
                   strcmp(ty, "video_url") == 0) {
            mg_add_media(media, n_media, MG_MEDIA_VIDEO, mg_image_b64(part));
            mg_put(b, "<|video|>");
        } else if (strcmp(ty, "text") == 0 || strcmp(ty, "input_text") == 0 ||
                   strcmp(ty, "output_text") == 0) {
            mg_esc(b, cwick_json_str(cwick_json_get(part, "text")));
        }
    }
}

/* ---- tools ----------------------------------------------------------- */

static void mg_tool_fn_line(mg_str *b, const char *name, json_value *fn) {
    const char *desc = cwick_json_str(cwick_json_get(fn, "description"));
    json_value *params = cwick_json_get(fn, "parameters");
    char *pj = params ? cwick_json_write(params) : NULL;
    char *nj = cwick_json_stringify(name ? name : "");
    char *dj = cwick_json_stringify(desc ? desc : "");
    mg_put(b, "{\"name\": ");
    mg_put(b, nj);
    mg_put(b, ", \"description\": ");
    mg_put(b, dj);
    mg_put(b, ", \"parameters\": ");
    if (!params || (params->kind == JSON_OBJECT && params->count == 0))
        mg_put(b, "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}");
    else if (pj)
        mg_put(b, pj);
    else
        mg_put(b, "{}");
    mg_put(b, "}");
    free(pj);
    free(nj);
    free(dj);
}

static void mg_render_tools(mg_str *b, json_value *tools) {
    mg_put(b,
        "In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
        "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n"
        "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n"
        "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n"
        "...\n</atem:invoke>\n</atem:function_calls>\n\n"
        "String and scalar parameters should be specified as is, while lists and objects should use JSON format. "
        "Note that spaces for string values are not stripped. The output is not expected to be valid XML and is "
        "parsed with regular expressions.\nHere are the functions available in JSONSchema format:\n");
    size_t n = cwick_json_array_len(tools);
    bool first = true;
    mg_put(b, "// Tool metadata");
    for (size_t i = 0; i < n; i++) {
        json_value *tool = cwick_json_array_at(tools, i);
        if (!tool || tool->kind != JSON_OBJECT) continue;
        json_value *fn = cwick_json_get(tool, "function");
        if (!fn) fn = tool;
        const char *name = cwick_json_str(cwick_json_get(fn, "name"));
        if (!name) continue;
        if (first) {
            mg_put(b, "\n{\"name\": \"\", \"description\": \"\"}");
            first = false;
        }
        const char *ns = cwick_json_str(cwick_json_get(tool, "type"));
        (void)ns;
    }
    if (first) mg_put(b, "\n{\"name\": \"\", \"description\": \"\"}");
    mg_put(b, "\n// Function schemas");
    for (size_t i = 0; i < n; i++) {
        json_value *tool = cwick_json_array_at(tools, i);
        if (!tool || tool->kind != JSON_OBJECT) continue;
        json_value *fn = cwick_json_get(tool, "function");
        if (!fn) fn = tool;
        const char *name = cwick_json_str(cwick_json_get(fn, "name"));
        if (!name) continue;
        mg_putc(b, '\n');
        mg_tool_fn_line(b, name, fn);
    }
    mg_put(b,
        "\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each call "
        "as its own message (one tool call per message) in consecutive messages, as shown below:\n"
        "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather "
        "than `example_tool_name_1.example_function_name_1`)\n\n"
        "to=example_tool_name_1.example_function_name_1\n\n"
        "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n"
        "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls>\n\n"
        "to=example_tool_name_2.example_function_name_2\n\n"
        "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n"
        "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\n"
        "that can span\n\"multiple\" lines\n</atem:parameter>\n"
        "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls>\n\n"
        "Tool Use Constraints:\n"
        "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them "
        "across separate messages in the same assistant turn, one per message.");
}

static void mg_render_recipients(mg_str *b, json_value *tools) {
    mg_put(b, "Use the appropriate recipient for each message:\n\n"
              "- \"self\": private reasoning and tool planning.\n"
              "- \"commentary\": user-visible intermediate updates while the assistant will continue working, "
              "including messages sent to the user before or between tool calls.\n");
    if (tools && cwick_json_array_len(tools) > 0) {
        mg_put(b, "- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    }
    mg_put(b, "- \"user\": messages that end the assistant turn, such as a completed response or clarification "
              "question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n"
              "# Valid recipients: \"self\", \"commentary\"");
    if (tools && cwick_json_array_len(tools) > 0) {
        size_t n = cwick_json_array_len(tools);
        for (size_t i = 0; i < n; i++) {
            json_value *tool = cwick_json_array_at(tools, i);
            json_value *fn = tool ? cwick_json_get(tool, "function") : NULL;
            const char *name = fn ? cwick_json_str(cwick_json_get(fn, "name")) : NULL;
            if (!name && tool) name = cwick_json_str(cwick_json_get(tool, "name"));
            if (!name) continue;
            mg_put(b, ", ");
            mg_esc_header(b, name);
        }
    }
    mg_put(b, ", \"user\".");
}

static void mg_render_atem(mg_str *b, json_value *tc) {
    json_value *fn = cwick_json_get(tc, "function");
    const char *name = fn ? cwick_json_str(cwick_json_get(fn, "name"))
                          : cwick_json_str(cwick_json_get(tc, "name"));
    json_value *args = fn ? cwick_json_get(fn, "arguments")
                          : cwick_json_get(tc, "arguments");
    json_value *obj = cwick_json_args_object(args);
    mg_put(b, "<atem:function_calls>\n<atem:invoke name=\"");
    mg_esc_attr(b, name ? name : "");
    mg_put(b, "\">\n");
    if (obj && obj->kind == JSON_OBJECT) {
        for (size_t i = 0; i < obj->count; i++) {
            json_value *v = obj->members[i].value;
            mg_put(b, "<atem:parameter name=\"");
            mg_esc_attr(b, obj->members[i].key);
            mg_put(b, "\">");
            if (v && v->kind == JSON_STRING) {
                mg_esc(b, v->string);
            } else if (v && (v->kind == JSON_NUMBER || v->kind == JSON_BOOL)) {
                char *j = cwick_json_write(v);
                mg_put(b, j);
                free(j);
            } else {
                char *j = v ? cwick_json_write(v) : NULL;
                mg_put(b, j ? j : "null");
                free(j);
            }
            mg_put(b, "</atem:parameter>\n");
        }
    }
    mg_put(b, "</atem:invoke>\n</atem:function_calls>");
    if (obj && obj != args) cwick_json_free(obj);
}

/* ---- encode ---------------------------------------------------------- */

cwick_status mg_prompt_encode(const cwick_tokenizer *tok,
                              const char *messages_json,
                              const char *tools_json,
                              const char *effort_level,
                              mg_media_src **media, size_t *n_media,
                              uint32_t **ids, int64_t *n_out,
                              cwick_error *err) {
    if (media) *media = NULL;
    if (n_media) *n_media = 0;
    if (ids) *ids = NULL;
    if (n_out) *n_out = 0;
    if (!tok || !messages_json) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT, "muse: no messages");
        return CWICK_ERR_ARGUMENT;
    }
    cwick_error e;
    cwick_error_clear(&e);
    json_value *msgs = cwick_json_parse(messages_json, strlen(messages_json), &e);
    if (!msgs || msgs->kind != JSON_ARRAY) {
        cwick_json_free(msgs);
        cwick_error_set(err, CWICK_ERR_PARSE, "muse: messages is not an array");
        return CWICK_ERR_PARSE;
    }
    json_value *tools = NULL;
    if (tools_json && *tools_json) {
        tools = cwick_json_parse(tools_json, strlen(tools_json), &e);
        if (tools && cwick_json_get(tools, "tools"))
            tools = cwick_json_get(tools, "tools");
        else if (tools && tools->kind != JSON_ARRAY) {
            cwick_json_free(tools);
            tools = NULL;
        }
    }
    mg_media_src *mlist = NULL;
    size_t nmlist = 0;
    mg_str b = {0};
    mg_grow(&b, 1024);
    b.s[0] = '\0';

    mg_put(&b, "<|begin_of_text|>");
    /* system block */
    size_t nmsg = cwick_json_array_len(msgs);
    size_t first = 0;
    json_value *m0 = nmsg ? cwick_json_array_at(msgs, 0) : NULL;
    const char *r0 = m0 ? cwick_json_str(cwick_json_get(m0, "role")) : NULL;
    mg_str instr = {0};
    if (r0 && (strcmp(r0, "system") == 0 || strcmp(r0, "developer") == 0)) {
        mg_render_content(&instr, cwick_json_get(m0, "content"), &mlist, &nmlist);
        first = 1;
    }
    int strength = mg_effort_strength(effort_level);
    mg_put(&b, "<|start|>system<|message|>");
    mg_put(&b, "You are an open source large language model trained by Meta Superintelligence Labs");
    mg_put(&b, "\n\nKnowledge cutoff: 2026-02-28.");
    {
        char date[64];
        time_t now = time(NULL);
        struct tm tmv;
        localtime_r(&now, &tmv);
        strftime(date, sizeof(date), "%Y-%m-%d", &tmv);
        mg_put(&b, "\n\nCurrent date: ");
        mg_put(&b, date);
        mg_put(&b, ".");
    }
    if (instr.len) {
        mg_put(&b, "\n\n");
        mg_put(&b, instr.s);
    }
    if (tools) {
        mg_put(&b, "\n\n");
        mg_render_tools(&b, tools);
    }
    {
        char line[64];
        snprintf(line, sizeof(line), "Reasoning strength: %d.", strength);
        bool already = false;
        if (instr.len) {
            for (const char *p = instr.s; *p; p++) {
                if (strncasecmp(p, "reasoning strength:", 19) == 0) {
                    already = true;
                    break;
                }
            }
        }
        if (!already) {
            mg_put(&b, "\n\n");
            mg_put(&b, line);
        }
    }
    mg_put(&b, "\n\n");
    mg_render_recipients(&b, tools);
    mg_put(&b, "<|eot|>");
    free(instr.s);

    size_t nmsgs = cwick_json_array_len(msgs);
    for (size_t i = first; i < nmsgs; i++) {
        json_value *m = cwick_json_array_at(msgs, i);
        if (!m || m->kind != JSON_OBJECT) continue;
        const char *role = cwick_json_str(cwick_json_get(m, "role"));
        if (!role) continue;
        if (strcmp(role, "tool") == 0) {
            const char *name = cwick_json_str(cwick_json_get(m, "name"));
            const char *id = cwick_json_str(cwick_json_get(m, "tool_call_id"));
            if (!name) {
                /* match the id against a preceding assistant tool_calls entry */
                for (size_t k = i; k-- > 0;) {
                    json_value *pm = cwick_json_array_at(msgs, k);
                    json_value *tcs = pm ? cwick_json_get(pm, "tool_calls") : NULL;
                    size_t ntc = cwick_json_array_len(tcs);
                    for (size_t t = 0; t < ntc && !name; t++) {
                        json_value *tc = cwick_json_array_at(tcs, t);
                        const char *tid = cwick_json_str(cwick_json_get(tc, "id"));
                        if (id && tid && strcmp(id, tid) == 0) {
                            json_value *fn = cwick_json_get(tc, "function");
                            name = fn ? cwick_json_str(cwick_json_get(fn, "name")) : NULL;
                        }
                    }
                    if (name) break;
                }
            }
            mg_put(&b, "<|start|>tool ");
            mg_esc_header(&b, name ? name : "tool");
            mg_put(&b, "<|message|><tool_output name=\"");
            mg_esc_attr(&b, name ? name : "tool");
            mg_put(&b, "\">\n");
            mg_render_content(&b, cwick_json_get(m, "content"), &mlist, &nmlist);
            mg_put(&b, "\n</tool_output><|eot|>");
        } else if (strcmp(role, "assistant") == 0) {
            const char *reason = cwick_json_str(cwick_json_get(m, "reasoning_content"));
            if (!reason) reason = cwick_json_str(cwick_json_get(m, "reasoning"));
            if (reason && *reason) {
                mg_put(&b, "<|start|>assistant to=self<|message|>");
                mg_esc(&b, reason);
                mg_put(&b, "<|eom|>");
            }
            json_value *tcs = cwick_json_get(m, "tool_calls");
            size_t ntc = cwick_json_array_len(tcs);
            mg_str body = {0};
            mg_render_content(&body, cwick_json_get(m, "content"), &mlist, &nmlist);
            if (ntc > 0) {
                if (body.len) {
                    mg_put(&b, "<|start|>assistant to=commentary<|message|>");
                    mg_putn(&b, body.s, body.len);
                    mg_put(&b, "<|eom|>");
                }
                for (size_t t = 0; t < ntc; t++) {
                    json_value *tc = cwick_json_array_at(tcs, t);
                    json_value *fn = cwick_json_get(tc, "function");
                    const char *name = fn ? cwick_json_str(cwick_json_get(fn, "name")) : NULL;
                    mg_put(&b, "<|start|>assistant to=");
                    mg_esc_header(&b, name ? name : "");
                    mg_put(&b, "<|message|>");
                    mg_render_atem(&b, tc);
                    mg_put(&b, t + 1 == ntc ? "<|eot|>" : "<|eom|>");
                }
            } else if (body.len || !(reason && *reason)) {
                mg_put(&b, "<|start|>assistant to=user<|message|>");
                mg_putn(&b, body.s, body.len);
                mg_put(&b, "<|eot|>");
            }
            free(body.s);
        } else {
            mg_put(&b, "<|start|>");
            mg_put(&b, role);
            mg_put(&b, "<|message|>");
            mg_render_content(&b, cwick_json_get(m, "content"), &mlist, &nmlist);
            mg_put(&b, "<|eot|>");
        }
    }
    /* The reference generation prompt stops at the bare assistant header;
     * the model writes its own `to=...` record. */ 
    mg_put(&b, "<|start|>assistant");

    cwick_status st = cwick_tokenizer_encode(tok, b.s, ids, n_out, err);
    free(b.s);
    cwick_json_free(msgs);
    if (tools) cwick_json_free(tools);
    if (st != CWICK_OK) {
        mg_prompt_free_media(mlist, nmlist);
        return st;
    }
    if (media) *media = mlist;
    else mg_prompt_free_media(mlist, nmlist);
    if (n_media) *n_media = media ? nmlist : 0;
    return CWICK_OK;
}

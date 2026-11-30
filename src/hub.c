/* hub.c — a local model library with a resumable background downloader.
 *
 * The rules that matter here, in the order they tend to be broken:
 *
 *   1. Every partial file is `<target>.incomplete`. Nothing else marks an
 *      unfinished download, so a crash, a pause and a Ctrl+C are the same
 *      state. The next run reads that file's size and asks for the rest.
 *   2. A file is only renamed into place when its size matches the listing.
 *      A model directory therefore never looks complete while it is not.
 *   3. All sizes are 64-bit. Shards of tens of GiB and repositories of a few
 *      hundred GiB are the expected input; `size_t` and `long` would both be
 *      wrong somewhere on this machine's usual checkpoints.
 *   4. The download thread never holds the state lock across a network call.
 *      A UI poll must not wait on a slow CDN.
 */
#include "hub.h"

#include "cwick.h"
#include "h3.h"
#include "h3v.h"
#include "json.h"
#include "log.h"
#include "models.h"
#include "music.h"
#include "util.h"

#include <curl/curl.h>
#include <dirent.h>
#include <errno.h>
#include <pthread.h>
#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#define HUB_MAX_JOBS   8
#define HUB_MAX_FILES  2048
#define HUB_PATH_MAX   CWICK_HUB_PATH_MAX
#define HUB_DEFAULT_ENDPOINT "https://hf-mirror.com"
#define HUB_DEFAULT_RETRIES 5
/* Upper bound on one backoff, and the tick used to make it interruptible.
 * A 30 s ceiling keeps a long outage from looking like a hung job, while a
 * 100 ms tick means pause/cancel never waits on a whole sleep interval. */
#define HUB_RETRY_CAP_S   30
#define HUB_RETRY_TICK_US 100000

typedef struct { char *p; size_t len, cap; } hbuf;

static bool hb_reserve(hbuf *b, size_t extra) {
    if (b->len + extra + 1 <= b->cap) return true;
    size_t want = b->cap ? b->cap : 256;
    while (want < b->len + extra + 1) want *= 2;
    char *p = (char *)realloc(b->p, want);
    if (!p) return false;
    b->p = p;
    b->cap = want;
    return true;
}
static void hb_putn(hbuf *b, const char *s, size_t n) {
    if (!hb_reserve(b, n)) return;
    memcpy(b->p + b->len, s, n);
    b->len += n;
    b->p[b->len] = '\0';
}
static void hb_puts(hbuf *b, const char *s) { hb_putn(b, s, strlen(s)); }
static void hb_putf(hbuf *b, const char *fmt, ...)
    __attribute__((format(printf, 2, 3)));
static void hb_putf(hbuf *b, const char *fmt, ...) {
    va_list ap, ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int n = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (n > 0 && hb_reserve(b, (size_t)n)) {
        vsnprintf(b->p + b->len, (size_t)n + 1, fmt, ap2);
        b->len += (size_t)n;
    }
    va_end(ap2);
}
static char *hb_take(hbuf *b) {
    if (!b->p) {
        b->p = (char *)malloc(1);
        if (b->p) b->p[0] = '\0';
    }
    return b->p;
}

/* Quote a C string for JSON. Escaping control bytes matters: a model id or a
 * file name comes from a remote listing and lands inside an HTML page later. */
static void hb_json_str(hbuf *b, const char *s) {
    hb_puts(b, "\"");
    for (const unsigned char *p = (const unsigned char *)(s ? s : ""); *p; p++) {
        switch (*p) {
        case '"':  hb_puts(b, "\\\""); break;
        case '\\': hb_puts(b, "\\\\"); break;
        case '\n': hb_puts(b, "\\n");  break;
        case '\r': hb_puts(b, "\\r");  break;
        case '\t': hb_puts(b, "\\t");  break;
        default:
            if (*p < 0x20) hb_putf(b, "\\u%04x", (unsigned)*p);
            else hb_putn(b, (const char *)p, 1);
        }
    }
    hb_puts(b, "\"");
}

static void url_encode(hbuf *b, const char *s, bool keep_slash) {
    static const char hex[] = "0123456789ABCDEF";
    for (const unsigned char *p = (const unsigned char *)(s ? s : ""); *p; p++) {
        unsigned char c = *p;
        if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
            (c >= '0' && c <= '9') || c == '-' || c == '_' ||
            c == '.' || c == '~' || (keep_slash && c == '/')) {
            hb_putn(b, (const char *)p, 1);
        } else {
            char e[3] = { '%', hex[c >> 4], hex[c & 15] };
            hb_putn(b, e, 3);
        }
    }
}

/* A repository id is a path component source. Accept only the characters a
 * catalog id can have, and never a dot-dot segment: the downloader writes
 * under ./models and uses these names verbatim. */
static bool repo_safe(const char *repo) {
    if (!repo || !*repo || strlen(repo) > 200) return false;
    if (strstr(repo, "..") || strchr(repo, '\\') || repo[0] == '/') return false;
    for (const char *p = repo; *p; p++) {
        unsigned char c = (unsigned char)*p;
        if (!((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
              (c >= '0' && c <= '9') || c == '/' || c == '-' ||
              c == '_' || c == '.')) return false;
    }
    return strchr(repo, '/') != NULL;
}

static bool file_path_safe(const char *p) {
    if (!p || !*p || p[0] == '/' || strstr(p, "..")) return false;
    return true;
}

typedef struct {
    char path[HUB_PATH_MAX];
    int64_t size;
} hub_file;

typedef enum {
    JOB_QUEUED = 0, JOB_LISTING, JOB_RUNNING, JOB_PAUSED,
    JOB_DONE, JOB_ERROR, JOB_CANCELED
} job_state;

static const char *job_state_name(job_state s) {
    switch (s) {
    case JOB_QUEUED:   return "queued";
    case JOB_LISTING:  return "listing";
    case JOB_RUNNING:  return "running";
    case JOB_PAUSED:   return "paused";
    case JOB_DONE:     return "done";
    case JOB_ERROR:    return "error";
    case JOB_CANCELED: return "canceled";
    }
    return "unknown";
}

typedef struct {
    cwick_hub *owner;
    char id[16];
    char repo[256];
    char dir[HUB_PATH_MAX];
    char current[256];
    char error[256];
    job_state state;
    hub_file *files;
    int nfiles, filecap;
    int64_t total_bytes, done_bytes, partial_bytes;
    int files_done;
    double speed_bps;
    int64_t eta_s;
    time_t started, updated;
    /* Automatic retry of a failed transfer. `attempts` counts failures already
     * seen for the current file (0 = none); `retry_at` is the monotonic deadline
     * of an in-flight backoff, or 0 when a transfer is active. Both are read by
     * the UI on every poll. */
    int attempts;
    int max_attempts;
    int64_t retry_at_ms;
    bool cancel_req, pause_req;
    bool thread_running;
    pthread_t thread;
} hub_job;

struct cwick_hub {
    pthread_mutex_t mtx;
    char root[HUB_PATH_MAX];
    char endpoint[256];
    hub_job jobs[HUB_MAX_JOBS];
    int njobs;
    uint32_t next_id;
    int max_attempts;          /* CWICK_HUB_RETRIES, default HUB_DEFAULT_RETRIES */
    bool stopping;
    bool curl_ready;
};

static int64_t hub_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

/* ------------------------------------------------------------------ */
/* one HTTP GET                                                        */
/* ------------------------------------------------------------------ */
static size_t http_sink(char *ptr, size_t size, size_t nmemb, void *userdata) {
    size_t n = size * nmemb;
    hb_putn((hbuf *)userdata, ptr, n);
    return n;
}

static long hub_http_get(cwick_hub *h, const char *url, hbuf *out,
                         char *err, size_t errcap) {
    CURL *c = curl_easy_init();
    if (!c) {
        snprintf(err, errcap, "cannot create an HTTP handle");
        return 0;
    }
    curl_easy_setopt(c, CURLOPT_URL, url);
    curl_easy_setopt(c, CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(c, CURLOPT_MAXREDIRS, 8L);
    curl_easy_setopt(c, CURLOPT_USERAGENT, "cwick/1.0 (+local model library)");
    curl_easy_setopt(c, CURLOPT_WRITEFUNCTION, http_sink);
    curl_easy_setopt(c, CURLOPT_WRITEDATA, out);
    curl_easy_setopt(c, CURLOPT_ACCEPT_ENCODING, "");
    curl_easy_setopt(c, CURLOPT_NOSIGNAL, 1L);       /* required in a thread */
    curl_easy_setopt(c, CURLOPT_CONNECTTIMEOUT, 12L);
    curl_easy_setopt(c, CURLOPT_TIMEOUT, 120L);
    curl_easy_setopt(c, CURLOPT_SSL_VERIFYPEER, 1L);
    char errbuf[CURL_ERROR_SIZE];
    errbuf[0] = '\0';
    curl_easy_setopt(c, CURLOPT_ERRORBUFFER, errbuf);

    CURLcode rc = curl_easy_perform(c);
    long code = 0;
    curl_easy_getinfo(c, CURLINFO_RESPONSE_CODE, &code);
    if (rc != CURLE_OK) {
        snprintf(err, errcap, "%s", errbuf[0] ? errbuf : curl_easy_strerror(rc));
        if (!code) code = -1;
    }
    curl_easy_cleanup(c);
    (void)h;
    return code;
}

/* ------------------------------------------------------------------ */
/* search                                                             */
/* ------------------------------------------------------------------ */
static void tag_list(hbuf *b, json_value *tags) {
    hb_puts(b, "[");
    size_t n = cwick_json_array_len(tags);
    if (n > 6) n = 6;
    for (size_t i = 0; i < n; i++) {
        const char *t = cwick_json_str(cwick_json_array_at(tags, i));
        if (!t || !*t) continue;
        if (i) hb_puts(b, ",");
        hb_json_str(b, t);
    }
    hb_puts(b, "]");
}

char *cwick_hub_search(cwick_hub *h, const char *query, int limit,
                       char *err, size_t errcap) {
    if (!h) { snprintf(err, errcap, "model library is not initialised"); return NULL; }
    if (limit < 1) limit = 12;
    if (limit > 50) limit = 50;

    hbuf url = {0}, enc = {0}, out = {0};
    hb_puts(&url, h->endpoint);
    hb_puts(&url, "/api/models?search=");
    url_encode(&enc, query ? query : "", false);
    hb_puts(&url, enc.p ? enc.p : "");
    hb_putf(&url, "&limit=%d&full=false", limit);
    free(enc.p);

    hbuf body = {0};
    char why[256] = "";
    long code = hub_http_get(h, url.p, &body, why, sizeof(why));
    free(url.p);

    hb_puts(&out, "{\"endpoint\":");
    hb_json_str(&out, h->endpoint);
    hb_puts(&out, ",\"query\":");
    hb_json_str(&out, query ? query : "");
    hb_puts(&out, ",\"models\":[");

    int count = 0;
    if (code == 200 && body.p) {
        cwick_error je;
        cwick_error_clear(&je);
        json_value *arr = cwick_json_parse(body.p, body.len, &je);
        size_t n = cwick_json_array_len(arr);
        for (size_t i = 0; i < n && count < limit; i++) {
            json_value *m = cwick_json_array_at(arr, i);
            if (!m || m->kind != JSON_OBJECT) continue;
            const char *id = cwick_json_str(cwick_json_get(m, "id"));
            if (!id || !*id) continue;
            if (count++) hb_puts(&out, ",");
            hb_puts(&out, "{\"id\":");       hb_json_str(&out, id);
            hb_puts(&out, ",\"downloads\":");
            hb_putf(&out, "%lld", (long long)cwick_json_int(cwick_json_get(m, "downloads"), 0));
            hb_puts(&out, ",\"likes\":");
            hb_putf(&out, "%lld", (long long)cwick_json_int(cwick_json_get(m, "likes"), 0));
            const char *pt = cwick_json_str(cwick_json_get(m, "pipeline_tag"));
            hb_puts(&out, ",\"pipeline_tag\":");
            hb_json_str(&out, pt ? pt : "");
            const char *lm = cwick_json_str(cwick_json_get(m, "lastModified"));
            if (!lm) lm = cwick_json_str(cwick_json_get(m, "updatedAt"));
            hb_puts(&out, ",\"last_modified\":");
            hb_json_str(&out, lm ? lm : "");
            hb_putf(&out, ",\"private\":%s,\"gated\":%s,\"tags\":",
                    cwick_json_bool(cwick_json_get(m, "private"), false) ? "true" : "false",
                    cwick_json_bool(cwick_json_get(m, "gated"), false) ? "true" : "false");
            tag_list(&out, cwick_json_get(m, "tags"));
            hb_puts(&out, "}");
        }
        cwick_json_free(arr);
    } else if (code != 200 && !why[0]) {
        snprintf(why, sizeof(why), "catalog returned HTTP %ld", code);
    } else if (code < 0 && !why[0]) {
        snprintf(why, sizeof(why), "catalog request failed");
    }
    free(body.p);
    hb_putf(&out, "],\"count\":%d,\"error\":", count);
    hb_json_str(&out, why[0] ? why : "");
    hb_puts(&out, "}");
    return hb_take(&out);
}

/* ------------------------------------------------------------------ */
/* local library                                                      */
/* ------------------------------------------------------------------ */

/* The image checkpoint is a pipeline directory, not a text checkpoint: it
 * has model_index.json instead of config.json. Reading the manifest is the
 * only reliable way to tell an image pipeline from an ordinary half-empty
 * owner directory, and it keeps the library from calling finished weights
 * "not downloaded" just because their layout is different. */
static bool h3_pipeline_manifest(const char *dir) {
    char path[HUB_PATH_MAX];
    if (snprintf(path, sizeof(path), "%s/model_index.json", dir) >=
        (int)sizeof(path)) return false;
    char *text = NULL;
    size_t n = 0;
    if (cwick_read_file(path, &text, &n) != 0 || !text || !n) {
        free(text);
        return false;
    }
    cwick_error err;
    cwick_error_clear(&err);
    json_value *j = cwick_json_parse(text, n, &err);
    free(text);
    if (!j) return false;
    const char *cls = cwick_json_str(cwick_json_get(j, "_class_name"));
    json_value *h3 = cwick_json_get(j, "_minimax_h3");
    const char *part = NULL;
    if (h3 && h3->kind == JSON_OBJECT)
        part = cwick_json_str(cwick_json_get(h3, "partition"));
    bool ok = (cls && strcmp(cls, "MiniMaxH3ImagePipeline") == 0) ||
              (part && strcmp(part, "image") == 0);
    cwick_json_free(j);
    return ok;
}

/* Manifest alone is not enough: a download that has only written the small
 * index file must still be reported as unfinished. The four submodule
 * directories and the fused-head shard are what the image loader actually
 * opens. */
static bool h3_pipeline_complete(const char *dir) {
    if (!h3_pipeline_manifest(dir)) return false;
    static const char *const subs[] = {
        "transformer", "vae", "text_encoder", "tokenizer"
    };
    for (size_t i = 0; i < sizeof(subs) / sizeof(subs[0]); i++) {
        char p[HUB_PATH_MAX];
        if (snprintf(p, sizeof(p), "%s/%s", dir, subs[i]) >= (int)sizeof(p) ||
            !cwick_dir_exists(p)) return false;
    }
    char p[HUB_PATH_MAX];
    if (snprintf(p, sizeof(p), "%s/pdd_fused_heads.safetensors", dir) >=
        (int)sizeof(p)) return false;
    return cwick_file_exists(p);
}

/* The video checkpoint (MiniMax-H3 FL2VA/Ref2VA) is a pipeline directory too.
 * The modular download carries a top-level model_index.json whose class is
 * MiniMaxH3ModularPipeline; a single-variant or flattened copy carries
 * MiniMaxH3Pipeline with a fl2va/ref2va partition marker. Recognising it keeps
 * the library from filing finished video weights as an unsupported text model. */
static bool h3v_pipeline_manifest(const char *dir) {
    char path[HUB_PATH_MAX];
    if (snprintf(path, sizeof(path), "%s/model_index.json", dir) >=
        (int)sizeof(path)) return false;
    char *text = NULL;
    size_t n = 0;
    if (cwick_read_file(path, &text, &n) != 0 || !text || !n) {
        free(text);
        return false;
    }
    cwick_error err;
    cwick_error_clear(&err);
    json_value *j = cwick_json_parse(text, n, &err);
    free(text);
    if (!j) return false;
    const char *cls = cwick_json_str(cwick_json_get(j, "_class_name"));
    json_value *h3 = cwick_json_get(j, "_minimax_h3");
    const char *part = NULL;
    if (h3 && h3->kind == JSON_OBJECT)
        part = cwick_json_str(cwick_json_get(h3, "partition"));
    bool ok = (cls && (strcmp(cls, "MiniMaxH3ModularPipeline") == 0 ||
                       strcmp(cls, "MiniMaxH3Pipeline") == 0)) ||
              (part && (strcmp(part, "fl2va") == 0 ||
                        strcmp(part, "ref2va") == 0));
    cwick_json_free(j);
    return ok;
}

/* Completeness mirrors h3v_model_open: a FL2VA/Ref2VA subdir (or the flattened
 * root) must hold transformer, text_encoder, tokenizer and both VAEs. */
static bool h3v_pipeline_complete(const char *dir) {
    if (!h3v_pipeline_manifest(dir)) return false;
    char base[HUB_PATH_MAX], sub[HUB_PATH_MAX], p[HUB_PATH_MAX];
    if (snprintf(sub, sizeof(sub), "%s/FL2VA", dir) < (int)sizeof(sub) &&
        cwick_dir_exists(sub))
        snprintf(base, sizeof(base), "%s", sub);
    else if (snprintf(sub, sizeof(sub), "%s/Ref2VA", dir) < (int)sizeof(sub) &&
             cwick_dir_exists(sub))
        snprintf(base, sizeof(base), "%s", sub);
    else
        snprintf(base, sizeof(base), "%s", dir);
    static const char *const subs[] = {
        "transformer", "text_encoder", "tokenizer"
    };
    for (size_t i = 0; i < sizeof(subs) / sizeof(subs[0]); i++) {
        if (snprintf(p, sizeof(p), "%s/%s", base, subs[i]) >= (int)sizeof(p) ||
            !cwick_dir_exists(p)) return false;
    }
    bool vae =
        (snprintf(p, sizeof(p), "%s/video_vae", base) < (int)sizeof(p) &&
         cwick_dir_exists(p)) ||
        (snprintf(p, sizeof(p), "%s/vae", base) < (int)sizeof(p) &&
         cwick_dir_exists(p)) ||
        (snprintf(p, sizeof(p), "%s/vae", dir) < (int)sizeof(p) &&
         cwick_dir_exists(p));
    bool avae =
        (snprintf(p, sizeof(p), "%s/audio_vae", base) < (int)sizeof(p) &&
         cwick_dir_exists(p)) ||
        (snprintf(p, sizeof(p), "%s/audio_vae", dir) < (int)sizeof(p) &&
         cwick_dir_exists(p));
    return vae && avae;
}

/* A checkpoint does not need a config.json to be completely downloaded:
 * SVC and audio pipelines ship plain .pt / .ckpt payloads with no text-model
 * config. The .incomplete rule above still guarantees that every regular
 * file present finished downloading, so a recognised weight payload is
 * enough to call the directory "downloaded". Whether cwick can actually
 * load it is a separate question, reported by `supported`. */
static bool dir_has_model_weights(const char *dir, int depth) {
    if (depth > 4) return false;
    static const char *const ext[] = {
        ".safetensors", ".bin", ".pt", ".ckpt", ".pth", ".gguf", ".onnx", ".npz"
    };
    DIR *d = opendir(dir);
    if (!d) return false;
    bool found = false;
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0)
            continue;
        char p[HUB_PATH_MAX];
        if (snprintf(p, sizeof(p), "%s/%s", dir, de->d_name) >= (int)sizeof(p))
            continue;
        struct stat st;
        if (stat(p, &st) != 0) continue;
        if (S_ISDIR(st.st_mode)) {
            if (dir_has_model_weights(p, depth + 1)) { found = true; break; }
            continue;
        }
        if (!S_ISREG(st.st_mode)) continue;
        size_t n = strlen(de->d_name);
        if (n >= 11 && strcmp(de->d_name + n - 11, ".incomplete") == 0)
            continue;
        for (size_t i = 0; i < sizeof(ext) / sizeof(ext[0]); i++) {
            size_t m = strlen(ext[i]);
            if (n >= m && strcmp(de->d_name + n - m, ext[i]) == 0) {
                found = true;
                break;
            }
        }
        if (found) break;
    }
    closedir(d);
    return found;
}

static bool checkpoint_ready(const char *dir, int files, int partials) {
    if (partials > 0 || files == 0) return false;
    char cfg[HUB_PATH_MAX];
    if (cwick_model_music_complete(dir)) return true;
    if (snprintf(cfg, sizeof(cfg), "%s/config.json", dir) < (int)sizeof(cfg) &&
        cwick_file_exists(cfg)) return true;
    if (h3_pipeline_complete(dir)) return true;
    if (h3v_pipeline_complete(dir)) return true;
    return dir_has_model_weights(dir, 0);
}

static void dir_stats(const char *dir, int64_t *bytes, int *files,
                      int64_t *partial_bytes, int *partials, int depth) {
    DIR *d = opendir(dir);
    if (!d || depth > 4) { if (d) closedir(d); return; }
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0)
            continue;
        /* Our own bookkeeping file is not part of the checkpoint; a repository
         * file such as .gitattributes is, and counting it keeps the displayed
         * file count equal to the remote listing. */
        if (strcmp(de->d_name, ".cwick-repo") == 0) continue;
        char p[HUB_PATH_MAX];
        if (snprintf(p, sizeof(p), "%s/%s", dir, de->d_name) >= (int)sizeof(p))
            continue;
        struct stat st;
        if (stat(p, &st) != 0) continue;
        if (S_ISDIR(st.st_mode)) {
            dir_stats(p, bytes, files, partial_bytes, partials, depth + 1);
        } else if (S_ISREG(st.st_mode)) {
            size_t n = strlen(de->d_name);
            if (n >= 11 && strcmp(de->d_name + n - 11, ".incomplete") == 0) {
                (*partials)++;
                *partial_bytes += (int64_t)st.st_size;
            } else {
                (*files)++;
                *bytes += (int64_t)st.st_size;
            }
        }
    }
    closedir(d);
}

static bool model_config_type_is(const char *dir, const char *want) {
    char path[HUB_PATH_MAX];
    if (snprintf(path, sizeof(path), "%s/config.json", dir) >= (int)sizeof(path))
        return false;
    char *text = NULL;
    size_t n = 0;
    if (cwick_read_file(path, &text, &n) != 0 || !text) return false;
    cwick_error err;
    cwick_error_clear(&err);
    json_value *j = cwick_json_parse(text, n, &err);
    free(text);
    const char *mt = j ? cwick_json_str(cwick_json_get(j, "model_type")) : NULL;
    bool ok = mt && strcmp(mt, want) == 0;
    cwick_json_free(j);
    return ok;
}

static void append_local_one(hbuf *out, const char *dir, const char *name,
                            const char *repo, bool *first) {
    int64_t bytes = 0, partial_bytes = 0;
    int files = 0, partials = 0;
    dir_stats(dir, &bytes, &files, &partial_bytes, &partials, 0);

    char cfg[HUB_PATH_MAX];
    snprintf(cfg, sizeof(cfg), "%s/config.json", dir);
    bool has_config = cwick_file_exists(cfg);
    bool image = !has_config && h3_pipeline_manifest(dir);
    bool video = !has_config && !image && h3v_pipeline_manifest(dir);
    bool music = !image && !video && cwick_model_music_manifest(dir);
    bool complete = music ? cwick_model_music_complete(dir)
                          : checkpoint_ready(dir, files, partials);
    /* "Downloaded" and "loadable" are different facts: the library happily
     * fetches any repository, but only architectures with kernels can become
     * resident. Say so in the inventory instead of leaving the switch button
     * to discover it after the old checkpoint has been released. */
    char why[192] = "";
    bool supported = false;
    if (has_config) supported = cwick_model_root_supported(dir, why, sizeof(why));
    else if (image || video || music) supported = true;
    else snprintf(why, sizeof(why),
                  "weights-only checkpoint (no config.json); "
                  "not a cwick-loadable architecture");

    if (!*first) hb_puts(out, ",");
    *first = false;
    hb_puts(out, "{\"id\":");            hb_json_str(out, name);
    hb_puts(out, ",\"repo\":");          hb_json_str(out, repo);
    hb_puts(out, ",\"path\":");          hb_json_str(out, dir);
    hb_putf(out, ",\"bytes\":%lld,\"files\":%d,\"partial_bytes\":%lld,"
                 "\"partial_files\":%d,\"complete\":%s,\"resumable\":%s,"
                 "\"supported\":%s,\"kind\":",
            (long long)bytes, files, (long long)partial_bytes, partials,
            complete ? "true" : "false", partials > 0 ? "true" : "false",
            supported ? "true" : "false");
    hb_json_str(out, image ? "image" : video ? "video" : music ? "music" : "text");
    if (image) {
        hb_puts(out, ",\"served_id\":");
        hb_json_str(out, H3_SERVED_ID);
    } else if (video) {
        hb_puts(out, ",\"served_id\":");
        hb_json_str(out, H3V_SERVED_ID);
    } else if (music) {
        hb_puts(out, ",\"served_id\":");
        hb_json_str(out, model_config_type_is(dir, "yue2") ? MUSIC_YUE2_ID : MUSIC_SERVED_ID);
        if (model_config_type_is(dir, "yue2")) {
            const char *vae = getenv("CWICK_YUE2_VAE");
            char sibling[HUB_PATH_MAX];
            if (!vae || !*vae) {
                snprintf(sibling, sizeof(sibling), "%s", dir);
                char *slash = strrchr(sibling, '/');
                if (slash && slash != sibling) {
                    *slash = '\0';
                    size_t used = strlen(sibling);
                    if (snprintf(sibling + used, sizeof(sibling) - used,
                                 "/YuE2-Vae") < (int)(sizeof(sibling) - used))
                        vae = sibling;
                }
            }
            hb_puts(out, ",\"vae_dir\":");
            hb_json_str(out, vae ? vae : "");
        }
    }
    if (!supported) {
        hb_puts(out, ",\"unsupported_reason\":");
        hb_json_str(out, why);
    }
    hb_puts(out, "}");
}

/* A diffusers pipeline carries a top-level model_index.json. Its class need
 * not be one this build has kernels for: recognising the manifest as a
 * checkpoint keeps the directory in the inventory, while `supported` there
 * still says whether cwick can actually load it. A half-downloaded pipeline
 * has the index but no weight payload, so it is listed as incomplete instead
 * of disappearing. */
static bool pipeline_manifest(const char *dir) {
    char p[HUB_PATH_MAX];
    if (snprintf(p, sizeof(p), "%s/model_index.json", dir) >= (int)sizeof(p))
        return false;
    return cwick_file_exists(p);
}

/* A directory that is itself a checkpoint has config.json or a pipeline
 * manifest; one that is still downloading only has the .cwick-repo marker.
 * Anything else at the first level is an owner container, and its children
 * are the checkpoints. */
static bool looks_like_checkpoint(const char *dir) {
    if (model_config_type_is(dir, "yue2_vae")) return false;
    char p[HUB_PATH_MAX];
    snprintf(p, sizeof(p), "%s/config.json", dir);
    if (cwick_file_exists(p)) return true;
    if (h3_pipeline_manifest(dir)) return true;
    if (cwick_model_music_manifest(dir)) return true;
    if (pipeline_manifest(dir)) return true;
    snprintf(p, sizeof(p), "%s/.cwick-repo", dir);
    return cwick_file_exists(p) ? true : false;
}

static void emit_dir(hbuf *out, const char *dir, const char *name,
                     const char *fallback_repo, bool *first) {
    char marker[HUB_PATH_MAX], *text = NULL;
    size_t n = 0;
    char repo[256];
    snprintf(repo, sizeof(repo), "%s", fallback_repo);
    snprintf(marker, sizeof(marker), "%s/.cwick-repo", dir);
    if (cwick_read_file(marker, &text, &n) == 0 && text && n) {
        size_t k = 0;
        while (k < n && k + 1 < sizeof(repo) &&
               text[k] != '\n' && text[k] != '\r') { repo[k] = text[k]; k++; }
        repo[k] = '\0';
    }
    free(text);
    append_local_one(out, dir, name, repo, first);
}

char *cwick_hub_models(cwick_hub *h, char *err, size_t errcap) {
    if (!h) { snprintf(err, errcap, "model library is not initialised"); return NULL; }
    hbuf out = {0};
    hb_puts(&out, "{\"root\":");
    hb_json_str(&out, h->root);
    hb_puts(&out, ",\"endpoint\":");
    hb_json_str(&out, h->endpoint);
    hb_puts(&out, ",\"models\":[");
    bool first = true;
    DIR *d = opendir(h->root);
    if (d) {
        struct dirent *de;
        while ((de = readdir(d)) != NULL) {
            if (de->d_name[0] == '.') continue;
            char dir[HUB_PATH_MAX];
            if (snprintf(dir, sizeof(dir), "%s/%s", h->root, de->d_name) >=
                (int)sizeof(dir)) continue;
            if (!cwick_dir_exists(dir)) continue;
            if (looks_like_checkpoint(dir)) {
                emit_dir(&out, dir, de->d_name, de->d_name, &first);
                continue;
            }
            DIR *d2 = opendir(dir);
            if (!d2) continue;
            struct dirent *de2;
            while ((de2 = readdir(d2)) != NULL) {
                if (de2->d_name[0] == '.') continue;
                char child[HUB_PATH_MAX], repo2[256];
                if (snprintf(child, sizeof(child), "%s/%s", dir, de2->d_name) >=
                    (int)sizeof(child)) continue;
                if (!cwick_dir_exists(child)) continue;
                if (!looks_like_checkpoint(child)) continue;
                snprintf(repo2, sizeof(repo2), "%s/%s", de->d_name, de2->d_name);
                emit_dir(&out, child, de2->d_name, repo2, &first);
            }
            closedir(d2);
        }
        closedir(d);
    }
    hb_puts(&out, "]}");
    return hb_take(&out);
}

static char *checked_path(const char *dir) {
    char cfg[HUB_PATH_MAX];
    snprintf(cfg, sizeof(cfg), "%s/config.json", dir);
    bool config = cwick_file_exists(cfg);
    if (!config && !h3_pipeline_complete(dir) && !h3v_pipeline_complete(dir) &&
        !cwick_model_music_complete(dir)) return NULL;
    int64_t bytes = 0, partial = 0;
    int files = 0, partials = 0;
    dir_stats(dir, &bytes, &files, &partial, &partials, 0);
    if (partials > 0 || files == 0) return NULL;     /* still downloading */
    return cwick_strdup(dir);
}

/* A caller-supplied name may only contain the characters a repository or a
 * directory name can legitimately have. `..` is refused outright rather than
 * normalised away: there is no reason for a model name to contain it, and a
 * normaliser is one more thing to get wrong. */
static bool name_is_safe(const char *wanted) {
    if (!wanted || !*wanted || strlen(wanted) > 255) return false;
    if (strstr(wanted, "..") || strchr(wanted, '\\') || wanted[0] == '/')
        return false;
    for (const char *p = wanted; *p; p++) {
        unsigned char c = (unsigned char)*p;
        if (!((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
              (c >= '0' && c <= '9') || c == '/' || c == '-' ||
              c == '_' || c == '.')) return false;
    }
    /* Reject empty and "." components. Without this, "." passes the character
     * test and the one-level owner lookup resolves it to the owner directory:
     * deleting "." would have removed an unrelated checkpoint tree. */
    for (const char *p = wanted; *p; ) {
        const char *slash = strchr(p, '/');
        size_t n = slash ? (size_t)(slash - p) : strlen(p);
        if (n == 0 || (n == 1 && p[0] == '.')) return false;
        if (!slash) break;
        p = slash + 1;
    }
    return true;
}

/* Strictly inside the library root, after symlinks are resolved. This is the
 * boundary that makes both delete and switch safe: a symlinked directory
 * cannot be used to reach the rest of the filesystem, and the root itself is
 * never a valid answer (deleting it would remove every checkpoint at once). */
static bool dir_under_root(cwick_hub *h, const char *dir) {
    char root_rp[PATH_MAX], dir_rp[PATH_MAX];
    if (!realpath(h->root, root_rp)) return false;
    if (!realpath(dir, dir_rp)) return false;
    size_t n = strlen(root_rp);
    if (strcmp(dir_rp, root_rp) == 0) return false;
    if (strncmp(dir_rp, root_rp, n) != 0) return false;
    return dir_rp[n] == '/';
}

static bool candidate_ok(cwick_hub *h, const char *dir, char *out, size_t cap) {
    if (!cwick_dir_exists(dir)) return false;
    if (!dir_under_root(h, dir)) return false;
    snprintf(out, cap, "%s", dir);
    return true;
}

bool cwick_hub_model_dir(cwick_hub *h, const char *wanted,
                         char *out, size_t outcap) {
    if (!h || !name_is_safe(wanted) || !out || outcap == 0) return false;
    char dir[HUB_PATH_MAX];
    const char *base = strrchr(wanted, '/');
    base = base ? base + 1 : wanted;

    /* The canonical layouts: ./models/owner/name (what a download produces)
     * and a flat ./models/<name>. */
    if (snprintf(dir, sizeof(dir), "%s/%s", h->root, wanted) < (int)sizeof(dir) &&
        candidate_ok(h, dir, out, outcap))
        return true;
    /* A bare name under an owner directory. */
    if (!strchr(wanted, '/')) {
        DIR *d = opendir(h->root);
        if (d) {
            struct dirent *de;
            while ((de = readdir(d)) != NULL) {
                if (de->d_name[0] == '.') continue;
                if (snprintf(dir, sizeof(dir), "%s/%s/%s", h->root,
                             de->d_name, wanted) >= (int)sizeof(dir)) continue;
                if (candidate_ok(h, dir, out, outcap)) {
                    closedir(d);
                    return true;
                }
            }
            closedir(d);
        }
        return false;
    }
    /* owner/name when the checkpoint actually sits flat under its basename. */
    if (base != wanted &&
        snprintf(dir, sizeof(dir), "%s/%s", h->root, base) < (int)sizeof(dir) &&
        candidate_ok(h, dir, out, outcap))
        return true;
    return false;
}

char *cwick_hub_local_path(cwick_hub *h, const char *wanted) {
    char dir[HUB_PATH_MAX];
    if (!cwick_hub_model_dir(h, wanted, dir, sizeof(dir))) return NULL;
    return checked_path(dir);
}

/* Recursive removal that never follows a symlink out of the tree: lstat, and
 * only a real directory is descended into. Deleting a checkpoint is
 * irreversible, so this is deliberately the only caller of unlink/rmdir in the
 * library and it only ever receives a path that passed dir_under_root(). */
static int remove_tree(const char *path, int depth) {
    if (depth > 8) return -1;
    struct stat st;
    if (lstat(path, &st) != 0) return -1;
    if (!S_ISDIR(st.st_mode)) return unlink(path) == 0 ? 0 : -1;
    DIR *d = opendir(path);
    if (!d) return -1;
    int rc = 0;
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        if (strcmp(de->d_name, ".") == 0 || strcmp(de->d_name, "..") == 0)
            continue;
        char p[HUB_PATH_MAX];
        if (snprintf(p, sizeof(p), "%s/%s", path, de->d_name) >=
            (int)sizeof(p)) {
            rc = -1;
            continue;
        }
        struct stat cst;
        if (lstat(p, &cst) != 0) { rc = -1; continue; }
        if (S_ISDIR(cst.st_mode)) {
            if (remove_tree(p, depth + 1) != 0) rc = -1;
        } else if (unlink(p) != 0) {
            rc = -1;
        }
    }
    closedir(d);
    if (rmdir(path) != 0) rc = -1;
    return rc;
}

char *cwick_hub_delete(cwick_hub *h, const char *wanted, int *status,
                       char *err, size_t errcap) {
    if (status) *status = 400;
    if (!h) {
        snprintf(err, errcap, "model library is not initialised");
        return NULL;
    }
    char dir[HUB_PATH_MAX];
    if (!cwick_hub_model_dir(h, wanted, dir, sizeof(dir))) {
        if (status) *status = 404;
        snprintf(err, errcap, "no local model named %.120s",
                 wanted ? wanted : "");
        return NULL;
    }

    /* A worker still writing into this directory must not lose its files
     * underneath it: a resumable transfer would become a corrupt one. The
     * user's route out is to cancel the job first, which stops the thread. */
    pthread_mutex_lock(&h->mtx);
    for (int i = 0; i < h->njobs; i++) {
        hub_job *j = &h->jobs[i];
        if (j->thread_running && strcmp(j->dir, dir) == 0) {
            pthread_mutex_unlock(&h->mtx);
            if (status) *status = 409;
            snprintf(err, errcap, "a download is still writing this directory; "
                                  "cancel it first");
            return NULL;
        }
    }
    pthread_mutex_unlock(&h->mtx);

    int64_t bytes = 0, partial = 0;
    int files = 0, partials = 0;
    dir_stats(dir, &bytes, &files, &partial, &partials, 0);

    if (remove_tree(dir, 0) != 0) {
        snprintf(err, errcap, "cannot remove every file under %s", dir);
        return NULL;
    }

    /* Finished and paused jobs pointing at the removed directory are marked
     * canceled, so the UI does not keep showing "done" for something that no
     * longer exists. A running job was refused above. */
    pthread_mutex_lock(&h->mtx);
    for (int i = 0; i < h->njobs; i++) {
        hub_job *j = &h->jobs[i];
        if (!j->thread_running && strcmp(j->dir, dir) == 0) {
            j->state = JOB_CANCELED;
            snprintf(j->error, sizeof(j->error), "%s", "local directory deleted");
        }
    }
    pthread_mutex_unlock(&h->mtx);

    hbuf out = {0};
    hb_puts(&out, "{\"deleted\":true,\"path\":");
    hb_json_str(&out, dir);
    hb_putf(&out, ",\"bytes\":%lld,\"files\":%d}",
            (long long)(bytes + partial), files + partials);
    return hb_take(&out);
}

const char *cwick_hub_root(const cwick_hub *h) { return h ? h->root : ""; }
const char *cwick_hub_endpoint(const cwick_hub *h) { return h ? h->endpoint : ""; }
int cwick_hub_max_attempts(const cwick_hub *h) { return h ? h->max_attempts : 0; }

/* ------------------------------------------------------------------ */
/* job table                                                          */
/* ------------------------------------------------------------------ */
static void job_json(hbuf *out, const hub_job *j, bool comma) {
    if (comma) hb_puts(out, ",");
    double progress = j->total_bytes > 0
        ? (double)j->done_bytes / (double)j->total_bytes : 0.0;
    if (progress < 0) progress = 0;
    if (progress > 1) progress = 1;
    hb_puts(out, "{\"id\":");        hb_json_str(out, j->id);
    hb_puts(out, ",\"repo\":");      hb_json_str(out, j->repo);
    hb_puts(out, ",\"dir\":");       hb_json_str(out, j->dir);
    hb_puts(out, ",\"state\":");     hb_json_str(out, job_state_name(j->state));
    hb_puts(out, ",\"current\":");   hb_json_str(out, j->current);
    hb_puts(out, ",\"error\":");     hb_json_str(out, j->error);
    /* `retry_in_seconds` is what the UI counts down during backoff; it is 0
     * whenever no retry is pending. Clamped at 0 so a deadline that just passed
     * never renders as a negative number for one poll. */
    int64_t retry_ms = j->retry_at_ms > 0 ? j->retry_at_ms - hub_now_ms() : 0;
    if (retry_ms < 0) retry_ms = 0;
    hb_putf(out, ",\"progress\":%.6f,\"bytes_done\":%lld,\"bytes_total\":%lld,"
                 "\"files_done\":%d,\"files_total\":%d,"
                 "\"partial_bytes\":%lld,\"speed_bps\":%.0f,\"eta_seconds\":%lld,"
                 "\"started_at\":%lld,\"updated_at\":%lld,"
                 "\"range_resume\":%s,\"attempts\":%d,\"max_attempts\":%d,"
                 "\"retry_in_seconds\":%lld}",
            progress, (long long)j->done_bytes, (long long)j->total_bytes,
            j->files_done, j->nfiles, (long long)j->partial_bytes,
            j->speed_bps, (long long)j->eta_s,
            (long long)j->started, (long long)j->updated,
            j->partial_bytes > 0 ? "true" : "false",
            j->attempts, j->max_attempts, (long long)((retry_ms + 999) / 1000));
}

char *cwick_hub_downloads(cwick_hub *h, char *err, size_t errcap) {
    if (!h) { snprintf(err, errcap, "model library is not initialised"); return NULL; }
    hbuf out = {0};
    hb_puts(&out, "{\"root\":");
    hb_json_str(&out, h->root);
    hb_puts(&out, ",\"endpoint\":");
    hb_json_str(&out, h->endpoint);
    hb_puts(&out, ",\"jobs\":[");
    pthread_mutex_lock(&h->mtx);
    for (int i = 0; i < h->njobs; i++) job_json(&out, &h->jobs[i], i > 0);
    pthread_mutex_unlock(&h->mtx);
    hb_puts(&out, "]}");
    return hb_take(&out);
}

static char *job_only_json(cwick_hub *h, hub_job *j) {
    hbuf out = {0};
    pthread_mutex_lock(&h->mtx);
    job_json(&out, j, false);
    pthread_mutex_unlock(&h->mtx);
    return hb_take(&out);
}

static hub_job *find_job(cwick_hub *h, const char *id) {
    for (int i = 0; i < h->njobs; i++)
        if (strcmp(h->jobs[i].id, id) == 0) return &h->jobs[i];
    return NULL;
}

/* ------------------------------------------------------------------ */
/* file listing                                                       */
/* ------------------------------------------------------------------ */
static bool tree_add(hub_job *j, const char *path, int64_t size) {
    if (!file_path_safe(path) || j->nfiles >= HUB_MAX_FILES) return false;
    if (j->nfiles == j->filecap) {
        int cap = j->filecap ? j->filecap * 2 : 32;
        if (cap > HUB_MAX_FILES) cap = HUB_MAX_FILES;
        hub_file *nf = (hub_file *)realloc(j->files, (size_t)cap * sizeof(*nf));
        if (!nf) return false;
        j->files = nf;
        j->filecap = cap;
    }
    hub_file *f = &j->files[j->nfiles++];
    snprintf(f->path, sizeof(f->path), "%s", path);
    f->size = size;
    return true;
}

static bool fetch_tree(cwick_hub *h, hub_job *j, char *why, size_t whycap) {
    hbuf url = {0};
    hb_puts(&url, h->endpoint);
    hb_puts(&url, "/api/models/");
    url_encode(&url, j->repo, true);
    hb_puts(&url, "/tree/main?recursive=true&expand=false");
    hbuf body = {0};
    char net[256] = "";
    long code = hub_http_get(h, url.p, &body, net, sizeof(net));
    free(url.p);
    if (code != 200 || !body.p) {
        snprintf(why, whycap, "%s", net[0] ? net : "file listing failed");
        free(body.p);
        return false;
    }
    cwick_error je;
    cwick_error_clear(&je);
    json_value *arr = cwick_json_parse(body.p, body.len, &je);
    free(body.p);
    size_t n = cwick_json_array_len(arr);
    if (n == 0) {
        snprintf(why, whycap, "the repository has no files (or the listing was empty)");
        cwick_json_free(arr);
        return false;
    }
    for (size_t i = 0; i < n; i++) {
        json_value *f = cwick_json_array_at(arr, i);
        if (!f || f->kind != JSON_OBJECT) continue;
        const char *type = cwick_json_str(cwick_json_get(f, "type"));
        if (type && strcmp(type, "file") != 0) continue;
        const char *path = cwick_json_str(cwick_json_get(f, "path"));
        int64_t size = cwick_json_int(cwick_json_get(f, "size"), -1);
        json_value *lfs = cwick_json_get(f, "lfs");
        if (lfs && lfs->kind == JSON_OBJECT) {
            int64_t ls = cwick_json_int(cwick_json_get(lfs, "size"), -1);
            if (ls > 0) size = ls;
        }
        if (!path || size < 0) continue;
        if (strcmp(path, ".cwick-repo") == 0) continue;
        tree_add(j, path, size);
    }
    cwick_json_free(arr);
    if (j->nfiles == 0) {
        snprintf(why, whycap, "the listing contained no downloadable files");
        return false;
    }
    j->total_bytes = 0;
    for (int i = 0; i < j->nfiles; i++) j->total_bytes += j->files[i].size;
    return true;
}

/* ------------------------------------------------------------------ */
/* one transfer                                                       */
/* ------------------------------------------------------------------ */
typedef struct {
    cwick_hub *h;
    hub_job *j;
    CURL *easy;
    FILE *fp;
    curl_off_t base;      /* bytes in files already renamed into place */
    curl_off_t offset;    /* bytes already in this file's .incomplete */
    bool first_write;
} xfer;

static size_t xfer_write(char *ptr, size_t size, size_t nmemb, void *userdata) {
    xfer *x = (xfer *)userdata;
    size_t n = size * nmemb;
    if (!x->first_write) {
        long code = 0;
        curl_easy_getinfo(x->easy, CURLINFO_RESPONSE_CODE, &code);
        if (code == 200 && x->offset > 0) {
            /* The remote ignored Range and is sending the whole object. Drop
             * the partial bytes instead of appending a second copy of the
             * file to them. */
            fflush(x->fp);
            if (ftruncate(fileno(x->fp), 0) == 0) {
                fseeko(x->fp, 0, SEEK_SET);
                x->offset = 0;
            }
        }
        x->first_write = true;
    }
    return fwrite(ptr, 1, n, x->fp);
}

static int xfer_progress(void *userdata, curl_off_t dltotal, curl_off_t dlnow,
                         curl_off_t ultotal, curl_off_t ulnow) {
    (void)dltotal; (void)ultotal; (void)ulnow;
    xfer *x = (xfer *)userdata;
    cwick_hub *h = x->h;
    hub_job *j = x->j;
    pthread_mutex_lock(&h->mtx);
    bool stop = h->stopping || j->cancel_req || j->pause_req;
    if (!stop) {
        j->done_bytes = x->base + x->offset + dlnow;
        double spd = 0;
        if (curl_easy_getinfo(x->easy, CURLINFO_SPEED_DOWNLOAD, &spd) == CURLE_OK)
            j->speed_bps = spd;
        int64_t left = j->total_bytes - j->done_bytes;
        j->eta_s = (j->speed_bps > 1.0 && left > 0)
                 ? (int64_t)((double)left / j->speed_bps) : -1;
        j->updated = time(NULL);
    }
    pthread_mutex_unlock(&h->mtx);
    return stop ? 1 : 0;
}

static void ensure_parent(const char *path) {
    char tmp[HUB_PATH_MAX];
    snprintf(tmp, sizeof(tmp), "%s", path);
    char *slash = strrchr(tmp, '/');
    if (!slash || slash == tmp) return;
    *slash = '\0';
    (void)cwick_mkdir_p(tmp);
}

/* Download one file into `<path>.incomplete`, then rename. Returns 0 on
 * success, 1 when the worker asked to pause/cancel, -1 on a real failure. */
static int download_file(cwick_hub *h, hub_job *j, int idx,
                         char *why, size_t whycap) {
    hub_file *f = &j->files[idx];
    char path[HUB_PATH_MAX], tmp[HUB_PATH_MAX];
    if (snprintf(path, sizeof(path), "%s/%s", j->dir, f->path) >=
        (int)sizeof(path)) { snprintf(why, whycap, "path too long"); return -1; }
    if (snprintf(tmp, sizeof(tmp), "%s.incomplete", path) >=
        (int)sizeof(tmp)) { snprintf(why, whycap, "path too long"); return -1; }

    struct stat st;
    if (stat(path, &st) == 0 && S_ISREG(st.st_mode) &&
        (int64_t)st.st_size == f->size) return 0;      /* already complete */

    curl_off_t offset = 0;
    if (stat(tmp, &st) == 0 && S_ISREG(st.st_mode)) offset = (curl_off_t)st.st_size;
    if (offset > (curl_off_t)f->size) {
        /* A stale partial (listing changed under us): start that file over. */
        unlink(tmp);
        offset = 0;
    }
    ensure_parent(path);
    FILE *fp = fopen(tmp, offset > 0 ? "ab" : "wb");
    if (!fp) {
        snprintf(why, whycap, "cannot open %s: %s", tmp, strerror(errno));
        return -1;
    }

    hbuf url = {0};
    hb_puts(&url, h->endpoint);
    hb_puts(&url, "/");
    url_encode(&url, j->repo, true);
    hb_puts(&url, "/resolve/main/");
    url_encode(&url, f->path, true);

    hbuf range = {0};
    struct curl_slist *headers = NULL;
    if (offset > 0) {
        hb_putf(&range, "Range: bytes=%lld-", (long long)offset);
        headers = curl_slist_append(headers, range.p);
    }

    CURL *c = curl_easy_init();
    if (!c) {
        fclose(fp); free(url.p); free(range.p);
        if (headers) curl_slist_free_all(headers);
        snprintf(why, whycap, "cannot create an HTTP handle");
        return -1;
    }
    xfer x = { h, j, c, fp, 0, offset, false };

    /* `base` counts the files before this one that are already in place;
     * recomputed for every file so a resumed job reports the right total. */
    for (int k = 0; k < idx; k++) {
        char done[HUB_PATH_MAX];
        struct stat ds;
        if (snprintf(done, sizeof(done), "%s/%s", j->dir, j->files[k].path) <
            (int)sizeof(done) && stat(done, &ds) == 0 &&
            S_ISREG(ds.st_mode) && (int64_t)ds.st_size == j->files[k].size)
            x.base += (curl_off_t)j->files[k].size;
    }

    curl_easy_setopt(c, CURLOPT_URL, url.p);
    curl_easy_setopt(c, CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(c, CURLOPT_MAXREDIRS, 8L);
    curl_easy_setopt(c, CURLOPT_USERAGENT, "cwick/1.0 (+local model library)");
    curl_easy_setopt(c, CURLOPT_HTTPHEADER, headers);
    curl_easy_setopt(c, CURLOPT_WRITEFUNCTION, xfer_write);
    curl_easy_setopt(c, CURLOPT_WRITEDATA, &x);
    curl_easy_setopt(c, CURLOPT_XFERINFOFUNCTION, xfer_progress);
    curl_easy_setopt(c, CURLOPT_XFERINFODATA, &x);
    curl_easy_setopt(c, CURLOPT_NOPROGRESS, 0L);
    curl_easy_setopt(c, CURLOPT_NOSIGNAL, 1L);
    curl_easy_setopt(c, CURLOPT_CONNECTTIMEOUT, 15L);
    curl_easy_setopt(c, CURLOPT_LOW_SPEED_LIMIT, 1L);
    curl_easy_setopt(c, CURLOPT_LOW_SPEED_TIME, 60L);
    curl_easy_setopt(c, CURLOPT_BUFFERSIZE, 262144L);
    char errbuf[CURL_ERROR_SIZE];
    errbuf[0] = '\0';
    curl_easy_setopt(c, CURLOPT_ERRORBUFFER, errbuf);

    CURLcode rc = curl_easy_perform(c);
    long code = 0;
    curl_easy_getinfo(c, CURLINFO_RESPONSE_CODE, &code);
    curl_easy_cleanup(c);
    if (headers) curl_slist_free_all(headers);
    free(url.p);
    free(range.p);
    if (fclose(fp) != 0 && rc == CURLE_OK) {
        snprintf(why, whycap, "cannot flush %s: %s", tmp, strerror(errno));
        return -1;
    }

    pthread_mutex_lock(&h->mtx);
    bool asked_stop = j->pause_req || j->cancel_req || h->stopping;
    pthread_mutex_unlock(&h->mtx);
    if (asked_stop) return 1;

    if (rc != CURLE_OK) {
        snprintf(why, whycap, "%s", errbuf[0] ? errbuf : curl_easy_strerror(rc));
        return -1;
    }
    if (code != 200 && code != 206) {
        snprintf(why, whycap, "HTTP %ld for %s", code, f->path);
        return -1;
    }
    if (stat(tmp, &st) != 0 || (int64_t)st.st_size != f->size) {
        snprintf(why, whycap, "%s stopped at %lld of %lld bytes; resume to retry",
                 f->path, (long long)(stat(tmp, &st) == 0 ? (int64_t)st.st_size : -1),
                 (long long)f->size);
        return -1;
    }
    if (rename(tmp, path) != 0) {
        snprintf(why, whycap, "cannot rename %s: %s", tmp, strerror(errno));
        return -1;
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* worker                                                             */
/* ------------------------------------------------------------------ */
static void job_finish(cwick_hub *h, hub_job *j, job_state state,
                       const char *why) {
    pthread_mutex_lock(&h->mtx);
    j->state = state;
    if (why) snprintf(j->error, sizeof(j->error), "%s", why);
    j->speed_bps = 0;
    j->eta_s = -1;
    j->retry_at_ms = 0;              /* no pending backoff once the job is done */
    j->updated = time(NULL);
    j->thread_running = false;
    pthread_mutex_unlock(&h->mtx);
}

/* Register one failed attempt and wait out the backoff if another is allowed.
 * Returns 0 when the caller should retry, 1 when pause/cancel/shutdown was
 * requested during the wait, -1 when the retry budget is exhausted. On -1 the
 * job is already finished as an error with `cause` plus a give-up summary.
 * `cause` is the last real transport/catalog error, kept verbatim. */
static int hub_retry_wait(cwick_hub *h, hub_job *j, const char *cause,
                          char *why, size_t whycap) {
    pthread_mutex_lock(&h->mtx);
    j->attempts++;
    int used = j->attempts;
    int limit = j->max_attempts;
    pthread_mutex_unlock(&h->mtx);

    if (used > limit) {
        snprintf(why, whycap, "%s (gave up after %d attempt%s)", cause,
                 used - 1, used - 1 == 1 ? "" : "s");
        job_finish(h, j, JOB_ERROR, why);
        return -1;
    }

    int delay = 1;
    for (int k = 1; k < used && delay < HUB_RETRY_CAP_S; k++) delay *= 2;
    if (delay > HUB_RETRY_CAP_S) delay = HUB_RETRY_CAP_S;
    CWICK_INFO("hub", "download %s: %s — retry %d/%d in %d s",
               j->repo, cause, used, limit, delay);
    pthread_mutex_lock(&h->mtx);
    j->retry_at_ms = hub_now_ms() + (int64_t)delay * 1000;
    snprintf(j->error, sizeof(j->error), "%s — retry %d/%d in %d s",
             cause, used, limit, delay);
    j->state = JOB_RUNNING;              /* a retry is not an error state */
    pthread_mutex_unlock(&h->mtx);

    bool aborted = false;
    int ticks = delay * 1000000 / HUB_RETRY_TICK_US;
    for (int waited = 0; waited < ticks; waited++) {
        usleep(HUB_RETRY_TICK_US);
        pthread_mutex_lock(&h->mtx);
        aborted = h->stopping || j->cancel_req || j->pause_req;
        pthread_mutex_unlock(&h->mtx);
        if (aborted) break;
    }
    pthread_mutex_lock(&h->mtx);
    j->retry_at_ms = 0;              /* countdown is over, retrying or stopping */
    if (aborted) {
        j->error[0] = '\0';          /* a paused job has no error to show */
        pthread_mutex_unlock(&h->mtx);
        return 1;
    }
    j->error[0] = '\0';
    pthread_mutex_unlock(&h->mtx);
    return 0;
}

static void *hub_worker(void *arg) {
    hub_job *j = (hub_job *)arg;
    cwick_hub *h = j->owner;

    pthread_mutex_lock(&h->mtx);
    j->state = j->nfiles > 0 ? JOB_RUNNING : JOB_LISTING;
    j->error[0] = '\0';
    j->updated = time(NULL);
    if (!j->started) j->started = j->updated;
    pthread_mutex_unlock(&h->mtx);

    char why[256] = "";
    if (j->nfiles == 0) {
        /* A cold catalog lookup is as exposed to a dropped connection as a
         * shard is. Retry it with the same budget and backoff. */
        for (;;) {
            why[0] = '\0';
            if (fetch_tree(h, j, why, sizeof(why))) break;
            char cause[256];
            snprintf(cause, sizeof(cause), "%s", why[0] ? why : "file listing failed");
            int rr = hub_retry_wait(h, j, cause, why, sizeof(why));
            if (rr != 0) return NULL;       /* exhausted (finished) or stopped */
        }
        pthread_mutex_lock(&h->mtx);
        j->attempts = 0;                   /* a good listing resets the streak */
        j->retry_at_ms = 0;
        j->state = JOB_RUNNING;
        j->updated = time(NULL);
        pthread_mutex_unlock(&h->mtx);
    }

    for (int i = 0; i < j->nfiles; i++) {
        pthread_mutex_lock(&h->mtx);
        bool stop = h->stopping || j->cancel_req || j->pause_req;
        if (!stop) {
            snprintf(j->current, sizeof(j->current), "%s", j->files[i].path);
            j->state = JOB_RUNNING;
        }
        pthread_mutex_unlock(&h->mtx);
        if (stop) break;

        int rc;
        char last_why[256] = "";
        /* A dropped connection on a shard is routine, not a reason to hand the
         * job back to the user. Retry in place with a short exponential backoff;
         * each attempt restarts download_file(), which sees the `.incomplete`
         * left by the previous one and asks only for the remaining range. */
        for (;;) {
            why[0] = '\0';
            rc = download_file(h, j, i, why, sizeof(why));
            if (rc == 1) break;              /* pause / cancel / shutdown */
            if (rc == 0) {
                pthread_mutex_lock(&h->mtx);
                j->attempts = 0;             /* a good file resets the streak */
                j->retry_at_ms = 0;
                pthread_mutex_unlock(&h->mtx);
                break;
            }
            snprintf(last_why, sizeof(last_why), "%s", why[0] ? why : "transfer failed");
            int rr = hub_retry_wait(h, j, last_why, why, sizeof(why));
            if (rr < 0) return NULL;         /* budget exhausted, job finished */
            if (rr > 0) { rc = 1; break; }   /* paused / canceled / shutting down */
        }
        if (rc == 1) break;                  /* pause / cancel / shutdown */
        if (rc != 0) { job_finish(h, j, JOB_ERROR, why); return NULL; }

        pthread_mutex_lock(&h->mtx);
        j->files_done = i + 1;
        j->done_bytes = 0;
        for (int k = 0; k <= i; k++) j->done_bytes += j->files[k].size;
        j->updated = time(NULL);
        pthread_mutex_unlock(&h->mtx);
    }

    pthread_mutex_lock(&h->mtx);
    bool canceled = j->cancel_req || h->stopping;
    bool paused = j->pause_req && !canceled;
    /* How much is still sitting in .incomplete files: this is what "resume"
     * will pick up, and what the UI shows as resumable bytes. */
    int64_t partial = 0;
    for (int k = 0; k < j->nfiles; k++) {
        char tmp[HUB_PATH_MAX];
        struct stat st;
        if (snprintf(tmp, sizeof(tmp), "%s/%s.incomplete", j->dir,
                     j->files[k].path) < (int)sizeof(tmp) &&
            stat(tmp, &st) == 0 && S_ISREG(st.st_mode))
            partial += (int64_t)st.st_size;
    }
    j->partial_bytes = partial;
    pthread_mutex_unlock(&h->mtx);

    if (canceled)      job_finish(h, j, JOB_CANCELED, NULL);
    else if (paused)   job_finish(h, j, JOB_PAUSED, NULL);
    else {
        pthread_mutex_lock(&h->mtx);
        j->done_bytes = j->total_bytes;
        j->files_done = j->nfiles;
        j->current[0] = '\0';
        pthread_mutex_unlock(&h->mtx);
        job_finish(h, j, JOB_DONE, NULL);
        CWICK_INFO("hub", "download %s complete: %d files, %.2f GiB -> %s",
                   j->repo, j->nfiles, (double)j->total_bytes / 1073741824.0,
                   j->dir);
    }
    return NULL;
}

static bool hub_launch(cwick_hub *h, hub_job *j) {
    (void)h;   /* the worker reads the hub through j->owner */
    j->thread_running = true;
    if (pthread_create(&j->thread, NULL, hub_worker, j) != 0) {
        j->thread_running = false;
        return false;
    }
    return true;
}

/* ------------------------------------------------------------------ */
/* public control                                                     */
/* ------------------------------------------------------------------ */
static void write_marker(const char *dir, const char *repo) {
    char p[HUB_PATH_MAX];
    if (snprintf(p, sizeof(p), "%s/.cwick-repo", dir) >= (int)sizeof(p)) return;
    (void)cwick_write_file(p, repo, strlen(repo));
}

char *cwick_hub_download_start(cwick_hub *h, const char *repo,
                               char *err, size_t errcap) {
    if (!h) { snprintf(err, errcap, "model library is not initialised"); return NULL; }
    if (!repo_safe(repo)) {
        snprintf(err, errcap, "repo must look like owner/name");
        return NULL;
    }
    if (cwick_mkdir_p(h->root) != 0) {
        snprintf(err, errcap, "cannot create the model directory %s", h->root);
        return NULL;
    }

    /* Keep the owner as a directory level, so two repositories with the same
     * short name cannot collide and the library matches the catalog's ids. */
    const char *last = strrchr(repo, '/');
    size_t owner_len = (size_t)(last - repo);
    char owner[256];
    if (owner_len >= sizeof(owner)) {
        snprintf(err, errcap, "repo owner is too long");
        return NULL;
    }
    memcpy(owner, repo, owner_len);
    owner[owner_len] = '\0';
    const char *base = last + 1;
    if (!*base) {
        snprintf(err, errcap, "repo must look like owner/name");
        return NULL;
    }
    char dir[HUB_PATH_MAX];
    if (snprintf(dir, sizeof(dir), "%s/%s/%s", h->root, owner, base) >=
        (int)sizeof(dir)) {
        snprintf(err, errcap, "repo name is too long");
        return NULL;
    }
    if (cwick_mkdir_p(dir) != 0) {
        snprintf(err, errcap, "cannot create %s", dir);
        return NULL;
    }
    write_marker(dir, repo);

    pthread_mutex_lock(&h->mtx);
    hub_job *j = NULL;
    /* An active job for the same repository is idempotent: clicking twice
     * returns the same id instead of starting two writers on one file. */
    for (int i = 0; i < h->njobs; i++) {
        hub_job *c = &h->jobs[i];
        if (strcmp(c->repo, repo) == 0 && c->thread_running) { j = c; break; }
    }
    if (!j) {
        for (int i = 0; i < h->njobs; i++) {
            hub_job *c = &h->jobs[i];
            if (strcmp(c->repo, repo) == 0 && !c->thread_running) { j = c; break; }
        }
    }
    if (!j && h->njobs < HUB_MAX_JOBS) j = &h->jobs[h->njobs++];
    if (!j) {
        /* Reuse a finished slot only when no worker can still touch it. */
        for (int i = 0; i < h->njobs; i++) {
            hub_job *c = &h->jobs[i];
            if (!c->thread_running &&
                (c->state == JOB_DONE || c->state == JOB_ERROR ||
                 c->state == JOB_CANCELED)) { j = c; break; }
        }
    }
    if (!j) {
        pthread_mutex_unlock(&h->mtx);
        snprintf(err, errcap, "the download queue is full (%d jobs)", HUB_MAX_JOBS);
        return NULL;
    }

    bool fresh = j->id[0] == '\0' || strcmp(j->repo, repo) != 0;
    if (fresh) {
        free(j->files);
        memset(j, 0, sizeof(*j));
        j->owner = h;
        snprintf(j->id, sizeof(j->id), "d%u", ++h->next_id);
        snprintf(j->repo, sizeof(j->repo), "%s", repo);
        snprintf(j->dir, sizeof(j->dir), "%s", dir);
        j->eta_s = -1;
    }
    j->max_attempts = h->max_attempts;
    j->attempts = 0;
    j->retry_at_ms = 0;
    j->pause_req = false;
    j->cancel_req = false;
    j->state = JOB_QUEUED;
    j->speed_bps = 0;
    j->error[0] = '\0';
    j->started = time(NULL);
    j->updated = j->started;
    if (!hub_launch(h, j)) {
        j->state = JOB_ERROR;
        snprintf(j->error, sizeof(j->error), "cannot start a download thread");
    }
    pthread_mutex_unlock(&h->mtx);
    return job_only_json(h, j);
}

char *cwick_hub_download_action(cwick_hub *h, const char *id,
                                const char *action, char *err, size_t errcap) {
    if (!h) { snprintf(err, errcap, "model library is not initialised"); return NULL; }
    bool pause = strcmp(action, "pause") == 0;
    bool resume = strcmp(action, "resume") == 0 || strcmp(action, "retry") == 0;
    bool cancel = strcmp(action, "cancel") == 0;
    if (!pause && !resume && !cancel) {
        snprintf(err, errcap, "action must be pause, resume, retry or cancel");
        return NULL;
    }

    pthread_mutex_lock(&h->mtx);
    hub_job *j = find_job(h, id);
    if (!j) {
        pthread_mutex_unlock(&h->mtx);
        snprintf(err, errcap, "no download with id %s", id);
        return NULL;
    }
    if (pause) {
        if (j->thread_running) j->pause_req = true;
        else j->state = JOB_PAUSED;
    } else if (cancel) {
        j->cancel_req = true;
        if (!j->thread_running) j->state = JOB_CANCELED;
    } else {
        /* resume / retry: the listing is cached in the job, so retrying does
         * not pay for another catalog call, and .incomplete files are kept. */
        j->pause_req = false;
        j->cancel_req = false;
        j->error[0] = '\0';
        j->speed_bps = 0;
        j->eta_s = -1;
        j->attempts = 0;             /* a manual retry is a fresh budget */
        j->retry_at_ms = 0;
        j->max_attempts = h->max_attempts;
        if (j->state == JOB_DONE) j->state = JOB_QUEUED;   /* verify again */
        if (!j->thread_running) {
            j->state = JOB_QUEUED;
            if (!hub_launch(h, j)) {
                j->state = JOB_ERROR;
                snprintf(j->error, sizeof(j->error),
                         "cannot start a download thread");
            }
        } else {
            j->state = JOB_RUNNING;
        }
    }
    j->updated = time(NULL);
    hub_job *out = j;
    pthread_mutex_unlock(&h->mtx);
    return job_only_json(h, out);
}

/* ------------------------------------------------------------------ */
/* lifecycle                                                          */
/* ------------------------------------------------------------------ */
cwick_hub *cwick_hub_open(const char *root, const char *endpoint) {
    if (curl_global_init(CURL_GLOBAL_DEFAULT) != CURLE_OK) return NULL;
    cwick_hub *h = (cwick_hub *)calloc(1, sizeof(*h));
    if (!h) { curl_global_cleanup(); return NULL; }
    pthread_mutex_init(&h->mtx, NULL);
    snprintf(h->root, sizeof(h->root), "%s", root && *root ? root : "./models");
    snprintf(h->endpoint, sizeof(h->endpoint), "%s",
             endpoint && *endpoint ? endpoint : HUB_DEFAULT_ENDPOINT);
    /* A trailing slash would produce a double slash in every catalog URL. */
    size_t n = strlen(h->endpoint);
    while (n && h->endpoint[n - 1] == '/') h->endpoint[--n] = '\0';
    h->max_attempts = HUB_DEFAULT_RETRIES;
    if (getenv("CWICK_HUB_RETRIES")) {
        long v = strtol(getenv("CWICK_HUB_RETRIES"), NULL, 10);
        if (v >= 0 && v <= 20) h->max_attempts = (int)v;
    }
    h->curl_ready = true;
    (void)cwick_mkdir_p(h->root);
    CWICK_INFO("hub", "model library %s, catalog %s", h->root, h->endpoint);
    return h;
}

void cwick_hub_close(cwick_hub *h) {
    if (!h) return;
    pthread_mutex_lock(&h->mtx);
    h->stopping = true;
    for (int i = 0; i < h->njobs; i++) h->jobs[i].cancel_req = true;
    pthread_t threads[HUB_MAX_JOBS];
    int nt = 0;
    for (int i = 0; i < h->njobs; i++)
        if (h->jobs[i].thread_running) threads[nt++] = h->jobs[i].thread;
    pthread_mutex_unlock(&h->mtx);

    for (int i = 0; i < nt; i++) pthread_join(threads[i], NULL);
    for (int i = 0; i < h->njobs; i++) free(h->jobs[i].files);
    pthread_mutex_destroy(&h->mtx);
    if (h->curl_ready) curl_global_cleanup();
    free(h);
}

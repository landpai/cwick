/*
 * ace_lm.c — ACE-Music-V1-Flash language-model driver.
 *
 * The looped Qwen3.5-2B forward lives in q35 (src/q35.c); this file owns the
 * prompt grammar, the two text stages (plan -> music tokens) and sampling. The
 * prompt grammar and the two-stage contract are the checkpoint's own.
 */
#include "ace_lm.h"

#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#include "q35.h"

#define ACE_VOCAB 280845
#define ACE_PLAN_CAP 1024
#define ACE_MUSIC_HZ 25
#define ACE_MAX_SECONDS 600

struct ace_lm {
    q35_model model;
    cwick_tokenizer *tok;
    int64_t id_im_start, id_im_end, id_think, id_m0, id_mlast, id_eos;
    float *logits;   /* [vocab] */
    float *sc;       /* [vocab] scratch for sampling */
};

static int64_t special_id(const cwick_tokenizer *tok, const char *text) {
    for (size_t i = 0; i < tok->special_count; i++)
        if (strcmp(tok->special[i].key, text) == 0) return tok->special[i].id;
    return -1;
}

ace_lm *ace_lm_open(const char *lm_dir, int max_seq, cwick_error *err) {
    ace_lm *lm = (ace_lm *)calloc(1, sizeof(ace_lm));
    if (!lm) return NULL;
    if (q35_model_open(&lm->model, lm_dir, max_seq, err) != 0) {
        free(lm);
        return NULL;
    }
    cwick_model_spec spec;
    memset(&spec, 0, sizeof(spec));
    snprintf(spec.model_type, sizeof(spec.model_type), "%s", "qwen3");
    spec.vocab_size = ACE_VOCAB;
    if (cwick_tokenizer_load(lm_dir, &spec, &lm->tok, err) != CWICK_OK) {
        q35_model_close(&lm->model);
        free(lm);
        return NULL;
    }
    lm->id_im_start = special_id(lm->tok, "<|im_start|>");
    lm->id_im_end = special_id(lm->tok, "<|im_end|>");
    lm->id_think = special_id(lm->tok, "</think>");
    lm->id_m0 = special_id(lm->tok, "<|00000|>");
    lm->id_mlast = special_id(lm->tok, "<|32767|>");
    lm->id_eos = 248044;
    if (lm->id_im_start < 0 || lm->id_im_end < 0 || lm->id_think < 0 || lm->id_m0 < 0 ||
        lm->id_mlast < 0 || lm->id_mlast - lm->id_m0 + 1 != 32768) {
        cwick_error_set(err, CWICK_ERR_CONTRACT, "ACE tokenizer is missing its control tokens");
        cwick_tokenizer_free(lm->tok);
        q35_model_close(&lm->model);
        free(lm);
        return NULL;
    }
    int V = lm->model.cfg.vocab_size;
    lm->logits = (float *)malloc((size_t)V * sizeof(float));
    lm->sc = (float *)malloc((size_t)V * sizeof(float));
    if (!lm->logits || !lm->sc) {
        cwick_error_set(err, CWICK_ERR_MEMORY, "ACE LM sampling buffers");
        ace_lm_close(lm);
        return NULL;
    }
    return lm;
}

void ace_lm_close(ace_lm *lm) {
    if (!lm) return;
    if (lm->tok) cwick_tokenizer_free(lm->tok);
    q35_model_close(&lm->model);
    free(lm->logits);
    free(lm->sc);
    free(lm);
}

/* xorshift64* PRNG; the request seed makes a run reproducible. */
static uint64_t xs_next(uint64_t *s) {
    uint64_t x = *s ? *s : 0x9E3779B97F4A7C15ull;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *s = x;
    return x * 0x2545F4914F6CDD1Dull;
}

/* Top-k then top-p sampling with a repetition penalty over the last `window`
 * generated ids. `lo`/`hi` (when have_range) keep only music tokens plus the
 * two stop ids as candidates; `block_lo..block_hi` masks a token block as -inf. */
static int32_t ace_pick(ace_lm *lm, const ace_sampling *sp, uint64_t *rng,
                        const int32_t *recent, int nrec,
                        int have_range, int lo, int hi,
                        int block_lo, int block_hi) {
    const int V = lm->model.cfg.vocab_size;
    int32_t *id = (int32_t *)lm->sc; /* not used as ids, see below */
    (void)id;
    /* copy + repetition penalty */
    for (int i = 0; i < V; i++) lm->sc[i] = lm->logits[i];
    int win = sp->window > 0 ? sp->window : 0;
    int start = nrec - win; if (start < 0) start = 0;
    if (sp->penalty > 1.0f) {
        for (int r = start; r < nrec; r++) {
            int32_t t = recent[r];
            if (t < 0 || t >= V) continue;
            float v = lm->sc[t];
            lm->sc[t] = v > 0.0f ? v / sp->penalty : v * sp->penalty;
        }
    }
    if (have_range) {
        for (int i = 0; i < V; i++)
            if ((i < lo || i > hi) && i != lm->id_eos && i != lm->id_im_end)
                lm->sc[i] = -INFINITY;
    }
    if (block_lo >= 0 && block_hi >= block_lo) {
        int b0 = block_lo, b1 = block_hi;
        if (b1 >= V) b1 = V - 1;
        for (int i = b0; i <= b1; i++) lm->sc[i] = -INFINITY;
    }
    if (sp->temperature <= 0.0f) {
        int best = 0; float bv = -INFINITY;
        for (int i = 0; i < V; i++) if (lm->sc[i] > bv) { bv = lm->sc[i]; best = i; }
        return best;
    }
    /* top-k into a size-K array (ascending; kv[0] is the current min). */
    int K = sp->top_k > 0 ? sp->top_k : V;
    if (K > V) K = V;
    float *kv = (float *)malloc((size_t)K * sizeof(float));
    int32_t *ki = (int32_t *)malloc((size_t)K * sizeof(int32_t));
    if (!kv || !ki) { free(kv); free(ki); return 0; }
    int cnt = 0;
    for (int i = 0; i < V; i++) {
        float v = lm->sc[i] / sp->temperature;
        if (!isfinite(v)) continue;
        if (cnt < K) {
            int p = cnt;
            while (p > 0 && kv[p - 1] > v) { kv[p] = kv[p - 1]; ki[p] = ki[p - 1]; p--; }
            kv[p] = v; ki[p] = i; cnt++;
        } else if (v > kv[0]) {
            int p = 0;
            while (p + 1 < K && kv[p + 1] < v) { kv[p] = kv[p + 1]; ki[p] = ki[p + 1]; p++; }
            kv[p] = v; ki[p] = i;
        }
    }
    if (cnt == 0) { free(kv); free(ki); return lm->id_eos; }
    /* softmax over the kept set */
    float mx = kv[cnt - 1];
    float sum = 0.0f;
    for (int i = 0; i < cnt; i++) { kv[i] = expf(kv[i] - mx); sum += kv[i]; }
    for (int i = 0; i < cnt; i++) kv[i] /= sum;
    /* top-p: drop the tail whose cumulative mass passes top_p */
    if (sp->top_p < 1.0f) {
        /* sort descending by prob */
        for (int i = 0; i < cnt; i++)
            for (int j = i + 1; j < cnt; j++)
                if (kv[j] > kv[i]) { float t = kv[i]; kv[i] = kv[j]; kv[j] = t; int32_t ti = ki[i]; ki[i] = ki[j]; ki[j] = ti; }
        float cum = 0.0f; int keep = cnt;
        for (int i = 0; i < cnt; i++) { cum += kv[i]; if (cum >= sp->top_p) { keep = i + 1; break; } }
        float s2 = 0.0f;
        for (int i = 0; i < keep; i++) s2 += kv[i];
        cnt = keep;
        for (int i = 0; i < cnt; i++) kv[i] /= s2;
    }
    double r = (double)(xs_next(rng) >> 11) / 9007199254740992.0;
    int pick = cnt - 1; float acc = 0.0f;
    for (int i = 0; i < cnt; i++) { acc += kv[i]; if (r < acc) { pick = i; break; } }
    int32_t out = ki[pick];
    free(kv);
    free(ki);
    return out;
}

static bool encode_text(ace_lm *lm, const char *text, uint32_t **ids, int64_t *n, cwick_error *err) {
    return cwick_tokenizer_encode(lm->tok, text, ids, n, err) == CWICK_OK;
}

bool ace_lm_generate(ace_lm *lm, const char *caption, const char *lyrics,
                     int seconds, uint64_t seed, int music_cap,
                     ace_lm_result *res, cwick_error *err) {
    return ace_lm_generate_ex(lm, caption, lyrics, seconds, seed, music_cap,
                              NULL, NULL, res, err);
}

static bool ace_ascii_space(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

static char *ace_trim_copy(const char *s, size_t n) {
    while (n > 0 && ace_ascii_space(*s)) { s++; n--; }
    while (n > 0 && ace_ascii_space(s[n - 1])) n--;
    char *out = (char *)malloc(n + 1);
    if (!out) return NULL;
    memcpy(out, s, n);
    out[n] = '\0';
    return out;
}

static char *ace_normalize_lyrics(const char *lyrics) {
    const char *src = lyrics ? lyrics : "";
    size_t cap = strlen(src) + 1;
    char *out = (char *)malloc(cap);
    if (!out) return NULL;
    size_t o = 0;
    const char *p = src;
    bool first = true;
    while (*p) {
        const char *e = p;
        while (*e && *e != '\n' && *e != '\r') e++;
        const char *a = p, *b = e;
        while (a < b && ace_ascii_space(*a)) a++;
        while (b > a && ace_ascii_space(b[-1])) b--;
        if (!first) out[o++] = '\n';
        memcpy(out + o, a, (size_t)(b - a));
        o += (size_t)(b - a);
        first = false;
        if (*e == '\r') {
            e++;
            if (*e == '\n') e++;
        } else if (*e == '\n') {
            e++;
        }
        p = e;
    }
    out[o] = '\0';
    return out;
}

static bool ace_is_instrumental_lyric(const char *lyrics) {
    const char *p = lyrics ? lyrics : "";
    bool any_line = false;
    while (*p) {
        const char *e = p;
        while (*e && *e != '\n' && *e != '\r') e++;
        const char *a = p, *b = e;
        while (a < b && ace_ascii_space(*a)) a++;
        while (b > a && ace_ascii_space(b[-1])) b--;
        if (a < b) {
            any_line = true;
            const char *q = a;
            while (q < b) {
                while (q < b && (*q == ' ' || *q == '\t')) q++;
                if (q >= b) break;
                if (*q != '[') return false;
                const char *close = q + 1;
                while (close < b && *close != ']') close++;
                if (close >= b || close == q + 1) return false;
                q = close + 1;
            }
        }
        if (*e == '\r') {
            e++;
            if (*e == '\n') e++;
        } else if (*e == '\n') {
            e++;
        }
        p = e;
    }
    (void)any_line;
    return true;
}

static size_t ace_utf8_prefix_bytes(const char *s, size_t max_chars) {
    size_t i = 0, chars = 0;
    while (s[i] && chars < max_chars) {
        unsigned char c = (unsigned char)s[i++];
        if (c >= 0xC0) {
            while (s[i] && (((unsigned char)s[i]) & 0xC0) == 0x80) i++;
        }
        chars++;
    }
    return i;
}

/* The checkpoint's LM prompt: trimmed caption, normalised lyrics (instrumental
 * marker when no words remain), a 4096-character user-prompt cap, then the
 * fixed Reference/use_abc suffix and Qwen chat framing. */
static char *ace_build_chat_prompt(const char *caption, const char *lyrics) {
    char *cap = ace_trim_copy(caption ? caption : "", caption ? strlen(caption) : 0);
    char *ly = ace_normalize_lyrics(lyrics);
    if (!cap || !ly) { free(cap); free(ly); return NULL; }
    if (!cap[0]) { free(cap); cap = strdup("instrumental music"); if (!cap) { free(ly); return NULL; } }
    if (ace_is_instrumental_lyric(ly)) {
        free(ly);
        ly = strdup("[Instrumental]");
        if (!ly) { free(cap); return NULL; }
    }
    const char *cpfx = "# Caption\n";
    const char *cmid = "\n\n# Lyric\n";
    const char *cend = "\n";
    size_t raw_len = strlen(cpfx) + strlen(cap) + strlen(cmid) + strlen(ly) + strlen(cend);
    char *raw = (char *)malloc(raw_len + 1);
    if (!raw) { free(cap); free(ly); return NULL; }
    size_t o = 0;
    memcpy(raw + o, cpfx, strlen(cpfx)); o += strlen(cpfx);
    memcpy(raw + o, cap, strlen(cap)); o += strlen(cap);
    memcpy(raw + o, cmid, strlen(cmid)); o += strlen(cmid);
    memcpy(raw + o, ly, strlen(ly)); o += strlen(ly);
    memcpy(raw + o, cend, strlen(cend)); o += strlen(cend);
    raw[o] = '\0';
    size_t cut = ace_utf8_prefix_bytes(raw, 4096);
    const char *ref = "\n\n# Reference\nnone\nuse_abc: false";
    const char *sys = "<|im_start|>system\n# Instruction\nGenerate audio semantic tokens based on the given conditions:<|im_end|>\n<|im_start|>user\n";
    const char *tail = "<|im_end|>\n<|im_start|>assistant\n";
    size_t total = strlen(sys) + cut + strlen(ref) + strlen(tail);
    char *chat = (char *)malloc(total + 1);
    if (!chat) { free(raw); free(cap); free(ly); return NULL; }
    o = 0;
    memcpy(chat + o, sys, strlen(sys)); o += strlen(sys);
    memcpy(chat + o, raw, cut); o += cut;
    memcpy(chat + o, ref, strlen(ref)); o += strlen(ref);
    memcpy(chat + o, tail, strlen(tail)); o += strlen(tail);
    chat[o] = '\0';
    free(raw); free(cap); free(ly);
    return chat;
}

static char *ace_close_plan(char *raw) {
    if (!raw) return NULL;
    const char *marker = strstr(raw, "</think>");
    if (marker) {
        size_t n = (size_t)(marker - raw) + 8;
        raw[n] = '\0';
        return raw;
    }
    size_t n = strlen(raw);
    char *out = (char *)malloc(n + 9);
    if (!out) { free(raw); return NULL; }
    memcpy(out, raw, n);
    memcpy(out + n, "</think>", 9);
    free(raw);
    return out;
}

/* Set the plan's top-level duration field to the requested seconds, preserving
 * the rest of the YAML, its caption wrapping and the closing think marker. */
static char *ace_rewrite_plan_duration(const char *plan, int seconds) {
    if (!plan) return NULL;
    const char *marker = strstr(plan, "</think>");
    const char *body_end = marker ? marker : plan + strlen(plan);
    const char *tail = marker ? marker : "";
    char field[64];
    int fl = snprintf(field, sizeof field, "duration: %d", seconds);
    if (fl < 0 || (size_t)fl >= sizeof field) return NULL;
    const char *found = NULL, *found_end = NULL;
    for (const char *p = plan; p < body_end;) {
        const char *nl = (const char *)memchr(p, '\n', (size_t)(body_end - p));
        const char *le = nl ? nl : body_end;
        if ((size_t)(le - p) >= 9 && memcmp(p, "duration:", 9) == 0) {
            found = p; found_end = le; break;
        }
        if (!nl) break;
        p = nl + 1;
    }
    if (found) {
        size_t prefix = (size_t)(found - plan);
        size_t suffix = (size_t)(plan + strlen(plan) - found_end);
        char *out = (char *)malloc(prefix + (size_t)fl + suffix + 1);
        if (!out) return NULL;
        memcpy(out, plan, prefix);
        memcpy(out + prefix, field, (size_t)fl);
        memcpy(out + prefix + (size_t)fl, found_end, suffix);
        out[prefix + (size_t)fl + suffix] = '\0';
        return out;
    }
    size_t blen = (size_t)(body_end - plan);
    while (blen > 0 && ace_ascii_space(plan[blen - 1])) blen--;
    size_t tail_len = strlen(tail);
    size_t need = blen + (blen ? 1 : 0) + (size_t)fl + 1 + tail_len + 1;
    char *out = (char *)malloc(need);
    if (!out) return NULL;
    size_t o = 0;
    memcpy(out, plan, blen); o = blen;
    if (blen) out[o++] = '\n';
    memcpy(out + o, field, (size_t)fl); o += (size_t)fl;
    out[o++] = '\n';
    memcpy(out + o, tail, tail_len); o += tail_len;
    out[o] = '\0';
    return out;
}

bool ace_lm_generate_ex(ace_lm *lm, const char *caption, const char *lyrics,
                        int seconds, uint64_t seed, int music_cap,
                        ace_lm_progress_fn progress, void *pctx,
                        ace_lm_result *res, cwick_error *err) {
    memset(res, 0, sizeof(*res));
    if (seconds < 1) seconds = 1;
    if (seconds > ACE_MAX_SECONDS) seconds = ACE_MAX_SECONDS;
    uint64_t plan_seed = seed ? seed : 42;
    uint64_t music_rng = plan_seed + 1;
    int64_t budget = (int64_t)seconds * ACE_MUSIC_HZ;
    if (music_cap > 0 && music_cap < budget) budget = music_cap;

    /* ---- prompt ---- */
    if (progress) progress(pctx, 0, 0, 0, 0.0);
    char *chat = ace_build_chat_prompt(caption, lyrics);
    if (!chat) { cwick_error_set(err, CWICK_ERR_MEMORY, "oom"); return false; }

    cwick_prof_ns();
    double t0 = (double)cwick_prof_ns() / 1e9;
    uint32_t *chat_ids = NULL;
    int64_t nchat = 0;
    int32_t *plan_ids = NULL, *recent = NULL;
    char *plan = NULL;
    bool ok = false, plan_done = false;
    if (!encode_text(lm, chat, &chat_ids, &nchat, err)) goto done;
    plan_ids = (int32_t *)malloc(sizeof(int32_t) * ACE_PLAN_CAP);
    recent = (int32_t *)malloc(sizeof(int32_t) * 4096);
    if (!plan_ids || !recent) { cwick_error_set(err, CWICK_ERR_MEMORY, "oom"); goto done; }

    ace_sampling plan_sp = {1.0f, 30, 0.9f, 1.0f, 0};
    for (int attempt = 0; attempt < 5; attempt++) {
        uint64_t prng = plan_seed + (uint64_t)attempt * 1000003ull;
        int nplan = 0, nrec = 0;
        bool stopped_think = false, failed = false;
        if (q35_model_forward(&lm->model, (const int32_t *)chat_ids, (int)nchat, 0,
                              lm->logits, err) != 0) { failed = true; break; }
        int64_t pos = nchat;
        for (int step = 0; step < ACE_PLAN_CAP; step++) {
            int32_t t = ace_pick(lm, &plan_sp, &prng, recent, nrec, 0, 0, 0,
                                 (int)lm->id_m0, (int)lm->id_mlast);
            if (t == (int32_t)lm->id_think) { stopped_think = true; break; }
            if (t == (int32_t)lm->id_eos || t == (int32_t)lm->id_im_end) break;
            plan_ids[nplan++] = t;
            if (nrec < 4096) recent[nrec++] = t;
            if (q35_model_forward(&lm->model, &t, 1, pos, lm->logits, err) != 0) {
                failed = true; break;
            }
            pos++;
            if (progress) {
                double frac = (double)(step + 1) / 256.0;
                if (frac > 0.99) frac = 0.99;
                progress(pctx, 0, nplan, 0, frac);
            }
        }
        if (failed) break;
        char *raw = NULL;
        if (cwick_tokenizer_decode(lm->tok, (const uint32_t *)plan_ids, nplan, &raw, err) != CWICK_OK) {
            failed = true; break;
        }
        if (!raw) { raw = strdup(""); if (!raw) { cwick_error_set(err, CWICK_ERR_MEMORY, "oom"); failed = true; break; } }
        bool complete = stopped_think || strstr(raw, "</think>") != NULL;
        if (!complete) { free(raw); continue; }
        plan = ace_close_plan(raw);
        if (!plan) { cwick_error_set(err, CWICK_ERR_MEMORY, "oom"); failed = true; break; }
        char *rewritten = ace_rewrite_plan_duration(plan, seconds);
        if (rewritten) { free(plan); plan = rewritten; }
        plan_done = true;
        if (progress) progress(pctx, 0, nplan, 0, 1.0);
        break;
    }
    free(chat_ids); chat_ids = NULL;
    free(plan_ids); plan_ids = NULL;
    free(recent); recent = NULL;
    if (!plan_done) {
        if (!err || !err->message[0])
            cwick_error_set(err, CWICK_ERR_CONTRACT, "ACE LM plan did not close after 5 attempts");
        goto done;
    }
    double t1 = (double)cwick_prof_ns() / 1e9;

    /* ---- music stage: prefix = chat + plan + "\n\n" ---- */
    {
        size_t cl = strlen(chat), pn = strlen(plan);
        char *prefix = (char *)malloc(cl + pn + 8);
        if (!prefix) { cwick_error_set(err, CWICK_ERR_MEMORY, "oom"); goto done; }
        memcpy(prefix, chat, cl);
        memcpy(prefix + cl, plan, pn);
        memcpy(prefix + cl + pn, "\n\n", 2);
        prefix[cl + pn + 2] = '\0';
        uint32_t *pid = NULL;
        int64_t pn2 = 0;
        bool enc = encode_text(lm, prefix, &pid, &pn2, err);
        free(prefix);
        if (!enc) goto done;
        if (q35_model_forward(&lm->model, (const int32_t *)pid, (int)pn2, 0, lm->logits, err) != 0) {
            free(pid); goto done;
        }
        free(pid);
        int64_t mpos = pn2;

        int32_t *music = (int32_t *)malloc(sizeof(int32_t) * (size_t)budget);
        int32_t *mrec = (int32_t *)malloc(sizeof(int32_t) * 1024);
        if (!music || !mrec) {
            free(music); free(mrec);
            cwick_error_set(err, CWICK_ERR_MEMORY, "oom");
            goto done;
        }
        ace_sampling mus_sp = {1.0f, 100, 0.95f, 1.2f, 50};
        int64_t count = 0; int mrec_n = 0;
        if (progress) progress(pctx, 1, 0, budget, 0.0);
        bool failed = false;
        for (int64_t step = 0; step < budget; step++) {
            int32_t t = ace_pick(lm, &mus_sp, &music_rng, mrec, mrec_n, 1,
                                 (int)lm->id_m0, (int)lm->id_mlast, 1, 0);
            if (t == (int32_t)lm->id_eos || t == (int32_t)lm->id_im_end) break;
            if (t < lm->id_m0 || t > lm->id_mlast) break;
            music[count++] = (int32_t)(t - lm->id_m0);
            if (mrec_n < 1024) mrec[mrec_n++] = t;
            if (q35_model_forward(&lm->model, &t, 1, mpos, lm->logits, err) != 0) {
                failed = true; break;
            }
            mpos++;
            if (progress && ((count % 8) == 0 || count == budget))
                progress(pctx, 1, count, budget, budget > 0 ? (double)count / (double)budget : 1.0);
        }
        free(mrec);
        if (failed) { free(music); goto done; }
        if (progress) progress(pctx, 1, count, budget, 1.0);
        double t2 = (double)cwick_prof_ns() / 1e9;
        res->music = music;
        res->music_count = count;
        res->plan = plan; plan = NULL;
        res->plan_seconds = t1 - t0;
        res->music_seconds = t2 - t1;
        ok = true;
    }
done:
    free(chat_ids);
    free(plan_ids);
    free(recent);
    free(chat);
    free(plan);
    return ok;
}

void ace_lm_result_free(ace_lm_result *res) {
    if (!res) return;
    free(res->plan);
    free(res->music);
    memset(res, 0, sizeof(*res));
}

typedef struct {
    char bpm[128];
    char caption[4096];
    char duration[128];
    char keyscale[256];
    char language[128];
    char timesignature[128];
} ace_plan_meta;

static void ace_trim_inplace(char *s) {
    size_t n = strlen(s);
    size_t a = 0;
    while (a < n && ace_ascii_space(s[a])) a++;
    size_t b = n;
    while (b > a && ace_ascii_space(s[b - 1])) b--;
    if (a > 0) memmove(s, s + a, b - a);
    s[b - a] = '\0';
}

static void ace_parse_plan_meta(const char *plan, ace_plan_meta *m) {
    memset(m, 0, sizeof(*m));
    if (!plan) return;
    const char *marker = strstr(plan, "</think>");
    const char *body_end = marker ? marker : plan + strlen(plan);
    char *active = NULL;
    size_t active_cap = 0;
    const char *p = plan;
    while (p < body_end) {
        const char *nl = (const char *)memchr(p, '\n', (size_t)(body_end - p));
        const char *le = nl ? nl : body_end;
        const char *c = p;
        while (c < le && (*c == ' ' || *c == '\t')) c++;
        const char *ce = le;
        while (ce > c && ace_ascii_space(ce[-1])) ce--;
        bool top = (c == p && c < ce);
        if (top) {
            const char *colon = NULL;
            for (const char *q = c; q < ce; q++) if (*q == ':') { colon = q; break; }
            bool handled = false;
            if (colon && colon > c && (size_t)(colon - c) <= 32) {
                bool keyok = true;
                for (const char *q = c; q < colon; q++) {
                    char ch = *q;
                    if (!((ch >= 'a' && ch <= 'z') || ch == '_')) { keyok = false; break; }
                }
                if (keyok) {
                    char key[40];
                    size_t kl = (size_t)(colon - c);
                    memcpy(key, c, kl); key[kl] = '\0';
                    active = NULL; active_cap = 0;
                    char *dst = NULL;
                    size_t cap = 0;
                    if (!strcmp(key, "bpm")) { dst = m->bpm; cap = sizeof m->bpm; }
                    else if (!strcmp(key, "caption")) { dst = m->caption; cap = sizeof m->caption; }
                    else if (!strcmp(key, "duration")) { dst = m->duration; cap = sizeof m->duration; }
                    else if (!strcmp(key, "keyscale")) { dst = m->keyscale; cap = sizeof m->keyscale; }
                    else if (!strcmp(key, "language")) { dst = m->language; cap = sizeof m->language; }
                    else if (!strcmp(key, "timesignature")) { dst = m->timesignature; cap = sizeof m->timesignature; }
                    if (dst) {
                        active = dst; active_cap = cap;
                        const char *v = colon + 1;
                        while (v < ce && (*v == ' ' || *v == '\t')) v++;
                        size_t vl = (size_t)(ce - v);
                        if (vl >= 2 && ((v[0] == '"' && v[vl - 1] == '"') ||
                                        (v[0] == '\'' && v[vl - 1] == '\''))) {
                            v++; vl -= 2;
                        }
                        if (vl >= cap) vl = cap - 1;
                        memcpy(dst, v, vl); dst[vl] = '\0';
                        if (!strcmp(dst, ">") || !strcmp(dst, "|")) dst[0] = '\0';
                    }
                    handled = true;
                }
            }
            if (handled) {
                if (nl) p = nl + 1; else break;
                continue;
            }
            active = NULL; active_cap = 0;
        } else if (active && active_cap > 0 && c < ce) {
            /* YAML plain-scalar continuation lines fold with a single space. */
            size_t cur = strlen(active);
            size_t add = (size_t)(ce - c);
            if (cur > 0 && cur + 1 < active_cap) active[cur++] = ' ';
            if (cur >= active_cap) cur = active_cap - 1;
            if (add > active_cap - 1 - cur) add = active_cap - 1 - cur;
            memcpy(active + cur, c, add);
            active[cur + add] = '\0';
        }
        if (!nl) break;
        p = nl + 1;
    }
    ace_trim_inplace(m->bpm);
    ace_trim_inplace(m->caption);
    ace_trim_inplace(m->duration);
    ace_trim_inplace(m->keyscale);
    ace_trim_inplace(m->language);
    ace_trim_inplace(m->timesignature);
}

static bool ace_meta_missing(const char *s) {
    return !s[0] || !strcmp(s, "-1") || !strcmp(s, "None") || !strcmp(s, "none") ||
           !strcmp(s, "null") || !strcmp(s, "N/A");
}

static void ace_meta_normalize(char *s) {
    ace_trim_inplace(s);
    if (ace_meta_missing(s)) memcpy(s, "N/A", 4);
}

static void ace_remove_substring(char *s, const char *needle) {
    size_t nl = strlen(needle);
    if (!nl) return;
    char *p;
    while ((p = strstr(s, needle)) != NULL) {
        memmove(p, p + nl, strlen(p + nl) + 1);
    }
}

static bool ace_caption_usable(const char *s) {
    if (!s || !s[0]) return false;
    return strcasecmp(s, "n/a") != 0 && strcasecmp(s, "none") != 0 && strcasecmp(s, "null") != 0;
}

static int lyrics_has_words(const char *ly) {
    /* Remove complete [..] tag sections, then ask whether anything non-blank
     * remains (an unmatched '[' is ordinary text, as is text inside tags). */
    for (const char *p = ly; p && *p;) {
        if (*p == '[') {
            const char *close = strchr(p + 1, ']');
            if (close) { p = close + 1; continue; }
        }
        if (*p != ' ' && *p != '\n' && *p != '\t' && *p != '\r') return 1;
        p++;
    }
    return 0;
}

static uint32_t ace_utf8_cp(const unsigned char **pp) {
    const unsigned char *p = *pp;
    uint32_t c = *p++;
    if (c < 0x80) { *pp = p; return c; }
    int extra = (c & 0xE0) == 0xC0 ? 1 : (c & 0xF0) == 0xE0 ? 2 :
                (c & 0xF8) == 0xF0 ? 3 : 0;
    if (extra == 0) { *pp = p; return 0xFFFD; }
    uint32_t cp = c & ((1u << (6 - extra)) - 1u);
    for (int i = 0; i < extra; i++) {
        if ((p[i] & 0xC0) != 0x80) { *pp = p; return 0xFFFD; }
        cp = (cp << 6) | (uint32_t)(p[i] & 0x3F);
    }
    *pp = p + extra;
    return cp;
}

/* Script heuristic for a vocal language when the plan does not name a usable
 * code: kana/hangul/han resolve the CJK languages, and the remaining common
 * writing systems resolve their primary language; Latin text falls back to en. */
static const char *ace_lyric_language(const char *lyrics) {
    int kana = 0, hangul = 0, han = 0, cyr = 0, ukr = 0, sr = 0;
    int arabic = 0, hebrew = 0, thai = 0, deva = 0, beng = 0, tamil = 0;
    int telugu = 0, gurmukhi = 0, greek = 0;
    const unsigned char *p = (const unsigned char *)(lyrics ? lyrics : "");
    while (*p) {
        uint32_t cp = ace_utf8_cp(&p);
        if ((cp >= 0x3040 && cp <= 0x30FF) || (cp >= 0x31F0 && cp <= 0x31FF) ||
            (cp >= 0xFF66 && cp <= 0xFF9F)) kana++;
        else if ((cp >= 0x1100 && cp <= 0x11FF) || (cp >= 0x3130 && cp <= 0x318F) ||
                 (cp >= 0xAC00 && cp <= 0xD7AF)) hangul++;
        else if ((cp >= 0x3400 && cp <= 0x4DBF) || (cp >= 0x4E00 && cp <= 0x9FFF) ||
                 (cp >= 0xF900 && cp <= 0xFAFF) || (cp >= 0x20000 && cp <= 0x2FA1F)) han++;
        else if (cp >= 0x0400 && cp <= 0x052F) {
            cyr++;
            if (cp == 0x0404 || cp == 0x0406 || cp == 0x0407 || cp == 0x0490 ||
                cp == 0x0454 || cp == 0x0456 || cp == 0x0457 || cp == 0x0491) ukr++;
            if (cp == 0x0402 || cp == 0x0408 || cp == 0x0409 || cp == 0x040A ||
                cp == 0x040B || cp == 0x040F || cp == 0x0452 || cp == 0x0458 ||
                cp == 0x0459 || cp == 0x045A || cp == 0x045B || cp == 0x045F) sr++;
        }
        else if (cp >= 0x0600 && cp <= 0x06FF) arabic++;
        else if (cp >= 0x0590 && cp <= 0x05FF) hebrew++;
        else if (cp >= 0x0E00 && cp <= 0x0E7F) thai++;
        else if (cp >= 0x0900 && cp <= 0x097F) deva++;
        else if (cp >= 0x0980 && cp <= 0x09FF) beng++;
        else if (cp >= 0x0B80 && cp <= 0x0BFF) tamil++;
        else if (cp >= 0x0C00 && cp <= 0x0C7F) telugu++;
        else if (cp >= 0x0A00 && cp <= 0x0A7F) gurmukhi++;
        else if (cp >= 0x0370 && cp <= 0x03FF) greek++;
    }
    if (kana > 0) return "ja";
    if (hangul > 0) return "ko";
    if (han > 0) return "zh";
    if (thai > 0) return "th";
    if (arabic > 0) return "ar";
    if (hebrew > 0) return "he";
    if (deva > 0) return "hi";
    if (beng > 0) return "bn";
    if (tamil > 0) return "ta";
    if (telugu > 0) return "te";
    if (gurmukhi > 0) return "pa";
    if (greek > 0) return "el";
    if (cyr > 0) {
        if (ukr * 8 >= cyr) return "uk";
        if (sr * 8 >= cyr) return "sr";
        return "ru";
    }
    return "en";
}

void ace_condition_texts(const char *plan, const char *caption, const char *lyrics,
                         int seconds, char **prompt_out, char **lyric_out) {
    ace_plan_meta meta;
    ace_parse_plan_meta(plan, &meta);
    ace_meta_normalize(meta.bpm);
    ace_meta_normalize(meta.keyscale);
    ace_meta_normalize(meta.timesignature);
    if (strcmp(meta.timesignature, "N/A") != 0) {
        ace_remove_substring(meta.timesignature, "time signature");
        ace_trim_inplace(meta.timesignature);
        if (!meta.timesignature[0]) memcpy(meta.timesignature, "N/A", 4);
    }
    char dur[64];
    if (seconds > 0) snprintf(dur, sizeof dur, "%d", seconds);
    else if (meta.duration[0] && strcmp(meta.duration, "N/A") != 0)
        snprintf(dur, sizeof dur, "%s", meta.duration);
    else snprintf(dur, sizeof dur, "N/A");

    char lang_first[64] = "";
    if (meta.language[0]) {
        const char *comma = strchr(meta.language, ',');
        size_t n = comma ? (size_t)(comma - meta.language) : strlen(meta.language);
        if (n >= sizeof lang_first) n = sizeof lang_first - 1;
        memcpy(lang_first, meta.language, n);
        lang_first[n] = '\0';
        ace_trim_inplace(lang_first);
    }
    char lcode[64];
    if (!lyrics_has_words(lyrics)) snprintf(lcode, sizeof lcode, "zxx");
    else if (lang_first[0] && strcmp(lang_first, "unknown") && strcmp(lang_first, "und") &&
             strcmp(lang_first, "zxx") && strcmp(lang_first, "None") &&
             strcmp(lang_first, "none") && strcmp(lang_first, "null") &&
             strcmp(lang_first, "N/A"))
        snprintf(lcode, sizeof lcode, "%s", lang_first);
    else snprintf(lcode, sizeof lcode, "%s", ace_lyric_language(lyrics));

    const char *cap = (meta.caption[0] && ace_caption_usable(meta.caption))
                          ? meta.caption
                          : ((caption && *caption) ? caption : "instrumental music");
    const char *ly = lyrics ? lyrics : "";
    size_t plen = strlen(cap) + strlen(meta.bpm) + strlen(meta.timesignature) +
                  strlen(meta.keyscale) + sizeof(dur) + 512;
    char *pt = (char *)malloc(plen);
    char *lt = (char *)malloc(strlen(ly) + strlen(lcode) + 128);
    if (!pt || !lt) {
        free(pt); free(lt);
        *prompt_out = NULL; *lyric_out = NULL;
        return;
    }
    snprintf(pt, plen,
        "# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n"
        "# Caption\n%s\n\n# Metas\n- bpm: %s\n- timesignature: %s\n- keyscale: %s\n"
        "- duration: %s seconds\n<|endoftext|>\n",
        cap, meta.bpm, meta.timesignature, meta.keyscale, dur);
    snprintf(lt, strlen(ly) + strlen(lcode) + 128,
        "# Languages\n%s\n\n# Lyric\n%s<|endoftext|>\n", lcode, ly);
    *prompt_out = pt;
    *lyric_out = lt;
}


bool ace_lm_selftest(void) {
    bool ok = true;
#define ACE_THINK_CLOSE "</" "think>"
    /* Instrumental lyric classifier: only whole-line bracket tags count. */
    if (ace_is_instrumental_lyric("[Verse]\nla la")) ok = false;
    if (!ace_is_instrumental_lyric("[00:12] [Verse]")) ok = false;
    if (!ace_is_instrumental_lyric("[*]")) ok = false;
    if (!ace_is_instrumental_lyric("[ * ]")) ok = false;
    if (ace_is_instrumental_lyric("[]")) ok = false;
    if (ace_is_instrumental_lyric("[Verse] []")) ok = false;
    if (ace_is_instrumental_lyric("[Verse] words")) ok = false;

    /* Chat prompt: trimmed caption, folded CRLF/blank lines, fixed chat
     * framing and the Reference/use_abc suffix. */
    char *chat = ace_build_chat_prompt("  warm ballad  ", "  Line one \r\n\r\n Line two\r\n");
    const char *expect_chat =
        "<|im_start|>system\n# Instruction\nGenerate audio semantic tokens based on the given conditions:<|im_end|>\n"
        "<|im_start|>user\n# Caption\nwarm ballad\n\n# Lyric\nLine one\n\nLine two\n\n\n"
        "# Reference\nnone\nuse_abc: false<|im_end|>\n<|im_start|>assistant\n";
    if (!chat || strcmp(chat, expect_chat) != 0) ok = false;
    free(chat);
    chat = ace_build_chat_prompt("calm piano", "[Verse]\r\n[Chorus]");
    if (!chat || strstr(chat, "# Lyric\n[Instrumental]\n\n\n# Reference\nnone\nuse_abc: false") == NULL)
        ok = false;
    free(chat);
    chat = ace_build_chat_prompt("", "");
    if (!chat || strstr(chat, "# Caption\ninstrumental music\n\n# Lyric\n[Instrumental]\n") == NULL)
        ok = false;
    free(chat);

    /* The 4096-character prompt cap runs over the caption+lyric body only. */
    {
        char *longcap = (char *)malloc(5002);
        if (!longcap) return false;
        memset(longcap, 'a', 5001);
        longcap[5001] = '\0';
        chat = ace_build_chat_prompt(longcap, "la");
        const char *sys = "<|im_start|>system\n# Instruction\nGenerate audio semantic tokens based on the given conditions:<|im_end|>\n<|im_start|>user\n";
        const char *ref = "\n\n# Reference\nnone\nuse_abc: false";
        const char *tail = "<|im_end|>\n<|im_start|>assistant\n";
        size_t want = strlen(sys) + 4096u + strlen(ref) + strlen(tail);
        if (!chat || strlen(chat) != want || strncmp(chat, sys, strlen(sys)) != 0)
            ok = false;
        free(chat);
        free(longcap);
    }

    /* Plan duration rewrite preserves caption wrapping and the close marker. */
    const char *plan_wrapped =
        "bpm: 92\n"
        "caption: A warm ballad\n"
        "  with a long\n"
        "  wrapped line\n"
        "duration: 160\n"
        "keyscale: F minor\n"
        "language: unknown\n"
        "timesignature: time signature 4\n" ACE_THINK_CLOSE;
    char *rw = ace_rewrite_plan_duration(plan_wrapped, 180);
    const char *rw_want =
        "bpm: 92\n"
        "caption: A warm ballad\n"
        "  with a long\n"
        "  wrapped line\n"
        "duration: 180\n"
        "keyscale: F minor\n"
        "language: unknown\n"
        "timesignature: time signature 4\n" ACE_THINK_CLOSE;
    if (!rw || strcmp(rw, rw_want) != 0) ok = false;
    free(rw);
    const char *plan_nodur = "bpm: 100\ncaption: Slow song\n" ACE_THINK_CLOSE;
    rw = ace_rewrite_plan_duration(plan_nodur, 45);
    const char *rw_nodur = "bpm: 100\ncaption: Slow song\nduration: 45\n" ACE_THINK_CLOSE;
    if (!rw || strcmp(rw, rw_nodur) != 0) ok = false;
    free(rw);
    rw = ace_rewrite_plan_duration("bpm: 100\ncaption: X\n", 30);
    if (!rw || strcmp(rw, "bpm: 100\ncaption: X\nduration: 30\n") != 0) ok = false;
    free(rw);

    /* Text conditions: wrapped meta caption and timesignature normalization,
     * duration from the request, and Chinese script fallback to zh. */
    const char *lyrics_zh = "\xE8\x90\xBD\xE5\x8F\xB6\xE5\xBD\x92\xE6\xA0\xB9\xEF\xBC\x8C\xE5\xAD\xA4\xE5\x8D\x95\xE4\xBC\xBC\xE4\xB8\x8D\xE6\x88\x90\xE5\x85\xA8\n"
                            "\xE4\xBD\xA0\xE6\x8A\x8A\xE7\xBA\xA2\xE8\xB1\x86\xE8\xB5\xA0\xE6\x88\x91";
    char *prompt = NULL, *lyric_prompt = NULL;
    ace_condition_texts(plan_wrapped, "User caption", lyrics_zh, 180, &prompt, &lyric_prompt);
    const char *prompt_want =
        "# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n"
        "# Caption\nA warm ballad with a long wrapped line\n\n"
        "# Metas\n- bpm: 92\n- timesignature: 4\n- keyscale: F minor\n"
        "- duration: 180 seconds\n<|endoftext|>\n";
    const char *lyric_want =
        "# Languages\nzh\n\n# Lyric\n"
        "\xE8\x90\xBD\xE5\x8F\xB6\xE5\xBD\x92\xE6\xA0\xB9\xEF\xBC\x8C\xE5\xAD\xA4\xE5\x8D\x95\xE4\xBC\xBC\xE4\xB8\x8D\xE6\x88\x90\xE5\x85\xA8\n"
        "\xE4\xBD\xA0\xE6\x8A\x8A\xE7\xBA\xA2\xE8\xB1\x86\xE8\xB5\xA0\xE6\x88\x91<|endoftext|>\n";
    if (!prompt || strcmp(prompt, prompt_want) != 0) ok = false;
    if (!lyric_prompt || strcmp(lyric_prompt, lyric_want) != 0) ok = false;
    free(prompt); free(lyric_prompt);

    /* Script fallback picks a reasonable vocal code when the plan omits one. */
    struct { const char *ly; const char *lang; } langs[] = {
        {"\xE3\x81\x93\xE3\x82\x93\xE3\x81\xAB\xE3\x81\xA1\xE3\x81\xAF\xE4\xB8\x96\xE7\x95\x8C", "ja"},
        {"\xEC\x95\x88\xEB\x85\x95\xED\x95\x98\xEC\x84\xB8\xEC\x9A\x94", "ko"},
        {"\xE4\xBD\xA0\xE5\xA5\xBD\xE4\xB8\x96\xE7\x95\x8C", "zh"},
        {"Hello world", "en"},
        {"\xD0\x9F\xD1\x80\xD0\xB8\xD0\xB2\xD0\xB5\xD1\x82 \xD0\xBC\xD0\xB8\xD1\x80", "ru"},
        {"\xE0\xB8\xAA\xE0\xB8\xA7\xE0\xB8\xB1\xE0\xB8\xAA\xE0\xB8\x94\xE0\xB8\xB5", "th"},
    };
    for (size_t i = 0; i < sizeof(langs) / sizeof(langs[0]); i++) {
        char plan[128];
        snprintf(plan, sizeof plan, "bpm: 100\ncaption: Test\nlanguage: unknown\n%s", ACE_THINK_CLOSE);
        char *p1 = NULL, *l1 = NULL;
        ace_condition_texts(plan, "Test caption", langs[i].ly, 30, &p1, &l1);
        char want[64];
        snprintf(want, sizeof want, "# Languages\n%s\n\n# Lyric\n", langs[i].lang);
        if (!l1 || strncmp(l1, want, strlen(want)) != 0) ok = false;
        free(p1); free(l1);
    }

    /* Explicit plan language wins; instrumental lyrics force zxx. */
    {
        const char *plan_lang = "bpm: 100\ncaption: Test\nlanguage: zh, en\n" ACE_THINK_CLOSE;
        char *p1 = NULL, *l1 = NULL;
        ace_condition_texts(plan_lang, "Test caption", lyrics_zh, 30, &p1, &l1);
        const char *zhpfx = "# Languages\nzh\n\n# Lyric\n";
        if (!l1 || strncmp(l1, zhpfx, strlen(zhpfx)) != 0) ok = false;
        free(p1); free(l1);
        const char *plan_un = "bpm: 100\ncaption: Test\nlanguage: unknown\n" ACE_THINK_CLOSE;
        ace_condition_texts(plan_un, "Test caption", "[Verse]\n[Chorus]", 30, &p1, &l1);
        if (!l1 || strcmp(l1, "# Languages\nzxx\n\n# Lyric\n[Verse]\n[Chorus]<|endoftext|>\n") != 0)
            ok = false;
        free(p1); free(l1);
    }

    /* Missing metadata becomes N/A, blank timesignature N/A, and a long
     * caption fallback must not truncate the closing <|endoftext|>. */
    {
        const char *plan_missing =
            "bpm: 128\nkeyscale:\nlanguage: N/A\ntimesignature: time signature\n" ACE_THINK_CLOSE;
        char *p1 = NULL, *l1 = NULL;
        ace_condition_texts(plan_missing, "Fallback caption", "hello world", 30, &p1, &l1);
        if (!p1 || strstr(p1, "# Caption\nFallback caption\n\n# Metas\n- bpm: 128\n"
                             "- timesignature: N/A\n- keyscale: N/A\n- duration: 30 seconds\n<|endoftext|>\n") == NULL)
            ok = false;
        const char *enpfx = "# Languages\nen\n\n# Lyric\n";
        if (!l1 || strncmp(l1, enpfx, strlen(enpfx)) != 0) ok = false;
        free(p1); free(l1);

        char *longcap = (char *)malloc(4097);
        if (!longcap) return false;
        memset(longcap, 'k', 4096);
        longcap[4096] = '\0';
        const char *plan_long = "bpm: 120\ncaption: N/A\nlanguage: en\n" ACE_THINK_CLOSE;
        ace_condition_texts(plan_long, longcap, "la la", 10, &p1, &l1);
        if (!p1) ok = false;
        else {
            const char *capstart = strstr(p1, "# Caption\n");
            const char *metas = strstr(p1, "\n\n# Metas\n");
            if (!capstart || !metas || (size_t)(metas - (capstart + 10)) != 4096u)
                ok = false;
            size_t plen = strlen(p1);
            if (plen < 14 || strcmp(p1 + plen - 14, "<|endoftext|>\n") != 0) ok = false;
        }
        free(p1); free(l1);
        free(longcap);
    }
#undef ACE_THINK_CLOSE
    return ok;
}

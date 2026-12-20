/* nc_tok.c — Tekken (Mistral) tokenizer.
 *
 * tekken.json carries every mergeable piece as raw bytes with an explicit
 * rank (the merge priority), a list of special tokens (ids 0..n_special-1,
 * ordinary pieces start at n_special + rank), and a pretokenizer pattern.
 * Only the checkpoint's own pattern is implemented: the scanner below is a
 * direct matcher for its eight alternatives, evaluated in order, using
 * Unicode general-category ranges from nc_unicode.h. */
#include "nc_tok.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "json.h"
#include "nc_unicode.h"
#include "util.h"

/* ------------------------------------------------------------------ */
/* Unicode category predicates over the generated range tables        */
/* ------------------------------------------------------------------ */
static int in_ranges(const nc_urange *r, int n, uint32_t cp) {
    int lo = 0, hi = n - 1;
    while (lo <= hi) {
        int mid = (lo + hi) >> 1;
        if (cp < r[mid].lo) hi = mid - 1;
        else if (cp > r[mid].hi) lo = mid + 1;
        else return 1;
    }
    return 0;
}
static int cp_lu(uint32_t c) { return in_ranges(nc_LU, NC_LU_N, c); }
static int cp_ll(uint32_t c) { return in_ranges(nc_LL, NC_LL_N, c); }
static int cp_lt(uint32_t c) { return in_ranges(nc_LT, NC_LT_N, c); }
static int cp_lm(uint32_t c) { return in_ranges(nc_LM, NC_LM_N, c); }
static int cp_lo(uint32_t c) { return in_ranges(nc_LO, NC_LO_N, c); }
static int cp_m(uint32_t c) { return in_ranges(nc_M, NC_M_N, c); }
static int cp_n(uint32_t c) { return in_ranges(nc_N, NC_N_N, c); }
static int cp_ws(uint32_t c) { return in_ranges(nc_WS, NC_WS_N, c); }
static int cp_L(uint32_t c) { return cp_lu(c) || cp_ll(c) || cp_lt(c) || cp_lm(c) || cp_lo(c); }
/* [\p{Lu}\p{Lt}\p{Lm}\p{Lo}] */
static int cp_U(uint32_t c) { return cp_lu(c) || cp_lt(c) || cp_lm(c) || cp_lo(c); }
/* [\p{Ll}\p{Lm}\p{Lo}] */
static int cp_LW(uint32_t c) { return cp_ll(c) || cp_lm(c) || cp_lo(c); }
static int cp_U2(uint32_t c) { return cp_U(c) || cp_m(c); }
static int cp_LW2(uint32_t c) { return cp_LW(c) || cp_m(c); }

/* Decode UTF-8; returns code points consumed and sets *cplen. Invalid bytes
 * map to their own value so the scanner can still make progress. */
static uint32_t utf8_get(const unsigned char *s, size_t n, size_t i, size_t *cplen) {
    unsigned char c = s[i];
    if (c < 0x80) { *cplen = 1; return c; }
    if ((c & 0xE0) == 0xC0 && i + 1 < n && (s[i + 1] & 0xC0) == 0x80) {
        *cplen = 2;
        return ((uint32_t)(c & 0x1F) << 6) | (uint32_t)(s[i + 1] & 0x3F);
    }
    if ((c & 0xF0) == 0xE0 && i + 2 < n && (s[i + 1] & 0xC0) == 0x80 &&
        (s[i + 2] & 0xC0) == 0x80) {
        *cplen = 3;
        return ((uint32_t)(c & 0x0F) << 12) | ((uint32_t)(s[i + 1] & 0x3F) << 6) |
               (uint32_t)(s[i + 2] & 0x3F);
    }
    if ((c & 0xF8) == 0xF0 && i + 3 < n && (s[i + 1] & 0xC0) == 0x80 &&
        (s[i + 2] & 0xC0) == 0x80 && (s[i + 3] & 0xC0) == 0x80) {
        *cplen = 4;
        return ((uint32_t)(c & 0x07) << 18) | ((uint32_t)(s[i + 1] & 0x3F) << 12) |
               ((uint32_t)(s[i + 2] & 0x3F) << 6) | (uint32_t)(s[i + 3] & 0x3F);
    }
    *cplen = 1;
    return c;
}

/* ------------------------------------------------------------------ */
/* Tokenizer state                                                     */
/* ------------------------------------------------------------------ */
struct nc_tok {
    int64_t vocab_size;     /* total ids (special + vocab) */
    int64_t n_special;
    int64_t n_vocab;        /* mergeable pieces */
    /* specials indexed by id (0..n_special-1) */
    char **sp_text;
    /* vocab ranks 0..n_vocab-1: bytes live in blob */
    char *blob;
    size_t blob_len;
    uint32_t *rk_off;
    uint32_t *rk_len;
    /* byte-string -> rank, open addressing */
    uint32_t *h_idx;        /* rank+1, 0 empty */
    uint32_t h_mask;
};

static uint64_t fnv1a(const char *s, size_t n) {
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; i++) {
        h ^= (unsigned char)s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static int rank_of(const nc_tok *t, const char *s, size_t n) {
    uint64_t h = fnv1a(s, n);
    uint32_t slot = (uint32_t)(h ^ (h >> 32)) & t->h_mask;
    for (;;) {
        uint32_t v = t->h_idx[slot];
        if (!v) return -1;
        uint32_t r = v - 1;
        if (t->rk_len[r] == n && memcmp(t->blob + t->rk_off[r], s, n) == 0)
            return (int)r;
        slot = (slot + 1) & t->h_mask;
    }
}

static void h_insert(nc_tok *t, uint32_t rank) {
    const char *s = t->blob + t->rk_off[rank];
    size_t n = t->rk_len[rank];
    uint64_t h = fnv1a(s, n);
    uint32_t slot = (uint32_t)(h ^ (h >> 32)) & t->h_mask;
    while (t->h_idx[slot]) slot = (slot + 1) & t->h_mask;
    t->h_idx[slot] = rank + 1;
}

/* Merge two adjacent ranks through the vocabulary. Uses a stack buffer for
 * the concatenated bytes (tokens are short; fall back to heap above that). */
static int merge_pair(const nc_tok *t, int a, int b) {
    size_t la = t->rk_len[a], lb = t->rk_len[b];
    size_t n = la + lb;
    char tmp[1024];
    char *buf = tmp;
    if (n > sizeof(tmp)) buf = cwick_xmalloc(n);
    memcpy(buf, t->blob + t->rk_off[a], la);
    memcpy(buf + la, t->blob + t->rk_off[b], lb);
    int r = rank_of(t, buf, n);
    if (buf != tmp) free(buf);
    return r;
}

/* ------------------------------------------------------------------ */
/* Pre-tokenizer                                                        */
/* ------------------------------------------------------------------ */
static int is_x(uint32_t c) { return !(c == '\r' || c == '\n' || cp_L(c) || cp_n(c)); }
static int is_crlf(uint32_t c) { return c == '\r' || c == '\n'; }
static int is_punct_e(uint32_t c) { return !cp_ws(c) && !cp_L(c) && !cp_n(c); }

typedef struct { const uint32_t *cp; int64_t n; } cps;

static int64_t match_A(const cps *s, int64_t i) {
    int64_t n = s->n;
    int xlen_max = is_x(s->cp[i]) ? 1 : 0;
    for (int xlen = xlen_max; xlen >= 0; xlen--) {
        if (xlen == 1 && xlen_max == 0) continue;
        int64_t p = i + xlen;
        int64_t p1 = p;
        while (p1 < n && cp_U2(s->cp[p1])) p1++;
        int64_t p2 = p1;
        while (p2 < n && cp_LW2(s->cp[p2])) p2++;
        if (p2 > p1) return p2 - i;
        if (p1 > p) {
            int64_t j = p1 - 1;
            while (j >= p && !cp_LW2(s->cp[j])) j--;
            if (j >= p) return j + 1 - i;
        }
        if (xlen == 0) break;
    }
    return 0;
}
static int64_t match_B(const cps *s, int64_t i) {
    int64_t n = s->n;
    int xlen_max = is_x(s->cp[i]) ? 1 : 0;
    for (int xlen = xlen_max; xlen >= 0; xlen--) {
        if (xlen == 1 && xlen_max == 0) continue;
        int64_t p = i + xlen;
        int64_t p1 = p;
        while (p1 < n && cp_U2(s->cp[p1])) p1++;
        if (p1 == p) { if (xlen == 0) break; continue; }
        int64_t p2 = p1;
        while (p2 < n && cp_LW2(s->cp[p2])) p2++;
        return p2 - i;
    }
    return 0;
}
static int64_t match_C(const cps *s, int64_t i) {
    int64_t r = 0;
    while (i + r < s->n && cp_n(s->cp[i + r])) r++;
    if (!r) return 0;
    int64_t k = r % 3;
    if (k == 0) k = 3;
    if (k > r) k = r;
    return k;
}
static int64_t match_D(const cps *s, int64_t i) {
    int64_t r = 0;
    while (i + r < s->n && r < 2 && cp_n(s->cp[i + r])) r++;
    return r;
}
static int64_t match_E(const cps *s, int64_t i) {
    int64_t n = s->n;
    for (int x = (s->cp[i] == ' ') ? 1 : 0; x >= 0; x--) {
        int64_t p = i + x;
        int64_t p1 = p;
        while (p1 < n && is_punct_e(s->cp[p1])) p1++;
        if (p1 == p) { if (x == 0) break; continue; }
        int64_t p2 = p1;
        while (p2 < n && (is_crlf(s->cp[p2]) || s->cp[p2] == '/')) p2++;
        return p2 - i;
    }
    return 0;
}
static int64_t match_F(const cps *s, int64_t i) {
    int64_t p = i;
    while (p < s->n && cp_ws(s->cp[p])) p++;
    int64_t j = p - 1;
    while (j >= i && !is_crlf(s->cp[j])) j--;
    if (j < i) return 0;
    return j + 1 - i;
}
static int64_t match_G(const cps *s, int64_t i) {
    int64_t p = i;
    while (p < s->n && cp_ws(s->cp[p])) p++;
    if (p == i) return 0;
    if (p == s->n) return p - i;
    if (p - i >= 2) return p - i - 1;
    return 0;
}
static int64_t match_H(const cps *s, int64_t i) {
    int64_t p = i;
    while (p < s->n && cp_ws(s->cp[p])) p++;
    return p - i;
}

static int64_t next_piece(const cps *s, int64_t i) {
    int64_t len;
    if ((len = match_A(s, i)) > 0) return len;
    if ((len = match_B(s, i)) > 0) return len;
    if ((len = match_C(s, i)) > 0) return len;
    if ((len = match_D(s, i)) > 0) return len;
    if ((len = match_E(s, i)) > 0) return len;
    if ((len = match_F(s, i)) > 0) return len;
    if ((len = match_G(s, i)) > 0) return len;
    if ((len = match_H(s, i)) > 0) return len;
    return 1;
}

/* BPE over one pretokenized byte range. Appends 1000+rank ids. */
typedef struct { uint32_t *v; int64_t n, cap; } u32vec;
static void u32_push(u32vec *a, uint32_t x) {
    if (a->n == a->cap) {
        a->cap = a->cap ? a->cap * 2 : 64;
        a->v = cwick_xrealloc(a->v, (size_t)a->cap * sizeof(uint32_t));
    }
    a->v[a->n++] = x;
}

static void bpe_chunk(const nc_tok *t, const char *bytes, size_t len,
                      u32vec *out) {
    /* stack scratch for the common short chunk */
    uint32_t sbuf[256];
    uint32_t *r = len <= 256 ? sbuf : cwick_xmalloc(len * sizeof(uint32_t));
    int64_t n = 0;
    /* BPE starts from single bytes: every byte has a vocabulary rank. */
    for (size_t i = 0; i < len; i++) {
        int rk = rank_of(t, bytes + i, 1);
        if (rk < 0) continue;
        r[n++] = (uint32_t)rk;
    }
    for (;;) {
        int best = -1, best_rank = 0x7fffffff;
        for (int64_t k = 0; k + 1 < n; k++) {
            int m = merge_pair(t, (int)r[k], (int)r[k + 1]);
            if (m >= 0 && m < best_rank) { best_rank = m; best = (int)k; }
        }
        if (best < 0) break;
        r[best] = (uint32_t)best_rank;
        memmove(&r[best + 1], &r[best + 2], (size_t)(n - best - 2) * sizeof(uint32_t));
        n--;
    }
    for (int64_t k = 0; k < n; k++) u32_push(out, (uint32_t)(t->n_special + r[k]));
    if (r != sbuf) free(r);
}

int nc_tok_encode(const nc_tok *t, const char *s, size_t len, uint32_t **out,
                  int64_t *nout) {
    /* Decode to code points once. */
    int64_t ncp = 0;
    uint32_t *cp = cwick_xmalloc((len + 1) * sizeof(uint32_t));
    size_t *boff = cwick_xmalloc((len + 2) * sizeof(size_t));
    size_t i = 0;
    while (i < len) {
        size_t cl = 1;
        boff[ncp] = i;
        cp[ncp++] = utf8_get((const unsigned char *)s, len, i, &cl);
        i += cl;
    }
    boff[ncp] = len;
    cps c = { cp, ncp };
    u32vec v = { 0 };
    int64_t p = 0;
    while (p < ncp) {
        int64_t k = next_piece(&c, p);
        size_t b0 = boff[p], b1 = boff[p + k];
        bpe_chunk(t, s + b0, b1 - b0, &v);
        p += k;
    }
    free(cp);
    free(boff);
    *out = v.v;
    *nout = v.n;
    return 0;
}

int nc_tok_encode_ext(const nc_tok *t, const char *s, size_t len, uint32_t **out,
                      int64_t *nout, int recognize_special) {
    if (!recognize_special) return nc_tok_encode(t, s, len, out, nout);
    /* Split the string at special-token literals and BPE each ordinary run. */
    u32vec v = { 0 };
    size_t seg = 0, i = 0;
    while (i < len) {
        size_t sl = 0;
        int64_t sid = nc_tok_special_match(t, s, len, i, &sl);
        if (sid < 0 || sl == 0) { i++; continue; }
        if (i > seg) {
            u32vec piece = { 0 };
            nc_tok_encode(t, s + seg, i - seg, &piece.v, &piece.n);
            for (int64_t k = 0; k < piece.n; k++) u32_push(&v, piece.v[k]);
            free(piece.v);
        }
        u32_push(&v, (uint32_t)sid);
        i += sl;
        seg = i;
    }
    if (seg < len || !v.v) {
        u32vec piece = { 0 };
        nc_tok_encode(t, s + seg, len - seg, &piece.v, &piece.n);
        for (int64_t k = 0; k < piece.n; k++) u32_push(&v, piece.v[k]);
        free(piece.v);
    }
    *out = v.v;
    *nout = v.n;
    return 0;
}

int64_t nc_tok_special_match(const nc_tok *t, const char *s, size_t n, size_t pos,
                             size_t *slen) {
    if (slen) *slen = 0;
    if (pos >= n) return -1;
    char c = s[pos];
    if (c != '<' && c != '[') return -1;
    int64_t best = -1;
    size_t best_len = 0;
    for (int64_t i = 0; i < t->n_special; i++) {
        const char *sp = t->sp_text[i];
        if (!sp || sp[0] != c) continue;
        size_t l = strlen(sp);
        if (l <= best_len || pos + l > n) continue;
        if (memcmp(sp, s + pos, l) == 0) { best = i; best_len = l; }
    }
    if (best >= 0 && slen) *slen = best_len;
    return best;
}

int64_t nc_tok_special_count(const nc_tok *t) { return t->n_special; }

const char *nc_tok_special_text(const nc_tok *t, int64_t id) {
    if (id < 0 || id >= t->n_special) return NULL;
    return t->sp_text[id];
}

int nc_tok_decode(const nc_tok *t, const uint32_t *ids, int64_t n, char **out,
                  size_t *out_len) {
    size_t cap = 64, len = 0;
    char *buf = cwick_xmalloc(cap);
    for (int64_t i = 0; i < n; i++) {
        const char *p;
        size_t l;
        char tmp[16];
        if ((int64_t)ids[i] < t->n_special) {
            const char *sp = t->sp_text[ids[i]];
            if (!sp) continue;
            p = sp;
            l = strlen(sp);
        } else {
            int64_t r = (int64_t)ids[i] - t->n_special;
            if (r < 0 || r >= t->n_vocab) continue;
            p = t->blob + t->rk_off[r];
            l = t->rk_len[r];
        }
        (void)tmp;
        if (len + l + 1 > cap) {
            while (len + l + 1 > cap) cap *= 2;
            buf = cwick_xrealloc(buf, cap);
        }
        memcpy(buf + len, p, l);
        len += l;
    }
    buf[len] = 0;
    *out = buf;
    if (out_len) *out_len = len;
    return 0;
}

const char *nc_tok_piece(const nc_tok *t, uint32_t id, size_t *len) {
    if ((int64_t)id < t->n_special) {
        const char *sp = t->sp_text[id];
        if (!sp) return NULL;
        if (len) *len = strlen(sp);
        return sp;
    }
    int64_t r = (int64_t)id - t->n_special;
    if (r < 0 || r >= t->n_vocab) return NULL;
    if (len) *len = t->rk_len[r];
    return t->blob + t->rk_off[r];
}

int64_t nc_tok_vocab_size(const nc_tok *t) { return t->vocab_size; }

int64_t nc_tok_special_id(const nc_tok *t, const char *text) {
    for (int64_t i = 0; i < t->n_special; i++)
        if (t->sp_text[i] && strcmp(t->sp_text[i], text) == 0) return i;
    return -1;
}

void nc_tok_free(nc_tok *t) {
    if (!t) return;
    if (t->sp_text) {
        for (int64_t i = 0; i < t->n_special; i++) free(t->sp_text[i]);
        free(t->sp_text);
    }
    free(t->blob);
    free(t->rk_off);
    free(t->rk_len);
    free(t->h_idx);
    free(t);
}

nc_tok *nc_tok_load(const char *dir, cwick_error *err) {
    char path[1200];
    snprintf(path, sizeof(path), "%s/tekken.json", dir);
    char *text = NULL;
    size_t tlen = 0;
    if (cwick_read_file(path, &text, &tlen) != 0) {
        cwick_error_set(err, CWICK_ERR_IO, "cannot read %s", path);
        return NULL;
    }
    json_value *root = cwick_json_parse(text, tlen, err);
    if (!root) { free(text); return NULL; }
    json_value *jv = cwick_json_get(root, "vocab");
    json_value *js = cwick_json_get(root, "special_tokens");
    json_value *jc = cwick_json_get(root, "config");
    int64_t nsp = js ? (int64_t)js->count : 0;
    int64_t nv = jv ? (int64_t)jv->count : 0;
    int64_t vsz = jc ? cwick_json_int(cwick_json_get(jc, "default_vocab_size"), 0) : 0;
    if (!jv || !js || nv <= 0 || nsp <= 0 || vsz != nv + nsp) {
        cwick_error_set(err, CWICK_ERR_PARSE,
                        "tekken.json: unexpected sizes (vocab=%lld special=%lld total=%lld)",
                        (long long)nv, (long long)nsp, (long long)vsz);
        cwick_json_free(root);
        free(text);
        return NULL;
    }
    nc_tok *t = cwick_xmalloc(sizeof(*t));
    memset(t, 0, sizeof(*t));
    t->vocab_size = vsz;
    t->n_special = nsp;
    t->n_vocab = nv;
    t->sp_text = cwick_xmalloc((size_t)nsp * sizeof(char *));
    memset(t->sp_text, 0, (size_t)nsp * sizeof(char *));
    for (int64_t i = 0; i < nsp; i++) {
        json_value *e = cwick_json_array_at(js, (size_t)i);
        int64_t rank = cwick_json_int(cwick_json_get(e, "rank"), -1);
        const char *s = cwick_json_str(cwick_json_get(e, "token_str"));
        if (rank < 0 || rank >= nsp || !s) continue;
        t->sp_text[rank] = cwick_strdup(s);
    }
    t->rk_off = cwick_xmalloc((size_t)nv * sizeof(uint32_t));
    t->rk_len = cwick_xmalloc((size_t)nv * sizeof(uint32_t));
    size_t blob_cap = 4 << 20, blob_len = 0;
    t->blob = cwick_xmalloc(blob_cap);
    for (int64_t i = 0; i < nv; i++) {
        json_value *e = cwick_json_array_at(jv, (size_t)i);
        int64_t rank = cwick_json_int(cwick_json_get(e, "rank"), -1);
        const char *b64 = cwick_json_str(cwick_json_get(e, "token_bytes"));
        if (rank < 0 || rank >= nv || !b64) continue;
        size_t bl = 0;
        void *raw = cwick_b64_decode(b64, strlen(b64), &bl);
        if (!raw) raw = cwick_xmalloc(0), bl = 0;
        if (blob_len + bl > blob_cap) {
            while (blob_len + bl > blob_cap) blob_cap *= 2;
            t->blob = cwick_xrealloc(t->blob, blob_cap);
        }
        memcpy(t->blob + blob_len, raw, bl);
        free(raw);
        t->rk_off[rank] = (uint32_t)blob_len;
        t->rk_len[rank] = (uint32_t)bl;
        blob_len += bl;
    }
    t->blob_len = blob_len;
    uint32_t hs = 1;
    while (hs < (uint32_t)nv * 2) hs <<= 1;
    t->h_idx = cwick_xmalloc((size_t)hs * sizeof(uint32_t));
    memset(t->h_idx, 0, (size_t)hs * sizeof(uint32_t));
    t->h_mask = hs - 1;
    for (int64_t r = 0; r < nv; r++) h_insert(t, (uint32_t)r);
    cwick_json_free(root);
    free(text);
    return t;
}

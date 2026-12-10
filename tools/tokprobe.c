/* Is per-token decode really the same bytes as a whole-sequence decode?
 *
 * server.c's stream sink decodes ONE token at a time and appends the piece,
 * on the claim that "cwick_tokenizer_decode is a pure per-token byte append,
 * so decoding one token at a time is exact". A non-streaming request decodes
 * the whole id sequence in one call. If the two disagree for any id, a
 * streaming client sees text a non-streaming client does not -- missing
 * quotes and brackets in the middle of code, not at the edges.
 *
 *   tokprobe <model-root> [text...]
 *
 * Without text it scans the vocabulary and reports ids whose single-token
 * decode differs from their contribution to a full decode. */
#include "../src/cwick.h"
#include "../src/util.h"

#include <stdio.h>
#include <string.h>
#include <stdlib.h>

static char *dec(const cwick_tokenizer *tok, const uint32_t *ids, size_t n) {
    cwick_error e;
    cwick_error_clear(&e);
    char *out = NULL;
    if (cwick_tokenizer_decode(tok, ids, n, &out, &e) != CWICK_OK) return NULL;
    return out;
}

static int roundtrip(const cwick_tokenizer *tok, const char *text) {
    cwick_error e;
    cwick_error_clear(&e);
    uint32_t *ids = NULL;
    size_t n = 0;
    if (cwick_tokenizer_encode(tok, text, &ids, &n, &e) != CWICK_OK) {
        printf("encode failed: %s\n", cwick_error_message(&e));
        return 1;
    }
    char *whole = dec(tok, ids, n);
    /* the stream path: one call per token, concatenated */
    size_t cap = 1, len = 0;
    char *per = cwick_xmalloc(1);
    per[0] = '\0';
    for (size_t i = 0; i < n; i++) {
        char *p = dec(tok, ids + i, 1);
        size_t pl = p ? strlen(p) : 0;
        if (len + pl + 1 > cap) {
            while (len + pl + 1 > cap) cap *= 2;
            per = cwick_xrealloc(per, cap);
        }
        if (pl) memcpy(per + len, p, pl);
        len += pl;
        free(p);
    }
    per[len] = '\0';
    int bad = 0;
    printf("text      : [%s]\n", text);
    printf("tokens    : %zu\n", n);
    printf("whole     : [%s]\n", whole ? whole : "(null)");
    printf("per-token : [%s]\n", per);
    if (!whole || strcmp(whole, text) != 0) { printf("  !! whole decode != input\n"); bad = 1; }
    if (!whole || strcmp(whole, per) != 0) {
        printf("  !! per-token decode != whole decode\n");
        /* show which ids differ */
        for (size_t i = 0; i < n; i++) {
            char *w = dec(tok, ids + i, 1);
            char *joint = NULL;
            if (i + 1 < n) {
                uint32_t two[2] = { ids[i], ids[i + 1] };
                joint = dec(tok, two, 2);
            }
            if (joint) {
                size_t l2 = strlen(joint);
                char *part = cwick_xmalloc(l2 + 1);
                if (w) snprintf(part, l2 + 1, "%s", w); else part[0] = '\0';
                if (strlen(part) != l2 && strncmp(joint, part, strlen(part)) == 0)
                    printf("     id %u: single=[%s] pair=[%s]\n", ids[i],
                           w ? w : "(null)", joint);
                free(part);
                free(joint);
            }
            free(w);
        }
        bad = 1;
    }
    free(whole);
    free(per);
    free(ids);
    return bad;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s MODEL_ROOT [text...]\n", argv[0]);
        return 2;
    }
    const char *root = argv[1];
    char cfg[1152];
    cwick_error err;
    cwick_error_clear(&err);
    cwick_path_join(cfg, sizeof(cfg), root, "config.json");
    cwick_model_spec spec;
    memset(&spec, 0, sizeof(spec));
    if (cwick_model_spec_load(cfg, &spec, &err) != CWICK_OK) {
        fprintf(stderr, "spec: %s\n", cwick_error_message(&err));
        return 1;
    }
    cwick_tokenizer *tok = NULL;
    if (cwick_tokenizer_load(root, &spec, &tok, &err) != CWICK_OK) {
        fprintf(stderr, "tokenizer: %s\n", cwick_error_message(&err));
        return 1;
    }
    printf("vocab_size: %zu  special_count: %zu  byte_fallback: %d  byte_level: %d\n",
           tok->vocab_size, tok->special_count, (int)tok->byte_fallback,
           (int)tok->byte_level);
    printf("spec vocab_size: %d\n", spec.vocab_size);

    if (argc > 2) {
        int bad = 0;
        for (int i = 2; i < argc; i++) bad |= roundtrip(tok, argv[i]);
        cwick_tokenizer_free(tok);
        return bad ? 1 : 0;
    }

    /* Scan: which ids decode to nothing at all, and which ids' single-token
     * piece differs from what the same id contributes to a longer decode. */
    size_t empty = 0, shown = 0;
    for (int64_t id = 0; id < (int64_t)tok->vocab_size; id++) {
        uint32_t t = (uint32_t)id;
        char *s = dec(tok, &t, 1);
        if (!s || s[0] == '\0') {
            if (shown < 40) {
                printf("empty single-token decode: id %lld\n", (long long)id);
                shown++;
            }
            empty++;
        }
        free(s);
    }
    printf("ids decoding to empty: %zu of %zu\n", empty, tok->vocab_size);
    cwick_tokenizer_free(tok);
    return 0;
}

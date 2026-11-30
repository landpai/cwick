#import <Foundation/Foundation.h>

#include <float.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>

#include "yue2.h"

#define YUE2_TEXT_ORDINARY 151643u
#define YUE2_TEXT_SPECIALS 208u
#define YUE2_TEXT_VOCAB (YUE2_TEXT_ORDINARY + YUE2_TEXT_SPECIALS)
#define YUE2_HASH_CAP (1u << 19)
#define YUE2_MAX_PENALTY_HISTORY 100

_Static_assert(YUE2_TEXT_ORDINARY == 151643u, "ordinary vocabulary contract");
_Static_assert(YUE2_TEXT_ORDINARY == YUE2_EOD, "EOS ID contract");
_Static_assert(YUE2_ABC_START == YUE2_EOD + 204u, "ABC start ID contract");
_Static_assert(YUE2_ABC_END == YUE2_EOD + 205u, "ABC end ID contract");
_Static_assert(YUE2_TEXT_VOCAB == YUE2_MUSIC_START, "text vocabulary boundary");
_Static_assert(YUE2_CODEC_OFFSET + YUE2_CODEC_SIZE == YUE2_LATENT_START,
               "codec vocabulary boundary");

typedef struct yue2_tokenizer {
    uint32_t *offset;
    uint32_t *length;
    uint32_t *slots;
    int32_t byte_id[256];
    unsigned char *blob;
    size_t blob_len;
    size_t blob_cap;
    size_t slot_cap;
    size_t ordinary_count;
} yue2_tokenizer;

typedef struct {
    size_t prev;
    size_t next;
    uint32_t id;
    uint32_t version;
    bool alive;
} yue2_bpe_node;

typedef struct {
    uint32_t rank;
    size_t left;
    size_t right;
    uint32_t left_version;
    uint32_t right_version;
} yue2_bpe_entry;

typedef struct {
    float score;
    uint32_t id;
} yue2_candidate;

static float yue2_bfloat16_round(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    if ((bits & UINT32_C(0x7f800000)) == UINT32_C(0x7f800000)) {
        if (bits & UINT32_C(0x007fffff)) bits |= UINT32_C(0x00400000);
    } else {
        bits += UINT32_C(0x7fff) + ((bits >> 16) & 1u);
    }
    bits &= UINT32_C(0xffff0000);
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static float yue2_score_round(const yue2_sampler *s, float value) {
    return s->legacy_off ? yue2_bfloat16_round(value) : value;
}

static uint64_t yue2_hash_bytes(const unsigned char *p, size_t n) {
    uint64_t h = UINT64_C(1469598103934665603);
    for (size_t i = 0; i < n; i++) {
        h ^= p[i];
        h *= UINT64_C(1099511628211);
    }
    h ^= h >> 33;
    h *= UINT64_C(0xff51afd7ed558ccd);
    h ^= h >> 33;
    return h;
}

static uint64_t yue2_hash_pair(const unsigned char *a, size_t na,
                               const unsigned char *b, size_t nb) {
    uint64_t h = UINT64_C(1469598103934665603);
    for (size_t i = 0; i < na; i++) {
        h ^= a[i];
        h *= UINT64_C(1099511628211);
    }
    for (size_t i = 0; i < nb; i++) {
        h ^= b[i];
        h *= UINT64_C(1099511628211);
    }
    h ^= h >> 33;
    h *= UINT64_C(0xff51afd7ed558ccd);
    h ^= h >> 33;
    return h;
}

static const unsigned char *yue2_token_bytes(const yue2_tokenizer *tok,
                                              uint32_t id) {
    return tok->blob + tok->offset[id];
}

static int32_t yue2_vocab_lookup(const yue2_tokenizer *tok,
                                 const unsigned char *bytes, size_t len) {
    if (!len || !tok->slots) return -1;
    size_t slot = (size_t)yue2_hash_bytes(bytes, len) & (tok->slot_cap - 1);
    for (;;) {
        uint32_t value = tok->slots[slot];
        if (!value) return -1;
        uint32_t id = value - 1;
        if (tok->length[id] == len &&
            memcmp(yue2_token_bytes(tok, id), bytes, len) == 0)
            return (int32_t)id;
        slot = (slot + 1) & (tok->slot_cap - 1);
    }
}

static int32_t yue2_pair_lookup(const yue2_tokenizer *tok,
                                uint32_t a, uint32_t b) {
    const unsigned char *pa = yue2_token_bytes(tok, a);
    const unsigned char *pb = yue2_token_bytes(tok, b);
    size_t na = tok->length[a], nb = tok->length[b];
    size_t slot = (size_t)yue2_hash_pair(pa, na, pb, nb) & (tok->slot_cap - 1);
    for (;;) {
        uint32_t value = tok->slots[slot];
        if (!value) return -1;
        uint32_t id = value - 1;
        if (tok->length[id] == na + nb &&
            memcmp(yue2_token_bytes(tok, id), pa, na) == 0 &&
            memcmp(yue2_token_bytes(tok, id) + na, pb, nb) == 0)
            return (int32_t)id;
        slot = (slot + 1) & (tok->slot_cap - 1);
    }
}

/* Returns 1 on insert, 0 on duplicate, and -1 on allocation failure. */
static int yue2_vocab_add(yue2_tokenizer *tok, const unsigned char *bytes,
                          size_t len, uint32_t rank) {
    if (!len || len > UINT32_MAX || rank >= tok->ordinary_count ||
        yue2_vocab_lookup(tok, bytes, len) >= 0)
        return 0;
    if (tok->blob_len > SIZE_MAX - len || tok->blob_len > UINT32_MAX - len)
        return -1;
    size_t need = tok->blob_len + len;
    if (need > tok->blob_cap) {
        size_t cap = tok->blob_cap ? tok->blob_cap : 4096;
        while (cap < need) {
            if (cap > SIZE_MAX / 2) { cap = need; break; }
            cap *= 2;
        }
        unsigned char *blob = realloc(tok->blob, cap);
        if (!blob) return -1;
        tok->blob = blob;
        tok->blob_cap = cap;
    }
    memcpy(tok->blob + tok->blob_len, bytes, len);
    tok->offset[rank] = (uint32_t)tok->blob_len;
    tok->length[rank] = (uint32_t)len;
    tok->blob_len = need;
    size_t slot = (size_t)yue2_hash_bytes(bytes, len) & (tok->slot_cap - 1);
    while (tok->slots[slot]) slot = (slot + 1) & (tok->slot_cap - 1);
    tok->slots[slot] = rank + 1;
    return 1;
}

static int yue2_base64_value(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

static bool yue2_base64_decode(const unsigned char *src, size_t len,
                               unsigned char *dst, size_t cap, size_t *out_len) {
    if (!len || len % 4) return false;
    size_t n = 0;
    for (size_t i = 0; i < len; i += 4) {
        int a = yue2_base64_value(src[i]);
        int b = yue2_base64_value(src[i + 1]);
        int c = src[i + 2] == '=' ? 0 : yue2_base64_value(src[i + 2]);
        int d = src[i + 3] == '=' ? 0 : yue2_base64_value(src[i + 3]);
        bool pad_c = src[i + 2] == '=', pad_d = src[i + 3] == '=';
        if (a < 0 || b < 0 || c < 0 || d < 0 || (pad_c && !pad_d) ||
            ((pad_c || pad_d) && i + 4 != len))
            return false;
        size_t count = pad_c ? 1 : (pad_d ? 2 : 3);
        if (n > cap || count > cap - n) return false;
        uint32_t v = ((uint32_t)a << 18) | ((uint32_t)b << 12) |
                     ((uint32_t)c << 6) | (uint32_t)d;
        dst[n++] = (unsigned char)(v >> 16);
        if (count > 1) dst[n++] = (unsigned char)(v >> 8);
        if (count > 2) dst[n++] = (unsigned char)v;
    }
    *out_len = n;
    return true;
}

static bool yue2_ascii_space(unsigned char c) {
    return c == ' ' || (c >= '\t' && c <= '\r');
}

void yue2_tokenizer_close(yue2_tokenizer *tok) {
    if (!tok) return;
    free(tok->offset);
    free(tok->length);
    free(tok->slots);
    free(tok->blob);
    free(tok);
}

bool yue2_tokenizer_open(yue2_tokenizer **out, const char *root,
                         cwick_error *err) {
    cwick_error_clear(err);
    if (out) *out = NULL;
    if (!out || !root || !*root) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT, "tokenizer root is required");
        return false;
    }
    @autoreleasepool {
        NSString *root_string = [NSString stringWithUTF8String:root];
        if (!root_string) {
            cwick_error_set(err, CWICK_ERR_ARGUMENT, "tokenizer root is not valid UTF-8");
            return false;
        }
        NSString *path = [root_string stringByAppendingPathComponent:@"qwen.tiktoken"];
        NSData *data = [NSData dataWithContentsOfFile:path];
        if (!data) {
            cwick_error_set(err, CWICK_ERR_IO,
                            "could not read tokenizer ranks at %s", path.UTF8String);
            return false;
        }
        yue2_tokenizer *tok = calloc(1, sizeof(*tok));
        if (!tok) {
            cwick_error_set(err, CWICK_ERR_MEMORY, "tokenizer allocation failed");
            return false;
        }
        tok->ordinary_count = YUE2_TEXT_ORDINARY;
        tok->slot_cap = YUE2_HASH_CAP;
        tok->offset = calloc(YUE2_TEXT_ORDINARY, sizeof(uint32_t));
        tok->length = calloc(YUE2_TEXT_ORDINARY, sizeof(uint32_t));
        tok->slots = calloc(YUE2_HASH_CAP, sizeof(uint32_t));
        tok->blob_cap = data.length + 1;
        tok->blob = malloc(tok->blob_cap);
        unsigned char *seen = calloc(YUE2_TEXT_ORDINARY, 1);
        size_t scratch_cap = data.length / 4 * 3 + 4;
        unsigned char *scratch = malloc(scratch_cap);
        if (!tok->offset || !tok->length || !tok->slots || !tok->blob ||
            !seen || !scratch) {
            free(seen); free(scratch);
            yue2_tokenizer_close(tok);
            cwick_error_set(err, CWICK_ERR_MEMORY, "tokenizer allocation failed");
            return false;
        }
        for (size_t i = 0; i < 256; i++) tok->byte_id[i] = -1;
        const unsigned char *p = data.bytes ? data.bytes : (const unsigned char *)"";
        const unsigned char *end = p + data.length;
        size_t count = 0;
        bool ok = true;
        while (p < end && ok) {
            const unsigned char *line = p;
            while (p < end && *p != '\n' && *p != '\r') p++;
            const unsigned char *line_end = p;
            if (p < end) {
                if (*p == '\r' && p + 1 < end && p[1] == '\n') p += 2;
                else p++;
            }
            if (line == line_end) continue;
            const unsigned char *a = line, *ae = line_end;
            while (a < ae && yue2_ascii_space(*a)) a++;
            const unsigned char *b = a;
            while (b < ae && !yue2_ascii_space(*b)) b++;
            const unsigned char *c = b;
            while (c < ae && yue2_ascii_space(*c)) c++;
            const unsigned char *d = c;
            while (d < ae && !yue2_ascii_space(*d)) d++;
            while (d < ae && yue2_ascii_space(*d)) d++;
            if (a == b || c == d || d != ae || count >= YUE2_TEXT_ORDINARY) {
                ok = false;
                break;
            }
            size_t token_len = 0;
            if (!yue2_base64_decode(a, (size_t)(b - a), scratch, scratch_cap,
                                    &token_len) || !token_len) {
                ok = false;
                break;
            }
            uint32_t rank = 0;
            for (const unsigned char *q = c; q < d; q++) {
                if (*q < '0' || *q > '9' ||
                    rank > (UINT32_MAX - (uint32_t)(*q - '0')) / 10) {
                    ok = false;
                    break;
                }
                rank = rank * 10 + (uint32_t)(*q - '0');
            }
            if (!ok || rank >= YUE2_TEXT_ORDINARY || seen[rank] ||
                yue2_vocab_lookup(tok, scratch, token_len) >= 0) {
                ok = false;
                break;
            }
            int added = yue2_vocab_add(tok, scratch, token_len, rank);
            if (added != 1) { ok = false; break; }
            seen[rank] = 1;
            count++;
        }
        free(seen);
        free(scratch);
        if (ok) {
            for (uint32_t i = 0; i < YUE2_TEXT_ORDINARY && ok; i++)
                if (!tok->length[i]) ok = false;
        }
        if (ok) {
            for (size_t i = 0; i < 256; i++) {
                unsigned char byte = (unsigned char)i;
                int32_t id = yue2_vocab_lookup(tok, &byte, 1);
                if (id < 0) { ok = false; break; }
                tok->byte_id[i] = id;
            }
        }
        if (!ok || count != YUE2_TEXT_ORDINARY) {
            yue2_tokenizer_close(tok);
            cwick_error_set(err, CWICK_ERR_CONTRACT,
                            "expected 151643 unique ordinary tokens with contiguous ranks");
            return false;
        }
        *out = tok;
        return true;
    }
}

size_t yue2_tokenizer_vocab_size(const yue2_tokenizer *tok) {
    return tok ? tok->ordinary_count + YUE2_TEXT_SPECIALS : 0;
}

static NSRegularExpression *yue2_pattern(void) {
    static NSRegularExpression *pattern;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        pattern = [NSRegularExpression
            regularExpressionWithPattern:
                @"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
            options:0 error:NULL];
    });
    return pattern;
}

static bool yue2_bpe_less(yue2_bpe_entry a, yue2_bpe_entry b) {
    return a.rank < b.rank || (a.rank == b.rank && a.left < b.left);
}

static void yue2_heap_push(yue2_bpe_entry *heap, size_t *count,
                           yue2_bpe_entry entry) {
    size_t i = (*count)++;
    while (i) {
        size_t parent = (i - 1) / 2;
        if (!yue2_bpe_less(entry, heap[parent])) break;
        heap[i] = heap[parent];
        i = parent;
    }
    heap[i] = entry;
}

static yue2_bpe_entry yue2_heap_pop(yue2_bpe_entry *heap, size_t *count) {
    yue2_bpe_entry result = heap[0], last = heap[--(*count)];
    if (!*count) return result;
    size_t i = 0;
    for (;;) {
        size_t child = i * 2 + 1;
        if (child >= *count) break;
        if (child + 1 < *count && yue2_bpe_less(heap[child + 1], heap[child]))
            child++;
        if (!yue2_bpe_less(heap[child], last)) break;
        heap[i] = heap[child];
        i = child;
    }
    heap[i] = last;
    return result;
}

static void yue2_bpe_push_pair(const yue2_tokenizer *tok,
                               yue2_bpe_node *nodes, size_t left,
                               yue2_bpe_entry *heap, size_t *heap_count) {
    if (left == SIZE_MAX || !nodes[left].alive) return;
    size_t right = nodes[left].next;
    if (right == SIZE_MAX || !nodes[right].alive) return;
    int32_t rank = yue2_pair_lookup(tok, nodes[left].id, nodes[right].id);
    if (rank < 0) return;
    yue2_bpe_entry entry = {(uint32_t)rank, left, right,
                            nodes[left].version, nodes[right].version};
    yue2_heap_push(heap, heap_count, entry);
}

static bool yue2_bpe_encode(const yue2_tokenizer *tok,
                            const unsigned char *bytes, size_t len,
                            uint32_t **ids, size_t *count, cwick_error *err) {
    *ids = NULL;
    *count = 0;
    if (!len) return true;
    int32_t whole = yue2_vocab_lookup(tok, bytes, len);
    if (whole >= 0) {
        uint32_t *out = malloc(sizeof(uint32_t));
        if (!out) {
            cwick_error_set(err, CWICK_ERR_MEMORY, "tokenizer output allocation failed");
            return false;
        }
        out[0] = (uint32_t)whole;
        *ids = out;
        *count = 1;
        return true;
    }
    if (len > SIZE_MAX / sizeof(yue2_bpe_node) ||
        len > (SIZE_MAX / sizeof(yue2_bpe_entry)) / 3) {
        cwick_error_set(err, CWICK_ERR_MEMORY, "tokenizer piece is too large");
        return false;
    }
    yue2_bpe_node *nodes = malloc(len * sizeof(*nodes));
    yue2_bpe_entry *heap = malloc((3 * len) * sizeof(*heap));
    uint32_t *out = malloc(len * sizeof(*out));
    if (!nodes || !heap || !out) {
        free(nodes); free(heap); free(out);
        cwick_error_set(err, CWICK_ERR_MEMORY, "tokenizer BPE allocation failed");
        return false;
    }
    for (size_t i = 0; i < len; i++) {
        nodes[i].prev = i ? i - 1 : SIZE_MAX;
        nodes[i].next = i + 1 < len ? i + 1 : SIZE_MAX;
        nodes[i].id = (uint32_t)tok->byte_id[bytes[i]];
        nodes[i].version = 0;
        nodes[i].alive = true;
    }
    size_t heap_count = 0;
    for (size_t i = 0; i + 1 < len; i++)
        yue2_bpe_push_pair(tok, nodes, i, heap, &heap_count);
    while (heap_count) {
        yue2_bpe_entry entry = yue2_heap_pop(heap, &heap_count);
        yue2_bpe_node *left = &nodes[entry.left];
        yue2_bpe_node *right = &nodes[entry.right];
        if (!left->alive || !right->alive || left->next != entry.right ||
            left->version != entry.left_version ||
            right->version != entry.right_version)
            continue;
        left->id = entry.rank;
        left->version++;
        left->next = right->next;
        right->alive = false;
        right->version++;
        if (left->next != SIZE_MAX) nodes[left->next].prev = entry.left;
        yue2_bpe_push_pair(tok, nodes, left->prev, heap, &heap_count);
        yue2_bpe_push_pair(tok, nodes, entry.left, heap, &heap_count);
    }
    size_t n = 0;
    for (size_t i = 0; i != SIZE_MAX; i = nodes[i].next) out[n++] = nodes[i].id;
    free(nodes);
    free(heap);
    *ids = out;
    *count = n;
    return true;
}

static bool yue2_ids_append(uint32_t **ids, size_t *count, size_t *cap,
                            const uint32_t *src, size_t n) {
    if (n > SIZE_MAX - *count) return false;
    size_t need = *count + n;
    if (need > *cap) {
        size_t next = *cap ? *cap : 32;
        while (next < need) {
            if (next > SIZE_MAX / 2) { next = need; break; }
            next *= 2;
        }
        if (next > SIZE_MAX / sizeof(uint32_t)) return false;
        uint32_t *p = realloc(*ids, next * sizeof(uint32_t));
        if (!p) return false;
        *ids = p;
        *cap = next;
    }
    if (n) memcpy(*ids + *count, src, n * sizeof(uint32_t));
    *count = need;
    return true;
}

bool yue2_tokenizer_encode(const yue2_tokenizer *tok, const char *text,
                           uint32_t **ids, size_t *count, cwick_error *err) {
    cwick_error_clear(err);
    if (ids) *ids = NULL;
    if (count) *count = 0;
    if (!tok || !text || !ids || !count) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT, "invalid tokenizer encode arguments");
        return false;
    }
    @autoreleasepool {
        NSString *input = [[NSString alloc] initWithUTF8String:text];
        if (!input) {
            cwick_error_set(err, CWICK_ERR_ARGUMENT, "text is not valid UTF-8");
            return false;
        }
        NSString *normalized = [input precomposedStringWithCanonicalMapping];
        NSRegularExpression *pattern = yue2_pattern();
        NSArray<NSTextCheckingResult *> *matches =
            [pattern matchesInString:normalized options:0
                              range:NSMakeRange(0, normalized.length)];
        uint32_t *out = NULL;
        size_t n = 0, cap = 0, cursor = 0;
        bool ok = true;
        for (NSTextCheckingResult *match in matches) {
            NSRange range = match.range;
            if (range.location != cursor || !range.length) { ok = false; break; }
            cursor = range.location + range.length;
            NSString *piece = [normalized substringWithRange:range];
            NSData *data = [piece dataUsingEncoding:NSUTF8StringEncoding];
            uint32_t *part = NULL;
            size_t part_count = 0;
            if (!data || !yue2_bpe_encode(tok, data.bytes, data.length,
                                           &part, &part_count, err) ||
                !yue2_ids_append(&out, &n, &cap, part, part_count)) {
                free(part);
                ok = false;
                break;
            }
            free(part);
        }
        if (ok && cursor != (size_t)normalized.length) ok = false;
        if (!ok) {
            free(out);
            if (!err || err->status == CWICK_OK)
                cwick_error_set(err, CWICK_ERR_PARSE, "text regex did not cover the input");
            return false;
        }
        if (!out) {
            out = malloc(sizeof(uint32_t));
            if (!out) {
                cwick_error_set(err, CWICK_ERR_MEMORY, "tokenizer output allocation failed");
                return false;
            }
        }
        *ids = out;
        *count = n;
        return true;
    }
}

static size_t yue2_special_text(const yue2_tokenizer *tok, uint32_t id,
                                char buf[32]) {
    size_t index = (size_t)(id - (uint32_t)tok->ordinary_count);
    static const char *base[] = {"<|endoftext|>", "<|im_start|>", "<|im_end|>",
                                 "<R>", "<S>", "<X>", "<mask>", "<sep>"};
    if (index < 8) return snprintf(buf, 32, "%s", base[index]);
    if (index == 204) return snprintf(buf, 32, "<abc>");
    if (index == 205) return snprintf(buf, 32, "</abc>");
    unsigned extra = (unsigned)index - 8;
    return snprintf(buf, 32, "<extra_%u>", extra);
}

static bool yue2_utf8_replace(const unsigned char *src, size_t len,
                              char **text, cwick_error *err) {
    if (len > (SIZE_MAX - 1) / 3) {
        cwick_error_set(err, CWICK_ERR_MEMORY, "decoded text is too large");
        return false;
    }
    char *out = malloc(len * 3 + 1);
    if (!out) {
        cwick_error_set(err, CWICK_ERR_MEMORY, "decoded text allocation failed");
        return false;
    }
    size_t n = 0, i = 0;
    while (i < len) {
        unsigned char c = src[i];
        if (c < 0x80) { out[n++] = (char)c; i++; continue; }
        size_t need = 0;
        unsigned char second_lo = 0x80, second_hi = 0xbf;
        if (c >= 0xc2 && c <= 0xdf) need = 2;
        else if (c >= 0xe0 && c <= 0xef) {
            need = 3;
            if (c == 0xe0) second_lo = 0xa0;
            if (c == 0xed) second_hi = 0x9f;
        } else if (c >= 0xf0 && c <= 0xf4) {
            need = 4;
            if (c == 0xf0) second_lo = 0x90;
            if (c == 0xf4) second_hi = 0x8f;
        }
        if (!need) { out[n++] = (char)0xef; out[n++] = (char)0xbf; out[n++] = (char)0xbd; i++; continue; }
        size_t have = 1;
        while (have < need && i + have < len) {
            unsigned char d = src[i + have];
            if (d < 0x80 || d > 0xbf ||
                (have == 1 && (d < second_lo || d > second_hi)))
                break;
            have++;
        }
        if (have == need) {
            memcpy(out + n, src + i, need);
            n += need;
        } else {
            out[n++] = (char)0xef; out[n++] = (char)0xbf; out[n++] = (char)0xbd;
        }
        i += have;
    }
    out[n] = '\0';
    *text = out;
    return true;
}

bool yue2_tokenizer_decode(const yue2_tokenizer *tok, const uint32_t *ids,
                           size_t count, char **text, cwick_error *err) {
    cwick_error_clear(err);
    if (text) *text = NULL;
    if (!tok || (count && !ids) || !text) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT, "invalid tokenizer decode arguments");
        return false;
    }
    size_t total = 0;
    for (size_t i = 0; i < count; i++) {
        uint32_t id = ids[i];
        size_t len;
        if (id < tok->ordinary_count) len = tok->length[id];
        else if (id < tok->ordinary_count + YUE2_TEXT_SPECIALS) {
            char buf[32];
            len = yue2_special_text(tok, id, buf);
        } else continue;
        if (len > SIZE_MAX - total) {
            cwick_error_set(err, CWICK_ERR_MEMORY, "decoded text is too large");
            return false;
        }
        total += len;
    }
    unsigned char *bytes = total == SIZE_MAX ? NULL : malloc(total + 1);
    if (!bytes) {
        cwick_error_set(err, CWICK_ERR_MEMORY, "decoded byte allocation failed");
        return false;
    }
    size_t at = 0;
    for (size_t i = 0; i < count; i++) {
        uint32_t id = ids[i];
        if (id < tok->ordinary_count) {
            memcpy(bytes + at, yue2_token_bytes(tok, id), tok->length[id]);
            at += tok->length[id];
        } else if (id < tok->ordinary_count + YUE2_TEXT_SPECIALS) {
            char buf[32];
            size_t len = yue2_special_text(tok, id, buf);
            memcpy(bytes + at, buf, len);
            at += len;
        }
    }
    bool ok = yue2_utf8_replace(bytes, total, text, err);
    free(bytes);
    return ok;
}

static bool yue2_sampling_valid(const yue2_sampling *c) {
    return c && isfinite(c->temperature) && isfinite(c->top_p) &&
           isfinite(c->repetition_penalty) && c->temperature >= 0 &&
           c->temperature <= 5 && c->top_p > 0 && c->top_p <= 1 &&
           c->top_k >= 1 && c->repetition_penalty > 0 &&
           c->penalty_window >= 1 && c->penalty_window <= 100 &&
           c->min_tokens >= 0 && c->max_tokens >= 1 &&
           c->min_tokens <= c->max_tokens;
}

static uint32_t yue2_phase_end(yue2_sample_phase phase) {
    return phase == YUE2_SAMPLE_ABC ? YUE2_ABC_END : YUE2_MUSIC_END;
}

static bool yue2_phase_allowed(yue2_sample_phase phase, uint32_t id) {
    if (phase == YUE2_SAMPLE_ABC)
        return id < YUE2_EOD || id == YUE2_ABC_END;
    return (id >= YUE2_CODEC_OFFSET &&
            id < YUE2_CODEC_OFFSET + YUE2_CODEC_SIZE) || id == YUE2_MUSIC_END;
}

static uint32_t yue2_mt19937_twist(uint32_t u, uint32_t v) {
    uint32_t mixed = (u & UINT32_C(0x80000000)) |
                     (v & UINT32_C(0x7fffffff));
    return (mixed >> 1) ^ ((v & 1u) ? UINT32_C(0x9908b0df) : 0);
}

static void yue2_mt19937_next_state(yue2_mt19937 *rng) {
    uint32_t *p = rng->state;
    rng->left = 624;
    rng->next = 0;
    for (int j = 624 - 397 + 1; --j; p++)
        *p = p[397] ^ yue2_mt19937_twist(p[0], p[1]);
    for (int j = 397; --j; p++)
        *p = p[397 - 624] ^ yue2_mt19937_twist(p[0], p[1]);
    *p = p[397 - 624] ^ yue2_mt19937_twist(p[0], rng->state[0]);
}

static void yue2_mt19937_init(yue2_mt19937 *rng, uint64_t seed) {
    rng->state[0] = (uint32_t)seed;
    for (uint32_t j = 1; j < 624; j++) {
        uint32_t previous = rng->state[j - 1];
        rng->state[j] = 1812433253u * (previous ^ (previous >> 30)) + j;
    }
    rng->left = 1;
    rng->next = 0;
}

static uint32_t yue2_mt19937_u32(yue2_mt19937 *rng) {
    if (--rng->left == 0) yue2_mt19937_next_state(rng);
    uint32_t y = rng->state[rng->next++];
    y ^= y >> 11;
    y ^= (y << 7) & UINT32_C(0x9d2c5680);
    y ^= (y << 15) & UINT32_C(0xefc60000);
    y ^= y >> 18;
    return y;
}

static double yue2_mt19937_uniform(yue2_mt19937 *rng) {
    uint32_t first = yue2_mt19937_u32(rng);
    uint32_t second = yue2_mt19937_u32(rng);
    uint64_t random64 = ((uint64_t)first << 32) | second;
    return (double)(random64 & UINT64_C(0x1fffffffffffff)) * 0x1.0p-53;
}

bool yue2_sampler_init(yue2_sampler *s, yue2_sample_phase phase,
                       const yue2_sampling *config, uint64_t seed,
                       int legacy_off, cwick_error *err) {
    cwick_error_clear(err);
    if (!s || (phase != YUE2_SAMPLE_ABC && phase != YUE2_SAMPLE_SEMANTIC) ||
        !yue2_sampling_valid(config)) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT, "invalid sampler configuration");
        return false;
    }
    memset(s, 0, sizeof(*s));
    s->config = *config;
    s->phase = phase;
    s->legacy_off = legacy_off ? 1 : 0;
    yue2_mt19937_init(&s->rng, seed);
    return true;
}

void yue2_sampler_close(yue2_sampler *s) {
    if (!s) return;
    free(s->history);
    memset(s, 0, sizeof(*s));
}

bool yue2_sampler_combine(const float *conditional, const float *unconditional,
                          size_t count, float scale, float *out,
                          cwick_error *err) {
    cwick_error_clear(err);
    if (!conditional || !unconditional || !out || !count ||
        !isfinite(scale) || scale < 0 || scale > 20) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT, "invalid CFG combine arguments");
        return false;
    }
    for (size_t i = 0; i < count; i++) {
        float delta = conditional[i] - unconditional[i];
        out[i] = unconditional[i] + scale * delta;
    }
    return true;
}

static int yue2_u32_less(const void *a, const void *b) {
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return (x > y) - (x < y);
}

static int yue2_candidate_greater(const void *a, const void *b) {
    const yue2_candidate *x = a, *y = b;
    if (x->score != y->score) return x->score > y->score ? -1 : 1;
    return (x->id > y->id) - (x->id < y->id);
}

static int yue2_candidate_less(const void *a, const void *b) {
    const yue2_candidate *x = a, *y = b;
    return (x->id > y->id) - (x->id < y->id);
}

static void yue2_min_heap_push(float *heap, size_t *count, float value) {
    size_t i = (*count)++;
    while (i) {
        size_t parent = (i - 1) / 2;
        if (heap[parent] <= value) break;
        heap[i] = heap[parent];
        i = parent;
    }
    heap[i] = value;
}

static float yue2_min_heap_pop(float *heap, size_t *count) {
    float result = heap[0], last = heap[--(*count)];
    if (!*count) return result;
    size_t i = 0;
    for (;;) {
        size_t child = i * 2 + 1;
        if (child >= *count) break;
        if (child + 1 < *count && heap[child + 1] < heap[child]) child++;
        if (last <= heap[child]) break;
        heap[i] = heap[child];
        i = child;
    }
    heap[i] = last;
    return result;
}

static bool yue2_apply_penalty(yue2_sampler *s, float *scores,
                               cwick_error *err) {
    if (s->config.repetition_penalty == 1 || !s->history_len) return true;
    if (!s->history || s->history_len > s->history_cap) {
        cwick_error_set(err, CWICK_ERR_STATE, "invalid sampler history");
        return false;
    }
    size_t window = s->history_len < (size_t)s->config.penalty_window
                        ? s->history_len : (size_t)s->config.penalty_window;
    uint32_t recent[YUE2_MAX_PENALTY_HISTORY];
    memcpy(recent, s->history + s->history_len - window,
           window * sizeof(uint32_t));
    qsort(recent, window, sizeof(uint32_t), yue2_u32_less);
    for (size_t i = 0; i < window;) {
        uint32_t id = recent[i];
        if (id >= YUE2_VOCAB) {
            cwick_error_set(err, CWICK_ERR_ARGUMENT, "history token is out of range");
            return false;
        }
        size_t j = i + 1;
        while (j < window && recent[j] == id) j++;
        float alpha = yue2_score_round(
            s, powf(s->config.repetition_penalty, (float)(j - i)));
        if (isnan(scores[id]) || scores[id] == INFINITY) {
            cwick_error_set(err, CWICK_ERR_ARGUMENT, "logits must be finite or -inf");
            return false;
        }
        float penalized = scores[id] < 0 ? scores[id] * alpha
                                         : scores[id] / alpha;
        scores[id] = yue2_score_round(s, penalized);
        if (isnan(scores[id]) || scores[id] == INFINITY) {
            cwick_error_set(err, CWICK_ERR_ARGUMENT, "invalid penalized logits");
            return false;
        }
        i = j;
    }
    return true;
}

static bool yue2_build_distribution(yue2_sampler *s, const float *logits,
                                    yue2_candidate **out, size_t *out_count,
                                    cwick_error *err) {
    *out = NULL;
    *out_count = 0;
    if (!s || !logits || !yue2_sampling_valid(&s->config) ||
        (s->phase != YUE2_SAMPLE_ABC && s->phase != YUE2_SAMPLE_SEMANTIC) ||
        s->step >= s->config.max_tokens) {
        cwick_error_set(err, CWICK_ERR_STATE, "invalid sampler state or token budget");
        return false;
    }
    float *scores = malloc(YUE2_VOCAB * sizeof(float));
    if (!scores) {
        cwick_error_set(err, CWICK_ERR_MEMORY, "sampler score allocation failed");
        return false;
    }
    for (size_t i = 0; i < YUE2_VOCAB; i++) {
        if (isnan(logits[i]) || logits[i] == INFINITY) {
            free(scores);
            cwick_error_set(err, CWICK_ERR_ARGUMENT, "logits must be finite or -inf");
            return false;
        }
        scores[i] = yue2_phase_allowed(s->phase, (uint32_t)i)
                  ? yue2_score_round(s, logits[i]) : -INFINITY;
    }
    uint32_t end = yue2_phase_end(s->phase);
    if (s->step < s->config.min_tokens) scores[end] = -INFINITY;
    bool ok = yue2_apply_penalty(s, scores, err);
    size_t finite = 0;
    if (ok) {
        for (size_t i = 0; i < YUE2_VOCAB; i++) {
            if (isnan(scores[i]) || scores[i] == INFINITY) ok = false;
            else if (scores[i] != -INFINITY) finite++;
        }
        if (!ok)
            cwick_error_set(err, CWICK_ERR_ARGUMENT, "logits must be finite or -inf");
    }
    if (ok && !finite) {
        ok = false;
        cwick_error_set(err, CWICK_ERR_STATE, "sampling has no finite selectable logits");
    }
    if (ok && s->config.temperature == 0) {
        uint32_t best = 0;
        float best_score = -INFINITY;
        for (uint32_t i = 0; i < YUE2_VOCAB; i++) {
            if (scores[i] > best_score) { best_score = scores[i]; best = i; }
        }
        yue2_candidate *candidate = malloc(sizeof(*candidate));
        if (!candidate) {
            ok = false;
            cwick_error_set(err, CWICK_ERR_MEMORY, "sampler candidate allocation failed");
        } else {
            candidate[0].score = best_score;
            candidate[0].id = best;
            *out = candidate;
            *out_count = 1;
        }
    } else if (ok) {
        float temperature = s->config.temperature;
        finite = 0;
        for (size_t i = 0; i < YUE2_VOCAB; i++) {
            if (scores[i] == -INFINITY) continue;
            scores[i] = yue2_score_round(s, scores[i] / temperature);
            if (isnan(scores[i]) || scores[i] == INFINITY) {
                ok = false;
                cwick_error_set(err, CWICK_ERR_ARGUMENT,
                                "temperature produced non-finite logits");
                break;
            }
            if (scores[i] != -INFINITY) finite++;
        }
        if (ok && !finite) {
            ok = false;
            cwick_error_set(err, CWICK_ERR_STATE,
                            "temperature removed all selectable logits");
        }
        size_t k = (size_t)s->config.top_k;
        if (k > YUE2_VOCAB) k = YUE2_VOCAB;
        float threshold = -INFINITY;
        float *heap = NULL;
        if (k < finite) {
            heap = malloc(k * sizeof(float));
            if (!heap) ok = false;
            else {
                size_t heap_count = 0;
                for (size_t i = 0; i < YUE2_VOCAB; i++) {
                    if (scores[i] == -INFINITY) continue;
                    if (heap_count < k) yue2_min_heap_push(heap, &heap_count, scores[i]);
                    else if (scores[i] > heap[0]) {
                        yue2_min_heap_pop(heap, &heap_count);
                        yue2_min_heap_push(heap, &heap_count, scores[i]);
                    }
                }
                threshold = heap[0];
            }
        }
        size_t count = 0;
        if (ok) {
            for (size_t i = 0; i < YUE2_VOCAB; i++)
                if (scores[i] != -INFINITY && scores[i] >= threshold) count++;
        }
        yue2_candidate *candidates = ok ? malloc((count ? count : 1) * sizeof(*candidates)) : NULL;
        if (ok && !candidates) ok = false;
        if (ok) {
            size_t at = 0;
            for (uint32_t i = 0; i < YUE2_VOCAB; i++) {
                if (scores[i] != -INFINITY && scores[i] >= threshold) {
                    candidates[at].score = scores[i];
                    candidates[at].id = i;
                    at++;
                }
            }
            if (s->config.top_p < 1) {
                qsort(candidates, count, sizeof(*candidates), yue2_candidate_greater);
                float maximum = candidates[0].score;
                float sum = 0;
                for (size_t i = 0; i < count; i++)
                    sum += expf(candidates[i].score - maximum);
                size_t keep = 0;
                size_t minimum = s->legacy_off ? 3 : 1;
                float cumulative = 0;
                for (size_t i = 0; i < count; i++) {
                    float probability = expf(candidates[i].score - maximum) / sum;
                    probability = yue2_score_round(s, probability);
                    cumulative += probability;
                    float rounded = yue2_score_round(s, cumulative);
                    float previous = yue2_score_round(s, rounded - probability);
                    if (i >= minimum && previous > s->config.top_p) break;
                    keep++;
                }
                count = keep;
                qsort(candidates, count, sizeof(*candidates), yue2_candidate_less);
            }
            *out = candidates;
            *out_count = count;
        }
        free(heap);
        if (!ok && (!err || err->status == CWICK_OK))
            cwick_error_set(err, CWICK_ERR_MEMORY, "sampler candidate allocation failed");
    }
    free(scores);
    return ok;
}

static _Thread_local double *yue2_race_uniforms;
static _Thread_local float *yue2_race_ratios;
static _Thread_local size_t yue2_race_capacity;

typedef struct {
    const float *probabilities;
    const double *uniforms;
    float *ratios;
} yue2_race_arg;

static void yue2_race_range(void *argp, int64_t i0, int64_t i1) {
    yue2_race_arg *a = (yue2_race_arg *)argp;
    for (int64_t i = i0; i < i1; i++) {
        if (a->probabilities[i] == 0) {
            a->ratios[i] = 0.0f;
            continue;
        }
        float exponential = (float)-log1p(-a->uniforms[i]);
        a->ratios[i] = a->probabilities[i] / exponential;
    }
}

static uint32_t yue2_exponential_race(const float *probabilities, size_t count,
                                      yue2_mt19937 *rng) {
    if (count > yue2_race_capacity) {
        double *uniforms = malloc(count * sizeof(*uniforms));
        float *ratios = malloc(count * sizeof(*ratios));
        if (!uniforms || !ratios) {
            free(uniforms);
            free(ratios);
            uint32_t selected = 0;
            float best = -INFINITY;
            for (size_t i = 0; i < count; i++) {
                double uniform = yue2_mt19937_uniform(rng);
                if (probabilities[i] == 0) continue;
                float exponential = (float)-log1p(-uniform);
                float ratio = probabilities[i] / exponential;
                if (ratio > best) { best = ratio; selected = (uint32_t)i; }
            }
            return selected;
        }
        free(yue2_race_uniforms);
        free(yue2_race_ratios);
        yue2_race_uniforms = uniforms;
        yue2_race_ratios = ratios;
        yue2_race_capacity = count;
    }
    for (size_t i = 0; i < count; i++)
        yue2_race_uniforms[i] = yue2_mt19937_uniform(rng);
    yue2_race_arg arg = {probabilities, yue2_race_uniforms, yue2_race_ratios};
    cwick_pool_for_items((int64_t)count, &arg, yue2_race_range);
    uint32_t selected = 0;
    float best = -INFINITY;
    for (size_t i = 0; i < count; i++) {
        if (yue2_race_ratios[i] > best) {
            best = yue2_race_ratios[i];
            selected = (uint32_t)i;
        }
    }
    return selected;
}

static bool yue2_history_reserve(yue2_sampler *s, cwick_error *err) {
    if (s->history_len > s->history_cap || (s->history_cap && !s->history)) {
        cwick_error_set(err, CWICK_ERR_STATE, "invalid sampler history capacity");
        return false;
    }
    if (s->history_len < s->history_cap) return true;
    size_t cap = s->history_cap ? s->history_cap * 2 : 64;
    if (cap < s->history_cap || cap > SIZE_MAX / sizeof(uint32_t)) {
        cwick_error_set(err, CWICK_ERR_MEMORY, "sampler history is too large");
        return false;
    }
    uint32_t *history = realloc(s->history, cap * sizeof(uint32_t));
    if (!history) {
        cwick_error_set(err, CWICK_ERR_MEMORY, "sampler history allocation failed");
        return false;
    }
    s->history = history;
    s->history_cap = cap;
    return true;
}

bool yue2_sampler_next(yue2_sampler *s, const float *logits,
                       uint32_t *token, cwick_error *err) {
    cwick_error_clear(err);
    if (!s || !logits || !token) {
        cwick_error_set(err, CWICK_ERR_ARGUMENT, "invalid sampler arguments");
        return false;
    }
    if (!yue2_history_reserve(s, err)) return false;
    yue2_candidate *candidates = NULL;
    size_t count = 0;
    if (!yue2_build_distribution(s, logits, &candidates, &count, err)) return false;
    uint32_t selected;
    if (s->config.temperature == 0) {
        selected = candidates[0].id;
    } else {
        float *probabilities = calloc(YUE2_VOCAB, sizeof(float));
        if (!probabilities) {
            free(candidates);
            cwick_error_set(err, CWICK_ERR_MEMORY,
                            "sampler probability allocation failed");
            return false;
        }
        float maximum = -INFINITY;
        for (size_t i = 0; i < count; i++)
            if (candidates[i].score > maximum) maximum = candidates[i].score;
        float sum = 0;
        for (size_t i = 0; i < count; i++)
            sum += expf(candidates[i].score - maximum);
        for (size_t i = 0; i < count; i++) {
            float probability = expf(candidates[i].score - maximum) / sum;
            probabilities[candidates[i].id] = yue2_score_round(s, probability);
        }
        selected = yue2_exponential_race(probabilities, YUE2_VOCAB, &s->rng);
        free(probabilities);
    }
    free(candidates);
    if (selected != yue2_phase_end(s->phase)) {
        s->history[s->history_len++] = selected;
    }
    s->step++;
    *token = selected;
    return true;
}

/* Synthetic vocabularies exercise BPE and decoding without a checkpoint. */
static yue2_tokenizer *yue2_synthetic_tokenizer(void) {
    yue2_tokenizer *tok = calloc(1, sizeof(*tok));
    if (!tok) return NULL;
    tok->ordinary_count = YUE2_TEXT_ORDINARY;
    tok->slot_cap = YUE2_HASH_CAP;
    tok->offset = calloc(YUE2_TEXT_ORDINARY, sizeof(uint32_t));
    tok->length = calloc(YUE2_TEXT_ORDINARY, sizeof(uint32_t));
    tok->slots = calloc(tok->slot_cap, sizeof(uint32_t));
    tok->blob_cap = 4096;
    tok->blob = malloc(tok->blob_cap);
    if (!tok->offset || !tok->length || !tok->slots || !tok->blob) {
        yue2_tokenizer_close(tok);
        return NULL;
    }
    for (size_t i = 0; i < 256; i++) {
        unsigned char b = (unsigned char)i;
        if (yue2_vocab_add(tok, &b, 1, (uint32_t)i) != 1 ||
            yue2_vocab_lookup(tok, &b, 1) != (int32_t)i) {
            yue2_tokenizer_close(tok);
            return NULL;
        }
        tok->byte_id[i] = (int32_t)i;
    }
    static const struct { const char *text; uint32_t rank; } merges[] = {
        {"ab", 256}, {"abc", 257}, {"12", 258}, {"!\r\n", 259},
        {"\r\n", 260}, {"  ", 261}, {"'s", 262}, {"!\r", 263},
    };
    for (size_t i = 0; i < sizeof(merges) / sizeof(merges[0]); i++) {
        const unsigned char *s = (const unsigned char *)merges[i].text;
        if (yue2_vocab_add(tok, s, strlen(merges[i].text), merges[i].rank) != 1) {
            yue2_tokenizer_close(tok);
            return NULL;
        }
    }
    for (uint32_t rank = 264; rank < YUE2_TEXT_ORDINARY; rank++) {
        unsigned char filler[16];
        int prefix = snprintf((char *)filler, sizeof(filler), "~fill%06u", rank);
        if (prefix < 0 || yue2_vocab_add(tok, filler, (size_t)prefix, rank) != 1) {
            yue2_tokenizer_close(tok);
            return NULL;
        }
    }
    return tok;
}

static bool yue2_tokenizer_selftest(void) {
    if (YUE2_TEXT_ORDINARY != 151643 || YUE2_EOD != YUE2_TEXT_ORDINARY ||
        YUE2_ABC_START != YUE2_EOD + 204 || YUE2_ABC_END != YUE2_EOD + 205 ||
        YUE2_CODEC_OFFSET + YUE2_CODEC_SIZE != YUE2_LATENT_START)
        return false;
    yue2_tokenizer *tok = yue2_synthetic_tokenizer();
    if (!tok) return false;
    bool ok = false;
    uint32_t *ids = NULL;
    size_t count = 0;
    char *text = NULL;
    if (yue2_tokenizer_vocab_size(tok) != YUE2_TEXT_VOCAB) goto done;
    for (size_t i = 0; i < YUE2_TEXT_ORDINARY; i++)
        if (!tok->length[i]) goto done;
    if (!yue2_tokenizer_encode(tok, "abc", &ids, &count, NULL) ||
        count != 1 || ids[0] != 257) goto done;
    free(ids); ids = NULL;
    if (!yue2_tokenizer_encode(tok, "zabz", &ids, &count, NULL) ||
        count != 3 || ids[0] != 'z' || ids[1] != 256 || ids[2] != 'z')
        goto done;
    free(ids); ids = NULL;
    if (!yue2_tokenizer_encode(tok, "123456", &ids, &count, NULL) || count != 6)
        goto done;
    for (size_t i = 0; i < 6; i++) if (ids[i] != '1' + i) goto done;
    free(ids); ids = NULL;
    if (!yue2_tokenizer_encode(tok, "!\r\n", &ids, &count, NULL) ||
        count != 1 || ids[0] != 259) goto done;
    free(ids); ids = NULL;
    if (!yue2_tokenizer_encode(tok, "  ", &ids, &count, NULL) ||
        count != 1 || ids[0] != 261) goto done;
    free(ids); ids = NULL;
    if (!yue2_tokenizer_encode(tok, "ABC's", &ids, &count, NULL) || count != 4 ||
        ids[0] != 'A' || ids[1] != 'B' || ids[2] != 'C' || ids[3] != 262)
        goto done;
    free(ids); ids = NULL;
    if (!yue2_tokenizer_encode(tok, "Cafe\xcc\x81", &ids, &count, NULL) ||
        !yue2_tokenizer_decode(tok, ids, count, &text, NULL) ||
        strcmp(text, "Caf\xc3\xa9") != 0) goto done;
    free(text); text = NULL;
    uint32_t unicode[] = {0xc3, 0xa9, 0xe2, 0x82, 0xac,
                          0xe4, 0xb8, 0xad, 0xf0, 0x9f, 0x99, 0x82};
    if (!yue2_tokenizer_decode(tok, unicode, sizeof(unicode) / sizeof(unicode[0]),
                               &text, NULL) ||
        strcmp(text, "\xc3\xa9\xe2\x82\xac\xe4\xb8\xad\xf0\x9f\x99\x82") != 0)
        goto done;
    free(text); text = NULL;
    if (!yue2_tokenizer_encode(tok, "<|endoftext|>", &ids, &count, NULL) ||
        !yue2_tokenizer_decode(tok, ids, count, &text, NULL) ||
        strcmp(text, "<|endoftext|>") != 0) goto done;
    for (size_t i = 0; i < count; i++) if (ids[i] >= YUE2_EOD) goto done;
    free(ids); ids = NULL;
    free(text); text = NULL;
    uint32_t specials[] = {YUE2_EOD, YUE2_ABC_START, YUE2_ABC_END,
                           YUE2_EOD + 206, YUE2_EOD + 207,
                           YUE2_MUSIC_START, UINT32_MAX};
    if (!yue2_tokenizer_decode(tok, specials, sizeof(specials) / sizeof(specials[0]),
                               &text, NULL) ||
        strcmp(text, "<|endoftext|><abc></abc><extra_198><extra_199>") != 0)
        goto done;
    free(text); text = NULL;
    uint32_t invalid[] = {0xc3, 'A', 0xe2, 0x82};
    if (!yue2_tokenizer_decode(tok, invalid, 4, &text, NULL) ||
        strcmp(text, "\xef\xbf\xbd" "A\xef\xbf\xbd") != 0) goto done;
    free(text); text = NULL;
    uint32_t nul[] = {0};
    if (!yue2_tokenizer_decode(tok, nul, 1, &text, NULL) ||
        text[0] != '\0' || text[1] != '\0') goto done;
    ok = true;
done:
    free(ids);
    free(text);
    yue2_tokenizer_close(tok);
    return ok;
}

static bool yue2_test_set_history(yue2_sampler *s, const uint32_t *ids, size_t n) {
    free(s->history);
    s->history = NULL;
    s->history_len = s->history_cap = 0;
    if (!n) return true;
    s->history = malloc(n * sizeof(uint32_t));
    if (!s->history) return false;
    memcpy(s->history, ids, n * sizeof(uint32_t));
    s->history_len = s->history_cap = n;
    return true;
}

typedef struct {
    uint32_t selected;
    int ok;
} yue2_small_stack_arg;

static void *yue2_small_stack_race(void *argp) {
    yue2_small_stack_arg *arg = (yue2_small_stack_arg *)argp;
    float *probabilities = calloc(YUE2_VOCAB, sizeof(float));
    if (!probabilities) return NULL;
    probabilities[2] = 1.0f;
    yue2_mt19937 rng;
    yue2_mt19937_init(&rng, 20261129);
    arg->selected = yue2_exponential_race(probabilities, YUE2_VOCAB, &rng);
    arg->ok = 1;
    free(probabilities);
    return NULL;
}

static bool yue2_sampling_selftest(void) {
    static const uint32_t anchor[] = {
        0, 2, 2, 2, 0, 2, 1, 2, 1, 2, 1, 2, 1, 2, 2, 1, 1, 2, 1, 2
    };
    static const uint32_t mt_anchor[] = {
        3499211612u, 581869302u, 3890346734u, 3586334585u
    };
    yue2_mt19937 rng;
    yue2_mt19937_init(&rng, 5489);
    for (size_t i = 0; i < sizeof(mt_anchor) / sizeof(mt_anchor[0]); i++)
        if (yue2_mt19937_u32(&rng) != mt_anchor[i]) return false;

    const float probabilities[3] = {0.1f, 0.2f, 0.7f};
    const float bfloat_probabilities[3] = {
        yue2_bfloat16_round(0.1f), yue2_bfloat16_round(0.2f),
        yue2_bfloat16_round(0.7f)
    };
    for (int bfloat16 = 0; bfloat16 <= 1; bfloat16++) {
        yue2_mt19937_init(&rng, 20261129);
        for (size_t i = 0; i < sizeof(anchor) / sizeof(anchor[0]); i++) {
            uint32_t selected = yue2_exponential_race(
                bfloat16 ? bfloat_probabilities : probabilities, 3, &rng);
            if (selected != anchor[i]) return false;
        }
        if (rng.left != 505 || rng.next != 120) return false;
    }

    const float bfloat_rounding_anchor[11] = {
        0.177734375f, 0.1591796875f, 0.1796875f, 0.08349609375f,
        0.0150146484375f, 0.0322265625f, 0.06640625f, 0.1025390625f,
        0.06103515625f, 0.038330078125f, 0.0830078125f
    };
    yue2_mt19937_init(&rng, 1385);
    if (yue2_exponential_race(bfloat_rounding_anchor, 11, &rng) != 2)
        return false;
    yue2_mt19937_init(&rng, 1385);
    if (yue2_exponential_race(bfloat_rounding_anchor, 11, &rng) != 2)
        return false;

    pthread_attr_t attr;
    pthread_t thread;
    yue2_small_stack_arg small = {UINT32_MAX, 0};
    if (pthread_attr_init(&attr) != 0) return false;
    if (pthread_attr_setstacksize(&attr, 64 * 1024) != 0 ||
        pthread_create(&thread, &attr, yue2_small_stack_race, &small) != 0) {
        pthread_attr_destroy(&attr);
        return false;
    }
    pthread_attr_destroy(&attr);
    if (pthread_join(thread, NULL) != 0 || !small.ok || small.selected != 2)
        return false;

    yue2_sampling cfg = {1, 1, 1, 1, 50, 0, 64};
    yue2_sampler sampler;
    float *logits = malloc(YUE2_VOCAB * sizeof(float));
    if (!logits) return false;
    for (size_t i = 0; i < YUE2_VOCAB; i++) logits[i] = -INFINITY;
    logits[10] = 0;
    bool ok = yue2_sampler_init(&sampler, YUE2_SAMPLE_ABC, &cfg,
                                20261129, 0, NULL);
    if (ok) {
        yue2_mt19937 expected = sampler.rng;
        for (size_t i = 0; i < 2 * YUE2_VOCAB; i++)
            (void)yue2_mt19937_u32(&expected);
        uint32_t token = UINT32_MAX;
        ok = yue2_sampler_next(&sampler, logits, &token, NULL) &&
             token == 10 && sampler.rng.left == 1 && sampler.rng.next == 624 &&
             sampler.rng.state[0] == 1565243427u &&
             sampler.rng.state[1] == 2333775463u &&
             sampler.rng.state[396] == 545636414u &&
             sampler.rng.state[623] == 2536025328u &&
             memcmp(sampler.rng.state, expected.state,
                    sizeof(sampler.rng.state)) == 0;
    }
    yue2_sampler_close(&sampler);
    free(logits);
    return ok;
}

static bool yue2_sampler_checks(void) {
    yue2_sampling cfg = {1, 1, 100, 1, 50, 0, 64};
    yue2_sampler s, other;
    memset(&s, 0, sizeof(s));
    memset(&other, 0, sizeof(other));
    float *logits = malloc(YUE2_VOCAB * sizeof(float));
    yue2_candidate *candidates = NULL;
    size_t count = 0;
    uint32_t token = UINT32_MAX;
    bool ok = false;
    if (!logits) return false;
    for (size_t i = 0; i < YUE2_VOCAB; i++) logits[i] = -INFINITY;
    yue2_sampling bad = cfg;
    bad.temperature = NAN;
    if (yue2_sampler_init(&s, YUE2_SAMPLE_ABC, &bad, 1, 0, NULL)) goto done;
    bad = cfg; bad.top_p = 0;
    if (yue2_sampler_init(&s, YUE2_SAMPLE_ABC, &bad, 1, 0, NULL)) goto done;
    bad = cfg; bad.top_k = 0;
    if (yue2_sampler_init(&s, YUE2_SAMPLE_ABC, &bad, 1, 0, NULL)) goto done;
    bad = cfg; bad.penalty_window = 0;
    if (yue2_sampler_init(&s, YUE2_SAMPLE_ABC, &bad, 1, 0, NULL)) goto done;
    bad = cfg; bad.min_tokens = 65;
    if (yue2_sampler_init(&s, YUE2_SAMPLE_ABC, &bad, 1, 0, NULL)) goto done;
    if (!yue2_sampler_init(&s, YUE2_SAMPLE_ABC, &cfg, 7, 0, NULL)) goto done;
    s.config.temperature = 0;
    logits[10] = 1; logits[YUE2_EOD] = 100; logits[YUE2_CODEC_OFFSET] = 100;
    logits[YUE2_ABC_END] = 2;
    if (!yue2_sampler_next(&s, logits, &token, NULL) || token != YUE2_ABC_END)
        goto done;
    yue2_sampler_close(&s);
    if (!yue2_sampler_init(&s, YUE2_SAMPLE_SEMANTIC, &cfg, 7, 0, NULL)) goto done;
    s.config.temperature = 0;
    logits[YUE2_CODEC_OFFSET] = -INFINITY;
    logits[YUE2_MUSIC_END] = 3; logits[10] = 200;
    if (!yue2_sampler_next(&s, logits, &token, NULL) || token != YUE2_MUSIC_END)
        goto done;
    yue2_sampler_close(&s);
    if (!yue2_sampler_init(&s, YUE2_SAMPLE_SEMANTIC, &cfg, 7, 0, NULL)) goto done;
    s.config.temperature = 0;
    logits[YUE2_MUSIC_END] = -INFINITY;
    logits[YUE2_CODEC_OFFSET] = 1;
    logits[YUE2_CODEC_OFFSET + YUE2_CODEC_SIZE - 1] = 2;
    logits[YUE2_LATENT_START] = 100;
    if (!yue2_sampler_next(&s, logits, &token, NULL) ||
        token != YUE2_CODEC_OFFSET + YUE2_CODEC_SIZE - 1)
        goto done;
    yue2_sampler_close(&s);
    cfg.min_tokens = 2; cfg.max_tokens = 4;
    if (!yue2_sampler_init(&s, YUE2_SAMPLE_SEMANTIC, &cfg, 7, 0, NULL)) goto done;
    s.config.temperature = 0;
    logits[YUE2_CODEC_OFFSET + YUE2_CODEC_SIZE - 1] = -INFINITY;
    logits[YUE2_CODEC_OFFSET] = 1;
    logits[YUE2_CODEC_OFFSET + 1] = 0.5f;
    logits[YUE2_MUSIC_END] = 100;
    if (!yue2_sampler_next(&s, logits, &token, NULL) || token != YUE2_CODEC_OFFSET)
        goto done;
    logits[YUE2_CODEC_OFFSET + 1] = 2;
    if (!yue2_sampler_next(&s, logits, &token, NULL) ||
        token != YUE2_CODEC_OFFSET + 1 ||
        !yue2_sampler_next(&s, logits, &token, NULL) || token != YUE2_MUSIC_END ||
        s.history_len != 2 || s.step != 3)
        goto done;
    yue2_sampler_close(&s);
    cfg.min_tokens = 2; cfg.max_tokens = 4;
    if (!yue2_sampler_init(&s, YUE2_SAMPLE_ABC, &cfg, 7, 0, NULL)) goto done;
    s.config.temperature = 0;
    logits[YUE2_ABC_END] = 100; logits[10] = 1; logits[11] = 0.5f;
    if (!yue2_sampler_next(&s, logits, &token, NULL) || token != 10)
        goto done;
    logits[11] = 2;
    if (!yue2_sampler_next(&s, logits, &token, NULL) || token != 11 ||
        !yue2_sampler_next(&s, logits, &token, NULL) || token != YUE2_ABC_END ||
        s.history_len != 2 || s.step != 3) goto done;
    yue2_sampler_close(&s);
    cfg.min_tokens = 0; cfg.max_tokens = 64;
    if (!yue2_sampler_init(&s, YUE2_SAMPLE_ABC, &cfg, 7, 0, NULL)) goto done;
    uint32_t repeated[] = {10, 10};
    if (!yue2_test_set_history(&s, repeated, 2)) goto done;
    s.config.temperature = 0; s.config.repetition_penalty = 2;
    logits[YUE2_ABC_END] = -INFINITY;
    logits[10] = 4; logits[11] = 3;
    if (!yue2_build_distribution(&s, logits, &candidates, &count, NULL) ||
        count != 1 || candidates[0].id != 11 || candidates[0].score != 3)
        goto done;
    free(candidates); candidates = NULL;
    logits[10] = -1; logits[11] = -2;
    if (!yue2_build_distribution(&s, logits, &candidates, &count, NULL) ||
        count != 1 || candidates[0].id != 11 || candidates[0].score != -2)
        goto done;
    free(candidates); candidates = NULL;
    uint32_t windowed[] = {10, 11};
    if (!yue2_test_set_history(&s, windowed, 2)) goto done;
    s.config.penalty_window = 1; logits[10] = 4; logits[11] = 3;
    if (!yue2_build_distribution(&s, logits, &candidates, &count, NULL) ||
        count != 1 || candidates[0].id != 10) goto done;
    free(candidates); candidates = NULL;
    s.config.penalty_window = 50; s.config.repetition_penalty = 1;
    s.config.temperature = 2; s.history_len = 0;
    logits[10] = 4; logits[11] = -INFINITY;
    if (!yue2_build_distribution(&s, logits, &candidates, &count, NULL) ||
        count != 1 || candidates[0].score != 2) goto done;
    free(candidates); candidates = NULL;
    s.config.temperature = 1; s.config.top_k = 1;
    logits[YUE2_ABC_END] = -INFINITY;
    logits[10] = 5; logits[11] = 5; logits[12] = 4;
    if (!yue2_build_distribution(&s, logits, &candidates, &count, NULL) || count != 2)
        goto done;
    free(candidates); candidates = NULL;
    s.config.top_k = 100; logits[10] = logits[11] = logits[12] = logits[13] = 0;
    s.config.top_p = 0.5f;
    if (!yue2_build_distribution(&s, logits, &candidates, &count, NULL) || count != 3)
        goto done;
    free(candidates); candidates = NULL;
    s.config.top_p = nextafterf(0.5f, 0.0f);
    if (!yue2_build_distribution(&s, logits, &candidates, &count, NULL) || count != 2)
        goto done;
    free(candidates); candidates = NULL;
    s.config.top_p = 0.01f; s.legacy_off = 1;
    if (!yue2_build_distribution(&s, logits, &candidates, &count, NULL) || count != 3)
        goto done;
    free(candidates); candidates = NULL;
    s.legacy_off = 0;
    if (!yue2_build_distribution(&s, logits, &candidates, &count, NULL) || count != 1)
        goto done;
    free(candidates); candidates = NULL;
    yue2_sampler_close(&s);
    cfg.top_k = 2; cfg.top_p = 1; cfg.repetition_penalty = 1;
    if (!yue2_sampler_init(&s, YUE2_SAMPLE_ABC, &cfg, 12345, 0, NULL) ||
        !yue2_sampler_init(&other, YUE2_SAMPLE_ABC, &cfg, 12345, 0, NULL))
        goto done;
    logits[10] = logits[11] = 0;
    logits[12] = logits[13] = -INFINITY;
    for (size_t i = 0; i < 32; i++) {
        uint32_t a, b;
        if (!yue2_sampler_next(&s, logits, &a, NULL) ||
            !yue2_sampler_next(&other, logits, &b, NULL) || a != b)
            goto done;
    }
    if (s.step != 32 || s.history_len != 32) goto done;
    s.config.max_tokens = s.step;
    if (yue2_sampler_next(&s, logits, &token, NULL)) goto done;
    yue2_sampler_close(&s); yue2_sampler_close(&other);
    if (!yue2_sampler_init(&s, YUE2_SAMPLE_ABC, &cfg, 1, 0, NULL)) goto done;
    s.config.repetition_penalty = 2;
    uint32_t invalid_history[] = {YUE2_VOCAB};
    if (!yue2_test_set_history(&s, invalid_history, 1)) goto done;
    if (yue2_sampler_next(&s, logits, &token, NULL)) goto done;
    if (!yue2_test_set_history(&s, NULL, 0)) goto done;
    logits[10] = NAN;
    if (yue2_sampler_next(&s, logits, &token, NULL)) goto done;
    logits[10] = 0;
    float conditional[3] = {1, 2, 3}, unconditional[3] = {4, 6, 8};
    float combined[3];
    if (!yue2_sampler_combine(conditional, unconditional, 3, 0.5f, combined, NULL) ||
        combined[0] != 2.5f || combined[1] != 4 || combined[2] != 5.5f)
        goto done;
    if (!yue2_sampler_combine(conditional, unconditional, 3, 0, combined, NULL) ||
        combined[0] != 4 || combined[1] != 6 || combined[2] != 8)
        goto done;
    if (yue2_sampler_combine(conditional, unconditional, 3, NAN, combined, NULL))
        goto done;
    ok = true;
done:
    free(candidates);
    free(logits);
    yue2_sampler_close(&s);
    yue2_sampler_close(&other);
    return ok;
}

bool yue2_sampler_selftest(void) {
    return yue2_tokenizer_selftest() && yue2_sampling_selftest() &&
           yue2_sampler_checks();
}

/* nc_tok.h — Tekken (Mistral) tokenizer: byte-level BPE over a single
 * tekken.json (piece ranks + pretokenizer pattern + special token table). */
#ifndef CWICK_NC_TOK_H
#define CWICK_NC_TOK_H

#include <stddef.h>
#include <stdint.h>

#include "cwick.h"

typedef struct nc_tok nc_tok;

/* Load <dir>/tekken.json. */
nc_tok *nc_tok_load(const char *dir, cwick_error *err);
void nc_tok_free(nc_tok *t);

int64_t nc_tok_vocab_size(const nc_tok *t);
/* Encode ordinary text (no special-token recognition: specials are inserted
 * by the prompt renderer as ids). Returns 0 on success; *out is malloc'd. */
int nc_tok_encode(const nc_tok *t, const char *s, size_t len, uint32_t **out,
                  int64_t *n);
/* Encode text, optionally recognising special-token literals ("[INST]", ...)
 * as single ids. */
int nc_tok_encode_ext(const nc_tok *t, const char *s, size_t len, uint32_t **out,
                      int64_t *n, int recognize_special);
/* Longest special token literal matching at pos (>=0 id, *slen set), or -1. */
int64_t nc_tok_special_match(const nc_tok *t, const char *s, size_t n, size_t pos,
                             size_t *slen);
int64_t nc_tok_special_count(const nc_tok *t);
const char *nc_tok_special_text(const nc_tok *t, int64_t id);
/* Decode ids to UTF-8 text; special ids emit their token string. 0 on ok. */
int nc_tok_decode(const nc_tok *t, const uint32_t *ids, int64_t n, char **out,
                  size_t *out_len);
/* Piece bytes for a vocab id (specials: their token string). NULL if absent. */
const char *nc_tok_piece(const nc_tok *t, uint32_t id, size_t *len);
/* Special token id by literal string ("[INST]", "</s>", ...), -1 if unknown. */
int64_t nc_tok_special_id(const nc_tok *t, const char *text);

/* Known ids of the v15 layout; valid when nc_tok_load returned non-NULL. */
enum {
    NC_TOK_UNK = 0,
    NC_TOK_BOS = 1,
    NC_TOK_EOS = 2,
    NC_TOK_INST = 3,
    NC_TOK_END_INST = 4,
    NC_TOK_AVAIL_TOOLS = 5,
    NC_TOK_END_AVAIL_TOOLS = 6,
    NC_TOK_TOOL_RESULTS = 7,
    NC_TOK_END_TOOL_RESULTS = 8,
    NC_TOK_TOOL_CALLS = 9,
    NC_TOK_IMG = 10,
    NC_TOK_PAD = 11,
    NC_TOK_IMG_BREAK = 12,
    NC_TOK_IMG_END = 13,
    NC_TOK_SYS = 17,
    NC_TOK_END_SYS = 18,
    NC_TOK_TOOL_CONTENT = 19,
    NC_TOK_ARGS = 32,
    NC_TOK_CALL_ID = 33,
    NC_TOK_THINK = 34,
    NC_TOK_END_THINK = 35,
    NC_TOK_SETTINGS = 36,
    NC_TOK_END_SETTINGS = 37,
};

#endif /* CWICK_NC_TOK_H */

/* ace_tokprobe: load the ACE tokenizer and encode the exact plan-stage chat
 * prompt, printing ids and resolved special ids. Usage: ace_tokprobe <lm-dir> */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cwick.h"

static int64_t special_id(const cwick_tokenizer *tok, const char *text) {
    for (size_t i = 0; i < tok->special_count; i++)
        if (strcmp(tok->special[i].key, text) == 0) return tok->special[i].id;
    return -1;
}

int main(int argc, char **argv) {
    const char *dir = argc > 1 ? argv[1] : "models/ACE-Music/ACE-Music-V1-Flash/lm";
    cwick_model_spec spec;
    memset(&spec, 0, sizeof(spec));
    snprintf(spec.model_type, sizeof(spec.model_type), "%s", "qwen3");
    spec.vocab_size = 280845;
    cwick_error err = {0};
    cwick_tokenizer *tok = NULL;
    if (cwick_tokenizer_load(dir, &spec, &tok, &err) != CWICK_OK) {
        printf("load FAILED: %s\n", err.message);
        return 1;
    }
    printf("vocab=%zu specials=%zu\n", tok->vocab_size, tok->special_count);
    printf("ids: im_start=%lld im_end=%lld think=%lld m0=%lld mlast=%lld\n",
           (long long)special_id(tok, "<|im_start|>"),
           (long long)special_id(tok, "<|im_end|>"),
           (long long)special_id(tok, "</think>"),
           (long long)special_id(tok, "<|00000|>"),
           (long long)special_id(tok, "<|32767|>"));

    const char *caption = "instrumental piano, calm";
    const char *lyric = "[Instrumental]";
    char user[1024], chat[2048];
    snprintf(user, sizeof(user), "# Caption\n%s\n\n# Lyric\n%s\n\n\n# Reference\nnone\nuse_abc: false",
             caption, lyric);
    snprintf(chat, sizeof(chat),
             "<|im_start|>system\n# Instruction\nGenerate audio semantic tokens based on the "
             "given conditions:<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n",
             user);
    uint32_t *ids = NULL;
    int64_t n = 0;
    if (cwick_tokenizer_encode(tok, chat, &ids, &n, &err) != CWICK_OK) {
        printf("encode FAILED: %s\n", err.message);
        return 1;
    }
    printf("n=%lld ids:", (long long)n);
    for (int64_t i = 0; i < n; i++) printf(" %u", ids[i]);
    printf("\n");
    char *back = NULL;
    if (cwick_tokenizer_decode(tok, ids, n, &back, &err) == CWICK_OK && back) {
        printf("roundtrip_ok=%d\n", strcmp(back, chat) == 0);
        free(back);
    }
    free(ids);
    cwick_tokenizer_free(tok);
    return 0;
}

#include <stdio.h>
#include <stdlib.h>
#include "ace_dit.h"
#include "cwick.h"
static float bf16(uint16_t h){ union{uint32_t u;float f;} v; v.u=(uint32_t)h<<16; return v.f; }
int main(int argc, char **argv) {
    const char *dir = argc > 1 ? argv[1] : "models/ACE-Music/ACE-Music-V1-Flash/dit";
    cwick_error err = {0};
    ace_dit *d = ace_dit_open(dir, &err);
    if (!d) { printf("open FAILED: %s\n", err.message); return 1; }
    ace_dit_report(d);
    uint32_t *ids = NULL; int64_t n = 0;
    if (ace_dit_tokenize(d, "instrumental piano trio, calm, warm", &ids, &n, &err)) {
        printf("caption ids n=%lld:", (long long)n);
        for (int64_t i = 0; i < n; i++) printf(" %u", ids[i]);
        printf("\n");
        const uint16_t *row = ace_dit_prompt_embed_row(d, ids[0]);
        printf("embed[%u][0..3]=%.6f %.6f %.6f %.6f dim=%d\n", ids[0],
               bf16(row[0]), bf16(row[1]), bf16(row[2]), bf16(row[3]), ace_dit_tower_dim(d));
        free(ids);
    } else printf("tokenize FAILED: %s\n", err.message);
    ace_dit_close(d);
    return 0;
}

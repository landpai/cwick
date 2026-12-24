/* ace_genprobe: run the ACE LM plan + music stages and print the plan and the
 * first music tokens. Usage: ace_genprobe <lm-dir> [seconds] [music_cap] */
#include <stdio.h>
#include <stdlib.h>

#include "ace_lm.h"
#include "cwick.h"

int main(int argc, char **argv) {
    const char *dir = argc > 1 ? argv[1] : "models/ACE-Music/ACE-Music-V1-Flash/lm";
    int seconds = argc > 2 ? atoi(argv[2]) : 20;
    int cap = argc > 3 ? atoi(argv[3]) : 24;
    cwick_error err = {0};
    ace_lm *lm = ace_lm_open(dir, 8192, &err);
    if (!lm) { printf("open FAILED: %s\n", err.message); return 1; }
    ace_lm_result res;
    if (!ace_lm_generate(lm, "instrumental piano trio, calm, warm", "[Instrumental]",
                         seconds, 42, cap, &res, &err)) {
        printf("generate FAILED: %s\n", err.message);
        ace_lm_close(lm);
        return 1;
    }
    printf("PLAN (%.1fs):\n%s\n", res.plan_seconds, res.plan ? res.plan : "(null)");
    printf("MUSIC count=%lld (%.1fs), first:", (long long)res.music_count, res.music_seconds);
    for (int64_t i = 0; i < res.music_count && i < 16; i++) printf(" %d", res.music[i]);
    printf("\n");
    ace_lm_result_free(&res);
    ace_lm_close(lm);
    return 0;
}

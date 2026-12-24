/* acewire: verify Step-2 wiring — the ACE-Music-V1-Flash root is recognised as a
 * music model, opens (decoder), reports its id/backend, and /v1/generate reports
 * the pending looped-LM+DiT stages. Usage: acewire <ace-root> */
#include <stdio.h>
#include <string.h>

#include "cwick.h"
#include "models.h"
#include "music.h"

int main(int argc, char **argv) {
    const char *dir = argc > 1 ? argv[1] : "models/ACE-Music/ACE-Music-V1-Flash";
    printf("manifest=%d complete=%d\n", cwick_model_music_manifest(dir),
           cwick_model_music_complete(dir));
    cwick_error err = {0};
    music_model *m = music_model_open_ex(dir, NULL, &err);
    if (!m) {
        printf("open FAILED: %s\n", err.message);
        return 1;
    }
    printf("open OK id=%s backend=%d ready=%d\n", music_model_id(m),
           music_model_backend(m), music_model_ready(m));
    music_request req;
    memset(&req, 0, sizeof(req));
    req.task = MUSIC_TASK_GENERATE;
    req.prompt = "test";
    req.lyrics = "";
    req.seconds = 10;
    req.steps = 8;
    req.cfg_scale = 1.0f;
    req.ar_cfg = 1.0f;
    req.temperature = 1.0f;
    unsigned char *wav = NULL;
    size_t wl = 0;
    music_timing tim;
    memset(&tim, 0, sizeof(tim));
    cwick_error_clear(&err);
    bool ok = music_generate(m, &req, &wav, &wl, &tim, &err);
    printf("generate ok=%d backend=%d msg=%s\n", ok, tim.backend, err.message);
    music_model_close(m);
    return ok ? 0 : 2;
}

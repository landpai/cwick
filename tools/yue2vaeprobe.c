#include "yue2.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static void progress(void *ctx, const char *phase, int64_t done,
                     int64_t total, double frac) {
    (void)ctx;
    fprintf(stderr, "phase=%s %lld/%lld %.1f%%\n", phase,
            (long long)done, (long long)total, frac * 100.0);
}

int main(int argc, char **argv) {
    const char *root = argc > 1 ? argv[1] : "models/m-a-p/YuE2-Vae";
    int64_t frames = argc > 2 ? atoll(argv[2]) : 2300;
    if (frames < 1 || frames > 9000) {
        fprintf(stderr, "frames must be in 1..9000\n");
        return 2;
    }
    cwick_error err;
    cwick_error_clear(&err);
    yue2_vae *vae = NULL;
    if (!yue2_vae_open(&vae, root, &err)) {
        fprintf(stderr, "open: %s\n", cwick_error_message(&err));
        return 1;
    }
    float *latents = malloc((size_t)frames * YUE2_LATENT_DIM * sizeof(float));
    if (!latents) { yue2_vae_close(vae); return 1; }
    for (int64_t i = 0; i < frames * YUE2_LATENT_DIM; i++)
        latents[i] = 0.01f * sinf((float)i * 0.37f);
    float *audio = NULL;
    int64_t samples = 0;
    double started = (double)cwick_prof_ns() / 1e6;
    if (!yue2_vae_decode(vae, latents, frames, &audio, &samples,
                         progress, NULL, NULL, &err)) {
        fprintf(stderr, "decode: %s\n", cwick_error_message(&err));
        free(latents); yue2_vae_close(vae); return 1;
    }
    double ms = (double)cwick_prof_ns() / 1e6 - started;
    int finite = 1;
    float peak = 0.0f;
    for (int64_t i = 0; i < samples * YUE2_VAE_CHANNELS; i++) {
        if (!isfinite(audio[i])) { finite = 0; break; }
        if (fabsf(audio[i]) > peak) peak = fabsf(audio[i]);
    }
    printf("frames=%lld samples=%lld expected=%lld finite=%d peak=%.9g decode_ms=%.3f\n",
           (long long)frames, (long long)samples,
           (long long)(frames * YUE2_VAE_RATIO - 64), finite, peak, ms);
    free(audio);
    free(latents);
    yue2_vae_close(vae);
    return finite && samples == frames * YUE2_VAE_RATIO - 64 ? 0 : 1;
}

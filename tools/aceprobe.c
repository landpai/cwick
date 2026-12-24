/* aceprobe: run the ACE-Music decoder on random latents and report timing.
 * Usage: aceprobe <decoder-dir> [frames] */
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "ace_decoder.h"
#include "cwick.h"

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <decoder-dir> [frames]\n", argv[0]); return 2; }
    int frames = argc > 2 ? atoi(argv[2]) : 64;
    cwick_error err = {0};
    double t0 = now_ms();
    ace_decoder *d = NULL;
    if (!ace_decoder_open(&d, argv[1], &err)) {
        fprintf(stderr, "open failed: %s\n", err.message);
        return 1;
    }
    double t1 = now_ms();
    float *lat = (float *)malloc((size_t)frames * ACE_DEC_LATENT_CHANNELS * sizeof(float));
    for (int i = 0; i < frames * ACE_DEC_LATENT_CHANNELS; i++) {
        uint32_t w = (uint32_t)i * 2654435761u;
        lat[i] = ((float)((w >> 9) & 0x3ffu) / 1023.0f - 0.5f) * 0.3f;
    }
    float *pcm = NULL;
    int64_t samples = 0;
    double t2 = now_ms();
    bool ok = ace_decoder_decode(d, lat, frames, &pcm, &samples, NULL, NULL, &err);
    double t3 = now_ms();
    if (!ok) { fprintf(stderr, "decode failed: %s\n", err.message); return 1; }
    double energy = 0.0;
    int nonfinite = 0;
    for (int64_t i = 0; i < samples * 2; i++) {
        if (!(pcm[i] == pcm[i])) { nonfinite++; continue; }
        energy += (double)pcm[i] * pcm[i];
    }
    double maxabs = 0.0;
    for (int64_t i = 0; i < samples * 2; i++) { double a = pcm[i] < 0 ? -pcm[i] : pcm[i]; if (a > maxabs) maxabs = a; }
    if (argc > 3) { FILE *f = fopen(argv[3], "wb"); if (f) { fwrite(pcm, sizeof(float), (size_t)samples * 2, f); fclose(f); } }
    printf("open=%.1fms decode=%.1fms frames=%d samples=%lld finite=%s energy=%.4f maxabs=%.6g first=%.6g %.6g %.6g %.6g\n",
           t1 - t0, t3 - t2, frames, (long long)samples, nonfinite ? "no" : "yes", energy, maxabs,
           pcm[0], pcm[2], pcm[4], pcm[6]);
    free(pcm);
    free(lat);
    ace_decoder_close(d);
    return 0;
}

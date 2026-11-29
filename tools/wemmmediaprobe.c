#include "cwick.h"
#include "log.h"
#include "wemm_audio.h"
#include "wemm_vision.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void dump(const char *path, const float *data, size_t n) {
    const char *p = getenv(path);
    if (!p) return;
    FILE *f = fopen(p, "wb");
    if (f) { fwrite(data, sizeof(float), n, f); fclose(f); }
}

static void stats(const char *name, const float *data, int rows) {
    double sum = 0.0;
    float peak = 0.0f;
    size_t n = (size_t)rows * WEMM_VISION_OUTPUT_DIM;
    for (size_t i = 0; i < n; i++) {
        sum += data[i];
        if (fabsf(data[i]) > peak) peak = fabsf(data[i]);
    }
    printf("%s rows=%d mean=%.9g absmax=%.9g first=%.9g %.9g %.9g %.9g\n",
           name, rows, sum / n, peak, data[0], data[1], data[2], data[3]);
}

int main(int argc, char **argv) {
    const char *root = argc > 1 ? argv[1] : "models/tencent/WeMM-Video-35BA3B";
    cwick_error err;
    cwick_error_clear(&err);
    cwick_safetensors saf;
    if (cwick_safetensors_open(root, &saf, &err) != CWICK_OK) {
        fprintf(stderr, "safetensors: %s\n", cwick_error_message(&err));
        return 1;
    }
    wemm_vision *vision = wemm_vision_open(root, &saf, &err);
    if (!vision) { fprintf(stderr, "vision: %s\n", cwick_error_message(&err)); return 1; }
    wemm_audio *audio = wemm_audio_open(root, &saf, &err);
    if (!audio) { fprintf(stderr, "audio: %s\n", cwick_error_message(&err)); return 1; }

    int width = 64, height = 64;
    uint8_t *rgb = malloc((size_t)width * height * 3);
    for (int y = 0; y < height; y++) for (int x = 0; x < width; x++) {
        size_t i = ((size_t)y * width + x) * 3;
        rgb[i] = (uint8_t)((x * 3 + y) & 255);
        rgb[i + 1] = (uint8_t)((x + y * 5) & 255);
        rgb[i + 2] = (uint8_t)((x * 7 + y * 2) & 255);
    }
    float *image = NULL;
    int gw = 0, gh = 0;
    if (wemm_vision_embed_rgb(vision, rgb, width, height, &image, &gw, &gh, &err) != CWICK_OK) {
        fprintf(stderr, "image embed: %s\n", cwick_error_message(&err));
        return 1;
    }
    stats("image", image, (gw / 2) * (gh / 2));
    dump("WEMM_DUMP_IMAGE", image, (size_t)(gw / 2) * (gh / 2) * WEMM_VISION_OUTPUT_DIM);
    free(image);
    free(rgb);

    size_t samples = 16000;
    float *pcm = malloc(samples * sizeof(float));
    for (size_t i = 0; i < samples; i++)
        pcm[i] = 0.2f * sinf(2.0f * 3.14159265358979323846f * 440.0f * (float)i / 16000.0f);
    float *sound = NULL;
    int rows = 0;
    if (wemm_audio_embed_pcm(audio, pcm, samples, &sound, &rows, &err) != CWICK_OK) {
        fprintf(stderr, "audio embed: %s\n", cwick_error_message(&err));
        return 1;
    }
    stats("audio", sound, rows);
    dump("WEMM_DUMP_AUDIO", sound, (size_t)rows * WEMM_AUDIO_OUTPUT_DIM);
    free(sound);
    free(pcm);
    wemm_audio_close(audio);
    wemm_vision_close(vision);
    cwick_safetensors_close(&saf);
    return 0;
}

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#define HD 128
#define REPS 200000

static double now_ms(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (double)tv.tv_sec * 1e3 + tv.tv_usec / 1e3;
}

static double dot_scalar(const float *a, const float *b) {
    double sum = 0.0;
    for (int i = 0; i < HD; i++) sum += (double)a[i] * (double)b[i];
    return sum;
}

#if defined(__aarch64__)
static double dot_neon_f64(const float *a, const float *b) {
    float64x2_t s0 = vdupq_n_f64(0.0), s1 = s0, s2 = s0, s3 = s0;
    int i = 0;
    for (; i + 8 <= HD; i += 8) {
        s0 = vfmaq_f64(s0, vcvt_f64_f32(vld1_f32(a + i)),
                       vcvt_f64_f32(vld1_f32(b + i)));
        s1 = vfmaq_f64(s1, vcvt_f64_f32(vld1_f32(a + i + 2)),
                       vcvt_f64_f32(vld1_f32(b + i + 2)));
        s2 = vfmaq_f64(s2, vcvt_f64_f32(vld1_f32(a + i + 4)),
                       vcvt_f64_f32(vld1_f32(b + i + 4)));
        s3 = vfmaq_f64(s3, vcvt_f64_f32(vld1_f32(a + i + 6)),
                       vcvt_f64_f32(vld1_f32(b + i + 6)));
    }
    double sum = vgetq_lane_f64(s0, 0) + vgetq_lane_f64(s0, 1) +
                 vgetq_lane_f64(s1, 0) + vgetq_lane_f64(s1, 1) +
                 vgetq_lane_f64(s2, 0) + vgetq_lane_f64(s2, 1) +
                 vgetq_lane_f64(s3, 0) + vgetq_lane_f64(s3, 1);
    for (; i < HD; i++) sum += (double)a[i] * (double)b[i];
    return sum;
}

static float dot_neon_f32(const float *a, const float *b) {
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = s0, s2 = s0, s3 = s0;
    int i = 0;
    for (; i + 16 <= HD; i += 16) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        s2 = vfmaq_f32(s2, vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
        s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    float32x4_t s = vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3));
    float sum = vgetq_lane_f32(s, 0) + vgetq_lane_f32(s, 1) +
                vgetq_lane_f32(s, 2) + vgetq_lane_f32(s, 3);
    for (; i < HD; i++) sum += a[i] * b[i];
    return sum;
}
#endif

static uint16_t bf16(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    return (uint16_t)(u >> 16);
}

static float bfval(uint16_t u) {
    uint32_t bits = (uint32_t)u << 16;
    float x;
    memcpy(&x, &bits, sizeof(x));
    return x;
}

int main(void) {
    float a[HD], b[HD];
    double max_f64 = 0.0, max_f32 = 0.0, sum = 0.0;
    for (int trial = 0; trial < 10000; trial++) {
        for (int i = 0; i < HD; i++) {
            a[i] = bfval(bf16((float)((i * 37 + trial * 17) % 101 - 50) * 0.02f));
            b[i] = bfval(bf16((float)((i * 53 + trial * 29) % 97 - 48) * 0.02f));
        }
        double ref = dot_scalar(a, b);
#if defined(__aarch64__)
        double d64 = fabs(dot_neon_f64(a, b) - ref);
        double d32 = fabs((double)dot_neon_f32(a, b) - ref);
        if (d64 > max_f64) max_f64 = d64;
        if (d32 > max_f32) max_f32 = d32;
#endif
    }
    for (int i = 0; i < HD; i++) {
        a[i] = bfval(bf16((float)(i % 31 - 15) * 0.03f));
        b[i] = bfval(bf16((float)(i % 27 - 13) * 0.04f));
    }
    double t0 = now_ms();
    for (int r = 0; r < REPS; r++) sum += dot_scalar(a, b);
    double scalar_ms = now_ms() - t0;
#if defined(__aarch64__)
    t0 = now_ms();
    for (int r = 0; r < REPS; r++) sum += dot_neon_f64(a, b);
    double f64_ms = now_ms() - t0;
    t0 = now_ms();
    for (int r = 0; r < REPS; r++) sum += dot_neon_f32(a, b);
    double f32_ms = now_ms() - t0;
    printf("scalar_f64 %.1f ns/dot\nneon_f64   %.1f ns/dot (%.2fx), max_error %.6g\n"
           "neon_f32   %.1f ns/dot (%.2fx), max_error %.6g\n",
           scalar_ms * 1e6 / REPS, f64_ms * 1e6 / REPS,
           scalar_ms / f64_ms, max_f64, f32_ms * 1e6 / REPS,
           scalar_ms / f32_ms, max_f32);
#else
    printf("scalar_f64 %.1f ns/dot\n", scalar_ms * 1e6 / REPS);
#endif
    printf("sink %.9g\n", sum);
    return 0;
}

/* neon_compat.h — scalar NEON compatibility layer for non-ARM hosts.
 *
 * Included only when !defined(__aarch64__). Every type and intrinsic keeps the
 * exact ARM NEON semantics so the same kernels compile and produce the same
 * results on x86_64; the Apple Silicon build never includes this file.
 */
#ifndef CWICK_NEON_COMPAT_H
#define CWICK_NEON_COMPAT_H

#include <stdint.h>
#include <string.h>

typedef struct { float    v[4];  } float32x4_t;
typedef struct { uint16_t v[4];  } uint16x4_t;
typedef struct { uint16_t v[8];  } uint16x8_t;
typedef struct { uint8_t  v[8];  } uint8x8_t;
typedef struct { uint8_t  v[16]; } uint8x16_t;
typedef struct { uint32_t v[4];  } uint32x4_t;
typedef struct { uint16_t v[4];  } float16x4_t;

static inline float cw_f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {
            float f = (float)mant * (1.0f / 65536.0f);
            memcpy(&bits, &f, 4);
            bits |= sign;
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &bits, 4);
    return out;
}

static inline float32x4_t vdupq_n_f32(float a) {
    float32x4_t r; for (int i = 0; i < 4; i++) r.v[i] = a; return r;
}
static inline uint8x16_t vdupq_n_u8(uint8_t a) {
    uint8x16_t r; for (int i = 0; i < 16; i++) r.v[i] = a; return r;
}
static inline uint8x8_t vdup_n_u8(uint8_t a) {
    uint8x8_t r; for (int i = 0; i < 8; i++) r.v[i] = a; return r;
}
static inline uint16x8_t vdupq_n_u16(uint16_t a) {
    uint16x8_t r; for (int i = 0; i < 8; i++) r.v[i] = a; return r;
}
static inline uint32x4_t vdupq_n_u32(uint32_t a) {
    uint32x4_t r; for (int i = 0; i < 4; i++) r.v[i] = a; return r;
}

static inline float32x4_t vld1q_f32(const float *p) {
    float32x4_t r; for (int i = 0; i < 4; i++) r.v[i] = p[i]; return r;
}
static inline uint8x16_t vld1q_u8(const uint8_t *p) {
    uint8x16_t r; for (int i = 0; i < 16; i++) r.v[i] = p[i]; return r;
}
static inline uint16x8_t vld1q_u16(const uint16_t *p) {
    uint16x8_t r; for (int i = 0; i < 8; i++) r.v[i] = p[i]; return r;
}
static inline uint8x8_t vld1_u8(const uint8_t *p) {
    uint8x8_t r; for (int i = 0; i < 8; i++) r.v[i] = p[i]; return r;
}
static inline uint16x4_t vld1_u16(const uint16_t *p) {
    uint16x4_t r; for (int i = 0; i < 4; i++) r.v[i] = p[i]; return r;
}
static inline void vst1q_f32(float *p, float32x4_t a) {
    for (int i = 0; i < 4; i++) p[i] = a.v[i];
}
static inline void vst1_u16(uint16_t *p, uint16x4_t a) {
    for (int i = 0; i < 4; i++) p[i] = a.v[i];
}

static inline uint8x8_t vget_low_u8(uint8x16_t a) {
    uint8x8_t r; for (int i = 0; i < 8; i++) r.v[i] = a.v[i]; return r;
}
static inline uint8x8_t vget_high_u8(uint8x16_t a) {
    uint8x8_t r; for (int i = 0; i < 8; i++) r.v[i] = a.v[i + 8]; return r;
}
static inline uint16x4_t vget_low_u16(uint16x8_t a) {
    uint16x4_t r; for (int i = 0; i < 4; i++) r.v[i] = a.v[i]; return r;
}
static inline uint16x4_t vget_high_u16(uint16x8_t a) {
    uint16x4_t r; for (int i = 0; i < 4; i++) r.v[i] = a.v[i + 4]; return r;
}

static inline float32x4_t vaddq_f32(float32x4_t a, float32x4_t b) {
    float32x4_t r; for (int i = 0; i < 4; i++) r.v[i] = a.v[i] + b.v[i]; return r;
}
static inline uint16x8_t vaddq_u16(uint16x8_t a, uint16x8_t b) {
    uint16x8_t r; for (int i = 0; i < 8; i++) r.v[i] = (uint16_t)(a.v[i] + b.v[i]); return r;
}
static inline uint32x4_t vaddq_u32(uint32x4_t a, uint32x4_t b) {
    uint32x4_t r; for (int i = 0; i < 4; i++) r.v[i] = a.v[i] + b.v[i]; return r;
}
static inline float32x4_t vmulq_f32(float32x4_t a, float32x4_t b) {
    float32x4_t r; for (int i = 0; i < 4; i++) r.v[i] = a.v[i] * b.v[i]; return r;
}
static inline float32x4_t vmulq_n_f32(float32x4_t a, float b) {
    float32x4_t r; for (int i = 0; i < 4; i++) r.v[i] = a.v[i] * b; return r;
}
static inline float32x4_t vfmaq_f32(float32x4_t acc, float32x4_t a, float32x4_t b) {
    float32x4_t r; for (int i = 0; i < 4; i++) r.v[i] = acc.v[i] + a.v[i] * b.v[i]; return r;
}
static inline float32x4_t vfmaq_n_f32(float32x4_t acc, float32x4_t a, float b) {
    float32x4_t r; for (int i = 0; i < 4; i++) r.v[i] = acc.v[i] + a.v[i] * b; return r;
}
static inline float vaddvq_f32(float32x4_t a) {
    return (a.v[0] + a.v[1]) + (a.v[2] + a.v[3]);
}

static inline uint8x8_t vand_u8(uint8x8_t a, uint8x8_t b) {
    uint8x8_t r; for (int i = 0; i < 8; i++) r.v[i] = a.v[i] & b.v[i]; return r;
}
static inline uint8x16_t vandq_u8(uint8x16_t a, uint8x16_t b) {
    uint8x16_t r; for (int i = 0; i < 16; i++) r.v[i] = a.v[i] & b.v[i]; return r;
}
static inline uint16x8_t vandq_u16(uint16x8_t a, uint16x8_t b) {
    uint16x8_t r; for (int i = 0; i < 8; i++) r.v[i] = a.v[i] & b.v[i]; return r;
}
static inline uint32x4_t vandq_u32(uint32x4_t a, uint32x4_t b) {
    uint32x4_t r; for (int i = 0; i < 4; i++) r.v[i] = a.v[i] & b.v[i]; return r;
}
static inline uint16x8_t vorrq_u16(uint16x8_t a, uint16x8_t b) {
    uint16x8_t r; for (int i = 0; i < 8; i++) r.v[i] = a.v[i] | b.v[i]; return r;
}

static inline uint16x8_t vshlq_n_u16(uint16x8_t a, int n) {
    uint16x8_t r; for (int i = 0; i < 8; i++) r.v[i] = (uint16_t)(a.v[i] << n); return r;
}
static inline uint8x8_t vshr_n_u8(uint8x8_t a, int n) {
    uint8x8_t r; for (int i = 0; i < 8; i++) r.v[i] = (uint8_t)(a.v[i] >> n); return r;
}
static inline uint8x16_t vshrq_n_u8(uint8x16_t a, int n) {
    uint8x16_t r; for (int i = 0; i < 16; i++) r.v[i] = (uint8_t)(a.v[i] >> n); return r;
}
static inline uint32x4_t vshrq_n_u32(uint32x4_t a, int n) {
    uint32x4_t r; for (int i = 0; i < 4; i++) r.v[i] = a.v[i] >> n; return r;
}
static inline uint16x8_t vshll_n_u8(uint8x8_t a, int n) {
    uint16x8_t r; for (int i = 0; i < 8; i++) r.v[i] = (uint16_t)((uint16_t)a.v[i] << n); return r;
}
static inline uint32x4_t vshll_n_u16(uint16x4_t a, int n) {
    uint32x4_t r; for (int i = 0; i < 4; i++) r.v[i] = (uint32_t)a.v[i] << n; return r;
}
static inline uint16x8_t vmovl_u8(uint8x8_t a) {
    uint16x8_t r; for (int i = 0; i < 8; i++) r.v[i] = a.v[i]; return r;
}
static inline uint16x4_t vmovn_u32(uint32x4_t a) {
    uint16x4_t r; for (int i = 0; i < 4; i++) r.v[i] = (uint16_t)a.v[i]; return r;
}

static inline float16x4_t vreinterpret_f16_u16(uint16x4_t a) {
    float16x4_t r; for (int i = 0; i < 4; i++) r.v[i] = a.v[i]; return r;
}
static inline float32x4_t vcvt_f32_f16(float16x4_t a) {
    float32x4_t r; for (int i = 0; i < 4; i++) r.v[i] = cw_f16_to_f32(a.v[i]); return r;
}
static inline float32x4_t vreinterpretq_f32_u32(uint32x4_t a) {
    float32x4_t r; for (int i = 0; i < 4; i++) memcpy(&r.v[i], &a.v[i], 4); return r;
}
static inline uint32x4_t vreinterpretq_u32_f32(float32x4_t a) {
    uint32x4_t r; for (int i = 0; i < 4; i++) memcpy(&r.v[i], &a.v[i], 4); return r;
}
static inline uint8x8_t vqtbl1_u8(uint8x16_t tbl, uint8x8_t idx) {
    uint8x8_t r; for (int i = 0; i < 8; i++) r.v[i] = (idx.v[i] < 16) ? tbl.v[idx.v[i]] : 0; return r;
}
static inline uint8x16_t vqtbl1q_u8(uint8x16_t tbl, uint8x16_t idx) {
    uint8x16_t r; for (int i = 0; i < 16; i++) r.v[i] = (idx.v[i] < 16) ? tbl.v[idx.v[i]] : 0; return r;
}

#endif /* CWICK_NEON_COMPAT_H */

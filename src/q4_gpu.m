// q4_gpu.m — ObjC quarantine for the Qwen4 full-step Metal forward.
//
// q4_gpu.c owns the layer schedule; this unit owns only what needs the Metal
// runtime: the second shader library (the Qwen4-only kernels), its pipeline
// states, and the encode calls.
//
// The encoder itself is not created here. q35_gpu.m already owns the one
// command buffer and the one *serial* encoder a step needs, and its helpers
// (q35m_begin / q35m_flush / q35m_resolve / q35m_alloc) are buffer-agnostic
// -- they take an MTLBuffer plus a byte offset, so they bind Qwen4's weights
// and Qwen4's arena exactly as they bind Qwen3.5's. Splitting the runtime into
// two encoders would give two command buffers per step, which is the cost this
// design exists to avoid; instead this file appends to the encoder that is
// already open.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "cwick.h"
#include "log.h"
#include "q35_gpu.h"
#include "q4_gpu.h"

extern const char *cwick_q4_shader_source(void);

/* Pipeline states in declaration order. */
enum {
    P_MOE_GEMV, P_MOE_GEMV16, P_ROUTER, P_ROUTER_OLD, P_HC_RMS, P_HC_GATE,
    P_HC_INJ,
    P_HC_COMB,
    P_SILU_SCALE, P_GDN, P_L2, P_MOE_COMB, P_DOT, P_PLE_GATHER, P_PLE_GATE,
    P_PLE_CONV, P_N
};
static const char *const P_NAME[P_N] = {
    "q4_moe_gemv", "q4_moe_gemv16", "q4_router_topk", "q4_router_topk_legacy",
    "q4_hc_rms", "q4_hc_gate",
    "q4_hc_inj",
    "q4_hc_combine", "q4_silu_scale", "q4_gdn", "q4_l2norm",
    "q4_moe_combine", "q4_dot", "q4_ple_gather", "q4_ple_gate",
    "q4_ple_conv",
};

static id<MTLComputePipelineState> g_ps[P_N];
static int g_up;
static int g_moe16 = -1;
static int g_moe_slots = -1;    /* 0 = every routed slot */
static int g_moe_rep = 1;       /* launches per call, 1 in production */
static int g_rk_old = -1;       /* legacy top-k, for the A/B only */

int q4m_up(void) { return g_up; }

int q4m_init(void) {
    if (g_up) return 1;
    id<MTLDevice> dev = (__bridge id<MTLDevice>)q35m_device();
    if (!dev) return 0;
    NSError *err = nil;
    NSString *src = [NSString stringWithUTF8String:cwick_q4_shader_source()];
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
    if (!lib) {
        CWICK_INFO("q4gpu", "shader compile failed: %s",
                   err ? err.localizedDescription.UTF8String : "(no error)");
        return 0;
    }
    for (int i = 0; i < P_N; i++) {
        id<MTLFunction> fn = [lib newFunctionWithName:
                                  [NSString stringWithUTF8String:P_NAME[i]]];
        if (!fn) {
            CWICK_INFO("q4gpu", "kernel %s missing from the library", P_NAME[i]);
            return 0;
        }
        g_ps[i] = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!g_ps[i]) {
            CWICK_INFO("q4gpu", "pipeline %s failed: %s", P_NAME[i],
                       err ? err.localizedDescription.UTF8String : "(no error)");
            return 0;
        }
    }
    g_up = 1;
    CWICK_INFO("q4gpu", "%d Qwen4 kernels compiled", P_N);
    return 1;
}

/* Arg structs: byte-for-byte what the shader declares. */
typedef struct { uint32_t k, cols, rows_per_tg, srows, ncb, xstride, pad1, pad2; }
    a_moe;
typedef struct { uint32_t n, wstride; float eps; uint32_t pad; } a_hcrms;
typedef struct { uint32_t e, hc, pad0, pad1; } a_hcg;
typedef struct { uint32_t qheads; float eps; float qscale; uint32_t pad; } a_l2;
typedef struct { uint32_t hk, hv, key_dim, val_dim, group; float eps;
                 uint32_t pad0, pad1; } a_gdn;
typedef struct { uint32_t nh, hd, rows_per_shard, dim; float scale;
                 uint32_t pad0, pad1; } a_pleg;
typedef struct { uint32_t hd, conv, dil, hrows; } a_plec;

/* Two uint32s, in the same order the shaders' `uint2` declares them. The
 * Metal vector types do not exist in ObjC, and passing a struct keeps the
 * layout explicit at both ends. */
typedef struct { uint32_t x, y; } q4u2;

#define ENC(i) id<MTLComputeCommandEncoder> enc = q4_enc(); \
               if (!enc) return 0; q35m_barrier_auto(); \
               [enc setComputePipelineState:g_ps[i]]

static id<MTLComputeCommandEncoder> q4_enc(void) {
    return (__bridge id<MTLComputeCommandEncoder>)q35m_encoder();
}

int q4m_moe_gemv(void *w, size_t woff, void *sc, size_t scoff,
                 void *ids, size_t idoff, void *x, size_t xoff,
                 void *out, size_t ooff, void *woffs, size_t wfoff,
                 void *soffs, size_t sfoff, uint32_t k, uint32_t cols,
                 uint32_t srows, uint32_t ncb, uint32_t slots,
                 uint32_t xstride) {
    if (!q4_enc() || !w || !sc || !ids || !x || !out || !woffs || !soffs)
        return 0;
    /* Two shapes of the same sum. CWICK_Q4_MOE16 picks the 16-byte one, and
     * the choice is cached because this runs 240 times per step. */
    if (g_moe16 < 0) g_moe16 = getenv("CWICK_Q4_MOE16") != NULL;
    /* Measurement-only overrides. `SLOTS` asks for fewer experts than the
     * step needs (answering whether the block is billed per byte or per
     * dispatch); `TPG` changes how many rows one threadgroup covers. Both
     * default to the production shape, and the values are read once because
     * this runs 960 times per step. */
    if (g_moe_slots < 0) {
        g_moe_slots = 0;
        const char *s = getenv("CWICK_Q4_MOE_SLOTS");
        if (s) {
            int n = atoi(s);
            if (n > 0 && n <= 8) g_moe_slots = n;
        }
        const char *r = getenv("CWICK_Q4_MOE_REPEAT");
        if (r) {
            int n = atoi(r);
            if (n > 0 && n <= 16) g_moe_rep = n;
        }
    }
    if (g_moe_slots > 0 && slots > (uint32_t)g_moe_slots)
        slots = (uint32_t)g_moe_slots;
    const uint32_t rows = 8u;   /* one simdgroup per row, 256 threads */
    ENC(g_moe16 ? P_MOE_GEMV16 : P_MOE_GEMV);
    a_moe a = { k, cols, rows, srows, ncb, xstride, 0u, 0u };
    [enc setBytes:&a length:sizeof(a) atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)w offset:woff atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)sc offset:scoff atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)ids offset:idoff atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)x offset:xoff atIndex:4];
    [enc setBuffer:(__bridge id<MTLBuffer>)out offset:ooff atIndex:5];
    [enc setBuffer:(__bridge id<MTLBuffer>)woffs offset:wfoff atIndex:6];
    [enc setBuffer:(__bridge id<MTLBuffer>)soffs offset:sfoff atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(1, (cols + rows - 1u) / rows, slots)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    /* CWICK_Q4_MOE_REPEAT issues the same dispatch again, which is how the
     * per-dispatch cost gets separated from the per-byte one: the grid and the
     * data are identical, only the launch count grows. */
    for (int r = 1; r < g_moe_rep; r++)
        [enc dispatchThreadgroups:MTLSizeMake(1, (cols + rows - 1u) / rows, slots)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 1;
}

int q4m_router_topk(void *logits, size_t loff, void *ids, size_t ioff,
                    void *wts, size_t woff, void *selmap, size_t soff,
                    uint32_t ne, uint32_t topk) {
    if (!q4_enc() || !logits || !ids || !wts || !selmap) return 0;
    if (ne == 0 || ne > 256u || topk == 0 || topk > 8u) return 0;
    if (g_rk_old < 0) g_rk_old = getenv("CWICK_Q4_RK_LEGACY") != NULL;
    ENC(g_rk_old ? P_ROUTER_OLD : P_ROUTER);
    q4u2 a = { ne, topk };
    [enc setBytes:&a length:sizeof(a) atIndex:4];
    [enc setBuffer:(__bridge id<MTLBuffer>)logits offset:loff atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)ids offset:ioff atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)wts offset:woff atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)selmap offset:soff atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 1;
}

int q4m_hc_rms(void *x, size_t xoff, void *w, size_t woff, void *out,
               size_t ooff, uint32_t n, uint32_t wstride, float eps,
               uint32_t rows) {
    if (!q4_enc() || !x || !w || !out) return 0;
    if (getenv("CWICK_Q4_GPU_RMSTRACE")) {
        /* What the encoder is about to bind, read back through the same
         * pointers the kernel will get. A buffer can be the right object at
         * encode time and still hold zeros when the dispatch runs, so this is
         * a lower bound on what is wrong, not a proof of what is right. */
        const float *xp = (const float *)[(__bridge id<MTLBuffer>)x contents];
        const float *wp = (const float *)[(__bridge id<MTLBuffer>)w contents];
        fprintf(stderr, "q4g: hc_rms x %p+%zu %.6f  w %p+%zu %.6f %.6f  "
                        "out %p+%zu n %u stride %u rows %u\n",
                x, xoff, (double)xp[xoff / 4], w, woff,
                (double)wp[woff / 4], (double)wp[woff / 4 + 1],
                out, ooff, n, wstride, rows);
        fflush(stderr);
    }
    ENC(P_HC_RMS);
    a_hcrms a = { n, wstride, eps, 0u };
    [enc setBytes:&a length:sizeof(a) atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)x offset:xoff atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)w offset:woff atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)out offset:ooff atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 1;
}

int q4m_hc_gate(void *gate, size_t goff, void *xn, size_t xoff, void *mixed,
                size_t moff, uint32_t e, uint32_t hc) {
    if (!q4_enc() || !gate || !xn || !mixed) return 0;
    ENC(P_HC_GATE);
    a_hcg a = { e, hc, 0u, 0u };
    [enc setBytes:&a length:sizeof(a) atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)gate offset:goff atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)xn offset:xoff atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)mixed offset:moff atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((e + 255u) / 256u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 1;
}

int q4m_hc_inj(void *tmp, size_t toff, void *inj, size_t ioff, uint32_t hc) {
    if (!q4_enc() || !tmp || !inj) return 0;
    ENC(P_HC_INJ);
    [enc setBytes:&hc length:sizeof(hc) atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)tmp offset:toff atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)inj offset:ioff atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    return 1;
}

int q4m_hc_combine(void *R, size_t roff, void *out, size_t ooff, void *inj,
                   size_t ioff, uint32_t e, uint32_t hc) {
    if (!q4_enc() || !R || !out || !inj) return 0;
    ENC(P_HC_COMB);
    a_hcg a = { e, hc, 0u, 0u };
    [enc setBytes:&a length:sizeof(a) atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)R offset:roff atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)out offset:ooff atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)inj offset:ioff atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(hc, (e + 255u) / 256u, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 1;
}

int q4m_silu_scale(void *v, size_t off, uint32_t n, uint32_t divisor) {
    if (!q4_enc() || !v) return 0;
    ENC(P_SILU_SCALE);
    q4u2 a = { n, divisor };
    [enc setBytes:&a length:sizeof(a) atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)v offset:off atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake((n + 255u) / 256u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 1;
}

int q4m_gdn(void *S, size_t soff, void *qkv, size_t qoff, void *z, size_t zoff,
            void *nw, size_t nwoff, void *decay, size_t decoff, void *beta,
            size_t betoff, void *out, size_t ooff, uint32_t hk, uint32_t hv,
            uint32_t key_dim, uint32_t val_dim, uint32_t group, float eps) {
    if (!q4_enc() || !S || !qkv || !z || !nw || !decay || !beta || !out)
        return 0;
    ENC(P_GDN);
    a_gdn a = { hk, hv, key_dim, val_dim, group, eps, 0u, 0u };
    [enc setBytes:&a length:sizeof(a) atIndex:7];
    [enc setBuffer:(__bridge id<MTLBuffer>)S offset:soff atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)qkv offset:qoff atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)z offset:zoff atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)nw offset:nwoff atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)decay offset:decoff atIndex:4];
    [enc setBuffer:(__bridge id<MTLBuffer>)beta offset:betoff atIndex:5];
    [enc setBuffer:(__bridge id<MTLBuffer>)out offset:ooff atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(hv, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return 1;
}

int q4m_l2norm(void *y, size_t off, uint32_t qheads, float eps, float qscale,
               uint32_t heads) {
    if (!q4_enc() || !y) return 0;
    ENC(P_L2);
    a_l2 a = { qheads, eps, qscale, 0u };
    [enc setBytes:&a length:sizeof(a) atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)y offset:off atIndex:0];
    [enc dispatchThreadgroups:MTLSizeMake(heads, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return 1;
}

int q4m_moe_combine(void *y, size_t yoff, void *wts, size_t woff, void *shy,
                    size_t shoff, void *sg, size_t sgoff, void *out,
                    size_t ooff, uint32_t dim, uint32_t topk) {
    if (!q4_enc() || !y || !wts || !shy || !sg || !out) return 0;
    ENC(P_MOE_COMB);
    q4u2 a = { dim, topk };
    [enc setBytes:&a length:sizeof(a) atIndex:5];
    [enc setBuffer:(__bridge id<MTLBuffer>)y offset:yoff atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)wts offset:woff atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)shy offset:shoff atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)sg offset:sgoff atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)out offset:ooff atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((dim + 255u) / 256u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 1;
}

int q4m_dot(void *x, size_t xoff, void *v, size_t voff, void *out,
            size_t ooff, uint32_t n) {
    if (!q4_enc() || !x || !v || !out) return 0;
    ENC(P_DOT);
    [enc setBytes:&n length:sizeof(n) atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)x offset:xoff atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)v offset:voff atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)out offset:ooff atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 1;
}

int q4m_ple_gather(void *shard0, void *shard1, void *shard2, void *shard3,
                   void *rows, size_t roff, void *emb, size_t eoff,
                   uint32_t nh, uint32_t hd, uint32_t rows_per_shard,
                   uint32_t dim, float scale) {
    if (!q4_enc() || !rows || !emb) return 0;
    ENC(P_PLE_GATHER);
    a_pleg a = { nh, hd, rows_per_shard, dim, scale, 0u, 0u };
    [enc setBytes:&a length:sizeof(a) atIndex:0];
    /* A missing shard binds the first one; the gather then reads the wrong
     * rows rather than faulting, which is why the caller only takes this path
     * when every shard it needs resolved. */
    [enc setBuffer:(__bridge id<MTLBuffer>)(shard0 ? shard0 : shard3) offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)(shard1 ? shard1 : shard0) offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)(shard2 ? shard2 : shard0) offset:0 atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)(shard3 ? shard3 : shard0) offset:0 atIndex:4];
    [enc setBuffer:(__bridge id<MTLBuffer>)rows offset:roff atIndex:5];
    [enc setBuffer:(__bridge id<MTLBuffer>)emb offset:eoff atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake((nh * hd + 255u) / 256u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 1;
}

int q4m_ple_gate(void *keyn, size_t koff, void *query, size_t qoff, void *val,
                 size_t voff, void *gated, size_t goff, uint32_t dim,
                 uint32_t hc) {
    if (!q4_enc() || !keyn || !query || !val || !gated) return 0;
    ENC(P_PLE_GATE);
    q4u2 a = { dim, hc };
    [enc setBytes:&a length:sizeof(a) atIndex:4];
    [enc setBuffer:(__bridge id<MTLBuffer>)keyn offset:koff atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)query offset:qoff atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)val offset:voff atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)gated offset:goff atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(hc, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 1;
}

int q4m_ple_conv(void *normed, size_t noff, void *cw, size_t coff, void *hist,
                 size_t hoff, void *gated, size_t goff, void *R, size_t roff,
                 uint32_t hd, uint32_t conv, uint32_t dil, uint32_t hrows) {
    if (!q4_enc() || !normed || !cw || !hist || !gated || !R) return 0;
    ENC(P_PLE_CONV);
    a_plec a = { hd, conv, dil, hrows };
    [enc setBytes:&a length:sizeof(a) atIndex:5];
    [enc setBuffer:(__bridge id<MTLBuffer>)normed offset:noff atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)cw offset:coff atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)hist offset:hoff atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)gated offset:goff atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)R offset:roff atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((hd + 255u) / 256u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 1;
}

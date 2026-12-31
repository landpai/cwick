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
    P_PLE_CONV, P_GEMV_MULTI, P_GEMV2_GU, P_MOE_GEMV_GU, P_HC_CR, P_HC_GI,
    P_GDN_F, P_HC_UGI, P_MOE_SHCOMB, P_CONV_L2, P_ACG, P_MOE_SHCOMB2, P_ROUTER_FAST, P_HC_DOWN, P_FLASH, P_HEAD16, P_GQA_SCORE, P_GQA_AV,
    P_QSA_QKN, P_QSA_BK, P_QSA_SCORE, P_QSA_TOPK, P_QSA_GATHER, P_N
};
static const char *const P_NAME[P_N] = {
    "q4_moe_gemv", "q4_moe_gemv16", "q4_router_topk", "q4_router_topk_legacy",
    "q4_hc_rms", "q4_hc_gate",
    "q4_hc_inj",
    "q4_hc_combine", "q4_silu_scale", "q4_gdn", "q4_l2norm",
    "q4_moe_combine", "q4_dot", "q4_ple_gather", "q4_ple_gate",
    "q4_ple_conv",
    "q4_gemv_multi", "q4_gemv2_gu", "q4_moe_gemv_gu",
    "q4_hc_combine_rms", "q4_hc_gate_inj",
    "q4_gdn_fused", "q4_hc_up_gate_inj", "q4_moe_shared_combine",
    "q4_conv_l2", "q4_attn_combine_gate", "q4_moe_shared_combine2",
    "q4_router_topk_fast",
    "q4_hc_down_silu",
    "q4_attn_flash_short",
    "q4_head_gemv",
    "q4_attn_scores_gqa", "q4_attn_av_gqa",
    "q4_qsa_qkn", "q4_qsa_blockkey", "q4_qsa_scores", "q4_qsa_topk",
    "q4_qsa_gather",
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
    if (g_rk_old < 0) {
        if (getenv("CWICK_Q4_RK_LEGACY")) g_rk_old = 2;
        else if (getenv("CWICK_Q4_RK_ONEPASS")) g_rk_old = 0;
        else g_rk_old = 1;
    }
    ENC(g_rk_old == 2 ? P_ROUTER_OLD : (g_rk_old == 1 ? P_ROUTER_FAST : P_ROUTER));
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
/* ---- fused kernels -------------------------------------------------- */

typedef struct {
    uint32_t k, cols0, cols1, cols2, cols3;
    uint32_t o0, o1, o2, o3;
    uint32_t act, divisor, pad0, pad1;
    uint32_t lead0, lead1, lead2, lead3;
} a_gemv_multi;

int q4m_gemv_multi(void *out, size_t ooff, void *x, size_t xoff,
                   void *w0, size_t w0o, uint32_t c0, size_t o0,
                   void *w1, size_t w1o, uint32_t c1, size_t o1,
                   void *w2, size_t w2o, uint32_t c2, size_t o2,
                   void *w3, size_t w3o, uint32_t c3, size_t o3,
                   uint32_t k, uint32_t actmask, float divisor) {
    if (!q4_enc() || !out || !x || !k) return 0;
    if ((c0 && !w0) || (c1 && !w1) || (c2 && !w2) || (c3 && !w3)) return 0;
    void *fb = w0 ? w0 : (w1 ? w1 : (w2 ? w2 : w3));
    if (!fb) return 0;
    uint64_t total = (uint64_t)c0 + c1 + c2 + c3;
    if (!total) return 0;
    /* Small row counts (the hyper-connection down matrix is 256 rows) leave
     * most GPU cores idle at 8 rows per threadgroup; 2 rows per group gives
     * them enough threadgroups to spread across every core. */
    const uint32_t rpt = total < 1024u ? 2u : 8u;
    uint32_t le[4];
    const uint32_t wo[4] = { (uint32_t)w0o, (uint32_t)w1o,
                             (uint32_t)w2o, (uint32_t)w3o };
    for (int i = 0; i < 4; i++) {
        uint32_t ph = wo[i] & 15u;
        le[i] = ph == 0u ? 0u : (ph == 8u ? 4u : 16u);
    }
    ENC(P_GEMV_MULTI);
    a_gemv_multi a = { k, c0, c1, c2, c3,
                       (uint32_t)((ooff + o0) / 4), (uint32_t)((ooff + o1) / 4),
                       (uint32_t)((ooff + o2) / 4), (uint32_t)((ooff + o3) / 4),
                       actmask, (uint32_t)divisor, rpt, 0u,
                       le[0], le[1], le[2], le[3] };
    [enc setBytes:&a length:sizeof(a) atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)(w0 ? w0 : fb) offset:w0 ? w0o : 0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)(w1 ? w1 : fb) offset:w1 ? w1o : 0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)(w2 ? w2 : fb) offset:w2 ? w2o : 0 atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)(w3 ? w3 : fb) offset:w3 ? w3o : 0 atIndex:4];
    [enc setBuffer:(__bridge id<MTLBuffer>)x offset:xoff atIndex:5];
    [enc setBuffer:(__bridge id<MTLBuffer>)out offset:0 atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(1, (NSUInteger)((total + rpt - 1u) / rpt), 1)
        threadsPerThreadgroup:MTLSizeMake(rpt * 32u, 1, 1)];
    return 1;
}

typedef struct { uint32_t k, cols, e, pad1; } a_gemv2;

int q4m_gemv2_gu(void *w0, size_t w0o, void *w1, size_t w1o,
                 void *x, size_t xoff, void *out, size_t ooff,
                 void *shin, size_t shino, void *shgw, size_t shgwo,
                 void *sgout, size_t sgo, uint32_t k, uint32_t cols,
                 uint32_t e) {
    if (!q4_enc() || !w0 || !w1 || !x || !out || !shin || !shgw || !sgout ||
        !k || !cols || !e)
        return 0;
    ENC(P_GEMV2_GU);
    a_gemv2 a = { k, cols, e, 0u };
    [enc setBytes:&a length:sizeof(a) atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)w0 offset:w0o atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)w1 offset:w1o atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)x offset:xoff atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)out offset:ooff atIndex:4];
    [enc setBuffer:(__bridge id<MTLBuffer>)shin offset:shino atIndex:5];
    [enc setBuffer:(__bridge id<MTLBuffer>)shgw offset:shgwo atIndex:6];
    [enc setBuffer:(__bridge id<MTLBuffer>)sgout offset:sgo atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(1, (cols + 7u) / 8u, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 1;
}

int q4m_moe_gemv_gu(void *w, size_t woff, void *sc, size_t scoff,
                    void *ids, size_t idoff, void *x, size_t xoff,
                    void *out, size_t ooff,
                    void *wog, size_t wogoff, void *sog, size_t sogoff,
                    void *wou, size_t wouoff, void *sou, size_t souoff,
                    uint32_t k, uint32_t cols, uint32_t srows,
                    uint32_t ncb, uint32_t slots) {
    if (!q4_enc() || !w || !sc || !ids || !x || !out || !wog || !sog ||
        !wou || !sou)
        return 0;
    ENC(P_MOE_GEMV_GU);
    a_moe a = { k, cols, 8u, srows, ncb, 0u, 0u, 0u };
    [enc setBytes:&a length:sizeof(a) atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)w offset:woff atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)sc offset:scoff atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)ids offset:idoff atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)x offset:xoff atIndex:4];
    [enc setBuffer:(__bridge id<MTLBuffer>)out offset:ooff atIndex:5];
    [enc setBuffer:(__bridge id<MTLBuffer>)wog offset:wogoff atIndex:6];
    [enc setBuffer:(__bridge id<MTLBuffer>)sog offset:sogoff atIndex:7];
    [enc setBuffer:(__bridge id<MTLBuffer>)wou offset:wouoff atIndex:8];
    [enc setBuffer:(__bridge id<MTLBuffer>)sou offset:souoff atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(1, (cols + 7u) / 8u, slots)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 1;
}

typedef struct { uint32_t e, hc, wstride; float eps; } a_hc_cr;

int q4m_hc_combine_rms(void *R, size_t roff, void *out, size_t ooff,
                       void *blk, size_t boff, void *inj, size_t ioff,
                       void *w, size_t woff, uint32_t e, uint32_t hc,
                       uint32_t wstride, float eps) {
    if (!q4_enc() || !R || !out || !blk || !inj || !w) return 0;
    ENC(P_HC_CR);
    a_hc_cr a = { e, hc, wstride, eps };
    [enc setBytes:&a length:sizeof(a) atIndex:5];
    [enc setBuffer:(__bridge id<MTLBuffer>)R offset:roff atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)out offset:ooff atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)blk offset:boff atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)inj offset:ioff atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)w offset:woff atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(hc, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
    return 1;
}

int q4m_hc_gate_inj(void *gate, size_t goff, void *xn, size_t xoff,
                    void *mixed, size_t moff, void *tmp, size_t toff,
                    void *inj, size_t ioff, uint32_t e, uint32_t hc) {
    if (!q4_enc() || !gate || !xn || !mixed || !tmp || !inj) return 0;
    ENC(P_HC_GI);
    a_hcg a = { e, hc, 0u, 0u };
    [enc setBytes:&a length:sizeof(a) atIndex:5];
    [enc setBuffer:(__bridge id<MTLBuffer>)gate offset:goff atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)xn offset:xoff atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)mixed offset:moff atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)tmp offset:toff atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)inj offset:ioff atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((e + 255u) / 256u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 1;
}
typedef struct { uint32_t k, e, hc, pad; } a_ugi;

int q4m_hc_up_gate_inj(void *w, size_t woff, void *x, size_t xoff,
                       void *xn, size_t xnoff, void *tmp, size_t tmpoff,
                       void *mixed, size_t moff, void *inj, size_t ioff,
                       uint32_t k, uint32_t e, uint32_t hc) {
    if (!q4_enc() || !w || !x || !xn || !tmp || !mixed || !inj) return 0;
    if (hc > 4u) return 0;
    ENC(P_HC_UGI);
    a_ugi a = { k, e, hc, 0u };
    [enc setBytes:&a length:sizeof(a) atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)w offset:woff atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)x offset:xoff atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)xn offset:xnoff atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)tmp offset:tmpoff atIndex:4];
    [enc setBuffer:(__bridge id<MTLBuffer>)mixed offset:moff atIndex:5];
    [enc setBuffer:(__bridge id<MTLBuffer>)inj offset:ioff atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(1, (e + 1u) / 2u, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 1;
}

int q4m_gdn_fused(void *S, size_t soff, void *qkv, size_t qoff, void *z,
                  size_t zoff, void *nw, size_t nwoff, void *ga, size_t gaoff,
                  void *gb, size_t gboff, void *alog, size_t alooff, void *dtb,
                  size_t dtboff, void *out, size_t ooff,
                  uint32_t hk, uint32_t hv, uint32_t key_dim, uint32_t val_dim,
                  uint32_t group, float eps) {
    if (!q4_enc() || !S || !qkv || !z || !nw || !ga || !gb || !alog || !dtb ||
        !out)
        return 0;
    ENC(P_GDN_F);
    a_gdn a = { hk, hv, key_dim, val_dim, group, eps, 0u, 0u };
    [enc setBytes:&a length:sizeof(a) atIndex:7];
    [enc setBuffer:(__bridge id<MTLBuffer>)S offset:soff atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)qkv offset:qoff atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)z offset:zoff atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)nw offset:nwoff atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)out offset:ooff atIndex:4];
    [enc setBuffer:(__bridge id<MTLBuffer>)ga offset:gaoff atIndex:8];
    [enc setBuffer:(__bridge id<MTLBuffer>)gb offset:gboff atIndex:9];
    [enc setBuffer:(__bridge id<MTLBuffer>)alog offset:alooff atIndex:10];
    [enc setBuffer:(__bridge id<MTLBuffer>)dtb offset:dtboff atIndex:11];
    [enc dispatchThreadgroups:MTLSizeMake(hv, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return 1;
}

typedef struct { uint32_t sf, e, topk, pad; } a_shc;

int q4m_moe_shared_combine(void *shg, size_t shgoff, void *shd, size_t shdoff,
                           void *mixed, size_t moff, void *shgw, size_t shgwoff,
                           void *y, size_t yoff, void *wts, size_t wtoff,
                           void *out, size_t ooff, uint32_t sf, uint32_t e,
                           uint32_t topk) {
    if (!q4_enc() || !shg || !shd || !mixed || !shgw || !y || !wts || !out)
        return 0;
    ENC(P_MOE_SHCOMB);
    a_shc a = { sf, e, topk, 0u };
    [enc setBytes:&a length:sizeof(a) atIndex:7];
    [enc setBuffer:(__bridge id<MTLBuffer>)shg offset:shgoff atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)shd offset:shdoff atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)mixed offset:moff atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)shgw offset:shgwoff atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)y offset:yoff atIndex:4];
    [enc setBuffer:(__bridge id<MTLBuffer>)wts offset:wtoff atIndex:5];
    [enc setBuffer:(__bridge id<MTLBuffer>)out offset:ooff atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(1, (e + 7u) / 8u, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 1;
}
typedef struct { uint32_t qkv, taps, nheads, qheads; float eps, qscale, pad0, pad1; } a_conv_l2;

int q4m_conv_l2(void *mix, size_t moff, void *convT, size_t coff,
                void *st, size_t soff, void *stp, size_t stpoff,
                void *y, size_t yoff, uint32_t qkv, uint32_t taps,
                uint32_t nheads, uint32_t qheads, float eps, float qscale) {
    if (!q4_enc() || !mix || !convT || !st || !stp || !y) return 0;
    ENC(P_CONV_L2);
    a_conv_l2 a = { qkv, taps, nheads, qheads, eps, qscale, 0.0f, 0.0f };
    [enc setBytes:&a length:sizeof(a) atIndex:4];
    [enc setBuffer:(__bridge id<MTLBuffer>)mix offset:moff atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)convT offset:coff atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)st offset:soff atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)y offset:yoff atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)stp offset:stpoff atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake((qkv + 127u) / 128u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return 1;
}

typedef struct { uint32_t nchunks, heads, hd, pad; } a_acg;

int q4m_attn_combine_gate(void *part, size_t po, void *o, size_t oo,
                          void *qg, size_t qo, uint32_t nchunks,
                          uint32_t heads, uint32_t hd) {
    if (!q4_enc() || !part || !o || !qg) return 0;
    ENC(P_ACG);
    a_acg a = { nchunks, heads, hd, 0u };
    [enc setBytes:&a length:sizeof(a) atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)part offset:po atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)o offset:oo atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)qg offset:qo atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(heads, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(hd, 1, 1)];
    return 1;
}

typedef struct { uint32_t sf, e, topk, f; uint32_t ncb, pad0, pad1, pad2; } a_shc2;

int q4m_moe_shared_combine2(void *shg, size_t shgoff, void *shd, size_t shdoff,
                            void *mixed, size_t moff, void *shgw, size_t shgwoff,
                            void *out, size_t ooff, void *dw, size_t dwoff,
                            void *ds, size_t dsoff, void *ids, size_t idoff,
                            void *eg, size_t egoff, void *wod, size_t wodo,
                            void *sod, size_t sodo, void *wts, size_t wtoff,
                            uint32_t sf, uint32_t e, uint32_t topk,
                            uint32_t f, uint32_t ncb) {
    if (!q4_enc() || !shg || !shd || !mixed || !shgw || !out || !dw || !ds ||
        !ids || !eg || !wod || !sod || !wts)
        return 0;
    ENC(P_MOE_SHCOMB2);
    a_shc2 a = { sf, e, topk, f, ncb, 0u, 0u, 0u };
    [enc setBytes:&a length:sizeof(a) atIndex:12];
    [enc setBuffer:(__bridge id<MTLBuffer>)shg offset:shgoff atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)shd offset:shdoff atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)mixed offset:moff atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)shgw offset:shgwoff atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)out offset:ooff atIndex:4];
    [enc setBuffer:(__bridge id<MTLBuffer>)dw offset:dwoff atIndex:5];
    [enc setBuffer:(__bridge id<MTLBuffer>)ds offset:dsoff atIndex:6];
    [enc setBuffer:(__bridge id<MTLBuffer>)ids offset:idoff atIndex:7];
    [enc setBuffer:(__bridge id<MTLBuffer>)eg offset:egoff atIndex:8];
    [enc setBuffer:(__bridge id<MTLBuffer>)wod offset:wodo atIndex:9];
    [enc setBuffer:(__bridge id<MTLBuffer>)sod offset:sodo atIndex:10];
    [enc setBuffer:(__bridge id<MTLBuffer>)wts offset:wtoff atIndex:11];
    [enc dispatchThreadgroups:MTLSizeMake(1, (e + 3u) / 4u, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return 1;
}
typedef struct { uint32_t rank, hc, k, pad; } a_hcd;

int q4m_hc_down_silu(void *wd, size_t wdo, void *wi, size_t wio,
                     void *x, size_t xoff, void *lo, size_t looff,
                     void *tmp, size_t tmpoff, uint32_t rank, uint32_t hc,
                     uint32_t k) {
    if (!q4_enc() || !wd || !wi || !x || !lo || !tmp || !hc) return 0;
    if ((k % 1024u) != 0u) return 0;
    ENC(P_HC_DOWN);
    a_hcd a = { rank, hc, k, 0u };
    [enc setBytes:&a length:sizeof(a) atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)wd offset:wdo atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)wi offset:wio atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)x offset:xoff atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)lo offset:looff atIndex:4];
    [enc setBuffer:(__bridge id<MTLBuffer>)tmp offset:tmpoff atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(rank + hc, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 1;
}
typedef struct { uint32_t heads, hd, kv, keys; uint32_t group; float scale;
                 uint32_t pad0, pad1; } a_flash;

int q4m_attn_flash_short(void *q, size_t qo, void *kc, size_t ko,
                         void *vc, size_t vo, void *qg, size_t qgo,
                         void *o, size_t oo, uint32_t heads, uint32_t hd,
                         uint32_t kv, uint32_t keys, uint32_t group,
                         float scale) {
    if (!q4_enc() || !q || !kc || !vc || !qg || !o || keys > 256u) return 0;
    ENC(P_FLASH);
    a_flash a = { heads, hd, kv, keys, group, scale, 0u, 0u };
    [enc setBytes:&a length:sizeof(a) atIndex:5];
    [enc setBuffer:(__bridge id<MTLBuffer>)q offset:qo atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)kc offset:ko atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)vc offset:vo atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)qg offset:qgo atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)o offset:oo atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(heads, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(hd, 1, 1)];
    return 1;
}
typedef struct { uint32_t k, cols, lead, pad; } a_head16;

int q4m_head_gemv16(void *w, size_t woff, void *x, size_t xoff, void *out,
                    size_t ooff, uint32_t k, uint32_t cols, uint32_t lead) {
    if (!q4_enc() || !w || !x || !out || !k || !cols) return 0;
    ENC(P_HEAD16);
    a_head16 a = { k, cols, lead, 0u };
    [enc setBytes:&a length:sizeof(a) atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)w offset:woff atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)x offset:xoff atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)out offset:ooff atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1, (cols + 7u) / 8u, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 1;
}
typedef struct { uint32_t heads, hd, kv, keys; uint32_t group, pad0;
                 float scale, pad1; uint32_t idx, pad2; } a_gqa_score;

int q4m_attn_scores_gqa(void *q, size_t qo, void *kc, size_t ko,
                        void *s, size_t so, void *sel, size_t seloff,
                        uint32_t heads, uint32_t hd,
                        uint32_t kv, uint32_t keys, uint32_t group,
                        float scale, uint32_t idx) {
    if (!q4_enc() || !q || !kc || !s || !group || (heads % group) != 0u ||
        !sel)
        return 0;
    ENC(P_GQA_SCORE);
    a_gqa_score a = { heads, hd, kv, keys, group, 0u, scale, 0.0f,
                      idx, 0u };
    [enc setBytes:&a length:sizeof(a) atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)q offset:qo atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)kc offset:ko atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)s offset:so atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)sel offset:seloff atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(heads / group, (keys + 31u) / 32u, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 1;
}

typedef struct { uint32_t hd, kv, keys, chunk; uint32_t nchunks, group;
                 uint32_t heads, pad; uint32_t idx, pad2; } a_gqa_av;

int q4m_attn_av_gqa(void *s, size_t so, void *vc, size_t vo,
                    void *part, size_t po, void *sel, size_t seloff,
                    uint32_t heads, uint32_t hd,
                    uint32_t kv, uint32_t keys, uint32_t group,
                    uint32_t chunk, uint32_t nchunks, uint32_t idx) {
    if (!q4_enc() || !s || !vc || !part || !sel || group != 8u || hd != 256u ||
        (heads % group) != 0u)
        return 0;
    ENC(P_GQA_AV);
    a_gqa_av a = { hd, kv, keys, chunk, nchunks, group, heads, 0u, idx, 0u };
    [enc setBytes:&a length:sizeof(a) atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)s offset:so atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)vc offset:vo atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)part offset:po atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)sel offset:seloff atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(heads / group, nchunks, 1)
        threadsPerThreadgroup:MTLSizeMake(hd, 1, 1)];
    return 1;
}

/* ------------------------------------------------------------------ */
/* QSA indexer + block-sparse decode helpers                           */
/* ------------------------------------------------------------------ */
typedef struct { uint32_t nq, hd, rotary; float eps; } a_qsa_qkn;

int q4m_qsa_qkn(void *qkraw, size_t qkoff, void *qout, size_t qooff,
                void *qnw, size_t qnoff, void *kc, size_t kcoff,
                void *cos, size_t co, void *sin, size_t so,
                uint32_t nq, uint32_t hd, uint32_t rotary, float eps) {
    if (!q4_enc() || !qkraw || !qout || !qnw || !kc || !cos || !sin ||
        !nq || !hd)
        return 0;
    ENC(P_QSA_QKN);
    a_qsa_qkn a = { nq, hd, rotary, eps };
    [enc setBytes:&a length:sizeof(a) atIndex:7];
    [enc setBuffer:(__bridge id<MTLBuffer>)qkraw offset:qkoff atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)qout offset:qooff atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)qnw offset:qnoff atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)qkraw
             offset:(qkoff + (size_t)nq * (size_t)hd * sizeof(float))
              atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)kc offset:kcoff atIndex:4];
    [enc setBuffer:(__bridge id<MTLBuffer>)cos offset:co atIndex:5];
    [enc setBuffer:(__bridge id<MTLBuffer>)sin offset:so atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(nq + 1u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 1;
}

typedef struct { uint32_t hd, rotary, comp; float eps; } a_qsa_bk;

int q4m_qsa_blockkey(void *raw, size_t rawoff, void *blk, size_t blkoff,
                     void *knw, size_t knoff, void *cos, size_t co,
                     void *sin, size_t so, uint32_t hd, uint32_t rotary,
                     uint32_t comp, float eps) {
    if (!q4_enc() || !raw || !blk || !knw || !cos || !sin || !hd) return 0;
    ENC(P_QSA_BK);
    a_qsa_bk a = { hd, rotary, comp, eps };
    [enc setBytes:&a length:sizeof(a) atIndex:5];
    [enc setBuffer:(__bridge id<MTLBuffer>)raw offset:rawoff atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)blk offset:blkoff atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)knw offset:knoff atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)cos offset:co atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)sin offset:so atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    return 1;
}

typedef struct { uint32_t nh, hd, nblk; float scale; } a_qsa_score;

int q4m_qsa_scores(void *qidx, size_t qioff, void *blk, size_t blkoff,
                   void *scores, size_t soff, uint32_t nh, uint32_t hd,
                   uint32_t nblk, float scale) {
    if (!q4_enc() || !qidx || !blk || !scores || !nblk || nh != 4u ||
        hd != 128u)
        return 0;
    ENC(P_QSA_SCORE);
    a_qsa_score a = { nh, hd, nblk, scale };
    [enc setBytes:&a length:sizeof(a) atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)qidx offset:qioff atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)blk offset:blkoff atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)scores offset:soff atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(nblk, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return 1;
}

typedef struct { uint32_t nblk, k, bs, tail, limit, pad0, pad1, pad2; }
    a_qsa_topk;

int q4m_qsa_topk(void *scores, size_t soff, void *sel, size_t seloff,
                 uint32_t nblk, uint32_t k, uint32_t bs, uint32_t tail,
                 uint32_t limit) {
    if (!q4_enc() || !scores || !sel || !nblk || !k || !bs || nblk <= k)
        return 0;
    ENC(P_QSA_TOPK);
    a_qsa_topk a = { nblk, k, bs, tail, limit, 0u, 0u, 0u };
    [enc setBytes:&a length:sizeof(a) atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)scores offset:soff atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)sel offset:seloff atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(512, 1, 1)];
    return 1;
}

typedef struct { uint32_t count, kvdim, pad0, pad1; } a_qsa_gather;

int q4m_qsa_gather(void *sel, size_t seloff, void *kc, size_t kcoff,
                   void *vc, size_t vcoff, void *kbuf, size_t kboff,
                   void *vbuf, size_t vboff, uint32_t count, uint32_t kvdim) {
    if (!q4_enc() || !sel || !kc || !vc || !kbuf || !vbuf || !count || !kvdim)
        return 0;
    ENC(P_QSA_GATHER);
    a_qsa_gather a = { count, kvdim, 0u, 0u };
    [enc setBytes:&a length:sizeof(a) atIndex:5];
    [enc setBuffer:(__bridge id<MTLBuffer>)sel offset:seloff atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)kc offset:kcoff atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)vc offset:vcoff atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)kbuf offset:kboff atIndex:3];
    [enc setBuffer:(__bridge id<MTLBuffer>)vbuf offset:vboff atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(count, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    return 1;
}

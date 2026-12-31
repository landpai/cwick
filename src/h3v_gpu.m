/* h3v_gpu.m — Metal device, pipelines and kernels for video generation.
 *
 * Video generation uses three kernel families:
 *
 *   gemm_bf16   DiT and text projections. The checkpoint's BF16 bytes stay in
 *               the mmap and are staged as BF16 tiles; the activation is staged
 *               to BF16 as well and the product accumulates in FP32 fragments.
 *   gemm_f32    VAE projections. Those weights are F32 and stay F32 through
 *               the fragment product, so the decoder keeps its checkpoint
 *               precision instead of inheriting the DiT's BF16 activation.
 *   attn        One tiled flash kernel instantiated for 128-wide DiT heads
 *               and 64-wide decoder heads. Neither materialises a score
 *               matrix wider than one key block.
 *
 * Weight shards are adopted as no-copy buffers over the pages the loader
 * already mapped. A no-copy buffer only works when the pages are in the
 * GPU page table, so the adopt walk touches one byte per page first.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mach/mach_time.h>

#include "h3v_gpu.h"

static inline double cwick_h3v_cb_start(id<MTLCommandBuffer> cb) {
#if defined(__aarch64__)
    return cb.GPUStartTime;
#else
    (void)cb; return 0.0;
#endif
}
static inline double cwick_h3v_cb_end(id<MTLCommandBuffer> cb) {
#if defined(__aarch64__)
    return cb.GPUEndTime;
#else
    (void)cb; return 0.0;
#endif
}

#define H3VM_TG 128

static const char *H3VM_MSL =     "\n"
    "#include <metal_stdlib>\n"
    "#include <metal_simdgroup_matrix>\n"
    "using namespace metal;\n"
    "\n"
    "#define TG_M 64\n"
    "#define TG_N 64\n"
    "#define TG_K 16\n"
    "#define AM 64\n"
    "#define AK 16\n"
    "\n"
    "static float bf16_rn(float x) {\n"
    "    uint u = as_type<uint>(x);\n"
    "    u += ((u >> 15) & 1u) + ((u >> 16) & 1u);\n"
    "    return as_type<float>(u & 0xffff0000u);\n"
    "}\n"
    "\n"
    "/* ---- projection kernels ------------------------------------------- */\n"
    "struct gargs { int rows, k, cols, lda, ldc; long woff; int qpart, qhd, accum; };\n"
    "\n"
    "/* The release shards store a fused QKV projection one head at a time as\n"
    " * [q | k | v]. Select one plane at GEMM time so no separate copy of the\n"
    " * 21504-row weight tile, and no post-pass over the output, is needed. */\n"
    "inline int weight_row(int col, int qpart, int qhd) {\n"
    "    return (col / qhd) * 3 * qhd + qpart * qhd + (col % qhd);\n"
    "}\n"
    "\n"
    "/* out[rows][cols] = A[rows][k] @ W[cols][k]^T. Both operands are staged in\n"
    " * the checkpoint's dtype; the accumulator is FP32. */\n"
    "template<typename T, typename F>\n"
    "static void gemm_core(device const float *A,\n"
    "                      device const T *Wr,\n"
    "                      device float *C,\n"
    "                      constant gargs &a,\n"
    "                      uint2 tg,\n"
    "                      uint2 lid,\n"
    "                      uint sgi,\n"
    "                      threadgroup float (*tC)[TG_N],\n"
    "                      threadgroup T (*tA)[TG_K],\n"
    "                      threadgroup T (*tB)[TG_K]) {\n"
    "    device const T *W = (device const T *)((device const char *)Wr + a.woff);\n"
    "    int m0 = (int)tg.y * TG_M, n0 = (int)tg.x * TG_N;\n"
    "    int mg = (int)(sgi >> 1) * 32, ng = (int)(sgi & 1) * 32;\n"
    "    int lin = (int)lid.x;\n"
    "    simdgroup_float8x8 acc[4][4];\n"
    "    for (int i = 0; i < 4; i++)\n"
    "        for (int j = 0; j < 4; j++)\n"
    "            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    for (int k0 = 0; k0 < a.k; k0 += TG_K) {\n"
    "        for (int pass = 0; pass < TG_M * TG_K / 128; pass++) {\n"
    "            int idx = pass * 128 + lin;\n"
    "            int r = idx / TG_K, c = idx % TG_K;\n"
    "            int gm = m0 + r, gn = n0 + r, gk = k0 + c;\n"
    "            int wr = (a.qpart >= 0) ? weight_row(gn, a.qpart, a.qhd) : gn;\n"
    "            int wlim = (a.qpart >= 0) ? (a.cols / a.qhd) * 3 * a.qhd : a.cols;\n"
    "            T av = (gm < a.rows) ? T(A[(long)gm * a.lda + gk]) : T(0.0f);\n"
    "            T bv = (wr < wlim) ? W[(long)wr * a.k + gk] : T(0.0f);\n"
    "            tA[r][c] = av;\n"
    "            tB[r][c] = bv;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (int kf = 0; kf < TG_K / 8; kf++) {\n"
    "            F af[4], bf[4];\n"
    "            for (int mi = 0; mi < 4; mi++)\n"
    "                simdgroup_load(af[mi], &tA[mg + mi * 8][kf * 8], TG_K);\n"
    "            for (int ni = 0; ni < 4; ni++)\n"
    "                simdgroup_load(bf[ni], &tB[ng + ni * 8][kf * 8], TG_K,\n"
    "                               ulong2(0, 0), true);\n"
    "            for (int mi = 0; mi < 4; mi++)\n"
    "                for (int ni = 0; ni < 4; ni++)\n"
    "                    simdgroup_multiply_accumulate(acc[mi][ni], af[mi], bf[ni],\n"
    "                                                  acc[mi][ni]);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    for (int mi = 0; mi < 4; mi++)\n"
    "        for (int ni = 0; ni < 4; ni++)\n"
    "            simdgroup_store(acc[mi][ni], &tC[mg + mi * 8][ng + ni * 8], TG_N);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (int pass = 0; pass < 32; pass++) {\n"
    "        int idx = pass * 128 + lin;\n"
    "        int r = idx / TG_N, c = idx % TG_N;\n"
    "        int gm = m0 + r, gn = n0 + c;\n"
    "        if (gm < a.rows && gn < a.cols) {\n"
    "            long ci = (long)gm * a.ldc + gn;\n"
    "            C[ci] = a.accum ? C[ci] + tC[r][c] : tC[r][c];\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void gemm_bf16(device const float *A [[buffer(0)]],\n"
    "                      device const bfloat *Wr [[buffer(1)]],\n"
    "                      device float *C [[buffer(2)]],\n"
    "                      constant gargs &a [[buffer(3)]],\n"
    "                      uint2 tg [[threadgroup_position_in_grid]],\n"
    "                      uint2 lid [[thread_position_in_threadgroup]],\n"
    "                      uint sgi [[simdgroup_index_in_threadgroup]]) {\n"
    "    threadgroup float tC[TG_M][TG_N];\n"
    "    threadgroup bfloat tA[TG_M][TG_K];\n"
    "    threadgroup bfloat tB[TG_N][TG_K];\n"
    "    gemm_core<bfloat, simdgroup_bfloat8x8>(A, Wr, C, a, tg, lid, sgi, tC, tA, tB);\n"
    "}\n"
    "\n"
    "template<typename T, typename F>\n"
    "static void gemm_core_small(device const float *A,\n"
    "                            device const T *Wr,\n"
    "                            device float *C,\n"
    "                            constant gargs &a,\n"
    "                            uint2 tg,\n"
    "                            uint2 lid,\n"
    "                            uint sgi,\n"
    "                            threadgroup float (*tC)[TG_N],\n"
    "                            threadgroup T (*tA)[TG_K],\n"
    "                            threadgroup T (*tB)[TG_K]) {\n"
    "    constexpr int TM = 16;\n"
    "    device const T *W = (device const T *)((device const char *)Wr + a.woff);\n"
    "    int m0 = (int)tg.y * TM, n0 = (int)tg.x * TG_N;\n"
    "    int mg = (int)(sgi >> 1) * 8, ng = (int)(sgi & 1) * 32;\n"
    "    int lin = (int)lid.x;\n"
    "    simdgroup_float8x8 acc[1][4];\n"
    "    for (int i = 0; i < 1; i++)\n"
    "        for (int j = 0; j < 4; j++)\n"
    "            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    for (int k0 = 0; k0 < a.k; k0 += TG_K) {\n"
    "        for (int pass = 0; pass < TM * TG_K / 128; pass++) {\n"
    "            int idx = pass * 128 + lin;\n"
    "            int r = idx / TG_K, c = idx % TG_K;\n"
    "            int gm = m0 + r, gk = k0 + c;\n"
    "            tA[r][c] = (gm < a.rows) ? T(A[(long)gm * a.lda + gk]) : T(0.0f);\n"
    "        }\n"
    "        for (int pass = 0; pass < TG_M * TG_K / 128; pass++) {\n"
    "            int idx = pass * 128 + lin;\n"
    "            int r = idx / TG_K, c = idx % TG_K;\n"
    "            int gn = n0 + r, gk = k0 + c;\n"
    "            tB[r][c] = (gn < a.cols) ? W[(long)gn * a.k + gk] : T(0.0f);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (int kf = 0; kf < TG_K / 8; kf++) {\n"
    "            F af[1], bf[4];\n"
    "            for (int mi = 0; mi < 1; mi++)\n"
    "                simdgroup_load(af[mi], &tA[mg + mi * 8][kf * 8], TG_K);\n"
    "            for (int ni = 0; ni < 4; ni++)\n"
    "                simdgroup_load(bf[ni], &tB[ng + ni * 8][kf * 8], TG_K,\n"
    "                               ulong2(0, 0), true);\n"
    "            for (int mi = 0; mi < 1; mi++)\n"
    "                for (int ni = 0; ni < 4; ni++)\n"
    "                    simdgroup_multiply_accumulate(acc[mi][ni], af[mi], bf[ni],\n"
    "                                                  acc[mi][ni]);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    for (int mi = 0; mi < 1; mi++)\n"
    "        for (int ni = 0; ni < 4; ni++)\n"
    "            simdgroup_store(acc[mi][ni], &tC[mg + mi * 8][ng + ni * 8], TG_N);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (int pass = 0; pass < 32; pass++) {\n"
    "        int idx = pass * 128 + lin;\n"
    "        int r = idx / TG_N, c = idx % TG_N;\n"
    "        int gm = m0 + r, gn = n0 + c;\n"
    "        if (gm < a.rows && gn < a.cols) {\n"
    "            long ci = (long)gm * a.ldc + gn;\n"
    "            C[ci] = a.accum ? C[ci] + tC[r][c] : tC[r][c];\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void gemm_bf16_small(device const float *A [[buffer(0)]],\n"
    "                            device const bfloat *Wr [[buffer(1)]],\n"
    "                            device float *C [[buffer(2)]],\n"
    "                            constant gargs &a [[buffer(3)]],\n"
    "                            uint2 tg [[threadgroup_position_in_grid]],\n"
    "                            uint2 lid [[thread_position_in_threadgroup]],\n"
    "                            uint sgi [[simdgroup_index_in_threadgroup]]) {\n"
    "    threadgroup float tC[16][TG_N];\n"
    "    threadgroup bfloat tA[16][TG_K];\n"
    "    threadgroup bfloat tB[TG_N][TG_K];\n"
    "    gemm_core_small<bfloat, simdgroup_bfloat8x8>(A, Wr, C, a, tg, lid, sgi,\n"
    "                                                tC, tA, tB);\n"
    "}\n"
    "\n"
    "template<typename T, typename F>\n"
    "static void gemm_core_pair_small(device const float *A,\n"
    "                                 device const T *W0,\n"
    "                                 device const T *W1,\n"
    "                                 device float *C0,\n"
    "                                 device float *C1,\n"
    "                                 constant gargs &a,\n"
    "                                 uint2 tg,\n"
    "                                 uint2 lid,\n"
    "                                 uint sgi,\n"
    "                                 threadgroup float (*tC0)[TG_N],\n"
    "                                 threadgroup float (*tC1)[TG_N],\n"
    "                                 threadgroup T (*tA)[TG_K],\n"
    "                                 threadgroup T (*tB)[TG_K]) {\n"
    "    constexpr int TM = 16;\n"
    "    int m0 = (int)tg.y * TM, n0 = (int)tg.x * TG_N;\n"
    "    int mg = (int)(sgi >> 1) * 8, ng = (int)(sgi & 1) * 32;\n"
    "    int lin = (int)lid.x;\n"
    "    simdgroup_float8x8 acc0[1][4], acc1[1][4];\n"
    "    for (int j = 0; j < 4; j++) {\n"
    "        acc0[0][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "        acc1[0][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    }\n"
    "    for (int k0 = 0; k0 < a.k; k0 += TG_K) {\n"
    "        for (int pass = 0; pass < TM * TG_K / 128; pass++) {\n"
    "            int idx = pass * 128 + lin;\n"
    "            int r = idx / TG_K, c = idx % TG_K;\n"
    "            int gm = m0 + r, gk = k0 + c;\n"
    "            tA[r][c] = (gm < a.rows) ? T(A[(long)gm * a.lda + gk]) : T(0.0f);\n"
    "        }\n"
    "        for (int pass = 0; pass < TG_M * TG_K / 128; pass++) {\n"
    "            int idx = pass * 128 + lin;\n"
    "            int r = idx / TG_K, c = idx % TG_K;\n"
    "            int gn = n0 + r, gk = k0 + c;\n"
    "            tB[r][c] = (gn < a.cols) ? W0[(long)gn * a.k + gk] : T(0.0f);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (int kf = 0; kf < TG_K / 8; kf++) {\n"
    "            F af[1], bf[4];\n"
    "            for (int mi = 0; mi < 1; mi++)\n"
    "                simdgroup_load(af[mi], &tA[mg + mi * 8][kf * 8], TG_K);\n"
    "            for (int ni = 0; ni < 4; ni++)\n"
    "                simdgroup_load(bf[ni], &tB[ng + ni * 8][kf * 8], TG_K,\n"
    "                               ulong2(0, 0), true);\n"
    "            for (int ni = 0; ni < 4; ni++)\n"
    "                simdgroup_multiply_accumulate(acc0[0][ni], af[0], bf[ni],\n"
    "                                              acc0[0][ni]);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (int pass = 0; pass < TG_M * TG_K / 128; pass++) {\n"
    "            int idx = pass * 128 + lin;\n"
    "            int r = idx / TG_K, c = idx % TG_K;\n"
    "            int gn = n0 + r, gk = k0 + c;\n"
    "            tB[r][c] = (gn < a.cols) ? W1[(long)gn * a.k + gk] : T(0.0f);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (int kf = 0; kf < TG_K / 8; kf++) {\n"
    "            F af[1], bf[4];\n"
    "            for (int mi = 0; mi < 1; mi++)\n"
    "                simdgroup_load(af[mi], &tA[mg + mi * 8][kf * 8], TG_K);\n"
    "            for (int ni = 0; ni < 4; ni++)\n"
    "                simdgroup_load(bf[ni], &tB[ng + ni * 8][kf * 8], TG_K,\n"
    "                               ulong2(0, 0), true);\n"
    "            for (int ni = 0; ni < 4; ni++)\n"
    "                simdgroup_multiply_accumulate(acc1[0][ni], af[0], bf[ni],\n"
    "                                              acc1[0][ni]);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    for (int ni = 0; ni < 4; ni++) {\n"
    "        simdgroup_store(acc0[0][ni], &tC0[mg][ng + ni * 8], TG_N);\n"
    "        simdgroup_store(acc1[0][ni], &tC1[mg][ng + ni * 8], TG_N);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (int pass = 0; pass < 32; pass++) {\n"
    "        int idx = pass * 128 + lin;\n"
    "        int r = idx / TG_N, c = idx % TG_N;\n"
    "        int gm = m0 + r, gn = n0 + c;\n"
    "        if (gm < a.rows && gn < a.cols) {\n"
    "            long ci = (long)gm * a.ldc + gn;\n"
    "            C0[ci] = a.accum ? C0[ci] + tC0[r][c] : tC0[r][c];\n"
    "            C1[ci] = a.accum ? C1[ci] + tC1[r][c] : tC1[r][c];\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void gemm_bf16_small_pair(device const float *A [[buffer(0)]],\n"
    "                                 device const bfloat *W0 [[buffer(1)]],\n"
    "                                 device const bfloat *W1 [[buffer(2)]],\n"
    "                                 device float *C0 [[buffer(3)]],\n"
    "                                 device float *C1 [[buffer(4)]],\n"
    "                                 constant gargs &a [[buffer(5)]],\n"
    "                                 uint2 tg [[threadgroup_position_in_grid]],\n"
    "                                 uint2 lid [[thread_position_in_threadgroup]],\n"
    "                                 uint sgi [[simdgroup_index_in_threadgroup]]) {\n"
    "    threadgroup float tC0[16][TG_N], tC1[16][TG_N];\n"
    "    threadgroup bfloat tA[16][TG_K];\n"
    "    threadgroup bfloat tB[TG_N][TG_K];\n"
    "    gemm_core_pair_small<bfloat, simdgroup_bfloat8x8>(\n"
    "        A, W0, W1, C0, C1, a, tg, lid, sgi, tC0, tC1, tA, tB);\n"
    "}\n"
    "\n"
    "kernel void gemm_bf16_qkv(device const float *A [[buffer(0)]],\n"
    "                          device const bfloat *Wr [[buffer(1)]],\n"
    "                          device float *C [[buffer(2)]],\n"
    "                          constant gargs &a [[buffer(3)]],\n"
    "                          uint2 tg [[threadgroup_position_in_grid]],\n"
    "                          uint2 lid [[thread_position_in_threadgroup]],\n"
    "                          uint sgi [[simdgroup_index_in_threadgroup]]) {\n"
    "    threadgroup float tC[TG_M][TG_N];\n"
    "    threadgroup bfloat tA[TG_M][TG_K];\n"
    "    threadgroup bfloat tB[TG_N][TG_K];\n"
    "    gemm_core<bfloat, simdgroup_bfloat8x8>(A, Wr, C, a, tg, lid, sgi, tC, tA, tB);\n"
    "}\n"
    "\n"
    "kernel void gemm_f32(device const float *A [[buffer(0)]],\n"
    "                     device const float *Wr [[buffer(1)]],\n"
    "                     device float *C [[buffer(2)]],\n"
    "                     constant gargs &a [[buffer(3)]],\n"
    "                     uint2 tg [[threadgroup_position_in_grid]],\n"
    "                     uint2 lid [[thread_position_in_threadgroup]],\n"
    "                     uint sgi [[simdgroup_index_in_threadgroup]]) {\n"
    "    threadgroup float tC[TG_M][TG_N];\n"
    "    threadgroup float tA[TG_M][TG_K];\n"
    "    threadgroup float tB[TG_N][TG_K];\n"
    "    gemm_core<float, simdgroup_float8x8>(A, Wr, C, a, tg, lid, sgi, tC, tA, tB);\n"
    "}\n"
    "\n"
    "struct sargs { uint n, nhalf, legacy; };\n"
    "\n"
    "kernel void swiglu(device float *X [[buffer(0)]], constant sargs &a [[buffer(1)]],\n"
    "                   uint3 gp [[threadgroup_position_in_grid]],\n"
    "                   uint3 lt [[thread_position_in_threadgroup]]) {\n"
    "    uint i = gp.x * 256u + lt.x;\n"
    "    if (i >= a.n) return;\n"
    "    float g = a.legacy ? X[i + a.nhalf] : X[i];\n"
    "    float v = a.legacy ? X[i] : X[i + a.nhalf];\n"
    "    X[i] = v * (g / (1.0f + exp(-g)));\n"
    "}\n"
    "\n"
    "struct qkargs { uint seq, ld, heads, hd, rope_on, rope_mode; float eps; };\n"
    "\n"
    "kernel void qk_prep(device float *Q [[buffer(0)]],\n"
    "                    device float *K [[buffer(1)]],\n"
    "                    device const float *Wq [[buffer(2)]],\n"
    "                    device const float *Wk [[buffer(3)]],\n"
    "                    device const float *Cos [[buffer(4)]],\n"
    "                    device const float *Sin [[buffer(5)]],\n"
    "                    constant qkargs &a [[buffer(6)]],\n"
    "                    uint2 tg [[threadgroup_position_in_grid]],\n"
    "                    uint sgi [[simdgroup_index_in_threadgroup]],\n"
    "                    uint lane [[thread_index_in_simdgroup]]) {\n"
    "    uint row = tg.x, h = tg.y * 8u + sgi;\n"
    "    if (row >= a.seq || h >= a.heads) return;\n"
    "    uint off = row * a.ld + h * a.hd;\n"
    "    float sq = 0.0f, sk = 0.0f;\n"
    "    for (uint d = lane; d < a.hd; d += 32u) {\n"
    "        float q = Q[off + d], k = K[off + d];\n"
    "        sq += q * q; sk += k * k;\n"
    "    }\n"
    "    sq = simd_sum(sq); sk = simd_sum(sk);\n"
    "    float iq = rsqrt(sq / (float)a.hd + a.eps);\n"
    "    float ik = rsqrt(sk / (float)a.hd + a.eps);\n"
    "    for (uint d = lane; d < a.hd; d += 32u) {\n"
    "        Q[off + d] *= iq * Wq[d];\n"
    "        K[off + d] *= ik * Wk[d];\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (a.rope_on) {\n"
    "        uint roff = row * 96u;\n"
    "        for (uint p = lane; p < 48u; p += 32u) {\n"
    "            float c = Cos[roff + p], s = Sin[roff + p];\n"
    "            float qa = Q[off + p], qb = Q[off + p + 48u];\n"
    "            float ka = K[off + p], kb = K[off + p + 48u];\n"
    "            Q[off + p] = qa * c - qb * s;\n"
    "            Q[off + p + 48u] = qa * s + qb * c;\n"
    "            K[off + p] = ka * c - kb * s;\n"
    "            K[off + p + 48u] = ka * s + kb * c;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "/* ---- attention ---------------------------------------------------- *\n"
    " * One threadgroup owns a 64-query-row block of one head. The key range is\n"
    " * walked twice: once for the row maximum, once for the exponent and the\n"
    " * value product. A streaming single pass would have to rescale the output\n"
    " * fragments when a new maximum arrives, which fragments cannot do\n"
    " * element-wise. NF is HD / 8, the number of 8-wide fragments per head.\n"
    " */\n"
    "struct aargs { int seq, ld, hoff; float scale; };\n"
    "\n"
    "template<int HD, int NF>\n"
    "static void attn_core_twopass(device const float *Q,\n"
    "                      device const float *Kb,\n"
    "                      device const float *Vb,\n"
    "                      device float *Ob,\n"
    "                      constant aargs &a,\n"
    "                      uint2 tg,\n"
    "                      uint2 lid,\n"
    "                      uint sgi,\n"
    "                      uint slane,\n"
    "                      threadgroup bfloat (*tQ)[HD],\n"
    "                      threadgroup bfloat (*tK)[HD],\n"
    "                      threadgroup bfloat (*tV)[HD],\n"
    "                      threadgroup float (*sc)[AK],\n"
    "                      threadgroup float (*oc)[HD],\n"
    "                      threadgroup bfloat (*tP)[AK],\n"
    "                      threadgroup float *tSum,\n"
    "                      threadgroup float *tMax) {\n"
    "    const int QSPAN = HD / 32;   /* float4 loads per row while staging Q */\n"
    "    const int KSPAN = HD / 8;    /* float4 loads per row while staging K/V */\n"
    "\n"
    "    const int lin = (int)lid.x;\n"
    "    const int m0 = (int)tg.x * AM;\n"
    "    const int hoff = (int)tg.y * a.hoff;\n"
    "\n"
    "    if (lin < AM) { tSum[lin] = 0.0f; tMax[lin] = -INFINITY; }\n"
    "    {\n"
    "        int r = lin / QSPAN, seg = (lin % QSPAN) * 32;\n"
    "        int gm = m0 + r;\n"
    "        if (r < AM)\n"
    "            for (int i = 0; i < 32; i += 4) {\n"
    "                float4 f = float4(0.0f);\n"
    "                if (gm < a.seq)\n"
    "                    f = *(const device float4 *)(Q + (long)gm * a.ld + hoff + seg + i);\n"
    "                tQ[r][seg + i + 0] = bfloat(f.x);\n"
    "                tQ[r][seg + i + 1] = bfloat(f.y);\n"
    "                tQ[r][seg + i + 2] = bfloat(f.z);\n"
    "                tQ[r][seg + i + 3] = bfloat(f.w);\n"
    "            }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    for (int j0 = 0; j0 < a.seq; j0 += AK) {\n"
    "        int r = lin / KSPAN, seg = (lin % KSPAN) * 8;\n"
    "        int gn = j0 + r;\n"
    "        if (r < AK)\n"
    "            for (int i = 0; i < 8; i += 4) {\n"
    "                float4 f = float4(0.0f);\n"
    "                if (gn < a.seq)\n"
    "                    f = *(const device float4 *)(Kb + (long)gn * a.ld + hoff + seg + i);\n"
    "                tK[r][seg + i + 0] = bfloat(f.x);\n"
    "                tK[r][seg + i + 1] = bfloat(f.y);\n"
    "                tK[r][seg + i + 2] = bfloat(f.z);\n"
    "                tK[r][seg + i + 3] = bfloat(f.w);\n"
    "            }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "        simdgroup_float8x8 S[AK / 8];\n"
    "        for (int i = 0; i < AK / 8; i++)\n"
    "            S[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "        for (int kf = 0; kf < NF; kf++) {\n"
    "            simdgroup_bfloat8x8 qf;\n"
    "            simdgroup_load(qf, &tQ[sgi * 8][kf * 8], HD);\n"
    "            for (int ni = 0; ni < AK / 8; ni++) {\n"
    "                simdgroup_bfloat8x8 kf8;\n"
    "                simdgroup_load(kf8, &tK[ni * 8][kf * 8], HD, ulong2(0, 0), true);\n"
    "                simdgroup_multiply_accumulate(S[ni], qf, kf8, S[ni]);\n"
    "            }\n"
    "        }\n"
    "        for (int ni = 0; ni < AK / 8; ni++)\n"
    "            simdgroup_store(S[ni], &sc[sgi * 8][ni * 8], AK);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "        if (lin < AM) {\n"
    "            float bm = tMax[lin];\n"
    "            for (int c = 0; c < AK; c++)\n"
    "                if (j0 + c < a.seq) {\n"
    "                    float v = sc[lin][c] * a.scale;\n"
    "                    if (v > bm) bm = v;\n"
    "                }\n"
    "            tMax[lin] = bm;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "\n"
    "    simdgroup_float8x8 O[NF];\n"
    "    for (int i = 0; i < NF; i++)\n"
    "        O[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "\n"
    "    for (int j0 = 0; j0 < a.seq; j0 += AK) {\n"
    "        int r = lin / KSPAN, seg = (lin % KSPAN) * 8;\n"
    "        int gn = j0 + r;\n"
    "        if (r < AK)\n"
    "            for (int i = 0; i < 8; i += 4) {\n"
    "                float4 f = float4(0.0f), g = float4(0.0f);\n"
    "                if (gn < a.seq) {\n"
    "                    f = *(const device float4 *)(Kb + (long)gn * a.ld + hoff + seg + i);\n"
    "                    g = *(const device float4 *)(Vb + (long)gn * a.ld + hoff + seg + i);\n"
    "                }\n"
    "                tK[r][seg + i + 0] = bfloat(f.x);\n"
    "                tK[r][seg + i + 1] = bfloat(f.y);\n"
    "                tK[r][seg + i + 2] = bfloat(f.z);\n"
    "                tK[r][seg + i + 3] = bfloat(f.w);\n"
    "                tV[r][seg + i + 0] = bfloat(g.x);\n"
    "                tV[r][seg + i + 1] = bfloat(g.y);\n"
    "                tV[r][seg + i + 2] = bfloat(g.z);\n"
    "                tV[r][seg + i + 3] = bfloat(g.w);\n"
    "            }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "        simdgroup_float8x8 S[AK / 8];\n"
    "        for (int i = 0; i < AK / 8; i++)\n"
    "            S[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "        for (int kf = 0; kf < NF; kf++) {\n"
    "            simdgroup_bfloat8x8 qf;\n"
    "            simdgroup_load(qf, &tQ[sgi * 8][kf * 8], HD);\n"
    "            for (int ni = 0; ni < AK / 8; ni++) {\n"
    "                simdgroup_bfloat8x8 kf8;\n"
    "                simdgroup_load(kf8, &tK[ni * 8][kf * 8], HD, ulong2(0, 0), true);\n"
    "                simdgroup_multiply_accumulate(S[ni], qf, kf8, S[ni]);\n"
    "            }\n"
    "        }\n"
    "        for (int ni = 0; ni < AK / 8; ni++)\n"
    "            simdgroup_store(S[ni], &sc[sgi * 8][ni * 8], AK);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "        if (lin < AM) {\n"
    "            const float mn = tMax[lin];\n"
    "            float sum = 0.0f;\n"
    "            for (int c = 0; c < AK; c++) {\n"
    "                float p = (j0 + c < a.seq) ? exp(sc[lin][c] * a.scale - mn) : 0.0f;\n"
    "                sum += p;\n"
    "                tP[lin][c] = bfloat(p);\n"
    "            }\n"
    "            tSum[lin] += sum;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "        for (int ni = 0; ni < AK / 8; ni++) {\n"
    "            simdgroup_bfloat8x8 pf;\n"
    "            simdgroup_load(pf, &tP[sgi * 8][ni * 8], AK);\n"
    "            for (int nf = 0; nf < NF; nf++) {\n"
    "                simdgroup_bfloat8x8 vf;\n"
    "                simdgroup_load(vf, &tV[ni * 8][nf * 8], HD);\n"
    "                simdgroup_multiply_accumulate(O[nf], pf, vf, O[nf]);\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "\n"
    "    const int base = m0 + (int)sgi * 8;\n"
    "    /* The fragment store lays an 8-row x HD-column slice across the 32 lanes\n"
    "     * of the simdgroup as four column blocks of HD/4 each. Deriving the block\n"
    "     * width from HD keeps the rescale in step for both 128- and 64-wide heads. */\n"
    "    const int ECOL = HD / 4;\n"
    "    const int er = (int)slane / 4, ec = (int)((int)slane % 4) * ECOL;\n"
    "    const int eg = base + er;\n"
    "    const float den = tSum[er + (int)sgi * 8] > 0.0f\n"
    "                        ? 1.0f / tSum[er + (int)sgi * 8] : 0.0f;\n"
    "    if (base + 8 <= a.seq) {\n"
    "        for (int nf = 0; nf < NF; nf++)\n"
    "            simdgroup_store(O[nf], Ob + (long)base * a.ld + hoff + nf * 8, a.ld);\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (eg < a.seq)\n"
    "            for (int i = 0; i < ECOL; i++)\n"
    "                Ob[(long)eg * a.ld + hoff + ec + i] *= den;\n"
    "    } else if (base < a.seq) {\n"
    "        for (int nf = 0; nf < NF; nf++)\n"
    "            simdgroup_store(O[nf], &oc[0][nf * 8], HD);\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (eg < a.seq)\n"
    "            for (int i = 0; i < ECOL; i++)\n"
    "                Ob[(long)eg * a.ld + hoff + ec + i] = oc[er][ec + i] * den;\n"
    "    }\n"
    "}\n"
    "\n"
    "template<int HD, int NF>\n"
    "static void attn_core_online(device const float *Q,\n"
    "                            device const float *Kb,\n"
    "                            device const float *Vb,\n"
    "                            device float *Ob,\n"
    "                            constant aargs &a,\n"
    "                            uint2 tg,\n"
    "                            uint2 lid,\n"
    "                            uint sgi,\n"
    "                            uint slane,\n"
    "                            threadgroup bfloat (*tQ)[HD],\n"
    "                            threadgroup bfloat (*tK)[HD],\n"
    "                            threadgroup bfloat (*tV)[HD],\n"
    "                            threadgroup float (*sc)[AK],\n"
    "                            threadgroup float (*oc)[HD],\n"
    "                            threadgroup bfloat (*tP)[AK],\n"
    "                            threadgroup float *tSum,\n"
    "                            threadgroup float *tMax,\n"
    "                            threadgroup float *tAlpha,\n"
    "                            threadgroup float (*tDiag)[8][8]) {\n"
    "    const int QSPAN = HD / 32;\n"
    "    const int KSPAN = HD / 8;\n"
    "    const int QROWS = AM;\n"
    "    const int lin = (int)lid.x;\n"
    "    const int m0 = (int)tg.x * AM;\n"
    "    const int hoff = (int)tg.y * a.hoff;\n"
    "\n"
    "    if (lin < AM) { tSum[lin] = 0.0f; tMax[lin] = -INFINITY; }\n"
    "    {\n"
    "        int r = lin / QSPAN, seg = (lin % QSPAN) * 32;\n"
    "        int gm = m0 + r;\n"
    "        if (r < AM)\n"
    "            for (int i = 0; i < 32; i += 4) {\n"
    "                float4 f = float4(0.0f);\n"
    "                if (gm < a.seq)\n"
    "                    f = *(const device float4 *)(Q + (long)gm * a.ld + hoff + seg + i);\n"
    "                tQ[r][seg + i + 0] = bfloat(f.x);\n"
    "                tQ[r][seg + i + 1] = bfloat(f.y);\n"
    "                tQ[r][seg + i + 2] = bfloat(f.z);\n"
    "                tQ[r][seg + i + 3] = bfloat(f.w);\n"
    "            }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    simdgroup_float8x8 O[NF];\n"
    "    for (int i = 0; i < NF; i++)\n"
    "        O[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "\n"
    "    for (int j0 = 0; j0 < a.seq; j0 += AK) {\n"
    "        int r = lin / KSPAN, seg = (lin % KSPAN) * 8;\n"
    "        int gn = j0 + r;\n"
    "        if (r < AK)\n"
    "            for (int i = 0; i < 8; i += 4) {\n"
    "                float4 f = float4(0.0f), g = float4(0.0f);\n"
    "                if (gn < a.seq) {\n"
    "                    f = *(const device float4 *)(Kb + (long)gn * a.ld + hoff + seg + i);\n"
    "                    g = *(const device float4 *)(Vb + (long)gn * a.ld + hoff + seg + i);\n"
    "                }\n"
    "                tK[r][seg + i + 0] = bfloat(f.x);\n"
    "                tK[r][seg + i + 1] = bfloat(f.y);\n"
    "                tK[r][seg + i + 2] = bfloat(f.z);\n"
    "                tK[r][seg + i + 3] = bfloat(f.w);\n"
    "                tV[r][seg + i + 0] = bfloat(g.x);\n"
    "                tV[r][seg + i + 1] = bfloat(g.y);\n"
    "                tV[r][seg + i + 2] = bfloat(g.z);\n"
    "                tV[r][seg + i + 3] = bfloat(g.w);\n"
    "            }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "        simdgroup_float8x8 S[AK / 8];\n"
    "        for (int i = 0; i < AK / 8; i++)\n"
    "            S[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "        for (int kf = 0; kf < NF; kf++) {\n"
    "            simdgroup_bfloat8x8 qf;\n"
    "            simdgroup_load(qf, &tQ[sgi * 8][kf * 8], HD);\n"
    "            for (int ni = 0; ni < AK / 8; ni++) {\n"
    "                simdgroup_bfloat8x8 kf8;\n"
    "                simdgroup_load(kf8, &tK[ni * 8][kf * 8], HD, ulong2(0, 0), true);\n"
    "                simdgroup_multiply_accumulate(S[ni], qf, kf8, S[ni]);\n"
    "            }\n"
    "        }\n"
    "        for (int ni = 0; ni < AK / 8; ni++)\n"
    "            simdgroup_store(S[ni], &sc[sgi * 8][ni * 8], AK);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "        if (lin < QROWS) {\n"
    "            float bm = -INFINITY;\n"
    "            for (int c = 0; c < AK; c++)\n"
    "                if (j0 + c < a.seq) {\n"
    "                    float v = sc[lin][c] * a.scale;\n"
    "                    if (v > bm) bm = v;\n"
    "                }\n"
    "            float old = tMax[lin];\n"
    "            float nm = bm > old ? bm : old;\n"
    "            tAlpha[lin] = m0 + lin < a.seq ? exp(old - nm) : 0.0f;\n"
    "            tMax[lin] = nm;\n"
    "            tSum[lin] *= tAlpha[lin];\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "        if (slane < 8) {\n"
    "            int rr = (int)slane;\n"
    "            for (int c = 0; c < 8; c++) tDiag[sgi][rr][c] = 0.0f;\n"
    "            tDiag[sgi][rr][rr] = tAlpha[(int)sgi * 8 + rr];\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        simdgroup_float8x8 dmat;\n"
    "        simdgroup_load(dmat, &tDiag[sgi][0][0], 8);\n"
    "        for (int nf = 0; nf < NF; nf++)\n"
    "            simdgroup_multiply(dmat, O[nf], O[nf]);\n"
    "\n"
    "        if (lin < QROWS) {\n"
    "            float sum = 0.0f;\n"
    "            for (int c = 0; c < AK; c++) {\n"
    "                float p = (j0 + c < a.seq) ? exp(sc[lin][c] * a.scale - tMax[lin]) : 0.0f;\n"
    "                sum += p;\n"
    "                tP[lin][c] = bfloat(p);\n"
    "            }\n"
    "            tSum[lin] += sum;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "        for (int ni = 0; ni < AK / 8; ni++) {\n"
    "            simdgroup_bfloat8x8 pf;\n"
    "            simdgroup_load(pf, &tP[sgi * 8][ni * 8], AK);\n"
    "            for (int nf = 0; nf < NF; nf++) {\n"
    "                simdgroup_bfloat8x8 vf;\n"
    "                simdgroup_load(vf, &tV[ni * 8][nf * 8], HD);\n"
    "                simdgroup_multiply_accumulate(O[nf], pf, vf, O[nf]);\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "\n"
    "    const int base = m0 + (int)sgi * 8;\n"
    "    const int ECOL = HD / 4;\n"
    "    const int er = (int)slane / 4, ec = ((int)slane % 4) * ECOL;\n"
    "    const int eg = base + er;\n"
    "    const float den = tSum[er + (int)sgi * 8] > 0.0f\n"
    "                        ? 1.0f / tSum[er + (int)sgi * 8] : 0.0f;\n"
    "    if (base + 8 <= a.seq) {\n"
    "        for (int nf = 0; nf < NF; nf++)\n"
    "            simdgroup_store(O[nf], Ob + (long)base * a.ld + hoff + nf * 8, a.ld);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (eg < a.seq)\n"
    "            for (int i = 0; i < ECOL; i++)\n"
    "                Ob[(long)eg * a.ld + hoff + ec + i] *= den;\n"
    "    } else if (base < a.seq) {\n"
    "        for (int nf = 0; nf < NF; nf++)\n"
    "            simdgroup_store(O[nf], &oc[0][nf * 8], HD);\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (eg < a.seq)\n"
    "            for (int i = 0; i < ECOL; i++)\n"
    "                Ob[(long)eg * a.ld + hoff + ec + i] = oc[er][ec + i] * den;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void attn128(device const float *Q [[buffer(0)]],\n"
    "                    device const float *Kb [[buffer(1)]],\n"
    "                    device const float *Vb [[buffer(2)]],\n"
    "                    device float *Ob [[buffer(3)]],\n"
    "                    constant aargs &a [[buffer(4)]],\n"
    "                    uint2 tg [[threadgroup_position_in_grid]],\n"
    "                    uint2 lid [[thread_position_in_threadgroup]],\n"
    "                    uint sgi [[simdgroup_index_in_threadgroup]],\n"
    "                    uint slane [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup bfloat tQ[AM][128];\n"
    "    threadgroup bfloat tK[AK][128];\n"
    "    threadgroup bfloat tV[AK][128];\n"
    "    threadgroup union { float s[AM][AK]; float o[8][128]; } u;\n"
    "    threadgroup bfloat tP[AM][AK];\n"
    "    threadgroup float tSum[AM];\n"
    "    threadgroup float tMax[AM];\n"
    "    threadgroup float tAlpha[AM];\n"
    "    threadgroup float tDiag[8][8][8];\n"
    "    attn_core_online<128, 16>(Q, Kb, Vb, Ob, a, tg, lid, sgi, slane,\n"
    "                             tQ, tK, tV, u.s, u.o, tP, tSum, tMax, tAlpha, tDiag);\n"
    "}\n"
    "\n"
    "kernel void attn64(device const float *Q [[buffer(0)]],\n"
    "                   device const float *Kb [[buffer(1)]],\n"
    "                   device const float *Vb [[buffer(2)]],\n"
    "                   device float *Ob [[buffer(3)]],\n"
    "                   constant aargs &a [[buffer(4)]],\n"
    "                   uint2 tg [[threadgroup_position_in_grid]],\n"
    "                   uint2 lid [[thread_position_in_threadgroup]],\n"
    "                   uint sgi [[simdgroup_index_in_threadgroup]],\n"
    "                   uint slane [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup bfloat tQ[AM][64];\n"
    "    threadgroup bfloat tK[AK][64];\n"
    "    threadgroup bfloat tV[AK][64];\n"
    "    threadgroup union { float s[AM][AK]; float o[8][64]; } u;\n"
    "    threadgroup bfloat tP[AM][AK];\n"
    "    threadgroup float tSum[AM];\n"
    "    threadgroup float tMax[AM];\n"
    "    threadgroup float tAlpha[AM];\n"
    "    threadgroup float tDiag[8][8][8];\n"
    "    attn_core_online<64, 8>(Q, Kb, Vb, Ob, a, tg, lid, sgi, slane,\n"
    "                           tQ, tK, tV, u.s, u.o, tP, tSum, tMax, tAlpha, tDiag);\n"
    "}\n"
    "\n"
    "kernel void attn128_twopass(device const float *Q [[buffer(0)]],\n"
    "                            device const float *Kb [[buffer(1)]],\n"
    "                            device const float *Vb [[buffer(2)]],\n"
    "                            device float *Ob [[buffer(3)]],\n"
    "                            constant aargs &a [[buffer(4)]],\n"
    "                            uint2 tg [[threadgroup_position_in_grid]],\n"
    "                            uint2 lid [[thread_position_in_threadgroup]],\n"
    "                            uint sgi [[simdgroup_index_in_threadgroup]],\n"
    "                            uint slane [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup bfloat tQ[AM][128];\n"
    "    threadgroup bfloat tK[AK][128];\n"
    "    threadgroup bfloat tV[AK][128];\n"
    "    threadgroup union { float s[AM][AK]; float o[8][128]; } u;\n"
    "    threadgroup bfloat tP[AM][AK];\n"
    "    threadgroup float tSum[AM];\n"
    "    threadgroup float tMax[AM];\n"
    "    attn_core_twopass<128, 16>(Q, Kb, Vb, Ob, a, tg, lid, sgi, slane,\n"
    "                              tQ, tK, tV, u.s, u.o, tP, tSum, tMax);\n"
    "}\n"
    "\n"
    "kernel void attn64_twopass(device const float *Q [[buffer(0)]],\n"
    "                           device const float *Kb [[buffer(1)]],\n"
    "                           device const float *Vb [[buffer(2)]],\n"
    "                           device float *Ob [[buffer(3)]],\n"
    "                           constant aargs &a [[buffer(4)]],\n"
    "                           uint2 tg [[threadgroup_position_in_grid]],\n"
    "                           uint2 lid [[thread_position_in_threadgroup]],\n"
    "                           uint sgi [[simdgroup_index_in_threadgroup]],\n"
    "                           uint slane [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup bfloat tQ[AM][64];\n"
    "    threadgroup bfloat tK[AK][64];\n"
    "    threadgroup bfloat tV[AK][64];\n"
    "    threadgroup union { float s[AM][AK]; float o[8][64]; } u;\n"
    "    threadgroup bfloat tP[AM][AK];\n"
    "    threadgroup float tSum[AM];\n"
    "    threadgroup float tMax[AM];\n"
    "    attn_core_twopass<64, 8>(Q, Kb, Vb, Ob, a, tg, lid, sgi, slane,\n"
    "                            tQ, tK, tV, u.s, u.o, tP, tSum, tMax);\n"
    "}\n"
    "\n"
    "struct dargs {\n"
    "    int pos, nh, kvh, d, dr, extent, window, nk, j0, score_stride, cache_rows;\n"
    "    float scale;\n"
    "};\n"
    "\n"
    "/* One threadgroup per query head. Each simdgroup computes 32 key logits;\n"
    " * every lane then walks the compact score row for softmax and one output\n"
    " * channel for the value sum. The sink is the extra logit-zero entry. */\n"
    "kernel void inkling_decode_attn(device const float *Q [[buffer(0)]],\n"
    "                                device const float *K [[buffer(1)]],\n"
    "                                device const float *V [[buffer(2)]],\n"
    "                                device const float *R [[buffer(3)]],\n"
    "                                device const float *Rel [[buffer(4)]],\n"
    "                                device const float *Sink [[buffer(5)]],\n"
    "                                device float *O [[buffer(6)]],\n"
    "                                device float *Scores [[buffer(7)]],\n"
    "                                constant dargs &a [[buffer(8)]],\n"
    "                                uint2 tg [[threadgroup_position_in_grid]],\n"
    "                                uint2 lid [[thread_position_in_threadgroup]],\n"
    "                                uint sg [[simdgroup_index_in_threadgroup]],\n"
    "                                uint lane [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup float red[4];\n"
    "    const int h = (int)tg.x;\n"
    "    const int kv = h / (a.nh / a.kvh);\n"
    "    const int ld = a.kvh * a.d;\n"
    "    device float *score = Scores + (ulong)h * a.score_stride;\n"
    "    int j = a.j0 + (int)sg * 32 + (int)lane;\n"
    "    float dot = 0.0f;\n"
    "    if (j <= a.pos) {\n"
    "        int slot = a.window > 0 ? j % a.cache_rows : j;\n"
    "        for (int d = 0; d < a.d; d++)\n"
    "            dot = fma(Q[(ulong)h * a.d + d],\n"
    "                      K[(ulong)slot * ld + kv * a.d + d], dot);\n"
    "    }\n"
    "    float logit = -INFINITY;\n"
    "    if (j <= a.pos) {\n"
    "        int dist = a.pos - j;\n"
    "        float b = 0.0f;\n"
    "        if (dist < a.extent) {\n"
    "            for (int r = 0; r < a.dr; r++)\n"
    "                b = fma(R[(ulong)h * a.dr + r],\n"
    "                        Rel[(ulong)r * a.extent + dist], b);\n"
    "            b = bf16_rn(b);\n"
    "        }\n"
    "        logit = dot * a.scale + b - Sink[h];\n"
    "        score[j - a.j0] = logit;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    float mx = 0.0f;\n"
    "    for (int i = (int)lane; i < a.nk; i += 128)\n"
    "        mx = max(mx, score[i]);\n"
    "    mx = simd_max(mx);\n"
    "    if (lane == 0u) red[sg] = mx;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (lane == 0u && sg == 0u) {\n"
    "        float m = max(max(red[0], red[1]), max(red[2], red[3]));\n"
    "        red[0] = m;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    mx = red[0];\n"
    "\n"
    "    float sum = 0.0f;\n"
    "    for (int i = (int)lane; i < a.nk; i += 128) {\n"
    "        float p = exp(score[i] - mx);\n"
    "        score[i] = p;\n"
    "        sum += p;\n"
    "    }\n"
    "    sum = simd_sum(sum);\n"
    "    if (lane == 0u) red[sg] = sum;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (lane == 0u && sg == 0u)\n"
    "        red[0] = red[0] + red[1] + red[2] + red[3] + exp(-mx);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float inv = 1.0f / red[0];\n"
    "\n"
    "    int d = (int)lane;\n"
    "    if (d < a.d) {\n"
    "        float acc = 0.0f;\n"
    "        for (int i = 0; i < a.nk; i++) {\n"
    "            int key = a.j0 + i;\n"
    "            int slot = a.window > 0 ? key % a.cache_rows : key;\n"
    "            acc = fma(score[i] * inv, V[(ulong)slot * ld + kv * a.d + d], acc);\n"
    "        }\n"
    "        O[(ulong)h * a.d + d] = acc;\n"
    "    }\n"
    "}\n"
    "\n"
    "struct pargs {\n"
    "    int qstart, qrows, kvlen, nh, kvh, d, dr, extent, window, cache_rows;\n"
    "    float scale;\n"
    "};\n"
    "\n"
    "/* One threadgroup per head for a prefill tile. Scores live in a reusable\n"
    " * device buffer so long contexts do not consume threadgroup memory. */\n"
    "kernel void inkling_prefill_attn(device const float *Q [[buffer(0)]],\n"
    "                                 device const float *K [[buffer(1)]],\n"
    "                                 device const float *V [[buffer(2)]],\n"
    "                                 device const float *R [[buffer(3)]],\n"
    "                                 device const float *Rel [[buffer(4)]],\n"
    "                                 device const float *Sink [[buffer(5)]],\n"
    "                                 device float *O [[buffer(6)]],\n"
    "                                 device float *Scores [[buffer(7)]],\n"
    "                                 constant pargs &a [[buffer(8)]],\n"
    "                                 uint2 tg [[threadgroup_position_in_grid]],\n"
    "                                 uint2 tid [[thread_position_in_threadgroup]],\n"
    "                                 uint lane [[thread_index_in_simdgroup]]) {\n"
    "    threadgroup float red[64];\n"
    "    const int h = (int)tg.x;\n"
    "    const int kv = h / (a.nh / a.kvh);\n"
    "    const int ld = a.kvh * a.d;\n"
    "    device float *score = Scores + (ulong)h * a.qrows * a.kvlen;\n"
    "    device float *prob = Scores + (ulong)a.nh * a.qrows * a.kvlen +\n"
    "                         (ulong)h * a.qrows * a.kvlen;\n"
    "    for (int pair = (int)tid.x; pair < a.qrows * a.kvlen; pair += 256) {\n"
    "        int q = pair / a.kvlen, key = pair % a.kvlen;\n"
    "        int pos = a.qstart + q;\n"
    "        bool valid = key <= pos && (a.window <= 0 || key >= pos + 1 - a.window);\n"
    "        float dot = 0.0f;\n"
    "        if (valid) {\n"
    "            int slot = a.window > 0 ? key % a.cache_rows : key;\n"
    "            for (int d = 0; d < a.d; d++)\n"
    "                dot = fma(Q[((ulong)q * a.nh + h) * a.d + d],\n"
    "                          K[(ulong)slot * ld + kv * a.d + d], dot);\n"
    "        }\n"
    "        float logit = -INFINITY;\n"
    "        float bias = 0.0f;\n"
    "        if (valid) {\n"
    "            int dist = pos - key;\n"
    "            if (dist < a.extent) {\n"
    "                for (int r = 0; r < a.dr; r++)\n"
    "                    bias = fma(R[((ulong)q * a.nh + h) * a.dr + r],\n"
    "                               Rel[(ulong)r * a.extent + dist], bias);\n"
    "                bias = bf16_rn(bias);\n"
    "            }\n"
    "            logit = dot * a.scale + bias - Sink[(ulong)q * a.nh + h];\n"
    "        }\n"
    "        score[pair] = logit;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    if (tid.x < (uint)a.qrows) {\n"
    "        float mx = 0.0f;\n"
    "        for (int key = 0; key < a.kvlen; key++) mx = max(mx, score[(ulong)tid.x * a.kvlen + key]);\n"
    "        red[tid.x] = mx;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid.x < (uint)a.qrows) {\n"
    "        float mx = red[tid.x], sum = exp(-mx);\n"
    "        device float *row = score + (ulong)tid.x * a.kvlen;\n"
    "        device float *prow = prob + (ulong)tid.x * a.kvlen;\n"
    "        for (int key = 0; key < a.kvlen; key++) {\n"
    "            float p = exp(row[key] - mx);\n"
    "            prow[key] = p;\n"
    "            sum += p;\n"
    "        }\n"
    "        red[tid.x] = sum;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid.x < (uint)a.qrows)\n"
    "        Scores[(ulong)a.nh * a.qrows * a.kvlen * 2 + (ulong)h * a.qrows + tid.x] = red[tid.x];\n"
    "\n"
    "    for (int out = (int)tid.x; out < a.qrows * a.d; out += 256) {\n"
    "        int q = out / a.d, d = out % a.d;\n"
    "        device float *row = prob + (ulong)q * a.kvlen;\n"
    "        float inv = 1.0f / red[q], acc = 0.0f;\n"
    "        for (int key = 0; key < a.kvlen; key++) {\n"
    "            int slot = a.window > 0 ? key % a.cache_rows : key;\n"
    "            acc = fma(row[key] * inv, V[(ulong)slot * ld + kv * a.d + d], acc);\n"
    "        }\n"
    "        O[((ulong)q * a.nh + h) * a.d + d] = acc;\n"
    "    }\n"
    "}\n";

const char *h3v_gpu_shader_source(void) { return H3VM_MSL; }

static double h3vm_now_s(void) {
    static mach_timebase_info_data_t tb;
    if (!tb.denom) mach_timebase_info(&tb);
    return (double)mach_absolute_time() * tb.numer / tb.denom / 1e9;
}

/* ---- device ------------------------------------------------------- */
static id<MTLDevice> g_dev;
static id<MTLCommandQueue> g_q;
static id<MTLComputePipelineState> p_gemm_bf16, p_gemm_f32, p_gemm_qkv;
static id<MTLComputePipelineState> p_gemm_bf16_small, p_gemm_bf16_small_pair;
static id<MTLComputePipelineState> p_swiglu;
static id<MTLComputePipelineState> p_qk_prep;
static id<MTLComputePipelineState> p_attn128, p_attn64;
static id<MTLComputePipelineState> p_attn128_twopass, p_attn64_twopass;
static id<MTLComputePipelineState> p_inkling_decode_attn;
static id<MTLComputePipelineState> p_inkling_prefill_attn;
static id<MTLBuffer> p_dec_scores;
static size_t p_dec_scores_cap;
static NSMutableArray<id<MTLBuffer>> *g_keep;
static int g_bad;

/* Metal dispatches -[MTLCommandBuffer didComplete] (and the storage teardown
 * underneath it) on its own completion queue, asynchronously with respect to
 * waitUntilCompleted(). Every GEMM below wraps its command buffer and its
 * scratch MTLBuffers in a local autoreleasepool; if that pool drains before
 * the completion queue has walked the buffer's resource list, the completion
 * thread dereferences an Objective-C object that is already gone — SIGSEGV /
 * objc_msgSend inside IOGPUMetalCommandBufferStorageReset, seen under long
 * WeMM media prefills (thousands of tiny GEMM submissions). Retain bounded
 * rings of the most recent buffers so they outlive any in-flight completion.
 * The slots hold Objective-C objects only: no-copy views do not own the CPU
 * pages, so this copies no weights, changes no math, and costs one pointer per
 * slot. CWICK_H3V_CB_GUARD=0 restores the old (unguarded) behaviour for A/B. */
#define H3VM_CB_RING 256
#define H3VM_BUF_RING 1024
static id<MTLCommandBuffer> g_cb_ring[H3VM_CB_RING];
static id<MTLBuffer> g_cb_buf_ring[H3VM_BUF_RING];
static int g_cb_ring_pos;
static int g_cb_buf_pos;
static int g_cb_guard = -1;

static int h3vm_cb_guard(void) {
    if (g_cb_guard < 0) {
        const char *e = getenv("CWICK_H3V_CB_GUARD");
        g_cb_guard = (e && strcmp(e, "0") == 0) ? 0 : 1;
    }
    return g_cb_guard;
}

/* A retained ring alone is not enough under long prefills: thousands of tiny
 * GEMM submissions can wrap the ring before the GPU completion queue has
 * walked the command buffers' resource lists, so a covered slot is deallocated
 * while IOGPUMetalCommandBufferStorageReset is still using it. Drain only when
 * a slot is actually still in flight, so the common case stays asynchronous. */
static void h3vm_drain_cb(id<MTLCommandBuffer> cb) {
    if (cb && cb.status < MTLCommandBufferStatusCompleted) [cb waitUntilCompleted];
}

static void h3vm_retain_cb(id<MTLCommandBuffer> cb) {
    if (!cb || !h3vm_cb_guard()) return;
    h3vm_drain_cb(g_cb_ring[g_cb_ring_pos]);
    g_cb_ring[g_cb_ring_pos] = cb;
    g_cb_ring_pos = (g_cb_ring_pos + 1) % H3VM_CB_RING;
}

/* Scratch views created by h3vm_wrap(keep=0) are normally autoreleased inside
 * the caller's pool. Keep a bounded set alive through the completion queue as
 * well. Cleared together with the adopted weight spans on a model switch so a
 * stale view over an unmapped shard is never retained. */
static void h3vm_retain_tmp(id<MTLBuffer> b) {
    if (!b || !h3vm_cb_guard()) return;
    g_cb_buf_ring[g_cb_buf_pos] = b;
    g_cb_buf_pos = (g_cb_buf_pos + 1) % H3VM_BUF_RING;
}

static void h3vm_cb_ring_clear(void) {
    for (int i = 0; i < H3VM_CB_RING; i++) {
        h3vm_drain_cb(g_cb_ring[i]);
        g_cb_ring[i] = nil;
    }
    for (int i = 0; i < H3VM_BUF_RING; i++) g_cb_buf_ring[i] = nil;
    g_cb_ring_pos = 0;
    g_cb_buf_pos = 0;
}

#define H3VM_SPANS 128
typedef struct {
    const char *base;
    size_t len;
    id<MTLBuffer> buf;
} h3vm_span;
static h3vm_span g_span[H3VM_SPANS];
static int g_spans;

/* Scratch views must be cached per CPU page, not created fresh per call.
 * Metal's hazard tracking is per MTLBuffer object: when two items of one
 * concurrent batch land on the same 4 KiB page through distinct no-copy
 * buffers, the driver cannot see the read/write dependency and dispatches
 * race (WeMM System One gave 0.848 / 0.922 / 0.978 on identical requests).
 * Reusing one MTLBuffer for the same page makes the hazard explicit. */
/* The cache has no fixed slot count: a full WeMM prefill touches tens of
 * thousands of distinct 4 KiB pages, so any bounded round-robin cache evicts
 * an MTLBuffer that is still in an in-flight command buffer's resource list.
 * Releasing it there crashed later in IOGPUMetalCommandBufferStorageReset
 * (objc_msgSend on a freed buffer). Entries live until h3vm_views_release(),
 * which first drains every in-flight command buffer; a switch to another
 * model frees the whole table and its no-copy views together. */
typedef struct {
    uintptr_t page;
    size_t len;
    const void *buf; /* CFBridgingRetain'd id<MTLBuffer> */
} h3vm_view;
static h3vm_view *g_view;
static size_t g_view_cap, g_view_used;

static size_t h3vm_view_hash(uintptr_t page, size_t mask) {
    return ((size_t)(page >> 12) * (size_t)2654435761u) & mask;
}

static id<MTLBuffer> h3vm_view_lookup(uintptr_t base, size_t need) {
    if (!g_view || !g_view_cap) return nil;
    size_t mask = g_view_cap - 1, i = h3vm_view_hash(base, mask);
    while (g_view[i].page) {
        if (g_view[i].page == base && g_view[i].len >= need)
            return (__bridge id<MTLBuffer>)g_view[i].buf;
        i = (i + 1) & mask;
    }
    return nil;
}

static int h3vm_view_insert(uintptr_t base, size_t need, id<MTLBuffer> b) {
    if ((g_view_used + 1) * 10 >= g_view_cap * 7) {
        size_t ncap = g_view_cap ? g_view_cap * 2 : 1024;
        h3vm_view *nv = (h3vm_view *)calloc(ncap, sizeof(*nv));
        if (!nv) return -1;
        for (size_t i = 0; i < g_view_cap; i++) {
            if (!g_view[i].page) continue;
            size_t j = h3vm_view_hash(g_view[i].page, ncap - 1);
            while (nv[j].page) j = (j + 1) & (ncap - 1);
            nv[j] = g_view[i];
        }
        free(g_view);
        g_view = nv;
        g_view_cap = ncap;
    }
    size_t mask = g_view_cap - 1, i = h3vm_view_hash(base, mask);
    while (g_view[i].page) i = (i + 1) & mask;
    g_view[i].page = base;
    g_view[i].len = need;
    g_view[i].buf = CFBridgingRetain(b);
    g_view_used++;
    return 0;
}

static void h3vm_view_cache_clear(void) {
    for (size_t i = 0; i < g_view_cap; i++) {
        if (g_view[i].buf) CFBridgingRelease((CFTypeRef)g_view[i].buf);
        g_view[i].buf = NULL;
        g_view[i].page = 0;
        g_view[i].len = 0;
    }
    free(g_view);
    g_view = NULL;
    g_view_cap = 0;
    g_view_used = 0;
}

/* Wrap a CPU address range as a shared no-copy buffer. The lead is the
 * page-aligned prefix the kernel must skip; safetensors tensor offsets are
 * byte-granular and cannot be used as a Metal buffer offset. */
static id<MTLBuffer> h3vm_wrap(const void *p, size_t len, NSUInteger *off, int keep) {
    const uintptr_t page = 4096u;
    uintptr_t raw = (uintptr_t)p;
    uintptr_t base = raw & ~(page - 1u);
    size_t lead = (size_t)(raw - base);
    size_t need = ((len + lead + page - 1u) / page) * page;
    id<MTLBuffer> hit = h3vm_view_lookup(base, need);
    if (hit) {
        if (keep) [g_keep addObject:hit];
        *off = lead;
        return hit;
    }
    volatile const unsigned char *vp = (volatile const unsigned char *)base;
    unsigned char sink = 0;
#if defined(__has_feature)
#if __has_feature(address_sanitizer)
    (void)vp;
    (void)sink;
#else
    for (size_t o = 0; o < need; o += page) sink |= vp[o];
    if (sink == 0xff) { }
#endif
#else
    for (size_t o = 0; o < need; o += page) sink |= vp[o];
    if (sink == 0xff) { }
#endif
    id<MTLBuffer> b = [g_dev newBufferWithBytesNoCopy:(void *)base
                                              length:need
                                             options:MTLResourceStorageModeShared
                                         deallocator:nil];
    if (!b) return nil;
    if (keep) [g_keep addObject:b];
    else h3vm_retain_tmp(b);
    (void)h3vm_view_insert(base, need, b);
    *off = lead;
    return b;
}

void h3vm_views_release(void) {
    /* Drop the retained scratch views before their CPU pages are unmapped. */
    h3vm_cb_ring_clear();
    for (int i = 0; i < g_spans; i++) {
        g_span[i].buf = nil;
        g_span[i].base = NULL;
        g_span[i].len = 0;
    }
    g_spans = 0;
    h3vm_view_cache_clear();
    [g_keep removeAllObjects];
}

void h3vm_adopt(const void *base, size_t len) {
    if (!g_dev || g_spans >= H3VM_SPANS || !base || !len) return;
    for (int i = 0; i < g_spans; i++)
        if (g_span[i].base == (const char *)base) return;
    NSUInteger off = 0;
    id<MTLBuffer> b = h3vm_wrap(base, len, &off, 1);
    if (!b || off != 0) return;    /* mmap starts on a page boundary */
    g_span[g_spans].base = (const char *)base;
    g_span[g_spans].len = len;
    g_span[g_spans].buf = b;
    g_spans++;
}

static int h3vm_span_idx(const void *p, size_t n) {
    uintptr_t q = (uintptr_t)p;
    for (int i = 0; i < g_spans; i++) {
        uintptr_t lo = (uintptr_t)g_span[i].base;
        if (q >= lo && q + n <= lo + g_span[i].len) return i;
    }
    return -1;
}

int h3vm_init(void) {
    if (g_bad) return 0;
    if (g_dev) return 1;
    @autoreleasepool {
        g_dev = MTLCreateSystemDefaultDevice();
        if (!g_dev) { g_bad = 1; return 0; }
        g_q = [g_dev newCommandQueue];
        g_keep = [NSMutableArray array];
        NSError *err = nil;
        MTLCompileOptions *opt = [MTLCompileOptions new];
#if defined(__MAC_12_0)
        opt.languageVersion = MTLLanguageVersion3_1;
#endif
        id<MTLLibrary> lib = [g_dev newLibraryWithSource:
                                 [NSString stringWithUTF8String:H3VM_MSL]
                                                 options:opt error:&err];
        if (!lib) {
            fprintf(stderr, "h3v gpu: shader compile failed: %s\n",
                    [[err localizedDescription] UTF8String]);
            g_bad = 1; return 0;
        }
        p_gemm_bf16 = [g_dev newComputePipelineStateWithFunction:
                          [lib newFunctionWithName:@"gemm_bf16"] error:&err];
        p_gemm_bf16_small = [g_dev newComputePipelineStateWithFunction:
                          [lib newFunctionWithName:@"gemm_bf16_small"] error:&err];
        p_gemm_bf16_small_pair = [g_dev newComputePipelineStateWithFunction:
                          [lib newFunctionWithName:@"gemm_bf16_small_pair"] error:&err];
        p_gemm_f32 = [g_dev newComputePipelineStateWithFunction:
                         [lib newFunctionWithName:@"gemm_f32"] error:&err];
        p_gemm_qkv = [g_dev newComputePipelineStateWithFunction:
                         [lib newFunctionWithName:@"gemm_bf16_qkv"] error:&err];
        p_swiglu = [g_dev newComputePipelineStateWithFunction:
                       [lib newFunctionWithName:@"swiglu"] error:&err];
        p_qk_prep = [g_dev newComputePipelineStateWithFunction:
                       [lib newFunctionWithName:@"qk_prep"] error:&err];
        p_attn128 = [g_dev newComputePipelineStateWithFunction:
                        [lib newFunctionWithName:@"attn128"] error:&err];
        p_attn64 = [g_dev newComputePipelineStateWithFunction:
                       [lib newFunctionWithName:@"attn64"] error:&err];
        p_attn128_twopass = [g_dev newComputePipelineStateWithFunction:
                       [lib newFunctionWithName:@"attn128_twopass"] error:&err];
        p_attn64_twopass = [g_dev newComputePipelineStateWithFunction:
                       [lib newFunctionWithName:@"attn64_twopass"] error:&err];
        p_inkling_decode_attn = [g_dev newComputePipelineStateWithFunction:
                       [lib newFunctionWithName:@"inkling_decode_attn"] error:&err];
        p_inkling_prefill_attn = [g_dev newComputePipelineStateWithFunction:
                       [lib newFunctionWithName:@"inkling_prefill_attn"] error:&err];
        if (!p_gemm_bf16 || !p_gemm_bf16_small || !p_gemm_bf16_small_pair ||
            !p_gemm_f32 || !p_gemm_qkv ||
            !p_swiglu || !p_qk_prep || !p_attn128 || !p_attn64 ||
            !p_attn128_twopass || !p_attn64_twopass ||
            !p_inkling_decode_attn || !p_inkling_prefill_attn) {
            fprintf(stderr, "h3v gpu: pipeline creation failed: %s\n",
                    [[err localizedDescription] UTF8String]);
            g_bad = 1; return 0;
        }
    }
    return 1;
}

void h3vm_shutdown(void) {
    @autoreleasepool {
        h3vm_cb_ring_clear();
        p_gemm_bf16 = nil; p_gemm_f32 = nil; p_gemm_qkv = nil;
        p_gemm_bf16_small = nil; p_gemm_bf16_small_pair = nil;
        p_attn128 = nil; p_attn64 = nil;
        p_inkling_decode_attn = nil;
        p_inkling_prefill_attn = nil;
        p_dec_scores = nil; p_dec_scores_cap = 0;
        g_q = nil;
        for (int i = 0; i < g_spans; i++) { g_span[i].buf = nil; g_span[i].base = NULL; }
        g_spans = 0;
        h3vm_view_cache_clear();
        [g_keep removeAllObjects];
        g_keep = nil;
        g_dev = nil;
    }
}

/* ---- dispatch ----------------------------------------------------- */
typedef struct { int rows, k, cols, lda, ldc; int64_t woff; int qpart, qhd, accum; } h3vm_args;
typedef struct { int seq, qld, kld, heads, kvheads, hd, keys; float scale; } h3vm_yargs;
typedef struct { uint n, nhalf, legacy; } h3vm_sargs;
typedef struct { uint seq, ld, heads, hd, rope_on, rope_mode; float eps; } h3vm_qkargs;

static int h3vm_gemm(const float *a, const void *w, float *c,
                     int rows, int k, int cols, int wrows, int lda, int ldc,
                     id<MTLComputePipelineState> pipe, int bf16,
                     int qpart, int qhd, int accum) {
    if (!g_dev || !pipe) return 0;
    @autoreleasepool {
        NSUInteger ao = 0, wo = 0, co = 0;
        size_t unit = bf16 ? sizeof(uint16_t) : sizeof(float);
        size_t wb = (size_t)k * (size_t)wrows * unit;
        int si = h3vm_span_idx(w, wb);
        int64_t woff = 0;
        id<MTLBuffer> bw;
        if (si >= 0) {
            bw = g_span[si].buf;
            woff = (int64_t)((uintptr_t)w - (uintptr_t)g_span[si].base);
        } else {
            bw = h3vm_wrap(w, wb, &wo, 0);
            woff = 0;
        }
        if (!bw) return 0;
        id<MTLBuffer> ba = h3vm_wrap(a, (size_t)lda * (size_t)rows * sizeof(float), &ao, 0);
        id<MTLBuffer> bc = h3vm_wrap(c, (size_t)ldc * (size_t)rows * sizeof(float), &co, 0);
        if (!ba || !bc) return 0;

        h3vm_args ar = {rows, k, cols, lda, ldc, woff, qpart, qhd, accum};
        int tile_rows = pipe == p_gemm_bf16_small ? 16 : 64;
        MTLSize grid = MTLSizeMake((NSUInteger)((cols + 63) / 64),
                                   (NSUInteger)((rows + tile_rows - 1) / tile_rows), 1);
        id<MTLCommandBuffer> cb = [g_q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:pipe];
        [e setBuffer:ba offset:ao atIndex:0];
        [e setBuffer:bw offset:wo atIndex:1];
        [e setBuffer:bc offset:co atIndex:2];
        [e setBytes:&ar length:sizeof(ar) atIndex:3];
        [e dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(H3VM_TG, 1, 1)];
        [e endEncoding];
        [cb commit];
        h3vm_retain_cb(cb);
        [cb waitUntilCompleted];
        int ok = [cb status] == MTLCommandBufferStatusCompleted;
        ba = nil; bc = nil;
        return ok;
    }
}

int h3vm_gemm_bf16_batch(const h3v_gpu_bf16_item *items, int n) {
    if (!g_dev || !p_gemm_bf16 || !p_gemm_bf16_small || !p_gemm_bf16_small_pair ||
        !items || n <= 0 || n > 64) return 0;
    @autoreleasepool {
        id<MTLBuffer> ba[64], bw[64], bc[64];
        NSUInteger ao[64], wo[64], co[64];
        h3vm_args ar[64];
        for (int i = 0; i < n; i++) {
            const h3v_gpu_bf16_item *it = &items[i];
            if (it->rows <= 0 || it->k <= 0 || it->cols <= 0 ||
                it->k % 16 || it->lda < it->k || it->ldc < it->cols) return 0;
            size_t wb = (size_t)it->k * (size_t)it->cols * sizeof(uint16_t);
            int si = h3vm_span_idx(it->w, wb);
            if (si >= 0) {
                bw[i] = g_span[si].buf;
                wo[i] = (NSUInteger)((uintptr_t)it->w - (uintptr_t)g_span[si].base);
            } else {
                bw[i] = h3vm_wrap(it->w, wb, &wo[i], 0);
                if (!bw[i]) return 0;
            }
            ba[i] = h3vm_wrap(it->a, (size_t)it->lda * (size_t)it->rows * sizeof(float),
                              &ao[i], 0);
            bc[i] = h3vm_wrap(it->c, (size_t)it->ldc * (size_t)it->rows * sizeof(float),
                              &co[i], 0);
            if (!ba[i] || !bc[i]) return 0;
            ar[i] = (h3vm_args){it->rows, it->k, it->cols, it->lda, it->ldc, 0, -1, 0, 0};
        }
        id<MTLCommandBuffer> cb = [g_q commandBuffer];
        id<MTLComputeCommandEncoder> e;
        if (@available(macOS 12.0, *))
            e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        else
            e = [cb computeCommandEncoder];
        for (int i = 0; i < n; i++) {
            int tile_rows = items[i].rows <= 16 ? 16 : 64;
            if (tile_rows == 16 && i + 1 < n && items[i + 1].rows <= 16 &&
                items[i].a == items[i + 1].a &&
                items[i].rows == items[i + 1].rows &&
                items[i].k == items[i + 1].k &&
                items[i].cols == items[i + 1].cols &&
                items[i].lda == items[i + 1].lda &&
                items[i].ldc == items[i + 1].ldc) {
                [e setComputePipelineState:p_gemm_bf16_small_pair];
                [e setBuffer:ba[i] offset:ao[i] atIndex:0];
                [e setBuffer:bw[i] offset:wo[i] atIndex:1];
                [e setBuffer:bw[i + 1] offset:wo[i + 1] atIndex:2];
                [e setBuffer:bc[i] offset:co[i] atIndex:3];
                [e setBuffer:bc[i + 1] offset:co[i + 1] atIndex:4];
                [e setBytes:&ar[i] length:sizeof(ar[i]) atIndex:5];
                MTLSize grid = MTLSizeMake((NSUInteger)((items[i].cols + 63) / 64),
                                           (NSUInteger)((items[i].rows + 15) / 16), 1);
                [e dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(H3VM_TG, 1, 1)];
                i++;
                continue;
            }
            [e setComputePipelineState:tile_rows == 16 ? p_gemm_bf16_small : p_gemm_bf16];
            [e setBuffer:ba[i] offset:ao[i] atIndex:0];
            [e setBuffer:bw[i] offset:wo[i] atIndex:1];
            [e setBuffer:bc[i] offset:co[i] atIndex:2];
            [e setBytes:&ar[i] length:sizeof(ar[i]) atIndex:3];
            MTLSize grid = MTLSizeMake((NSUInteger)((items[i].cols + 63) / 64),
                                       (NSUInteger)((items[i].rows + tile_rows - 1) / tile_rows), 1);
            [e dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(H3VM_TG, 1, 1)];
        }
        [e endEncoding];
        [cb commit];
        h3vm_retain_cb(cb);
        [cb waitUntilCompleted];
        int ok = [cb status] == MTLCommandBufferStatusCompleted && !cb.error;
        if (!ok)
            fprintf(stderr, "h3v gpu: BF16 batch failed: %s\n",
                    cb.error ? [[cb.error localizedDescription] UTF8String] : "command buffer error");
        return ok;
    }
}

int h3vm_gemm_bf16(const float *a, const void *w, float *c,
                   int rows, int k, int cols, int lda, int ldc) {
    return h3vm_gemm(a, w, c, rows, k, cols, cols, lda, ldc,
                     rows <= 16 ? p_gemm_bf16_small : p_gemm_bf16, 1, -1, 0, 0);
}

/* LoRA's second GEMM adds into the base projection already in C. */
int h3vm_gemm_bf16_accum(const float *a, const void *w, float *c,
                         int rows, int k, int cols, int lda, int ldc) {
    return h3vm_gemm(a, w, c, rows, k, cols, cols, lda, ldc,
                     rows <= 16 ? p_gemm_bf16_small : p_gemm_bf16, 1, -1, 0, 1);
}

int h3vm_gemm_bf16_qkv(const float *a, const void *w, float *c,
                       int rows, int k, int cols, int wrows, int lda, int ldc,
                       int part, int hd) {
    return h3vm_gemm(a, w, c, rows, k, cols, wrows, lda, ldc,
                     p_gemm_qkv, 1, part, hd, 0);
}

static int h3vm_gemm_qkv3_impl(const float *a, const void *w, float *q, float *k,
                               float *v, int rows, int inner, int cols, int wrows,
                               int lda, int ldc, int hd, int accum) {
    if (!g_dev || !p_gemm_qkv) return 0;
    @autoreleasepool {
        NSUInteger ao = 0, wo = 0, qo = 0, ko = 0, vo = 0;
        size_t wb = (size_t)inner * (size_t)wrows * sizeof(uint16_t);
        int si = h3vm_span_idx(w, wb);
        id<MTLBuffer> bw;
        if (si >= 0) {
            bw = g_span[si].buf;
            wo = (NSUInteger)((uintptr_t)w - (uintptr_t)g_span[si].base);
        } else {
            bw = h3vm_wrap(w, wb, &wo, 0);
            if (!bw) return 0;
        }
        id<MTLBuffer> ba = h3vm_wrap(a, (size_t)lda * (size_t)rows * sizeof(float), &ao, 0);
        id<MTLBuffer> bq = h3vm_wrap(q, (size_t)ldc * (size_t)rows * sizeof(float), &qo, 0);
        id<MTLBuffer> bk = h3vm_wrap(k, (size_t)ldc * (size_t)rows * sizeof(float), &ko, 0);
        id<MTLBuffer> bv = h3vm_wrap(v, (size_t)ldc * (size_t)rows * sizeof(float), &vo, 0);
        if (!ba || !bq || !bk || !bv) return 0;
        id<MTLCommandBuffer> cb = [g_q commandBuffer];
        id<MTLComputeCommandEncoder> e;
        if (@available(macOS 12.0, *))
            e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        else
            e = [cb computeCommandEncoder];
        id<MTLBuffer> outs[3] = {bq, bk, bv};
        NSUInteger offs[3] = {qo, ko, vo};
        MTLSize grid = MTLSizeMake((NSUInteger)((cols + 63) / 64),
                                   (NSUInteger)((rows + 63) / 64), 1);
        for (int p = 0; p < 3; p++) {
            h3vm_args ar = {rows, inner, cols, lda, ldc, (int64_t)wo, p, hd, accum};
            [e setComputePipelineState:p_gemm_qkv];
            [e setBuffer:ba offset:ao atIndex:0];
            [e setBuffer:bw offset:0 atIndex:1];
            [e setBuffer:outs[p] offset:offs[p] atIndex:2];
            [e setBytes:&ar length:sizeof(ar) atIndex:3];
            [e dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(H3VM_TG, 1, 1)];
        }
        [e endEncoding];
        [cb commit];
        h3vm_retain_cb(cb);
        [cb waitUntilCompleted];
        return [cb status] == MTLCommandBufferStatusCompleted && !cb.error;
    }
}

int h3vm_gemm_bf16_qkv3(const float *a, const void *w, float *q, float *k,
                        float *v, int rows, int inner, int cols, int wrows,
                        int lda, int ldc, int hd) {
    return h3vm_gemm_qkv3_impl(a, w, q, k, v, rows, inner, cols, wrows,
                               lda, ldc, hd, 0);
}

int h3vm_gemm_bf16_qkv3_accum(const float *a, const void *w, float *q, float *k,
                              float *v, int rows, int inner, int cols, int wrows,
                              int lda, int ldc, int hd) {
    return h3vm_gemm_qkv3_impl(a, w, q, k, v, rows, inner, cols, wrows,
                               lda, ldc, hd, 1);
}

int h3vm_gemm_f32(const float *a, const float *w, float *c,
                  int rows, int k, int cols, int lda, int ldc) {
    return h3vm_gemm(a, w, c, rows, k, cols, cols, lda, ldc,
                     p_gemm_f32, 0, -1, 0, 0);
}

/* Convolution taps accumulate into one output tile: C += A @ W^T. */
int h3vm_gemm_f32_accum(const float *a, const float *w, float *c,
                        int rows, int k, int cols, int lda, int ldc) {
    return h3vm_gemm(a, w, c, rows, k, cols, cols, lda, ldc,
                     p_gemm_f32, 0, -1, 0, 1);
}

typedef struct { int seq, ld, hoff; float scale; } h3vm_aargs;
typedef struct {
    int pos, nh, kvh, d, dr, extent, window, nk, j0, score_stride, cache_rows;
    float scale;
} h3vm_dargs;
typedef struct {
    int qstart, qrows, kvlen, nh, kvh, d, dr, extent, window, cache_rows;
    float scale;
} h3vm_pargs;

int h3vm_swiglu(float *x, int64_t n, int64_t half, int legacy) {
    if (!g_dev || !p_swiglu) return 0;
    @autoreleasepool {
        NSUInteger off = 0;
        id<MTLBuffer> bx = h3vm_wrap(x, (size_t)(2 * half) * sizeof(float), &off, 0);
        if (!bx) return 0;
        h3vm_sargs ar = {(uint)n, (uint)half, (uint)legacy};
        MTLSize grid = MTLSizeMake((NSUInteger)((n + 255) / 256), 1, 1);
        id<MTLCommandBuffer> cb = [g_q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:p_swiglu];
        [e setBuffer:bx offset:off atIndex:0];
        [e setBytes:&ar length:sizeof(ar) atIndex:1];
        [e dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e endEncoding];
        [cb commit];
        h3vm_retain_cb(cb);
        [cb waitUntilCompleted];
        return [cb status] == MTLCommandBufferStatusCompleted && !cb.error;
    }
}

int h3vm_qk_prep(float *q, float *k, const float *wq, const float *wk,
                 const float *cos, const float *sin, int seq, int ld,
                 int heads, int hd, int rope_on, int rope_mode) {
    if (!g_dev || !p_qk_prep) return 0;
    @autoreleasepool {
        NSUInteger qo = 0, ko = 0, qwo = 0, kwo = 0, co = 0, so = 0;
        size_t qb = (size_t)ld * (size_t)seq * sizeof(float);
        id<MTLBuffer> bq = h3vm_wrap(q, qb, &qo, 0);
        id<MTLBuffer> bk = h3vm_wrap(k, qb, &ko, 0);
        id<MTLBuffer> bwq = h3vm_wrap(wq, (size_t)hd * sizeof(float), &qwo, 0);
        id<MTLBuffer> bwk = h3vm_wrap(wk, (size_t)hd * sizeof(float), &kwo, 0);
        size_t rb = (size_t)seq * 96u * sizeof(float);
        id<MTLBuffer> bc = h3vm_wrap(cos, rb, &co, 0);
        id<MTLBuffer> bs = h3vm_wrap(sin, rb, &so, 0);
        if (!bq || !bk || !bwq || !bwk || !bc || !bs) return 0;
        h3vm_qkargs ar = {(uint)seq, (uint)ld, (uint)heads, (uint)hd,
                          (uint)rope_on, (uint)rope_mode, 1e-5f};
        MTLSize grid = MTLSizeMake((NSUInteger)seq, (NSUInteger)(heads / 8), 1);
        id<MTLCommandBuffer> cb = [g_q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:p_qk_prep];
        [e setBuffer:bq offset:qo atIndex:0];
        [e setBuffer:bk offset:ko atIndex:1];
        [e setBuffer:bwq offset:qwo atIndex:2];
        [e setBuffer:bwk offset:kwo atIndex:3];
        [e setBuffer:bc offset:co atIndex:4];
        [e setBuffer:bs offset:so atIndex:5];
        [e setBytes:&ar length:sizeof(ar) atIndex:6];
        [e dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e endEncoding];
        [cb commit];
        h3vm_retain_cb(cb);
        [cb waitUntilCompleted];
        return [cb status] == MTLCommandBufferStatusCompleted && !cb.error;
    }
}

int h3vm_attention(const float *q, const float *k, const float *v, float *o,
                   int seq, int ld, int heads, int hd) {
    if (!g_dev) return 0;
    static int twopass = -1;
    if (twopass < 0) {
        const char *online = getenv("CWICK_H3V_ATTN_ONLINE");
        const char *legacy = getenv("CWICK_H3V_ATTN_TWOPASS");
        /* Single-operator probes (tools/h3vgpuprobe) showed a small worst-case
         * error for online attention, but at full video depth the error
         * compounds: with online as default a 256²/4-step run scored
         * corr=0.044 (striped noise), while the two-pass path on the same
         * binary, canvas, seed and prompt scored corr=0.917. Correctness wins
         * over the ~30% kernel saving, so two-pass is the default again and
         * online is opt-in via CWICK_H3V_ATTN_ONLINE=1 for further study. */
        twopass = 1;
        if (online && *online) twopass = strcmp(online, "1") != 0;
        if (legacy && *legacy) twopass = strcmp(legacy, "0") != 0;
    }
    id<MTLComputePipelineState> pipe = hd == 128
        ? (twopass ? p_attn128_twopass : p_attn128)
        : (twopass ? p_attn64_twopass : p_attn64);
    if (!pipe) return 0;
    @autoreleasepool {
        NSUInteger qo = 0, ko = 0, vo = 0, oo = 0;
        size_t bytes = (size_t)ld * (size_t)seq * sizeof(float);
        id<MTLBuffer> bq = h3vm_wrap(q, bytes, &qo, 0);
        id<MTLBuffer> bk = h3vm_wrap(k, bytes, &ko, 0);
        id<MTLBuffer> bv = h3vm_wrap(v, bytes, &vo, 0);
        id<MTLBuffer> bo = h3vm_wrap(o, bytes, &oo, 0);
        if (!bq || !bk || !bv || !bo) return 0;

        h3vm_aargs ar = {seq, ld, hd, 1.0f / sqrtf((float)hd)};
        MTLSize grid = MTLSizeMake((NSUInteger)((seq + 63) / 64),
                                   (NSUInteger)heads, 1);
        id<MTLCommandBuffer> cb = [g_q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:pipe];
        [e setBuffer:bq offset:qo atIndex:0];
        [e setBuffer:bk offset:ko atIndex:1];
        [e setBuffer:bv offset:vo atIndex:2];
        [e setBuffer:bo offset:oo atIndex:3];
        [e setBytes:&ar length:sizeof(ar) atIndex:4];
        [e dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e endEncoding];
        [cb commit];
        h3vm_retain_cb(cb);
        [cb waitUntilCompleted];
        return [cb status] == MTLCommandBufferStatusCompleted;
    }
}

int h3vm_inkling_decode_attn(const float *q, const float *k, const float *v,
                             const float *r, const float *rel, const float *sink,
                             float *o, int pos, int cache_rows, int ld,
                             int nh, int kvh, int d, int dr, int extent,
                             int window) {
    if (!g_dev || !p_inkling_decode_attn || pos < 0 ||
        (window <= 0 && cache_rows <= pos) ||
        d != 128 || dr <= 0 || nh <= 0 || kvh <= 0 || nh % kvh) return 0;
    int j1 = window > 0 && pos + 1 > window ? pos + 1 - window : 0;
    if (window <= 0) j1 = 0;
    int j0 = j1, nk = pos - j0 + 1;
    if (nk <= 0 || nk > cache_rows) return 0;
    const bool prof_time = getenv("CWICK_H3V_TIME") != NULL;
    const double prof_t0 = prof_time ? h3vm_now_s() : 0.0;
    @autoreleasepool {
        NSUInteger qo = 0, ko = 0, vo = 0, ro = 0, relo = 0, so = 0, oo = 0;
        size_t kvbytes = (size_t)cache_rows * (size_t)ld * sizeof(float);
        id<MTLBuffer> bq = h3vm_wrap(q, (size_t)nh * d * sizeof(float), &qo, 0);
        id<MTLBuffer> bk = h3vm_wrap(k, kvbytes, &ko, 0);
        id<MTLBuffer> bv = h3vm_wrap(v, kvbytes, &vo, 0);
        id<MTLBuffer> br = h3vm_wrap(r, (size_t)nh * dr * sizeof(float), &ro, 0);
        size_t relbytes = (size_t)dr * (size_t)extent * sizeof(float);
        int si = h3vm_span_idx(rel, relbytes);
        id<MTLBuffer> brel;
        if (si >= 0) {
            brel = g_span[si].buf;
            relo = (NSUInteger)((uintptr_t)rel - (uintptr_t)g_span[si].base);
        } else {
            brel = h3vm_wrap(rel, relbytes, &relo, 0);
        }
        id<MTLBuffer> bs = h3vm_wrap(sink, (size_t)nh * sizeof(float), &so, 0);
        id<MTLBuffer> bo = h3vm_wrap(o, (size_t)nh * d * sizeof(float), &oo, 0);
        if (!bq || !bk || !bv || !br || !brel || !bs || !bo) return 0;
        size_t score_bytes = (size_t)nh * (size_t)nk * sizeof(float);
        if (!p_dec_scores || p_dec_scores_cap < score_bytes) {
            size_t cap = p_dec_scores_cap ? p_dec_scores_cap : 65536;
            while (cap < score_bytes) cap *= 2;
            p_dec_scores = [g_dev newBufferWithLength:cap
                                              options:MTLResourceStorageModeShared];
            if (!p_dec_scores) return 0;
            p_dec_scores_cap = cap;
        }
        h3vm_dargs ar = {pos, nh, kvh, d, dr, extent, window, nk, j0, nk, cache_rows,
                         1.0f / sqrtf((float)d)};
        id<MTLCommandBuffer> cb = [g_q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:p_inkling_decode_attn];
        [e setBuffer:bq offset:qo atIndex:0];
        [e setBuffer:bk offset:ko atIndex:1];
        [e setBuffer:bv offset:vo atIndex:2];
        [e setBuffer:br offset:ro atIndex:3];
        [e setBuffer:brel offset:relo atIndex:4];
        [e setBuffer:bs offset:so atIndex:5];
        [e setBuffer:bo offset:oo atIndex:6];
        [e setBuffer:p_dec_scores offset:0 atIndex:7];
        [e setBytes:&ar length:sizeof(ar) atIndex:8];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)nh, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [e endEncoding];
        const double prof_t1 = prof_time ? h3vm_now_s() : 0.0;
        [cb commit];
        h3vm_retain_cb(cb);
        [cb waitUntilCompleted];
        if (prof_time)
            fprintf(stderr, "H3VATTN host=%.1fus wait=%.1fus gpu=%.1fus pos=%d\n",
                    (prof_t1 - prof_t0) * 1e6,
                    (h3vm_now_s() - prof_t1) * 1e6,
                    (cwick_h3v_cb_end(cb) - cwick_h3v_cb_start(cb)) * 1e6, pos);
        return [cb status] == MTLCommandBufferStatusCompleted && !cb.error;
    }
}

int h3vm_inkling_prefill_attn(const float *q, const float *k, const float *v,
                              const float *r, const float *rel, const float *sink,
                              float *o, int qstart, int qrows, int cache_rows,
                              int ld, int nh, int kvh, int d, int dr,
                              int extent, int window) {
    if (!g_dev || !p_inkling_prefill_attn || qstart < 0 || qrows <= 0 ||
        qrows > 64 || d != 128 || dr <= 0 || nh <= 0 || kvh <= 0 || nh % kvh)
        return 0;
    int kvlen = qstart + qrows;
    if ((window <= 0 && cache_rows < kvlen) ||
        (window > 0 && cache_rows <= 0)) return 0;
    @autoreleasepool {
        NSUInteger qo = 0, ko = 0, vo = 0, ro = 0, relo = 0, so = 0, oo = 0;
        size_t kvbytes = (size_t)cache_rows * (size_t)ld * sizeof(float);
        id<MTLBuffer> bq = h3vm_wrap(q, (size_t)qrows * nh * d * sizeof(float), &qo, 0);
        id<MTLBuffer> bk = h3vm_wrap(k, kvbytes, &ko, 0);
        id<MTLBuffer> bv = h3vm_wrap(v, kvbytes, &vo, 0);
        id<MTLBuffer> br = h3vm_wrap(r, (size_t)qrows * nh * dr * sizeof(float), &ro, 0);
        size_t relbytes = (size_t)dr * (size_t)extent * sizeof(float);
        int si = h3vm_span_idx(rel, relbytes);
        id<MTLBuffer> brel;
        if (si >= 0) {
            brel = g_span[si].buf;
            relo = (NSUInteger)((uintptr_t)rel - (uintptr_t)g_span[si].base);
        } else {
            brel = h3vm_wrap(rel, relbytes, &relo, 0);
        }
        id<MTLBuffer> bs = h3vm_wrap(sink, (size_t)qrows * nh * sizeof(float), &so, 0);
        id<MTLBuffer> bo = h3vm_wrap(o, (size_t)qrows * nh * d * sizeof(float), &oo, 0);
        if (!bq || !bk || !bv || !br || !brel || !bs || !bo) return 0;
        size_t score_bytes = (size_t)nh * (size_t)qrows *
                             ((size_t)kvlen * 2 + 1) * sizeof(float);
        if (!p_dec_scores || p_dec_scores_cap < score_bytes) {
            size_t cap = p_dec_scores_cap ? p_dec_scores_cap : 65536;
            while (cap < score_bytes) cap *= 2;
            p_dec_scores = [g_dev newBufferWithLength:cap
                                              options:MTLResourceStorageModeShared];
            if (!p_dec_scores) return 0;
            p_dec_scores_cap = cap;
        }
        h3vm_pargs ar = {qstart, qrows, kvlen, nh, kvh, d, dr, extent, window,
                         cache_rows, 1.0f / sqrtf((float)d)};
        id<MTLCommandBuffer> cb = [g_q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:p_inkling_prefill_attn];
        [e setBuffer:bq offset:qo atIndex:0];
        [e setBuffer:bk offset:ko atIndex:1];
        [e setBuffer:bv offset:vo atIndex:2];
        [e setBuffer:br offset:ro atIndex:3];
        [e setBuffer:brel offset:relo atIndex:4];
        [e setBuffer:bs offset:so atIndex:5];
        [e setBuffer:bo offset:oo atIndex:6];
        [e setBuffer:p_dec_scores offset:0 atIndex:7];
        [e setBytes:&ar length:sizeof(ar) atIndex:8];
        [e dispatchThreadgroups:MTLSizeMake((NSUInteger)nh, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e endEncoding];
        [cb commit];
        h3vm_retain_cb(cb);
        [cb waitUntilCompleted];
        return [cb status] == MTLCommandBufferStatusCompleted && !cb.error;
    }
}

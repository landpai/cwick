/* mtlresprobe — where does the time between `commit` and the GPU actually
 * starting go?
 *
 * The whole-step Qwen4 decode port binds ~330 MTLBuffers per command buffer and
 * lands four of them per token. `commit` is 3-7 us, the kernels run for 10-16
 * ms, but `waitUntilCompleted` returns 250-470 ms later. That gap is 20x the
 * work, so it is not arithmetic and not dispatch overhead: something is being
 * paid per buffer (or per page) at submission time.
 *
 * The four candidate explanations, each a mode here:
 *
 *   nocopy    the production layout: MTLBuffer views over the checkpoint's
 *             file-backed mmap, one per tensor. If this is slow and `native`
 *             is not, the cost is the driver re-establishing residency over
 *             file-backed pages on every commit.
 *   native    the same bytes copied once into device-allocated buffers. Same
 *             buffer count, same bytes read, but the backing store is a
 *             first-class GPU allocation.
 *   tiny      the `nocopy` buffers, but the kernel reads one float from each.
 *             Separates "residency of the whole allocation" from "bytes read":
 *             if tiny is as slow as nocopy, no amount of bandwidth work helps.
 *   residence `nocopy` plus one MTLResidencySet holding every buffer, attached
 *             to the queue once (macOS 15+). If residency is the cost, this
 *             should pay it once instead of once per command buffer.
 *
 * Usage: mtlresprobe <file> [--chunk-mib 64] [--iters 3] [--mode all]
 *
 * Pure measurement, no cwick sources linked.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>

static size_t g_rotate = 0;
static int g_iter = 0;

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static const char *kSrc =
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "kernel void sumv(device const float4 *p [[buffer(0)]],\n"
    "                 device float *out [[buffer(1)]],\n"
    "                 constant uint &n4 [[buffer(2)]],\n"
    "                 constant uint &gsz [[buffer(3)]],\n"
    "                 uint gid [[thread_position_in_grid]]) {\n"
    "    float4 acc = float4(0.0f);\n"
    "    for (uint i = gid; i < n4; i += gsz) acc += p[i];\n"
    "    if (gid == 0u) out[0] = acc.x + acc.y + acc.z + acc.w;\n"
    "}\n"
    "kernel void touch1(device const float *p [[buffer(0)]],\n"
    "                   device float *out [[buffer(1)]],\n"
    "                   uint gid [[thread_position_in_grid]]) {\n"
    "    if (gid == 0u) out[0] = p[0];\n"

    "}\n";

#define MAXBUF 4096

typedef struct {
    const char *name;
    id<MTLBuffer> buf[MAXBUF];
    size_t len[MAXBUF];
    size_t n;
    size_t total;
} set_t;

/* Run one command buffer over the whole set and report what the driver did
 * with it. `bytes` is what the kernel is asked to read, which is the whole
 * allocation except in `tiny` mode. */
static int run_once(id<MTLCommandQueue> q, id<MTLComputePipelineState> pso,
                    id<MTLComputePipelineState> pso1, set_t *s, int tiny,
                    id<MTLBuffer> sink, int passes, size_t sparse,
                    int slide, unsigned *seed,
                    double *wait_ms, double *gpu_ms) {
    id<MTLCommandBuffer> cb = [q commandBuffer];
    if (!cb) return 0;
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    if (!e) return 0;
    [e setComputePipelineState:tiny ? pso1 : pso];
    uint32_t gsz = 65536;
    size_t beg = 0, cnt = s->n;
    if (g_rotate && s->n > g_rotate) {
        beg = (size_t)(g_iter % (s->n / g_rotate)) * g_rotate;
        cnt = g_rotate;
    }
    /* `passes` re-encodes the same read N times, so the GPU has N times the
     * work while every other quantity (buffers, dispatches per pass, bytes
     * resident) stays put. If the reported GPU time does not scale with it,
     * the driver's GPUEndTime-GPUStartTime is not the execution window. */
    for (int p = 0; p < passes; p++)
    for (size_t i = beg; i < beg + cnt && i < s->n; i++) {
        size_t rd = sparse && sparse < s->len[i] ? sparse : s->len[i];
        uint32_t n4 = (uint32_t)(rd / 16);
        /* `slide` moves the read window to a fresh 16 KiB-aligned offset every
         * iteration. That is what a decode step does to the expert weights:
         * the router picks a different top-8 of 256 every token, so each step
         * touches pages the previous step did not. If the driver's page tables
         * for the mapping are not persistent, this is where it shows up. */
        size_t off = 0;
        if (slide && s->len[i] > rd) {
            size_t span = (s->len[i] - rd) / 16384u;
            *seed = *seed * 1103515245u + 12345u;
            off = (size_t)((*seed >> 8) % (unsigned)span) * 16384u;
        }
        [e setBuffer:s->buf[i] offset:off atIndex:0];
        [e setBuffer:sink offset:0 atIndex:1];
        [e setBytes:&n4 length:sizeof(n4) atIndex:2];
        [e setBytes:&gsz length:sizeof(gsz) atIndex:3];
        [e dispatchThreads:MTLSizeMake(tiny ? 1 : gsz, 1, 1)
     threadsPerThreadgroup:MTLSizeMake(tiny ? 32 : 1024, 1, 1)];
    }
    [e endEncoding];
    double t0 = now_s();
    [cb commit];
    double t1 = now_s();
    [cb waitUntilCompleted];
    double t2 = now_s();
    *wait_ms = (t2 - t1) * 1e3;
    *gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
    g_iter++;
    int ok = (cb.status == MTLCommandBufferStatusCompleted && !cb.error);
    if (!ok && cb.error)
        fprintf(stderr, "  command buffer failed: %s\n",
                cb.error.localizedDescription.UTF8String);
    (void)t0;
    return ok;
}


/* Bind one no-copy buffer per `chunk` bytes, walking the shards in order and
 * never crossing a boundary. */
static int build_nocopy(id<MTLDevice> dev, set_t *s, size_t chunk,
                        void *const *seg, const size_t *seglen, int nseg,
                        size_t nbuf) {
    size_t left = nbuf;
    s->n = 0; s->total = 0;
    for (int g = 0; g < nseg && left; g++) {
        size_t c = seglen[g] / chunk;
        if (c > left) c = left;
        for (size_t k = 0; k < c; k++) {
            id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:
                                  (char *)seg[g] + k * chunk
                                  length:chunk
                                  options:MTLResourceStorageModeShared
                                  deallocator:nil];
            if (!b) return 0;
            s->len[s->n] = chunk;
            s->buf[s->n++] = b;
            s->total += chunk;
        }
        left -= c;
    }
    return s->n > 0;
}

/* Same shape, but the bytes are copied once into device allocations: the
 * backing store is then the driver's, not the file's. */
static int build_native(id<MTLDevice> dev, set_t *s, size_t chunk,
                        void *const *seg, const size_t *seglen, int nseg,
                        size_t nbuf) {
    size_t left = nbuf;
    s->n = 0; s->total = 0;
    for (int g = 0; g < nseg && left; g++) {
        size_t c = seglen[g] / chunk;
        if (c > left) c = left;
        for (size_t k = 0; k < c; k++) {
            id<MTLBuffer> b = [dev newBufferWithLength:chunk
                                               options:MTLResourceStorageModeShared];
            if (!b) return 0;
            memcpy(b.contents, (char *)seg[g] + k * chunk, chunk);
            s->len[s->n] = chunk;
            s->buf[s->n++] = b;
            s->total += chunk;
        }
        left -= c;
    }
    return s->n > 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: mtlresprobe <file> [--chunk-mib 64] [--iters 3]"
                        " [--mode nocopy|native|tiny|residence|all]\n");
        return 2;
    }
    const char *path = argv[1];
    size_t chunk = 64u << 20;
    int iters = 3;
    int passes = 1;
    size_t align = 16384u;
    size_t sparse = 0;
    int slide = 0;
    size_t rotate = 0;
    const char *mode = "all";
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--chunk-mib") && i + 1 < argc)
            chunk = (size_t)atoll(argv[++i]) << 20;
        else if (!strcmp(argv[i], "--iters") && i + 1 < argc)
            iters = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--passes") && i + 1 < argc)
            passes = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--align") && i + 1 < argc)
            align = (size_t)atol(argv[++i]);
        else if (!strcmp(argv[i], "--rotate") && i + 1 < argc)
            rotate = (size_t)atol(argv[++i]);
        else if (!strcmp(argv[i], "--slide"))
            slide = 1;
        else if (!strcmp(argv[i], "--sparse-mib") && i + 1 < argc)
            sparse = (size_t)atoll(argv[++i]) << 20;
        else if (!strcmp(argv[i], "--mode") && i + 1 < argc)
            mode = argv[++i];
    }
    /* 16 KiB is the arm64 page size; both the chunk size and every offset the
     * driver will see have to be a multiple of it. */
    const size_t page = align;
    chunk = (chunk + page - 1) / page * page;

    /* Either one file, or a directory of shards: the production step binds
     * tensors from every shard at once, so a single file only ever shows a
     * few GiB of address space and cannot reproduce a whole-model commit. */
    const char *segs[512];
    size_t seglen[512];
    int nseg = 0;
    void *seg[512];
    struct stat st;
    if (stat(path, &st) != 0) { perror("stat"); return 1; }
    if (S_ISDIR(st.st_mode)) {
        NSFileManager *fm = [NSFileManager defaultManager];
        NSArray<NSString *> *ents =
            [[fm contentsOfDirectoryAtPath:@(path) error:nil]
                sortedArrayUsingSelector:@selector(compare:)];
        for (NSString *e in ents) {
            if (![e hasSuffix:@".safetensors"]) continue;
            if (nseg >= 512) break;
            NSString *full = [@(path) stringByAppendingPathComponent:e];
            struct stat fs2;
            if (stat(full.UTF8String, &fs2) != 0) continue;
            segs[nseg] = strdup(full.UTF8String);
            seglen[nseg++] = (size_t)fs2.st_size;
        }
    } else {
        segs[0] = path;
        seglen[0] = (size_t)st.st_size;
        nseg = 1;
    }
    if (nseg == 0) { fprintf(stderr, "no shards\n"); return 1; }

    /* One buffer per chunk, never crossing a shard boundary -- exactly the
     * constraint the checkpoint layout imposes on the production windows. */
    size_t nbuf = 0, total = 0;
    for (int i = 0; i < nseg; i++) {
        int fd = open(segs[i], O_RDONLY);
        if (fd < 0) { perror("open"); return 1; }
        size_t map = seglen[i] / page * page;
        seg[i] = mmap(NULL, map, PROT_READ, MAP_PRIVATE, fd, 0);
        if (seg[i] == MAP_FAILED) { perror("mmap"); return 1; }
        seglen[i] = map;
        close(fd);
        total += map;
        nbuf += map / chunk;
    }
    if (nbuf > MAXBUF) nbuf = MAXBUF;
    size_t fsz = total;
    printf("%d shards\n", nseg);
    printf("file(s) %s: %.2f GiB, %zu chunks of %zu MiB (align %zu) = %.2f GiB bound\n",
           path, (double)fsz / 1073741824.0, nbuf, chunk >> 20,
           (double)total / 1073741824.0, align);

    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) { fprintf(stderr, "no Metal device\n"); return 1; }
    printf("device: %s, %.1f GiB working set\n", dev.name.UTF8String,
           (double)dev.recommendedMaxWorkingSetSize / 1073741824.0);

    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:
                              [NSString stringWithUTF8String:kSrc]
                                           options:nil error:&err];
    if (!lib) {
        fprintf(stderr, "shader: %s\n",
                err.localizedDescription.UTF8String);
        return 1;
    }
    id<MTLFunction> f = [lib newFunctionWithName:@"sumv"];
    id<MTLFunction> f1 = [lib newFunctionWithName:@"touch1"];
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:f error:&err];
    id<MTLComputePipelineState> pso1 =
        [dev newComputePipelineStateWithFunction:f1 error:&err];
    if (!pso || !pso1) { fprintf(stderr, "pso\n"); return 1; }
    id<MTLCommandQueue> q = [dev newCommandQueue];
    unsigned seed = 2463534242u;
    g_rotate = rotate;
    id<MTLBuffer> sink = [dev newBufferWithLength:64
                                         options:MTLResourceStorageModeShared];

    int do_nocopy = !strcmp(mode, "all") || !strcmp(mode, "nocopy") ||
                    !strcmp(mode, "tiny");
    int do_native = !strcmp(mode, "all") || !strcmp(mode, "native");
    int do_res    = !strcmp(mode, "all") || !strcmp(mode, "residence");

    /* ---- nocopy: the production layout, one view per tensor -------------- */
    static set_t sc;
    if (do_nocopy) {
        double w[8], g[8];
        if (!build_nocopy(dev, &sc, chunk, seg, seglen, nseg, nbuf)) {
            fprintf(stderr, "nocopy buffers failed\n");
            return 1;
        }
        printf("\n-- nocopy (%zu buffers over a file mapping) --\n", nbuf);
        for (int i = 0; i < iters && i < 8; i++) {
            if (!run_once(q, pso, pso1, &sc, 0, sink, passes, sparse, slide, &seed, &w[i], &g[i])) return 1;
            printf("  iter %d: wait %8.1f ms  gpu %8.1f ms  %6.1f GB/s\n", i,
                   w[i], g[i], (double)total / (g[i] * 1e-3) / 1e9);
            fflush(stdout);
        }
        printf("\n-- tiny (same buffers, one float read each) --\n");
        for (int i = 0; i < iters && i < 8; i++) {
            if (!run_once(q, pso, pso1, &sc, 1, sink, passes, sparse, 0, &seed, &w[i], &g[i])) return 1;
            printf("  iter %d: wait %8.1f ms  gpu %8.1f ms\n", i, w[i], g[i]);
            fflush(stdout);
        }
        for (size_t i = 0; i < sc.n; i++) sc.buf[i] = nil;
    }

    /* ---- residence: one residency set for every buffer ------------------- */
    if (do_res) {
        if (@available(macOS 15.0, *)) {
            static set_t sr;
            sr.n = nbuf; sr.total = total;
            MTLResidencySetDescriptor *d =
                [[MTLResidencySetDescriptor alloc] init];
            d.initialCapacity = nbuf;
            id<MTLResidencySet> rs = [dev newResidencySetWithDescriptor:d
                                                                    error:&err];
            if (!rs) {
                printf("\n-- residence: unavailable (%s) --\n",
                       err.localizedDescription.UTF8String);
            } else {
                if (!build_nocopy(dev, &sr, chunk, seg, seglen, nseg, nbuf))
                    return 1;
                for (size_t i = 0; i < sr.n; i++) {
                    [rs addAllocation:sr.buf[i]];
                }
                sr.n = sr.n;
                [rs commit];
                [rs requestResidency];
                [q addResidencySet:rs];
                printf("\n-- residence (nocopy + one set of %zu) --\n", nbuf);
                double w[8], g[8];
                for (int i = 0; i < iters && i < 8; i++) {
                    if (!run_once(q, pso, pso1, &sr, 0, sink, passes, sparse, slide, &seed, &w[i], &g[i])) return 1;
                    printf("  iter %d: wait %8.1f ms  gpu %8.1f ms  %6.1f GB/s\n",
                           i, w[i], g[i],
                           (double)total / (g[i] * 1e-3) / 1e9);
                    fflush(stdout);
                }
                for (size_t i = 0; i < sr.n; i++) sr.buf[i] = nil;
            }
        } else {
            printf("\n-- residence: needs macOS 15 --\n");
        }
    }

    /* ---- native: copy once into device allocations ----------------------- */
    if (do_native) {
        static set_t sn;
        sn.n = nbuf; sn.total = total;
        double t0 = now_s();
        if (!build_native(dev, &sn, chunk, seg, seglen, nseg, nbuf))
            return 1;
        double t1 = now_s();
        printf("\n-- native (%zu shared allocations, one-time copy %.1f s) --\n",
               nbuf, t1 - t0);
        double w[8], g[8];
        for (int i = 0; i < iters && i < 8; i++) {
            if (!run_once(q, pso, pso1, &sn, 0, sink, passes, sparse, slide, &seed, &w[i], &g[i])) return 1;
            printf("  iter %d: wait %8.1f ms  gpu %8.1f ms  %6.1f GB/s\n", i,
                   w[i], g[i], (double)total / (g[i] * 1e-3) / 1e9);
            fflush(stdout);
        }
        for (size_t i = 0; i < sn.n; i++) sn.buf[i] = nil;
    }

    for (int i = 0; i < nseg; i++) munmap(seg[i], seglen[i]);
    return 0;
}

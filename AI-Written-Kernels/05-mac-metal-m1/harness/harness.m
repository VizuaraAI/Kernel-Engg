// harness.m - FROZEN judge harness for the decode matvec kernel. The loop may not edit this file;
// judge.py checks its SHA-256 against judge/FROZEN.sha256 before every run.
//
// A kernel file must define `kernel void matvec(W, x, y, K, N)` with buffers 0..4:
//   y[N] (fp32) = W[N][K] (row-major fp16) . x[K] (fp32)
// and a line "// MV threads=T rows=R": the host launches ceil(N/R) threadgroups of T threads.
//
//   harness check KERNEL DATADIR OUTDIR        run once per shape, write y_<shape>.f32
//   harness bench DATADIR REPS ORDER K0 K1 ...  ORDER like "0,1,0": blocks, interleaved per command buffer
//
// Timing: command-buffer GPU timestamps (GPUEndTime - GPUStartTime) around D back-to-back
// dispatches, divided by D; median over REPS command buffers.
//   cold = the D dispatches cycle through C copies of the matrix (C*bytes >= 40 MB, far above the
//          M1's 8 MB system-level cache), so the weights stream from DRAM as they do in the engine.
//   warm = the D dispatches reuse copy 0 (cache-resident for the small shapes).
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

typedef struct { const char* name; uint32_t N, K; int per_token; } Shape;
static const Shape SH[] = {
    { "qo",   576,   576,  60 },   // q_proj and o_proj, 30 layers each
    { "kv",   192,   576,  60 },   // k_proj and v_proj
    { "gu",   1536,  576,  60 },   // gate_proj and up_proj
    { "down", 576,   1536, 30 },   // down_proj
    { "head", 49152, 576,  1  },   // tied LM head
};
static const int NS = 5;
static id<MTLDevice> dev;

static void* readfile(const char* dir, const char* pre, const char* name, const char* ext, size_t expect) {
    char p[2048]; snprintf(p, sizeof p, "%s/%s_%s.%s", dir, pre, name, ext);
    FILE* f = fopen(p, "rb"); if (!f) { fprintf(stderr, "missing %s\n", p); exit(1); }
    void* b = malloc(expect); size_t got = fread(b, 1, expect, f); fclose(f);
    if (got != expect) { fprintf(stderr, "%s: %zu bytes, expected %zu\n", p, got, expect); exit(1); }
    return b;
}
typedef struct { id<MTLComputePipelineState> p; int T, R; } Kern;
static Kern load_kernel(const char* path) {
    NSError* e = nil;
    NSString* src = [NSString stringWithContentsOfFile:@(path) encoding:NSUTF8StringEncoding error:&e];
    if (!src) { fprintf(stderr, "cannot read %s\n", path); exit(1); }
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&e];
    if (!lib) { fprintf(stderr, "COMPILE_ERROR %s\n", e.description.UTF8String); exit(3); }
    id<MTLFunction> fn = [lib newFunctionWithName:@"matvec"];
    if (!fn) { fprintf(stderr, "no matvec kernel\n"); exit(3); }
    Kern k; k.p = [dev newComputePipelineStateWithFunction:fn error:&e];
    if (!k.p) { fprintf(stderr, "PIPELINE_ERROR %s\n", e.description.UTF8String); exit(3); }
    NSRange r = [src rangeOfString:@"// MV threads="];
    if (r.location == NSNotFound || sscanf(src.UTF8String + r.location, "// MV threads=%d rows=%d", &k.T, &k.R) != 2) {
        fprintf(stderr, "no MV line\n"); exit(3);
    }
    if (k.T < 1 || k.R < 1 || (NSUInteger)k.T > k.p.maxTotalThreadsPerThreadgroup) { fprintf(stderr, "bad geometry\n"); exit(3); }
    return k;
}
static void enc(id<MTLComputeCommandEncoder> en, Kern* k, id<MTLBuffer> W, id<MTLBuffer> x, id<MTLBuffer> y, uint32_t K, uint32_t N) {
    [en setComputePipelineState:k->p];
    [en setBuffer:W offset:0 atIndex:0]; [en setBuffer:x offset:0 atIndex:1]; [en setBuffer:y offset:0 atIndex:2];
    [en setBytes:&K length:4 atIndex:3]; [en setBytes:&N length:4 atIndex:4];
    [en dispatchThreadgroups:MTLSizeMake((N + k->R - 1) / k->R, 1, 1) threadsPerThreadgroup:MTLSizeMake(k->T, 1, 1)];
}
static int cmpd(const void* a, const void* b) { double x = *(double*)a, y = *(double*)b; return (x > y) - (x < y); }

int main(int argc, char** argv) { @autoreleasepool {
    dev = MTLCreateSystemDefaultDevice();
    if (!dev) { fprintf(stderr, "no device\n"); return 1; }
    id<MTLCommandQueue> q = [dev newCommandQueue];
    if (argc == 5 && !strcmp(argv[1], "check")) {
        Kern k = load_kernel(argv[2]);
        for (int s = 0; s < NS; s++) {
            size_t wb = (size_t)SH[s].N * SH[s].K * 2;
            void* w = readfile(argv[3], "W", SH[s].name, "f16", wb);
            void* x = readfile(argv[3], "x", SH[s].name, "f32", SH[s].K * 4);
            id<MTLBuffer> W = [dev newBufferWithBytes:w length:wb options:MTLResourceStorageModeShared];
            id<MTLBuffer> X = [dev newBufferWithBytes:x length:SH[s].K * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> Y = [dev newBufferWithLength:SH[s].N * 4 options:MTLResourceStorageModeShared];
            float* y = Y.contents; for (uint32_t i = 0; i < SH[s].N; i++) y[i] = NAN;   // unwritten rows stay NaN
            id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
            enc(en, &k, W, X, Y, SH[s].K, SH[s].N);
            [en endEncoding]; [cb commit]; [cb waitUntilCompleted];
            if (cb.error) { fprintf(stderr, "GPU_ERROR %s\n", cb.error.description.UTF8String); return 4; }
            char p[2048]; snprintf(p, sizeof p, "%s/y_%s.f32", argv[4], SH[s].name);
            FILE* f = fopen(p, "wb"); fwrite(y, 4, SH[s].N, f); fclose(f);
            free(w); free(x);
        }
        printf("{\"check\":\"done\"}\n");
        return 0;
    }
    if (argc >= 5 && !strcmp(argv[1], "bench")) {
        const char* dir = argv[2]; int reps = atoi(argv[3]); const char* order = argv[4];
        int nk = argc - 5; Kern ks[8];
        for (int i = 0; i < nk && i < 8; i++) ks[i] = load_kernel(argv[5 + i]);
        // Data: C copies of each matrix (cold) + x + y.
        id<MTLBuffer> W[NS][128]; int Cn[NS], Dn[NS]; id<MTLBuffer> X[NS], Y[NS];
        for (int s = 0; s < NS; s++) {
            size_t wb = (size_t)SH[s].N * SH[s].K * 2;
            void* w = readfile(dir, "W", SH[s].name, "f16", wb);
            void* x = readfile(dir, "x", SH[s].name, "f32", SH[s].K * 4);
            Cn[s] = (int)((40ull * 1024 * 1024 + wb - 1) / wb); if (Cn[s] > 128) Cn[s] = 128;
            Dn[s] = Cn[s] < 4 ? 4 : Cn[s];
            for (int c = 0; c < Cn[s]; c++) W[s][c] = [dev newBufferWithBytes:w length:wb options:MTLResourceStorageModeShared];
            X[s] = [dev newBufferWithBytes:x length:SH[s].K * 4 options:MTLResourceStorageModeShared];
            Y[s] = [dev newBufferWithLength:SH[s].N * 4 options:MTLResourceStorageModeShared];
            free(w); free(x);
        }
        // one untimed pass of every kernel so first-use costs do not land in block 0
        for (int i = 0; i < nk; i++) for (int s = 0; s < NS; s++) {
            id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
            for (int d = 0; d < Dn[s]; d++) enc(en, &ks[i], W[s][d % Cn[s]], X[s], Y[s], SH[s].K, SH[s].N);
            [en endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }
        // v2 (10 Dec 18:50): keep the GPU busy for >= 1.5 s before block 0. Under v1 the first
        // block ran while the GPU clock was still ramping up (block 0 ~25% slower on small shapes).
        {
            NSDate* t0 = [NSDate date];
            while (-[t0 timeIntervalSinceNow] < 1.5) {
                id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
                for (int s = 0; s < NS; s++)
                    for (int d = 0; d < Dn[s]; d++) enc(en, &ks[0], W[s][d % Cn[s]], X[s], Y[s], SH[s].K, SH[s].N);
                [en endEncoding]; [cb commit]; [cb waitUntilCompleted];
            }
        }
        // v2: blocks are interleaved at command-buffer level. For every shape and every rep, one
        // command buffer per block runs back to back in ORDER, so a slow GPU moment (clock change,
        // WindowServer drawing) lands on neighbouring blocks alike. Median per block over reps.
        int ord[64], nb = 0;
        for (const char* o = order; *o && nb < 64; ) {
            int ki = (int)strtol(o, (char**)&o, 10); if (*o == ',') o++;
            if (ki < 0 || ki >= nk) { fprintf(stderr, "bad order\n"); return 2; }
            ord[nb++] = ki;
        }
        double* tc = calloc((size_t)nb * NS * reps, sizeof(double)); double* tw = calloc((size_t)nb * NS * reps, sizeof(double));
#define AT(arr, b, s, r) arr[((size_t)(b) * NS + (s)) * reps + (r)]
        for (int s = 0; s < NS; s++)
            for (int r = 0; r < reps; r++)
                for (int warm = 0; warm < 2; warm++)
                    for (int b = 0; b < nb; b++) {
                        id<MTLCommandBuffer> cb = [q commandBuffer]; id<MTLComputeCommandEncoder> en = [cb computeCommandEncoder];
                        for (int d = 0; d < Dn[s]; d++)
                            enc(en, &ks[ord[b]], W[s][warm ? 0 : d % Cn[s]], X[s], Y[s], SH[s].K, SH[s].N);
                        [en endEncoding]; [cb commit]; [cb waitUntilCompleted];
                        double us = (cb.GPUEndTime - cb.GPUStartTime) * 1e6 / Dn[s];
                        if (warm) AT(tw, b, s, r) = us; else AT(tc, b, s, r) = us;
                    }
        for (int b = 0; b < nb; b++) {
            printf("{\"block\":%d,\"kernel\":%d,\"shapes\":{", b, ord[b]);
            for (int s = 0; s < NS; s++) {
                double* c = &AT(tc, b, s, 0); double* w = &AT(tw, b, s, 0);
                qsort(c, reps, sizeof(double), cmpd); qsort(w, reps, sizeof(double), cmpd);
                double gb = (double)SH[s].N * SH[s].K * 2 / (c[reps / 2] * 1e-6) / 1e9;
                printf("%s\"%s\":{\"cold_us\":%.3f,\"warm_us\":%.3f,\"cold_min_us\":%.3f,\"GBps\":%.2f,\"D\":%d,\"C\":%d}",
                       s ? "," : "", SH[s].name, c[reps / 2], w[reps / 2], c[0], gb, Dn[s], Cn[s]);
            }
            printf("}}\n");
        }
        fflush(stdout);
        return 0;
    }
    fprintf(stderr, "usage: harness check KERNEL DATADIR OUTDIR | harness bench DATADIR REPS ORDER K0 [K1 ...]\n");
    return 2;
}}

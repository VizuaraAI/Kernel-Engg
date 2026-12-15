// engine.m - a small LLM inference engine for SmolLM-135M (Llama architecture) on the Apple GPU.
// Host side: Objective-C. GPU side: Metal source read from src/engine.metal and from one
// matvec kernel file (kernels/current.metal by default), both compiled at run time
// (no Xcode / `metal` compiler on this Mac).
//
// Build: clang -O2 -fobjc-arc -framework Metal -framework Foundation -framework CoreGraphics \
//          src/engine.m -o engine
// Run:   ./engine --prompt-ids 504,3575,282,4649,314 --n 64 --bench
//        ./engine --ref ref/ref.json --bench --reps 3 --json
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <mach/mach_time.h>

typedef struct { int dim, hid, nl, nh, nkv, hd, vocab, kvdim; float eps, theta; } Cfg;
typedef struct { size_t wq, wk, wv, wo, wg, wu, wd, ln1, ln2; } LayerOff;  // byte offsets

static Cfg C;
static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> pEmbed, pNorm, pRope, pAttn, pSilu, pAdd, pArgmax, pMV, pMVA, pMVG;
static int mvThreads = 64, mvRows = 64;                 // launch geometry, read from the kernel file
static id<MTLBuffer> wbuf, nbuf, invf, bx, bxn, bqkv, batt, btmp, bgu, blog, btok, kcache, vcache;
// Engine options (outer loop, engine-level ideas; see scout/IDEAS.jsonl):
//   gFuse: q|k|v and gate|up weights are adjacent in wbuf, so each group runs as ONE matvec
//          (N = 960 and N = 3072) instead of 3 and 2 dispatches (idea E4).
//   gConc: concurrent compute encoder with explicit barriers only where data flows, so the
//          independent q/k/v and gate/up matvecs may overlap (idea E3).
static int gFuse = 0, gConc = 0;
// Outer-loop round 2 (14 Dec 2026), judged end to end like E1/E4 were:
//   gAddF (E6, --fuse-add): o and down matvecs run as matvec_add, which folds the residual add
//         into the store (llama.cpp Metal MUL_MAT_ADD fusion) — 2 fewer dispatches per layer.
//   gGlu  (E7, --fuse-glu): gate+up+silu_mul run as ONE matvec_glu (llama.cpp OpenCL fused
//         gate/up GLU, decode GEMV path) — 2 fewer dispatches per layer.
//   gQKV  (E8, --fuse-qkv): q|k|v as one 960-row matvec (E4's qkv half, metalSPARSE) — 2 fewer.
static int gAddF = 0, gGlu = 0, gQKV = 0;
static size_t oQ, oK, oV, oG, oU;     // byte offsets of q, k, v in bqkv and gate, up in bgu
static LayerOff* LO;
static size_t embOff, normfOff;
static const int MAXPOS = 512;                          // must match MAXP in engine.metal
static size_t fp16_clipped = 0;
static int dry = 0;            // 1 = weights come from the fp16 cache; only compute offsets

static void die(const char* m) { fprintf(stderr, "error: %s\n", m); exit(1); }
static double now_s(void) {
    static mach_timebase_info_data_t tb;
    if (!tb.denom) mach_timebase_info(&tb);
    return (double)mach_absolute_time() * tb.numer / tb.denom * 1e-9;
}
static NSString* readText(NSString* path) {
    NSError* e = nil;
    NSString* s = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:&e];
    if (!s) { fprintf(stderr, "cannot read %s\n", path.UTF8String); exit(1); }
    return s;
}
static id readJSON(NSString* path) {
    NSData* d = [NSData dataWithContentsOfFile:path];
    if (!d) { fprintf(stderr, "cannot read %s\n", path.UTF8String); exit(1); }
    return [NSJSONSerialization JSONObjectWithData:d options:0 error:nil];
}

// ---------------------------------------------------------------- safetensors (parsed by hand)
// File layout: 8-byte little-endian header length, a JSON header, then the raw tensor bytes.
typedef struct { const uint8_t* data; NSDictionary* hdr; size_t size; const uint8_t* base; } ST;

static ST st_open(NSString* path) {
    int fd = open(path.UTF8String, O_RDONLY);
    if (fd < 0) die("cannot open model.safetensors");
    struct stat sb; fstat(fd, &sb);
    const uint8_t* m = mmap(NULL, sb.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (m == MAP_FAILED) die("mmap failed");
    uint64_t hl; memcpy(&hl, m, 8);
    NSData* hd = [NSData dataWithBytesNoCopy:(void*)(m + 8) length:hl freeWhenDone:NO];
    NSDictionary* h = [NSJSONSerialization JSONObjectWithData:hd options:0 error:nil];
    if (!h) die("bad safetensors header");
    ST s = { m + 8 + hl, h, (size_t)sb.st_size, m };
    return s;
}
static const uint8_t* st_get(ST* s, NSString* name, NSString** dtype, size_t* nel) {
    NSDictionary* t = s->hdr[name];
    if (!t) { fprintf(stderr, "missing tensor %s\n", name.UTF8String); exit(1); }
    *dtype = t[@"dtype"];
    size_t n = 1;
    for (NSNumber* d in t[@"shape"]) n *= d.unsignedLongLongValue;
    *nel = n;
    return s->data + [t[@"data_offsets"][0] unsignedLongLongValue];
}
static int st_kind(NSString* dt) {                     // 0 = F32, 1 = F16, 2 = BF16
    if ([dt isEqualToString:@"F32"]) return 0;
    if ([dt isEqualToString:@"F16"]) return 1;
    if ([dt isEqualToString:@"BF16"]) return 2;
    die("unsupported dtype"); return -1;
}
static inline float st_elem(const uint8_t* p, int kind, size_t i) {
    if (kind == 0) return ((const float*)p)[i];
    if (kind == 1) return (float)((const __fp16*)p)[i];
    uint32_t b = (uint32_t)((const uint16_t*)p)[i] << 16; float f; memcpy(&f, &b, 4); return f;
}
// Convert one tensor to fp16 into wbuf at byte offset *off; returns the offset used.
static size_t st_load_half(ST* s, NSString* name, size_t expect, size_t* off) {
    NSString* dt; size_t n;
    const uint8_t* p = st_get(s, name, &dt, &n);
    if (n != expect) { fprintf(stderr, "%s: %zu elements, expected %zu\n", name.UTF8String, n, expect); exit(1); }
    if (dry) { size_t at = *off; *off += (n * 2 + 255) & ~(size_t)255; return at; }
    __fp16* dst = (__fp16*)((uint8_t*)wbuf.contents + *off);
    int kind = st_kind(dt);
    for (size_t i = 0; i < n; i++) {
        float f = st_elem(p, kind, i);
        if (fabsf(f) > 65504.0f) { f = copysignf(65504.0f, f); fp16_clipped++; }
        dst[i] = (__fp16)f;
    }
    size_t at = *off;
    *off += (n * 2 + 255) & ~(size_t)255;                // keep every matrix 256-byte aligned
    return at;
}
static size_t st_load_float(ST* s, NSString* name, size_t expect, size_t* off) {
    NSString* dt; size_t n;
    const uint8_t* p = st_get(s, name, &dt, &n);
    if (n != expect) die("norm size mismatch");
    if (dry) { size_t at = *off; *off += (n * 4 + 255) & ~(size_t)255; return at; }
    float* dst = (float*)((uint8_t*)nbuf.contents + *off);
    int kind = st_kind(dt);
    for (size_t i = 0; i < n; i++) dst[i] = st_elem(p, kind, i);
    size_t at = *off;
    *off += (n * 4 + 255) & ~(size_t)255;
    return at;
}

// ---------------------------------------------------------------- setup
static id<MTLComputePipelineState> mkpipe(id<MTLLibrary> lib, NSString* name) {
    NSError* e = nil;
    id<MTLFunction> f = [lib newFunctionWithName:name];
    if (!f) { fprintf(stderr, "no kernel %s\n", name.UTF8String); exit(1); }
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:f error:&e];
    if (!p) { fprintf(stderr, "pipeline %s: %s\n", name.UTF8String, e.description.UTF8String); exit(1); }
    return p;
}
static id<MTLLibrary> compile(NSString* src, NSString* what) {
    NSError* e = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&e];
    if (!lib) { fprintf(stderr, "compile %s failed:\n%s\n", what.UTF8String, e.description.UTF8String); exit(1); }
    return lib;
}
static id<MTLBuffer> fbuf(size_t nfloat) {
    return [dev newBufferWithLength:nfloat * 4 options:MTLResourceStorageModeShared];
}

static void setup(NSString* root, NSString* modelDir, NSString* kernelPath) {
    dev = MTLCreateSystemDefaultDevice();
    if (!dev) die("no Metal device (is CoreGraphics linked?)");
    queue = [dev newCommandQueue];

    NSDictionary* cj = readJSON([modelDir stringByAppendingPathComponent:@"config.json"]);
    C.dim = [cj[@"hidden_size"] intValue]; C.hid = [cj[@"intermediate_size"] intValue];
    C.nl = [cj[@"num_hidden_layers"] intValue]; C.nh = [cj[@"num_attention_heads"] intValue];
    C.nkv = [cj[@"num_key_value_heads"] intValue]; C.vocab = [cj[@"vocab_size"] intValue];
    C.eps = [cj[@"rms_norm_eps"] floatValue]; C.theta = [cj[@"rope_theta"] floatValue];
    C.hd = C.dim / C.nh; C.kvdim = C.nkv * C.hd;
    if (C.hd != 64) die("engine.metal assumes head_dim 64");
    if (![cj[@"tie_word_embeddings"] boolValue]) die("engine assumes a tied LM head");

    // Shaders: engine kernels + the matvec kernel under test, compiled separately.
    id<MTLLibrary> lib = compile(readText([root stringByAppendingPathComponent:@"src/engine.metal"]), @"engine.metal");
    NSString* ksrc = readText(kernelPath);
    id<MTLLibrary> klib = compile(ksrc, kernelPath);
    NSRange r = [ksrc rangeOfString:@"// MV threads="];
    if (r.location == NSNotFound) die("kernel file lacks a '// MV threads=T rows=R' line");
    if (sscanf(ksrc.UTF8String + r.location, "// MV threads=%d rows=%d", &mvThreads, &mvRows) != 2) die("bad MV line");
    pEmbed = mkpipe(lib, @"embed"); pNorm = mkpipe(lib, @"rmsnorm"); pRope = mkpipe(lib, @"rope_store");
    pAttn = mkpipe(lib, @"attn"); pSilu = mkpipe(lib, @"silu_mul"); pAdd = mkpipe(lib, @"add_inplace");
    pArgmax = mkpipe(lib, @"argmax"); pMV = mkpipe(klib, @"matvec");
    pMVA = mkpipe(lib, @"matvec_add"); pMVG = mkpipe(lib, @"matvec_glu");
    if ((NSUInteger)mvThreads > pMV.maxTotalThreadsPerThreadgroup) die("matvec threads exceed pipeline limit");

    // Weights: one fp16 buffer for all matrices, one fp32 buffer for the norm weights.
    ST st = st_open([modelDir stringByAppendingPathComponent:@"model.safetensors"]);
    size_t D = C.dim, H = C.hid, KV = C.kvdim;
    size_t per = D * D * 2 + KV * D * 2 + 3 * H * D;
    size_t wbytes = ((size_t)C.vocab * D + C.nl * per) * 2 + 256 * (8 * C.nl + 2);
    size_t nbytes = (2 * C.nl + 1) * (D * 4 + 256);
    // fp16 cache: the first run converts the safetensors weights and writes model/weights_f16.cache;
    // later runs map that file straight into GPU-visible buffers (no copy, half the bytes to read).
    const size_t PG = 16384;
    size_t wpg = (wbytes + PG - 1) / PG * PG, npg = (nbytes + PG - 1) / PG * PG;
    NSString* cachePath = [modelDir stringByAppendingPathComponent:@"weights_f16.cache"];
    struct stat cs, ss;
    int fd = open(cachePath.UTF8String, O_RDONLY);
    stat([modelDir stringByAppendingPathComponent:@"model.safetensors"].UTF8String, &ss);
    if (fd >= 0 && fstat(fd, &cs) == 0 && (size_t)cs.st_size == wpg + npg && cs.st_mtime >= ss.st_mtime) {
        void* wm = mmap(NULL, wpg, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
        void* nm = mmap(NULL, npg, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, wpg);
        if (wm == MAP_FAILED || nm == MAP_FAILED) die("cache mmap failed");
        wbuf = [dev newBufferWithBytesNoCopy:wm length:wpg options:MTLResourceStorageModeShared deallocator:nil];
        nbuf = [dev newBufferWithBytesNoCopy:nm length:npg options:MTLResourceStorageModeShared deallocator:nil];
        dry = 1;
    } else {
        wbuf = [dev newBufferWithLength:wpg options:MTLResourceStorageModeShared];
        nbuf = [dev newBufferWithLength:npg options:MTLResourceStorageModeShared];
    }
    if (fd >= 0) close(fd);
    LO = calloc(C.nl, sizeof(LayerOff));
    size_t wo = 0, no = 0;
    embOff = st_load_half(&st, @"model.embed_tokens.weight", (size_t)C.vocab * D, &wo);
    for (int l = 0; l < C.nl; l++) {
        NSString* pfx = [NSString stringWithFormat:@"model.layers.%d.", l];
#define T(s) [pfx stringByAppendingString:@s]
        LO[l].wq = st_load_half(&st, T("self_attn.q_proj.weight"), D * D, &wo);
        LO[l].wk = st_load_half(&st, T("self_attn.k_proj.weight"), KV * D, &wo);
        LO[l].wv = st_load_half(&st, T("self_attn.v_proj.weight"), KV * D, &wo);
        LO[l].wo = st_load_half(&st, T("self_attn.o_proj.weight"), D * D, &wo);
        LO[l].wg = st_load_half(&st, T("mlp.gate_proj.weight"), H * D, &wo);
        LO[l].wu = st_load_half(&st, T("mlp.up_proj.weight"), H * D, &wo);
        LO[l].wd = st_load_half(&st, T("mlp.down_proj.weight"), D * H, &wo);
        LO[l].ln1 = st_load_float(&st, T("input_layernorm.weight"), D, &no);
        LO[l].ln2 = st_load_float(&st, T("post_attention_layernorm.weight"), D, &no);
#undef T
    }
    normfOff = st_load_float(&st, @"model.norm.weight", D, &no);
    if (!dry) {                                          // write the cache for next time
        FILE* f = fopen(cachePath.UTF8String, "wb");
        if (f) { fwrite(wbuf.contents, 1, wpg, f); fwrite(nbuf.contents, 1, npg, f); fclose(f); }
    }
    munmap((void*)st.base, st.size);

    // RoPE inverse frequencies, computed like transformers: 1 / theta^(2j/hd) in float32.
    invf = fbuf(C.hd / 2);
    float* fi = invf.contents;
    for (int j = 0; j < C.hd / 2; j++) fi[j] = (float)(1.0 / pow((double)C.theta, (double)(2 * j) / C.hd));

    bx = fbuf(D); bxn = fbuf(D); bqkv = fbuf(D + 2 * KV); batt = fbuf(D);
    btmp = fbuf(D); bgu = fbuf(2 * H); blog = fbuf(C.vocab);
    oQ = 0; oK = D * 4; oV = (D + KV) * 4; oG = 0; oU = H * 4;
    for (int l = 0; l < C.nl; l++)       // fusion needs the weights back to back (they are: sizes are 256-aligned)
        if (LO[l].wk != LO[l].wq + D * D * 2 || LO[l].wv != LO[l].wk + KV * D * 2 || LO[l].wu != LO[l].wg + H * D * 2)
            die("q/k/v or gate/up weights not contiguous; cannot fuse");
    btok = [dev newBufferWithLength:4 * (MAXPOS + 1) options:MTLResourceStorageModeShared];
    kcache = fbuf((size_t)C.nl * MAXPOS * KV); vcache = fbuf((size_t)C.nl * MAXPOS * KV);
}

// ---------------------------------------------------------------- one forward step
static void bar(id<MTLComputeCommandEncoder> en) {   // data dependency (no-op on a serial encoder)
    if (gConc) [en memoryBarrierWithScope:MTLBarrierScopeBuffers];
}
static void enc_mv(id<MTLComputeCommandEncoder> en, size_t woff, id<MTLBuffer> x, id<MTLBuffer> y, size_t yoff, uint32_t K, uint32_t N) {
    [en setComputePipelineState:pMV];
    [en setBuffer:wbuf offset:woff atIndex:0];
    [en setBuffer:x offset:0 atIndex:1];
    [en setBuffer:y offset:yoff atIndex:2];
    [en setBytes:&K length:4 atIndex:3];
    [en setBytes:&N length:4 atIndex:4];
    [en dispatchThreadgroups:MTLSizeMake((N + mvRows - 1) / mvRows, 1, 1) threadsPerThreadgroup:MTLSizeMake(mvThreads, 1, 1)];
}
// Fused kernels (E6/E7) keep k03's launch geometry: 128 threads, 4 rows per threadgroup.
static void enc_mv_fused(id<MTLComputeCommandEncoder> en, id<MTLComputePipelineState> p, size_t woff, id<MTLBuffer> x, id<MTLBuffer> y, size_t yoff, uint32_t K, uint32_t N) {
    [en setComputePipelineState:p];
    [en setBuffer:wbuf offset:woff atIndex:0];
    [en setBuffer:x offset:0 atIndex:1];
    [en setBuffer:y offset:yoff atIndex:2];
    [en setBytes:&K length:4 atIndex:3];
    [en setBytes:&N length:4 atIndex:4];
    [en dispatchThreadgroups:MTLSizeMake((N + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}
static void enc_norm(id<MTLComputeCommandEncoder> en, size_t noff) {
    uint32_t d = C.dim;
    [en setComputePipelineState:pNorm];
    [en setBuffer:bx offset:0 atIndex:0]; [en setBuffer:nbuf offset:noff atIndex:1];
    [en setBuffer:bxn offset:0 atIndex:2]; [en setBytes:&d length:4 atIndex:3];
    [en setBytes:&C.eps length:4 atIndex:4];
    [en dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}
static void enc_ew(id<MTLComputeCommandEncoder> en, id<MTLComputePipelineState> p, id<MTLBuffer> a, size_t ao, id<MTLBuffer> b, size_t bo, uint32_t n) {
    [en setComputePipelineState:p];
    [en setBuffer:a offset:ao atIndex:0]; [en setBuffer:b offset:bo atIndex:1]; [en setBytes:&n length:4 atIndex:2];
    [en dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}

// Encodes the forward pass for the token at tok[pos]; if head, writes argmax into tok[pos+1].
static void encode_step(id<MTLCommandBuffer> cb, int pos, int head) {
    // serial encoder: each dispatch sees the previous one. Concurrent (gConc): only bar() orders them.
    id<MTLComputeCommandEncoder> en = gConc ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                                            : [cb computeCommandEncoder];
    uint32_t D = C.dim, H = C.hid, KV = C.kvdim;
    size_t layerKV = (size_t)MAXPOS * KV * 4;
    uint32_t ep[2] = { (uint32_t)pos, D };
    [en setComputePipelineState:pEmbed];
    [en setBuffer:wbuf offset:embOff atIndex:0]; [en setBuffer:btok offset:0 atIndex:1];
    [en setBuffer:bx offset:0 atIndex:2]; [en setBytes:ep length:8 atIndex:3];
    [en dispatchThreads:MTLSizeMake(D, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    for (int l = 0; l < C.nl; l++) {
        bar(en); enc_norm(en, LO[l].ln1); bar(en);
        if (gFuse || gQKV) enc_mv(en, LO[l].wq, bxn, bqkv, oQ, D, D + 2 * KV); // q|k|v in one matvec (E4/E8)
        else {
            enc_mv(en, LO[l].wq, bxn, bqkv, oQ, D, D);
            enc_mv(en, LO[l].wk, bxn, bqkv, oK, D, KV);
            enc_mv(en, LO[l].wv, bxn, bqkv, oV, D, KV);
        }
        bar(en);
        uint32_t rp[4] = { (uint32_t)pos, (uint32_t)C.nh, (uint32_t)C.nkv, KV };
        [en setComputePipelineState:pRope];
        [en setBuffer:bqkv offset:oQ atIndex:0]; [en setBuffer:bqkv offset:oK atIndex:1]; [en setBuffer:bqkv offset:oV atIndex:2];
        [en setBuffer:kcache offset:l * layerKV atIndex:3]; [en setBuffer:vcache offset:l * layerKV atIndex:4];
        [en setBuffer:invf offset:0 atIndex:5]; [en setBytes:rp length:16 atIndex:6];
        [en dispatchThreads:MTLSizeMake((C.nh + C.nkv) * C.hd / 2, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        bar(en);
        uint32_t ap[4] = { (uint32_t)pos + 1, KV, (uint32_t)(C.nh / C.nkv), 0 };
        [en setComputePipelineState:pAttn];
        [en setBuffer:bqkv offset:oQ atIndex:0]; [en setBuffer:kcache offset:l * layerKV atIndex:1];
        [en setBuffer:vcache offset:l * layerKV atIndex:2]; [en setBuffer:batt offset:0 atIndex:3];
        [en setBytes:ap length:16 atIndex:4];
        [en dispatchThreadgroups:MTLSizeMake(C.nh, 1, 1) threadsPerThreadgroup:MTLSizeMake(C.hd, 1, 1)];
        bar(en);
        if (gAddF) { enc_mv_fused(en, pMVA, LO[l].wo, batt, bx, 0, D, D); }   // E6: bx += Wo.att
        else {
            enc_mv(en, LO[l].wo, batt, btmp, 0, D, D);
            bar(en); enc_ew(en, pAdd, bx, 0, btmp, 0, D);
        }
        bar(en); enc_norm(en, LO[l].ln2); bar(en);
        if (gGlu) enc_mv_fused(en, pMVG, LO[l].wg, bxn, bgu, oG, D, H);   // E7: g = silu(Wg.x)*(Wu.x)
        else if (gFuse) enc_mv(en, LO[l].wg, bxn, bgu, oG, D, 2 * H);     // gate|up in one matvec
        else {
            enc_mv(en, LO[l].wg, bxn, bgu, oG, D, H);
            enc_mv(en, LO[l].wu, bxn, bgu, oU, D, H);
        }
        if (!gGlu) { bar(en); enc_ew(en, pSilu, bgu, oG, bgu, oU, H); }
        bar(en);
        if (gAddF) { enc_mv_fused(en, pMVA, LO[l].wd, bgu, bx, 0, H, D); }    // E6: bx += Wd.g
        else {
            enc_mv(en, LO[l].wd, bgu, btmp, 0, H, D);                     // reads g (offset 0 of bgu)
            bar(en); enc_ew(en, pAdd, bx, 0, btmp, 0, D);
        }
    }
    if (head) {
        bar(en); enc_norm(en, normfOff);
        bar(en); enc_mv(en, embOff, bxn, blog, 0, D, C.vocab);       // tied LM head: logits = E . h
        bar(en);
        uint32_t gp[2] = { (uint32_t)C.vocab, (uint32_t)pos + 1 };
        [en setComputePipelineState:pArgmax];
        [en setBuffer:blog offset:0 atIndex:0]; [en setBuffer:btok offset:0 atIndex:1]; [en setBytes:gp length:8 atIndex:2];
        [en dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
    }
    [en endEncoding];
}

// ---------------------------------------------------------------- generation
typedef struct { double tps_wall, tps_gpu, prefill_s; float max_dlogit; } RunStats;

// Greedy generation of n tokens after prompt ids[0..P). Decode = the n-1 steps after the
// prefill (the same count the PyTorch reference times).
//   sync=1 (streaming): the CPU waits for every token before it encodes the next step.
//   sync=2 (lookahead, idea E1/E2): step t+1 is encoded and committed before the CPU waits for
//          token t, so the GPU never idles while the CPU encodes; the CPU still sees every token,
//          one step later. The next token id never leaves the GPU (argmax -> embed), so this is exact.
//   sync=0 (queued): all steps are committed, the CPU waits once at the end.
static RunStats generate(const int* ids, int P, int n, int* out, int sync, const float* refLogits, int nref) {
    RunStats rs = { 0, 0, 0, 0 };
    if (P + n > MAXPOS) die("sequence too long");
    int* tok = btok.contents;
    memcpy(tok, ids, P * sizeof(int));
    double t0 = now_s();
    id<MTLCommandBuffer> cb = nil;
    for (int pos = 0; pos < P; pos++) {                  // simple prefill: one token per pass
        cb = [queue commandBuffer];
        encode_step(cb, pos, pos == P - 1);
        [cb commit];
    }
    [cb waitUntilCompleted];
    rs.prefill_s = now_s() - t0;
    int ndone = 1;                                       // logits of generated token 0 are in blog
    if (refLogits && nref > 0) {
        const float* lg = blog.contents;
        for (int i = 0; i < C.vocab; i++) rs.max_dlogit = fmaxf(rs.max_dlogit, fabsf(lg[i] - refLogits[i]));
    }
    NSMutableArray* cbs = [NSMutableArray array];
    double t1 = now_s(), gpu = 0;
    id<MTLCommandBuffer> prev = nil;
    for (int pos = P; pos < P + n - 1; pos++) {
        cb = [queue commandBuffer];
        encode_step(cb, pos, 1);
        [cb commit];
        int checking = refLogits && ndone < nref;
        if (sync == 2 && !checking) {
            if (prev) { [prev waitUntilCompleted]; volatile int t = tok[pos]; (void)t; }
        } else if (sync || checking) {
            [cb waitUntilCompleted];
            volatile int t = tok[pos + 1]; (void)t;       // the CPU sees each token as it is made
            if (refLogits && ndone < nref) {
                const float* lg = blog.contents; const float* rl = refLogits + (size_t)ndone * C.vocab;
                for (int i = 0; i < C.vocab; i++) rs.max_dlogit = fmaxf(rs.max_dlogit, fabsf(lg[i] - rl[i]));
            }
        }
        ndone++;
        [cbs addObject:cb];
        prev = cb;
    }
    [cb waitUntilCompleted];
    double wall = now_s() - t1;
    for (id<MTLCommandBuffer> c in cbs) gpu += c.GPUEndTime - c.GPUStartTime;
    rs.tps_wall = (n - 1) / wall;
    rs.tps_gpu = (n - 1) / gpu;
    for (int i = 0; i < n; i++) out[i] = tok[P + i];
    return rs;
}

// Fusion flags recognised both on the command line and in kernels/ENGINE_FLAGS (the file holds
// the PROMOTED default configuration, like kernels/CURRENT_NAME holds the promoted kernel;
// explicit command-line flags are parsed after the file, so they win).
static int parse_fuse_flag(const char* a) {
    if (!strcmp(a, "--fuse")) gFuse = 1;
    else if (!strcmp(a, "--no-fuse")) gFuse = 0;
    else if (!strcmp(a, "--fuse-add")) gAddF = 1;
    else if (!strcmp(a, "--no-fuse-add")) gAddF = 0;
    else if (!strcmp(a, "--fuse-glu")) gGlu = 1;
    else if (!strcmp(a, "--no-fuse-glu")) gGlu = 0;
    else if (!strcmp(a, "--fuse-qkv")) gQKV = 1;
    else if (!strcmp(a, "--no-fuse-qkv")) gQKV = 0;
    else return 0;
    return 1;
}

static int parse_ids(const char* s, int* ids, int max) {
    int n = 0; char* end;
    while (*s && n < max) { ids[n++] = (int)strtol(s, &end, 10); s = (*end == ',') ? end + 1 : end; if (end == s && *s) break; }
    return n;
}
static int cmp_d(const void* a, const void* b) { double x = *(double*)a, y = *(double*)b; return (x > y) - (x < y); }

int main(int argc, char** argv) { @autoreleasepool {
    NSString* exe = [[NSString stringWithUTF8String:argv[0]] stringByResolvingSymlinksInPath];
    NSString* root = [exe stringByDeletingLastPathComponent];
    if (![[NSFileManager defaultManager] fileExistsAtPath:[root stringByAppendingPathComponent:@"src/engine.metal"]])
        root = [[NSFileManager defaultManager] currentDirectoryPath];
    NSString* modelDir = [root stringByAppendingPathComponent:@"model"];
    NSString* kernel = [root stringByAppendingPathComponent:@"kernels/current.metal"];
    NSString* refPath = nil; const char* idsArg = NULL;
    int n = 64, bench = 0, reps = 1, sync = 2, json = 0, quiet = 0;   // default: lookahead (promoted, idea E1)
    NSString* flagFile = [root stringByAppendingPathComponent:@"kernels/ENGINE_FLAGS"];
    NSString* ff = [NSString stringWithContentsOfFile:flagFile encoding:NSUTF8StringEncoding error:nil];
    if (ff) for (NSString* w in [ff componentsSeparatedByCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]]) {
        if (w.length && !parse_fuse_flag(w.UTF8String)) { fprintf(stderr, "bad flag '%s' in kernels/ENGINE_FLAGS\n", w.UTF8String); return 2; }
    }
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--prompt-ids") && i + 1 < argc) idsArg = argv[++i];
        else if (!strcmp(argv[i], "--n") && i + 1 < argc) n = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--kernel") && i + 1 < argc) kernel = @(argv[++i]);
        else if (!strcmp(argv[i], "--model") && i + 1 < argc) modelDir = @(argv[++i]);
        else if (!strcmp(argv[i], "--ref") && i + 1 < argc) refPath = @(argv[++i]);
        else if (!strcmp(argv[i], "--reps") && i + 1 < argc) reps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--bench")) bench = 1;
        else if (!strcmp(argv[i], "--nosync")) sync = 0;
        else if (!strcmp(argv[i], "--lookahead")) sync = 2;
        else if (!strcmp(argv[i], "--sync")) sync = 1;
        else if (parse_fuse_flag(argv[i])) { }
        else if (!strcmp(argv[i], "--concurrent")) gConc = 1;
        else if (!strcmp(argv[i], "--serial")) gConc = 0;
        else if (!strcmp(argv[i], "--json")) { json = 1; quiet = 1; }
        else { fprintf(stderr, "usage: engine [--prompt-ids a,b,c | --ref ref.json] [--n 64] [--bench] [--reps R]\n"
                               "              [--kernel kernels/x.metal] [--model dir] [--json]\n"
                               "              [--sync | --lookahead | --nosync] [--fuse | --no-fuse] [--concurrent | --serial]\n"
                               "              [--fuse-add | --no-fuse-add] [--fuse-glu | --no-fuse-glu] [--fuse-qkv | --no-fuse-qkv]\n"); return 2; }
    }
    double tl = now_s();
    setup(root, modelDir, kernel);
    double load_s = now_s() - tl;
    if (!quiet) fprintf(stderr, "device %s | %d layers, dim %d | matvec %s (threads=%d rows=%d) | load %.2fs%s\n",
                        dev.name.UTF8String, C.nl, C.dim, kernel.lastPathComponent.UTF8String, mvThreads, mvRows, load_s,
                        fp16_clipped ? " | WARNING: fp16 clipping" : "");

    // Prompts: one from the command line, or all from the reference file.
    NSMutableArray* prompts = [NSMutableArray array]; NSMutableArray* refs = [NSMutableArray array];
    if (refPath) {
        NSDictionary* rj = readJSON(refPath);
        for (NSDictionary* p in rj[@"prompts"]) { [prompts addObject:p[@"prompt_ids"]]; [refs addObject:p[@"gen_ids"]]; }
        n = [rj[@"n_new"] intValue];
    } else if (idsArg) {
        int tmp[MAXPOS]; int P = parse_ids(idsArg, tmp, MAXPOS);
        NSMutableArray* a = [NSMutableArray array];
        for (int i = 0; i < P; i++) [a addObject:@(tmp[i])];
        [prompts addObject:a];
    } else die("give --prompt-ids or --ref");

    int NP = (int)prompts.count;
    int* out = calloc(n, sizeof(int));
    // Warm-up: one untimed short run so pipelines and buffers are resident.
    { int w[1] = { [prompts[0][0] intValue] }; RunStats r = generate(w, 1, 8, out, sync, NULL, 0); (void)r; }

    double* tpsRuns = calloc(reps, sizeof(double)); double* gpuRuns = calloc(reps, sizeof(double));
    int match = 0, total = 0, exact = 1; float maxdl = 0;
    NSMutableArray* firstDiff = [NSMutableArray array];
    for (int r = 0; r < reps; r++) {
        double sw = 0, sg = 0;
        for (int p = 0; p < NP; p++) {
            NSArray* pa = prompts[p]; int P = (int)pa.count; int ids[MAXPOS];
            for (int i = 0; i < P; i++) ids[i] = [pa[i] intValue];
            float* rl = NULL; int nref = 0;
            if (refPath && r == 0) {          // reference logits for the first steps (ref/logits_p{p}.bin)
                NSString* lp = [[refPath stringByDeletingLastPathComponent] stringByAppendingPathComponent:
                                [NSString stringWithFormat:@"logits_p%d.bin", p]];
                NSData* d = [NSData dataWithContentsOfFile:lp];
                if (d) { rl = (float*)d.bytes; nref = (int)(d.length / 4 / C.vocab); }
                RunStats rs = generate(ids, P, n, out, sync, rl, nref);
                maxdl = fmaxf(maxdl, rs.max_dlogit);
                sw += 1.0 / rs.tps_wall; sg += 1.0 / rs.tps_gpu;
            } else {
                RunStats rs = generate(ids, P, n, out, sync, NULL, 0);
                sw += 1.0 / rs.tps_wall; sg += 1.0 / rs.tps_gpu;
            }
            if (r == 0) {
                if (refPath) {
                    NSArray* g = refs[p]; int fd = -1;
                    for (int i = 0; i < n; i++) { if (out[i] == [g[i] intValue]) match++; else if (fd < 0) fd = i; }
                    total += n; if (fd >= 0) exact = 0;
                    [firstDiff addObject:@(fd)];
                }
                if (!quiet) {
                    printf("prompt %d tokens:", p);
                    for (int i = 0; i < n; i++) printf(" %d", out[i]);
                    printf("\n");
                }
            }
        }
        tpsRuns[r] = NP / sw; gpuRuns[r] = NP / sg;  // harmonic mean over prompts = total tokens / total time
    }
    qsort(tpsRuns, reps, sizeof(double), cmp_d); qsort(gpuRuns, reps, sizeof(double), cmp_d);
    double tps = tpsRuns[reps / 2], tpsg = gpuRuns[reps / 2];
    if (json) {
        printf("{\"kernel\":\"%s\",\"exact\":%s,\"match\":%d,\"total\":%d,\"first_diff\":%s,\"max_dlogit\":%.6g,"
               "\"tps_wall\":%.3f,\"tps_gpu\":%.3f,\"sync\":%d,\"fuse\":%d,\"concurrent\":%d,"
               "\"fuse_add\":%d,\"fuse_glu\":%d,\"fuse_qkv\":%d,\"reps\":%d,\"load_s\":%.3f}\n",
               kernel.UTF8String, (refPath && exact) ? "true" : "false", match, total,
               [[NSString alloc] initWithData:[NSJSONSerialization dataWithJSONObject:firstDiff options:0 error:nil] encoding:NSUTF8StringEncoding].UTF8String,
               maxdl, tps, tpsg, sync, gFuse, gConc, gAddF, gGlu, gQKV, reps, load_s);
    } else {
        if (refPath) printf("reference match: %d/%d tokens%s | max |logit diff| first steps %.4g\n",
                            match, total, exact ? " (exact)" : "", maxdl);
        if (bench) printf("decode: %.2f tokens/s wall (%s), %.2f tokens/s GPU-busy, median of %d\n",
                          tps, sync == 1 ? "CPU waits each token" : sync == 2 ? "one-token lookahead" : "queued", tpsg, reps);
    }
    return 0;
}}

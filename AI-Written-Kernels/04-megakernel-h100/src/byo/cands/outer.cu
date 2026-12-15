// byo_kernel.cu : bring your own megakernel.
//
// One CUDA kernel that writes one token of a Llama-shaped or Qwen2-shaped model: every layer, the cache
// update and the final scores, in a single launch. It is compiled once per model, with that model's sizes
// written in as constants (-DCFG_H=576 -DCFG_I=1536 ...), so each model gets a kernel of its own.
//
// One layer is five jobs, with a grid barrier after each (blocks = one per SM, they never leave):
//   1  rescale x, then the query, key and value rows          reads all of x
//   2  attention, one head per block                          reads q, k, v and the cache
//   3  output rows, added back into x                         reads all attention outputs
//   4  rescale x, then gate and up rows, squashed together    reads all of x
//   5  down rows, added back into x                           reads all of the MLP's middle vector
// The rescale (RMSNorm) needs the sum of squares of all of x. Every block already loads all of x into
// its shared memory to multiply by it, so each block adds up the squares itself: no extra barrier.
//
// Weights are bf16 and are packed by byo.py in the exact order this kernel reads them. Activations are
// float32. Sizes must be multiples of 8 so that every thread can read 8 weights (16 bytes) at a time.
//
// CFG_OPT switches three improvements on, so that each can be timed alone (the climb in the book):
//   1  attention in three rounds of memory reads instead of one read after another
//   2  several warps share one row when a block has few rows, so a row is read in one round
//   4  block-wide sums in two steps instead of every thread adding 32 numbers
//   8  attention where the warps do not meet until the end
//  16  gate and up rows dealt out to warps one by one, so that the warps have equal work
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#ifdef CFG_RELACQ
#if CFG_RELACQ
#include <cuda/atomic>
#endif
#endif
#ifdef CFG_DSMEM
#if CFG_DSMEM
#include <cooperative_groups.h>
#endif
#endif

// The sizes arrive as CFG_* on the compiler's command line; short names are defined only after the CUDA
// headers have been read, because those headers use names such as T themselves.
#define H CFG_H
#define I CFG_I
#define NH CFG_NH
#define NKV CFG_NKV
#define HD CFG_HD
#define NL CFG_NL
#define V CFG_V
#define CAP CFG_CAP
#define G CFG_G                // blocks in the grid (132 = one per SM on an H100)
#define T CFG_T                // threads per block
#define EPS CFG_EPS
#define ATT_SCALE CFG_ATT_SCALE
#ifndef CFG_OPT
#define CFG_OPT 31
#endif
#ifndef CFG_UNROLL
#define CFG_UNROLL 1
#endif
#ifndef CFG_DOT
#define CFG_DOT 1
#endif
#ifndef CFG_SKIP
#define CFG_SKIP 0     // profiling only: 1 = no row products, 2 = no attention (answers are then wrong)
#endif

// ---- outer-loop switches (14 Dec 2026). Everything off = byte-for-byte the inner-loop champion. ----------
#ifndef CFG_PDL
#define CFG_PDL 0      // programmatic dependent launch: the next token's launch overlaps this one's tail.
                       // 1 = launch with programmatic stream serialization + griddepcontrol.wait at the top;
                       // 2 = also prefetch this launch's read-only first inputs into L2 before the wait, and
                       //     trigger the next launch after the last layer barrier (lm head overlaps it).
                       // Sources: NVIDIA PDL (CUDA programming guide; PTX griddepcontrol), Together AI
                       // "Road to Together Compiler" (Nov 2026), LMSYS Muse Spark megakernel (Nov 2026).
#endif
#ifndef CFG_PF
#define CFG_PF 0       // 1 = prefetch each job's weight rows into L2 while the previous job/barrier runs
                       // (idle attention-phase blocks fetch the MLP's rows). Sources: Hazy Research
                       // "No Bubbles" (May 2025) weight streaming; LMSYS Muse Spark L2 weight prefetch.
#endif
#ifndef CFG_RELACQ
#define CFG_RELACQ 0   // 1 = the grid barrier arrives with a release atomic and polls with acquire loads
                       // instead of two full __threadfence()s. Sources: LMSYS Muse Spark sync costs;
                       // CUDA/PTX memory consistency model (libcu++ cuda::atomic_ref).
#endif
#ifndef CFG_DSMEM
#define CFG_DSMEM 0    // 1 = short conversations run attention on a cluster PAIR per head: each block walks
                       // half the saved tokens, and the halves are put on one scale through distributed
                       // shared memory (cluster.map_shared_rank + cluster.sync) - no global memory, no extra
                       // grid barrier. Launched in clusters of 2 (G stays 132, 66 clusters). Sources: LMSYS
                       // Muse Spark cluster/DSMEM reductions (2026-11-11); Hazy "No Bubbles" attention +
                       // attention-reduction instruction split (2025-05-27); CUDA C++ guide, thread-block
                       // clusters (sm_90).
#endif
// how many blocks job 2 keeps busy in a short conversation
#if CFG_DSMEM
#define ATT_BLOCKS (2 * NH)
#else
#define ATT_BLOCKS NH
#endif

#define NW (T / 32)
#define KVD (NKV * HD)
#define R_QKV (H + 2 * KVD)
#define GROUP (NH / NKV)
#define NS (T / HD)
#define MAX2(a, b) ((a) > (b) ? (a) : (b))
#define PW 68                  // one block's part of an attention result: 64 values, its largest score, its sum, 2 spare
#define MAXV MAX2(MAX2(H, I), G * PW)

static const size_t OFF_QKV = 0;
static const size_t OFF_O = (size_t)R_QKV * H;
static const size_t OFF_GU = OFF_O + (size_t)H * H;
static const size_t OFF_D = OFF_GU + (size_t)2 * I * H;
static const size_t LAYER_SZ = OFF_D + (size_t)H * I;

// How many warps should share one row in a job? Chosen when the kernel is compiled, from the model's sizes,
// to need the fewest rounds of memory reads. A block with many rows gives each row one warp.
constexpr int cdiv(int a, int b) { return (a + b - 1) / b; }
constexpr int pick_wpr(int rows_total, int ncols, bool pairs) {
    if (!(CFG_OPT & 2)) return 1;
    const int units = ncols / 8, rows_blk = cdiv(rows_total, G) + (pairs ? 1 : 0);
    // Sharing means the warps must meet after every round, which costs time. It pays only when a block has
    // so few rows that all of them fit in one round. Otherwise every warp takes whole rows and runs freely.
    int best = 1;
    for (int w = 1; w <= cdiv(units, 32); ++w) if (rows_blk * w <= NW) best = w;
    return best;
}
static constexpr int WPR_QKV = pick_wpr(R_QKV, H, false);
static constexpr int WPR_O = pick_wpr(H, H, false);
static constexpr int WPR_GU = pick_wpr(2 * I, H, true);
static constexpr int WPR_D = pick_wpr(H, I, false);
static constexpr int WPR_LM = pick_wpr(V, H, false);

struct P {
    const uint16_t* W;     // NL * LAYER_SZ   packed layer weights, bf16
    const uint16_t* E;     // V * H           token embeddings, bf16
    const uint16_t* LM;    // V * H           output head, bf16
    const float* g1;       // NL * H          first rescale gains
    const float* g2;       // NL * H          second rescale gains
    const float* gf;       // H               final rescale gains
    const float* bqkv;     // NL * R_QKV      biases of q, k, v (zeros when the model has none)
    const float* rope;     // CAP * HD/2 * 2  cos and sin for every position
    float* x;              // H
    float* qkv;            // R_QKV
    float* att;            // H
    float* m;              // I
    float* Kc;             // NL * CAP * KVD  saved keys
    float* Vc;             // NL * CAP * KVD  saved values
    float* logits;         // V
    unsigned long long* ctr;       // barrier counter, never reset
    unsigned long long* basecell;  // its value at the start of the next launch
    int* err;
    unsigned long long* stamps;    // CFG_TIMER only: the time when block 0 leaves each barrier, in nanoseconds
    float* patt;           // G * PW          long conversations: each block's part of a head's attention
};

__device__ __forceinline__ float bf_lo(unsigned u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float bf_hi(unsigned u) { return __uint_as_float(u & 0xffff0000u); }
__device__ __forceinline__ float bf(uint16_t v) { return __uint_as_float(((unsigned)v) << 16); }
__device__ __forceinline__ float wsum(float v) { for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o); return v; }
__device__ __forceinline__ float wmax(float v) { for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o)); return v; }

// Sum (or largest) of one value per thread over the whole block. red has NW + 1 slots.
__device__ __forceinline__ float block_sum(float v, float* red) {
    const int tid = threadIdx.x;
    v = wsum(v);
    if ((tid & 31) == 0) red[tid >> 5] = v;
    __syncthreads();
#if CFG_OPT & 4
    if (tid < 32) { float t = tid < NW ? red[tid] : 0.f; t = wsum(t); if (tid == 0) red[NW] = t; }
    __syncthreads();
    return red[NW];
#else
    float t = 0.f; for (int w = 0; w < NW; ++w) t += red[w];
    __syncthreads();
    return t;
#endif
}
__device__ __forceinline__ float block_max(float v, float* red) {
    const int tid = threadIdx.x;
    v = wmax(v);
    if ((tid & 31) == 0) red[tid >> 5] = v;
    __syncthreads();
#if CFG_OPT & 4
    if (tid < 32) { float t = tid < NW ? red[tid] : -1e30f; t = wmax(t); if (tid == 0) red[NW] = t; }
    __syncthreads();
    return red[NW];
#else
    float t = red[0]; for (int w = 1; w < NW; ++w) t = fmaxf(t, red[w]);
    __syncthreads();
    return t;
#endif
}

// Part of the dot product of one row of n bf16 weights with vec (in shared memory). The row is shared by
// `share` warps and this is warp number `sub` of them. Each lane reads 8 weights (16 bytes) at a time.
__device__ __forceinline__ float rowdot_part(const uint16_t* w, const float* vec, int n, int sub, int share) {
#if CFG_SKIP & 1
    return 0.f;
#else
    const int lane = threadIdx.x & 31;
    float acc = 0.f;
#if CFG_UNROLL == 2
    float acc2 = 0.f;
    int c = (sub * 32 + lane) * 8;
    for (; c + 256 * share < n; c += 512 * share) {   // two reads at once, so two are in flight
        const uint4 q = *reinterpret_cast<const uint4*>(w + c), r = *reinterpret_cast<const uint4*>(w + c + 256 * share);
        const float* v = vec + c; const float* v2 = vec + c + 256 * share;
        acc += bf_lo(q.x) * v[0]; acc += bf_hi(q.x) * v[1]; acc += bf_lo(q.y) * v[2]; acc += bf_hi(q.y) * v[3];
        acc += bf_lo(q.z) * v[4]; acc += bf_hi(q.z) * v[5]; acc += bf_lo(q.w) * v[6]; acc += bf_hi(q.w) * v[7];
        acc2 += bf_lo(r.x) * v2[0]; acc2 += bf_hi(r.x) * v2[1]; acc2 += bf_lo(r.y) * v2[2]; acc2 += bf_hi(r.y) * v2[3];
        acc2 += bf_lo(r.z) * v2[4]; acc2 += bf_hi(r.z) * v2[5]; acc2 += bf_lo(r.w) * v2[6]; acc2 += bf_hi(r.w) * v2[7];
    }
    for (; c < n; c += 256 * share) {
#else
    for (int c = (sub * 32 + lane) * 8; c < n; c += 256 * share) {
#endif
        const uint4 q = *reinterpret_cast<const uint4*>(w + c);
#if CFG_DOT == 2   // read vec 4 numbers at a time and add in pairs, so fewer steps wait on each other
        const float4 va = *reinterpret_cast<const float4*>(vec + c), vb = *reinterpret_cast<const float4*>(vec + c + 4);
        const float t0 = bf_lo(q.x) * va.x + bf_hi(q.x) * va.y, t1 = bf_lo(q.y) * va.z + bf_hi(q.y) * va.w;
        const float t2 = bf_lo(q.z) * vb.x + bf_hi(q.z) * vb.y, t3 = bf_lo(q.w) * vb.z + bf_hi(q.w) * vb.w;
        acc += (t0 + t1) + (t2 + t3);
#else
        const float* v = vec + c;
        acc += bf_lo(q.x) * v[0]; acc += bf_hi(q.x) * v[1];
        acc += bf_lo(q.y) * v[2]; acc += bf_hi(q.y) * v[3];
        acc += bf_lo(q.z) * v[4]; acc += bf_hi(q.z) * v[5];
        acc += bf_lo(q.w) * v[6]; acc += bf_hi(q.w) * v[7];
#endif
    }
#if CFG_UNROLL == 2
    acc += acc2;
#endif
    return wsum(acc);   // valid in lane 0
#endif
}

// Rows r0 .. r1-1 of a table (ncol weights per row) times vec. `wpr` warps share each row.
// emit(row, value) is called once per row, by one thread.
template <class Emit>
__device__ __forceinline__ void matvec(const uint16_t* Wm, const float* vec, float* part, int ncol, int r0, int r1, int wpr, Emit emit) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int rpr = NW / wpr, slot = warp / wpr, sub = warp % wpr;   // rows per round, my row in the round, my part of it
    for (int base = r0; base < r1; base += rpr) {
        const int r = base + slot;
        const bool on = slot < rpr && r < r1;
        float a = 0.f;
        if (on) a = rowdot_part(Wm + (size_t)r * ncol, vec, ncol, sub, wpr);
        if (wpr == 1) { if (on && lane == 0) emit(r, a); continue; }
        if (lane == 0) part[warp] = a;
        __syncthreads();
        if (on && lane == 0 && sub == 0) { float t = 0.f; for (int j = 0; j < wpr; ++j) t += part[warp + j]; emit(r, t); }
        __syncthreads();
    }
}
// The same for a table whose rows come in pairs (gate row, up row): emit(pair, gate value, up value).
template <class Emit>
__device__ __forceinline__ void matvec_pairs(const uint16_t* Wm, const float* vec, float* part, int ncol, int i0, int i1, int wpr, Emit emit) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int rpr = (NW / wpr) & ~1, slot = warp / wpr, sub = warp % wpr;
    const int r0 = 2 * i0, r1 = 2 * i1;
    if (wpr == 1) {   // every warp takes whole rows and does not wait for the others
#if CFG_OPT & 16      // rows, not pairs, are dealt out to the warps, so no warp gets twice the work of another
        for (int r = r0 + warp; r < r1; r += NW) {
            const float a = rowdot_part(Wm + (size_t)r * ncol, vec, ncol, 0, 1);
            if (lane == 0) part[r - r0] = a;
        }
        __syncthreads();
        for (int i = i0 + threadIdx.x; i < i1; i += T) emit(i, part[2 * (i - i0)], part[2 * (i - i0) + 1]);
#else
        for (int i = i0 + warp; i < i1; i += NW) {
            const uint16_t* w = Wm + (size_t)(2 * i) * ncol;
            const float ga = rowdot_part(w, vec, ncol, 0, 1), up = rowdot_part(w + ncol, vec, ncol, 0, 1);
            if (lane == 0) emit(i, ga, up);
        }
#endif
        return;
    }
    for (int base = r0; base < r1; base += rpr) {
        const int r = base + slot;
        const bool on = slot < rpr && r < r1;
        float a = 0.f;
        if (on) a = rowdot_part(Wm + (size_t)r * ncol, vec, ncol, sub, wpr);
        if (lane == 0) part[warp] = a;
        __syncthreads();
        if (on && lane == 0 && sub == 0 && (slot & 1) == 0) {
            float ga = 0.f, up = 0.f;
            for (int j = 0; j < wpr; ++j) { ga += part[warp + j]; up += part[warp + wpr + j]; }
            emit(r >> 1, ga, up);
        }
        __syncthreads();
    }
}

// Copy n floats from global memory into shared memory, 4 at a time, as unit numbers u0 .. u0 + n/4 - 1 of the
// block's threads. Several copies with different u0 run in the same round of memory reads.
__device__ __forceinline__ void fetch4(float* dst, const float* src, int n, int u0) {
    for (int u = threadIdx.x; u < u0 + n / 4; u += T) if (u >= u0) {
        const float4 v = *reinterpret_cast<const float4*>(src + 4 * (u - u0));
        float* d = dst + 4 * (u - u0); d[0] = v.x; d[1] = v.y; d[2] = v.z; d[3] = v.w;
    }
}
// x and its gains arrive in one round; then vec = x * gain, and the scale 1 / rms(x) is returned.
__device__ __forceinline__ float load_rescaled(const P& p, const float* gain, float* vec, float* aux, float* red, bool first, int tok, int s0, int s1) {
    const int tid = threadIdx.x;
    if (first) {   // the list starts as the token's row of the embedding table (bf16, 8 numbers per read)
        const uint16_t* e = p.E + (size_t)tok * H;
        for (int u = tid; u < H / 8; u += T) {
            const uint4 q = *reinterpret_cast<const uint4*>(e + 8 * u);
            float* d = vec + 8 * u;
            d[0] = bf_lo(q.x); d[1] = bf_hi(q.x); d[2] = bf_lo(q.y); d[3] = bf_hi(q.y); d[4] = bf_lo(q.z); d[5] = bf_hi(q.z); d[6] = bf_lo(q.w); d[7] = bf_hi(q.w);
        }
        fetch4(aux, gain, H, H / 8);
    } else {
        fetch4(vec, p.x, H, 0);
        fetch4(aux, gain, H, H / 4);
    }
    __syncthreads();
    float ss = 0.f;
    for (int i = tid; i < H; i += T) { const float v = vec[i]; ss += v * v; vec[i] = v * aux[i]; if (first && i >= s0 && i < s1) p.x[i] = v; }
    return rsqrtf(block_sum(ss, red) / (float)H + EPS);
}

#ifndef CFG_TIMER
#define CFG_TIMER 0
#endif
#if CFG_PF || CFG_PDL >= 2
// Ask the memory system to pull `bytes` from `base` into L2, one 128-byte line per request, spread over the
// block's threads. A hint only: it writes nothing, so it can never change an answer, and the rows are pulled
// while the SMs are busy with work that does not need them yet.
__device__ __forceinline__ void pf_l2(const void* base, size_t bytes) {
    const char* c = (const char*)base;
    for (size_t off = (size_t)threadIdx.x * 128; off < bytes; off += (size_t)T * 128)
        asm volatile("prefetch.global.L2 [%0];" :: "l"(c + off));
}
#endif
#if CFG_PF >= 2
#define PF_LM_LAYERS 6   // CFG_PF >= 2: the block's lm-head slice arrives in chunks over the last layers
__device__ __forceinline__ void pf_lm_spread(const P& p, int l, int v0, int v1) {
    if (l < NL - PF_LM_LAYERS) return;
    const int seg = l - (NL - PF_LM_LAYERS);
    const int vs = v0 + (int)((long long)(v1 - v0) * seg / PF_LM_LAYERS);
    const int ve = v0 + (int)((long long)(v1 - v0) * (seg + 1) / PF_LM_LAYERS);
    pf_l2(p.LM + (size_t)vs * H, (size_t)(ve - vs) * H * 2);
}
#endif
__device__ __forceinline__ void stamp(const P& p, int slot) {
#if CFG_TIMER
    if (blockIdx.x == 0 && threadIdx.x == 0) { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); p.stamps[slot] = t; }
#endif
}
// Every block adds 1 to a shared counter when it finishes a job, then waits until all G blocks have.
__device__ __forceinline__ void barrier(const P& p, unsigned long long base, unsigned long long& passed) {
    __syncthreads();
    if (threadIdx.x == 0) {
#if CFG_RELACQ
        // Release on the arrival publishes this block's writes; acquire on the poll makes every arrived
        // block's writes visible. Same guarantee as the two full fences, at the counter's scope only.
        cuda::atomic_ref<unsigned long long, cuda::thread_scope_device> ctr(*p.ctr);
        ctr.fetch_add(1ull, cuda::memory_order_release);
        ++passed;
        const unsigned long long target = base + passed * (unsigned long long)G;
        unsigned spins = 0;
#ifndef CFG_NSLEEP
#define CFG_NSLEEP 0   // 1 = back off ~32 ns between polls so 132 spinners stop hammering one L2 line
                       // (CUDA __nanosleep, sm_70+; the polling-cost discussion in LMSYS Muse Spark)
#endif
#if CFG_NSLEEP
        while (ctr.load(cuda::memory_order_acquire) < target) { __nanosleep(32); if (++spins > 400000000u) { *p.err = 1; break; } }
#else
        while (ctr.load(cuda::memory_order_acquire) < target) { if (++spins > 400000000u) { *p.err = 1; break; } }
#endif
#else
        __threadfence();
        atomicAdd(p.ctr, 1ull);
        ++passed;
        const unsigned long long target = base + passed * (unsigned long long)G;
        unsigned spins = 0;
        while (*(volatile unsigned long long*)p.ctr < target) { if (++spins > 400000000u) { *p.err = 1; break; } }
        __threadfence();  // acquire side: without it, later loads may see data from before the other blocks' writes
#endif
    }
    __syncthreads();
}

// ---- attention for one head, the first way: one memory read after another ---------------------------------
__device__ __forceinline__ void attention_v1(const P& p, int l, int h, int pos, float* vec, float* red, float* sq, float* sk, float* sv, float* part) {
    const int tid = threadIdx.x, kvh = h / GROUP;
    const bool owner = (h % GROUP) == 0;
    float* Kc = p.Kc + (size_t)l * CAP * KVD + (size_t)kvh * HD;
    float* Vc = p.Vc + (size_t)l * CAP * KVD + (size_t)kvh * HD;
    if (tid < HD / 2) {   // rotate q and k by the position (RoPE), keep v
        const float c = p.rope[((size_t)pos * (HD / 2) + tid) * 2], s = p.rope[((size_t)pos * (HD / 2) + tid) * 2 + 1];
        const float q1 = p.qkv[h * HD + tid], q2 = p.qkv[h * HD + tid + HD / 2];
        sq[tid] = q1 * c - q2 * s; sq[tid + HD / 2] = q2 * c + q1 * s;
        const float k1 = p.qkv[H + kvh * HD + tid], k2 = p.qkv[H + kvh * HD + tid + HD / 2];
        const float kr1 = k1 * c - k2 * s, kr2 = k2 * c + k1 * s;
        sk[tid] = kr1; sk[tid + HD / 2] = kr2;
        const float v1 = p.qkv[H + KVD + kvh * HD + tid], v2 = p.qkv[H + KVD + kvh * HD + tid + HD / 2];
        sv[tid] = v1; sv[tid + HD / 2] = v2;
        if (owner) {   // save this token's key and value for later tokens
            Kc[(size_t)pos * KVD + tid] = kr1; Kc[(size_t)pos * KVD + tid + HD / 2] = kr2;
            Vc[(size_t)pos * KVD + tid] = v1; Vc[(size_t)pos * KVD + tid + HD / 2] = v2;
        }
    }
    __syncthreads();
    float mx = -1e30f;   // one thread per earlier token: its score against the query
    for (int q = tid; q <= pos; q += T) {
        float d = 0.f;
        if (q == pos) { for (int j = 0; j < HD; ++j) d += sq[j] * sk[j]; }
        else { const float4* kr = reinterpret_cast<const float4*>(Kc + (size_t)q * KVD);
               for (int j = 0; j < HD / 4; ++j) { const float4 k4 = kr[j]; d += sq[4 * j] * k4.x; d += sq[4 * j + 1] * k4.y; d += sq[4 * j + 2] * k4.z; d += sq[4 * j + 3] * k4.w; } }
        d *= ATT_SCALE;
        vec[q] = d; mx = fmaxf(mx, d);
    }
    mx = block_max(mx, red);
    float sm = 0.f;
    for (int q = tid; q <= pos; q += T) { const float e = expf(vec[q] - mx); vec[q] = e; sm += e; }
    sm = block_sum(sm, red);
    const int d = tid % HD, st = tid / HD;   // weighted sum of the saved values
    float acc = 0.f;
    for (int q = st; q <= pos; q += NS) { const float vv = (q == pos) ? sv[d] : Vc[(size_t)q * KVD + d]; acc += vec[q] * vv; }
    part[tid] = acc;
    __syncthreads();
    if (tid < HD) { float o = 0.f; for (int s = 0; s < NS; ++s) o += part[s * HD + tid]; p.att[h * HD + tid] = o / sm; }
}

// ---- attention for one head, the second way: three rounds of memory reads -------------------------------
// Round 1: q, k, v and the rotation, each number fetched by a different thread.
// Round 2: every saved key, 4 numbers per thread; 16 neighbouring threads make one token's score.
// Round 3: every saved value, 4 numbers per thread, weighted and added up.
__device__ __forceinline__ void attention_v2(const P& p, int l, int h, int pos, float* vec, float* red, float* sq, float* sk, float* sv, float* part) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, kvh = h / GROUP;
    const bool owner = (h % GROUP) == 0;
    float* Kc = p.Kc + (size_t)l * CAP * KVD + (size_t)kvh * HD;
    float* Vc = p.Vc + (size_t)l * CAP * KVD + (size_t)kvh * HD;
    float* rot = part;   // cos and sin for this position, HD numbers
    if (tid < HD) sq[tid] = p.qkv[h * HD + tid];
    else if (tid < 2 * HD) sk[tid - HD] = p.qkv[H + kvh * HD + tid - HD];
    else if (tid < 3 * HD) sv[tid - 2 * HD] = p.qkv[H + KVD + kvh * HD + tid - 2 * HD];
    else if (tid < 4 * HD) rot[tid - 3 * HD] = p.rope[(size_t)pos * HD + tid - 3 * HD];
    __syncthreads();
    if (tid < HD / 2) {
        const float c = rot[2 * tid], s = rot[2 * tid + 1];
        const float q1 = sq[tid], q2 = sq[tid + HD / 2], k1 = sk[tid], k2 = sk[tid + HD / 2];
        const float kr1 = k1 * c - k2 * s, kr2 = k2 * c + k1 * s;
        sq[tid] = q1 * c - q2 * s; sq[tid + HD / 2] = q2 * c + q1 * s;
        sk[tid] = kr1; sk[tid + HD / 2] = kr2;
        if (owner) {   // save this token's key and value for later tokens
            Kc[(size_t)pos * KVD + tid] = kr1; Kc[(size_t)pos * KVD + tid + HD / 2] = kr2;
            Vc[(size_t)pos * KVD + tid] = sv[tid]; Vc[(size_t)pos * KVD + tid + HD / 2] = sv[tid + HD / 2];
        }
    }
    __syncthreads();
    const int j = tid & 15, units = (pos + 1) * 16;   // unit = (token q, 4 numbers j of its key or value)
    float mx = -1e30f;
    for (int u = tid; u - tid < units; u += T) {      // the same number of trips for every thread
        const bool on = u < units;
        const int q = u >> 4;
        float d = 0.f;
        if (on) {
            float4 k4;
            if (q == pos) k4 = make_float4(sk[4 * j], sk[4 * j + 1], sk[4 * j + 2], sk[4 * j + 3]);
            else k4 = *reinterpret_cast<const float4*>(Kc + (size_t)q * KVD + 4 * j);
            d = sq[4 * j] * k4.x + sq[4 * j + 1] * k4.y + sq[4 * j + 2] * k4.z + sq[4 * j + 3] * k4.w;
        }
        d += __shfl_xor_sync(0xffffffffu, d, 8); d += __shfl_xor_sync(0xffffffffu, d, 4);
        d += __shfl_xor_sync(0xffffffffu, d, 2); d += __shfl_xor_sync(0xffffffffu, d, 1);
        d *= ATT_SCALE;
        if (on) { if (j == 0) vec[q] = d; mx = fmaxf(mx, d); }
    }
    mx = block_max(mx, red);
    float sm = 0.f;
    for (int u = tid; u - tid < units; u += T) if (u < units && j == 0) { const int q = u >> 4; const float e = expf(vec[q] - mx); vec[q] = e; sm += e; }
    sm = block_sum(sm, red);
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int u = tid; u - tid < units; u += T) if (u < units) {
        const int q = u >> 4;
        const float e = vec[q];
        float4 v4;
        if (q == pos) v4 = make_float4(sv[4 * j], sv[4 * j + 1], sv[4 * j + 2], sv[4 * j + 3]);
        else v4 = *reinterpret_cast<const float4*>(Vc + (size_t)q * KVD + 4 * j);
        acc.x += e * v4.x; acc.y += e * v4.y; acc.z += e * v4.z; acc.w += e * v4.w;
    }
    acc.x += __shfl_xor_sync(0xffffffffu, acc.x, 16); acc.y += __shfl_xor_sync(0xffffffffu, acc.y, 16);
    acc.z += __shfl_xor_sync(0xffffffffu, acc.z, 16); acc.w += __shfl_xor_sync(0xffffffffu, acc.w, 16);
    __syncthreads();   // rot (in part) is no longer needed
    if (lane < 16) { float* o = part + warp * HD + 4 * lane; o[0] = acc.x; o[1] = acc.y; o[2] = acc.z; o[3] = acc.w; }
    __syncthreads();
    const int busy = units < T ? (units + 31) / 32 : NW;   // warps that held any token
    if (tid < HD) { float o = 0.f; for (int w = 0; w < busy; ++w) o += part[w * HD + tid]; p.att[h * HD + tid] = o / sm; }
}

// ---- attention for one head, the third way: no block-wide meeting until the very end --------------------
// Each warp keeps its own largest score, its own sum and its own weighted values. They are put on a common
// scale only once, at the end. Per pass: one round of key reads, then one round of value reads.
// It handles saved tokens t0 .. t1-1. For a short conversation one block does a whole head and writes the
// finished result. For a long one (wide), the tokens of a head are split over many blocks; each writes its
// part, on its own scale, and job 3 puts the parts together.
__device__ __forceinline__ void attention_v3(const P& p, int l, int h, int pos, int t0, int t1, bool wide, float* vec, float* red, float* sq, float* sk, float* sv, float* part) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, kvh = h / GROUP;
    const bool owner = (h % GROUP) == 0 && (int)blockIdx.x < NH;
    float* Kc = p.Kc + (size_t)l * CAP * KVD + (size_t)kvh * HD;
    float* Vc = p.Vc + (size_t)l * CAP * KVD + (size_t)kvh * HD;
    float* rot = part;
    if (tid < HD) sq[tid] = p.qkv[h * HD + tid];
    else if (tid < 2 * HD) sk[tid - HD] = p.qkv[H + kvh * HD + tid - HD];
    else if (tid < 3 * HD) sv[tid - 2 * HD] = p.qkv[H + KVD + kvh * HD + tid - 2 * HD];
    else if (tid < 4 * HD) rot[tid - 3 * HD] = p.rope[(size_t)pos * HD + tid - 3 * HD];
    __syncthreads();
    if (tid < HD / 2) {
        const float c = rot[2 * tid], s = rot[2 * tid + 1];
        const float q1 = sq[tid], q2 = sq[tid + HD / 2], k1 = sk[tid], k2 = sk[tid + HD / 2];
        const float kr1 = k1 * c - k2 * s, kr2 = k2 * c + k1 * s;
        sq[tid] = q1 * c - q2 * s; sq[tid + HD / 2] = q2 * c + q1 * s;
        sk[tid] = kr1; sk[tid + HD / 2] = kr2;
        if (owner) {
            Kc[(size_t)pos * KVD + tid] = kr1; Kc[(size_t)pos * KVD + tid + HD / 2] = kr2;
            Vc[(size_t)pos * KVD + tid] = sv[tid]; Vc[(size_t)pos * KVD + tid + HD / 2] = sv[tid + HD / 2];
        }
    }
    __syncthreads();
    const int j = tid & 15, units = (t1 - t0) * 16;
    const float4 q4 = make_float4(sq[4 * j], sq[4 * j + 1], sq[4 * j + 2], sq[4 * j + 3]);
    float m = -1e30f, sm = 0.f;                       // this warp's largest score so far and its sum on that scale
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int u = tid; u - tid < units; u += T) {
        const bool on = u < units;
        const int q = t0 + (u >> 4);
        float d = 0.f;
        if (on) {
            float4 k4;
            if (q == pos) k4 = make_float4(sk[4 * j], sk[4 * j + 1], sk[4 * j + 2], sk[4 * j + 3]);
            else k4 = *reinterpret_cast<const float4*>(Kc + (size_t)q * KVD + 4 * j);
            d = q4.x * k4.x + q4.y * k4.y + q4.z * k4.z + q4.w * k4.w;
        }
        d += __shfl_xor_sync(0xffffffffu, d, 8); d += __shfl_xor_sync(0xffffffffu, d, 4);
        d += __shfl_xor_sync(0xffffffffu, d, 2); d += __shfl_xor_sync(0xffffffffu, d, 1);
        d = on ? d * ATT_SCALE : -1e30f;
        const float m2 = fmaxf(m, fmaxf(d, __shfl_xor_sync(0xffffffffu, d, 16)));   // largest in this warp, old or new
        const float keep = expf(m - m2), e = on ? expf(d - m2) : 0.f;
        m = m2;
        float4 v4 = make_float4(0.f, 0.f, 0.f, 0.f);
        if (on) {
            if (q == pos) v4 = make_float4(sv[4 * j], sv[4 * j + 1], sv[4 * j + 2], sv[4 * j + 3]);
            else v4 = *reinterpret_cast<const float4*>(Vc + (size_t)q * KVD + 4 * j);
        }
        acc.x = acc.x * keep + e * v4.x; acc.y = acc.y * keep + e * v4.y; acc.z = acc.z * keep + e * v4.z; acc.w = acc.w * keep + e * v4.w;
        sm = sm * keep + ((j == 0) ? e : 0.f);
    }
    acc.x += __shfl_xor_sync(0xffffffffu, acc.x, 16); acc.y += __shfl_xor_sync(0xffffffffu, acc.y, 16);
    acc.z += __shfl_xor_sync(0xffffffffu, acc.z, 16); acc.w += __shfl_xor_sync(0xffffffffu, acc.w, 16);
    sm = wsum(sm);
    __syncthreads();   // rot (in part) is no longer needed
    if (lane < 16) { float* o = part + warp * HD + 4 * lane; o[0] = acc.x; o[1] = acc.y; o[2] = acc.z; o[3] = acc.w; }
    if (lane == 0) { vec[warp] = m; vec[NW + warp] = sm; }
    __syncthreads();
    const int busy = units < T ? (units + 31) / 32 : NW;   // warps that held any token
    if (tid < 32) {   // warp 0 puts every warp's numbers on one scale
        const float mw = tid < busy ? vec[tid] : -1e30f, sw = tid < busy ? vec[NW + tid] : 0.f;
        const float M = __shfl_sync(0xffffffffu, wmax(mw), 0), c = expf(mw - M);
        const float tot = wsum(c * sw);
        red[tid] = c;
        if (tid == 0) { vec[2 * NW] = tot; vec[2 * NW + 1] = M; }
    }
    __syncthreads();
    if (tid < HD) {
        float o = 0.f; for (int w = 0; w < busy; ++w) o += red[w] * part[w * HD + tid];
        if (wide) p.patt[(size_t)blockIdx.x * PW + tid] = o; else p.att[h * HD + tid] = o / vec[2 * NW];
    } else if (wide && tid == HD) { p.patt[(size_t)blockIdx.x * PW + HD] = vec[2 * NW + 1]; p.patt[(size_t)blockIdx.x * PW + HD + 1] = vec[2 * NW]; }
}

#if CFG_DSMEM
// ---- attention for one head on a cluster pair (short conversations) --------------------------------------
// Blocks 2h and 2h+1 form one hardware cluster; each walks half of the head's saved tokens with the same
// online softmax as attention_v3, then rank 1 hands its unnormalised result (HD numbers, its largest score,
// its sum) to rank 0 through distributed shared memory, and rank 0 writes the finished head.
__device__ __forceinline__ void attention_v4(const P& p, int l, int h, int rank, int pos, float* vec, float* red, float* sq, float* sk, float* sv, float* part, float* ex) {
    namespace cg = cooperative_groups;
    cg::cluster_group cluster = cg::this_cluster();
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, kvh = h / GROUP;
    const bool owner = (h % GROUP) == 0 && rank == 0;
    float* Kc = p.Kc + (size_t)l * CAP * KVD + (size_t)kvh * HD;
    float* Vc = p.Vc + (size_t)l * CAP * KVD + (size_t)kvh * HD;
    float* rot = part;
    if (tid < HD) sq[tid] = p.qkv[h * HD + tid];
    else if (tid < 2 * HD) sk[tid - HD] = p.qkv[H + kvh * HD + tid - HD];
    else if (tid < 3 * HD) sv[tid - 2 * HD] = p.qkv[H + KVD + kvh * HD + tid - 2 * HD];
    else if (tid < 4 * HD) rot[tid - 3 * HD] = p.rope[(size_t)pos * HD + tid - 3 * HD];
    __syncthreads();
    if (tid < HD / 2) {
        const float c = rot[2 * tid], s = rot[2 * tid + 1];
        const float q1 = sq[tid], q2 = sq[tid + HD / 2], k1 = sk[tid], k2 = sk[tid + HD / 2];
        const float kr1 = k1 * c - k2 * s, kr2 = k2 * c + k1 * s;
        sq[tid] = q1 * c - q2 * s; sq[tid + HD / 2] = q2 * c + q1 * s;
        sk[tid] = kr1; sk[tid + HD / 2] = kr2;
        if (owner) {
            Kc[(size_t)pos * KVD + tid] = kr1; Kc[(size_t)pos * KVD + tid + HD / 2] = kr2;
            Vc[(size_t)pos * KVD + tid] = sv[tid]; Vc[(size_t)pos * KVD + tid + HD / 2] = sv[tid + HD / 2];
        }
    }
    __syncthreads();
    const int n = pos + 1, t0 = rank * n / 2, t1 = (rank + 1) * n / 2;   // my half of the saved tokens
    const int j = tid & 15, units = (t1 - t0) * 16;
    const float4 q4 = make_float4(sq[4 * j], sq[4 * j + 1], sq[4 * j + 2], sq[4 * j + 3]);
    float m = -1e30f, sm = 0.f;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int u = tid; u - tid < units; u += T) {
        const bool on = u < units;
        const int q = t0 + (u >> 4);
        float d = 0.f;
        if (on) {
            float4 k4;
            if (q == pos) k4 = make_float4(sk[4 * j], sk[4 * j + 1], sk[4 * j + 2], sk[4 * j + 3]);
            else k4 = *reinterpret_cast<const float4*>(Kc + (size_t)q * KVD + 4 * j);
            d = q4.x * k4.x + q4.y * k4.y + q4.z * k4.z + q4.w * k4.w;
        }
        d += __shfl_xor_sync(0xffffffffu, d, 8); d += __shfl_xor_sync(0xffffffffu, d, 4);
        d += __shfl_xor_sync(0xffffffffu, d, 2); d += __shfl_xor_sync(0xffffffffu, d, 1);
        d = on ? d * ATT_SCALE : -1e30f;
        const float m2 = fmaxf(m, fmaxf(d, __shfl_xor_sync(0xffffffffu, d, 16)));
        const float keep = expf(m - m2), e = on ? expf(d - m2) : 0.f;
        m = m2;
        float4 v4 = make_float4(0.f, 0.f, 0.f, 0.f);
        if (on) {
            if (q == pos) v4 = make_float4(sv[4 * j], sv[4 * j + 1], sv[4 * j + 2], sv[4 * j + 3]);
            else v4 = *reinterpret_cast<const float4*>(Vc + (size_t)q * KVD + 4 * j);
        }
        acc.x = acc.x * keep + e * v4.x; acc.y = acc.y * keep + e * v4.y; acc.z = acc.z * keep + e * v4.z; acc.w = acc.w * keep + e * v4.w;
        sm = sm * keep + ((j == 0) ? e : 0.f);
    }
    acc.x += __shfl_xor_sync(0xffffffffu, acc.x, 16); acc.y += __shfl_xor_sync(0xffffffffu, acc.y, 16);
    acc.z += __shfl_xor_sync(0xffffffffu, acc.z, 16); acc.w += __shfl_xor_sync(0xffffffffu, acc.w, 16);
    sm = wsum(sm);
    __syncthreads();   // rot (in part) is no longer needed
    if (lane < 16) { float* o = part + warp * HD + 4 * lane; o[0] = acc.x; o[1] = acc.y; o[2] = acc.z; o[3] = acc.w; }
    if (lane == 0) { vec[warp] = m; vec[NW + warp] = sm; }
    __syncthreads();
    const int busy = units < T ? (units + 31) / 32 : NW;   // warps that held any token
    if (tid < 32) {   // warp 0 puts this block's warps on one scale
        const float mw = tid < busy ? vec[tid] : -1e30f, sw = tid < busy ? vec[NW + tid] : 0.f;
        const float M = __shfl_sync(0xffffffffu, wmax(mw), 0), c = expf(mw - M);
        const float tot = wsum(c * sw);
        red[tid] = c;
        if (tid == 0) { vec[2 * NW] = tot; vec[2 * NW + 1] = M; }
    }
    __syncthreads();
    if (rank == 1) {   // hand my half to my cluster partner's shared memory
        float* dst = cluster.map_shared_rank(ex, 0);
        if (tid < HD) { float o = 0.f; for (int w = 0; w < busy; ++w) o += red[w] * part[w * HD + tid]; dst[tid] = o; }
        else if (tid == HD) { dst[HD] = vec[2 * NW + 1]; dst[HD + 1] = vec[2 * NW]; }   // largest score, sum
    }
    cluster.sync();
    if (rank == 0 && tid < HD) {   // put the two halves on one scale and write the finished head
        float o = 0.f; for (int w = 0; w < busy; ++w) o += red[w] * part[w * HD + tid];
        const float m0 = vec[2 * NW + 1], sum0 = vec[2 * NW], m1 = ex[HD], sum1 = ex[HD + 1];
        const float M = fmaxf(m0, m1), c0 = expf(m0 - M), c1 = expf(m1 - M);
        p.att[h * HD + tid] = (c0 * o + c1 * ex[tid]) / (c0 * sum0 + c1 * sum1);
    }
    cluster.sync();    // the pair holds its shared buffers until both are done with them
}
#endif

// Long conversations, start of job 3: read every block's part and put each head's parts on one scale.
// Leaves the finished attention result (H numbers) in vec.
__device__ __forceinline__ void gather_wide(const P& p, float* vec, float* part) {
    const int tid = threadIdx.x;
    fetch4(vec, p.patt, G * PW, 0);
    __syncthreads();
    for (int bb = tid; bb < G; bb += T) {
        float M = -1e30f;
        for (int o = bb % NH; o < G; o += NH) M = fmaxf(M, vec[o * PW + HD]);
        vec[bb * PW + HD + 2] = expf(vec[bb * PW + HD] - M);
    }
    __syncthreads();
    for (int i = tid; i < H; i += T) {
        const int h = i / HD, d = i % HD;
        float tot = 0.f, o = 0.f;
        for (int bb = h; bb < G; bb += NH) { const float c = vec[bb * PW + HD + 2]; tot += c * vec[bb * PW + HD + 1]; o += c * vec[bb * PW + d]; }
        part[i] = o / tot;
    }
    __syncthreads();
    for (int i = tid; i < H; i += T) vec[i] = part[i];
}

__global__ void k_decode(P p, int tok, int pos, int wide_at) {
    __shared__ float vec[MAXV];
    __shared__ float red[33];
    __shared__ float sq[HD], sk[HD], sv[HD];
    __shared__ float part[2 * T];
#if CFG_DSMEM
    __shared__ float ex[HD + 2];   // a cluster partner's half of one attention head: HD values, max, sum
#endif
    const int b = blockIdx.x, tid = threadIdx.x;
    unsigned long long passed = 0, base = 0;
    // this block's share of every job, worked out once (pure arithmetic: safe before the dependency wait)
    const int s0 = b * H / G, s1 = (b + 1) * H / G;                 // its slice of x, and its rows of jobs 3 and 5
    const int q0 = b * R_QKV / G, q1 = (b + 1) * R_QKV / G;         // its q, k, v rows
    const int i0 = b * I / G, i1 = (b + 1) * I / G;                 // its gate and up pairs
    const int v0 = (int)((long long)b * V / G), v1 = (int)((long long)(b + 1) * V / G);   // its rows of the output head
#if CFG_PDL >= 2
    // Prologue, allowed to run while the previous token's launch is still finishing: it touches only this
    // launch's read-only inputs (weights, embeddings, gains), never the buffers the previous launch writes.
    pf_l2(p.E + (size_t)tok * H, (size_t)H * 2);                                      // the token's embedding row
    pf_l2(p.g1, (size_t)H * 4);
    pf_l2(p.W + OFF_QKV + (size_t)q0 * H, (size_t)(q1 - q0) * H * 2);                 // layer 0, this block's rows
    pf_l2(p.W + OFF_O + (size_t)s0 * H, (size_t)(s1 - s0) * H * 2);
    pf_l2(p.W + OFF_GU + (size_t)2 * i0 * H, (size_t)2 * (i1 - i0) * H * 2);
#endif
#if CFG_PDL
    asm volatile("griddepcontrol.wait;");   // from here on, the previous launch is complete and visible
#endif
    if (tid == 0) base = *p.basecell;
    stamp(p, 0);

    for (int l = 0; l < NL; ++l) {
        const uint16_t* W = p.W + (size_t)l * LAYER_SZ;

        // ---- job 1: rescale x, then the q, k, v rows -------------------------------------------------
        {
            const float s = load_rescaled(p, p.g1 + (size_t)l * H, vec, part, red, l == 0, tok, s0, s1);
            const float* bias = p.bqkv + (size_t)l * R_QKV;
            matvec(W + OFF_QKV, vec, part, H, q0, q1, WPR_QKV,
                   [&](int r, float a) { p.qkv[r] = a * s + bias[r]; });
#if CFG_PF && CFG_PF != 3
            // while attention runs (and most blocks idle at the barrier), pull jobs 3 and 4's rows into L2
            pf_l2(W + OFF_O + (size_t)s0 * H, (size_t)(s1 - s0) * H * 2);
            pf_l2(W + OFF_GU + (size_t)2 * i0 * H, (size_t)2 * (i1 - i0) * H * 2);
#endif
        }
        barrier(p, base, passed); stamp(p, 1 + 5 * l + 0);

        // ---- job 2: attention, one head per block ------------------------------------------------------
        const bool wide = pos >= wide_at;   // a long conversation: every block takes part in the attention
#if !(CFG_SKIP & 2)
        if (wide) {
            const int h = b % NH, nsl = (G - h + NH - 1) / NH, sl = b / NH, n = pos + 1;   // my head, and my share of its saved tokens
            attention_v3(p, l, h, pos, (int)((long long)sl * n / nsl), (int)((long long)(sl + 1) * n / nsl), true, vec, red, sq, sk, sv, part);
        } else if (b < ATT_BLOCKS) {
#if CFG_DSMEM
            attention_v4(p, l, b >> 1, b & 1, pos, vec, red, sq, sk, sv, part, ex);
#elif CFG_OPT & 8
            attention_v3(p, l, b, pos, 0, pos + 1, false, vec, red, sq, sk, sv, part);
#elif CFG_OPT & 1
            attention_v2(p, l, b, pos, vec, red, sq, sk, sv, part);
#else
            attention_v1(p, l, b, pos, vec, red, sq, sk, sv, part);
#endif
        }
#endif
#if CFG_PF
        if (!wide && b >= ATT_BLOCKS) {   // blocks with no attention work prefetch for the jobs ahead
#if CFG_PF != 3
            pf_l2(W + OFF_D + (size_t)s0 * I, (size_t)(s1 - s0) * I * 2);
            if (l + 1 < NL) pf_l2(W + LAYER_SZ + OFF_QKV + (size_t)q0 * H, (size_t)(q1 - q0) * H * 2);
#endif
#if CFG_PF == 1
            if (l + 1 >= NL) pf_l2(p.LM + (size_t)v0 * H, (size_t)(v1 - v0) * H * 2);
#else
            pf_lm_spread(p, l, v0, v1);   // the lm head arrives over the last layers, not in one lump
#endif
        }
#endif
        barrier(p, base, passed); stamp(p, 1 + 5 * l + 1);

        // ---- job 3: output rows, added back into x -----------------------------------------------------
        if (wide) gather_wide(p, vec, part); else fetch4(vec, p.att, H, 0);
        __syncthreads();
        matvec(W + OFF_O, vec, part, H, s0, s1, WPR_O, [&](int r, float a) { p.x[r] += a; });
#if CFG_PF
        if (wide || b < ATT_BLOCKS) {     // the blocks that did attention catch up on the same prefetches
#if CFG_PF != 3
            pf_l2(W + OFF_D + (size_t)s0 * I, (size_t)(s1 - s0) * I * 2);
            if (l + 1 < NL) pf_l2(W + LAYER_SZ + OFF_QKV + (size_t)q0 * H, (size_t)(q1 - q0) * H * 2);
#endif
#if CFG_PF == 1
            if (l + 1 >= NL) pf_l2(p.LM + (size_t)v0 * H, (size_t)(v1 - v0) * H * 2);
#else
            pf_lm_spread(p, l, v0, v1);
#endif
        }
#endif
        barrier(p, base, passed); stamp(p, 1 + 5 * l + 2);

        // ---- job 4: rescale x, then gate and up rows, squashed together -------------------------------
        {
            const float s = load_rescaled(p, p.g2 + (size_t)l * H, vec, part, red, false, tok, s0, s1);
            matvec_pairs(W + OFF_GU, vec, part, H, i0, i1, WPR_GU,
                         [&](int i, float a, float u) { a *= s; u *= s; p.m[i] = a / (1.f + expf(-a)) * u; });
        }
        barrier(p, base, passed); stamp(p, 1 + 5 * l + 3);

        // ---- job 5: down rows, added back into x -------------------------------------------------------
        fetch4(vec, p.m, I, 0);
        __syncthreads();
        matvec(W + OFF_D, vec, part, I, s0, s1, WPR_D, [&](int r, float a) { p.x[r] += a; });
        barrier(p, base, passed); stamp(p, 1 + 5 * l + 4);
    }

#if CFG_PDL >= 2
    // All the grid barriers are behind us: let the next token's launch begin while this one finishes the
    // final scores. Its blocks only land as this launch's blocks retire, run their read-only prologue, and
    // wait at griddepcontrol.wait until this launch is complete and visible.
    asm volatile("griddepcontrol.launch_dependents;");
#endif
    // ---- the end: rescale x, then one score for every token the model knows --------------------------
    {
        const float s = load_rescaled(p, p.gf, vec, part, red, false, tok, s0, s1);
        matvec(p.LM, vec, part, H, v0, v1, WPR_LM, [&](int r, float a) { p.logits[r] = a * s; });
    }
    __syncthreads();
    stamp(p, 1 + 5 * NL);
    if (b == 0 && tid == 0) *p.basecell = base + passed * (unsigned long long)G;
}

// ---- host side, called from Python through ctypes -------------------------------------------------------
static P gp;
static int g_wide_at = 192;   // conversations at least this long use every block for attention
extern "C" {
// ptrs: the 20 fields of P, in order. Returns how many of these blocks fit on one SM at the same time.
int mk_init(const unsigned long long* ptrs) {
    void** f = reinterpret_cast<void**>(&gp);
    for (int i = 0; i < 20; ++i) f[i] = reinterpret_cast<void*>(ptrs[i]);
    int nb = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k_decode, T, 0);
    return nb;
}
int mk_step(int tok, int pos) {
#if CFG_PDL || CFG_DSMEM
    // Launch through cudaLaunchKernelEx when an attribute is needed: programmatic stream serialization
    // (CFG_PDL: back-to-back calls may overlap, each kernel holding itself back with griddepcontrol.wait)
    // and/or a cluster shape of 2 (CFG_DSMEM: blocks 2h and 2h+1 share one head's attention through DSMEM).
    cudaLaunchConfig_t cfg = {};
    cudaLaunchAttribute attr[2];
    int na = 0;
#if CFG_PDL
    attr[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[na].val.programmaticStreamSerializationAllowed = 1;
    ++na;
#endif
#if CFG_DSMEM
    attr[na].id = cudaLaunchAttributeClusterDimension;
    attr[na].val.clusterDim.x = 2; attr[na].val.clusterDim.y = 1; attr[na].val.clusterDim.z = 1;
    ++na;
#endif
    cfg.gridDim = dim3(G); cfg.blockDim = dim3(T); cfg.dynamicSmemBytes = 0;
    cfg.stream = 0; cfg.attrs = attr; cfg.numAttrs = na;
    cudaLaunchKernelEx(&cfg, k_decode, gp, tok, pos, g_wide_at);
#else
    k_decode<<<G, T>>>(gp, tok, pos, g_wide_at);
#endif
    return (int)cudaPeekAtLastError();
}
void mk_set_wide(int at) { g_wide_at = at; }
int mk_const(int what) {
    switch (what) { case 0: return G; case 1: return T; case 2: return (int)sizeof(P); case 3: return MAXV; case 4: return NL * 5; case 5: return WPR_QKV; case 6: return WPR_O; case 7: return WPR_GU; case 8: return WPR_D; case 9: return WPR_LM; default: return -1; }
}
}

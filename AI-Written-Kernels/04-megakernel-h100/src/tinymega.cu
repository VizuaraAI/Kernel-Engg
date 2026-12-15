// tinymega.cu : the same arithmetic, run as many small kernel launches and as one megakernel.
//
// A toy model of L layers on a vector x of d numbers. One layer is five small jobs:
//     1 sumsq   each block adds up the squares of its slice of x
//     2 scale   h = x / rms(x)
//     3 matvec  y = W h          (W is d x d, the only heavy job)
//     4 silu    y = y * sigmoid(y)
//     5 add     x = x + y
// There is ONE kernel, k_run. A launch of it runs jobs s0 .. s0+ns-1 of the list. Inside a launch, blocks
// keep in step with a grid barrier (a shared counter). So the same compiled code can be used as
//     1,000 launches of one job each      (the usual way: every job is its own kernel launch)
//     200 launches of one layer each, 40 launches of 5 layers, ...
//     1 launch of all 1,000 jobs          (a megakernel)
// and the only thing that differs between the runners is how many jobs one launch covers.
//   mode 0: a barrier after every job                  (5 per layer)
//   mode 1: a barrier only where a job reads another block's results   (2 per layer)
//   mode 2: scale+matvec+silu+add merged into one job  (2 jobs and 1 barrier per layer)
//
// Build:  nvcc -O3 -arch=sm_90 -o tinymega tinymega.cu
// Run:    ./tinymega d L G reps        prints one JSON line per runner
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <vector>

#define THREADS 256
#define WARPS (THREADS / 32)
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); exit(1); } } while (0)

struct Model {
    const float* W;   // L * d * d
    float* x;         // d   (current)
    float* x2;        // d   (second buffer, used by the fused job)
    float* h;         // d
    float* y;         // d
    float* part;      // 2 * G partial sums
    int d, L, G;
};

__device__ __forceinline__ void slice(const Model& m, int b, int& r0, int& r1) {
    r0 = (int)((long long)b * m.d / m.G);
    r1 = (int)((long long)(b + 1) * m.d / m.G);
}

// ---- the five jobs, each for one block ---------------------------------------------------------------
__device__ __forceinline__ void op_sumsq(const Model& m, const float* x, float* part, int b) {
    if (threadIdx.x == 0) {
        int r0, r1; slice(m, b, r0, r1);
        float s = 0.f;
        for (int i = r0; i < r1; ++i) s += x[i] * x[i];
        part[b] = s;
    }
}
__device__ __forceinline__ float rms_scale(const Model& m, const float* part) {
    float s = 0.f;
    for (int g = 0; g < m.G; ++g) s += part[g];
    return rsqrtf(s / (float)m.d + 1e-6f);
}
__device__ __forceinline__ void op_scale(const Model& m, int b) {
    if (threadIdx.x == 0) {
        int r0, r1; slice(m, b, r0, r1);
        float sc = rms_scale(m, m.part);
        for (int i = r0; i < r1; ++i) m.h[i] = m.x[i] * sc;
    }
}
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ void op_matvec(const Model& m, int layer, int b) {
    int r0, r1; slice(m, b, r0, r1);
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float* Wl = m.W + (size_t)layer * m.d * m.d;
    for (int row = r0 + warp; row < r1; row += WARPS) {
        const float* w = Wl + (size_t)row * m.d;
        float acc = 0.f;
        // each lane reads 4 neighbouring weights at a time (d is a multiple of 128)
        for (int j = lane * 4; j < m.d; j += 128) {
            float4 w4 = *(const float4*)(w + j), h4 = *(const float4*)(m.h + j);
            acc += w4.x * h4.x; acc += w4.y * h4.y; acc += w4.z * h4.z; acc += w4.w * h4.w;
        }
        acc = warp_sum(acc);
        if (lane == 0) m.y[row] = acc;
    }
}
__device__ __forceinline__ float silu(float v) { return v / (1.f + expf(-v)); }
__device__ __forceinline__ void op_silu(const Model& m, int b) {
    if (threadIdx.x == 0) {
        int r0, r1; slice(m, b, r0, r1);
        for (int i = r0; i < r1; ++i) m.y[i] = silu(m.y[i]);
    }
}
__device__ __forceinline__ void op_add(const Model& m, int b) {
    if (threadIdx.x == 0) {
        int r0, r1; slice(m, b, r0, r1);
        for (int i = r0; i < r1; ++i) m.x[i] = m.x[i] + m.y[i];
    }
}
// scale + matvec + silu + add in one job. Reads xin, writes xout.
// The partial sums alternate between two buffers by layer, so a block that has moved on to the next
// layer's sumsq never overwrites sums that a slower block is still reading.
__device__ __forceinline__ void op_fused(const Model& m, const float* xin, float* xout, int layer, int b) {
    const float* part = m.part + (layer & 1) * m.G;
    int r0, r1; slice(m, b, r0, r1);
    int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float sc = rms_scale(m, part);
    const float* Wl = m.W + (size_t)layer * m.d * m.d;
    for (int row = r0 + warp; row < r1; row += WARPS) {
        const float* w = Wl + (size_t)row * m.d;
        float acc = 0.f;
        for (int j = lane * 4; j < m.d; j += 128) {
            float4 w4 = *(const float4*)(w + j), x4 = *(const float4*)(xin + j);
            float h0 = x4.x * sc, h1 = x4.y * sc, h2 = x4.z * sc, h3 = x4.w * sc;
            acc += w4.x * h0; acc += w4.y * h1; acc += w4.z * h2; acc += w4.w * h3;
        }
        acc = warp_sum(acc);
        if (lane == 0) xout[row] = xin[row] + silu(acc);
    }
}

__global__ void k_empty() {}

// ---- the grid barrier ----------------------------------------------------------------------------------
// Every block adds 1 to a shared counter when it finishes a job, then waits until all G blocks have done so.
__device__ __forceinline__ void barrier(unsigned long long* ctr, unsigned long long base, unsigned long long& passed, int G) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        atomicAdd(ctr, 1ull);
        ++passed;
        unsigned long long target = base + passed * (unsigned long long)G;
        while (*(volatile unsigned long long*)ctr < target) {}
        __threadfence();  // acquire side: without it, later loads may see data from before the other blocks' writes
    }
    __syncthreads();
}
__device__ __forceinline__ int jobs_per_layer(int mode) { return mode == 2 ? 2 : 5; }
__device__ __forceinline__ void run_job(const Model& m, int mode, int job, int b) {
    if (mode == 2) {
        int l = job >> 1;
        const float* xin = (l & 1) ? m.x2 : m.x; float* xout = (l & 1) ? m.x : m.x2;
        if ((job & 1) == 0) op_sumsq(m, xin, m.part + (l & 1) * m.G, b);
        else op_fused(m, xin, xout, l, b);
        return;
    }
    int l = job / 5;
    switch (job % 5) {
        case 0: op_sumsq(m, m.x, m.part, b); break;
        case 1: op_scale(m, b); break;
        case 2: op_matvec(m, l, b); break;
        case 3: op_silu(m, b); break;
        default: op_add(m, b); break;
    }
}
// does the job after `job` read something another block wrote during `job`?
__device__ __forceinline__ bool needs_barrier(int mode, int job) {
    if (mode == 0) return true;
    if (mode == 2) return (job & 1) == 0;          // after sumsq: the merged job reads every block's partial sum
    int op = job % 5; return op == 0 || op == 1;   // after sumsq and after scale
}
// ---- the one kernel: runs jobs s0 .. s0+ns-1 -----------------------------------------------------------
// The counter never resets. *basecell holds its value at the start of this launch; block 0 advances it
// for the next launch.
__global__ void k_run(Model m, unsigned long long* ctr, unsigned long long* basecell, int mode, int s0, int ns) {
    int b = blockIdx.x;
    unsigned long long passed = 0, base = 0;
    if (threadIdx.x == 0) base = *basecell;
    for (int job = s0; job < s0 + ns; ++job) {
        run_job(m, mode, job, b);
        if (job + 1 < s0 + ns && needs_barrier(mode, job)) barrier(ctr, base, passed, m.G);
        else __syncthreads();
    }
    if (b == 0 && threadIdx.x == 0 && passed) *basecell = base + passed * (unsigned long long)m.G;
}

// ---- fill weights and x on the GPU (a hash, so nothing is copied from the host) -------------------------
__device__ __forceinline__ float hash01(unsigned long long k) {
    k ^= k >> 33; k *= 0xff51afd7ed558ccdULL; k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ULL; k ^= k >> 33;
    return (float)(k >> 40) * (1.0f / 16777216.0f);
}
__global__ void k_fill(float* p, size_t n, float scale, unsigned long long seed) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) p[i] = (hash01(i + seed) - 0.5f) * 2.f * scale;
}

// ---- host ----------------------------------------------------------------------------------------------
static double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

struct Ctx { Model m; cudaStream_t s; unsigned long long* ctr; unsigned long long* basecell; };
static int total_jobs(const Model& m, int mode) { return (mode == 2 ? 2 : 5) * m.L; }
// launch the whole pass, `chunk` jobs per launch
static int launch_pass(Ctx& c, int mode, int chunk) {
    Model& m = c.m; int S = total_jobs(m, mode), n = 0;
    for (int s0 = 0; s0 < S; s0 += chunk, ++n) k_run<<<m.G, THREADS, 0, c.s>>>(m, c.ctr, c.basecell, mode, s0, std::min(chunk, S - s0));
    return n;
}
template <class F> static cudaGraphExec_t capture(Ctx& c, F f) {
    cudaGraph_t g; cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(c.s, cudaStreamCaptureModeGlobal));
    f();
    CK(cudaStreamEndCapture(c.s, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    CK(cudaGraphDestroy(g));
    return ge;
}
static void reset_x(Ctx& c) {
    k_fill<<<256, 256, 0, c.s>>>(c.m.x, (size_t)c.m.d, 1.0f, 777ull);
    CK(cudaStreamSynchronize(c.s));
}
static std::vector<float> g_ref;
// how: "stream" = the CPU launches each piece; "graph" = the launches are recorded once and replayed
static void bench(Ctx& c, int mode, int chunk, bool graph, int reps) {
    Model& m = c.m;
    int S = total_jobs(m, mode); if (chunk > S) chunk = S;
    int launches = (S + chunk - 1) / chunk;
    cudaGraphExec_t ge = nullptr;
    if (graph) ge = capture(c, [&] { launch_pass(c, mode, chunk); });
    auto run = [&] { if (graph) CK(cudaGraphLaunch(ge, c.s)); else launch_pass(c, mode, chunk); };
    for (int i = 0; i < 20; ++i) run();
    CK(cudaStreamSynchronize(c.s));
    std::vector<double> t;
    for (int i = 0; i < reps; ++i) { double a = now_us(); run(); CK(cudaStreamSynchronize(c.s)); t.push_back(now_us() - a); }
    double a = now_us();
    for (int i = 0; i < reps; ++i) run();
    CK(cudaStreamSynchronize(c.s));
    double pipelined = (now_us() - a) / reps;
    // correctness: one pass from the same starting x, compared with the first runner
    reset_x(c);
    run();
    CK(cudaStreamSynchronize(c.s));
    std::vector<float> out(m.d);
    const float* res = (mode == 2 && (m.L % 2 == 1)) ? m.x2 : m.x;
    CK(cudaMemcpy(out.data(), res, sizeof(float) * m.d, cudaMemcpyDeviceToHost));
    double maxdiff = 0; bool finite = true;
    if (g_ref.empty()) g_ref = out;
    for (int i = 0; i < m.d; ++i) { if (!std::isfinite(out[i])) finite = false; maxdiff = std::max(maxdiff, (double)std::fabs(out[i] - g_ref[i])); }
    double bytes = (double)m.L * m.d * m.d * 4.0;
    std::sort(t.begin(), t.end());
    printf("{\"runner\":\"run\",\"mode\":%d,\"jobs\":%d,\"jobs_per_launch\":%d,\"launches\":%d,\"how\":\"%s\",\"d\":%d,\"L\":%d,\"G\":%d,\"median_us\":%.2f,\"p10_us\":%.2f,\"p90_us\":%.2f,\"pipelined_us\":%.2f,\"weight_gb\":%.4f,\"gb_per_s\":%.1f,\"maxdiff_vs_ref\":%.3g,\"finite\":%s,\"x0\":%.6f}\n",
           mode, S, chunk, launches, graph ? "graph" : "stream", m.d, m.L, m.G, t[t.size() / 2], t[t.size() / 10], t[t.size() * 9 / 10], pipelined, bytes / 1e9,
           bytes / 1e9 / (pipelined * 1e-6), maxdiff, finite ? "true" : "false", out[0]);
    fflush(stdout);
    if (ge) CK(cudaGraphExecDestroy(ge));
}

int main(int argc, char** argv) {
    int d = argc > 1 ? atoi(argv[1]) : 1024;
    int L = argc > 2 ? atoi(argv[2]) : 200;
    int G = argc > 3 ? atoi(argv[3]) : 132;
    int reps = argc > 4 ? atoi(argv[4]) : 100;
    if (d % 128) { fprintf(stderr, "d must be a multiple of 128\n"); return 1; }
    Ctx c; Model& m = c.m; m.d = d; m.L = L; m.G = G;
    CK(cudaStreamCreate(&c.s));
    float* W; size_t nW = (size_t)L * d * d;
    CK(cudaMalloc(&W, nW * sizeof(float)));
    CK(cudaMalloc(&m.x, d * sizeof(float))); CK(cudaMalloc(&m.x2, d * sizeof(float)));
    CK(cudaMalloc(&m.h, d * sizeof(float))); CK(cudaMalloc(&m.y, d * sizeof(float)));
    CK(cudaMalloc(&m.part, 2 * G * sizeof(float)));
    CK(cudaMalloc(&c.ctr, sizeof(unsigned long long))); CK(cudaMemset(c.ctr, 0, sizeof(unsigned long long)));
    CK(cudaMalloc(&c.basecell, sizeof(unsigned long long))); CK(cudaMemset(c.basecell, 0, sizeof(unsigned long long)));
    k_fill<<<1024, 256, 0, c.s>>>(W, nW, 1.0f / sqrtf((float)d), 12345ull);
    CK(cudaStreamSynchronize(c.s));
    m.W = W;
    reset_x(c);

    // the price of a launch, with no work at all
    {
        int N = 1000;
        cudaGraphExec_t ge = capture(c, [&] { for (int i = 0; i < N; ++i) k_empty<<<G, THREADS, 0, c.s>>>(); });
        for (int w = 0; w < 20; ++w) { for (int i = 0; i < N; ++i) k_empty<<<G, THREADS, 0, c.s>>>(); CK(cudaStreamSynchronize(c.s)); CK(cudaGraphLaunch(ge, c.s)); CK(cudaStreamSynchronize(c.s)); }
        std::vector<double> ts, tg, t1;
        for (int r = 0; r < 50; ++r) {
            double a = now_us();
            for (int i = 0; i < N; ++i) k_empty<<<G, THREADS, 0, c.s>>>();
            CK(cudaStreamSynchronize(c.s));
            ts.push_back((now_us() - a) / N);
            a = now_us();
            CK(cudaGraphLaunch(ge, c.s));
            CK(cudaStreamSynchronize(c.s));
            tg.push_back((now_us() - a) / N);
            a = now_us();
            k_empty<<<G, THREADS, 0, c.s>>>();
            CK(cudaStreamSynchronize(c.s));
            t1.push_back(now_us() - a);
        }
        printf("{\"runner\":\"empty\",\"d\":%d,\"L\":%d,\"G\":%d,\"n\":%d,\"stream_us_per_launch\":%.3f,\"graph_us_per_launch\":%.3f,\"single_launch_and_wait_us\":%.3f}\n", d, L, G, N, median(ts), median(tg), median(t1));
        fflush(stdout);
    }

    int S5 = 5 * L, S2 = 2 * L;
    // five jobs per layer, needed barriers only (mode 1): cut into ever larger pieces
    bench(c, 1, 1, false, reps);                       // every job its own launch, launched by the CPU
    bench(c, 1, 1, true, reps);                        // every job its own launch, replayed as a CUDA graph
    for (int chunk : {5, 25, 100, 500}) if (chunk < S5) bench(c, 1, chunk, true, reps);
    bench(c, 1, S5, false, reps);                      // one launch: the megakernel
    bench(c, 0, S5, false, reps);                      // one launch, but a barrier where every launch used to be
    // merged job (mode 2)
    bench(c, 2, 1, false, reps);
    bench(c, 2, 1, true, reps);
    for (int chunk : {2, 10, 40, 200}) if (chunk < S2) bench(c, 2, chunk, true, reps);
    bench(c, 2, S2, false, reps);
    return 0;
}

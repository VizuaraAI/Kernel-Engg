# okc: problem=muse_bf16_proj
"""Router lab, round 1: r10_cluster with a new router.

Every layer but the router runs r10's code unchanged (copied; its extension is compiled here under a new name).
The router:
- 1 token: `fm`, the FP32 weights as given, FP32 FMAs on CUDA cores, one row of W per block and all of k, so
  there is no cross-block reduction at all (256 blocks of 16 warps; warps split k and add in shared memory).
- 2-32 tokens: `rt`, r10's cluster of blocks over slices of k, but with ONE cluster barrier (arrived at the start,
  waited at the end) and the partial sums pushed from registers with st.async into the owning block's shared
  memory, which waits on its own mbarrier: no second cluster.sync and no chain of remote loads.
- 33+ tokens: `rkw`, no cluster (clusters of 16 fit on only 7 of the H200's 8 GPCs, so 8 clusters always doubled
  up on one GPC). k is split over plain blocks of 64-128 rows x 64-128 tokens; each block copies ALL of its W slice
  and x slice into shared memory with cp.async before any math (one DRAM round trip instead of a chain of them),
  writes its FP32 partial to an L2-resident workspace, and a small second kernel adds the k slices, launched with
  programmatic dependent launch (the trigger after the main loop at 128 tokens).
Both keep r10's packing of W (hi and lo in mma.sync m16n8k16 A-register order) and two mma.sync into one FP32 sum.
"""

import os

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline

os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0")

CPP = ("torch::Tensor proj_sk(torch::Tensor x, torch::Tensor wp, int64_t n, int64_t planes, torch::Tensor ws,"
       " torch::Tensor cnt, int64_t ug, int64_t warps);\n"
       "torch::Tensor proj_cta(torch::Tensor x, torch::Tensor wp, int64_t n, int64_t planes, int64_t ug, int64_t tile,"
       " int64_t s);\n"
       "torch::Tensor router(torch::Tensor x, torch::Tensor wp, int64_t s, int64_t wpc, int64_t ug);")

CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

constexpr int WPB = 4;            // warps per block

__device__ __forceinline__ void mma16816(float (&d)[4], const uint4& a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

// A batch is UG groups; a group is 4 pieces of W (64 columns of k) and, for each tile of 8 tokens,
// the 16 values of x this lane needs for those 4 pieces: two 16-byte loads.
template <int P, int MT, int UG>
struct Batch {
    uint4 a[UG][4][P];
    uint4 b[UG][MT][2];
};

template <int P, int MT, int UG>
__device__ __forceinline__ void load_batch(Batch<P, MT, UG>& bt, const uint4* __restrict__ ap,
                                           const __nv_bfloat16* __restrict__ x, int M, int K, int grp, int g, int q) {
#pragma unroll
    for (int gg = 0; gg < UG; ++gg) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int p = 0; p < P; ++p)
                bt.a[gg][j][p] = __ldcs(ap + ((size_t)((grp + gg) * 4 + j) * P + p) * 32);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int m = mt * 8 + g;
            if (m < M) {
                const uint4* xr = reinterpret_cast<const uint4*>(x + (size_t)m * K + (size_t)(grp + gg) * 64 + 16 * q);
                bt.b[gg][mt][0] = __ldg(xr);
                bt.b[gg][mt][1] = __ldg(xr + 1);
            } else {
                bt.b[gg][mt][0] = make_uint4(0u, 0u, 0u, 0u);
                bt.b[gg][mt][1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
}

// Piece j of a group uses this lane's x values 4j .. 4j+3: (4j, 4j+1) as b0 and (4j+2, 4j+3) as b1.
template <int P, int MT, int UG>
__device__ __forceinline__ void mma_batch(float (&d)[MT][4], const Batch<P, MT, UG>& bt) {
#pragma unroll
    for (int gg = 0; gg < UG; ++gg)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const uint4& c = bt.b[gg][mt][j >> 1];
                const uint32_t b0 = (j & 1) ? c.z : c.x;
                const uint32_t b1 = (j & 1) ? c.w : c.y;
#pragma unroll
                for (int p = 0; p < P; ++p) mma16816(d[mt], bt.a[gg][j][p], b0, b1);
            }
}

// The warp whose stretch holds group X: the largest w with floor(w * T / W) <= X.
__device__ __forceinline__ long long warp_of(long long X, long long W, long long T) { return ((X + 1) * W - 1) / T; }

template <bool F32> __device__ __forceinline__ void put(void* out, size_t i, float v);
template <> __device__ __forceinline__ void put<true>(void* out, size_t i, float v) { ((float*)out)[i] = v; }
template <> __device__ __forceinline__ void put<false>(void* out, size_t i, float v) { ((__nv_bfloat16*)out)[i] = __float2bfloat16(v); }

template <int P, int MT, int UG, bool F32>
__global__ void __launch_bounds__(WPB * 32) proj_tc(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
                                                    float* __restrict__ ws, int* __restrict__ cnt, void* __restrict__ out,
                                                    int M, int N, int K) {
    const int lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3;
    const int KG = K / 64;                                        // groups per n-block
    const long long T = (long long)(N / 16) * KG;
    const long long W = (long long)gridDim.x * WPB;
    const long long wid = (long long)blockIdx.x * WPB + (threadIdx.x >> 5);
    long long s = wid * T / W;
    const long long e = (wid + 1) * T / W;
    while (s < e) {
        const int nb = (int)(s / KG);
        const int g0 = (int)(s - (long long)nb * KG);
        const int g1 = (int)min((long long)KG, g0 + (e - s));
        const uint4* ap = wp + (size_t)nb * KG * 4 * P * 32 + lane;
        float d[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) d[mt][0] = d[mt][1] = d[mt][2] = d[mt][3] = 0.0f;

        int grp = g0;
        const int nfull = (g1 - g0) / UG;
        Batch<P, MT, UG> b0, b1;
        if (nfull > 0) load_batch(b0, ap, x, M, K, grp, g, q);
        int i = 0;
        for (; i + 2 <= nfull; i += 2) {
            load_batch(b1, ap, x, M, K, grp + UG, g, q);      // the next batch is on the way ...
            mma_batch(d, b0);                                  // ... while this one is multiplied
            if (i + 2 < nfull) load_batch(b0, ap, x, M, K, grp + 2 * UG, g, q);
            mma_batch(d, b1);
            grp += 2 * UG;
        }
        if (i < nfull) { mma_batch(d, b0); grp += UG; }
        for (; grp < g1; ++grp) {
            Batch<P, MT, 1> bs;
            load_batch(bs, ap, x, M, K, grp, g, q);
            mma_batch(d, bs);
        }

        // d[mt]: rows n = nb*16 + g (+8), tokens m = mt*8 + 2q (+1)
        const int n = nb * 16 + g;
        if (g0 == 0 && g1 == KG) {                    // the whole n-block was ours: write it out
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int m = mt * 8 + 2 * q;
                if (m < M) { put<F32>(out, (size_t)m * N + n, d[mt][0]); put<F32>(out, (size_t)m * N + n + 8, d[mt][2]); }
                if (m + 1 < M) { put<F32>(out, (size_t)(m + 1) * N + n, d[mt][1]); put<F32>(out, (size_t)(m + 1) * N + n + 8, d[mt][3]); }
            }
        } else {
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int m = mt * 8 + 2 * q;
                if (m < M) { atomicAdd(&ws[(size_t)m * N + n], d[mt][0]); atomicAdd(&ws[(size_t)m * N + n + 8], d[mt][2]); }
                if (m + 1 < M) { atomicAdd(&ws[(size_t)(m + 1) * N + n], d[mt][1]); atomicAdd(&ws[(size_t)(m + 1) * N + n + 8], d[mt][3]); }
            }
            __threadfence();
            __syncwarp();
            int last = 0;
            if (lane == 0) {
                const int arrivals = (int)(warp_of((long long)(nb + 1) * KG - 1, W, T) - warp_of((long long)nb * KG, W, T) + 1);
                last = atomicAdd(&cnt[nb], 1) == arrivals - 1;
            }
            last = __shfl_sync(0xffffffffu, last, 0);
            if (last) {                                // every sum for this n-block is in
                __threadfence();
                for (int i2 = lane; i2 < 16 * M; i2 += 32) {
                    const size_t idx = (size_t)(i2 >> 4) * N + nb * 16 + (i2 & 15);
                    put<F32>(out, idx, __ldcg(ws + idx));
                    __stcg(ws + idx, 0.0f);
                }
                if (lane == 0) cnt[nb] = 0;
            }
        }
        s += g1 - g0;
    }
}

template <int P, int MT, int UG, bool F32>
void launch(const torch::Tensor& wp, const __nv_bfloat16* x, float* ws, int* cnt, void* out, int M, int N, int K, int warps) {
    const long long T = (long long)(N / 16) * (K / 64);
    const int blocks = (int)std::max<long long>(1, std::min<long long>((warps + WPB - 1) / WPB, T / WPB));
    proj_tc<P, MT, UG, F32><<<blocks, WPB * 32, 0, at::cuda::getCurrentCUDAStream()>>>(
        (const uint4*)wp.data_ptr(), x, ws, cnt, out, M, N, K);
}

// Register budget: two batches in flight, so fewer groups per batch as the token tiles grow.
template <int P, int MT, bool F32>
void pick(int ug, const torch::Tensor& wp, const __nv_bfloat16* x, float* ws, int* cnt, void* out, int M, int N, int K, int warps) {
    if (MT == 1 && P == 1 && ug >= 4) launch<P, MT, 4, F32>(wp, x, ws, cnt, out, M, N, K, warps);
    else if (MT <= 2 && ug >= 2) launch<P, MT, 2, F32>(wp, x, ws, cnt, out, M, N, K, warps);
    else launch<P, MT, 1, F32>(wp, x, ws, cnt, out, M, N, K, warps);
}

template <int P, bool F32>
void run(const torch::Tensor& x, const torch::Tensor& wp, float* ws, int* cnt, void* out, size_t esize,
         int M, int N, int K, int ug, int warps) {
    for (int m0 = 0; m0 < M; m0 += 32) {      // 32 tokens a pass
        const int mm = std::min(32, M - m0);
        const __nv_bfloat16* xp = (const __nv_bfloat16*)x.data_ptr() + (size_t)m0 * K;
        void* op = (char*)out + (size_t)m0 * N * esize;
        if (mm <= 8) pick<P, 1, F32>(ug, wp, xp, ws, cnt, op, mm, N, K, warps);
        else if (mm <= 16) pick<P, 2, F32>(ug, wp, xp, ws, cnt, op, mm, N, K, warps);
        else pick<P, 4, F32>(ug, wp, xp, ws, cnt, op, mm, N, K, warps);
    }
}

torch::Tensor proj_sk(torch::Tensor x, torch::Tensor wp, int64_t n, int64_t planes, torch::Tensor ws, torch::Tensor cnt,
                   int64_t ug, int64_t warps) {
    const int M = x.size(0), K = x.size(1), N = (int)n;
    if (planes == 2) {
        auto out = torch::empty({M, N}, x.options().dtype(torch::kFloat32));
        run<2, true>(x, wp, ws.data_ptr<float>(), cnt.data_ptr<int>(), out.data_ptr(), 4, M, N, K, (int)ug, (int)warps);
        return out;
    }
    auto out = torch::empty({M, N}, x.options());
    run<1, false>(x, wp, ws.data_ptr<float>(), cnt.data_ptr<int>(), out.data_ptr(), 2, M, N, K, (int)ug, (int)warps);
    return out;
}

// ---- one block for every 16 (or 32) rows of W: its warps split k and add up in shared memory

template <int P, int MT, int UG, int NBW>
struct TBatch {
    uint4 a[UG][4][NBW][P];
    uint4 b[UG][MT][2];
};

template <int P, int MT, int UG, int NBW>
__device__ __forceinline__ void load_tbatch(TBatch<P, MT, UG, NBW>& bt, const uint4* __restrict__ ap, size_t nb_stride,
                                            const __nv_bfloat16* __restrict__ x, int M, int K, int grp, int g, int q) {
#pragma unroll
    for (int gg = 0; gg < UG; ++gg) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int w = 0; w < NBW; ++w)
#pragma unroll
                for (int p = 0; p < P; ++p)
                    bt.a[gg][j][w][p] = __ldcs(ap + w * nb_stride + ((size_t)((grp + gg) * 4 + j) * P + p) * 32);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int m = mt * 8 + g;
            if (m < M) {
                const uint4* xr = reinterpret_cast<const uint4*>(x + (size_t)m * K + (size_t)(grp + gg) * 64 + 16 * q);
                bt.b[gg][mt][0] = __ldg(xr);
                bt.b[gg][mt][1] = __ldg(xr + 1);
            } else {
                bt.b[gg][mt][0] = make_uint4(0u, 0u, 0u, 0u);
                bt.b[gg][mt][1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
}

template <int P, int MT, int UG, int NBW>
__device__ __forceinline__ void mma_tbatch(float (&d)[NBW][MT][4], const TBatch<P, MT, UG, NBW>& bt) {
#pragma unroll
    for (int gg = 0; gg < UG; ++gg)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const uint4& c = bt.b[gg][mt][j >> 1];
                const uint32_t b0 = (j & 1) ? c.z : c.x;
                const uint32_t b1 = (j & 1) ? c.w : c.y;
#pragma unroll
                for (int w = 0; w < NBW; ++w)
#pragma unroll
                    for (int p = 0; p < P; ++p) mma16816(d[w][mt], bt.a[gg][j][w][p], b0, b1);
            }
}

// Block b owns rows 16*NBW*b .. +16*NBW. Its S warps take equal stretches of the K/64 groups for all
// NBW blocks of 16 rows (each piece of x meets NBW pieces of W), and add their FP32 sums in shared memory.
template <int P, int MT, int UG, int NBW, int S, bool DB, bool F32>
__global__ void __launch_bounds__(S * 32) proj_cta(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
                                                   void* __restrict__ out, int M, int N, int K) {
    __shared__ float red[S][NBW * MT * 4][32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, q = lane & 3;
    const int KG = K / 64;
    const size_t nb_stride = (size_t)KG * 4 * P * 32;
    const int g0 = warp * KG / S, g1 = (warp + 1) * KG / S;
    const uint4* ap = wp + (size_t)blockIdx.x * NBW * nb_stride + lane;
    float d[NBW][MT][4];
#pragma unroll
    for (int w = 0; w < NBW; ++w)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) d[w][mt][0] = d[w][mt][1] = d[w][mt][2] = d[w][mt][3] = 0.0f;
    int grp = g0;
    if constexpr (DB) {
        const int nfull = (g1 - g0) / UG;
        TBatch<P, MT, UG, NBW> b0, b1;
        if (nfull > 0) load_tbatch(b0, ap, nb_stride, x, M, K, grp, g, q);
        int i = 0;
        for (; i + 2 <= nfull; i += 2) {
            load_tbatch(b1, ap, nb_stride, x, M, K, grp + UG, g, q);
            mma_tbatch(d, b0);
            if (i + 2 < nfull) load_tbatch(b0, ap, nb_stride, x, M, K, grp + 2 * UG, g, q);
            mma_tbatch(d, b1);
            grp += 2 * UG;
        }
        if (i < nfull) { mma_tbatch(d, b0); grp += UG; }
    } else {
        for (; grp + UG <= g1; grp += UG) {
            TBatch<P, MT, UG, NBW> b0;
            load_tbatch(b0, ap, nb_stride, x, M, K, grp, g, q);
            mma_tbatch(d, b0);
        }
    }
    for (; grp < g1; ++grp) {
        TBatch<P, MT, 1, NBW> bs;
        load_tbatch(bs, ap, nb_stride, x, M, K, grp, g, q);
        mma_tbatch(d, bs);
    }
#pragma unroll
    for (int w = 0; w < NBW; ++w)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int c = 0; c < 4; ++c) red[warp][(w * MT + mt) * 4 + c][lane] = d[w][mt][c];
    __syncthreads();
    // every warp finishes a share of the outputs: entry e of red[*][e][lane]
    for (int e = warp; e < NBW * MT * 4; e += S) {
        float t = 0.0f;
#pragma unroll
        for (int w2 = 0; w2 < S; ++w2) t += red[w2][e][lane];
        const int c = e & 3, mt = (e >> 2) % MT, w = (e >> 2) / MT;
        const int n = (blockIdx.x * NBW + w) * 16 + g + ((c & 2) ? 8 : 0);
        const int m = mt * 8 + 2 * q + (c & 1);
        if (m < M) put<F32>(out, (size_t)m * N + n, t);
    }
}

template <int P, int MT, int UG, int NBW, bool DB, bool F32>
void launch_s(int s, const torch::Tensor& wp, const __nv_bfloat16* x, void* out, int M, int N, int K) {
    auto st = at::cuda::getCurrentCUDAStream();
    const uint4* w = (const uint4*)wp.data_ptr();
    const int blocks = N / (16 * NBW);
    switch (s) {
        case 2: proj_cta<P, MT, UG, NBW, 2, DB, F32><<<blocks, 64, 0, st>>>(w, x, out, M, N, K); break;
        case 4: proj_cta<P, MT, UG, NBW, 4, DB, F32><<<blocks, 128, 0, st>>>(w, x, out, M, N, K); break;
        case 8: proj_cta<P, MT, UG, NBW, 8, DB, F32><<<blocks, 256, 0, st>>>(w, x, out, M, N, K); break;
        default:   // 16 warps' sums for 2 blocks x 32 tokens would need 64 KB of shared memory; use 8 warps there
            if constexpr (NBW * MT <= 4) proj_cta<P, MT, UG, NBW, 16, DB, F32><<<blocks, 512, 0, st>>>(w, x, out, M, N, K);
            else proj_cta<P, MT, UG, NBW, 8, DB, F32><<<blocks, 256, 0, st>>>(w, x, out, M, N, K);
            break;
    }
}

// tile = 1: up to 4 groups a batch, two batches in flight; tile = 2: two blocks of 16 rows a warp,
// one group a batch, two batches in flight up to 16 tokens and one at 32 (registers).
template <int P, int MT, bool F32>
void pick_cta(int ug, int tile, int s, const torch::Tensor& wp, const __nv_bfloat16* x, void* out, int M, int N, int K) {
    if (tile == 2) {
        if (MT <= 2) launch_s<P, MT, 1, 2, true, F32>(s, wp, x, out, M, N, K);
        else launch_s<P, MT, 1, 2, false, F32>(s, wp, x, out, M, N, K);
    } else if (MT == 1 && ug >= 4) launch_s<P, MT, 4, 1, true, F32>(s, wp, x, out, M, N, K);
    else if (MT <= 2 && ug >= 2) launch_s<P, MT, 2, 1, true, F32>(s, wp, x, out, M, N, K);
    else launch_s<P, MT, 1, 1, true, F32>(s, wp, x, out, M, N, K);
}

template <int P, bool F32>
void run_cta(const torch::Tensor& x, const torch::Tensor& wp, void* out, size_t esize, int M, int N, int K, int ug, int tile, int s) {
    for (int m0 = 0; m0 < M; m0 += 32) {
        const int mm = std::min(32, M - m0);
        const __nv_bfloat16* xp = (const __nv_bfloat16*)x.data_ptr() + (size_t)m0 * K;
        void* op = (char*)out + (size_t)m0 * N * esize;
        if (mm <= 8) pick_cta<P, 1, F32>(ug, tile, s, wp, xp, op, mm, N, K);
        else if (mm <= 16) pick_cta<P, 2, F32>(ug, tile, s, wp, xp, op, mm, N, K);
        else pick_cta<P, 4, F32>(ug, tile, s, wp, xp, op, mm, N, K);
    }
}

torch::Tensor proj_cta(torch::Tensor x, torch::Tensor wp, int64_t n, int64_t planes, int64_t ug, int64_t tile, int64_t s) {
    const int M = x.size(0), K = x.size(1), N = (int)n;
    if (planes == 2) {
        auto out = torch::empty({M, N}, x.options().dtype(torch::kFloat32));
        TORCH_CHECK(false, "the router runs the stream-K kernel, not the block kernel");
        return out;
    }
    auto out = torch::empty({M, N}, x.options());
    run_cta<1, false>(x, wp, out.data_ptr(), 2, M, N, K, (int)ug, (int)tile, (int)s);
    return out;
}

// ---- the router: a cluster of blocks per 16 rows, partial sums added through distributed shared memory

// Grid: x = the S slices of k (one cluster), y = blocks of 16 rows, z = groups of 32 tokens.
template <int MT, int UG, int WPC>
__global__ void __launch_bounds__(WPC * 32) router_cluster(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
                                                           float* __restrict__ out, int M, int N, int K) {
    constexpr int P = 2;                                   // hi and lo
    __shared__ float red[WPC][MT * 4][32];
    __shared__ float part[32 * 16];                        // this block's partial sums, [token][row]
    cg::cluster_group cluster = cg::this_cluster();
    const int S = (int)cluster.num_blocks();
    const int rank = (int)cluster.block_rank();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, q = lane & 3;
    const int nb = blockIdx.y, m0 = blockIdx.z * 32;
    const int Mt = min(32, M - m0);
    const __nv_bfloat16* xg = x + (size_t)m0 * K;
    const int KG = K / 64;
    const int c0 = rank * KG / S, c1 = (rank + 1) * KG / S;                 // this block's groups
    const int g0 = c0 + warp * (c1 - c0) / WPC, g1 = c0 + (warp + 1) * (c1 - c0) / WPC;   // this warp's
    const uint4* ap = wp + (size_t)nb * KG * 4 * P * 32 + lane;
    float d[MT][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) d[mt][0] = d[mt][1] = d[mt][2] = d[mt][3] = 0.0f;

    int grp = g0;
    const int nfull = (g1 - g0) / UG;
    Batch<P, MT, UG> b0, b1;
    if (nfull > 0) load_batch(b0, ap, xg, Mt, K, grp, g, q);
    int i = 0;
    for (; i + 2 <= nfull; i += 2) {
        load_batch(b1, ap, xg, Mt, K, grp + UG, g, q);
        mma_batch(d, b0);
        if (i + 2 < nfull) load_batch(b0, ap, xg, Mt, K, grp + 2 * UG, g, q);
        mma_batch(d, b1);
        grp += 2 * UG;
    }
    if (i < nfull) { mma_batch(d, b0); grp += UG; }
    for (; grp < g1; ++grp) {
        Batch<P, MT, 1> bs;
        load_batch(bs, ap, xg, Mt, K, grp, g, q);
        mma_batch(d, bs);
    }

    // 1) the block's warps add up in shared memory
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int c = 0; c < 4; ++c) red[warp][mt * 4 + c][lane] = d[mt][c];
    __syncthreads();
    for (int e = threadIdx.x; e < MT * 4 * 32; e += WPC * 32) {
        const int l2 = e & 31, mc = e >> 5, c = mc & 3, mt = mc >> 2;
        float t = 0.0f;
#pragma unroll
        for (int w = 0; w < WPC; ++w) t += red[w][mc][l2];
        const int row = (l2 >> 2) + ((c & 2) ? 8 : 0);
        const int tok = mt * 8 + 2 * (l2 & 3) + (c & 1);
        part[tok * 16 + row] = t;
    }
    // 2) the cluster's blocks add up through distributed shared memory
    cluster.sync();
    const int E = Mt * 16, e0 = rank * E / S, e1 = (rank + 1) * E / S;
    for (int e = e0 + threadIdx.x; e < e1; e += WPC * 32) {
        float t = 0.0f;
        for (int r = 0; r < S; ++r) t += cluster.map_shared_rank(part, r)[e];
        out[(size_t)(m0 + e / 16) * N + nb * 16 + (e % 16)] = t;
    }
    cluster.sync();                                        // keep this block's part alive until its peers have read it
}

template <int MT, int UG, int WPC>
void launch(int S, const uint4* wp, const __nv_bfloat16* x, float* out, int M, int N, int K) {
    static bool wide = false;
    if (S > 8 && !wide) {
        cudaFuncSetAttribute(router_cluster<MT, UG, WPC>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        wide = true;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(S, N / 16, (M + 31) / 32);
    cfg.blockDim = dim3(WPC * 32);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = S;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, router_cluster<MT, UG, WPC>, wp, x, out, M, N, K));
}

template <int MT>
void pick(int S, int wpc, int ug, const uint4* wp, const __nv_bfloat16* x, float* out, int M, int N, int K) {
    const bool two = ug >= 2 && MT <= 2;                   // two groups a batch only while registers allow
    switch (wpc) {
        case 2: two ? launch<MT, 2, 2>(S, wp, x, out, M, N, K) : launch<MT, 1, 2>(S, wp, x, out, M, N, K); break;
        case 4: two ? launch<MT, 2, 4>(S, wp, x, out, M, N, K) : launch<MT, 1, 4>(S, wp, x, out, M, N, K); break;
        default: two ? launch<MT, 2, 8>(S, wp, x, out, M, N, K) : launch<MT, 1, 8>(S, wp, x, out, M, N, K); break;
    }
}

torch::Tensor router(torch::Tensor x, torch::Tensor wp, int64_t s, int64_t wpc, int64_t ug) {
    const int M = x.size(0), K = x.size(1), N = wp.size(0) * 16;
    auto out = torch::empty({M, N}, x.options().dtype(torch::kFloat32));
    const auto* w = (const uint4*)wp.data_ptr();
    const auto* xp = (const __nv_bfloat16*)x.data_ptr();
    const int mt_tokens = std::min(32, M);
    if (mt_tokens <= 8) pick<1>((int)s, (int)wpc, (int)ug, w, xp, out.data_ptr<float>(), M, N, K);
    else if (mt_tokens <= 16) pick<2>((int)s, (int)wpc, (int)ug, w, xp, out.data_ptr<float>(), M, N, K);
    else pick<4>((int)s, (int)wpc, (int)ug, w, xp, out.data_ptr<float>(), M, N, K);
    return out;
}
"""

_ext = load_inline("okc_router_r10base_v1", CPP, cuda_sources=CUDA, functions=["proj_sk", "proj_cta", "router"],
                   extra_cuda_cflags=["-O3"], verbose=False)


# ---- the router (round 1): rt, rkw, fm (and rk, a sweep candidate), see the docstring

RT = [(4, 4, 1, 1, False, 4, 1, 8, 0), (4, 8, 1, 2, False, 4, 2, 4, 0), (4, 2, 1, 4, False, 2, 4, 2, 0), (4, 4, 1, 4, False, 2, 4, 2, 0)]   # (G, WK, WR, MTW, XS, NB, MI, DA, NS)
RK = [(4, 2, 4, 16, 3, 2)]   # (G, WK, WR, MTW, NB, MI)
RKW = [(8, 4, 8, 8), (4, 8, 16, 4), (8, 4, 8, 4)]   # (G, WR, MTW, MI)
FM = [(2, 1, 32)]   # (R, MAXM, WPC)

ROUTER_CPP = ("torch::Tensor rt(torch::Tensor x, torch::Tensor wp, int64_t vid, int64_t mode);\n"
              "torch::Tensor fm(torch::Tensor x, torch::Tensor w32, int64_t vid);\n"
              "torch::Tensor rk(torch::Tensor x, torch::Tensor wp, int64_t vid, int64_t pdl);\n"
              "torch::Tensor rkw(torch::Tensor x, torch::Tensor wp, int64_t vid, int64_t pdl);")

ROUTER_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <cstdio>

__device__ __forceinline__ void mma16816(float (&d)[4], const uint4& a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

// ===================== PTX helpers =====================
__device__ __forceinline__ uint32_t s2u(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint32_t cta_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r)); return r; }
__device__ __forceinline__ uint32_t mapa_u32(uint32_t a, uint32_t rank) {
    uint32_t r;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(rank));
    return r;
}
__device__ __forceinline__ void cl_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t cnt) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(bar), "r"(cnt) : "memory");
}
__device__ __forceinline__ void fence_init() { asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
__device__ __forceinline__ void mbar_expect(uint32_t bar, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ bool mbar_try(uint32_t bar, uint32_t parity) {
    uint32_t ok;
    asm volatile("{\n\t.reg .pred p;\n\t"
                 "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\n\t"
                 "selp.u32 %0, 1, 0, p;\n\t}\n"
                 : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
    return ok != 0;
}
__device__ __forceinline__ void st_async4(uint32_t raddr, const float4& v, uint32_t rbar) {
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
                 :: "r"(raddr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, uint32_t bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void cp_wait_dyn(int n) {
    switch (n) {
        case 0: cp_wait<0>(); break;   case 1: cp_wait<1>(); break;   case 2: cp_wait<2>(); break;
        case 3: cp_wait<3>(); break;   case 4: cp_wait<4>(); break;   case 5: cp_wait<5>(); break;
        case 6: cp_wait<6>(); break;   case 7: cp_wait<7>(); break;   case 8: cp_wait<8>(); break;
        case 9: cp_wait<9>(); break;   case 10: cp_wait<10>(); break; case 11: cp_wait<11>(); break;
        case 12: cp_wait<12>(); break; case 13: cp_wait<13>(); break; case 14: cp_wait<14>(); break;
        default: cp_wait<15>(); break;
    }
}

// ===================== rt: rows x tokens x k-slice per block, one-barrier st.async cluster reduction =====================
template <int MTW, bool XS>
struct Stage {
    uint4 a[8];                       // piece j, plane p at [2j + p]
    uint4 b[XS ? 1 : MTW][2];         // x for this group when it comes from global
};

template <int MTW, bool XS>
__device__ __forceinline__ void rt_load(Stage<MTW, XS>& st, const uint4* __restrict__ ap, const __nv_bfloat16* __restrict__ xg,
                                        int Mt, int gi, int g, int q) {
#pragma unroll
    for (int t = 0; t < 8; ++t) st.a[t] = __ldcs(ap + ((size_t)gi * 8 + t) * 32);
    if constexpr (!XS) {
#pragma unroll
        for (int mt = 0; mt < MTW; ++mt) {
            const int m = mt * 8 + g;
            if (m < Mt) {
                const uint4* xr = reinterpret_cast<const uint4*>(xg + (size_t)m * 8192 + (size_t)gi * 64 + 16 * q);
                st.b[mt][0] = __ldg(xr);
                st.b[mt][1] = __ldg(xr + 1);
            } else {
                st.b[mt][0] = make_uint4(0u, 0u, 0u, 0u);
                st.b[mt][1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
}

template <int MTW, bool XS, int MI, int DA, int LDS>
__device__ __forceinline__ void rt_mma(float (&d)[DA][MTW][4], const Stage<MTW, XS>& st, const __nv_bfloat16* xs_lane) {
#pragma unroll
    for (int mt0 = 0; mt0 < MTW; mt0 += MI) {
        uint4 b[MI][2];
#pragma unroll
        for (int mi = 0; mi < MI; ++mi) {
            if constexpr (XS) {
                const uint4* xr = reinterpret_cast<const uint4*>(xs_lane + (size_t)(mt0 + mi) * 8 * LDS);
                b[mi][0] = xr[0];
                b[mi][1] = xr[1];
            } else {
                b[mi][0] = st.b[mt0 + mi][0];
                b[mi][1] = st.b[mt0 + mi][1];
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int p = 0; p < 2; ++p)
#pragma unroll
                for (int mi = 0; mi < MI; ++mi) {
                    const uint4& c = b[mi][j >> 1];
                    mma16816(d[(j * 2 + p) % DA][mt0 + mi], st.a[j * 2 + p], (j & 1) ? c.z : c.x, (j & 1) ? c.w : c.y);
                }
    }
}

// Grid: x = S blocks of one cluster (slices of k), y = blocks of 16*WR rows, z = tiles of 8*MTW tokens.
// Warp (wr, wk): rows 16 wr .. +16 of the block, groups gbase + i*WK + wk for i < G.
// x staging in shared memory (XS): NS == 0 holds the block's whole slice [TOK][GC*64 (+8)]; 0 < NS < GC is a ring of
// NS chunks of 64 columns [NS][TOK][64 (+8)], refilled one chunk an iteration (WK must be 1).
template <int TOK, int LDS, int NT>
__device__ __forceinline__ void issue_x(__nv_bfloat16* base, const __nv_bfloat16* __restrict__ xg, int Mt, int col0) {
    for (int idx = threadIdx.x; idx < TOK * 8; idx += NT) {
        const int r = idx >> 3, pc = idx & 7;
        cp16(s2u(base + r * LDS + pc * 8), xg + (size_t)min(r, Mt - 1) * 8192 + col0 + pc * 8, r < Mt ? 16u : 0u);
    }
    cp_commit();
}

template <int G, int WK, int WR, int MTW, bool XS, int NB, int MI, int DA, int NS>
__global__ void __launch_bounds__(WK * WR * 32, 1) rt_kernel(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
                                                             float* __restrict__ out, int M, int N, int mode) {
    constexpr int KG = 128, NW = WK * WR, NT = NW * 32, GC = G * WK, S = KG / GC, TOK = 8 * MTW;
    constexpr bool RING = XS && NS > 0 && NS < GC;
    constexpr int U = 32 * MTW * WR, UO = U / S, NSLOT = S * WK, LDS = RING ? 72 : GC * 64 + 8;
    constexpr int NBUF = NB < G ? NB : G;
    static_assert(S * GC == KG && UO * S == U && S <= 16, "shape");
    static_assert(!RING || WK == 1, "the x ring takes one chunk an iteration");
    extern __shared__ __align__(16) unsigned char smem[];
    float4* recv = reinterpret_cast<float4*>(smem + 16);                                     // [NSLOT][UO]
    __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem + 16 + (size_t)NSLOT * UO * 16);  // [TOK][LDS]
    const uint32_t bar = s2u(smem);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, q = lane & 3;
    const int wk = warp % WK, wr = warp / WK;
    const int rank = (int)cta_rank();
    const int m0 = blockIdx.z * TOK;
    const int Mt = min(TOK, M - m0);
    const int nb = blockIdx.y * WR + wr;
    const int gbase = rank * GC;
    const __nv_bfloat16* xg = x + (size_t)m0 * 8192;

    if (threadIdx.x == 0) {
        mbar_init(bar, 1);
        mbar_expect(bar, (uint32_t)(NSLOT * UO * 16));
        fence_init();
    }
    cl_arrive_relaxed();                     // waited on only at the end: every block has started by then

    const uint4* ap = wp + (size_t)nb * KG * 8 * 32 + lane;
    Stage<MTW, XS> st[NBUF];
#pragma unroll
    for (int b = 0; b < NBUF; ++b) rt_load<MTW, XS>(st[b], ap, xg, Mt, gbase + b * WK + wk, g, q);

    if constexpr (XS) {                      // x after W is on its way: one commit group per 64 columns
        constexpr int PRE = RING ? NS : GC;
#pragma unroll 1
        for (int c = 0; c < PRE; ++c)
            issue_x<TOK, LDS, NT>(RING ? xs + c * TOK * LDS : xs + c * 64, xg, Mt, (gbase + c) * 64);
    }

    float d[DA][MTW][4];
#pragma unroll
    for (int a = 0; a < DA; ++a)
#pragma unroll
        for (int mt = 0; mt < MTW; ++mt) d[a][mt][0] = d[a][mt][1] = d[a][mt][2] = d[a][mt][3] = 0.0f;

#pragma unroll
    for (int i = 0; i < G; ++i) {
        if constexpr (RING) {
            const int hi = i == 0 ? min(GC - 1, NS - 1) : min(GC - 1, NS + i - 2);   // last chunk committed so far
            cp_wait_dyn(hi - i);
            __syncthreads();                 // chunk i visible; every warp is done with chunk i - 1
            if (i >= 1 && i - 1 + NS < GC)
                issue_x<TOK, LDS, NT>(xs + ((i - 1) % NS) * TOK * LDS, xg, Mt, (gbase + i - 1 + NS) * 64);
        } else if constexpr (XS) {
            cp_wait_dyn(GC - WK * (i + 1));
            __syncthreads();
        }
        const __nv_bfloat16* xl = RING ? xs + (i % NS) * TOK * LDS + g * LDS + 16 * q
                                       : xs + g * LDS + (i * WK + wk) * 64 + 16 * q;
        rt_mma<MTW, XS, MI, DA, LDS>(d, st[i % NBUF], xl);
        if (i + NBUF < G) rt_load<MTW, XS>(st[i % NBUF], ap, xg, Mt, gbase + (i + NBUF) * WK + wk, g, q);
    }

    float4 v[MTW];
#pragma unroll
    for (int mt = 0; mt < MTW; ++mt) {
        float4 t = make_float4(d[0][mt][0], d[0][mt][1], d[0][mt][2], d[0][mt][3]);
#pragma unroll
        for (int a = 1; a < DA; ++a) { t.x += d[a][mt][0]; t.y += d[a][mt][1]; t.z += d[a][mt][2]; t.w += d[a][mt][3]; }
        v[mt] = t;
    }

    if (mode == 1) {                         // timing probe: no reduction across the cluster (wrong output)
#pragma unroll
        for (int mt = 0; mt < MTW; ++mt) {
            const int row = nb * 16 + g, tok = m0 + mt * 8 + 2 * q;
            if (tok < M) { out[(size_t)tok * N + row] = v[mt].x; out[(size_t)tok * N + row + 8] = v[mt].z; }
            if (tok + 1 < M) { out[(size_t)(tok + 1) * N + row] = v[mt].y; out[(size_t)(tok + 1) * N + row + 8] = v[mt].w; }
        }
        cl_wait();
        return;
    }

    cl_wait();                               // every block's mbarrier is initialised
    const int slot = rank * WK + wk;
#pragma unroll
    for (int mt = 0; mt < MTW; ++mt) {       // unit u of the block's partial goes to block u / UO
        const int u = (mt * WR + wr) * 32 + lane;
        const int o = u / UO, ul = u - o * UO;
        st_async4(mapa_u32(s2u(recv + (size_t)slot * UO + ul), (uint32_t)o), v[mt], mapa_u32(bar, (uint32_t)o));
    }
    for (int it = 0; !mbar_try(bar, 0); ++it)  // all S*WK pieces of this block's units have landed
        if (it > (1 << 22)) break;           // never hang a container on a bug: a wrong answer shows in the checks

    constexpr int TPU0 = (NT / UO) < 1 ? 1 : (NT / UO);
    constexpr int TPU1 = TPU0 > 32 ? 32 : TPU0;
    constexpr int TPU = TPU1 > NSLOT ? NSLOT : TPU1;
    for (int base = threadIdx.x; base < UO * TPU; base += NT) {
        const int ul = base / TPU, sl = base - ul * TPU;
        float4 t = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 4
        for (int s = sl; s < NSLOT; s += TPU) {
            const float4 r = recv[(size_t)s * UO + ul];
            t.x += r.x; t.y += r.y; t.z += r.z; t.w += r.w;
        }
#pragma unroll
        for (int off = TPU / 2; off > 0; off >>= 1) {
            t.x += __shfl_down_sync(0xffffffffu, t.x, off, TPU);
            t.y += __shfl_down_sync(0xffffffffu, t.y, off, TPU);
            t.z += __shfl_down_sync(0xffffffffu, t.z, off, TPU);
            t.w += __shfl_down_sync(0xffffffffu, t.w, off, TPU);
        }
        if (sl == 0) {
            const int u = rank * UO + ul, ln = u & 31, w2 = (u >> 5) % WR, mt = (u >> 5) / WR;
            const int row = (blockIdx.y * WR + w2) * 16 + (ln >> 2), tok = m0 + mt * 8 + 2 * (ln & 3);
            if (tok < M) { out[(size_t)tok * N + row] = t.x; out[(size_t)tok * N + row + 8] = t.z; }
            if (tok + 1 < M) { out[(size_t)(tok + 1) * N + row] = t.y; out[(size_t)(tok + 1) * N + row + 8] = t.w; }
        }
    }
}

template <int G, int WK, int WR, int MTW, bool XS, int NB, int MI, int DA, int NS>
void rt_launch(const uint4* wp, const __nv_bfloat16* x, float* out, int M, int N, int mode) {
    constexpr int KG = 128, NT = WK * WR * 32, GC = G * WK, S = KG / GC, TOK = 8 * MTW;
    constexpr bool RING = XS && NS > 0 && NS < GC;
    constexpr int U = 32 * MTW * WR, UO = U / S, NSLOT = S * WK, LDS = RING ? 72 : GC * 64 + 8;
    constexpr size_t SMEM = 16 + (size_t)NSLOT * UO * 16 + (XS ? (size_t)TOK * LDS * 2 * (RING ? NS : 1) : 0);
    auto kern = rt_kernel<G, WK, WR, MTW, XS, NB, MI, DA, NS>;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(S, N / (16 * WR), (M + TOK - 1) / TOK);
    cfg.blockDim = dim3(NT);
    cfg.dynamicSmemBytes = SMEM;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = S;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    static bool ready = false;
    if (!ready) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM));
        if (S > 8) C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
        ready = true;
    }
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, wp, x, out, M, N, mode));
}


// ===================== rk: k split over plain blocks (no cluster), partials to an L2 workspace, summed by a 2nd kernel =====================
// rt_v2's profile: clusters of 16 fit on only 7 of the 8 GPCs, so 8 clusters always put two on one GPC, and every
// other SM ran one block of 4 warps. rk has no cluster: any grid shape, 8 warps a block, all SMs.
template <int G, int WK, int WR, int MTW, int NB, int MI>
__global__ void __launch_bounds__(WK * WR * 32, 1) rk_kernel(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
                                                             float4* __restrict__ ws, int M, int trig) {
    constexpr int KG = 128, NW = WK * WR, NT = NW * 32, GC = G * WK, KS = KG / GC, TOK = 8 * MTW;
    constexpr int U = 32 * MTW * WR, LDS = GC * 64 + 8;
    constexpr int NBUF = NB < G ? NB : G;
    static_assert(KS * GC == KG, "shape");
    if (trig == 0) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");   // sum kernel may get resident early
    extern __shared__ __align__(16) unsigned char smem[];
    __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem);   // [TOK][LDS]
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, q = lane & 3;
    const int wk = warp % WK, wr = warp / WK;
    const int ks = blockIdx.x;
    const int m0 = blockIdx.z * TOK;
    const int Mt = min(TOK, M - m0);
    const int nb = blockIdx.y * WR + wr;
    const int gbase = ks * GC;
    const __nv_bfloat16* xg = x + (size_t)m0 * 8192;

    const uint4* ap = wp + (size_t)nb * KG * 8 * 32 + lane;
    Stage<MTW, true> st[NBUF];
#pragma unroll
    for (int b = 0; b < NBUF; ++b) rt_load<MTW, true>(st[b], ap, xg, Mt, gbase + b * WK + wk, g, q);
#pragma unroll 1
    for (int c = 0; c < GC; ++c) issue_x<TOK, LDS, NT>(xs + c * 64, xg, Mt, (gbase + c) * 64);

    float d[1][MTW][4];
#pragma unroll
    for (int mt = 0; mt < MTW; ++mt) d[0][mt][0] = d[0][mt][1] = d[0][mt][2] = d[0][mt][3] = 0.0f;
#pragma unroll
    for (int i = 0; i < G; ++i) {
        cp_wait_dyn(GC - WK * (i + 1));
        __syncthreads();
        rt_mma<MTW, true, MI, 1, LDS>(d, st[i % NBUF], xs + g * LDS + (i * WK + wk) * 64 + 16 * q);
        if (i + NBUF < G) rt_load<MTW, true>(st[i % NBUF], ap, xg, Mt, gbase + (i + NBUF) * WK + wk, g, q);
    }
    if (trig == 1) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    float4* red = reinterpret_cast<float4*>(smem);                // [WK-1][WR][MTW][32], over x (done with it)
    if constexpr (WK > 1) {
        __syncthreads();
        if (wk > 0) {
#pragma unroll
            for (int mt = 0; mt < MTW; ++mt)
                red[(((wk - 1) * WR + wr) * MTW + mt) * 32 + lane] = make_float4(d[0][mt][0], d[0][mt][1], d[0][mt][2], d[0][mt][3]);
        }
        __syncthreads();
        if (wk > 0) return;
    }
    const size_t tile = (size_t)blockIdx.z * gridDim.y + blockIdx.y;
    float4* wsb = ws + (tile * KS + ks) * U;
#pragma unroll
    for (int mt = 0; mt < MTW; ++mt) {
        float4 t = make_float4(d[0][mt][0], d[0][mt][1], d[0][mt][2], d[0][mt][3]);
#pragma unroll
        for (int k2 = 1; k2 < WK; ++k2) {
            const float4 r = red[(((k2 - 1) * WR + wr) * MTW + mt) * 32 + lane];
            t.x += r.x; t.y += r.y; t.z += r.z; t.w += r.w;
        }
        wsb[(mt * WR + wr) * 32 + lane] = t;                     // unit u = (mt*WR + wr)*32 + lane: coalesced
    }
}

template <int WR, int MTW, int KS>
__global__ void __launch_bounds__(256) rk_sum(const float4* __restrict__ ws, float* __restrict__ out, int M, int N, int tiles) {
    asm volatile("griddepcontrol.wait;\n" ::: "memory");        // the partials are complete and visible
    constexpr int U = 32 * MTW * WR, TOK = 8 * MTW;
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= tiles * U) return;
    const int tile = i / U, u = i - tile * U;
    const float4* p = ws + (size_t)tile * KS * U + u;
    float4 t = p[0];
#pragma unroll
    for (int s = 1; s < KS; ++s) { const float4 r = p[(size_t)s * U]; t.x += r.x; t.y += r.y; t.z += r.z; t.w += r.w; }
    const int ny = N / (16 * WR), ty = tile % ny, tz = tile / ny;
    const int ln = u & 31, wr = (u >> 5) % WR, mt = (u >> 5) / WR;
    const int row = (ty * WR + wr) * 16 + (ln >> 2), tok = tz * TOK + mt * 8 + 2 * (ln & 3);
    if (tok < M) { out[(size_t)tok * N + row] = t.x; out[(size_t)tok * N + row + 8] = t.z; }
    if (tok + 1 < M) { out[(size_t)(tok + 1) * N + row] = t.y; out[(size_t)(tok + 1) * N + row + 8] = t.w; }
}

template <int G, int WK, int WR, int MTW, int NB, int MI>
void rk_launch(const uint4* wp, const __nv_bfloat16* x, float* out, int M, int N, int pdl, const at::TensorOptions& opt) {
    constexpr int KG = 128, NT = WK * WR * 32, GC = G * WK, KS = KG / GC, TOK = 8 * MTW;
    constexpr int U = 32 * MTW * WR, LDS = GC * 64 + 8;
    constexpr size_t SMEM = (size_t)TOK * LDS * 2;
    static_assert(SMEM >= (size_t)(WK > 1 ? WK - 1 : 0) * WR * MTW * 32 * 16, "reduction scratch fits over x");
    const int ty = N / (16 * WR), tz = (M + TOK - 1) / TOK, tiles = ty * tz;
    auto ws = torch::empty({(int64_t)tiles * KS * U * 4}, opt);
    auto k1 = rk_kernel<G, WK, WR, MTW, NB, MI>;
    auto k2 = rk_sum<WR, MTW, KS>;
    static bool ready = false;
    if (!ready) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(k1, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM));
        ready = true;
    }
    auto st = at::cuda::getCurrentCUDAStream();
    k1<<<dim3(KS, ty, tz), NT, SMEM, st>>>(wp, x, (float4*)ws.data_ptr<float>(), M, pdl == 2 ? 1 : 0);
    C10_CUDA_CHECK(cudaGetLastError());
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((tiles * U + 255) / 256);
    cfg.blockDim = dim3(256);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = st;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, k2, (const float4*)ws.data_ptr<float>(), out, M, N, tiles));
}


// ===================== rkw: rk with the block's whole W slice in shared memory, copied at the start =====================
// rk_v3 stays latency-bound: a warp's 8 groups of W come in 2 batches of 4 (registers), and under full load a DRAM
// round trip is long. Here every byte the block needs (W and x) is requested by cp.async before any math, in G commit
// groups (group i = W for k-group i of all WR row warps + x chunk i), so the block waits for one round trip.
template <int G, int WR, int MTW, int MI>
__global__ void __launch_bounds__(WR * 32, 1) rkw_kernel(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
                                                         float4* __restrict__ ws, int M, int trig) {
    constexpr int KG = 128, NT = WR * 32, KS = KG / G, TOK = 8 * MTW, U = 32 * MTW * WR, LDS = G * 64 + 8;
    static_assert(KS * G == KG, "shape");
    extern __shared__ __align__(16) unsigned char smem[];
    uint4* wsm = reinterpret_cast<uint4*>(smem);                                    // [WR][G][8][32]
    __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem + (size_t)WR * G * 8 * 32 * 16);   // [TOK][LDS]
    const int lane = threadIdx.x & 31, wr = threadIdx.x >> 5, g = lane >> 2, q = lane & 3;
    const int ks = blockIdx.x, m0 = blockIdx.z * TOK, Mt = min(TOK, M - m0), gbase = ks * G;
    const __nv_bfloat16* xg = x + (size_t)m0 * 8192;
    if (trig == 0) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#pragma unroll 1
    for (int i = 0; i < G; ++i) {
        for (int idx = threadIdx.x; idx < WR * 256; idx += NT) {    // W: WR pieces of 4 KB, contiguous in global
            const int w2 = idx >> 8, e = idx & 255;
            const int nb = blockIdx.y * WR + w2;
            cp16(s2u(wsm + ((size_t)(w2 * G + i) * 256 + e)), wp + ((size_t)(nb * KG + gbase + i) * 8) * 32 + e, 16u);
        }
        for (int idx = threadIdx.x; idx < TOK * 8; idx += NT) {     // x: TOK rows x 128 bytes
            const int r = idx >> 3, pc = idx & 7;
            cp16(s2u(xs + r * LDS + i * 64 + pc * 8), xg + (size_t)min(r, Mt - 1) * 8192 + (gbase + i) * 64 + pc * 8,
                 r < Mt ? 16u : 0u);
        }
        cp_commit();
    }
    float d[1][MTW][4];
#pragma unroll
    for (int mt = 0; mt < MTW; ++mt) d[0][mt][0] = d[0][mt][1] = d[0][mt][2] = d[0][mt][3] = 0.0f;
#pragma unroll
    for (int i = 0; i < G; ++i) {
        cp_wait_dyn(G - 1 - i);
        __syncthreads();
        Stage<MTW, true> st;
        const uint4* wl = wsm + (size_t)(wr * G + i) * 256 + lane;
#pragma unroll
        for (int t = 0; t < 8; ++t) st.a[t] = wl[t * 32];
        rt_mma<MTW, true, MI, 1, LDS>(d, st, xs + g * LDS + i * 64 + 16 * q);
    }
    if (trig == 1) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    const size_t tile = (size_t)blockIdx.z * gridDim.y + blockIdx.y;
    float4* wsb = ws + (tile * KS + ks) * U;
#pragma unroll
    for (int mt = 0; mt < MTW; ++mt)
        wsb[(mt * WR + wr) * 32 + lane] = make_float4(d[0][mt][0], d[0][mt][1], d[0][mt][2], d[0][mt][3]);
}

template <int G, int WR, int MTW, int MI>
void rkw_launch(const uint4* wp, const __nv_bfloat16* x, float* out, int M, int N, int pdl, const at::TensorOptions& opt) {
    constexpr int KG = 128, NT = WR * 32, KS = KG / G, TOK = 8 * MTW, U = 32 * MTW * WR, LDS = G * 64 + 8;
    constexpr size_t SMEM = (size_t)WR * G * 8 * 32 * 16 + (size_t)TOK * LDS * 2;
    const int ty = N / (16 * WR), tz = (M + TOK - 1) / TOK, tiles = ty * tz;
    auto ws = torch::empty({(int64_t)tiles * KS * U * 4}, opt);
    auto k1 = rkw_kernel<G, WR, MTW, MI>;
    auto k2 = rk_sum<WR, MTW, KS>;
    static bool ready = false;
    if (!ready) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(k1, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM));
        ready = true;
    }
    auto st = at::cuda::getCurrentCUDAStream();
    k1<<<dim3(KS, ty, tz), NT, SMEM, st>>>(wp, x, (float4*)ws.data_ptr<float>(), M, pdl == 2 ? 1 : 0);
    C10_CUDA_CHECK(cudaGetLastError());
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((tiles * U + 255) / 256);
    cfg.blockDim = dim3(256);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = st;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, k2, (const float4*)ws.data_ptr<float>(), out, M, N, tiles));
}

// ===================== fm: FP32 weights on CUDA cores, R rows per block, all of k =====================
template <int R, int MAXM, int WPC>
__global__ void __launch_bounds__(WPC * 32) fm_kernel(const float* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                                      float* __restrict__ out, int M, int N) {
    constexpr int K = 8192, KW = K / WPC, CH = KW / 128;
    __shared__ float red[WPC][R * MAXM];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int row0 = blockIdx.x * R;
    const int k0 = warp * KW + 4 * lane;
    float4 wv[CH][R];
#pragma unroll
    for (int c = 0; c < CH; ++c)
#pragma unroll
        for (int r = 0; r < R; ++r)
            wv[c][r] = __ldcs(reinterpret_cast<const float4*>(w + (size_t)(row0 + r) * K + k0 + 128 * c));
    float acc[R][MAXM];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < MAXM; ++t) acc[r][t] = 0.0f;
#pragma unroll
    for (int t = 0; t < MAXM; ++t) {
        if (t < M) {
#pragma unroll
            for (int c = 0; c < CH; ++c) {
                const uint2 xv = __ldg(reinterpret_cast<const uint2*>(x + (size_t)t * K + k0 + 128 * c));
                const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    float s = acc[r][t];
                    s = fmaf(wv[c][r].x, a.x, s);
                    s = fmaf(wv[c][r].y, a.y, s);
                    s = fmaf(wv[c][r].z, b.x, s);
                    s = fmaf(wv[c][r].w, b.y, s);
                    acc[r][t] = s;
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < MAXM; ++t)
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc[r][t] += __shfl_xor_sync(0xffffffffu, acc[r][t], off);
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int t = 0; t < MAXM; ++t) red[warp][r * MAXM + t] = acc[r][t];
    }
    __syncthreads();
    if (threadIdx.x < R * MAXM) {
        const int r = threadIdx.x / MAXM, t = threadIdx.x % MAXM;
        if (t < M) {
            float s = 0.0f;
#pragma unroll
            for (int w2 = 0; w2 < WPC; ++w2) s += red[w2][threadIdx.x];
            out[(size_t)t * N + row0 + r] = s;
        }
    }
}

template <int R, int MAXM, int WPC>
void fm_launch(const float* w, const __nv_bfloat16* x, float* out, int M, int N) {
    auto st = at::cuda::getCurrentCUDAStream();
    for (int m0 = 0; m0 < M; m0 += MAXM)
        fm_kernel<R, MAXM, WPC><<<N / R, WPC * 32, 0, st>>>(w, x + (size_t)m0 * 8192, out + (size_t)m0 * N, std::min(MAXM, M - m0), N);
    C10_CUDA_CHECK(cudaGetLastError());
}

torch::Tensor rt(torch::Tensor x, torch::Tensor wp, int64_t vid, int64_t mode) {
    const int M = x.size(0), N = wp.size(0) * 16;
    TORCH_CHECK(x.size(1) == 8192 && x.is_contiguous(), "router x");
    auto out = torch::empty({M, N}, x.options().dtype(torch::kFloat32));
    const auto* w = (const uint4*)wp.data_ptr();
    const auto* xp = (const __nv_bfloat16*)x.data_ptr();
    float* op = out.data_ptr<float>();
    switch (vid) {
        case 0: rt_launch<4, 4, 1, 1, false, 4, 1, 8, 0>(w, xp, op, M, N, (int)mode); break;
        case 1: rt_launch<4, 8, 1, 2, false, 4, 2, 4, 0>(w, xp, op, M, N, (int)mode); break;
        case 2: rt_launch<4, 2, 1, 4, false, 2, 4, 2, 0>(w, xp, op, M, N, (int)mode); break;
        case 3: rt_launch<4, 4, 1, 4, false, 2, 4, 2, 0>(w, xp, op, M, N, (int)mode); break;
        default: TORCH_CHECK(false, "unknown rt variant");
    }
    return out;
}

torch::Tensor rk(torch::Tensor x, torch::Tensor wp, int64_t vid, int64_t pdl) {
    const int M = x.size(0), N = wp.size(0) * 16;
    TORCH_CHECK(x.size(1) == 8192 && x.is_contiguous(), "router x");
    auto out = torch::empty({M, N}, x.options().dtype(torch::kFloat32));
    const auto* w = (const uint4*)wp.data_ptr();
    const auto* xp = (const __nv_bfloat16*)x.data_ptr();
    float* op = out.data_ptr<float>();
    const auto opt = x.options().dtype(torch::kFloat32);
    switch (vid) {
        case 0: rk_launch<4, 2, 4, 16, 3, 2>(w, xp, op, M, N, (int)pdl, opt); break;
        default: TORCH_CHECK(false, "unknown rk variant");
    }
    return out;
}

torch::Tensor rkw(torch::Tensor x, torch::Tensor wp, int64_t vid, int64_t pdl) {
    const int M = x.size(0), N = wp.size(0) * 16;
    TORCH_CHECK(x.size(1) == 8192 && x.is_contiguous(), "router x");
    auto out = torch::empty({M, N}, x.options().dtype(torch::kFloat32));
    const auto* w = (const uint4*)wp.data_ptr();
    const auto* xp = (const __nv_bfloat16*)x.data_ptr();
    float* op = out.data_ptr<float>();
    const auto opt = x.options().dtype(torch::kFloat32);
    switch (vid) {
        case 0: rkw_launch<8, 4, 8, 8>(w, xp, op, M, N, (int)pdl, opt); break;
        case 1: rkw_launch<4, 8, 16, 4>(w, xp, op, M, N, (int)pdl, opt); break;
        case 2: rkw_launch<8, 4, 8, 4>(w, xp, op, M, N, (int)pdl, opt); break;
        default: TORCH_CHECK(false, "unknown rkw variant");
    }
    return out;
}

torch::Tensor fm(torch::Tensor x, torch::Tensor w32, int64_t vid) {
    const int M = x.size(0), N = w32.size(0);
    TORCH_CHECK(x.size(1) == 8192 && x.is_contiguous(), "router x");
    auto out = torch::empty({M, N}, x.options().dtype(torch::kFloat32));
    const float* w = w32.data_ptr<float>();
    const auto* xp = (const __nv_bfloat16*)x.data_ptr();
    float* op = out.data_ptr<float>();
    switch (vid) {
        case 0: fm_launch<2, 1, 32>(w, xp, op, M, N); break;
        default: TORCH_CHECK(false, "unknown fm variant");
    }
    return out;
}

"""

_rx = load_inline("okc_router_rx_r1", ROUTER_CPP, cuda_sources=ROUTER_CUDA, functions=["rt", "fm", "rk", "rkw"],
                  extra_cuda_cflags=["-O3"], verbose=False)


@triton.jit
def _xwt(x_ptr, w_ptr, lo_ptr, out_ptr, M, N, K,
         BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SPLIT: tl.constexpr,
         TWO: tl.constexpr, ATOMIC: tl.constexpr):
    """out[M, N] (+)= x[M, K] @ W[N, K]^T over this program's slice of k (and + x @ lo^T for the router)."""
    pid = tl.program_id(0)
    sid = tl.program_id(1)
    num_m = tl.cdiv(M, BM)
    pid_m = pid % num_m                      # token tiles side by side: W leaves HBM once
    pid_n = pid // num_m
    kspan = K // SPLIT
    k0 = sid * kspan
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    xp = x_ptr + rm[:, None] * K + (k0 + rk)[None, :]
    wp = w_ptr + rn[None, :] * K + (k0 + rk)[:, None]
    lp = lo_ptr + rn[None, :] * K + (k0 + rk)[:, None]
    mm = rm[:, None] < M
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, kspan, BK):
        a = tl.load(xp, mask=mm, other=0.0)
        acc = tl.dot(a, tl.load(wp), acc)
        if TWO:
            acc = tl.dot(a, tl.load(lp), acc)
            lp += BK
        xp += BK
        wp += BK
    op = out_ptr + rm[:, None] * N + rn[None, :]
    if ATOMIC:
        tl.atomic_add(op, acc, mask=mm, sem="relaxed")
    else:
        tl.store(op, acc.to(out_ptr.dtype.element_ty), mask=mm)


def _triton(x, w, lo, n, cfg, out_f32):
    m, k = x.shape
    bm, bn, bk, split, warps, stages = cfg["bm"], cfg["bn"], cfg["bk"], cfg["split"], cfg["warps"], cfg["stages"]
    if split > 1:
        out = torch.zeros((m, n), device=x.device, dtype=torch.float32)
    else:
        out = torch.empty((m, n), device=x.device, dtype=torch.float32 if out_f32 else torch.bfloat16)
    grid = (triton.cdiv(m, bm) * (n // bn), split)
    _xwt[grid](x, w, lo if lo is not None else w, out, m, n, k, BM=bm, BN=bn, BK=bk, SPLIT=split,
               TWO=lo is not None, ATOMIC=split > 1, num_warps=warps, num_stages=stages)
    if split > 1 and not out_f32:
        return out.to(torch.bfloat16)
    return out


def pack(w):
    """W [N, K] BF16 -> [N/16, K/16, 32, 8]: mma.sync m16n8k16's A operand, lane by lane, with k shuffled
    inside every 64 columns so that piece j of a group uses columns 16q + 4j .. 16q + 4j + 3 for lane q."""
    n, k = w.shape
    t = w.reshape(n // 16, 16, k // 64, 64).permute(0, 2, 1, 3)       # [nb, group, row, column]
    lane = torch.arange(32, device=w.device)
    g, q = lane // 4, lane % 4
    rows = torch.stack([g, g, g + 8, g + 8, g, g, g + 8, g + 8], 1)
    pieces = []
    for j in range(4):
        c = 16 * q + 4 * j
        cols = torch.stack([c, c + 1, c, c + 1, c + 2, c + 3, c + 2, c + 3], 1)
        pieces.append(t[:, :, rows, cols])                                # [nb, group, 32, 8]
    return torch.stack(pieces, 2).reshape(n // 16, k // 16, 32, 8).contiguous()



def prepare(weights):
    state = {"packed": {}, "w": {}, "w_cat": {}}
    dev = weights["qkv_gate"].device
    for name, w in weights.items():
        if w.dtype == torch.float32:                 # the router: BF16 hi + lo, two mma.sync into one FP32 sum
            hi = w.to(torch.bfloat16)
            lo = (w - hi.float()).to(torch.bfloat16)
            state["packed"][name] = (torch.stack([pack(hi), pack(lo)], 2).contiguous(), 2)
            state["w"][name] = (hi.contiguous(), lo.contiguous())
            state["w_cat"][name] = torch.cat([hi, lo], 1).contiguous()
            state.setdefault("w32", {})[name] = w.contiguous()
        else:
            state["packed"][name] = (pack(w), 1)
            state["w"][name] = (w.contiguous(), None)
    state["ws"] = torch.zeros(32 * 8192, dtype=torch.float32, device=dev)
    state["cnt"] = torch.zeros(8192 // 16, dtype=torch.int32, device=dev)
    return state


def run(data, state, cfg):
    x, layer, n = data["x"], data["config"]["layer"], data["config"]["n"]
    path = cfg["path"]
    if path == "cta":
        wp, planes = state["packed"][layer]
        return _ext.proj_cta(x, wp, n, planes, cfg["ug"], cfg.get("tile", 1), cfg["s"])
    if path == "rt":                             # the router, round 1: one-barrier st.async cluster kernel
        return _rx.rt(x, state["packed"][layer][0], cfg["v"], 0)
    if path == "fm":                             # the router, round 1: FP32 FMA, rows per block, all of k
        return _rx.fm(x, state["w32"][layer], cfg["v"])
    if path == "rk":                             # the router, round 1: k split over plain blocks + PDL sum kernel
        return _rx.rk(x, state["packed"][layer][0], cfg["v"], cfg.get("pdl", 0))
    if path == "rkw":                            # the router, round 1: rk with the block's W in shared memory
        return _rx.rkw(x, state["packed"][layer][0], cfg["v"], cfg.get("pdl", 0))
    if path == "cluster":                        # the router over a cluster of thread blocks
        return _ext.router(x, state["packed"][layer][0], cfg["s"], cfg["wpc"], cfg["ug"])
    if path == "tc":
        wp, planes = state["packed"][layer]
        return _ext.proj_sk(x, wp, n, planes, state["ws"], state["cnt"], cfg["ug"], cfg["warps"])
    w, lo = state["w"][layer]
    if path == "triton":
        return _triton(x, w[:n], None if lo is None else lo[:n], n, cfg, lo is not None)
    if lo is None:                               # cuBLAS, the call SGLang makes
        return F.linear(x, w[:n])
    if path == "cublas_cat":                     # x @ hi^T + x @ lo^T as one product over [x, x] and [hi | lo]
        return torch.mm(torch.cat([x, x], 1), state["w_cat"][layer].t(), out_dtype=torch.float32)
    if x.shape[0] <= 8:                          # SGLang's router: FP32 up to 8 tokens, hi + lo above
        return F.linear(x.float(), state["w32"][layer])
    return torch.mm(x, w.t(), out_dtype=torch.float32) + torch.mm(x, lo.t(), out_dtype=torch.float32)


CONFIG = {       # (layer, m) -> config: r10's, with the router entries of round 1
    ('o', 1): {'path': 'cta', 'ug': 2, 's': 4},
    ('pooler', 1): {'path': 'cta', 'ug': 2, 's': 8},
    ('qkv_gate', 1): {'path': 'cta', 'ug': 1, 's': 8},
    ('router', 1): {'path': 'fm', 'v': 0},
    ('unpooler', 1): {'path': 'cta', 'ug': 2, 's': 16},
    ('o', 8): {'path': 'cta', 'ug': 2, 's': 4},
    ('pooler', 8): {'path': 'cta', 'ug': 2, 's': 8},
    ('qkv_gate', 8): {'path': 'cta', 'ug': 2, 's': 8},
    ('router', 8): {'path': 'rt', 'v': 0},
    ('unpooler', 8): {'path': 'cta', 'ug': 2, 's': 16},
    ('o', 16): {'path': 'cta', 'ug': 1, 's': 4},
    ('pooler', 16): {'path': 'cta', 'ug': 2, 's': 4},
    ('qkv_gate', 16): {'path': 'cta', 'ug': 1, 'tile': 2, 's': 16},
    ('router', 16): {'path': 'rt', 'v': 1},
    ('unpooler', 16): {'path': 'cta', 'ug': 1, 'tile': 1, 's': 4},
    ('o', 32): {'path': 'cublas'},
    ('pooler', 32): {'path': 'cta', 'ug': 2, 's': 4},
    ('qkv_gate', 32): {'path': 'cublas'},
    ('router', 32): {'path': 'rt', 'v': 2},
    ('unpooler', 32): {'path': 'cublas'},
    ('o', 128): {'path': 'cublas'},
    ('pooler', 128): {'path': 'cublas'},
    ('qkv_gate', 128): {'path': 'cublas'},
    ('router', 128): {'path': 'rkw', 'v': 0, 'pdl': 2},
    ('unpooler', 128): {'path': 'cublas'},
    ('o', 256): {'path': 'cublas'},
    ('pooler', 256): {'path': 'cublas'},
    ('qkv_gate', 256): {'path': 'cublas'},
    ('router', 256): {'path': 'rkw', 'v': 1, 'pdl': 0},
    ('unpooler', 256): {'path': 'cublas'},
}


ROUTER_BOUNDS = [(1, {'path': 'fm', 'v': 0}), (8, {'path': 'rt', 'v': 0}), (16, {'path': 'rt', 'v': 1}), (32, {'path': 'rt', 'v': 2}), (192, {'path': 'rkw', 'v': 0, 'pdl': 2}), (1073741824, {'path': 'rkw', 'v': 1, 'pdl': 0})]


def default(m, layer):
    if layer == "router":                        # any token count: the round-1 kernel for the nearest scored size
        return next(cfg for top, cfg in ROUTER_BOUNDS if m <= top)
    if m <= 32:
        return {"path": "tc", "ug": 1, "warps": 528} if layer == "router" else {"path": "cta", "ug": 2, "tile": 1, "s": 8}
    return {"path": "cublas"}


def kernel_fn(data, state):
    m, layer = data["config"]["m"], data["config"]["layer"]
    return run(data, state, CONFIG.get((layer, m)) or default(m, layer))


CANDIDATES = {32: [{'path': 'rt', 'v': 3}], 128: [{'path': 'rkw', 'v': 2, 'pdl': 2}, {'path': 'rkw', 'v': 0, 'pdl': 0}], 256: [{'path': 'rk', 'v': 0, 'pdl': 0}]}


def configs_for(m, layer):
    """harness/sweep.py: the entry's config for the shape, plus this round's candidates for the router."""
    base = CONFIG.get((layer, m)) or default(m, layer)
    return [base] + [c for c in CANDIDATES.get(m, []) if c != base] if layer == "router" else [base]

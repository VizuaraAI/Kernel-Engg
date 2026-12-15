# okc: problem=muse_bf16_proj
"""Rung 10. Hopper's thread-block clusters for the router.

The router has only 16 blocks of 16 rows, so rung 8's block-per-rows kernel would leave 116 SMs
idle, and rung 9 still ran it with rung 7's stream-K kernel, atomics and all. Here a cluster of
up to 16 thread blocks shares each block of rows, one slice of k each, so 16 x 16 = 256 blocks
keep the GPU busy. Each block adds up its own warps in shared memory. After cluster.sync(), every
block reads the other blocks' partial sums straight out of their shared memory (distributed shared
memory, new in Hopper) and finishes its share of the outputs: one launch, no atomics, no buffer.
Everything else is rung 9."""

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

_ext = load_inline("okc_r10_cluster", CPP, cuda_sources=CUDA, functions=["proj_sk", "proj_cta", "router"],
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


CONFIG = {       # (layer, m) -> config: rung 9's, with the router entries the cluster sweep won
    ('o', 1): {'path': 'cta', 'ug': 2, 's': 4},
    ('pooler', 1): {'path': 'cta', 'ug': 2, 's': 8},
    ('qkv_gate', 1): {'path': 'cta', 'ug': 1, 's': 8},
    ('router', 1): {'path': 'cluster', 's': 8, 'wpc': 8, 'ug': 1},
    ('unpooler', 1): {'path': 'cta', 'ug': 2, 's': 16},
    ('o', 8): {'path': 'cta', 'ug': 2, 's': 4},
    ('pooler', 8): {'path': 'cta', 'ug': 2, 's': 8},
    ('qkv_gate', 8): {'path': 'cta', 'ug': 2, 's': 8},
    ('router', 8): {'path': 'cluster', 's': 16, 'wpc': 4, 'ug': 1},
    ('unpooler', 8): {'path': 'cta', 'ug': 2, 's': 16},
    ('o', 16): {'path': 'cta', 'ug': 1, 's': 4},
    ('pooler', 16): {'path': 'cta', 'ug': 2, 's': 4},
    ('qkv_gate', 16): {'path': 'cta', 'ug': 1, 'tile': 2, 's': 16},
    ('router', 16): {'path': 'cluster', 's': 8, 'wpc': 8, 'ug': 1},
    ('unpooler', 16): {'path': 'cta', 'ug': 1, 'tile': 1, 's': 4},
    ('o', 32): {'path': 'cublas'},
    ('pooler', 32): {'path': 'cta', 'ug': 2, 's': 4},
    ('qkv_gate', 32): {'path': 'cublas'},
    ('router', 32): {'path': 'cluster', 's': 16, 'wpc': 4, 'ug': 1},
    ('unpooler', 32): {'path': 'cublas'},
    ('o', 128): {'path': 'cublas'},
    ('pooler', 128): {'path': 'cublas'},
    ('qkv_gate', 128): {'path': 'cublas'},
    ('router', 128): {'path': 'cluster', 's': 2, 'wpc': 8, 'ug': 1},
    ('unpooler', 128): {'path': 'cublas'},
    ('o', 256): {'path': 'cublas'},
    ('pooler', 256): {'path': 'cublas'},
    ('qkv_gate', 256): {'path': 'cublas'},
    ('router', 256): {'path': 'triton', 'bm': 64, 'bn': 64, 'bk': 64, 'split': 8, 'warps': 4, 'stages': 3},
    ('unpooler', 256): {'path': 'cublas'},
}


def default(m, layer):
    if m <= 32:
        return {"path": "tc", "ug": 1, "warps": 528} if layer == "router" else {"path": "cta", "ug": 2, "tile": 1, "s": 8}
    return {"path": "cublas"}


def kernel_fn(data, state):
    m, layer = data["config"]["m"], data["config"]["layer"]
    return run(data, state, CONFIG.get((layer, m)) or default(m, layer))

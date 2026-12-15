# okc: problem=muse_bf16_proj
"""r12 (round 1 merged): r11_router, plus the round-1 kernels of gemm and skinny on the shapes where each beat r11
in the same container (claim runs listing each file twice; lab/notebook/gemm.md 10:50, skinny.md 10:55 and 11:00).

- pooler at 65-128 tokens: gemm's `wg_kernel`, wgmma + TMA, k split over a cluster of 3 CTAs, partial sums pushed
  with st.async into the owner's idle stage buffers (pooler m128 21.6-21.8 us vs r11 26.2-26.6).
- pooler at 9-16 and 17-32 tokens: skinny's `proj_wide`, r10's mma.sync math on the packed W, 16 rows a block, each
  warp keeping two groups in flight, sums added in shared memory (m16 17.25 vs 17.9; m32 18.1-18.2 vs 21.4-21.6).
- unpooler at 1 token: skinny's `gemv1`, CUDA-core FP32 FMAs on the plain row-major W, 4 rows a block and all of
  k, no cross-block step (3.6-3.7 vs 4.1-4.2 us).
Every other shape runs r11_router's code and CONFIG. Below: lab/gemm/gm_r1.py after its docstring (r11_router
verbatim, extensions under r11's own names, then gemm's section), then skinny's module copied byte for byte from
lab/skinny/sk_r1.py. Built by kernels/build_r12.py.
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


# ---- gemm lab, round 1 ---------------------------------------------------------------------------------------------

def _wgmma_fn(n):
    r = n // 2
    regs = ", ".join(f"%{i}" for i in range(r))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(r))
    return (f"__device__ __forceinline__ void wgmma_n{n}(float (&d)[{r}], uint64_t da, uint64_t db) {{\n"
            f"    asm volatile(\"{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{r + 2}, 0;\\n\"\n"
            f"        \"wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{r}, %{r + 1}, p, 1, 1, 0, 0;\\n}}\\n\"\n"
            f"        : {outs}\n"
            f"        : \"l\"(da), \"l\"(db), \"r\"(1));\n"
            f"}}\n")


# (nt, stages, split, rmode) instances compiled; every config must use one of them.
# rmode 0: partial sums pushed by st.async from registers; 1: staged in shared memory, then one bulk copy per peer.
WG_INSTANCES = [(128, 6, 2, 0), (128, 6, 3, 0), (128, 6, 4, 0), (128, 6, 5, 0), (256, 4, 2, 0)]

WG_CPP = ("torch::Tensor wg_gemm(torch::Tensor x, torch::Tensor wp, int64_t n, int64_t split, int64_t nt,"
          " int64_t stages, int64_t rmode, int64_t pf, torch::Tensor ts);")

WG_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>

typedef __nv_bfloat16 bf16;

__device__ __forceinline__ uint32_t s_addr(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ unsigned long long gtimer() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
    asm volatile("{\n.reg .b64 st;\nmbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
    uint32_t done;
    do {
        asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
                     : "=r"(done) : "r"(bar), "r"(parity) : "memory");
    } while (!done);
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                 :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
                 :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
__device__ __forceinline__ void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cluster_wait() { asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory"); }
__device__ __forceinline__ uint32_t mapa(uint32_t addr, uint32_t rank) {
    uint32_t r;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(addr), "r"(rank));
    return r;
}
// 16 bytes into a peer CTA's shared memory; the peer's mbarrier counts the bytes.
__device__ __forceinline__ void st_async_v4(uint32_t raddr, float a, float b, float c, float d, uint32_t rbar) {
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
                 :: "r"(raddr), "f"(a), "f"(b), "f"(c), "f"(d), "r"(rbar) : "memory");
}
// A bulk copy from this CTA's shared memory into a peer's, counted by the peer's mbarrier (TMA engine).
__device__ __forceinline__ void bulk_s2c(uint32_t dst, uint32_t src, uint32_t bytes, uint32_t rbar) {
    asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                 :: "r"(dst), "r"(src), "r"(bytes), "r"(rbar) : "memory");
}
__device__ __forceinline__ void sts_f4(uint32_t addr, float a, float b, float c, float d) {
    asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};\n" :: "r"(addr), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}
// Two 8x8 BF16 tiles from the accumulator fragment, stored transposed: smem rows are tokens, columns W rows.
__device__ __forceinline__ void stmatrix_x2_trans(uint32_t addr, uint32_t r0, uint32_t r1) {
    asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};\n" :: "r"(addr), "r"(r0), "r"(r1) : "memory");
}
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&v);
}
__device__ __forceinline__ float4 lds_f4(uint32_t addr) {
    float4 v;
    asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(addr) : "memory");
    return v;
}
__device__ __forceinline__ uint4 lds_u4(uint32_t addr) {
    uint4 v;
    asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr) : "memory");
    return v;
}
__device__ __forceinline__ void sts_b16(uint32_t addr, float v) {
    asm volatile("st.shared.b16 [%0], %1;\n" :: "r"(addr), "h"(__bfloat16_as_ushort(__float2bfloat16(v))) : "memory");
}
__device__ __forceinline__ uint64_t desc_sw128(uint32_t addr) {
    return (uint64_t)((addr & 0x3FFFF) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
template <int R> __device__ __forceinline__ void fence_acc(float (&d)[R]) {
#pragma unroll
    for (int i = 0; i < R; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}

__WGMMA__

template <int NT> __device__ __forceinline__ void wgmma_nt(float (&d)[NT / 2], uint64_t da, uint64_t db);
template <> __device__ __forceinline__ void wgmma_nt<128>(float (&d)[64], uint64_t da, uint64_t db) { wgmma_n128(d, da, db); }
template <> __device__ __forceinline__ void wgmma_nt<256>(float (&d)[128], uint64_t da, uint64_t db) { wgmma_n256(d, da, db); }

constexpr int WROWS = 128;
constexpr uint32_t WB = WROWS * 64 * 2;
constexpr int LDS = WROWS + 8;                       // staging row: 128 outputs + 16 bytes of padding

template <int NT, int STAGES>
constexpr int wg_smem() { return STAGES * (int)(WB + NT * 128) + (2 * STAGES + 1) * 8 + 1024; }

// Grid (S, N/128, token tiles); a cluster is the S CTAs sharing one tile of rows and tokens, each one slice of k.
template <int NT, int STAGES, int S, int RMODE>
__global__ void __launch_bounds__(384, 1) wg_kernel(const __grid_constant__ CUtensorMap xmap, const bf16* __restrict__ wp,
                                                    bf16* __restrict__ out, int M, int N, int K, int pf,
                                                    unsigned long long* __restrict__ ts) {
    constexpr int R = NT / 2;                        // FP32 sums per consumer thread
    constexpr int G = R / 4;                         // float4 groups = blocks of 8 tokens
    constexpr int GMAX = (G + S - 1) / S;            // most groups one CTA finishes
    constexpr uint32_t XB = NT * 128;
    constexpr uint32_t RECV = (uint32_t)(S - 1) * GMAX * 4096u;            // peers' sums for my groups
    constexpr uint32_t SEND = RMODE == 1 ? RECV : 0u;                       // my sums for the peers' groups
    static_assert(RECV + SEND + GMAX * 8 * LDS * 2 <= STAGES * (WB + XB), "epilogue does not fit");
    extern __shared__ uint8_t smem_raw[];
    const uint32_t raw = s_addr(smem_raw);
    const uint32_t base = (raw + 1023u) & ~1023u;
    const uint32_t sW = base, sX = base + STAGES * WB;
    const uint32_t bars = base + STAGES * (WB + XB);   // full[s], empty[s], then the reduction's mbarrier
    const uint32_t rbar = bars + 16 * STAGES;
    unsigned long long* tsb = ts ? ts + (((size_t)blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) * 16 : nullptr;
    if (tsb && threadIdx.x == 0) tsb[0] = gtimer();

    const int rank = (int)blockIdx.x;                // == %cluster_ctarank: the cluster spans x
    const int ntile = blockIdx.y;
    const int m0 = blockIdx.z * NT;
    const int KB = K / 64;
    const int kb0 = rank * KB / S, kb1 = (rank + 1) * KB / S;
    const int nkb = kb1 - kb0;
    const int wg = threadIdx.x >> 7;

    if (threadIdx.x == 0) {
        asm volatile("prefetch.tensormap [%0];\n" :: "l"((uint64_t)&xmap) : "memory");
        for (int s = 0; s < STAGES; ++s) {
            mbar_init(bars + 8 * s, 1);
            mbar_init(bars + 8 * (STAGES + s), 8);
        }
        mbar_init(rbar, 1);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    }
    __syncthreads();

    if (wg == 0) {                                   // producer: one thread issues every copy
        if (pf && (threadIdx.x >> 5) == 1) {         // warm the TLB (and L2) for this CTA's output rows
            const int g0_ = rank * G / S, g1_ = (rank + 1) * G / S;
            const int rows = (g1_ - g0_) * 8;
            const int tok = m0 + g0_ * 8 + (threadIdx.x & 31) * rows / 32;
            if (tok < M) asm volatile("prefetch.global.L2 [%0];\n" :: "l"(out + (size_t)tok * N + (size_t)ntile * WROWS));
        }
        if (threadIdx.x == 0) {
            const bf16* wsrc = wp + ((size_t)ntile * KB + kb0) * (WROWS * 64);
            for (int it = 0; it < nkb; ++it) {
                const int s = it % STAGES;
                mbar_wait(bars + 8 * (STAGES + s), ((uint32_t)(it / STAGES) & 1u) ^ 1u);
                const uint32_t fb = bars + 8 * s;
                mbar_expect_tx(fb, WB + XB);
                bulk_g2s(sW + s * WB, wsrc + (size_t)it * (WROWS * 64), WB, fb);
                tma_2d(sX + s * XB, &xmap, (kb0 + it) * 64, m0, fb);
            }
        }
        __syncwarp();
        if constexpr (S > 1) { cluster_arrive_relaxed(); cluster_wait(); }
        if constexpr (S > 1 && RMODE == 1) { cluster_arrive_relaxed(); cluster_wait(); }
        return;
    }

    // consumers: warpgroup cw multiplies rows 64 cw .. 64 cw + 63 of the tile by all NT tokens
    const int cw = wg - 1;
    const int lane = threadIdx.x & 31, warp = (threadIdx.x >> 5) & 3;
    const int ct = threadIdx.x - 128;
    const bool rec = tsb && threadIdx.x == 128;
    const bool rec2 = tsb && threadIdx.x == 256;          // a thread of the second consumer warpgroup
    float d[R];
#pragma unroll
    for (int i = 0; i < R; ++i) d[i] = 0.0f;
    for (int it = 0; it < nkb; ++it) {
        const int s = it % STAGES;
        mbar_wait(bars + 8 * s, (uint32_t)(it / STAGES) & 1u);
        if (rec && it == 0) tsb[1] = gtimer();
        const uint32_t a0 = sW + s * WB + cw * (64 * 128);
        const uint32_t b0 = sX + s * XB;
        fence_acc(d);
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) wgmma_nt<NT>(d, desc_sw128(a0 + 32 * kk), desc_sw128(b0 + 32 * kk));
        wg_commit();
        wg_wait<1>();
        fence_acc(d);
        if (it > 0 && lane == 0) mbar_arrive(bars + 8 * (STAGES + (it - 1) % STAGES));
    }
    wg_wait<0>();
    fence_acc(d);
    if (rec) tsb[2] = gtimer();
    if (rec2) tsb[8] = gtimer();

    // Epilogue. CTA `rank` finishes token groups g0..g1 of the tile; the other CTAs send it their FP32 partial sums
    // for those groups into its idle stage buffers, counted by its mbarrier. The owner sets the byte count first,
    // then one relaxed cluster barrier, so no one writes into a live stage.
    const int g0 = rank * G / S, g1 = (rank + 1) * G / S;
    const uint32_t recv = base;                                  // [S-1][GMAX][256] float4, slot = sender
    const uint32_t sendb = base + RECV;                          // rmode 1: [S-1][GMAX][256] float4, slot = owner
    const uint32_t stile = base + RECV + SEND;
    if constexpr (S > 1) {
        if (threadIdx.x == 128) mbar_expect_tx(rbar, (uint32_t)(S - 1) * (uint32_t)(g1 - g0) * 4096u);
        cluster_arrive_relaxed();
        cluster_wait();
        if (rec) tsb[3] = gtimer();
        if constexpr (RMODE == 0) {
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const int o = ((g + 1) * S - 1) / G;             // the CTA that finishes group g
                if (o != rank) {
                    const int gl = g - o * G / S;
                    const int slot = rank < o ? rank : rank - 1;
                    const uint32_t la = recv + (uint32_t)((slot * GMAX + gl) * 256 + ct) * 16u;
                    st_async_v4(mapa(la, (uint32_t)o), d[4 * g], d[4 * g + 1], d[4 * g + 2], d[4 * g + 3], mapa(rbar, (uint32_t)o));
                }
            }
        } else {
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const int o = ((g + 1) * S - 1) / G;
                if (o != rank) {
                    const int gl = g - o * G / S;
                    const int oslot = o < rank ? o : o - 1;
                    sts_f4(sendb + (uint32_t)((oslot * GMAX + gl) * 256 + ct) * 16u, d[4 * g], d[4 * g + 1], d[4 * g + 2], d[4 * g + 3]);
                }
            }
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            asm volatile("bar.sync 1, 256;\n" ::: "memory");
            if (threadIdx.x == 128) {
                for (int o = 0; o < S; ++o) {
                    if (o == rank) continue;
                    const int oslot = o < rank ? o : o - 1;
                    const int slot = rank < o ? rank : rank - 1;
                    const uint32_t bytes = (uint32_t)(((o + 1) * G / S) - (o * G / S)) * 4096u;
                    bulk_s2c(mapa(recv + (uint32_t)slot * GMAX * 4096u, (uint32_t)o), sendb + (uint32_t)oslot * GMAX * 4096u,
                             bytes, mapa(rbar, (uint32_t)o));
                }
            }
        }
        mbar_wait(rbar, 0);
    } else {
        if (rec) tsb[3] = gtimer();
    }
    if (rec) tsb[4] = gtimer();
    // Stage the BF16 sums as [token][W row] with stmatrix.trans: one instruction per 8 tokens x 16 rows.
    // Lanes 0-7 address tokens 8 gl .. 8 gl + 7 at this warp's rows 0-7, lanes 8-15 the same tokens at rows 8-15.
    const uint32_t srow = stile + (uint32_t)(((lane & 7) * LDS) + cw * 64 + warp * 16 + ((lane >> 3) & 1) * 8) * 2u;
#pragma unroll
    for (int g = 0; g < G; ++g) {
        if (g >= g0 && g < g1) {
            float a0 = d[4 * g], a1 = d[4 * g + 1], a2 = d[4 * g + 2], a3 = d[4 * g + 3];
#pragma unroll
            for (int sl = 0; sl < S - 1; ++sl) {
                const float4 v = lds_f4(recv + (uint32_t)((sl * GMAX + (g - g0)) * 256 + ct) * 16u);
                a0 += v.x; a1 += v.y; a2 += v.z; a3 += v.w;
            }
            stmatrix_x2_trans(srow + (uint32_t)((g - g0) * 8 * LDS) * 2u, pack_bf16(a0, a1), pack_bf16(a2, a3));
        }
    }
    if (rec) tsb[6] = gtimer();
    if (rec2) tsb[9] = gtimer();
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
    if (rec) tsb[7] = gtimer();
    const int rows_out = (g1 - g0) * 8;
    for (int i = ct; i < rows_out * 16; i += 256) {
        const int t = i >> 4, ch = i & 15;
        const int tok = m0 + g0 * 8 + t;
        if (tok < M) {
            const uint4 v = lds_u4(stile + (uint32_t)(t * LDS + ch * 8) * 2u);
            *reinterpret_cast<uint4*>(out + (size_t)tok * N + (size_t)ntile * WROWS + ch * 8) = v;
        }
    }
    if (rec) tsb[5] = gtimer();
    if (rec2) tsb[10] = gtimer();
    if constexpr (S > 1 && RMODE == 1) { cluster_arrive_relaxed(); cluster_wait(); }   // my send buffer stays until read
}

typedef CUresult (*EncodeTiledFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                                  const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                                  CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

static EncodeTiledFn encode_fn() {
    static EncodeTiledFn fn = nullptr;
    if (!fn) {
        void* p = nullptr;
        cudaDriverEntryPointQueryResult q;
        C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q));
        TORCH_CHECK(p != nullptr && q == cudaDriverEntryPointSuccess, "cuTensorMapEncodeTiled not available");
        fn = (EncodeTiledFn)p;
    }
    return fn;
}

static CUtensorMap x_map(const torch::Tensor& x, int box_rows) {
    CUtensorMap m;
    const cuuint64_t dims[2] = {(cuuint64_t)x.size(1), (cuuint64_t)x.size(0)};
    const cuuint64_t strides[1] = {(cuuint64_t)x.size(1) * 2};
    const cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
    const cuuint32_t es[2] = {1, 1};
    const CUresult r = encode_fn()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, es,
                                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                   CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
    return m;
}

template <int NT, int STAGES, int S, int RMODE>
static cudaLaunchConfig_t wg_config(int M, int N, cudaLaunchAttribute* at) {
    constexpr int SMEM = wg_smem<NT, STAGES>();
    static bool attr = false;
    if (!attr) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(wg_kernel<NT, STAGES, S, RMODE>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
        attr = true;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(S, N / WROWS, (M + NT - 1) / NT);
    cfg.blockDim = dim3(384, 1, 1);
    cfg.dynamicSmemBytes = SMEM;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = S;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    return cfg;
}

template <int NT, int STAGES, int S, int RMODE>
static void wg_launch(const torch::Tensor& x, const torch::Tensor& wp, torch::Tensor& out, int pf, unsigned long long* ts) {
    const int M = x.size(0), K = x.size(1), N = out.size(1);
    cudaLaunchAttribute at[1];
    cudaLaunchConfig_t cfg = wg_config<NT, STAGES, S, RMODE>(M, N, at);
    const CUtensorMap xm = x_map(x, NT);
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, wg_kernel<NT, STAGES, S, RMODE>, xm, (const bf16*)wp.data_ptr(),
                                      (bf16*)out.data_ptr(), M, N, K, pf, ts));
}

torch::Tensor wg_gemm(torch::Tensor x, torch::Tensor wp, int64_t n, int64_t split, int64_t nt, int64_t stages, int64_t rmode,
                      int64_t pf, torch::Tensor ts) {
    TORCH_CHECK(x.is_contiguous() && x.scalar_type() == torch::kBFloat16, "x must be contiguous BF16");
    TORCH_CHECK(x.size(1) % 64 == 0 && n % 128 == 0, "wg_gemm: K must be a multiple of 64 and N of 128");
    auto out = torch::empty({x.size(0), n}, x.options());
    unsigned long long* tsp = ts.numel() > 0 ? (unsigned long long*)ts.data_ptr() : nullptr;
__DISPATCH__
    TORCH_CHECK(false, "wg_gemm: no instance for nt ", nt, " stages ", stages, " split ", split, " rmode ", rmode);
    return out;
}

"""


def _wg_source():
    disp = "\n".join(f"    if (nt == {nt} && stages == {st} && split == {sp} && rmode == {rm}) "
                     f"{{ wg_launch<{nt}, {st}, {sp}, {rm}>(x, wp, out, (int)pf, tsp); return out; }}"
                     for nt, st, sp, rm in WG_INSTANCES)
    return WG_CUDA.replace("__WGMMA__", _wgmma_fn(128) + _wgmma_fn(256)).replace("__DISPATCH__", disp)


# wgmma needs sm_90a; an explicit -gencode keeps torch from adding its own sm_90 target.
_wg = load_inline("okc_gemm_wg_r1", WG_CPP, cuda_sources=_wg_source(), functions=["wg_gemm"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)


def pack_wg(w):
    """W [N, K] BF16 -> [N/128][K/64][128][64] tiles, each with TMA's 128-byte swizzle applied (16-byte chunk c of
    row r stored at chunk c ^ (r % 8)), so one stage of W is one contiguous 16 KB copy that wgmma reads as is."""
    n, k = w.shape
    t = w.reshape(n // 128, 128, k // 64, 8, 8).permute(0, 2, 1, 3, 4)     # [tile, k-block, row, chunk, element]
    r = torch.arange(128, device=w.device)
    c = torch.arange(8, device=w.device)
    src = c[None, :] ^ (r[:, None] % 8)
    return t[:, :, r[:, None], src, :].contiguous().reshape(-1)



def _wg_call(data, state, cfg, ts=None):
    x, layer, n = data["x"], data["config"]["layer"], data["config"]["n"]
    return _wg.wg_gemm(x, state["wg"][layer], n, cfg["split"], cfg["nt"], cfg["stages"], cfg.get("rmode", 0),
                       cfg.get("pf", 0), state["no_ts"] if ts is None else ts)


def phases(data, state, cfg, flush):
    """One cold call with timestamps: per-CTA phase times in us (start skew, first data, mainloop, reduce, end)."""
    if cfg.get("path") != "wg":
        return None
    m, n = data["x"].shape[0], data["config"]["n"]
    ctas = cfg["split"] * (n // 128) * ((m + cfg["nt"] - 1) // cfg["nt"])
    ts = torch.zeros(ctas * 16, dtype=torch.int64, device=data["x"].device)
    flush()
    _wg_call(data, state, cfg, ts)
    torch.cuda.synchronize()
    t = ts.view(ctas, 16).double().cpu()
    t0 = float(t[:, 0].min())
    rel = (t[:, :11] - t0) / 1000.0
    out = {}
    names = ["start", "first_data", "main_end", "bar_done", "sums_in", "end", "staged", "bar256", "main_end_wg2",
             "staged_wg2", "end_wg2"]
    for i, nm in enumerate(names):
        col = rel[:, i]
        out[nm] = (round(float(col.min()), 2), round(float(col.median()), 2), round(float(col.max()), 2))
    return out


_r11_prepare = prepare
_r11_run = run
_r11_default = default
R11_CONFIG = dict(CONFIG)


def prepare(weights):
    state = _r11_prepare(weights)
    for name, w in weights.items():
        if w.dtype == torch.bfloat16:
            state.setdefault("wg", {})[name] = pack_wg(w.contiguous())
    state["no_ts"] = torch.empty(0, dtype=torch.int64, device=weights["qkv_gate"].device)
    return state


def run(data, state, cfg):
    if cfg["path"] == "wg":
        return _wg_call(data, state, cfg)
    return _r11_run(data, state, cfg)


# gemm's winners: (layer, m) -> wgmma kernel config. split = CTAs of a cluster sharing one 128-row tile's k (clusters
# of 2/3/4/5 fit 66/39/30/>=18 at a time on our H200s), nt = tokens per tile, stages = TMA ring depth.
GEMM_CONFIG = {
    ('pooler', 128): {'path': 'wg', 'nt': 128, 'stages': 6, 'split': 3, 'rmode': 0, 'pf': 0},
}
CONFIG = {**R11_CONFIG, **GEMM_CONFIG}

_SWEEP = {   # (layer, m) -> (nt, stages, split) worth timing; CTAs = split x N/128 x token tiles must fit one wave
    ('qkv_gate', 128): [(128, 6, 4), (128, 6, 5)],
    ('o', 128): [(128, 6, 2)],
    ('pooler', 128): [(128, 6, 2), (128, 6, 3)],
    ('unpooler', 128): [(128, 6, 2)],
    ('qkv_gate', 256): [(128, 6, 3)],
    ('o', 256): [(256, 4, 2)],
    ('pooler', 256): [(128, 6, 2)],
    ('unpooler', 256): [(256, 4, 2)],
}


def default(m, layer):
    if layer == "pooler" and 64 < m <= 128:                     # nearby token counts run the 128-token kernel
        return dict(GEMM_CONFIG[(layer, 128)])
    return _r11_default(m, layer)


def configs_for(m, layer):
    """harness/sweep.py: r11's choice for the shape, cuBLAS, and the wgmma kernel's tile/split choices."""
    base = CONFIG.get((layer, m)) or default(m, layer)
    if (layer, m) not in _SWEEP:
        return [base]
    out = [base] + ([{"path": "cublas"}] if base.get("path") != "cublas" else [])
    for nt, st, sp in _SWEEP[(layer, m)]:
        c = {"path": "wg", "nt": nt, "stages": st, "split": sp, "rmode": 0, "pf": 0}
        if c != base:
            out.append(c)
    return out


def kernel_fn(data, state):
    m, layer = data["config"]["m"], data["config"]["layer"]
    return run(data, state, CONFIG.get((layer, m)) or default(m, layer))


# ---- skinny's kernels
SK_CPP = ("torch::Tensor proj_wide(torch::Tensor x, torch::Tensor wp, int64_t n, int64_t nbw, int64_t s, int64_t nbuf,"
          " int64_t minb);\n"
          "torch::Tensor gemv1(torch::Tensor x, torch::Tensor w, int64_t n, int64_t r);")

SK_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

__device__ __forceinline__ void mma16816(float (&d)[4], const uint4& a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

// ---- wide row tiles: a block owns 16*NBW rows of the packed W; one group (64 columns) a batch, NBUF batches in flight

template <int MT, int NBW>
struct WBatch {
    uint4 a[4][NBW];
    uint4 b[MT][2];
};

template <int MT, int NBW>
__device__ __forceinline__ void load_w(WBatch<MT, NBW>& bt, const uint4* __restrict__ ap, size_t nb_stride,
                                       const __nv_bfloat16* __restrict__ x, int M, int K, int grp, int g, int q) {
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int w = 0; w < NBW; ++w) bt.a[j][w] = __ldcs(ap + w * nb_stride + (size_t)(grp * 4 + j) * 32);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int m = mt * 8 + g;
        if (m < M) {
            const uint4* xr = reinterpret_cast<const uint4*>(x + (size_t)m * K + (size_t)grp * 64 + 16 * q);
            bt.b[mt][0] = __ldg(xr);
            bt.b[mt][1] = __ldg(xr + 1);
        } else {
            bt.b[mt][0] = make_uint4(0u, 0u, 0u, 0u);
            bt.b[mt][1] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

template <int MT, int NBW>
__device__ __forceinline__ void mma_w(float (&d)[NBW][MT][4], const WBatch<MT, NBW>& bt) {
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const uint4& c = bt.b[mt][j >> 1];
            const uint32_t b0 = (j & 1) ? c.z : c.x;
            const uint32_t b1 = (j & 1) ? c.w : c.y;
#pragma unroll
            for (int w = 0; w < NBW; ++w) mma16816(d[w][mt], bt.a[j][w], b0, b1);
        }
}

template <int MT, int NBW, int S, int NBUF, int MINB>
__global__ void __launch_bounds__(S * 32, MINB) proj_wide_k(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
                                                      __nv_bfloat16* __restrict__ out, int M, int N, int K) {
    extern __shared__ float red[];                     // [S][NBW * MT * 4][32]
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, q = lane & 3;
    const int KG = K / 64;
    const size_t nb_stride = (size_t)KG * 4 * 32;
    const int g0 = warp * KG / S, n = (warp + 1) * KG / S - g0;
    const uint4* ap = wp + (size_t)blockIdx.x * NBW * nb_stride + lane;
    float d[NBW][MT][4];
#pragma unroll
    for (int w = 0; w < NBW; ++w)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) d[w][mt][0] = d[w][mt][1] = d[w][mt][2] = d[w][mt][3] = 0.0f;
    WBatch<MT, NBW> buf[NBUF];
#pragma unroll
    for (int u = 0; u < NBUF - 1; ++u)
        if (u < n) load_w(buf[u], ap, nb_stride, x, M, K, g0 + u, g, q);
    for (int i = 0; i < n; i += NBUF) {
#pragma unroll
        for (int u = 0; u < NBUF; ++u) {
            if (i + u < n) {
                if (i + u + NBUF - 1 < n)                              // keep NBUF - 1 groups on the way ...
                    load_w(buf[(u + NBUF - 1) % NBUF], ap, nb_stride, x, M, K, g0 + i + u + NBUF - 1, g, q);
                mma_w(d, buf[u]);                                      // ... while this one is multiplied
            }
        }
    }
    constexpr int E = NBW * MT * 4;
#pragma unroll
    for (int w = 0; w < NBW; ++w)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int c = 0; c < 4; ++c) red[(warp * E + (w * MT + mt) * 4 + c) * 32 + lane] = d[w][mt][c];
    __syncthreads();
    for (int e = warp; e < E; e += S) {
        float t = 0.0f;
#pragma unroll
        for (int w2 = 0; w2 < S; ++w2) t += red[(w2 * E + e) * 32 + lane];
        const int c = e & 3, mt = (e >> 2) % MT, w = (e >> 2) / MT;
        const int nn = (blockIdx.x * NBW + w) * 16 + g + ((c & 2) ? 8 : 0);
        const int m = mt * 8 + 2 * q + (c & 1);
        if (m < M) out[(size_t)m * N + nn] = __float2bfloat16(t);
    }
}

template <int MT, int NBW, int S, int NBUF, int MINB>
void launch_wide(const torch::Tensor& wp, const torch::Tensor& x, torch::Tensor& out, int M, int N, int K) {
    const int smem = S * NBW * MT * 4 * 32 * 4;
    C10_CUDA_CHECK(cudaFuncSetAttribute(proj_wide_k<MT, NBW, S, NBUF, MINB>, cudaFuncAttributeMaxDynamicSharedMemorySize, 232448));
    proj_wide_k<MT, NBW, S, NBUF, MINB><<<N / (16 * NBW), S * 32, smem, at::cuda::getCurrentCUDAStream()>>>(
        (const uint4*)wp.data_ptr(), (const __nv_bfloat16*)x.data_ptr(), (__nv_bfloat16*)out.data_ptr(), M, N, K);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor proj_wide(torch::Tensor x, torch::Tensor wp, int64_t n, int64_t nbw, int64_t s, int64_t nbuf, int64_t minb) {
    TORCH_CHECK(x.dim() == 2 && x.scalar_type() == torch::kBFloat16 && x.is_contiguous(), "x: [M, K] bfloat16");
    const int M = (int)x.size(0), K = (int)x.size(1), N = (int)n;
    TORCH_CHECK(M >= 1 && M <= 32 && K % 64 == 0 && N % (16 * nbw) == 0, "proj_wide: unsupported shape");
    auto out = torch::empty({M, N}, x.options());
    const int MT = M <= 8 ? 1 : (M <= 16 ? 2 : 4);
    const int key = MT * 100000 + (int)nbw * 10000 + (int)s * 100 + (int)nbuf * 10 + (int)minb;
    switch (key) {
#define WIDE(mt, nb, ss, bb, mb) case mt * 100000 + nb * 10000 + ss * 100 + bb * 10 + mb: launch_wide<mt, nb, ss, bb, mb>(wp, x, out, M, N, K); break;
        WIDE(4, 1, 8, 2, 1) WIDE(2, 1, 8, 2, 2)
#undef WIDE
        default: TORCH_CHECK(false, "proj_wide: no kernel for MT ", MT, " nbw ", nbw, " s ", s, " nbuf ", nbuf);
    }
    return out;
}

// ---- 1 token, K <= 4096: CUDA-core FP32 FMAs (the router's 1-token finding, router notebook 10:40). A block owns R rows
// of the plain row-major W and all of k; thread t owns columns 8t .. 8t+7 (one 16-byte load a row, all R loads in
// flight at once), multiplies by its 8 values of x (loaded once), and the R sums are added over the block's warps.
__device__ __forceinline__ float bf_lo(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float bf_hi(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }

template <int R, int T>
__global__ void __launch_bounds__(T) gemv1_k(const __nv_bfloat16* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                             __nv_bfloat16* __restrict__ out, int N, int K) {
    __shared__ float red[T / 32][R];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int r0 = blockIdx.x * R;
    uint4 wv[R];
#pragma unroll
    for (int i = 0; i < R; ++i)
        wv[i] = (r0 + i < N) ? __ldcs(reinterpret_cast<const uint4*>(w + (size_t)(r0 + i) * K) + t) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x) + t);
    const float x0 = bf_lo(xv.x), x1 = bf_hi(xv.x), x2 = bf_lo(xv.y), x3 = bf_hi(xv.y);
    const float x4 = bf_lo(xv.z), x5 = bf_hi(xv.z), x6 = bf_lo(xv.w), x7 = bf_hi(xv.w);
    float acc[R];
#pragma unroll
    for (int i = 0; i < R; ++i) {
        const uint4 v = wv[i];
        float a = bf_lo(v.x) * x0;
        a = fmaf(bf_hi(v.x), x1, a); a = fmaf(bf_lo(v.y), x2, a); a = fmaf(bf_hi(v.y), x3, a);
        a = fmaf(bf_lo(v.z), x4, a); a = fmaf(bf_hi(v.z), x5, a); a = fmaf(bf_lo(v.w), x6, a); a = fmaf(bf_hi(v.w), x7, a);
        acc[i] = a;
    }
#pragma unroll
    for (int i = 0; i < R; ++i)
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc[i] += __shfl_xor_sync(0xffffffffu, acc[i], off);
    if (lane == 0) {
#pragma unroll
        for (int i = 0; i < R; ++i) red[warp][i] = acc[i];
    }
    __syncthreads();
    if (t < R && r0 + t < N) {
        float s = 0.0f;
#pragma unroll
        for (int w2 = 0; w2 < T / 32; ++w2) s += red[w2][t];
        out[r0 + t] = __float2bfloat16(s);
    }
}

torch::Tensor gemv1(torch::Tensor x, torch::Tensor w, int64_t n, int64_t r) {
    TORCH_CHECK(x.dim() == 2 && x.size(0) == 1 && x.scalar_type() == torch::kBFloat16 && x.is_contiguous(), "x: [1, K] bf16");
    const int K = (int)x.size(1), N = (int)n;
    auto out = torch::empty({1, N}, x.options());
    auto st = at::cuda::getCurrentCUDAStream();
    const auto* wp = (const __nv_bfloat16*)w.data_ptr();
    const auto* xp = (const __nv_bfloat16*)x.data_ptr();
    auto* op = (__nv_bfloat16*)out.data_ptr();
    const int key = K * 100 + (int)r;
    switch (key) {
        case 409604: gemv1_k<4, 512><<<(N + 3) / 4, 512, 0, st>>>(wp, xp, op, N, K); break;
        default: TORCH_CHECK(false, "gemv1: no kernel for K ", K, " r ", r);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

_sk = load_inline("okc_skinny_r1_v2", SK_CPP, cuda_sources=SK_CUDA, functions=["proj_wide", "gemv1"],
                  extra_cuda_cflags=["-O3"], verbose=False)


_gm_run = run
_gm_default = default
GM_CONFIG = dict(CONFIG)


def run(data, state, cfg):
    path = cfg["path"]
    if path in ("wide", "fma"):
        x, layer, n = data["x"], data["config"]["layer"], data["config"]["n"]
        if path == "wide":                           # skinny: 16*nbw rows a block, 2 groups in flight a warp (16-32 tokens)
            return _sk.proj_wide(x, state["packed"][layer][0], n, cfg["nbw"], cfg["s"], cfg["nbuf"], cfg.get("minb", 1))
        if path == "fma":                            # skinny: 1 token, CUDA-core FMAs on the plain row-major W
            return _sk.gemv1(x, state["w"][layer][0], n, cfg["r"])
    return _gm_run(data, state, cfg)


SKINNY = {       # skinny's round-1 shapes; claim runs in lab/notebook/skinny.md
    ("pooler", 16): {"path": "wide", "nbw": 1, "s": 8, "nbuf": 2, "minb": 2},
    ("pooler", 32): {"path": "wide", "nbw": 1, "s": 8, "nbuf": 2, "minb": 1},
    ("unpooler", 1): {"path": "fma", "r": 4},
}
CONFIG = {**GM_CONFIG, **SKINNY}


def default(m, layer):
    if layer != "router" and 8 < m <= 32:        # skinny: the scored shape with the same token tiles (16 or 32)
        near = 16 if m <= 16 else 32
        if (layer, near) in SKINNY:
            return SKINNY[(layer, near)]
    return _gm_default(m, layer)


def kernel_fn(data, state):
    m, layer = data["config"]["m"], data["config"]["layer"]
    return run(data, state, CONFIG.get((layer, m)) or default(m, layer))

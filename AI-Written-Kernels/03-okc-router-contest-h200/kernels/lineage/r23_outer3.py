# okc: problem=muse_bf16_proj
"""r18d (round 4 trial merge): r17_round3, plus the round-4 sections whose claim runs (each file listed twice, against
r17 in one container) beat r17:

- every 32-256-token BF16 shape where a library kernel wins (tile, lab/notebook/tile.md, tl_r4): cuBLASLt with
  configurations chosen offline from an exhaustive search (tile, stages, cluster, raster), on a transposed (N-major)
  copy of W where that is faster: pooler m128/m256, qkv_gate m256, unpooler m128/m256, o m32/m128/m256; qkv_gate m128 on
  r17's quack kernel with W^T. Each is checked against F.linear in prepare(), falling back to r17's path.
- pooler and unpooler at 9-16 tokens and unpooler at 17-32 tokens (compress, lab/notebook/compress.md, c_r4g): lossless
  12-bit planes whose rare out-of-range weights are patch words, verified bit for bit in prepare() and falling back to
  r17's path per layer; unpooler at 17-32 tokens on r17's 12-bit planes with skinny's escape warp (8 + 1 warps).
- qkv_gate at 9-16 tokens and pooler at 17-32 tokens (skinny, lab/notebook/skinny.md, sk_r4g): qkv_gate's k split over
  clusters of 3 on r17's 12-bit weights so that every SM works; pooler on r17's 12-bit pair kernel with one more warp
  that applies the escapes off the weight stream.
- The escape-warp kernels (skinny's qkv_gate m9-16 and pooler m17-32, compress's unpooler m17-32) add their escape
  corrections once at the end, which would lose the second part of a two-entry escape (-decoded, w'); they run only
  on layers whose 12-bit planes have no two-entry escapes, and the other layers keep the previous exact routes.
Every other shape runs r17_round3's code and CONFIG. Built by staging/build_r18d.py (kernels/build_r15.py's rules):
r17_round3 verbatim, then each section exactly as in its owner's entry.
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


# ==== compress's round-2 section (from lab/compress/c_r2.py) ========================================
# ---- compress lab, round 2: the format (kernels/lab/compress/cfmt.py) --------------------------------------------
import torch

CBASE = 0x38      # decoded high byte = (s << 7) | (CBASE | j): exponents 112..127 in the scaled domain
CCAP = 60         # escape entries per 16-row block
CTW = 8 + 2 * CCAP   # int32 words of a block's table (512 bytes, one 16-byte copy per lane of a warp)


def cpack_idx(t):
    """r10's pack() for a tensor of any dtype: [N, K] -> [N/16, K/16, 32, 8]."""
    n, k = t.shape
    u = t.reshape(n // 16, 16, k // 64, 64).permute(0, 2, 1, 3)
    lane = torch.arange(32, device=t.device)
    g, q = lane // 4, lane % 4
    rows = torch.stack([g, g, g + 8, g + 8, g, g, g + 8, g + 8], 1)
    pieces = []
    for j in range(4):
        c = 16 * q + 4 * j
        cols = torch.stack([c, c + 1, c, c + 1, c + 2, c + 3, c + 2, c + 3], 1)
        pieces.append(u[:, :, rows, cols])
    return torch.stack(pieces, 2).reshape(n // 16, k // 16, 32, 8)


def _i32(v):
    """int64 holding a uint32 -> int32 with the same bits."""
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)


def _pow2_f64(e):
    """2.0 ** e as FP64, exactly, from the exponent bits (e an int64 tensor in [-1022, 1023]). torch.ldexp on CUDA is
    x * pow(2, e) and was not exact for every e on the H200 (ctest 11:40: a false 'in-window decode mismatch')."""
    return ((e + 1023) << 52).view(torch.float64)


def _two_diff(a, b):
    """a - b in FP64 and its exact rounding error (Knuth's TwoSum on a + (-b))."""
    s = a - b
    bb = s - a
    err = (a - (s - bb)) + (-b - bb)
    return s, err


def ccompress(w, cap=CCAP):
    """BF16 W [N, K] -> (wc, tab, info); wc and tab are None when this layer must stay uncompressed (info['why'])."""
    N, K = w.shape
    if w.dtype != torch.bfloat16 or N % 16 or K % 64 or K > 8192 or N == 0:
        return None, None, {"why": f"shape {tuple(w.shape)} / dtype {w.dtype} not supported"}
    dev = w.device
    bits = w.contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
    E = (bits >> 7) & 0xFF
    if bool((E == 0xFF).any()):
        return None, None, {"why": "non-finite weights"}
    s = bits >> 15
    L = bits & 0xFF
    Eh = E >> 1
    nbk = N // 16
    blk = torch.arange(N, device=dev).div(16, rounding_mode="floor")[:, None]
    hist = torch.bincount((blk * 128 + Eh).reshape(-1), minlength=nbk * 128).reshape(nbk, 128)
    cs = torch.cat([torch.zeros(nbk, 1, dtype=hist.dtype, device=dev), hist.cumsum(1)], 1)
    win = cs[:, 8:] - cs[:, :-8]                               # win[h] = weights with E >> 1 in [h, h + 7], h = 0..120
    # The window must hold the block's largest exponent, so nothing escapes above it and every decoded weight is below
    # 2.0 in the scaled domain (the kernel's FP32 sums then have the range of the unscaled ones, give or take the
    # factor 2^(2 (56 - hb)) on x); hb >= 1 keeps in-window weights normal numbers, hb <= 119 keeps the scale finite.
    ehmax = Eh.reshape(nbk, 16 * K).max(1).values             # [nbk]
    h = torch.arange(121, device=dev)[None, :]
    ok_h = (h >= 1) & (h <= 119) & (h >= ehmax[:, None] - 7) & (h <= ehmax[:, None])
    win = torch.where(ok_h, win, torch.full_like(win, -1))
    hb = win.argmax(1)                                         # [nbk]
    if not bool((win.gather(1, hb[:, None]) >= 0).all()):
        return None, None, {"why": "a block's largest exponent is outside what the format holds"}
    hbr = hb.repeat_interleave(16)[:, None]                    # [N, 1]
    j = Eh - hbr
    inw = (j >= 0) & (j <= 7)
    above = j > 7                                              # empty by the choice of hb; kept as a guard
    if bool(above.any()):
        return None, None, {"why": "a weight above the window"}
    jc = torch.where(inw, j, torch.where(above, torch.full_like(j, 7), torch.zeros_like(j)))
    Lc = torch.where(inw, L, torch.where(above, torch.full_like(L, 0x80), torch.zeros_like(L)))
    del j, E, Eh, bits
    # the decoded value in the scaled domain, and the weight in that domain (exact in FP64)
    dbits = (s << 15) | ((CBASE + jc) << 8) | Lc
    dbits16 = torch.where(dbits >= 2 ** 15, dbits - 2 ** 16, dbits).to(torch.int16)
    del dbits
    dec = dbits16.view(torch.bfloat16)
    a = w.double() * _pow2_f64(2 * (56 - hbr))                # exact: a power of two built from its bits
    if not bool((dec.double()[inw] == a[inw]).all()):           # cannot happen; the format's own check
        return None, None, {"why": "in-window decode mismatch"}
    esc_mask = ~inw
    ep = esc_mask.nonzero()                                    # [nesc, 2], row-major
    rows, cols = ep[:, 0], ep[:, 1]
    ae, de = a[rows, cols], dec[rows, cols].double()
    del a
    d64, err = _two_diff(ae, de)
    d32 = d64.float()
    one = (err == 0) & (d32.double() == d64) & torch.isfinite(d64)
    a32 = ae.float()
    two = ~one
    if not bool((a32.double()[two] == ae[two]).all()):
        return None, None, {"why": "an escape is not representable in FP32"}
    # entries: kind 0 = delta (one entry), kind 1 = -decoded and kind 2 = w' (two entries); sorted by (row, kind, k)
    e_rows = torch.cat([rows[one], rows[two], rows[two]])
    e_cols = torch.cat([cols[one], cols[two], cols[two]])
    e_kind = torch.cat([torch.zeros_like(rows[one]), torch.ones_like(rows[two]), torch.full_like(rows[two], 2)])
    e_val = torch.cat([d32[one], (-de[two]).float(), a32[two]])
    key = (e_rows * 4 + e_kind) * 8192 + e_cols
    order = torch.sort(key).indices
    e_rows, e_cols, e_val = e_rows[order], e_cols[order], e_val[order]
    e_blk = e_rows.div(16, rounding_mode="floor")
    counts = torch.bincount(e_blk, minlength=nbk)
    info = {"escapes": int(esc_mask.sum()), "entries": int(e_rows.numel()), "split": int(two.sum()),
            "max_per_block": int(counts.max()) if nbk else 0, "mean_per_block": float(counts.float().mean()),
            "zeros": int(((w.contiguous().view(torch.int16).to(torch.int32) & 0x7FFF) == 0).sum()),
            "above": int(above.sum()), "hb_min": int(hb.min()), "hb_max": int(hb.max()),
            "fraction": float(esc_mask.sum()) / (N * K)}
    if int(counts.max()) > cap:
        info["why"] = f"{int(counts.max())} escape entries in one block > {cap}"
        return None, None, info
    start = torch.cumsum(counts, 0) - counts
    pos = torch.arange(e_rows.numel(), device=dev) - start[e_blk]
    tab = torch.zeros(nbk, CTW, dtype=torch.int32, device=dev)
    tab[e_blk, 8 + 2 * pos] = ((e_rows % 16) * 8192 + e_cols).to(torch.int32)
    tab[e_blk, 9 + 2 * pos] = e_val.view(torch.int32)
    tab[:, 0] = counts.to(torch.int32)
    tab[:, 1] = ((127 + 2 * (hb - 56)) << 23).to(torch.int32)  # FP32 bits of 2^(2 (hb - 56)), exponent 17..253
    rc = torch.bincount(e_rows, minlength=N).reshape(nbk, 16)  # entries per row
    off = torch.zeros(nbk, 20, dtype=torch.uint8, device=dev)
    off[:, 1:17] = rc.cumsum(1).to(torch.uint8)
    tab[:, 2:7] = off.view(torch.int32)                        # bytes 8..27 (off[0..16] then padding)
    tab[:, 7] = hb.to(torch.int32)
    # the two planes in r10's packed order
    Ps, Pj, PL = cpack_idx(s), cpack_idx(jc), cpack_idx(Lc)   # [nbk, K/16, 32, 8] int64
    del s, jc, Lc
    Lw0 = PL[..., 0] | (PL[..., 1] << 8) | (PL[..., 2] << 16) | (PL[..., 3] << 24)
    Lw1 = PL[..., 4] | (PL[..., 5] << 8) | (PL[..., 6] << 16) | (PL[..., 7] << 24)
    nw = torch.zeros_like(Lw0)
    for c in range(4):
        byte = Pj[..., c] | (Ps[..., 4 + (c + 3) % 4] << 3) | (Pj[..., 4 + c] << 4) | (Ps[..., c] << 7)
        nw |= byte << (8 * c)
    del Ps, Pj, PL
    G = K // 64
    Lw0, Lw1, nw = (_i32(t).reshape(nbk, G, 4, 32) for t in (Lw0, Lw1, nw))
    L01 = torch.stack([Lw0[:, :, 0], Lw1[:, :, 0], Lw0[:, :, 1], Lw1[:, :, 1]], -1)
    L23 = torch.stack([Lw0[:, :, 2], Lw1[:, :, 2], Lw0[:, :, 3], Lw1[:, :, 3]], -1)
    NN = torch.stack([nw[:, :, 0], nw[:, :, 1], nw[:, :, 2], nw[:, :, 3]], -1)
    wc = torch.stack([L01, L23, NN], 2).contiguous()          # [nbk, G, 3, 32, 4]
    return wc, tab, info


def cdecode_ref(wc):
    """The kernel's decoder in torch: wc -> int16 bits of the decoded (scaled) weights, [N/16, K/16, 32, 8]."""
    nbk, G = wc.shape[0], wc.shape[1]
    u = wc.to(torch.int64) & 0xFFFFFFFF
    out = []
    for p in range(4):
        src = u[:, :, 0] if p < 2 else u[:, :, 1]
        l0, l1 = src[..., 2 * (p % 2)], src[..., 2 * (p % 2) + 1]
        n = u[:, :, 2][..., p]
        hlo = (n & 0x87878787) | 0x38383838
        r = ((n >> 4) | (n << 28)) & 0xFFFFFFFF
        hhi = (r & 0x87878787) | 0x38383838
        vals = [(((h >> (8 * c)) & 0xFF) << 8) | ((l >> (8 * c)) & 0xFF) for h, l in ((hlo, l0), (hhi, l1)) for c in range(4)]
        out.append(torch.stack(vals, -1))                      # [nbk, G, 32, 8]
    v = torch.stack(out, 2).reshape(nbk, G * 4, 32, 8)
    return torch.where(v >= 2 ** 15, v - 2 ** 16, v).to(torch.int16)


def cunpack(packed, N, K):
    """Inverse of cpack_idx: [N/16, K/16, 32, 8] -> [N, K]."""
    idx = cpack_idx(torch.arange(N * K, device=packed.device, dtype=torch.int64).reshape(N, K)).reshape(-1)
    flat = torch.empty(N * K, dtype=packed.dtype, device=packed.device)
    flat[idx] = packed.reshape(-1)
    return flat.reshape(N, K)


def centries(tab):
    """A table's entries as (block, row in block, k, FP32 value), in table order."""
    cnt = tab[:, 0].to(torch.int64)
    ent = torch.arange(CCAP, device=tab.device)[None, :] < cnt[:, None]
    bi, ei = ent.nonzero(as_tuple=True)
    code = tab[bi, 8 + 2 * ei].to(torch.int64)
    val = tab[bi, 9 + 2 * ei].contiguous().view(torch.float32)
    return bi, code >> 13, code & 8191, val


def cverify(w, wc, tab):
    """Rebuild W from (wc, tab) with the reference decoder, in FP64, applying each row's entries in table order;
    True when every weight matches its value exactly. Also checks the row offsets and counts the kernel uses."""
    N, K = w.shape
    nbk = N // 16
    d = cunpack(cdecode_ref(wc), N, K).view(torch.bfloat16).double()
    bi, r16, k, val = centries(tab)
    rows = bi * 16 + r16
    # offsets: row r of block b owns entries off[r] .. off[r+1]-1, entries sorted by row
    off = tab[:, 2:7].contiguous().view(torch.uint8)[:, :17].to(torch.int64)
    cnt = tab[:, 0].to(torch.int64)
    if not bool((off[:, 16] == cnt).all()) or not bool((off[:, 0] == 0).all()):
        return False
    pos = torch.arange(bi.numel(), device=w.device) - (torch.cumsum(cnt, 0) - cnt)[bi]
    if not bool(((off[bi, r16] <= pos) & (pos < off[bi, r16 + 1])).all()):
        return False
    # entries in table order: the first entry of a (row, k) pair, then the second (two-entry escapes)
    flat = rows * K + k
    srt = torch.sort(flat, stable=True)
    dup = torch.zeros_like(flat, dtype=torch.bool)
    dup[1:] = srt.values[1:] == srt.values[:-1]
    second = torch.empty_like(dup)
    second[srt.indices] = dup
    d = d.reshape(-1)
    for sel in (~second, second):
        d = d.index_put_((flat[sel],), val.double()[sel], accumulate=True)
    d = d.reshape(N, K)
    sc = tab[:, 1].view(torch.float32).double()
    rec = d * sc.repeat_interleave(16)[:, None]
    return bool((rec == w.double()).all())


def cemulate(x, wc, tab, N):
    """The kernel's arithmetic in torch (FP32 sums of x * decoded, then each row's entries in table order with one FMA
    each, done in FP64 and rounded, then the scale): out [M, N] FP32. For tests on the CPU."""
    K = x.shape[1]
    d = cunpack(cdecode_ref(wc), wc.shape[0] * 16, K).view(torch.bfloat16).float()[:N]
    xs = x.float()
    acc = xs @ d.T                                             # [M, N] FP32
    bi, r16, k, val = centries(tab)
    rows = bi * 16 + r16
    for i in range(rows.numel()):                              # table order (CPU tests only)
        r = int(rows[i])
        if r < N:
            acc[:, r] = (acc[:, r].double() + xs[:, int(k[i])].double() * float(val[i])).float()
    sc = tab[:, 1].view(torch.float32).repeat_interleave(16)[:N]
    return acc * sc[None, :]

def cgemv_planes(w, tab):
    """Natural-order planes for the 1-token CUDA-core kernel, with the same windows and escapes as ccompress's tab:
    GL [N, K] uint8 (the low bytes, 0 for escapes) and GN [N, K/8] int32 (one nibble word a run of 8 weights, the
    packed format's bit layout with v0..v7 = 8 consecutive columns)."""
    N, K = w.shape
    bits = w.contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
    s = bits >> 15
    Eh = (bits >> 8) & 0x7F
    hb = tab[:, 7].to(torch.int64).repeat_interleave(16)[:N, None]
    j = Eh - hb
    inw = (j >= 0) & (j <= 7)
    jc = torch.where(inw, j, torch.zeros_like(j)).reshape(N, K // 8, 8)
    Lc = torch.where(inw, bits & 0xFF, torch.zeros_like(bits))
    sr = s.reshape(N, K // 8, 8)
    nw = torch.zeros(N, K // 8, dtype=torch.int64, device=w.device)
    for c in range(4):
        byte = jc[..., c] | (sr[..., 4 + (c + 3) % 4] << 3) | (jc[..., 4 + c] << 4) | (sr[..., c] << 7)
        nw |= byte << (8 * c)
    return Lc.to(torch.uint8).contiguous(), _i32(nw).contiguous()


def cdecode_gemv_ref(GL, GN):
    """The kernel's decoder on the natural-order planes: int16 bits of the decoded (scaled) weights, [N, K]."""
    N, K = GL.shape
    u = GN.to(torch.int64) & 0xFFFFFFFF
    lw = GL.reshape(N, K // 8, 8).to(torch.int64)
    hlo = (u & 0x87878787) | 0x38383838
    r = ((u >> 4) | (u << 28)) & 0xFFFFFFFF
    hhi = (r & 0x87878787) | 0x38383838
    vals = [(((h >> (8 * c)) & 0xFF) << 8) | lw[..., o + c] for h, o in ((hlo, 0), (hhi, 4)) for c in range(4)]
    v = torch.stack(vals, -1).reshape(N, K)
    return torch.where(v >= 2 ** 15, v - 2 ** 16, v).to(torch.int16)


# ---- compress lab, round 2: the BF16 layers at 1-8 tokens on 12-bit lossless weights (lab/notebook/compress.md) ----
# The format (cfmt, above) keeps every weight exactly: plane L = the BF16 low byte, plane N = sign + 3-bit exponent
# index in a per-16-row window, plus a short per-block escape table. cproj_k is r12's proj_cta for one 16-row block a
# CTA (warps split k, sums added in shared memory), reading 3 uint4 a lane per 64 columns instead of 4 and decoding
# them in registers (one SHF, two LOP3 and four PRMT per 8 weights); the escapes are added in the epilogue, then the
# block's power-of-two scale. prepare() checks every compressed layer bit for bit (reference decoder + escapes = W,
# GPU decoder = reference decoder) and leaves a layer on r12's path if anything fails.

CMP_CPP = ("torch::Tensor cproj(torch::Tensor x, torch::Tensor wc, torch::Tensor tab, int64_t n, int64_t ug, int64_t s,"
           " int64_t mode);\n"
           "torch::Tensor cdec(torch::Tensor wc);")

CMP_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace okc_ara_xd_v1 {

constexpr int CAP = 60;              // escape entries a block (cfmt.CCAP)
constexpr int TW = 8 + 2 * CAP;      // int32 words of a block's table (cfmt.CTW): 512 bytes

__device__ __forceinline__ void mma16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
    return r;
}

// One piece of r10's packed order (8 weights: the A fragment's four BF16x2 registers) from its two L words and its
// nibble word. MODE 1 skips the decode (wrong results; only to time what the decode costs).
template <int MODE>
__device__ __forceinline__ void dec8(uint32_t l0, uint32_t l1, uint32_t n, uint32_t (&a)[4]) {
    if constexpr (MODE == 1 || MODE == 3) {
        a[0] = l0; a[1] = l1; a[2] = n; a[3] = l0 ^ n;
    } else {
        const uint32_t hlo = (n & 0x87878787u) | 0x38383838u;
        const uint32_t hhi = (__funnelshift_r(n, n, 4) & 0x87878787u) | 0x38383838u;
        a[0] = prmt(l0, hlo, 0x5140u);
        a[1] = prmt(l0, hlo, 0x7362u);
        a[2] = prmt(l1, hhi, 0x5140u);
        a[3] = prmt(l1, hhi, 0x7362u);
    }
}

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async4(void* smem, const void* gmem) {
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_all;\n" ::: "memory"); }

// A batch is UG groups; a group is 64 columns of the block's 16 rows: 3 uint4 of W a lane (L01, L23, NN) and the
// lane's 16 values of x (two uint4), as in r10's load_batch.
template <int UG>
struct CBatch {
    uint4 a[UG][3];
    uint4 b[UG][2];
};

template <int UG>
__device__ __forceinline__ void cload(CBatch<UG>& bt, const uint4* __restrict__ ap, const __nv_bfloat16* __restrict__ xr0,
                                      bool xin, int grp) {
#pragma unroll
    for (int gg = 0; gg < UG; ++gg) {
#pragma unroll
        for (int c = 0; c < 3; ++c) bt.a[gg][c] = __ldcs(ap + ((size_t)(grp + gg) * 3 + c) * 32);
        if (xin) {
            const uint4* xr = reinterpret_cast<const uint4*>(xr0 + (size_t)(grp + gg) * 64);
            bt.b[gg][0] = __ldg(xr);
            bt.b[gg][1] = __ldg(xr + 1);
        } else {
            bt.b[gg][0] = make_uint4(0u, 0u, 0u, 0u);
            bt.b[gg][1] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

// Piece j of a group: L words (L01.x, L01.y), (L01.z, L01.w), (L23.x, L23.y), (L23.z, L23.w), nibble word NN.j;
// x values 4j .. 4j+3 of the lane as in r10 (b0 = c.x or c.z, b1 = c.y or c.w of uint4 j >> 1).
template <int UG, int MODE>
__device__ __forceinline__ void cmma(float (&d)[4], const CBatch<UG>& bt) {
#pragma unroll
    for (int gg = 0; gg < UG; ++gg) {
        uint32_t a[4];
        dec8<MODE>(bt.a[gg][0].x, bt.a[gg][0].y, bt.a[gg][2].x, a);
        mma16816(d, a[0], a[1], a[2], a[3], bt.b[gg][0].x, bt.b[gg][0].y);
        dec8<MODE>(bt.a[gg][0].z, bt.a[gg][0].w, bt.a[gg][2].y, a);
        mma16816(d, a[0], a[1], a[2], a[3], bt.b[gg][0].z, bt.b[gg][0].w);
        dec8<MODE>(bt.a[gg][1].x, bt.a[gg][1].y, bt.a[gg][2].z, a);
        mma16816(d, a[0], a[1], a[2], a[3], bt.b[gg][1].x, bt.b[gg][1].y);
        dec8<MODE>(bt.a[gg][1].z, bt.a[gg][1].w, bt.a[gg][2].w, a);
        mma16816(d, a[0], a[1], a[2], a[3], bt.b[gg][1].z, bt.b[gg][1].w);
    }
}

// Warp 0, once its first batch is in: the block's table has landed (copied at the start), so start the copies of
// x[t][k] (as the aligned pair holding it) for every escape entry and token into shared memory.
__device__ __forceinline__ void esc_issue(const int* tab, uint32_t (*xs)[8], const __nv_bfloat16* __restrict__ x,
                                          int M, int K, int lane) {
    cp_async_wait_all();
    __syncwarp();
    const int cnt = tab[0];
    for (int i = lane; i < cnt; i += 32) {
        const __nv_bfloat16* xp = x + (tab[8 + 2 * i] & 8190);
        for (int t = 0; t < M; ++t) cp_async4(&xs[i][t], xp + (size_t)t * K);
    }
}

// Block b owns rows 16b .. 16b+15 (M <= 8 tokens). Its S warps take equal stretches of the K/64 groups, two batches
// in flight, add their FP32 sums in shared memory; then each output adds its row's escape entries in table order
// (one FMA each) and the block's scale.
template <int UG, int S, int MODE>
__global__ void __launch_bounds__(S * 32) cproj_k(const uint4* __restrict__ wc, const int* __restrict__ tabg,
                                                 const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
                                                 int M, int N, int K) {
    __shared__ float red[S][4][32];
    __shared__ __align__(16) int tab[TW];
    __shared__ uint32_t xs[CAP][8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, q = lane & 3;
    const int KG = K / 64;
    int g0 = warp * KG / S, g1 = (warp + 1) * KG / S;
    if constexpr (MODE == 5) {   // warp 0 also issues the escape copies: give it a shorter stretch
        const int W0 = KG / S - 2 * UG;
        g0 = warp == 0 ? 0 : W0 + (warp - 1) * (KG - W0) / (S - 1);
        g1 = warp == 0 ? W0 : W0 + warp * (KG - W0) / (S - 1);
    }
    const uint4* ap = wc + (size_t)blockIdx.x * KG * 96 + lane;
    const bool xin = g < M;
    const __nv_bfloat16* xr0 = x + (size_t)(xin ? g : 0) * K + 16 * q;
    if (warp == 0) cp_async16(&tab[lane * 4], tabg + (size_t)blockIdx.x * TW + lane * 4);
    bool pend = warp == 0;
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    int grp = g0;
    const int nfull = (g1 - g0) / UG;
    CBatch<UG> b0, b1;
    if (nfull > 0) cload(b0, ap, xr0, xin, grp);
    int i = 0;
    for (; i + 2 <= nfull; i += 2) {
        cload(b1, ap, xr0, xin, grp + UG);                 // the next batch is on the way ...
        cmma<UG, MODE>(d, b0);                             // ... while this one is decoded and multiplied
        if ((MODE < 2 || MODE == 4 || MODE == 5) && pend) { esc_issue(tab, xs, x, M, K, lane); pend = false; }
        if (i + 2 < nfull) cload(b0, ap, xr0, xin, grp + 2 * UG);
        cmma<UG, MODE>(d, b1);
        grp += 2 * UG;
    }
    if (i < nfull) { cmma<UG, MODE>(d, b0); grp += UG; }
    for (; grp < g1; ++grp) {
        CBatch<1> bs;
        cload(bs, ap, xr0, xin, grp);
        cmma<1, MODE>(d, bs);
    }
    if ((MODE < 2 || MODE == 4 || MODE == 5) && pend) esc_issue(tab, xs, x, M, K, lane);
#pragma unroll
    for (int c = 0; c < 4; ++c) red[warp][c][lane] = d[c];
    if (warp == 0) cp_async_wait_all();
    __syncthreads();
    const unsigned char* off = reinterpret_cast<const unsigned char*>(tab + 2);
    const float scale = __int_as_float(tab[1]);
    for (int c = warp; c < 4; c += S) {                    // d[c]: row g (+8 if c & 2), token 2q (+1 if c & 1)
        float t = 0.0f;
#pragma unroll
        for (int w2 = 0; w2 < S; ++w2) t += red[w2][c][lane];
        const int row = g + ((c & 2) ? 8 : 0);
        const int m = 2 * q + (c & 1);
        if (m < M) {
            const int e1 = off[row + 1];
            for (int e = ((MODE < 2 || MODE >= 5) ? off[row] : e1); e < e1; ++e) {
                const int code = tab[8 + 2 * e];
                const uint32_t xv = (MODE == 6) ? __ldg(reinterpret_cast<const unsigned*>(x + (size_t)m * K + (code & 8190))) : xs[e][m];
                const float xf = __uint_as_float((code & 1) ? (xv & 0xffff0000u) : (xv << 16));
                t = fmaf(xf, __int_as_float(tab[9 + 2 * e]), t);
            }
            out[(size_t)m * N + (size_t)blockIdx.x * 16 + row] = __float2bfloat16(t * scale);
        }
    }
}

template <int UG, int S, int MODE>
void launch(const torch::Tensor& wc, const torch::Tensor& tab, const torch::Tensor& x, torch::Tensor& out,
            int M, int N, int K) {
    cproj_k<UG, S, MODE><<<N / 16, S * 32, 0, at::cuda::getCurrentCUDAStream()>>>(
        (const uint4*)wc.data_ptr(), tab.data_ptr<int>(), (const __nv_bfloat16*)x.data_ptr(),
        (__nv_bfloat16*)out.data_ptr(), M, N, K);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// The decoder alone, for prepare()'s check: every lane's 4 pieces of every group, written in r10's packed order.
__global__ void cdec_k(const uint4* __restrict__ wc, uint4* __restrict__ outp, long long T) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    const long long bg = t >> 5;
    const int lane = (int)(t & 31);
    const uint4 L01 = wc[(bg * 3 + 0) * 32 + lane], L23 = wc[(bg * 3 + 1) * 32 + lane], NN = wc[(bg * 3 + 2) * 32 + lane];
    uint32_t a[4];
    dec8<0>(L01.x, L01.y, NN.x, a); outp[(bg * 4 + 0) * 32 + lane] = make_uint4(a[0], a[1], a[2], a[3]);
    dec8<0>(L01.z, L01.w, NN.y, a); outp[(bg * 4 + 1) * 32 + lane] = make_uint4(a[0], a[1], a[2], a[3]);
    dec8<0>(L23.x, L23.y, NN.z, a); outp[(bg * 4 + 2) * 32 + lane] = make_uint4(a[0], a[1], a[2], a[3]);
    dec8<0>(L23.z, L23.w, NN.w, a); outp[(bg * 4 + 3) * 32 + lane] = make_uint4(a[0], a[1], a[2], a[3]);
}

}  // namespace okc_ara_xd_v1

torch::Tensor cproj(torch::Tensor x, torch::Tensor wc, torch::Tensor tab, int64_t n, int64_t ug, int64_t s, int64_t mode) {
    TORCH_CHECK(x.dim() == 2 && x.scalar_type() == torch::kBFloat16 && x.is_contiguous(), "cproj: x must be [M, K] bf16");
    const int M = (int)x.size(0), K = (int)x.size(1), N = (int)n;
    TORCH_CHECK(M >= 1 && M <= 8 && K % 64 == 0 && K <= 8192 && N % 16 == 0 && wc.size(1) * 64 == K &&
                wc.size(0) * 16 >= N && tab.size(0) == wc.size(0), "cproj: unsupported shape");
    auto out = torch::empty({M, N}, x.options());
    const int key = (int)mode * 1000 + (int)ug * 100 + (int)s;
    switch (key) {
#define CMPK(md, u, ss) case md * 1000 + u * 100 + ss: okc_ara_xd_v1::launch<u, ss, md>(wc, tab, x, out, M, N, K); break;
        CMPK(0, 1, 4) CMPK(0, 1, 8) CMPK(0, 1, 16) CMPK(0, 2, 4) CMPK(0, 2, 8) CMPK(0, 2, 16) CMPK(0, 4, 4) CMPK(0, 4, 8)
        CMPK(1, 1, 8) CMPK(1, 2, 4) CMPK(1, 2, 8) CMPK(1, 2, 16) CMPK(2, 2, 4) CMPK(2, 2, 8) CMPK(2, 2, 16) CMPK(3, 2, 4) CMPK(3, 2, 8) CMPK(3, 2, 16) CMPK(4, 2, 4) CMPK(4, 2, 8) CMPK(4, 2, 16) CMPK(5, 2, 4) CMPK(5, 2, 8) CMPK(5, 2, 16) CMPK(6, 2, 4) CMPK(6, 2, 8) CMPK(6, 2, 16)
#undef CMPK
        default: TORCH_CHECK(false, "cproj: no kernel for ug ", ug, " s ", s, " mode ", mode);
    }
    return out;
}

torch::Tensor cdec(torch::Tensor wc) {
    TORCH_CHECK(wc.dim() == 5 && wc.size(2) == 3 && wc.size(3) == 32 && wc.size(4) == 4 && wc.is_contiguous(), "cdec: wc");
    const long long nbk = wc.size(0), G = wc.size(1);
    auto out = torch::empty({nbk, G * 4, 32, 8}, wc.options().dtype(torch::kInt16));
    const long long T = nbk * G * 32;
    okc_ara_xd_v1::cdec_k<<<(unsigned)((T + 255) / 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        (const uint4*)wc.data_ptr(), (uint4*)out.data_ptr(), T);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

_cmp = load_inline("okc_ara_xd_v1", CMP_CPP, cuda_sources=CMP_CUDA,
                   functions=["cproj", "cdec"], extra_cuda_cflags=["-O3"], verbose=False)

CMP_ROWS = {"qkv_gate": None, "o": None, "pooler": None, "unpooler": 1024}   # rows the 1-8 token shapes compute


def cmp_layer(w):
    """Compress one BF16 layer and check it bit for bit: ((wc, tab), info), or (None, info) to stay on r12's path."""
    wc, tab, info = ccompress(w)
    if wc is None:
        return None, info
    if not cverify(w, wc, tab):
        return None, {**info, "why": "rebuilt weights differ"}
    if not torch.equal(_cmp.cdec(wc), cdecode_ref(wc)):
        return None, {**info, "why": "GPU decoder differs from the reference decoder"}
    return (wc, tab), info


_cmp_prev_prepare = prepare
_cmp_prev_run = run
_cmp_prev_default = default
CMP_PREV_CONFIG = dict(CONFIG)


def prepare(weights):
    state = _cmp_prev_prepare(weights)
    state["cmp"], state["cmp_info"] = {}, {}
    for name, rows in CMP_ROWS.items():
        w = weights.get(name)
        if w is None or w.dtype != torch.bfloat16 or w.dim() != 2:
            continue
        c, info = cmp_layer((w[:rows] if rows else w).contiguous())
        state["cmp"][name] = c
        state["cmp_info"][name] = info
        print(f"compress {name}: {'12-bit' if c is not None else 'stays BF16'} {info}", flush=True)
    return state


def run(data, state, cfg):
    if cfg["path"] == "cmp":
        x, layer, n = data["x"], data["config"]["layer"], data["config"]["n"]
        c = state["cmp"].get(layer)
        if c is not None and x.shape[0] <= 8 and n <= c[0].shape[0] * 16:
            return _cmp.cproj(x, c[0], c[1], n, cfg["ug"], cfg["s"], cfg.get("mode", 0))
        m = x.shape[0]                               # this layer stayed BF16: r12's choice for the shape
        return _cmp_prev_run(data, state, CMP_PREV_CONFIG.get((layer, m)) or _cmp_prev_default(m, layer))
    return _cmp_prev_run(data, state, cfg)


CMP = {   # (layer, m) -> the compressed kernel at that shape
    ('qkv_gate', 1): {'path': 'cmp', 'ug': 2, 's': 8, 'mode': 6},
    ('o', 1): {'path': 'cmp', 'ug': 2, 's': 4, 'mode': 6},
    ('pooler', 1): {'path': 'cmp', 'ug': 2, 's': 8},
    ('qkv_gate', 8): {'path': 'cmp', 'ug': 2, 's': 8, 'mode': 6},
    ('pooler', 8): {'path': 'cmp', 'ug': 2, 's': 8},
    ('unpooler', 8): {'path': 'cmp', 'ug': 2, 's': 16},
    ('o', 8): {'path': 'cmp', 'ug': 2, 's': 4, 'mode': 6},
}
CONFIG = {**CMP_PREV_CONFIG, **CMP}


def default(m, layer):
    if layer != "router" and 1 < m < 8 and (layer, 8) in CMP:   # 2-7 tokens: the 8-token kernel
        return CMP[(layer, 8)]
    return _cmp_prev_default(m, layer)


def kernel_fn(data, state):
    m, layer = data["config"]["m"], data["config"]["layer"]
    return run(data, state, CONFIG.get((layer, m)) or default(m, layer))


CMP_SWEEP = [(2, 4, 0), (2, 8, 0), (2, 16, 0), (2, 4, 1), (2, 8, 1), (2, 16, 1), (2, 4, 2), (2, 8, 2), (2, 16, 2), (2, 4, 3), (2, 8, 3), (2, 16, 3)]
CMP_EXTRA = {('unpooler', 1): [{'path': 'cta', 'ug': 2, 's': 16}]}


def configs_for(m, layer):
    """harness/sweep.py: r12's choice for the shape, then the compressed kernel's candidates (1-8 tokens)."""
    base = CMP_PREV_CONFIG.get((layer, m)) or _cmp_prev_default(m, layer)
    if layer == "router" or m > 8:
        return [base]
    out = [base] + [c for c in CMP_EXTRA.get((layer, m), []) if c != base]
    for ug, s, mode in CMP_SWEEP:
        c = {"path": "cmp", "ug": ug, "s": s, "mode": mode} if mode else {"path": "cmp", "ug": ug, "s": s}
        if c not in out:
            out.append(c)
    return out


# ==== tile's round-2 section (from lab/tile/tl_r2.py) ========================================
# ---- tile lab, round 2: quack's CuTe-DSL SM90 GEMM on the 128/256-token BF16 layers -----------------------------
# lab/notebook/tile.md. quack 0.6.5 (in the judge's image) JIT-compiles, per config, a persistent warp-specialized
# TMA + wgmma GEMM (~1-2 s each, offline, through the CuTe DSL; nothing here edits quack). out = x @ W^T runs either
# with W's rows on wgmma's M side and the tokens on N ("swap": A = W, B = x, D = out^T, m-major) or the other way
# round. Split-K is quack's in-kernel fixup: SERIAL (splits add their FP32 partials into an L2 workspace in split
# order, the last split finishes the tile), PARALLEL (arrival order; quack zero-fills the workspace every call) or
# SEPARATE (partials stored, then quack's reduce kernel). SERIAL runs on a semaphore + workspace made once in
# prepare() (the finishing split resets its flag), so its graph holds one kernel and no fills.

import quack.gemm as _tq_gemm
from quack.gemm_config import SplitKMode as _TqMode
from quack.gemm_default_epi import GemmDefaultEpiMixin as _TqEpi
from quack.gemm_tvm_ffi_utils import launch_gemm as _tq_launch
from quack.gemm_tvm_ffi_utils import make_varlen_args as _tq_varlen
from quack.gemm_tvm_ffi_utils import plan_scheduler_args as _tq_sched

_TQ_MODES = {"serial": _TqMode.SERIAL, "parallel": _TqMode.PARALLEL, "separate": _TqMode.SEPARATE,
             "sepx": _TqMode.SEPARATE}
_TQ_SEM = 1 << 16                 # int32 split-K flags (zero between calls)
_TQ_WS = 1 << 23                  # FP32 split-K workspace (32 MB)
_tq_plans = {}                    # quack launch plans by config and operand shapes/strides (metadata only)

# Mode "sepx": quack's SEPARATE GEMM writes its FP32 partials [split][token][n] into the persistent workspace, then
# this kernel sums them into BF16: two float4 a thread, lane-contiguous loads issued before the adds,
# launched with programmatic stream serialization (PDL) so it is resident while the GEMM drains, waiting on
# griddepcontrol.wait. Replaces quack's reduce kernel (128 threads, no PDL: 2.18 / 3.14 us in the 11:47 profile).
TQ_RED_CPP = "torch::Tensor tq_splitk_sum(torch::Tensor ws, torch::Tensor out, int64_t s, int64_t t, int64_t n, int64_t pdl);"
TQ_RED_CUDA = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>

namespace okc_tile {

template <int S>
__global__ void __launch_bounds__(256) splitk_sum(const float* __restrict__ ws, __nv_bfloat16* __restrict__ out,
                                                  long long nvec, long long sstride) {
    // [s][t][n] partials, nvec = t * n / 4 float4 vectors per split. Lane-contiguous 16-byte loads (a warp reads
    // 512 contiguous bytes an instruction), two vectors a thread 256 apart, all loads issued before the adds.
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
    long long v0 = (long long)blockIdx.x * 512 + threadIdx.x, v1 = v0 + 256;
    bool ok0 = v0 < nvec, ok1 = v1 < nvec;
    float4 a[S][2];
#pragma unroll
    for (int s = 0; s < S; ++s) {
        const float4* p = reinterpret_cast<const float4*>(ws + s * sstride);
        if (ok0) a[s][0] = p[v0];
        if (ok1) a[s][1] = p[v1];
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        if (h == 0 ? !ok0 : !ok1) continue;
        float r0 = a[0][h].x, r1 = a[0][h].y, r2 = a[0][h].z, r3 = a[0][h].w;
#pragma unroll
        for (int s = 1; s < S; ++s) { r0 += a[s][h].x; r1 += a[s][h].y; r2 += a[s][h].z; r3 += a[s][h].w; }
        __nv_bfloat162 lo = __floats2bfloat162_rn(r0, r1), hi = __floats2bfloat162_rn(r2, r3);
        uint2 o;
        o.x = *reinterpret_cast<unsigned*>(&lo);
        o.y = *reinterpret_cast<unsigned*>(&hi);
        reinterpret_cast<uint2*>(out)[h == 0 ? v0 : v1] = o;
    }
}

}  // namespace okc_tile

torch::Tensor tq_splitk_sum(torch::Tensor ws, torch::Tensor out, int64_t s, int64_t t, int64_t n, int64_t pdl) {
    TORCH_CHECK(n % 8 == 0 && ws.numel() >= s * t * n && out.is_contiguous() && out.numel() == t * n);
    long long nvec = t * n / 4, sstride = t * n;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)((nvec + 511) / 512));
    cfg.blockDim = dim3(256);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = c10::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = pdl ? 1 : 0;
    const float* w = ws.data_ptr<float>();
    __nv_bfloat16* o = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
    switch (s) {
        case 2: C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, okc_tile::splitk_sum<2>, w, o, nvec, sstride)); break;
        case 3: C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, okc_tile::splitk_sum<3>, w, o, nvec, sstride)); break;
        case 4: C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, okc_tile::splitk_sum<4>, w, o, nvec, sstride)); break;
        case 5: C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, okc_tile::splitk_sum<5>, w, o, nvec, sstride)); break;
        case 6: C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, okc_tile::splitk_sum<6>, w, o, nvec, sstride)); break;
        case 7: C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, okc_tile::splitk_sum<7>, w, o, nvec, sstride)); break;
        case 8: C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, okc_tile::splitk_sum<8>, w, o, nvec, sstride)); break;
        default: TORCH_CHECK(false, "tq_splitk_sum: split must be 2..8");
    }
    return out;
}
"""
_tqr = load_inline("okc_tile_red_v2", TQ_RED_CPP, cuda_sources=TQ_RED_CUDA, functions=["tq_splitk_sum"],
                   extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)


def _tq_sepx(plan, A, B, out, cfg, state):
    """SEPARATE split-K on the persistent workspace: quack's GEMM writes the partials, my PDL kernel sums them."""
    sk, t, n = cfg["split"], out.shape[0], out.shape[1]
    ws3 = state["tq_ws"][: sk * t * n].view(sk, t, n)
    dg = ws3.transpose(1, 2) if cfg["swap"] else ws3          # D's majorness: m-major for swap, n-major otherwise
    epi = plan.epi_static
    if epi is None:
        epi = _TqEpi.EpilogueArguments(alpha=None, beta=None, mRowVecBroadcast=None, mColVecBroadcast=None,
                                       add_to_output=None, rounding_mode=None, sr_seed=None, split_k_semaphore=None,
                                       split_k_workspace=None, mSFD=None, sfd_norm_const=None, mSFDCol=None)
    _tq_launch(plan, A, B, dg, None, epi, _tq_sched(plan, None, None, None, A=A), _tq_varlen(None, None, None),
               None, None)
    return _tqr.tq_splitk_sum(state["tq_ws"], out, sk, t, n, cfg.get("pdl", 1))


def _tq_call(data, state, cfg):
    x, layer, n = data["x"], data["config"]["layer"], data["config"]["n"]
    w = state["w"][layer][0]
    if n != w.shape[0]:
        w = w[:n]
    out = torch.empty((x.shape[0], n), dtype=torch.bfloat16, device=x.device)
    if cfg["swap"]:
        A, B, D = w.unsqueeze(0), x.unsqueeze(0), out.t().unsqueeze(0)
    else:
        A, B, D = x.unsqueeze(0), w.unsqueeze(0), out.unsqueeze(0)
    tm, tn, cm, cn = cfg["tm"], cfg["tn"], cfg.get("cm", 1), cfg.get("cn", 1)
    sk, mode = cfg.get("split", 1), cfg.get("mode", "serial")
    key = (tm, tn, cm, cn, cfg.get("pp", 0), sk, mode, cfg.get("tk"), cfg.get("sw", 8),
           tuple(A.shape), A.stride(), tuple(B.shape), B.stride(), D.stride())
    plan = _tq_plans.get(key)
    if mode == "sepx" and plan is not None and 2 <= sk <= 8 and sk * out.numel() <= _TQ_WS and n % 8 == 0:
        return _tq_sepx(plan, A, B, out, cfg, state)
    L, mk, nk = D.shape
    ntm = -(-(-(-mk // tm)) // cm) * cm
    ntn = -(-(-(-nk // tn)) // cn) * cn
    if plan is None or sk == 1 or mode != "serial" or L * ntm * ntn * tm * tn > _TQ_WS or L * ntm * ntn > _TQ_SEM:
        _tq_plans[key] = _tq_gemm.gemm(A, B, D, None, None, tile_M=tm, tile_N=tn, cluster_M=cm, cluster_N=cn,
                                       tile_K=cfg.get("tk"), pingpong=bool(cfg.get("pp", 0)), persistent=True,
                                       is_dynamic_persistent=False, max_swizzle_size=cfg.get("sw", 8),
                                       split_k=sk, split_k_mode=_TQ_MODES[mode])
        return out
    sem = state["tq_sem"][: L * ntm * ntn].view(L, ntm, ntn)
    ws = state["tq_ws"][: L * ntm * ntn * tm * tn].view(L, ntm, ntn, tm * tn)
    epi = _TqEpi.EpilogueArguments(alpha=None, beta=None, mRowVecBroadcast=None, mColVecBroadcast=None,
                                   add_to_output=None, rounding_mode=None, sr_seed=None,
                                   split_k_semaphore=sem.permute(1, 2, 0), split_k_workspace=ws.permute(3, 1, 2, 0),
                                   mSFD=None, sfd_norm_const=None, mSFDCol=None)
    _tq_launch(plan, A, B, D, None, epi, _tq_sched(plan, None, None, None, A=A), _tq_varlen(None, None, None),
               None, None)
    return out


_TQ_SHAPE = {"qkv_gate": (2304, 8192), "o": (8192, 1024), "pooler": (4096, 8192), "unpooler": (8192, 4096)}


def _tq_space1(m, layer):
    """Sweep 1 (results/sweep_20261028_11372*): tile families x splits filling one (pingpong: two) waves x modes."""
    n, k = _TQ_SHAPE[layer]
    fams = ([(1, 64, 128, 1), (1, 128, 128, 1), (1, 128, 128, 0), (1, 192, 128, 0), (1, 256, 128, 0),
             (0, 64, 128, 1), (0, 64, 256, 1), (0, 128, 128, 0), (0, 128, 256, 0)] if m <= 128 else
            [(1, 64, 256, 1), (1, 64, 128, 1), (1, 128, 128, 1), (1, 128, 256, 0), (1, 128, 128, 0),
             (1, 256, 128, 0), (0, 64, 256, 1), (0, 128, 256, 0), (0, 256, 128, 0), (0, 128, 128, 0)])
    out = []
    for swap, tm, tn, pp in fams:
        mk, nk = (n, m) if swap else (m, n)
        tiles = -(-mk // tm) * -(-nk // tn)
        splits = {max(1, 132 // tiles)} | ({max(1, 264 // tiles)} if pp else set())
        for s in sorted(splits):
            if k // 64 < 2 * s and s > 1:
                continue
            for mode in (["serial"] if s == 1 else ["serial", "parallel", "separate"]):
                out.append({"path": "tq", "swap": swap, "tm": tm, "tn": tn, "pp": pp, "split": s, "mode": mode})
    return out


def _tq_space(m, layer):
    """Sweep 5: the leading SEPARATE configs with quack's reduce kernel vs mine ("sepx"), with and without PDL."""
    S = {"swap": 1, "tm": 64, "path": "tq"}
    T = {
        ("qkv_gate", 128): [dict(S, tn=128, pp=0, split=3, cm=4), dict(S, tn=128, pp=0, split=3, tk=128)],
        ("pooler", 128): [dict(S, tn=128, pp=1, split=2, tk=128), dict(S, tn=128, pp=0, split=2, tk=128)],
        ("qkv_gate", 256): [dict(S, tn=256, pp=0, split=3), dict(S, tn=256, pp=1, split=3)],
        ("pooler", 256): [dict(S, tn=256, pp=1, split=2), dict(S, tn=256, pp=0, split=2)],
    }
    out = []
    for c in T.get((layer, m), []):
        out += [dict(c, mode="separate"), dict(c, mode="sepx", pdl=1), dict(c, mode="sepx", pdl=0)]
    return out


def _tq_space4(m, layer):
    """Sweep 4: qkv_gate m128, sweep 3's leader (cooperative 64x128, split 3, cluster 4x1) next to its tile_K 128
    and pingpong combinations; pooler m256, the two leading variants."""
    S = {"swap": 1, "tm": 64, "pp": 0, "mode": "separate", "path": "tq"}
    T = {
        ("qkv_gate", 128): [dict(S, tn=128, split=3, cm=4), dict(S, tn=128, split=3, cm=4, tk=128),
                            dict(S, tn=128, split=3, cm=4, pp=1, tk=128), dict(S, tn=128, split=3, tk=128),
                            dict(S, tn=128, split=3, pp=1)],
        ("pooler", 256): [dict(S, tn=256, split=2, pp=1), dict(S, tn=256, split=2)],
    }
    return T.get((layer, m), [])


def _tq_space3(m, layer):
    """Sweep 3: the leading configs of sweeps 1-2 against the entry's kernel, timed with many pairs."""
    S = {"swap": 1, "tm": 64, "pp": 1}
    T = {
        ("qkv_gate", 128): [dict(S, tn=128, split=3), dict(S, tn=128, split=3, cm=4), dict(S, tn=128, split=3, pp=0),
                            dict(S, tn=128, split=3, pp=0, cm=2), dict(S, tn=128, split=3, tk=128),
                            dict(S, tn=128, split=3, pp=0, cm=4)],
        ("o", 128): [dict(S, tn=128, split=1, pp=0), dict(S, tn=128, split=1), dict(S, tn=128, split=1, pp=0, tk=128)],
        ("pooler", 128): [dict(S, tn=128, split=2, tk=128), dict(S, tn=128, split=2),
                          dict(S, tn=128, split=2, pp=0, tk=128)],
        ("unpooler", 128): [dict(S, tn=128, split=1), dict(S, tn=128, split=1, pp=0),
                            dict(S, tn=128, split=1, pp=0, tk=128)],
        ("qkv_gate", 256): [dict(S, tn=256, split=3, pp=0), dict(S, tn=256, split=3)],
        ("o", 256): [dict(S, tn=256, split=1), dict(S, tn=256, split=1, pp=0)],
        ("pooler", 256): [dict(S, tn=256, split=2), dict(S, tn=256, split=2, sw=2), dict(S, tn=256, split=2, pp=0)],
        ("unpooler", 256): [dict(S, tn=256, split=1, pp=0)],
    }
    return [dict(c, path="tq", mode="separate" if c["split"] > 1 else "serial") for c in T.get((layer, m), [])]


def _tq_space2(m, layer):
    """Sweep 2: around sweep 1's best families, SEPARATE split-K only; x multicast over a cluster of 2 or 4 CTAs
    (swap: x is B, shared along cluster M; noswap: x is A, shared along cluster N), tile_K 128, raster groups."""
    out = []

    def add(swap, tm, tn, pp, split, cls=(1,), tks=(None,), sws=(8,)):
        for cl in cls:
            for tk in tks:
                for sw in sws:
                    c = {"path": "tq", "swap": swap, "tm": tm, "tn": tn, "pp": pp, "split": split,
                         "mode": "separate" if split > 1 else "serial"}
                    if cl > 1:
                        c["cm" if swap else "cn"] = cl
                    if tk:
                        c["tk"] = tk
                    if sw != 8:
                        c["sw"] = sw
                    out.append(c)

    if (layer, m) == ("qkv_gate", 128):
        add(1, 64, 128, 1, 3, cls=(1, 2, 4), tks=(None, 128))
        add(1, 64, 128, 1, 3, sws=(1, 2))
        add(1, 64, 128, 1, 2, cls=(1, 2))
        add(1, 64, 128, 1, 4, cls=(1, 2))
        add(1, 64, 128, 0, 3, cls=(1, 2))
        add(1, 128, 128, 1, 7, cls=(1, 2))
        add(0, 128, 128, 0, 7, cls=(1, 2))
    elif (layer, m) == ("o", 128):
        add(1, 64, 128, 1, 1, cls=(1, 2), tks=(None, 128))
        add(1, 64, 128, 0, 1, cls=(1, 2))
        add(1, 64, 128, 1, 1, sws=(1, 2))
    elif (layer, m) == ("pooler", 128):
        add(1, 64, 128, 1, 2, cls=(1, 2, 4), tks=(None, 128))
        add(0, 128, 128, 0, 4, cls=(1, 2))
        add(1, 128, 128, 0, 4, cls=(1, 2))
        add(1, 64, 128, 0, 2, cls=(1, 2))
    elif (layer, m) == ("unpooler", 128):
        add(1, 64, 128, 1, 1, cls=(1, 2), tks=(None, 128))
        add(1, 64, 128, 0, 1, cls=(1, 2))
        add(1, 64, 128, 1, 1, sws=(1, 2))
    elif (layer, m) == ("qkv_gate", 256):
        add(1, 64, 256, 1, 3, cls=(1, 2, 4))
        add(1, 64, 256, 1, 3, sws=(1, 2))
        add(1, 64, 256, 0, 3, cls=(1, 2))
        add(1, 64, 256, 1, 2, cls=(1, 2))
        add(1, 128, 256, 0, 7, cls=(1, 2))
    elif (layer, m) == ("o", 256):
        add(1, 64, 256, 1, 1, cls=(1, 2))
        add(1, 128, 128, 1, 1, cls=(1, 2))
        add(0, 128, 128, 0, 1, cls=(1, 2))
        add(1, 64, 256, 0, 1, cls=(1, 2))
    elif (layer, m) == ("pooler", 256):
        add(1, 64, 256, 1, 2, cls=(1, 2))
        add(1, 64, 256, 1, 2, sws=(1, 2))
        add(1, 64, 256, 0, 2, cls=(1, 2))
        add(0, 256, 128, 0, 4, cls=(1, 2))
        add(1, 128, 256, 0, 4, cls=(1, 2))
        add(1, 64, 256, 1, 3)
    elif (layer, m) == ("unpooler", 256):
        add(1, 64, 256, 1, 1, cls=(1, 2))
        add(1, 64, 256, 0, 1, cls=(1, 2))
        add(1, 128, 128, 0, 1, cls=(1, 2))
        add(0, 128, 128, 0, 1, cls=(1, 2))
    return out


TQ_CONFIG = {
    ('qkv_gate', 128): {'path': 'tq', 'swap': 1, 'tm': 64, 'tn': 128, 'pp': 0, 'split': 3, 'mode': 'sepx', 'pdl': 1, 'cm': 4},
    ('pooler', 128): {'path': 'tq', 'swap': 1, 'tm': 64, 'tn': 128, 'pp': 0, 'split': 2, 'mode': 'sepx', 'pdl': 1, 'tk': 128},
    ('pooler', 256): {'path': 'tq', 'swap': 1, 'tm': 64, 'tn': 256, 'pp': 1, 'split': 2, 'mode': 'separate'},
}                    # (layer, m) -> quack config, the shapes it wins (filled from the sweeps)

_tq_prev_prepare = prepare
_tq_prev_run = run
_tq_prev_default = default
TQ_BASE_CONFIG = dict(CONFIG)


def prepare(weights):
    state = _tq_prev_prepare(weights)
    dev = weights["qkv_gate"].device
    state["tq_sem"] = torch.zeros(_TQ_SEM, dtype=torch.int32, device=dev)
    state["tq_ws"] = torch.empty(_TQ_WS, dtype=torch.float32, device=dev)
    for (layer, m), cfg in TQ_CONFIG.items():      # compile + plan every quack kernel the entry can route to
        k = _TQ_SHAPE[layer][1]
        data = {"x": torch.zeros((m, k), dtype=torch.bfloat16, device=dev),
                "config": {"m": m, "n": _TQ_SHAPE[layer][0], "k": k, "layer": layer}}
        for _ in range(2):
            _tq_call(data, state, cfg)
    torch.cuda.synchronize()
    return state


def run(data, state, cfg):
    if cfg["path"] == "tq":
        return _tq_call(data, state, cfg)
    return _tq_prev_run(data, state, cfg)


CONFIG = {**TQ_BASE_CONFIG, **TQ_CONFIG}


def default(m, layer):
    if layer != "router" and 64 < m <= 256:      # nearby token counts: the quack kernel of the scored size above
        near = 128 if m <= 128 else 256
        if (layer, near) in TQ_CONFIG:
            return dict(TQ_CONFIG[(layer, near)])
    return _tq_prev_default(m, layer)


def configs_for(m, layer):
    """harness/sweep.py: the entry's choice, cuBLAS, and quack's candidates at 128/256 tokens."""
    base = CONFIG.get((layer, m)) or default(m, layer)
    if layer == "router" or m not in (128, 256):
        return [base]
    out = [base] + ([{"path": "cublas"}] if base.get("path") != "cublas" else [])
    return out + [c for c in _tq_space(m, layer) if c != base]


def kernel_fn(data, state):
    m, layer = data["config"]["m"], data["config"]["layer"]
    return run(data, state, CONFIG.get((layer, m)) or default(m, layer))


# ==== router's round-2 section (from lab/router/router_r4.py) ========================================
# ---- router lab, round 2 (router_r4): the router at 33-256 tokens on wgmma (`rkc`), built by
# kernels/lab/router/build_r4.py from lab/router/rt_v11.py. Everything above is r12_round1.py byte for byte.
# r12's rkw at 128/256 tokens: k split over 128 plain blocks, all W and x of a block copied to shared memory up front,
# mma.sync, FP32 partials summed by a second (PDL) kernel. Here: the same grid and loads (W and x 128-byte swizzled as
# they are copied), one warpgroup per 64 rows of W multiplying by wgmma m64nNk16 from shared memory (gemm's
# descriptors and wgmma wrapper, r12's okc_gemm_wg_r1), FP32 partials to an L2 workspace, and the blocks of a tile
# finishing its sum themselves after a per-tile arrival counter (the grid is co-resident: 128 blocks, one per SM).
# rkc: the two CTAs of a cluster hold neighbouring k slices of a tile; each pushes the half of its FP32 partial
# its neighbour owns through DSMEM (st.async into the neighbour's receive buffer, counted by its mbarrier)
# and writes one pair sum of its own half to the workspace: half the L2 bytes both ways.
# rt_v7/rt_v8/rt_v9 stamps and claim runs: lab/notebook/router.md. Its CUDA lives in namespace rtr4.

RKC4 = [(1, 64, 8, 1, 0), (1, 256, 4, 1, 0)]   # (NWG warpgroups = 64 NWG rows, NT tokens, G k blocks of 64[, FU, FN])

RX4_CPP = "torch::Tensor r4_rkc(torch::Tensor x, torch::Tensor wg, int64_t vid, torch::Tensor ts);"

RX4_CUDA = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <cstdio>

namespace rtr4 {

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


// ===================== rkb: rkw in one kernel =====================
// Every block writes its FP32 partial to the workspace, arrives on its tile's counter (atomicAdd after a fence), waits
// until all KS blocks of the tile have arrived, then finishes 1/KS of the tile's outputs from the KS partials (in L2).
// The grid must be co-resident (the host checks blocks <= SMs x blocks per SM, else it runs rkw); the counter is never
// reset: a block that draws ticket a waits for the next multiple of KS above a, so counters stay aligned per variant.
__device__ __forceinline__ unsigned ld_acquire(const unsigned* p) {
    unsigned v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
    return v;
}

template <int G, int WR, int MTW, int MI>
__global__ void __launch_bounds__(WR * 32, 1) rkb_kernel(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
                                                         float4* __restrict__ ws, unsigned* __restrict__ cnt,
                                                         float* __restrict__ out, int M, int N) {
    constexpr int KG = 128, NT = WR * 32, KS = KG / G, TOK = 8 * MTW, U = 32 * MTW * WR, LDS = G * 64 + 8;
    constexpr int UB = U / KS;                                  // units this block finishes
    static_assert(KS * G == KG && UB * KS == U, "shape");
    extern __shared__ __align__(16) unsigned char smem[];
    uint4* wsm = reinterpret_cast<uint4*>(smem);                                    // [WR][G][8][32]
    __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem + (size_t)WR * G * 8 * 32 * 16);   // [TOK][LDS]
    const int lane = threadIdx.x & 31, wr = threadIdx.x >> 5, g = lane >> 2, q = lane & 3;
    const int ks = blockIdx.x, m0 = blockIdx.z * TOK, Mt = min(TOK, M - m0), gbase = ks * G;
    const __nv_bfloat16* xg = x + (size_t)m0 * 8192;
#pragma unroll 1
    for (int i = 0; i < G; ++i) {
        for (int idx = threadIdx.x; idx < WR * 256; idx += NT) {
            const int w2 = idx >> 8, e = idx & 255;
            const int nb = blockIdx.y * WR + w2;
            cp16(s2u(wsm + ((size_t)(w2 * G + i) * 256 + e)), wp + ((size_t)(nb * KG + gbase + i) * 8) * 32 + e, 16u);
        }
        for (int idx = threadIdx.x; idx < TOK * 8; idx += NT) {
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
    const int tile = blockIdx.z * gridDim.y + blockIdx.y;
    float4* wsb = ws + ((size_t)tile * KS + ks) * U;
#pragma unroll
    for (int mt = 0; mt < MTW; ++mt)
        __stcg(wsb + (mt * WR + wr) * 32 + lane, make_float4(d[0][mt][0], d[0][mt][1], d[0][mt][2], d[0][mt][3]));
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned a = atomicAdd(cnt + tile, 1u);
        const unsigned target = (a / KS + 1) * KS;
        for (int it = 0; (int)(ld_acquire(cnt + tile) - target) < 0; ++it) {
            __nanosleep(32);
            if (it > (1 << 22)) break;                          // never hang a container on a bug
        }
    }
    __syncthreads();
    constexpr int TPU0 = NT / UB < 1 ? 1 : NT / UB;
    constexpr int TPU1 = TPU0 > 8 ? 8 : TPU0;
    constexpr int TPU = TPU1 > KS ? KS : TPU1;                   // threads per unit (each sums KS / TPU slices)
    const float4* base = ws + (size_t)tile * KS * U;
    for (int b = threadIdx.x; b < UB * TPU; b += NT) {
        const int e = b / TPU, sl = b - e * TPU, u = ks * UB + e;
        float4 t = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 4
        for (int s2 = sl; s2 < KS; s2 += TPU) {
            const float4 r = __ldcg(base + (size_t)s2 * U + u);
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
            const int ln = u & 31, w2 = (u >> 5) % WR, mt = (u >> 5) / WR;
            const int row = (blockIdx.y * WR + w2) * 16 + (ln >> 2), tok = m0 + mt * 8 + 2 * (ln & 3);
            if (tok < M) { out[(size_t)tok * N + row] = t.x; out[(size_t)tok * N + row + 8] = t.z; }
            if (tok + 1 < M) { out[(size_t)(tok + 1) * N + row] = t.y; out[(size_t)(tok + 1) * N + row + 8] = t.w; }
        }
    }
}

template <int G, int WR, int MTW, int MI>
void rkb_launch(const uint4* wp, const __nv_bfloat16* x, float* out, int M, int N, const at::TensorOptions& opt) {
    constexpr int KG = 128, NT = WR * 32, KS = KG / G, TOK = 8 * MTW, U = 32 * MTW * WR, LDS = G * 64 + 8;
    constexpr size_t SMEM = (size_t)WR * G * 8 * 32 * 16 + (size_t)TOK * LDS * 2;
    const int ty = N / (16 * WR), tz = (M + TOK - 1) / TOK, tiles = ty * tz;
    auto k1 = rkb_kernel<G, WR, MTW, MI>;
    static bool ready = false;
    static int capacity = 0;
    static at::Tensor cnt;
    if (!ready) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(k1, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM));
        int nb = 0, dev = 0, sms = 0;
        C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k1, NT, SMEM));
        C10_CUDA_CHECK(cudaGetDevice(&dev));
        C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
        capacity = nb * sms;
        cnt = torch::zeros({1 << 14}, opt.dtype(torch::kInt32));
        ready = true;
    }
    if (KS * tiles > capacity || tiles > (1 << 14)) {           // not co-resident: the two-kernel path
        rkw_launch<G, WR, MTW, MI>(wp, x, out, M, N, 0, opt);
        return;
    }
    auto ws = torch::empty({(int64_t)tiles * KS * U * 4}, opt);
    k1<<<dim3(KS, ty, tz), NT, SMEM, at::cuda::getCurrentCUDAStream()>>>(
        wp, x, (float4*)ws.data_ptr<float>(), (unsigned*)cnt.data_ptr<int>(), out, M, N);
    C10_CUDA_CHECK(cudaGetLastError());
}



// ===================== rkg: rkb with wgmma (rt_v8) =====================
// rt_v7's stamps (lab/notebook/router.md 11:50): rkb's mma.sync runs at 30-43% of the tensor peak (0.43 us a 64-k group
// at 128 tokens, 1.2 us at 256) and sets the pace once data flows. Same grid, loads (cp.async, all groups up front),
// workspace and per-tile counter as rkb; the math is one warpgroup per 64 rows of W: wgmma m64nNTk16 with A = W
// (hi, then lo, 8 KB tiles pre-swizzled in prepare) and B = x (NT tokens x 64 k, swizzled as it is copied), both
// read by the tensor cores from shared memory (gemm's 128-byte-swizzle descriptors, r12's okc_gemm_wg_r1).
// The accumulator fragment of m64nN is mma.sync m16n8's repeated over N/8, so rkb's units and epilogue are unchanged.
__device__ __forceinline__ unsigned long long gtimer() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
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

__device__ __forceinline__ void wgmma_n64(float (&d)[32], uint64_t da, uint64_t db) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1, 0, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "l"(da), "l"(db), "r"(1));
}
__device__ __forceinline__ void wgmma_n128(float (&d)[64], uint64_t da, uint64_t db) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
        : "l"(da), "l"(db), "r"(1));
}
__device__ __forceinline__ void wgmma_n256(float (&d)[128], uint64_t da, uint64_t db) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %130, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, %128, %129, p, 1, 1, 0, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
        : "l"(da), "l"(db), "r"(1));
}


template <int NT> __device__ __forceinline__ void wgmma_t(float (&d)[NT / 2], uint64_t da, uint64_t db);
template <> __device__ __forceinline__ void wgmma_t<64>(float (&d)[32], uint64_t da, uint64_t db) { wgmma_n64(d, da, db); }
template <> __device__ __forceinline__ void wgmma_t<128>(float (&d)[64], uint64_t da, uint64_t db) { wgmma_n128(d, da, db); }
template <> __device__ __forceinline__ void wgmma_t<256>(float (&d)[128], uint64_t da, uint64_t db) { wgmma_n256(d, da, db); }

template <int NWG, int NT, int G>
constexpr size_t rkg_smem() { return (size_t)NWG * G * 16384 + (size_t)G * NT * 128 + 1024; }

// Grid (KS, N / (64 NWG), token tiles). wg4: [N/64][128 k blocks][2 planes][64 rows][64 k] BF16, 16-byte chunk c of
// row r stored at chunk c ^ (r % 8). Stamps as rt_v7's rkbt when ts != nullptr.
template <int NWG, int NT, int G>
__global__ void __launch_bounds__(NWG * 128, 1) rkg_kernel(const uint4* __restrict__ wg4, const __nv_bfloat16* __restrict__ x,
                                                           float4* __restrict__ ws, unsigned* __restrict__ cnt,
                                                           float* __restrict__ out, int M, int N,
                                                           unsigned long long* __restrict__ ts) {
    constexpr int KG = 128, NTH = NWG * 128, KS = KG / G, WR = 4 * NWG, MTW = NT / 8, U = 32 * MTW * WR, UB = U / KS;
    constexpr uint32_t WT = 16384u, XT = (uint32_t)NT * 128u;
    static_assert(KS * G == KG && UB * KS == U && G <= 8, "shape");
    extern __shared__ __align__(16) unsigned char smem[];
    const uint32_t base = (s2u(smem) + 1023u) & ~1023u;
    const uint32_t sW = base, sX = base + (uint32_t)NWG * G * WT;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, cw = warp >> 2;
    const int ks = blockIdx.x, m0 = blockIdx.z * NT, Mt = min(NT, M - m0), gbase = ks * G;
    const __nv_bfloat16* xg = x + (size_t)m0 * 8192;
    unsigned long long* tb = ts ? ts + (((size_t)blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) * 16 : nullptr;
    const bool rec = tb && tid == 0;
    if (rec) tb[0] = gtimer();
#pragma unroll 1
    for (int i = 0; i < G; ++i) {
        for (int idx = tid; idx < NWG * 1024; idx += NTH) {
            const int w2 = idx >> 10, e = idx & 1023;
            const int rt = blockIdx.y * NWG + w2;
            cp16(sW + (uint32_t)(w2 * G + i) * WT + (uint32_t)e * 16u, wg4 + ((size_t)(rt * KG + gbase + i) * 1024 + e), 16u);
        }
        for (int idx = tid; idx < NT * 8; idx += NTH) {
            const int r = idx >> 3, c = idx & 7;
            cp16(sX + (uint32_t)i * XT + (uint32_t)(r * 128 + ((c ^ (r & 7)) << 4)),
                 xg + (size_t)min(r, Mt - 1) * 8192 + (gbase + i) * 64 + c * 8, r < Mt ? 16u : 0u);
        }
        cp_commit();
    }
    if (rec) tb[1] = gtimer();
    float d[NT / 2];
#pragma unroll
    for (int j = 0; j < NT / 2; ++j) d[j] = 0.0f;
#pragma unroll
    for (int i = 0; i < G; ++i) {
        cp_wait_dyn(G - 1 - i);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncthreads();
        if (rec) tb[2 + i] = gtimer();
        const uint32_t a0 = sW + (uint32_t)(cw * G + i) * WT, b0 = sX + (uint32_t)i * XT;
        fence_acc(d);
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            wgmma_t<NT>(d, desc_sw128(a0 + 32u * kk), desc_sw128(b0 + 32u * kk));
            wgmma_t<NT>(d, desc_sw128(a0 + 8192u + 32u * kk), desc_sw128(b0 + 32u * kk));
        }
        wg_commit();
    }
    wg_wait<0>();
    fence_acc(d);
    const int wr = warp;                                         // 16-row warp index in the block (cw * 4 + warp % 4)
    const int tile = blockIdx.z * gridDim.y + blockIdx.y;
    float4* wsb = ws + ((size_t)tile * KS + ks) * U;
#pragma unroll
    for (int mt = 0; mt < MTW; ++mt)
        __stcg(wsb + (mt * WR + wr) * 32 + lane, make_float4(d[4 * mt], d[4 * mt + 1], d[4 * mt + 2], d[4 * mt + 3]));
    __threadfence();
    __syncthreads();
    if (rec) tb[10] = gtimer();
    if (tid == 0) {
        const unsigned a = atomicAdd(cnt + tile, 1u);
        const unsigned target = (a / KS + 1) * KS;
        for (int it = 0; (int)(ld_acquire(cnt + tile) - target) < 0; ++it) {
            __nanosleep(32);
            if (it > (1 << 22)) break;                          // never hang a container on a bug
        }
    }
    __syncthreads();
    if (rec) tb[11] = gtimer();
    constexpr int TPU0 = NTH / UB < 1 ? 1 : NTH / UB;
    constexpr int TPU1 = TPU0 > 8 ? 8 : TPU0;
    constexpr int TPU = TPU1 > KS ? KS : TPU1;
    const float4* basep = ws + (size_t)tile * KS * U;
    for (int b = tid; b < UB * TPU; b += NTH) {
        const int e = b / TPU, sl = b - e * TPU, u = ks * UB + e;
        float4 t = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 4
        for (int s2 = sl; s2 < KS; s2 += TPU) {
            const float4 r = __ldcg(basep + (size_t)s2 * U + u);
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
            const int ln = u & 31, w2 = (u >> 5) % WR, mt = (u >> 5) / WR;
            const int row = (blockIdx.y * WR + w2) * 16 + (ln >> 2), tok = m0 + mt * 8 + 2 * (ln & 3);
            if (tok < M) { out[(size_t)tok * N + row] = t.x; out[(size_t)tok * N + row + 8] = t.z; }
            if (tok + 1 < M) { out[(size_t)(tok + 1) * N + row] = t.y; out[(size_t)(tok + 1) * N + row + 8] = t.w; }
        }
    }
    if (tb) __syncthreads();                                  // uniform: ts is a kernel argument
    if (rec) tb[12] = gtimer();
}

template <int NWG, int NT, int G>
void rkg_launch(const uint4* wg4, const __nv_bfloat16* x, float* out, int M, int N, unsigned long long* ts,
                const at::TensorOptions& opt) {
    constexpr int KG = 128, NTH = NWG * 128, KS = KG / G, WR = 4 * NWG, MTW = NT / 8, U = 32 * MTW * WR;
    constexpr size_t SMEM = rkg_smem<NWG, NT, G>();
    const int ty = N / (64 * NWG), tz = (M + NT - 1) / NT, tiles = ty * tz;
    auto k1 = rkg_kernel<NWG, NT, G>;
    static bool ready = false;
    static int capacity = 0;
    static at::Tensor cnt;
    if (!ready) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(k1, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM));
        int nb = 0, dev = 0, sms = 0;
        C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k1, NTH, SMEM));
        C10_CUDA_CHECK(cudaGetDevice(&dev));
        C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
        capacity = nb * sms;
        cnt = torch::zeros({1 << 14}, opt.dtype(torch::kInt32));
        ready = true;
    }
    TORCH_CHECK(KS * tiles <= capacity && tiles <= (1 << 14), "rkg: grid not co-resident");
    auto ws = torch::empty({(int64_t)tiles * KS * U * 4}, opt);
    k1<<<dim3(KS, ty, tz), NTH, SMEM, at::cuda::getCurrentCUDAStream()>>>(
        wg4, x, (float4*)ws.data_ptr<float>(), (unsigned*)cnt.data_ptr<int>(), out, M, N, ts);
    C10_CUDA_CHECK(cudaGetLastError());
}


// ===================== rkc: rkg with the k reduction started in clusters of 2 (rt_v9) =====================
// rt_v8's stamps: with wgmma the math keeps pace with the data, and the FP32 partial's trip through L2 is what is
// left (store + fence 1.2 / 3.2 us, wait 0.6, read back 0.8 / 1.6 at 128 / 256 tokens). Here the two CTAs of a
// cluster hold neighbouring k slices of one tile: each pushes the half of its partial the other owns (token tiles
// split in two) straight from registers with st.async into the peer's receive buffer, counted by the peer's mbarrier
// (my rt kernel's one-barrier scheme: cluster barrier arrived at the start, waited before the push), adds the
// peer's half to its own and writes only that half to the workspace; the finish then reads KS/2 pair sums.
// Half the L2 bytes in each direction, plus a 2-CTA DSMEM exchange.
__device__ __forceinline__ float4 add4(const float4& a, const float4& b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

template <int NWG, int NT, int G>
constexpr size_t rkc_smem() { return rkg_smem<NWG, NT, G>() + (size_t)16 * (8 * NT * NWG) + 64; }

template <int NWG, int NT, int G, int FU, int FN>
__global__ void __launch_bounds__(NWG * 128, 1) rkc_kernel(const uint4* __restrict__ wg4, const __nv_bfloat16* __restrict__ x,
                                                           float4* __restrict__ ws, unsigned* __restrict__ cnt,
                                                           float* __restrict__ out, int M, int N,
                                                           unsigned long long* __restrict__ ts) {
    constexpr int KG = 128, NTH = NWG * 128, KS = KG / G, NP = KS / 2, WR = 4 * NWG, MTW = NT / 8, U = 32 * MTW * WR;
    constexpr int UH = U / 2, UB = U / KS, MH = MTW / 2;
    constexpr uint32_t WT = 16384u, XT = (uint32_t)NT * 128u;
    static_assert(KS * G == KG && KS % 2 == 0 && MTW % 2 == 0 && UB * KS == U && G <= 8 && UH == 8 * NT * NWG, "shape");
    extern __shared__ __align__(16) unsigned char smem[];
    const uint32_t sbase = s2u(smem);
    const uint32_t base = (sbase + 1023u) & ~1023u;
    const uint32_t sW = base, sX = base + (uint32_t)NWG * G * WT, sR = sX + (uint32_t)G * XT;
    const uint32_t bar = sR + (uint32_t)UH * 16u;
    const float4* recv = reinterpret_cast<const float4*>(smem + (sR - sbase));
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, cw = warp >> 2;
    const int ks = blockIdx.x, m0 = blockIdx.z * NT, Mt = min(NT, M - m0), gbase = ks * G;
    const uint32_t rank = cta_rank(), peer = rank ^ 1u;
    const __nv_bfloat16* xg = x + (size_t)m0 * 8192;
    unsigned long long* tb = ts ? ts + (((size_t)blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) * 16 : nullptr;
    const bool rec = tb && tid == 0;
    if (rec) tb[0] = gtimer();
    if (tid == 0) {
        mbar_init(bar, 1);
        mbar_expect(bar, (uint32_t)UH * 16u);
        fence_init();
    }
    cl_arrive_relaxed();                     // waited on before the push: the peer's mbarrier is initialised by then
#pragma unroll 1
    for (int i = 0; i < G; ++i) {
        for (int idx = tid; idx < NWG * 1024; idx += NTH) {
            const int w2 = idx >> 10, e = idx & 1023;
            const int rt = blockIdx.y * NWG + w2;
            cp16(sW + (uint32_t)(w2 * G + i) * WT + (uint32_t)e * 16u, wg4 + ((size_t)(rt * KG + gbase + i) * 1024 + e), 16u);
        }
        for (int idx = tid; idx < NT * 8; idx += NTH) {
            const int r = idx >> 3, c = idx & 7;
            cp16(sX + (uint32_t)i * XT + (uint32_t)(r * 128 + ((c ^ (r & 7)) << 4)),
                 xg + (size_t)min(r, Mt - 1) * 8192 + (gbase + i) * 64 + c * 8, r < Mt ? 16u : 0u);
        }
        cp_commit();
    }
    if (rec) tb[1] = gtimer();
    float d[NT / 2];
#pragma unroll
    for (int j = 0; j < NT / 2; ++j) d[j] = 0.0f;
#pragma unroll
    for (int i = 0; i < G; ++i) {
        cp_wait_dyn(G - 1 - i);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncthreads();
        if (rec) tb[2 + i] = gtimer();
        const uint32_t a0 = sW + (uint32_t)(cw * G + i) * WT, b0 = sX + (uint32_t)i * XT;
        fence_acc(d);
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            wgmma_t<NT>(d, desc_sw128(a0 + 32u * kk), desc_sw128(b0 + 32u * kk));
            wgmma_t<NT>(d, desc_sw128(a0 + 8192u + 32u * kk), desc_sw128(b0 + 32u * kk));
        }
        wg_commit();
    }
    wg_wait<0>();
    fence_acc(d);
    const int wr = warp;
    cl_wait();
    const uint32_t rrecv = mapa_u32(sR, peer), rbar = mapa_u32(bar, peer);
    if (rank == 0) {                         // I own token tiles 0 .. MH-1; the peer owns MH .. MTW-1
#pragma unroll
        for (int h = 0; h < MH; ++h)
            st_async4(rrecv + (uint32_t)(((h * WR + wr) * 32 + lane) * 16),
                      make_float4(d[4 * (MH + h)], d[4 * (MH + h) + 1], d[4 * (MH + h) + 2], d[4 * (MH + h) + 3]), rbar);
    } else {
#pragma unroll
        for (int h = 0; h < MH; ++h)
            st_async4(rrecv + (uint32_t)(((h * WR + wr) * 32 + lane) * 16),
                      make_float4(d[4 * h], d[4 * h + 1], d[4 * h + 2], d[4 * h + 3]), rbar);
    }
    for (int it = 0; !mbar_try(bar, 0); ++it)
        if (it > (1 << 22)) break;           // never hang a container on a bug
    if (rec) tb[10] = gtimer();
    const int tile = blockIdx.z * gridDim.y + blockIdx.y;
    float4* wsb = ws + ((size_t)tile * NP + (ks >> 1)) * U;
    if (rank == 0) {
#pragma unroll
        for (int h = 0; h < MH; ++h)
            __stcg(wsb + (h * WR + wr) * 32 + lane,
                   add4(make_float4(d[4 * h], d[4 * h + 1], d[4 * h + 2], d[4 * h + 3]), recv[(h * WR + wr) * 32 + lane]));
    } else {
#pragma unroll
        for (int h = 0; h < MH; ++h)
            __stcg(wsb + ((MH + h) * WR + wr) * 32 + lane,
                   add4(make_float4(d[4 * (MH + h)], d[4 * (MH + h) + 1], d[4 * (MH + h) + 2], d[4 * (MH + h) + 3]),
                        recv[(h * WR + wr) * 32 + lane]));
    }
    if constexpr (FN == 0) __threadfence();
    __syncthreads();
    if (rec) tb[11] = gtimer();
    if (tid == 0) {
        if constexpr (FN == 1) __threadfence();                 // cumulative: covers the CTA's stores before the barrier
        const unsigned a = atomicAdd(cnt + tile, 1u);
        const unsigned target = (a / KS + 1) * KS;
        for (int it = 0; (int)(ld_acquire(cnt + tile) - target) < 0; ++it) {
            __nanosleep(32);
            if (it > (1 << 22)) break;
        }
    }
    __syncthreads();
    if (rec) tb[12] = gtimer();
    constexpr int TPU0 = NTH / UB < 1 ? 1 : NTH / UB;
    constexpr int TPU1 = TPU0 > 8 ? 8 : TPU0;
    constexpr int TPU = TPU1 > NP ? NP : TPU1;
    const float4* basep = ws + (size_t)tile * NP * U;
    for (int b = tid; b < UB * TPU; b += NTH) {
        const int e = b / TPU, sl = b - e * TPU, u = ks * UB + e;
        float4 t = make_float4(0.f, 0.f, 0.f, 0.f);
        if constexpr (FU == 1) {
            constexpr int NL = (NP + TPU - 1) / TPU;
            float4 r[NL];
#pragma unroll
            for (int j = 0; j < NL; ++j) {
                const int s2 = sl + j * TPU;
                r[j] = s2 < NP ? __ldcg(basep + (size_t)s2 * U + u) : make_float4(0.f, 0.f, 0.f, 0.f);
            }
#pragma unroll
            for (int j = 0; j < NL; ++j) { t.x += r[j].x; t.y += r[j].y; t.z += r[j].z; t.w += r[j].w; }
        } else {
#pragma unroll 4
            for (int s2 = sl; s2 < NP; s2 += TPU) {
                const float4 r = __ldcg(basep + (size_t)s2 * U + u);
                t.x += r.x; t.y += r.y; t.z += r.z; t.w += r.w;
            }
        }
#pragma unroll
        for (int off = TPU / 2; off > 0; off >>= 1) {
            t.x += __shfl_down_sync(0xffffffffu, t.x, off, TPU);
            t.y += __shfl_down_sync(0xffffffffu, t.y, off, TPU);
            t.z += __shfl_down_sync(0xffffffffu, t.z, off, TPU);
            t.w += __shfl_down_sync(0xffffffffu, t.w, off, TPU);
        }
        if (sl == 0) {
            const int ln = u & 31, w2 = (u >> 5) % WR, mt = (u >> 5) / WR;
            const int row = (blockIdx.y * WR + w2) * 16 + (ln >> 2), tok = m0 + mt * 8 + 2 * (ln & 3);
            if (tok < M) { out[(size_t)tok * N + row] = t.x; out[(size_t)tok * N + row + 8] = t.z; }
            if (tok + 1 < M) { out[(size_t)(tok + 1) * N + row] = t.y; out[(size_t)(tok + 1) * N + row + 8] = t.w; }
        }
    }
    if (tb) __syncthreads();
    if (rec) tb[13] = gtimer();
}

template <int NWG, int NT, int G, int FU, int FN>
void rkc_launch(const uint4* wg4, const __nv_bfloat16* x, float* out, int M, int N, unsigned long long* ts,
                const at::TensorOptions& opt) {
    constexpr int KG = 128, NTH = NWG * 128, KS = KG / G, NP = KS / 2, WR = 4 * NWG, MTW = NT / 8, U = 32 * MTW * WR;
    constexpr size_t SMEM = rkc_smem<NWG, NT, G>();
    const int ty = N / (64 * NWG), tz = (M + NT - 1) / NT, tiles = ty * tz;
    auto k1 = rkc_kernel<NWG, NT, G, FU, FN>;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(KS, ty, tz);
    cfg.blockDim = dim3(NTH);
    cfg.dynamicSmemBytes = SMEM;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 2;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    static bool ready = false;
    static int capacity = 0;
    static at::Tensor cnt;
    if (!ready) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(k1, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM));
        int ncl = 0;
        C10_CUDA_CHECK(cudaOccupancyMaxActiveClusters(&ncl, (void*)k1, &cfg));
        capacity = 2 * ncl;
        cnt = torch::zeros({1 << 14}, opt.dtype(torch::kInt32));
        ready = true;
    }
    TORCH_CHECK(KS * tiles <= capacity && tiles <= (1 << 14), "rkc: grid not co-resident");
    auto ws = torch::empty({(int64_t)tiles * NP * U * 4}, opt);
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, k1, wg4, x, (float4*)ws.data_ptr<float>(), (unsigned*)cnt.data_ptr<int>(),
                                      out, M, N, ts));
}


torch::Tensor rkc(torch::Tensor x, torch::Tensor wg, int64_t vid, torch::Tensor ts) {
    const int M = x.size(0), N = wg.size(0) * 64;
    TORCH_CHECK(x.size(1) == 8192 && x.is_contiguous(), "router x");
    auto out = torch::empty({M, N}, x.options().dtype(torch::kFloat32));
    const auto* w = (const uint4*)wg.data_ptr();
    const auto* xp = (const __nv_bfloat16*)x.data_ptr();
    float* op = out.data_ptr<float>();
    const auto opt = x.options().dtype(torch::kFloat32);
    unsigned long long* tsp = ts.numel() > 0 ? (unsigned long long*)ts.data_ptr() : nullptr;
    switch (vid) {
        case 0: rkc_launch<1, 64, 8, 1, 0>(w, xp, op, M, N, tsp, opt); break;
        case 1: rkc_launch<1, 256, 4, 1, 0>(w, xp, op, M, N, tsp, opt); break;
        default: TORCH_CHECK(false, "unknown rkc variant");
    }
    return out;
}

}  // namespace rtr4

torch::Tensor r4_rkc(torch::Tensor x, torch::Tensor wg, int64_t vid, torch::Tensor ts) { return rtr4::rkc(x, wg, vid, ts); }
"""

# wgmma needs sm_90a; an explicit -gencode keeps torch from adding its own sm_90 target (as gemm's module does).
_rx4 = load_inline("okc_router_rx4_v2", RX4_CPP, cuda_sources=RX4_CUDA, functions=["r4_rkc"],
                   extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)


def pack_g(hi, lo):
    """hi, lo [N, K] BF16 -> [N/64][K/64][2][64][64]: per 64-row tile and 64-column block, the hi then the lo tile,
    each with the 128-byte swizzle applied (16-byte chunk c of row r stored at chunk c ^ (r % 8)), as wgmma reads it."""
    n, k = hi.shape
    r = torch.arange(64, device=hi.device)
    c = torch.arange(8, device=hi.device)
    src = c[None, :] ^ (r[:, None] % 8)
    tiles = []
    for w in (hi, lo):
        t = w.reshape(n // 64, 64, k // 64, 8, 8).permute(0, 2, 1, 3, 4)       # [tile, k block, row, chunk, element]
        tiles.append(t[:, :, r[:, None], src, :])
    return torch.stack(tiles, 2).contiguous()                                  # [tile, k block, plane, row, chunk, e]


_rt4_prev_prepare = prepare
_rt4_prev_run = run
_rt4_prev_default = default
RT4_PREV_CONFIG = dict(CONFIG)


def prepare(weights):
    state = _rt4_prev_prepare(weights)
    w = weights["router"]
    hi = w.to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)
    state["router_g"] = pack_g(hi, lo)
    state["no_ts4"] = torch.empty(0, dtype=torch.int64, device=w.device)
    return state


def run(data, state, cfg):
    if cfg["path"] == "rkc4":               # router lab, round 2: k split over plain blocks, wgmma
        return _rx4.r4_rkc(data["x"], state["router_g"], cfg["v"], state["no_ts4"])
    return _rt4_prev_run(data, state, cfg)


ROUTER_R4 = {("router", 128): {"path": "rkc4", "v": 0}, ("router", 256): {"path": "rkc4", "v": 1}}
CONFIG = {**RT4_PREV_CONFIG, **ROUTER_R4}


def default(m, layer):
    if layer == "router" and 32 < m <= 256:      # instance 0 up to 128 tokens, 1 up to 256: at most 128 co-resident CTAs
        return {"path": "rkc4", "v": 0 if m <= 128 else 1}
    return _rt4_prev_default(m, layer)                # 1-32 tokens: r12's kernels; above 256: r12's two-kernel rkw


def kernel_fn(data, state):
    m, layer = data["config"]["m"], data["config"]["layer"]
    return run(data, state, CONFIG.get((layer, m)) or default(m, layer))


def configs_for(m, layer):
    """harness/sweep.py: the entry's config for the shape, plus r12's own router kernel as a candidate."""
    base = CONFIG.get((layer, m)) or default(m, layer)
    if layer != "router":
        return [base]
    r12 = RT4_PREV_CONFIG.get((layer, m)) or _rt4_prev_default(m, layer)
    return [base] + ([r12] if r12 != base else [])


# ==== skinny's round-2 section (from lab/skinny/sk_r2.py) ========================================
# ---- compress lab, round 2: the format (kernels/lab/compress/cfmt.py) --------------------------------------------
import torch

CBASE = 0x38      # decoded high byte = (s << 7) | (CBASE | j): exponents 112..127 in the scaled domain
CCAP = 60         # escape entries per 16-row block
CTW = 8 + 2 * CCAP   # int32 words of a block's table (512 bytes, one 16-byte copy per lane of a warp)


def cpack_idx(t):
    """r10's pack() for a tensor of any dtype: [N, K] -> [N/16, K/16, 32, 8]."""
    n, k = t.shape
    u = t.reshape(n // 16, 16, k // 64, 64).permute(0, 2, 1, 3)
    lane = torch.arange(32, device=t.device)
    g, q = lane // 4, lane % 4
    rows = torch.stack([g, g, g + 8, g + 8, g, g, g + 8, g + 8], 1)
    pieces = []
    for j in range(4):
        c = 16 * q + 4 * j
        cols = torch.stack([c, c + 1, c, c + 1, c + 2, c + 3, c + 2, c + 3], 1)
        pieces.append(u[:, :, rows, cols])
    return torch.stack(pieces, 2).reshape(n // 16, k // 16, 32, 8)


def _i32(v):
    """int64 holding a uint32 -> int32 with the same bits."""
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)


def _pow2_f64(e):
    """2.0 ** e as FP64, exactly, from the exponent bits (e an int64 tensor in [-1022, 1023]). torch.ldexp on CUDA is
    x * pow(2, e) and was not exact for every e on the H200 (ctest 11:40: a false 'in-window decode mismatch')."""
    return ((e + 1023) << 52).view(torch.float64)


def _two_diff(a, b):
    """a - b in FP64 and its exact rounding error (Knuth's TwoSum on a + (-b))."""
    s = a - b
    bb = s - a
    err = (a - (s - bb)) + (-b - bb)
    return s, err


def ccompress(w, cap=CCAP):
    """BF16 W [N, K] -> (wc, tab, info); wc and tab are None when this layer must stay uncompressed (info['why'])."""
    N, K = w.shape
    if w.dtype != torch.bfloat16 or N % 16 or K % 64 or K > 8192 or N == 0:
        return None, None, {"why": f"shape {tuple(w.shape)} / dtype {w.dtype} not supported"}
    dev = w.device
    bits = w.contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
    E = (bits >> 7) & 0xFF
    if bool((E == 0xFF).any()):
        return None, None, {"why": "non-finite weights"}
    s = bits >> 15
    L = bits & 0xFF
    Eh = E >> 1
    nbk = N // 16
    blk = torch.arange(N, device=dev).div(16, rounding_mode="floor")[:, None]
    hist = torch.bincount((blk * 128 + Eh).reshape(-1), minlength=nbk * 128).reshape(nbk, 128)
    cs = torch.cat([torch.zeros(nbk, 1, dtype=hist.dtype, device=dev), hist.cumsum(1)], 1)
    win = cs[:, 8:] - cs[:, :-8]                               # win[h] = weights with E >> 1 in [h, h + 7], h = 0..120
    # The window must hold the block's largest exponent, so nothing escapes above it and every decoded weight is below
    # 2.0 in the scaled domain (the kernel's FP32 sums then have the range of the unscaled ones, give or take the
    # factor 2^(2 (56 - hb)) on x); hb >= 1 keeps in-window weights normal numbers, hb <= 119 keeps the scale finite.
    ehmax = Eh.reshape(nbk, 16 * K).max(1).values             # [nbk]
    h = torch.arange(121, device=dev)[None, :]
    ok_h = (h >= 1) & (h <= 119) & (h >= ehmax[:, None] - 7) & (h <= ehmax[:, None])
    win = torch.where(ok_h, win, torch.full_like(win, -1))
    hb = win.argmax(1)                                         # [nbk]
    if not bool((win.gather(1, hb[:, None]) >= 0).all()):
        return None, None, {"why": "a block's largest exponent is outside what the format holds"}
    hbr = hb.repeat_interleave(16)[:, None]                    # [N, 1]
    j = Eh - hbr
    inw = (j >= 0) & (j <= 7)
    above = j > 7                                              # empty by the choice of hb; kept as a guard
    if bool(above.any()):
        return None, None, {"why": "a weight above the window"}
    jc = torch.where(inw, j, torch.where(above, torch.full_like(j, 7), torch.zeros_like(j)))
    Lc = torch.where(inw, L, torch.where(above, torch.full_like(L, 0x80), torch.zeros_like(L)))
    del j, E, Eh, bits
    # the decoded value in the scaled domain, and the weight in that domain (exact in FP64)
    dbits = (s << 15) | ((CBASE + jc) << 8) | Lc
    dbits16 = torch.where(dbits >= 2 ** 15, dbits - 2 ** 16, dbits).to(torch.int16)
    del dbits
    dec = dbits16.view(torch.bfloat16)
    a = w.double() * _pow2_f64(2 * (56 - hbr))                # exact: a power of two built from its bits
    if not bool((dec.double()[inw] == a[inw]).all()):           # cannot happen; the format's own check
        return None, None, {"why": "in-window decode mismatch"}
    esc_mask = ~inw
    ep = esc_mask.nonzero()                                    # [nesc, 2], row-major
    rows, cols = ep[:, 0], ep[:, 1]
    ae, de = a[rows, cols], dec[rows, cols].double()
    del a
    d64, err = _two_diff(ae, de)
    d32 = d64.float()
    one = (err == 0) & (d32.double() == d64) & torch.isfinite(d64)
    a32 = ae.float()
    two = ~one
    if not bool((a32.double()[two] == ae[two]).all()):
        return None, None, {"why": "an escape is not representable in FP32"}
    # entries: kind 0 = delta (one entry), kind 1 = -decoded and kind 2 = w' (two entries); sorted by (row, kind, k)
    e_rows = torch.cat([rows[one], rows[two], rows[two]])
    e_cols = torch.cat([cols[one], cols[two], cols[two]])
    e_kind = torch.cat([torch.zeros_like(rows[one]), torch.ones_like(rows[two]), torch.full_like(rows[two], 2)])
    e_val = torch.cat([d32[one], (-de[two]).float(), a32[two]])
    key = (e_rows * 4 + e_kind) * 8192 + e_cols
    order = torch.sort(key).indices
    e_rows, e_cols, e_val = e_rows[order], e_cols[order], e_val[order]
    e_blk = e_rows.div(16, rounding_mode="floor")
    counts = torch.bincount(e_blk, minlength=nbk)
    info = {"escapes": int(esc_mask.sum()), "entries": int(e_rows.numel()), "split": int(two.sum()),
            "max_per_block": int(counts.max()) if nbk else 0, "mean_per_block": float(counts.float().mean()),
            "zeros": int(((w.contiguous().view(torch.int16).to(torch.int32) & 0x7FFF) == 0).sum()),
            "above": int(above.sum()), "hb_min": int(hb.min()), "hb_max": int(hb.max()),
            "fraction": float(esc_mask.sum()) / (N * K)}
    if int(counts.max()) > cap:
        info["why"] = f"{int(counts.max())} escape entries in one block > {cap}"
        return None, None, info
    start = torch.cumsum(counts, 0) - counts
    pos = torch.arange(e_rows.numel(), device=dev) - start[e_blk]
    tab = torch.zeros(nbk, CTW, dtype=torch.int32, device=dev)
    tab[e_blk, 8 + 2 * pos] = ((e_rows % 16) * 8192 + e_cols).to(torch.int32)
    tab[e_blk, 9 + 2 * pos] = e_val.view(torch.int32)
    tab[:, 0] = counts.to(torch.int32)
    tab[:, 1] = ((127 + 2 * (hb - 56)) << 23).to(torch.int32)  # FP32 bits of 2^(2 (hb - 56)), exponent 17..253
    rc = torch.bincount(e_rows, minlength=N).reshape(nbk, 16)  # entries per row
    off = torch.zeros(nbk, 20, dtype=torch.uint8, device=dev)
    off[:, 1:17] = rc.cumsum(1).to(torch.uint8)
    tab[:, 2:7] = off.view(torch.int32)                        # bytes 8..27 (off[0..16] then padding)
    tab[:, 7] = hb.to(torch.int32)
    # the two planes in r10's packed order
    Ps, Pj, PL = cpack_idx(s), cpack_idx(jc), cpack_idx(Lc)   # [nbk, K/16, 32, 8] int64
    del s, jc, Lc
    Lw0 = PL[..., 0] | (PL[..., 1] << 8) | (PL[..., 2] << 16) | (PL[..., 3] << 24)
    Lw1 = PL[..., 4] | (PL[..., 5] << 8) | (PL[..., 6] << 16) | (PL[..., 7] << 24)
    nw = torch.zeros_like(Lw0)
    for c in range(4):
        byte = Pj[..., c] | (Ps[..., 4 + (c + 3) % 4] << 3) | (Pj[..., 4 + c] << 4) | (Ps[..., c] << 7)
        nw |= byte << (8 * c)
    del Ps, Pj, PL
    G = K // 64
    Lw0, Lw1, nw = (_i32(t).reshape(nbk, G, 4, 32) for t in (Lw0, Lw1, nw))
    L01 = torch.stack([Lw0[:, :, 0], Lw1[:, :, 0], Lw0[:, :, 1], Lw1[:, :, 1]], -1)
    L23 = torch.stack([Lw0[:, :, 2], Lw1[:, :, 2], Lw0[:, :, 3], Lw1[:, :, 3]], -1)
    NN = torch.stack([nw[:, :, 0], nw[:, :, 1], nw[:, :, 2], nw[:, :, 3]], -1)
    wc = torch.stack([L01, L23, NN], 2).contiguous()          # [nbk, G, 3, 32, 4]
    return wc, tab, info


def cdecode_ref(wc):
    """The kernel's decoder in torch: wc -> int16 bits of the decoded (scaled) weights, [N/16, K/16, 32, 8]."""
    nbk, G = wc.shape[0], wc.shape[1]
    u = wc.to(torch.int64) & 0xFFFFFFFF
    out = []
    for p in range(4):
        src = u[:, :, 0] if p < 2 else u[:, :, 1]
        l0, l1 = src[..., 2 * (p % 2)], src[..., 2 * (p % 2) + 1]
        n = u[:, :, 2][..., p]
        hlo = (n & 0x87878787) | 0x38383838
        r = ((n >> 4) | (n << 28)) & 0xFFFFFFFF
        hhi = (r & 0x87878787) | 0x38383838
        vals = [(((h >> (8 * c)) & 0xFF) << 8) | ((l >> (8 * c)) & 0xFF) for h, l in ((hlo, l0), (hhi, l1)) for c in range(4)]
        out.append(torch.stack(vals, -1))                      # [nbk, G, 32, 8]
    v = torch.stack(out, 2).reshape(nbk, G * 4, 32, 8)
    return torch.where(v >= 2 ** 15, v - 2 ** 16, v).to(torch.int16)


def cunpack(packed, N, K):
    """Inverse of cpack_idx: [N/16, K/16, 32, 8] -> [N, K]."""
    idx = cpack_idx(torch.arange(N * K, device=packed.device, dtype=torch.int64).reshape(N, K)).reshape(-1)
    flat = torch.empty(N * K, dtype=packed.dtype, device=packed.device)
    flat[idx] = packed.reshape(-1)
    return flat.reshape(N, K)


def centries(tab):
    """A table's entries as (block, row in block, k, FP32 value), in table order."""
    cnt = tab[:, 0].to(torch.int64)
    ent = torch.arange(CCAP, device=tab.device)[None, :] < cnt[:, None]
    bi, ei = ent.nonzero(as_tuple=True)
    code = tab[bi, 8 + 2 * ei].to(torch.int64)
    val = tab[bi, 9 + 2 * ei].contiguous().view(torch.float32)
    return bi, code >> 13, code & 8191, val


def cverify(w, wc, tab):
    """Rebuild W from (wc, tab) with the reference decoder, in FP64, applying each row's entries in table order;
    True when every weight matches its value exactly. Also checks the row offsets and counts the kernel uses."""
    N, K = w.shape
    nbk = N // 16
    d = cunpack(cdecode_ref(wc), N, K).view(torch.bfloat16).double()
    bi, r16, k, val = centries(tab)
    rows = bi * 16 + r16
    # offsets: row r of block b owns entries off[r] .. off[r+1]-1, entries sorted by row
    off = tab[:, 2:7].contiguous().view(torch.uint8)[:, :17].to(torch.int64)
    cnt = tab[:, 0].to(torch.int64)
    if not bool((off[:, 16] == cnt).all()) or not bool((off[:, 0] == 0).all()):
        return False
    pos = torch.arange(bi.numel(), device=w.device) - (torch.cumsum(cnt, 0) - cnt)[bi]
    if not bool(((off[bi, r16] <= pos) & (pos < off[bi, r16 + 1])).all()):
        return False
    # entries in table order: the first entry of a (row, k) pair, then the second (two-entry escapes)
    flat = rows * K + k
    srt = torch.sort(flat, stable=True)
    dup = torch.zeros_like(flat, dtype=torch.bool)
    dup[1:] = srt.values[1:] == srt.values[:-1]
    second = torch.empty_like(dup)
    second[srt.indices] = dup
    d = d.reshape(-1)
    for sel in (~second, second):
        d = d.index_put_((flat[sel],), val.double()[sel], accumulate=True)
    d = d.reshape(N, K)
    sc = tab[:, 1].view(torch.float32).double()
    rec = d * sc.repeat_interleave(16)[:, None]
    return bool((rec == w.double()).all())


def cemulate(x, wc, tab, N):
    """The kernel's arithmetic in torch (FP32 sums of x * decoded, then each row's entries in table order with one FMA
    each, done in FP64 and rounded, then the scale): out [M, N] FP32. For tests on the CPU."""
    K = x.shape[1]
    d = cunpack(cdecode_ref(wc), wc.shape[0] * 16, K).view(torch.bfloat16).float()[:N]
    xs = x.float()
    acc = xs @ d.T                                             # [M, N] FP32
    bi, r16, k, val = centries(tab)
    rows = bi * 16 + r16
    for i in range(rows.numel()):                              # table order (CPU tests only)
        r = int(rows[i])
        if r < N:
            acc[:, r] = (acc[:, r].double() + xs[:, int(k[i])].double() * float(val[i])).float()
    sc = tab[:, 1].view(torch.float32).repeat_interleave(16)[:N]
    return acc * sc[None, :]


# ---- skinny's round-2 kernels: one module (okc_skinny_r2_v1), the CUDA of the swept sections s12, s14 and s15
SKR2_CPP = 'torch::Tensor sk2_cwide(torch::Tensor x, torch::Tensor wc, torch::Tensor tab, int64_t n, int64_t s, int64_t nbuf, int64_t minb);\ntorch::Tensor sk2_cdec(torch::Tensor wc);\ntorch::Tensor sk2_cw2(torch::Tensor x, torch::Tensor wc, torch::Tensor tab, int64_t n, int64_t s, int64_t nbuf, int64_t minb);\ntorch::Tensor sk2_cpx(torch::Tensor x, torch::Tensor wc, torch::Tensor tab, int64_t n, int64_t s, int64_t minb);'

SKR2_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace skr2c {

constexpr int CAP = 60;              // escape entries a block (cfmt.CCAP)
constexpr int TW = 8 + 2 * CAP;      // int32 words of a block's table (cfmt.CTW): 512 bytes

__device__ __forceinline__ void mma16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
    return r;
}

// compress's dec8 (mode 0): one piece of r10's packed order (8 weights, the A fragment's four BF16x2 registers)
// from its two L words and its nibble word.
__device__ __forceinline__ void dec8(uint32_t l0, uint32_t l1, uint32_t n, uint32_t (&a)[4]) {
    const uint32_t hlo = (n & 0x87878787u) | 0x38383838u;
    const uint32_t hhi = (__funnelshift_r(n, n, 4) & 0x87878787u) | 0x38383838u;
    a[0] = prmt(l0, hlo, 0x5140u);
    a[1] = prmt(l0, hlo, 0x7362u);
    a[2] = prmt(l1, hhi, 0x5140u);
    a[3] = prmt(l1, hhi, 0x7362u);
}

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async4(void* smem, const void* gmem) {
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_all;\n" ::: "memory"); }

// One group (64 columns of the block's 16 rows): 3 uint4 of W a lane and MT token tiles of x (two uint4 each).
template <int MT>
struct CWB {
    uint4 a[3];
    uint4 b[MT][2];
};

template <int MT>
__device__ __forceinline__ void cw_load(CWB<MT>& bt, const uint4* __restrict__ ap, const __nv_bfloat16* __restrict__ x,
                                        int M, int K, int grp, int g, int q) {
#pragma unroll
    for (int c = 0; c < 3; ++c) bt.a[c] = __ldcs(ap + ((size_t)grp * 3 + c) * 32);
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

// Piece j: L words (L01.x, L01.y), (L01.z, L01.w), (L23.x, L23.y), (L23.z, L23.w), nibble word NN.j; x values 4j .. 4j+3
// of the lane (b0 = c.x or c.z, b1 = c.y or c.w of uint4 j >> 1), as in compress's cmma and r10's mma_batch.
template <int MT>
__device__ __forceinline__ void cw_mma(float (&d)[MT][4], const CWB<MT>& bt) {
    uint32_t a[4];
    dec8(bt.a[0].x, bt.a[0].y, bt.a[2].x, a);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) mma16816(d[mt], a[0], a[1], a[2], a[3], bt.b[mt][0].x, bt.b[mt][0].y);
    dec8(bt.a[0].z, bt.a[0].w, bt.a[2].y, a);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) mma16816(d[mt], a[0], a[1], a[2], a[3], bt.b[mt][0].z, bt.b[mt][0].w);
    dec8(bt.a[1].x, bt.a[1].y, bt.a[2].z, a);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) mma16816(d[mt], a[0], a[1], a[2], a[3], bt.b[mt][1].x, bt.b[mt][1].y);
    dec8(bt.a[1].z, bt.a[1].w, bt.a[2].w, a);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) mma16816(d[mt], a[0], a[1], a[2], a[3], bt.b[mt][1].z, bt.b[mt][1].w);
}

// Warp 0, once its first group is in: the table has landed (copied at the start), so copy x[t][k] (the aligned BF16
// pair holding it) of every escape entry and token into shared memory, xs[entry * TOK + token].
template <int TOK>
__device__ __forceinline__ void esc_issue(const int* tab, uint32_t* xs, const __nv_bfloat16* __restrict__ x,
                                          int M, int K, int lane) {
    cp_async_wait_all();
    __syncwarp();
    const int cnt = tab[0];
    for (int i = lane; i < cnt * M; i += 32) {
        const int e = i / M, t = i - e * M;
        cp_async4(&xs[e * TOK + t], x + (size_t)t * K + (tab[8 + 2 * e] & 8190));
    }
}

template <int MT, int S, int NBUF, int MINB>
__global__ void __launch_bounds__(S * 32, MINB) cwide_k(const uint4* __restrict__ wc, const int* __restrict__ tabg,
                                                      const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
                                                      int M, int N, int K) {
    constexpr int E = MT * 4, TOK = MT * 8;
    extern __shared__ __align__(16) float red[];                  // [S][E][32], then tab [TW], then xs [CAP][TOK]
    int* tab = reinterpret_cast<int*>(red + S * E * 32);
    uint32_t* xs = reinterpret_cast<uint32_t*>(tab + TW);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, q = lane & 3;
    const int KG = K / 64;
    const int g0 = warp * KG / S, n = (warp + 1) * KG / S - g0;
    const uint4* ap = wc + (size_t)blockIdx.x * KG * 96 + lane;
    if (warp == 0) cp_async16(&tab[lane * 4], tabg + (size_t)blockIdx.x * TW + lane * 4);
    bool pend = warp == 0;
    float d[MT][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) d[mt][0] = d[mt][1] = d[mt][2] = d[mt][3] = 0.0f;
    CWB<MT> buf[NBUF];
#pragma unroll
    for (int u = 0; u < NBUF - 1; ++u)
        if (u < n) cw_load<MT>(buf[u], ap, x, M, K, g0 + u, g, q);
    for (int i = 0; i < n; i += NBUF) {
#pragma unroll
        for (int u = 0; u < NBUF; ++u) {
            if (i + u < n) {
                if (i + u + NBUF - 1 < n)                              // keep NBUF - 1 groups on the way ...
                    cw_load<MT>(buf[(u + NBUF - 1) % NBUF], ap, x, M, K, g0 + i + u + NBUF - 1, g, q);
                cw_mma<MT>(d, buf[u]);                                 // ... while this one is decoded and multiplied
                if (pend) { esc_issue<TOK>(tab, xs, x, M, K, lane); pend = false; }
            }
        }
    }
    if (pend) esc_issue<TOK>(tab, xs, x, M, K, lane);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int c = 0; c < 4; ++c) red[(warp * E + mt * 4 + c) * 32 + lane] = d[mt][c];
    if (warp == 0) cp_async_wait_all();
    __syncthreads();
    const unsigned char* off = reinterpret_cast<const unsigned char*>(tab + 2);
    const float scale = __int_as_float(tab[1]);
    for (int e = warp; e < E; e += S) {                           // d[mt][c]: row g (+8 if c & 2), token mt*8 + 2q (+1 if c & 1)
        float t = 0.0f;
#pragma unroll
        for (int w2 = 0; w2 < S; ++w2) t += red[(w2 * E + e) * 32 + lane];
        const int c = e & 3, mt = e >> 2;
        const int row = g + ((c & 2) ? 8 : 0);
        const int m = mt * 8 + 2 * q + (c & 1);
        if (m < M) {
            const int e1 = off[row + 1];
            for (int ee = off[row]; ee < e1; ++ee) {
                const int code = tab[8 + 2 * ee];
                const uint32_t xv = xs[ee * TOK + m];
                const float xf = __uint_as_float((code & 1) ? (xv & 0xffff0000u) : (xv << 16));
                t = fmaf(xf, __int_as_float(tab[9 + 2 * ee]), t);
            }
            out[(size_t)m * N + (size_t)blockIdx.x * 16 + row] = __float2bfloat16(t * scale);
        }
    }
}

template <int MT, int S, int NBUF, int MINB>
void launch_cw(const torch::Tensor& wc, const torch::Tensor& tab, const torch::Tensor& x, torch::Tensor& out,
               int M, int N, int K) {
    const int smem = S * MT * 4 * 32 * 4 + TW * 4 + CAP * MT * 8 * 4;
    auto kern = cwide_k<MT, S, NBUF, MINB>;
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    kern<<<N / 16, S * 32, smem, at::cuda::getCurrentCUDAStream()>>>(
        (const uint4*)wc.data_ptr(), tab.data_ptr<int>(), (const __nv_bfloat16*)x.data_ptr(),
        (__nv_bfloat16*)out.data_ptr(), M, N, K);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor cwide(torch::Tensor x, torch::Tensor wc, torch::Tensor tab, int64_t n, int64_t s, int64_t nbuf, int64_t minb) {
    TORCH_CHECK(x.dim() == 2 && x.scalar_type() == torch::kBFloat16 && x.is_contiguous(), "sk2 cwide: x must be [M, K] bf16");
    const int M = (int)x.size(0), K = (int)x.size(1), N = (int)n;
    TORCH_CHECK(M >= 9 && M <= 32 && K % 64 == 0 && K <= 8192 && N % 16 == 0 && wc.size(1) * 64 == K &&
                wc.size(0) * 16 >= N && tab.size(0) == wc.size(0), "sk2 cwide: unsupported shape");
    auto out = torch::empty({M, N}, x.options());
    const int MT = M <= 16 ? 2 : 4;
    const int key = MT * 10000 + (int)s * 100 + (int)nbuf * 10 + (int)minb;
    switch (key) {
#define CWK(mt, ss, nb, mb) case mt * 10000 + ss * 100 + nb * 10 + mb: launch_cw<mt, ss, nb, mb>(wc, tab, x, out, M, N, K); break;
        CWK(4, 8, 2, 1) CWK(4, 8, 2, 2) CWK(4, 4, 2, 4) CWK(2, 8, 2, 2) CWK(2, 4, 2, 4) CWK(2, 8, 3, 2) CWK(2, 16, 2, 1)
#undef CWK
        default: TORCH_CHECK(false, "sk2 cwide: no kernel for MT ", MT, " s ", s, " nbuf ", nbuf, " minb ", minb);
    }
    return out;
}

// compress's cdec_k: the decoder alone, every lane's 4 pieces of every group in r10's packed order (prepare's check).
__global__ void cdec_k(const uint4* __restrict__ wc, uint4* __restrict__ outp, long long T) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    const long long bg = t >> 5;
    const int lane = (int)(t & 31);
    const uint4 L01 = wc[(bg * 3 + 0) * 32 + lane], L23 = wc[(bg * 3 + 1) * 32 + lane], NN = wc[(bg * 3 + 2) * 32 + lane];
    uint32_t a[4];
    dec8(L01.x, L01.y, NN.x, a); outp[(bg * 4 + 0) * 32 + lane] = make_uint4(a[0], a[1], a[2], a[3]);
    dec8(L01.z, L01.w, NN.y, a); outp[(bg * 4 + 1) * 32 + lane] = make_uint4(a[0], a[1], a[2], a[3]);
    dec8(L23.x, L23.y, NN.z, a); outp[(bg * 4 + 2) * 32 + lane] = make_uint4(a[0], a[1], a[2], a[3]);
    dec8(L23.z, L23.w, NN.w, a); outp[(bg * 4 + 3) * 32 + lane] = make_uint4(a[0], a[1], a[2], a[3]);
}

torch::Tensor cdec(torch::Tensor wc) {
    TORCH_CHECK(wc.dim() == 5 && wc.size(2) == 3 && wc.size(3) == 32 && wc.size(4) == 4 && wc.is_contiguous(), "sk2 cdec: wc");
    const long long nbk = wc.size(0), G = wc.size(1);
    auto out = torch::empty({nbk, G * 4, 32, 8}, wc.options().dtype(torch::kInt16));
    const long long T = nbk * G * 32;
    cdec_k<<<(unsigned)((T + 255) / 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        (const uint4*)wc.data_ptr(), (uint4*)out.data_ptr(), T);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

}  // namespace skr2c

torch::Tensor sk2_cwide(torch::Tensor x, torch::Tensor wc, torch::Tensor tab, int64_t n, int64_t s, int64_t nbuf, int64_t minb) {
    return skr2c::cwide(x, wc, tab, n, s, nbuf, minb);
}

torch::Tensor sk2_cdec(torch::Tensor wc) { return skr2c::cdec(wc); }


namespace skr2w {

constexpr int CAP = 60;              // escape entries a block (cfmt.CCAP)
constexpr int TW = 8 + 2 * CAP;      // int32 words of a block's table (cfmt.CTW): 512 bytes

__device__ __forceinline__ void mma16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
    return r;
}

// compress's dec8 (mode 0)
__device__ __forceinline__ void dec8(uint32_t l0, uint32_t l1, uint32_t n, uint32_t (&a)[4]) {
    const uint32_t hlo = (n & 0x87878787u) | 0x38383838u;
    const uint32_t hhi = (__funnelshift_r(n, n, 4) & 0x87878787u) | 0x38383838u;
    a[0] = prmt(l0, hlo, 0x5140u);
    a[1] = prmt(l0, hlo, 0x7362u);
    a[2] = prmt(l1, hhi, 0x5140u);
    a[3] = prmt(l1, hhi, 0x7362u);
}

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async4(void* smem, const void* gmem) {
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_all;\n" ::: "memory"); }

template <int MT>
struct C2B {
    uint4 a[2][3];
    uint4 b[MT][2];
};

template <int MT>
__device__ __forceinline__ void c2_load(C2B<MT>& bt, const uint4* __restrict__ ap, size_t bstride,
                                        const __nv_bfloat16* __restrict__ x, int M, int K, int grp, int g, int q) {
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int c = 0; c < 3; ++c) bt.a[r][c] = __ldcs(ap + r * bstride + ((size_t)grp * 3 + c) * 32);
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

template <int MT>
__device__ __forceinline__ void c2_mma(float (&d)[2][MT][4], const C2B<MT>& bt) {
    uint32_t w[4];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        dec8(bt.a[r][0].x, bt.a[r][0].y, bt.a[r][2].x, w);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) mma16816(d[r][mt], w[0], w[1], w[2], w[3], bt.b[mt][0].x, bt.b[mt][0].y);
        dec8(bt.a[r][0].z, bt.a[r][0].w, bt.a[r][2].y, w);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) mma16816(d[r][mt], w[0], w[1], w[2], w[3], bt.b[mt][0].z, bt.b[mt][0].w);
        dec8(bt.a[r][1].x, bt.a[r][1].y, bt.a[r][2].z, w);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) mma16816(d[r][mt], w[0], w[1], w[2], w[3], bt.b[mt][1].x, bt.b[mt][1].y);
        dec8(bt.a[r][1].z, bt.a[r][1].w, bt.a[r][2].w, w);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) mma16816(d[r][mt], w[0], w[1], w[2], w[3], bt.b[mt][1].z, bt.b[mt][1].w);
    }
}

template <int MT, int S, int NBUF, int MINB>
__global__ void __launch_bounds__(S * 32, MINB) cw2_k(const uint4* __restrict__ wc, const int* __restrict__ tabg,
                                                    const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
                                                    int M, int N, int K) {
    constexpr int E = MT * 4, TOK = MT * 8;
    extern __shared__ __align__(16) float red[];                  // [S][2][E][32], then tab [2][TW], then xs [2][CAP][TOK]
    int* tab = reinterpret_cast<int*>(red + S * 2 * E * 32);
    uint32_t* xs = reinterpret_cast<uint32_t*>(tab + 2 * TW);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, q = lane & 3;
    const int KG = K / 64;
    const int g0 = warp * KG / S, n = (warp + 1) * KG / S - g0;
    const size_t bstride = (size_t)KG * 96;                         // uint4s of one row block
    const uint4* ap = wc + (size_t)blockIdx.x * 2 * bstride + lane;
    if (warp < 2) cp_async16(&tab[warp * TW + lane * 4], tabg + ((size_t)blockIdx.x * 2 + warp) * TW + lane * 4);
    float d[2][MT][4];
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) d[r][mt][0] = d[r][mt][1] = d[r][mt][2] = d[r][mt][3] = 0.0f;
    C2B<MT> buf[NBUF];
#pragma unroll
    for (int u = 0; u < NBUF - 1; ++u)
        if (u < n) c2_load<MT>(buf[u], ap, bstride, x, M, K, g0 + u, g, q);
    if (warp < 2) {                                               // row block 2b + warp: its escape entries' x, lane = token
        cp_async_wait_all();
        __syncwarp();
        const int* tb = tab + warp * TW;
        const int cnt = tb[0];
        if (lane < M)
            for (int e = 0; e < cnt; ++e)
                cp_async4(&xs[(warp * CAP + e) * TOK + lane], x + (size_t)lane * K + (tb[8 + 2 * e] & 8190));
    }
    for (int i = 0; i < n; i += NBUF) {
#pragma unroll
        for (int u = 0; u < NBUF; ++u) {
            if (i + u < n) {
                if (i + u + NBUF - 1 < n)
                    c2_load<MT>(buf[(u + NBUF - 1) % NBUF], ap, bstride, x, M, K, g0 + i + u + NBUF - 1, g, q);
                c2_mma<MT>(d, buf[u]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int c = 0; c < 4; ++c) red[((warp * 2 + r) * E + mt * 4 + c) * 32 + lane] = d[r][mt][c];
    if (warp < 2) cp_async_wait_all();
    __syncthreads();
    for (int ee = warp; ee < 2 * E; ee += S) {                    // entry ee: row block ee / E, (mt, c) from ee % E
        const int r = ee / E, e = ee - r * E;
        float t = 0.0f;
#pragma unroll
        for (int w2 = 0; w2 < S; ++w2) t += red[((w2 * 2 + r) * E + e) * 32 + lane];
        const int c = e & 3, mt = e >> 2;
        const int row = g + ((c & 2) ? 8 : 0);
        const int m = mt * 8 + 2 * q + (c & 1);
        if (m < M) {
            const int* tb = tab + r * TW;
            const unsigned char* off = reinterpret_cast<const unsigned char*>(tb + 2);
            const int e1 = off[row + 1];
            for (int k2 = off[row]; k2 < e1; ++k2) {
                const int code = tb[8 + 2 * k2];
                const uint32_t xw = xs[(r * CAP + k2) * TOK + m];
                const float xf = __uint_as_float((code & 1) ? (xw & 0xffff0000u) : (xw << 16));
                t = fmaf(xf, __int_as_float(tb[9 + 2 * k2]), t);
            }
            out[(size_t)m * N + ((size_t)blockIdx.x * 2 + r) * 16 + row] = __float2bfloat16(t * __int_as_float(tb[1]));
        }
    }
}

template <int MT, int S, int NBUF, int MINB>
void launch_cw2(const torch::Tensor& wc, const torch::Tensor& tab, const torch::Tensor& x, torch::Tensor& out,
                int M, int N, int K) {
    const int smem = S * 2 * MT * 4 * 32 * 4 + 2 * TW * 4 + 2 * CAP * MT * 8 * 4;
    auto kern = cw2_k<MT, S, NBUF, MINB>;
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    kern<<<N / 32, S * 32, smem, at::cuda::getCurrentCUDAStream()>>>(
        (const uint4*)wc.data_ptr(), tab.data_ptr<int>(), (const __nv_bfloat16*)x.data_ptr(),
        (__nv_bfloat16*)out.data_ptr(), M, N, K);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor cw2(torch::Tensor x, torch::Tensor wc, torch::Tensor tab, int64_t n, int64_t s, int64_t nbuf, int64_t minb) {
    TORCH_CHECK(x.dim() == 2 && x.scalar_type() == torch::kBFloat16 && x.is_contiguous(), "sk2 cw2: x must be [M, K] bf16");
    const int M = (int)x.size(0), K = (int)x.size(1), N = (int)n;
    TORCH_CHECK(M >= 9 && M <= 16 && K % 64 == 0 && K <= 8192 && N % 32 == 0 && wc.size(1) * 64 == K &&
                wc.size(0) * 16 >= N && tab.size(0) == wc.size(0), "sk2 cw2: unsupported shape");
    auto out = torch::empty({M, N}, x.options());
    switch ((int)s * 100 + (int)nbuf * 10 + (int)minb) {
        case 1621: launch_cw2<2, 16, 2, 1>(wc, tab, x, out, M, N, K); break;
        case 822: launch_cw2<2, 8, 2, 2>(wc, tab, x, out, M, N, K); break;
        case 1631: launch_cw2<2, 16, 3, 1>(wc, tab, x, out, M, N, K); break;
        default: TORCH_CHECK(false, "sk2 cw2: no kernel for s ", s, " nbuf ", nbuf, " minb ", minb);
    }
    return out;
}

}  // namespace skr2w

torch::Tensor sk2_cw2(torch::Tensor x, torch::Tensor wc, torch::Tensor tab, int64_t n, int64_t s, int64_t nbuf, int64_t minb) {
    return skr2w::cw2(x, wc, tab, n, s, nbuf, minb);
}


namespace skr2p {

constexpr int CAP = 60;              // escape entries a block (cfmt.CCAP)
constexpr int TW = 8 + 2 * CAP;      // int32 words of a block's table (cfmt.CTW): 512 bytes

__device__ __forceinline__ void mma16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
    return r;
}

// compress's dec8 (mode 0)
__device__ __forceinline__ void dec8(uint32_t l0, uint32_t l1, uint32_t n, uint32_t (&a)[4]) {
    const uint32_t hlo = (n & 0x87878787u) | 0x38383838u;
    const uint32_t hhi = (__funnelshift_r(n, n, 4) & 0x87878787u) | 0x38383838u;
    a[0] = prmt(l0, hlo, 0x5140u);
    a[1] = prmt(l0, hlo, 0x7362u);
    a[2] = prmt(l1, hhi, 0x5140u);
    a[3] = prmt(l1, hhi, 0x7362u);
}

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async4(void* smem, const void* gmem) {
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_all;\n" ::: "memory"); }
__device__ __forceinline__ void bar_pair(int id) { asm volatile("bar.sync %0, 64;\n" :: "r"(id) : "memory"); }

__device__ __forceinline__ void ldw3(uint4 (&a)[3], const uint4* __restrict__ ap, int grp) {
#pragma unroll
    for (int c = 0; c < 3; ++c) a[c] = __ldcs(ap + ((size_t)grp * 3 + c) * 32);
}

// this warp's half of x: token tiles 2 RB and 2 RB + 1 of group grp
template <int RB>
__device__ __forceinline__ void ldx_own(uint4 (&xh)[2][2], const __nv_bfloat16* __restrict__ x, int M, int K, int grp,
                                        int g, int q) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int m = (2 * RB + h) * 8 + g;
        if (m < M) {
            const uint4* xr = reinterpret_cast<const uint4*>(x + (size_t)m * K + (size_t)grp * 64 + 16 * q);
            xh[h][0] = __ldg(xr);
            xh[h][1] = __ldg(xr + 1);
        } else {
            xh[h][0] = make_uint4(0u, 0u, 0u, 0u);
            xh[h][1] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

// the 4 pieces of one group against all 4 token tiles: own tiles from registers, the partner's from xp
template <int RB>
__device__ __forceinline__ void mma_pair(float (&d)[4][4], const uint4 (&a)[3], const uint4 (&xh)[2][2],
                                         const uint4 (&xp)[2][2]) {
    uint32_t w[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (j == 0) dec8(a[0].x, a[0].y, a[2].x, w);
        else if (j == 1) dec8(a[0].z, a[0].w, a[2].y, w);
        else if (j == 2) dec8(a[1].x, a[1].y, a[2].z, w);
        else dec8(a[1].z, a[1].w, a[2].w, w);
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            const uint4& c = (mt / 2 == RB) ? xh[mt & 1][j >> 1] : xp[mt & 1][j >> 1];
            mma16816(d[mt], w[0], w[1], w[2], w[3], (j & 1) ? c.z : c.x, (j & 1) ? c.w : c.y);
        }
    }
}

template <int RB>
__device__ __forceinline__ void cpx_main(float (&d)[4][4], const uint4* __restrict__ ap, const __nv_bfloat16* __restrict__ x,
                                         int M, int K, int g0, int n, int g, int q, int lane, uint4* xsp, int bar) {
    uint4 wb[2][3];
    uint4 xh[2][2][2];
    if (n > 0) { ldw3(wb[0], ap, g0); ldx_own<RB>(xh[0], x, M, K, g0, g, q); }
    for (int i = 0; i < n; i += 2) {
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            if (i + u < n) {
                if (i + u + 1 < n) {                                   // the next group is on the way ...
                    ldw3(wb[u ^ 1], ap, g0 + i + u + 1);
                    ldx_own<RB>(xh[u ^ 1], x, M, K, g0 + i + u + 1, g, q);
                }
                uint4* slot = xsp + (size_t)u * (4 * 2 * 32);          // [tile][2][lane]; slot = group parity
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    slot[((2 * RB + h) * 2 + 0) * 32 + lane] = xh[u][h][0];
                    slot[((2 * RB + h) * 2 + 1) * 32 + lane] = xh[u][h][1];
                }
                bar_pair(bar);                                         // ... the partner's half of this one is in
                uint4 xp[2][2];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    xp[h][0] = slot[((2 * (1 - RB) + h) * 2 + 0) * 32 + lane];
                    xp[h][1] = slot[((2 * (1 - RB) + h) * 2 + 1) * 32 + lane];
                }
                mma_pair<RB>(d, wb[u], xh[u], xp);
            }
        }
    }
}

template <int S2, int MINB>
__global__ void __launch_bounds__(S2 * 32, MINB) cpx_k(const uint4* __restrict__ wc, const int* __restrict__ tabg,
                                                     const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
                                                     int M, int N, int K) {
    constexpr int KSW = S2 / 2, E = 16, TOK = 32;
    extern __shared__ __align__(16) float red[];   // [S2][E][32]; tab [2][TW]; xs [2][CAP][TOK]; xch [KSW][2][4][2][32] uint4
    int* tab = reinterpret_cast<int*>(red + S2 * E * 32);
    uint32_t* xs = reinterpret_cast<uint32_t*>(tab + 2 * TW);
    uint4* xch = reinterpret_cast<uint4*>(xs + 2 * CAP * TOK);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, q = lane & 3;
    const int rb = warp & 1, ks = warp >> 1;
    const int KG = K / 64, g0 = ks * KG / KSW, n = (ks + 1) * KG / KSW - g0;
    const size_t bstride = (size_t)KG * 96;
    const uint4* ap = wc + ((size_t)blockIdx.x * 2 + rb) * bstride + lane;
    if (warp < 2) cp_async16(&tab[warp * TW + lane * 4], tabg + ((size_t)blockIdx.x * 2 + warp) * TW + lane * 4);
    float d[4][4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) d[mt][0] = d[mt][1] = d[mt][2] = d[mt][3] = 0.0f;
    if (warp < 2) {                                               // row block 2b + warp: its escape entries' x, lane = token
        cp_async_wait_all();
        __syncwarp();
        const int* tb = tab + warp * TW;
        const int cnt = tb[0];
        if (lane < M)
            for (int e = 0; e < cnt; ++e)
                cp_async4(&xs[(warp * CAP + e) * TOK + lane], x + (size_t)lane * K + (tb[8 + 2 * e] & 8190));
    }
    uint4* xsp = xch + (size_t)ks * 2 * 4 * 2 * 32;
    if (rb == 0) cpx_main<0>(d, ap, x, M, K, g0, n, g, q, lane, xsp, 1 + ks);
    else cpx_main<1>(d, ap, x, M, K, g0, n, g, q, lane, xsp, 1 + ks);
#pragma unroll
    for (int mt = 0; mt < 4; ++mt)
#pragma unroll
        for (int c = 0; c < 4; ++c) red[(warp * E + mt * 4 + c) * 32 + lane] = d[mt][c];
    if (warp < 2) cp_async_wait_all();
    __syncthreads();
    for (int ee = warp; ee < 2 * E; ee += S2) {                   // entry ee: row block ee / E, (mt, c) from ee % E
        const int r = ee / E, e = ee - r * E;
        float t = 0.0f;
#pragma unroll
        for (int k2 = 0; k2 < KSW; ++k2) t += red[((k2 * 2 + r) * E + e) * 32 + lane];
        const int c = e & 3, mt = e >> 2;
        const int row = g + ((c & 2) ? 8 : 0);
        const int m = mt * 8 + 2 * q + (c & 1);
        if (m < M) {
            const int* tb = tab + r * TW;
            const unsigned char* off = reinterpret_cast<const unsigned char*>(tb + 2);
            const int e1 = off[row + 1];
            for (int k3 = off[row]; k3 < e1; ++k3) {
                const int code = tb[8 + 2 * k3];
                const uint32_t xw = xs[(r * CAP + k3) * TOK + m];
                const float xf = __uint_as_float((code & 1) ? (xw & 0xffff0000u) : (xw << 16));
                t = fmaf(xf, __int_as_float(tb[9 + 2 * k3]), t);
            }
            out[(size_t)m * N + ((size_t)blockIdx.x * 2 + r) * 16 + row] = __float2bfloat16(t * __int_as_float(tb[1]));
        }
    }
}

template <int S2, int MINB>
void launch_cpx(const torch::Tensor& wc, const torch::Tensor& tab, const torch::Tensor& x, torch::Tensor& out,
                int M, int N, int K) {
    const int smem = S2 * 16 * 32 * 4 + 2 * TW * 4 + 2 * CAP * 32 * 4 + (S2 / 2) * 2 * 4 * 2 * 32 * 16;
    auto kern = cpx_k<S2, MINB>;
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    kern<<<N / 32, S2 * 32, smem, at::cuda::getCurrentCUDAStream()>>>(
        (const uint4*)wc.data_ptr(), tab.data_ptr<int>(), (const __nv_bfloat16*)x.data_ptr(),
        (__nv_bfloat16*)out.data_ptr(), M, N, K);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor cpx(torch::Tensor x, torch::Tensor wc, torch::Tensor tab, int64_t n, int64_t s, int64_t minb) {
    TORCH_CHECK(x.dim() == 2 && x.scalar_type() == torch::kBFloat16 && x.is_contiguous(), "sk2 cpx: x must be [M, K] bf16");
    const int M = (int)x.size(0), K = (int)x.size(1), N = (int)n;
    TORCH_CHECK(M >= 17 && M <= 32 && K % 64 == 0 && K <= 8192 && N % 32 == 0 && wc.size(1) * 64 == K &&
                wc.size(0) * 16 >= N && tab.size(0) == wc.size(0), "sk2 cpx: unsupported shape");
    auto out = torch::empty({M, N}, x.options());
    switch ((int)s * 10 + (int)minb) {
        case 161: launch_cpx<16, 1>(wc, tab, x, out, M, N, K); break;
        case 82: launch_cpx<8, 2>(wc, tab, x, out, M, N, K); break;
        case 44: launch_cpx<4, 4>(wc, tab, x, out, M, N, K); break;
        default: TORCH_CHECK(false, "sk2 cpx: no kernel for s ", s, " minb ", minb);
    }
    return out;
}

}  // namespace skr2p

torch::Tensor sk2_cpx(torch::Tensor x, torch::Tensor wc, torch::Tensor tab, int64_t n, int64_t s, int64_t minb) {
    return skr2p::cpx(x, wc, tab, n, s, minb);
}
"""

_skr2 = load_inline("okc_skinny_r2_v1", SKR2_CPP, cuda_sources=SKR2_CUDA, functions=['sk2_cwide', 'sk2_cdec', 'sk2_cw2', 'sk2_cpx'],
                    extra_cuda_cflags=["-O3"], verbose=False)


# ---- skinny, round 2 (s12): the BF16 layers at 9-32 tokens on compress's 12-bit lossless weights ---------------------
# compress's format (section above, copied byte for byte from kernels/lab/compress/c_r2.py; lab/notebook/compress.md
# 11:40-11:50: exact on the reference weights, every block's table fits, decoder checked bit for bit) cuts W's bytes by a
# quarter. cwide_k is skinny's proj_wide (one 16-row block a CTA, S warps on equal stretches of k, NBUF groups in
# flight a warp, sums added in shared memory) reading 3 uint4 a lane per 64 columns (L01, L23, NN) and decoding them
# with compress's dec8 (one SHF, two LOP3, four PRMT per 8 weights; the decoded piece serves all MT token tiles), then
# compress's epilogue widened to 32 tokens: warp 0 copies x[t][k] of every escape entry and token into shared memory
# while the stream runs (cp.async), each output adds its row's entries in table order (one FMA each), then the block's
# power-of-two scale. prepare() compresses all of each BF16 layer (the unpooler's 8,192 rows too) and checks it bit for
# bit as compress does (reference decoder + escapes = W; this module's GPU decoder = the reference decoder); a layer
# that fails stays on r12's path.
_cw = _skr2                 # one module for skinny's round-2 kernels (see the top of this section)



def sk_cmp_layer(w):
    """compress's cmp_layer with this module's decoder: ((wc, tab), info), or (None, info) to stay on r12's path."""
    wc, tab, info = ccompress(w)
    if wc is None:
        return None, info
    if not cverify(w, wc, tab):
        return None, {**info, "why": "rebuilt weights differ"}
    if not torch.equal(_cw.sk2_cdec(wc), cdecode_ref(wc)):
        return None, {**info, "why": "GPU decoder differs from the reference decoder"}
    return (wc, tab), info


_s12_prepare = prepare
_s12_run = run
_s12_default = default
_S12_CONFIG = dict(CONFIG)


def prepare(weights):
    state = _s12_prepare(weights)
    state["skc"], state["skc_info"] = {}, {}
    for name in ("qkv_gate", "o", "pooler", "unpooler"):
        w = weights.get(name)
        if w is None or w.dtype != torch.bfloat16 or w.dim() != 2:
            continue
        c, info = sk_cmp_layer(w.contiguous())
        state["skc"][name] = c
        state["skc_info"][name] = info
        print(f"skinny compress {name}: {'12-bit' if c is not None else 'stays BF16'} {info}", flush=True)
    return state


def run(data, state, cfg):
    if cfg["path"] == "cw":                      # skinny round 2: 12-bit W, proj_wide's block, 9-32 tokens
        x, layer, n = data["x"], data["config"]["layer"], data["config"]["n"]
        c = state["skc"].get(layer)
        if c is not None and 9 <= x.shape[0] <= 32 and n <= c[0].shape[0] * 16:
            return _cw.sk2_cwide(x, c[0], c[1], n, cfg["s"], cfg["nbuf"], cfg["minb"])
        m = x.shape[0]                               # this layer stayed BF16: r12's choice for the shape
        return _s12_run(data, state, _S12_CONFIG.get((layer, m)) or _s12_default(m, layer))
    return _s12_run(data, state, cfg)


def C(s, nbuf, minb):
    return {"path": "cw", "s": s, "nbuf": nbuf, "minb": minb}



# ---- skinny, round 2 (s14): the 12-bit kernel with two row blocks a CTA (qkv_gate at 9-16 tokens) -----------------------
# r12 runs qkv_gate at 16 tokens as 72 CTAs of 32 rows with 16 warps (r10's tile 2): 16-row blocks put two CTAs on 12 SMs
# (s12: 12.44 vs 10.53 us). cw2_k is that tile on 12-bit W: a CTA owns row blocks 2b and 2b+1, each warp streams both
# blocks' 3 uint4 a lane per group and one set of x for both (x read once per 32 rows), decodes each piece with
# compress's dec8; the epilogue adds each row block's escapes (its own table and x copies) and scale. Warp 0 copies row
# block 2b's escape x, warp 1 row block 2b+1's, before their loops (lane t takes token t).
_cw2 = _skr2                 # one module for skinny's round-2 kernels (see the top of this section)


_s14_run = run


def run(data, state, cfg):
    if cfg["path"] == "cw2":                     # skinny round 2: 12-bit W, two row blocks a CTA, 9-16 tokens
        x, layer, n = data["x"], data["config"]["layer"], data["config"]["n"]
        c = state["skc"].get(layer)
        if c is not None and 9 <= x.shape[0] <= 16 and n % 32 == 0 and n <= c[0].shape[0] * 16:
            return _cw2.sk2_cw2(x, c[0], c[1], n, cfg["s"], cfg["nbuf"], cfg["minb"])
        m = x.shape[0]                               # this layer stayed BF16: r12's choice for the shape
        return _s12_run(data, state, _S12_CONFIG.get((layer, m)) or _s12_default(m, layer))
    return _s14_run(data, state, cfg)


def W2(s, nbuf, minb):
    return {"path": "cw2", "s": s, "nbuf": nbuf, "minb": minb}



# ---- skinny, round 2 (s15): 12-bit W and x shared by a pair of warps, 17-32 tokens -------------------------------------
# s13: at 32 tokens 12-bit W alone ties r12 (a warp's group is 1.5 KB of W and 4 KB of x, so an SM's load traffic hardly
# drops); s10: sharing x alone also ties (uncompressed pooler m32 then sits at the DRAM time of 67 MB). Together both
# limits move: a CTA owns two row blocks and 2 x KSW warps; the two warps of a k stretch (one per row block) each load
# half of the group's x token tiles and swap halves through shared memory under a 64-thread named barrier (s10's xs), and
# each streams its own row block's 12-bit W (two groups in flight) decoded with compress's dec8. Per SM about 0.9 MB of
# loads at pooler m32 (from 1.4-1.5 MB) and 50 MB from DRAM (from 67). Two tables a CTA; warps 0 and 1 copy their row
# block's escape x (lane = token) before their loops; the epilogue adds each row block's escapes and scale.
_cpx = _skr2                 # one module for skinny's round-2 kernels (see the top of this section)


_s15_run = run


def run(data, state, cfg):
    if cfg["path"] == "cpx":                     # skinny round 2: 12-bit W, x shared by a pair of warps, 17-32 tokens
        x, layer, n = data["x"], data["config"]["layer"], data["config"]["n"]
        c = state["skc"].get(layer)
        if c is not None and 17 <= x.shape[0] <= 32 and n % 32 == 0 and n <= c[0].shape[0] * 16:
            return _cpx.sk2_cpx(x, c[0], c[1], n, cfg["s"], cfg["minb"])
        m = x.shape[0]                               # this layer stayed BF16: r12's choice for the shape
        return _s12_run(data, state, _S12_CONFIG.get((layer, m)) or _s12_default(m, layer))
    return _s15_run(data, state, cfg)


def PX(s, minb):
    return {"path": "cpx", "s": s, "minb": minb}



# ---- skinny's round-2 shapes: 12-bit W, pooler and unpooler at 9-16 tokens (cw2_k), unpooler at 17-32 (cpx_k) (claim run in lab/notebook/skinny.md) --------------
SKINNY2 = {      # (layer, scored m) -> cwide config; 9-15 tokens take the 16-token entry, 17-31 the 32-token one
    ("pooler", 16): {"path": "cw2", "s": 16, "nbuf": 2, "minb": 1},   # s14: 14.15 vs cw 14.96, wide 16.67 us sweep-style
    ("unpooler", 16): {"path": "cw2", "s": 8, "nbuf": 2, "minb": 2},  # s14: 14.16 vs cw 14.98, cta 17.89
    ("unpooler", 32): {"path": "cpx", "s": 8, "minb": 2},             # s15: 16.50 vs cuBLAS 17.30
}
CONFIG = {**CONFIG, **SKINNY2}
_r2_default = default


def default(m, layer):
    if layer != "router" and 8 < m <= 32:        # the scored shape with the same token tiles (16 or 32)
        near = 16 if m <= 16 else 32
        if (layer, near) in SKINNY2:
            return SKINNY2[(layer, near)]
    return _r2_default(m, layer)


def configs_for(m, layer):
    """harness/sweep.py: sk_r2's config for the shape, then r12's."""
    base = CONFIG.get((layer, m)) or default(m, layer)
    r12 = _S12_CONFIG.get((layer, m))
    return [base] + ([dict(r12)] if r12 and r12 != base else [])


def kernel_fn(data, state):
    m, layer = data["config"]["m"], data["config"]["layer"]
    return run(data, state, CONFIG.get((layer, m)) or default(m, layer))


# ==== tile's round-3 section (from lab/tile/tl_r3.py) ========================================
# ==== tile's round-3 section (from lab/tile/tl_r3.py) ========================================
# ---- tile lab, round 3: one kernel per shape (H3) and W streamed evict-first (H1), lab/notebook/tile.md ----------
# r14 runs the quack shapes as two kernels: quack's GEMM storing FP32 split-k partials (TMA), then a sum kernel
# (tile's okc_tile::splitk_sum through PDL, or quack's reduce). Here the sum moves into the GEMM, through a subclass
# of quack's SM90 GEMM (CuTe DSL; nothing in quack is edited): splits 0..S-2 of a tile store their FP32 accumulator
# fragments with plain 16-byte stores into their own slot of a persistent L2 workspace and arrive on the tile's
# counter (gpu-scope release); split S-1 waits for S-1 arrivals (acquire), adds the slots into its accumulator while
# it runs quack's normal epilogue (BF16, smem, TMA store), and resets the counter to zero for the next call. No
# red.add, no zero-fill, no turnstile, no second kernel (quack's SERIAL mode orders its commits split by split and
# PARALLEL needs a zero-filled workspace every call: 3-12 us more in round 2). The same subclass can put an L2
# eviction policy on the TMA loads of each operand (H1): W, read exactly once a call, as evict_first, so that it
# does not push x (re-read by every CTA) and the partials out of L2. CUTLASS's createpolicy constants
# (CacheHintSm90): evict_first 0x12F0..., evict_last 0x14F0..., evict_normal 0x1000....
# Built on quack's own plan builder (quack.gemm._build_gemm_plan, with this subclass in place of GemmDefaultSm90 and
# the uncached compile) so launches go through quack's TVM-FFI path on torch's current stream (graph-capturable).

import cutlass
import cutlass.cute as cute
from cutlass import Boolean, Int32, Int64, const_expr
import quack.copy_utils as _t3_cu
import quack.gemm as _t3_qg
import quack.utils as _t3_qu
from quack.sync import Semaphore as _T3Sem
from quack.gemm_default_epi import GemmDefaultSm90 as _T3Sm90
from quack.rounding import RoundingMode as _T3Round
from quack.tile_scheduler import TileScheduler as _T3TS

_T3_POLICY = {0: 0, 1: 0x12F0000000000000, 2: 0x14F0000000000000, 3: 0x1000000000000000}   # none, first, last, normal
_T3_SEM = 1 << 16                 # int32 per-tile arrival counters (zero between calls)
_T3_WS = 1 << 23                  # FP32 workspace (32 MB): split-k slots, or SEPARATE partials for "sepx"
_t3_plans = {}                    # launch plans by config and operand shapes/strides (metadata only)
_T3_CLS = {}
_T3_COMPILED = {}                 # compiled kernels by subclass and quack's compile key (shapes are symbolic)


class _T3SkewSched(_T3TS):
    """quack's tile scheduler with t3_skew more k-tiles for the last split (the finalizer), taken evenly from the
    others: they finish their mainloops earlier and commit while the finalizer still streams. With t3_grade, split i
    instead gets i * t3_grade more k-tiles than split 0 (for quack's SERIAL turnstile: split i commits after
    split i - 1, so each finishes its mainloop about when its turn comes)."""
    t3_skew = 0
    t3_grade = 0

    @cute.jit
    def get_split_k_tile_range(self, k_tile_total, split_idx, *, loc=None, ip=None):
        num_split_k = self.params.num_split_k
        if const_expr(num_split_k == 1):
            return 0, k_tile_total
        if const_expr(self.t3_grade > 0):
            tri = self.t3_grade * num_split_k * (num_split_k - 1) // 2
            q = (k_tile_total - tri) // num_split_k
            r = k_tile_total - tri - q * num_split_k
            k_tile_start = split_idx * q + self.t3_grade * (split_idx * (split_idx - 1) // 2)
            k_tile_cnt = q + split_idx * self.t3_grade + Int32(split_idx == num_split_k - 1) * r
            return k_tile_start, k_tile_cnt
        rest = k_tile_total - self.t3_skew
        per = rest // num_split_k
        rem = rest - per * num_split_k
        k_tile_start = split_idx * per + cutlass.min(split_idx, rem)
        k_tile_cnt = per + Int32(split_idx < rem) + Int32(split_idx == num_split_k - 1) * self.t3_skew
        return k_tile_start, k_tile_cnt


class _T3Hint(_T3Sm90):
    """quack's SM90 GEMM with an optional L2 eviction policy on the TMA loads of A and of B (and an optional
    skewed k split, _T3SkewSched)."""
    t3_pol_a = 0
    t3_pol_b = 0
    t3_sched = None

    def get_scheduler_class(self, varlen_m: bool = False):
        if self.t3_sched is not None and not varlen_m:
            return self.t3_sched
        return super().get_scheduler_class(varlen_m=varlen_m)

    @cute.jit
    def load_tma(self, pipeline, producer_state, copy_fns, k_tile_cnt, k_tile_start=0):
        peek_empty_status = Boolean(True)
        if 0 < k_tile_cnt:
            peek_empty_status = pipeline.producer_try_acquire(producer_state)
        for k_tile in cutlass.range(k_tile_cnt, unroll=1):
            pipeline.producer_acquire(producer_state, peek_empty_status)
            tma_bar_ptr = pipeline.producer_get_barrier(producer_state)
            smem_idx = producer_state.index
            for i in cutlass.range_constexpr(len(copy_fns)):
                if const_expr(copy_fns[i] is not None):
                    if const_expr(i < 2 and (self.t3_pol_a, self.t3_pol_b)[min(i, 1)] != 0):
                        copy_fns[i](k_tile_start + k_tile, smem_idx, tma_bar_ptr=tma_bar_ptr,
                                    cache_policy=Int64((self.t3_pol_a, self.t3_pol_b)[min(i, 1)]))
                    else:
                        copy_fns[i](k_tile_start + k_tile, smem_idx, tma_bar_ptr=tma_bar_ptr)
            pipeline.producer_commit(producer_state)
            producer_state.advance()
            peek_empty_status = Boolean(True)
            if k_tile + 1 < k_tile_cnt:
                peek_empty_status = pipeline.producer_try_acquire(producer_state)
        return producer_state


class _T3Slots(_T3Hint):
    """Split-k summed inside the GEMM: per-split slots in L2, the last split folds them in its epilogue.

    Workspace: (cta_tile_m * cta_tile_n, ntile_m, ntile_n, L * (S - 1)) FP32, one flat fragment stripe per tile
    and slot (quack's _frag_stripe_op layout, so the store and the fold use identical addressing). Counter:
    (ntile_m, ntile_n, L) int32, zero at entry and reset to zero by the finalizer. The finalizer loads the slots of
    t3_pref subtiles into registers before quack's epilogue starts (one L2 round trip instead of one per 64x32
    subtile between the epilogue's barriers), and the loads for subtile e + t3_pref as subtile e is folded."""
    t3_pref_regs = 64             # registers a thread may hold for prefetched slot data

    @cute.jit
    def _t3_load_stripe(self, frag_base, tidx, num_threads, buf):
        """Plain 16-byte loads of one fragment stripe into a register tensor (quack's "load_add" addressing,
        without the add, so nothing waits on the loads until the fold)."""
        frag_elems = cute.size(buf)
        gWs = cute.make_tensor(frag_base, cute.make_layout(num_threads * frag_elems))
        thr_copy, tCgWs = _t3_cu.vectorized_thread_partition(gWs, tidx, num_threads, 4, is_source=True)
        for v in cutlass.range_constexpr(frag_elems // 4):
            chunk = cute.make_tensor(buf.iterator + 4 * v, cute.make_layout(4))
            cute.copy(thr_copy, tCgWs[None, v], chunk)

    @cute.jit
    def _t3_finalize(self, epi_fn, load_acc_subtile, tRS_rD, epi_num, num_epi_threads, sem, ws, tile_coord_mnkl,
                     epi_store_pipeline, tidx, is_tma_warp):
        nslot = self.split_k - 1
        frag_elems = cute.size(tRS_rD)
        assert frag_elems % 4 == 0, "t3 slots: fragment not a multiple of 4 floats"
        pref = max(1, min(epi_num, self.t3_pref_regs // (frag_elems * nslot)))
        sem.wait_eq(nslot)
        bases = []
        for s in cutlass.range_constexpr(nslot):
            bases.append(_t3_qu.elem_pointer(ws, (0, tile_coord_mnkl[0], tile_coord_mnkl[1],
                                                  tile_coord_mnkl[3] * nslot + s)))
        bufs = {}

        def issue(e):
            lst = []
            for s in cutlass.range_constexpr(nslot):
                b = cute.make_rmem_tensor(tRS_rD.shape, self.acc_dtype)
                self._t3_load_stripe(bases[s] + e * num_epi_threads * frag_elems, tidx, num_epi_threads, b)
                lst.append(b)
            bufs[e] = lst

        for e in cutlass.range_constexpr(pref):
            issue(e)
        cnt = [0]

        def load_acc_and_fold(tRS_rD_, epi_coord, **kwargs):
            load_acc_subtile(tRS_rD_, epi_coord, **kwargs)
            e = cnt[0]              # quack's epilogue visits the subtiles in stripe order, once each
            cnt[0] = e + 1
            if const_expr(e + pref < epi_num):
                issue(e + pref)
            acc_v = tRS_rD_.load()
            for s in cutlass.range_constexpr(nslot):
                acc_v = acc_v + bufs[e][s].load()
            tRS_rD_.store(acc_v)

        epi_read_state, epi_producer_state = epi_fn(load_acc_and_fold)
        assert cnt[0] == epi_num, "t3 slots: epilogue visited an unexpected number of subtiles"
        sem.release_store(0)
        if const_expr(epi_store_pipeline is not None):
            if is_tma_warp:
                epi_store_pipeline.producer_tail()
        return epi_read_state, epi_producer_state

    @cute.jit
    def epilogue_split_k(self, params, epi_fn, load_acc_subtile, tRS_rD, epi_tile, epi_read_state,
                         epi_producer_state, epi_store_pipeline, tile_coord_mnkl, epilogue_barrier, tidx,
                         is_tma_warp):
        nslot = self.split_k - 1
        batch_idx, split_idx = tile_coord_mnkl[3], tile_coord_mnkl[2]
        sem = _T3Sem(
            _t3_qu.elem_pointer(params.split_k_semaphore, (tile_coord_mnkl[0], tile_coord_mnkl[1], batch_idx)),
            tidx,
            sync=epilogue_barrier,
        )
        ws = params.split_k_workspace
        epi_tile_shape = cute.zipped_divide(cute.make_layout(self.cta_tile_shape_mnk[:2]), epi_tile).shape[1]
        epi_tile_layout = cute.make_ordered_layout(
            epi_tile_shape, order=(0, 1) if const_expr(self.epi_m_major) else (1, 0)
        )
        epi_num = cute.size(epi_tile_shape)
        num_epi_threads = self.num_epi_warps * cute.arch.WARP_SIZE
        frag_elems = cute.size(tRS_rD)
        if split_idx < nslot:
            base = _t3_qu.elem_pointer(ws, (0, tile_coord_mnkl[0], tile_coord_mnkl[1], batch_idx * nslot + split_idx))
            for epi_idx in cutlass.range_constexpr(epi_num):
                epi_coord = epi_tile_layout.get_hier_coord(epi_idx)
                load_acc_subtile(tRS_rD, epi_coord)
                self._frag_stripe_op("store", base + epi_idx * num_epi_threads * frag_elems, tidx,
                                     num_epi_threads, tRS_rD)
            sem.release_add()
        else:
            epi_read_state, epi_producer_state = self._t3_finalize(
                epi_fn, load_acc_subtile, tRS_rD, epi_num, num_epi_threads, sem, ws, tile_coord_mnkl,
                epi_store_pipeline, tidx, is_tma_warp)
        return epi_read_state, epi_producer_state


def _t3_cls(slots, pol_a, pol_b, skew=0, grade=0):
    key = (bool(slots), pol_a, pol_b, skew, grade)
    if key not in _T3_CLS:
        sched = (type(f"_T3Sched_{skew}_{grade}", (_T3SkewSched,), {"t3_skew": skew, "t3_grade": grade})
                 if skew or grade else None)
        _T3_CLS[key] = type(f"_T3Gemm_{int(bool(slots))}_{pol_a}_{pol_b}_{skew}_{grade}",
                            (_T3Slots if slots else _T3Hint,),
                            {"t3_pol_a": _T3_POLICY[pol_a], "t3_pol_b": _T3_POLICY[pol_b], "t3_sched": sched})
    return _T3_CLS[key]


def _t3_build(A, B, D, cfg, sk, mode):
    """quack's plan builder with the subclass in place of GemmDefaultSm90 and the uncached compile (quack's jit
    cache keys on the arguments only, which would hand back the unmodified kernel)."""
    pw, px = cfg.get("hw", 0), cfg.get("hx", 0)
    pol_a, pol_b = (pw, px) if cfg["swap"] else (px, pw)
    cls = _t3_cls(mode == "slots" and sk > 1, pol_a, pol_b, cfg.get("skew", 0) if sk > 1 else 0,
                  cfg.get("grade", 0) if sk > 1 else 0)
    qmode = {"slots": _TqMode.SERIAL, "sepx": _TqMode.SEPARATE}.get(mode, _TqMode.SERIAL)
    raw = _t3_qg._compile_gemm.__wrapped__

    def compile_once(*args, **kwargs):     # shape-generic kernels: one compile per subclass and compile key
        ck = (cls, args, tuple(sorted(kwargs.items())))
        if ck not in _T3_COMPILED:
            _T3_COMPILED[ck] = raw(*args, **kwargs)
        return _T3_COMPILED[ck]

    saved = (_t3_qg._compile_gemm, _t3_qg.GemmDefaultSm90)
    _t3_qg._compile_gemm, _t3_qg.GemmDefaultSm90 = compile_once, cls
    try:
        return _t3_qg._build_gemm_plan(
            A, B, D, None, tile_count_semaphore=None, tile_M=cfg["tm"], tile_N=cfg["tn"],
            cluster_M=cfg.get("cm", 1), cluster_N=cfg.get("cn", 1), cluster_K=1, tile_K=cfg.get("tk"),
            pingpong=bool(cfg.get("pp", 0)), persistent=True, is_dynamic_persistent=False,
            max_swizzle_size=cfg.get("sw", 8), rowvec_bias=None, colvec_bias=None, cu_seqlens_m=None,
            cu_seqlens_k=None, A_idx=None, batch_idx_permute=None, add_to_output=False,
            rounding_mode=_T3Round.RN, use_tma_gather=False, concat_layout=(), num_warps=None, SFA=None, SFB=None,
            alpha_mode=0, beta_mode=0, sr_seed_mode=0, split_k=sk, split_k_mode=qmode)
    finally:
        _t3_qg._compile_gemm, _t3_qg.GemmDefaultSm90 = saved


def _t3_call(data, state, cfg):
    """out = x @ W^T through the subclass. mode: "slots" (split-k in one kernel), "sepx" (SEPARATE partials +
    r14's okc_tile_red_v2 PDL sum kernel), anything else with split 1 (plain persistent GEMM)."""
    x, layer, n = data["x"], data["config"]["layer"], data["config"]["n"]
    w = state["w"][layer][0]
    if n != w.shape[0]:
        w = w[:n]
    t = x.shape[0]
    out = torch.empty((t, n), dtype=torch.bfloat16, device=x.device)
    swap, sk = cfg["swap"], cfg.get("split", 1)
    mode = cfg.get("mode", "plain") if sk > 1 else "plain"
    tm, tn, cm, cn = cfg["tm"], cfg["tn"], cfg.get("cm", 1), cfg.get("cn", 1)
    A, B = (w.unsqueeze(0), x.unsqueeze(0)) if swap else (x.unsqueeze(0), w.unsqueeze(0))
    if mode == "sepx":
        if sk * t * n > _T3_WS or n % 8 or sk > 8:
            raise ValueError("t3 sepx: workspace too small")
        ws3 = state["t3_ws"][: sk * t * n].view(sk, t, n)
        D = ws3.transpose(1, 2) if swap else ws3
    else:
        D = out.t().unsqueeze(0) if swap else out.unsqueeze(0)
    epi = None
    if mode in ("slots", "serial") and sk > 1:     # serial: quack's SERIAL turnstile, one region a tile
        L, mk, nk = D.shape
        ntm = -(-(-(-mk // tm)) // cm) * cm
        ntn = -(-(-(-nk // tn)) // cn) * cn
        nreg = L * (sk - 1) if mode == "slots" else L
        if nreg * ntm * ntn * tm * tn > _T3_WS or L * ntm * ntn > _T3_SEM:
            raise ValueError("t3 slots: workspace too small")
        sem = state["t3_sem"][: L * ntm * ntn].view(L, ntm, ntn)
        ws = state["t3_ws"][: nreg * ntm * ntn * tm * tn].view(nreg, ntm, ntn, tm * tn)
        epi = _TqEpi.EpilogueArguments(alpha=None, beta=None, mRowVecBroadcast=None, mColVecBroadcast=None,
                                       add_to_output=None, rounding_mode=None, sr_seed=None,
                                       split_k_semaphore=sem.permute(1, 2, 0), split_k_workspace=ws.permute(3, 1, 2, 0),
                                       mSFD=None, sfd_norm_const=None, mSFDCol=None)
    key = (tm, tn, cm, cn, cfg.get("pp", 0), sk, mode, cfg.get("tk"), cfg.get("sw", 8), cfg.get("hw", 0),
           cfg.get("hx", 0), cfg.get("skew", 0), cfg.get("grade", 0), tuple(A.shape), A.stride(), tuple(B.shape),
           B.stride(), tuple(D.shape), D.stride())
    plan = _t3_plans.get(key)
    if plan is None:
        plan = _t3_plans[key] = _t3_build(A, B, D, cfg, sk, mode)
    if epi is None:
        epi = plan.epi_static
        if epi is None:
            epi = _TqEpi.EpilogueArguments(alpha=None, beta=None, mRowVecBroadcast=None, mColVecBroadcast=None,
                                           add_to_output=None, rounding_mode=None, sr_seed=None, split_k_semaphore=None,
                                           split_k_workspace=None, mSFD=None, sfd_norm_const=None, mSFDCol=None)
    _tq_launch(plan, A, B, D, None, epi, _tq_sched(plan, None, None, None, A=A), _tq_varlen(None, None, None),
               None, None)
    if mode == "sepx":
        return _tqr.tq_splitk_sum(state["t3_ws"], out, sk, t, n, cfg.get("pdl", 1))
    return out


def _t3_space(m, layer):
    """Sweep 6 (configs_for): 3-split shapes in one kernel through quack's SERIAL turnstile (split i adds into one
    region after split i - 1; the finalizer reads one region, not two slots) with a graded k split (split i gets
    i * grade more k-tiles), next to the fused slots form and the two-kernel sepx form."""
    S = {"path": "t3", "swap": 1, "tm": 64, "hw": 1, "pp": 0, "split": 3}
    T = {
        ("qkv_gate", 128): [dict(S, tn=128, cm=4, mode="sepx"), dict(S, tn=128, cm=4, mode="slots", skew=6)]
                           + [dict(S, tn=128, cm=4, mode="serial", grade=g) for g in (0, 3, 5, 8)],
        ("qkv_gate", 256): [dict(S, tn=256, mode="sepx")] + [dict(S, tn=256, mode="serial", grade=g) for g in (0, 4, 8)],
    }
    return T.get((layer, m), [])


def _t3_space5(m, layer):
    """Sweep 5 (results/sweep3_20261028_134918_lab_tile_tl3_s5.json): the fused, skewed split-k on 128-row W tiles
    for the shapes r14 leaves on cuBLAS (two consumer warpgroups on 64 rows each; half the x re-reads per W byte of a
    64-row tile), and finer skews."""
    S = {"path": "t3", "swap": 1, "hw": 1}
    T = {
        ("unpooler", 128): [dict(S, tm=64, tn=128, pp=0, split=1)]
                           + [dict(S, tm=128, tn=128, pp=0, split=2, mode="slots", skew=s) for s in (0, 2, 4)],
        ("unpooler", 256): [dict(S, tm=128, tn=128, pp=0, split=1)]
                           + [dict(S, tm=128, tn=256, pp=0, split=2, mode="slots", skew=s) for s in (0, 4, 8)],
        ("qkv_gate", 256): [dict(S, tm=128, tn=128, pp=0, split=3, mode="slots", skew=s) for s in (0, 6)]
                           + [dict(S, tm=128, tn=128, pp=0, split=3, mode="sepx")],
        ("pooler", 128): [dict(S, tm=64, tn=128, pp=0, split=2, tk=128, mode="slots", skew=s) for s in (2, 3, 4, 5)]
                         + [dict(S, tm=128, tn=128, pp=0, split=4, mode="slots", skew=s) for s in (0, 6)],
        ("pooler", 256): [dict(S, tm=64, tn=256, pp=p, split=2, mode="slots", skew=s) for p in (1, 0) for s in (6, 8, 10)]
                         + [dict(S, tm=128, tn=128, pp=0, split=2, mode="slots", skew=s) for s in (0, 8)],
    }
    return T.get((layer, m), [])


def _t3_space4(m, layer):
    """Sweep 4 (results/sweep3_20261028_134309_lab_tile_tl3_s4.json): larger skews for the fused split-k (sweep 3
    improved monotonically up to the largest skew tried), next to the best two-kernel config (sepx + W
    evict-first); o at 128/256 tokens again."""
    S = {"path": "t3", "swap": 1, "tm": 64, "hw": 1}
    q128 = dict(S, tn=128, pp=0, split=3, cm=4)
    p128 = dict(S, tn=128, pp=0, split=2, tk=128)
    p256 = dict(S, tn=256, pp=1, split=2)
    q256 = dict(S, tn=256, pp=0, split=3)
    T = {
        ("qkv_gate", 128): [dict(q128, mode="sepx")] + [dict(q128, mode="slots", skew=s) for s in (6, 9, 12, 16)]
                           + [dict(q128, cm=1, tk=128, mode="slots", skew=s) for s in (4, 6)],
        ("pooler", 128): [dict(p128, mode="sepx")] + [dict(p128, mode="slots", skew=s) for s in (4, 6, 8, 12)],
        ("pooler", 256): [dict(p256, mode="sepx")] + [dict(p256, mode="slots", skew=s) for s in (8, 12, 16, 24)]
                         + [dict(p256, pp=0, mode="slots", skew=s) for s in (8, 16)],
        ("qkv_gate", 256): [dict(q256, mode="sepx")] + [dict(q256, mode="slots", skew=s) for s in (12, 18, 24)],
        ("o", 128): [dict(S, tn=128, pp=0, split=1), dict(S, tn=128, pp=0, split=1, hw=0)],
        ("o", 256): [dict(S, tn=256, pp=0, split=1), dict(S, tn=256, pp=0, split=1, hw=0)],
    }
    return T.get((layer, m), [])


def _t3_space3(m, layer):
    """Sweep 3 (results/sweep3_20261028_134103_lab_tile_tl3_s3.json): W evict-first (hw 1) with and without x
    evict-last (hx 2) on r14's quack configs as sepx, the fused split-k (slots) with the finalizer given `skew` more
    k-tiles, and hw on the cuBLAS shapes."""
    S = {"path": "t3", "swap": 1, "tm": 64}
    q128 = dict(S, tn=128, pp=0, split=3, cm=4)
    p128 = dict(S, tn=128, pp=0, split=2, tk=128)
    p256 = dict(S, tn=256, pp=1, split=2)
    T = {
        ("qkv_gate", 128): [dict(q128, mode="sepx"), dict(q128, mode="sepx", hw=1), dict(q128, mode="sepx", hw=1, hx=2),
                            dict(q128, mode="slots", hw=1), dict(q128, mode="slots", hw=1, skew=3),
                            dict(q128, mode="slots", hw=1, skew=6)],
        ("pooler", 128): [dict(p128, mode="sepx"), dict(p128, mode="sepx", hw=1), dict(p128, mode="sepx", hw=1, hx=2),
                          dict(p128, mode="slots", hw=1), dict(p128, mode="slots", hw=1, skew=2),
                          dict(p128, mode="slots", hw=1, skew=4)],
        ("pooler", 256): [dict(p256, mode="sepx"), dict(p256, mode="sepx", hw=1), dict(p256, mode="sepx", hw=1, hx=2),
                          dict(p256, mode="slots", hw=1), dict(p256, mode="slots", hw=1, skew=4),
                          dict(p256, mode="slots", hw=1, skew=8), dict(p256, pp=0, mode="slots", hw=1)],
        ("qkv_gate", 256): [dict(S, tn=256, pp=0, split=3, mode="sepx", hw=1),
                            dict(S, tn=256, pp=0, split=3, mode="sepx", hw=1, hx=2),
                            dict(S, tn=256, pp=1, split=3, mode="sepx", hw=1),
                            dict(S, tn=256, pp=0, split=3, mode="slots", hw=1, skew=6)],
        ("o", 128): [dict(S, tn=128, pp=0, split=1), dict(S, tn=128, pp=0, split=1, hw=1)],
        ("unpooler", 128): [dict(S, tn=128, pp=0, split=1), dict(S, tn=128, pp=0, split=1, hw=1)],
        ("o", 256): [dict(S, tn=256, pp=0, split=1), dict(S, tn=256, pp=0, split=1, hw=1)],
        ("unpooler", 256): [dict(S, tn=256, pp=0, split=1), dict(S, tn=256, pp=0, split=1, hw=1)],
    }
    return T.get((layer, m), [])


def _t3_space2(m, layer):
    """Sweep 2 (results/sweep3_20261028_133824_lab_tile_tl3_s2.json): r14's quack configs with the sum folded in
    and/or W evict-first, and quack configs for the shapes r14 leaves on cuBLAS."""
    S = {"path": "t3", "swap": 1, "tm": 64}
    out = []

    def add(c, modes=("slots",), hws=(0, 1)):
        for md in modes:
            for hw in hws:
                cc = dict(c, mode=md) if c.get("split", 1) > 1 else dict(c)
                if hw:
                    cc["hw"] = hw
                if cc not in out:
                    out.append(cc)

    if (layer, m) == ("qkv_gate", 128):
        add(dict(S, tn=128, pp=0, split=3, cm=4), modes=("sepx", "slots"))
        add(dict(S, tn=128, pp=0, split=3, tk=128), modes=("slots",))
        add(dict(S, tn=128, pp=0, split=2, cm=4), modes=("slots",))
    elif (layer, m) == ("pooler", 128):
        add(dict(S, tn=128, pp=0, split=2, tk=128), modes=("sepx", "slots"))
        add(dict(S, tn=128, pp=1, split=2), modes=("slots",))
    elif (layer, m) == ("pooler", 256):
        add(dict(S, tn=256, pp=1, split=2), modes=("sepx", "slots"))
        add(dict(S, tn=256, pp=0, split=2), modes=("slots",))
    elif (layer, m) == ("qkv_gate", 256):
        add(dict(S, tn=256, pp=0, split=3), modes=("sepx", "slots"))
        add(dict(S, tn=256, pp=1, split=3), modes=("slots",))
    elif (layer, m) == ("o", 128):
        add(dict(S, tn=128, pp=0, split=1))
        add(dict(S, tn=128, pp=0, split=1, tk=128))
    elif (layer, m) == ("unpooler", 128):
        add(dict(S, tn=128, pp=0, split=1))
        add(dict(S, tn=128, pp=1, split=1))
    elif (layer, m) == ("o", 256):
        add(dict(S, tn=256, pp=0, split=1))
        add(dict(S, tn=256, pp=1, split=1))
    elif (layer, m) == ("unpooler", 256):
        add(dict(S, tn=256, pp=0, split=1))
        add(dict(S, tn=256, pp=1, split=1))
    return out


T3_CONFIG = {
    ('qkv_gate', 128): {'path': 't3', 'swap': 1, 'tm': 64, 'tn': 128, 'pp': 0, 'split': 3, 'cm': 4, 'mode': 'sepx', 'hw': 1},
    ('pooler', 128): {'path': 't3', 'swap': 1, 'tm': 64, 'tn': 128, 'pp': 0, 'split': 2, 'tk': 128, 'mode': 'slots', 'hw': 1, 'skew': 4},
    ('pooler', 256): {'path': 't3', 'swap': 1, 'tm': 64, 'tn': 256, 'pp': 1, 'split': 2, 'mode': 'slots', 'hw': 1, 'skew': 8},
    ('o', 256): {'path': 't3', 'swap': 1, 'tm': 64, 'tn': 256, 'pp': 0, 'split': 1, 'hw': 1},
}                    # (layer, m) -> config of the shapes this section wins (filled from the sweeps)

_tile3_prev_prepare = prepare
_tile3_prev_run = run
_tile3_prev_default = default
TILE3_PREV_CONFIG = dict(CONFIG)


def prepare(weights):
    state = _tile3_prev_prepare(weights)
    dev = weights["qkv_gate"].device
    state["t3_sem"] = torch.zeros(_T3_SEM, dtype=torch.int32, device=dev)
    state["t3_ws"] = torch.empty(_T3_WS, dtype=torch.float32, device=dev)
    state["t3_ok"] = True
    try:
        for (layer, m), cfg in T3_CONFIG.items():      # compile + plan every kernel the entry can route to
            k = _TQ_SHAPE[layer][1]
            data = {"x": torch.zeros((m, k), dtype=torch.bfloat16, device=dev),
                    "config": {"m": m, "n": _TQ_SHAPE[layer][0], "k": k, "layer": layer}}
            for _ in range(2):
                _t3_call(data, state, cfg)
        torch.cuda.synchronize()
    except Exception as e:     # a quack / CuTe DSL whose internals differ from the swept 0.6.5: keep r14's kernels
        state["t3_ok"] = False
        print(f"tile3: subclass path unavailable ({type(e).__name__}: {str(e)[:200]}); previous kernels used",
              flush=True)
    return state


def run(data, state, cfg):
    if cfg["path"] == "t3":
        if state.get("t3_ok"):
            return _t3_call(data, state, cfg)
        m, layer = data["x"].shape[0], data["config"]["layer"]
        cfg = TILE3_PREV_CONFIG.get((layer, m)) or _tile3_prev_default(m, layer)
    return _tile3_prev_run(data, state, cfg)


CONFIG = {**TILE3_PREV_CONFIG, **T3_CONFIG}


def default(m, layer):
    if layer != "router" and 64 < m <= 256:      # nearby token counts: the kernel of the scored size above
        near = 128 if m <= 128 else 256
        if (layer, near) in T3_CONFIG:
            return dict(T3_CONFIG[(layer, near)])
    return _tile3_prev_default(m, layer)


def configs_for(m, layer):
    """sweeps: r14's choice for the shape first, then this section's candidates."""
    base = CONFIG.get((layer, m)) or default(m, layer)
    if layer == "router" or m not in (128, 256):
        return [base]
    prev = TILE3_PREV_CONFIG.get((layer, m)) or _tile3_prev_default(m, layer)
    out = [base] + ([prev] if prev != base else [])
    return out + [c for c in _t3_space(m, layer) if c not in out]


def kernel_fn(data, state):
    m, layer = data["config"]["m"], data["config"]["layer"]
    return run(data, state, CONFIG.get((layer, m)) or default(m, layer))


# ==== router's round-3 section (from lab/router/router_r5.py) ========================================
# ==== router's round-3 section (router_r5): the router at 33-256 tokens, the pair swap overlapped =================
# lab/notebook/router.md (round 3, 14:00-14:05). r14's rkc (router_r4) at 33-256 tokens: k split over 128 co-resident
# CTAs in clusters of 2, wgmma from swizzled shared memory, half of each FP32 partial swapped with the neighbour through
# DSMEM, pair sums through an L2 workspace, per-tile counter. Its stamps at 256 tokens: the swap starts after the last
# group's whole m64n256 math (~0.6 us), moves 32 KB at ~22 GB/s (~1.5 us, the same with TMA bulk copies), and only then
# is the 32 KB pair sum stored (~1.45 us). rkq: (1) every group runs as two m64n(NT/2) batches (rank 0 keeps tokens
# 0 .. NT/2-1, rank 1 the rest), and in the last group the batch the neighbour keeps is issued first, so its half is
# pushed while the own half's wgmmas still run; (2) the receive buffer has one mbarrier per chunk of 8-token sub-tiles,
# so each chunk is summed and stored as soon as it lands. 33-128 tokens: the 64 rows x 128 tokens x 256 k tile (W read
# once: L2->SM 2.0x W instead of 3.0x), 129-256: 64 x 256 x 256 (r14's tile). If the grid cannot be co-resident on
# the GPU (prepare() asks the occupancy API), r12's two-kernel rkw serves the shape instead of an error.
# This module serves every router shape router_r4's module (okc_router_rx4_v2) served: at merge that module can go.

def _wgmma_ss5_src(n):
    r = n // 2
    regs = ", ".join(f"%{i}" for i in range(r))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(r))
    return (f"__device__ __forceinline__ void wgmma_ss_n{n}(float (&d)[{r}], uint64_t da, uint64_t db) {{\n"
            f"    asm volatile(\"{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{r + 2}, 0;\\n\"\n"
            f"        \"wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{r}, %{r + 1}, p, 1, 1, 0, 0;\\n}}\\n\"\n"
            f"        : {outs}\n"
            f"        : \"l\"(da), \"l\"(db), \"r\"(1));\n"
            f"}}\n")


RKQ5 = [(128, 4, 2), (256, 4, 4)]   # (NT tokens, G k blocks of 64, HPC sub-tiles a swap chunk): 33-128, 129-256 tokens

RQ5_CPP = ("torch::Tensor r5_rkq(torch::Tensor x, torch::Tensor wg, int64_t vid, torch::Tensor ts);\n"
           "int64_t r5_capq(int64_t vid);")

RQ5_CUDA = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace rtr5 {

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
__device__ __forceinline__ unsigned ld_acquire(const unsigned* p) {
    unsigned v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ unsigned long long gtimer() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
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
__device__ __forceinline__ float4 add4(const float4& a, const float4& b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

WGMMA_SS_FNS
template <int NT> __device__ __forceinline__ void wgmma_ss(float (&d)[NT / 2], uint64_t da, uint64_t db);
template <> __device__ __forceinline__ void wgmma_ss<64>(float (&d)[32], uint64_t da, uint64_t db) { wgmma_ss_n64(d, da, db); }
template <> __device__ __forceinline__ void wgmma_ss<128>(float (&d)[64], uint64_t da, uint64_t db) { wgmma_ss_n128(d, da, db); }

template <int NT, int G>
constexpr size_t rkp_smem() { return 1024 + (size_t)G * 16384 + (size_t)G * NT * 128 + (size_t)16 * (8 * NT) + 8 * 64; }

// ===================== rkq: rkp with the accumulator in two token halves, the peer's half first in the last group =====
// rkp's stamps at 256 tokens: the swap starts only after the last group's whole m64n256 math (~0.6 us). Here every
// group runs as two m64n(NT/2) wgmma batches (dA: tokens 0 .. NT/2-1, rank 0 keeps them; dB: NT/2 .. NT-1, rank 1
// keeps them). In the last group the half the peer owns is issued and committed first, then the own half; after
// wait_group 1 the peer's half is pushed (chunked, as rkp) while the own half's wgmmas still run.
template <int NH, int MQ, int HPC, int R>
__device__ __forceinline__ void rkq_push(const float (&d)[R], uint32_t rrecv, uint32_t rbar0, int wr, int lane) {
#pragma unroll
    for (int h = 0; h < MQ; ++h)
        st_async4(rrecv + (uint32_t)(((h * 4 + wr) * 32 + lane) * 16),
                  make_float4(d[4 * h], d[4 * h + 1], d[4 * h + 2], d[4 * h + 3]), rbar0 + 8u * (uint32_t)(h / HPC));
}

template <int NT, int G, int HPC>
__global__ void __launch_bounds__(128, 1) rkq_kernel(const uint4* __restrict__ wg4, const __nv_bfloat16* __restrict__ x,
                                                     float4* __restrict__ ws, unsigned* __restrict__ cnt,
                                                     float* __restrict__ out, int M, int N,
                                                     unsigned long long* __restrict__ ts) {
    constexpr int KG = 128, NTH = 128, KS = KG / G, NP = KS / 2, WR = 4, MTW = NT / 8, U = 32 * MTW * WR;
    constexpr int NH = NT / 2, UH = U / 2, UB = U / KS, MH = MTW / 2, NC = MH / HPC;
    constexpr uint32_t WT = 16384u, XT = (uint32_t)NT * 128u, XH = (uint32_t)NH * 128u;
    static_assert(KS * G == KG && KS % 2 == 0 && MTW % 2 == 0 && UB * KS == U && G <= 8 && UH == 8 * NT, "shape");
    static_assert(NC * HPC == MH && NC <= 64, "chunks");
    extern __shared__ __align__(16) unsigned char smem[];
    const uint32_t sbase = s2u(smem);
    const uint32_t base = (sbase + 1023u) & ~1023u;
    const uint32_t sW = base, sX = base + (uint32_t)G * WT, sR = sX + (uint32_t)G * XT;
    const uint32_t bar0 = sR + (uint32_t)UH * 16u;
    const float4* recv = reinterpret_cast<const float4*>(smem + (sR - sbase));
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int ks = blockIdx.x, m0 = blockIdx.z * NT, Mt = min(NT, M - m0), gbase = ks * G;
    const uint32_t rank = cta_rank(), peer = rank ^ 1u;
    const __nv_bfloat16* xg = x + (size_t)m0 * 8192;
    unsigned long long* tb = ts ? ts + (((size_t)blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) * 16 : nullptr;
    const bool rec = tb && tid == 0;
    if (rec) tb[0] = gtimer();
    if (tid < NC) {                          // each initialising thread fences its own init (CUTLASS's fence_barrier_init)
        mbar_init(bar0 + 8u * tid, 1);
        mbar_expect(bar0 + 8u * tid, (uint32_t)(HPC * WR * 32 * 16));
        fence_init();
    }
    cl_arrive_relaxed();
#pragma unroll 1
    for (int i = 0; i < G; ++i) {
        for (int e = tid; e < 1024; e += NTH)
            cp16(sW + (uint32_t)i * WT + (uint32_t)e * 16u, wg4 + ((size_t)(blockIdx.y * KG + gbase + i) * 1024 + e), 16u);
        for (int idx = tid; idx < NT * 8; idx += NTH) {
            const int r = idx >> 3, c = idx & 7;
            cp16(sX + (uint32_t)i * XT + (uint32_t)(r * 128 + ((c ^ (r & 7)) << 4)),
                 xg + (size_t)min(r, Mt - 1) * 8192 + (gbase + i) * 64 + c * 8, r < Mt ? 16u : 0u);
        }
        cp_commit();
    }
    if (rec) tb[1] = gtimer();
    float dA[NH / 2], dB[NH / 2];
#pragma unroll
    for (int j = 0; j < NH / 2; ++j) { dA[j] = 0.0f; dB[j] = 0.0f; }
#pragma unroll
    for (int i = 0; i < G - 1; ++i) {
        cp_wait_dyn(G - 1 - i);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncthreads();
        if (rec) tb[2 + i] = gtimer();
        const uint32_t a0 = sW + (uint32_t)i * WT, b0 = sX + (uint32_t)i * XT;
        fence_acc(dA);
        fence_acc(dB);
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            wgmma_ss<NH>(dA, desc_sw128(a0 + 32u * kk), desc_sw128(b0 + 32u * kk));
            wgmma_ss<NH>(dA, desc_sw128(a0 + 8192u + 32u * kk), desc_sw128(b0 + 32u * kk));
            wgmma_ss<NH>(dB, desc_sw128(a0 + 32u * kk), desc_sw128(b0 + XH + 32u * kk));
            wgmma_ss<NH>(dB, desc_sw128(a0 + 8192u + 32u * kk), desc_sw128(b0 + XH + 32u * kk));
        }
        wg_commit();
    }
    cp_wait_dyn(0);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();
    if (rec) tb[2 + G - 1] = gtimer();
    cl_wait();
    const int wr = warp;
    const uint32_t rrecv = mapa_u32(sR, peer), rbar0 = mapa_u32(bar0, peer);
    {
        const uint32_t a0 = sW + (uint32_t)(G - 1) * WT, b0 = sX + (uint32_t)(G - 1) * XT;
        fence_acc(dA);
        fence_acc(dB);
        wg_fence();
        if (rank == 0) {                     // the peer keeps dB: its batch first
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                wgmma_ss<NH>(dB, desc_sw128(a0 + 32u * kk), desc_sw128(b0 + XH + 32u * kk));
                wgmma_ss<NH>(dB, desc_sw128(a0 + 8192u + 32u * kk), desc_sw128(b0 + XH + 32u * kk));
            }
            wg_commit();
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                wgmma_ss<NH>(dA, desc_sw128(a0 + 32u * kk), desc_sw128(b0 + 32u * kk));
                wgmma_ss<NH>(dA, desc_sw128(a0 + 8192u + 32u * kk), desc_sw128(b0 + 32u * kk));
            }
            wg_commit();
            wg_wait<1>();
            fence_acc(dB);
            rkq_push<NH, MH, HPC>(dB, rrecv, rbar0, wr, lane);
        } else {
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                wgmma_ss<NH>(dA, desc_sw128(a0 + 32u * kk), desc_sw128(b0 + 32u * kk));
                wgmma_ss<NH>(dA, desc_sw128(a0 + 8192u + 32u * kk), desc_sw128(b0 + 32u * kk));
            }
            wg_commit();
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                wgmma_ss<NH>(dB, desc_sw128(a0 + 32u * kk), desc_sw128(b0 + XH + 32u * kk));
                wgmma_ss<NH>(dB, desc_sw128(a0 + 8192u + 32u * kk), desc_sw128(b0 + XH + 32u * kk));
            }
            wg_commit();
            wg_wait<1>();
            fence_acc(dA);
            rkq_push<NH, MH, HPC>(dA, rrecv, rbar0, wr, lane);
        }
        wg_wait<0>();
        fence_acc(dA);
        fence_acc(dB);
    }
    const int tile = blockIdx.z * gridDim.y + blockIdx.y;
    float4* wsb = ws + ((size_t)tile * NP + (ks >> 1)) * U;
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        for (int it = 0; !mbar_try(bar0 + 8u * c, 0); ++it)
            if (it > (1 << 22)) break;       // never hang a container on a bug
        if (rec && c == 0) tb[10] = gtimer();
#pragma unroll
        for (int hh = 0; hh < HPC; ++hh) {
            const int h = c * HPC + hh;      // local sub-tile of the half I keep
            if (rank == 0)
                __stcg(wsb + (h * WR + wr) * 32 + lane,
                       add4(make_float4(dA[4 * h], dA[4 * h + 1], dA[4 * h + 2], dA[4 * h + 3]), recv[(h * WR + wr) * 32 + lane]));
            else
                __stcg(wsb + ((MH + h) * WR + wr) * 32 + lane,
                       add4(make_float4(dB[4 * h], dB[4 * h + 1], dB[4 * h + 2], dB[4 * h + 3]), recv[(h * WR + wr) * 32 + lane]));
        }
    }
    __threadfence();
    __syncthreads();
    if (rec) tb[11] = gtimer();
    if (tid == 0) {
        const unsigned a = atomicAdd(cnt + tile, 1u);
        const unsigned target = (a / KS + 1) * KS;
        for (int it = 0; (int)(ld_acquire(cnt + tile) - target) < 0; ++it) {
            __nanosleep(32);
            if (it > (1 << 22)) break;
        }
    }
    __syncthreads();
    if (rec) tb[12] = gtimer();
    constexpr int TPU0 = NTH / UB < 1 ? 1 : NTH / UB;
    constexpr int TPU1 = TPU0 > 8 ? 8 : TPU0;
    constexpr int TPU = TPU1 > NP ? NP : TPU1;
    const float4* basep = ws + (size_t)tile * NP * U;
    for (int b = tid; b < UB * TPU; b += NTH) {
        const int e = b / TPU, sl = b - e * TPU, u = ks * UB + e;
        float4 t = make_float4(0.f, 0.f, 0.f, 0.f);
        constexpr int NL = (NP + TPU - 1) / TPU;
        float4 r[NL];
#pragma unroll
        for (int j = 0; j < NL; ++j) {
            const int s2 = sl + j * TPU;
            r[j] = s2 < NP ? __ldcg(basep + (size_t)s2 * U + u) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int j = 0; j < NL; ++j) { t.x += r[j].x; t.y += r[j].y; t.z += r[j].z; t.w += r[j].w; }
#pragma unroll
        for (int off = TPU / 2; off > 0; off >>= 1) {
            t.x += __shfl_down_sync(0xffffffffu, t.x, off, TPU);
            t.y += __shfl_down_sync(0xffffffffu, t.y, off, TPU);
            t.z += __shfl_down_sync(0xffffffffu, t.z, off, TPU);
            t.w += __shfl_down_sync(0xffffffffu, t.w, off, TPU);
        }
        if (sl == 0) {
            const int ln = u & 31, w2 = (u >> 5) % WR, mt = (u >> 5) / WR;
            const int row = (blockIdx.y * WR + w2) * 16 + (ln >> 2), tok = m0 + mt * 8 + 2 * (ln & 3);
            if (tok < M) { out[(size_t)tok * N + row] = t.x; out[(size_t)tok * N + row + 8] = t.z; }
            if (tok + 1 < M) { out[(size_t)(tok + 1) * N + row] = t.y; out[(size_t)(tok + 1) * N + row + 8] = t.w; }
        }
    }
    if (tb) __syncthreads();
    if (rec) tb[13] = gtimer();
}

template <int NT, int G, int HPC>
int rkq_capacity() {
    static int capacity = -1;
    if (capacity < 0) {
        auto k1 = rkq_kernel<NT, G, HPC>;
        C10_CUDA_CHECK(cudaFuncSetAttribute(k1, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)rkp_smem<NT, G>()));
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = dim3(128 / G, 4, 1);
        cfg.blockDim = dim3(128);
        cfg.dynamicSmemBytes = rkp_smem<NT, G>();
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeClusterDimension;
        attr[0].val.clusterDim.x = 2;
        attr[0].val.clusterDim.y = 1;
        attr[0].val.clusterDim.z = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        int ncl = 0;
        if (cudaOccupancyMaxActiveClusters(&ncl, (void*)k1, &cfg) != cudaSuccess) { (void)cudaGetLastError(); ncl = 0; }
        capacity = 2 * ncl;
    }
    return capacity;
}

template <int NT, int G, int HPC>
void rkq_launch(const uint4* wg4, const __nv_bfloat16* x, float* out, int M, int N, unsigned long long* ts,
                const at::TensorOptions& opt) {
    constexpr int KG = 128, KS = KG / G, NP = KS / 2, MTW = NT / 8, U = 32 * MTW * 4;
    const int ty = N / 64, tz = (M + NT - 1) / NT, tiles = ty * tz;
    auto k1 = rkq_kernel<NT, G, HPC>;
    static at::Tensor cnt;
    if (!cnt.defined()) cnt = torch::zeros({1 << 14}, opt.dtype(torch::kInt32));
    const int capn = rkq_capacity<NT, G, HPC>();
    TORCH_CHECK(KS * tiles <= capn && tiles <= (1 << 14), "rkq: grid not co-resident (the caller routes this to rkw)");
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(KS, ty, tz);
    cfg.blockDim = dim3(128);
    cfg.dynamicSmemBytes = rkp_smem<NT, G>();
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 2;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    auto ws = torch::empty({(int64_t)tiles * NP * U * 4}, opt);
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, k1, wg4, x, (float4*)ws.data_ptr<float>(), (unsigned*)cnt.data_ptr<int>(),
                                      out, M, N, ts));
}

torch::Tensor rkq(torch::Tensor x, torch::Tensor wg, int64_t vid, torch::Tensor ts) {
    const int M = x.size(0), N = wg.size(0) * 64;
    TORCH_CHECK(x.size(1) == 8192 && x.is_contiguous(), "router x");
    auto out = torch::empty({M, N}, x.options().dtype(torch::kFloat32));
    const auto* w = (const uint4*)wg.data_ptr();
    const auto* xp = (const __nv_bfloat16*)x.data_ptr();
    float* op = out.data_ptr<float>();
    const auto opt = x.options().dtype(torch::kFloat32);
    unsigned long long* tsp = ts.numel() > 0 ? (unsigned long long*)ts.data_ptr() : nullptr;
    switch (vid) {
RKQ_CASES        default: TORCH_CHECK(false, "unknown rkq variant");
    }
    return out;
}

int64_t capq(int64_t vid) {
    switch (vid) {
RKQ_CAPS        default: return 0;
    }
}

}  // namespace rtr5

torch::Tensor r5_rkq(torch::Tensor x, torch::Tensor wg, int64_t vid, torch::Tensor ts) { return rtr5::rkq(x, wg, vid, ts); }
int64_t r5_capq(int64_t vid) { return rtr5::capq(vid); }
"""

RQ5_CUDA = (RQ5_CUDA.replace("WGMMA_SS_FNS\n", "".join(_wgmma_ss5_src(n) for n in (64, 128)))
            .replace("RKQ_CASES", "".join(f"        case {i}: rkq_launch<{v[0]}, {v[1]}, {v[2]}>(w, xp, op, M, N, tsp, opt); break;\n"
                                          for i, v in enumerate(RKQ5)))
            .replace("RKQ_CAPS", "".join(f"        case {i}: return rkq_capacity<{v[0]}, {v[1]}, {v[2]}>();\n" for i, v in enumerate(RKQ5))))

# wgmma needs sm_90a; an explicit -gencode keeps torch from adding its own sm_90 target (as router_r4's module does).
_rq5 = load_inline("okc_router_rq_v1", RQ5_CPP, cuda_sources=RQ5_CUDA, functions=["r5_rkq", "r5_capq"],
                   extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)


_router3_prev_prepare = prepare
_router3_prev_run = run
_router3_prev_default = default
ROUTER3_PREV_CONFIG = dict(CONFIG)


def prepare(weights):
    state = _router3_prev_prepare(weights)
    w = weights.get("router")
    if w is not None and "router_g" not in state:              # r14's prepare already holds router_r4's tiles
        hi = w.to(torch.bfloat16)
        state["router_g"] = pack_g(hi, (w - hi.float()).to(torch.bfloat16))
    state["rq5_cap"] = [int(_rq5.r5_capq(v)) for v in range(len(RKQ5))]
    state["no_ts5"] = torch.empty(0, dtype=torch.int64, device=w.device if w is not None else "cuda")
    return state


def run(data, state, cfg):
    if cfg["path"] == "rkq5":                    # router lab, round 3: rkc with the swap overlapped
        x = data["x"]
        nt, g, _ = RKQ5[cfg["v"]]
        if (128 // g) * state["router_g"].shape[0] * ((x.shape[0] + nt - 1) // nt) > state["rq5_cap"][cfg["v"]]:
            m = x.shape[0]                       # not co-resident on this GPU: r12's two-kernel rkw
            return _router3_prev_run(data, state, {"path": "rkw", "v": 0 if m <= 192 else 1, "pdl": 2 if m <= 192 else 0})
        return _rq5.r5_rkq(x, state["router_g"], cfg["v"], cfg.get("ts", state["no_ts5"]))
    return _router3_prev_run(data, state, cfg)


ROUTER_R5 = {("router", 128): {"path": "rkq5", "v": 0}, ("router", 256): {"path": "rkq5", "v": 1}}
CONFIG = {**ROUTER3_PREV_CONFIG, **ROUTER_R5}


def default(m, layer):
    if layer == "router" and 32 < m <= 256:      # 33-128 tokens: 64 x 128 x 256 tiles; 129-256: 64 x 256 x 256
        return {"path": "rkq5", "v": 0 if m <= 128 else 1}
    return _router3_prev_default(m, layer)       # 1-32 tokens: r14's fm / rt; above 256: r12's two-kernel rkw


def kernel_fn(data, state):
    m, layer = data["config"]["m"], data["config"]["layer"]
    return run(data, state, CONFIG.get((layer, m)) or default(m, layer))


def configs_for(m, layer):
    """harness/sweep.py: router_r5's config for the shape, then r14's."""
    base = CONFIG.get((layer, m)) or default(m, layer)
    prev = ROUTER3_PREV_CONFIG.get((layer, m)) or _router3_prev_default(m, layer)
    return [base] + ([prev] if prev != base else [])


# ==== gemm's round-3 section (from lab/gemm/gm_r6.py) ========================================
# ==== gemm's round-3 section (from lab/gemm/gm_r6_section.py) ========================================
# ---- gemm lab, round 3 (gm_r6): the k-split epilogue of r14's round-1 wgmma kernel, overlapped with the mainloop ---------
# lab/notebook/gemm.md (round 3, from 17:15). r14's round-1 kernel (WG_CUDA above, okc_gemm_wg_r1) splits k over the S CTAs
# of a cluster and, after the mainloop, (1) waits at a cluster barrier for the slowest CTA, (2) pushes the partial sums of
# the token groups other CTAs own into their idle stage buffers (st.async, counted by the owner's mbarrier), (3) sums,
# stages and stores its own groups. Its phase stamps put 2.0-3.8 us there. This section compiles the same mainloop with
# an epilogue switch, inside its own namespace (okc_gemm_r6), as module okc_gemm_r6_v6, entry g6_gemm:
#   EP 0: round 1's epilogue (the control, with cycle stamps).
#   EP 1: every CTA owns a receive buffer outside the stage ring, armed (expect_tx) at init and published by a cluster
#         arrive right after init; each consumer warpgroup pushes its peers' groups the moment its own mainloop ends (the
#         only cluster wait is that init phase), so a CTA that finishes early pushes while its peers still compute, and
#         the last CTA of a cluster finds its own groups' sums already there.
#   EP 2: EP 1 plus one mbarrier per owned token group, pushes rotated by rank (CTA r feeds owner r + 1 first, so each
#         owner hears from one sender at a time), and the sum / stmatrix staging / store done group by group as each
#         group's sums land, every warpgroup storing its own half-rows (code straight-line per rank, templated on it),
#         so staging and stores overlap the network time instead of following it.
#   EP 3: EP 2, but each warp reads back and stores the 16 rows it staged itself (32 bytes a token), so a group needs
#         only __syncwarp, not a 128-thread barrier, and the warps of a warpgroup do not wait for each other.
#   SK k: the k split skewed by rank: CTA r of the cluster gets KB/S + (r - (S - 1) / 2) k blocks of 64 (so the last
#         rank computes longest and finds its peers' sums already there, as tile's skewed split does for quack).
#   LAG j: consumer warpgroup 1 trails warpgroup 0 by j stages (an mbarrier per stage that warpgroup 0's warps arrive
#         on), so warpgroup 0's push overlaps warpgroup 1's last j stages.
# Per CTA, clock64 stamps of consumer threads 128 and 256 (ts stride 32) give the epilogue's cycles phase by phase.
# It reads the same packed W (state["wg"], made by r14's gemm prepare) and adds no state.

G6_INSTANCES = [(128, 5, 3, 2, 0, 0)]
# (nt tokens a tile, stages, split = CTAs of a cluster, ep, lag, sk). Swept in lab/notebook/gemm.md 17:30-17:43 (module
# v1-v5, same kernel code): EP0 (128,6,{2,3,5}), EP1 (128,5,{3,5}) (128,6,2), EP2 (128,5,{3,5}) (128,6,2), EP3 and LAG 2 and
# SK 1-4 (all slower). Only the instance the file routes is compiled here.

G6_CPP = ("torch::Tensor g6_gemm(torch::Tensor x, torch::Tensor wp, int64_t n, int64_t split, int64_t nt,"
          " int64_t stages, int64_t ep, int64_t lag, int64_t sk, torch::Tensor ts);")

G6_KERNEL = r"""
template <int NT, int S, int EP>
constexpr uint32_t r6_recv() { return EP >= 1 ? (uint32_t)(S - 1) * (uint32_t)((NT / 8 + S - 1) / S) * 4096u : 0u; }

template <int NT, int STAGES, int S, int EP>
constexpr int r6_smem() { return STAGES * (int)(WB + NT * 128) + (int)r6_recv<NT, S, EP>() + (3 * STAGES + NT / 8) * 8 + 1024; }

__device__ __forceinline__ unsigned long long clk() { return (unsigned long long)clock64(); }

// EP 2: push the peers' token groups owner by owner, starting with owner RANK + 1; group g completes on its owner's
// mbarrier for that group (rbar + 8 gl).
template <int G, int S, int GMAX, int RANK>
__device__ __forceinline__ void r6_push(float (&d)[4 * G], uint32_t recv, uint32_t rbar, int ct) {
#pragma unroll
    for (int j = 1; j < S; ++j) {
        const int o = (RANK + j) % S;
        const int og0 = o * G / S, og1 = (o + 1) * G / S;
        const int slot = RANK < o ? RANK : RANK - 1;
#pragma unroll
        for (int g = 0; g < G; ++g) {
            if (g >= og0 && g < og1) {
                const int gl = g - og0;
                const uint32_t la = recv + (uint32_t)((slot * GMAX + gl) * 256 + ct) * 16u;
                st_async_v4(mapa(la, (uint32_t)o), d[4 * g], d[4 * g + 1], d[4 * g + 2], d[4 * g + 3],
                            mapa(rbar + 8u * (uint32_t)gl, (uint32_t)o));
            }
        }
    }
}

// EP 2: my groups one at a time as their sums land: add the peers' partials, stage this warpgroup's 64 rows of the 8
// tokens with stmatrix.trans, then this warpgroup stores its half-rows (8 tokens x 128 bytes) with 64 of its threads.
template <int G, int S, int GMAX, int RANK>
__device__ __forceinline__ void r6_finish(float (&d)[4 * G], uint32_t recv, uint32_t rbar, uint32_t stile, int ct, int lane,
                                          int warp, int cw, bf16* __restrict__ out, int M, int N, int m0, int ntile,
                                          unsigned long long* tsr) {
    constexpr int g0 = RANK * G / S, g1 = (RANK + 1) * G / S;
    const uint32_t srow = stile + (uint32_t)(((lane & 7) * LDS) + cw * 64 + warp * 16 + ((lane >> 3) & 1) * 8) * 2u;
    const int lt = ct & 127, t = lt >> 3, ch = lt & 7;
#pragma unroll
    for (int g = g0; g < g1; ++g) {
        const int gl = g - g0;
        if (S > 1) mbar_wait(rbar + 8u * (uint32_t)gl, 0u);
        if (tsr && g == g0) tsr[25] = clk();
        if (tsr && g == g1 - 1) tsr[26] = clk();
        float a0 = d[4 * g], a1 = d[4 * g + 1], a2 = d[4 * g + 2], a3 = d[4 * g + 3];
#pragma unroll
        for (int sl = 0; sl < S - 1; ++sl) {
            const float4 v = lds_f4(recv + (uint32_t)((sl * GMAX + gl) * 256 + ct) * 16u);
            a0 += v.x; a1 += v.y; a2 += v.z; a3 += v.w;
        }
        stmatrix_x2_trans(srow + (uint32_t)(gl * 8 * LDS) * 2u, pack_bf16(a0, a1), pack_bf16(a2, a3));
        asm volatile("bar.sync %0, 128;\n" :: "r"(2 + cw) : "memory");
        if (lt < 64) {
            const int tok = m0 + g * 8 + t;
            if (tok < M) {
                const uint4 v = lds_u4(stile + (uint32_t)((gl * 8 + t) * LDS + cw * 64 + ch * 8) * 2u);
                *reinterpret_cast<uint4*>(out + (size_t)tok * N + (size_t)ntile * WROWS + cw * 64 + ch * 8) = v;
            }
        }
    }
}

// EP 3: as r6_finish, but warp w stores the 16 rows it staged (token row rt, half rh: 16 bytes a lane, lanes 0-15).
template <int G, int S, int GMAX, int RANK>
__device__ __forceinline__ void r6_finish3(float (&d)[4 * G], uint32_t recv, uint32_t rbar, uint32_t stile, int ct, int lane,
                                           int warp, int cw, bf16* __restrict__ out, int M, int N, int m0, int ntile,
                                           unsigned long long* tsr) {
    constexpr int g0 = RANK * G / S, g1 = (RANK + 1) * G / S;
    const uint32_t srow = stile + (uint32_t)(((lane & 7) * LDS) + cw * 64 + warp * 16 + ((lane >> 3) & 1) * 8) * 2u;
    const int rt = (lane >> 1) & 7, rh = lane & 1;
    const uint32_t rsrc = stile + (uint32_t)((rt * LDS) + cw * 64 + warp * 16 + rh * 8) * 2u;
    bf16* const odst = out + (size_t)ntile * WROWS + cw * 64 + warp * 16 + rh * 8;
#pragma unroll
    for (int g = g0; g < g1; ++g) {
        const int gl = g - g0;
        if (S > 1) mbar_wait(rbar + 8u * (uint32_t)gl, 0u);
        if (tsr && g == g0) tsr[25] = clk();
        if (tsr && g == g1 - 1) tsr[26] = clk();
        float a0 = d[4 * g], a1 = d[4 * g + 1], a2 = d[4 * g + 2], a3 = d[4 * g + 3];
#pragma unroll
        for (int sl = 0; sl < S - 1; ++sl) {
            const float4 v = lds_f4(recv + (uint32_t)((sl * GMAX + gl) * 256 + ct) * 16u);
            a0 += v.x; a1 += v.y; a2 += v.z; a3 += v.w;
        }
        stmatrix_x2_trans(srow + (uint32_t)(gl * 8 * LDS) * 2u, pack_bf16(a0, a1), pack_bf16(a2, a3));
        __syncwarp();
        if (lane < 16) {
            const int tok = m0 + g * 8 + rt;
            if (tok < M) {
                const uint4 v = lds_u4(rsrc + (uint32_t)(gl * 8 * LDS) * 2u);
                *reinterpret_cast<uint4*>(odst + (size_t)tok * N) = v;
            }
        }
    }
}

template <int G, int S, int GMAX, int RK>
__device__ __forceinline__ void r6_push_rk(int rank, float (&d)[4 * G], uint32_t recv, uint32_t rbar, int ct) {
    if constexpr (RK < S) {
        if (rank == RK) r6_push<G, S, GMAX, RK>(d, recv, rbar, ct);
        else r6_push_rk<G, S, GMAX, RK + 1>(rank, d, recv, rbar, ct);
    }
}

template <int G, int S, int GMAX, int EP, int RK>
__device__ __forceinline__ void r6_finish_rk(int rank, float (&d)[4 * G], uint32_t recv, uint32_t rbar, uint32_t stile,
                                             int ct, int lane, int warp, int cw, bf16* __restrict__ out, int M, int N,
                                             int m0, int ntile, unsigned long long* tsr) {
    if constexpr (RK < S) {
        if (rank == RK) {
            if constexpr (EP == 3) r6_finish3<G, S, GMAX, RK>(d, recv, rbar, stile, ct, lane, warp, cw, out, M, N, m0, ntile, tsr);
            else r6_finish<G, S, GMAX, RK>(d, recv, rbar, stile, ct, lane, warp, cw, out, M, N, m0, ntile, tsr);
        } else {
            r6_finish_rk<G, S, GMAX, EP, RK + 1>(rank, d, recv, rbar, stile, ct, lane, warp, cw, out, M, N, m0, ntile, tsr);
        }
    }
}

// Grid (S, N/128, token tiles); a cluster is the S CTAs sharing one tile of rows and tokens, each one slice of k.
template <int NT, int STAGES, int S, int EP, int LAG, int SK>
__global__ void __launch_bounds__(384, 1) r6_kernel(const __grid_constant__ CUtensorMap xmap, const bf16* __restrict__ wp,
                                                    bf16* __restrict__ out, int M, int N, int K,
                                                    unsigned long long* __restrict__ ts) {
    constexpr int R = NT / 2;                        // FP32 sums per consumer thread
    constexpr int G = R / 4;                         // float4 groups = blocks of 8 tokens
    constexpr int GMAX = (G + S - 1) / S;            // most groups one CTA finishes
    constexpr uint32_t XB = NT * 128;
    constexpr uint32_t RING = STAGES * (WB + XB);
    constexpr uint32_t RECV0 = (uint32_t)(S - 1) * GMAX * 4096u;   // peers' sums for my groups, [S-1][GMAX][256] float4
    constexpr uint32_t RECV = r6_recv<NT, S, EP>();                  // EP 1/2: outside the ring; EP 0: inside it
    static_assert(EP >= 1 || RECV0 + GMAX * 8 * LDS * 2 <= RING, "epilogue does not fit");
    static_assert(GMAX * 8 * LDS * 2 <= RING, "staging does not fit");
    static_assert(LAG == 0 || LAG <= STAGES - 2, "lag deeper than the ring allows");
    extern __shared__ uint8_t smem_raw[];
    const uint32_t raw = s_addr(smem_raw);
    const uint32_t base = (raw + 1023u) & ~1023u;
    const uint32_t sW = base, sX = base + STAGES * WB;
    const uint32_t recv = EP >= 1 ? base + RING : base;
    const uint32_t stile = EP >= 1 ? base : base + RECV0;
    const uint32_t bars = base + RING + RECV;        // full[s], empty[s], rbar[G], prog[s]
    const uint32_t rbar = bars + 16 * STAGES;
    const uint32_t prog = rbar + 8 * G;
    unsigned long long* tsb = ts ? ts + (((size_t)blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) * 32 : nullptr;
    if (tsb && threadIdx.x == 0) tsb[0] = gtimer();

    const int rank = (int)blockIdx.x;                // == %cluster_ctarank: the cluster spans x
    const int ntile = blockIdx.y;
    const int m0 = blockIdx.z * NT;
    const int KB = K / 64;
    const int kb0 = rank * KB / S + (SK * rank * (rank - S)) / 2, kb1 = (rank + 1) * KB / S + (SK * (rank + 1) * (rank + 1 - S)) / 2;
    const int nkb = kb1 - kb0;
    const int wg = threadIdx.x >> 7;
    const int g0 = rank * G / S, g1 = (rank + 1) * G / S;

    if (threadIdx.x == 0) {
        asm volatile("prefetch.tensormap [%0];\n" :: "l"((uint64_t)&xmap) : "memory");
        for (int s = 0; s < STAGES; ++s) {
            mbar_init(bars + 8 * s, 1);
            mbar_init(bars + 8 * (STAGES + s), 8);
            if (LAG > 0) mbar_init(prog + 8 * s, 4);  // the four warps of consumer warpgroup 0
        }
        for (int gl = 0; gl < G; ++gl) mbar_init(rbar + 8 * gl, 1);
        if (EP == 1 && S > 1) mbar_expect_tx(rbar, (uint32_t)(S - 1) * (uint32_t)(g1 - g0) * 4096u);
        if (EP >= 2 && S > 1)
            for (int gl = 0; gl < g1 - g0; ++gl) mbar_expect_tx(rbar + 8 * gl, (uint32_t)(S - 1) * 4096u);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    }
    __syncthreads();
    if constexpr (EP >= 1 && S > 1) cluster_arrive_relaxed();   // my receive mbarriers are armed; peers wait for this

    if (wg == 0) {                                   // producer: one thread issues every copy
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
        if constexpr (S > 1) {
            if constexpr (EP == 0) cluster_arrive_relaxed();
            cluster_wait();
        }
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
        if constexpr (LAG > 0) {
            if (cw == 1 && it + LAG < nkb) mbar_wait(prog + 8 * ((it + LAG) % STAGES), (uint32_t)((it + LAG) / STAGES) & 1u);
        }
        mbar_wait(bars + 8 * s, (uint32_t)(it / STAGES) & 1u);
        if (rec && it == 0) { tsb[1] = gtimer(); tsb[16] = clk(); }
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
        if constexpr (LAG > 0) {
            if (cw == 0 && lane == 0) mbar_arrive(prog + 8 * s);
        }
    }
    wg_wait<0>();
    fence_acc(d);
    if (rec) { tsb[2] = gtimer(); tsb[17] = clk(); }
    if (rec2) { tsb[8] = gtimer(); tsb[23] = clk(); }

    // Epilogue. CTA `rank` finishes token groups g0..g1 of the tile; the other CTAs send it their FP32 partial sums for
    // those groups (st.async into its receive slots, counted by its mbarrier rbar).
    if constexpr (S > 1) {
        if constexpr (EP == 0) {
            if (threadIdx.x == 128) mbar_expect_tx(rbar, (uint32_t)(S - 1) * (uint32_t)(g1 - g0) * 4096u);
            cluster_arrive_relaxed();
        }
        cluster_wait();                              // EP 0: everyone is out of the ring; EP 1/2: the init phase only
        if (rec) { tsb[3] = gtimer(); tsb[18] = clk(); }
        if constexpr (EP >= 2) {
            r6_push_rk<G, S, GMAX, 0>(rank, d, recv, rbar, ct);
            if (rec) tsb[19] = clk();
            asm volatile("bar.sync 1, 256;\n" ::: "memory");   // both warpgroups out of the ring before staging into it
            if (rec) { tsb[4] = gtimer(); tsb[20] = clk(); }
            r6_finish_rk<G, S, GMAX, EP, 0>(rank, d, recv, rbar, stile, ct, lane, warp, cw, out, M, N, m0, ntile,
                                            rec ? tsb : nullptr);
            if (rec) { tsb[5] = gtimer(); tsb[21] = clk(); tsb[22] = tsb[21]; tsb[6] = tsb[5]; tsb[7] = tsb[5]; }
            if (rec2) { tsb[10] = gtimer(); tsb[24] = clk(); tsb[9] = tsb[10]; }
            return;
        }
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const int o = ((g + 1) * S - 1) / G;     // the CTA that finishes group g
            if (o != rank) {
                const int gl = g - o * G / S;
                const int slot = rank < o ? rank : rank - 1;
                const uint32_t la = recv + (uint32_t)((slot * GMAX + gl) * 256 + ct) * 16u;
                st_async_v4(mapa(la, (uint32_t)o), d[4 * g], d[4 * g + 1], d[4 * g + 2], d[4 * g + 3], mapa(rbar, (uint32_t)o));
            }
        }
        if (rec) tsb[19] = clk();
        mbar_wait(rbar, 0);
        if constexpr (EP == 1) asm volatile("bar.sync 1, 256;\n" ::: "memory");   // both warpgroups out of the ring
    } else {
        if (rec) { tsb[3] = gtimer(); tsb[18] = clk(); tsb[19] = tsb[18]; }
        asm volatile("bar.sync 1, 256;\n" ::: "memory");
    }
    if (rec) { tsb[4] = gtimer(); tsb[20] = clk(); }
    // Stage the BF16 sums as [token][W row] with stmatrix.trans: one instruction per 8 tokens x 16 rows.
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
    if (rec) { tsb[6] = gtimer(); tsb[21] = clk(); }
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
    if (rec) { tsb[5] = gtimer(); tsb[22] = clk(); }
    if (rec2) { tsb[10] = gtimer(); tsb[24] = clk(); }
}

template <int NT, int STAGES, int S, int EP, int LAG, int SK>
static void r6_launch(const torch::Tensor& x, const torch::Tensor& wp, torch::Tensor& out, unsigned long long* ts) {
    constexpr int SMEM = r6_smem<NT, STAGES, S, EP>();
    static bool attr = false;
    if (!attr) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(r6_kernel<NT, STAGES, S, EP, LAG, SK>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
        attr = true;
    }
    const int M = x.size(0), K = x.size(1), N = out.size(1);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(S, N / WROWS, (M + NT - 1) / NT);
    cfg.blockDim = dim3(384, 1, 1);
    cfg.dynamicSmemBytes = SMEM;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = S;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    const CUtensorMap xm = x_map(x, NT);
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, r6_kernel<NT, STAGES, S, EP, LAG, SK>, xm, (const bf16*)wp.data_ptr(),
                                      (bf16*)out.data_ptr(), M, N, K, ts));
}

}  // namespace okc_gemm_r6

torch::Tensor g6_gemm(torch::Tensor x, torch::Tensor wp, int64_t n, int64_t split, int64_t nt, int64_t stages, int64_t ep,
                      int64_t lag, int64_t sk, torch::Tensor ts) {
    using namespace okc_gemm_r6;
    TORCH_CHECK(x.is_contiguous() && x.scalar_type() == torch::kBFloat16, "x must be contiguous BF16");
    TORCH_CHECK(x.size(1) % 64 == 0 && n % 128 == 0, "g6_gemm: K must be a multiple of 64 and N of 128");
    auto out = torch::empty({x.size(0), n}, x.options());
    unsigned long long* tsp = ts.numel() > 0 ? (unsigned long long*)ts.data_ptr() : nullptr;
__DISPATCH__
    TORCH_CHECK(false, "g6_gemm: no instance for nt ", nt, " stages ", stages, " split ", split, " ep ", ep, " lag ", lag, " sk ", sk);
    return out;
}
"""


def _g6_source():
    src = WG_CUDA                                     # r14's gemm round-1 source: its helpers and the tensor-map encoder
    a = src.index("template <int NT, int STAGES>\nconstexpr int wg_smem()")
    b = src.index("typedef CUresult (*EncodeTiledFn)")
    c = src.index("template <int NT, int STAGES, int S, int RMODE>\nstatic cudaLaunchConfig_t wg_config")
    head, enc = src[:a], src[b:c]
    assert head.count("typedef __nv_bfloat16 bf16;") == 1
    head = head.replace("typedef __nv_bfloat16 bf16;", "namespace okc_gemm_r6 {\n\ntypedef __nv_bfloat16 bf16;")
    disp = "\n".join(f"    if (nt == {nt} && stages == {st} && split == {sp} && ep == {ep} && lag == {lg} && sk == {sk}) "
                     f"{{ r6_launch<{nt}, {st}, {sp}, {ep}, {lg}, {sk}>(x, wp, out, tsp); return out; }}"
                     for nt, st, sp, ep, lg, sk in G6_INSTANCES)
    body = G6_KERNEL.replace("__DISPATCH__", disp)
    k = body.index("template <int NT, int STAGES, int S, int EP, int LAG, int SK>\nstatic void r6_launch")
    return (head + body[:k] + enc + body[k:]).replace("__WGMMA__", _wgmma_fn(128) + _wgmma_fn(256))


_g6 = load_inline("okc_gemm_r6_v6", G6_CPP, cuda_sources=_g6_source(), functions=["g6_gemm"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-Xptxas=-v"],
                  verbose=os.environ.get("OKC_GEMM_VERBOSE") == "1")


def _g6_call(data, state, cfg, ts=None):
    x, layer, n = data["x"], data["config"]["layer"], data["config"]["n"]
    return _g6.g6_gemm(x, state["wg"][layer], n, cfg["split"], cfg["nt"], cfg["stages"], cfg["ep"], cfg.get("lag", 0),
                       cfg.get("sk", 0), state["no_ts"] if ts is None else ts)


_gemm6_prev_run = run
_gemm6_prev_default = default
_gemm6_prev_phases = phases
GEMM6_PREV_CONFIG = dict(CONFIG)

# gemm's round-3 shapes: (layer, m) -> the r6 kernel (nt tokens a tile, stages, split = CTAs of a cluster, ep, lag).
GEMM6_CONFIG = {
    ('pooler', 128): {'path': 'r6', 'nt': 128, 'stages': 5, 'split': 3, 'ep': 2, 'lag': 0, 'sk': 0},
}
CONFIG = {**GEMM6_PREV_CONFIG, **GEMM6_CONFIG}

_GEMM6_SWEEP = {   # (layer, m) -> r6 instances worth timing (nt, stages, split, ep, lag, sk), and r14's round-1 kernel there
    ('pooler', 128): [(128, 5, 3, 2, 0, 0)],
}
_GEMM6_WG = {('pooler', 128): (128, 6, 3), ('qkv_gate', 128): (128, 6, 5), ('pooler', 256): (128, 6, 2),
             ('qkv_gate', 256): (128, 6, 3)}


def run(data, state, cfg):
    if cfg["path"] == "r6":
        return _g6_call(data, state, cfg)
    return _gemm6_prev_run(data, state, cfg)


def phases(data, state, cfg, flush):
    """One cold call with timestamps (r6 path; wg via gemm round 1): per-CTA phase times in us and epilogue cycles."""
    if cfg.get("path") != "r6":
        return _gemm6_prev_phases(data, state, cfg, flush)
    m, n = data["x"].shape[0], data["config"]["n"]
    ctas = cfg["split"] * (n // 128) * ((m + cfg["nt"] - 1) // cfg["nt"])
    ts = torch.zeros(ctas * 32, dtype=torch.int64, device=data["x"].device)
    flush()
    _g6_call(data, state, cfg, ts)
    torch.cuda.synchronize()
    t = ts.view(ctas, 32).double().cpu()
    t0 = float(t[:, 0].min())
    rel = (t[:, :11] - t0) / 1000.0
    out = {}
    names = ["start", "first_data", "main_end", "bar_done", "sums_in", "end", "staged", "bar256", "main_end_wg2",
             "staged_wg2", "end_wg2"]
    for i, nm in enumerate(names):
        col = rel[:, i]
        out[nm] = (round(float(col.min()), 2), round(float(col.median()), 2), round(float(col.max()), 2))

    def cyc(nm, a, b):
        col = t[:, b] - t[:, a]
        out[nm] = (int(col.min()), int(col.median()), int(col.max()))

    cyc("c_main", 16, 17)       # first data -> mainloop end (thread 128)
    cyc("c_wait", 17, 18)       # mainloop end -> cluster wait done
    cyc("c_push", 18, 19)       # st.async issue
    cyc("c_rbar", 19, 20)       # waiting for the peers' sums
    cyc("c_stage", 20, 21)      # sum + stmatrix staging
    cyc("c_store", 21, 22)      # bar.sync + copy-out
    cyc("c_epi", 17, 22)        # the whole epilogue, warpgroup 0
    cyc("c_epi_wg2", 23, 24)    # the whole epilogue, warpgroup 1
    if cfg.get("ep", 0) >= 2:
        cyc("c_first", 20, 25)  # finish start -> my first group's sums all in
        cyc("c_last", 20, 26)   # finish start -> my last group's sums all in
    g = (t[:, 22] - t[:, 16]) / (t[:, 5] - t[:, 1]).clamp(min=1.0)    # SM clock: cycles / globaltimer ns
    out["ghz"] = (round(float(g.min()), 3), round(float(g.median()), 3), round(float(g.max()), 3))
    return out


def default(m, layer):
    if 64 < m <= 128 and (layer, 128) in GEMM6_CONFIG:     # nearby token counts run the scored shape's kernel
        return dict(GEMM6_CONFIG[(layer, 128)])
    if 128 < m <= 256 and (layer, 256) in GEMM6_CONFIG:
        return dict(GEMM6_CONFIG[(layer, 256)])
    return _gemm6_prev_default(m, layer)


def configs_for(m, layer):
    """bench2.py: this file's choice, r14's choice, r14's round-1 kernel (wg) on the same tiles, then the r6 variants."""
    base = CONFIG.get((layer, m)) or default(m, layer)
    out = [base]
    prev = GEMM6_PREV_CONFIG.get((layer, m)) or _gemm6_prev_default(m, layer)
    if prev != base:
        out.append(prev)
    if (layer, m) in _GEMM6_WG:
        nt, st, sp = _GEMM6_WG[(layer, m)]
        c = {"path": "wg", "nt": nt, "stages": st, "split": sp, "rmode": 0, "pf": 0}
        if c not in out:
            out.append(c)
    for nt, st, sp, ep, lg, sk in _GEMM6_SWEEP.get((layer, m), []):
        c = {"path": "r6", "nt": nt, "stages": st, "split": sp, "ep": ep, "lag": lg, "sk": sk}
        if c not in out:
            out.append(c)
    return out


def kernel_fn(data, state):
    m, layer = data["config"]["m"], data["config"]["layer"]
    return run(data, state, CONFIG.get((layer, m)) or default(m, layer))


# ==== compress's round-3 section (from lab/compress/c_r3c.py) ========================================
# ==== compress's round-3 section (lab/compress/c_r3c.py, built by kernels/lab/compress/build_r3.py) ==========
# r14_round2 above is verbatim. This section adds one module (okc_compress_c11_v8): the BF16 layers at 1-8 tokens on
# lossless 11-bit weights (lab/notebook/compress.md, round 3). Shapes not routed here keep r14's code and CONFIG.
# ---- compress lab, round 3: the 11-bit format (kernels/lab/compress/c11fmt.py) ------------------------------------
# Per 16-row block an 8-exponent window [E0, E0 + 7] placed at ANY exponent: the block is scaled by 2^(120 - E0), so
# in-window weights get exponents 120..127 and their high byte is (s << 7) | 0x3C | j2 (j2 = 2 bits). Planes (r10's
# packed order, per 16-row block and 64-column group, per lane): WL = two uint4 of low bytes of the SCALED weights
# (e0' + 7 mantissa bits), WN = three words holding the 32 (sign, j2) fields (pieces 0-2 in their own word, piece 3
# spread over bits 2 and 6 of the three). 11 bits a weight. Escapes (exponent outside the window, zeros): the main
# code keeps their sign and low byte (j2 = 0); up to C 16-bit patches per group (WE) rewrite the decoded high byte:
# entry = byte offset in the warp's 1 KB high-byte buffer << 6 | s << 5 | code, code 1..30 -> scaled E >> 1 =
# code + 0x2C, code 31 -> zero, entry 0 = empty. Escapes beyond C in a group, or not expressible as a patch
# (subnormals, far outliers), go to a per-block FP32 table (TAB: count, scale, row offsets, E0, entries code =
# row << 13 | k and FP32 delta, applied in the epilogue as in the 12-bit format). A layer that does not fit (table
# over C11_CAP entries in a block, non-finite weights, K > 8192) returns None and stays on the 12-bit format.
import torch

C11_CAP = 60          # FP32 table entries per block at most (table <= 128 int32 words)
C11_BASE = 0x2C       # patch code c in 1..30 -> scaled exponent pair E' >> 1 = c + C11_BASE
C11_C_LIST = (16, 18, 20, 22, 24, 28, 32)


def c11_pack_idx(t):
    """r10's pack() for a tensor of any dtype: [N, K] -> [N/16, K/16, 32, 8] (piece j = k16 % 4 of group k16 // 4)."""
    n, k = t.shape
    u = t.reshape(n // 16, 16, k // 64, 64).permute(0, 2, 1, 3)
    lane = torch.arange(32, device=t.device)
    g, q = lane // 4, lane % 4
    rows = torch.stack([g, g, g + 8, g + 8, g, g, g + 8, g + 8], 1)
    pieces = []
    for j in range(4):
        c = 16 * q + 4 * j
        cols = torch.stack([c, c + 1, c, c + 1, c + 2, c + 3, c + 2, c + 3], 1)
        pieces.append(u[:, :, rows, cols])
    return torch.stack(pieces, 2).reshape(n // 16, k // 16, 32, 8)


def c11_unpack(packed, N, K):
    """Inverse of c11_pack_idx: [N/16, K/16, 32, 8] -> [N, K]."""
    idx = c11_pack_idx(torch.arange(N * K, device=packed.device, dtype=torch.int64).reshape(N, K)).reshape(-1)
    flat = torch.empty(N * K, dtype=packed.dtype, device=packed.device)
    flat[idx] = packed.reshape(-1)
    return flat.reshape(N, K)


def _c11_i32(v):
    return torch.where(v >= 2 ** 31, v - 2 ** 32, v).to(torch.int32)


def _c11_pow2(e):
    return ((e + 1023) << 52).view(torch.float64)


def _c11_nibble_word(Ps, Pj):
    """[.., 8] sign and 2-bit index of a piece -> the piece word: byte c = j2(c) | s(4+(c+3)%4) << 3 | j2(4+c) << 4 |
    s(c) << 7 (bits 2 and 6 free)."""
    nw = torch.zeros(Ps.shape[:-1], dtype=torch.int64, device=Ps.device)
    for c in range(4):
        byte = Pj[..., c] | (Ps[..., 4 + (c + 3) % 4] << 3) | (Pj[..., 4 + c] << 4) | (Ps[..., c] << 7)
        nw |= byte << (8 * c)
    return nw


def c11_compress(w, c_list=C11_C_LIST):
    """BF16 W [N, K] -> (planes, info); planes = (WL, WN, WE, TAB) or None (info['why'])."""
    N, K = w.shape
    if w.dtype != torch.bfloat16 or N % 16 or K % 64 or K > 8192 or N == 0:
        return None, {"why": f"shape {tuple(w.shape)} / dtype {w.dtype} not supported"}
    dev = w.device
    bits = w.contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
    E = (bits >> 7) & 0xFF
    if bool((E == 0xFF).any()):
        return None, {"why": "non-finite weights"}
    s = bits >> 15
    m = bits & 0x7F
    nbk, G = N // 16, K // 64
    blk = torch.arange(N, device=dev).div(16, rounding_mode="floor")[:, None]
    hist = torch.bincount((blk * 256 + E).reshape(-1), minlength=nbk * 256).reshape(nbk, 256)
    hist[:, 0] = 0                                             # zeros and subnormals never sit in a window
    cs = torch.cat([torch.zeros(nbk, 1, dtype=hist.dtype, device=dev), hist.cumsum(1)], 1)
    win = cs[:, 8:] - cs[:, :-8]                               # win[h] = weights with E in [h, h + 7], h = 0..248
    Emax = torch.where(E > 0, E, torch.zeros_like(E)).reshape(nbk, 16 * K).max(1).values
    h = torch.arange(win.shape[1], device=dev)[None, :]
    # scaled exponent E' = E + 120 - E0 <= 132 for every weight (|w'| < 2^6: the FP32 sums keep the unscaled range
    # within a factor 2^(120 - E0) on x); E0 >= 1; the scale 2^(E0 - 120) is then a normal FP32.
    ok_h = (h >= 1) & (h <= 247) & (h >= Emax[:, None] - 12)
    win = torch.where(ok_h, win, torch.full_like(win, -1))
    E0 = win.argmax(1)
    if not bool((win.gather(1, E0[:, None]) >= 0).all()):
        return None, {"why": "no window keeps the block's largest exponent within range"}
    shift = (120 - E0).repeat_interleave(16)[:, None]          # [N, 1]
    Es = torch.where(E > 0, E + shift, torch.zeros_like(E))
    inw = (E > 0) & (Es >= 120) & (Es <= 127)
    j2 = torch.where(inw, (Es >> 1) - 60, torch.zeros_like(Es))
    Lb = torch.where(E > 0, ((Es & 1) << 7) | m, m)            # the scaled weight's low byte (zero: 0)
    esc = ~inw
    patchable = esc & (((E > 0) & ((Es >> 1) >= C11_BASE + 1) & ((Es >> 1) <= C11_BASE + 30)) | ((E == 0) & (m == 0)))
    code = torch.where(E == 0, torch.full_like(E, 31), (Es >> 1) - C11_BASE)
    del bits, E
    # packed coordinates of every escape: (block, k16, lane, v); group = k16 // 4, piece = k16 % 4
    Pesc = c11_pack_idx(esc)
    ep = Pesc.nonzero()                                        # [nesc, 4], sorted by block, k16, lane, v
    del Pesc
    Ppat = c11_pack_idx(patchable)[ep[:, 0], ep[:, 1], ep[:, 2], ep[:, 3]]
    Pcode = c11_pack_idx(code)[ep[:, 0], ep[:, 1], ep[:, 2], ep[:, 3]]
    Psg = c11_pack_idx(s)[ep[:, 0], ep[:, 1], ep[:, 2], ep[:, 3]]
    eb, ek16, elane, ev = ep[:, 0], ep[:, 1], ep[:, 2], ep[:, 3]
    egrp = ek16 // 4
    wd = 2 * (ek16 % 4) + (ev >> 2)                            # high-byte word 0..7 of the lane
    off = ((wd >> 2) * 32 + elane) * 16 + (wd & 3) * 4 + (ev & 3)
    entry = (off << 6) | (Psg << 5) | Pcode
    # the original (row, col) of each escape, for the FP32 table
    erow = eb * 16 + torch.where((ev % 4) >= 2, 8, 0) + elane // 4
    ecol = egrp * 64 + 16 * (elane % 4) + 4 * (ek16 % 4) + (ev & 1) + 2 * (ev >> 2)
    # slot rank of each patchable escape within its group (escapes come sorted by block then group)
    gid = eb * G + egrp
    pat_gid = torch.where(Ppat, gid, torch.full_like(gid, -1))
    npat = torch.bincount(gid[Ppat], minlength=nbk * G)        # patchable escapes per group
    first = torch.cumsum(npat, 0) - npat
    rank = torch.cumsum(Ppat.to(torch.int64), 0) - 1 - first[gid].clamp(min=0)
    rank = torch.where(Ppat, rank, torch.full_like(rank, 1 << 30))
    del pat_gid
    a64 = w.double()
    best = None
    for C in c_list:
        slot = Ppat & (rank < C)
        tsel = ~slot
        n_t = int(tsel.sum())
        rows, cols = erow[tsel], ecol[tsel]
        # decoded value of a table escape: high byte (s << 7) | 0x3C (j2 = 0), its low byte; target = w * 2^shift
        dbits = (s[rows, cols] << 15) | (0x3C << 8) | Lb[rows, cols]
        d16 = torch.where(dbits >= 2 ** 15, dbits - 2 ** 16, dbits).to(torch.int16).view(torch.bfloat16).double()
        ae = a64[rows, cols] * _c11_pow2(shift[rows, 0])
        dd = ae - d16
        bb = dd - ae
        err = (ae - (dd - bb)) + (-d16 - bb)
        d32 = dd.float()
        one = (err == 0) & (d32.double() == dd) & torch.isfinite(dd)
        two = ~one
        if not bool((ae[two].float().double() == ae[two]).all()):
            continue
        e_rows = torch.cat([rows[one], rows[two], rows[two]])
        e_cols = torch.cat([cols[one], cols[two], cols[two]])
        e_kind = torch.cat([torch.zeros_like(rows[one]), torch.ones_like(rows[two]), torch.full_like(rows[two], 2)])
        e_val = torch.cat([d32[one], (-d16[two]).float(), ae[two].float()])
        e_blk = e_rows.div(16, rounding_mode="floor")
        counts = torch.bincount(e_blk, minlength=nbk)
        cmax = int(counts.max()) if e_rows.numel() else 0
        if cmax > C11_CAP:
            continue
        TW = (8 + 2 * max(cmax, 1) + 3) // 4 * 4
        nbytes = N * K * 11 // 8 + nbk * G * 2 * C + nbk * TW * 4
        if best is None or nbytes < best[0]:
            best = (nbytes, C, TW, slot, e_rows, e_cols, e_kind, e_val, counts, int(two.sum()), n_t)
    if best is None:
        return None, {"why": f"escape table over {C11_CAP} entries in a block for every C in {c_list}"}
    nbytes, C, TW, slot, e_rows, e_cols, e_kind, e_val, counts, nsplit, n_t = best
    # WE: per group C entries (0 = empty)
    WE = torch.zeros(nbk * G, C, dtype=torch.int64, device=dev)
    WE[gid[slot], rank[slot]] = entry[slot]
    WE = torch.where(WE >= 2 ** 15, WE - 2 ** 16, WE).to(torch.int16).reshape(nbk, G, C).contiguous()
    # TAB: count, scale bits, row offsets (bytes 8..27), E0, entries sorted by (row, kind, k)
    key = (e_rows * 4 + e_kind) * 8192 + e_cols
    order = torch.sort(key).indices
    e_rows, e_cols, e_val = e_rows[order], e_cols[order], e_val[order]
    e_blk = e_rows.div(16, rounding_mode="floor")
    start = torch.cumsum(counts, 0) - counts
    pos = torch.arange(e_rows.numel(), device=dev) - start[e_blk]
    TAB = torch.zeros(nbk, TW, dtype=torch.int32, device=dev)
    TAB[e_blk, 8 + 2 * pos] = ((e_rows % 16) * 8192 + e_cols).to(torch.int32)
    TAB[e_blk, 9 + 2 * pos] = e_val.view(torch.int32)
    TAB[:, 0] = counts.to(torch.int32)
    TAB[:, 1] = ((127 + E0 - 120) << 23).to(torch.int32)      # FP32 bits of 2^(E0 - 120)
    rc = torch.bincount(e_rows, minlength=N).reshape(nbk, 16)
    offs = torch.zeros(nbk, 20, dtype=torch.uint8, device=dev)
    offs[:, 1:17] = rc.cumsum(1).to(torch.uint8)
    TAB[:, 2:7] = offs.view(torch.int32)
    TAB[:, 7] = E0.to(torch.int32)
    # WL, WN
    PL = c11_pack_idx(Lb)
    Lw0 = PL[..., 0] | (PL[..., 1] << 8) | (PL[..., 2] << 16) | (PL[..., 3] << 24)
    Lw1 = PL[..., 4] | (PL[..., 5] << 8) | (PL[..., 6] << 16) | (PL[..., 7] << 24)
    del PL
    Lw0, Lw1 = (_c11_i32(t).reshape(nbk, G, 4, 32) for t in (Lw0, Lw1))
    L01 = torch.stack([Lw0[:, :, 0], Lw1[:, :, 0], Lw0[:, :, 1], Lw1[:, :, 1]], -1)
    L23 = torch.stack([Lw0[:, :, 2], Lw1[:, :, 2], Lw0[:, :, 3], Lw1[:, :, 3]], -1)
    WL = torch.stack([L01, L23], 2).contiguous()             # [nbk, G, 2, 32, 4]
    nw = _c11_nibble_word(c11_pack_idx(s), c11_pack_idx(j2)).reshape(nbk, G, 4, 32)
    p3 = nw[:, :, 3]
    N0 = nw[:, :, 0] | ((p3 << 2) & 0x44444444)
    N1 = nw[:, :, 1] | ((p3 << 1) & 0x44444444)
    N2 = nw[:, :, 2] | ((p3 >> 1) & 0x44444444)
    WN = _c11_i32(torch.stack([N0, N1, N2], 2)).contiguous()  # [nbk, G, 3, 32]
    nesc = int(esc.sum())
    info = {"C": C, "TW": TW, "escapes": nesc, "fraction": nesc / (N * K), "patched": int(slot.sum()),
            "table": int(e_rows.numel()), "split": nsplit, "table_max_block": int(counts.max()) if nbk else 0,
            "E0_min": int(E0.min()), "E0_max": int(E0.max()), "bytes": nbytes,
            "bits_per_weight": 8.0 * nbytes / (N * K)}
    return (WL, WN, WE, TAB), info


def c11_hwords_ref(WN):
    """The kernel's high-byte words h0..h7 per lane and group: int64 [nbk, G, 32, 8] (before patches)."""
    u = WN.to(torch.int64) & 0xFFFFFFFF
    n0, n1, n2 = u[:, :, 0], u[:, :, 1], u[:, :, 2]

    def sel(a, b, mk):
        return (a & mk) | (b & (~mk & 0xFFFFFFFF))

    p3 = sel(sel(n0 >> 2, n1 >> 1, 0x11111111), (n2 << 1) & 0xFFFFFFFF, 0x77777777)
    out = []
    for n in (n0, n1, n2, p3):
        r = ((n >> 4) | (n << 28)) & 0xFFFFFFFF
        out += [(n & 0x83838383) | 0x3C3C3C3C, (r & 0x83838383) | 0x3C3C3C3C]
    return torch.stack(out, -1)


def c11_decode_ref(WL, WN, WE):
    """The kernel's decoder in torch: int16 bits of the decoded (scaled) weights, [N/16, K/16, 32, 8], patches
    applied (table escapes not)."""
    nbk, G = WL.shape[0], WL.shape[1]
    H = c11_hwords_ref(WN)                                     # [nbk, G, 32, 8]
    Hb = torch.stack([(H >> (8 * b)) & 0xFF for b in range(4)], -1)   # [nbk, G, 32, 8, 4]
    buf = Hb.reshape(nbk, G, 32, 2, 4, 4).permute(0, 1, 3, 2, 4, 5).reshape(nbk * G, 1024).clone()
    e = WE.to(torch.int64).reshape(nbk * G, -1) & 0xFFFF
    gi, ci = (e != 0).nonzero(as_tuple=True)
    ev = e[gi, ci]
    code = ev & 31
    val = ((ev >> 5) & 1) << 7 | torch.where(code == 31, torch.zeros_like(code), code + C11_BASE)
    buf[gi, ev >> 6] = val
    Hb2 = buf.reshape(nbk, G, 2, 32, 4, 4).permute(0, 1, 3, 2, 4, 5).reshape(nbk, G, 32, 8, 4)
    H2 = Hb2[..., 0] | (Hb2[..., 1] << 8) | (Hb2[..., 2] << 16) | (Hb2[..., 3] << 24)
    L = WL.to(torch.int64) & 0xFFFFFFFF                        # [nbk, G, 2, 32, 4]
    pieces = []
    for j in range(4):
        l0, l1 = L[:, :, j // 2, :, 2 * (j % 2)], L[:, :, j // 2, :, 2 * (j % 2) + 1]
        hlo, hhi = H2[..., 2 * j], H2[..., 2 * j + 1]
        vals = [(((hh >> (8 * c)) & 0xFF) << 8) | ((ll >> (8 * c)) & 0xFF) for hh, ll in ((hlo, l0), (hhi, l1))
                for c in range(4)]
        pieces.append(torch.stack(vals, -1))                   # [nbk, G, 32, 8]
    v = torch.stack(pieces, 2).reshape(nbk, G * 4, 32, 8)
    return torch.where(v >= 2 ** 15, v - 2 ** 16, v).to(torch.int16)


def c11_entries(TAB):
    """A table's FP32 entries as (block, row in block, k, value), in table order."""
    cnt = TAB[:, 0].to(torch.int64)
    ncap = (TAB.shape[1] - 8) // 2
    ent = torch.arange(ncap, device=TAB.device)[None, :] < cnt[:, None]
    bi, ei = ent.nonzero(as_tuple=True)
    code = TAB[bi, 8 + 2 * ei].to(torch.int64)
    val = TAB[bi, 9 + 2 * ei].contiguous().view(torch.float32)
    return bi, code >> 13, code & 8191, val


def c11_verify(w, planes):
    """Rebuild W from the planes (reference decoder, patches, then each row's table entries in table order, in FP64,
    then the block scale); True when every weight equals its original value. Also checks the row offsets."""
    WL, WN, WE, TAB = planes
    N, K = w.shape
    nbk = N // 16
    d = c11_unpack(c11_decode_ref(WL, WN, WE), N, K).view(torch.bfloat16).double()
    bi, r16, k, val = c11_entries(TAB)
    rows = bi * 16 + r16
    off = TAB[:, 2:7].contiguous().view(torch.uint8)[:, :17].to(torch.int64)
    cnt = TAB[:, 0].to(torch.int64)
    if not bool((off[:, 16] == cnt).all()) or not bool((off[:, 0] == 0).all()):
        return False
    pos = torch.arange(bi.numel(), device=w.device) - (torch.cumsum(cnt, 0) - cnt)[bi]
    if not bool(((off[bi, r16] <= pos) & (pos < off[bi, r16 + 1])).all()):
        return False
    flat = rows * K + k
    srt = torch.sort(flat, stable=True)
    dup = torch.zeros_like(flat, dtype=torch.bool)
    dup[1:] = srt.values[1:] == srt.values[:-1]
    second = torch.empty_like(dup)
    second[srt.indices] = dup
    d = d.reshape(-1)
    for sel in (~second, second):
        d = d.index_put_((flat[sel],), val.double()[sel], accumulate=True)
    d = d.reshape(N, K)
    sc = TAB[:, 1].view(torch.float32).double()
    rec = d * sc.repeat_interleave(16)[:, None]
    return bool((rec == w.double()).all())


# ---- compress lab, round 3: the BF16 layers at 1-8 tokens on 11-bit lossless weights (lab/notebook/compress.md) ----
# The format (c11fmt, above): per 16-row block an 8-exponent window at any exponent E0 (the block is scaled by
# 2^(120 - E0)); per weight 11 bits (the scaled low byte, sign, 2-bit index of E >> 1); per 16 x 64 group C 16-bit
# patches that rewrite the decoded high byte of an escape (exponent outside the window, zeros); an FP32 table a block
# for the rest. c11proj_k is compress's round-2 cproj_k (one 16-row block a CTA, S warps on stretches of k, two batches
# of UG groups in flight, sums added in shared memory) reading 2 uint4 + 3 words + one 16-bit patch slot a lane per
# group: each lane builds its 8 high-byte words (17 integer ops), writes them to its warp's 1 KB buffer, the lanes
# holding a patch overwrite one byte each, and every lane reads its words back and pairs them with the low bytes (16
# PRMT) into mma.sync's A registers. The epilogue is cproj_k's (table entries in table order, then the block's scale).
# prepare() checks every layer bit for bit (reference decode + patches + table = W in FP64; GPU decoder = reference
# decoder) and leaves a layer that fails on r14's 12-bit path.

C11_CPP = ("torch::Tensor c11proj(torch::Tensor x, torch::Tensor wl, torch::Tensor wn, torch::Tensor we,"
           " torch::Tensor tab, int64_t n, int64_t ug, int64_t s, int64_t minb, int64_t seq);\n"
           "torch::Tensor c11dec(torch::Tensor wl, torch::Tensor wn, torch::Tensor we);\n"
           "int64_t c11init();\n"
           "torch::Tensor c11decx(torch::Tensor wl, torch::Tensor wn, torch::Tensor we);")

C11_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace okc_compress_c11_v8 {

constexpr int CAP = 60;              // FP32 table entries a block (c11fmt.C11_CAP)
constexpr int TWMAX = 128;           // int32 words of a block's table at most

__device__ __forceinline__ void mma16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
    return r;
}

__device__ __forceinline__ uint32_t bsel(uint32_t a, uint32_t b, uint32_t m) { return (a & m) | (b & ~m); }

// The W-stream loads as volatile asm, so that each is issued where the code places it (a prefetch one or two batches
// ahead must not be sunk next to its use).
__device__ __forceinline__ uint32_t ldcs_u16(const unsigned short* p) {
    unsigned short v;
    asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return (uint32_t)v;
}
__device__ __forceinline__ uint32_t ldcs_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ uint4 ldcs_v4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

// The high bytes of a lane's 32 weights of a group: h[2j] / h[2j+1] = piece j's weights 0-3 / 4-7, each byte
// (s << 7) | 0x3C | j2. Pieces 0-2 come from words n0-n2 (the 12-bit nibble layout without the nibbles' bit 2);
// piece 3's fields sit in those free bits: field bit 0 in n0, bit 1 in n1, bit 3 (the sign) in n2 (c11_hwords_ref).
__device__ __forceinline__ void hwords(uint32_t n0, uint32_t n1, uint32_t n2, uint32_t (&h)[8]) {
    const uint32_t p3 = bsel(bsel(n0 >> 2, n1 >> 1, 0x11111111u), n2 << 1, 0x77777777u);
    h[0] = (n0 & 0x83838383u) | 0x3C3C3C3Cu;
    h[1] = (__funnelshift_r(n0, n0, 4) & 0x83838383u) | 0x3C3C3C3Cu;
    h[2] = (n1 & 0x83838383u) | 0x3C3C3C3Cu;
    h[3] = (__funnelshift_r(n1, n1, 4) & 0x83838383u) | 0x3C3C3C3Cu;
    h[4] = (n2 & 0x83838383u) | 0x3C3C3C3Cu;
    h[5] = (__funnelshift_r(n2, n2, 4) & 0x83838383u) | 0x3C3C3C3Cu;
    h[6] = (p3 & 0x83838383u) | 0x3C3C3C3Cu;
    h[7] = (__funnelshift_r(p3, p3, 4) & 0x83838383u) | 0x3C3C3C3Cu;
}

// A patch entry: byte offset in the warp's 1 KB buffer << 6 | sign << 5 | code; code 1..30 -> E' >> 1 = code + 0x2C,
// 31 -> zero; 0 = empty slot.
__device__ __forceinline__ uint32_t patch_val(uint32_t e) {
    const uint32_t code = e & 31u;
    return ((e & 0x20u) << 2) | (code == 31u ? 0u : code + 0x2Cu);
}

// SEQ 3: the byte to XOR into an escape's main-code high byte ((s << 7) | 0x3C, j2 = 0) to make it (s << 7) | E' >> 1
// (or the zero's (s << 7)); the sign never changes, so it is not needed.
__device__ __forceinline__ uint32_t patch_xor(uint32_t e) {
    const uint32_t code = e & 31u;
    return 0x3Cu ^ (code == 31u ? 0u : code + 0x2Cu);
}

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async4(void* smem, const void* gmem) {
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_all;\n" ::: "memory"); }

// A batch is UG groups; a group is 64 columns of the block's 16 rows: per lane 2 uint4 of low bytes (L01, L23),
// 3 sign/index words, one patch slot (lanes < C) and the lane's 16 values of x (two uint4), as in cproj_k.
template <int UG>
struct B11 {
    uint4 l[UG][2];
    uint32_t n[UG][3];
    uint32_t e[UG];
    uint4 b[UG][2];
};

template <int UG>
__device__ __forceinline__ void cload11(B11<UG>& bt, const uint4* __restrict__ lp, const uint32_t* __restrict__ np,
                                        const unsigned short* __restrict__ ep, bool ein, int C,
                                        const __nv_bfloat16* __restrict__ xr0, bool xin, int grp) {
#pragma unroll
    for (int gg = 0; gg < UG; ++gg) {
        bt.l[gg][0] = ldcs_v4(lp + ((grp + gg) * 2 + 0) * 32);
        bt.l[gg][1] = ldcs_v4(lp + ((grp + gg) * 2 + 1) * 32);
#pragma unroll
        for (int c = 0; c < 3; ++c) bt.n[gg][c] = ldcs_u32(np + ((grp + gg) * 3 + c) * 32);
        bt.e[gg] = ein ? ldcs_u16(ep + (grp + gg) * C) : 0u;
        if (xin) {
            const uint4* xr = reinterpret_cast<const uint4*>(xr0 + (grp + gg) * 64);
            bt.b[gg][0] = __ldg(xr);
            bt.b[gg][1] = __ldg(xr + 1);
        } else {
            bt.b[gg][0] = make_uint4(0u, 0u, 0u, 0u);
            bt.b[gg][1] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

// One group's A registers from its low bytes and its (patched) high-byte words, multiplied into d.
__device__ __forceinline__ void mma_group(float (&d)[4], const uint4& L01, const uint4& L23, const uint4& H0,
                                          const uint4& H1, const uint4& B0, const uint4& B1) {
    mma16816(d, prmt(L01.x, H0.x, 0x5140u), prmt(L01.x, H0.x, 0x7362u), prmt(L01.y, H0.y, 0x5140u),
             prmt(L01.y, H0.y, 0x7362u), B0.x, B0.y);
    mma16816(d, prmt(L01.z, H0.z, 0x5140u), prmt(L01.z, H0.z, 0x7362u), prmt(L01.w, H0.w, 0x5140u),
             prmt(L01.w, H0.w, 0x7362u), B0.z, B0.w);
    mma16816(d, prmt(L23.x, H1.x, 0x5140u), prmt(L23.x, H1.x, 0x7362u), prmt(L23.y, H1.y, 0x5140u),
             prmt(L23.y, H1.y, 0x7362u), B1.x, B1.y);
    mma16816(d, prmt(L23.z, H1.z, 0x5140u), prmt(L23.z, H1.z, 0x7362u), prmt(L23.w, H1.w, 0x5140u),
             prmt(L23.w, H1.w, 0x7362u), B1.z, B1.w);
}

__device__ __forceinline__ void put_hwords(uint4* hb, uint32_t n0, uint32_t n1, uint32_t n2, int lane) {
    uint32_t h[8];
    hwords(n0, n1, n2, h);
    hb[lane] = make_uint4(h[0], h[1], h[2], h[3]);
    hb[32 + lane] = make_uint4(h[4], h[5], h[6], h[7]);
}

// Decode a batch through the warp's buffers (hb[gg] = 64 uint4: words h0-h3 of lane l at [l], h4-h7 at [32 + l]),
// patch, read back, pair with the low bytes and multiply. A lane writes only its own two slots, so the next batch's
// writes cannot race this batch's reads; patches land between two __syncwarp. SEQ 0: all UG groups of the batch per
// round trip; SEQ 1: one group at a time (fewer live registers, twice the __syncwarp).
template <int UG, int SEQ>
__device__ __forceinline__ void cmma11(float (&d)[4], const B11<UG>& bt, uint4 (*hb)[64], int lane) {
    if constexpr (SEQ == 3) {
        // XOR deltas: the buffers stay zero but for the patched bytes; the lanes holding a patch write its delta, every
        // lane reads its 32 bytes of deltas and XORs them into the high-byte words it built in registers, then the
        // patch lanes clear their byte again. The high-byte words never go through shared memory.
#pragma unroll
        for (int gg = 0; gg < UG; ++gg) {
            const uint32_t e = bt.e[gg];
            unsigned char* hbytes = reinterpret_cast<unsigned char*>(hb[gg]);
            if (e) hbytes[e >> 6] = (unsigned char)patch_xor(e);
            uint32_t h[8];
            hwords(bt.n[gg][0], bt.n[gg][1], bt.n[gg][2], h);
            __syncwarp();
            const uint4 D0 = hb[gg][lane], D1 = hb[gg][32 + lane];
            __syncwarp();
            if (e) hbytes[e >> 6] = 0;
            if constexpr (UG == 1) __syncwarp();          // one buffer: the next group's patch must follow this clear
            mma_group(d, bt.l[gg][0], bt.l[gg][1], make_uint4(h[0] ^ D0.x, h[1] ^ D0.y, h[2] ^ D0.z, h[3] ^ D0.w),
                      make_uint4(h[4] ^ D1.x, h[5] ^ D1.y, h[6] ^ D1.z, h[7] ^ D1.w), bt.b[gg][0], bt.b[gg][1]);
        }
    } else if constexpr (SEQ == 1) {
#pragma unroll
        for (int gg = 0; gg < UG; ++gg) {
            put_hwords(hb[gg], bt.n[gg][0], bt.n[gg][1], bt.n[gg][2], lane);
            __syncwarp();
            const uint32_t e = bt.e[gg];
            if (e) reinterpret_cast<unsigned char*>(hb[gg])[e >> 6] = (unsigned char)patch_val(e);
            __syncwarp();
            mma_group(d, bt.l[gg][0], bt.l[gg][1], hb[gg][lane], hb[gg][32 + lane], bt.b[gg][0], bt.b[gg][1]);
        }
    } else {
#pragma unroll
        for (int gg = 0; gg < UG; ++gg) put_hwords(hb[gg], bt.n[gg][0], bt.n[gg][1], bt.n[gg][2], lane);
        __syncwarp();
#pragma unroll
        for (int gg = 0; gg < UG; ++gg) {
            const uint32_t e = bt.e[gg];
            if (e) reinterpret_cast<unsigned char*>(hb[gg])[e >> 6] = (unsigned char)patch_val(e);
        }
        __syncwarp();
#pragma unroll
        for (int gg = 0; gg < UG; ++gg)
            mma_group(d, bt.l[gg][0], bt.l[gg][1], hb[gg][lane], hb[gg][32 + lane], bt.b[gg][0], bt.b[gg][1]);
    }
}

// SEQ 2 (pipelined): a batch's sign/index words and patch slots (P) are loaded one batch ahead of its low bytes and
// x (M), and its high-byte words are prepared in shared memory (written, patched) one batch before they are read, so
// the st.shared -> __syncwarp -> st.shared.u8 -> __syncwarp -> ld.shared chain of a batch overlaps the previous
// batch's mma.sync instead of sitting in front of its own. Two buffer sets a warp.
template <int UG>
struct P11 {
    uint32_t n[UG][3];
    uint32_t e[UG];
};
template <int UG>
struct M11 {
    uint4 l[UG][2];
    uint4 b[UG][2];
};

template <int UG>
__device__ __forceinline__ void loadP(P11<UG>& p, const uint32_t* __restrict__ np, const unsigned short* __restrict__ ep,
                                      bool ein, int C, int grp) {
#pragma unroll
    for (int gg = 0; gg < UG; ++gg) {
#pragma unroll
        for (int c = 0; c < 3; ++c) p.n[gg][c] = ldcs_u32(np + ((grp + gg) * 3 + c) * 32);
        p.e[gg] = ein ? ldcs_u16(ep + (grp + gg) * C) : 0u;
    }
}

template <int UG>
__device__ __forceinline__ void loadM(M11<UG>& mm, const uint4* __restrict__ lp, const __nv_bfloat16* __restrict__ xr0,
                                      bool xin, int grp) {
#pragma unroll
    for (int gg = 0; gg < UG; ++gg) {
        mm.l[gg][0] = ldcs_v4(lp + ((grp + gg) * 2 + 0) * 32);
        mm.l[gg][1] = ldcs_v4(lp + ((grp + gg) * 2 + 1) * 32);
        if (xin) {
            const uint4* xr = reinterpret_cast<const uint4*>(xr0 + (grp + gg) * 64);
            mm.b[gg][0] = __ldg(xr);
            mm.b[gg][1] = __ldg(xr + 1);
        } else {
            mm.b[gg][0] = make_uint4(0u, 0u, 0u, 0u);
            mm.b[gg][1] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

template <int UG>
__device__ __forceinline__ void prep11(uint4 (*hb)[64], const P11<UG>& p, int lane) {
#pragma unroll
    for (int gg = 0; gg < UG; ++gg) put_hwords(hb[gg], p.n[gg][0], p.n[gg][1], p.n[gg][2], lane);
    __syncwarp();
#pragma unroll
    for (int gg = 0; gg < UG; ++gg) {
        const uint32_t e = p.e[gg];
        if (e) reinterpret_cast<unsigned char*>(hb[gg])[e >> 6] = (unsigned char)patch_val(e);
    }
    __syncwarp();
}

template <int UG>
__device__ __forceinline__ void mmaS11(float (&d)[4], uint4 (*hb)[64], const M11<UG>& mm, int lane) {
#pragma unroll
    for (int gg = 0; gg < UG; ++gg)
        mma_group(d, mm.l[gg][0], mm.l[gg][1], hb[gg][lane], hb[gg][32 + lane], mm.b[gg][0], mm.b[gg][1]);
}

// Warp 0, once its first batch is in: the block's table has landed, so start the copies of x[t][k] (the aligned
// pair holding it) for every table entry and token (compress's round-2 esc_issue).
__device__ __forceinline__ void esc_issue11(const int* tab, uint32_t (*xs)[8], const __nv_bfloat16* __restrict__ x,
                                            int M, int K, int lane) {
    cp_async_wait_all();
    __syncwarp();
    const int cnt = tab[0];
    for (int i = lane; i < cnt; i += 32) {
        const __nv_bfloat16* xp = x + (tab[8 + 2 * i] & 8190);
        for (int t = 0; t < M; ++t) cp_async4(&xs[i][t], xp + (size_t)t * K);
    }
}

template <int UG, int S, int MINB, int SEQ>
__global__ void __launch_bounds__(S * 32, MINB) c11proj_k(const uint4* __restrict__ wl, const uint32_t* __restrict__ wn,
                                                   const unsigned short* __restrict__ we, const int* __restrict__ tabg,
                                                   const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
                                                   int M, int N, int K, int C, int TWg) {
    __shared__ float red[S][4][32];
    __shared__ __align__(16) int tab[TWMAX];
    __shared__ uint32_t xs[CAP][8];
    constexpr int NBS = (SEQ == 2) ? 2 : 1;
    __shared__ __align__(16) uint4 hbuf[S][NBS][UG][64];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, q = lane & 3;
    const int KG = K / 64;
    const int g0 = warp * KG / S, g1 = (warp + 1) * KG / S;
    const uint4* lp = wl + (size_t)blockIdx.x * KG * 64 + lane;
    const uint32_t* np = wn + (size_t)blockIdx.x * KG * 96 + lane;
    const unsigned short* ep = we + (size_t)blockIdx.x * KG * C + lane;
    const bool ein = lane < C;
    const bool xin = g < M;
    const __nv_bfloat16* xr0 = x + (size_t)(xin ? g : 0) * K + 16 * q;
    if (warp == 0 && lane * 4 < TWg) cp_async16(&tab[lane * 4], tabg + (size_t)blockIdx.x * TWg + lane * 4);
    bool pend = warp == 0;
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint4 (*hb)[64] = hbuf[warp][0];
    if constexpr (SEQ == 3) {
#pragma unroll
        for (int gg = 0; gg < UG; ++gg) {
            hb[gg][lane] = make_uint4(0u, 0u, 0u, 0u);
            hb[gg][32 + lane] = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncwarp();
    }
    int grp = g0;
    const int nfull = (g1 - g0) / UG;
    if constexpr (SEQ == 2) {
        if (nfull >= 2 && nfull % 2 == 0 && nfull * UG == g1 - g0) {
            uint4 (*hb1)[64] = hbuf[warp][1];
            P11<UG> pa, pb;
            M11<UG> ma, mb;
            loadP(pa, np, ep, ein, C, g0);
            loadM(ma, lp, xr0, xin, g0);
            loadP(pb, np, ep, ein, C, g0 + UG);
            loadM(mb, lp, xr0, xin, g0 + UG);
            prep11<UG>(hb, pa, lane);                                  // batch 0
            if (nfull > 2) loadP(pa, np, ep, ein, C, g0 + 2 * UG);     // P of batch 2
            for (int i = 0; i < nfull; i += 2) {
                const int gi = g0 + i * UG;
                prep11<UG>(hb1, pb, lane);                             // batch i + 1 (its P landed a batch ago)
                if (pend) { esc_issue11(tab, xs, x, M, K, lane); pend = false; }
                mmaS11<UG>(d, hb, ma, lane);                           // batch i, prepared a batch ago
                if (i + 2 < nfull) loadM(ma, lp, xr0, xin, gi + 2 * UG);
                if (i + 3 < nfull) loadP(pb, np, ep, ein, C, gi + 3 * UG);
                if (i + 2 < nfull) prep11<UG>(hb, pa, lane);           // batch i + 2
                mmaS11<UG>(d, hb1, mb, lane);                          // batch i + 1
                if (i + 3 < nfull) loadM(mb, lp, xr0, xin, gi + 3 * UG);
                if (i + 4 < nfull) loadP(pa, np, ep, ein, C, gi + 4 * UG);
            }
            grp = g1;
        }
    }
    B11<UG> b0, b1;
    const int nrest = (g1 - grp) / UG;
    if (nrest > 0) cload11(b0, lp, np, ep, ein, C, xr0, xin, grp);
    int i = 0;
    for (; i + 2 <= nrest; i += 2) {
        cload11(b1, lp, np, ep, ein, C, xr0, xin, grp + UG);     // the next batch is on the way ...
        cmma11<UG, (SEQ == 2 ? 1 : SEQ)>(d, b0, hb, lane);      // ... while this one is decoded and multiplied
        if (pend) { esc_issue11(tab, xs, x, M, K, lane); pend = false; }
        if (i + 2 < nrest) cload11(b0, lp, np, ep, ein, C, xr0, xin, grp + 2 * UG);
        cmma11<UG, (SEQ == 2 ? 1 : SEQ)>(d, b1, hb, lane);
        grp += 2 * UG;
    }
    if (i < nrest) { cmma11<UG, (SEQ == 2 ? 1 : SEQ)>(d, b0, hb, lane); grp += UG; }
    for (; grp < g1; ++grp) {
        B11<1> bs;
        cload11(bs, lp, np, ep, ein, C, xr0, xin, grp);
        cmma11<1, (SEQ == 2 ? 1 : SEQ)>(d, bs, hb, lane);
    }
    if (pend) esc_issue11(tab, xs, x, M, K, lane);
#pragma unroll
    for (int c = 0; c < 4; ++c) red[warp][c][lane] = d[c];
    if (warp == 0) cp_async_wait_all();
    __syncthreads();
    const unsigned char* off = reinterpret_cast<const unsigned char*>(tab + 2);
    const float scale = __int_as_float(tab[1]);
    for (int c = warp; c < 4; c += S) {                    // d[c]: row g (+8 if c & 2), token 2q (+1 if c & 1)
        float t = 0.0f;
#pragma unroll
        for (int w2 = 0; w2 < S; ++w2) t += red[w2][c][lane];
        const int row = g + ((c & 2) ? 8 : 0);
        const int m = 2 * q + (c & 1);
        if (m < M) {
            const int e1 = off[row + 1];
            for (int e = off[row]; e < e1; ++e) {
                const int code = tab[8 + 2 * e];
                const uint32_t xv = xs[e][m];
                const float xf = __uint_as_float((code & 1) ? (xv & 0xffff0000u) : (xv << 16));
                t = fmaf(xf, __int_as_float(tab[9 + 2 * e]), t);
            }
            out[(size_t)m * N + (size_t)blockIdx.x * 16 + row] = __float2bfloat16(t * scale);
        }
    }
}

template <int UG, int S, int MINB, int SEQ>
void launch(const torch::Tensor& wl, const torch::Tensor& wn, const torch::Tensor& we, const torch::Tensor& tab,
            const torch::Tensor& x, torch::Tensor& out, int M, int N, int K, int C, int TWg) {
    c11proj_k<UG, S, MINB, SEQ><<<N / 16, S * 32, 0, at::cuda::getCurrentCUDAStream()>>>(
        (const uint4*)wl.data_ptr(), (const uint32_t*)wn.data_ptr(), (const unsigned short*)we.data_ptr(),
        tab.data_ptr<int>(), (const __nv_bfloat16*)x.data_ptr(), (__nv_bfloat16*)out.data_ptr(), M, N, K, C, TWg);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// The decoder alone, for prepare()'s check: one warp a group, the kernel's own device code, every lane's 4 pieces
// written in r10's packed order ([nbk, G * 4, 32, 8] int16).
__global__ void c11dec_k(const uint4* __restrict__ wl, const uint32_t* __restrict__ wn,
                         const unsigned short* __restrict__ we, uint4* __restrict__ outp, long long NG, int C) {
    __shared__ __align__(16) uint4 hb[8][64];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const long long bg = (long long)blockIdx.x * 8 + warp;
    if (bg >= NG) return;                                 // whole warps only
    uint32_t h[8];
    hwords(wn[(bg * 3 + 0) * 32 + lane], wn[(bg * 3 + 1) * 32 + lane], wn[(bg * 3 + 2) * 32 + lane], h);
    hb[warp][lane] = make_uint4(h[0], h[1], h[2], h[3]);
    hb[warp][32 + lane] = make_uint4(h[4], h[5], h[6], h[7]);
    __syncwarp();
    const uint32_t e = lane < C ? (uint32_t)we[bg * C + lane] : 0u;
    if (e) reinterpret_cast<unsigned char*>(hb[warp])[e >> 6] = (unsigned char)patch_val(e);
    __syncwarp();
    const uint4 H0 = hb[warp][lane], H1 = hb[warp][32 + lane];
    const uint4 L01 = wl[(bg * 2 + 0) * 32 + lane], L23 = wl[(bg * 2 + 1) * 32 + lane];
    outp[(bg * 4 + 0) * 32 + lane] = make_uint4(prmt(L01.x, H0.x, 0x5140u), prmt(L01.x, H0.x, 0x7362u),
                                                prmt(L01.y, H0.y, 0x5140u), prmt(L01.y, H0.y, 0x7362u));
    outp[(bg * 4 + 1) * 32 + lane] = make_uint4(prmt(L01.z, H0.z, 0x5140u), prmt(L01.z, H0.z, 0x7362u),
                                                prmt(L01.w, H0.w, 0x5140u), prmt(L01.w, H0.w, 0x7362u));
    outp[(bg * 4 + 2) * 32 + lane] = make_uint4(prmt(L23.x, H1.x, 0x5140u), prmt(L23.x, H1.x, 0x7362u),
                                                prmt(L23.y, H1.y, 0x5140u), prmt(L23.y, H1.y, 0x7362u));
    outp[(bg * 4 + 3) * 32 + lane] = make_uint4(prmt(L23.z, H1.z, 0x5140u), prmt(L23.z, H1.z, 0x7362u),
                                                prmt(L23.w, H1.w, 0x5140u), prmt(L23.w, H1.w, 0x7362u));
}

// SEQ 3's decode alone (XOR deltas into the register-built high-byte words), for prepare()'s check.
__global__ void c11decx_k(const uint4* __restrict__ wl, const uint32_t* __restrict__ wn,
                          const unsigned short* __restrict__ we, uint4* __restrict__ outp, long long NG, int C) {
    __shared__ __align__(16) uint4 hb[8][64];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const long long bg = (long long)blockIdx.x * 8 + warp;
    if (bg >= NG) return;                                 // whole warps only
    hb[warp][lane] = make_uint4(0u, 0u, 0u, 0u);
    hb[warp][32 + lane] = make_uint4(0u, 0u, 0u, 0u);
    __syncwarp();
    const uint32_t e = lane < C ? (uint32_t)we[bg * C + lane] : 0u;
    if (e) reinterpret_cast<unsigned char*>(hb[warp])[e >> 6] = (unsigned char)patch_xor(e);
    uint32_t h[8];
    hwords(wn[(bg * 3 + 0) * 32 + lane], wn[(bg * 3 + 1) * 32 + lane], wn[(bg * 3 + 2) * 32 + lane], h);
    __syncwarp();
    const uint4 D0 = hb[warp][lane], D1 = hb[warp][32 + lane];
    const uint4 H0 = make_uint4(h[0] ^ D0.x, h[1] ^ D0.y, h[2] ^ D0.z, h[3] ^ D0.w);
    const uint4 H1 = make_uint4(h[4] ^ D1.x, h[5] ^ D1.y, h[6] ^ D1.z, h[7] ^ D1.w);
    const uint4 L01 = wl[(bg * 2 + 0) * 32 + lane], L23 = wl[(bg * 2 + 1) * 32 + lane];
    outp[(bg * 4 + 0) * 32 + lane] = make_uint4(prmt(L01.x, H0.x, 0x5140u), prmt(L01.x, H0.x, 0x7362u),
                                                prmt(L01.y, H0.y, 0x5140u), prmt(L01.y, H0.y, 0x7362u));
    outp[(bg * 4 + 1) * 32 + lane] = make_uint4(prmt(L01.z, H0.z, 0x5140u), prmt(L01.z, H0.z, 0x7362u),
                                                prmt(L01.w, H0.w, 0x5140u), prmt(L01.w, H0.w, 0x7362u));
    outp[(bg * 4 + 2) * 32 + lane] = make_uint4(prmt(L23.x, H1.x, 0x5140u), prmt(L23.x, H1.x, 0x7362u),
                                                prmt(L23.y, H1.y, 0x5140u), prmt(L23.y, H1.y, 0x7362u));
    outp[(bg * 4 + 3) * 32 + lane] = make_uint4(prmt(L23.z, H1.z, 0x5140u), prmt(L23.z, H1.z, 0x7362u),
                                                prmt(L23.w, H1.w, 0x5140u), prmt(L23.w, H1.w, 0x7362u));
}

}  // namespace okc_compress_c11_v8

torch::Tensor c11proj(torch::Tensor x, torch::Tensor wl, torch::Tensor wn, torch::Tensor we, torch::Tensor tab,
                      int64_t n, int64_t ug, int64_t s, int64_t minb, int64_t seq) {
    TORCH_CHECK(x.dim() == 2 && x.scalar_type() == torch::kBFloat16 && x.is_contiguous(), "c11proj: x must be [M, K] bf16");
    const int M = (int)x.size(0), K = (int)x.size(1), N = (int)n;
    TORCH_CHECK(wl.dim() == 5 && wl.size(2) == 2 && wl.size(3) == 32 && wl.size(4) == 4 && wl.is_contiguous() &&
                wn.dim() == 4 && wn.size(2) == 3 && wn.size(3) == 32 && wn.is_contiguous() &&
                we.dim() == 3 && we.is_contiguous() && tab.dim() == 2 && tab.is_contiguous(), "c11proj: planes");
    const int C = (int)we.size(2), TWg = (int)tab.size(1);
    TORCH_CHECK(M >= 1 && M <= 8 && K % 64 == 0 && K <= 8192 && N % 16 == 0 && wl.size(1) * 64 == K &&
                wl.size(0) * 16 >= N && wn.size(0) == wl.size(0) && wn.size(1) == wl.size(1) &&
                we.size(0) == wl.size(0) && we.size(1) == wl.size(1) && C >= 1 && C <= 32 &&
                tab.size(0) == wl.size(0) && TWg % 4 == 0 && TWg >= 8 && TWg <= okc_compress_c11_v8::TWMAX,
                "c11proj: unsupported shape");
    auto out = torch::empty({M, N}, x.options());
    const int key = (int)seq * 10000 + (int)minb * 1000 + (int)ug * 100 + (int)s;
    switch (key) {
#define C11K(u, ss, mb, sq) case sq * 10000 + mb * 1000 + u * 100 + ss: \
        okc_compress_c11_v8::launch<u, ss, mb, sq>(wl, wn, we, tab, x, out, M, N, K, C, TWg); break;
        C11K(2, 8, 2, 3)
#undef C11K
        default: TORCH_CHECK(false, "c11proj: no kernel for ug ", ug, " s ", s, " minb ", minb, " seq ", seq);
    }
    return out;
}

// The largest shared-memory carveout for every instantiation, so that two (or four) CTAs an SM fit their 20-40 KB of
// static shared memory; called once from prepare(), outside any graph capture.
int64_t c11init() {
#define C11K(u, ss, mb, sq) C10_CUDA_CHECK(cudaFuncSetAttribute(okc_compress_c11_v8::c11proj_k<u, ss, mb, sq>, \
        cudaFuncAttributePreferredSharedMemoryCarveout, (int)cudaSharedmemCarveoutMaxShared));
    C11K(2, 8, 2, 3)
#undef C11K
    return 0;
}

torch::Tensor c11decx(torch::Tensor wl, torch::Tensor wn, torch::Tensor we) {
    TORCH_CHECK(wl.dim() == 5 && wl.size(2) == 2 && wl.size(3) == 32 && wl.size(4) == 4 && wl.is_contiguous() &&
                wn.dim() == 4 && wn.size(2) == 3 && wn.is_contiguous() && we.dim() == 3 && we.is_contiguous() &&
                we.size(2) <= 32, "c11decx: planes");
    const long long nbk = wl.size(0), G = wl.size(1);
    auto out = torch::empty({nbk, G * 4, 32, 8}, wl.options().dtype(torch::kInt16));
    const long long NG = nbk * G;
    okc_compress_c11_v8::c11decx_k<<<(unsigned)((NG + 7) / 8), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        (const uint4*)wl.data_ptr(), (const uint32_t*)wn.data_ptr(), (const unsigned short*)we.data_ptr(),
        (uint4*)out.data_ptr(), NG, (int)we.size(2));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor c11dec(torch::Tensor wl, torch::Tensor wn, torch::Tensor we) {
    TORCH_CHECK(wl.dim() == 5 && wl.size(2) == 2 && wl.size(3) == 32 && wl.size(4) == 4 && wl.is_contiguous() &&
                wn.dim() == 4 && wn.size(2) == 3 && wn.is_contiguous() && we.dim() == 3 && we.is_contiguous() &&
                we.size(2) <= 32, "c11dec: planes");
    const long long nbk = wl.size(0), G = wl.size(1);
    auto out = torch::empty({nbk, G * 4, 32, 8}, wl.options().dtype(torch::kInt16));
    const long long NG = nbk * G;
    okc_compress_c11_v8::c11dec_k<<<(unsigned)((NG + 7) / 8), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        (const uint4*)wl.data_ptr(), (const uint32_t*)wn.data_ptr(), (const unsigned short*)we.data_ptr(),
        (uint4*)out.data_ptr(), NG, (int)we.size(2));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

_c11 = load_inline("okc_compress_c11_v8", C11_CPP, cuda_sources=C11_CUDA,
                   functions=["c11proj", "c11dec", "c11init", "c11decx"], extra_cuda_cflags=["-O3"], verbose=False)


def c11_layer(w):
    """Compress one BF16 layer to 11 bits and check it bit for bit: (planes, info), or (None, info) to stay on the
    12-bit path."""
    planes, info = c11_compress(w)
    if planes is None:
        return None, info
    if not c11_verify(w, planes):
        return None, {**info, "why": "rebuilt weights differ"}
    WL, WN, WE, TAB = planes
    ref = c11_decode_ref(WL, WN, WE)
    if not torch.equal(_c11.c11dec(WL, WN, WE), ref):
        return None, {**info, "why": "GPU decoder differs from the reference decoder"}
    if not torch.equal(_c11.c11decx(WL, WN, WE), ref):          # the XOR-delta path (seq 3)
        return None, {**info, "why": "GPU XOR decoder differs from the reference decoder"}
    return planes, info


_compress3_prev_prepare = prepare
_compress3_prev_run = run
_compress3_prev_default = default
COMPRESS3_PREV_CONFIG = dict(CONFIG)
C11_ROWS = {"qkv_gate": None, "o": None, "pooler": None, "unpooler": 1024}   # rows the 1-8 token shapes compute
C11_CARVEOUT = False   # True: cudaSharedmemCarveoutMaxShared for every instantiation (ruled out 17:47)


def prepare(weights):
    state = _compress3_prev_prepare(weights)
    if C11_CARVEOUT:                                    # v6 experiment (17:47): MaxShared made every config slower
        _c11.c11init()
    state["c11"], state["c11_info"] = {}, {}
    routed = {layer for layer, _ in C11}                # only the layers some shape runs at 11 bits (all for a sweep)
    for name, rows in C11_ROWS.items():
        if routed and name not in routed:
            continue
        w = weights.get(name)
        if w is None or w.dtype != torch.bfloat16 or w.dim() != 2:
            continue
        c, info = c11_layer((w[:rows] if rows else w).contiguous())
        state["c11"][name] = c
        state["c11_info"][name] = info
        print(f"compress11 {name}: {'11-bit' if c is not None else 'stays 12-bit'} {info}", flush=True)
    return state


def run(data, state, cfg):
    if cfg["path"] == "c11":
        x, layer, n = data["x"], data["config"]["layer"], data["config"]["n"]
        c = state["c11"].get(layer)
        if c is not None and x.shape[0] <= 8 and n <= c[0].shape[0] * 16:
            return _c11.c11proj(x, c[0], c[1], c[2], c[3], n, cfg["ug"], cfg["s"], cfg.get("minb", 1), cfg.get("seq", 0))
        m = x.shape[0]                               # this layer stayed 12-bit: r14's choice for the shape
        return _compress3_prev_run(data, state, COMPRESS3_PREV_CONFIG.get((layer, m)) or _compress3_prev_default(m, layer))
    return _compress3_prev_run(data, state, cfg)


C11 = {('pooler', 1): {'path': 'c11', 'ug': 2, 's': 8, 'minb': 2, 'seq': 3}, ('pooler', 8): {'path': 'c11', 'ug': 2, 's': 8, 'minb': 2, 'seq': 3}}   # (layer, m) -> the 11-bit kernel at that shape (set by build_r3.py)
CONFIG = {**COMPRESS3_PREV_CONFIG, **C11}


def default(m, layer):
    if layer != "router" and 1 < m < 8 and (layer, 8) in C11:   # 2-7 tokens: the 8-token kernel
        return C11[(layer, 8)]
    return _compress3_prev_default(m, layer)


def kernel_fn(data, state):
    m, layer = data["config"]["m"], data["config"]["layer"]
    return run(data, state, CONFIG.get((layer, m)) or default(m, layer))


C11_SWEEP = [(2, 8, 2, 3)]   # (ug, s, minb, seq) offered to harness/sweep.py at 1-8 tokens (set by build_r3.py)


def configs_for(m, layer):
    """harness/sweep.py: r14's choice for the shape, then the 11-bit kernel's candidates (1-8 tokens)."""
    base = COMPRESS3_PREV_CONFIG.get((layer, m)) or _compress3_prev_default(m, layer)
    if layer == "router" or m > 8:
        return [base]
    out = [base]
    for ug, s, minb, seq in C11_SWEEP:
        c = {"path": "c11", "ug": ug, "s": s, "minb": minb, "seq": seq}
        if c not in out:
            out.append(c)
    return out


# ==== skinny's round-3 section (from lab/skinny/sk_r3d.py) ========================================
# ==== skinny's round-3 section: x-stationary kernels at 9-32 tokens on 12-bit W (lab/notebook/skinny.md, round 3) ====
# H2 of lab/round3_brief.md. A cluster of CL CTAs splits k; cluster c owns the row-block pairs [c NRP / ncl, (c + 1)
# NRP / ncl) (NRP = N / 32), so every SM in the grid carries the same W (qkv_gate's 144 row blocks are otherwise two on
# 12 SMs). A warp owns a PAIR of 16-row blocks over 1/WPP of its CTA's k-slice and streams 12-bit W (compress's format
# and dec8) two row blocks at a time, NBUF - 1 pair-units in flight. When its stretch ends it adds the escape entries
# whose column it covered (one fmaf each) and stores its partial sums straight into the owning CTA's receive slots (rb %
# CL owns rb; st.shared::cluster); one cluster barrier; the owner adds the CL x WPP partials, scales (the block's power
# of two) and stores BF16. Two ways to feed x:
#   xsq_k: x staged once into shared memory (the CTA's slice, M x K/CL, 16-byte chunks XOR-swizzled by token) in NXS
#          one-shot mbarrier stages copied by every thread; ORD 0 issues stage 0 before the warps' first W loads, ORD 1
#          after them (s17's v3 with v4's producer warp reverted: one warp issuing all of x took 3.6-10.8 us).
#   (xsd, x loaded per unit from L1/L2 with its W instead of staged, was swept in s18 and lost 3-6 us: not compiled
#   here; this module holds only the instance sk_r3 routes, see kernels/lab/skinny/build_sk_r3.py.)
SK3Q_CPP = ("torch::Tensor sk3q_xsq(torch::Tensor x, torch::Tensor wc, torch::Tensor tab, int64_t n, int64_t cl, int64_t wpp,"
            " int64_t nbuf, int64_t ncl, int64_t nxs, int64_t ord, torch::Tensor stamps);\n"
            )

SK3Q_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>

namespace skr3q {

constexpr int CAP = 60;              // escape entries a block (cfmt.CCAP)
constexpr int TW = 8 + 2 * CAP;      // int32 words of a block's table (cfmt.CTW): 512 bytes
constexpr int SMEM_MAX = 232448;     // 227 KB of dynamic shared memory a CTA
constexpr int NST = 5;               // phase stamps a warp: start, first multiply done, stream done, cluster barrier, end

__device__ __forceinline__ void mma16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
    return r;
}
__device__ __forceinline__ uint32_t lop3_ea(uint32_t a, uint32_t b, uint32_t c) {   // (a & b) | c
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}
__device__ __forceinline__ uint32_t opaque(uint32_t v) { asm volatile("mov.b32 %0, %0;" : "+r"(v)); return v; }

// compress's dec8 (mode 0), its two masks in registers: (n & 0x87878787) | 0x38383838 is then one LOP3, not two
__device__ __forceinline__ void dec8r(uint32_t l0, uint32_t l1, uint32_t n, uint32_t m87, uint32_t c38, uint32_t (&a)[4]) {
    const uint32_t hlo = lop3_ea(n, m87, c38);
    const uint32_t hhi = lop3_ea(__funnelshift_r(n, n, 4), m87, c38);
    a[0] = prmt(l0, hlo, 0x5140u);
    a[1] = prmt(l0, hlo, 0x7362u);
    a[2] = prmt(l1, hhi, 0x5140u);
    a[3] = prmt(l1, hhi, 0x7362u);
}

__device__ __forceinline__ uint32_t s2u(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s2u(smem)), "l"(gmem));
}
__device__ __forceinline__ uint32_t cta_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r)); return r; }
__device__ __forceinline__ uint32_t mapa(uint32_t a, uint32_t rank) {
    uint32_t r;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(rank));
    return r;
}
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t cnt) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(bar), "r"(cnt) : "memory");
}
__device__ __forceinline__ void cp_async_mbar_arrive(uint32_t bar) {   // arrives once this thread's cp.asyncs so far land
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait0(uint32_t bar) {             // phase 0 of a one-shot barrier
    uint32_t ok = 0;
    while (!ok)
        asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\n\tselp.u32 %0, 1, 0, p;\n\t}\n"
                     : "=r"(ok) : "r"(bar) : "memory");
}
__device__ __forceinline__ long long gtimer() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ void cl_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cl_arrive_release() { asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void st_cl4(uint32_t addr, float a, float b, float c, float d) {
    asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};\n" :: "r"(addr), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}

// one pair-unit: 64 columns of two 16-row blocks against MT token tiles (x fragments shared by both blocks)
template <int MT>
__device__ __forceinline__ void mma_pair(float (&d)[2][MT][4], const uint4 (&a)[2][3], const uint4 (&xb)[MT][2],
                                         uint32_t m87, uint32_t c38) {
    uint32_t w[2][4];
#pragma unroll
    for (int r = 0; r < 2; ++r) dec8r(a[r][0].x, a[r][0].y, a[r][2].x, m87, c38, w[r]);
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) mma16816(d[r][mt], w[r][0], w[r][1], w[r][2], w[r][3], xb[mt][0].x, xb[mt][0].y);
#pragma unroll
    for (int r = 0; r < 2; ++r) dec8r(a[r][0].z, a[r][0].w, a[r][2].y, m87, c38, w[r]);
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) mma16816(d[r][mt], w[r][0], w[r][1], w[r][2], w[r][3], xb[mt][0].z, xb[mt][0].w);
#pragma unroll
    for (int r = 0; r < 2; ++r) dec8r(a[r][1].x, a[r][1].y, a[r][2].z, m87, c38, w[r]);
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) mma16816(d[r][mt], w[r][0], w[r][1], w[r][2], w[r][3], xb[mt][1].x, xb[mt][1].y);
#pragma unroll
    for (int r = 0; r < 2; ++r) dec8r(a[r][1].z, a[r][1].w, a[r][2].w, m87, c38, w[r]);
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) mma16816(d[r][mt], w[r][0], w[r][1], w[r][2], w[r][3], xb[mt][1].z, xb[mt][1].w);
}

__device__ __forceinline__ void ldw2(uint4 (&b)[2][3], const uint4* __restrict__ p, size_t bst) {
    b[0][0] = __ldcs(p);
    b[0][1] = __ldcs(p + 32);
    b[0][2] = __ldcs(p + 64);
    b[1][0] = __ldcs(p + bst);
    b[1][1] = __ldcs(p + bst + 32);
    b[1][2] = __ldcs(p + bst + 64);
}

// x fragments of one 64-column group for MT token tiles, straight from global (xsd): columns 16q .. 16q + 15 of token
// row mt * 8 + g, zero for rows >= M
template <int MT>
__device__ __forceinline__ void ldx(uint4 (&xb)[MT][2], const __nv_bfloat16* __restrict__ xg, int M, int K, int g) {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        if (mt * 8 + g < M) {
            const uint4* xr = reinterpret_cast<const uint4*>(xg + (size_t)(mt * 8) * K);
            xb[mt][0] = __ldg(xr);
            xb[mt][1] = __ldg(xr + 1);
        } else {
            xb[mt][0] = make_uint4(0u, 0u, 0u, 0u);
            xb[mt][1] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

// x element (t, kk) of the staged slice (kk < kS), in the swizzled layout
__device__ __forceinline__ int xidx(int t, int kk, int TOK) {
    return ((((kk >> 6) * TOK) + t) << 6) + ((((kk >> 3) & 7) ^ (t & 7)) << 3) + (kk & 7);
}

// the escape entries of this warp's two row blocks whose column lies in [k0 + kb, k0 + kb + kw): one fmaf per entry and
// token into the fragment it belongs to (row g or g + 8, tokens mt * 8 + 2q and + 1). XS: x from the staged slice.
template <int MT, bool XS>
__device__ __forceinline__ void add_escapes(float (&d)[2][MT][4], const int* tab2, const __nv_bfloat16* xs,
                                            const __nv_bfloat16* __restrict__ x, int M, int K, int k0, int kb, int kw,
                                            int lane, int g, int q) {
    constexpr int TOK = MT * 8;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int* tb = tab2 + r * TW;
        const int cnt = tb[0];
        const int c0 = lane < cnt ? tb[8 + 2 * lane] : 0, c1 = lane + 32 < cnt ? tb[8 + 2 * (lane + 32)] : 0;
        const unsigned in0 = __ballot_sync(0xffffffffu, lane < cnt && (unsigned)((c0 & 8191) - k0 - kb) < (unsigned)kw);
        const unsigned in1 = __ballot_sync(0xffffffffu, lane + 32 < cnt && (unsigned)((c1 & 8191) - k0 - kb) < (unsigned)kw);
        for (int h = 0; h < 2; ++h) {
            unsigned msk = h ? in1 : in0;
            while (msk) {
                const int e = (__ffs(msk) - 1) + 32 * h;
                msk &= msk - 1;
                const int code = tb[8 + 2 * e], row = code >> 13, kabs = code & 8191, kk = kabs - k0;
                const float delta = __int_as_float(tb[9 + 2 * e]);
                if (g == (row & 7)) {
                    const bool hi = (row & 8) != 0;                  // rows g + 8 are fragment registers 2, 3
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        const int t0 = mt * 8 + 2 * q;
                        float x0, x1;
                        if (XS) {
                            x0 = __bfloat162float(xs[xidx(t0, kk, TOK)]);
                            x1 = __bfloat162float(xs[xidx(t0 + 1, kk, TOK)]);
                        } else {
                            x0 = t0 < M ? __bfloat162float(x[(size_t)t0 * K + kabs]) : 0.0f;
                            x1 = t0 + 1 < M ? __bfloat162float(x[(size_t)(t0 + 1) * K + kabs]) : 0.0f;
                        }
                        if (hi) {
                            d[r][mt][2] = fmaf(x0, delta, d[r][mt][2]);
                            d[r][mt][3] = fmaf(x1, delta, d[r][mt][3]);
                        } else {
                            d[r][mt][0] = fmaf(x0, delta, d[r][mt][0]);
                            d[r][mt][1] = fmaf(x1, delta, d[r][mt][1]);
                        }
                    }
                }
            }
        }
    }
}

// each active warp's two partials into their owners' receive slots (rb % CL owns rb; DSMEM, or local), one cluster
// barrier, then the owner adds the CL x WPP partials of each row block it owns, scales and stores BF16.
template <int MT>
__device__ __forceinline__ void finish(const float (&d)[2][MT][4], bool act, float* RB, const int* tab, __nv_bfloat16* out,
                                       int M, int N, int CL, int WPP, int OWN, int rank, int p, int wk, int R, int rbA,
                                       int tid, int lane, int NT, uint32_t mbt, long long* st) {
    constexpr int EF = MT * 128, EF4 = MT * 32;
    if (CL > 1) cl_wait();                                          // every CTA of the cluster has started
    if (act) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int rb = 2 * p + r, own = rb % CL;
            float* dst = RB + ((size_t)(rank * WPP + wk) * OWN + rb / CL) * EF + lane * 4;
            if (own == rank) {
#pragma unroll
                for (int mt = 0; mt < MT; ++mt)
                    *reinterpret_cast<float4*>(dst + mt * 128) = make_float4(d[r][mt][0], d[r][mt][1], d[r][mt][2], d[r][mt][3]);
            } else {
                const uint32_t ra = mapa(s2u(dst), (uint32_t)own);
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) st_cl4(ra + mt * 512, d[r][mt][0], d[r][mt][1], d[r][mt][2], d[r][mt][3]);
            }
        }
    }
    if (CL > 1) { cl_arrive_release(); cl_wait(); }
    else __syncthreads();
    if (st && lane == 0) st[3] = gtimer();
    mbar_wait0(mbt);                                                // the tables (the owner needs the scales)
    const int nown = rank < R ? (R - rank + CL - 1) / CL : 0, NS = CL * WPP;
    for (int i = tid; i < nown * EF4; i += NT) {
        const int oi = i / EF4, j = i - oi * EF4;
        const int rb = rank + oi * CL;
        float4 v = reinterpret_cast<const float4*>(RB + (size_t)oi * EF)[j];
        for (int s = 1; s < NS; ++s) {
            const float4 r = reinterpret_cast<const float4*>(RB + ((size_t)s * OWN + oi) * EF)[j];
            v.x += r.x; v.y += r.y; v.z += r.z; v.w += r.w;
        }
        const float sc = __int_as_float(tab[rb * TW + 1]);
        const int ln = j & 31, t = (j >> 5) * 8 + 2 * (ln & 3);
        __nv_bfloat16* o = out + (size_t)(rbA + rb) * 16 + (ln >> 2);
        if (t < M) {
            o[(size_t)t * N] = __float2bfloat16(v.x * sc);
            o[(size_t)t * N + 8] = __float2bfloat16(v.z * sc);
        }
        if (t + 1 < M) {
            o[(size_t)(t + 1) * N] = __float2bfloat16(v.y * sc);
            o[(size_t)(t + 1) * N + 8] = __float2bfloat16(v.w * sc);
        }
    }
    if (st && lane == 0) st[4] = gtimer();
}

// Shared memory: [xs [G][TOK][64] bf16 (xsq only)] | RB [CL x WPP][OWN][MT 128] f32 receive slots (fragment order
// [mt][lane][4]) | tab [2 pmax][TW] int32 | 9 mbarriers (x stages 0..7, the tables 8)
template <int MT, int NBUF, int MAXW, bool XS>
__global__ void __launch_bounds__(MAXW * 32, 1) xsq_k(const uint4* __restrict__ wc, const int* __restrict__ tabg,
                                                    const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
                                                    int M, int N, int K, int CL, int ncl, int WPP, int pmax, int NXS, int ORD,
                                                    long long* __restrict__ stamps) {
    constexpr int TOK = MT * 8;
    long long* st = stamps ? stamps + ((size_t)blockIdx.x * MAXW + (threadIdx.x >> 5)) * NST : nullptr;
    if (st && (threadIdx.x & 31) == 0) st[0] = gtimer();
    const int NT = blockDim.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, q = lane & 3;
    const int KG = K >> 6, G = KG / CL, kS = G * 64, GW = G / WPP;
    const int rank = CL > 1 ? (int)cta_rank() : 0;
    const int cid = blockIdx.x / CL, NRP = N >> 5;
    const int pA = (int)((long long)cid * NRP / ncl);
    const int P = (int)((long long)(cid + 1) * NRP / ncl) - pA;
    const int rbA = 2 * pA, R = 2 * P;
    const int k0 = rank * kS;
    const int OWN = (2 * pmax + CL - 1) / CL;
    extern __shared__ __align__(16) unsigned char smem[];
    __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem);
    float* RB = reinterpret_cast<float*>(smem + (XS ? (size_t)TOK * kS * 2 : (size_t)0));
    int* tab = reinterpret_cast<int*>(RB + (size_t)CL * WPP * OWN * MT * 128);
    const uint32_t mb = s2u(tab + 2 * pmax * TW), mbt = mb + 8 * 8;

    if (CL > 1) cl_arrive_relaxed();                               // phase 1: this CTA has started

    const int p = warp / WPP, wk = warp - p * WPP;
    const bool act = p < P;
    if (tid == 0) {
        if (XS)
            for (int s = 0; s < NXS; ++s) mbar_init(mb + 8 * s, NT);
        mbar_init(mbt, NT);
    }
    if (XS)
        for (int i = tid; i < (TOK - M) * (kS >> 3); i += NT) {    // token rows M .. TOK - 1 of the slice are zero
            const int t = M + i / (kS >> 3), j = i - (t - M) * (kS >> 3);
            *reinterpret_cast<uint4*>(xs + ((((j >> 3) * TOK + t) << 6) + (((j & 7) ^ (t & 7)) << 3))) = make_uint4(0u, 0u, 0u, 0u);
        }
    __syncthreads();                                                // mbarriers initialised, zero rows written
    const size_t bst = (size_t)KG * 96;                              // uint4s between the pair's two row blocks
    const uint4* pw = wc + ((size_t)(rbA + 2 * p) * KG + (size_t)rank * G + (size_t)wk * GW) * 96 + lane;
    const __nv_bfloat16* xg = x + (size_t)g * K + k0 + wk * GW * 64 + 16 * q;   // xsd: this lane's x of unit 0
    uint4 buf[NBUF][2][3];
    uint4 xbuf[XS ? 1 : NBUF][MT][2];
    const int UPS = XS ? GW / NXS : 1, lups = __ffs(UPS) - 1, lwpp = __ffs(WPP) - 1;   // GW, WPP, NXS: powers of two
    const int nst = (M * WPP * UPS) << 3;                            // xsq: 16-byte chunks of one x stage
    auto stage = [&](int s) {                                       // xsq: x stage s = units [s UPS, (s + 1) UPS) of every stretch
        for (int i = tid; i < nst; i += NT) {
            const int c = i & 7, r = i >> 3, u = r & (UPS - 1), r2 = r >> lups, w2 = r2 & (WPP - 1), t = r2 >> lwpp;
            const int gi = w2 * GW + s * UPS + u;
            cp_async16(xs + (((gi * TOK + t) << 6) + ((c ^ (t & 7)) << 3)), x + (size_t)t * K + k0 + gi * 64 + c * 8);
        }
        cp_async_mbar_arrive(mb + 8 * s);
    };
    if (XS && ORD == 0) stage(0);
    if (act) {                                                      // this warp's first NBUF - 1 pair-units (and xsd: their x)
#pragma unroll
        for (int v = 0; v < NBUF - 1; ++v)
            if (v < GW) {
                ldw2(buf[v], pw + v * 96, bst);
                if (!XS) ldx<MT>(xbuf[XS ? 0 : v], xg + v * 64, M, K, g);
            }
    }
    if (XS)
        for (int s = ORD == 0 ? 1 : 0; s < NXS; ++s) stage(s);
    for (int i = tid; i < R * (TW / 4); i += NT) {                // the tables of the cluster's R row blocks
        const int rb = i >> 5, j = i & 31;
        cp_async16(tab + rb * TW + j * 4, tabg + (size_t)(rbA + rb) * TW + j * 4);
    }
    cp_async_mbar_arrive(mbt);

    float d[2][MT][4];
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) d[r][mt][0] = d[r][mt][1] = d[r][mt][2] = d[r][mt][3] = 0.0f;
    if (act) {
        // the stream: GW pair-units, NBUF - 1 in flight
        const uint32_t m87 = opaque(0x87878787u), c38 = opaque(0x38383838u);
        const uint4* xp0 = reinterpret_cast<const uint4*>(xs) + wk * GW * TOK * 8 + g * 8 + ((2 * q) ^ g);
        const uint4* xp1 = reinterpret_cast<const uint4*>(xs) + wk * GW * TOK * 8 + g * 8 + ((2 * q + 1) ^ g);
        const uint4* pn = pw + (NBUF - 1) * 96;
        const __nv_bfloat16* xn = xg + (NBUF - 1) * 64;
        for (int i = 0; i < GW; i += NBUF) {
#pragma unroll
            for (int v = 0; v < NBUF; ++v) {
                if (i + v < GW) {
                    if (XS && ((i + v) & (UPS - 1)) == 0) mbar_wait0(mb + 8 * ((i + v) >> lups));
                    if (i + v + NBUF - 1 < GW) {
                        ldw2(buf[(v + NBUF - 1) % NBUF], pn, bst);
                        pn += 96;
                        if (!XS) {
                            ldx<MT>(xbuf[XS ? 0 : (v + NBUF - 1) % NBUF], xn, M, K, g);
                            xn += 64;
                        }
                    }
                    if (XS) {
#pragma unroll
                        for (int mt = 0; mt < MT; ++mt) {
                            xbuf[0][mt][0] = xp0[mt * 64];
                            xbuf[0][mt][1] = xp1[mt * 64];
                        }
                        xp0 += TOK * 8;
                        xp1 += TOK * 8;
                    }
                    mma_pair<MT>(d, buf[v], xbuf[XS ? 0 : v], m87, c38);
                    if (st && i + v == 0 && lane == 0) st[1] = gtimer();
                }
            }
        }
        mbar_wait0(mbt);                                            // the tables have landed
        add_escapes<MT, XS>(d, tab + 2 * p * TW, xs, x, M, K, k0, wk * GW * 64, GW * 64, lane, g, q);
    }
    if (st && lane == 0) st[2] = gtimer();
    finish<MT>(d, act, RB, tab, out, M, N, CL, WPP, OWN, rank, p, wk, R, rbA, tid, lane, NT, mbt, st);
}

inline size_t smem_for(bool XS, int MT, int N, int K, int CL, int WPP, int ncl, int* pmax_out) {
    const int NRP = N / 32, kS = K / CL, pmax = (NRP + ncl - 1) / ncl, own = (2 * pmax + CL - 1) / CL;
    if (pmax_out) *pmax_out = pmax;
    return (XS ? (size_t)MT * 8 * kS * 2 : (size_t)0) + (size_t)CL * WPP * own * MT * 128 * 4 + (size_t)2 * pmax * TW * 4 + 80;
}

inline cudaLaunchConfig_t make_cfg(int CL, int ncl, int nthreads, size_t smem, cudaLaunchAttribute* attr) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(CL * ncl);
    cfg.blockDim = dim3(nthreads);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = CL;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    return cfg;
}

template <int MT, int NBUF, int MAXW, bool XS>
void launch(const torch::Tensor& wc, const torch::Tensor& tab, const torch::Tensor& x, torch::Tensor& out,
            int M, int N, int K, int CL, int WPP, int ncl, int NXS, int ORD, long long* stamps) {
    int pmax = 0;
    const size_t smem = smem_for(XS, MT, N, K, CL, WPP, ncl, &pmax);
    TORCH_CHECK(smem <= (size_t)SMEM_MAX, "sk3q: ", smem, " bytes of shared memory");
    TORCH_CHECK(pmax * WPP <= MAXW, "sk3q: ", pmax * WPP, " warps > ", MAXW);
    auto kern = xsq_k<MT, NBUF, MAXW, XS>;
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    cudaLaunchAttribute attr[1];
    cudaLaunchConfig_t cfg = make_cfg(CL, ncl, pmax * WPP * 32, smem, attr);
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, (const uint4*)wc.data_ptr(), (const int*)tab.data_ptr<int>(),
                                      (const __nv_bfloat16*)x.data_ptr(), (__nv_bfloat16*)out.data_ptr(),
                                      M, N, K, CL, ncl, WPP, pmax, NXS, ORD, stamps));
}

// instances (MT, NBUF, MAXW): xsq 10 warps (<= 200 registers) or 20 (<= 96); xsd 10 or 16 (<= 128)
#define SK3Q_PICK(xs_, mt, nb, mw, CALL) if (XS == xs_ && MT == mt && NBUF == nb && W <= mw && !done) { CALL(mt, nb, mw, xs_); done = true; }
#define SK3Q_ALL(CALL) \
    SK3Q_PICK(true, 4, 3, 10, CALL)

torch::Tensor run(bool XS, torch::Tensor x, torch::Tensor wc, torch::Tensor tab, int64_t n, int64_t cl, int64_t wpp,
                  int64_t nbuf, int64_t ncl, int64_t nxs, int64_t ord, torch::Tensor stamps) {
    TORCH_CHECK(x.dim() == 2 && x.scalar_type() == torch::kBFloat16 && x.is_contiguous(), "sk3q: x must be [M, K] bf16");
    const int M = (int)x.size(0), K = (int)x.size(1), N = (int)n, CL = (int)cl, WPP = (int)wpp, NBUF = (int)nbuf;
    const int G = K / 64 / std::max(CL, 1), GW = G / std::max(WPP, 1);
    TORCH_CHECK(M >= 9 && M <= 32 && K % 64 == 0 && K <= 8192 && N % 32 == 0 && wc.size(1) * 64 == K &&
                wc.size(0) * 16 >= N && tab.size(0) == wc.size(0) && (CL == 1 || CL == 2 || CL == 4 || CL == 8) &&
                (WPP == 1 || WPP == 2 || WPP == 4) && (K / 64) % (CL * WPP) == 0 && GW >= 2 && ncl >= 1 && ncl <= N / 32,
                "sk3q: unsupported shape");
    TORCH_CHECK(!XS || ((nxs == 1 || nxs == 2 || nxs == 4 || nxs == 8) && nxs <= GW && (GW & (GW - 1)) == 0),
                "sk3q: x stages must be a power of two <= the units a warp");
    auto out = torch::empty({M, N}, x.options());
    const int MT = M <= 16 ? 2 : 4, W = ((N / 32 + (int)ncl - 1) / (int)ncl) * WPP;
    bool done = false;
    long long* stp = stamps.numel() > 0 ? (long long*)stamps.data_ptr<int64_t>() : nullptr;
    TORCH_CHECK(stamps.numel() == 0 || stamps.numel() >= (int64_t)CL * ncl * 20 * NST, "sk3q: stamps too small");
#define SK3Q_LAUNCH(mt, nb, mw, xs_) launch<mt, nb, mw, xs_>(wc, tab, x, out, M, N, K, CL, WPP, (int)ncl, (int)nxs, (int)ord, stp)
    SK3Q_ALL(SK3Q_LAUNCH)
#undef SK3Q_LAUNCH
    TORCH_CHECK(done, "sk3q: no kernel for xs ", XS, " MT ", MT, " nbuf ", NBUF, " warps ", W);
    return out;
}

}  // namespace skr3q

torch::Tensor sk3q_xsq(torch::Tensor x, torch::Tensor wc, torch::Tensor tab, int64_t n, int64_t cl, int64_t wpp,
                       int64_t nbuf, int64_t ncl, int64_t nxs, int64_t ord, torch::Tensor stamps) {
    return skr3q::run(true, x, wc, tab, n, cl, wpp, nbuf, ncl, nxs, ord, stamps);
}

"""

_sk3q = load_inline("okc_skinny_xsq_v2", SK3Q_CPP, cuda_sources=SK3Q_CUDA, functions=["sk3q_xsq"],
                    extra_cuda_cflags=["-O3"], verbose=False)

_skinny3_prev_run = run
_skinny3_prev_default = default
SKINNY3_PREV_CONFIG = dict(CONFIG)
SK3_LAYERS = {"qkv_gate": (2304, 8192), "o": (8192, 1024), "pooler": (4096, 8192), "unpooler": (8192, 4096)}


def run(data, state, cfg):
    if cfg["path"] == "xsq":                     # skinny round 3: x-stationary, k split over a cluster, 12-bit W
        x, layer, n = data["x"], data["config"]["layer"], data["config"]["n"]
        c = state["skc"].get(layer)
        if c is not None and 9 <= x.shape[0] <= 32 and n % 32 == 0 and n <= c[0].shape[0] * 16:
            return _sk3q.sk3q_xsq(x, c[0], c[1], n, cfg["cl"], cfg["wpp"], cfg["nbuf"], cfg["ncl"], cfg["nxs"],
                                  cfg["ord"], state["sk3_nost"])
        m = x.shape[0]                               # this layer stayed BF16: r14's choice for the shape
        return _skinny3_prev_run(data, state, SKINNY3_PREV_CONFIG.get((layer, m)) or _skinny3_prev_default(m, layer))
    return _skinny3_prev_run(data, state, cfg)


_skinny3_prev_prepare = prepare


def prepare(weights):
    state = _skinny3_prev_prepare(weights)
    state["sk3_nost"] = torch.empty(0, dtype=torch.int64, device="cuda")   # no phase stamps (the kernels' last argument)
    return state


def XQ(cl, wpp, nbuf, ncl, nxs=4, ord=0):
    return {"path": "xsq", "cl": cl, "wpp": wpp, "nbuf": nbuf, "ncl": ncl, "nxs": nxs, "ord": ord}


def XD(cl, wpp, nbuf, ncl):
    return {"path": "xsd", "cl": cl, "wpp": wpp, "nbuf": nbuf, "ncl": ncl}


# ---- skinny's round-3 shapes (claim run in lab/notebook/skinny.md, round 3) ------------------------------------------
# qkv_gate at 17-32 tokens on xsq_k: 15 clusters of 8 CTAs (120 SMs), 4-5 row-block pairs a cluster, k split 8 ways, x
# staged once a CTA, 12-bit W, partials summed through DSMEM in one kernel. r14 ran cuBLAS split-k plus its reduce kernel
# there (two kernels); every 16- or 32-row grid of qkv_gate's 144 row blocks is unbalanced on 132 SMs. The x-stationary
# kernels lose on every balanced shape (pooler, unpooler, o; qkv_gate at 16 tokens), so nothing else is routed.
SKINNY3 = {
    ("qkv_gate", 32): XQ(8, 2, 3, 15, 4, 0),   # s18: 13.27 vs cuBLAS 14.12 us (s17 v3: 13.18 vs 14.30)
}
CONFIG = {**CONFIG, **SKINNY3}


def default(m, layer):
    if layer != "router" and 8 < m <= 32:        # the scored shape with the same token tiles (16 or 32)
        near = 16 if m <= 16 else 32
        if (layer, near) in SKINNY3:
            return SKINNY3[(layer, near)]
    return _skinny3_prev_default(m, layer)


def configs_for(m, layer):
    """harness/sweep.py: sk_r3's config for the shape, then r14's."""
    base = CONFIG.get((layer, m)) or default(m, layer)
    prev = SKINNY3_PREV_CONFIG.get((layer, m)) or _skinny3_prev_default(m, layer)
    return [base] + ([dict(prev)] if prev != base else [])


def kernel_fn(data, state):
    m, layer = data["config"]["m"], data["config"]["layer"]
    return run(data, state, CONFIG.get((layer, m)) or default(m, layer))


# ==== skinny s30: r14's 12-bit cw2_k / cpx_k with EL 7 = escape-x gathers after the warp's own stream ==============
# In r14's cw2_k and cpx_k, warps 0 and 1 first wait for their row block's escape table (cp.async from L2/DRAM) and then
# issue cnt x 32 four-byte cp.async copies of x before their stream starts; in cpx_k they are one k-stretch pair tied by
# the pair barrier. EL 1 issues the copies after the warp's first group instead (round 2's cwide_k did this). EL 0 = r14.
SK3L_CPP = ("torch::Tensor sk3l_cw2(torch::Tensor x, torch::Tensor wc, torch::Tensor tab, int64_t n, int64_t s, int64_t nbuf,"
            " int64_t minb, int64_t el);\n"
            "torch::Tensor sk3l_cpx(torch::Tensor x, torch::Tensor wc, torch::Tensor tab, int64_t n, int64_t s, int64_t minb,"
            " int64_t el);")

SK3L_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace skr3l {

constexpr int CAP = 60;              // escape entries a block (cfmt.CCAP)
constexpr int TW = 8 + 2 * CAP;      // int32 words of a block's table (cfmt.CTW): 512 bytes

__device__ __forceinline__ void mma16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
    return r;
}

// compress's dec8 (mode 0)
__device__ __forceinline__ void dec8(uint32_t l0, uint32_t l1, uint32_t n, uint32_t (&a)[4]) {
    const uint32_t hlo = (n & 0x87878787u) | 0x38383838u;
    const uint32_t hhi = (__funnelshift_r(n, n, 4) & 0x87878787u) | 0x38383838u;
    a[0] = prmt(l0, hlo, 0x5140u);
    a[1] = prmt(l0, hlo, 0x7362u);
    a[2] = prmt(l1, hhi, 0x5140u);
    a[3] = prmt(l1, hhi, 0x7362u);
}

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async4(void* smem, const void* gmem) {
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_all;\n" ::: "memory"); }

template <int MT>
struct C2B {
    uint4 a[2][3];
    uint4 b[MT][2];
};

template <int MT>
__device__ __forceinline__ void c2_load(C2B<MT>& bt, const uint4* __restrict__ ap, size_t bstride,
                                        const __nv_bfloat16* __restrict__ x, int M, int K, int grp, int g, int q) {
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int c = 0; c < 3; ++c) bt.a[r][c] = __ldcs(ap + r * bstride + ((size_t)grp * 3 + c) * 32);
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

template <int MT>
__device__ __forceinline__ void c2_mma(float (&d)[2][MT][4], const C2B<MT>& bt) {
    uint32_t w[4];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        dec8(bt.a[r][0].x, bt.a[r][0].y, bt.a[r][2].x, w);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) mma16816(d[r][mt], w[0], w[1], w[2], w[3], bt.b[mt][0].x, bt.b[mt][0].y);
        dec8(bt.a[r][0].z, bt.a[r][0].w, bt.a[r][2].y, w);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) mma16816(d[r][mt], w[0], w[1], w[2], w[3], bt.b[mt][0].z, bt.b[mt][0].w);
        dec8(bt.a[r][1].x, bt.a[r][1].y, bt.a[r][2].z, w);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) mma16816(d[r][mt], w[0], w[1], w[2], w[3], bt.b[mt][1].x, bt.b[mt][1].y);
        dec8(bt.a[r][1].z, bt.a[r][1].w, bt.a[r][2].w, w);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) mma16816(d[r][mt], w[0], w[1], w[2], w[3], bt.b[mt][1].z, bt.b[mt][1].w);
    }
}

// x[t][k] of every escape entry of one row block, token t = lane, into shared memory (warps 0 and 1 of a CTA)
template <int TOK>
__device__ __forceinline__ void esc_x(const int* tb, uint32_t* xse, const __nv_bfloat16* __restrict__ x, int M, int K,
                                      int lane) {
    cp_async_wait_all();                                          // the table (this warp's only earlier cp.async)
    __syncwarp();
    const int cnt = tb[0];
    if (lane < M)
        for (int e = 0; e < cnt; ++e) cp_async4(&xse[e * TOK + lane], x + (size_t)lane * K + (tb[8 + 2 * e] & 8190));
}

template <int MT, int S, int NBUF, int MINB, int EL>
__global__ void __launch_bounds__(S * 32, MINB) cw2_k(const uint4* __restrict__ wc, const int* __restrict__ tabg,
                                                    const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
                                                    int M, int N, int K) {
    constexpr int E = MT * 4, TOK = MT * 8;
    extern __shared__ __align__(16) float red[];                  // [S][2][E][32], then tab [2][TW], then xs [2][CAP][TOK]
    int* tab = reinterpret_cast<int*>(red + S * 2 * E * 32);
    uint32_t* xs = reinterpret_cast<uint32_t*>(tab + 2 * TW);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, q = lane & 3;
    const int KG = K / 64;
    const int g0 = warp * KG / S, n = (warp + 1) * KG / S - g0;
    const size_t bstride = (size_t)KG * 96;                         // uint4s of one row block
    const uint4* ap = wc + (size_t)blockIdx.x * 2 * bstride + lane;
    if (warp < 2) cp_async16(&tab[warp * TW + lane * 4], tabg + ((size_t)blockIdx.x * 2 + warp) * TW + lane * 4);
    float d[2][MT][4];
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) d[r][mt][0] = d[r][mt][1] = d[r][mt][2] = d[r][mt][3] = 0.0f;
    C2B<MT> buf[NBUF];
#pragma unroll
    for (int u = 0; u < NBUF - 1; ++u)
        if (u < n) c2_load<MT>(buf[u], ap, bstride, x, M, K, g0 + u, g, q);
    bool pend = warp < 2;                                         // row block 2b + warp: its escape entries' x
    if (EL == 0 && pend) {                                        // EL 0 (r14): before the stream
        esc_x<TOK>(tab + warp * TW, xs + warp * CAP * TOK, x, M, K, lane);
        pend = false;
    }
    for (int i = 0; i < n; i += NBUF) {
#pragma unroll
        for (int u = 0; u < NBUF; ++u) {
            if (i + u < n) {
                if (i + u + NBUF - 1 < n)
                    c2_load<MT>(buf[(u + NBUF - 1) % NBUF], ap, bstride, x, M, K, g0 + i + u + NBUF - 1, g, q);
                c2_mma<MT>(d, buf[u]);
                if (EL == 1 && pend) {                                // EL 1: after this warp's first group
                    esc_x<TOK>(tab + warp * TW, xs + warp * CAP * TOK, x, M, K, lane);
                    pend = false;
                }
            }
        }
    }
    if (pend) esc_x<TOK>(tab + warp * TW, xs + warp * CAP * TOK, x, M, K, lane);   // a warp with no group
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int c = 0; c < 4; ++c) red[((warp * 2 + r) * E + mt * 4 + c) * 32 + lane] = d[r][mt][c];
    if (warp < 2) cp_async_wait_all();
    __syncthreads();
    for (int ee = warp; ee < 2 * E; ee += S) {                    // entry ee: row block ee / E, (mt, c) from ee % E
        const int r = ee / E, e = ee - r * E;
        float t = 0.0f;
#pragma unroll
        for (int w2 = 0; w2 < S; ++w2) t += red[((w2 * 2 + r) * E + e) * 32 + lane];
        const int c = e & 3, mt = e >> 2;
        const int row = g + ((c & 2) ? 8 : 0);
        const int m = mt * 8 + 2 * q + (c & 1);
        if (m < M) {
            const int* tb = tab + r * TW;
            const unsigned char* off = reinterpret_cast<const unsigned char*>(tb + 2);
            const int e1 = off[row + 1];
            for (int k2 = off[row]; k2 < e1; ++k2) {
                const int code = tb[8 + 2 * k2];
                const uint32_t xw = xs[(r * CAP + k2) * TOK + m];
                const float xf = __uint_as_float((code & 1) ? (xw & 0xffff0000u) : (xw << 16));
                t = fmaf(xf, __int_as_float(tb[9 + 2 * k2]), t);
            }
            out[(size_t)m * N + ((size_t)blockIdx.x * 2 + r) * 16 + row] = __float2bfloat16(t * __int_as_float(tb[1]));
        }
    }
}

template <int MT, int S, int NBUF, int MINB, int EL>
void launch_cw2(const torch::Tensor& wc, const torch::Tensor& tab, const torch::Tensor& x, torch::Tensor& out,
                int M, int N, int K) {
    const int smem = S * 2 * MT * 4 * 32 * 4 + 2 * TW * 4 + 2 * CAP * MT * 8 * 4;
    auto kern = cw2_k<MT, S, NBUF, MINB, EL>;
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    kern<<<N / 32, S * 32, smem, at::cuda::getCurrentCUDAStream()>>>(
        (const uint4*)wc.data_ptr(), tab.data_ptr<int>(), (const __nv_bfloat16*)x.data_ptr(),
        (__nv_bfloat16*)out.data_ptr(), M, N, K);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor cw2(torch::Tensor x, torch::Tensor wc, torch::Tensor tab, int64_t n, int64_t s, int64_t nbuf, int64_t minb,
                  int64_t el) {
    TORCH_CHECK(x.dim() == 2 && x.scalar_type() == torch::kBFloat16 && x.is_contiguous(), "sk3l cw2: x must be [M, K] bf16");
    const int M = (int)x.size(0), K = (int)x.size(1), N = (int)n;
    TORCH_CHECK(M >= 9 && M <= 16 && K % 64 == 0 && K <= 8192 && N % 32 == 0 && wc.size(1) * 64 == K &&
                wc.size(0) * 16 >= N && tab.size(0) == wc.size(0), "sk3l cw2: unsupported shape");
    auto out = torch::empty({M, N}, x.options());
    switch ((int)el * 10000 + (int)s * 100 + (int)nbuf * 10 + (int)minb) {

        default: TORCH_CHECK(false, "sk3l cw2: no kernel for s ", s, " nbuf ", nbuf, " minb ", minb, " el ", el);
    }
    return out;
}

__device__ __forceinline__ void bar_pair(int id) { asm volatile("bar.sync %0, 64;\n" :: "r"(id) : "memory"); }

__device__ __forceinline__ void ldw3(uint4 (&a)[3], const uint4* __restrict__ ap, int grp) {
#pragma unroll
    for (int c = 0; c < 3; ++c) a[c] = __ldcs(ap + ((size_t)grp * 3 + c) * 32);
}

// this warp's half of x: token tiles 2 RB and 2 RB + 1 of group grp
template <int RB>
__device__ __forceinline__ void ldx_own(uint4 (&xh)[2][2], const __nv_bfloat16* __restrict__ x, int M, int K, int grp,
                                        int g, int q) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int m = (2 * RB + h) * 8 + g;
        if (m < M) {
            const uint4* xr = reinterpret_cast<const uint4*>(x + (size_t)m * K + (size_t)grp * 64 + 16 * q);
            xh[h][0] = __ldg(xr);
            xh[h][1] = __ldg(xr + 1);
        } else {
            xh[h][0] = make_uint4(0u, 0u, 0u, 0u);
            xh[h][1] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

// the 4 pieces of one group against all 4 token tiles: own tiles from registers, the partner's from xp
template <int RB>
__device__ __forceinline__ void mma_pair(float (&d)[4][4], const uint4 (&a)[3], const uint4 (&xh)[2][2],
                                         const uint4 (&xp)[2][2]) {
    uint32_t w[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (j == 0) dec8(a[0].x, a[0].y, a[2].x, w);
        else if (j == 1) dec8(a[0].z, a[0].w, a[2].y, w);
        else if (j == 2) dec8(a[1].x, a[1].y, a[2].z, w);
        else dec8(a[1].z, a[1].w, a[2].w, w);
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            const uint4& c = (mt / 2 == RB) ? xh[mt & 1][j >> 1] : xp[mt & 1][j >> 1];
            mma16816(d[mt], w[0], w[1], w[2], w[3], (j & 1) ? c.z : c.x, (j & 1) ? c.w : c.y);
        }
    }
}

template <int RB, int EL>
__device__ __forceinline__ void cpx_main(float (&d)[4][4], const uint4* __restrict__ ap, const __nv_bfloat16* __restrict__ x,
                                         int M, int K, int g0, int n, int g, int q, int lane, uint4* xsp, int bar,
                                         bool pend, const int* tb, uint32_t* xse) {
    uint4 wb[2][3];
    uint4 xh[2][2][2];
    if (n > 0) { ldw3(wb[0], ap, g0); ldx_own<RB>(xh[0], x, M, K, g0, g, q); }
    for (int i = 0; i < n; i += 2) {
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            if (i + u < n) {
                if (i + u + 1 < n) {                                   // the next group is on the way ...
                    ldw3(wb[u ^ 1], ap, g0 + i + u + 1);
                    ldx_own<RB>(xh[u ^ 1], x, M, K, g0 + i + u + 1, g, q);
                }
                uint4* slot = xsp + (size_t)u * (4 * 2 * 32);          // [tile][2][lane]; slot = group parity
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    slot[((2 * RB + h) * 2 + 0) * 32 + lane] = xh[u][h][0];
                    slot[((2 * RB + h) * 2 + 1) * 32 + lane] = xh[u][h][1];
                }
                bar_pair(bar);                                         // ... the partner's half of this one is in
                uint4 xp[2][2];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    xp[h][0] = slot[((2 * (1 - RB) + h) * 2 + 0) * 32 + lane];
                    xp[h][1] = slot[((2 * (1 - RB) + h) * 2 + 1) * 32 + lane];
                }
                mma_pair<RB>(d, wb[u], xh[u], xp);
                if (EL == 1 && pend) {                                 // EL 1: after this warp's first group
                    esc_x<32>(tb, xse, x, M, K, lane);
                    pend = false;
                }
            }
        }
    }
    if ((EL == 1 || EL == 7) && pend) esc_x<32>(tb, xse, x, M, K, lane);   // EL 7: after the stream (EL 1: no group)
}

template <int S2, int MINB, int EL>
__global__ void __launch_bounds__(S2 * 32, MINB) cpx_k(const uint4* __restrict__ wc, const int* __restrict__ tabg,
                                                     const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
                                                     int M, int N, int K) {
    constexpr int KSW = S2 / 2, E = 16, TOK = 32;
    extern __shared__ __align__(16) float red[];   // [S2][E][32]; tab [2][TW]; xs [2][CAP][TOK]; xch [KSW][2][4][2][32] uint4
    int* tab = reinterpret_cast<int*>(red + S2 * E * 32);
    uint32_t* xs = reinterpret_cast<uint32_t*>(tab + 2 * TW);
    uint4* xch = reinterpret_cast<uint4*>(xs + 2 * CAP * TOK);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, q = lane & 3;
    const int rb = warp & 1, ks = warp >> 1;
    const int KG = K / 64, g0 = ks * KG / KSW, n = (ks + 1) * KG / KSW - g0;
    const size_t bstride = (size_t)KG * 96;
    const uint4* ap = wc + ((size_t)blockIdx.x * 2 + rb) * bstride + lane;
    if (warp < 2) cp_async16(&tab[warp * TW + lane * 4], tabg + ((size_t)blockIdx.x * 2 + warp) * TW + lane * 4);
    float d[4][4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) d[mt][0] = d[mt][1] = d[mt][2] = d[mt][3] = 0.0f;
    if (EL == 0 && warp < 2)                                      // EL 0 (r14): escape x before the stream
        esc_x<TOK>(tab + warp * TW, xs + warp * CAP * TOK, x, M, K, lane);
    const bool pend = (EL == 1 || EL == 7) && warp < 2;
    const int* tbw = tab + (warp & 1) * TW;
    uint32_t* xse = xs + (warp & 1) * CAP * TOK;
    uint4* xsp = xch + (size_t)ks * 2 * 4 * 2 * 32;
    if (rb == 0) cpx_main<0, EL>(d, ap, x, M, K, g0, n, g, q, lane, xsp, 1 + ks, pend, tbw, xse);
    else cpx_main<1, EL>(d, ap, x, M, K, g0, n, g, q, lane, xsp, 1 + ks, pend, tbw, xse);
#pragma unroll
    for (int mt = 0; mt < 4; ++mt)
#pragma unroll
        for (int c = 0; c < 4; ++c) red[(warp * E + mt * 4 + c) * 32 + lane] = d[mt][c];
    if (warp < 2) cp_async_wait_all();
    __syncthreads();
    for (int ee = warp; ee < 2 * E; ee += S2) {                   // entry ee: row block ee / E, (mt, c) from ee % E
        const int r = ee / E, e = ee - r * E;
        float t = 0.0f;
#pragma unroll
        for (int k2 = 0; k2 < KSW; ++k2) t += red[((k2 * 2 + r) * E + e) * 32 + lane];
        const int c = e & 3, mt = e >> 2;
        const int row = g + ((c & 2) ? 8 : 0);
        const int m = mt * 8 + 2 * q + (c & 1);
        if (m < M) {
            const int* tb = tab + r * TW;
            const unsigned char* off = reinterpret_cast<const unsigned char*>(tb + 2);
            const int e1 = off[row + 1];
            for (int k3 = off[row]; k3 < e1; ++k3) {
                const int code = tb[8 + 2 * k3];
                const uint32_t xw = xs[(r * CAP + k3) * TOK + m];
                const float xf = __uint_as_float((code & 1) ? (xw & 0xffff0000u) : (xw << 16));
                t = fmaf(xf, __int_as_float(tb[9 + 2 * k3]), t);
            }
            out[(size_t)m * N + ((size_t)blockIdx.x * 2 + r) * 16 + row] = __float2bfloat16(t * __int_as_float(tb[1]));
        }
    }
}

template <int S2, int MINB, int EL>
void launch_cpx(const torch::Tensor& wc, const torch::Tensor& tab, const torch::Tensor& x, torch::Tensor& out,
                int M, int N, int K) {
    const int smem = S2 * 16 * 32 * 4 + 2 * TW * 4 + 2 * CAP * 32 * 4 + (S2 / 2) * 2 * 4 * 2 * 32 * 16;
    auto kern = cpx_k<S2, MINB, EL>;
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    kern<<<N / 32, S2 * 32, smem, at::cuda::getCurrentCUDAStream()>>>(
        (const uint4*)wc.data_ptr(), tab.data_ptr<int>(), (const __nv_bfloat16*)x.data_ptr(),
        (__nv_bfloat16*)out.data_ptr(), M, N, K);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor cpx(torch::Tensor x, torch::Tensor wc, torch::Tensor tab, int64_t n, int64_t s, int64_t minb, int64_t el) {
    TORCH_CHECK(x.dim() == 2 && x.scalar_type() == torch::kBFloat16 && x.is_contiguous(), "sk3l cpx: x must be [M, K] bf16");
    const int M = (int)x.size(0), K = (int)x.size(1), N = (int)n;
    TORCH_CHECK(M >= 17 && M <= 32 && K % 64 == 0 && K <= 8192 && N % 32 == 0 && wc.size(1) * 64 == K &&
                wc.size(0) * 16 >= N && tab.size(0) == wc.size(0), "sk3l cpx: unsupported shape");
    auto out = torch::empty({M, N}, x.options());
    switch ((int)el * 1000 + (int)s * 10 + (int)minb) {
        case 7161: launch_cpx<16, 1, 7>(wc, tab, x, out, M, N, K); break;
        default: TORCH_CHECK(false, "sk3l cpx: no kernel for s ", s, " minb ", minb, " el ", el);
    }
    return out;
}

}  // namespace skr3l

torch::Tensor sk3l_cw2(torch::Tensor x, torch::Tensor wc, torch::Tensor tab, int64_t n, int64_t s, int64_t nbuf, int64_t minb,
                       int64_t el) {
    return skr3l::cw2(x, wc, tab, n, s, nbuf, minb, el);
}

torch::Tensor sk3l_cpx(torch::Tensor x, torch::Tensor wc, torch::Tensor tab, int64_t n, int64_t s, int64_t minb, int64_t el) {
    return skr3l::cpx(x, wc, tab, n, s, minb, el);
}
"""

_sk3l = load_inline("okc_skinny_r3esc_v8", SK3L_CPP, cuda_sources=SK3L_CUDA, functions=["sk3l_cw2", "sk3l_cpx"],
                    extra_cuda_cflags=["-O3"], verbose=False)

_skinny3e_prev_run = run
_skinny3e_prev_default = default
SKINNY3E_PREV_CONFIG = dict(CONFIG)


def run(data, state, cfg):
    if cfg["path"] in ("cw2l", "cpxl"):          # s22: r14's cw2_k / cpx_k with the escape copies placed by cfg["el"]
        x, layer, n = data["x"], data["config"]["layer"], data["config"]["n"]
        c = state["skc"].get(layer)
        m = x.shape[0]
        if cfg["path"] == "cw2l" and c is not None and 9 <= m <= 16 and n % 32 == 0 and n <= c[0].shape[0] * 16:
            return _sk3l.sk3l_cw2(x, c[0], c[1], n, cfg["s"], cfg["nbuf"], cfg["minb"], cfg["el"])
        if cfg["path"] == "cpxl" and c is not None and 17 <= m <= 32 and n % 32 == 0 and n <= c[0].shape[0] * 16:
            return _sk3l.sk3l_cpx(x, c[0], c[1], n, cfg["s"], cfg["minb"], cfg["el"])
        return _skinny3e_prev_run(data, state, SKINNY3E_PREV_CONFIG.get((layer, m)) or _skinny3e_prev_default(m, layer))
    return _skinny3e_prev_run(data, state, cfg)


def W2L(s, nbuf, minb, el):
    return {"path": "cw2l", "s": s, "nbuf": nbuf, "minb": minb, "el": el}


def PXL(s, minb, el):
    return {"path": "cpxl", "s": s, "minb": minb, "el": el}


# ---- skinny's round-3 escape fix (s30): pooler at 17-32 tokens on r14's 12-bit cpx_k with the
# escape-x gathers after each warp's stream (EL 7)
SKINNY3E = {
    ("pooler", 32): PXL(16, 1, 7),       # s30: 17.57 vs r14's BF16 wide 17.93, cpx as r14 18.28
}
CONFIG = {**CONFIG, **SKINNY3E}


def default(m, layer):                   # 17-31 / 9-15 tokens take the scored entry; anything else: sk_r3's choice
    if layer != "router" and 8 < m <= 32:
        near = 16 if m <= 16 else 32
        if (layer, near) in SKINNY3E:
            return SKINNY3E[(layer, near)]
    return _skinny3e_prev_default(m, layer)


# ==== tile's round-4 section (from lab/tile/tl_r4.py) ========================================
# ==== tile's round-4 section (from lab/tile/tl_r4.py) ========================================
# ---- tile lab, round 4: cuBLASLt configurations from an exhaustive offline search, lab/notebook/tile.md --------
# kernels/lab/tile/lt_search.py (lt_worker.py, module okc_tile_ltsearch_v3) timed, judge-style, every cuBLASLt
# candidate of each 32-256-token BF16 shape: the heuristic's lists (every SM-count target and reduction mask, and the
# heuristic limited to each of the 20 algo IDs), every configuration that cublasLtMatmulAlgoCheck accepts of every
# algo ID (tiles in range x stages x split-k and reduction x swizzle x custom option x inner shape x cluster shape),
# and one-attribute-at-a-time refinements of the leaders, in two operand orders: W as A as stored ([N, K], op T) or a
# repacked W^T ([K, N], op N; a lossless repack made in prepare()). This section runs the shapes where a configuration
# beat r17's kernel: a host-only module builds the descriptors and the algo from the config (algo id, tile, stages,
# split-k, reduction scheme, swizzle, custom option, inner shape, cluster shape), checks it with
# cublasLtMatmulAlgoCheck, and calls cublasLtMatmul on torch's current stream (graph-capturable; the workspace is
# allocated once in prepare()). The cuBLASLt entry points come from the libcublasLt that torch has already loaded
# (dlopen RTLD_NOLOAD + dlsym), so the module links nothing and runs the library SGLang's own call runs. prepare()
# checks every routed config against F.linear on random x; a config that fails AlgoCheck or the check (another
# cuBLAS, another GPU) falls back to r17's kernel for that shape.

TL4_CPP = ("int64_t tl4_plan(int64_t order, int64_t m, int64_t n, int64_t k, int64_t algo, int64_t tile, int64_t stages,"
           " int64_t splitk, int64_t red, int64_t swz, int64_t custom, int64_t inner, int64_t cluster);\n"
           "int64_t tl4_ws(int64_t plan);\n"
           "torch::Tensor tl4_run(int64_t plan, torch::Tensor x, torch::Tensor w, torch::Tensor ws);")
TL4_CUDA = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cublasLt.h>
#include <dlfcn.h>
#include <cstring>

namespace okc_tile4 {

struct Api {
    decltype(&cublasLtCreate) create = nullptr;
    decltype(&cublasLtMatmulDescCreate) desc_create = nullptr;
    decltype(&cublasLtMatmulDescSetAttribute) desc_set = nullptr;
    decltype(&cublasLtMatrixLayoutCreate) layout_create = nullptr;
    decltype(&cublasLtMatrixLayoutSetAttribute) layout_set = nullptr;
    decltype(&cublasLtMatmulAlgoInit) algo_init = nullptr;
    decltype(&cublasLtMatmulAlgoConfigSetAttribute) algo_set = nullptr;
    decltype(&cublasLtMatmulAlgoCheck) algo_check = nullptr;
    decltype(&cublasLtMatmul) matmul = nullptr;
    bool ok = false;
    bool tried = false;
};
static Api g_api;
static cublasLtHandle_t g_h = nullptr;

static void* sym(void* h, const char* name) { return h ? dlsym(h, name) : nullptr; }

static bool api() {
    if (g_api.tried) return g_api.ok;
    g_api.tried = true;
    void* h = dlopen("libcublasLt.so.13", RTLD_NOW | RTLD_NOLOAD);
    if (!h) h = dlopen("libcublasLt.so.13", RTLD_NOW);
    if (!h) return false;
    g_api.create = (decltype(&cublasLtCreate))sym(h, "cublasLtCreate");
    g_api.desc_create = (decltype(&cublasLtMatmulDescCreate))sym(h, "cublasLtMatmulDescCreate");
    g_api.desc_set = (decltype(&cublasLtMatmulDescSetAttribute))sym(h, "cublasLtMatmulDescSetAttribute");
    g_api.layout_create = (decltype(&cublasLtMatrixLayoutCreate))sym(h, "cublasLtMatrixLayoutCreate");
    g_api.layout_set = (decltype(&cublasLtMatrixLayoutSetAttribute))sym(h, "cublasLtMatrixLayoutSetAttribute");
    g_api.algo_init = (decltype(&cublasLtMatmulAlgoInit))sym(h, "cublasLtMatmulAlgoInit");
    g_api.algo_set = (decltype(&cublasLtMatmulAlgoConfigSetAttribute))sym(h, "cublasLtMatmulAlgoConfigSetAttribute");
    g_api.algo_check = (decltype(&cublasLtMatmulAlgoCheck))sym(h, "cublasLtMatmulAlgoCheck");
    g_api.matmul = (decltype(&cublasLtMatmul))sym(h, "cublasLtMatmul");
    g_api.ok = g_api.create && g_api.desc_create && g_api.desc_set && g_api.layout_create && g_api.layout_set &&
               g_api.algo_init && g_api.algo_set && g_api.algo_check && g_api.matmul;
    if (g_api.ok && g_api.create(&g_h) != CUBLAS_STATUS_SUCCESS) g_api.ok = false;
    return g_api.ok;
}

struct Plan {
    cublasLtMatmulDesc_t op;
    cublasLtMatrixLayout_t A, B, C;
    cublasLtMatmulAlgo_t algo;
    int order;
    int64_t m, n, k;
    size_t ws;
};
static Plan g_plans[512];          // plans live for the process (no STL containers in this file: nvcc 13's front
static int64_t g_nplans = 0;       // end hit an internal error on an STL destructor in round 4's search module)

}  // namespace okc_tile4

int64_t tl4_plan(int64_t order, int64_t m, int64_t n, int64_t k, int64_t algo, int64_t tile_id, int64_t stages,
                 int64_t splitk, int64_t red_s, int64_t swz_s, int64_t custom, int64_t inner_s, int64_t cluster) {
    using namespace okc_tile4;
    if (!api()) return -1000;
    if (order < 0 || order > 1 || g_nplans >= 512) return -1001;
    Plan p;
    p.order = (int)order;
    p.m = m;
    p.n = n;
    p.k = k;
    if (g_api.desc_create(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return -1002;
    // C = out^T viewed [N, M] col-major; B = x ([M, K] row-major = [K, M] col-major, op N); A = W ([N, K] row-major
    // = [K, N] col-major, op T) for order 0, or the repacked W^T ([K, N] row-major = [N, K] col-major, op N) for 1.
    cublasOperation_t ta = order == 0 ? CUBLAS_OP_T : CUBLAS_OP_N, tb = CUBLAS_OP_N;
    g_api.desc_set(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
    g_api.desc_set(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
    if (order == 0) {
        if (g_api.layout_create(&p.A, CUDA_R_16BF, (uint64_t)k, (uint64_t)n, k) != CUBLAS_STATUS_SUCCESS) return -1003;
    } else {
        if (g_api.layout_create(&p.A, CUDA_R_16BF, (uint64_t)n, (uint64_t)k, n) != CUBLAS_STATUS_SUCCESS) return -1003;
    }
    if (g_api.layout_create(&p.B, CUDA_R_16BF, (uint64_t)k, (uint64_t)m, k) != CUBLAS_STATUS_SUCCESS) return -1004;
    if (g_api.layout_create(&p.C, CUDA_R_16BF, (uint64_t)n, (uint64_t)m, n) != CUBLAS_STATUS_SUCCESS) return -1005;
    if (g_api.algo_init(g_h, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF,
                        (int)algo, &p.algo) != CUBLAS_STATUS_SUCCESS) return -1006;
    uint32_t tile = (uint32_t)tile_id, stage = (uint32_t)stages, red = (uint32_t)red_s, swz = (uint32_t)swz_s;
    uint32_t cust = (uint32_t)custom;
    int32_t sk = (int32_t)splitk;
    uint16_t inner = (uint16_t)inner_s, cl = (uint16_t)cluster;
    g_api.algo_set(&p.algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile));
    g_api.algo_set(&p.algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stage, sizeof(stage));
    g_api.algo_set(&p.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk));
    g_api.algo_set(&p.algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof(red));
    g_api.algo_set(&p.algo, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &swz, sizeof(swz));
    g_api.algo_set(&p.algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &cust, sizeof(cust));
    g_api.algo_set(&p.algo, CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, &inner, sizeof(inner));
    g_api.algo_set(&p.algo, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &cl, sizeof(cl));
    cublasLtMatmulHeuristicResult_t r;
    std::memset(&r, 0, sizeof(r));
    cublasStatus_t st = g_api.algo_check(g_h, p.op, p.A, p.B, p.C, p.C, &p.algo, &r);
    if (st != CUBLAS_STATUS_SUCCESS) return -(int64_t)st - 1;
    p.ws = r.workspaceSize;
    g_plans[g_nplans] = p;
    return g_nplans++;
}

int64_t tl4_ws(int64_t plan) {
    using namespace okc_tile4;
    TORCH_CHECK(plan >= 0 && plan < g_nplans, "tl4: bad plan");
    return (int64_t)g_plans[plan].ws;
}

torch::Tensor tl4_run(int64_t plan, torch::Tensor x, torch::Tensor w, torch::Tensor ws) {
    using namespace okc_tile4;
    TORCH_CHECK(plan >= 0 && plan < g_nplans, "tl4: bad plan");
    Plan& p = g_plans[plan];
    TORCH_CHECK(x.size(0) == p.m && x.size(1) == p.k && x.is_contiguous() && w.is_contiguous(), "tl4: shapes");
    auto out = torch::empty({p.m, p.n}, x.options());
    float alpha = 1.f, beta = 0.f;
    cublasStatus_t st = g_api.matmul(g_h, p.op, &alpha, w.data_ptr(), p.A, x.data_ptr(), p.B, &beta, out.data_ptr(),
                                     p.C, out.data_ptr(), p.C, &p.algo, ws.data_ptr(), (size_t)ws.numel(),
                                     c10::cuda::getCurrentCUDAStream());
    TORCH_CHECK(st == CUBLAS_STATUS_SUCCESS, "tl4: cublasLtMatmul status ", (int)st);
    return out;
}
"""
_tl4 = load_inline("okc_tile_lt_v1", TL4_CPP, cuda_sources=TL4_CUDA, functions=["tl4_plan", "tl4_ws", "tl4_run"],
                   extra_cuda_cflags=["-O3"], verbose=False)

_TL4_WS = 64 << 20                # cuBLASLt workspace (bytes), allocated in prepare()

# (layer, scored m) -> cuBLASLt config: order 0 = W as stored, 1 = repacked W^T; cfg = [algo id, tile, stages,
# split-k, reduction scheme, swizzle, custom option, inner shape, cluster shape] (cublasLt.h enum values)
TL4_CONFIG = {
    ('pooler', 256): {'path': 'lt4', 'near': 256, 'order': 1, 'cfg': [66, 18, 35, 1, 0, 0, 0, 0, 2]},
    ('pooler', 128): {'path': 'lt4', 'near': 128, 'order': 1, 'cfg': [66, 15, 35, 1, 0, 0, 4, 0, 5]},
    ('qkv_gate', 256): {'path': 'lt4', 'near': 256, 'order': 0, 'cfg': [66, 124, 35, 1, 0, 0, 0, 0, 2]},
    ('unpooler', 256): {'path': 'lt4', 'near': 256, 'order': 1, 'cfg': [66, 20, 35, 1, 0, 0, 4, 0, 5]},
    ('unpooler', 128): {'path': 'lt4', 'near': 128, 'order': 1, 'cfg': [66, 18, 35, 1, 0, 0, 0, 0, 2]},
    ('o', 256): {'path': 'lt4', 'near': 256, 'order': 1, 'cfg': [66, 21, 35, 1, 0, 0, 4, 0, 2]},
    ('o', 128): {'path': 'lt4', 'near': 128, 'order': 1, 'cfg': [66, 18, 35, 1, 0, 0, 4, 0, 2]},
    ('o', 32): {'path': 'lt4', 'near': 32, 'order': 1, 'cfg': [66, 16, 35, 1, 0, 0, 5, 0, 4]},
}

# (layer, scored m) -> one of r17's quack configs (tl_r3's subclass, path t3) run on the same N-major W^T instead
# (path "t3w": A = W^T viewed [N, K] with strides (1, N), so quack compiles an m-major A operand; probe 15:56)
TL4_T3W = {
    ('qkv_gate', 128): {'path': 't3w', 'near': 128, 'swap': 1, 'tm': 64, 'tn': 128, 'pp': 0, 'split': 3, 'cm': 4, 'mode': 'sepx', 'hw': 1},
}

_tile4_prev_prepare = prepare
_tile4_prev_run = run
_tile4_prev_default = default
TILE4_PREV_CONFIG = dict(CONFIG)


def _tl4_plan(state, layer, m, n, k, cfg):
    key = (layer, m, n, cfg["order"], tuple(cfg["cfg"]))
    p = state["tl4_plans"].get(key)
    if p is None:
        p = int(_tl4.tl4_plan(cfg["order"], m, n, k, *[int(v) for v in cfg["cfg"]]))
        if p >= 0 and _tl4.tl4_ws(p) > state["tl4_ws"].numel():
            p = -2000
        state["tl4_plans"][key] = p
    return p


def _tl4_call(data, state, cfg):
    """out = x @ W^T on the cuBLASLt config, or None when it cannot run here (the caller falls back)."""
    x, layer, n = data["x"], data["config"]["layer"], data["config"]["n"]
    w = state["w"][layer][0]
    m, k = x.shape
    if n != w.shape[0] or not x.is_contiguous() or x.data_ptr() % 16:
        return None
    p = _tl4_plan(state, layer, m, n, k, cfg)
    if p < 0:
        return None
    return _tl4.tl4_run(p, x, state["tl4_wt"][layer] if cfg["order"] == 1 else w, state["tl4_ws"])


def _tl4_t3w(data, state, cfg):
    """r17's quack path (_t3_call) with W^T as the A operand."""
    layer = data["config"]["layer"]
    st = dict(state)
    st["w"] = dict(state["w"])
    st["w"][layer] = (state["tl4_wt"][layer].t(), None)
    return _t3_call(data, st, dict(cfg, path="t3"))


def prepare(weights):
    state = _tile4_prev_prepare(weights)
    dev = weights["qkv_gate"].device
    state["tl4_ws"] = torch.empty(_TL4_WS, dtype=torch.uint8, device=dev)
    state["tl4_plans"], state["tl4_wt"], state["tl4_ok"] = {}, {}, {}
    gen = torch.Generator(device=dev).manual_seed(4004)
    for (layer, m), cfg in TL4_CONFIG.items():     # plan, run and check every routed config; failures fall back
        ok = False
        try:
            w = state["w"][layer][0]
            if cfg["order"] == 1 and layer not in state["tl4_wt"]:
                state["tl4_wt"][layer] = w.t().contiguous()      # lossless repack: W^T, N-major
            x = torch.randn((m, w.shape[1]), generator=gen, device=dev).to(torch.bfloat16)
            data = {"x": x, "config": {"m": m, "n": w.shape[0], "k": w.shape[1], "layer": layer}}
            out = _tl4_call(data, state, cfg)
            if out is not None:
                ref = torch.nn.functional.linear(x, w).float()
                err = float((out.float() - ref).norm() / ref.norm())
                ok = err < 2e-3
                if not ok:
                    print(f"tile4: {layer} m{m} config off by {err:.2e}; previous kernel used", flush=True)
            else:
                print(f"tile4: {layer} m{m} config not accepted here; previous kernel used", flush=True)
        except Exception as e:
            print(f"tile4: {layer} m{m} unavailable ({type(e).__name__}: {str(e)[:200]}); previous kernel used",
                  flush=True)
        state["tl4_ok"][(layer, m)] = ok
    for (layer, m), cfg in TL4_T3W.items():        # the same check for the quack configs on W^T
        ok = False
        try:
            w = state["w"][layer][0]
            if state.get("t3_ok"):
                if layer not in state["tl4_wt"]:
                    state["tl4_wt"][layer] = w.t().contiguous()
                x = torch.randn((m, w.shape[1]), generator=gen, device=dev).to(torch.bfloat16)
                data = {"x": x, "config": {"m": m, "n": w.shape[0], "k": w.shape[1], "layer": layer}}
                for _ in range(2):
                    out = _tl4_t3w(data, state, cfg)
                ref = torch.nn.functional.linear(x, w).float()
                err = float((out.float() - ref).norm() / ref.norm())
                ok = err < 2e-3
                if not ok:
                    print(f"tile4: {layer} m{m} quack on W^T off by {err:.2e}; previous kernel used", flush=True)
        except Exception as e:
            print(f"tile4: {layer} m{m} quack on W^T unavailable ({type(e).__name__}: {str(e)[:200]}); previous kernel"
                  " used", flush=True)
        state["tl4_ok"][(layer, m)] = ok
    torch.cuda.synchronize()
    return state


def run(data, state, cfg):
    if cfg["path"] == "t3w":
        if state.get("t3_ok") and state.get("tl4_ok", {}).get((data["config"]["layer"], cfg["near"])):
            return _tl4_t3w(data, state, cfg)
        m, layer = data["x"].shape[0], data["config"]["layer"]
        cfg = TILE4_PREV_CONFIG.get((layer, m)) or _tile4_prev_default(m, layer)
    if cfg["path"] == "lt4":
        if state.get("tl4_ok", {}).get((data["config"]["layer"], cfg["near"])):
            out = _tl4_call(data, state, cfg)
            if out is not None:
                return out
        m, layer = data["x"].shape[0], data["config"]["layer"]
        cfg = TILE4_PREV_CONFIG.get((layer, m)) or _tile4_prev_default(m, layer)
    return _tile4_prev_run(data, state, cfg)


CONFIG = {**TILE4_PREV_CONFIG, **TL4_T3W, **TL4_CONFIG}


def default(m, layer):
    if layer != "router" and 16 < m <= 256 and not 32 < m <= 64:   # nearby token counts: the scored size's config
        near = 32 if m <= 32 else 128 if m <= 128 else 256
        if (layer, near) in TL4_CONFIG:
            return dict(TL4_CONFIG[(layer, near)])
        if (layer, near) in TL4_T3W:
            return dict(TL4_T3W[(layer, near)])
    return _tile4_prev_default(m, layer)


def kernel_fn(data, state):
    m, layer = data["config"]["m"], data["config"]["layer"]
    return run(data, state, CONFIG.get((layer, m)) or default(m, layer))


# ==== compress's round-4 section (from lab/compress/c_r4g.py) ========================================
# ==== compress's round-4 section 2 (lab/compress/c_r4d.py, built by kernels/lab/compress/build_c4.py) ========
# Adds one module (okc_compress_c12p_v6) after the section above: the 12-bit planes with their escapes as
# W-domain patch words, 9-32 tokens (lab/notebook/compress.md, round 4). Saved names _compress4p_prev_*.
# ---- compress lab, round 4: 12-bit planes with the escapes as rare W-domain patches, 9-32 tokens (compress.md) ----
# The 12-bit format's 16-exponent window leaves ~1e-4 of the weights outside (~0.1 a 1,024-weight group); the round-2
# format corrects each in the epilogue from an FP32 table, which at 16-32 tokens costs an x gather per entry and token
# (skinny s24: 1.4-1.8 us of a 32-token 67 MB shape). Here the same 12-bit planes (ccompress) carry, per 16 x 64 group,
# P = 2 patch words: valid << 31 | lane << 21 | piece << 19 | value index << 16 | the escape's scaled BF16 bits, which
# replace the decoded value in that lane's A register (the main code holds +-2^-15 there). Every lane reads its group's
# two words (one broadcast 8-byte load) and, only when one is set (~10% of groups, a warp-uniform branch), runs the
# patched copy of the decode. A third escape in a group, or one whose scaled value is not a normal BF16 (subnormal
# weights), stays in the FP32 table (<= 16 entries a block, else the layer stays on r17). c12px_k / c12w2_k are r14's
# cpx_k / cw2_k (skinny's, with the escape-x gathers after the stream, EL 7) with the patch words added. prepare()
# rebuilds every weight in FP64 (planes + patches + table) and checks this module's decoder against the reference.

C12P_CPP = ("torch::Tensor c12px(torch::Tensor x, torch::Tensor wc, torch::Tensor pat, torch::Tensor tab, int64_t n,"
            " int64_t s, int64_t minb, int64_t ps);\n"
            "torch::Tensor c12w2(torch::Tensor x, torch::Tensor wc, torch::Tensor pat, torch::Tensor tab, int64_t n,"
            " int64_t s, int64_t nbuf, int64_t minb, int64_t ps);\n"
            "torch::Tensor c12pdec(torch::Tensor wc, torch::Tensor pat);")

C12P_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace okc_compress_c12p_v6 {

constexpr int CAP = 16;                 // FP32 table entries a block at most (these planes)
constexpr int TWMAX = 8 + 2 * CAP;      // int32 words of a block's table at most

__device__ __forceinline__ void mma16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
    return r;
}

// compress's dec8 (mode 0)
__device__ __forceinline__ void dec8(uint32_t l0, uint32_t l1, uint32_t n, uint32_t (&a)[4]) {
    const uint32_t hlo = (n & 0x87878787u) | 0x38383838u;
    const uint32_t hhi = (__funnelshift_r(n, n, 4) & 0x87878787u) | 0x38383838u;
    a[0] = prmt(l0, hlo, 0x5140u);
    a[1] = prmt(l0, hlo, 0x7362u);
    a[2] = prmt(l1, hhi, 0x5140u);
    a[3] = prmt(l1, hhi, 0x7362u);
}

// A patch word for piece J of this lane: value index v sits in register v >> 1, half v & 1. Scalars and selects only
// (v1's array form left a 16-byte local frame in the kernels).
template <int J>
__device__ __forceinline__ void patch12(uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint32_t pw, int lane) {
    const bool hit = (pw >> 31) != 0u && (int)((pw >> 21) & 31u) == lane && (int)((pw >> 19) & 3u) == J;
    const uint32_t v = (pw >> 16) & 7u, sh = (v & 1u) << 4;
    const uint32_t keep = ~(0xFFFFu << sh), val = (pw & 0xFFFFu) << sh;
    const uint32_t r = v >> 1;
    a0 = (hit && r == 0u) ? ((a0 & keep) | val) : a0;
    a1 = (hit && r == 1u) ? ((a1 & keep) | val) : a1;
    a2 = (hit && r == 2u) ? ((a2 & keep) | val) : a2;
    a3 = (hit && r == 3u) ? ((a3 & keep) | val) : a3;
}

// compress's dec8 for piece J of a lane's three uint4, into scalars
template <int J>
__device__ __forceinline__ void dec8p(const uint4 (&w)[3], uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
    const uint32_t l0 = J == 0 ? w[0].x : J == 1 ? w[0].z : J == 2 ? w[1].x : w[1].z;
    const uint32_t l1 = J == 0 ? w[0].y : J == 1 ? w[0].w : J == 2 ? w[1].y : w[1].w;
    const uint32_t n = J == 0 ? w[2].x : J == 1 ? w[2].y : J == 2 ? w[2].z : w[2].w;
    const uint32_t hlo = (n & 0x87878787u) | 0x38383838u;
    const uint32_t hhi = (__funnelshift_r(n, n, 4) & 0x87878787u) | 0x38383838u;
    a0 = prmt(l0, hlo, 0x5140u);
    a1 = prmt(l0, hlo, 0x7362u);
    a2 = prmt(l1, hhi, 0x5140u);
    a3 = prmt(l1, hhi, 0x7362u);
}

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async4(void* smem, const void* gmem) {
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async8(void* smem, const void* gmem) {
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" :: "r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_all;\n" ::: "memory"); }
__device__ __forceinline__ void bar_pair(int id) { asm volatile("bar.sync %0, 64;\n" :: "r"(id) : "memory"); }

// x[t][k] of every FP32 table entry of one row block, token t = lane, into shared memory (warps 0 and 1, after their
// stream: skinny's EL 7)
template <int TOK>
__device__ __forceinline__ void esc_x(const int* tb, uint32_t* xse, const __nv_bfloat16* __restrict__ x, int M, int K,
                                      int lane) {
    cp_async_wait_all();
    __syncwarp();
    const int cnt = tb[0];
    if (lane < M)
        for (int e = 0; e < cnt; ++e) cp_async4(&xse[e * TOK + lane], x + (size_t)lane * K + (tb[8 + 2 * e] & 8190));
}

// ---- 17-32 tokens: r14's cpx_k (pairs of warps swap x halves) with the patch words ------------------------------
__device__ __forceinline__ void ldw3p(uint4 (&a)[3], uint2& p, const uint4* __restrict__ ap,
                                      const uint2* __restrict__ pp, int grp) {
#pragma unroll
    for (int c = 0; c < 3; ++c) a[c] = __ldcs(ap + ((size_t)grp * 3 + c) * 32);
    p = __ldg(pp + grp);
}

__device__ __forceinline__ void ldw3(uint4 (&a)[3], const uint4* __restrict__ ap, int grp) {
#pragma unroll
    for (int c = 0; c < 3; ++c) a[c] = __ldcs(ap + ((size_t)grp * 3 + c) * 32);
}

// PS 1: a warp's patch words for its whole k stretch (<= 32 groups) staged in shared memory at the start (one 8-byte
// cp.async a group), read back as a broadcast LDS.64 a group: no registers held for them across the pipeline and no
// global load in the loop.
__device__ __forceinline__ void stage_pw(uint2* pws, const uint2* __restrict__ pp, int g0, int n, int lane) {
    for (int i = lane; i < n; i += 32) cp_async8(&pws[i], pp + g0 + i);
}

template <int RB>
__device__ __forceinline__ void ldx_own(uint4 (&xh)[2][2], const __nv_bfloat16* __restrict__ x, int M, int K, int grp,
                                        int g, int q) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int m = (2 * RB + h) * 8 + g;
        if (m < M) {
            const uint4* xr = reinterpret_cast<const uint4*>(x + (size_t)m * K + (size_t)grp * 64 + 16 * q);
            xh[h][0] = __ldg(xr);
            xh[h][1] = __ldg(xr + 1);
        } else {
            xh[h][0] = make_uint4(0u, 0u, 0u, 0u);
            xh[h][1] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

template <int RB, bool PAT>
__device__ __forceinline__ void mma_pair12(float (&d)[4][4], const uint4 (&a)[3], const uint2& p, int lane,
                                           const uint4 (&xh)[2][2], const uint4 (&xp)[2][2]) {
    uint32_t w0, w1, w2, w3;
#define C12_PIECE(J)                                                                                 \
    dec8p<J>(a, w0, w1, w2, w3);                                                                     \
    if (PAT) { patch12<J>(w0, w1, w2, w3, p.x, lane); patch12<J>(w0, w1, w2, w3, p.y, lane); }       \
    _Pragma("unroll") for (int mt = 0; mt < 4; ++mt) {                                               \
        const uint4& c = (mt / 2 == RB) ? xh[mt & 1][J >> 1] : xp[mt & 1][J >> 1];                   \
        mma16816(d[mt], w0, w1, w2, w3, (J & 1) ? c.z : c.x, (J & 1) ? c.w : c.y);                   \
    }
    C12_PIECE(0) C12_PIECE(1) C12_PIECE(2) C12_PIECE(3)
#undef C12_PIECE
}

template <int RB, int PS>
__device__ __forceinline__ void c12px_main(float (&d)[4][4], const uint4* __restrict__ ap, const uint2* __restrict__ pp,
                                           const uint2* pws, const __nv_bfloat16* __restrict__ x, int M, int K, int g0,
                                           int n, int g, int q, int lane, uint4* xsp, int bar) {
    uint4 wb[2][3];
    uint2 pb[2];
    uint4 xh[2][2][2];
    if (n > 0) {
        if (PS) ldw3(wb[0], ap, g0);
        else ldw3p(wb[0], pb[0], ap, pp, g0);
        ldx_own<RB>(xh[0], x, M, K, g0, g, q);
    }
    for (int i = 0; i < n; i += 2) {
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            if (i + u < n) {
                if (i + u + 1 < n) {                                   // the next group is on the way ...
                    if (PS) ldw3(wb[u ^ 1], ap, g0 + i + u + 1);
                    else ldw3p(wb[u ^ 1], pb[u ^ 1], ap, pp, g0 + i + u + 1);
                    ldx_own<RB>(xh[u ^ 1], x, M, K, g0 + i + u + 1, g, q);
                }
                uint4* slot = xsp + (size_t)u * (4 * 2 * 32);          // [tile][2][lane]; slot = group parity
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    slot[((2 * RB + h) * 2 + 0) * 32 + lane] = xh[u][h][0];
                    slot[((2 * RB + h) * 2 + 1) * 32 + lane] = xh[u][h][1];
                }
                bar_pair(bar);                                         // ... the partner's half of this one is in
                uint4 xp[2][2];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    xp[h][0] = slot[((2 * (1 - RB) + h) * 2 + 0) * 32 + lane];
                    xp[h][1] = slot[((2 * (1 - RB) + h) * 2 + 1) * 32 + lane];
                }
                const uint2 p = PS ? pws[i + u] : pb[u];
                if (p.x | p.y) mma_pair12<RB, true>(d, wb[u], p, lane, xh[u], xp);   // ~10% of groups
                else mma_pair12<RB, false>(d, wb[u], p, lane, xh[u], xp);
            }
        }
    }
}

template <int S2, int MINB, int PS>
__global__ void __launch_bounds__(S2 * 32, MINB) c12px_k(const uint4* __restrict__ wc, const uint2* __restrict__ pat,
                                                      const int* __restrict__ tabg, const __nv_bfloat16* __restrict__ x,
                                                      __nv_bfloat16* __restrict__ out, int M, int N, int K, int TWg) {
    constexpr int KSW = S2 / 2, E = 16, TOK = 32;
    extern __shared__ __align__(16) float red[];   // [S2][E][32]; tab [2][TWMAX]; xs [2][CAP][TOK]; xch [KSW][2][4][2][32]
    int* tab = reinterpret_cast<int*>(red + S2 * E * 32);
    uint32_t* xs = reinterpret_cast<uint32_t*>(tab + 2 * TWMAX);
    uint4* xch = reinterpret_cast<uint4*>(xs + 2 * CAP * TOK);
    uint2* pwsa = reinterpret_cast<uint2*>(xch + KSW * 2 * 4 * 2 * 32);   // PS 1: [S2][32] patch words
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, q = lane & 3;
    const int rb = warp & 1, ks = warp >> 1;
    const int KG = K / 64, g0 = ks * KG / KSW, n = (ks + 1) * KG / KSW - g0;
    const size_t blk = (size_t)blockIdx.x * 2 + rb;
    const uint4* ap = wc + blk * KG * 96 + lane;
    const uint2* pp = pat + blk * KG;
    if (warp < 2 && lane * 4 < TWg)
        cp_async16(&tab[warp * TWMAX + lane * 4], tabg + ((size_t)blockIdx.x * 2 + warp) * TWg + lane * 4);
    uint2* pws = pwsa + warp * 32;
    if (PS) {
        stage_pw(pws, pp, g0, n, lane);
        cp_async_wait_all();
        __syncwarp();
    }
    float d[4][4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) d[mt][0] = d[mt][1] = d[mt][2] = d[mt][3] = 0.0f;
    uint4* xsp = xch + (size_t)ks * 2 * 4 * 2 * 32;
    if (rb == 0) c12px_main<0, PS>(d, ap, pp, pws, x, M, K, g0, n, g, q, lane, xsp, 1 + ks);
    else c12px_main<1, PS>(d, ap, pp, pws, x, M, K, g0, n, g, q, lane, xsp, 1 + ks);
    if (warp < 2) esc_x<TOK>(tab + warp * TWMAX, xs + warp * CAP * TOK, x, M, K, lane);
#pragma unroll
    for (int mt = 0; mt < 4; ++mt)
#pragma unroll
        for (int c = 0; c < 4; ++c) red[(warp * E + mt * 4 + c) * 32 + lane] = d[mt][c];
    if (warp < 2) cp_async_wait_all();
    __syncthreads();
    for (int ee = warp; ee < 2 * E; ee += S2) {                   // entry ee: row block ee / E, (mt, c) from ee % E
        const int r = ee / E, e = ee - r * E;
        float t = 0.0f;
#pragma unroll
        for (int k2 = 0; k2 < KSW; ++k2) t += red[((k2 * 2 + r) * E + e) * 32 + lane];
        const int c = e & 3, mt = e >> 2;
        const int row = g + ((c & 2) ? 8 : 0);
        const int m = mt * 8 + 2 * q + (c & 1);
        if (m < M) {
            const int* tb = tab + r * TWMAX;
            const unsigned char* off = reinterpret_cast<const unsigned char*>(tb + 2);
            const int e1 = off[row + 1];
            for (int k3 = off[row]; k3 < e1; ++k3) {
                const int code = tb[8 + 2 * k3];
                const uint32_t xw = xs[(r * CAP + k3) * TOK + m];
                const float xf = __uint_as_float((code & 1) ? (xw & 0xffff0000u) : (xw << 16));
                t = fmaf(xf, __int_as_float(tb[9 + 2 * k3]), t);
            }
            out[(size_t)m * N + ((size_t)blockIdx.x * 2 + r) * 16 + row] = __float2bfloat16(t * __int_as_float(tb[1]));
        }
    }
}

template <int S2, int MINB, int PS>
void launch_px(const torch::Tensor& wc, const torch::Tensor& pat, const torch::Tensor& tab, const torch::Tensor& x,
               torch::Tensor& out, int M, int N, int K, int TWg) {
    TORCH_CHECK(!PS || (K / 64 + S2 / 2 - 1) / (S2 / 2) <= 32, "c12px: PS 1 stages at most 32 groups a warp");
    const int smem = S2 * 16 * 32 * 4 + 2 * TWMAX * 4 + 2 * CAP * 32 * 4 + (S2 / 2) * 2 * 4 * 2 * 32 * 16 + (PS ? S2 * 32 * 8 : 0);
    auto kern = c12px_k<S2, MINB, PS>;
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    kern<<<N / 32, S2 * 32, smem, at::cuda::getCurrentCUDAStream()>>>(
        (const uint4*)wc.data_ptr(), (const uint2*)pat.data_ptr(), tab.data_ptr<int>(),
        (const __nv_bfloat16*)x.data_ptr(), (__nv_bfloat16*)out.data_ptr(), M, N, K, TWg);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ---- 9-16 tokens: r14's cw2_k (each warp both row blocks, one set of x) with the patch words ---------------------
template <int MT>
struct C2P {
    uint4 a[2][3];
    uint2 p[2];
    uint4 b[MT][2];
};

template <int MT, int PS>
__device__ __forceinline__ void c2p_load(C2P<MT>& bt, const uint4* __restrict__ ap, size_t bstride,
                                         const uint2* __restrict__ pp, int KG, const __nv_bfloat16* __restrict__ x,
                                         int M, int K, int grp, int g, int q) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int c = 0; c < 3; ++c) bt.a[r][c] = __ldcs(ap + r * bstride + ((size_t)grp * 3 + c) * 32);
        if (!PS) bt.p[r] = __ldg(pp + r * KG + grp);
    }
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

template <int MT, bool PAT>
__device__ __forceinline__ void c2p_mma1(float (&d)[MT][4], const uint4 (&a)[3], const uint2& p, int lane,
                                         const uint4 (&b)[MT][2]) {
    uint32_t w0, w1, w2, w3;
#define C12_PIECE(J)                                                                                 \
    dec8p<J>(a, w0, w1, w2, w3);                                                                     \
    if (PAT) { patch12<J>(w0, w1, w2, w3, p.x, lane); patch12<J>(w0, w1, w2, w3, p.y, lane); }       \
    _Pragma("unroll") for (int mt = 0; mt < MT; ++mt)                                                \
        mma16816(d[mt], w0, w1, w2, w3, (J & 1) ? b[mt][J >> 1].z : b[mt][J >> 1].x,                 \
                 (J & 1) ? b[mt][J >> 1].w : b[mt][J >> 1].y);
    C12_PIECE(0) C12_PIECE(1) C12_PIECE(2) C12_PIECE(3)
#undef C12_PIECE
}

template <int MT, int S, int NBUF, int MINB, int PS>
__global__ void __launch_bounds__(S * 32, MINB) c12w2_k(const uint4* __restrict__ wc, const uint2* __restrict__ pat,
                                                     const int* __restrict__ tabg, const __nv_bfloat16* __restrict__ x,
                                                     __nv_bfloat16* __restrict__ out, int M, int N, int K, int TWg) {
    constexpr int E = MT * 4, TOK = MT * 8;
    extern __shared__ __align__(16) float red[];                  // [S][2][E][32], then tab [2][TWMAX], xs [2][CAP][TOK]
    int* tab = reinterpret_cast<int*>(red + S * 2 * E * 32);
    uint32_t* xs = reinterpret_cast<uint32_t*>(tab + 2 * TWMAX);
    uint2* pwsa = reinterpret_cast<uint2*>(xs + 2 * CAP * TOK);    // PS 1: [S][2][32] patch words
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, q = lane & 3;
    const int KG = K / 64;
    const int g0 = warp * KG / S, n = (warp + 1) * KG / S - g0;
    const size_t bstride = (size_t)KG * 96;
    const uint4* ap = wc + (size_t)blockIdx.x * 2 * bstride + lane;
    const uint2* pp = pat + (size_t)blockIdx.x * 2 * KG;
    if (warp < 2 && lane * 4 < TWg)
        cp_async16(&tab[warp * TWMAX + lane * 4], tabg + ((size_t)blockIdx.x * 2 + warp) * TWg + lane * 4);
    uint2* pws = pwsa + warp * 64;
    if (PS) {
        stage_pw(pws, pp, g0, n, lane);
        stage_pw(pws + 32, pp + KG, g0, n, lane);
        cp_async_wait_all();
        __syncwarp();
    }
    float d[2][MT][4];
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) d[r][mt][0] = d[r][mt][1] = d[r][mt][2] = d[r][mt][3] = 0.0f;
    C2P<MT> buf[NBUF];
#pragma unroll
    for (int u = 0; u < NBUF - 1; ++u)
        if (u < n) c2p_load<MT, PS>(buf[u], ap, bstride, pp, KG, x, M, K, g0 + u, g, q);
    for (int i = 0; i < n; i += NBUF) {
#pragma unroll
        for (int u = 0; u < NBUF; ++u) {
            if (i + u < n) {
                if (i + u + NBUF - 1 < n)
                    c2p_load<MT, PS>(buf[(u + NBUF - 1) % NBUF], ap, bstride, pp, KG, x, M, K, g0 + i + u + NBUF - 1, g, q);
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const uint2 p = PS ? pws[r * 32 + i + u] : buf[u].p[r];
                    if (p.x | p.y) c2p_mma1<MT, true>(d[r], buf[u].a[r], p, lane, buf[u].b);
                    else c2p_mma1<MT, false>(d[r], buf[u].a[r], p, lane, buf[u].b);
                }
            }
        }
    }
    if (warp < 2) esc_x<TOK>(tab + warp * TWMAX, xs + warp * CAP * TOK, x, M, K, lane);
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int c = 0; c < 4; ++c) red[((warp * 2 + r) * E + mt * 4 + c) * 32 + lane] = d[r][mt][c];
    if (warp < 2) cp_async_wait_all();
    __syncthreads();
    for (int ee = warp; ee < 2 * E; ee += S) {                    // entry ee: row block ee / E, (mt, c) from ee % E
        const int r = ee / E, e = ee - r * E;
        float t = 0.0f;
#pragma unroll
        for (int w2 = 0; w2 < S; ++w2) t += red[((w2 * 2 + r) * E + e) * 32 + lane];
        const int c = e & 3, mt = e >> 2;
        const int row = g + ((c & 2) ? 8 : 0);
        const int m = mt * 8 + 2 * q + (c & 1);
        if (m < M) {
            const int* tb = tab + r * TWMAX;
            const unsigned char* off = reinterpret_cast<const unsigned char*>(tb + 2);
            const int e1 = off[row + 1];
            for (int k2 = off[row]; k2 < e1; ++k2) {
                const int code = tb[8 + 2 * k2];
                const uint32_t xw = xs[(r * CAP + k2) * TOK + m];
                const float xf = __uint_as_float((code & 1) ? (xw & 0xffff0000u) : (xw << 16));
                t = fmaf(xf, __int_as_float(tb[9 + 2 * k2]), t);
            }
            out[(size_t)m * N + ((size_t)blockIdx.x * 2 + r) * 16 + row] = __float2bfloat16(t * __int_as_float(tb[1]));
        }
    }
}

template <int MT, int S, int NBUF, int MINB, int PS>
void launch_w2(const torch::Tensor& wc, const torch::Tensor& pat, const torch::Tensor& tab, const torch::Tensor& x,
               torch::Tensor& out, int M, int N, int K, int TWg) {
    TORCH_CHECK(!PS || (K / 64 + S - 1) / S <= 32, "c12w2: PS 1 stages at most 32 groups a warp");
    const int smem = S * 2 * MT * 4 * 32 * 4 + 2 * TWMAX * 4 + 2 * CAP * MT * 8 * 4 + (PS ? S * 64 * 8 : 0);
    auto kern = c12w2_k<MT, S, NBUF, MINB, PS>;
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    kern<<<N / 32, S * 32, smem, at::cuda::getCurrentCUDAStream()>>>(
        (const uint4*)wc.data_ptr(), (const uint2*)pat.data_ptr(), tab.data_ptr<int>(),
        (const __nv_bfloat16*)x.data_ptr(), (__nv_bfloat16*)out.data_ptr(), M, N, K, TWg);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// The decoder alone with the patches, for prepare()'s check: every lane's 4 pieces of every group, r10's packed order.
__global__ void c12pdec_k(const uint4* __restrict__ wc, const uint2* __restrict__ pat, uint4* __restrict__ outp,
                          long long T) {
    const long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    const long long bg = t >> 5;
    const int lane = (int)(t & 31);
    uint4 a[3];
    a[0] = wc[(bg * 3 + 0) * 32 + lane];
    a[1] = wc[(bg * 3 + 1) * 32 + lane];
    a[2] = wc[(bg * 3 + 2) * 32 + lane];
    const uint2 p = pat[bg];
    uint32_t w0, w1, w2, w3;
#define C12_DEC(J)                                                                                   \
    dec8p<J>(a, w0, w1, w2, w3);                                                                     \
    patch12<J>(w0, w1, w2, w3, p.x, lane);                                                           \
    patch12<J>(w0, w1, w2, w3, p.y, lane);                                                           \
    outp[(bg * 4 + J) * 32 + lane] = make_uint4(w0, w1, w2, w3);
    C12_DEC(0) C12_DEC(1) C12_DEC(2) C12_DEC(3)
#undef C12_DEC
}

void check12(const torch::Tensor& x, const torch::Tensor& wc, const torch::Tensor& pat, const torch::Tensor& tab, int N,
             const char* who) {
    TORCH_CHECK(x.dim() == 2 && x.scalar_type() == torch::kBFloat16 && x.is_contiguous(), who, ": x must be [M, K] bf16");
    const int K = (int)x.size(1);
    TORCH_CHECK(wc.dim() == 5 && wc.size(2) == 3 && wc.size(3) == 32 && wc.size(4) == 4 && wc.is_contiguous() &&
                pat.dim() == 3 && pat.size(2) == 2 && pat.is_contiguous() && pat.size(0) == wc.size(0) &&
                pat.size(1) == wc.size(1) && tab.dim() == 2 && tab.is_contiguous() && tab.size(0) == wc.size(0), who,
                ": planes");
    TORCH_CHECK(K % 64 == 0 && K <= 8192 && N % 32 == 0 && wc.size(1) * 64 == K && wc.size(0) * 16 >= N &&
                tab.size(1) % 4 == 0 && tab.size(1) >= 8 && tab.size(1) <= TWMAX, who, ": unsupported shape");
}

}  // namespace okc_compress_c12p_v6

torch::Tensor c12px(torch::Tensor x, torch::Tensor wc, torch::Tensor pat, torch::Tensor tab, int64_t n, int64_t s,
                    int64_t minb, int64_t ps) {
    const int N = (int)n;
    okc_compress_c12p_v6::check12(x, wc, pat, tab, N, "c12px");
    const int M = (int)x.size(0), K = (int)x.size(1), TWg = (int)tab.size(1);
    TORCH_CHECK(M >= 17 && M <= 32, "c12px: 17-32 tokens");
    auto out = torch::empty({M, N}, x.options());
    switch ((int)ps * 1000 + (int)s * 10 + (int)minb) {
#define C12PX(ss, mb, pp) case pp * 1000 + ss * 10 + mb: \
        okc_compress_c12p_v6::launch_px<ss, mb, pp>(wc, pat, tab, x, out, M, N, K, TWg); break;
        
#undef C12PX
        default: TORCH_CHECK(false, "c12px: no kernel for s ", s, " minb ", minb, " ps ", ps);
    }
    return out;
}

torch::Tensor c12w2(torch::Tensor x, torch::Tensor wc, torch::Tensor pat, torch::Tensor tab, int64_t n, int64_t s,
                    int64_t nbuf, int64_t minb, int64_t ps) {
    const int N = (int)n;
    okc_compress_c12p_v6::check12(x, wc, pat, tab, N, "c12w2");
    const int M = (int)x.size(0), K = (int)x.size(1), TWg = (int)tab.size(1);
    TORCH_CHECK(M >= 9 && M <= 16, "c12w2: 9-16 tokens");
    auto out = torch::empty({M, N}, x.options());
    switch ((int)ps * 1000 + (int)s * 100 + (int)nbuf * 10 + (int)minb) {
#define C12W2(ss, nb, mb, pp) case pp * 1000 + ss * 100 + nb * 10 + mb: \
        okc_compress_c12p_v6::launch_w2<2, ss, nb, mb, pp>(wc, pat, tab, x, out, M, N, K, TWg); break;
        C12W2(8, 2, 2, 0) C12W2(16, 2, 1, 0)
#undef C12W2
        default: TORCH_CHECK(false, "c12w2: no kernel for s ", s, " nbuf ", nbuf, " minb ", minb, " ps ", ps);
    }
    return out;
}

torch::Tensor c12pdec(torch::Tensor wc, torch::Tensor pat) {
    TORCH_CHECK(wc.dim() == 5 && wc.size(2) == 3 && wc.size(3) == 32 && wc.size(4) == 4 && wc.is_contiguous() &&
                pat.dim() == 3 && pat.size(2) == 2 && pat.is_contiguous() && pat.size(0) == wc.size(0) &&
                pat.size(1) == wc.size(1), "c12pdec: planes");
    const long long nbk = wc.size(0), G = wc.size(1);
    auto out = torch::empty({nbk, G * 4, 32, 8}, wc.options().dtype(torch::kInt16));
    const long long T = nbk * G * 32;
    okc_compress_c12p_v6::c12pdec_k<<<(unsigned)((T + 255) / 256), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        (const uint4*)wc.data_ptr(), (const uint2*)pat.data_ptr(), (uint4*)out.data_ptr(), T);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

_c12p = load_inline("okc_compress_c12p_v6", C12P_CPP, cuda_sources=C12P_CUDA, functions=["c12px", "c12w2", "c12pdec"],
                    extra_cuda_cflags=["-O3"], verbose=False)

C12P_P = 2               # patch words a group
C12P_CAP = 16            # FP32 table entries a block the kernels accept (okc_compress_c12p_v6::CAP)


def c12p_compress(w):
    """BF16 W [N, K] -> ((wc, pat, tab), info): the 12-bit planes of ccompress, P = 2 patch words a 16 x 64 group
    (int32 [N/16, K/64, 2]), and the FP32 table of the escapes left over (int32 [N/16, TW]); or (None, info)."""
    wc, tab0, info = ccompress(w)
    if wc is None:
        return None, info
    N, K = w.shape
    nbk, G = N // 16, K // 64
    dev = w.device
    bi, r16, kk, val = centries(tab0)                          # table order: sorted by (row, kind, k) in each block
    rows = bi * 16 + r16
    flat = rows * K + kk
    uf = torch.unique(flat)                                    # every escape once (two-entry escapes appear twice)
    erow, ecol = uf // K, uf % K
    eblk = erow // 16
    hb = tab0[:, 7].to(torch.int64)
    sh = (2 * (56 - hb))[eblk]
    a = w[erow, ecol].double() * ((sh + 1023) << 52).view(torch.float64)   # the escape in the scaled domain (exact)
    bf = a.to(torch.bfloat16)
    ok = (bf.double() == a) & ((a == 0) | (a.abs() >= 2.0 ** -126))      # a normal BF16 (or zero) holds it exactly
    bits = bf.view(torch.int16).to(torch.int64) & 0xFFFF
    gid = eblk * G + ecol // 64                                # group of each escape (uf is sorted, so by row then col)
    order = torch.sort(gid * 2 + (~ok).to(torch.int64), stable=True).indices
    gs, oks = gid[order], ok[order]
    first = torch.zeros_like(gs, dtype=torch.bool)
    first[0:1] = True
    first[1:] = gs[1:] != gs[:-1]
    start = torch.cummax(torch.where(first, torch.arange(gs.numel(), device=dev), torch.zeros_like(gs)), 0).values
    rank = torch.arange(gs.numel(), device=dev) - start
    take_s = oks & (rank < C12P_P)
    take = torch.zeros_like(ok)
    take[order] = take_s
    rnk = torch.zeros_like(rank)
    rnk[order] = rank
    r16e, cc = erow % 16, ecol % 64
    q, t = cc // 16, cc % 16
    j, dd = t // 4, t % 4
    lane = 4 * (r16e % 8) + q
    v = 4 * (dd >> 1) + 2 * (r16e // 8) + (dd & 1)
    word = (1 << 31) | (lane << 21) | (j << 19) | (v << 16) | bits
    pat = torch.zeros(nbk * G, C12P_P, dtype=torch.int64, device=dev)
    pat[gid[take], rnk[take]] = word[take]
    pat = torch.where(pat >= 2 ** 31, pat - 2 ** 32, pat).to(torch.int32).reshape(nbk, G, C12P_P).contiguous()
    # the table keeps the entries of the escapes that are not patched, in their order
    keep = ~torch.isin(flat, uf[take])
    kb, kr16, kkk, kval = bi[keep], r16[keep], kk[keep], val[keep]
    counts = torch.bincount(kb, minlength=nbk)
    cmax = int(counts.max()) if kb.numel() else 0
    if cmax > C12P_CAP:
        return None, {**info, "why": f"{cmax} table entries in a block > {C12P_CAP} after the patches"}
    TW = (8 + 2 * max(cmax, 1) + 3) // 4 * 4
    tab = torch.zeros(nbk, TW, dtype=torch.int32, device=dev)
    pos = torch.arange(kb.numel(), device=dev) - (torch.cumsum(counts, 0) - counts)[kb]
    tab[kb, 8 + 2 * pos] = (kr16 * 8192 + kkk).to(torch.int32)
    tab[kb, 9 + 2 * pos] = kval.view(torch.int32)
    tab[:, 0] = counts.to(torch.int32)
    tab[:, 1] = tab0[:, 1]
    rc = torch.bincount(kb * 16 + kr16, minlength=N).reshape(nbk, 16)
    offs = torch.zeros(nbk, 20, dtype=torch.uint8, device=dev)
    offs[:, 1:17] = rc.cumsum(1).to(torch.uint8)
    tab[:, 2:7] = offs.view(torch.int32)
    tab[:, 7] = tab0[:, 7]
    npat = int(take.sum())
    nbytes = wc.numel() * 4 + pat.numel() * 4 + tab.numel() * 4
    info = {**info, "patched": npat, "table": int(kb.numel()), "table_max_block": cmax, "TW": TW,
            "groups_with_patch": int((pat[..., 0] != 0).sum()), "bytes": nbytes, "bits_per_weight": 8.0 * nbytes / (N * K)}
    return (wc, pat, tab), info


def c12p_decode_ref(wc, pat):
    """cdecode_ref with the patch words applied: int16 [N/16, K/16, 32, 8]."""
    d = cdecode_ref(wc)
    nbk, G = wc.shape[0], wc.shape[1]
    p = pat.reshape(nbk * G, -1).to(torch.int64) & 0xFFFFFFFF
    gi, si = (p >> 31).nonzero(as_tuple=True)
    pw = p[gi, si]
    blk, grp = gi // G, gi % G
    lane, j, v = (pw >> 21) & 31, (pw >> 19) & 3, (pw >> 16) & 7
    vals = pw & 0xFFFF
    d = d.clone()
    d[blk, grp * 4 + j, lane, v] = torch.where(vals >= 2 ** 15, vals - 2 ** 16, vals).to(torch.int16)
    return d


def c12p_verify(w, planes):
    """Rebuild W in FP64 from the planes, the patches and the table (in table order), then the block scale."""
    wc, pat, tab = planes
    N, K = w.shape
    d = cunpack(c12p_decode_ref(wc, pat), N, K).view(torch.bfloat16).double()
    cnt = tab[:, 0].to(torch.int64)
    ncap = (tab.shape[1] - 8) // 2
    ent = torch.arange(ncap, device=w.device)[None, :] < cnt[:, None]
    bi, ei = ent.nonzero(as_tuple=True)
    code = tab[bi, 8 + 2 * ei].to(torch.int64)
    val = tab[bi, 9 + 2 * ei].contiguous().view(torch.float32)
    r16, k = code >> 13, code & 8191
    off = tab[:, 2:7].contiguous().view(torch.uint8)[:, :17].to(torch.int64)
    if not bool((off[:, 16] == cnt).all()) or not bool((off[:, 0] == 0).all()):
        return False
    pos = torch.arange(bi.numel(), device=w.device) - (torch.cumsum(cnt, 0) - cnt)[bi]
    if not bool(((off[bi, r16] <= pos) & (pos < off[bi, r16 + 1])).all()):
        return False
    flat = (bi * 16 + r16) * K + k
    srt = torch.sort(flat, stable=True)
    dup = torch.zeros_like(flat, dtype=torch.bool)
    dup[1:] = srt.values[1:] == srt.values[:-1]
    second = torch.empty_like(dup)
    second[srt.indices] = dup
    d = d.reshape(-1)
    for sel in (~second, second):
        d = d.index_put_((flat[sel],), val.double()[sel], accumulate=True)
    d = d.reshape(N, K)
    sc = tab[:, 1].view(torch.float32).double()
    return bool((d * sc.repeat_interleave(16)[:, None] == w.double()).all())


def c12p_layer(w):
    """One BF16 layer on the patched 12-bit planes, checked bit for bit: (planes, info), or (None, info)."""
    planes, info = c12p_compress(w)
    if planes is None:
        return None, info
    if not c12p_verify(w, planes):
        return None, {**info, "why": "rebuilt weights differ"}
    wc, pat, tab = planes
    if not torch.equal(_c12p.c12pdec(wc, pat), c12p_decode_ref(wc, pat)):
        return None, {**info, "why": "GPU decoder differs from the reference decoder"}
    return planes, info


_compress4p_prev_prepare = prepare
_compress4p_prev_run = run
_compress4p_prev_default = default
COMPRESS4P_PREV_CONFIG = dict(CONFIG)


def prepare(weights):
    state = _compress4p_prev_prepare(weights)
    state["c12p"], state["c12p_info"] = {}, {}
    for name in C12P_LAYERS:
        w = weights.get(name)
        if w is None or w.dtype != torch.bfloat16 or w.dim() != 2:
            continue
        c, info = c12p_layer(w.contiguous())
        state["c12p"][name] = c
        state["c12p_info"][name] = info
        print(f"compress4p {name}: {'12-bit + patches' if c is not None else 'stays on the previous path'} {info}",
              flush=True)
    return state


def run(data, state, cfg):
    if cfg["path"] in ("c12px", "c12w2"):
        x, layer, n = data["x"], data["config"]["layer"], data["config"]["n"]
        c = state["c12p"].get(layer)
        m = x.shape[0]
        if c is not None and n % 32 == 0 and n <= c[0].shape[0] * 16:
            if cfg["path"] == "c12px" and 17 <= m <= 32:
                return _c12p.c12px(x, c[0], c[1], c[2], n, cfg["s"], cfg["minb"], cfg.get("ps", 0))
            if cfg["path"] == "c12w2" and 9 <= m <= 16:
                return _c12p.c12w2(x, c[0], c[1], c[2], n, cfg["s"], cfg["nbuf"], cfg["minb"], cfg.get("ps", 0))
        return _compress4p_prev_run(data, state, COMPRESS4P_PREV_CONFIG.get((layer, m)) or _compress4p_prev_default(m, layer))
    return _compress4p_prev_run(data, state, cfg)


C12P = {('unpooler', 16): {'path': 'c12w2', 's': 8, 'nbuf': 2, 'minb': 2, 'ps': 0}, ('pooler', 16): {'path': 'c12w2', 's': 16, 'nbuf': 2, 'minb': 1, 'ps': 0}}
C12P_LAYERS = ['unpooler', 'pooler']
C12P_SWEEP = {}   # (layer, m) -> configs offered to the sweep tools
CONFIG = {**COMPRESS4P_PREV_CONFIG, **C12P}


def default(m, layer):                   # 9-15 / 17-31 tokens take the 16 / 32-token entry; anything else: as before
    if layer != "router" and 8 < m <= 32:
        near = 16 if m <= 16 else 32
        if (layer, near) in C12P:
            return C12P[(layer, near)]
    return _compress4p_prev_default(m, layer)


def kernel_fn(data, state):
    m, layer = data["config"]["m"], data["config"]["layer"]
    return run(data, state, CONFIG.get((layer, m)) or default(m, layer))


_c12p_prev_configs_for = configs_for


def configs_for(m, layer):
    """Sweep tools: the previous section's list, then the candidates in C12P_SWEEP."""
    out = _c12p_prev_configs_for(m, layer)
    base = CONFIG.get((layer, m)) or default(m, layer)
    if base not in out:
        out = [base] + out
    for c in C12P_SWEEP.get((layer, m), []):
        if c not in out:
            out.append(c)
    return out


# ==== compress's round-4 escape-warp section (lab/compress/c_r4f.py, built by kernels/lab/compress/build_esc.py) ==
# r17_round3 above is verbatim. Below: skinny's round-4 escape-warp section (kernels/lab/skinny/sk_r4.py, s34; skinny's
# kernels and finding) with its namespace, module name and saved names moved to compress's (okc_compress_esc_v2,
# _compress4e_prev_*), its cpx_k instances widened to r17's unpooler grid; then compress's routing.
# ==== skinny's round-4 section (lab/notebook/skinny.md, round 4): escape-warp variants, s34 ===========================
# One module for the three kernels with an escape warp (a warp that streams nothing; s31): r14's cpx_k (17-32 tokens),
# r14's cw2_k with 15 + 1 warps (16 warps keep 128 registers a thread; 17 cap them at 96 and cw2 spills, s31), and s32's
# cw2s_k (k split over a cluster of 3). EL 9: the escape warp's gathers at once (cp.async.ca); EL 11: the same after dly
# cycles; EL 14: after dly cycles, as ld.global.nc.L1::no_allocate, 32 in flight; EL 12: no escape warp, no escape terms
# (lossy probe, cw2 only here).
C4E_CPP = ("torch::Tensor sk4h_cw2(torch::Tensor x, torch::Tensor wc, torch::Tensor tab, int64_t n, int64_t s, int64_t nbuf,"
            " int64_t minb, int64_t el, int64_t dly);\n"
            "torch::Tensor sk4h_cpx(torch::Tensor x, torch::Tensor wc, torch::Tensor tab, int64_t n, int64_t s, int64_t minb,"
            " int64_t el, int64_t dly);\n"
            "torch::Tensor sk4h_cw2s(torch::Tensor x, torch::Tensor wc, torch::Tensor tab, int64_t n, int64_t s, int64_t cs,"
            " int64_t minb, int64_t el, int64_t dly);")

C4E_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace okc_compress_esc_v2 {

constexpr int CAP = 60;              // escape entries a block (cfmt.CCAP)
constexpr int TW = 8 + 2 * CAP;      // int32 words of a block's table (cfmt.CTW): 512 bytes

__device__ __forceinline__ void mma16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
    return r;
}

// compress's dec8 (mode 0)
__device__ __forceinline__ void dec8(uint32_t l0, uint32_t l1, uint32_t n, uint32_t (&a)[4]) {
    const uint32_t hlo = (n & 0x87878787u) | 0x38383838u;
    const uint32_t hhi = (__funnelshift_r(n, n, 4) & 0x87878787u) | 0x38383838u;
    a[0] = prmt(l0, hlo, 0x5140u);
    a[1] = prmt(l0, hlo, 0x7362u);
    a[2] = prmt(l1, hhi, 0x5140u);
    a[3] = prmt(l1, hhi, 0x7362u);
}

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async4(void* smem, const void* gmem) {
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_all;\n" ::: "memory"); }

__device__ __forceinline__ uint32_t cta_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r)); return r; }
__device__ __forceinline__ uint32_t mapa(uint32_t a, uint32_t rank) {
    uint32_t r;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(rank));
    return r;
}
__device__ __forceinline__ void cl_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cl_arrive_release() { asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void st_cl4(uint32_t addr, float a, float b, float c, float d) {
    asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};\n" :: "r"(addr), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}

__device__ __forceinline__ uint32_t s2u(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint32_t ld_na_u32(const void* p) {
    uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.b32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

// The escape warp (it streams nothing). EL 9 (s31): the two tables, then the gathers as 4-byte cp.async.ca into xs (all
// in flight at once), then each (row, token)'s escape terms summed in table order into corr[r][row][TOK + 1] (lane t
// owns token t's column). EL 11: EL 9 after a delay of dly cycles (the gathers mid-stream, s33). EL 14: after dly
// cycles, the gathers as ld.global.nc.L1::no_allocate (no L1 line allocated), up to 32 in flight (both blocks' entries
// in one list), summed into corr from the registers. EL 12 has no escape warp (lossy probe).
template <int TOK, int EL>
__device__ __forceinline__ void esc_warp(int* tab, uint32_t* xs, float* corr, const int* __restrict__ tabg, size_t b,
                                         const __nv_bfloat16* __restrict__ x, int M, int K, int lane, int dly) {
    if (EL == 11 || EL == 14) {
        const long long c0 = clock64();
        while (clock64() - c0 < (long long)dly) __nanosleep(256);
    }
    cp_async16(&tab[lane * 4], tabg + (b * 2) * TW + lane * 4);
    cp_async16(&tab[TW + lane * 4], tabg + (b * 2 + 1) * TW + lane * 4);
    cp_async_wait_all();
    __syncwarp();
    if (lane < TOK)
        for (int i = 0; i < 32; ++i) corr[i * (TOK + 1) + lane] = 0.0f;
    if (EL == 14) {
        if (lane < M) {
            const __nv_bfloat16* xr = x + (size_t)lane * K;
            const int c0n = tab[0], ctot = c0n + tab[TW];
            for (int e0 = 0; e0 < ctot; e0 += 32) {
                uint32_t v[32];
#pragma unroll
                for (int j = 0; j < 32; ++j) {
                    const int e = e0 + j;
                    const int* tb = e < c0n ? tab + 8 + 2 * e : tab + TW + 8 + 2 * (e - c0n);
                    v[j] = e < ctot ? ld_na_u32(xr + (tb[0] & 8190)) : 0u;
                }
#pragma unroll
                for (int j = 0; j < 32; ++j) {
                    const int e = e0 + j;
                    if (e < ctot) {
                        const int r = e < c0n ? 0 : 1;
                        const int* tb = r ? tab + TW + 8 + 2 * (e - c0n) : tab + 8 + 2 * e;
                        const int code = tb[0];
                        const float xf = __uint_as_float((code & 1) ? (v[j] & 0xffff0000u) : (v[j] << 16));
                        float* c = corr + (r * 16 + (code >> 13)) * (TOK + 1) + lane;
                        *c = fmaf(xf, __int_as_float(tb[1]), *c);
                    }
                }
            }
        }
        __syncwarp();
        return;
    }
    if (lane < M) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int* tb = tab + r * TW;
            const int cnt = tb[0];
            for (int e = 0; e < cnt; ++e)
                cp_async4(&xs[(r * CAP + e) * TOK + lane], x + (size_t)lane * K + (tb[8 + 2 * e] & 8190));
        }
    }
    cp_async_wait_all();
    if (lane < M) {
        for (int r = 0; r < 2; ++r) {
            const int* tb = tab + r * TW;
            const int cnt = tb[0];
            for (int e = 0; e < cnt; ++e) {
                const int code = tb[8 + 2 * e];
                const uint32_t xw = xs[(r * CAP + e) * TOK + lane];
                const float xf = __uint_as_float((code & 1) ? (xw & 0xffff0000u) : (xw << 16));
                float* c = corr + (r * 16 + (code >> 13)) * (TOK + 1) + lane;
                *c = fmaf(xf, __int_as_float(tb[9 + 2 * e]), *c);
            }
        }
    }
    __syncwarp();
}

// one output's escape term: none for the lossy probe EL 12, else corr
template <int TOK, int EL>
__device__ __forceinline__ float esc_out(float t, const int* tb, const float* corr, int r, int row, int m) {
    if (EL != 12) t += corr[(r * 16 + row) * (TOK + 1) + m];
    return t * __int_as_float(tb[1]);
}

template <int MT>
struct C2B {
    uint4 a[2][3];
    uint4 b[MT][2];
};

template <int MT>
__device__ __forceinline__ void c2_load(C2B<MT>& bt, const uint4* __restrict__ ap, size_t bstride,
                                        const __nv_bfloat16* __restrict__ x, int M, int K, int grp, int g, int q) {
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int c = 0; c < 3; ++c) bt.a[r][c] = __ldcs(ap + r * bstride + ((size_t)grp * 3 + c) * 32);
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

template <int MT>
__device__ __forceinline__ void c2_mma(float (&d)[2][MT][4], const C2B<MT>& bt) {
    uint32_t w[4];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        dec8(bt.a[r][0].x, bt.a[r][0].y, bt.a[r][2].x, w);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) mma16816(d[r][mt], w[0], w[1], w[2], w[3], bt.b[mt][0].x, bt.b[mt][0].y);
        dec8(bt.a[r][0].z, bt.a[r][0].w, bt.a[r][2].y, w);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) mma16816(d[r][mt], w[0], w[1], w[2], w[3], bt.b[mt][0].z, bt.b[mt][0].w);
        dec8(bt.a[r][1].x, bt.a[r][1].y, bt.a[r][2].z, w);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) mma16816(d[r][mt], w[0], w[1], w[2], w[3], bt.b[mt][1].x, bt.b[mt][1].y);
        dec8(bt.a[r][1].z, bt.a[r][1].w, bt.a[r][2].w, w);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) mma16816(d[r][mt], w[0], w[1], w[2], w[3], bt.b[mt][1].z, bt.b[mt][1].w);
    }
}

// r14's cw2_k (two row blocks a CTA, S warps on stretches of k, one set of x for both blocks) + the escape warp S
// (EL 12: no escape warp, warps 0 and 1 copy the tables, no escape terms: lossy probe)
template <int MT, int S, int NBUF, int MINB, int EL>
__global__ void __launch_bounds__((S + (EL == 12 ? 0 : 1)) * 32, MINB) cw2_k(const uint4* __restrict__ wc,
        const int* __restrict__ tabg, const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
        int M, int N, int K, int dly) {
    constexpr int E = MT * 4, TOK = MT * 8;
    extern __shared__ __align__(16) float red[];   // [S][2][E][32], tab [2][TW], xs [2][CAP][TOK], corr [2][16][TOK + 1]
    int* tab = reinterpret_cast<int*>(red + S * 2 * E * 32);
    uint32_t* xs = reinterpret_cast<uint32_t*>(tab + 2 * TW);
    float* corr = reinterpret_cast<float*>(xs + 2 * CAP * TOK);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, q = lane & 3;
    const int KG = K / 64;
    if (EL != 12 && warp == S) {
        esc_warp<TOK, EL>(tab, xs, corr, tabg, blockIdx.x, x, M, K, lane, dly);
    } else {
        if (EL == 12 && warp < 2) cp_async16(&tab[warp * TW + lane * 4], tabg + ((size_t)blockIdx.x * 2 + warp) * TW + lane * 4);
        const int g0 = warp * KG / S, n = (warp + 1) * KG / S - g0;
        const size_t bstride = (size_t)KG * 96;                     // uint4s of one row block
        const uint4* ap = wc + (size_t)blockIdx.x * 2 * bstride + lane;
        float d[2][MT][4];
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) d[r][mt][0] = d[r][mt][1] = d[r][mt][2] = d[r][mt][3] = 0.0f;
        C2B<MT> buf[NBUF];
#pragma unroll
        for (int u = 0; u < NBUF - 1; ++u)
            if (u < n) c2_load<MT>(buf[u], ap, bstride, x, M, K, g0 + u, g, q);
        for (int i = 0; i < n; i += NBUF) {
#pragma unroll
            for (int u = 0; u < NBUF; ++u) {
                if (i + u < n) {
                    if (i + u + NBUF - 1 < n)
                        c2_load<MT>(buf[(u + NBUF - 1) % NBUF], ap, bstride, x, M, K, g0 + i + u + NBUF - 1, g, q);
                    c2_mma<MT>(d, buf[u]);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int c = 0; c < 4; ++c) red[((warp * 2 + r) * E + mt * 4 + c) * 32 + lane] = d[r][mt][c];
        if (EL == 12 && warp < 2) cp_async_wait_all();
    }
    __syncthreads();
    if (warp < S) {
        for (int ee = warp; ee < 2 * E; ee += S) {                // entry ee: row block ee / E, (mt, c) from ee % E
            const int r = ee / E, e = ee - r * E;
            float t = 0.0f;
#pragma unroll
            for (int w2 = 0; w2 < S; ++w2) t += red[((w2 * 2 + r) * E + e) * 32 + lane];
            const int c = e & 3, mt = e >> 2;
            const int row = g + ((c & 2) ? 8 : 0);
            const int m = mt * 8 + 2 * q + (c & 1);
            if (m < M)
                out[(size_t)m * N + ((size_t)blockIdx.x * 2 + r) * 16 + row] =
                    __float2bfloat16(esc_out<TOK, EL>(t, tab + r * TW, corr, r, row, m));
        }
    }
}

template <int MT, int S, int NBUF, int MINB, int EL>
void launch_cw2(const torch::Tensor& wc, const torch::Tensor& tab, const torch::Tensor& x, torch::Tensor& out,
                int M, int N, int K, int dly) {
    const int smem = S * 2 * MT * 4 * 32 * 4 + 2 * TW * 4 + 2 * CAP * MT * 8 * 4 + 2 * 16 * (MT * 8 + 1) * 4;
    auto kern = cw2_k<MT, S, NBUF, MINB, EL>;
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    kern<<<N / 32, (S + (EL == 12 ? 0 : 1)) * 32, smem, at::cuda::getCurrentCUDAStream()>>>(
        (const uint4*)wc.data_ptr(), tab.data_ptr<int>(), (const __nv_bfloat16*)x.data_ptr(),
        (__nv_bfloat16*)out.data_ptr(), M, N, K, dly);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor cw2(torch::Tensor x, torch::Tensor wc, torch::Tensor tab, int64_t n, int64_t s, int64_t nbuf, int64_t minb,
                  int64_t el, int64_t dly) {
    TORCH_CHECK(x.dim() == 2 && x.scalar_type() == torch::kBFloat16 && x.is_contiguous(), "sk4h cw2: x must be [M, K] bf16");
    const int M = (int)x.size(0), K = (int)x.size(1), N = (int)n;
    TORCH_CHECK(M >= 9 && M <= 16 && K % 64 == 0 && K <= 8192 && N % 32 == 0 && wc.size(1) * 64 == K &&
                wc.size(0) * 16 >= N && tab.size(0) == wc.size(0), "sk4h cw2: unsupported shape");
    auto out = torch::empty({M, N}, x.options());
    switch ((int)el * 10000 + (int)s * 100 + (int)nbuf * 10 + (int)minb) {
        default: TORCH_CHECK(false, "sk4h cw2: no kernel for s ", s, " nbuf ", nbuf, " minb ", minb, " el ", el);
    }
    return out;
}

__device__ __forceinline__ void bar_pair(int id) { asm volatile("bar.sync %0, 64;\n" :: "r"(id) : "memory"); }

__device__ __forceinline__ void ldw3(uint4 (&a)[3], const uint4* __restrict__ ap, int grp) {
#pragma unroll
    for (int c = 0; c < 3; ++c) a[c] = __ldcs(ap + ((size_t)grp * 3 + c) * 32);
}

// this warp's half of x: token tiles 2 RB and 2 RB + 1 of group grp
template <int RB>
__device__ __forceinline__ void ldx_own(uint4 (&xh)[2][2], const __nv_bfloat16* __restrict__ x, int M, int K, int grp,
                                        int g, int q) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int m = (2 * RB + h) * 8 + g;
        if (m < M) {
            const uint4* xr = reinterpret_cast<const uint4*>(x + (size_t)m * K + (size_t)grp * 64 + 16 * q);
            xh[h][0] = __ldg(xr);
            xh[h][1] = __ldg(xr + 1);
        } else {
            xh[h][0] = make_uint4(0u, 0u, 0u, 0u);
            xh[h][1] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

// the 4 pieces of one group against all 4 token tiles: own tiles from registers, the partner's from xp
template <int RB>
__device__ __forceinline__ void mma_pair(float (&d)[4][4], const uint4 (&a)[3], const uint4 (&xh)[2][2],
                                         const uint4 (&xp)[2][2]) {
    uint32_t w[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (j == 0) dec8(a[0].x, a[0].y, a[2].x, w);
        else if (j == 1) dec8(a[0].z, a[0].w, a[2].y, w);
        else if (j == 2) dec8(a[1].x, a[1].y, a[2].z, w);
        else dec8(a[1].z, a[1].w, a[2].w, w);
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            const uint4& c = (mt / 2 == RB) ? xh[mt & 1][j >> 1] : xp[mt & 1][j >> 1];
            mma16816(d[mt], w[0], w[1], w[2], w[3], (j & 1) ? c.z : c.x, (j & 1) ? c.w : c.y);
        }
    }
}

// r14's pair loop (cpx_main of skr2p), unchanged
template <int RB>
__device__ __forceinline__ void cpx_main(float (&d)[4][4], const uint4* __restrict__ ap, const __nv_bfloat16* __restrict__ x,
                                         int M, int K, int g0, int n, int g, int q, int lane, uint4* xsp, int bar) {
    uint4 wb[2][3];
    uint4 xh[2][2][2];
    if (n > 0) { ldw3(wb[0], ap, g0); ldx_own<RB>(xh[0], x, M, K, g0, g, q); }
    for (int i = 0; i < n; i += 2) {
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            if (i + u < n) {
                if (i + u + 1 < n) {                                   // the next group is on the way ...
                    ldw3(wb[u ^ 1], ap, g0 + i + u + 1);
                    ldx_own<RB>(xh[u ^ 1], x, M, K, g0 + i + u + 1, g, q);
                }
                uint4* slot = xsp + (size_t)u * (4 * 2 * 32);          // [tile][2][lane]; slot = group parity
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    slot[((2 * RB + h) * 2 + 0) * 32 + lane] = xh[u][h][0];
                    slot[((2 * RB + h) * 2 + 1) * 32 + lane] = xh[u][h][1];
                }
                bar_pair(bar);                                         // ... the partner's half of this one is in
                uint4 xp[2][2];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    xp[h][0] = slot[((2 * (1 - RB) + h) * 2 + 0) * 32 + lane];
                    xp[h][1] = slot[((2 * (1 - RB) + h) * 2 + 1) * 32 + lane];
                }
                mma_pair<RB>(d, wb[u], xh[u], xp);
            }
        }
    }
}

// r14's cpx_k (two row blocks a CTA, the two warps of a k stretch swap halves of x) + the escape warp S2 (EL 12: none)
template <int S2, int MINB, int EL>
__global__ void __launch_bounds__((S2 + (EL == 12 ? 0 : 1)) * 32, MINB) cpx_k(const uint4* __restrict__ wc,
        const int* __restrict__ tabg, const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
        int M, int N, int K, int dly) {
    constexpr int KSW = S2 / 2, E = 16, TOK = 32;
    extern __shared__ __align__(16) float red[];   // [S2][E][32]; tab [2][TW]; xs [2][CAP][TOK]; xch [KSW][2][4][2][32] uint4;
                                                   // corr [2][16][TOK + 1]
    int* tab = reinterpret_cast<int*>(red + S2 * E * 32);
    uint32_t* xs = reinterpret_cast<uint32_t*>(tab + 2 * TW);
    uint4* xch = reinterpret_cast<uint4*>(xs + 2 * CAP * TOK);
    float* corr = reinterpret_cast<float*>(xch + (size_t)KSW * 2 * 4 * 2 * 32);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, q = lane & 3;
    if (EL != 12 && warp == S2) {
        esc_warp<TOK, EL>(tab, xs, corr, tabg, blockIdx.x, x, M, K, lane, dly);
    } else {
        if (EL == 12 && warp < 2) cp_async16(&tab[warp * TW + lane * 4], tabg + ((size_t)blockIdx.x * 2 + warp) * TW + lane * 4);
        const int rb = warp & 1, ks = warp >> 1;
        const int KG = K / 64, g0 = ks * KG / KSW, n = (ks + 1) * KG / KSW - g0;
        const size_t bstride = (size_t)KG * 96;
        const uint4* ap = wc + ((size_t)blockIdx.x * 2 + rb) * bstride + lane;
        float d[4][4];
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) d[mt][0] = d[mt][1] = d[mt][2] = d[mt][3] = 0.0f;
        uint4* xsp = xch + (size_t)ks * 2 * 4 * 2 * 32;
        if (rb == 0) cpx_main<0>(d, ap, x, M, K, g0, n, g, q, lane, xsp, 1 + ks);
        else cpx_main<1>(d, ap, x, M, K, g0, n, g, q, lane, xsp, 1 + ks);
#pragma unroll
        for (int mt = 0; mt < 4; ++mt)
#pragma unroll
            for (int c = 0; c < 4; ++c) red[(warp * E + mt * 4 + c) * 32 + lane] = d[mt][c];
        if (EL == 12 && warp < 2) cp_async_wait_all();
    }
    __syncthreads();
    if (warp < S2) {
        for (int ee = warp; ee < 2 * E; ee += S2) {               // entry ee: row block ee / E, (mt, c) from ee % E
            const int r = ee / E, e = ee - r * E;
            float t = 0.0f;
#pragma unroll
            for (int k2 = 0; k2 < KSW; ++k2) t += red[((k2 * 2 + r) * E + e) * 32 + lane];
            const int c = e & 3, mt = e >> 2;
            const int row = g + ((c & 2) ? 8 : 0);
            const int m = mt * 8 + 2 * q + (c & 1);
            if (m < M)
                out[(size_t)m * N + ((size_t)blockIdx.x * 2 + r) * 16 + row] =
                    __float2bfloat16(esc_out<TOK, EL>(t, tab + r * TW, corr, r, row, m));
        }
    }
}

template <int S2, int MINB, int EL>
void launch_cpx(const torch::Tensor& wc, const torch::Tensor& tab, const torch::Tensor& x, torch::Tensor& out,
                int M, int N, int K, int dly) {
    const int smem = S2 * 16 * 32 * 4 + 2 * TW * 4 + 2 * CAP * 32 * 4 + (S2 / 2) * 2 * 4 * 2 * 32 * 16 + 2 * 16 * 33 * 4;
    auto kern = cpx_k<S2, MINB, EL>;
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    kern<<<N / 32, (S2 + (EL == 12 ? 0 : 1)) * 32, smem, at::cuda::getCurrentCUDAStream()>>>(
        (const uint4*)wc.data_ptr(), tab.data_ptr<int>(), (const __nv_bfloat16*)x.data_ptr(),
        (__nv_bfloat16*)out.data_ptr(), M, N, K, dly);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor cpx(torch::Tensor x, torch::Tensor wc, torch::Tensor tab, int64_t n, int64_t s, int64_t minb, int64_t el,
                  int64_t dly) {
    TORCH_CHECK(x.dim() == 2 && x.scalar_type() == torch::kBFloat16 && x.is_contiguous(), "sk4h cpx: x must be [M, K] bf16");
    const int M = (int)x.size(0), K = (int)x.size(1), N = (int)n;
    TORCH_CHECK(M >= 17 && M <= 32 && K % 64 == 0 && K <= 8192 && N % 32 == 0 && wc.size(1) * 64 == K &&
                wc.size(0) * 16 >= N && tab.size(0) == wc.size(0), "sk4h cpx: unsupported shape");
    auto out = torch::empty({M, N}, x.options());
    switch ((int)el * 1000 + (int)s * 10 + (int)minb) {
        case 11082: launch_cpx<8, 2, 11>(wc, tab, x, out, M, N, K, (int)dly); break;
        default: TORCH_CHECK(false, "sk4h cpx: no kernel for s ", s, " minb ", minb, " el ", el);
    }
    return out;
}

// grid CS x N/32 in clusters of CS (consecutive blockIdx.x); smem: RB [CS][S][2][MT][32][4] f32 (rank 0's receive
// slots), tab [2][TW], xs [2][CAP][TOK], corr [2][16][TOK + 1]
template <int MT, int S, int CS, int MINB, int EL>
__global__ void __launch_bounds__((S + 1) * 32, MINB) cw2s_k(const uint4* __restrict__ wc, const int* __restrict__ tabg,
                                                           const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
                                                           int M, int N, int K, int dly) {
    constexpr int TOK = MT * 8, EF = 2 * MT * 128;              // EF: floats of one warp's partials
    extern __shared__ __align__(16) float RB[];
    int* tab = reinterpret_cast<int*>(RB + CS * S * EF);
    uint32_t* xs = reinterpret_cast<uint32_t*>(tab + 2 * TW);
    float* corr = reinterpret_cast<float*>(xs + 2 * CAP * TOK);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, q = lane & 3;
    const int rank = (int)cta_rank();
    const size_t b = blockIdx.x / CS;                             // the pair: row blocks 2b, 2b + 1
    const int KG = K / 64;
    cl_arrive_relaxed();                                          // phase 0: this CTA has started
    if (warp == S) {
        if (rank == 0) esc_warp<TOK, EL>(tab, xs, corr, tabg, b, x, M, K, lane, dly);
        cl_wait();
    } else {
        const int ka = rank * KG / CS, kn = (rank + 1) * KG / CS - ka;   // this CTA's groups [ka, ka + kn)
        const int g0 = ka + warp * kn / S, n = ka + (warp + 1) * kn / S - g0;
        const size_t bstride = (size_t)KG * 96;                    // uint4s of one row block
        const uint4* ap = wc + b * 2 * bstride + lane;
        float d[2][MT][4];
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) d[r][mt][0] = d[r][mt][1] = d[r][mt][2] = d[r][mt][3] = 0.0f;
        C2B<MT> buf[2];
        if (n > 0) c2_load<MT>(buf[0], ap, bstride, x, M, K, g0, g, q);
        for (int i = 0; i < n; i += 2) {
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                if (i + u < n) {
                    if (i + u + 1 < n) c2_load<MT>(buf[u ^ 1], ap, bstride, x, M, K, g0 + i + u + 1, g, q);
                    c2_mma<MT>(d, buf[u]);
                }
            }
        }
        cl_wait();                                                // every CTA of the cluster has started
        float* dst = RB + (size_t)(rank * S + warp) * EF + lane * 4;
        if (rank == 0) {
#pragma unroll
            for (int r = 0; r < 2; ++r)
#pragma unroll
                for (int mt = 0; mt < MT; ++mt)
                    *reinterpret_cast<float4*>(dst + (r * MT + mt) * 128) = make_float4(d[r][mt][0], d[r][mt][1], d[r][mt][2], d[r][mt][3]);
        } else {
            const uint32_t ra = mapa(s2u(dst), 0u);
#pragma unroll
            for (int r = 0; r < 2; ++r)
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) st_cl4(ra + (r * MT + mt) * 512, d[r][mt][0], d[r][mt][1], d[r][mt][2], d[r][mt][3]);
        }
    }
    cl_arrive_release();                                          // phase 1: partials (and rank 0's escapes) are in
    cl_wait();
    if (rank != 0) return;
    __syncthreads();
    for (int i = threadIdx.x; i < 2 * MT * 32; i += (S + 1) * 32) {   // slot (r, mt, ln): rows gg, gg + 8; tokens t, t + 1
        const int r = i / (MT * 32), mt = (i / 32) % MT, ln = i & 31, gg = ln >> 2, t = mt * 8 + 2 * (ln & 3);
        float4 v = *reinterpret_cast<const float4*>(RB + (r * MT + mt) * 128 + ln * 4);
        for (int s2 = 1; s2 < CS * S; ++s2) {
            const float4 w = *reinterpret_cast<const float4*>(RB + (size_t)s2 * EF + (r * MT + mt) * 128 + ln * 4);
            v.x += w.x; v.y += w.y; v.z += w.z; v.w += w.w;
        }
        const float sc = __int_as_float(tab[r * TW + 1]);
        const float* c0 = corr + (r * 16 + gg) * (TOK + 1);
        const float* c8 = corr + (r * 16 + gg + 8) * (TOK + 1);
        __nv_bfloat16* o = out + (b * 2 + r) * 16 + gg;
        if (t < M) {
            o[(size_t)t * N] = __float2bfloat16((v.x + c0[t]) * sc);
            o[(size_t)t * N + 8] = __float2bfloat16((v.z + c8[t]) * sc);
        }
        if (t + 1 < M) {
            o[(size_t)(t + 1) * N] = __float2bfloat16((v.y + c0[t + 1]) * sc);
            o[(size_t)(t + 1) * N + 8] = __float2bfloat16((v.w + c8[t + 1]) * sc);
        }
    }
}

template <int MT, int S, int CS, int MINB, int EL>
void launch_cw2s(const torch::Tensor& wc, const torch::Tensor& tab, const torch::Tensor& x, torch::Tensor& out,
                 int M, int N, int K, int dly) {
    const int smem = CS * S * 2 * MT * 128 * 4 + 2 * TW * 4 + 2 * CAP * MT * 8 * 4 + 2 * 16 * (MT * 8 + 1) * 4;
    auto kern = cw2s_k<MT, S, CS, MINB, EL>;
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(CS * (N / 32));
    cfg.blockDim = dim3((S + 1) * 32);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = CS;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, (const uint4*)wc.data_ptr(), (const int*)tab.data_ptr<int>(),
                                      (const __nv_bfloat16*)x.data_ptr(), (__nv_bfloat16*)out.data_ptr(), M, N, K, dly));
}

torch::Tensor cw2s(torch::Tensor x, torch::Tensor wc, torch::Tensor tab, int64_t n, int64_t s, int64_t cs, int64_t minb,
                   int64_t el, int64_t dly) {
    TORCH_CHECK(x.dim() == 2 && x.scalar_type() == torch::kBFloat16 && x.is_contiguous(), "sk4h cw2s: x must be [M, K] bf16");
    const int M = (int)x.size(0), K = (int)x.size(1), N = (int)n;
    TORCH_CHECK(M >= 9 && M <= 16 && K % 64 == 0 && K <= 8192 && N % 32 == 0 && wc.size(1) * 64 == K &&
                wc.size(0) * 16 >= N && tab.size(0) == wc.size(0) && K / 64 >= 2 * cs * s, "sk4h cw2s: unsupported shape");
    auto out = torch::empty({M, N}, x.options());
    switch ((int)el * 1000 + (int)s * 100 + (int)cs * 10 + (int)minb) {
        default: TORCH_CHECK(false, "sk4h cw2s: no kernel for s ", s, " cs ", cs, " minb ", minb, " el ", el);
    }
    return out;
}

}  // namespace okc_compress_esc_v2

torch::Tensor sk4h_cw2(torch::Tensor x, torch::Tensor wc, torch::Tensor tab, int64_t n, int64_t s, int64_t nbuf, int64_t minb,
                       int64_t el, int64_t dly) {
    return okc_compress_esc_v2::cw2(x, wc, tab, n, s, nbuf, minb, el, dly);
}

torch::Tensor sk4h_cpx(torch::Tensor x, torch::Tensor wc, torch::Tensor tab, int64_t n, int64_t s, int64_t minb, int64_t el,
                       int64_t dly) {
    return okc_compress_esc_v2::cpx(x, wc, tab, n, s, minb, el, dly);
}

torch::Tensor sk4h_cw2s(torch::Tensor x, torch::Tensor wc, torch::Tensor tab, int64_t n, int64_t s, int64_t cs, int64_t minb,
                        int64_t el, int64_t dly) {
    return okc_compress_esc_v2::cw2s(x, wc, tab, n, s, cs, minb, el, dly);
}
"""

_c4e = load_inline("okc_compress_esc_v2", C4E_CPP, cuda_sources=C4E_CUDA, functions=["sk4h_cw2", "sk4h_cpx", "sk4h_cw2s"],
                    extra_cuda_cflags=["-O3"], verbose=False)

_compress4e_prev_run = run
_compress4e_prev_default = default
COMPRESS4E_PREV_CONFIG = dict(CONFIG)


def run(data, state, cfg):
    if cfg["path"] in ("c4ew", "c4ex", "c4ews"):  # skinny round 4 (s34): the escape-warp kernels
        x, layer, n = data["x"], data["config"]["layer"], data["config"]["n"]
        c = state["skc"].get(layer)
        m = x.shape[0]
        # c_r4g (coordinator 17:35): the escape warp adds its corrections once at the end, which loses w' of a
        # two-entry escape (-decoded, w'); only layers whose 12-bit planes report split == 0 take it (a missing key
        # falls back), the rest r17's route
        ok = (c is not None and n % 32 == 0 and n <= c[0].shape[0] * 16
              and ((state.get("skc_info") or {}).get(layer) or {}).get("split", 1) == 0)
        if ok and cfg["path"] == "c4ew" and 9 <= m <= 16:
            return _c4e.sk4h_cw2(x, c[0], c[1], n, cfg["s"], cfg["nbuf"], cfg["minb"], cfg["el"], cfg.get("dly", 0))
        if ok and cfg["path"] == "c4ex" and 17 <= m <= 32:
            return _c4e.sk4h_cpx(x, c[0], c[1], n, cfg["s"], cfg["minb"], cfg["el"], cfg.get("dly", 0))
        if ok and cfg["path"] == "c4ews" and 9 <= m <= 16:
            return _c4e.sk4h_cw2s(x, c[0], c[1], n, cfg["s"], cfg["cs"], cfg["minb"], cfg["el"], cfg.get("dly", 0))
        return _compress4e_prev_run(data, state, COMPRESS4E_PREV_CONFIG.get((layer, m)) or _compress4e_prev_default(m, layer))
    return _compress4e_prev_run(data, state, cfg)


def _c4eh(c, dly, probe):
    if dly:
        c["dly"] = dly
    if probe:
        c["probe"] = True
    return c


def C4EW2H(s, nbuf, minb, el, dly=0, probe=False):
    return _c4eh({"path": "c4ew", "s": s, "nbuf": nbuf, "minb": minb, "el": el}, dly, probe)


def C4EPXH(s, minb, el, dly=0, probe=False):
    return _c4eh({"path": "c4ex", "s": s, "minb": minb, "el": el}, dly, probe)


def C4EW2SH(s, cs, minb, el, dly=0):
    return _c4eh({"path": "c4ews", "s": s, "cs": cs, "minb": minb, "el": el}, dly, False)


C4E = {('unpooler', 32): {'path': 'c4ex', 's': 8, 'minb': 2, 'el': 11, 'dly': 3960}}
C4E_SWEEP = {}   # (layer, m) -> configs offered to the sweep tools after r17's choice
CONFIG = {**COMPRESS4E_PREV_CONFIG, **C4E}


def default(m, layer):                   # 17-31 tokens take the 32-token entry; anything else: r17's choice
    if layer != "router" and 8 < m <= 32:
        near = 16 if m <= 16 else 32
        if (layer, near) in C4E:
            return C4E[(layer, near)]
    return _compress4e_prev_default(m, layer)


def kernel_fn(data, state):
    m, layer = data["config"]["m"], data["config"]["layer"]
    return run(data, state, CONFIG.get((layer, m)) or default(m, layer))


_c4e_prev_configs_for = configs_for


def configs_for(m, layer):
    """Sweep tools: r17's list for the shape, then the candidates in C4E_SWEEP."""
    out = _c4e_prev_configs_for(m, layer)
    base = CONFIG.get((layer, m)) or default(m, layer)
    if base not in out:
        out = [base] + out
    for c in C4E_SWEEP.get((layer, m), []):
        if c not in out:
            out.append(c)
    return out


# ==== skinny's round-4 section (from lab/skinny/sk_r4g.py) ========================================
# ==== skinny's round-4 sections (lab/notebook/skinny.md, round 4; built by kernels/lab/skinny/build_sk_r4.py) =========
_skinny4_prev_default = default                 # the previous merge's choice: the fallback of every round-4 routing below
SKINNY4_PREV_CONFIG = dict(CONFIG)
_skinny4_prev_configs_for = configs_for


def _skinny4_nosplit(state, layer):
    """True when the layer's 12-bit table has no split escapes (two entries -decoded, w' for one weight). The round-4
    kernels add a row's escape terms as one sum from zero (corr), which is exact only without split entries; r17's
    epilogues apply them into the sum in table order. A missing key falls back."""
    return (state.get("skc_info") or {}).get(layer, {}).get("split", 1) == 0


# ==== skinny's round-4 section (lab/notebook/skinny.md, round 4): qkv_gate at 9-16 tokens with k split over a cluster =
# r17 runs qkv_gate m16 as r10's 32-row tile: 72 CTAs of 16 warps, so 60 of the 132 SMs idle and each busy SM moves
# 512 KB of W (BF16) + 256 KB of x. cw2s_k splits k over a cluster of CS CTAs: CTA rank r of cluster b streams row blocks
# 2b, 2b + 1 over its CS-th of k with S warps in r14's cw2 loop (12-bit W, one set of x for both blocks, NBUF 2); each
# warp pushes its partials into rank 0's receive slots (st.shared::cluster), one cluster barrier, rank 0 sums the CS x S
# partials, adds the escapes and scales. CS 3, S 7: 216 CTAs of 7 + 1 warps, two an SM (16 warps an SM keep 128
# registers a thread; a 17th warp would cap them at 96, s31), so the busiest SM moves 2 x 129 KB of W + 2 x 88 KB of x.
# An extra warp of rank 0 (it streams nothing) copies the two tables, gathers x[t][k] of every escape entry and sums
# each (row, token)'s escape terms in table order (s31's EL 9), off the streaming warps' path.
SK4S_CPP = ("torch::Tensor sk4s_cw2s(torch::Tensor x, torch::Tensor wc, torch::Tensor tab, int64_t n, int64_t s, int64_t cs,"
            " int64_t minb, int64_t gm);")

SK4S_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace skr4s {

constexpr int CAP = 60;              // escape entries a block (cfmt.CCAP)
constexpr int TW = 8 + 2 * CAP;      // int32 words of a block's table (cfmt.CTW): 512 bytes

__device__ __forceinline__ void mma16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
    return r;
}

// compress's dec8 (mode 0)
__device__ __forceinline__ void dec8(uint32_t l0, uint32_t l1, uint32_t n, uint32_t (&a)[4]) {
    const uint32_t hlo = (n & 0x87878787u) | 0x38383838u;
    const uint32_t hhi = (__funnelshift_r(n, n, 4) & 0x87878787u) | 0x38383838u;
    a[0] = prmt(l0, hlo, 0x5140u);
    a[1] = prmt(l0, hlo, 0x7362u);
    a[2] = prmt(l1, hhi, 0x5140u);
    a[3] = prmt(l1, hhi, 0x7362u);
}

__device__ __forceinline__ uint32_t s2u(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s2u(smem)), "l"(gmem));
}
__device__ __forceinline__ void cp_async4(void* smem, const void* gmem) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(s2u(smem)), "l"(gmem));
}
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_all;\n" ::: "memory"); }
__device__ __forceinline__ uint32_t cta_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r)); return r; }
__device__ __forceinline__ uint32_t mapa(uint32_t a, uint32_t rank) {
    uint32_t r;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(rank));
    return r;
}
__device__ __forceinline__ void cl_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cl_arrive_release() { asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void st_cl4(uint32_t addr, float a, float b, float c, float d) {
    asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};\n" :: "r"(addr), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}

template <int MT>
struct C2B {
    uint4 a[2][3];
    uint4 b[MT][2];
};

template <int MT>
__device__ __forceinline__ void c2_load(C2B<MT>& bt, const uint4* __restrict__ ap, size_t bstride,
                                        const __nv_bfloat16* __restrict__ x, int M, int K, int grp, int g, int q) {
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int c = 0; c < 3; ++c) bt.a[r][c] = __ldcs(ap + r * bstride + ((size_t)grp * 3 + c) * 32);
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

template <int MT>
__device__ __forceinline__ void c2_mma(float (&d)[2][MT][4], const C2B<MT>& bt) {
    uint32_t w[4];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        dec8(bt.a[r][0].x, bt.a[r][0].y, bt.a[r][2].x, w);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) mma16816(d[r][mt], w[0], w[1], w[2], w[3], bt.b[mt][0].x, bt.b[mt][0].y);
        dec8(bt.a[r][0].z, bt.a[r][0].w, bt.a[r][2].y, w);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) mma16816(d[r][mt], w[0], w[1], w[2], w[3], bt.b[mt][0].z, bt.b[mt][0].w);
        dec8(bt.a[r][1].x, bt.a[r][1].y, bt.a[r][2].z, w);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) mma16816(d[r][mt], w[0], w[1], w[2], w[3], bt.b[mt][1].x, bt.b[mt][1].y);
        dec8(bt.a[r][1].z, bt.a[r][1].w, bt.a[r][2].w, w);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) mma16816(d[r][mt], w[0], w[1], w[2], w[3], bt.b[mt][1].z, bt.b[mt][1].w);
    }
}

__device__ __forceinline__ uint32_t ld_cg_u32(const void* p) {
    uint32_t v;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

// rank 0's extra warp: the two tables, x[t][k] of every escape entry (token t = lane), then each (row, token)'s escape
// terms summed in table order into corr[r][row][TOK + 1] (lane t owns its column). GM 0: the gathers as 4-byte
// cp.async.ca into xs (s31's EL 9); GM 1: as ld.global.cg into registers, 16 in flight (s33's EL 13).
template <int TOK, int GM>
__device__ __forceinline__ void esc_corr(int* tab, uint32_t* xs, float* corr, const int* __restrict__ tabg, size_t b,
                                         const __nv_bfloat16* __restrict__ x, int M, int K, int lane) {
    cp_async16(&tab[lane * 4], tabg + (b * 2) * TW + lane * 4);
    cp_async16(&tab[TW + lane * 4], tabg + (b * 2 + 1) * TW + lane * 4);
    cp_async_wait_all();
    __syncwarp();
    if (GM == 1) {
        if (lane < TOK)
            for (int i = 0; i < 32; ++i) corr[i * (TOK + 1) + lane] = 0.0f;
        if (lane < M) {
            const __nv_bfloat16* xr = x + (size_t)lane * K;
            for (int r = 0; r < 2; ++r) {
                const int* tb = tab + r * TW;
                const int cnt = tb[0];
                for (int e0 = 0; e0 < cnt; e0 += 16) {
                    uint32_t v[16];
#pragma unroll
                    for (int j = 0; j < 16; ++j)
                        v[j] = e0 + j < cnt ? ld_cg_u32(xr + (tb[8 + 2 * (e0 + j)] & 8190)) : 0u;
#pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        if (e0 + j < cnt) {
                            const int code = tb[8 + 2 * (e0 + j)];
                            const float xf = __uint_as_float((code & 1) ? (v[j] & 0xffff0000u) : (v[j] << 16));
                            float* c = corr + (r * 16 + (code >> 13)) * (TOK + 1) + lane;
                            *c = fmaf(xf, __int_as_float(tb[9 + 2 * (e0 + j)]), *c);
                        }
                    }
                }
            }
        }
        __syncwarp();
        return;
    }
    if (lane < M) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int* tb = tab + r * TW;
            const int cnt = tb[0];
            for (int e = 0; e < cnt; ++e)
                cp_async4(&xs[(r * CAP + e) * TOK + lane], x + (size_t)lane * K + (tb[8 + 2 * e] & 8190));
        }
    }
    cp_async_wait_all();
    if (lane < TOK) {
        for (int i = 0; i < 32; ++i) corr[i * (TOK + 1) + lane] = 0.0f;
        if (lane < M) {
            for (int r = 0; r < 2; ++r) {
                const int* tb = tab + r * TW;
                const int cnt = tb[0];
                for (int e = 0; e < cnt; ++e) {
                    const int code = tb[8 + 2 * e];
                    const uint32_t xw = xs[(r * CAP + e) * TOK + lane];
                    const float xf = __uint_as_float((code & 1) ? (xw & 0xffff0000u) : (xw << 16));
                    float* c = corr + (r * 16 + (code >> 13)) * (TOK + 1) + lane;
                    *c = fmaf(xf, __int_as_float(tb[9 + 2 * e]), *c);
                }
            }
        }
    }
    __syncwarp();
}

// grid CS x N/32 in clusters of CS (consecutive blockIdx.x); smem: RB [CS][S][2][MT][32][4] f32 (rank 0's receive
// slots), tab [2][TW], xs [2][CAP][TOK], corr [2][16][TOK + 1]
template <int MT, int S, int CS, int MINB, int GM>
__global__ void __launch_bounds__((S + 1) * 32, MINB) cw2s_k(const uint4* __restrict__ wc, const int* __restrict__ tabg,
                                                           const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
                                                           int M, int N, int K) {
    constexpr int TOK = MT * 8, EF = 2 * MT * 128;              // EF: floats of one warp's partials
    extern __shared__ __align__(16) float RB[];
    int* tab = reinterpret_cast<int*>(RB + CS * S * EF);
    uint32_t* xs = reinterpret_cast<uint32_t*>(tab + 2 * TW);
    float* corr = reinterpret_cast<float*>(xs + 2 * CAP * TOK);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, q = lane & 3;
    const int rank = (int)cta_rank();
    const size_t b = blockIdx.x / CS;                             // the pair: row blocks 2b, 2b + 1
    const int KG = K / 64;
    cl_arrive_relaxed();                                          // phase 0: this CTA has started
    if (warp == S) {
        if (rank == 0) esc_corr<TOK, GM>(tab, xs, corr, tabg, b, x, M, K, lane);
        cl_wait();
    } else {
        const int ka = rank * KG / CS, kn = (rank + 1) * KG / CS - ka;   // this CTA's groups [ka, ka + kn)
        const int g0 = ka + warp * kn / S, n = ka + (warp + 1) * kn / S - g0;
        const size_t bstride = (size_t)KG * 96;                    // uint4s of one row block
        const uint4* ap = wc + b * 2 * bstride + lane;
        float d[2][MT][4];
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) d[r][mt][0] = d[r][mt][1] = d[r][mt][2] = d[r][mt][3] = 0.0f;
        C2B<MT> buf[2];
        if (n > 0) c2_load<MT>(buf[0], ap, bstride, x, M, K, g0, g, q);
        for (int i = 0; i < n; i += 2) {
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                if (i + u < n) {
                    if (i + u + 1 < n) c2_load<MT>(buf[u ^ 1], ap, bstride, x, M, K, g0 + i + u + 1, g, q);
                    c2_mma<MT>(d, buf[u]);
                }
            }
        }
        cl_wait();                                                // every CTA of the cluster has started
        float* dst = RB + (size_t)(rank * S + warp) * EF + lane * 4;
        if (rank == 0) {
#pragma unroll
            for (int r = 0; r < 2; ++r)
#pragma unroll
                for (int mt = 0; mt < MT; ++mt)
                    *reinterpret_cast<float4*>(dst + (r * MT + mt) * 128) = make_float4(d[r][mt][0], d[r][mt][1], d[r][mt][2], d[r][mt][3]);
        } else {
            const uint32_t ra = mapa(s2u(dst), 0u);
#pragma unroll
            for (int r = 0; r < 2; ++r)
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) st_cl4(ra + (r * MT + mt) * 512, d[r][mt][0], d[r][mt][1], d[r][mt][2], d[r][mt][3]);
        }
    }
    cl_arrive_release();                                          // phase 1: partials (and rank 0's escapes) are in
    cl_wait();
    if (rank != 0) return;
    __syncthreads();
    for (int i = threadIdx.x; i < 2 * MT * 32; i += (S + 1) * 32) {   // slot (r, mt, ln): rows gg, gg + 8; tokens t, t + 1
        const int r = i / (MT * 32), mt = (i / 32) % MT, ln = i & 31, gg = ln >> 2, t = mt * 8 + 2 * (ln & 3);
        float4 v = *reinterpret_cast<const float4*>(RB + (r * MT + mt) * 128 + ln * 4);
        for (int s2 = 1; s2 < CS * S; ++s2) {
            const float4 w = *reinterpret_cast<const float4*>(RB + (size_t)s2 * EF + (r * MT + mt) * 128 + ln * 4);
            v.x += w.x; v.y += w.y; v.z += w.z; v.w += w.w;
        }
        const float sc = __int_as_float(tab[r * TW + 1]);
        const float* c0 = corr + (r * 16 + gg) * (TOK + 1);
        const float* c8 = corr + (r * 16 + gg + 8) * (TOK + 1);
        __nv_bfloat16* o = out + (b * 2 + r) * 16 + gg;
        if (t < M) {
            o[(size_t)t * N] = __float2bfloat16((v.x + c0[t]) * sc);
            o[(size_t)t * N + 8] = __float2bfloat16((v.z + c8[t]) * sc);
        }
        if (t + 1 < M) {
            o[(size_t)(t + 1) * N] = __float2bfloat16((v.y + c0[t + 1]) * sc);
            o[(size_t)(t + 1) * N + 8] = __float2bfloat16((v.w + c8[t + 1]) * sc);
        }
    }
}

template <int MT, int S, int CS, int MINB, int GM>
void launch_cw2s(const torch::Tensor& wc, const torch::Tensor& tab, const torch::Tensor& x, torch::Tensor& out,
                 int M, int N, int K) {
    const int smem = CS * S * 2 * MT * 128 * 4 + 2 * TW * 4 + 2 * CAP * MT * 8 * 4 + 2 * 16 * (MT * 8 + 1) * 4;
    auto kern = cw2s_k<MT, S, CS, MINB, GM>;
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(CS * (N / 32));
    cfg.blockDim = dim3((S + 1) * 32);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = CS;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, (const uint4*)wc.data_ptr(), (const int*)tab.data_ptr<int>(),
                                      (const __nv_bfloat16*)x.data_ptr(), (__nv_bfloat16*)out.data_ptr(), M, N, K));
}

torch::Tensor cw2s(torch::Tensor x, torch::Tensor wc, torch::Tensor tab, int64_t n, int64_t s, int64_t cs, int64_t minb,
                   int64_t gm) {
    TORCH_CHECK(x.dim() == 2 && x.scalar_type() == torch::kBFloat16 && x.is_contiguous(), "sk4s cw2s: x must be [M, K] bf16");
    const int M = (int)x.size(0), K = (int)x.size(1), N = (int)n;
    TORCH_CHECK(M >= 9 && M <= 16 && K % 64 == 0 && K <= 8192 && N % 32 == 0 && wc.size(1) * 64 == K &&
                wc.size(0) * 16 >= N && tab.size(0) == wc.size(0) && K / 64 >= 2 * cs * s, "sk4s cw2s: unsupported shape");
    auto out = torch::empty({M, N}, x.options());
    switch ((int)gm * 1000 + (int)s * 100 + (int)cs * 10 + (int)minb) {
        case 732: launch_cw2s<2, 7, 3, 2, 0>(wc, tab, x, out, M, N, K); break;
        default: TORCH_CHECK(false, "sk4s cw2s: no kernel for s ", s, " cs ", cs, " minb ", minb, " gm ", gm);
    }
    return out;
}

}  // namespace skr4s

torch::Tensor sk4s_cw2s(torch::Tensor x, torch::Tensor wc, torch::Tensor tab, int64_t n, int64_t s, int64_t cs, int64_t minb,
                        int64_t gm) {
    return skr4s::cw2s(x, wc, tab, n, s, cs, minb, gm);
}
"""

_sk4s = load_inline("okc_skinny_r4s_v2", SK4S_CPP, cuda_sources=SK4S_CUDA, functions=["sk4s_cw2s"],
                    extra_cuda_cflags=["-O3"], verbose=False)

_skinny4s_prev_run = run
_skinny4s_prev_default = default
SKINNY4S_PREV_CONFIG = dict(CONFIG)


def run(data, state, cfg):
    if cfg["path"] == "cw2s":                    # skinny round 4: 12-bit cw2 with k split over a cluster of cfg["cs"]
        x, layer, n = data["x"], data["config"]["layer"], data["config"]["n"]
        c = state["skc"].get(layer)
        m = x.shape[0]
        if c is not None and _skinny4_nosplit(state, layer) and 9 <= m <= 16 and n % 32 == 0 and n <= c[0].shape[0] * 16:
            return _sk4s.sk4s_cw2s(x, c[0], c[1], n, cfg["s"], cfg["cs"], cfg["minb"], cfg.get("gm", 0))
        return _skinny4s_prev_run(data, state, SKINNY4S_PREV_CONFIG.get((layer, m)) or _skinny4s_prev_default(m, layer))
    return _skinny4s_prev_run(data, state, cfg)


def W2S(s, cs, minb, gm=0):
    return {"path": "cw2s", "s": s, "cs": cs, "minb": minb, "gm": gm}


# ==== skinny's round-4 section (lab/notebook/skinny.md, round 4): escape-warp variants, s34 ===========================
# One module for the three kernels with an escape warp (a warp that streams nothing; s31): r14's cpx_k (17-32 tokens),
# r14's cw2_k with 15 + 1 warps (16 warps keep 128 registers a thread; 17 cap them at 96 and cw2 spills, s31), and s32's
# cw2s_k (k split over a cluster of 3). EL 9: the escape warp's gathers at once (cp.async.ca); EL 11: the same after dly
# cycles; EL 14: after dly cycles, as ld.global.nc.L1::no_allocate, 32 in flight. No EL 12 instance (the lossy probe:
# no escape warp, no escape terms) is compiled in this module, so that path is unreachable. The escape sums (corr) are
# exact only without split escapes: run() routes here only when the layer's table has none (_skinny4_nosplit).
SK4H_CPP = ("torch::Tensor sk4h_cw2(torch::Tensor x, torch::Tensor wc, torch::Tensor tab, int64_t n, int64_t s, int64_t nbuf,"
            " int64_t minb, int64_t el, int64_t dly);\n"
            "torch::Tensor sk4h_cpx(torch::Tensor x, torch::Tensor wc, torch::Tensor tab, int64_t n, int64_t s, int64_t minb,"
            " int64_t el, int64_t dly);\n"
            "torch::Tensor sk4h_cw2s(torch::Tensor x, torch::Tensor wc, torch::Tensor tab, int64_t n, int64_t s, int64_t cs,"
            " int64_t minb, int64_t el, int64_t dly);")

SK4H_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace skr4h {

constexpr int CAP = 60;              // escape entries a block (cfmt.CCAP)
constexpr int TW = 8 + 2 * CAP;      // int32 words of a block's table (cfmt.CTW): 512 bytes

__device__ __forceinline__ void mma16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
    return r;
}

// compress's dec8 (mode 0)
__device__ __forceinline__ void dec8(uint32_t l0, uint32_t l1, uint32_t n, uint32_t (&a)[4]) {
    const uint32_t hlo = (n & 0x87878787u) | 0x38383838u;
    const uint32_t hhi = (__funnelshift_r(n, n, 4) & 0x87878787u) | 0x38383838u;
    a[0] = prmt(l0, hlo, 0x5140u);
    a[1] = prmt(l0, hlo, 0x7362u);
    a[2] = prmt(l1, hhi, 0x5140u);
    a[3] = prmt(l1, hhi, 0x7362u);
}

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async4(void* smem, const void* gmem) {
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_all;\n" ::: "memory"); }

__device__ __forceinline__ uint32_t cta_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r)); return r; }
__device__ __forceinline__ uint32_t mapa(uint32_t a, uint32_t rank) {
    uint32_t r;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(rank));
    return r;
}
__device__ __forceinline__ void cl_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cl_arrive_release() { asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void st_cl4(uint32_t addr, float a, float b, float c, float d) {
    asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};\n" :: "r"(addr), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}

__device__ __forceinline__ uint32_t s2u(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint32_t ld_na_u32(const void* p) {
    uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.b32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

// The escape warp (it streams nothing). EL 9 (s31): the two tables, then the gathers as 4-byte cp.async.ca into xs (all
// in flight at once), then each (row, token)'s escape terms summed in table order into corr[r][row][TOK + 1] (lane t
// owns token t's column). EL 11: EL 9 after a delay of dly cycles (the gathers mid-stream, s33). EL 14: after dly
// cycles, the gathers as ld.global.nc.L1::no_allocate (no L1 line allocated), up to 32 in flight (both blocks' entries
// in one list), summed into corr from the registers. EL 12 has no escape warp (lossy probe).
template <int TOK, int EL>
__device__ __forceinline__ void esc_warp(int* tab, uint32_t* xs, float* corr, const int* __restrict__ tabg, size_t b,
                                         const __nv_bfloat16* __restrict__ x, int M, int K, int lane, int dly) {
    if (EL == 11 || EL == 14) {
        const long long c0 = clock64();
        while (clock64() - c0 < (long long)dly) __nanosleep(256);
    }
    cp_async16(&tab[lane * 4], tabg + (b * 2) * TW + lane * 4);
    cp_async16(&tab[TW + lane * 4], tabg + (b * 2 + 1) * TW + lane * 4);
    cp_async_wait_all();
    __syncwarp();
    if (lane < TOK)
        for (int i = 0; i < 32; ++i) corr[i * (TOK + 1) + lane] = 0.0f;
    if (EL == 14) {
        if (lane < M) {
            const __nv_bfloat16* xr = x + (size_t)lane * K;
            const int c0n = tab[0], ctot = c0n + tab[TW];
            for (int e0 = 0; e0 < ctot; e0 += 32) {
                uint32_t v[32];
#pragma unroll
                for (int j = 0; j < 32; ++j) {
                    const int e = e0 + j;
                    const int* tb = e < c0n ? tab + 8 + 2 * e : tab + TW + 8 + 2 * (e - c0n);
                    v[j] = e < ctot ? ld_na_u32(xr + (tb[0] & 8190)) : 0u;
                }
#pragma unroll
                for (int j = 0; j < 32; ++j) {
                    const int e = e0 + j;
                    if (e < ctot) {
                        const int r = e < c0n ? 0 : 1;
                        const int* tb = r ? tab + TW + 8 + 2 * (e - c0n) : tab + 8 + 2 * e;
                        const int code = tb[0];
                        const float xf = __uint_as_float((code & 1) ? (v[j] & 0xffff0000u) : (v[j] << 16));
                        float* c = corr + (r * 16 + (code >> 13)) * (TOK + 1) + lane;
                        *c = fmaf(xf, __int_as_float(tb[1]), *c);
                    }
                }
            }
        }
        __syncwarp();
        return;
    }
    if (lane < M) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int* tb = tab + r * TW;
            const int cnt = tb[0];
            for (int e = 0; e < cnt; ++e)
                cp_async4(&xs[(r * CAP + e) * TOK + lane], x + (size_t)lane * K + (tb[8 + 2 * e] & 8190));
        }
    }
    cp_async_wait_all();
    if (lane < M) {
        for (int r = 0; r < 2; ++r) {
            const int* tb = tab + r * TW;
            const int cnt = tb[0];
            for (int e = 0; e < cnt; ++e) {
                const int code = tb[8 + 2 * e];
                const uint32_t xw = xs[(r * CAP + e) * TOK + lane];
                const float xf = __uint_as_float((code & 1) ? (xw & 0xffff0000u) : (xw << 16));
                float* c = corr + (r * 16 + (code >> 13)) * (TOK + 1) + lane;
                *c = fmaf(xf, __int_as_float(tb[9 + 2 * e]), *c);
            }
        }
    }
    __syncwarp();
}

// one output's escape term: none for the lossy probe EL 12, else corr
template <int TOK, int EL>
__device__ __forceinline__ float esc_out(float t, const int* tb, const float* corr, int r, int row, int m) {
    if (EL != 12) t += corr[(r * 16 + row) * (TOK + 1) + m];
    return t * __int_as_float(tb[1]);
}

template <int MT>
struct C2B {
    uint4 a[2][3];
    uint4 b[MT][2];
};

template <int MT>
__device__ __forceinline__ void c2_load(C2B<MT>& bt, const uint4* __restrict__ ap, size_t bstride,
                                        const __nv_bfloat16* __restrict__ x, int M, int K, int grp, int g, int q) {
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int c = 0; c < 3; ++c) bt.a[r][c] = __ldcs(ap + r * bstride + ((size_t)grp * 3 + c) * 32);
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

template <int MT>
__device__ __forceinline__ void c2_mma(float (&d)[2][MT][4], const C2B<MT>& bt) {
    uint32_t w[4];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        dec8(bt.a[r][0].x, bt.a[r][0].y, bt.a[r][2].x, w);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) mma16816(d[r][mt], w[0], w[1], w[2], w[3], bt.b[mt][0].x, bt.b[mt][0].y);
        dec8(bt.a[r][0].z, bt.a[r][0].w, bt.a[r][2].y, w);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) mma16816(d[r][mt], w[0], w[1], w[2], w[3], bt.b[mt][0].z, bt.b[mt][0].w);
        dec8(bt.a[r][1].x, bt.a[r][1].y, bt.a[r][2].z, w);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) mma16816(d[r][mt], w[0], w[1], w[2], w[3], bt.b[mt][1].x, bt.b[mt][1].y);
        dec8(bt.a[r][1].z, bt.a[r][1].w, bt.a[r][2].w, w);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) mma16816(d[r][mt], w[0], w[1], w[2], w[3], bt.b[mt][1].z, bt.b[mt][1].w);
    }
}

// r14's cw2_k (two row blocks a CTA, S warps on stretches of k, one set of x for both blocks) + the escape warp S
// (EL 12: no escape warp, warps 0 and 1 copy the tables, no escape terms: lossy probe)
template <int MT, int S, int NBUF, int MINB, int EL>
__global__ void __launch_bounds__((S + (EL == 12 ? 0 : 1)) * 32, MINB) cw2_k(const uint4* __restrict__ wc,
        const int* __restrict__ tabg, const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
        int M, int N, int K, int dly) {
    constexpr int E = MT * 4, TOK = MT * 8;
    extern __shared__ __align__(16) float red[];   // [S][2][E][32], tab [2][TW], xs [2][CAP][TOK], corr [2][16][TOK + 1]
    int* tab = reinterpret_cast<int*>(red + S * 2 * E * 32);
    uint32_t* xs = reinterpret_cast<uint32_t*>(tab + 2 * TW);
    float* corr = reinterpret_cast<float*>(xs + 2 * CAP * TOK);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, q = lane & 3;
    const int KG = K / 64;
    if (EL != 12 && warp == S) {
        esc_warp<TOK, EL>(tab, xs, corr, tabg, blockIdx.x, x, M, K, lane, dly);
    } else {
        if (EL == 12 && warp < 2) cp_async16(&tab[warp * TW + lane * 4], tabg + ((size_t)blockIdx.x * 2 + warp) * TW + lane * 4);
        const int g0 = warp * KG / S, n = (warp + 1) * KG / S - g0;
        const size_t bstride = (size_t)KG * 96;                     // uint4s of one row block
        const uint4* ap = wc + (size_t)blockIdx.x * 2 * bstride + lane;
        float d[2][MT][4];
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) d[r][mt][0] = d[r][mt][1] = d[r][mt][2] = d[r][mt][3] = 0.0f;
        C2B<MT> buf[NBUF];
#pragma unroll
        for (int u = 0; u < NBUF - 1; ++u)
            if (u < n) c2_load<MT>(buf[u], ap, bstride, x, M, K, g0 + u, g, q);
        for (int i = 0; i < n; i += NBUF) {
#pragma unroll
            for (int u = 0; u < NBUF; ++u) {
                if (i + u < n) {
                    if (i + u + NBUF - 1 < n)
                        c2_load<MT>(buf[(u + NBUF - 1) % NBUF], ap, bstride, x, M, K, g0 + i + u + NBUF - 1, g, q);
                    c2_mma<MT>(d, buf[u]);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int c = 0; c < 4; ++c) red[((warp * 2 + r) * E + mt * 4 + c) * 32 + lane] = d[r][mt][c];
        if (EL == 12 && warp < 2) cp_async_wait_all();
    }
    __syncthreads();
    if (warp < S) {
        for (int ee = warp; ee < 2 * E; ee += S) {                // entry ee: row block ee / E, (mt, c) from ee % E
            const int r = ee / E, e = ee - r * E;
            float t = 0.0f;
#pragma unroll
            for (int w2 = 0; w2 < S; ++w2) t += red[((w2 * 2 + r) * E + e) * 32 + lane];
            const int c = e & 3, mt = e >> 2;
            const int row = g + ((c & 2) ? 8 : 0);
            const int m = mt * 8 + 2 * q + (c & 1);
            if (m < M)
                out[(size_t)m * N + ((size_t)blockIdx.x * 2 + r) * 16 + row] =
                    __float2bfloat16(esc_out<TOK, EL>(t, tab + r * TW, corr, r, row, m));
        }
    }
}

template <int MT, int S, int NBUF, int MINB, int EL>
void launch_cw2(const torch::Tensor& wc, const torch::Tensor& tab, const torch::Tensor& x, torch::Tensor& out,
                int M, int N, int K, int dly) {
    const int smem = S * 2 * MT * 4 * 32 * 4 + 2 * TW * 4 + 2 * CAP * MT * 8 * 4 + 2 * 16 * (MT * 8 + 1) * 4;
    auto kern = cw2_k<MT, S, NBUF, MINB, EL>;
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    kern<<<N / 32, (S + (EL == 12 ? 0 : 1)) * 32, smem, at::cuda::getCurrentCUDAStream()>>>(
        (const uint4*)wc.data_ptr(), tab.data_ptr<int>(), (const __nv_bfloat16*)x.data_ptr(),
        (__nv_bfloat16*)out.data_ptr(), M, N, K, dly);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor cw2(torch::Tensor x, torch::Tensor wc, torch::Tensor tab, int64_t n, int64_t s, int64_t nbuf, int64_t minb,
                  int64_t el, int64_t dly) {
    TORCH_CHECK(x.dim() == 2 && x.scalar_type() == torch::kBFloat16 && x.is_contiguous(), "sk4h cw2: x must be [M, K] bf16");
    const int M = (int)x.size(0), K = (int)x.size(1), N = (int)n;
    TORCH_CHECK(M >= 9 && M <= 16 && K % 64 == 0 && K <= 8192 && N % 32 == 0 && wc.size(1) * 64 == K &&
                wc.size(0) * 16 >= N && tab.size(0) == wc.size(0), "sk4h cw2: unsupported shape");
    auto out = torch::empty({M, N}, x.options());
    switch ((int)el * 10000 + (int)s * 100 + (int)nbuf * 10 + (int)minb) {
        default: TORCH_CHECK(false, "sk4h cw2: no kernel for s ", s, " nbuf ", nbuf, " minb ", minb, " el ", el);
    }
    return out;
}

__device__ __forceinline__ void bar_pair(int id) { asm volatile("bar.sync %0, 64;\n" :: "r"(id) : "memory"); }

__device__ __forceinline__ void ldw3(uint4 (&a)[3], const uint4* __restrict__ ap, int grp) {
#pragma unroll
    for (int c = 0; c < 3; ++c) a[c] = __ldcs(ap + ((size_t)grp * 3 + c) * 32);
}

// this warp's half of x: token tiles 2 RB and 2 RB + 1 of group grp
template <int RB>
__device__ __forceinline__ void ldx_own(uint4 (&xh)[2][2], const __nv_bfloat16* __restrict__ x, int M, int K, int grp,
                                        int g, int q) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int m = (2 * RB + h) * 8 + g;
        if (m < M) {
            const uint4* xr = reinterpret_cast<const uint4*>(x + (size_t)m * K + (size_t)grp * 64 + 16 * q);
            xh[h][0] = __ldg(xr);
            xh[h][1] = __ldg(xr + 1);
        } else {
            xh[h][0] = make_uint4(0u, 0u, 0u, 0u);
            xh[h][1] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

// the 4 pieces of one group against all 4 token tiles: own tiles from registers, the partner's from xp
template <int RB>
__device__ __forceinline__ void mma_pair(float (&d)[4][4], const uint4 (&a)[3], const uint4 (&xh)[2][2],
                                         const uint4 (&xp)[2][2]) {
    uint32_t w[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (j == 0) dec8(a[0].x, a[0].y, a[2].x, w);
        else if (j == 1) dec8(a[0].z, a[0].w, a[2].y, w);
        else if (j == 2) dec8(a[1].x, a[1].y, a[2].z, w);
        else dec8(a[1].z, a[1].w, a[2].w, w);
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            const uint4& c = (mt / 2 == RB) ? xh[mt & 1][j >> 1] : xp[mt & 1][j >> 1];
            mma16816(d[mt], w[0], w[1], w[2], w[3], (j & 1) ? c.z : c.x, (j & 1) ? c.w : c.y);
        }
    }
}

// r14's pair loop (cpx_main of skr2p), unchanged
template <int RB>
__device__ __forceinline__ void cpx_main(float (&d)[4][4], const uint4* __restrict__ ap, const __nv_bfloat16* __restrict__ x,
                                         int M, int K, int g0, int n, int g, int q, int lane, uint4* xsp, int bar) {
    uint4 wb[2][3];
    uint4 xh[2][2][2];
    if (n > 0) { ldw3(wb[0], ap, g0); ldx_own<RB>(xh[0], x, M, K, g0, g, q); }
    for (int i = 0; i < n; i += 2) {
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            if (i + u < n) {
                if (i + u + 1 < n) {                                   // the next group is on the way ...
                    ldw3(wb[u ^ 1], ap, g0 + i + u + 1);
                    ldx_own<RB>(xh[u ^ 1], x, M, K, g0 + i + u + 1, g, q);
                }
                uint4* slot = xsp + (size_t)u * (4 * 2 * 32);          // [tile][2][lane]; slot = group parity
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    slot[((2 * RB + h) * 2 + 0) * 32 + lane] = xh[u][h][0];
                    slot[((2 * RB + h) * 2 + 1) * 32 + lane] = xh[u][h][1];
                }
                bar_pair(bar);                                         // ... the partner's half of this one is in
                uint4 xp[2][2];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    xp[h][0] = slot[((2 * (1 - RB) + h) * 2 + 0) * 32 + lane];
                    xp[h][1] = slot[((2 * (1 - RB) + h) * 2 + 1) * 32 + lane];
                }
                mma_pair<RB>(d, wb[u], xh[u], xp);
            }
        }
    }
}

// r14's cpx_k (two row blocks a CTA, the two warps of a k stretch swap halves of x) + the escape warp S2 (EL 12: none)
template <int S2, int MINB, int EL>
__global__ void __launch_bounds__((S2 + (EL == 12 ? 0 : 1)) * 32, MINB) cpx_k(const uint4* __restrict__ wc,
        const int* __restrict__ tabg, const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
        int M, int N, int K, int dly) {
    constexpr int KSW = S2 / 2, E = 16, TOK = 32;
    extern __shared__ __align__(16) float red[];   // [S2][E][32]; tab [2][TW]; xs [2][CAP][TOK]; xch [KSW][2][4][2][32] uint4;
                                                   // corr [2][16][TOK + 1]
    int* tab = reinterpret_cast<int*>(red + S2 * E * 32);
    uint32_t* xs = reinterpret_cast<uint32_t*>(tab + 2 * TW);
    uint4* xch = reinterpret_cast<uint4*>(xs + 2 * CAP * TOK);
    float* corr = reinterpret_cast<float*>(xch + (size_t)KSW * 2 * 4 * 2 * 32);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, q = lane & 3;
    if (EL != 12 && warp == S2) {
        esc_warp<TOK, EL>(tab, xs, corr, tabg, blockIdx.x, x, M, K, lane, dly);
    } else {
        if (EL == 12 && warp < 2) cp_async16(&tab[warp * TW + lane * 4], tabg + ((size_t)blockIdx.x * 2 + warp) * TW + lane * 4);
        const int rb = warp & 1, ks = warp >> 1;
        const int KG = K / 64, g0 = ks * KG / KSW, n = (ks + 1) * KG / KSW - g0;
        const size_t bstride = (size_t)KG * 96;
        const uint4* ap = wc + ((size_t)blockIdx.x * 2 + rb) * bstride + lane;
        float d[4][4];
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) d[mt][0] = d[mt][1] = d[mt][2] = d[mt][3] = 0.0f;
        uint4* xsp = xch + (size_t)ks * 2 * 4 * 2 * 32;
        if (rb == 0) cpx_main<0>(d, ap, x, M, K, g0, n, g, q, lane, xsp, 1 + ks);
        else cpx_main<1>(d, ap, x, M, K, g0, n, g, q, lane, xsp, 1 + ks);
#pragma unroll
        for (int mt = 0; mt < 4; ++mt)
#pragma unroll
            for (int c = 0; c < 4; ++c) red[(warp * E + mt * 4 + c) * 32 + lane] = d[mt][c];
        if (EL == 12 && warp < 2) cp_async_wait_all();
    }
    __syncthreads();
    if (warp < S2) {
        for (int ee = warp; ee < 2 * E; ee += S2) {               // entry ee: row block ee / E, (mt, c) from ee % E
            const int r = ee / E, e = ee - r * E;
            float t = 0.0f;
#pragma unroll
            for (int k2 = 0; k2 < KSW; ++k2) t += red[((k2 * 2 + r) * E + e) * 32 + lane];
            const int c = e & 3, mt = e >> 2;
            const int row = g + ((c & 2) ? 8 : 0);
            const int m = mt * 8 + 2 * q + (c & 1);
            if (m < M)
                out[(size_t)m * N + ((size_t)blockIdx.x * 2 + r) * 16 + row] =
                    __float2bfloat16(esc_out<TOK, EL>(t, tab + r * TW, corr, r, row, m));
        }
    }
}

template <int S2, int MINB, int EL>
void launch_cpx(const torch::Tensor& wc, const torch::Tensor& tab, const torch::Tensor& x, torch::Tensor& out,
                int M, int N, int K, int dly) {
    const int smem = S2 * 16 * 32 * 4 + 2 * TW * 4 + 2 * CAP * 32 * 4 + (S2 / 2) * 2 * 4 * 2 * 32 * 16 + 2 * 16 * 33 * 4;
    auto kern = cpx_k<S2, MINB, EL>;
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    kern<<<N / 32, (S2 + (EL == 12 ? 0 : 1)) * 32, smem, at::cuda::getCurrentCUDAStream()>>>(
        (const uint4*)wc.data_ptr(), tab.data_ptr<int>(), (const __nv_bfloat16*)x.data_ptr(),
        (__nv_bfloat16*)out.data_ptr(), M, N, K, dly);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor cpx(torch::Tensor x, torch::Tensor wc, torch::Tensor tab, int64_t n, int64_t s, int64_t minb, int64_t el,
                  int64_t dly) {
    TORCH_CHECK(x.dim() == 2 && x.scalar_type() == torch::kBFloat16 && x.is_contiguous(), "sk4h cpx: x must be [M, K] bf16");
    const int M = (int)x.size(0), K = (int)x.size(1), N = (int)n;
    TORCH_CHECK(M >= 17 && M <= 32 && K % 64 == 0 && K <= 8192 && N % 32 == 0 && wc.size(1) * 64 == K &&
                wc.size(0) * 16 >= N && tab.size(0) == wc.size(0), "sk4h cpx: unsupported shape");
    auto out = torch::empty({M, N}, x.options());
    switch ((int)el * 1000 + (int)s * 10 + (int)minb) {
        case 11161: launch_cpx<16, 1, 11>(wc, tab, x, out, M, N, K, (int)dly); break;
        default: TORCH_CHECK(false, "sk4h cpx: no kernel for s ", s, " minb ", minb, " el ", el);
    }
    return out;
}

// grid CS x N/32 in clusters of CS (consecutive blockIdx.x); smem: RB [CS][S][2][MT][32][4] f32 (rank 0's receive
// slots), tab [2][TW], xs [2][CAP][TOK], corr [2][16][TOK + 1]
template <int MT, int S, int CS, int MINB, int EL>
__global__ void __launch_bounds__((S + 1) * 32, MINB) cw2s_k(const uint4* __restrict__ wc, const int* __restrict__ tabg,
                                                           const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
                                                           int M, int N, int K, int dly) {
    constexpr int TOK = MT * 8, EF = 2 * MT * 128;              // EF: floats of one warp's partials
    extern __shared__ __align__(16) float RB[];
    int* tab = reinterpret_cast<int*>(RB + CS * S * EF);
    uint32_t* xs = reinterpret_cast<uint32_t*>(tab + 2 * TW);
    float* corr = reinterpret_cast<float*>(xs + 2 * CAP * TOK);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, q = lane & 3;
    const int rank = (int)cta_rank();
    const size_t b = blockIdx.x / CS;                             // the pair: row blocks 2b, 2b + 1
    const int KG = K / 64;
    cl_arrive_relaxed();                                          // phase 0: this CTA has started
    if (warp == S) {
        if (rank == 0) esc_warp<TOK, EL>(tab, xs, corr, tabg, b, x, M, K, lane, dly);
        cl_wait();
    } else {
        const int ka = rank * KG / CS, kn = (rank + 1) * KG / CS - ka;   // this CTA's groups [ka, ka + kn)
        const int g0 = ka + warp * kn / S, n = ka + (warp + 1) * kn / S - g0;
        const size_t bstride = (size_t)KG * 96;                    // uint4s of one row block
        const uint4* ap = wc + b * 2 * bstride + lane;
        float d[2][MT][4];
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) d[r][mt][0] = d[r][mt][1] = d[r][mt][2] = d[r][mt][3] = 0.0f;
        C2B<MT> buf[2];
        if (n > 0) c2_load<MT>(buf[0], ap, bstride, x, M, K, g0, g, q);
        for (int i = 0; i < n; i += 2) {
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                if (i + u < n) {
                    if (i + u + 1 < n) c2_load<MT>(buf[u ^ 1], ap, bstride, x, M, K, g0 + i + u + 1, g, q);
                    c2_mma<MT>(d, buf[u]);
                }
            }
        }
        cl_wait();                                                // every CTA of the cluster has started
        float* dst = RB + (size_t)(rank * S + warp) * EF + lane * 4;
        if (rank == 0) {
#pragma unroll
            for (int r = 0; r < 2; ++r)
#pragma unroll
                for (int mt = 0; mt < MT; ++mt)
                    *reinterpret_cast<float4*>(dst + (r * MT + mt) * 128) = make_float4(d[r][mt][0], d[r][mt][1], d[r][mt][2], d[r][mt][3]);
        } else {
            const uint32_t ra = mapa(s2u(dst), 0u);
#pragma unroll
            for (int r = 0; r < 2; ++r)
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) st_cl4(ra + (r * MT + mt) * 512, d[r][mt][0], d[r][mt][1], d[r][mt][2], d[r][mt][3]);
        }
    }
    cl_arrive_release();                                          // phase 1: partials (and rank 0's escapes) are in
    cl_wait();
    if (rank != 0) return;
    __syncthreads();
    for (int i = threadIdx.x; i < 2 * MT * 32; i += (S + 1) * 32) {   // slot (r, mt, ln): rows gg, gg + 8; tokens t, t + 1
        const int r = i / (MT * 32), mt = (i / 32) % MT, ln = i & 31, gg = ln >> 2, t = mt * 8 + 2 * (ln & 3);
        float4 v = *reinterpret_cast<const float4*>(RB + (r * MT + mt) * 128 + ln * 4);
        for (int s2 = 1; s2 < CS * S; ++s2) {
            const float4 w = *reinterpret_cast<const float4*>(RB + (size_t)s2 * EF + (r * MT + mt) * 128 + ln * 4);
            v.x += w.x; v.y += w.y; v.z += w.z; v.w += w.w;
        }
        const float sc = __int_as_float(tab[r * TW + 1]);
        const float* c0 = corr + (r * 16 + gg) * (TOK + 1);
        const float* c8 = corr + (r * 16 + gg + 8) * (TOK + 1);
        __nv_bfloat16* o = out + (b * 2 + r) * 16 + gg;
        if (t < M) {
            o[(size_t)t * N] = __float2bfloat16((v.x + c0[t]) * sc);
            o[(size_t)t * N + 8] = __float2bfloat16((v.z + c8[t]) * sc);
        }
        if (t + 1 < M) {
            o[(size_t)(t + 1) * N] = __float2bfloat16((v.y + c0[t + 1]) * sc);
            o[(size_t)(t + 1) * N + 8] = __float2bfloat16((v.w + c8[t + 1]) * sc);
        }
    }
}

template <int MT, int S, int CS, int MINB, int EL>
void launch_cw2s(const torch::Tensor& wc, const torch::Tensor& tab, const torch::Tensor& x, torch::Tensor& out,
                 int M, int N, int K, int dly) {
    const int smem = CS * S * 2 * MT * 128 * 4 + 2 * TW * 4 + 2 * CAP * MT * 8 * 4 + 2 * 16 * (MT * 8 + 1) * 4;
    auto kern = cw2s_k<MT, S, CS, MINB, EL>;
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(CS * (N / 32));
    cfg.blockDim = dim3((S + 1) * 32);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = CS;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, (const uint4*)wc.data_ptr(), (const int*)tab.data_ptr<int>(),
                                      (const __nv_bfloat16*)x.data_ptr(), (__nv_bfloat16*)out.data_ptr(), M, N, K, dly));
}

torch::Tensor cw2s(torch::Tensor x, torch::Tensor wc, torch::Tensor tab, int64_t n, int64_t s, int64_t cs, int64_t minb,
                   int64_t el, int64_t dly) {
    TORCH_CHECK(x.dim() == 2 && x.scalar_type() == torch::kBFloat16 && x.is_contiguous(), "sk4h cw2s: x must be [M, K] bf16");
    const int M = (int)x.size(0), K = (int)x.size(1), N = (int)n;
    TORCH_CHECK(M >= 9 && M <= 16 && K % 64 == 0 && K <= 8192 && N % 32 == 0 && wc.size(1) * 64 == K &&
                wc.size(0) * 16 >= N && tab.size(0) == wc.size(0) && K / 64 >= 2 * cs * s, "sk4h cw2s: unsupported shape");
    auto out = torch::empty({M, N}, x.options());
    switch ((int)el * 1000 + (int)s * 100 + (int)cs * 10 + (int)minb) {
        default: TORCH_CHECK(false, "sk4h cw2s: no kernel for s ", s, " cs ", cs, " minb ", minb, " el ", el);
    }
    return out;
}

}  // namespace skr4h

torch::Tensor sk4h_cw2(torch::Tensor x, torch::Tensor wc, torch::Tensor tab, int64_t n, int64_t s, int64_t nbuf, int64_t minb,
                       int64_t el, int64_t dly) {
    return skr4h::cw2(x, wc, tab, n, s, nbuf, minb, el, dly);
}

torch::Tensor sk4h_cpx(torch::Tensor x, torch::Tensor wc, torch::Tensor tab, int64_t n, int64_t s, int64_t minb, int64_t el,
                       int64_t dly) {
    return skr4h::cpx(x, wc, tab, n, s, minb, el, dly);
}

torch::Tensor sk4h_cw2s(torch::Tensor x, torch::Tensor wc, torch::Tensor tab, int64_t n, int64_t s, int64_t cs, int64_t minb,
                        int64_t el, int64_t dly) {
    return skr4h::cw2s(x, wc, tab, n, s, cs, minb, el, dly);
}
"""

_sk4h = load_inline("okc_skinny_r4h_v3", SK4H_CPP, cuda_sources=SK4H_CUDA, functions=["sk4h_cw2", "sk4h_cpx", "sk4h_cw2s"],
                    extra_cuda_cflags=["-O3"], verbose=False)

_skinny4h_prev_run = run
_skinny4h_prev_default = default
SKINNY4H_PREV_CONFIG = dict(CONFIG)


def run(data, state, cfg):
    if cfg["path"] in ("cw2h", "cpxh", "cw2sh"):  # skinny round 4 (s34): the escape-warp kernels
        x, layer, n = data["x"], data["config"]["layer"], data["config"]["n"]
        c = state["skc"].get(layer)
        m = x.shape[0]
        ok = c is not None and _skinny4_nosplit(state, layer) and n % 32 == 0 and n <= c[0].shape[0] * 16
        if ok and cfg["path"] == "cw2h" and 9 <= m <= 16:
            return _sk4h.sk4h_cw2(x, c[0], c[1], n, cfg["s"], cfg["nbuf"], cfg["minb"], cfg["el"], cfg.get("dly", 0))
        if ok and cfg["path"] == "cpxh" and 17 <= m <= 32:
            return _sk4h.sk4h_cpx(x, c[0], c[1], n, cfg["s"], cfg["minb"], cfg["el"], cfg.get("dly", 0))
        if ok and cfg["path"] == "cw2sh" and 9 <= m <= 16:
            return _sk4h.sk4h_cw2s(x, c[0], c[1], n, cfg["s"], cfg["cs"], cfg["minb"], cfg["el"], cfg.get("dly", 0))
        return _skinny4h_prev_run(data, state, SKINNY4H_PREV_CONFIG.get((layer, m)) or _skinny4h_prev_default(m, layer))
    return _skinny4h_prev_run(data, state, cfg)


def _skinny4_h(c, dly, probe):
    if dly:
        c["dly"] = dly
    if probe:
        c["probe"] = True
    return c


def W2H(s, nbuf, minb, el, dly=0, probe=False):
    return _skinny4_h({"path": "cw2h", "s": s, "nbuf": nbuf, "minb": minb, "el": el}, dly, probe)


def PXH(s, minb, el, dly=0, probe=False):
    return _skinny4_h({"path": "cpxh", "s": s, "minb": minb, "el": el}, dly, probe)


def W2SH(s, cs, minb, el, dly=0):
    return _skinny4_h({"path": "cw2sh", "s": s, "cs": cs, "minb": minb, "el": el}, dly, False)


# ---- skinny's round-4 shapes (claim run in lab/notebook/skinny.md, round 4) ------------------------------------------
# Both routes need a table without split escapes (_skinny4_nosplit); otherwise the previous merge's route runs.
# qkv_gate at 9-16 tokens: 12-bit cw2 with k split over clusters of 3 (216 CTAs, two an SM: every SM busy; r17 ran r10's
# BF16 32-row tile on 72 of the 132 SMs). pooler at 17-32 tokens: r14's cpx with an escape warp (a 17th warp that
# streams nothing) that loads the tables, gathers the escape x 4 us into the kernel (after the cold start, finished
# before the stream: s33, s34) and sums each output's escape terms off the stream. pooler at 9-16 tokens is not routed
# here: compress's c_r4 (11-bit planes) beat this section's cw2 escape-warp kernel there head to head (16:33 run).
SKINNY4 = {
    ("qkv_gate", 16): W2S(7, 3, 2, 0),                 # s33 10.78 vs 11.51, s34 10.49 vs 11.29 (r17's BF16 tile 2)
    ("pooler", 32): PXH(16, 1, 11, dly=4 * 1980),     # s33 17.00 vs 17.46, s34 16.98 vs 17.53 (r17's cpx EL 7)
}
CONFIG = {**CONFIG, **SKINNY4}


def default(m, layer):
    if layer != "router" and 8 < m <= 32:        # 9-15 / 17-31 tokens take the scored entry with the same token tiles
        near = 16 if m <= 16 else 32
        if (layer, near) in SKINNY4:
            return SKINNY4[(layer, near)]
    return _skinny4_prev_default(m, layer)


def configs_for(m, layer):
    """harness/sweep.py: sk_r4g's config for the shape, then the previous merge's configs_for."""
    base = CONFIG.get((layer, m)) or default(m, layer)
    return [base] + [c for c in _skinny4_prev_configs_for(m, layer) if c != base]


def kernel_fn(data, state):
    m, layer = data["config"]["m"], data["config"]["layer"]
    return run(data, state, CONFIG.get((layer, m)) or default(m, layer))


# ==== skinny round 4, s50 (lab/notebook/skinny.md): r17's xsq_k (qkv_gate 17-32) with pairs interleaved over clusters =
# DYN 0 = r17's xsq_k (the control, same algorithm in this module); DYN 4 = the row-block pairs are dealt to the 15
# clusters round-robin (cluster c: pairs c, c + 15, ...) instead of contiguous ranges, so the clusters' opening reads
# are spread over all of W instead of 15 contiguous 1.9 MB regions (a plain read in the same grid gets its first data at
# 1.0 us, xsq's first multiply waits 3.5 us; s45, s48, s49).
SK4I_CPP = ("torch::Tensor sk4i_xsq(torch::Tensor x, torch::Tensor wc, torch::Tensor tab, int64_t n, int64_t cl, int64_t wpp,"
            " int64_t nbuf, int64_t ncl, int64_t nxs, int64_t ord, torch::Tensor stamps, int64_t dyn);")

SK4I_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <algorithm>

namespace skr4i {

constexpr int CAP = 60;              // escape entries a block (cfmt.CCAP)
constexpr int TW = 8 + 2 * CAP;      // int32 words of a block's table (cfmt.CTW): 512 bytes
constexpr int SMEM_MAX = 232448;     // 227 KB of dynamic shared memory a CTA
constexpr int NST = 5;               // phase stamps a warp: start, first multiply done, stream done, cluster barrier, end

__device__ __forceinline__ void mma16816(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
    return r;
}
__device__ __forceinline__ uint32_t lop3_ea(uint32_t a, uint32_t b, uint32_t c) {   // (a & b) | c
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}
__device__ __forceinline__ uint32_t opaque(uint32_t v) { asm volatile("mov.b32 %0, %0;" : "+r"(v)); return v; }

// compress's dec8 (mode 0), its two masks in registers: (n & 0x87878787) | 0x38383838 is then one LOP3, not two
__device__ __forceinline__ void dec8r(uint32_t l0, uint32_t l1, uint32_t n, uint32_t m87, uint32_t c38, uint32_t (&a)[4]) {
    const uint32_t hlo = lop3_ea(n, m87, c38);
    const uint32_t hhi = lop3_ea(__funnelshift_r(n, n, 4), m87, c38);
    a[0] = prmt(l0, hlo, 0x5140u);
    a[1] = prmt(l0, hlo, 0x7362u);
    a[2] = prmt(l1, hhi, 0x5140u);
    a[3] = prmt(l1, hhi, 0x7362u);
}

__device__ __forceinline__ uint32_t s2u(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s2u(smem)), "l"(gmem));
}
__device__ __forceinline__ uint32_t cta_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r)); return r; }
__device__ __forceinline__ uint32_t mapa(uint32_t a, uint32_t rank) {
    uint32_t r;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(rank));
    return r;
}
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t cnt) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(bar), "r"(cnt) : "memory");
}
__device__ __forceinline__ void cp_async_mbar_arrive(uint32_t bar) {   // arrives once this thread's cp.asyncs so far land
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait0(uint32_t bar) {             // phase 0 of a one-shot barrier
    uint32_t ok = 0;
    while (!ok)
        asm volatile("{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], 0;\n\tselp.u32 %0, 1, 0, p;\n\t}\n"
                     : "=r"(ok) : "r"(bar) : "memory");
}
__device__ __forceinline__ long long gtimer() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ void cl_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cl_arrive_release() { asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void st_cl4(uint32_t addr, float a, float b, float c, float d) {
    asm volatile("st.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4};\n" :: "r"(addr), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}

// one pair-unit: 64 columns of two 16-row blocks against MT token tiles (x fragments shared by both blocks)
template <int MT>
__device__ __forceinline__ void mma_pair(float (&d)[2][MT][4], const uint4 (&a)[2][3], const uint4 (&xb)[MT][2],
                                         uint32_t m87, uint32_t c38) {
    uint32_t w[2][4];
#pragma unroll
    for (int r = 0; r < 2; ++r) dec8r(a[r][0].x, a[r][0].y, a[r][2].x, m87, c38, w[r]);
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) mma16816(d[r][mt], w[r][0], w[r][1], w[r][2], w[r][3], xb[mt][0].x, xb[mt][0].y);
#pragma unroll
    for (int r = 0; r < 2; ++r) dec8r(a[r][0].z, a[r][0].w, a[r][2].y, m87, c38, w[r]);
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) mma16816(d[r][mt], w[r][0], w[r][1], w[r][2], w[r][3], xb[mt][0].z, xb[mt][0].w);
#pragma unroll
    for (int r = 0; r < 2; ++r) dec8r(a[r][1].x, a[r][1].y, a[r][2].z, m87, c38, w[r]);
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) mma16816(d[r][mt], w[r][0], w[r][1], w[r][2], w[r][3], xb[mt][1].x, xb[mt][1].y);
#pragma unroll
    for (int r = 0; r < 2; ++r) dec8r(a[r][1].z, a[r][1].w, a[r][2].w, m87, c38, w[r]);
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) mma16816(d[r][mt], w[r][0], w[r][1], w[r][2], w[r][3], xb[mt][1].z, xb[mt][1].w);
}

__device__ __forceinline__ void ldw2(uint4 (&b)[2][3], const uint4* __restrict__ p, size_t bst) {
    b[0][0] = __ldcs(p);
    b[0][1] = __ldcs(p + 32);
    b[0][2] = __ldcs(p + 64);
    b[1][0] = __ldcs(p + bst);
    b[1][1] = __ldcs(p + bst + 32);
    b[1][2] = __ldcs(p + bst + 64);
}

// x fragments of one 64-column group for MT token tiles, straight from global (xsd): columns 16q .. 16q + 15 of token
// row mt * 8 + g, zero for rows >= M
template <int MT>
__device__ __forceinline__ void ldx(uint4 (&xb)[MT][2], const __nv_bfloat16* __restrict__ xg, int M, int K, int g) {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        if (mt * 8 + g < M) {
            const uint4* xr = reinterpret_cast<const uint4*>(xg + (size_t)(mt * 8) * K);
            xb[mt][0] = __ldg(xr);
            xb[mt][1] = __ldg(xr + 1);
        } else {
            xb[mt][0] = make_uint4(0u, 0u, 0u, 0u);
            xb[mt][1] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

// x element (t, kk) of the staged slice (kk < kS), in the swizzled layout
__device__ __forceinline__ int xidx(int t, int kk, int TOK) {
    return ((((kk >> 6) * TOK) + t) << 6) + ((((kk >> 3) & 7) ^ (t & 7)) << 3) + (kk & 7);
}

// the escape entries of this warp's two row blocks whose column lies in [k0 + kb, k0 + kb + kw): one fmaf per entry and
// token into the fragment it belongs to (row g or g + 8, tokens mt * 8 + 2q and + 1). XS: x from the staged slice.
template <int MT, bool XS>
__device__ __forceinline__ void add_escapes(float (&d)[2][MT][4], const int* tab2, const __nv_bfloat16* xs,
                                            const __nv_bfloat16* __restrict__ x, int M, int K, int k0, int kb, int kw,
                                            int lane, int g, int q) {
    constexpr int TOK = MT * 8;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int* tb = tab2 + r * TW;
        const int cnt = tb[0];
        const int c0 = lane < cnt ? tb[8 + 2 * lane] : 0, c1 = lane + 32 < cnt ? tb[8 + 2 * (lane + 32)] : 0;
        const unsigned in0 = __ballot_sync(0xffffffffu, lane < cnt && (unsigned)((c0 & 8191) - k0 - kb) < (unsigned)kw);
        const unsigned in1 = __ballot_sync(0xffffffffu, lane + 32 < cnt && (unsigned)((c1 & 8191) - k0 - kb) < (unsigned)kw);
        for (int h = 0; h < 2; ++h) {
            unsigned msk = h ? in1 : in0;
            while (msk) {
                const int e = (__ffs(msk) - 1) + 32 * h;
                msk &= msk - 1;
                const int code = tb[8 + 2 * e], row = code >> 13, kabs = code & 8191, kk = kabs - k0;
                const float delta = __int_as_float(tb[9 + 2 * e]);
                if (g == (row & 7)) {
                    const bool hi = (row & 8) != 0;                  // rows g + 8 are fragment registers 2, 3
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        const int t0 = mt * 8 + 2 * q;
                        float x0, x1;
                        if (XS) {
                            x0 = __bfloat162float(xs[xidx(t0, kk, TOK)]);
                            x1 = __bfloat162float(xs[xidx(t0 + 1, kk, TOK)]);
                        } else {
                            x0 = t0 < M ? __bfloat162float(x[(size_t)t0 * K + kabs]) : 0.0f;
                            x1 = t0 + 1 < M ? __bfloat162float(x[(size_t)(t0 + 1) * K + kabs]) : 0.0f;
                        }
                        if (hi) {
                            d[r][mt][2] = fmaf(x0, delta, d[r][mt][2]);
                            d[r][mt][3] = fmaf(x1, delta, d[r][mt][3]);
                        } else {
                            d[r][mt][0] = fmaf(x0, delta, d[r][mt][0]);
                            d[r][mt][1] = fmaf(x1, delta, d[r][mt][1]);
                        }
                    }
                }
            }
        }
    }
}

// each active warp's two partials into their owners' receive slots (rb % CL owns rb; DSMEM, or local), one cluster
// barrier, then the owner adds the CL x WPP partials of each row block it owns, scales and stores BF16.
template <int MT>
__device__ __forceinline__ void finish(const float (&d)[2][MT][4], bool act, float* RB, const int* tab, __nv_bfloat16* out,
                                       int M, int N, int CL, int WPP, int OWN, int rank, int p, int wk, int R, int pa, int ps,
                                       int tid, int lane, int NT, uint32_t mbt, long long* st) {
    constexpr int EF = MT * 128, EF4 = MT * 32;
    if (CL > 1) cl_wait();                                          // every CTA of the cluster has started
    if (act) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int rb = 2 * p + r, own = rb % CL;
            float* dst = RB + ((size_t)(rank * WPP + wk) * OWN + rb / CL) * EF + lane * 4;
            if (own == rank) {
#pragma unroll
                for (int mt = 0; mt < MT; ++mt)
                    *reinterpret_cast<float4*>(dst + mt * 128) = make_float4(d[r][mt][0], d[r][mt][1], d[r][mt][2], d[r][mt][3]);
            } else {
                const uint32_t ra = mapa(s2u(dst), (uint32_t)own);
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) st_cl4(ra + mt * 512, d[r][mt][0], d[r][mt][1], d[r][mt][2], d[r][mt][3]);
            }
        }
    }
    if (CL > 1) { cl_arrive_release(); cl_wait(); }
    else __syncthreads();
    if (st && lane == 0) st[3] = gtimer();
    mbar_wait0(mbt);                                                // the tables (the owner needs the scales)
    const int nown = rank < R ? (R - rank + CL - 1) / CL : 0, NS = CL * WPP;
    for (int i = tid; i < nown * EF4; i += NT) {
        const int oi = i / EF4, j = i - oi * EF4;
        const int rb = rank + oi * CL;
        float4 v = reinterpret_cast<const float4*>(RB + (size_t)oi * EF)[j];
        for (int s = 1; s < NS; ++s) {
            const float4 r = reinterpret_cast<const float4*>(RB + ((size_t)s * OWN + oi) * EF)[j];
            v.x += r.x; v.y += r.y; v.z += r.z; v.w += r.w;
        }
        const float sc = __int_as_float(tab[rb * TW + 1]);
        const int ln = j & 31, t = (j >> 5) * 8 + 2 * (ln & 3);
        __nv_bfloat16* o = out + (size_t)(2 * (pa + (rb >> 1) * ps) + (rb & 1)) * 16 + (ln >> 2);
        if (t < M) {
            o[(size_t)t * N] = __float2bfloat16(v.x * sc);
            o[(size_t)t * N + 8] = __float2bfloat16(v.z * sc);
        }
        if (t + 1 < M) {
            o[(size_t)(t + 1) * N] = __float2bfloat16(v.y * sc);
            o[(size_t)(t + 1) * N + 8] = __float2bfloat16(v.w * sc);
        }
    }
    if (st && lane == 0) st[4] = gtimer();
}

// Shared memory: [xs [G][TOK][64] bf16 (xsq only)] | RB [CL x WPP][OWN][MT 128] f32 receive slots (fragment order
// [mt][lane][4]) | tab [2 pmax][TW] int32 | 9 mbarriers (x stages 0..7, the tables 8)
template <int MT, int NBUF, int MAXW, bool XS, int DYN>
__global__ void __launch_bounds__(MAXW * 32, 1) xsq_k(const uint4* __restrict__ wc, const int* __restrict__ tabg,
                                                    const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out,
                                                    int M, int N, int K, int CL, int ncl, int WPP, int pmax, int NXS, int ORD,
                                                    long long* __restrict__ stamps) {
    constexpr int TOK = MT * 8;
    long long* st = stamps ? stamps + ((size_t)blockIdx.x * MAXW + (threadIdx.x >> 5)) * NST : nullptr;
    if (st && (threadIdx.x & 31) == 0) st[0] = gtimer();
    const int NT = blockDim.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, q = lane & 3;
    const int KG = K >> 6, G = KG / CL, kS = G * 64, GW = G / WPP;
    const int rank = CL > 1 ? (int)cta_rank() : 0;
    const int cid = blockIdx.x / CL, NRP = N >> 5;
    const int pA = (int)((long long)cid * NRP / ncl);
    const int P = DYN == 4 ? (NRP - cid + ncl - 1) / ncl : (int)((long long)(cid + 1) * NRP / ncl) - pA;
    const int pa = DYN == 4 ? cid : pA, ps = DYN == 4 ? ncl : 1, R = 2 * P;
    const int k0 = rank * kS;
    const int OWN = (2 * pmax + CL - 1) / CL;
    extern __shared__ __align__(16) unsigned char smem[];
    __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem);
    float* RB = reinterpret_cast<float*>(smem + (XS ? (size_t)TOK * kS * 2 : (size_t)0));
    int* tab = reinterpret_cast<int*>(RB + (size_t)CL * WPP * OWN * MT * 128);
    const uint32_t mb = s2u(tab + 2 * pmax * TW), mbt = mb + 8 * 8;
    int* pcnt = reinterpret_cast<int*>(reinterpret_cast<unsigned char*>(tab + 2 * pmax * TW) + 80);   // DYN: a counter a pair

    if (CL > 1) cl_arrive_relaxed();                               // phase 1: this CTA has started

    const int p = warp / WPP, wk = warp - p * WPP;
    const bool act = p < P;
    if (tid == 0) {
        if (XS)
            for (int s = 0; s < NXS; ++s) mbar_init(mb + 8 * s, NT);
        mbar_init(mbt, NT);
    }
    if (DYN == 1 && tid < pmax) pcnt[tid] = WPP * (NBUF - 1);           // the first NBUF - 1 grabs of each warp are fixed
    if (XS)
        for (int i = tid; i < (TOK - M) * (kS >> 3); i += NT) {    // token rows M .. TOK - 1 of the slice are zero
            const int t = M + i / (kS >> 3), j = i - (t - M) * (kS >> 3);
            *reinterpret_cast<uint4*>(xs + ((((j >> 3) * TOK + t) << 6) + (((j & 7) ^ (t & 7)) << 3))) = make_uint4(0u, 0u, 0u, 0u);
        }
    __syncthreads();                                                // mbarriers initialised, zero rows written
    const size_t bst = (size_t)KG * 96;                              // uint4s between the pair's two row blocks
    const uint4* pw = wc + ((size_t)(2 * (pa + p * ps)) * KG + (size_t)rank * G + (size_t)wk * GW) * 96 + lane;
    const __nv_bfloat16* xg = x + (size_t)g * K + k0 + wk * GW * 64 + 16 * q;   // xsd: this lane's x of unit 0
    uint4 buf[NBUF][2][3];
    uint4 xbuf[XS ? 1 : NBUF][MT][2];
    const int UPS = XS ? GW / NXS : 1, lups = __ffs(UPS) - 1, lwpp = __ffs(WPP) - 1;   // GW, WPP, NXS: powers of two
    const int nst = (M * WPP * UPS) << 3;                            // xsq: 16-byte chunks of one x stage
    auto stage = [&](int s) {                                       // xsq: x stage s = units [s UPS, (s + 1) UPS) of every stretch
        for (int i = tid; i < nst; i += NT) {
            const int c = i & 7, r = i >> 3, u = r & (UPS - 1), r2 = r >> lups, w2 = r2 & (WPP - 1), t = r2 >> lwpp;
            const int gi = w2 * GW + s * UPS + u;
            cp_async16(xs + (((gi * TOK + t) << 6) + ((c ^ (t & 7)) << 3)), x + (size_t)t * K + k0 + gi * 64 + c * 8);
        }
        cp_async_mbar_arrive(mb + 8 * s);
    };
    if (XS && ORD == 0) stage(0);
    if (act) {                                                      // this warp's first NBUF - 1 pair-units (and xsd: their x)
#pragma unroll
        for (int v = 0; v < NBUF - 1; ++v)
            if (v < GW) {
                ldw2(buf[v], pw + v * 96, bst);
                if (!XS) ldx<MT>(xbuf[XS ? 0 : v], xg + v * 64, M, K, g);
            }
    }
    if (XS && (DYN != 3 || !act))                                  // DYN 3: active warps issue stages 1.. after their first mma
        for (int s = ORD == 0 ? 1 : 0; s < NXS; ++s) stage(s);
    for (int i = tid; i < R * (TW / 4); i += NT) {                // the tables of the cluster's R row blocks
        const int rb = i >> 5, j = i & 31;
        cp_async16(tab + rb * TW + j * 4, tabg + (size_t)(2 * (pa + (rb >> 1) * ps) + (rb & 1)) * TW + j * 4);
    }
    cp_async_mbar_arrive(mbt);

    float d[2][MT][4];
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) d[r][mt][0] = d[r][mt][1] = d[r][mt][2] = d[r][mt][3] = 0.0f;
    if (DYN == 1 && act) {
        // DYN 1: the pair's G groups of this CTA's k-slice are shared by its WPP warps through a shared counter (grab j ->
        // group (j % WPP) GW + j / WPP, so the x stages are used in order); NBUF - 1 units in flight as before. The warp
        // whose data comes back first takes more groups. Warp wk 0 adds every escape of the pair's slice afterwards.
        const uint32_t m87 = opaque(0x87878787u), c38 = opaque(0x38383838u);
        const uint4* pw0 = wc + ((size_t)(2 * (pa + p * ps)) * KG + (size_t)rank * G) * 96 + lane;
        const uint4* xq0 = reinterpret_cast<const uint4*>(xs) + g * 8 + ((2 * q) ^ g);
        const uint4* xq1 = reinterpret_cast<const uint4*>(xs) + g * 8 + ((2 * q + 1) ^ g);
        int un[NBUF];
#pragma unroll
        for (int v = 0; v < NBUF; ++v) {
            const int j = wk + WPP * v;
            un[v] = (v < NBUF - 1 && j < G) ? (j & (WPP - 1)) * GW + (j >> lwpp) : -1;
        }
        // the prologue already loaded groups wk GW + v (v < NBUF - 1) into buf[v]: the same units as un[v]
        bool first = true;
        for (;;) {
            bool done = false;
#pragma unroll
            for (int v = 0; v < NBUF; ++v) {
                if (!done) {
                    const int gc = un[v];
                    if (gc < 0) {
                        done = true;
                    } else {
                        int j = 0;
                        if (lane == 0) j = atomicAdd(pcnt + p, 1);
                        j = __shfl_sync(0xffffffffu, j, 0);
                        const int gn = j < G ? (j & (WPP - 1)) * GW + (j >> lwpp) : -1;
                        un[(v + NBUF - 1) % NBUF] = gn;
                        if (gn >= 0) ldw2(buf[(v + NBUF - 1) % NBUF], pw0 + (size_t)gn * 96, bst);
                        mbar_wait0(mb + 8 * ((gc & (GW - 1)) >> lups));
#pragma unroll
                        for (int mt = 0; mt < MT; ++mt) {
                            xbuf[0][mt][0] = xq0[(size_t)gc * TOK * 8 + mt * 64];
                            xbuf[0][mt][1] = xq1[(size_t)gc * TOK * 8 + mt * 64];
                        }
                        mma_pair<MT>(d, buf[v], xbuf[0], m87, c38);
                        if (st && first && lane == 0) st[1] = gtimer();
                        first = false;
                    }
                }
            }
            if (done) break;
        }
        for (int s = 0; s < NXS; ++s) mbar_wait0(mb + 8 * s);       // every x stage (the escapes read any column)
        mbar_wait0(mbt);                                            // the tables have landed
        if (wk == 0) add_escapes<MT, XS>(d, tab + 2 * p * TW, xs, x, M, K, k0, 0, G * 64, lane, g, q);
    }
    if (DYN != 1 && act) {
        // the stream: GW pair-units, NBUF - 1 in flight
        const uint32_t m87 = opaque(0x87878787u), c38 = opaque(0x38383838u);
        const uint4* xp0 = reinterpret_cast<const uint4*>(xs) + wk * GW * TOK * 8 + g * 8 + ((2 * q) ^ g);
        const uint4* xp1 = reinterpret_cast<const uint4*>(xs) + wk * GW * TOK * 8 + g * 8 + ((2 * q + 1) ^ g);
        const uint4* pn = pw + (NBUF - 1) * 96;
        const __nv_bfloat16* xn = xg + (NBUF - 1) * 64;
        for (int i = 0; i < GW; i += NBUF) {
#pragma unroll
            for (int v = 0; v < NBUF; ++v) {
                if (i + v < GW) {
                    if (XS && ((i + v) & (UPS - 1)) == 0) mbar_wait0(mb + 8 * ((i + v) >> lups));
                    if (i + v + NBUF - 1 < GW) {
                        ldw2(buf[(v + NBUF - 1) % NBUF], pn, bst);
                        pn += 96;
                        if (!XS) {
                            ldx<MT>(xbuf[XS ? 0 : (v + NBUF - 1) % NBUF], xn, M, K, g);
                            xn += 64;
                        }
                    }
                    if (XS) {
#pragma unroll
                        for (int mt = 0; mt < MT; ++mt) {
                            xbuf[0][mt][0] = xp0[mt * 64];
                            xbuf[0][mt][1] = xp1[mt * 64];
                        }
                        xp0 += TOK * 8;
                        xp1 += TOK * 8;
                    }
                    mma_pair<MT>(d, buf[v], xbuf[XS ? 0 : v], m87, c38);
                    if (st && i + v == 0 && lane == 0) st[1] = gtimer();
                    if (DYN == 3 && XS && i + v == 0)
                        for (int s = ORD == 0 ? 1 : 0; s < NXS; ++s) stage(s);
                }
            }
        }
        mbar_wait0(mbt);                                            // the tables have landed
        add_escapes<MT, XS>(d, tab + 2 * p * TW, xs, x, M, K, k0, wk * GW * 64, GW * 64, lane, g, q);
    }
    if (st && lane == 0) st[2] = gtimer();
    finish<MT>(d, act, RB, tab, out, M, N, CL, WPP, OWN, rank, p, wk, R, pa, ps, tid, lane, NT, mbt, st);
}

inline size_t smem_for(bool XS, int MT, int N, int K, int CL, int WPP, int ncl, int* pmax_out) {
    const int NRP = N / 32, kS = K / CL, pmax = (NRP + ncl - 1) / ncl, own = (2 * pmax + CL - 1) / CL;
    if (pmax_out) *pmax_out = pmax;
    return (XS ? (size_t)MT * 8 * kS * 2 : (size_t)0) + (size_t)CL * WPP * own * MT * 128 * 4 + (size_t)2 * pmax * TW * 4 + 80
           + (size_t)4 * pmax + 16;
}

inline cudaLaunchConfig_t make_cfg(int CL, int ncl, int nthreads, size_t smem, cudaLaunchAttribute* attr) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(CL * ncl);
    cfg.blockDim = dim3(nthreads);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = CL;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    return cfg;
}

template <int MT, int NBUF, int MAXW, bool XS, int DYN>
void launch(const torch::Tensor& wc, const torch::Tensor& tab, const torch::Tensor& x, torch::Tensor& out,
            int M, int N, int K, int CL, int WPP, int ncl, int NXS, int ORD, long long* stamps) {
    int pmax = 0;
    const size_t smem = smem_for(XS, MT, N, K, CL, WPP, ncl, &pmax);
    TORCH_CHECK(smem <= (size_t)SMEM_MAX, "sk3q: ", smem, " bytes of shared memory");
    TORCH_CHECK(pmax * WPP <= MAXW, "sk3q: ", pmax * WPP, " warps > ", MAXW);
    auto kern = xsq_k<MT, NBUF, MAXW, XS, DYN>;
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    cudaLaunchAttribute attr[1];
    cudaLaunchConfig_t cfg = make_cfg(CL, ncl, pmax * WPP * 32, smem, attr);
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, (const uint4*)wc.data_ptr(), (const int*)tab.data_ptr<int>(),
                                      (const __nv_bfloat16*)x.data_ptr(), (__nv_bfloat16*)out.data_ptr(),
                                      M, N, K, CL, ncl, WPP, pmax, NXS, ORD, stamps));
}

// instances (MT, NBUF, MAXW): xsq 10 warps (<= 200 registers) or 20 (<= 96); xsd 10 or 16 (<= 128)
#define SK3Q_PICK(xs_, mt, nb, mw, CALL) if (XS == xs_ && MT == mt && NBUF == nb && W <= mw && !done) { CALL(mt, nb, mw, xs_); done = true; }
#define SK3Q_ALL(CALL) \
    SK3Q_PICK(true, 4, 3, 10, CALL)

torch::Tensor run(bool XS, torch::Tensor x, torch::Tensor wc, torch::Tensor tab, int64_t n, int64_t cl, int64_t wpp,
                  int64_t nbuf, int64_t ncl, int64_t nxs, int64_t ord, torch::Tensor stamps, int64_t dyn) {
    TORCH_CHECK(x.dim() == 2 && x.scalar_type() == torch::kBFloat16 && x.is_contiguous(), "sk3q: x must be [M, K] bf16");
    const int M = (int)x.size(0), K = (int)x.size(1), N = (int)n, CL = (int)cl, WPP = (int)wpp, NBUF = (int)nbuf;
    const int G = K / 64 / std::max(CL, 1), GW = G / std::max(WPP, 1);
    TORCH_CHECK(M >= 9 && M <= 32 && K % 64 == 0 && K <= 8192 && N % 32 == 0 && wc.size(1) * 64 == K &&
                wc.size(0) * 16 >= N && tab.size(0) == wc.size(0) && (CL == 1 || CL == 2 || CL == 4 || CL == 8) &&
                (WPP == 1 || WPP == 2 || WPP == 4) && (K / 64) % (CL * WPP) == 0 && GW >= 2 && ncl >= 1 && ncl <= N / 32,
                "sk3q: unsupported shape");
    TORCH_CHECK(!XS || ((nxs == 1 || nxs == 2 || nxs == 4 || nxs == 8) && nxs <= GW && (GW & (GW - 1)) == 0),
                "sk3q: x stages must be a power of two <= the units a warp");
    auto out = torch::empty({M, N}, x.options());
    const int MT = M <= 16 ? 2 : 4, W = ((N / 32 + (int)ncl - 1) / (int)ncl) * WPP;
    bool done = false;
    long long* stp = stamps.numel() > 0 ? (long long*)stamps.data_ptr<int64_t>() : nullptr;
    TORCH_CHECK(stamps.numel() == 0 || stamps.numel() >= (int64_t)CL * ncl * 20 * NST, "sk3q: stamps too small");
#define SK3Q_LAUNCH(mt, nb, mw, xs_) launch<mt, nb, mw, xs_, 4>(wc, tab, x, out, M, N, K, CL, WPP, (int)ncl, (int)nxs, (int)ord, stp)
    SK3Q_ALL(SK3Q_LAUNCH)
#undef SK3Q_LAUNCH
    TORCH_CHECK(done, "sk3q: no kernel for xs ", XS, " MT ", MT, " nbuf ", NBUF, " warps ", W);
    return out;
}

}  // namespace skr4i

torch::Tensor sk4i_xsq(torch::Tensor x, torch::Tensor wc, torch::Tensor tab, int64_t n, int64_t cl, int64_t wpp,
                       int64_t nbuf, int64_t ncl, int64_t nxs, int64_t ord, torch::Tensor stamps, int64_t dyn) {
    return skr4i::run(true, x, wc, tab, n, cl, wpp, nbuf, ncl, nxs, ord, stamps, dyn);
}

"""

_sk4i = load_inline("okc_ara_xq_v1", SK4I_CPP, cuda_sources=SK4I_CUDA, functions=["sk4i_xsq"],
                    extra_cuda_cflags=["-O3"], verbose=False)

_skinny4i_prev_run = run
_skinny4i_prev_default = default
SKINNY4I_PREV_CONFIG = dict(CONFIG)


def run(data, state, cfg):
    if cfg["path"] == "xsqi":                    # skinny round 4 (s50): xsq_k, DYN 0 / 4 (pairs interleaved over clusters)
        x, layer, n = data["x"], data["config"]["layer"], data["config"]["n"]
        c = state["skc"].get(layer)
        if c is not None and 9 <= x.shape[0] <= 32 and n % 32 == 0 and n <= c[0].shape[0] * 16:
            return _sk4i.sk4i_xsq(x, c[0], c[1], n, cfg["cl"], cfg["wpp"], cfg["nbuf"], cfg["ncl"], cfg["nxs"],
                                  cfg["ord"], state["sk3_nost"], cfg["dyn"])
        m = x.shape[0]
        return _skinny4i_prev_run(data, state, SKINNY4I_PREV_CONFIG.get((layer, m)) or _skinny4i_prev_default(m, layer))
    return _skinny4i_prev_run(data, state, cfg)


def XQI(cl, wpp, nbuf, ncl, dyn, nxs=4, ord=0):
    return {"path": "xsqi", "cl": cl, "wpp": wpp, "nbuf": nbuf, "ncl": ncl, "nxs": nxs, "ord": ord, "dyn": dyn}


# ---- skinny's round-4 addition (sk_r4x / sk_r4xg, lab/notebook/skinny.md 17:30): qkv_gate at 17-32 tokens on xsq_k with the
# row-block pairs dealt to the 15 clusters round-robin (cluster c: pairs c, c + 15, ...), so the clusters' opening reads
# spread over all of W (s50: 13.15 vs 13.52 us for the same kernel with contiguous pairs, first multiply 3.26 vs 3.46).
SKINNY4X = {
    ("qkv_gate", 32): XQI(8, 2, 3, 15, 4),
}
CONFIG = {**CONFIG, **SKINNY4X}
_skinny4x_prev_default = default


def default(m, layer):
    if layer != "router" and 16 < m <= 32 and (layer, 32) in SKINNY4X:   # 17-31 tokens take the 32-token entry
        return SKINNY4X[(layer, 32)]
    return _skinny4x_prev_default(m, layer)


def configs_for(m, layer):
    """harness/sweep.py: sk_r4x's config for the shape, then sk_r4's."""
    base = CONFIG.get((layer, m)) or default(m, layer)
    prev = SKINNY4I_PREV_CONFIG.get((layer, m)) or _skinny4i_prev_default(m, layer)
    return [base] + ([dict(prev)] if prev != base else [])


def kernel_fn(data, state):
    m, layer = data["config"]["m"], data["config"]["layer"]
    return run(data, state, CONFIG.get((layer, m)) or default(m, layer))


# ---- wide_shapes: unpooler m128 cuBLASLt cluster id 4 (4x1x1)
CONFIG[('unpooler', 128)] = {'path':'lt4','near':128,'order':1,'cfg':[66,18,35,1,0,0,4,0,2]}

# ---- gemm lab, round 3 (gm_r4): the 12-bit kernel of gm_r3 with the bisection switches (make_gm_r4_section.py) -------
# lab/notebook/gemm.md (round 3). Round 2's exact 12-bit path (gm_r2_section.py: format, GPU encoder with a bit-exact
# rebuild of W in prepare() and per-layer fallback, register-sourced wgmma, escapes added by an idle producer warp,
# k split over a cluster with partial sums pushed by st.async) with a new consumer loop, PIPE 3: the round-3
# microbenchmark (kernels/lab/gemm/mma_bench.py) ran this loop at 94% of the per-cycle tensor peak with TMA refills,
# where round 2's loop ran ~61-70%. Everything in namespace okc_gemm_r4, module okc_gemm_r4c_v4, entry g4_wgc_gemm.
#
# Format (coordinator.md 11:30; compress's spec, my own layout and encoder): per 16-row block of W a window base hb
# with the block's largest exponent in [hb, hb + 7] (E >> 1); every weight keeps its BF16 low byte (E & 1 | mantissa)
# and a nibble (sign, j = (E >> 1) - hb). The kernel decodes the high byte as (s << 7) | 0x38 | j: the weight times
# 2^(2 (56 - hb)), exact, so its FP32 sums are exact power-of-two multiples and the epilogue scales them back.
# Weights below the window (~1e-4: tiny or zero) decode to +-2^-15 there; a per-CTA table holds each one's scaled value
# w' and -decoded, and an idle producer warp adds x * w' - x * decoded from the shared-memory x tile of that k block
# into a per-CTA correction buffer, which the consumers add to their sums before the k-split reduction.
# Layout: per 128-row tile and 64-column k block, 12 KB = 3 planes x 256 consumer threads x 16 bytes, each thread's
# words in the order of wgmma's A register fragment (rows g, g + 8 of its warp's 16; columns 2q, 2q + 1, 2q + 8,
# 2q + 9 of each k16 step), so a thread loads its 32 weights of a stage with three 16-byte loads and expands them with
# 7 integer instructions per k16 step (LOP3, SHF, LOP3, 4 PRMT) into the four BF16x2 registers of an RS wgmma.

def _g3_wgmma_rs_fn(n):
    r = n // 2
    regs = ", ".join(f"%{i}" for i in range(r))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(r))
    return (f"__device__ __forceinline__ void wgmma_rs_n{n}(float (&d)[{r}], uint32_t a0, uint32_t a1, uint32_t a2,"
            f" uint32_t a3, uint64_t db) {{\n"
            f"    asm volatile(\"{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{r + 5}, 0;\\n\"\n"
            f"        \"wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, {{%{r}, %{r + 1}, %{r + 2},"
            f" %{r + 3}}}, %{r + 4}, p, 1, 1, 0;\\n}}\\n\"\n"
            f"        : {outs}\n"
            f"        : \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"l\"(db), \"r\"(1));\n"
            f"}}\n")


# (nt, stages, split, pipe, reg, probe, ncw, cx, la, ea) instances compiled; every g3c config must use one of them.
G3_INSTANCES = [(32, 6, S, 3, 1, 0, 1, 1, 1, 0) for S in (2, 3, 5)]

G3_CPP = ("torch::Tensor g4_wgc_gemm(torch::Tensor x, torch::Tensor wc, torch::Tensor scales, torch::Tensor esc,"
           " int64_t n, int64_t split, int64_t nt, int64_t stages, int64_t dbg, int64_t pipe, int64_t reg, int64_t probe,"
          " int64_t ncw, int64_t cx, int64_t la, int64_t ea, torch::Tensor ts);")

G3_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace okc_gemm_r4 {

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
// lane 0 arrives, predicated inside the asm (no branch in the loop body; round-3 microbenchmark)
__device__ __forceinline__ void mbar_arrive_if(uint32_t bar, uint32_t pred) {
    asm volatile("{\n.reg .pred p;\n.reg .b64 st;\nsetp.ne.b32 p, %1, 0;\n@p mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n"
                 :: "r"(bar), "r"(pred) : "memory");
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
__device__ __forceinline__ void st_async_v4(uint32_t raddr, float a, float b, float c, float d, uint32_t rbar) {
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
                 :: "r"(raddr), "f"(a), "f"(b), "f"(c), "f"(d), "r"(rbar) : "memory");
}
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
__device__ __forceinline__ float2 lds_f2(uint32_t addr) {
    float2 v;
    asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];\n" : "=f"(v.x), "=f"(v.y) : "r"(addr) : "memory");
    return v;
}
__device__ __forceinline__ uint4 lds_u4(uint32_t addr) {
    uint4 v;
    asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr) : "memory");
    return v;
}
__device__ __forceinline__ float lds_f32(uint32_t addr) {
    float v;
    asm volatile("ld.shared.f32 %0, [%1];\n" : "=f"(v) : "r"(addr) : "memory");
    return v;
}
__device__ __forceinline__ uint32_t lds_u16(uint32_t addr) {
    unsigned short v;
    asm volatile("ld.shared.u16 %0, [%1];\n" : "=h"(v) : "r"(addr) : "memory");
    return (uint32_t)v;
}
__device__ __forceinline__ int lds_s8(uint32_t addr) {
    int v;
    asm volatile("ld.shared.s8 %0, [%1];\n" : "=r"(v) : "r"(addr) : "memory");
    return v;
}
__device__ __forceinline__ void sts_f32(uint32_t addr, float v) {
    asm volatile("st.shared.f32 [%0], %1;\n" :: "r"(addr), "f"(v) : "memory");
}
__device__ __forceinline__ void sts_u32(uint32_t addr, uint32_t v) {
    asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(addr), "r"(v) : "memory");
}
__device__ __forceinline__ void sts_zero4(uint32_t addr) {
    asm volatile("st.shared.v4.u32 [%0], {%1, %1, %1, %1};\n" :: "r"(addr), "r"(0u) : "memory");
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
__device__ __forceinline__ void fence_a(uint32_t (&a)[16]) {
#pragma unroll
    for (int i = 0; i < 16; ++i) asm volatile("" : "+r"(a[i]) :: "memory");
}

// Eight 12-bit weights -> the four BF16x2 registers of an A fragment. lw0/lw1: low bytes of v0..v3 / v4..v7;
// nibble word n, byte c: bits 0-2 j(v_c), bit 3 s(v_{4+(c+3)%4}), bits 4-6 j(v_{4+c}), bit 7 s(v_c).
__device__ __forceinline__ void decode8(uint32_t lw0, uint32_t lw1, uint32_t n, uint32_t& a0, uint32_t& a1, uint32_t& a2,
                                        uint32_t& a3) {
    const uint32_t h0 = (n & 0x87878787u) | 0x38383838u;
    const uint32_t h1 = (__funnelshift_r(n, n, 4) & 0x87878787u) | 0x38383838u;
    a0 = __byte_perm(lw0, h0, 0x5140);
    a1 = __byte_perm(lw0, h0, 0x7362);
    a2 = __byte_perm(lw1, h1, 0x5140);
    a3 = __byte_perm(lw1, h1, 0x7362);
}

__WGMMA_RS__
__WGMMA_SS__

template <int NT> __device__ __forceinline__ void wgmma_rs(float (&d)[NT / 2], const uint32_t (&a)[16], int kk, uint64_t db);
template <> __device__ __forceinline__ void wgmma_rs<32>(float (&d)[16], const uint32_t (&a)[16], int kk, uint64_t db) {
    wgmma_rs_n32(d, a[4 * kk], a[4 * kk + 1], a[4 * kk + 2], a[4 * kk + 3], db);
}
template <> __device__ __forceinline__ void wgmma_rs<128>(float (&d)[64], const uint32_t (&a)[16], int kk, uint64_t db) {
    wgmma_rs_n128(d, a[4 * kk], a[4 * kk + 1], a[4 * kk + 2], a[4 * kk + 3], db);
}

constexpr int WROWS = 128;
constexpr uint32_t WBC = WROWS * 64 * 3 / 2;         // one stage of 12-bit W: 3 planes x 256 threads x 16 bytes
constexpr int LDS = WROWS + 8;                       // staging row: 128 outputs + 16 bytes of padding
constexpr int ESC_CAP = 128;                         // escape entries per CTA
constexpr int SLOT_CAP = 96;                         // distinct rows with escapes per CTA
constexpr int ESC_HDR = 36;                          // words: count, slots, 2 spare, slot map (128 int8)
constexpr int ESC_WORDS = ESC_HDR + 4 * ESC_CAP;

template <int NT, int STAGES>
constexpr int wgc_smem() {
    return STAGES * (int)(WBC + NT * 128) + SLOT_CAP * NT * 4 + ESC_WORDS * 4 + (2 * STAGES + 3) * 8 + 1024;
}

// Expand stage `it`'s 12-bit W into t (16 registers that no wgmma reads), after waiting for the stage.
template <int NT, int STAGES>
__device__ __forceinline__ void wgc_expand(uint32_t (&t)[16], int it, uint32_t sW, uint32_t bars, int ct, int dbg) {
    const int s = it % STAGES;
    mbar_wait(bars + 8 * s, (uint32_t)(it / STAGES) & 1u);
    const uint32_t wa = sW + s * WBC + (uint32_t)ct * 16u;
    const uint4 p0 = lds_u4(wa), p1 = lds_u4(wa + 4096u), p2 = lds_u4(wa + 8192u);
    if (dbg & 2) {                                   // probe: no expansion (A = the raw words; wrong results)
        t[0] = p0.x; t[1] = p0.y; t[2] = p0.z; t[3] = p0.w; t[4] = p1.x; t[5] = p1.y; t[6] = p1.z; t[7] = p1.w;
        t[8] = p2.x; t[9] = p2.y; t[10] = p2.z; t[11] = p2.w; t[12] = p0.x; t[13] = p1.y; t[14] = p2.z; t[15] = p0.w;
        return;
    }
    decode8(p0.x, p0.y, p2.x, t[0], t[1], t[2], t[3]);
    decode8(p0.z, p0.w, p2.y, t[4], t[5], t[6], t[7]);
    decode8(p1.x, p1.y, p2.z, t[8], t[9], t[10], t[11]);
    decode8(p1.z, p1.w, p2.w, t[12], t[13], t[14], t[15]);
}

// One k block for a consumer warpgroup: four RS wgmmas on `cur` (expanded during the previous k block), expand the
// next k block into `nxt` while they run, then wait for all of them. Every k block is its own wgmma pipeline stage
// (it ends in wait_group 0), and `nxt` was last read by the previous, drained stage, so no register an issued wgmma
// still reads is written (ptxas's C7513 rule), and no copies are needed.
template <int NT, int STAGES>
__device__ __forceinline__ void wgc_step(float (&d)[NT / 2], uint32_t (&cur)[16], uint32_t (&nxt)[16], int it, int nkb,
                                         uint32_t sW, uint32_t sX, uint32_t bars, int ct, int lane,
                                         unsigned long long* tsr, int dbg) {
    constexpr uint32_t XB = NT * 128;
    const int s = it % STAGES;
    if (tsr && it == 0) tsr[1] = gtimer();
    const uint32_t b0 = sX + s * XB;
    fence_a(cur);
    fence_acc(d);
    wg_fence();
    if (!(dbg & 4)) {                                // probe bit 4: no wgmma
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) wgmma_rs<NT>(d, cur, kk, desc_sw128(b0 + 32 * kk));
    }
    wg_commit();
    if (it + 1 < nkb) wgc_expand<NT, STAGES>(nxt, it + 1, sW, bars, ct, dbg);
    wg_wait<0>();
    fence_a(cur);
    fence_acc(d);
    if (lane == 0) mbar_arrive(bars + 8 * (STAGES + s));
}

// PIPE 1 (gemm 12:28): v1's wait_group 1 pipeline (no drain), A double-buffered, but the loop body straight-line
// (pairs of k blocks unconditionally, the odd one peeled after the loop), to test whether ptxas's C7513 in v1 came
// from the runtime-conditional second step rather than from the pipeline itself.
template <int NT, int STAGES>
__device__ __forceinline__ void wgc_step1(float (&d)[NT / 2], uint32_t (&a)[16], int it, uint32_t sW, uint32_t sX,
                                          uint32_t bars, int ct, int lane, unsigned long long* tsr, int dbg, int cw) {
    constexpr uint32_t XB = NT * 128;
    const int s = it % STAGES;
    mbar_wait(bars + 8 * s, (uint32_t)(it / STAGES) & 1u);
    if (tsr && it == 0) tsr[1] = gtimer();
    const uint32_t wa = sW + s * WBC + (uint32_t)ct * 16u;
    const uint4 p0 = lds_u4(wa), p1 = lds_u4(wa + 4096u), p2 = lds_u4(wa + 8192u);
    if (dbg & 2) {                                   // probe: no expansion (raw words; wrong results)
        a[0] = p0.x; a[1] = p0.y; a[2] = p0.z; a[3] = p0.w; a[4] = p1.x; a[5] = p1.y; a[6] = p1.z; a[7] = p1.w;
        a[8] = p2.x; a[9] = p2.y; a[10] = p2.z; a[11] = p2.w; a[12] = p0.x; a[13] = p1.y; a[14] = p2.z; a[15] = p0.w;
    } else {
        decode8(p0.x, p0.y, p2.x, a[0], a[1], a[2], a[3]);
        decode8(p0.z, p0.w, p2.y, a[4], a[5], a[6], a[7]);
        decode8(p1.x, p1.y, p2.z, a[8], a[9], a[10], a[11]);
        decode8(p1.z, p1.w, p2.w, a[12], a[13], a[14], a[15]);
    }
    const uint32_t b0 = sX + s * XB;
    fence_a(a);
    fence_acc(d);
    wg_fence();
    if (dbg & 8) {                                   // probe: SS form, A = 64 rows of the x tile (wrong results)
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) wgmma_n128(d, desc_sw128(b0 + cw * (64 * 128) + 32 * kk), desc_sw128(b0 + 32 * kk));
    } else {
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) wgmma_rs<NT>(d, a, kk, desc_sw128(b0 + 32 * kk));
    }
    wg_commit();
    wg_wait<1>();
    fence_acc(d);
    if (it > 0 && lane == 0) mbar_arrive(bars + 8 * (STAGES + (it - 1) % STAGES));
}

// PIPE 2 (gemm 12:42): PIPE 1 with the next stage's 12-bit words loaded one step ahead (right after this stage's
// wgmmas are issued, into 12 registers no wgmma reads), so only the integer expansion sits between a stage's turn and
// its wgmma issue; under a nearly saturated shared-memory pipe those loads wait long.
template <int NT, int STAGES>
__device__ __forceinline__ void wgc_ld(uint4 (&p)[3], int it, uint32_t sW, uint32_t bars, int ct) {
    const int s = it % STAGES;
    mbar_wait(bars + 8 * s, (uint32_t)(it / STAGES) & 1u);
    const uint32_t wa = sW + s * WBC + (uint32_t)ct * 16u;
    p[0] = lds_u4(wa);
    p[1] = lds_u4(wa + 4096u);
    p[2] = lds_u4(wa + 8192u);
}

template <int NT, int STAGES>
__device__ __forceinline__ void wgc_step2(float (&d)[NT / 2], uint32_t (&a)[16], uint4 (&p)[3], int it, int nkb,
                                          uint32_t sW, uint32_t sX, uint32_t bars, int ct, int lane) {
    constexpr uint32_t XB = NT * 128;
    decode8(p[0].x, p[0].y, p[2].x, a[0], a[1], a[2], a[3]);
    decode8(p[0].z, p[0].w, p[2].y, a[4], a[5], a[6], a[7]);
    decode8(p[1].x, p[1].y, p[2].z, a[8], a[9], a[10], a[11]);
    decode8(p[1].z, p[1].w, p[2].w, a[12], a[13], a[14], a[15]);
    const uint32_t b0 = sX + (it % STAGES) * XB;
    fence_a(a);
    fence_acc(d);
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) wgmma_rs<NT>(d, a, kk, desc_sw128(b0 + 32 * kk));
    wg_commit();
    if (it + 1 < nkb) wgc_ld<NT, STAGES>(p, it + 1, sW, bars, ct);
    wg_wait<1>();
    fence_acc(d);
    if (it > 0 && lane == 0) mbar_arrive(bars + 8 * (STAGES + (it - 1) % STAGES));
}

// PIPE 3 (gemm round 3): wait for stage it, load its three 16-byte words, expand them into a (a buffer no
// in-flight wgmma reads: its last reader, stage it-2, completed at stage it-1's wait_group 1).
template <int NT, int STAGES, int PROBE>
__device__ __forceinline__ void g3_ldx(uint32_t (&a)[16], int it, uint32_t sW, uint32_t bars, int ct, unsigned long long& wf) {
    const int s = it % STAGES;
    unsigned long long c0 = 0;
    if constexpr (PROBE) c0 = (unsigned long long)clock64();
    mbar_wait(bars + 8 * s, (uint32_t)(it / STAGES) & 1u);
    if constexpr (PROBE) wf += (unsigned long long)clock64() - c0;
    const uint32_t wa = sW + s * WBC + (uint32_t)ct * 16u;
    const uint4 p0 = lds_u4(wa), p1 = lds_u4(wa + 4096u), p2 = lds_u4(wa + 8192u);
    decode8(p0.x, p0.y, p2.x, a[0], a[1], a[2], a[3]);
    decode8(p0.z, p0.w, p2.y, a[4], a[5], a[6], a[7]);
    decode8(p1.x, p1.y, p2.z, a[8], a[9], a[10], a[11]);
    decode8(p1.z, p1.w, p2.w, a[12], a[13], a[14], a[15]);
}

// PIPE 3: stage it's four RS wgmmas from a, commit, wait until one group is in flight (stage it-1 done), release
// stage it-1 (lane 0 of each warp, predicated: no branch).
template <int NT, int STAGES, int PROBE>
__device__ __forceinline__ void g3_mma(float (&d)[NT / 2], uint32_t (&a)[16], int it, uint32_t sX, uint32_t bars, int lane,
                                       unsigned long long& wm) {
    constexpr uint32_t XB = NT * 128;
    const uint32_t b0 = sX + (uint32_t)(it % STAGES) * XB;
    fence_acc(d);
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) wgmma_rs<NT>(d, a, kk, desc_sw128(b0 + 32 * kk));
    wg_commit();
    unsigned long long c0 = 0;
    if constexpr (PROBE) c0 = (unsigned long long)clock64();
    wg_wait<1>();
    if constexpr (PROBE) wm += (unsigned long long)clock64() - c0;
    fence_acc(d);
    mbar_arrive_if(bars + 8 * (STAGES + (it + STAGES - 1) % STAGES), (uint32_t)(lane == 0 && it > 0));
}

// Grid (S, N/128, token tiles); a cluster is the S CTAs sharing one tile of rows and tokens, each one slice of k.
template <int NT, int STAGES, int S, int PIPE, int REG, int PROBE, int NCW, int CX, int LA, int EA>
__global__ void __launch_bounds__(384, 1) wgc_kernel(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ wc,
                                                     const float* __restrict__ scales, const int* __restrict__ esc,
                                                     bf16* __restrict__ out, int M, int N, int K, int dbg,
                                                     unsigned long long* __restrict__ ts, const uint8_t* __restrict__ xg,
                                                     int xblocks) {
    constexpr int R = NT / 2;                        // FP32 sums per consumer thread
    constexpr int G = R / 4;                         // float4 groups = blocks of 8 tokens
    constexpr int GMAX = (G + S - 1) / S;            // most groups one CTA finishes
    constexpr uint32_t XB = NT * 128;
    constexpr uint32_t RECV = (uint32_t)(S - 1) * GMAX * 4096u;
    static_assert(RECV + GMAX * 8 * LDS * 2 <= STAGES * (WBC + XB), "epilogue does not fit");
    extern __shared__ uint8_t smem_raw[];
    const uint32_t raw = s_addr(smem_raw);
    const uint32_t base = (raw + 1023u) & ~1023u;
    const uint32_t sW = base, sX = base + STAGES * WBC;
    const uint32_t sC = base + STAGES * (WBC + XB);              // corrections [SLOT_CAP][NT] FP32
    const uint32_t sE = sC + SLOT_CAP * NT * 4;                  // this CTA's escape table
    const uint32_t bars = sE + ESC_WORDS * 4;                    // full[s], empty[s], then the reduction's mbarrier
    const uint32_t rbar = bars + 16 * STAGES;
    const uint32_t ebar = rbar + 8;                              // the escape table's copy
    const uint32_t dbar = ebar + 8;                              // probe 512: the consumers' mainloops are done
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
            mbar_init(bars + 8 * (STAGES + s), ((dbg & 32) || CX) ? 8 : 8 + NCW);   // 8 consumer warps + the correction warps (cx 0)
        }
        mbar_init(rbar, 1);
        mbar_init(ebar, 1);
        mbar_init(dbar, 8);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    }
    __syncthreads();

    if (wg == 0) {
        if constexpr (REG) asm volatile("setmaxnreg.dec.sync.aligned.u32 56;\n" ::: "memory");
        const int pw = threadIdx.x >> 5;
        if (threadIdx.x == 0) {                      // producer: one thread issues every copy
            mbar_expect_tx(ebar, ESC_WORDS * 4);     // this CTA's escape table, one bulk copy
            bulk_g2s(sE, esc + (size_t)(ntile * S + rank) * ESC_WORDS, ESC_WORDS * 4, ebar);
            const uint8_t* wsrc = wc + ((size_t)ntile * KB + kb0) * WBC;
            for (int it = 0; it < nkb; ++it) {
                const int s = it % STAGES;
                mbar_wait(bars + 8 * (STAGES + s), ((uint32_t)(it / STAGES) & 1u) ^ 1u);
                const uint32_t fb = bars + 8 * s;
                const bool skipx = (dbg & 64) && it >= STAGES;      // probes: stop refilling x / W after the first
                const bool skipw = (dbg & 128) && it >= STAGES;     // ring (stale data, wrong results)
                mbar_expect_tx(fb, (skipw ? 0u : WBC) + (skipx ? 0u : XB));
                if (!skipw) bulk_g2s(sW + s * WBC, wsrc + (size_t)((dbg & 2048) ? 0 : it) * WBC, WBC, fb);   // 2048: W L2-resident
                if (!skipx) {
                    if (dbg & 1024) bulk_g2s(sX + s * XB, xg + (size_t)((kb0 + it) % xblocks) * XB, XB, fb);   // 1024: x by 1D bulk
                    else tma_2d(sX + s * XB, &xmap, (kb0 + it) * 64, m0, fb);
                }
            }
        } else if (CX && pw == 1) {                  // cx 1 (round 3): three correction warps, x from global memory
            // Every escape: c[slot][t] += x[t][k] * w' + x[t][k] * (-decoded), the same fmaf sequence and entry order as
            // the pipeline version, but x read from global memory (L2), so these warps never gate a pipeline stage.
            // Thread ci owns tokens ci and ci + 96 (< NT): each correction cell is written by one thread, in table order.
            const int ci = (int)threadIdx.x - 32;
            mbar_wait(ebar, 0);
            const uint4* ent = reinterpret_cast<const uint4*>(smem_raw + (sE - raw));
            float* cbuf = reinterpret_cast<float*>(smem_raw + (sC - raw));
            const int cnt = (dbg & 33) ? 0 : (int)ent[0].x, nsl = (int)ent[0].y;
            for (int i = ci; i < nsl * NT; i += NT) cbuf[i] = 0.0f;
            const __nv_bfloat16* xr = reinterpret_cast<const __nv_bfloat16*>(xg);
            const int t0 = ci, t1 = ci + 96;
            const bool h0 = m0 + t0 < M, h1 = t1 < NT && m0 + t1 < M;
            int e = 0;
            for (; e + 8 <= cnt; e += 8) {
                uint4 en[8];
                float x0[8], x1[8];
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    en[u] = ent[ESC_HDR / 4 + e + u];
                    const int kc = (kb0 + (int)(en[u].x & 0xFFu)) * 64 + (int)((en[u].x >> 8) & 63u);
                    x0[u] = h0 ? __bfloat162float(xr[(size_t)(m0 + t0) * K + kc]) : 0.0f;
                    x1[u] = h1 ? __bfloat162float(xr[(size_t)(m0 + t1) * K + kc]) : 0.0f;
                }
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const int slot = (int)((en[u].x >> 16) & 255u);
                    const float wv = __uint_as_float(en[u].z), nv = __uint_as_float(en[u].w);
                    cbuf[slot * NT + t0] = fmaf(x0[u], nv, fmaf(x0[u], wv, cbuf[slot * NT + t0]));
                    if (t1 < NT) cbuf[slot * NT + t1] = fmaf(x1[u], nv, fmaf(x1[u], wv, cbuf[slot * NT + t1]));
                }
            }
            for (; e < cnt; ++e) {
                const uint4 en = ent[ESC_HDR / 4 + e];
                const int kc = (kb0 + (int)(en.x & 0xFFu)) * 64 + (int)((en.x >> 8) & 63u);
                const int slot = (int)((en.x >> 16) & 255u);
                const float wv = __uint_as_float(en.z), nv = __uint_as_float(en.w);
                const float v0 = h0 ? __bfloat162float(xr[(size_t)(m0 + t0) * K + kc]) : 0.0f;
                cbuf[slot * NT + t0] = fmaf(v0, nv, fmaf(v0, wv, cbuf[slot * NT + t0]));
                if (t1 < NT) {
                    const float v1 = h1 ? __bfloat162float(xr[(size_t)(m0 + t1) * K + kc]) : 0.0f;
                    cbuf[slot * NT + t1] = fmaf(v1, nv, fmaf(v1, wv, cbuf[slot * NT + t1]));
                }
            }
            asm volatile("bar.arrive 2, %0;\n" :: "n"(256 + 32) : "memory");
        } else if (!CX && pw >= 1 && pw <= NCW) {   // corrections: x * (w' - decoded) for this CTA's escapes
            const int cwi = pw - 1;                  // this correction warp owns the slots slot % NCW == cwi
            const int lane = threadIdx.x & 31;
            mbar_wait(ebar, 0);
            const uint4* ent = reinterpret_cast<const uint4*>(smem_raw + (sE - raw));
            float* cbuf = reinterpret_cast<float*>(smem_raw + (sC - raw));
            const int cnt = (dbg & 33) ? 0 : (int)ent[0].x, nsl = (int)ent[0].y;   // probe bits 1, 32: no corrections
            for (int sl = cwi; sl < nsl; sl += NCW)
                for (int i = lane; i < NT / 4; i += 32) reinterpret_cast<float4*>(cbuf)[sl * (NT / 4) + i] = make_float4(0.f, 0.f, 0.f, 0.f);
            __syncwarp();
            int e = 0;
            for (int it = 0; it < ((dbg & 32) ? 0 : nkb); ++it) {   // probe bit 32: the correction warp sits out
                const int s = it % STAGES;
                mbar_wait(bars + 8 * s, (uint32_t)(it / STAGES) & 1u);
                const uint16_t* xs = reinterpret_cast<const uint16_t*>(smem_raw + (sX + s * XB - raw));
                if constexpr (EA && NCW == 1) {
                    int e1 = e;
                    while (e1 < cnt && (int)(ent[ESC_HDR / 4 + e1].x & 0xFFu) == it) ++e1;
                    bool released = false;
                    for (int b = e; b < e1; b += 4) {
                        float xv[4][NT / 32];
#pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            if (b + u < e1) {
                                const int col = (int)((ent[ESC_HDR / 4 + b + u].x >> 8) & 63u);
#pragma unroll
                                for (int j = 0; j < NT / 32; ++j) {
                                    const int t = j * 32 + lane;
                                    xv[u][j] = __uint_as_float((uint32_t)xs[t * 64 + ((((col >> 3) ^ (t & 7)) << 3) | (col & 7))] << 16);
                                }
                            }
                        }
                        if (b + 4 >= e1) {                   // every x value of this stage is in registers: release it
                            __syncwarp();
                            if (lane == 0) mbar_arrive(bars + 8 * (STAGES + s));
                            released = true;
                        }
#pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            if (b + u < e1) {
                                const uint4 en = ent[ESC_HDR / 4 + b + u];
                                const int slot = (int)((en.x >> 16) & 255u);
                                const float wv = __uint_as_float(en.z), nv = __uint_as_float(en.w);
#pragma unroll
                                for (int j = 0; j < NT / 32; ++j) {
                                    float* c = cbuf + slot * NT + j * 32 + lane;
                                    *c = fmaf(xv[u][j], nv, fmaf(xv[u][j], wv, *c));
                                }
                            }
                        }
                    }
                    if (!released) {
                        __syncwarp();
                        if (lane == 0) mbar_arrive(bars + 8 * (STAGES + s));
                    }
                    e = e1;
                    continue;
                }
                while (e < cnt) {
                    const uint4 en = ent[ESC_HDR / 4 + e];
                    if ((int)(en.x & 0xFFu) != it) break;
                    const int col = (int)((en.x >> 8) & 63u), slot = (int)((en.x >> 16) & 255u);
                    if (NCW > 1 && slot % NCW != cwi) { ++e; continue; }
                    const float wv = __uint_as_float(en.z), nv = __uint_as_float(en.w);
                    float xv[NT / 32], cv[NT / 32];
#pragma unroll
                    for (int j = 0; j < NT / 32; ++j) {
                        const int t = j * 32 + lane;
                        xv[j] = __uint_as_float((uint32_t)xs[t * 64 + ((((col >> 3) ^ (t & 7)) << 3) | (col & 7))] << 16);
                        cv[j] = cbuf[slot * NT + t];
                    }
#pragma unroll
                    for (int j = 0; j < NT / 32; ++j) cbuf[slot * NT + j * 32 + lane] = fmaf(xv[j], nv, fmaf(xv[j], wv, cv[j]));
                    ++e;
                }
                __syncwarp();
                if (lane == 0) mbar_arrive(bars + 8 * (STAGES + s));
            }
            asm volatile("bar.arrive 2, %0;\n" :: "n"(256 + 32 * NCW) : "memory");
        }
        __syncwarp();
        if (dbg & 512) {                             // probe: park here, not in barrier.cluster.wait, during the mainloop
            uint32_t done = 0;
            while (!done) {
                asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
                             : "=r"(done) : "r"(dbar), "r"(0u) : "memory");
                if (!done) __nanosleep(256);
            }
        }
        if constexpr (S > 1) { cluster_arrive_relaxed(); cluster_wait(); }
        return;
    }

    // consumers: warpgroup cw multiplies rows 64 cw .. 64 cw + 63 of the tile by all NT tokens
    if constexpr (REG) asm volatile("setmaxnreg.inc.sync.aligned.u32 224;\n" ::: "memory");
    const int cw = wg - 1;
    const int lane = threadIdx.x & 31, warp = (threadIdx.x >> 5) & 3;
    const int ct = threadIdx.x - 128;
    const bool rec = tsb && threadIdx.x == 128;
    const bool rec2 = tsb && threadIdx.x == 256;
    const float scale = __ldg(scales + ((ntile * WROWS + cw * 64 + warp * 16) >> 4));   // this warp's 16-row block
    float d[R];
#pragma unroll
    for (int i = 0; i < R; ++i) d[i] = 0.0f;
    uint32_t a[16], t[16], u[16];
    unsigned long long* tsr = rec ? tsb : nullptr;
    unsigned long long pwf = 0, pwm = 0;             // PROBE: cycles waiting on full barriers / in wait_group 1
    if constexpr (PIPE == 0) {
        wgc_expand<NT, STAGES>(a, 0, sW, bars, ct, dbg);
        for (int it = 0; it < nkb; it += 2) {
            wgc_step<NT, STAGES>(d, a, t, it, nkb, sW, sX, bars, ct, lane, tsr, dbg);
            if (it + 1 < nkb) wgc_step<NT, STAGES>(d, t, a, it + 1, nkb, sW, sX, bars, ct, lane, tsr, dbg);
        }
    } else if constexpr (PIPE == 1) {
        int it = 0;
        for (; it + 1 < nkb; it += 2) {
            wgc_step1<NT, STAGES>(d, a, it, sW, sX, bars, ct, lane, tsr, dbg, cw);
            wgc_step1<NT, STAGES>(d, t, it + 1, sW, sX, bars, ct, lane, tsr, dbg, cw);
        }
        if (it < nkb) wgc_step1<NT, STAGES>(d, a, it, sW, sX, bars, ct, lane, tsr, dbg, cw);
    } else if constexpr (PIPE == 3 && LA == 2) {     // three A buffers: stage it+2 loaded while stages it, it+1 run
        g3_ldx<NT, STAGES, PROBE>(a, 0, sW, bars, ct, pwf);
        pwf = 0;                                     // the first stage's wait is the start-up latency, not a stall
        if (tsr) tsr[1] = gtimer();
        if (tsr) tsr[11] = (unsigned long long)clock64();
        g3_ldx<NT, STAGES, PROBE>(t, 1, sW, bars, ct, pwf);
        int it = 0;
        for (; it + 4 < nkb; it += 3) {
            g3_mma<NT, STAGES, PROBE>(d, a, it, sX, bars, lane, pwm);       // stage it-1 (buffer u) done
            g3_ldx<NT, STAGES, PROBE>(u, it + 2, sW, bars, ct, pwf);
            g3_mma<NT, STAGES, PROBE>(d, t, it + 1, sX, bars, lane, pwm);   // stage it (a) done
            g3_ldx<NT, STAGES, PROBE>(a, it + 3, sW, bars, ct, pwf);
            g3_mma<NT, STAGES, PROBE>(d, u, it + 2, sX, bars, lane, pwm);   // stage it+1 (t) done
            g3_ldx<NT, STAGES, PROBE>(t, it + 4, sW, bars, ct, pwf);
        }
        g3_mma<NT, STAGES, PROBE>(d, a, it, sX, bars, lane, pwm);           // 1-4 stages left; a, t hold it, it+1
        if (it + 2 < nkb) g3_ldx<NT, STAGES, PROBE>(u, it + 2, sW, bars, ct, pwf);
        if (it + 1 < nkb) g3_mma<NT, STAGES, PROBE>(d, t, it + 1, sX, bars, lane, pwm);
        if (it + 3 < nkb) g3_ldx<NT, STAGES, PROBE>(a, it + 3, sW, bars, ct, pwf);
        if (it + 2 < nkb) g3_mma<NT, STAGES, PROBE>(d, u, it + 2, sX, bars, lane, pwm);
        if (it + 3 < nkb) g3_mma<NT, STAGES, PROBE>(d, a, it + 3, sX, bars, lane, pwm);
    } else if constexpr (PIPE == 3) {
        g3_ldx<NT, STAGES, PROBE>(a, 0, sW, bars, ct, pwf);
        pwf = 0;                                     // the first stage's wait is the start-up latency, not a stall
        if (tsr) tsr[1] = gtimer();
        if (tsr) tsr[11] = (unsigned long long)clock64();
        int it = 0;
        for (; it + 2 < nkb; it += 2) {
            g3_mma<NT, STAGES, PROBE>(d, a, it, sX, bars, lane, pwm);
            g3_ldx<NT, STAGES, PROBE>(t, it + 1, sW, bars, ct, pwf);
            g3_mma<NT, STAGES, PROBE>(d, t, it + 1, sX, bars, lane, pwm);
            g3_ldx<NT, STAGES, PROBE>(a, it + 2, sW, bars, ct, pwf);
        }
        g3_mma<NT, STAGES, PROBE>(d, a, it, sX, bars, lane, pwm);
        if (it + 1 < nkb) {
            g3_ldx<NT, STAGES, PROBE>(t, it + 1, sW, bars, ct, pwf);
            g3_mma<NT, STAGES, PROBE>(d, t, it + 1, sX, bars, lane, pwm);
        }
    } else {
        uint4 p[3];
        wgc_ld<NT, STAGES>(p, 0, sW, bars, ct);
        if (tsr) tsr[1] = gtimer();
        if (tsr) tsr[11] = (unsigned long long)clock64();
        int it = 0;
        for (; it + 1 < nkb; it += 2) {
            wgc_step2<NT, STAGES>(d, a, p, it, nkb, sW, sX, bars, ct, lane);
            wgc_step2<NT, STAGES>(d, t, p, it + 1, nkb, sW, sX, bars, ct, lane);
        }
        if (it < nkb) wgc_step2<NT, STAGES>(d, a, p, it, nkb, sW, sX, bars, ct, lane);
    }
    wg_wait<0>();
    fence_acc(d);
    if (dbg & 512) mbar_arrive_if(dbar, (uint32_t)(lane == 0));
    if constexpr (PIPE == 3) {                       // a real use of both A buffers after the last wgmma (gemm 12:00)
        uint32_t xr = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) xr ^= a[i] ^ t[i] ^ u[i];
        if (xr == 0x9E3779B9u && M < 0) out[0] = __float2bfloat16(0.0f);
    }
    if (rec) tsb[2] = gtimer();
    if (rec) tsb[12] = (unsigned long long)clock64();
    if (rec && PROBE) { tsb[13] = pwf; tsb[14] = pwm; }
    if (rec2) tsb[8] = gtimer();

    // This k slice's escape corrections (the correction warp), added to the two rows this thread holds.
    asm volatile("bar.sync 2, %0;\n" :: "n"(256 + 32 * (CX ? 1 : NCW)) : "memory");
    {
        const int8_t* smap = reinterpret_cast<const int8_t*>(smem_raw + (sE - raw) + 16);
        const float* cbuf = reinterpret_cast<const float*>(smem_raw + (sC - raw));
        const int r0 = cw * 64 + warp * 16 + (lane >> 2);
        const int sl0 = smap[r0], sl1 = smap[r0 + 8];
        const int q2 = (lane & 3) * 2;
        if (sl0 >= 0) {
            const float2* c0 = reinterpret_cast<const float2*>(cbuf + sl0 * NT + q2);
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const float2 c = c0[4 * g];
                d[4 * g] += c.x;
                d[4 * g + 1] += c.y;
            }
        }
        if (sl1 >= 0) {
            const float2* c1 = reinterpret_cast<const float2*>(cbuf + sl1 * NT + q2);
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const float2 c = c1[4 * g];
                d[4 * g + 2] += c.x;
                d[4 * g + 3] += c.y;
            }
        }
    }

    // Epilogue (r12's): CTA `rank` finishes token groups g0..g1 of the tile; the other CTAs push it their FP32 partial
    // sums for those groups into its idle stage buffers with st.async, counted by its mbarrier.
    const int g0 = rank * G / S, g1 = (rank + 1) * G / S;
    const uint32_t recv = base;                                  // [S-1][GMAX][256] float4, slot = sender
    const uint32_t stile = base + RECV;
    if constexpr (S > 1) {
        if (threadIdx.x == 128) mbar_expect_tx(rbar, (uint32_t)(S - 1) * (uint32_t)(g1 - g0) * 4096u);
        cluster_arrive_relaxed();
        cluster_wait();
        if (rec) tsb[3] = gtimer();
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
        mbar_wait(rbar, 0);
    } else {
        if (rec) tsb[3] = gtimer();
    }
    if (rec) tsb[4] = gtimer();
    const uint32_t srow = stile + (uint32_t)(((lane & 7) * LDS) + cw * 64 + warp * 16 + ((lane >> 3) & 1) * 8) * 2u;
#pragma unroll
    for (int g = 0; g < G; ++g) {
        if (g >= g0 && g < g1) {
            float s0 = d[4 * g], s1 = d[4 * g + 1], s2 = d[4 * g + 2], s3 = d[4 * g + 3];
#pragma unroll
            for (int sl = 0; sl < S - 1; ++sl) {
                const float4 v = lds_f4(recv + (uint32_t)((sl * GMAX + (g - g0)) * 256 + ct) * 16u);
                s0 += v.x; s1 += v.y; s2 += v.z; s3 += v.w;
            }
            stmatrix_x2_trans(srow + (uint32_t)((g - g0) * 8 * LDS) * 2u, pack_bf16(s0 * scale, s1 * scale),
                              pack_bf16(s2 * scale, s3 * scale));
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

template <int NT, int STAGES, int S, int PIPE, int REG, int PROBE, int NCW, int CX, int LA, int EA>
static void wgc_launch(const torch::Tensor& x, const torch::Tensor& wc, const torch::Tensor& scales, const torch::Tensor& esc,
                       torch::Tensor& out, int dbg, unsigned long long* ts) {
    const int M = x.size(0), K = x.size(1), N = out.size(1);
    constexpr int SMEM = wgc_smem<NT, STAGES>();
    static bool attr = false;
    if (!attr) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(wgc_kernel<NT, STAGES, S, PIPE, REG, PROBE, NCW, CX, LA, EA>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
        attr = true;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(S, N / WROWS, (M + NT - 1) / NT);
    cfg.blockDim = dim3(384, 1, 1);
    cfg.dynamicSmemBytes = SMEM;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = S;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.attrs = at;
    cfg.numAttrs = S > 1 ? 1 : 0;                  // round 3: split 1 runs without a cluster
    const CUtensorMap xm = x_map(x, NT);
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, wgc_kernel<NT, STAGES, S, PIPE, REG, PROBE, NCW, CX, LA, EA>, xm, (const uint8_t*)wc.data_ptr(),
                                      (const float*)scales.data_ptr(), (const int*)esc.data_ptr(), (bf16*)out.data_ptr(),
                                      M, N, K, dbg, ts, (const uint8_t*)x.data_ptr(),
                                      (int)std::max<int64_t>(1, x.numel() * 2 / (NT * 128))));
}

}  // namespace okc_gemm_r4

torch::Tensor g4_wgc_gemm(torch::Tensor x, torch::Tensor wc, torch::Tensor scales, torch::Tensor esc, int64_t n,
                          int64_t split, int64_t nt, int64_t stages, int64_t dbg, int64_t pipe, int64_t reg, int64_t probe,
                          int64_t ncw, int64_t cx, int64_t la, int64_t ea, torch::Tensor ts) {
    TORCH_CHECK(x.size(1) / 64 / split >= 2, "wgc_gemm: at least two k blocks a CTA");
    TORCH_CHECK(x.is_contiguous() && x.scalar_type() == torch::kBFloat16, "x must be contiguous BF16");
    TORCH_CHECK(x.size(1) % 64 == 0 && n % 128 == 0, "wgc_gemm: K must be a multiple of 64 and N of 128");
    TORCH_CHECK(x.size(1) / 64 / split <= 255, "wgc_gemm: too many k blocks a CTA");
    auto out = torch::empty({x.size(0), n}, x.options());
    unsigned long long* tsp = ts.numel() > 0 ? (unsigned long long*)ts.data_ptr() : nullptr;
__DISPATCH__
    TORCH_CHECK(false, "wgc_gemm: no instance for nt ", nt, " stages ", stages, " split ", split, " pipe ", pipe, " reg ", reg,
                " probe ", probe, " ncw ", ncw, " cx ", cx, " la ", la, " ea ", ea);
    return out;
}
"""


def _g3_source():
    disp = "\n".join(f"    if (nt == {nt} && stages == {st} && split == {sp} && pipe == {pp} && reg == {rg} && probe == {pb} && ncw == {nc} && cx == {cx} && la == {la} && ea == {ea}) "
                     f"{{ okc_gemm_r4::wgc_launch<{nt}, {st}, {sp}, {pp}, {rg}, {pb}, {nc}, {cx}, {la}, {ea}>(x, wc, scales, esc, out, (int)dbg, tsp); return out; }}"
                     for nt, st, sp, pp, rg, pb, nc, cx, la, ea in G3_INSTANCES)
    return (G3_CUDA.replace("__WGMMA_RS__", _g3_wgmma_rs_fn(128) + _g3_wgmma_rs_fn(32)).replace("__WGMMA_SS__", _wgmma_fn(128))
            .replace("__DISPATCH__", disp))


_g3w = load_inline("okc_ara_w32_v4", G3_CPP, cuda_sources=_g3_source(), functions=["g4_wgc_gemm"],
                   extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
                   verbose=os.environ.get("OKC_GEMM_VERBOSE") == "1")


# ---- the 12-bit encoder (runs in prepare(), on the GPU) ---------------------------------------------------------------

G3C_BASE = 0x38          # decoded high byte = (s << 7) | (G3C_BASE | j): exponents 112..127 in the scaled domain
G3C_ESC_CAP = 128        # = ESC_CAP in the kernel
G3C_SLOT_CAP = 96        # = SLOT_CAP
G3C_HDR = 36             # = ESC_HDR
G3C_WORDS = G3C_HDR + 4 * G3C_ESC_CAP


def _g3c_map(device):
    """Rows [1, 256, 8] and columns [4, 256, 8] inside a 128-row x 64-column tile: what consumer thread ct (warpgroup
    ct // 128, warp ct // 32 % 4, g = ct % 32 // 4, q = ct % 4) holds in its A fragment at k16 step s, as v0..v7
    (a0 = v0, v1; a1 = v2, v3; a2 = v4, v5; a3 = v6, v7; low half first)."""
    ct = torch.arange(256, device=device)
    g, q = (ct % 32) // 4, ct % 4
    r = (ct // 128) * 64 + ((ct // 32) % 4) * 16 + g
    rows = torch.stack([r, r, r + 8, r + 8, r, r, r + 8, r + 8], 1)
    c = 2 * q
    c8 = torch.stack([c, c + 1, c, c + 1, c + 8, c + 9, c + 8, c + 9], 1)
    return rows[None], torch.stack([c8 + 16 * s for s in range(4)], 0)


def _g3c_pow2(e, dtype):
    """2**e for an integer tensor e, built from its bits (exact)."""
    if dtype == torch.float64:
        return ((e.to(torch.int64) + 1023) << 52).view(torch.float64)
    return ((e.to(torch.int32) + 127) << 23).view(torch.float32)


def _g3c_dec8(lw0, lw1, n):
    """The kernel's decode8 on int64 tensors holding uint32 words: BF16 bits of v0..v7, stacked last."""
    h0 = (n & 0x87878787) | 0x38383838
    r = ((n >> 4) | (n << 28)) & 0xFFFFFFFF
    h1 = (r & 0x87878787) | 0x38383838
    vals = [(((h >> (8 * c)) & 0xFF) << 8) | ((l >> (8 * c)) & 0xFF) for l, h in ((lw0, h0), (lw1, h1)) for c in range(4)]
    return torch.stack(vals, -1)


def g3c_encode(w, splits):
    """BF16 W [N, K] -> {'wc', 'scales', 'esc': {split: table or None}, 'info'}; None, why when W stays BF16.
    Rebuilds W from what the kernel reads (planes through the kernel's decoder, escapes, scales) and requires every
    weight to come back exactly."""
    N, K = w.shape
    if w.dtype != torch.bfloat16 or N % 128 or K % 64:
        return None, "shape or dtype"
    dev = w.device
    bits = w.contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
    E = (bits >> 7) & 0xFF
    if bool((E == 0xFF).any()):
        return None, "non-finite weights"
    sgn, L, Eh = bits >> 15, bits & 0xFF, E >> 1
    nbk, nt, KB = N // 16, N // 128, K // 64
    hb = (Eh.view(nbk, 16 * K).amax(1) - 7).clamp(1, 119)             # the window holds the block's largest exponent
    hbr = hb.repeat_interleave(16)[:, None]
    j = Eh - hbr
    inw = (j >= 0) & (j <= 7)
    jc = torch.where(inw, j, torch.zeros_like(j))
    Lc = torch.where(inw, L, torch.zeros_like(L))
    dbits = (sgn << 15) | ((G3C_BASE + jc) << 8) | Lc                   # what the kernel decodes (BF16 bits)
    dec = torch.where(dbits >= 32768, dbits - 65536, dbits).to(torch.int16).view(torch.bfloat16).double()
    a = w.double() * _g3c_pow2(2 * (56 - hbr), torch.float64)            # the weights in the scaled domain, exact
    if not bool((dec[inw] == a[inw]).all()):
        return None, "in-window decode mismatch"
    er, ec = (~inw).nonzero(as_tuple=True)
    wv = a[er, ec].float()
    if not bool((wv.double() == a[er, ec]).all()):
        return None, "an escape is not exact in FP32"
    nv = (-dec[er, ec]).float()
    if not bool(((wv + nv).double() == wv.double() + nv.double()).all()):
        return None, "an escape's w' - decoded is not exact in FP32"     # |w| ~ 1e-12: rounds in the correction buffer
    scales = _g3c_pow2(2 * (hb - 56), torch.float32).contiguous()

    # planes, in each consumer thread's A-fragment order
    rows, cols = _g3c_map(dev)

    def frag(t):                                                        # [N, K] -> [nt, KB, 4, 256, 8]
        return t.reshape(nt, 128, KB, 64).permute(0, 2, 1, 3)[:, :, rows, cols]

    FL, FJ, FS = frag(Lc), frag(jc), frag(sgn)
    sh = torch.tensor([0, 8, 16, 24], device=dev, dtype=torch.int64)
    Lw0, Lw1 = (FL[..., 0:4] << sh).sum(-1), (FL[..., 4:8] << sh).sum(-1)
    nw = torch.zeros_like(Lw0)
    for c in range(4):
        nw |= (FJ[..., c] | (FS[..., 4 + (c + 3) % 4] << 3) | (FJ[..., 4 + c] << 4) | (FS[..., c] << 7)) << (8 * c)
    del FL, FJ, FS
    p0 = torch.stack([Lw0[:, :, 0], Lw1[:, :, 0], Lw0[:, :, 1], Lw1[:, :, 1]], -1)
    p1 = torch.stack([Lw0[:, :, 2], Lw1[:, :, 2], Lw0[:, :, 3], Lw1[:, :, 3]], -1)
    p2 = torch.stack([nw[:, :, 0], nw[:, :, 1], nw[:, :, 2], nw[:, :, 3]], -1)
    u = torch.stack([p0, p1, p2], 2)                                    # [nt, KB, 3, 256, 4] uint32 words
    del p0, p1, p2, Lw0, Lw1, nw
    wc = torch.where(u >= 2 ** 31, u - 2 ** 32, u).to(torch.int32).contiguous()

    # rebuild W from the words with the kernel's decoder, the escapes and the scales
    steps = [_g3c_dec8(u[:, :, 0, :, 0], u[:, :, 0, :, 1], u[:, :, 2, :, 0]),
             _g3c_dec8(u[:, :, 0, :, 2], u[:, :, 0, :, 3], u[:, :, 2, :, 1]),
             _g3c_dec8(u[:, :, 1, :, 0], u[:, :, 1, :, 1], u[:, :, 2, :, 2]),
             _g3c_dec8(u[:, :, 1, :, 2], u[:, :, 1, :, 3], u[:, :, 2, :, 3])]
    del u
    flat = (rows * 64 + cols).reshape(-1)
    if flat.unique().numel() != 128 * 64:
        return None, "fragment map is not a bijection"
    back = torch.zeros(nt, KB, 128 * 64, dtype=torch.int64, device=dev)
    back[:, :, flat] = torch.stack(steps, 2).reshape(nt, KB, -1)
    del steps
    back = back.view(nt, KB, 128, 64).permute(0, 2, 1, 3).reshape(N, K)
    if not bool((back == dbits).all()):
        return None, "planes do not decode to the kernel's values"
    rec = torch.where(back >= 32768, back - 65536, back).to(torch.int16).view(torch.bfloat16).double()
    del back
    if not bool((rec[er, ec] == -nv.double()).all()):
        return None, "escape decode mismatch"
    rec[er, ec] = rec[er, ec] + nv.double() + wv.double()               # x * decoded + x * (-decoded) + x * w'
    rec = rec * scales.double().repeat_interleave(16)[:, None]
    if not bool((rec == w.double()).all()):
        return None, "W does not come back exactly"
    del rec, dec, a

    # per-CTA escape tables for each k split: entries sorted by k block, rows numbered into correction slots
    tables = {}
    for S in splits:
        kbe = ec // 64
        kb0 = torch.tensor([r * KB // S for r in range(S)], device=dev, dtype=torch.int64)
        rank = torch.searchsorted(kb0, kbe, right=True) - 1
        cta = (er // 128) * S + rank
        kbl = kbe - kb0[rank]
        order = torch.argsort(cta * (1 << 20) + kbl * 64 + ec % 64)
        cta_s, kbl_s, col_s, row_s = cta[order], kbl[order], ec[order] % 64, er[order] % 128
        wv_s, nv_s = wv[order], nv[order]
        ncta = nt * S
        counts = torch.bincount(cta_s, minlength=ncta)
        if counts.numel() and int(counts.max()) > G3C_ESC_CAP:
            tables[S] = None
            continue
        key = cta_s * 128 + row_s
        uk, inv = torch.unique(key, return_inverse=True)
        ucta = uk // 128
        ustart = torch.searchsorted(ucta, torch.arange(ncta, device=dev))
        uslot = torch.arange(uk.numel(), device=dev) - ustart[ucta]
        nslots = torch.bincount(ucta, minlength=ncta)
        if nslots.numel() and int(nslots.max()) > G3C_SLOT_CAP:
            tables[S] = None
            continue
        slot = uslot[inv]
        tab = torch.zeros(ncta, G3C_WORDS, dtype=torch.int32, device=dev)
        tab[:, 0] = counts.to(torch.int32)
        tab[:, 1] = nslots.to(torch.int32)
        smap = torch.full((ncta, 128), -1, dtype=torch.int8, device=dev)
        smap[ucta, uk % 128] = uslot.to(torch.int8)
        tab[:, 4:G3C_HDR] = smap.view(torch.int32)
        start = torch.cumsum(counts, 0) - counts
        pos = torch.arange(cta_s.numel(), device=dev) - start[cta_s]
        wpos = G3C_HDR + 4 * pos
        tab[cta_s, wpos] = (kbl_s | (col_s << 8) | (slot << 16)).to(torch.int32)
        tab[cta_s, wpos + 2] = wv_s.view(torch.int32)
        tab[cta_s, wpos + 3] = nv_s.view(torch.int32)
        tables[S] = tab.contiguous()
    info = {"escapes": int(er.numel()), "hb_min": int(hb.min()), "hb_max": int(hb.max()),
            "max_per_cta": {S: (None if tables[S] is None else int(tables[S][:, 0].max())) for S in splits},
            "max_slots": {S: (None if tables[S] is None else int(tables[S][:, 1].max())) for S in splits}}
    return {"wc": wc, "scales": scales, "esc": tables, "info": info}, None


# ---- routing (round 3) ---------------------------------------------------------------------------------------------

_gemm3_prev_prepare = prepare
_gemm3_prev_run = run
_gemm3_prev_default = default
_gemm3_prev_configs_for = configs_for
_gemm3_prev_phases = phases
GEMM3_PREV_CONFIG = dict(CONFIG)

# gemm's round-3 shapes: (layer, m) -> 12-bit wgmma config (nt tokens a tile, stages, split = CTAs of a cluster, pipe).
GEMM3_CONFIG = {
    ('qkv_gate', 32): {"path": "g3c", "nt": 32, "stages": 6, "split": 5, "pipe": 3, "reg": 1, "ncw": 1, "cx": 1, "la": 1, "ea": 0},
    ('pooler', 32): {"path": "g3c", "nt": 32, "stages": 6, "split": 3, "pipe": 3, "reg": 1, "ncw": 1, "cx": 1, "la": 1, "ea": 0},
    ('unpooler', 32): {"path": "g3c", "nt": 32, "stages": 6, "split": 2, "pipe": 3, "reg": 1, "ncw": 1, "cx": 1, "la": 1, "ea": 0},
}
CONFIG = {**GEMM3_PREV_CONFIG, **GEMM3_CONFIG}

_GEMM3_SWEEP = {}


def _g3c_splits(layer):
    sp = {c["split"] for (l, m), c in GEMM3_CONFIG.items() if l == layer}
    sp |= {s for (l, m), lst in _GEMM3_SWEEP.items() if l == layer for (_, _, s, _, _, _, _, _, _) in lst}
    return sorted(sp)


def prepare(weights):
    state = _gemm3_prev_prepare(weights)
    state["g3c"], state["g3c_why"] = {}, {}
    state.setdefault("no_ts", torch.empty(0, dtype=torch.int64, device=weights["qkv_gate"].device))
    for name, w in weights.items():
        if w.dtype != torch.bfloat16 or not _g3c_splits(name):
            continue
        enc, why = g3c_encode(w, _g3c_splits(name))
        if enc is None:
            state["g3c_why"][name] = why                  # this layer stays on r14's paths
        else:
            state["g3c"][name] = enc
        if os.environ.get("OKC_GEMM_VERBOSE") == "1":
            print(f"gemm 12-bit {name}: {why or enc['info']}", flush=True)
    torch.cuda.synchronize()
    return state


def _gemm3_prev_choice(m, layer):
    return GEMM3_PREV_CONFIG.get((layer, m)) or _gemm3_prev_default(m, layer)


def _g3_call(data, state, cfg, ts=None):
    x, layer, n = data["x"], data["config"]["layer"], data["config"]["n"]
    enc = state["g3c"].get(layer)
    tab = None if enc is None else enc["esc"].get(cfg["split"])
    if tab is None or x.shape[1] % 64 or x.shape[1] // 64 // cfg["split"] > 255:
        return _gemm3_prev_run(data, state, _gemm3_prev_choice(x.shape[0], layer))   # not encodable: r14's path
    return _g3w.g4_wgc_gemm(x, enc["wc"], enc["scales"], tab, n, cfg["split"], cfg["nt"], cfg["stages"],
                            cfg.get("dbg", 0), cfg.get("pipe", 3), cfg.get("reg", 0), cfg.get("probe", 0),
                            cfg.get("ncw", 1), cfg.get("cx", 0), cfg.get("la", 1), cfg.get("ea", 0),
                            state["no_ts"] if ts is None else ts)


def run(data, state, cfg):
    if cfg["path"] == "g3c":
        return _g3_call(data, state, cfg)
    return _gemm3_prev_run(data, state, cfg)


def phases(data, state, cfg, flush):
    """One cold call with timestamps (g3c path; wg via gemm round 1): per-CTA phase times in us."""
    if cfg.get("path") != "g3c":
        return _gemm3_prev_phases(data, state, cfg, flush)
    m, n = data["x"].shape[0], data["config"]["n"]
    ctas = cfg["split"] * (n // 128) * ((m + cfg["nt"] - 1) // cfg["nt"])
    ts = torch.zeros(ctas * 16, dtype=torch.int64, device=data["x"].device)
    flush()
    _g3_call(data, state, cfg, ts)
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
    cyc, ns = t[:, 12] - t[:, 11], t[:, 2] - t[:, 1]
    ok = (cyc > 0) & (ns > 0)
    if bool(ok.any()):
        ghz = cyc[ok] / ns[ok]
        out["sm_ghz"] = (round(float(ghz.min()), 3), round(float(ghz.median()), 3), round(float(ghz.max()), 3))
        K = data["x"].shape[1]
        nkb = K // 64 / cfg["split"]
        out["ns_stage"] = (0, round(float(ns[ok].median()) / nkb, 1), 0)
        out["cyc_stage_vs_512"] = (0, round(float(cyc[ok].median()) / nkb, 1), 0)
        if cfg.get("probe"):
            out["full_wait_cyc"] = (0, round(float(t[:, 13][ok].median()) / nkb, 1), 0)
            out["mma_wait_cyc"] = (0, round(float(t[:, 14][ok].median()) / nkb, 1), 0)
    return out


def default(m, layer):
    if 16 < m <= 32 and (layer, 32) in GEMM3_CONFIG:     # nearby token counts run the scored shape's kernel
        return dict(GEMM3_CONFIG[(layer, 32)])
    return _gemm3_prev_default(m, layer)


def configs_for(m, layer):
    base = CONFIG.get((layer, m)) or default(m, layer)
    out = [base]
    for nt, st, sp, pp, rg, nc, cx, la, ea in _GEMM3_SWEEP.get((layer, m), []):
        out.append({"path": "g3c", "nt": nt, "stages": st, "split": sp, "pipe": pp, "reg": rg, "ncw": nc, "cx": cx, "la": la, "ea": ea})
    return out


def kernel_fn(data, state):
    m, layer = data["config"]["m"], data["config"]["layer"]
    return run(data, state, CONFIG.get((layer, m)) or default(m, layer))


# ==== collaborator 3 (router): rqa, low k split, in-cluster all-to-all reduction, no L2 workspace ======================
# rqa: rq8's loop is at the wgmma floor (~0.27 us a k block, 8 wgmmas), so what counts is k blocks a CTA: a higher k split with
# A = 64 rows of W (router_g's contiguous tile, one bulk a stage) and B = NT tokens of x (2D tensor map), d[] is [64 rows, NT tokens].
# Same ring and in-cluster all-to-all st.async reduction as rq8. Exact for any weights: same hi + lo FP32 accumulation.
RQA = [(128, 8, 5), (64, 8, 5), (32, 16, 6)]   # (NT, S, NBUF)

RQA_CPP = ("torch::Tensor ra_run(torch::Tensor x, torch::Tensor wg, int64_t vid);\n"
           "int64_t ra_cap(int64_t vid, int64_t m);")

RQA_CUDA = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace rtra {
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
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                 :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
                 :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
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

WGMMA_SS_FNS
template <int NT> __device__ __forceinline__ void wgmma_ss(float (&d)[NT / 2], uint64_t da, uint64_t db);
template <> __device__ __forceinline__ void wgmma_ss<32>(float (&d)[16], uint64_t da, uint64_t db) { wgmma_ss_n32(d, da, db); }
template <> __device__ __forceinline__ void wgmma_ss<64>(float (&d)[32], uint64_t da, uint64_t db) { wgmma_ss_n64(d, da, db); }
template <> __device__ __forceinline__ void wgmma_ss<128>(float (&d)[64], uint64_t da, uint64_t db) { wgmma_ss_n128(d, da, db); }

template <int NT, int S, int NBUF>
constexpr size_t rqa_smem() { return 1024 + (size_t)NBUF * (16384 + NT * 128) + (size_t)S * ((NT / 2 + S - 1) / S) * 512 + 8 * (NBUF + 1) + 64; }

template <int NT, int S, int NBUF>
__global__ void __launch_bounds__(128, 1) rqa_kernel(const __grid_constant__ CUtensorMap xmap, const unsigned char* __restrict__ wt,
                                                     float* __restrict__ out, int M, int N) {
    constexpr int GK = 128 / S, HN = NT / 8, NU = 4 * HN, UPM = (NU + S - 1) / S, NTH = 128;
    constexpr uint32_t WP = 8192u, WT = 16384u, XT = (uint32_t)NT * 128u, ST = WT + XT;
    static_assert(GK * S == 128 && NT % 8 == 0 && NBUF <= 15, "shape");
    extern __shared__ __align__(16) unsigned char smem[];
    const uint32_t sbase = s2u(smem);
    const uint32_t base = (sbase + 1023u) & ~1023u;
    const uint32_t sR = base + (uint32_t)NBUF * ST, bar0 = sR + (uint32_t)S * UPM * 512u, bars = bar0 + 8u;
    const float4* recv = reinterpret_cast<const float4*>(smem + (sR - sbase));
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int ks = blockIdx.x, r0 = blockIdx.y * 64, m0 = blockIdx.z * NT;
    const uint32_t rank = cta_rank();
    const unsigned char* wrow = wt + (size_t)blockIdx.y * 128 * WT;
    auto load = [&](int g, int slot) {                 // thread 0 only
        const int kb = ks * GK + g;
        const uint32_t sa = base + (uint32_t)slot * ST, b = bars + 8u * (uint32_t)slot;
        mbar_expect(b, ST);
        bulk_g2s(sa, wrow + (size_t)kb * WT, WT, b);
        tma_2d(sa + WT, &xmap, kb * 64, m0, b);
    };
    constexpr int NPRE = NBUF < GK ? NBUF : GK;
    if (tid == 0) {
#pragma unroll
        for (int i = 0; i < NBUF; ++i) mbar_init(bars + 8u * i, 1);
        mbar_init(bar0, 1);
        mbar_expect(bar0, (uint32_t)((S - 1) * (NU / S + ((int)rank < NU % S ? 1 : 0)) * 512));
        fence_init();
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#pragma unroll 1
        for (int g = 0; g < NPRE; ++g) load(g, g);
    }
    __syncthreads();
    cl_arrive_relaxed();
    float d[NT / 2];
#pragma unroll
    for (int j = 0; j < NT / 2; ++j) d[j] = 0.0f;
#pragma unroll 1
    for (int g = 0; g < GK; ++g) {
        const int slot = g % NBUF;
        for (int it = 0; !mbar_try(bars + 8u * slot, (g / NBUF) & 1); ++it)
            if (it > (1 << 22)) break;       // never hang a container on a bug
        const uint32_t a0 = base + (uint32_t)slot * ST, b0 = base + (uint32_t)slot * ST + WT;
        fence_acc(d);
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            wgmma_ss<NT>(d, desc_sw128(a0 + 32u * kk), desc_sw128(b0 + 32u * kk));
            wgmma_ss<NT>(d, desc_sw128(a0 + WP + 32u * kk), desc_sw128(b0 + 32u * kk));
        }
        wg_commit();
        wg_wait<1>();                        // one group's math stays in flight; the group before it frees its stage
        if (g >= 1 && g - 1 + NBUF < GK && tid == 0) load(g - 1 + NBUF, (g - 1) % NBUF);
    }
    wg_wait<0>();
    fence_acc(d);
    cl_wait();
#pragma unroll
    for (int h = 0; h < HN; ++h) {
        const int u = warp * HN + h;
        const uint32_t o = (uint32_t)(u % S);
        if (o != rank)
            st_async4(mapa_u32(sR, o) + (uint32_t)(((rank * UPM + u / S) * 32 + lane) * 16),
                      make_float4(d[4 * h], d[4 * h + 1], d[4 * h + 2], d[4 * h + 3]), mapa_u32(bar0, o));
    }
    if (((int)rank + S * NTH - warp * HN) % S >= HN) return;   // this warp owns no unit
    for (int it = 0; !mbar_try(bar0, 0); ++it)
        if (it > (1 << 22)) break;           // never hang a container on a bug
#pragma unroll
    for (int h = 0; h < HN; ++h) {
        const int u = warp * HN + h;
        if (u % S == (int)rank) {
            float4 t = make_float4(d[4 * h], d[4 * h + 1], d[4 * h + 2], d[4 * h + 3]);
#pragma unroll
            for (int s = 0; s < S; ++s) {
                if (s == (int)rank) continue;
                const float4 v = recv[(s * UPM + u / S) * 32 + lane];
                t.x += v.x; t.y += v.y; t.z += v.z; t.w += v.w;
            }
            const int rw = r0 + warp * 16 + (lane >> 2), tk = m0 + h * 8 + 2 * (lane & 3);
            if (tk < M) { out[(size_t)tk * N + rw] = t.x; out[(size_t)tk * N + rw + 8] = t.z; }
            if (tk + 1 < M) { out[(size_t)(tk + 1) * N + rw] = t.y; out[(size_t)(tk + 1) * N + rw + 8] = t.w; }
        }
    }
}

template <int NT, int S, int NBUF>
void rqa_cfg(cudaLaunchConfig_t& cfg, cudaLaunchAttribute* attr, int N, int M) {
    auto k1 = rqa_kernel<NT, S, NBUF>;
    C10_CUDA_CHECK(cudaFuncSetAttribute(k1, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)rqa_smem<NT, S, NBUF>()));
    C10_CUDA_CHECK(cudaFuncSetAttribute(k1, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
    cfg.gridDim = dim3(S, N / 64, (M + NT - 1) / NT);
    cfg.blockDim = dim3(128);
    cfg.dynamicSmemBytes = rqa_smem<NT, S, NBUF>();
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = S;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
}

template <int NT, int S, int NBUF>
int64_t rqa_capacity() {
    cudaLaunchConfig_t cfg = {};
    cudaLaunchAttribute attr[1];
    rqa_cfg<NT, S, NBUF>(cfg, attr, 256, 64);
    int ncl = 0;
    if (cudaOccupancyMaxActiveClusters(&ncl, (void*)rqa_kernel<NT, S, NBUF>, &cfg) != cudaSuccess) { (void)cudaGetLastError(); ncl = 0; }
    return (int64_t)ncl;
}

template <int NT, int S, int NBUF>
void rqa_launch(const CUtensorMap& xm, const unsigned char* w, float* op, int M, int N) {
    cudaLaunchConfig_t cfg = {};
    cudaLaunchAttribute attr[1];
    rqa_cfg<NT, S, NBUF>(cfg, attr, N, M);
    cfg.stream = at::cuda::getCurrentCUDAStream();
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, rqa_kernel<NT, S, NBUF>, xm, w, op, M, N));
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
static CUtensorMap x_map(const torch::Tensor& x, int nt) {
    CUtensorMap m;
    const cuuint64_t dims[2] = {(cuuint64_t)x.size(1), (cuuint64_t)x.size(0)};
    const cuuint64_t strides[1] = {(cuuint64_t)x.size(1) * 2};
    const cuuint32_t box[2] = {64, (cuuint32_t)nt};
    const cuuint32_t es[2] = {1, 1};
    const CUresult r = encode_fn()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, es,
                                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                                   CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
    return m;
}

torch::Tensor run(torch::Tensor x, torch::Tensor wg, int64_t vid) {
    const int M = x.size(0), N = 256;
    TORCH_CHECK(x.size(1) == 8192 && x.is_contiguous(), "router x");
    auto out = torch::empty({M, N}, x.options().dtype(torch::kFloat32));
    const auto* w = (const unsigned char*)wg.data_ptr();
        float* op = out.data_ptr<float>();
    switch (vid) {
RQA_CASES        default: TORCH_CHECK(false, "unknown rqa variant");
    }
    return out;
}

int64_t cap(int64_t vid) {
    switch (vid) {
RQA_CAPS        default: return 0;
    }
}
}  // namespace rtra

torch::Tensor ra_run(torch::Tensor x, torch::Tensor wg, int64_t vid) { return rtra::run(x, wg, vid); }
int64_t ra_cap(int64_t vid, int64_t m) { return rtra::cap(vid); }
"""

RQA_CUDA = (RQA_CUDA.replace("WGMMA_SS_FNS\n", "".join(_wgmma_ss5_src(n) for n in (32, 64, 128)))
            .replace("RQA_CASES", "".join(f"        case {i}: rqa_launch<{v[0]}, {v[1]}, {v[2]}>(x_map(x, {v[0]}), w, op, M, N); break;\n"
                                          for i, v in enumerate(RQA)))
            .replace("RQA_CAPS", "".join(f"        case {i}: return rqa_capacity<{v[0]}, {v[1]}, {v[2]}>();\n" for i, v in enumerate(RQA))))

_rqa = load_inline("okc_ara_rqa_v6", RQA_CPP, cuda_sources=RQA_CUDA, functions=["ra_run", "ra_cap"],
                   extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)

_rqa_prev_prepare = prepare
_rqa_prev_run = run
_rqa_prev_configs_for = configs_for
RQA_PREV_CONFIG = dict(CONFIG)


def prepare(weights):
    state = _rqa_prev_prepare(weights)
    state["rqa_cap"] = [int(_rqa.ra_cap(v, 64)) for v in range(len(RQA))]   # co-resident clusters per variant
    print("rqa co-resident clusters", list(zip(RQA, state["rqa_cap"])), flush=True)
    return state


def run(data, state, cfg):
    if cfg["path"] == "rqa":
        x = data["x"]
        nt, s, _ = RQA[cfg["v"]]
        if not cfg.get("force") and 4 * ((x.shape[0] + nt - 1) // nt) > state["rqa_cap"][cfg["v"]]:   # one cluster a (rows, tokens) tile
            return _rqa_prev_run(data, state, RQA_PREV_CONFIG[("router", cfg["near"])])
        return _rqa.ra_run(x, state["router_g"], cfg["v"])
    return _rqa_prev_run(data, state, cfg)


RQA_CANDIDATES = {}


def configs_for(m, layer):
    prev = _rqa_prev_configs_for(m, layer)
    if layer == "router" and m in RQA_CANDIDATES:
        return prev[:1] + [{"path": "rqa", "v": v, "near": m, "force": 1} for v in RQA_CANDIDATES[m]]
    return prev


# ---- routes: router 17-32 tokens on rqa (64 rows x 32 tokens, S 16), 65-128 (64 x 64, S 8), 129-256 (64 x 128, S 8)
RQA_ROUTES = {("router", 32): {"path": "rqa", "v": 2, "near": 32}, ("router", 128): {"path": "rqa", "v": 1, "near": 128},
              ("router", 256): {"path": "rqa", "v": 0, "near": 256}}
CONFIG = {**CONFIG, **RQA_ROUTES}
_rqa_prev_default = default


def default(m, layer):
    if layer == "router" and (16 < m <= 32 or 64 < m <= 256):
        near = 32 if m <= 32 else 128 if m <= 128 else 256
        return RQA_ROUTES[("router", near)]
    return _rqa_prev_default(m, layer)


def kernel_fn(data, state):
    m, layer = data["config"]["m"], data["config"]["layer"]
    return run(data, state, CONFIG.get((layer, m)) or default(m, layer))


OC1_INSTANCES = [(32,0,1,0,1),(16,0,1,0,2)]


# ---- collaborator 4, epoch 3: o at 8-32 tokens, one-shot wgmma (module MODNAME). 128 CTAs of 64 rows, one warpgroup of 128
# threads. The CTA's whole W (bulk, pre-tiled) and x (TMA) fit in shared memory, so thread 0 issues all stages up front; no
# ring and no producer warpgroup. W is 16 bits, nothing to correct.
OC1_CPP = "torch::Tensor oc1_gemm(torch::Tensor x, torch::Tensor wp, int64_t n, int64_t nt, int64_t h, int64_t wg, int64_t o, int64_t bs);"

OC1_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace MODNAME {

typedef __nv_bfloat16 bf16;

__device__ __forceinline__ uint32_t s_addr(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "r"(bytes) : "memory");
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
__device__ __forceinline__ void bulk_g2s_h(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
                 :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void tma_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
                 :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma_2d_h(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar, uint64_t pol) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;\n"
                 :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void stmatrix_x2_trans(uint32_t addr, uint32_t r0, uint32_t r1) {
    asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};\n" :: "r"(addr), "r"(r0), "r"(r1) : "memory");
}
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&v);
}
__device__ __forceinline__ uint4 lds_u4(uint32_t addr) {
    uint4 v;
    asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr) : "memory");
    return v;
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
template <> __device__ __forceinline__ void wgmma_nt<8>(float (&d)[4], uint64_t da, uint64_t db) { wgmma_n8(d, da, db); }
template <> __device__ __forceinline__ void wgmma_nt<16>(float (&d)[8], uint64_t da, uint64_t db) { wgmma_n16(d, da, db); }
template <> __device__ __forceinline__ void wgmma_nt<32>(float (&d)[16], uint64_t da, uint64_t db) { wgmma_n32(d, da, db); }

constexpr int IT = 16;                               // k-blocks of 64 in K = 1024
constexpr uint32_t WB = 64 * 64 * 2;
constexpr int LDS = 72;                              // staging row: 64 outputs + 16 bytes of padding

template <int NT>
constexpr int oc1_smem() { return IT * (int)(WB + NT * 128) + IT * 8 + 1024; }

// O 0: W then x each stage; 1: every stage's x first, then W.
// BS: k-blocks a barrier and a commit group.
template <int NT, int H, int WG, int O, int BS>
__global__ void __launch_bounds__(128, 1) oc1_k(const __grid_constant__ CUtensorMap xmap, const bf16* __restrict__ wp,
                                                bf16* __restrict__ out, int M, int N) {
    constexpr int R = NT / 2, G = R / 4;
    constexpr uint32_t XB = NT * 128;
    extern __shared__ uint8_t smem_raw[];
    const uint32_t base = (s_addr(smem_raw) + 1023u) & ~1023u;
    const uint32_t sX = base + IT * WB, bars = base + IT * (WB + XB);
    const int ntile = blockIdx.x, m0 = blockIdx.y * NT;
    if (threadIdx.x == 0) {
        asm volatile("prefetch.tensormap [%0];\n" :: "l"((uint64_t)&xmap) : "memory");
#pragma unroll
        for (int s = 0; s < IT / BS; ++s) mbar_init(bars + 8 * s, 1);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        uint64_t pw = 0, px = 0;
        if constexpr (H) {
            asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pw));
            asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(px));
        }
        const bf16* wsrc = wp + (size_t)ntile * IT * (64 * 64);
#pragma unroll
        for (int s = 0; s < IT / BS; ++s) mbar_expect_tx(bars + 8 * s, BS * (WB + XB));
        if constexpr (O == 1) {
#pragma unroll
            for (int s = 0; s < IT; ++s) tma_2d(sX + s * XB, &xmap, s * 64, m0, bars + 8 * (s / BS));
        }
#pragma unroll
        for (int s = 0; s < IT / BS; ++s) {
            const uint32_t fb = bars + 8 * s;
            if constexpr (H) {
                bulk_g2s_h(base + s * BS * WB, wsrc + (size_t)s * BS * (64 * 64), BS * WB, fb, pw);
#pragma unroll
                for (int j = 0; j < BS; ++j) tma_2d_h(sX + (s * BS + j) * XB, &xmap, (s * BS + j) * 64, m0, fb, px);
            } else {
                bulk_g2s(base + s * BS * WB, wsrc + (size_t)s * BS * (64 * 64), BS * WB, fb);
                if constexpr (O == 0) {
#pragma unroll
                    for (int j = 0; j < BS; ++j) tma_2d(sX + (s * BS + j) * XB, &xmap, (s * BS + j) * 64, m0, fb);
                }
            }
        }
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = (threadIdx.x >> 5) & 3, ct = threadIdx.x;
    float d[R];
#pragma unroll
    for (int i = 0; i < R; ++i) d[i] = 0.0f;
    for (int s = 0; s < IT / BS; ++s) {
        mbar_wait(bars + 8 * s, 0u);
        const uint32_t a0 = base + s * BS * WB, b0 = sX + s * BS * XB;
        fence_acc(d);
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4 * BS; ++kk)
            wgmma_nt<NT>(d, desc_sw128(a0 + (kk / 4) * WB + 32 * (kk % 4)), desc_sw128(b0 + (kk / 4) * XB + 32 * (kk % 4)));
        wg_commit();
        wg_wait<WG>();
        fence_acc(d);
    }
    wg_wait<0>();
    fence_acc(d);
    const uint32_t srow = base + (uint32_t)(((lane & 7) * LDS) + warp * 16 + ((lane >> 3) & 1) * 8) * 2u;
#pragma unroll
    for (int g = 0; g < G; ++g)
        stmatrix_x2_trans(srow + (uint32_t)(g * 8 * LDS) * 2u, pack_bf16(d[4 * g], d[4 * g + 1]), pack_bf16(d[4 * g + 2], d[4 * g + 3]));
    __syncthreads();
    for (int i = ct; i < NT * 8; i += 128) {
        const int t = i >> 3, ch = i & 7, tok = m0 + t;
        if (tok < M) *reinterpret_cast<uint4*>(out + (size_t)tok * N + (size_t)ntile * 64 + ch * 8) = lds_u4(base + (uint32_t)(t * LDS + ch * 8) * 2u);
    }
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
template <int NT, int H, int WG, int O, int BS>
static void oc1_launch(const torch::Tensor& x, const torch::Tensor& wp, torch::Tensor& out) {
    const int M = x.size(0), N = out.size(1);
    constexpr int SMEM = oc1_smem<NT>();
    static bool attr = false;
    if (!attr) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(oc1_k<NT, H, WG, O, BS>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
        attr = true;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(N / 64, (M + NT - 1) / NT, 1);
    cfg.blockDim = dim3(128, 1, 1);
    cfg.dynamicSmemBytes = SMEM;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    const CUtensorMap xm = x_map(x, NT);
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, oc1_k<NT, H, WG, O, BS>, xm, (const bf16*)wp.data_ptr(), (bf16*)out.data_ptr(), M, N));
}

}  // namespace MODNAME

torch::Tensor oc1_gemm(torch::Tensor x, torch::Tensor wp, int64_t n, int64_t nt, int64_t h, int64_t wg, int64_t o, int64_t bs) {
    TORCH_CHECK(x.is_contiguous() && x.scalar_type() == torch::kBFloat16 && x.size(1) == 1024 && n % 64 == 0, "oc1: shape");
    auto out = torch::empty({x.size(0), n}, x.options());
__DISPATCH__
    TORCH_CHECK(false, "oc1: no instance for nt ", nt, " h ", h, " wg ", wg);
    return out;
}
"""


def _oc1_source():
    disp = "\n".join(f"    if (nt == {a} && h == {b} && wg == {c} && o == {d} && bs == {e}) {{ MODNAME::oc1_launch<{a}, {b}, {c}, {d}, {e}>(x, wp, out); return out; }}"
                     for a, b, c, d, e in OC1_INSTANCES)
    return (OC1_CUDA.replace("__WGMMA__", _wgmma_fn(8) + _wgmma_fn(16) + _wgmma_fn(32)).replace("__DISPATCH__", disp)
            .replace("MODNAME", "okc_ara_oc1_v5"))


_oc1 = load_inline("okc_ara_oc1_v5", OC1_CPP, cuda_sources=_oc1_source(), functions=["oc1_gemm"],
                   extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)

_oc1_prev_prepare = prepare
_oc1_prev_run = run
_oc1_prev_default = default
OC1_PREV_CONFIG = dict(CONFIG)


def OC1(nt, h, wg, o=0, bs=1):
    return {"path": "oc1", "nt": nt, "h": h, "wg": wg, "o": o, "bs": bs}


def pack_oc1(w):
    """W [N, 1024] BF16 -> [N/64][16 k-blocks][64 rows][64 cols] with TMA's 128-byte swizzle (chunk c of row r at c ^ (r % 8))."""
    n, k = w.shape
    t = w.reshape(n // 64, 64, k // 64, 8, 8).permute(0, 2, 1, 3, 4)
    r = torch.arange(64, device=w.device)
    c = torch.arange(8, device=w.device)
    return t[:, :, r[:, None], c[None, :] ^ (r[:, None] % 8), :].contiguous().reshape(-1)


def prepare(weights):
    state = _oc1_prev_prepare(weights)
    w = weights.get("o")
    if w is not None and w.dtype == torch.bfloat16 and w.dim() == 2 and w.shape[1] == 1024 and w.shape[0] % 64 == 0:
        state["oc1"] = pack_oc1(w.contiguous())
    return state


def run(data, state, cfg):
    if cfg["path"] == "oc1":
        x, layer, n = data["x"], data["config"]["layer"], data["config"]["n"]
        p = state.get("oc1")
        if (p is not None and layer == "o" and x.shape[1] == 1024 and n % 64 == 0 and n * 1024 <= p.numel()
                and x.is_contiguous() and x.data_ptr() % 16 == 0):
            return _oc1.oc1_gemm(x, p, n, cfg["nt"], cfg["h"], cfg["wg"], cfg["o"], cfg["bs"])
        m = x.shape[0]
        return _oc1_prev_run(data, state, OC1_PREV_CONFIG.get((layer, m)) or _oc1_prev_default(m, layer))
    return _oc1_prev_run(data, state, cfg)


def kernel_fn(data, state):
    m, layer = data["config"]["m"], data["config"]["layer"]
    return run(data, state, CONFIG.get((layer, m)) or default(m, layer))

CONFIG.update({('o',32):OC1(32,0,1,0,1),('o',16):OC1(16,0,1,0,2)})


# ==== SIMT round, 14 Dec 2026: the router as a SIMT GEMV/GEMM over packed hi/lo weights ======================
# Ported here AS TEXT (our own code), structure from:
#  - SGLang PR #47683 (github.com/sgl-project/sglang, merged 5 Nov 2026, Apache-2.0),
#    python/sglang/kernels/jit/csrc/gemm/tiny_gemm/simt.cuh: the tiny-GEMM
#    SIMT template. Multiple lanes cover one weight row along K, FP32 register accumulators, a warp-shuffle
#    reduction, and a shared-memory reduction in a FIXED warp order when a row's lanes span more than one warp
#    ("a row's summation order depends on neither the tile nor the other rows, so its result does not depend
#    on the batch"); the grid covers N (blockIdx.y splits rows as m grows — not needed here, m <= 32 is one
#    tile); weights are loaded with streaming/evict-first cache hints, activations with normal caching since
#    every block reuses them; FP32 weights always take the SIMT path in its dispatch.
#  - vLLM PR #72187: the STREAMING B/weight loads (each weight byte is read exactly once per call, so __ldcs /
#    evict-first keeps it out of the way of x and the reduction buffers).
#  - sodabeta7, official OKC top-100 repo (Apache-2.0, github.com/paradigmxyz/muse-spark-open-kernel-challenge,
#    kernels branch, muse_bf16_proj/009-sodabeta7.py), whose docstring documents the 24-bit router form:
#    "The router's packed forms hold its FP32 weights rounded to 15 mantissa bits (round to nearest even), a
#    BF16 high half plus the next 8 bits, as precise as SGLang's hi + lo pair."
# TASK.md (Correctness, Rules) allows both packed forms: "The router's FP32 weights may run as a BF16 hi + lo
# pair with FP32 accumulation, as SGLang does above 8 tokens." Two forms are built in prepare():
#   FORM 0 "hl32": one uint32 word per weight = (bf16 hi bits << 16) | bf16 lo bits, hi = RNE_bf16(w),
#     lo = RNE_bf16(fp32(w - hi)); one 128-bit load brings 4 weights' both halves; the kernel computes
#     float(hi) + float(lo) ONCE per weight (exact in FP32, rel error ~2^-17) and accumulates in FP32.
#   FORM 1 "p24": r15 = w rounded to 15 mantissa bits (RNE via bit math: bits + 0x7F + ((bits>>8)&1), low
#     byte cleared); hi = top 16 bits of r15 (a valid bf16 bit pattern), lo byte = bits [8..15] of r15;
#     stored as a uint16 hi array + uint8 lo array, both k-major, so hi streams as 16-byte and lo as 8-byte
#     loads; the kernel reconstructs w' = __uint_as_float((hi << 16) | (lo << 8)) == r15 exactly
#     (rel error <= 2^-16 vs the true FP32 weight; SGLang's hi + lo pair is ~2^-17; judge budgets are
#     1e-4 rel L2 and 1e-3 on probe rows).
# prepare() packs both forms, checks each reconstruction against the FP32 weights at float64 (p24 falls back
# to hl32 when any weight's kernel reconstruction differs from the 15-bit-rounded value), then for each
# m in (1, 8, 16, 32) checks every (form x rows-per-block x block-size) variant against an FP64 reference on
# randn x AND probe-style x (one power-of-two nonzero per row), refuses any variant over 3e-5 rel L2, times
# the survivors against the incumbent under r20_outer1's 256 MiB-flush 24-rep-median protocol, and adopts
# only below a 3% margin, one decision line per m. Any failure leaves r19's routes running. All new state
# keys are prefixed "simt_".

SIMT_CPP = ("torch::Tensor simt_router(torch::Tensor wa, torch::Tensor wb, torch::Tensor x,"
            " int64_t form, int64_t rows, int64_t nt);")

SIMT_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace okc_outer_simt {

// SIMT router kernel: out[m, 256] FP32 = x[m, 8192] BF16 @ W[256, 8192] FP32^T, m in {1, 8, 16, 32}.
// Structure ported as text from SGLang PR #47683's tiny_gemm simt.cuh (see the section comment above):
// grid.x = 256 / R blocks, each block owns R weight rows; the block's NT threads split K in 16-byte
// vectors; each thread holds R*M FP32 accumulators (instances restricted to R*M <= 64); a warp-shuffle
// reduction then a shared-memory reduction in a fixed warp order combines the K-partials per (row, token).
// Weights stream once with __ldcs (evict-first; vLLM PR #72187's streaming B loads); x uses normal
// caching (__ldg) because all blocks reuse it. No fast math: plain fmaf + bit ops only.

constexpr int SIMT_N = 256;
constexpr int SIMT_K = 8192;

__device__ __forceinline__ float simt_bf16_to_f32(uint32_t bits16) {
    return __uint_as_float(bits16 << 16);                   // BF16 -> FP32 is a pure bit shift
}
__device__ __forceinline__ float simt_hl32_decode(uint32_t p) {
    // (hi bf16 bits << 16) | lo bf16 bits; float(hi) + float(lo) is exact in FP32 (disjoint exponents)
    return __uint_as_float(p & 0xFFFF0000u) + __uint_as_float(p << 16);
}
__device__ __forceinline__ float simt_p24_decode(uint32_t hi16, uint32_t lo8) {
    // exactly the FP32 weight rounded to 15 mantissa bits (sodabeta7's form)
    return __uint_as_float((hi16 << 16) | (lo8 << 8));
}

// One kernel, templated on M (tokens), FORM (0 = hl32, 1 = p24), R = rows per block, NT = block threads.
template <int M, int FORM, int R, int NT>
__global__ void __launch_bounds__(NT, 1) simt_router_k(const void* __restrict__ wa,
                                                       const void* __restrict__ wb,
                                                       const unsigned short* __restrict__ xg,
                                                       float* __restrict__ out) {
    constexpr int VEC = (FORM == 0) ? 4 : 8;                // weights per 16-byte hi load
    constexpr int CHUNK = (M == 32) ? 2048 : 4096;          // x columns staged per chunk when M > 1
    constexpr int NW = NT / 32;
    static_assert(SIMT_N % R == 0 && NT % 32 == 0 && R * M <= 64, "simt: bad instance");
    static_assert(SIMT_K % CHUNK == 0 && CHUNK % VEC == 0 && CHUNK % 8 == 0, "simt: chunking");

    extern __shared__ unsigned char simt_smem[];
    unsigned short* xs = reinterpret_cast<unsigned short*>(simt_smem);           // [M][CHUNK] bf16 bits
    float* red = reinterpret_cast<float*>(simt_smem + (M > 1 ? (size_t)M * CHUNK * 2 : 0));

    const int tid = threadIdx.x;
    const int row0 = blockIdx.x * R;
    const uint32_t* whl = reinterpret_cast<const uint32_t*>(wa);                 // FORM 0: packed words
    const unsigned short* whi = reinterpret_cast<const unsigned short*>(wa);     // FORM 1: hi bf16 bits
    const unsigned char* wlo = reinterpret_cast<const unsigned char*>(wb);       // FORM 1: lo bytes

    float acc[R][M];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < M; ++t) acc[r][t] = 0.f;

    if constexpr (M == 1) {
        // GEMV: x stays in registers (__ldg once per k-slice, reused across this thread's R rows).
        constexpr int SLOTS = SIMT_K / VEC;
        for (int s = tid; s < SLOTS; s += NT) {
            const int k = s * VEC;
            float xf[VEC];
            if constexpr (FORM == 0) {
                const uint2 xv = __ldg(reinterpret_cast<const uint2*>(xg + k));
                const uint32_t xw[2] = {xv.x, xv.y};
#pragma unroll
                for (int e = 0; e < VEC; ++e)
                    xf[e] = simt_bf16_to_f32((xw[e >> 1] >> ((e & 1) * 16)) & 0xFFFFu);
            } else {
                const uint4 xv = __ldg(reinterpret_cast<const uint4*>(xg + k));
                const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
                for (int e = 0; e < VEC; ++e)
                    xf[e] = simt_bf16_to_f32((xw[e >> 1] >> ((e & 1) * 16)) & 0xFFFFu);
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if constexpr (FORM == 0) {
                    const uint4 wv = __ldcs(reinterpret_cast<const uint4*>(whl + (size_t)(row0 + r) * SIMT_K + k));
                    const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
                    for (int e = 0; e < VEC; ++e) acc[r][0] = fmaf(simt_hl32_decode(ww[e]), xf[e], acc[r][0]);
                } else {
                    const uint4 hv = __ldcs(reinterpret_cast<const uint4*>(whi + (size_t)(row0 + r) * SIMT_K + k));
                    const uint2 lv = __ldcs(reinterpret_cast<const uint2*>(wlo + (size_t)(row0 + r) * SIMT_K + k));
                    const uint32_t hw[4] = {hv.x, hv.y, hv.z, hv.w};
                    const uint32_t lw[2] = {lv.x, lv.y};
#pragma unroll
                    for (int e = 0; e < VEC; ++e) {
                        const float w = simt_p24_decode((hw[e >> 1] >> ((e & 1) * 16)) & 0xFFFFu,
                                                        (lw[e >> 2] >> ((e & 3) * 8)) & 0xFFu);
                        acc[r][0] = fmaf(w, xf[e], acc[r][0]);
                    }
                }
            }
        }
    } else {
        // GEMM over k-chunks: stage x[0..M)[c*CHUNK .. +CHUNK) into SMEM as BF16 (m*16KB whole would be up
        // to 512KB, over H200's 227KB opt-in, so chunked), then each thread walks its 16-byte weight
        // vectors of every row and accumulates ALL M tokens; x converts once per (slot, e), reused over R.
        constexpr int SLOTS = CHUNK / VEC;
        for (int c = 0; c < SIMT_K / CHUNK; ++c) {
            for (int i = tid; i < M * (CHUNK / 8); i += NT) {
                const int t = i / (CHUNK / 8), j = i % (CHUNK / 8);
                reinterpret_cast<uint4*>(xs + (size_t)t * CHUNK)[j] =
                    __ldg(reinterpret_cast<const uint4*>(xg + (size_t)t * SIMT_K + (size_t)c * CHUNK) + j);
            }
            __syncthreads();
            for (int s = tid; s < SLOTS; s += NT) {
                const int kl = s * VEC;
                const size_t k = (size_t)c * CHUNK + kl;
                uint32_t hraw[R][4];
                uint32_t lraw[R][2];
                if constexpr (FORM == 0) {
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const uint4 wv = __ldcs(reinterpret_cast<const uint4*>(whl + (size_t)(row0 + r) * SIMT_K + k));
                        hraw[r][0] = wv.x; hraw[r][1] = wv.y; hraw[r][2] = wv.z; hraw[r][3] = wv.w;
                        lraw[r][0] = 0u; lraw[r][1] = 0u;
                    }
                } else {
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const uint4 hv = __ldcs(reinterpret_cast<const uint4*>(whi + (size_t)(row0 + r) * SIMT_K + k));
                        const uint2 lv = __ldcs(reinterpret_cast<const uint2*>(wlo + (size_t)(row0 + r) * SIMT_K + k));
                        hraw[r][0] = hv.x; hraw[r][1] = hv.y; hraw[r][2] = hv.z; hraw[r][3] = hv.w;
                        lraw[r][0] = lv.x; lraw[r][1] = lv.y;
                    }
                }
#pragma unroll
                for (int e = 0; e < VEC; ++e) {
                    float xf[M];
#pragma unroll
                    for (int t = 0; t < M; ++t)
                        xf[t] = simt_bf16_to_f32((uint32_t)xs[(size_t)t * CHUNK + kl + e]);
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        float w;
                        if constexpr (FORM == 0) {
                            w = simt_hl32_decode(hraw[r][e]);                     // VEC == 4
                        } else {
                            w = simt_p24_decode((hraw[r][e >> 1] >> ((e & 1) * 16)) & 0xFFFFu,
                                                (lraw[r][e >> 2] >> ((e & 3) * 8)) & 0xFFu);
                        }
#pragma unroll
                        for (int t = 0; t < M; ++t) acc[r][t] = fmaf(w, xf[t], acc[r][t]);
                    }
                }
            }
            __syncthreads();                                 // xs is rewritten by the next chunk
        }
    }

    // Reduce the K-partials per (row, token): warp shuffle, then SMEM across warps in a fixed warp order
    // (deterministic: the same summation order on every replay, as in SGLang's simt.cuh).
    const int lane = tid & 31, warp = tid >> 5;
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int t = 0; t < M; ++t) {
            float v = acc[r][t];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
            if (lane == 0) red[(r * M + t) * NW + warp] = v;
        }
    }
    __syncthreads();
    if (tid < R * M) {
        float v = 0.f;
#pragma unroll
        for (int wi = 0; wi < NW; ++wi) v += red[tid * NW + wi];
        const int r = tid / M, t = tid % M;
        out[(size_t)t * SIMT_N + row0 + r] = v;
    }
}

template <int M, int FORM, int R, int NT>
void simt_launch(const torch::Tensor& wa, const torch::Tensor& wb, const torch::Tensor& x, torch::Tensor& out) {
    constexpr int CHUNK = (M == 32) ? 2048 : 4096;
    constexpr int NW = NT / 32;
    constexpr size_t smem = (M > 1 ? (size_t)M * CHUNK * 2 : 0) + (size_t)R * M * NW * 4;
    static bool attr = false;                                 // set during prepare(); no-op inside capture
    if (!attr) {
        if (smem > 48 * 1024)
            C10_CUDA_CHECK(cudaFuncSetAttribute(simt_router_k<M, FORM, R, NT>,
                                                cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        attr = true;
    }
    simt_router_k<M, FORM, R, NT><<<dim3(SIMT_N / R), dim3(NT), smem, at::cuda::getCurrentCUDAStream()>>>(
        wa.data_ptr(), FORM == 0 ? wa.data_ptr() : wb.data_ptr(),
        reinterpret_cast<const unsigned short*>(x.data_ptr()), out.data_ptr<float>());
    C10_CUDA_CHECK(cudaGetLastError());
}

}  // namespace okc_outer_simt

torch::Tensor simt_router(torch::Tensor wa, torch::Tensor wb, torch::Tensor x,
                          int64_t form, int64_t rows, int64_t nt) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == torch::kBFloat16 && x.dim() == 2
                && x.size(1) == 8192, "simt: x must be contiguous CUDA [m, 8192] BF16");
    TORCH_CHECK(wa.is_cuda() && wb.is_cuda() && wa.device() == x.device() && wb.device() == x.device(),
                "simt: weight device");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "simt: x alignment");
    const int64_t nelem = (int64_t)256 * 8192;
    if (form == 0) {
        TORCH_CHECK(wa.scalar_type() == torch::kInt && wa.is_contiguous() && wa.numel() == nelem,
                    "simt: hl32 weights");
    } else {
        TORCH_CHECK(wa.scalar_type() == torch::kShort && wa.is_contiguous() && wa.numel() == nelem,
                    "simt: p24 hi");
        TORCH_CHECK(wb.scalar_type() == torch::kByte && wb.is_contiguous() && wb.numel() == nelem,
                    "simt: p24 lo");
    }
    const int m = (int)x.size(0);
    auto out = torch::empty({x.size(0), (int64_t)256}, x.options().dtype(torch::kFloat));
__DISPATCH__
    TORCH_CHECK(false, "simt: no instance for m ", m, " form ", form, " rows ", rows, " nt ", nt);
    return out;
}
"""

# (m, form, rows per block, block threads): rows in {2,4,8}, blocks of 256 or 512, capped at R*M <= 64
# accumulators per thread; m=32 keeps 256-thread blocks so every thread owns a k-slice of its chunk.
SIMT_INSTANCES = [(m, f, r, nt)
                  for m in (1, 8, 16, 32) for f in (0, 1) for r in (2, 4, 8) for nt in (256, 512)
                  if m * r <= 64 and not (m == 32 and nt == 512)]


def _simt_source():
    disp = "\n".join(
        "    if (m == %d && form == %d && rows == %d && nt == %d) {"
        " okc_outer_simt::simt_launch<%d, %d, %d, %d>(wa, wb, x, out); return out; }"
        % (m, f, r, nt, m, f, r, nt)
        for (m, f, r, nt) in SIMT_INSTANCES)
    return SIMT_CUDA.replace("__DISPATCH__", disp)


try:
    _simt = load_inline("okc_outer_simt_v1", SIMT_CPP, cuda_sources=_simt_source(), functions=["simt_router"],
                        extra_cuda_cflags=["-O3"], verbose=False)
except Exception as _e:
    print(f"outer_simt: module unavailable ({type(_e).__name__}: {str(_e)[:300]}); r19 routes kept", flush=True)
    _simt = None

_simt_prev_prepare = prepare
_simt_prev_run = run
_simt_prev_default = default
SIMT_PREV_CONFIG = dict(CONFIG)

SIMT_FORM_NAMES = {0: "hl32", 1: "p24"}


def _simt_route_fn(route, x, state):
    if route["form"] == 0:
        w = state["simt_w_hl32"]
        return _simt.simt_router(w, w, x, 0, route["rows"], route["nt"])
    return _simt.simt_router(state["simt_w_hi"], state["simt_w_lo"], x, 1, route["rows"], route["nt"])


def _simt_pack_forms(wf, state):
    """Both packed router forms; each is gated on a float64 reconstruction check (p24 falls back to hl32)."""
    dev, w64, forms = wf.device, wf.double(), {}
    finite = bool(torch.isfinite(wf).all())
    # FORM 0 "hl32": interleaved (hi bf16 << 16 | lo bf16) words. Little-endian int16 pair -> int32 view.
    hi = wf.to(torch.bfloat16)                               # allowed: BF16 hi + lo pair, FP32 accumulation
    lo = (wf - hi.float()).to(torch.bfloat16)
    pair = torch.empty((256, 8192, 2), dtype=torch.int16, device=dev)
    pair[..., 0] = lo.view(torch.int16)                      # low half of the word
    pair[..., 1] = hi.view(torch.int16)                      # high half
    w_hl32 = pair.view(torch.int32).reshape(256, 8192).contiguous()
    rec_hl = hi.float() + lo.float()                         # exactly what the kernel computes (exact fp32 sum)
    err_hl = ((rec_hl.double() - w64).abs() / w64.abs().clamp_min(1e-30)).max().item()
    if finite and bool(torch.isfinite(rec_hl).all()) and err_hl <= 2.0 ** -16:
        state["simt_w_hl32"] = w_hl32
        forms[0] = (w_hl32, w_hl32)
    # FORM 1 "p24": r15 = RNE of the FP32 bits to 15 mantissa bits; hi = top 16 bits, lo = bits [8..15].
    b = wf.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    r15 = (b + 0x7F + ((b >> 8) & 1)) & 0xFFFFFF00
    r15_i32 = torch.where(r15 >= 2 ** 31, r15 - 2 ** 32, r15).to(torch.int32)
    r15_f = r15_i32.view(torch.float32)
    hi_u = r15 >> 16
    w_hi = torch.where(hi_u >= 2 ** 15, hi_u - 2 ** 16, hi_u).to(torch.int16).contiguous()
    w_lo = ((r15 >> 8) & 0xFF).to(torch.uint8).contiguous()
    rec_b = ((w_hi.to(torch.int64) & 0xFFFF) << 16) | (w_lo.to(torch.int64) << 8)   # the kernel's decode
    exact = bool(torch.equal(rec_b, r15)) and bool(torch.isfinite(r15_f).all())
    err_p24 = ((r15_f.double() - w64).abs() / w64.abs().clamp_min(1e-30)).max().item()
    if finite and exact and err_p24 <= 2.0 ** -16 * (1 + 1e-6):
        state["simt_w_hi"], state["simt_w_lo"] = w_hi, w_lo
        forms[1] = (w_hi, w_lo)
    else:
        print(f"outer_simt: p24 reconstruction check failed (exact={exact} rel={err_p24:.3e});"
              " falling back to hl32", flush=True)
    return forms, w64


def prepare(weights):
    w_router = weights.get("router")
    state = _simt_prev_prepare(weights)
    state["simt_route"] = {}
    if (_simt is None or w_router is None or w_router.dtype != torch.float32
            or tuple(w_router.shape) != (256, 8192) or not w_router.is_cuda):
        return state
    try:
        dev = w_router.device
        forms, w64 = _simt_pack_forms(w_router.contiguous(), state)
        if not forms:
            print("outer_simt: no packed form passed the float64 check; r19 routes kept", flush=True)
            return state
        flush = torch.empty(64 * 1024 * 1024, dtype=torch.float32, device=dev).normal_()   # 256 MiB
        fsum = torch.empty((), dtype=torch.float32, device=dev)
        gen = torch.Generator(device=dev).manual_seed(20261221)

        def timed(fn, reps=24):
            import statistics as _st
            ts = []
            for _ in range(reps):
                torch.sum(flush, dim=0, out=fsum)
                a = torch.cuda.Event(enable_timing=True); bb = torch.cuda.Event(enable_timing=True)
                a.record(); fn(); bb.record(); bb.synchronize()
                ts.append(a.elapsed_time(bb) * 1000)
            return _st.median(ts)

        for m in (1, 8, 16, 32):
            xr = torch.randn((m, 8192), generator=gen, device=dev, dtype=torch.float32).to(torch.bfloat16)
            xp = torch.zeros((m, 8192), device=dev, dtype=torch.float32)       # probe-style: one power of
            cols = torch.randint(0, 8192, (m,), generator=gen, device=dev)     # two nonzero per row
            xp[torch.arange(m, device=dev), cols] = 2.0 ** torch.randint(-2, 3, (m,), generator=gen,
                                                                         device=dev).float()
            xp = xp.to(torch.bfloat16)
            ref_r = xr.double() @ w64.t()
            ref_p = xp.double() @ w64.t()
            data = {"x": xr, "config": {"m": m, "n": 256, "k": 8192, "layer": "router"}}
            prev_cfg = SIMT_PREV_CONFIG.get(("router", m)) or _simt_prev_default(m, "router")
            t_inc = timed(lambda: _simt_prev_run(data, state, prev_cfg))
            best = None
            for (mm, f, rr, nt) in SIMT_INSTANCES:
                if mm != m or f not in forms:
                    continue
                wa, wb = forms[f]
                try:
                    out = _simt.simt_router(wa, wb, xr, f, rr, nt)
                    e_r = float(((out.double() - ref_r).norm() / ref_r.norm()).item())
                    outp = _simt.simt_router(wa, wb, xp, f, rr, nt)
                    e_p = float(((outp.double() - ref_p).norm(dim=1)
                                 / ref_p.norm(dim=1).clamp_min(1e-30)).max().item())
                    if not (e_r <= 3e-5 and e_p <= 2e-4 and bool(torch.isfinite(out).all())):
                        continue
                    t = timed(lambda: _simt.simt_router(wa, wb, xr, f, rr, nt), reps=8)
                    if best is None or t < best[0]:
                        best = (t, f, rr, nt)
                except Exception:
                    continue
            if best is not None:
                tb, f, rr, nt = best
                wa, wb = forms[f]
                t2 = timed(lambda: _simt.simt_router(wa, wb, xr, f, rr, nt))   # settle the winner, full reps
                tbest = min(tb, t2)
                tag = f"simt[{SIMT_FORM_NAMES[f]} r{rr} b{nt}]"
                # Adopt on the NET effect: eager medians carry ~4.2-4.5 us of launch cost on both sides, so a pure
                # relative margin (0.97) undervalues a real absolute win on a ~3.5 us kernel (14 Dec: the m1 route
                # read -0.19 to -0.29 us in 5/5 containers, -11% graph-timed, and 0.97 blocked it in 4 of 5).
                if tbest < t_inc - max(0.12, 0.005 * t_inc):
                    state["simt_route"][("router", m)] = {"form": f, "rows": rr, "nt": nt}
                    print(f"outer_simt: router m{m} incumbent {t_inc:.2f} us -> {tag} {tbest:.2f} us ADOPT",
                          flush=True)
                else:
                    print(f"outer_simt: router m{m} incumbent {t_inc:.2f} us, best {tag} {tbest:.2f} us; kept",
                          flush=True)
            else:
                print(f"outer_simt: router m{m} no passing simt variant; kept", flush=True)
        used = {rt["form"] for rt in state["simt_route"].values()}
        if 0 not in used:
            state.pop("simt_w_hl32", None)
        if 1 not in used:
            state.pop("simt_w_hi", None)
            state.pop("simt_w_lo", None)
        del flush, fsum, w64
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    except Exception as _e:
        print(f"outer_simt: census failed ({type(_e).__name__}: {str(_e)[:300]}); r19 routes kept", flush=True)
        state["simt_route"] = {}
    return state


def run(data, state, cfg):
    return _simt_prev_run(data, state, cfg)


def default(m, layer):
    return _simt_prev_default(m, layer)


def kernel_fn(data, state):
    m, layer = data["config"]["m"], data["config"]["layer"]
    if layer == "router":
        rt = state.get("simt_route", {}).get(("router", m))
        if rt is not None:
            x = data["x"]
            if (x.dtype == torch.bfloat16 and x.dim() == 2 and x.shape[0] == m and x.shape[1] == 8192
                    and data["config"].get("n", 256) == 256 and x.is_contiguous() and x.data_ptr() % 16 == 0):
                return _simt_route_fn(rt, x, state)
    return _simt_prev_run(data, state, SIMT_PREV_CONFIG.get((layer, m)) or _simt_prev_default(m, layer))


# ---- gemm lab, round 3 (gm_r4): the 12-bit kernel of gm_r3 with the bisection switches (make_gm_r4_section.py) -------
# lab/notebook/gemm.md (round 3). Round 2's exact 12-bit path (gm_r2_section.py: format, GPU encoder with a bit-exact
# rebuild of W in prepare() and per-layer fallback, register-sourced wgmma, escapes added by an idle producer warp,
# k split over a cluster with partial sums pushed by st.async) with a new consumer loop, PIPE 3: the round-3
# microbenchmark (kernels/lab/gemm/mma_bench.py) ran this loop at 94% of the per-cycle tensor peak with TMA refills,
# where round 2's loop ran ~61-70%. Everything in namespace okc_outer_w12g2, module okc_outer_w12g2c_v4, entry w12g_gemm.
#
# Format (coordinator.md 11:30; compress's spec, my own layout and encoder): per 16-row block of W a window base hb
# with the block's largest exponent in [hb, hb + 7] (E >> 1); every weight keeps its BF16 low byte (E & 1 | mantissa)
# and a nibble (sign, j = (E >> 1) - hb). The kernel decodes the high byte as (s << 7) | 0x38 | j: the weight times
# 2^(2 (56 - hb)), exact, so its FP32 sums are exact power-of-two multiples and the epilogue scales them back.
# Weights below the window (~1e-4: tiny or zero) decode to +-2^-15 there; a per-CTA table holds each one's scaled value
# w' and -decoded, and an idle producer warp adds x * w' - x * decoded from the shared-memory x tile of that k block
# into a per-CTA correction buffer, which the consumers add to their sums before the k-split reduction.
# Layout: per 128-row tile and 64-column k block, 12 KB = 3 planes x 256 consumer threads x 16 bytes, each thread's
# words in the order of wgmma's A register fragment (rows g, g + 8 of its warp's 16; columns 2q, 2q + 1, 2q + 8,
# 2q + 9 of each k16 step), so a thread loads its 32 weights of a stage with three 16-byte loads and expands them with
# 7 integer instructions per k16 step (LOP3, SHF, LOP3, 4 PRMT) into the four BF16x2 registers of an RS wgmma.

def _g3_wgmma_rs_fn(n):
    r = n // 2
    regs = ", ".join(f"%{i}" for i in range(r))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(r))
    return (f"__device__ __forceinline__ void wgmma_rs_n{n}(float (&d)[{r}], uint32_t a0, uint32_t a1, uint32_t a2,"
            f" uint32_t a3, uint64_t db) {{\n"
            f"    asm volatile(\"{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{r + 5}, 0;\\n\"\n"
            f"        \"wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, {{%{r}, %{r + 1}, %{r + 2},"
            f" %{r + 3}}}, %{r + 4}, p, 1, 1, 0;\\n}}\\n\"\n"
            f"        : {outs}\n"
            f"        : \"r\"(a0), \"r\"(a1), \"r\"(a2), \"r\"(a3), \"l\"(db), \"r\"(1));\n"
            f"}}\n")


# (nt, stages, split, pipe, reg, probe, ncw, cx, la, ea) instances compiled; every g3c config must use one of them.
W12G_INSTANCES = [(128, 6, 2, 3, 1, 0, 1, 0, 1, 0), (128, 6, 3, 3, 1, 0, 1, 0, 1, 0), (128, 6, 5, 3, 1, 0, 1, 0, 1, 0)]

W12G_CPP = ("torch::Tensor w12g_gemm(torch::Tensor x, torch::Tensor wc, torch::Tensor scales, torch::Tensor esc,"
           " int64_t n, int64_t split, int64_t nt, int64_t stages, int64_t dbg, int64_t pipe, int64_t reg, int64_t probe,"
          " int64_t ncw, int64_t cx, int64_t la, int64_t ea, torch::Tensor ts, torch::Tensor flags);")

W12G_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace okc_outer_w12g2 {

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
// lane 0 arrives, predicated inside the asm (no branch in the loop body; round-3 microbenchmark)
__device__ __forceinline__ void mbar_arrive_if(uint32_t bar, uint32_t pred) {
    asm volatile("{\n.reg .pred p;\n.reg .b64 st;\nsetp.ne.b32 p, %1, 0;\n@p mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n"
                 :: "r"(bar), "r"(pred) : "memory");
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
__device__ __forceinline__ void st_async_v4(uint32_t raddr, float a, float b, float c, float d, uint32_t rbar) {
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
                 :: "r"(raddr), "f"(a), "f"(b), "f"(c), "f"(d), "r"(rbar) : "memory");
}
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
__device__ __forceinline__ float2 lds_f2(uint32_t addr) {
    float2 v;
    asm volatile("ld.shared.v2.f32 {%0, %1}, [%2];\n" : "=f"(v.x), "=f"(v.y) : "r"(addr) : "memory");
    return v;
}
__device__ __forceinline__ uint4 lds_u4(uint32_t addr) {
    uint4 v;
    asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr) : "memory");
    return v;
}
__device__ __forceinline__ float lds_f32(uint32_t addr) {
    float v;
    asm volatile("ld.shared.f32 %0, [%1];\n" : "=f"(v) : "r"(addr) : "memory");
    return v;
}
__device__ __forceinline__ uint32_t lds_u16(uint32_t addr) {
    unsigned short v;
    asm volatile("ld.shared.u16 %0, [%1];\n" : "=h"(v) : "r"(addr) : "memory");
    return (uint32_t)v;
}
__device__ __forceinline__ int lds_s8(uint32_t addr) {
    int v;
    asm volatile("ld.shared.s8 %0, [%1];\n" : "=r"(v) : "r"(addr) : "memory");
    return v;
}
__device__ __forceinline__ void sts_f32(uint32_t addr, float v) {
    asm volatile("st.shared.f32 [%0], %1;\n" :: "r"(addr), "f"(v) : "memory");
}
__device__ __forceinline__ void sts_u32(uint32_t addr, uint32_t v) {
    asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(addr), "r"(v) : "memory");
}
__device__ __forceinline__ void sts_zero4(uint32_t addr) {
    asm volatile("st.shared.v4.u32 [%0], {%1, %1, %1, %1};\n" :: "r"(addr), "r"(0u) : "memory");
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
__device__ __forceinline__ void fence_a(uint32_t (&a)[16]) {
#pragma unroll
    for (int i = 0; i < 16; ++i) asm volatile("" : "+r"(a[i]) :: "memory");
}

// Eight 12-bit weights -> the four BF16x2 registers of an A fragment. lw0/lw1: low bytes of v0..v3 / v4..v7;
// nibble word n, byte c: bits 0-2 j(v_c), bit 3 s(v_{4+(c+3)%4}), bits 4-6 j(v_{4+c}), bit 7 s(v_c).
__device__ __forceinline__ void decode8(uint32_t lw0, uint32_t lw1, uint32_t n, uint32_t& a0, uint32_t& a1, uint32_t& a2,
                                        uint32_t& a3) {
    const uint32_t h0 = (n & 0x87878787u) | 0x38383838u;
    const uint32_t h1 = (__funnelshift_r(n, n, 4) & 0x87878787u) | 0x38383838u;
    a0 = __byte_perm(lw0, h0, 0x5140);
    a1 = __byte_perm(lw0, h0, 0x7362);
    a2 = __byte_perm(lw1, h1, 0x5140);
    a3 = __byte_perm(lw1, h1, 0x7362);
}

__WGMMA_RS__
__WGMMA_SS__

template <int NT> __device__ __forceinline__ void wgmma_rs(float (&d)[NT / 2], const uint32_t (&a)[16], int kk, uint64_t db);
template <> __device__ __forceinline__ void wgmma_rs<64>(float (&d)[32], const uint32_t (&a)[16], int kk, uint64_t db) {
    wgmma_rs_n64(d, a[4 * kk], a[4 * kk + 1], a[4 * kk + 2], a[4 * kk + 3], db);
}
template <> __device__ __forceinline__ void wgmma_rs<128>(float (&d)[64], const uint32_t (&a)[16], int kk, uint64_t db) {
    wgmma_rs_n128(d, a[4 * kk], a[4 * kk + 1], a[4 * kk + 2], a[4 * kk + 3], db);
}

constexpr int WROWS = 128;
constexpr uint32_t WBC = WROWS * 64 * 3 / 2;         // one stage of 12-bit W: 3 planes x 256 threads x 16 bytes
constexpr int LDS = WROWS + 8;                       // staging row: 128 outputs + 16 bytes of padding
constexpr int ESC_CAP = 128;                         // escape entries per CTA
constexpr int SLOT_CAP = 96;                         // distinct rows with escapes per CTA
constexpr int ESC_HDR = 36;                          // words: count, slots, 2 spare, slot map (128 int8)
constexpr int ESC_WORDS = ESC_HDR + 4 * ESC_CAP;

template <int NT, int STAGES>
constexpr int wgc_smem() {
    return STAGES * (int)(WBC + NT * 128) + SLOT_CAP * NT * 4 + ESC_WORDS * 4 + (2 * STAGES + 3) * 8 + 1024;
}

// Expand stage `it`'s 12-bit W into t (16 registers that no wgmma reads), after waiting for the stage.
template <int NT, int STAGES>
__device__ __forceinline__ void wgc_expand(uint32_t (&t)[16], int it, uint32_t sW, uint32_t bars, int ct, int dbg) {
    const int s = it % STAGES;
    mbar_wait(bars + 8 * s, (uint32_t)(it / STAGES) & 1u);
    const uint32_t wa = sW + s * WBC + (uint32_t)ct * 16u;
    const uint4 p0 = lds_u4(wa), p1 = lds_u4(wa + 4096u), p2 = lds_u4(wa + 8192u);
    if (dbg & 2) {                                   // probe: no expansion (A = the raw words; wrong results)
        t[0] = p0.x; t[1] = p0.y; t[2] = p0.z; t[3] = p0.w; t[4] = p1.x; t[5] = p1.y; t[6] = p1.z; t[7] = p1.w;
        t[8] = p2.x; t[9] = p2.y; t[10] = p2.z; t[11] = p2.w; t[12] = p0.x; t[13] = p1.y; t[14] = p2.z; t[15] = p0.w;
        return;
    }
    decode8(p0.x, p0.y, p2.x, t[0], t[1], t[2], t[3]);
    decode8(p0.z, p0.w, p2.y, t[4], t[5], t[6], t[7]);
    decode8(p1.x, p1.y, p2.z, t[8], t[9], t[10], t[11]);
    decode8(p1.z, p1.w, p2.w, t[12], t[13], t[14], t[15]);
}

// One k block for a consumer warpgroup: four RS wgmmas on `cur` (expanded during the previous k block), expand the
// next k block into `nxt` while they run, then wait for all of them. Every k block is its own wgmma pipeline stage
// (it ends in wait_group 0), and `nxt` was last read by the previous, drained stage, so no register an issued wgmma
// still reads is written (ptxas's C7513 rule), and no copies are needed.
template <int NT, int STAGES>
__device__ __forceinline__ void wgc_step(float (&d)[NT / 2], uint32_t (&cur)[16], uint32_t (&nxt)[16], int it, int nkb,
                                         uint32_t sW, uint32_t sX, uint32_t bars, int ct, int lane,
                                         unsigned long long* tsr, int dbg) {
    constexpr uint32_t XB = NT * 128;
    const int s = it % STAGES;
    if (tsr && it == 0) tsr[1] = gtimer();
    const uint32_t b0 = sX + s * XB;
    fence_a(cur);
    fence_acc(d);
    wg_fence();
    if (!(dbg & 4)) {                                // probe bit 4: no wgmma
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) wgmma_rs<NT>(d, cur, kk, desc_sw128(b0 + 32 * kk));
    }
    wg_commit();
    if (it + 1 < nkb) wgc_expand<NT, STAGES>(nxt, it + 1, sW, bars, ct, dbg);
    wg_wait<0>();
    fence_a(cur);
    fence_acc(d);
    if (lane == 0) mbar_arrive(bars + 8 * (STAGES + s));
}

// PIPE 1 (gemm 12:28): v1's wait_group 1 pipeline (no drain), A double-buffered, but the loop body straight-line
// (pairs of k blocks unconditionally, the odd one peeled after the loop), to test whether ptxas's C7513 in v1 came
// from the runtime-conditional second step rather than from the pipeline itself.
template <int NT, int STAGES>
__device__ __forceinline__ void wgc_step1(float (&d)[NT / 2], uint32_t (&a)[16], int it, uint32_t sW, uint32_t sX,
                                          uint32_t bars, int ct, int lane, unsigned long long* tsr, int dbg, int cw) {
    constexpr uint32_t XB = NT * 128;
    const int s = it % STAGES;
    mbar_wait(bars + 8 * s, (uint32_t)(it / STAGES) & 1u);
    if (tsr && it == 0) tsr[1] = gtimer();
    const uint32_t wa = sW + s * WBC + (uint32_t)ct * 16u;
    const uint4 p0 = lds_u4(wa), p1 = lds_u4(wa + 4096u), p2 = lds_u4(wa + 8192u);
    if (dbg & 2) {                                   // probe: no expansion (raw words; wrong results)
        a[0] = p0.x; a[1] = p0.y; a[2] = p0.z; a[3] = p0.w; a[4] = p1.x; a[5] = p1.y; a[6] = p1.z; a[7] = p1.w;
        a[8] = p2.x; a[9] = p2.y; a[10] = p2.z; a[11] = p2.w; a[12] = p0.x; a[13] = p1.y; a[14] = p2.z; a[15] = p0.w;
    } else {
        decode8(p0.x, p0.y, p2.x, a[0], a[1], a[2], a[3]);
        decode8(p0.z, p0.w, p2.y, a[4], a[5], a[6], a[7]);
        decode8(p1.x, p1.y, p2.z, a[8], a[9], a[10], a[11]);
        decode8(p1.z, p1.w, p2.w, a[12], a[13], a[14], a[15]);
    }
    const uint32_t b0 = sX + s * XB;
    fence_a(a);
    fence_acc(d);
    wg_fence();
    if (dbg & 8) {                                   // probe: SS form, A = 64 rows of the x tile (wrong results)
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) wgmma_n128(d, desc_sw128(b0 + cw * (64 * 128) + 32 * kk), desc_sw128(b0 + 32 * kk));
    } else {
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) wgmma_rs<NT>(d, a, kk, desc_sw128(b0 + 32 * kk));
    }
    wg_commit();
    wg_wait<1>();
    fence_acc(d);
    if (it > 0 && lane == 0) mbar_arrive(bars + 8 * (STAGES + (it - 1) % STAGES));
}

// PIPE 2 (gemm 12:42): PIPE 1 with the next stage's 12-bit words loaded one step ahead (right after this stage's
// wgmmas are issued, into 12 registers no wgmma reads), so only the integer expansion sits between a stage's turn and
// its wgmma issue; under a nearly saturated shared-memory pipe those loads wait long.
template <int NT, int STAGES>
__device__ __forceinline__ void wgc_ld(uint4 (&p)[3], int it, uint32_t sW, uint32_t bars, int ct) {
    const int s = it % STAGES;
    mbar_wait(bars + 8 * s, (uint32_t)(it / STAGES) & 1u);
    const uint32_t wa = sW + s * WBC + (uint32_t)ct * 16u;
    p[0] = lds_u4(wa);
    p[1] = lds_u4(wa + 4096u);
    p[2] = lds_u4(wa + 8192u);
}

template <int NT, int STAGES>
__device__ __forceinline__ void wgc_step2(float (&d)[NT / 2], uint32_t (&a)[16], uint4 (&p)[3], int it, int nkb,
                                          uint32_t sW, uint32_t sX, uint32_t bars, int ct, int lane) {
    constexpr uint32_t XB = NT * 128;
    decode8(p[0].x, p[0].y, p[2].x, a[0], a[1], a[2], a[3]);
    decode8(p[0].z, p[0].w, p[2].y, a[4], a[5], a[6], a[7]);
    decode8(p[1].x, p[1].y, p[2].z, a[8], a[9], a[10], a[11]);
    decode8(p[1].z, p[1].w, p[2].w, a[12], a[13], a[14], a[15]);
    const uint32_t b0 = sX + (it % STAGES) * XB;
    fence_a(a);
    fence_acc(d);
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) wgmma_rs<NT>(d, a, kk, desc_sw128(b0 + 32 * kk));
    wg_commit();
    if (it + 1 < nkb) wgc_ld<NT, STAGES>(p, it + 1, sW, bars, ct);
    wg_wait<1>();
    fence_acc(d);
    if (it > 0 && lane == 0) mbar_arrive(bars + 8 * (STAGES + (it - 1) % STAGES));
}

// PIPE 3 (gemm round 3): wait for stage it, load its three 16-byte words, expand them into a (a buffer no
// in-flight wgmma reads: its last reader, stage it-2, completed at stage it-1's wait_group 1).
template <int NT, int STAGES, int PROBE>
__device__ __forceinline__ void g3_ldx(uint32_t (&a)[16], int it, uint32_t sW, uint32_t bars, int ct, unsigned long long& wf) {
    const int s = it % STAGES;
    unsigned long long c0 = 0;
    if constexpr (PROBE) c0 = (unsigned long long)clock64();
    mbar_wait(bars + 8 * s, (uint32_t)(it / STAGES) & 1u);
    if constexpr (PROBE) wf += (unsigned long long)clock64() - c0;
    const uint32_t wa = sW + s * WBC + (uint32_t)ct * 16u;
    const uint4 p0 = lds_u4(wa), p1 = lds_u4(wa + 4096u), p2 = lds_u4(wa + 8192u);
    decode8(p0.x, p0.y, p2.x, a[0], a[1], a[2], a[3]);
    decode8(p0.z, p0.w, p2.y, a[4], a[5], a[6], a[7]);
    decode8(p1.x, p1.y, p2.z, a[8], a[9], a[10], a[11]);
    decode8(p1.z, p1.w, p2.w, a[12], a[13], a[14], a[15]);
}

// PIPE 3: stage it's four RS wgmmas from a, commit, wait until one group is in flight (stage it-1 done), release
// stage it-1 (lane 0 of each warp, predicated: no branch).
template <int NT, int STAGES, int PROBE>
__device__ __forceinline__ void g3_mma(float (&d)[NT / 2], uint32_t (&a)[16], int it, uint32_t sX, uint32_t bars, int lane,
                                       unsigned long long& wm) {
    constexpr uint32_t XB = NT * 128;
    const uint32_t b0 = sX + (uint32_t)(it % STAGES) * XB;
    fence_acc(d);
    wg_fence();
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) wgmma_rs<NT>(d, a, kk, desc_sw128(b0 + 32 * kk));
    wg_commit();
    unsigned long long c0 = 0;
    if constexpr (PROBE) c0 = (unsigned long long)clock64();
    wg_wait<1>();
    if constexpr (PROBE) wm += (unsigned long long)clock64() - c0;
    fence_acc(d);
    mbar_arrive_if(bars + 8 * (STAGES + (it + STAGES - 1) % STAGES), (uint32_t)(lane == 0 && it > 0));
}

// Grid (S, N/128, token tiles); a cluster is the S CTAs sharing one tile of rows and tokens, each one slice of k.
template <int NT, int STAGES, int S, int PIPE, int REG, int PROBE, int NCW, int CX, int LA, int EA>
__global__ void __launch_bounds__(384, 1) wgc_kernel(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ wc,
                                                     const float* __restrict__ scales, const int* __restrict__ esc,
                                                     bf16* __restrict__ out, int M, int N, int K, int dbg,
                                                     unsigned long long* __restrict__ ts, const uint8_t* __restrict__ xg,
                                                     int xblocks, int* __restrict__ gflags) {
    constexpr int R = NT / 2;                        // FP32 sums per consumer thread
    constexpr int G = R / 4;                         // float4 groups = blocks of 8 tokens
    constexpr uint32_t XB = NT * 128;
    static_assert((uint32_t)NT * LDS * 2 <= STAGES * (WBC + XB), "epilogue does not fit");
    extern __shared__ uint8_t smem_raw[];
    const uint32_t raw = s_addr(smem_raw);
    const uint32_t base = (raw + 1023u) & ~1023u;
    const uint32_t sW = base, sX = base + STAGES * WBC;
    const uint32_t sC = base + STAGES * (WBC + XB);              // corrections [SLOT_CAP][NT] FP32
    const uint32_t sE = sC + SLOT_CAP * NT * 4;                  // this CTA's escape table
    const uint32_t bars = sE + ESC_WORDS * 4;                    // full[s], empty[s], then the reduction's mbarrier
    const uint32_t rbar = bars + 16 * STAGES;
    const uint32_t ebar = rbar + 8;                              // the escape table's copy
    const uint32_t dbar = ebar + 8;                              // probe 512: the consumers' mainloops are done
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
            mbar_init(bars + 8 * (STAGES + s), ((dbg & 32) || CX) ? 8 : 8 + NCW);   // 8 consumer warps + the correction warps (cx 0)
        }
        mbar_init(rbar, 1);
        mbar_init(ebar, 1);
        mbar_init(dbar, 8);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    }
    __syncthreads();

    // outer w12g v2: k-split rank 0's consumer threads zero this tile's output rows at entry (the memory system is
    // quiet while the first weight stages stream), then release the per-tile flag; every rank's partial later meets
    // in global memory through red.add, so no rank ever waits on another's mainloop (sodabeta7's scheme, as text).
    if (S > 1 && rank == 0 && threadIdx.x >= 128) {
        const int zt = threadIdx.x - 128;
        for (int i = zt; i < NT * 16; i += 256) {
            const int t = i >> 4, ch = i & 15;
            const int tok = m0 + t;
            if (tok < M) {
                const uint4 zz = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(out + (size_t)tok * N + (size_t)ntile * WROWS + ch * 8) = zz;
            }
        }
        __threadfence();
        if (zt == 0) atomicExch(gflags + 2 * (int)(blockIdx.z * gridDim.y + blockIdx.y), 1);
    }

    if (wg == 0) {
        if constexpr (REG) asm volatile("setmaxnreg.dec.sync.aligned.u32 56;\n" ::: "memory");
        const int pw = threadIdx.x >> 5;
        if (threadIdx.x == 0) {                      // producer: one thread issues every copy
            mbar_expect_tx(ebar, ESC_WORDS * 4);     // this CTA's escape table, one bulk copy
            bulk_g2s(sE, esc + (size_t)(ntile * S + rank) * ESC_WORDS, ESC_WORDS * 4, ebar);
            const uint8_t* wsrc = wc + ((size_t)ntile * KB + kb0) * WBC;
            for (int it = 0; it < nkb; ++it) {
                const int s = it % STAGES;
                mbar_wait(bars + 8 * (STAGES + s), ((uint32_t)(it / STAGES) & 1u) ^ 1u);
                const uint32_t fb = bars + 8 * s;
                const bool skipx = (dbg & 64) && it >= STAGES;      // probes: stop refilling x / W after the first
                const bool skipw = (dbg & 128) && it >= STAGES;     // ring (stale data, wrong results)
                mbar_expect_tx(fb, (skipw ? 0u : WBC) + (skipx ? 0u : XB));
                if (!skipw) bulk_g2s(sW + s * WBC, wsrc + (size_t)((dbg & 2048) ? 0 : it) * WBC, WBC, fb);   // 2048: W L2-resident
                if (!skipx) {
                    if (dbg & 1024) bulk_g2s(sX + s * XB, xg + (size_t)((kb0 + it) % xblocks) * XB, XB, fb);   // 1024: x by 1D bulk
                    else tma_2d(sX + s * XB, &xmap, (kb0 + it) * 64, m0, fb);
                }
            }
        } else if (CX && pw >= 1) {                  // cx 1 (round 3): three correction warps, x from global memory
            // Every escape: c[slot][t] += x[t][k] * w' + x[t][k] * (-decoded), the same fmaf sequence and entry order as
            // the pipeline version, but x read from global memory (L2), so these warps never gate a pipeline stage.
            // Thread ci owns tokens ci and ci + 96 (< NT): each correction cell is written by one thread, in table order.
            const int ci = (int)threadIdx.x - 32;
            mbar_wait(ebar, 0);
            const uint4* ent = reinterpret_cast<const uint4*>(smem_raw + (sE - raw));
            float* cbuf = reinterpret_cast<float*>(smem_raw + (sC - raw));
            const int cnt = (dbg & 33) ? 0 : (int)ent[0].x, nsl = (int)ent[0].y;
            for (int i = ci; i < nsl * NT; i += 96) cbuf[i] = 0.0f;
            const __nv_bfloat16* xr = reinterpret_cast<const __nv_bfloat16*>(xg);
            const int t0 = ci, t1 = ci + 96;
            const bool h0 = m0 + t0 < M, h1 = t1 < NT && m0 + t1 < M;
            int e = 0;
            for (; e + 8 <= cnt; e += 8) {
                uint4 en[8];
                float x0[8], x1[8];
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    en[u] = ent[ESC_HDR / 4 + e + u];
                    const int kc = (kb0 + (int)(en[u].x & 0xFFu)) * 64 + (int)((en[u].x >> 8) & 63u);
                    x0[u] = h0 ? __bfloat162float(xr[(size_t)(m0 + t0) * K + kc]) : 0.0f;
                    x1[u] = h1 ? __bfloat162float(xr[(size_t)(m0 + t1) * K + kc]) : 0.0f;
                }
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const int slot = (int)((en[u].x >> 16) & 255u);
                    const float wv = __uint_as_float(en[u].z), nv = __uint_as_float(en[u].w);
                    cbuf[slot * NT + t0] = fmaf(x0[u], nv, fmaf(x0[u], wv, cbuf[slot * NT + t0]));
                    if (t1 < NT) cbuf[slot * NT + t1] = fmaf(x1[u], nv, fmaf(x1[u], wv, cbuf[slot * NT + t1]));
                }
            }
            for (; e < cnt; ++e) {
                const uint4 en = ent[ESC_HDR / 4 + e];
                const int kc = (kb0 + (int)(en.x & 0xFFu)) * 64 + (int)((en.x >> 8) & 63u);
                const int slot = (int)((en.x >> 16) & 255u);
                const float wv = __uint_as_float(en.z), nv = __uint_as_float(en.w);
                const float v0 = h0 ? __bfloat162float(xr[(size_t)(m0 + t0) * K + kc]) : 0.0f;
                cbuf[slot * NT + t0] = fmaf(v0, nv, fmaf(v0, wv, cbuf[slot * NT + t0]));
                if (t1 < NT) {
                    const float v1 = h1 ? __bfloat162float(xr[(size_t)(m0 + t1) * K + kc]) : 0.0f;
                    cbuf[slot * NT + t1] = fmaf(v1, nv, fmaf(v1, wv, cbuf[slot * NT + t1]));
                }
            }
            asm volatile("bar.arrive 2, %0;\n" :: "n"(256 + 96) : "memory");
        } else if (!CX && pw >= 1 && pw <= NCW) {   // corrections: x * (w' - decoded) for this CTA's escapes
            const int cwi = pw - 1;                  // this correction warp owns the slots slot % NCW == cwi
            const int lane = threadIdx.x & 31;
            mbar_wait(ebar, 0);
            const uint4* ent = reinterpret_cast<const uint4*>(smem_raw + (sE - raw));
            float* cbuf = reinterpret_cast<float*>(smem_raw + (sC - raw));
            const int cnt = (dbg & 33) ? 0 : (int)ent[0].x, nsl = (int)ent[0].y;   // probe bits 1, 32: no corrections
            for (int sl = cwi; sl < nsl; sl += NCW)
                for (int i = lane; i < NT / 4; i += 32) reinterpret_cast<float4*>(cbuf)[sl * (NT / 4) + i] = make_float4(0.f, 0.f, 0.f, 0.f);
            __syncwarp();
            int e = 0;
            for (int it = 0; it < ((dbg & 32) ? 0 : nkb); ++it) {   // probe bit 32: the correction warp sits out
                const int s = it % STAGES;
                mbar_wait(bars + 8 * s, (uint32_t)(it / STAGES) & 1u);
                const uint16_t* xs = reinterpret_cast<const uint16_t*>(smem_raw + (sX + s * XB - raw));
                if constexpr (EA && NCW == 1) {
                    int e1 = e;
                    while (e1 < cnt && (int)(ent[ESC_HDR / 4 + e1].x & 0xFFu) == it) ++e1;
                    bool released = false;
                    for (int b = e; b < e1; b += 4) {
                        float xv[4][NT / 32];
#pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            if (b + u < e1) {
                                const int col = (int)((ent[ESC_HDR / 4 + b + u].x >> 8) & 63u);
#pragma unroll
                                for (int j = 0; j < NT / 32; ++j) {
                                    const int t = j * 32 + lane;
                                    xv[u][j] = __uint_as_float((uint32_t)xs[t * 64 + ((((col >> 3) ^ (t & 7)) << 3) | (col & 7))] << 16);
                                }
                            }
                        }
                        if (b + 4 >= e1) {                   // every x value of this stage is in registers: release it
                            __syncwarp();
                            if (lane == 0) mbar_arrive(bars + 8 * (STAGES + s));
                            released = true;
                        }
#pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            if (b + u < e1) {
                                const uint4 en = ent[ESC_HDR / 4 + b + u];
                                const int slot = (int)((en.x >> 16) & 255u);
                                const float wv = __uint_as_float(en.z), nv = __uint_as_float(en.w);
#pragma unroll
                                for (int j = 0; j < NT / 32; ++j) {
                                    float* c = cbuf + slot * NT + j * 32 + lane;
                                    *c = fmaf(xv[u][j], nv, fmaf(xv[u][j], wv, *c));
                                }
                            }
                        }
                    }
                    if (!released) {
                        __syncwarp();
                        if (lane == 0) mbar_arrive(bars + 8 * (STAGES + s));
                    }
                    e = e1;
                    continue;
                }
                while (e < cnt) {
                    const uint4 en = ent[ESC_HDR / 4 + e];
                    if ((int)(en.x & 0xFFu) != it) break;
                    const int col = (int)((en.x >> 8) & 63u), slot = (int)((en.x >> 16) & 255u);
                    if (NCW > 1 && slot % NCW != cwi) { ++e; continue; }
                    const float wv = __uint_as_float(en.z), nv = __uint_as_float(en.w);
                    float xv[NT / 32], cv[NT / 32];
#pragma unroll
                    for (int j = 0; j < NT / 32; ++j) {
                        const int t = j * 32 + lane;
                        xv[j] = __uint_as_float((uint32_t)xs[t * 64 + ((((col >> 3) ^ (t & 7)) << 3) | (col & 7))] << 16);
                        cv[j] = cbuf[slot * NT + t];
                    }
#pragma unroll
                    for (int j = 0; j < NT / 32; ++j) cbuf[slot * NT + j * 32 + lane] = fmaf(xv[j], nv, fmaf(xv[j], wv, cv[j]));
                    ++e;
                }
                __syncwarp();
                if (lane == 0) mbar_arrive(bars + 8 * (STAGES + s));
            }
            asm volatile("bar.arrive 2, %0;\n" :: "n"(256 + 32 * NCW) : "memory");
        }
        __syncwarp();
        if (dbg & 512) {                             // probe: park here, not in barrier.cluster.wait, during the mainloop
            uint32_t done = 0;
            while (!done) {
                asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
                             : "=r"(done) : "r"(dbar), "r"(0u) : "memory");
                if (!done) __nanosleep(256);
            }
        }
        if constexpr (S > 1) { cluster_arrive_relaxed(); cluster_wait(); }
        return;
    }

    // consumers: warpgroup cw multiplies rows 64 cw .. 64 cw + 63 of the tile by all NT tokens
    if constexpr (REG) asm volatile("setmaxnreg.inc.sync.aligned.u32 224;\n" ::: "memory");
    const int cw = wg - 1;
    const int lane = threadIdx.x & 31, warp = (threadIdx.x >> 5) & 3;
    const int ct = threadIdx.x - 128;
    const bool rec = tsb && threadIdx.x == 128;
    const bool rec2 = tsb && threadIdx.x == 256;
    const float scale = __ldg(scales + ((ntile * WROWS + cw * 64 + warp * 16) >> 4));   // this warp's 16-row block
    float d[R];
#pragma unroll
    for (int i = 0; i < R; ++i) d[i] = 0.0f;
    uint32_t a[16], t[16], u[16];
    unsigned long long* tsr = rec ? tsb : nullptr;
    unsigned long long pwf = 0, pwm = 0;             // PROBE: cycles waiting on full barriers / in wait_group 1
    if constexpr (PIPE == 0) {
        wgc_expand<NT, STAGES>(a, 0, sW, bars, ct, dbg);
        for (int it = 0; it < nkb; it += 2) {
            wgc_step<NT, STAGES>(d, a, t, it, nkb, sW, sX, bars, ct, lane, tsr, dbg);
            if (it + 1 < nkb) wgc_step<NT, STAGES>(d, t, a, it + 1, nkb, sW, sX, bars, ct, lane, tsr, dbg);
        }
    } else if constexpr (PIPE == 1) {
        int it = 0;
        for (; it + 1 < nkb; it += 2) {
            wgc_step1<NT, STAGES>(d, a, it, sW, sX, bars, ct, lane, tsr, dbg, cw);
            wgc_step1<NT, STAGES>(d, t, it + 1, sW, sX, bars, ct, lane, tsr, dbg, cw);
        }
        if (it < nkb) wgc_step1<NT, STAGES>(d, a, it, sW, sX, bars, ct, lane, tsr, dbg, cw);
    } else if constexpr (PIPE == 3 && LA == 2) {     // three A buffers: stage it+2 loaded while stages it, it+1 run
        g3_ldx<NT, STAGES, PROBE>(a, 0, sW, bars, ct, pwf);
        pwf = 0;                                     // the first stage's wait is the start-up latency, not a stall
        if (tsr) tsr[1] = gtimer();
        if (tsr) tsr[11] = (unsigned long long)clock64();
        g3_ldx<NT, STAGES, PROBE>(t, 1, sW, bars, ct, pwf);
        int it = 0;
        for (; it + 4 < nkb; it += 3) {
            g3_mma<NT, STAGES, PROBE>(d, a, it, sX, bars, lane, pwm);       // stage it-1 (buffer u) done
            g3_ldx<NT, STAGES, PROBE>(u, it + 2, sW, bars, ct, pwf);
            g3_mma<NT, STAGES, PROBE>(d, t, it + 1, sX, bars, lane, pwm);   // stage it (a) done
            g3_ldx<NT, STAGES, PROBE>(a, it + 3, sW, bars, ct, pwf);
            g3_mma<NT, STAGES, PROBE>(d, u, it + 2, sX, bars, lane, pwm);   // stage it+1 (t) done
            g3_ldx<NT, STAGES, PROBE>(t, it + 4, sW, bars, ct, pwf);
        }
        g3_mma<NT, STAGES, PROBE>(d, a, it, sX, bars, lane, pwm);           // 1-4 stages left; a, t hold it, it+1
        if (it + 2 < nkb) g3_ldx<NT, STAGES, PROBE>(u, it + 2, sW, bars, ct, pwf);
        if (it + 1 < nkb) g3_mma<NT, STAGES, PROBE>(d, t, it + 1, sX, bars, lane, pwm);
        if (it + 3 < nkb) g3_ldx<NT, STAGES, PROBE>(a, it + 3, sW, bars, ct, pwf);
        if (it + 2 < nkb) g3_mma<NT, STAGES, PROBE>(d, u, it + 2, sX, bars, lane, pwm);
        if (it + 3 < nkb) g3_mma<NT, STAGES, PROBE>(d, a, it + 3, sX, bars, lane, pwm);
    } else if constexpr (PIPE == 3) {
        g3_ldx<NT, STAGES, PROBE>(a, 0, sW, bars, ct, pwf);
        pwf = 0;                                     // the first stage's wait is the start-up latency, not a stall
        if (tsr) tsr[1] = gtimer();
        if (tsr) tsr[11] = (unsigned long long)clock64();
        int it = 0;
        for (; it + 2 < nkb; it += 2) {
            g3_mma<NT, STAGES, PROBE>(d, a, it, sX, bars, lane, pwm);
            g3_ldx<NT, STAGES, PROBE>(t, it + 1, sW, bars, ct, pwf);
            g3_mma<NT, STAGES, PROBE>(d, t, it + 1, sX, bars, lane, pwm);
            g3_ldx<NT, STAGES, PROBE>(a, it + 2, sW, bars, ct, pwf);
        }
        g3_mma<NT, STAGES, PROBE>(d, a, it, sX, bars, lane, pwm);
        if (it + 1 < nkb) {
            g3_ldx<NT, STAGES, PROBE>(t, it + 1, sW, bars, ct, pwf);
            g3_mma<NT, STAGES, PROBE>(d, t, it + 1, sX, bars, lane, pwm);
        }
    } else {
        uint4 p[3];
        wgc_ld<NT, STAGES>(p, 0, sW, bars, ct);
        if (tsr) tsr[1] = gtimer();
        if (tsr) tsr[11] = (unsigned long long)clock64();
        int it = 0;
        for (; it + 1 < nkb; it += 2) {
            wgc_step2<NT, STAGES>(d, a, p, it, nkb, sW, sX, bars, ct, lane);
            wgc_step2<NT, STAGES>(d, t, p, it + 1, nkb, sW, sX, bars, ct, lane);
        }
        if (it < nkb) wgc_step2<NT, STAGES>(d, a, p, it, nkb, sW, sX, bars, ct, lane);
    }
    wg_wait<0>();
    fence_acc(d);
    if (dbg & 512) mbar_arrive_if(dbar, (uint32_t)(lane == 0));
    if constexpr (PIPE == 3) {                       // a real use of both A buffers after the last wgmma (gemm 12:00)
        uint32_t xr = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) xr ^= a[i] ^ t[i] ^ u[i];
        if (xr == 0x9E3779B9u && M < 0) out[0] = __float2bfloat16(0.0f);
    }
    if (rec) tsb[2] = gtimer();
    if (rec) tsb[12] = (unsigned long long)clock64();
    if (rec && PROBE) { tsb[13] = pwf; tsb[14] = pwm; }
    if (rec2) tsb[8] = gtimer();

    // This k slice's escape corrections (the correction warp), added to the two rows this thread holds.
    asm volatile("bar.sync 2, %0;\n" :: "n"(256 + 32 * (CX ? 3 : NCW)) : "memory");
    {
        const int8_t* smap = reinterpret_cast<const int8_t*>(smem_raw + (sE - raw) + 16);
        const float* cbuf = reinterpret_cast<const float*>(smem_raw + (sC - raw));
        const int r0 = cw * 64 + warp * 16 + (lane >> 2);
        const int sl0 = smap[r0], sl1 = smap[r0 + 8];
        const int q2 = (lane & 3) * 2;
        if (sl0 >= 0) {
            const float2* c0 = reinterpret_cast<const float2*>(cbuf + sl0 * NT + q2);
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const float2 c = c0[4 * g];
                d[4 * g] += c.x;
                d[4 * g + 1] += c.y;
            }
        }
        if (sl1 >= 0) {
            const float2* c1 = reinterpret_cast<const float2*>(cbuf + sl1 * NT + q2);
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const float2 c = c1[4 * g];
                d[4 * g + 2] += c.x;
                d[4 * g + 3] += c.y;
            }
        }
    }

    // Epilogue (outer w12g v2, 14 Dec 2026 round o3): no cluster, no fold, no store-then-flag serialization.
    // Ported as text from sodabeta7's published winner (official OKC top-100 repo, Apache-2.0, 009-sodabeta7.py):
    // the out tile was ZEROED AT KERNEL ENTRY by k-split rank 0's consumer threads while the memory system was
    // quiet, so every rank (rank 0 included) lands its scaled BF16 partial with one red.global.add.noftz.v4.bf16x2
    // per 16 bytes - his exact instruction, 4 bf16x2 pairs per op - after a flag poll that in practice never waits
    // (the flag was set ~10 us before the mainloop ends). The last adder resets the flag pair for the next replay.
    if (rec) tsb[3] = gtimer();
    if (rec) tsb[4] = gtimer();
    const uint32_t stile = base;                                 // the ring's stages, reused as [NT][LDS] BF16
    const uint32_t srow = stile + (uint32_t)(((lane & 7) * LDS) + cw * 64 + warp * 16 + ((lane >> 3) & 1) * 8) * 2u;
#pragma unroll
    for (int g = 0; g < G; ++g) {
        stmatrix_x2_trans(srow + (uint32_t)(g * 8 * LDS) * 2u, pack_bf16(d[4 * g] * scale, d[4 * g + 1] * scale),
                          pack_bf16(d[4 * g + 2] * scale, d[4 * g + 3] * scale));
    }
    if (rec) tsb[6] = gtimer();
    if (rec2) tsb[9] = gtimer();
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
    if (rec) tsb[7] = gtimer();
    int* flag = gflags + 2 * (int)(blockIdx.z * gridDim.y + blockIdx.y);
    if constexpr (S > 1) {
        if (ct == 0) while (atomicAdd(flag, 0) == 0) __nanosleep(32);     // set at rank 0's entry: rarely waits
        asm volatile("bar.sync 1, 256;\n" ::: "memory");
    }
    for (int i = ct; i < NT * 16; i += 256) {
        const int t = i >> 4, ch = i & 15;
        const int tok = m0 + t;
        if (tok < M) {
            const uint4 v = lds_u4(stile + (uint32_t)(t * LDS + ch * 8) * 2u);
            bf16* op = out + (size_t)tok * N + (size_t)ntile * WROWS + ch * 8;
            if (S == 1) {
                *reinterpret_cast<uint4*>(op) = v;
            } else {
                asm volatile("red.global.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4};\n"
                             :: "l"(op), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
            }
        }
    }
    if constexpr (S > 1) {
        asm volatile("bar.sync 1, 256;\n" ::: "memory");
        if (ct == 0) {
            __threadfence();
            if (atomicAdd(flag + 1, 1) == S - 1) {                       // all S ranks added
                atomicExch(flag + 1, 0);                                 // the last adder resets the pair
                atomicExch(flag, 0);
            }
        }
    }
    if (rec) tsb[5] = gtimer();
    if (rec2) tsb[10] = gtimer();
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

template <int NT, int STAGES, int S, int PIPE, int REG, int PROBE, int NCW, int CX, int LA, int EA>
static void wgc_launch(const torch::Tensor& x, const torch::Tensor& wc, const torch::Tensor& scales, const torch::Tensor& esc,
                       torch::Tensor& out, int dbg, unsigned long long* ts, const torch::Tensor& flags) {
    const int M = x.size(0), K = x.size(1), N = out.size(1);
    constexpr int SMEM = wgc_smem<NT, STAGES>();
    static bool attr = false;
    if (!attr) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(wgc_kernel<NT, STAGES, S, PIPE, REG, PROBE, NCW, CX, LA, EA>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
        attr = true;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(S, N / WROWS, (M + NT - 1) / NT);
    cfg.blockDim = dim3(384, 1, 1);
    cfg.dynamicSmemBytes = SMEM;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = S;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.attrs = at;
    cfg.numAttrs = 0;                              // outer w12g: plain blocks, no cluster (the k-split meets in global)
    const CUtensorMap xm = x_map(x, NT);
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, wgc_kernel<NT, STAGES, S, PIPE, REG, PROBE, NCW, CX, LA, EA>, xm, (const uint8_t*)wc.data_ptr(),
                                      (const float*)scales.data_ptr(), (const int*)esc.data_ptr(), (bf16*)out.data_ptr(),
                                      M, N, K, dbg, ts, (const uint8_t*)x.data_ptr(),
                                      (int)std::max<int64_t>(1, x.numel() * 2 / (NT * 128)), (int*)flags.data_ptr()));
}

}  // namespace okc_outer_w12g2

torch::Tensor w12g_gemm(torch::Tensor x, torch::Tensor wc, torch::Tensor scales, torch::Tensor esc, int64_t n,
                          int64_t split, int64_t nt, int64_t stages, int64_t dbg, int64_t pipe, int64_t reg, int64_t probe,
                          int64_t ncw, int64_t cx, int64_t la, int64_t ea, torch::Tensor ts, torch::Tensor flags) {
    TORCH_CHECK(x.size(1) / 64 / split >= 2, "wgc_gemm: at least two k blocks a CTA");
    TORCH_CHECK(x.is_contiguous() && x.scalar_type() == torch::kBFloat16, "x must be contiguous BF16");
    TORCH_CHECK(x.size(1) % 64 == 0 && n % 128 == 0, "wgc_gemm: K must be a multiple of 64 and N of 128");
    TORCH_CHECK(x.size(1) / 64 / split <= 255, "wgc_gemm: too many k blocks a CTA");
    auto out = torch::empty({x.size(0), n}, x.options());
    unsigned long long* tsp = ts.numel() > 0 ? (unsigned long long*)ts.data_ptr() : nullptr;
__DISPATCH__
    TORCH_CHECK(false, "wgc_gemm: no instance for nt ", nt, " stages ", stages, " split ", split, " pipe ", pipe, " reg ", reg,
                " probe ", probe, " ncw ", ncw, " cx ", cx, " la ", la, " ea ", ea);
    return out;
}
"""


def _w12g_source():
    disp = "\n".join(f"    if (nt == {nt} && stages == {st} && split == {sp} && pipe == {pp} && reg == {rg} && probe == {pb} && ncw == {nc} && cx == {cx} && la == {la} && ea == {ea}) "
                     f"{{ okc_outer_w12g2::wgc_launch<{nt}, {st}, {sp}, {pp}, {rg}, {pb}, {nc}, {cx}, {la}, {ea}>(x, wc, scales, esc, out, (int)dbg, tsp, flags); return out; }}"
                     for nt, st, sp, pp, rg, pb, nc, cx, la, ea in W12G_INSTANCES)
    return (W12G_CUDA.replace("__WGMMA_RS__", _g3_wgmma_rs_fn(128) + _g3_wgmma_rs_fn(64)).replace("__WGMMA_SS__", _wgmma_fn(128))
            .replace("__DISPATCH__", disp))


_w12g = load_inline("okc_outer_w12g_v2", W12G_CPP, cuda_sources=_w12g_source(), functions=["w12g_gemm"],
                   extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-Xptxas=-v"],
                   verbose=os.environ.get("OKC_GEMM_VERBOSE") == "1")


# ---- the 12-bit encoder (runs in prepare(), on the GPU) ---------------------------------------------------------------

G3C_BASE = 0x38          # decoded high byte = (s << 7) | (G3C_BASE | j): exponents 112..127 in the scaled domain
G3C_ESC_CAP = 128        # = ESC_CAP in the kernel
G3C_SLOT_CAP = 96        # = SLOT_CAP
G3C_HDR = 36             # = ESC_HDR
G3C_WORDS = G3C_HDR + 4 * G3C_ESC_CAP


def _w12g_map(device):
    """Rows [1, 256, 8] and columns [4, 256, 8] inside a 128-row x 64-column tile: what consumer thread ct (warpgroup
    ct // 128, warp ct // 32 % 4, g = ct % 32 // 4, q = ct % 4) holds in its A fragment at k16 step s, as v0..v7
    (a0 = v0, v1; a1 = v2, v3; a2 = v4, v5; a3 = v6, v7; low half first)."""
    ct = torch.arange(256, device=device)
    g, q = (ct % 32) // 4, ct % 4
    r = (ct // 128) * 64 + ((ct // 32) % 4) * 16 + g
    rows = torch.stack([r, r, r + 8, r + 8, r, r, r + 8, r + 8], 1)
    c = 2 * q
    c8 = torch.stack([c, c + 1, c, c + 1, c + 8, c + 9, c + 8, c + 9], 1)
    return rows[None], torch.stack([c8 + 16 * s for s in range(4)], 0)


def _w12g_pow2(e, dtype):
    """2**e for an integer tensor e, built from its bits (exact)."""
    if dtype == torch.float64:
        return ((e.to(torch.int64) + 1023) << 52).view(torch.float64)
    return ((e.to(torch.int32) + 127) << 23).view(torch.float32)


def _w12g_dec8(lw0, lw1, n):
    """The kernel's decode8 on int64 tensors holding uint32 words: BF16 bits of v0..v7, stacked last."""
    h0 = (n & 0x87878787) | 0x38383838
    r = ((n >> 4) | (n << 28)) & 0xFFFFFFFF
    h1 = (r & 0x87878787) | 0x38383838
    vals = [(((h >> (8 * c)) & 0xFF) << 8) | ((l >> (8 * c)) & 0xFF) for l, h in ((lw0, h0), (lw1, h1)) for c in range(4)]
    return torch.stack(vals, -1)


def w12g_encode(w, splits):
    """BF16 W [N, K] -> {'wc', 'scales', 'esc': {split: table or None}, 'info'}; None, why when W stays BF16.
    Rebuilds W from what the kernel reads (planes through the kernel's decoder, escapes, scales) and requires every
    weight to come back exactly."""
    N, K = w.shape
    if w.dtype != torch.bfloat16 or N % 128 or K % 64:
        return None, "shape or dtype"
    dev = w.device
    bits = w.contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
    E = (bits >> 7) & 0xFF
    if bool((E == 0xFF).any()):
        return None, "non-finite weights"
    sgn, L, Eh = bits >> 15, bits & 0xFF, E >> 1
    nbk, nt, KB = N // 16, N // 128, K // 64
    hb = (Eh.view(nbk, 16 * K).amax(1) - 7).clamp(1, 119)             # the window holds the block's largest exponent
    hbr = hb.repeat_interleave(16)[:, None]
    j = Eh - hbr
    inw = (j >= 0) & (j <= 7)
    jc = torch.where(inw, j, torch.zeros_like(j))
    Lc = torch.where(inw, L, torch.zeros_like(L))
    dbits = (sgn << 15) | ((G3C_BASE + jc) << 8) | Lc                   # what the kernel decodes (BF16 bits)
    dec = torch.where(dbits >= 32768, dbits - 65536, dbits).to(torch.int16).view(torch.bfloat16).double()
    a = w.double() * _w12g_pow2(2 * (56 - hbr), torch.float64)            # the weights in the scaled domain, exact
    if not bool((dec[inw] == a[inw]).all()):
        return None, "in-window decode mismatch"
    er, ec = (~inw).nonzero(as_tuple=True)
    wv = a[er, ec].float()
    if not bool((wv.double() == a[er, ec]).all()):
        return None, "an escape is not exact in FP32"
    nv = (-dec[er, ec]).float()
    scales = _w12g_pow2(2 * (hb - 56), torch.float32).contiguous()

    # planes, in each consumer thread's A-fragment order
    rows, cols = _w12g_map(dev)

    def frag(t):                                                        # [N, K] -> [nt, KB, 4, 256, 8]
        return t.reshape(nt, 128, KB, 64).permute(0, 2, 1, 3)[:, :, rows, cols]

    FL, FJ, FS = frag(Lc), frag(jc), frag(sgn)
    sh = torch.tensor([0, 8, 16, 24], device=dev, dtype=torch.int64)
    Lw0, Lw1 = (FL[..., 0:4] << sh).sum(-1), (FL[..., 4:8] << sh).sum(-1)
    nw = torch.zeros_like(Lw0)
    for c in range(4):
        nw |= (FJ[..., c] | (FS[..., 4 + (c + 3) % 4] << 3) | (FJ[..., 4 + c] << 4) | (FS[..., c] << 7)) << (8 * c)
    del FL, FJ, FS
    p0 = torch.stack([Lw0[:, :, 0], Lw1[:, :, 0], Lw0[:, :, 1], Lw1[:, :, 1]], -1)
    p1 = torch.stack([Lw0[:, :, 2], Lw1[:, :, 2], Lw0[:, :, 3], Lw1[:, :, 3]], -1)
    p2 = torch.stack([nw[:, :, 0], nw[:, :, 1], nw[:, :, 2], nw[:, :, 3]], -1)
    u = torch.stack([p0, p1, p2], 2)                                    # [nt, KB, 3, 256, 4] uint32 words
    del p0, p1, p2, Lw0, Lw1, nw
    wc = torch.where(u >= 2 ** 31, u - 2 ** 32, u).to(torch.int32).contiguous()

    # rebuild W from the words with the kernel's decoder, the escapes and the scales
    steps = [_w12g_dec8(u[:, :, 0, :, 0], u[:, :, 0, :, 1], u[:, :, 2, :, 0]),
             _w12g_dec8(u[:, :, 0, :, 2], u[:, :, 0, :, 3], u[:, :, 2, :, 1]),
             _w12g_dec8(u[:, :, 1, :, 0], u[:, :, 1, :, 1], u[:, :, 2, :, 2]),
             _w12g_dec8(u[:, :, 1, :, 2], u[:, :, 1, :, 3], u[:, :, 2, :, 3])]
    del u
    flat = (rows * 64 + cols).reshape(-1)
    if flat.unique().numel() != 128 * 64:
        return None, "fragment map is not a bijection"
    back = torch.zeros(nt, KB, 128 * 64, dtype=torch.int64, device=dev)
    back[:, :, flat] = torch.stack(steps, 2).reshape(nt, KB, -1)
    del steps
    back = back.view(nt, KB, 128, 64).permute(0, 2, 1, 3).reshape(N, K)
    if not bool((back == dbits).all()):
        return None, "planes do not decode to the kernel's values"
    rec = torch.where(back >= 32768, back - 65536, back).to(torch.int16).view(torch.bfloat16).double()
    del back
    if not bool((rec[er, ec] == -nv.double()).all()):
        return None, "escape decode mismatch"
    rec[er, ec] = rec[er, ec] + nv.double() + wv.double()               # x * decoded + x * (-decoded) + x * w'
    rec = rec * scales.double().repeat_interleave(16)[:, None]
    if not bool((rec == w.double()).all()):
        return None, "W does not come back exactly"
    del rec, dec, a

    # per-CTA escape tables for each k split: entries sorted by k block, rows numbered into correction slots
    tables = {}
    for S in splits:
        kbe = ec // 64
        kb0 = torch.tensor([r * KB // S for r in range(S)], device=dev, dtype=torch.int64)
        rank = torch.searchsorted(kb0, kbe, right=True) - 1
        cta = (er // 128) * S + rank
        kbl = kbe - kb0[rank]
        order = torch.argsort(cta * (1 << 20) + kbl * 64 + ec % 64)
        cta_s, kbl_s, col_s, row_s = cta[order], kbl[order], ec[order] % 64, er[order] % 128
        wv_s, nv_s = wv[order], nv[order]
        ncta = nt * S
        counts = torch.bincount(cta_s, minlength=ncta)
        if counts.numel() and int(counts.max()) > G3C_ESC_CAP:
            tables[S] = None
            continue
        key = cta_s * 128 + row_s
        uk, inv = torch.unique(key, return_inverse=True)
        ucta = uk // 128
        ustart = torch.searchsorted(ucta, torch.arange(ncta, device=dev))
        uslot = torch.arange(uk.numel(), device=dev) - ustart[ucta]
        nslots = torch.bincount(ucta, minlength=ncta)
        if nslots.numel() and int(nslots.max()) > G3C_SLOT_CAP:
            tables[S] = None
            continue
        slot = uslot[inv]
        tab = torch.zeros(ncta, G3C_WORDS, dtype=torch.int32, device=dev)
        tab[:, 0] = counts.to(torch.int32)
        tab[:, 1] = nslots.to(torch.int32)
        smap = torch.full((ncta, 128), -1, dtype=torch.int8, device=dev)
        smap[ucta, uk % 128] = uslot.to(torch.int8)
        tab[:, 4:G3C_HDR] = smap.view(torch.int32)
        start = torch.cumsum(counts, 0) - counts
        pos = torch.arange(cta_s.numel(), device=dev) - start[cta_s]
        wpos = G3C_HDR + 4 * pos
        tab[cta_s, wpos] = (kbl_s | (col_s << 8) | (slot << 16)).to(torch.int32)
        tab[cta_s, wpos + 2] = wv_s.view(torch.int32)
        tab[cta_s, wpos + 3] = nv_s.view(torch.int32)
        tables[S] = tab.contiguous()
    info = {"escapes": int(er.numel()), "hb_min": int(hb.min()), "hb_max": int(hb.max()),
            "max_per_cta": {S: (None if tables[S] is None else int(tables[S][:, 0].max())) for S in splits},
            "max_slots": {S: (None if tables[S] is None else int(tables[S][:, 1].max())) for S in splits}}
    return {"wc": wc, "scales": scales, "esc": tables, "info": info}, None


# ---- routing (round 3) ---------------------------------------------------------------------------------------------

_w12g_prev_prepare = prepare
_w12g_prev_run = run
_w12g_prev_default = default
_w12g_prev_configs_for = configs_for
_w12g_prev_phases = phases
W12G_PREV_CONFIG = dict(CONFIG)

# gemm's round-3 shapes: (layer, m) -> 12-bit wgmma config (nt tokens a tile, stages, split = CTAs of a cluster, pipe).
W12G_CONFIG = {
}
CONFIG = {**W12G_PREV_CONFIG, **W12G_CONFIG}

_W12G_SWEEP = {   # (layer, m) -> (nt, stages, split, pipe, reg, ncw, cx, la, ea); grid S*(N/128) must be <= 132 (one wave)
    ('unpooler', 128): [(128, 6, 2, 3, 1, 1, 0, 1, 0)],
    ('pooler', 128): [(128, 6, 2, 3, 1, 1, 0, 1, 0), (128, 6, 3, 3, 1, 1, 0, 1, 0)],
    ('qkv_gate', 128): [(128, 6, 3, 3, 1, 1, 0, 1, 0), (128, 6, 5, 3, 1, 1, 0, 1, 0)],
}


def _w12g_splits(layer):
    sp = {c["split"] for (l, m), c in W12G_CONFIG.items() if l == layer}
    sp |= {s for (l, m), lst in _W12G_SWEEP.items() if l == layer for (_, _, s, _, _, _, _, _, _) in lst}
    return sorted(sp)


def prepare(weights):
    state = _w12g_prev_prepare(weights)
    state["w12g"], state["w12g_why"] = {}, {}
    state["w12g_flags"] = torch.zeros(8192, dtype=torch.int32, device=weights["qkv_gate"].device)
    state.setdefault("no_ts", torch.empty(0, dtype=torch.int64, device=weights["qkv_gate"].device))
    for name, w in weights.items():
        if w.dtype != torch.bfloat16 or not _w12g_splits(name):
            continue
        enc, why = w12g_encode(w, _w12g_splits(name))
        if enc is None:
            state["w12g_why"][name] = why                  # this layer stays on r14's paths
        else:
            state["w12g"][name] = enc
        if os.environ.get("OKC_GEMM_VERBOSE") == "1":
            print(f"outer w12g 12-bit {name}: {why or enc['info']}", flush=True)
    torch.cuda.synchronize()
    return state


def _w12g_prev_choice(m, layer):
    return W12G_PREV_CONFIG.get((layer, m)) or _w12g_prev_default(m, layer)


def _w12g_call(data, state, cfg, ts=None):
    x, layer, n = data["x"], data["config"]["layer"], data["config"]["n"]
    enc = state["w12g"].get(layer)
    tab = None if enc is None else enc["esc"].get(cfg["split"])
    if tab is None or x.shape[1] % 64 or x.shape[1] // 64 // cfg["split"] > 255:
        return _w12g_prev_run(data, state, _w12g_prev_choice(x.shape[0], layer))   # not encodable: r14's path
    if cfg["split"] * (n // 128) * ((x.shape[0] + cfg["nt"] - 1) // cfg["nt"]) > 132:
        return _w12g_prev_run(data, state, _w12g_prev_choice(x.shape[0], layer))   # must fit one wave (the flag spin)
    return _w12g.w12g_gemm(x, enc["wc"], enc["scales"], tab, n, cfg["split"], cfg["nt"], cfg["stages"],
                            cfg.get("dbg", 0), cfg.get("pipe", 3), cfg.get("reg", 0), cfg.get("probe", 0),
                            cfg.get("ncw", 1), cfg.get("cx", 0), cfg.get("la", 1), cfg.get("ea", 0),
                            state["no_ts"] if ts is None else ts, state["w12g_flags"])


def run(data, state, cfg):
    if cfg["path"] == "w12gc":
        return _w12g_call(data, state, cfg)
    return _w12g_prev_run(data, state, cfg)


def phases(data, state, cfg, flush):
    """One cold call with timestamps (g3c path; wg via gemm round 1): per-CTA phase times in us."""
    if cfg.get("path") != "w12gc":
        return _w12g_prev_phases(data, state, cfg, flush)
    m, n = data["x"].shape[0], data["config"]["n"]
    ctas = cfg["split"] * (n // 128) * ((m + cfg["nt"] - 1) // cfg["nt"])
    ts = torch.zeros(ctas * 16, dtype=torch.int64, device=data["x"].device)
    flush()
    _w12g_call(data, state, cfg, ts)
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
    cyc, ns = t[:, 12] - t[:, 11], t[:, 2] - t[:, 1]
    ok = (cyc > 0) & (ns > 0)
    if bool(ok.any()):
        ghz = cyc[ok] / ns[ok]
        out["sm_ghz"] = (round(float(ghz.min()), 3), round(float(ghz.median()), 3), round(float(ghz.max()), 3))
        K = data["x"].shape[1]
        nkb = K // 64 / cfg["split"]
        out["ns_stage"] = (0, round(float(ns[ok].median()) / nkb, 1), 0)
        out["cyc_stage_vs_512"] = (0, round(float(cyc[ok].median()) / nkb, 1), 0)
        if cfg.get("probe"):
            out["full_wait_cyc"] = (0, round(float(t[:, 13][ok].median()) / nkb, 1), 0)
            out["mma_wait_cyc"] = (0, round(float(t[:, 14][ok].median()) / nkb, 1), 0)
    return out


def default(m, layer):
    if 64 < m <= 128 and (layer, 128) in W12G_CONFIG:     # nearby token counts run the scored shape's kernel
        return dict(W12G_CONFIG[(layer, 128)])
    return _w12g_prev_default(m, layer)


def configs_for(m, layer):
    """harness/sweep.py: the incumbent, then the 12-bit kernel's configs, in one container."""
    out = [CONFIG.get((layer, m)) or default(m, layer)]
    for nt, st, sp, pp, rg, nc, cx, la, ea in _W12G_SWEEP.get((layer, m), []):
        out.append({"path": "w12gc", "nt": nt, "stages": st, "split": sp, "pipe": pp, "reg": rg, "ncw": nc, "cx": cx, "la": la, "ea": ea})
    return out


def kernel_fn(data, state):
    m, layer = data["config"]["m"], data["config"]["layer"]
    return run(data, state, CONFIG.get((layer, m)) or default(m, layer))


# ---- outer w12g census (14 Dec 2026): adopt a w12gc config per m128 shape only where it beats the incumbent ----
_w12gc_prev_prepare = prepare
W12GC_MS = [("unpooler", 128), ("pooler", 128), ("qkv_gate", 128)]


def prepare(weights):
    state = _w12gc_prev_prepare(weights)
    state["w12g_route"] = {}
    try:
        dev = weights["qkv_gate"].device
        flush = torch.empty(64 * 1024 * 1024, dtype=torch.float32, device=dev).normal_()
        fsum = torch.empty((), dtype=torch.float32, device=dev)
        gen = torch.Generator(device=dev).manual_seed(20261215)

        def timed(fn, reps=24):
            import statistics as _st
            ts = []
            for _ in range(reps):
                torch.sum(flush, dim=0, out=fsum)
                e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
                e0.record(); fn(); e1.record(); e1.synchronize()
                ts.append(e0.elapsed_time(e1) * 1000)
            return _st.median(ts)

        for layer, m in W12GC_MS:
            if layer not in state.get("w12g", {}):
                print(f"outer_w12g: {layer} m{m} not encodable ({state.get('w12g_why', {}).get(layer)}); kept", flush=True)
                continue
            w = state["w"][layer][0]
            n, k = w.shape
            x = torch.randn((m, k), generator=gen, device=dev).to(torch.bfloat16)
            xp = torch.zeros((m, k), device=dev)                      # probe rows: one power-of-two entry each
            cols = torch.randint(0, k, (m,), generator=gen, device=dev)
            xp[torch.arange(m, device=dev), cols] = 2.0
            xp = xp.to(torch.bfloat16)
            data = {"x": x, "config": {"m": m, "n": n, "k": k, "layer": layer}}
            prev_cfg = W12G_PREV_CONFIG.get((layer, m)) or _w12g_prev_default(m, layer)
            ref = torch.nn.functional.linear(x.float(), w.float())
            refp = torch.nn.functional.linear(xp.float(), w.float())
            t_inc = timed(lambda: _w12g_prev_run(data, state, prev_cfg))
            best = None
            for nt, st, sp, pp, rg, nc, cx, la, ea in _W12G_SWEEP.get((layer, m), []):
                cfg = {"path": "w12gc", "nt": nt, "stages": st, "split": sp, "pipe": pp, "reg": rg,
                       "ncw": nc, "cx": cx, "la": la, "ea": ea}
                if sp * (n // 128) * ((m + nt - 1) // nt) > 132:
                    continue
                try:
                    out = _w12g_call(data, state, cfg)
                    err = float((out.float() - ref).norm() / ref.norm())
                    outp = _w12g_call({"x": xp, "config": data["config"]}, state, cfg)
                    errp = float((outp.float() - refp).norm() / refp.norm())
                    rows = (outp.float() - refp).norm(dim=1) / refp.norm(dim=1).clamp_min(1e-30)
                    if err > 5e-3 or errp > 1e-4 or float(rows.max()) > 1e-3:   # judge: rel L2 <= 1e-2; BF16 k-split partials land at 2.4-3.4e-3 (georgxzh: allowed since the Nov 3 rule change; sodabeta7 ships it)
                        print(f"outer_w12g: {layer} m{m} S{sp} off (l2 {err:.2e}, probe {errp:.2e},"
                              f" worst row {float(rows.max()):.2e}); skipped", flush=True)
                        continue
                    t = timed(lambda: _w12g_call(data, state, cfg), reps=10)
                    if best is None or t < best[0]:
                        best = (t, cfg, err)
                except Exception as e:
                    print(f"outer_w12g: {layer} m{m} S{sp} failed ({type(e).__name__}: {str(e)[:160]})", flush=True)
            if best is not None:
                t2 = timed(lambda: _w12g_call(data, state, best[1]))
                tb = min(best[0], t2)
                if tb < 0.97 * t_inc:
                    state["w12g_route"][(layer, m)] = best[1]
                    print(f"outer_w12g: {layer} m{m} incumbent {t_inc:.2f} us -> w12gc S{best[1]['split']}"
                          f" {tb:.2f} us (l2 {best[2]:.1e}) ADOPT", flush=True)
                else:
                    print(f"outer_w12g: {layer} m{m} incumbent {t_inc:.2f} us, best w12gc {tb:.2f} us; kept", flush=True)
            else:
                print(f"outer_w12g: {layer} m{m} no valid w12gc config; kept", flush=True)
        del flush, fsum
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    except Exception as _e:
        print(f"outer_w12g: census failed ({type(_e).__name__}: {str(_e)[:300]}); routes kept", flush=True)
        state["w12g_route"] = {}
    return state


_w12gc_prev_kernel_fn = kernel_fn


def kernel_fn(data, state):
    m, layer = data["config"]["m"], data["config"]["layer"]
    if layer != "router" and 64 < m <= 128:
        r = state.get("w12g_route", {}).get((layer, 128))
        if r is not None and data["x"].is_contiguous() and data["x"].shape[1] % 64 == 0:
            return run(data, state, r)
    return _w12gc_prev_kernel_fn(data, state)

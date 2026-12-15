# okc: problem=muse_bf16_proj
"""Rung 9. Chapter 5's warp tile: give each warp several blocks of W, so each x it loads works harder.

In rungs 6 to 8 a warp multiplies one 16-row block of W at a time. Every 16-byte piece of x it
loads meets one piece of W and is thrown away, so at 32 tokens a warp moves twice as many bytes of x
(from L2) as of W (from HBM). Chapter 5's answer is the warp's tile: let the warp own 2 or 4
blocks of 16 rows over the same stretch of k, and multiply every piece of x it loads against all
of them. The price is registers: 2 or 4 times the sums and the pieces of W in flight. Which tile
wins depends on the tokens, so the sweep picks it per shape, with the grid and the batch size."""

import os

import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0")

CPP = ("torch::Tensor proj(torch::Tensor x, torch::Tensor wp, int64_t n, int64_t planes, torch::Tensor ws,"
       " torch::Tensor cnt, int64_t variant, int64_t warps);")

CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

constexpr int WPB = 4;            // warps per block

__device__ __forceinline__ void mma16816(float (&d)[4], const uint4& a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

// A batch: UG groups (4 pieces of W, 64 columns of k each) for NBW blocks of 16 rows, and for each
// tile of 8 tokens the 16 values of x this lane needs per group (two 16-byte loads).
template <int P, int MT, int UG, int NBW>
struct Batch {
    uint4 a[UG][4][NBW][P];
    uint4 b[UG][MT][2];
};

template <int P, int MT, int UG, int NBW>
__device__ __forceinline__ void load_batch(Batch<P, MT, UG, NBW>& bt, const uint4* __restrict__ ap, size_t nb_stride,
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
__device__ __forceinline__ void mma_batch(float (&d)[NBW][MT][4], const Batch<P, MT, UG, NBW>& bt) {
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
                for (int w = 0; w < NBW; ++w)            // one piece of x, NBW pieces of W
#pragma unroll
                    for (int p = 0; p < P; ++p) mma16816(d[w][mt], bt.a[gg][j][w][p], b0, b1);
            }
}

__device__ __forceinline__ long long warp_of(long long X, long long W, long long T) { return ((X + 1) * W - 1) / T; }

template <bool F32> __device__ __forceinline__ void put(void* out, size_t i, float v);
template <> __device__ __forceinline__ void put<true>(void* out, size_t i, float v) { ((float*)out)[i] = v; }
template <> __device__ __forceinline__ void put<false>(void* out, size_t i, float v) { ((__nv_bfloat16*)out)[i] = __float2bfloat16(v); }

template <int P, int MT, int UG, int NBW, bool DB, bool F32>
__global__ void __launch_bounds__(WPB * 32) proj_tc(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
                                                    float* __restrict__ ws, int* __restrict__ cnt, void* __restrict__ out,
                                                    int M, int N, int K) {
    const int lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3;
    const int KG = K / 64;
    const size_t nb_stride = (size_t)KG * 4 * P * 32;              // uint4s per 16-row block of packed W
    const long long T = (long long)(N / (16 * NBW)) * KG;          // (warp tile, group) units
    const long long W = (long long)gridDim.x * WPB;
    const long long wid = (long long)blockIdx.x * WPB + (threadIdx.x >> 5);
    long long s = wid * T / W;
    const long long e = (wid + 1) * T / W;
    while (s < e) {
        const int nt = (int)(s / KG);                               // which tile of NBW blocks
        const int g0 = (int)(s - (long long)nt * KG);
        const int g1 = (int)min((long long)KG, g0 + (e - s));
        const uint4* ap = wp + (size_t)nt * NBW * nb_stride + lane;
        float d[NBW][MT][4];
#pragma unroll
        for (int w = 0; w < NBW; ++w)
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) d[w][mt][0] = d[w][mt][1] = d[w][mt][2] = d[w][mt][3] = 0.0f;

        int grp = g0;
        if constexpr (DB) {
            const int nfull = (g1 - g0) / UG;
            Batch<P, MT, UG, NBW> b0, b1;
            if (nfull > 0) load_batch(b0, ap, nb_stride, x, M, K, grp, g, q);
            int i = 0;
            for (; i + 2 <= nfull; i += 2) {
                load_batch(b1, ap, nb_stride, x, M, K, grp + UG, g, q);
                mma_batch(d, b0);
                if (i + 2 < nfull) load_batch(b0, ap, nb_stride, x, M, K, grp + 2 * UG, g, q);
                mma_batch(d, b1);
                grp += 2 * UG;
            }
            if (i < nfull) { mma_batch(d, b0); grp += UG; }
        } else {
            for (; grp + UG <= g1; grp += UG) {
                Batch<P, MT, UG, NBW> b0;
                load_batch(b0, ap, nb_stride, x, M, K, grp, g, q);
                mma_batch(d, b0);
            }
        }
        for (; grp < g1; ++grp) {
            Batch<P, MT, 1, NBW> bs;
            load_batch(bs, ap, nb_stride, x, M, K, grp, g, q);
            mma_batch(d, bs);
        }

        if (g0 == 0 && g1 == KG) {                    // the whole tile was ours: write it out
#pragma unroll
            for (int w = 0; w < NBW; ++w) {
                const int n = (nt * NBW + w) * 16 + g;
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const int m = mt * 8 + 2 * q;
                    if (m < M) { put<F32>(out, (size_t)m * N + n, d[w][mt][0]); put<F32>(out, (size_t)m * N + n + 8, d[w][mt][2]); }
                    if (m + 1 < M) { put<F32>(out, (size_t)(m + 1) * N + n, d[w][mt][1]); put<F32>(out, (size_t)(m + 1) * N + n + 8, d[w][mt][3]); }
                }
            }
        } else {
#pragma unroll
            for (int w = 0; w < NBW; ++w) {
                const int n = (nt * NBW + w) * 16 + g;
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const int m = mt * 8 + 2 * q;
                    if (m < M) { atomicAdd(&ws[(size_t)m * N + n], d[w][mt][0]); atomicAdd(&ws[(size_t)m * N + n + 8], d[w][mt][2]); }
                    if (m + 1 < M) { atomicAdd(&ws[(size_t)(m + 1) * N + n], d[w][mt][1]); atomicAdd(&ws[(size_t)(m + 1) * N + n + 8], d[w][mt][3]); }
                }
            }
            __threadfence();
            __syncwarp();
            int last = 0;
            if (lane == 0) {
                const int arrivals = (int)(warp_of((long long)(nt + 1) * KG - 1, W, T) - warp_of((long long)nt * KG, W, T) + 1);
                last = atomicAdd(&cnt[nt], 1) == arrivals - 1;
            }
            last = __shfl_sync(0xffffffffu, last, 0);
            if (last) {
                __threadfence();
                const int rows = 16 * NBW;
                for (int i2 = lane; i2 < rows * M; i2 += 32) {
                    const size_t idx = (size_t)(i2 / rows) * N + nt * rows + (i2 % rows);
                    put<F32>(out, idx, __ldcg(ws + idx));
                    __stcg(ws + idx, 0.0f);
                }
                if (lane == 0) cnt[nt] = 0;
            }
        }
        s += g1 - g0;
    }
}

template <int P, int MT, int UG, int NBW, bool DB, bool F32>
void launch(const torch::Tensor& wp, const __nv_bfloat16* x, float* ws, int* cnt, void* out, int M, int N, int K, int warps) {
    const long long T = (long long)(N / (16 * NBW)) * (K / 64);
    const int blocks = (int)std::max<long long>(1, std::min<long long>((warps + WPB - 1) / WPB, T / WPB));
    proj_tc<P, MT, UG, NBW, DB, F32><<<blocks, WPB * 32, 0, at::cuda::getCurrentCUDAStream()>>>(
        (const uint4*)wp.data_ptr(), x, ws, cnt, out, M, N, K);
}

// variant: 0 = (UG 2, tile 1, two batches in flight), 1 = (UG 1, tile 1, two in flight),
// 2 = (UG 1, tile 2, two in flight), 3 = (UG 1, tile 2, one in flight), 4 = (UG 1, tile 4, one in flight)
template <int P, int MT, bool F32>
void pick(int v, const torch::Tensor& wp, const __nv_bfloat16* x, float* ws, int* cnt, void* out, int M, int N, int K, int warps) {
    switch (v) {
        case 0: launch<P, MT, (MT <= 2 ? 2 : 1), 1, true, F32>(wp, x, ws, cnt, out, M, N, K, warps); break;
        case 1: launch<P, MT, 1, 1, true, F32>(wp, x, ws, cnt, out, M, N, K, warps); break;
        case 2: launch<P, MT, 1, 2, true, F32>(wp, x, ws, cnt, out, M, N, K, warps); break;
        case 3: launch<P, MT, 1, 2, false, F32>(wp, x, ws, cnt, out, M, N, K, warps); break;
        default: launch<P, MT, 1, 4, false, F32>(wp, x, ws, cnt, out, M, N, K, warps); break;
    }
}

template <int P, bool F32>
void run(const torch::Tensor& x, const torch::Tensor& wp, float* ws, int* cnt, void* out, size_t esize,
         int M, int N, int K, int v, int warps) {
    for (int m0 = 0; m0 < M; m0 += 32) {
        const int mm = std::min(32, M - m0);
        const __nv_bfloat16* xp = (const __nv_bfloat16*)x.data_ptr() + (size_t)m0 * K;
        void* op = (char*)out + (size_t)m0 * N * esize;
        if (mm <= 8) pick<P, 1, F32>(v, wp, xp, ws, cnt, op, mm, N, K, warps);
        else if (mm <= 16) pick<P, 2, F32>(v, wp, xp, ws, cnt, op, mm, N, K, warps);
        else pick<P, 4, F32>(v, wp, xp, ws, cnt, op, mm, N, K, warps);
    }
}

torch::Tensor proj(torch::Tensor x, torch::Tensor wp, int64_t n, int64_t planes, torch::Tensor ws, torch::Tensor cnt,
                   int64_t variant, int64_t warps) {
    const int M = x.size(0), K = x.size(1), N = (int)n;
    if (planes == 2) {
        auto out = torch::empty({M, N}, x.options().dtype(torch::kFloat32));
        run<2, true>(x, wp, ws.data_ptr<float>(), cnt.data_ptr<int>(), out.data_ptr(), 4, M, N, K, (int)variant, (int)warps);
        return out;
    }
    auto out = torch::empty({M, N}, x.options());
    run<1, false>(x, wp, ws.data_ptr<float>(), cnt.data_ptr<int>(), out.data_ptr(), 2, M, N, K, (int)variant, (int)warps);
    return out;
}
"""

_ext = load_inline("okc_r09_warptile", CPP, cuda_sources=CUDA, functions=["proj"],
                   extra_cuda_cflags=["-O3"], verbose=False)


def pack(w):
    """W [N, K] BF16 -> [N/16, K/16, 32, 8]: mma.sync m16n8k16's A operand, lane by lane, with k shuffled
    inside every 64 columns so that piece j of a group uses columns 16q + 4j .. 16q + 4j + 3 for lane q."""
    n, k = w.shape
    t = w.reshape(n // 16, 16, k // 64, 64).permute(0, 2, 1, 3)
    lane = torch.arange(32, device=w.device)
    g, q = lane // 4, lane % 4
    rows = torch.stack([g, g, g + 8, g + 8, g, g, g + 8, g + 8], 1)
    pieces = []
    for j in range(4):
        c = 16 * q + 4 * j
        cols = torch.stack([c, c + 1, c, c + 1, c + 2, c + 3, c + 2, c + 3], 1)
        pieces.append(t[:, :, rows, cols])
    return torch.stack(pieces, 2).reshape(n // 16, k // 16, 32, 8).contiguous()


def prepare(weights):
    state = {"packed": {}, "w": {}}
    dev = weights["qkv_gate"].device
    for name, w in weights.items():
        if w.dtype == torch.float32:
            hi = w.to(torch.bfloat16)
            lo = (w - hi.float()).to(torch.bfloat16)
            state["packed"][name] = (torch.stack([pack(hi), pack(lo)], 2).contiguous(), 2)
            state["w"][name] = (hi.contiguous(), lo.contiguous())
        else:
            state["packed"][name] = (pack(w), 1)
            state["w"][name] = (w.contiguous(), None)
    state["ws"] = torch.zeros(32 * 8192, dtype=torch.float32, device=dev)
    state["cnt"] = torch.zeros(8192 // 16, dtype=torch.int32, device=dev)
    return state


def run(data, state, cfg):
    x, layer, n = data["x"], data["config"]["layer"], data["config"]["n"]
    wp, planes = state["packed"][layer]
    return _ext.proj(x, wp, n, planes, state["ws"], state["cnt"], cfg["variant"], cfg["warps"])


def configs_for(m, layer):
    if m > 32:
        return []
    return [{"path": "tc", "variant": v, "warps": wv} for v in range(5) for wv in (264, 528, 1056, 1584, 2112, 3168)]


CONFIG = {}
DEFAULT = {"path": "tc", "variant": 0, "warps": 2112}


def kernel_fn(data, state):
    m, layer = data["config"]["m"], data["config"]["layer"]
    return run(data, state, CONFIG.get((layer, m), DEFAULT))

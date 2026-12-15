# okc: problem=muse_bf16_proj
"""Rung 7. Chapter 7's method: profile, find what the warps wait for, fix that.

Rung 6 lost to cuBLAS at 16 and 32 tokens. Its warps load W in 16-byte pieces, but they load x
4 bytes at a time: for every 16 x 16 piece of W, each token tile costs a lane two 4-byte loads from
L2, and at 32 tokens that is eight loads waiting for every one load of W. The profile also shows
three kernels per projection (torch.zeros, ours, the conversion to BF16).

Two fixes. First, prepare() also shuffles the order of k inside every 64 columns of W, the same
shuffle for every row. Any order of k gives the same sums, as long as x is read in the same order,
and this one puts the 16 values of x a lane needs for 4 pieces of W side by side: two 16-byte
loads instead of eight 4-byte ones. Second, one kernel does all of it: the FP32 sums and a counter
for every n-block live in `state`, zero between calls; the warp that finishes an n-block last
writes its BF16 outputs and puts the zeros back. While a warp multiplies one batch, the next
batch's loads are already on the way."""

import os

import torch
from torch.utils.cpp_extension import load_inline

os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0")

CPP = ("torch::Tensor proj(torch::Tensor x, torch::Tensor wp, int64_t n, int64_t planes, torch::Tensor ws,"
       " torch::Tensor cnt, int64_t ug, int64_t warps);")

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

torch::Tensor proj(torch::Tensor x, torch::Tensor wp, int64_t n, int64_t planes, torch::Tensor ws, torch::Tensor cnt,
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
"""

_ext = load_inline("okc_r07_onekernel", CPP, cuda_sources=CUDA, functions=["proj"],
                   extra_cuda_cflags=["-O3"], verbose=False)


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
    state = {}
    dev = weights["qkv_gate"].device
    for name, w in weights.items():
        if w.dtype == torch.float32:                 # the router: BF16 hi + lo, two mma.sync into one FP32 sum
            hi = w.to(torch.bfloat16)
            lo = (w - hi.float()).to(torch.bfloat16)
            state[name] = (torch.stack([pack(hi), pack(lo)], 2).contiguous(), 2)
        else:
            state[name] = (pack(w), 1)
    # scratch, zero between calls: FP32 sums for 32 tokens x the widest layer, a counter per n-block
    state["ws"] = torch.zeros(32 * 8192, dtype=torch.float32, device=dev)
    state["cnt"] = torch.zeros(8192 // 16, dtype=torch.int32, device=dev)
    return state


GROUPS_PER_BATCH = 2      # 8 pieces of W per batch
WARPS = 2112              # 16 warps per SM


def kernel_fn(data, state):
    cfg = data["config"]
    wp, planes = state[cfg["layer"]]
    return _ext.proj(data["x"], wp, cfg["n"], planes, state["ws"], state["cnt"], GROUPS_PER_BATCH, WARPS)

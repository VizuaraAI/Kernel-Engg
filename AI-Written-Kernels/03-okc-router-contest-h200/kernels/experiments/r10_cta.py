# okc: problem=muse_bf16_proj
"""Rung 10 candidate. One block of threads for every 16 rows of W: its warps split k and add up in
shared memory, so no sums cross between blocks and nothing waits on atomics at the end."""

import os

import torch
from torch.utils.cpp_extension import load_inline

os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0")

CPP = "torch::Tensor proj(torch::Tensor x, torch::Tensor wp, int64_t n, int64_t planes, int64_t ug, int64_t tile, int64_t s);"

CUDA = r"""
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

template <bool F32> __device__ __forceinline__ void put(void* out, size_t i, float v);
template <> __device__ __forceinline__ void put<true>(void* out, size_t i, float v) { ((float*)out)[i] = v; }
template <> __device__ __forceinline__ void put<false>(void* out, size_t i, float v) { ((__nv_bfloat16*)out)[i] = __float2bfloat16(v); }


// Block b owns rows 16b .. 16b+15. Its S warps take equal stretches of the K/64 groups and add their
// FP32 sums in shared memory; warp 0 writes the outputs.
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
void pick(int ug, int tile, int s, const torch::Tensor& wp, const __nv_bfloat16* x, void* out, int M, int N, int K) {
    if (tile == 2) {
        if (MT <= 2) launch_s<P, MT, 1, 2, true, F32>(s, wp, x, out, M, N, K);
        else launch_s<P, MT, 1, 2, false, F32>(s, wp, x, out, M, N, K);
    } else if (MT == 1 && ug >= 4) launch_s<P, MT, 4, 1, true, F32>(s, wp, x, out, M, N, K);
    else if (MT <= 2 && ug >= 2) launch_s<P, MT, 2, 1, true, F32>(s, wp, x, out, M, N, K);
    else launch_s<P, MT, 1, 1, true, F32>(s, wp, x, out, M, N, K);
}

template <int P, bool F32>
void run(const torch::Tensor& x, const torch::Tensor& wp, void* out, size_t esize, int M, int N, int K, int ug, int tile, int s) {
    for (int m0 = 0; m0 < M; m0 += 32) {
        const int mm = std::min(32, M - m0);
        const __nv_bfloat16* xp = (const __nv_bfloat16*)x.data_ptr() + (size_t)m0 * K;
        void* op = (char*)out + (size_t)m0 * N * esize;
        if (mm <= 8) pick<P, 1, F32>(ug, tile, s, wp, xp, op, mm, N, K);
        else if (mm <= 16) pick<P, 2, F32>(ug, tile, s, wp, xp, op, mm, N, K);
        else pick<P, 4, F32>(ug, tile, s, wp, xp, op, mm, N, K);
    }
}

torch::Tensor proj(torch::Tensor x, torch::Tensor wp, int64_t n, int64_t planes, int64_t ug, int64_t tile, int64_t s) {
    const int M = x.size(0), K = x.size(1), N = (int)n;
    if (planes == 2) {
        auto out = torch::empty({M, N}, x.options().dtype(torch::kFloat32));
        run<2, true>(x, wp, out.data_ptr(), 4, M, N, K, (int)ug, (int)tile, (int)s);
        return out;
    }
    auto out = torch::empty({M, N}, x.options());
    run<1, false>(x, wp, out.data_ptr(), 2, M, N, K, (int)ug, (int)tile, (int)s);
    return out;
}
"""

_ext = load_inline("okc_r10_cta3", CPP, cuda_sources=CUDA, functions=["proj"],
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
    for name, w in weights.items():
        if w.dtype == torch.float32:
            hi = w.to(torch.bfloat16)
            lo = (w - hi.float()).to(torch.bfloat16)
            state[name] = (torch.stack([pack(hi), pack(lo)], 2).contiguous(), 2)
        else:
            state[name] = (pack(w), 1)
    return state


def run(data, state, cfg):
    wp, planes = state[data["config"]["layer"]]
    return _ext.proj(data["x"], wp, data["config"]["n"], planes, cfg["ug"], cfg.get("tile", 1), cfg["s"])


def configs_for(m, layer):
    if m > 32 or layer == "router":
        return []
    ugs = [1, 2, 4] if m <= 8 else [1, 2]
    out = [{"path": "cta", "ug": ug, "tile": 1, "s": s} for ug in ugs for s in (2, 4, 8, 16)]
    return out + [{"path": "cta", "ug": 1, "tile": 2, "s": s} for s in (2, 4, 8, 16)]


def kernel_fn(data, state):
    return run(data, state, {"ug": 2, "tile": 1, "s": 8})

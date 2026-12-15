# okc: problem=muse_bf16_proj
"""Experiment (move 1): the router as one kernel over a cluster of thread blocks.

The router has only 16 blocks of 16 rows, so one thread block per block of rows (rung 8) would leave
116 SMs idle, and rung 7's stream-K version ends every warp with atomics and a counter. Here a
cluster of S thread blocks shares each block of rows, one slice of k each, so 16 x S blocks keep the
GPU busy. A block adds up its own warps in shared memory; then, after cluster.sync(), each block
reads the other blocks' partial sums straight out of their shared memory (Hopper's distributed
shared memory) and finishes its share of the outputs. No atomics, no buffer in HBM, one launch.
Beyond 32 tokens, groups of 32 tokens run side by side along the grid's z axis."""

import os

import torch
from torch.utils.cpp_extension import load_inline

os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0")

CPP = "torch::Tensor router(torch::Tensor x, torch::Tensor wp, int64_t s, int64_t wpc, int64_t ug);"

CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cooperative_groups.h>
#include <stdint.h>
namespace cg = cooperative_groups;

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

_ext = load_inline("okc_x_router_cluster", CPP, cuda_sources=CUDA, functions=["router"],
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
    w = weights["router"]
    hi = w.to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)
    return {"router": torch.stack([pack(hi), pack(lo)], 2).contiguous(), "weights": weights}


def run(data, state, cfg):
    if data["config"]["layer"] != "router":
        raise ValueError("this experiment only runs the router")
    return _ext.router(data["x"], state["router"], cfg["s"], cfg["wpc"], cfg["ug"])


def configs_for(m, layer):
    if layer != "router":
        return []
    if m <= 32:
        ugs = (1, 2) if m <= 16 else (1,)
        return [{"path": "cluster", "s": s, "wpc": w, "ug": u} for s in (4, 8, 16) for w in (2, 4, 8) for u in ugs]
    return [{"path": "cluster", "s": s, "wpc": w, "ug": 1} for s in (2, 4, 8) for w in (4, 8)]


def kernel_fn(data, state):
    return run(data, state, {"s": 8, "wpc": 4, "ug": 1})

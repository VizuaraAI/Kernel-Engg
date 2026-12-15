# okc: problem=muse_bf16_proj
"""Experiment (move 3, second try): x in shared memory, shared by a block's warps, over a cluster.

The first try left x to L1 and lost. Here each block copies its slice of x into shared memory once
(cp.async, rows padded by 16 bytes so that a warp's reads land in different banks), and its warps,
each owning 16 rows of W, read x from there: Chapter 4's kernel 3 applied to x. W still streams
from HBM straight into registers. The S blocks of a cluster take the slices of k and add their
partial sums through distributed shared memory."""

import os

import torch
from torch.utils.cpp_extension import load_inline

os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0")

CPP = "torch::Tensor proj(torch::Tensor x, torch::Tensor wp, int64_t n, int64_t s, int64_t wpc, int64_t ug);"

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


__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(gmem));
}

template <int MT, int UG>
struct SBatch {
    uint4 a[UG][4];
    uint4 b[UG][MT][2];
};

// A from HBM (W, packed and k-shuffled as in rung 7), B from shared memory (x, the block's slice).
template <int MT, int UG>
__device__ __forceinline__ void load_sbatch(SBatch<MT, UG>& bt, const uint4* __restrict__ ap, const __nv_bfloat16* xs,
                                            int lds, int grp, int rel, int g, int q) {
#pragma unroll
    for (int gg = 0; gg < UG; ++gg) {
#pragma unroll
        for (int j = 0; j < 4; ++j) bt.a[gg][j] = __ldcs(ap + (size_t)((grp + gg) * 4 + j) * 32);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const uint4* xr = reinterpret_cast<const uint4*>(xs + (mt * 8 + g) * lds + (rel + gg) * 64 + 16 * q);
            bt.b[gg][mt][0] = xr[0];
            bt.b[gg][mt][1] = xr[1];
        }
    }
}

template <int MT, int UG>
__device__ __forceinline__ void mma_sbatch(float (&d)[MT][4], const SBatch<MT, UG>& bt) {
#pragma unroll
    for (int gg = 0; gg < UG; ++gg)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const uint4& c = bt.b[gg][mt][j >> 1];
                mma16816(d[mt], bt.a[gg][j], (j & 1) ? c.z : c.x, (j & 1) ? c.w : c.y);
            }
}

// Grid: x = the S slices of k (one cluster), y = blocks of 16 * WPC rows. Warp w owns 16 rows.
template <int MT, int UG, int WPC>
__global__ void __launch_bounds__(WPC * 32) proj_xs(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
                                                    __nv_bfloat16* __restrict__ out, int M, int N, int K) {
    constexpr int R = 16 * WPC, T = MT * 8;
    extern __shared__ __align__(16) unsigned char smem[];
    cg::cluster_group cluster = cg::this_cluster();
    const int S = (int)cluster.num_blocks();
    const int rank = (int)cluster.block_rank();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, q = lane & 3;
    const int KG = K / 64;
    const int g0 = rank * KG / S, g1 = (rank + 1) * KG / S;
    const int KS = (g1 - g0) * 64, LDS = KS + 8;                // the block's columns; padded row length
    __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem);     // [T][LDS]
    float* part = reinterpret_cast<float*>(smem + (size_t)T * LDS * 2);   // [T][R]

    // 1) the block's slice of x into shared memory, once
    const int chunks = KS / 8;
    for (int i = threadIdx.x; i < T * chunks; i += WPC * 32) {
        const int r = i / chunks, c = i - r * chunks;
        __nv_bfloat16* dst = xs + r * LDS + c * 8;
        if (r < M) cp_async16(dst, x + (size_t)r * K + (size_t)g0 * 64 + c * 8);
        else *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
    }
    asm volatile("cp.async.commit_group;\n" ::);
    const int nb = blockIdx.y * WPC + warp;
    const uint4* ap = wp + (size_t)nb * KG * 4 * 32 + lane;
    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();

    // 2) this warp's 16 rows over the block's slice of k
    float d[MT][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) d[mt][0] = d[mt][1] = d[mt][2] = d[mt][3] = 0.0f;
    int grp = g0;
    const int nfull = (g1 - g0) / UG;
    SBatch<MT, UG> b0, b1;
    if (nfull > 0) load_sbatch(b0, ap, xs, LDS, grp, grp - g0, g, q);
    int i = 0;
    for (; i + 2 <= nfull; i += 2) {
        load_sbatch(b1, ap, xs, LDS, grp + UG, grp + UG - g0, g, q);
        mma_sbatch(d, b0);
        if (i + 2 < nfull) load_sbatch(b0, ap, xs, LDS, grp + 2 * UG, grp + 2 * UG - g0, g, q);
        mma_sbatch(d, b1);
        grp += 2 * UG;
    }
    if (i < nfull) { mma_sbatch(d, b0); grp += UG; }
    for (; grp < g1; ++grp) {
        SBatch<MT, 1> bs;
        load_sbatch(bs, ap, xs, LDS, grp, grp - g0, g, q);
        mma_sbatch(d, bs);
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int c = 0; c < 4; ++c)
            part[(mt * 8 + 2 * q + (c & 1)) * R + warp * 16 + g + ((c & 2) ? 8 : 0)] = d[mt][c];

    // 3) the cluster adds up through distributed shared memory
    cluster.sync();
    const int E = M * R, e0 = rank * E / S, e1 = (rank + 1) * E / S;
    for (int e = e0 + threadIdx.x; e < e1; e += WPC * 32) {
        float t = 0.0f;
        for (int r = 0; r < S; ++r) t += cluster.map_shared_rank(part, r)[e];
        out[(size_t)(e / R) * N + blockIdx.y * R + (e % R)] = __float2bfloat16(t);
    }
    cluster.sync();
}

template <int MT, int UG, int WPC>
void launch(int S, const uint4* wp, const __nv_bfloat16* x, __nv_bfloat16* out, int M, int N, int K) {
    constexpr int R = 16 * WPC, T = MT * 8;
    const int KS = ((K / 64) + S - 1) / S * 64;              // the widest slice
    const size_t smem = (size_t)T * (KS + 8) * 2 + (size_t)T * R * 4;
    TORCH_CHECK(smem <= 227 * 1024, "slice of x too large for shared memory");
    static int set_smem = 0;
    static bool wide = false;
    if ((int)smem > set_smem) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(proj_xs<MT, UG, WPC>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        set_smem = (int)smem;
    }
    if (S > 8 && !wide) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(proj_xs<MT, UG, WPC>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
        wide = true;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(S, N / R, 1);
    cfg.blockDim = dim3(WPC * 32);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = S;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, proj_xs<MT, UG, WPC>, wp, x, out, M, N, K));
}

template <int MT>
void pick(int S, int wpc, int ug, const uint4* wp, const __nv_bfloat16* x, __nv_bfloat16* out, int M, int N, int K) {
    const bool two = ug >= 2;
    if (wpc <= 4) two ? launch<MT, 2, 4>(S, wp, x, out, M, N, K) : launch<MT, 1, 4>(S, wp, x, out, M, N, K);
    else two ? launch<MT, 2, 8>(S, wp, x, out, M, N, K) : launch<MT, 1, 8>(S, wp, x, out, M, N, K);
}

torch::Tensor proj(torch::Tensor x, torch::Tensor wp, int64_t n, int64_t s, int64_t wpc, int64_t ug) {
    const int M = x.size(0), K = x.size(1), N = (int)n;
    TORCH_CHECK(M <= 32, "up to 32 tokens");
    auto out = torch::empty({M, N}, x.options());
    const auto* w = (const uint4*)wp.data_ptr();
    const auto* xp = (const __nv_bfloat16*)x.data_ptr();
    auto* op = (__nv_bfloat16*)out.data_ptr();
    if (M <= 8) pick<1>((int)s, (int)wpc, (int)ug, w, xp, op, M, N, K);
    else if (M <= 16) pick<2>((int)s, (int)wpc, (int)ug, w, xp, op, M, N, K);
    else pick<4>((int)s, (int)wpc, (int)ug, w, xp, op, M, N, K);
    return out;
}
"""

_ext = load_inline("okc_x_bf16_xs", CPP, cuda_sources=CUDA, functions=["proj"],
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
    return {name: pack(w) for name, w in weights.items() if w.dtype == torch.bfloat16}


def run(data, state, cfg):
    layer = data["config"]["layer"]
    if layer == "router":
        raise ValueError("this experiment runs the BF16 layers")
    return _ext.proj(data["x"], state[layer], data["config"]["n"], cfg["s"], cfg["wpc"], cfg["ug"])


def configs_for(m, layer):
    if layer == "router" or m not in (16, 32):
        return []
    return [{"path": "xs", "s": s, "wpc": w, "ug": u} for s in (2, 4, 8, 16) for w in (4, 8) for u in (1, 2)]


def kernel_fn(data, state):
    return run(data, state, {"s": 8, "wpc": 8, "ug": 1})

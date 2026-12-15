# okc: problem=muse_bf16_proj
"""Rung 6. Chapter 6: tensor cores, fed straight from HBM.

At 16 and 32 tokens the lanes cannot keep up with HBM any more (Chapter 1's roofline): each weight
needs 16 or 32 multiply-adds. So every 16 x 16 piece of W goes through mma.sync m16n8k16, against
8 tokens at a time. W plays the 16-row side and the tokens the 8-column side, so even one token
fills a whole instruction's worth of weights.

prepare() rearranges each weight, once and untimed, into the order mma.sync wants its A operand in
registers (Chapter 6, "where the numbers sit"): lane l's eight values of a 16 x 16 piece sit next to
each other, so one 16-byte load fills its four A registers, and a warp reads 512 neighbouring bytes
per piece. Same values, same precision. The router's FP32 weights become a BF16 hi + lo pair
(two mma.sync into the same FP32 sums), the split the rules allow.

The work is cut the stream-K way: all of a layer's 16 x 16 pieces are laid in one line, n-block
after n-block, and every warp on the GPU takes an equal stretch of that line. A warp keeps its sums
in registers while it stays inside one n-block and adds them into an FP32 buffer with atomicAdd
when it leaves."""

import os

import torch
from torch.utils.cpp_extension import load_inline

os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0")

CPP = "torch::Tensor proj(torch::Tensor x, torch::Tensor wp, int64_t n, int64_t planes);"

CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

constexpr int WPB = 8;            // warps per block
constexpr int BLOCKS_PER_SM = 2;

__device__ __forceinline__ void mma16816(float (&d)[4], const uint4& a, const uint32_t (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b[0]), "r"(b[1]));
}

// One k-step: P planes of A (weights) against MT tiles of 8 tokens.
template <int P, int MT>
__device__ __forceinline__ void step(float (&d)[MT][4], const uint4 (&a)[P], const __nv_bfloat16* __restrict__ x,
                                     int M, int K, int k, int g, int q) {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int m = mt * 8 + g;
        uint32_t b[2] = {0u, 0u};
        if (m < M) {
            const __nv_bfloat16* xr = x + (size_t)m * K + k + 2 * q;
            b[0] = *reinterpret_cast<const uint32_t*>(xr);
            b[1] = *reinterpret_cast<const uint32_t*>(xr + 8);
        }
#pragma unroll
        for (int p = 0; p < P; ++p) mma16816(d[mt], a[p], b);
    }
}

template <int P, int MT, int U>
__global__ void __launch_bounds__(WPB * 32) proj_tc(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
                                                    float* __restrict__ acc, int M, int N, int K) {
    const int lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3;
    const int KB = K / 16;
    const long long T = (long long)(N / 16) * KB;                    // k-steps in the whole layer
    const long long W = (long long)gridDim.x * WPB;
    const long long wid = (long long)blockIdx.x * WPB + (threadIdx.x >> 5);
    long long s = wid * T / W;
    const long long e = (wid + 1) * T / W;                           // this warp's stretch [s, e)
    while (s < e) {
        const int nb = (int)(s / KB);
        const int kb0 = (int)(s - (long long)nb * KB);
        const int kb1 = (int)min((long long)KB, kb0 + (e - s));
        const uint4* ap = wp + (size_t)nb * KB * P * 32 + lane;
        float d[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) d[mt][0] = d[mt][1] = d[mt][2] = d[mt][3] = 0.0f;
        int kb = kb0;
        for (; kb + U <= kb1; kb += U) {
            uint4 a[U][P];
#pragma unroll
            for (int u = 0; u < U; ++u)
#pragma unroll
                for (int p = 0; p < P; ++p) a[u][p] = ap[((size_t)(kb + u) * P + p) * 32];
#pragma unroll
            for (int u = 0; u < U; ++u) step<P, MT>(d, a[u], x, M, K, (kb + u) * 16, g, q);
        }
        for (; kb < kb1; ++kb) {
            uint4 a[P];
#pragma unroll
            for (int p = 0; p < P; ++p) a[p] = ap[((size_t)kb * P + p) * 32];
            step<P, MT>(d, a, x, M, K, kb * 16, g, q);
        }
        // d[mt]: rows n = nb*16 + g (+8), columns m = mt*8 + 2q (+1)
        const int n = nb * 16 + g;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int m = mt * 8 + 2 * q;
            if (m < M) {
                atomicAdd(&acc[(size_t)m * N + n], d[mt][0]);
                atomicAdd(&acc[(size_t)m * N + n + 8], d[mt][2]);
            }
            if (m + 1 < M) {
                atomicAdd(&acc[(size_t)(m + 1) * N + n], d[mt][1]);
                atomicAdd(&acc[(size_t)(m + 1) * N + n + 8], d[mt][3]);
            }
        }
        s += kb1 - kb0;
    }
}

template <int P, int MT>
void launch(const torch::Tensor& wp, const __nv_bfloat16* x, float* acc, int M, int N, int K) {
    constexpr int U = P == 1 ? 8 : 4;
    const int blocks = 132 * BLOCKS_PER_SM;
    proj_tc<P, MT, U><<<blocks, WPB * 32, 0, at::cuda::getCurrentCUDAStream()>>>(
        (const uint4*)wp.data_ptr(), x, acc, M, N, K);
}

template <int P>
void run(const torch::Tensor& x, const torch::Tensor& wp, torch::Tensor& acc, int M, int N, int K) {
    // 32 tokens per pass: MT = 1, 2 or 4 tiles of 8
    for (int m0 = 0; m0 < M; m0 += 32) {
        const int mm = std::min(32, M - m0);
        const __nv_bfloat16* xp = (const __nv_bfloat16*)x.data_ptr() + (size_t)m0 * K;
        float* ap = acc.data_ptr<float>() + (size_t)m0 * N;
        if (mm <= 8) launch<P, 1>(wp, xp, ap, mm, N, K);
        else if (mm <= 16) launch<P, 2>(wp, xp, ap, mm, N, K);
        else launch<P, 4>(wp, xp, ap, mm, N, K);
    }
}

torch::Tensor proj(torch::Tensor x, torch::Tensor wp, int64_t n, int64_t planes) {
    const int M = x.size(0), K = x.size(1), N = (int)n;
    auto acc = torch::zeros({M, N}, x.options().dtype(torch::kFloat32));
    if (planes == 2) {
        run<2>(x, wp, acc, M, N, K);
        return acc;
    }
    run<1>(x, wp, acc, M, N, K);
    return acc.to(torch::kBFloat16);
}
"""

_ext = load_inline("okc_r06_tensor", CPP, cuda_sources=CUDA, functions=["proj"],
                   extra_cuda_cflags=["-O3"], verbose=False)


def pack(w):
    """W [N, K] BF16 -> [N/16, K/16, 32, 8]: for every 16 x 16 piece, lane l's eight A-operand values
    of mma.sync m16n8k16 (rows g and g+8, columns 2q, 2q+1, 2q+8, 2q+9; g = l // 4, q = l % 4)."""
    n, k = w.shape
    t = w.reshape(n // 16, 16, k // 16, 16).permute(0, 2, 1, 3)
    lane = torch.arange(32, device=w.device)
    g, q = lane // 4, lane % 4
    rows = torch.stack([g, g, g + 8, g + 8, g, g, g + 8, g + 8], 1)
    cols = torch.stack([2 * q, 2 * q + 1, 2 * q, 2 * q + 1, 2 * q + 8, 2 * q + 9, 2 * q + 8, 2 * q + 9], 1)
    return t[:, :, rows, cols].contiguous()


def prepare(weights):
    state = {}
    for name, w in weights.items():
        if w.dtype == torch.float32:                 # the router: BF16 hi + lo, exact to about 2^-16
            hi = w.to(torch.bfloat16)
            lo = (w - hi.float()).to(torch.bfloat16)
            state[name] = (torch.stack([pack(hi), pack(lo)], 2).contiguous(), 2)
        else:
            state[name] = (pack(w), 1)
    return state


def kernel_fn(data, state):
    cfg = data["config"]
    wp, planes = state[cfg["layer"]]
    return _ext.proj(data["x"], wp, cfg["n"], planes)

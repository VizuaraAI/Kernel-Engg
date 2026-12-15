# okc: problem=muse_bf16_proj
"""Rung 5. Chapter 5's kernel 6: sixteen bytes at a time.

A thread now reads 8 neighbouring BF16 weights (4 FP32 for the router) with one 16-byte load, and
owns those 8 columns for up to 8 tokens: up to 64 sums in registers. A warp reads one 512-byte row of W^T
per step. To keep enough threads busy, the block's 8 warps take turns down the block's slice of k
(warp w takes rows w, w + 8, ...) and add their sums together in shared memory at the end.

From 9 tokens on, 8 columns x 16 tokens would be 128 sums a thread, which leaves registers for one
block per SM (Chapter 5's register limit). There the rung keeps rung 4's column: the first of
Chapter 5's kernel-7 trades, a patch size chosen by the shape."""

import os

import torch
from torch.utils.cpp_extension import load_inline

os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0")

CPP = "torch::Tensor proj(torch::Tensor x, torch::Tensor w, int64_t n);"

CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>

__device__ __forceinline__ float as_float(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float as_float(float v) { return v; }
__device__ __forceinline__ void put(__nv_bfloat16* p, float v) { *p = __float2bfloat16(v); }
__device__ __forceinline__ void put(float* p, float v) { *p = v; }


constexpr int KC_MAX = 512;
constexpr int WARPS = 8;

template <typename WT> struct Vec;
template <> struct Vec<__nv_bfloat16> {
    static constexpr int N = 8;
    __device__ static void load(const __nv_bfloat16* p, float* w) {
        const uint4 v = *reinterpret_cast<const uint4*>(p);
        const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
        for (int i = 0; i < 4; ++i) { float2 f = __bfloat1622float2(h[i]); w[2 * i] = f.x; w[2 * i + 1] = f.y; }
    }
};
template <> struct Vec<float> {
    static constexpr int N = 4;
    __device__ static void load(const float* p, float* w) {
        const float4 v = *reinterpret_cast<const float4*>(p);
        w[0] = v.x; w[1] = v.y; w[2] = v.z; w[3] = v.w;
    }
};

template <typename WT, int TM>
__global__ void __launch_bounds__(256) proj_vec16(const __nv_bfloat16* __restrict__ x, const WT* __restrict__ wt,
                                                  float* __restrict__ acc, int M, int N, int K, int ldw, int kchunk) {
    constexpr int V = Vec<WT>::N;
    constexpr int BN = 32 * V;                    // columns a block covers: one 512-byte row of W^T
    __shared__ float xs[TM][KC_MAX];
    __shared__ float red[WARPS][BN];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int m0 = blockIdx.x * TM;
    const int n0 = blockIdx.y * BN + lane * V;    // this thread's first column
    const int k0 = blockIdx.z * kchunk, kc = min(K, k0 + kchunk) - k0;
    for (int i = threadIdx.x; i < TM * kc; i += blockDim.x) {
        int t = i / kc, k = i - t * kc;
        xs[t][k] = (m0 + t < M) ? as_float(x[(size_t)(m0 + t) * K + k0 + k]) : 0.0f;
    }
    __syncthreads();
    float sum[TM][V];
#pragma unroll
    for (int t = 0; t < TM; ++t)
#pragma unroll
        for (int v = 0; v < V; ++v) sum[t][v] = 0.0f;
    if (n0 < N) {
#pragma unroll 2
        for (int k = warp; k < kc; k += WARPS) {
            float w[V];
            Vec<WT>::load(wt + (size_t)(k0 + k) * ldw + n0, w);   // 16 bytes, 8 (or 4) columns
#pragma unroll
            for (int t = 0; t < TM; ++t) {
                const float xv = xs[t][k];
#pragma unroll
                for (int v = 0; v < V; ++v) sum[t][v] += xv * w[v];
            }
        }
    }
    // add the 8 warps' sums, one token at a time, through shared memory
#pragma unroll
    for (int t = 0; t < TM; ++t) {
#pragma unroll
        for (int v = 0; v < V; ++v) red[warp][lane * V + v] = sum[t][v];
        __syncthreads();
        for (int c = threadIdx.x; c < BN; c += blockDim.x) {
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < WARPS; ++w) s += red[w][c];
            const int n = blockIdx.y * BN + c;
            if (n < N && m0 + t < M) atomicAdd(&acc[(size_t)(m0 + t) * N + n], s);
        }
        __syncthreads();
    }
}

template <typename WT, int TM>
__global__ void proj_column(const __nv_bfloat16* __restrict__ x, const WT* __restrict__ wt,
                            float* __restrict__ acc, int M, int N, int K, int ldw, int kchunk) {
    __shared__ float xs[TM][KC_MAX];
    const int m0 = blockIdx.x * TM;               // m-tiles run side by side, so W is read from HBM once
    const int n = blockIdx.y * blockDim.x + threadIdx.x;
    const int k0 = blockIdx.z * kchunk, kc = min(K, k0 + kchunk) - k0;
    for (int i = threadIdx.x; i < TM * kc; i += blockDim.x) {
        int t = i / kc, k = i - t * kc;
        xs[t][k] = (m0 + t < M) ? as_float(x[(size_t)(m0 + t) * K + k0 + k]) : 0.0f;
    }
    __syncthreads();
    if (n >= N) return;
    float sum[TM];
#pragma unroll
    for (int t = 0; t < TM; ++t) sum[t] = 0.0f;
#pragma unroll 4
    for (int k = 0; k < kc; ++k) {
        const float w = as_float(wt[(size_t)(k0 + k) * ldw + n]);   // read once ...
#pragma unroll
        for (int t = 0; t < TM; ++t) sum[t] += xs[t][k] * w;         // ... used TM times
    }
#pragma unroll
    for (int t = 0; t < TM; ++t)
        if (m0 + t < M) atomicAdd(&acc[(size_t)(m0 + t) * N + n], sum[t]);
}

template <typename WT, int TM>
void launch_column(const torch::Tensor& x, const torch::Tensor& wt, torch::Tensor& acc, int M, int N, int K) {
    const int ldw = wt.size(1);
    const int blocks_n = (N + 255) / 256, tiles_m = (M + TM - 1) / TM, base = blocks_n * tiles_m;
    int splits = std::max((K + KC_MAX - 1) / KC_MAX, std::min(K / 64, (132 * 8 + base - 1) / base));
    const int kchunk = (K + splits - 1) / splits;
    splits = (K + kchunk - 1) / kchunk;
    dim3 grid(tiles_m, blocks_n, splits);
    proj_column<WT, TM><<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        (const __nv_bfloat16*)x.data_ptr(), (const WT*)wt.data_ptr(), acc.data_ptr<float>(), M, N, K, ldw, kchunk);
}

template <typename WT, int TM>
void launch(const torch::Tensor& x, const torch::Tensor& wt, torch::Tensor& acc, int M, int N, int K) {
    constexpr int BN = 32 * Vec<WT>::N;
    const int ldw = wt.size(1);
    const int blocks_n = (N + BN - 1) / BN, tiles_m = (M + TM - 1) / TM, base = blocks_n * tiles_m;
    int splits = std::max((K + KC_MAX - 1) / KC_MAX, std::min(K / 64, (132 * 4 + base - 1) / base));
    const int kchunk = (K + splits - 1) / splits;
    splits = (K + kchunk - 1) / kchunk;
    dim3 grid(tiles_m, blocks_n, splits);
    proj_vec16<WT, TM><<<grid, 32 * WARPS, 0, at::cuda::getCurrentCUDAStream()>>>(
        (const __nv_bfloat16*)x.data_ptr(), (const WT*)wt.data_ptr(), acc.data_ptr<float>(), M, N, K, ldw, kchunk);
}

template <typename WT>
void dispatch(const torch::Tensor& x, const torch::Tensor& wt, torch::Tensor& acc, int M, int N, int K) {
    if (M == 1) launch<WT, 1>(x, wt, acc, M, N, K);
    else if (M <= 2) launch<WT, 2>(x, wt, acc, M, N, K);
    else if (M <= 4) launch<WT, 4>(x, wt, acc, M, N, K);
    else if (M <= 8) launch<WT, 8>(x, wt, acc, M, N, K);
    else launch_column<WT, 16>(x, wt, acc, M, N, K);   // 8 x 16 = 128 sums a thread would leave one block per SM
}

torch::Tensor proj(torch::Tensor x, torch::Tensor wt, int64_t n) {
    const int M = x.size(0), K = x.size(1), N = (int)n;
    auto acc = torch::zeros({M, N}, x.options().dtype(torch::kFloat32));
    if (wt.scalar_type() == torch::kFloat32) {
        dispatch<float>(x, wt, acc, M, N, K);
        return acc;
    }
    dispatch<__nv_bfloat16>(x, wt, acc, M, N, K);
    return acc.to(torch::kBFloat16);
}
"""

_ext = load_inline("okc_r05_vec16b", CPP, cuda_sources=CUDA, functions=["proj"],
                   extra_cuda_cflags=["-O3"], verbose=False)


def prepare(weights):
    return {name: w.t().contiguous() for name, w in weights.items()}


def kernel_fn(data, state):
    cfg = data["config"]
    return _ext.proj(data["x"], state[cfg["layer"]], cfg["n"])

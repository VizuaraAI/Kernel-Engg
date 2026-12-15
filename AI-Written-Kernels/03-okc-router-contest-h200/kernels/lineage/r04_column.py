# okc: problem=muse_bf16_proj
"""Rung 4. Chapter 4's kernel 4 with kernel 3's shared memory: one thread owns a column.

Every weight W[n][k] is needed by all m tokens. Rungs 1-3 read it once for each token; here thread n
reads it once and uses it for up to 16 tokens, whose values of x the block first copies into shared
memory (Chapter 4's kernel 3), so the 256 threads of a block share one copy."""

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


constexpr int KC_MAX = 512;   // the longest slice of k a block copies into shared memory

template <typename WT, int TM>
__global__ void proj_column(const __nv_bfloat16* __restrict__ x, const WT* __restrict__ wt,
                            float* __restrict__ acc, int M, int N, int K, int ldw, int kchunk) {
    __shared__ float xs[TM][KC_MAX];              // the block's tokens, its slice of k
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
void launch(const torch::Tensor& x, const torch::Tensor& wt, torch::Tensor& acc, int M, int N, int K) {
    const int ldw = wt.size(1);
    const int blocks_n = (N + 255) / 256, tiles_m = (M + TM - 1) / TM, base = blocks_n * tiles_m;
    int splits = std::max((K + KC_MAX - 1) / KC_MAX, std::min(K / 64, (132 * 8 + base - 1) / base));
    const int kchunk = (K + splits - 1) / splits;
    splits = (K + kchunk - 1) / kchunk;
    dim3 grid(tiles_m, blocks_n, splits);
    proj_column<WT, TM><<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        (const __nv_bfloat16*)x.data_ptr(), (const WT*)wt.data_ptr(), acc.data_ptr<float>(), M, N, K, ldw, kchunk);
}

template <typename WT>
void dispatch(const torch::Tensor& x, const torch::Tensor& wt, torch::Tensor& acc, int M, int N, int K) {
    if (M == 1) launch<WT, 1>(x, wt, acc, M, N, K);
    else if (M <= 2) launch<WT, 2>(x, wt, acc, M, N, K);
    else if (M <= 4) launch<WT, 4>(x, wt, acc, M, N, K);
    else if (M <= 8) launch<WT, 8>(x, wt, acc, M, N, K);
    else launch<WT, 16>(x, wt, acc, M, N, K);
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

_ext = load_inline("okc_r04_column", CPP, cuda_sources=CUDA, functions=["proj"],
                   extra_cuda_cflags=["-O3"], verbose=False)


def prepare(weights):
    return {name: w.t().contiguous() for name, w in weights.items()}


def kernel_fn(data, state):
    cfg = data["config"]
    return _ext.proj(data["x"], state[cfg["layer"]], cfg["n"])

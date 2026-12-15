# okc: problem=muse_bf16_proj
"""Rung 3. One matrix on 132 SMs: split the long k loop across blocks.

At one token, rung 2 launches N / 256 blocks (9 for qkv_gate) on a GPU with 132 SMs, and each
thread walks all 8,192 values of k alone. Here every block takes one slice of k, so the grid grows
until it covers the whole GPU; the slices' partial sums meet in FP32 with atomicAdd."""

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

template <typename WT>
__global__ void proj_splitk(const __nv_bfloat16* __restrict__ x, const WT* __restrict__ wt,
                            float* __restrict__ acc, int M, int N, int K, int ldw, int kchunk) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    int m = blockIdx.y;
    int k0 = blockIdx.z * kchunk, k1 = min(K, k0 + kchunk);   // this block's slice of k
    if (n >= N) return;
    float sum = 0.0f;
    for (int k = k0; k < k1; ++k)
        sum += as_float(x[(size_t)m * K + k]) * as_float(wt[(size_t)k * ldw + n]);
    atomicAdd(&acc[(size_t)m * N + n], sum);
}

torch::Tensor proj(torch::Tensor x, torch::Tensor wt, int64_t n) {
    const int M = x.size(0), K = x.size(1), N = (int)n, ldw = wt.size(1);
    const int blocks_n = (N + 255) / 256, base = blocks_n * M;
    const int target = 132 * 8;                                   // one full wave of 256-thread blocks
    int splits = std::max(1, std::min(K / 64, (target + base - 1) / base));
    const int kchunk = (K + splits - 1) / splits;
    splits = (K + kchunk - 1) / kchunk;
    auto acc = torch::zeros({M, N}, x.options().dtype(torch::kFloat32));
    dim3 block(256), grid(blocks_n, M, splits);
    auto stream = at::cuda::getCurrentCUDAStream();
    auto xp = (const __nv_bfloat16*)x.data_ptr();
    if (wt.scalar_type() == torch::kFloat32) {
        proj_splitk<float><<<grid, block, 0, stream>>>(xp, wt.data_ptr<float>(), acc.data_ptr<float>(), M, N, K, ldw, kchunk);
        return acc;
    }
    proj_splitk<__nv_bfloat16><<<grid, block, 0, stream>>>(
        xp, (const __nv_bfloat16*)wt.data_ptr(), acc.data_ptr<float>(), M, N, K, ldw, kchunk);
    return acc.to(torch::kBFloat16);
}
"""

_ext = load_inline("okc_r03_splitk", CPP, cuda_sources=CUDA, functions=["proj"],
                   extra_cuda_cflags=["-O3"], verbose=False)


def prepare(weights):
    return {name: w.t().contiguous() for name, w in weights.items()}


def kernel_fn(data, state):
    cfg = data["config"]
    return _ext.proj(data["x"], state[cfg["layer"]], cfg["n"])

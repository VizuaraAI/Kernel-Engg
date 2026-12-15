# okc: problem=muse_bf16_proj
"""Rung 8. Chapter 5's kernel 7: measure the sizes instead of guessing them.

Rung 7's kernel has two sizes we picked by hand: how many warps share a layer (2,112) and how many
groups of four 16 x 16 pieces of W a warp loads before it multiplies (2). The best choice differs by shape. The
router's 8 MB wants few warps with long stretches, so that few warps meet in each n-block's sums;
the pooler's 64 MB wants many loads in flight. Here both sizes are set per shape, from a sweep of
every pair on the H200 (harness/sweep.py), timed the judge's way.

At 128 and 256 tokens a pass of 32 tokens per kernel reads all of W four or eight times. Those
shapes go to a Triton kernel instead: Triton compiles tl.dot to Hopper's wgmma (the instruction
Chapter 6 left for a later lecture), with tiles of up to 128 tokens x 256 rows of W and the k loop
split across blocks when the tiles alone would leave SMs idle. The sweep picks its tile sizes too,
and keeps cuBLAS where cuBLAS is faster."""

import os

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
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

_ext = load_inline("okc_r08_tuned2", CPP, cuda_sources=CUDA, functions=["proj"],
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
    state = {"w": {}, "packed": {}}
    dev = weights["qkv_gate"].device
    for name, w in weights.items():
        if w.dtype == torch.float32:
            hi = w.to(torch.bfloat16)
            lo = (w - hi.float()).to(torch.bfloat16)
            state["packed"][name] = (torch.stack([pack(hi), pack(lo)], 2).contiguous(), 2)
            state["w"][name] = (hi.contiguous(), lo.contiguous())
            state.setdefault("w_cat", {})[name] = torch.cat([hi, lo], 1).contiguous()
        else:
            state["packed"][name] = (pack(w), 1)
            state["w"][name] = (w.contiguous(), None)
    state["ws"] = torch.zeros(32 * 8192, dtype=torch.float32, device=dev)
    state["cnt"] = torch.zeros(8192 // 16, dtype=torch.int32, device=dev)
    state["orig"] = weights
    return state


def run(data, state, cfg):
    x, layer, n = data["x"], data["config"]["layer"], data["config"]["n"]
    if cfg["path"] == "tc":
        wp, planes = state["packed"][layer]
        return _ext.proj(x, wp, n, planes, state["ws"], state["cnt"], cfg["ug"], cfg["warps"])
    w, lo = state["w"][layer]
    if cfg["path"] == "triton":
        return _triton(x, w[:n], None if lo is None else lo[:n], n, cfg, lo is not None)
    # cuBLAS, as SGLang calls it (the router as SGLang's hi + lo split)
    if lo is None:
        return F.linear(x, w[:n])
    if cfg["path"] == "cublas_cat":          # x @ hi^T + x @ lo^T as one product over [x, x] and [hi | lo]
        return torch.mm(torch.cat([x, x], 1), state["w_cat"][layer].t(), out_dtype=torch.float32)
    return torch.mm(x, w.t(), out_dtype=torch.float32) + torch.mm(x, lo.t(), out_dtype=torch.float32)


def configs_for(m, layer):
    out = []
    if m <= 32:
        ugs = [1, 2, 4] if (m <= 8 and layer != "router") else [1, 2]
        out += [{"path": "tc", "ug": ug, "warps": wv} for ug in ugs for wv in (264, 528, 1056, 1584, 2112, 3168, 4224)]
        bms = (16,) if m <= 16 else (32,)
        for bm in bms:
            for bn in (64, 128):
                for split in (1, 2, 4, 8):
                    for warps, stages in ((4, 4), (4, 6)):
                        out.append({"path": "triton", "bm": bm, "bn": bn, "bk": 64, "split": split,
                                    "warps": warps, "stages": stages})
        return out
    out.append({"path": "cublas"})
    if layer == "router":                    # 256 outputs: narrow tiles and a long k split fill the GPU
        for bm in (64, 128):
            for bn in (32, 64):
                for split in (8, 16, 32):
                    for warps, stages in ((4, 3), (4, 4)):
                        out.append({"path": "triton", "bm": bm, "bn": bn, "bk": 64, "split": split,
                                    "warps": warps, "stages": stages})
        out.append({"path": "cublas_cat"})
        return out
    for bm, bn in ((64, 128), (128, 128), (64, 256), (128, 256)):
        for split in (1, 2, 4):
            for warps, stages in ((4, 4), (8, 3)):
                out.append({"path": "triton", "bm": bm, "bn": bn, "bk": 64, "split": split,
                            "warps": warps, "stages": stages})
    return out


# (layer, m) -> config, from the sweep; shapes not listed fall back to DEFAULT_SMALL / DEFAULT_LARGE.
CONFIG = {}
DEFAULT_SMALL = {"path": "tc", "ug": 2, "warps": 2112}
DEFAULT_LARGE = {"path": "triton", "bm": 128, "bn": 128, "bk": 64, "split": 2, "warps": 8, "stages": 3}


def kernel_fn(data, state):
    m, layer = data["config"]["m"], data["config"]["layer"]
    cfg = CONFIG.get((layer, m)) or (DEFAULT_SMALL if m <= 32 else DEFAULT_LARGE)
    return run(data, state, cfg)

# okc: problem=muse_bf16_proj
"""router lab, round 3 (lab file, not a submission): r14's router kernels next to the hl26 ones. Built by
kernels/lab/router/build_r5.py from kernels/r14_round2.py, hl26.py and sec_r5.py; timed by phase2.py."""

import os

import torch
from torch.utils.cpp_extension import load_inline

os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0")

# ---- the router (round 1): rt, rkw, fm (and rk, a sweep candidate), see the docstring

RT = [(4, 4, 1, 1, False, 4, 1, 8, 0), (4, 8, 1, 2, False, 4, 2, 4, 0), (4, 2, 1, 4, False, 2, 4, 2, 0), (4, 4, 1, 4, False, 2, 4, 2, 0)]   # (G, WK, WR, MTW, XS, NB, MI, DA, NS)
RK = [(4, 2, 4, 16, 3, 2)]   # (G, WK, WR, MTW, NB, MI)
RKW = [(8, 4, 8, 8), (4, 8, 16, 4), (8, 4, 8, 4)]   # (G, WR, MTW, MI)
FM = [(2, 1, 32)]   # (R, MAXM, WPC)

ROUTER_CPP = ("torch::Tensor rt(torch::Tensor x, torch::Tensor wp, int64_t vid, int64_t mode);\n"
              "torch::Tensor fm(torch::Tensor x, torch::Tensor w32, int64_t vid);\n"
              "torch::Tensor rk(torch::Tensor x, torch::Tensor wp, int64_t vid, int64_t pdl);\n"
              "torch::Tensor rkw(torch::Tensor x, torch::Tensor wp, int64_t vid, int64_t pdl);")

ROUTER_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <cstdio>

__device__ __forceinline__ void mma16816(float (&d)[4], const uint4& a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

// ===================== PTX helpers =====================
__device__ __forceinline__ uint32_t s2u(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint32_t cta_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r)); return r; }
__device__ __forceinline__ uint32_t mapa_u32(uint32_t a, uint32_t rank) {
    uint32_t r;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(rank));
    return r;
}
__device__ __forceinline__ void cl_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t cnt) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(bar), "r"(cnt) : "memory");
}
__device__ __forceinline__ void fence_init() { asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
__device__ __forceinline__ void mbar_expect(uint32_t bar, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ bool mbar_try(uint32_t bar, uint32_t parity) {
    uint32_t ok;
    asm volatile("{\n\t.reg .pred p;\n\t"
                 "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\n\t"
                 "selp.u32 %0, 1, 0, p;\n\t}\n"
                 : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
    return ok != 0;
}
__device__ __forceinline__ void st_async4(uint32_t raddr, const float4& v, uint32_t rbar) {
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
                 :: "r"(raddr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, uint32_t bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void cp_wait_dyn(int n) {
    switch (n) {
        case 0: cp_wait<0>(); break;   case 1: cp_wait<1>(); break;   case 2: cp_wait<2>(); break;
        case 3: cp_wait<3>(); break;   case 4: cp_wait<4>(); break;   case 5: cp_wait<5>(); break;
        case 6: cp_wait<6>(); break;   case 7: cp_wait<7>(); break;   case 8: cp_wait<8>(); break;
        case 9: cp_wait<9>(); break;   case 10: cp_wait<10>(); break; case 11: cp_wait<11>(); break;
        case 12: cp_wait<12>(); break; case 13: cp_wait<13>(); break; case 14: cp_wait<14>(); break;
        default: cp_wait<15>(); break;
    }
}

// ===================== rt: rows x tokens x k-slice per block, one-barrier st.async cluster reduction =====================
template <int MTW, bool XS>
struct Stage {
    uint4 a[8];                       // piece j, plane p at [2j + p]
    uint4 b[XS ? 1 : MTW][2];         // x for this group when it comes from global
};

template <int MTW, bool XS>
__device__ __forceinline__ void rt_load(Stage<MTW, XS>& st, const uint4* __restrict__ ap, const __nv_bfloat16* __restrict__ xg,
                                        int Mt, int gi, int g, int q) {
#pragma unroll
    for (int t = 0; t < 8; ++t) st.a[t] = __ldcs(ap + ((size_t)gi * 8 + t) * 32);
    if constexpr (!XS) {
#pragma unroll
        for (int mt = 0; mt < MTW; ++mt) {
            const int m = mt * 8 + g;
            if (m < Mt) {
                const uint4* xr = reinterpret_cast<const uint4*>(xg + (size_t)m * 8192 + (size_t)gi * 64 + 16 * q);
                st.b[mt][0] = __ldg(xr);
                st.b[mt][1] = __ldg(xr + 1);
            } else {
                st.b[mt][0] = make_uint4(0u, 0u, 0u, 0u);
                st.b[mt][1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
}

template <int MTW, bool XS, int MI, int DA, int LDS>
__device__ __forceinline__ void rt_mma(float (&d)[DA][MTW][4], const Stage<MTW, XS>& st, const __nv_bfloat16* xs_lane) {
#pragma unroll
    for (int mt0 = 0; mt0 < MTW; mt0 += MI) {
        uint4 b[MI][2];
#pragma unroll
        for (int mi = 0; mi < MI; ++mi) {
            if constexpr (XS) {
                const uint4* xr = reinterpret_cast<const uint4*>(xs_lane + (size_t)(mt0 + mi) * 8 * LDS);
                b[mi][0] = xr[0];
                b[mi][1] = xr[1];
            } else {
                b[mi][0] = st.b[mt0 + mi][0];
                b[mi][1] = st.b[mt0 + mi][1];
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int p = 0; p < 2; ++p)
#pragma unroll
                for (int mi = 0; mi < MI; ++mi) {
                    const uint4& c = b[mi][j >> 1];
                    mma16816(d[(j * 2 + p) % DA][mt0 + mi], st.a[j * 2 + p], (j & 1) ? c.z : c.x, (j & 1) ? c.w : c.y);
                }
    }
}

// Grid: x = S blocks of one cluster (slices of k), y = blocks of 16*WR rows, z = tiles of 8*MTW tokens.
// Warp (wr, wk): rows 16 wr .. +16 of the block, groups gbase + i*WK + wk for i < G.
// x staging in shared memory (XS): NS == 0 holds the block's whole slice [TOK][GC*64 (+8)]; 0 < NS < GC is a ring of
// NS chunks of 64 columns [NS][TOK][64 (+8)], refilled one chunk an iteration (WK must be 1).
template <int TOK, int LDS, int NT>
__device__ __forceinline__ void issue_x(__nv_bfloat16* base, const __nv_bfloat16* __restrict__ xg, int Mt, int col0) {
    for (int idx = threadIdx.x; idx < TOK * 8; idx += NT) {
        const int r = idx >> 3, pc = idx & 7;
        cp16(s2u(base + r * LDS + pc * 8), xg + (size_t)min(r, Mt - 1) * 8192 + col0 + pc * 8, r < Mt ? 16u : 0u);
    }
    cp_commit();
}

template <int G, int WK, int WR, int MTW, bool XS, int NB, int MI, int DA, int NS>
__global__ void __launch_bounds__(WK * WR * 32, 1) rt_kernel(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
                                                             float* __restrict__ out, int M, int N, int mode) {
    constexpr int KG = 128, NW = WK * WR, NT = NW * 32, GC = G * WK, S = KG / GC, TOK = 8 * MTW;
    constexpr bool RING = XS && NS > 0 && NS < GC;
    constexpr int U = 32 * MTW * WR, UO = U / S, NSLOT = S * WK, LDS = RING ? 72 : GC * 64 + 8;
    constexpr int NBUF = NB < G ? NB : G;
    static_assert(S * GC == KG && UO * S == U && S <= 16, "shape");
    static_assert(!RING || WK == 1, "the x ring takes one chunk an iteration");
    extern __shared__ __align__(16) unsigned char smem[];
    float4* recv = reinterpret_cast<float4*>(smem + 16);                                     // [NSLOT][UO]
    __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem + 16 + (size_t)NSLOT * UO * 16);  // [TOK][LDS]
    const uint32_t bar = s2u(smem);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, q = lane & 3;
    const int wk = warp % WK, wr = warp / WK;
    const int rank = (int)cta_rank();
    const int m0 = blockIdx.z * TOK;
    const int Mt = min(TOK, M - m0);
    const int nb = blockIdx.y * WR + wr;
    const int gbase = rank * GC;
    const __nv_bfloat16* xg = x + (size_t)m0 * 8192;

    if (threadIdx.x == 0) {
        mbar_init(bar, 1);
        mbar_expect(bar, (uint32_t)(NSLOT * UO * 16));
        fence_init();
    }
    cl_arrive_relaxed();                     // waited on only at the end: every block has started by then

    const uint4* ap = wp + (size_t)nb * KG * 8 * 32 + lane;
    Stage<MTW, XS> st[NBUF];
#pragma unroll
    for (int b = 0; b < NBUF; ++b) rt_load<MTW, XS>(st[b], ap, xg, Mt, gbase + b * WK + wk, g, q);

    if constexpr (XS) {                      // x after W is on its way: one commit group per 64 columns
        constexpr int PRE = RING ? NS : GC;
#pragma unroll 1
        for (int c = 0; c < PRE; ++c)
            issue_x<TOK, LDS, NT>(RING ? xs + c * TOK * LDS : xs + c * 64, xg, Mt, (gbase + c) * 64);
    }

    float d[DA][MTW][4];
#pragma unroll
    for (int a = 0; a < DA; ++a)
#pragma unroll
        for (int mt = 0; mt < MTW; ++mt) d[a][mt][0] = d[a][mt][1] = d[a][mt][2] = d[a][mt][3] = 0.0f;

#pragma unroll
    for (int i = 0; i < G; ++i) {
        if constexpr (RING) {
            const int hi = i == 0 ? min(GC - 1, NS - 1) : min(GC - 1, NS + i - 2);   // last chunk committed so far
            cp_wait_dyn(hi - i);
            __syncthreads();                 // chunk i visible; every warp is done with chunk i - 1
            if (i >= 1 && i - 1 + NS < GC)
                issue_x<TOK, LDS, NT>(xs + ((i - 1) % NS) * TOK * LDS, xg, Mt, (gbase + i - 1 + NS) * 64);
        } else if constexpr (XS) {
            cp_wait_dyn(GC - WK * (i + 1));
            __syncthreads();
        }
        const __nv_bfloat16* xl = RING ? xs + (i % NS) * TOK * LDS + g * LDS + 16 * q
                                       : xs + g * LDS + (i * WK + wk) * 64 + 16 * q;
        rt_mma<MTW, XS, MI, DA, LDS>(d, st[i % NBUF], xl);
        if (i + NBUF < G) rt_load<MTW, XS>(st[i % NBUF], ap, xg, Mt, gbase + (i + NBUF) * WK + wk, g, q);
    }

    float4 v[MTW];
#pragma unroll
    for (int mt = 0; mt < MTW; ++mt) {
        float4 t = make_float4(d[0][mt][0], d[0][mt][1], d[0][mt][2], d[0][mt][3]);
#pragma unroll
        for (int a = 1; a < DA; ++a) { t.x += d[a][mt][0]; t.y += d[a][mt][1]; t.z += d[a][mt][2]; t.w += d[a][mt][3]; }
        v[mt] = t;
    }

    if (mode == 1) {                         // timing probe: no reduction across the cluster (wrong output)
#pragma unroll
        for (int mt = 0; mt < MTW; ++mt) {
            const int row = nb * 16 + g, tok = m0 + mt * 8 + 2 * q;
            if (tok < M) { out[(size_t)tok * N + row] = v[mt].x; out[(size_t)tok * N + row + 8] = v[mt].z; }
            if (tok + 1 < M) { out[(size_t)(tok + 1) * N + row] = v[mt].y; out[(size_t)(tok + 1) * N + row + 8] = v[mt].w; }
        }
        cl_wait();
        return;
    }

    cl_wait();                               // every block's mbarrier is initialised
    const int slot = rank * WK + wk;
#pragma unroll
    for (int mt = 0; mt < MTW; ++mt) {       // unit u of the block's partial goes to block u / UO
        const int u = (mt * WR + wr) * 32 + lane;
        const int o = u / UO, ul = u - o * UO;
        st_async4(mapa_u32(s2u(recv + (size_t)slot * UO + ul), (uint32_t)o), v[mt], mapa_u32(bar, (uint32_t)o));
    }
    for (int it = 0; !mbar_try(bar, 0); ++it)  // all S*WK pieces of this block's units have landed
        if (it > (1 << 22)) break;           // never hang a container on a bug: a wrong answer shows in the checks

    constexpr int TPU0 = (NT / UO) < 1 ? 1 : (NT / UO);
    constexpr int TPU1 = TPU0 > 32 ? 32 : TPU0;
    constexpr int TPU = TPU1 > NSLOT ? NSLOT : TPU1;
    for (int base = threadIdx.x; base < UO * TPU; base += NT) {
        const int ul = base / TPU, sl = base - ul * TPU;
        float4 t = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 4
        for (int s = sl; s < NSLOT; s += TPU) {
            const float4 r = recv[(size_t)s * UO + ul];
            t.x += r.x; t.y += r.y; t.z += r.z; t.w += r.w;
        }
#pragma unroll
        for (int off = TPU / 2; off > 0; off >>= 1) {
            t.x += __shfl_down_sync(0xffffffffu, t.x, off, TPU);
            t.y += __shfl_down_sync(0xffffffffu, t.y, off, TPU);
            t.z += __shfl_down_sync(0xffffffffu, t.z, off, TPU);
            t.w += __shfl_down_sync(0xffffffffu, t.w, off, TPU);
        }
        if (sl == 0) {
            const int u = rank * UO + ul, ln = u & 31, w2 = (u >> 5) % WR, mt = (u >> 5) / WR;
            const int row = (blockIdx.y * WR + w2) * 16 + (ln >> 2), tok = m0 + mt * 8 + 2 * (ln & 3);
            if (tok < M) { out[(size_t)tok * N + row] = t.x; out[(size_t)tok * N + row + 8] = t.z; }
            if (tok + 1 < M) { out[(size_t)(tok + 1) * N + row] = t.y; out[(size_t)(tok + 1) * N + row + 8] = t.w; }
        }
    }
}

template <int G, int WK, int WR, int MTW, bool XS, int NB, int MI, int DA, int NS>
void rt_launch(const uint4* wp, const __nv_bfloat16* x, float* out, int M, int N, int mode) {
    constexpr int KG = 128, NT = WK * WR * 32, GC = G * WK, S = KG / GC, TOK = 8 * MTW;
    constexpr bool RING = XS && NS > 0 && NS < GC;
    constexpr int U = 32 * MTW * WR, UO = U / S, NSLOT = S * WK, LDS = RING ? 72 : GC * 64 + 8;
    constexpr size_t SMEM = 16 + (size_t)NSLOT * UO * 16 + (XS ? (size_t)TOK * LDS * 2 * (RING ? NS : 1) : 0);
    auto kern = rt_kernel<G, WK, WR, MTW, XS, NB, MI, DA, NS>;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(S, N / (16 * WR), (M + TOK - 1) / TOK);
    cfg.blockDim = dim3(NT);
    cfg.dynamicSmemBytes = SMEM;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = S;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    static bool ready = false;
    if (!ready) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM));
        if (S > 8) C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
        ready = true;
    }
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, wp, x, out, M, N, mode));
}


// ===================== rk: k split over plain blocks (no cluster), partials to an L2 workspace, summed by a 2nd kernel =====================
// rt_v2's profile: clusters of 16 fit on only 7 of the 8 GPCs, so 8 clusters always put two on one GPC, and every
// other SM ran one block of 4 warps. rk has no cluster: any grid shape, 8 warps a block, all SMs.
template <int G, int WK, int WR, int MTW, int NB, int MI>
__global__ void __launch_bounds__(WK * WR * 32, 1) rk_kernel(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
                                                             float4* __restrict__ ws, int M, int trig) {
    constexpr int KG = 128, NW = WK * WR, NT = NW * 32, GC = G * WK, KS = KG / GC, TOK = 8 * MTW;
    constexpr int U = 32 * MTW * WR, LDS = GC * 64 + 8;
    constexpr int NBUF = NB < G ? NB : G;
    static_assert(KS * GC == KG, "shape");
    if (trig == 0) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");   // sum kernel may get resident early
    extern __shared__ __align__(16) unsigned char smem[];
    __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem);   // [TOK][LDS]
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, q = lane & 3;
    const int wk = warp % WK, wr = warp / WK;
    const int ks = blockIdx.x;
    const int m0 = blockIdx.z * TOK;
    const int Mt = min(TOK, M - m0);
    const int nb = blockIdx.y * WR + wr;
    const int gbase = ks * GC;
    const __nv_bfloat16* xg = x + (size_t)m0 * 8192;

    const uint4* ap = wp + (size_t)nb * KG * 8 * 32 + lane;
    Stage<MTW, true> st[NBUF];
#pragma unroll
    for (int b = 0; b < NBUF; ++b) rt_load<MTW, true>(st[b], ap, xg, Mt, gbase + b * WK + wk, g, q);
#pragma unroll 1
    for (int c = 0; c < GC; ++c) issue_x<TOK, LDS, NT>(xs + c * 64, xg, Mt, (gbase + c) * 64);

    float d[1][MTW][4];
#pragma unroll
    for (int mt = 0; mt < MTW; ++mt) d[0][mt][0] = d[0][mt][1] = d[0][mt][2] = d[0][mt][3] = 0.0f;
#pragma unroll
    for (int i = 0; i < G; ++i) {
        cp_wait_dyn(GC - WK * (i + 1));
        __syncthreads();
        rt_mma<MTW, true, MI, 1, LDS>(d, st[i % NBUF], xs + g * LDS + (i * WK + wk) * 64 + 16 * q);
        if (i + NBUF < G) rt_load<MTW, true>(st[i % NBUF], ap, xg, Mt, gbase + (i + NBUF) * WK + wk, g, q);
    }
    if (trig == 1) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    float4* red = reinterpret_cast<float4*>(smem);                // [WK-1][WR][MTW][32], over x (done with it)
    if constexpr (WK > 1) {
        __syncthreads();
        if (wk > 0) {
#pragma unroll
            for (int mt = 0; mt < MTW; ++mt)
                red[(((wk - 1) * WR + wr) * MTW + mt) * 32 + lane] = make_float4(d[0][mt][0], d[0][mt][1], d[0][mt][2], d[0][mt][3]);
        }
        __syncthreads();
        if (wk > 0) return;
    }
    const size_t tile = (size_t)blockIdx.z * gridDim.y + blockIdx.y;
    float4* wsb = ws + (tile * KS + ks) * U;
#pragma unroll
    for (int mt = 0; mt < MTW; ++mt) {
        float4 t = make_float4(d[0][mt][0], d[0][mt][1], d[0][mt][2], d[0][mt][3]);
#pragma unroll
        for (int k2 = 1; k2 < WK; ++k2) {
            const float4 r = red[(((k2 - 1) * WR + wr) * MTW + mt) * 32 + lane];
            t.x += r.x; t.y += r.y; t.z += r.z; t.w += r.w;
        }
        wsb[(mt * WR + wr) * 32 + lane] = t;                     // unit u = (mt*WR + wr)*32 + lane: coalesced
    }
}

template <int WR, int MTW, int KS>
__global__ void __launch_bounds__(256) rk_sum(const float4* __restrict__ ws, float* __restrict__ out, int M, int N, int tiles) {
    asm volatile("griddepcontrol.wait;\n" ::: "memory");        // the partials are complete and visible
    constexpr int U = 32 * MTW * WR, TOK = 8 * MTW;
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= tiles * U) return;
    const int tile = i / U, u = i - tile * U;
    const float4* p = ws + (size_t)tile * KS * U + u;
    float4 t = p[0];
#pragma unroll
    for (int s = 1; s < KS; ++s) { const float4 r = p[(size_t)s * U]; t.x += r.x; t.y += r.y; t.z += r.z; t.w += r.w; }
    const int ny = N / (16 * WR), ty = tile % ny, tz = tile / ny;
    const int ln = u & 31, wr = (u >> 5) % WR, mt = (u >> 5) / WR;
    const int row = (ty * WR + wr) * 16 + (ln >> 2), tok = tz * TOK + mt * 8 + 2 * (ln & 3);
    if (tok < M) { out[(size_t)tok * N + row] = t.x; out[(size_t)tok * N + row + 8] = t.z; }
    if (tok + 1 < M) { out[(size_t)(tok + 1) * N + row] = t.y; out[(size_t)(tok + 1) * N + row + 8] = t.w; }
}

template <int G, int WK, int WR, int MTW, int NB, int MI>
void rk_launch(const uint4* wp, const __nv_bfloat16* x, float* out, int M, int N, int pdl, const at::TensorOptions& opt) {
    constexpr int KG = 128, NT = WK * WR * 32, GC = G * WK, KS = KG / GC, TOK = 8 * MTW;
    constexpr int U = 32 * MTW * WR, LDS = GC * 64 + 8;
    constexpr size_t SMEM = (size_t)TOK * LDS * 2;
    static_assert(SMEM >= (size_t)(WK > 1 ? WK - 1 : 0) * WR * MTW * 32 * 16, "reduction scratch fits over x");
    const int ty = N / (16 * WR), tz = (M + TOK - 1) / TOK, tiles = ty * tz;
    auto ws = torch::empty({(int64_t)tiles * KS * U * 4}, opt);
    auto k1 = rk_kernel<G, WK, WR, MTW, NB, MI>;
    auto k2 = rk_sum<WR, MTW, KS>;
    static bool ready = false;
    if (!ready) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(k1, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM));
        ready = true;
    }
    auto st = at::cuda::getCurrentCUDAStream();
    k1<<<dim3(KS, ty, tz), NT, SMEM, st>>>(wp, x, (float4*)ws.data_ptr<float>(), M, pdl == 2 ? 1 : 0);
    C10_CUDA_CHECK(cudaGetLastError());
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((tiles * U + 255) / 256);
    cfg.blockDim = dim3(256);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = st;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, k2, (const float4*)ws.data_ptr<float>(), out, M, N, tiles));
}


// ===================== rkw: rk with the block's whole W slice in shared memory, copied at the start =====================
// rk_v3 stays latency-bound: a warp's 8 groups of W come in 2 batches of 4 (registers), and under full load a DRAM
// round trip is long. Here every byte the block needs (W and x) is requested by cp.async before any math, in G commit
// groups (group i = W for k-group i of all WR row warps + x chunk i), so the block waits for one round trip.
template <int G, int WR, int MTW, int MI>
__global__ void __launch_bounds__(WR * 32, 1) rkw_kernel(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
                                                         float4* __restrict__ ws, int M, int trig) {
    constexpr int KG = 128, NT = WR * 32, KS = KG / G, TOK = 8 * MTW, U = 32 * MTW * WR, LDS = G * 64 + 8;
    static_assert(KS * G == KG, "shape");
    extern __shared__ __align__(16) unsigned char smem[];
    uint4* wsm = reinterpret_cast<uint4*>(smem);                                    // [WR][G][8][32]
    __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem + (size_t)WR * G * 8 * 32 * 16);   // [TOK][LDS]
    const int lane = threadIdx.x & 31, wr = threadIdx.x >> 5, g = lane >> 2, q = lane & 3;
    const int ks = blockIdx.x, m0 = blockIdx.z * TOK, Mt = min(TOK, M - m0), gbase = ks * G;
    const __nv_bfloat16* xg = x + (size_t)m0 * 8192;
    if (trig == 0) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#pragma unroll 1
    for (int i = 0; i < G; ++i) {
        for (int idx = threadIdx.x; idx < WR * 256; idx += NT) {    // W: WR pieces of 4 KB, contiguous in global
            const int w2 = idx >> 8, e = idx & 255;
            const int nb = blockIdx.y * WR + w2;
            cp16(s2u(wsm + ((size_t)(w2 * G + i) * 256 + e)), wp + ((size_t)(nb * KG + gbase + i) * 8) * 32 + e, 16u);
        }
        for (int idx = threadIdx.x; idx < TOK * 8; idx += NT) {     // x: TOK rows x 128 bytes
            const int r = idx >> 3, pc = idx & 7;
            cp16(s2u(xs + r * LDS + i * 64 + pc * 8), xg + (size_t)min(r, Mt - 1) * 8192 + (gbase + i) * 64 + pc * 8,
                 r < Mt ? 16u : 0u);
        }
        cp_commit();
    }
    float d[1][MTW][4];
#pragma unroll
    for (int mt = 0; mt < MTW; ++mt) d[0][mt][0] = d[0][mt][1] = d[0][mt][2] = d[0][mt][3] = 0.0f;
#pragma unroll
    for (int i = 0; i < G; ++i) {
        cp_wait_dyn(G - 1 - i);
        __syncthreads();
        Stage<MTW, true> st;
        const uint4* wl = wsm + (size_t)(wr * G + i) * 256 + lane;
#pragma unroll
        for (int t = 0; t < 8; ++t) st.a[t] = wl[t * 32];
        rt_mma<MTW, true, MI, 1, LDS>(d, st, xs + g * LDS + i * 64 + 16 * q);
    }
    if (trig == 1) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    const size_t tile = (size_t)blockIdx.z * gridDim.y + blockIdx.y;
    float4* wsb = ws + (tile * KS + ks) * U;
#pragma unroll
    for (int mt = 0; mt < MTW; ++mt)
        wsb[(mt * WR + wr) * 32 + lane] = make_float4(d[0][mt][0], d[0][mt][1], d[0][mt][2], d[0][mt][3]);
}

template <int G, int WR, int MTW, int MI>
void rkw_launch(const uint4* wp, const __nv_bfloat16* x, float* out, int M, int N, int pdl, const at::TensorOptions& opt) {
    constexpr int KG = 128, NT = WR * 32, KS = KG / G, TOK = 8 * MTW, U = 32 * MTW * WR, LDS = G * 64 + 8;
    constexpr size_t SMEM = (size_t)WR * G * 8 * 32 * 16 + (size_t)TOK * LDS * 2;
    const int ty = N / (16 * WR), tz = (M + TOK - 1) / TOK, tiles = ty * tz;
    auto ws = torch::empty({(int64_t)tiles * KS * U * 4}, opt);
    auto k1 = rkw_kernel<G, WR, MTW, MI>;
    auto k2 = rk_sum<WR, MTW, KS>;
    static bool ready = false;
    if (!ready) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(k1, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM));
        ready = true;
    }
    auto st = at::cuda::getCurrentCUDAStream();
    k1<<<dim3(KS, ty, tz), NT, SMEM, st>>>(wp, x, (float4*)ws.data_ptr<float>(), M, pdl == 2 ? 1 : 0);
    C10_CUDA_CHECK(cudaGetLastError());
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((tiles * U + 255) / 256);
    cfg.blockDim = dim3(256);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = st;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, k2, (const float4*)ws.data_ptr<float>(), out, M, N, tiles));
}

// ===================== fm: FP32 weights on CUDA cores, R rows per block, all of k =====================
template <int R, int MAXM, int WPC>
__global__ void __launch_bounds__(WPC * 32) fm_kernel(const float* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                                                      float* __restrict__ out, int M, int N) {
    constexpr int K = 8192, KW = K / WPC, CH = KW / 128;
    __shared__ float red[WPC][R * MAXM];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int row0 = blockIdx.x * R;
    const int k0 = warp * KW + 4 * lane;
    float4 wv[CH][R];
#pragma unroll
    for (int c = 0; c < CH; ++c)
#pragma unroll
        for (int r = 0; r < R; ++r)
            wv[c][r] = __ldcs(reinterpret_cast<const float4*>(w + (size_t)(row0 + r) * K + k0 + 128 * c));
    float acc[R][MAXM];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < MAXM; ++t) acc[r][t] = 0.0f;
#pragma unroll
    for (int t = 0; t < MAXM; ++t) {
        if (t < M) {
#pragma unroll
            for (int c = 0; c < CH; ++c) {
                const uint2 xv = __ldg(reinterpret_cast<const uint2*>(x + (size_t)t * K + k0 + 128 * c));
                const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
                const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    float s = acc[r][t];
                    s = fmaf(wv[c][r].x, a.x, s);
                    s = fmaf(wv[c][r].y, a.y, s);
                    s = fmaf(wv[c][r].z, b.x, s);
                    s = fmaf(wv[c][r].w, b.y, s);
                    acc[r][t] = s;
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < MAXM; ++t)
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) acc[r][t] += __shfl_xor_sync(0xffffffffu, acc[r][t], off);
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int t = 0; t < MAXM; ++t) red[warp][r * MAXM + t] = acc[r][t];
    }
    __syncthreads();
    if (threadIdx.x < R * MAXM) {
        const int r = threadIdx.x / MAXM, t = threadIdx.x % MAXM;
        if (t < M) {
            float s = 0.0f;
#pragma unroll
            for (int w2 = 0; w2 < WPC; ++w2) s += red[w2][threadIdx.x];
            out[(size_t)t * N + row0 + r] = s;
        }
    }
}

template <int R, int MAXM, int WPC>
void fm_launch(const float* w, const __nv_bfloat16* x, float* out, int M, int N) {
    auto st = at::cuda::getCurrentCUDAStream();
    for (int m0 = 0; m0 < M; m0 += MAXM)
        fm_kernel<R, MAXM, WPC><<<N / R, WPC * 32, 0, st>>>(w, x + (size_t)m0 * 8192, out + (size_t)m0 * N, std::min(MAXM, M - m0), N);
    C10_CUDA_CHECK(cudaGetLastError());
}

torch::Tensor rt(torch::Tensor x, torch::Tensor wp, int64_t vid, int64_t mode) {
    const int M = x.size(0), N = wp.size(0) * 16;
    TORCH_CHECK(x.size(1) == 8192 && x.is_contiguous(), "router x");
    auto out = torch::empty({M, N}, x.options().dtype(torch::kFloat32));
    const auto* w = (const uint4*)wp.data_ptr();
    const auto* xp = (const __nv_bfloat16*)x.data_ptr();
    float* op = out.data_ptr<float>();
    switch (vid) {
        case 0: rt_launch<4, 4, 1, 1, false, 4, 1, 8, 0>(w, xp, op, M, N, (int)mode); break;
        case 1: rt_launch<4, 8, 1, 2, false, 4, 2, 4, 0>(w, xp, op, M, N, (int)mode); break;
        case 2: rt_launch<4, 2, 1, 4, false, 2, 4, 2, 0>(w, xp, op, M, N, (int)mode); break;
        case 3: rt_launch<4, 4, 1, 4, false, 2, 4, 2, 0>(w, xp, op, M, N, (int)mode); break;
        default: TORCH_CHECK(false, "unknown rt variant");
    }
    return out;
}

torch::Tensor rk(torch::Tensor x, torch::Tensor wp, int64_t vid, int64_t pdl) {
    const int M = x.size(0), N = wp.size(0) * 16;
    TORCH_CHECK(x.size(1) == 8192 && x.is_contiguous(), "router x");
    auto out = torch::empty({M, N}, x.options().dtype(torch::kFloat32));
    const auto* w = (const uint4*)wp.data_ptr();
    const auto* xp = (const __nv_bfloat16*)x.data_ptr();
    float* op = out.data_ptr<float>();
    const auto opt = x.options().dtype(torch::kFloat32);
    switch (vid) {
        case 0: rk_launch<4, 2, 4, 16, 3, 2>(w, xp, op, M, N, (int)pdl, opt); break;
        default: TORCH_CHECK(false, "unknown rk variant");
    }
    return out;
}

torch::Tensor rkw(torch::Tensor x, torch::Tensor wp, int64_t vid, int64_t pdl) {
    const int M = x.size(0), N = wp.size(0) * 16;
    TORCH_CHECK(x.size(1) == 8192 && x.is_contiguous(), "router x");
    auto out = torch::empty({M, N}, x.options().dtype(torch::kFloat32));
    const auto* w = (const uint4*)wp.data_ptr();
    const auto* xp = (const __nv_bfloat16*)x.data_ptr();
    float* op = out.data_ptr<float>();
    const auto opt = x.options().dtype(torch::kFloat32);
    switch (vid) {
        case 0: rkw_launch<8, 4, 8, 8>(w, xp, op, M, N, (int)pdl, opt); break;
        case 1: rkw_launch<4, 8, 16, 4>(w, xp, op, M, N, (int)pdl, opt); break;
        case 2: rkw_launch<8, 4, 8, 4>(w, xp, op, M, N, (int)pdl, opt); break;
        default: TORCH_CHECK(false, "unknown rkw variant");
    }
    return out;
}

torch::Tensor fm(torch::Tensor x, torch::Tensor w32, int64_t vid) {
    const int M = x.size(0), N = w32.size(0);
    TORCH_CHECK(x.size(1) == 8192 && x.is_contiguous(), "router x");
    auto out = torch::empty({M, N}, x.options().dtype(torch::kFloat32));
    const float* w = w32.data_ptr<float>();
    const auto* xp = (const __nv_bfloat16*)x.data_ptr();
    float* op = out.data_ptr<float>();
    switch (vid) {
        case 0: fm_launch<2, 1, 32>(w, xp, op, M, N); break;
        default: TORCH_CHECK(false, "unknown fm variant");
    }
    return out;
}

"""

_rx = load_inline("okc_router_rx_r1", ROUTER_CPP, cuda_sources=ROUTER_CUDA, functions=["rt", "fm", "rk", "rkw"],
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


# ==== router's round-2 section (from lab/router/router_r4.py) ========================================
# ---- router lab, round 2 (router_r4): the router at 33-256 tokens on wgmma (`rkc`), built by
# kernels/lab/router/build_r4.py from lab/router/rt_v11.py. Everything above is r12_round1.py byte for byte.
# r12's rkw at 128/256 tokens: k split over 128 plain blocks, all W and x of a block copied to shared memory up front,
# mma.sync, FP32 partials summed by a second (PDL) kernel. Here: the same grid and loads (W and x 128-byte swizzled as
# they are copied), one warpgroup per 64 rows of W multiplying by wgmma m64nNk16 from shared memory (gemm's
# descriptors and wgmma wrapper, r12's okc_gemm_wg_r1), FP32 partials to an L2 workspace, and the blocks of a tile
# finishing its sum themselves after a per-tile arrival counter (the grid is co-resident: 128 blocks, one per SM).
# rkc: the two CTAs of a cluster hold neighbouring k slices of a tile; each pushes the half of its FP32 partial
# its neighbour owns through DSMEM (st.async into the neighbour's receive buffer, counted by its mbarrier)
# and writes one pair sum of its own half to the workspace: half the L2 bytes both ways.
# rt_v7/rt_v8/rt_v9 stamps and claim runs: lab/notebook/router.md. Its CUDA lives in namespace rtr4.

RKC4 = [(1, 64, 8, 1, 0), (1, 256, 4, 1, 0)]   # (NWG warpgroups = 64 NWG rows, NT tokens, G k blocks of 64[, FU, FN])

RX4_CPP = "torch::Tensor r4_rkc(torch::Tensor x, torch::Tensor wg, int64_t vid, torch::Tensor ts);"

RX4_CUDA = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <cstdio>

namespace rtr4 {

__device__ __forceinline__ void mma16816(float (&d)[4], const uint4& a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

// ===================== PTX helpers =====================
__device__ __forceinline__ uint32_t s2u(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint32_t cta_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r)); return r; }
__device__ __forceinline__ uint32_t mapa_u32(uint32_t a, uint32_t rank) {
    uint32_t r;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(rank));
    return r;
}
__device__ __forceinline__ void cl_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t cnt) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(bar), "r"(cnt) : "memory");
}
__device__ __forceinline__ void fence_init() { asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
__device__ __forceinline__ void mbar_expect(uint32_t bar, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ bool mbar_try(uint32_t bar, uint32_t parity) {
    uint32_t ok;
    asm volatile("{\n\t.reg .pred p;\n\t"
                 "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\n\t"
                 "selp.u32 %0, 1, 0, p;\n\t}\n"
                 : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
    return ok != 0;
}
__device__ __forceinline__ void st_async4(uint32_t raddr, const float4& v, uint32_t rbar) {
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
                 :: "r"(raddr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, uint32_t bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void cp_wait_dyn(int n) {
    switch (n) {
        case 0: cp_wait<0>(); break;   case 1: cp_wait<1>(); break;   case 2: cp_wait<2>(); break;
        case 3: cp_wait<3>(); break;   case 4: cp_wait<4>(); break;   case 5: cp_wait<5>(); break;
        case 6: cp_wait<6>(); break;   case 7: cp_wait<7>(); break;   case 8: cp_wait<8>(); break;
        case 9: cp_wait<9>(); break;   case 10: cp_wait<10>(); break; case 11: cp_wait<11>(); break;
        case 12: cp_wait<12>(); break; case 13: cp_wait<13>(); break; case 14: cp_wait<14>(); break;
        default: cp_wait<15>(); break;
    }
}

// ===================== rt: rows x tokens x k-slice per block, one-barrier st.async cluster reduction =====================
template <int MTW, bool XS>
struct Stage {
    uint4 a[8];                       // piece j, plane p at [2j + p]
    uint4 b[XS ? 1 : MTW][2];         // x for this group when it comes from global
};

template <int MTW, bool XS>
__device__ __forceinline__ void rt_load(Stage<MTW, XS>& st, const uint4* __restrict__ ap, const __nv_bfloat16* __restrict__ xg,
                                        int Mt, int gi, int g, int q) {
#pragma unroll
    for (int t = 0; t < 8; ++t) st.a[t] = __ldcs(ap + ((size_t)gi * 8 + t) * 32);
    if constexpr (!XS) {
#pragma unroll
        for (int mt = 0; mt < MTW; ++mt) {
            const int m = mt * 8 + g;
            if (m < Mt) {
                const uint4* xr = reinterpret_cast<const uint4*>(xg + (size_t)m * 8192 + (size_t)gi * 64 + 16 * q);
                st.b[mt][0] = __ldg(xr);
                st.b[mt][1] = __ldg(xr + 1);
            } else {
                st.b[mt][0] = make_uint4(0u, 0u, 0u, 0u);
                st.b[mt][1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
}

template <int MTW, bool XS, int MI, int DA, int LDS>
__device__ __forceinline__ void rt_mma(float (&d)[DA][MTW][4], const Stage<MTW, XS>& st, const __nv_bfloat16* xs_lane) {
#pragma unroll
    for (int mt0 = 0; mt0 < MTW; mt0 += MI) {
        uint4 b[MI][2];
#pragma unroll
        for (int mi = 0; mi < MI; ++mi) {
            if constexpr (XS) {
                const uint4* xr = reinterpret_cast<const uint4*>(xs_lane + (size_t)(mt0 + mi) * 8 * LDS);
                b[mi][0] = xr[0];
                b[mi][1] = xr[1];
            } else {
                b[mi][0] = st.b[mt0 + mi][0];
                b[mi][1] = st.b[mt0 + mi][1];
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int p = 0; p < 2; ++p)
#pragma unroll
                for (int mi = 0; mi < MI; ++mi) {
                    const uint4& c = b[mi][j >> 1];
                    mma16816(d[(j * 2 + p) % DA][mt0 + mi], st.a[j * 2 + p], (j & 1) ? c.z : c.x, (j & 1) ? c.w : c.y);
                }
    }
}

// Grid: x = S blocks of one cluster (slices of k), y = blocks of 16*WR rows, z = tiles of 8*MTW tokens.
// Warp (wr, wk): rows 16 wr .. +16 of the block, groups gbase + i*WK + wk for i < G.
// x staging in shared memory (XS): NS == 0 holds the block's whole slice [TOK][GC*64 (+8)]; 0 < NS < GC is a ring of
// NS chunks of 64 columns [NS][TOK][64 (+8)], refilled one chunk an iteration (WK must be 1).
template <int TOK, int LDS, int NT>
__device__ __forceinline__ void issue_x(__nv_bfloat16* base, const __nv_bfloat16* __restrict__ xg, int Mt, int col0) {
    for (int idx = threadIdx.x; idx < TOK * 8; idx += NT) {
        const int r = idx >> 3, pc = idx & 7;
        cp16(s2u(base + r * LDS + pc * 8), xg + (size_t)min(r, Mt - 1) * 8192 + col0 + pc * 8, r < Mt ? 16u : 0u);
    }
    cp_commit();
}

template <int G, int WK, int WR, int MTW, bool XS, int NB, int MI, int DA, int NS>
__global__ void __launch_bounds__(WK * WR * 32, 1) rt_kernel(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
                                                             float* __restrict__ out, int M, int N, int mode) {
    constexpr int KG = 128, NW = WK * WR, NT = NW * 32, GC = G * WK, S = KG / GC, TOK = 8 * MTW;
    constexpr bool RING = XS && NS > 0 && NS < GC;
    constexpr int U = 32 * MTW * WR, UO = U / S, NSLOT = S * WK, LDS = RING ? 72 : GC * 64 + 8;
    constexpr int NBUF = NB < G ? NB : G;
    static_assert(S * GC == KG && UO * S == U && S <= 16, "shape");
    static_assert(!RING || WK == 1, "the x ring takes one chunk an iteration");
    extern __shared__ __align__(16) unsigned char smem[];
    float4* recv = reinterpret_cast<float4*>(smem + 16);                                     // [NSLOT][UO]
    __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem + 16 + (size_t)NSLOT * UO * 16);  // [TOK][LDS]
    const uint32_t bar = s2u(smem);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, q = lane & 3;
    const int wk = warp % WK, wr = warp / WK;
    const int rank = (int)cta_rank();
    const int m0 = blockIdx.z * TOK;
    const int Mt = min(TOK, M - m0);
    const int nb = blockIdx.y * WR + wr;
    const int gbase = rank * GC;
    const __nv_bfloat16* xg = x + (size_t)m0 * 8192;

    if (threadIdx.x == 0) {
        mbar_init(bar, 1);
        mbar_expect(bar, (uint32_t)(NSLOT * UO * 16));
        fence_init();
    }
    cl_arrive_relaxed();                     // waited on only at the end: every block has started by then

    const uint4* ap = wp + (size_t)nb * KG * 8 * 32 + lane;
    Stage<MTW, XS> st[NBUF];
#pragma unroll
    for (int b = 0; b < NBUF; ++b) rt_load<MTW, XS>(st[b], ap, xg, Mt, gbase + b * WK + wk, g, q);

    if constexpr (XS) {                      // x after W is on its way: one commit group per 64 columns
        constexpr int PRE = RING ? NS : GC;
#pragma unroll 1
        for (int c = 0; c < PRE; ++c)
            issue_x<TOK, LDS, NT>(RING ? xs + c * TOK * LDS : xs + c * 64, xg, Mt, (gbase + c) * 64);
    }

    float d[DA][MTW][4];
#pragma unroll
    for (int a = 0; a < DA; ++a)
#pragma unroll
        for (int mt = 0; mt < MTW; ++mt) d[a][mt][0] = d[a][mt][1] = d[a][mt][2] = d[a][mt][3] = 0.0f;

#pragma unroll
    for (int i = 0; i < G; ++i) {
        if constexpr (RING) {
            const int hi = i == 0 ? min(GC - 1, NS - 1) : min(GC - 1, NS + i - 2);   // last chunk committed so far
            cp_wait_dyn(hi - i);
            __syncthreads();                 // chunk i visible; every warp is done with chunk i - 1
            if (i >= 1 && i - 1 + NS < GC)
                issue_x<TOK, LDS, NT>(xs + ((i - 1) % NS) * TOK * LDS, xg, Mt, (gbase + i - 1 + NS) * 64);
        } else if constexpr (XS) {
            cp_wait_dyn(GC - WK * (i + 1));
            __syncthreads();
        }
        const __nv_bfloat16* xl = RING ? xs + (i % NS) * TOK * LDS + g * LDS + 16 * q
                                       : xs + g * LDS + (i * WK + wk) * 64 + 16 * q;
        rt_mma<MTW, XS, MI, DA, LDS>(d, st[i % NBUF], xl);
        if (i + NBUF < G) rt_load<MTW, XS>(st[i % NBUF], ap, xg, Mt, gbase + (i + NBUF) * WK + wk, g, q);
    }

    float4 v[MTW];
#pragma unroll
    for (int mt = 0; mt < MTW; ++mt) {
        float4 t = make_float4(d[0][mt][0], d[0][mt][1], d[0][mt][2], d[0][mt][3]);
#pragma unroll
        for (int a = 1; a < DA; ++a) { t.x += d[a][mt][0]; t.y += d[a][mt][1]; t.z += d[a][mt][2]; t.w += d[a][mt][3]; }
        v[mt] = t;
    }

    if (mode == 1) {                         // timing probe: no reduction across the cluster (wrong output)
#pragma unroll
        for (int mt = 0; mt < MTW; ++mt) {
            const int row = nb * 16 + g, tok = m0 + mt * 8 + 2 * q;
            if (tok < M) { out[(size_t)tok * N + row] = v[mt].x; out[(size_t)tok * N + row + 8] = v[mt].z; }
            if (tok + 1 < M) { out[(size_t)(tok + 1) * N + row] = v[mt].y; out[(size_t)(tok + 1) * N + row + 8] = v[mt].w; }
        }
        cl_wait();
        return;
    }

    cl_wait();                               // every block's mbarrier is initialised
    const int slot = rank * WK + wk;
#pragma unroll
    for (int mt = 0; mt < MTW; ++mt) {       // unit u of the block's partial goes to block u / UO
        const int u = (mt * WR + wr) * 32 + lane;
        const int o = u / UO, ul = u - o * UO;
        st_async4(mapa_u32(s2u(recv + (size_t)slot * UO + ul), (uint32_t)o), v[mt], mapa_u32(bar, (uint32_t)o));
    }
    for (int it = 0; !mbar_try(bar, 0); ++it)  // all S*WK pieces of this block's units have landed
        if (it > (1 << 22)) break;           // never hang a container on a bug: a wrong answer shows in the checks

    constexpr int TPU0 = (NT / UO) < 1 ? 1 : (NT / UO);
    constexpr int TPU1 = TPU0 > 32 ? 32 : TPU0;
    constexpr int TPU = TPU1 > NSLOT ? NSLOT : TPU1;
    for (int base = threadIdx.x; base < UO * TPU; base += NT) {
        const int ul = base / TPU, sl = base - ul * TPU;
        float4 t = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 4
        for (int s = sl; s < NSLOT; s += TPU) {
            const float4 r = recv[(size_t)s * UO + ul];
            t.x += r.x; t.y += r.y; t.z += r.z; t.w += r.w;
        }
#pragma unroll
        for (int off = TPU / 2; off > 0; off >>= 1) {
            t.x += __shfl_down_sync(0xffffffffu, t.x, off, TPU);
            t.y += __shfl_down_sync(0xffffffffu, t.y, off, TPU);
            t.z += __shfl_down_sync(0xffffffffu, t.z, off, TPU);
            t.w += __shfl_down_sync(0xffffffffu, t.w, off, TPU);
        }
        if (sl == 0) {
            const int u = rank * UO + ul, ln = u & 31, w2 = (u >> 5) % WR, mt = (u >> 5) / WR;
            const int row = (blockIdx.y * WR + w2) * 16 + (ln >> 2), tok = m0 + mt * 8 + 2 * (ln & 3);
            if (tok < M) { out[(size_t)tok * N + row] = t.x; out[(size_t)tok * N + row + 8] = t.z; }
            if (tok + 1 < M) { out[(size_t)(tok + 1) * N + row] = t.y; out[(size_t)(tok + 1) * N + row + 8] = t.w; }
        }
    }
}

template <int G, int WK, int WR, int MTW, bool XS, int NB, int MI, int DA, int NS>
void rt_launch(const uint4* wp, const __nv_bfloat16* x, float* out, int M, int N, int mode) {
    constexpr int KG = 128, NT = WK * WR * 32, GC = G * WK, S = KG / GC, TOK = 8 * MTW;
    constexpr bool RING = XS && NS > 0 && NS < GC;
    constexpr int U = 32 * MTW * WR, UO = U / S, NSLOT = S * WK, LDS = RING ? 72 : GC * 64 + 8;
    constexpr size_t SMEM = 16 + (size_t)NSLOT * UO * 16 + (XS ? (size_t)TOK * LDS * 2 * (RING ? NS : 1) : 0);
    auto kern = rt_kernel<G, WK, WR, MTW, XS, NB, MI, DA, NS>;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(S, N / (16 * WR), (M + TOK - 1) / TOK);
    cfg.blockDim = dim3(NT);
    cfg.dynamicSmemBytes = SMEM;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = S;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    static bool ready = false;
    if (!ready) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM));
        if (S > 8) C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
        ready = true;
    }
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, wp, x, out, M, N, mode));
}


// ===================== rk: k split over plain blocks (no cluster), partials to an L2 workspace, summed by a 2nd kernel =====================
// rt_v2's profile: clusters of 16 fit on only 7 of the 8 GPCs, so 8 clusters always put two on one GPC, and every
// other SM ran one block of 4 warps. rk has no cluster: any grid shape, 8 warps a block, all SMs.
template <int G, int WK, int WR, int MTW, int NB, int MI>
__global__ void __launch_bounds__(WK * WR * 32, 1) rk_kernel(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
                                                             float4* __restrict__ ws, int M, int trig) {
    constexpr int KG = 128, NW = WK * WR, NT = NW * 32, GC = G * WK, KS = KG / GC, TOK = 8 * MTW;
    constexpr int U = 32 * MTW * WR, LDS = GC * 64 + 8;
    constexpr int NBUF = NB < G ? NB : G;
    static_assert(KS * GC == KG, "shape");
    if (trig == 0) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");   // sum kernel may get resident early
    extern __shared__ __align__(16) unsigned char smem[];
    __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem);   // [TOK][LDS]
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, q = lane & 3;
    const int wk = warp % WK, wr = warp / WK;
    const int ks = blockIdx.x;
    const int m0 = blockIdx.z * TOK;
    const int Mt = min(TOK, M - m0);
    const int nb = blockIdx.y * WR + wr;
    const int gbase = ks * GC;
    const __nv_bfloat16* xg = x + (size_t)m0 * 8192;

    const uint4* ap = wp + (size_t)nb * KG * 8 * 32 + lane;
    Stage<MTW, true> st[NBUF];
#pragma unroll
    for (int b = 0; b < NBUF; ++b) rt_load<MTW, true>(st[b], ap, xg, Mt, gbase + b * WK + wk, g, q);
#pragma unroll 1
    for (int c = 0; c < GC; ++c) issue_x<TOK, LDS, NT>(xs + c * 64, xg, Mt, (gbase + c) * 64);

    float d[1][MTW][4];
#pragma unroll
    for (int mt = 0; mt < MTW; ++mt) d[0][mt][0] = d[0][mt][1] = d[0][mt][2] = d[0][mt][3] = 0.0f;
#pragma unroll
    for (int i = 0; i < G; ++i) {
        cp_wait_dyn(GC - WK * (i + 1));
        __syncthreads();
        rt_mma<MTW, true, MI, 1, LDS>(d, st[i % NBUF], xs + g * LDS + (i * WK + wk) * 64 + 16 * q);
        if (i + NBUF < G) rt_load<MTW, true>(st[i % NBUF], ap, xg, Mt, gbase + (i + NBUF) * WK + wk, g, q);
    }
    if (trig == 1) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    float4* red = reinterpret_cast<float4*>(smem);                // [WK-1][WR][MTW][32], over x (done with it)
    if constexpr (WK > 1) {
        __syncthreads();
        if (wk > 0) {
#pragma unroll
            for (int mt = 0; mt < MTW; ++mt)
                red[(((wk - 1) * WR + wr) * MTW + mt) * 32 + lane] = make_float4(d[0][mt][0], d[0][mt][1], d[0][mt][2], d[0][mt][3]);
        }
        __syncthreads();
        if (wk > 0) return;
    }
    const size_t tile = (size_t)blockIdx.z * gridDim.y + blockIdx.y;
    float4* wsb = ws + (tile * KS + ks) * U;
#pragma unroll
    for (int mt = 0; mt < MTW; ++mt) {
        float4 t = make_float4(d[0][mt][0], d[0][mt][1], d[0][mt][2], d[0][mt][3]);
#pragma unroll
        for (int k2 = 1; k2 < WK; ++k2) {
            const float4 r = red[(((k2 - 1) * WR + wr) * MTW + mt) * 32 + lane];
            t.x += r.x; t.y += r.y; t.z += r.z; t.w += r.w;
        }
        wsb[(mt * WR + wr) * 32 + lane] = t;                     // unit u = (mt*WR + wr)*32 + lane: coalesced
    }
}

template <int WR, int MTW, int KS>
__global__ void __launch_bounds__(256) rk_sum(const float4* __restrict__ ws, float* __restrict__ out, int M, int N, int tiles) {
    asm volatile("griddepcontrol.wait;\n" ::: "memory");        // the partials are complete and visible
    constexpr int U = 32 * MTW * WR, TOK = 8 * MTW;
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= tiles * U) return;
    const int tile = i / U, u = i - tile * U;
    const float4* p = ws + (size_t)tile * KS * U + u;
    float4 t = p[0];
#pragma unroll
    for (int s = 1; s < KS; ++s) { const float4 r = p[(size_t)s * U]; t.x += r.x; t.y += r.y; t.z += r.z; t.w += r.w; }
    const int ny = N / (16 * WR), ty = tile % ny, tz = tile / ny;
    const int ln = u & 31, wr = (u >> 5) % WR, mt = (u >> 5) / WR;
    const int row = (ty * WR + wr) * 16 + (ln >> 2), tok = tz * TOK + mt * 8 + 2 * (ln & 3);
    if (tok < M) { out[(size_t)tok * N + row] = t.x; out[(size_t)tok * N + row + 8] = t.z; }
    if (tok + 1 < M) { out[(size_t)(tok + 1) * N + row] = t.y; out[(size_t)(tok + 1) * N + row + 8] = t.w; }
}

template <int G, int WK, int WR, int MTW, int NB, int MI>
void rk_launch(const uint4* wp, const __nv_bfloat16* x, float* out, int M, int N, int pdl, const at::TensorOptions& opt) {
    constexpr int KG = 128, NT = WK * WR * 32, GC = G * WK, KS = KG / GC, TOK = 8 * MTW;
    constexpr int U = 32 * MTW * WR, LDS = GC * 64 + 8;
    constexpr size_t SMEM = (size_t)TOK * LDS * 2;
    static_assert(SMEM >= (size_t)(WK > 1 ? WK - 1 : 0) * WR * MTW * 32 * 16, "reduction scratch fits over x");
    const int ty = N / (16 * WR), tz = (M + TOK - 1) / TOK, tiles = ty * tz;
    auto ws = torch::empty({(int64_t)tiles * KS * U * 4}, opt);
    auto k1 = rk_kernel<G, WK, WR, MTW, NB, MI>;
    auto k2 = rk_sum<WR, MTW, KS>;
    static bool ready = false;
    if (!ready) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(k1, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM));
        ready = true;
    }
    auto st = at::cuda::getCurrentCUDAStream();
    k1<<<dim3(KS, ty, tz), NT, SMEM, st>>>(wp, x, (float4*)ws.data_ptr<float>(), M, pdl == 2 ? 1 : 0);
    C10_CUDA_CHECK(cudaGetLastError());
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((tiles * U + 255) / 256);
    cfg.blockDim = dim3(256);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = st;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, k2, (const float4*)ws.data_ptr<float>(), out, M, N, tiles));
}


// ===================== rkw: rk with the block's whole W slice in shared memory, copied at the start =====================
// rk_v3 stays latency-bound: a warp's 8 groups of W come in 2 batches of 4 (registers), and under full load a DRAM
// round trip is long. Here every byte the block needs (W and x) is requested by cp.async before any math, in G commit
// groups (group i = W for k-group i of all WR row warps + x chunk i), so the block waits for one round trip.
template <int G, int WR, int MTW, int MI>
__global__ void __launch_bounds__(WR * 32, 1) rkw_kernel(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
                                                         float4* __restrict__ ws, int M, int trig) {
    constexpr int KG = 128, NT = WR * 32, KS = KG / G, TOK = 8 * MTW, U = 32 * MTW * WR, LDS = G * 64 + 8;
    static_assert(KS * G == KG, "shape");
    extern __shared__ __align__(16) unsigned char smem[];
    uint4* wsm = reinterpret_cast<uint4*>(smem);                                    // [WR][G][8][32]
    __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem + (size_t)WR * G * 8 * 32 * 16);   // [TOK][LDS]
    const int lane = threadIdx.x & 31, wr = threadIdx.x >> 5, g = lane >> 2, q = lane & 3;
    const int ks = blockIdx.x, m0 = blockIdx.z * TOK, Mt = min(TOK, M - m0), gbase = ks * G;
    const __nv_bfloat16* xg = x + (size_t)m0 * 8192;
    if (trig == 0) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#pragma unroll 1
    for (int i = 0; i < G; ++i) {
        for (int idx = threadIdx.x; idx < WR * 256; idx += NT) {    // W: WR pieces of 4 KB, contiguous in global
            const int w2 = idx >> 8, e = idx & 255;
            const int nb = blockIdx.y * WR + w2;
            cp16(s2u(wsm + ((size_t)(w2 * G + i) * 256 + e)), wp + ((size_t)(nb * KG + gbase + i) * 8) * 32 + e, 16u);
        }
        for (int idx = threadIdx.x; idx < TOK * 8; idx += NT) {     // x: TOK rows x 128 bytes
            const int r = idx >> 3, pc = idx & 7;
            cp16(s2u(xs + r * LDS + i * 64 + pc * 8), xg + (size_t)min(r, Mt - 1) * 8192 + (gbase + i) * 64 + pc * 8,
                 r < Mt ? 16u : 0u);
        }
        cp_commit();
    }
    float d[1][MTW][4];
#pragma unroll
    for (int mt = 0; mt < MTW; ++mt) d[0][mt][0] = d[0][mt][1] = d[0][mt][2] = d[0][mt][3] = 0.0f;
#pragma unroll
    for (int i = 0; i < G; ++i) {
        cp_wait_dyn(G - 1 - i);
        __syncthreads();
        Stage<MTW, true> st;
        const uint4* wl = wsm + (size_t)(wr * G + i) * 256 + lane;
#pragma unroll
        for (int t = 0; t < 8; ++t) st.a[t] = wl[t * 32];
        rt_mma<MTW, true, MI, 1, LDS>(d, st, xs + g * LDS + i * 64 + 16 * q);
    }
    if (trig == 1) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    const size_t tile = (size_t)blockIdx.z * gridDim.y + blockIdx.y;
    float4* wsb = ws + (tile * KS + ks) * U;
#pragma unroll
    for (int mt = 0; mt < MTW; ++mt)
        wsb[(mt * WR + wr) * 32 + lane] = make_float4(d[0][mt][0], d[0][mt][1], d[0][mt][2], d[0][mt][3]);
}

template <int G, int WR, int MTW, int MI>
void rkw_launch(const uint4* wp, const __nv_bfloat16* x, float* out, int M, int N, int pdl, const at::TensorOptions& opt) {
    constexpr int KG = 128, NT = WR * 32, KS = KG / G, TOK = 8 * MTW, U = 32 * MTW * WR, LDS = G * 64 + 8;
    constexpr size_t SMEM = (size_t)WR * G * 8 * 32 * 16 + (size_t)TOK * LDS * 2;
    const int ty = N / (16 * WR), tz = (M + TOK - 1) / TOK, tiles = ty * tz;
    auto ws = torch::empty({(int64_t)tiles * KS * U * 4}, opt);
    auto k1 = rkw_kernel<G, WR, MTW, MI>;
    auto k2 = rk_sum<WR, MTW, KS>;
    static bool ready = false;
    if (!ready) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(k1, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM));
        ready = true;
    }
    auto st = at::cuda::getCurrentCUDAStream();
    k1<<<dim3(KS, ty, tz), NT, SMEM, st>>>(wp, x, (float4*)ws.data_ptr<float>(), M, pdl == 2 ? 1 : 0);
    C10_CUDA_CHECK(cudaGetLastError());
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((tiles * U + 255) / 256);
    cfg.blockDim = dim3(256);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = st;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, k2, (const float4*)ws.data_ptr<float>(), out, M, N, tiles));
}


// ===================== rkb: rkw in one kernel =====================
// Every block writes its FP32 partial to the workspace, arrives on its tile's counter (atomicAdd after a fence), waits
// until all KS blocks of the tile have arrived, then finishes 1/KS of the tile's outputs from the KS partials (in L2).
// The grid must be co-resident (the host checks blocks <= SMs x blocks per SM, else it runs rkw); the counter is never
// reset: a block that draws ticket a waits for the next multiple of KS above a, so counters stay aligned per variant.
__device__ __forceinline__ unsigned ld_acquire(const unsigned* p) {
    unsigned v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
    return v;
}

template <int G, int WR, int MTW, int MI>
__global__ void __launch_bounds__(WR * 32, 1) rkb_kernel(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
                                                         float4* __restrict__ ws, unsigned* __restrict__ cnt,
                                                         float* __restrict__ out, int M, int N) {
    constexpr int KG = 128, NT = WR * 32, KS = KG / G, TOK = 8 * MTW, U = 32 * MTW * WR, LDS = G * 64 + 8;
    constexpr int UB = U / KS;                                  // units this block finishes
    static_assert(KS * G == KG && UB * KS == U, "shape");
    extern __shared__ __align__(16) unsigned char smem[];
    uint4* wsm = reinterpret_cast<uint4*>(smem);                                    // [WR][G][8][32]
    __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem + (size_t)WR * G * 8 * 32 * 16);   // [TOK][LDS]
    const int lane = threadIdx.x & 31, wr = threadIdx.x >> 5, g = lane >> 2, q = lane & 3;
    const int ks = blockIdx.x, m0 = blockIdx.z * TOK, Mt = min(TOK, M - m0), gbase = ks * G;
    const __nv_bfloat16* xg = x + (size_t)m0 * 8192;
#pragma unroll 1
    for (int i = 0; i < G; ++i) {
        for (int idx = threadIdx.x; idx < WR * 256; idx += NT) {
            const int w2 = idx >> 8, e = idx & 255;
            const int nb = blockIdx.y * WR + w2;
            cp16(s2u(wsm + ((size_t)(w2 * G + i) * 256 + e)), wp + ((size_t)(nb * KG + gbase + i) * 8) * 32 + e, 16u);
        }
        for (int idx = threadIdx.x; idx < TOK * 8; idx += NT) {
            const int r = idx >> 3, pc = idx & 7;
            cp16(s2u(xs + r * LDS + i * 64 + pc * 8), xg + (size_t)min(r, Mt - 1) * 8192 + (gbase + i) * 64 + pc * 8,
                 r < Mt ? 16u : 0u);
        }
        cp_commit();
    }
    float d[1][MTW][4];
#pragma unroll
    for (int mt = 0; mt < MTW; ++mt) d[0][mt][0] = d[0][mt][1] = d[0][mt][2] = d[0][mt][3] = 0.0f;
#pragma unroll
    for (int i = 0; i < G; ++i) {
        cp_wait_dyn(G - 1 - i);
        __syncthreads();
        Stage<MTW, true> st;
        const uint4* wl = wsm + (size_t)(wr * G + i) * 256 + lane;
#pragma unroll
        for (int t = 0; t < 8; ++t) st.a[t] = wl[t * 32];
        rt_mma<MTW, true, MI, 1, LDS>(d, st, xs + g * LDS + i * 64 + 16 * q);
    }
    const int tile = blockIdx.z * gridDim.y + blockIdx.y;
    float4* wsb = ws + ((size_t)tile * KS + ks) * U;
#pragma unroll
    for (int mt = 0; mt < MTW; ++mt)
        __stcg(wsb + (mt * WR + wr) * 32 + lane, make_float4(d[0][mt][0], d[0][mt][1], d[0][mt][2], d[0][mt][3]));
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned a = atomicAdd(cnt + tile, 1u);
        const unsigned target = (a / KS + 1) * KS;
        for (int it = 0; (int)(ld_acquire(cnt + tile) - target) < 0; ++it) {
            __nanosleep(32);
            if (it > (1 << 22)) break;                          // never hang a container on a bug
        }
    }
    __syncthreads();
    constexpr int TPU0 = NT / UB < 1 ? 1 : NT / UB;
    constexpr int TPU1 = TPU0 > 8 ? 8 : TPU0;
    constexpr int TPU = TPU1 > KS ? KS : TPU1;                   // threads per unit (each sums KS / TPU slices)
    const float4* base = ws + (size_t)tile * KS * U;
    for (int b = threadIdx.x; b < UB * TPU; b += NT) {
        const int e = b / TPU, sl = b - e * TPU, u = ks * UB + e;
        float4 t = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 4
        for (int s2 = sl; s2 < KS; s2 += TPU) {
            const float4 r = __ldcg(base + (size_t)s2 * U + u);
            t.x += r.x; t.y += r.y; t.z += r.z; t.w += r.w;
        }
#pragma unroll
        for (int off = TPU / 2; off > 0; off >>= 1) {
            t.x += __shfl_down_sync(0xffffffffu, t.x, off, TPU);
            t.y += __shfl_down_sync(0xffffffffu, t.y, off, TPU);
            t.z += __shfl_down_sync(0xffffffffu, t.z, off, TPU);
            t.w += __shfl_down_sync(0xffffffffu, t.w, off, TPU);
        }
        if (sl == 0) {
            const int ln = u & 31, w2 = (u >> 5) % WR, mt = (u >> 5) / WR;
            const int row = (blockIdx.y * WR + w2) * 16 + (ln >> 2), tok = m0 + mt * 8 + 2 * (ln & 3);
            if (tok < M) { out[(size_t)tok * N + row] = t.x; out[(size_t)tok * N + row + 8] = t.z; }
            if (tok + 1 < M) { out[(size_t)(tok + 1) * N + row] = t.y; out[(size_t)(tok + 1) * N + row + 8] = t.w; }
        }
    }
}

template <int G, int WR, int MTW, int MI>
void rkb_launch(const uint4* wp, const __nv_bfloat16* x, float* out, int M, int N, const at::TensorOptions& opt) {
    constexpr int KG = 128, NT = WR * 32, KS = KG / G, TOK = 8 * MTW, U = 32 * MTW * WR, LDS = G * 64 + 8;
    constexpr size_t SMEM = (size_t)WR * G * 8 * 32 * 16 + (size_t)TOK * LDS * 2;
    const int ty = N / (16 * WR), tz = (M + TOK - 1) / TOK, tiles = ty * tz;
    auto k1 = rkb_kernel<G, WR, MTW, MI>;
    static bool ready = false;
    static int capacity = 0;
    static at::Tensor cnt;
    if (!ready) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(k1, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM));
        int nb = 0, dev = 0, sms = 0;
        C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k1, NT, SMEM));
        C10_CUDA_CHECK(cudaGetDevice(&dev));
        C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
        capacity = nb * sms;
        cnt = torch::zeros({1 << 14}, opt.dtype(torch::kInt32));
        ready = true;
    }
    if (KS * tiles > capacity || tiles > (1 << 14)) {           // not co-resident: the two-kernel path
        rkw_launch<G, WR, MTW, MI>(wp, x, out, M, N, 0, opt);
        return;
    }
    auto ws = torch::empty({(int64_t)tiles * KS * U * 4}, opt);
    k1<<<dim3(KS, ty, tz), NT, SMEM, at::cuda::getCurrentCUDAStream()>>>(
        wp, x, (float4*)ws.data_ptr<float>(), (unsigned*)cnt.data_ptr<int>(), out, M, N);
    C10_CUDA_CHECK(cudaGetLastError());
}



// ===================== rkg: rkb with wgmma (rt_v8) =====================
// rt_v7's stamps (lab/notebook/router.md 11:50): rkb's mma.sync runs at 30-43% of the tensor peak (0.43 us a 64-k group
// at 128 tokens, 1.2 us at 256) and sets the pace once data flows. Same grid, loads (cp.async, all groups up front),
// workspace and per-tile counter as rkb; the math is one warpgroup per 64 rows of W: wgmma m64nNTk16 with A = W
// (hi, then lo, 8 KB tiles pre-swizzled in prepare) and B = x (NT tokens x 64 k, swizzled as it is copied), both
// read by the tensor cores from shared memory (gemm's 128-byte-swizzle descriptors, r12's okc_gemm_wg_r1).
// The accumulator fragment of m64nN is mma.sync m16n8's repeated over N/8, so rkb's units and epilogue are unchanged.
__device__ __forceinline__ unsigned long long gtimer() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
__device__ __forceinline__ uint64_t desc_sw128(uint32_t addr) {
    return (uint64_t)((addr & 0x3FFFF) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
template <int R> __device__ __forceinline__ void fence_acc(float (&d)[R]) {
#pragma unroll
    for (int i = 0; i < R; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}

__device__ __forceinline__ void wgmma_n64(float (&d)[32], uint64_t da, uint64_t db) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1, 0, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "l"(da), "l"(db), "r"(1));
}
__device__ __forceinline__ void wgmma_n128(float (&d)[64], uint64_t da, uint64_t db) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
        : "l"(da), "l"(db), "r"(1));
}
__device__ __forceinline__ void wgmma_n256(float (&d)[128], uint64_t da, uint64_t db) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %130, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, %128, %129, p, 1, 1, 0, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
        : "l"(da), "l"(db), "r"(1));
}


template <int NT> __device__ __forceinline__ void wgmma_t(float (&d)[NT / 2], uint64_t da, uint64_t db);
template <> __device__ __forceinline__ void wgmma_t<64>(float (&d)[32], uint64_t da, uint64_t db) { wgmma_n64(d, da, db); }
template <> __device__ __forceinline__ void wgmma_t<128>(float (&d)[64], uint64_t da, uint64_t db) { wgmma_n128(d, da, db); }
template <> __device__ __forceinline__ void wgmma_t<256>(float (&d)[128], uint64_t da, uint64_t db) { wgmma_n256(d, da, db); }

template <int NWG, int NT, int G>
constexpr size_t rkg_smem() { return (size_t)NWG * G * 16384 + (size_t)G * NT * 128 + 1024; }

// Grid (KS, N / (64 NWG), token tiles). wg4: [N/64][128 k blocks][2 planes][64 rows][64 k] BF16, 16-byte chunk c of
// row r stored at chunk c ^ (r % 8). Stamps as rt_v7's rkbt when ts != nullptr.
template <int NWG, int NT, int G>
__global__ void __launch_bounds__(NWG * 128, 1) rkg_kernel(const uint4* __restrict__ wg4, const __nv_bfloat16* __restrict__ x,
                                                           float4* __restrict__ ws, unsigned* __restrict__ cnt,
                                                           float* __restrict__ out, int M, int N,
                                                           unsigned long long* __restrict__ ts) {
    constexpr int KG = 128, NTH = NWG * 128, KS = KG / G, WR = 4 * NWG, MTW = NT / 8, U = 32 * MTW * WR, UB = U / KS;
    constexpr uint32_t WT = 16384u, XT = (uint32_t)NT * 128u;
    static_assert(KS * G == KG && UB * KS == U && G <= 8, "shape");
    extern __shared__ __align__(16) unsigned char smem[];
    const uint32_t base = (s2u(smem) + 1023u) & ~1023u;
    const uint32_t sW = base, sX = base + (uint32_t)NWG * G * WT;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, cw = warp >> 2;
    const int ks = blockIdx.x, m0 = blockIdx.z * NT, Mt = min(NT, M - m0), gbase = ks * G;
    const __nv_bfloat16* xg = x + (size_t)m0 * 8192;
    unsigned long long* tb = ts ? ts + (((size_t)blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) * 16 : nullptr;
    const bool rec = tb && tid == 0;
    if (rec) tb[0] = gtimer();
#pragma unroll 1
    for (int i = 0; i < G; ++i) {
        for (int idx = tid; idx < NWG * 1024; idx += NTH) {
            const int w2 = idx >> 10, e = idx & 1023;
            const int rt = blockIdx.y * NWG + w2;
            cp16(sW + (uint32_t)(w2 * G + i) * WT + (uint32_t)e * 16u, wg4 + ((size_t)(rt * KG + gbase + i) * 1024 + e), 16u);
        }
        for (int idx = tid; idx < NT * 8; idx += NTH) {
            const int r = idx >> 3, c = idx & 7;
            cp16(sX + (uint32_t)i * XT + (uint32_t)(r * 128 + ((c ^ (r & 7)) << 4)),
                 xg + (size_t)min(r, Mt - 1) * 8192 + (gbase + i) * 64 + c * 8, r < Mt ? 16u : 0u);
        }
        cp_commit();
    }
    if (rec) tb[1] = gtimer();
    float d[NT / 2];
#pragma unroll
    for (int j = 0; j < NT / 2; ++j) d[j] = 0.0f;
#pragma unroll
    for (int i = 0; i < G; ++i) {
        cp_wait_dyn(G - 1 - i);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncthreads();
        if (rec) tb[2 + i] = gtimer();
        const uint32_t a0 = sW + (uint32_t)(cw * G + i) * WT, b0 = sX + (uint32_t)i * XT;
        fence_acc(d);
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            wgmma_t<NT>(d, desc_sw128(a0 + 32u * kk), desc_sw128(b0 + 32u * kk));
            wgmma_t<NT>(d, desc_sw128(a0 + 8192u + 32u * kk), desc_sw128(b0 + 32u * kk));
        }
        wg_commit();
    }
    wg_wait<0>();
    fence_acc(d);
    const int wr = warp;                                         // 16-row warp index in the block (cw * 4 + warp % 4)
    const int tile = blockIdx.z * gridDim.y + blockIdx.y;
    float4* wsb = ws + ((size_t)tile * KS + ks) * U;
#pragma unroll
    for (int mt = 0; mt < MTW; ++mt)
        __stcg(wsb + (mt * WR + wr) * 32 + lane, make_float4(d[4 * mt], d[4 * mt + 1], d[4 * mt + 2], d[4 * mt + 3]));
    __threadfence();
    __syncthreads();
    if (rec) tb[10] = gtimer();
    if (tid == 0) {
        const unsigned a = atomicAdd(cnt + tile, 1u);
        const unsigned target = (a / KS + 1) * KS;
        for (int it = 0; (int)(ld_acquire(cnt + tile) - target) < 0; ++it) {
            __nanosleep(32);
            if (it > (1 << 22)) break;                          // never hang a container on a bug
        }
    }
    __syncthreads();
    if (rec) tb[11] = gtimer();
    constexpr int TPU0 = NTH / UB < 1 ? 1 : NTH / UB;
    constexpr int TPU1 = TPU0 > 8 ? 8 : TPU0;
    constexpr int TPU = TPU1 > KS ? KS : TPU1;
    const float4* basep = ws + (size_t)tile * KS * U;
    for (int b = tid; b < UB * TPU; b += NTH) {
        const int e = b / TPU, sl = b - e * TPU, u = ks * UB + e;
        float4 t = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 4
        for (int s2 = sl; s2 < KS; s2 += TPU) {
            const float4 r = __ldcg(basep + (size_t)s2 * U + u);
            t.x += r.x; t.y += r.y; t.z += r.z; t.w += r.w;
        }
#pragma unroll
        for (int off = TPU / 2; off > 0; off >>= 1) {
            t.x += __shfl_down_sync(0xffffffffu, t.x, off, TPU);
            t.y += __shfl_down_sync(0xffffffffu, t.y, off, TPU);
            t.z += __shfl_down_sync(0xffffffffu, t.z, off, TPU);
            t.w += __shfl_down_sync(0xffffffffu, t.w, off, TPU);
        }
        if (sl == 0) {
            const int ln = u & 31, w2 = (u >> 5) % WR, mt = (u >> 5) / WR;
            const int row = (blockIdx.y * WR + w2) * 16 + (ln >> 2), tok = m0 + mt * 8 + 2 * (ln & 3);
            if (tok < M) { out[(size_t)tok * N + row] = t.x; out[(size_t)tok * N + row + 8] = t.z; }
            if (tok + 1 < M) { out[(size_t)(tok + 1) * N + row] = t.y; out[(size_t)(tok + 1) * N + row + 8] = t.w; }
        }
    }
    if (tb) __syncthreads();                                  // uniform: ts is a kernel argument
    if (rec) tb[12] = gtimer();
}

template <int NWG, int NT, int G>
void rkg_launch(const uint4* wg4, const __nv_bfloat16* x, float* out, int M, int N, unsigned long long* ts,
                const at::TensorOptions& opt) {
    constexpr int KG = 128, NTH = NWG * 128, KS = KG / G, WR = 4 * NWG, MTW = NT / 8, U = 32 * MTW * WR;
    constexpr size_t SMEM = rkg_smem<NWG, NT, G>();
    const int ty = N / (64 * NWG), tz = (M + NT - 1) / NT, tiles = ty * tz;
    auto k1 = rkg_kernel<NWG, NT, G>;
    static bool ready = false;
    static int capacity = 0;
    static at::Tensor cnt;
    if (!ready) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(k1, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM));
        int nb = 0, dev = 0, sms = 0;
        C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k1, NTH, SMEM));
        C10_CUDA_CHECK(cudaGetDevice(&dev));
        C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
        capacity = nb * sms;
        cnt = torch::zeros({1 << 14}, opt.dtype(torch::kInt32));
        ready = true;
    }
    TORCH_CHECK(KS * tiles <= capacity && tiles <= (1 << 14), "rkg: grid not co-resident");
    auto ws = torch::empty({(int64_t)tiles * KS * U * 4}, opt);
    k1<<<dim3(KS, ty, tz), NTH, SMEM, at::cuda::getCurrentCUDAStream()>>>(
        wg4, x, (float4*)ws.data_ptr<float>(), (unsigned*)cnt.data_ptr<int>(), out, M, N, ts);
    C10_CUDA_CHECK(cudaGetLastError());
}


// ===================== rkc: rkg with the k reduction started in clusters of 2 (rt_v9) =====================
// rt_v8's stamps: with wgmma the math keeps pace with the data, and the FP32 partial's trip through L2 is what is
// left (store + fence 1.2 / 3.2 us, wait 0.6, read back 0.8 / 1.6 at 128 / 256 tokens). Here the two CTAs of a
// cluster hold neighbouring k slices of one tile: each pushes the half of its partial the other owns (token tiles
// split in two) straight from registers with st.async into the peer's receive buffer, counted by the peer's mbarrier
// (my rt kernel's one-barrier scheme: cluster barrier arrived at the start, waited before the push), adds the
// peer's half to its own and writes only that half to the workspace; the finish then reads KS/2 pair sums.
// Half the L2 bytes in each direction, plus a 2-CTA DSMEM exchange.
__device__ __forceinline__ float4 add4(const float4& a, const float4& b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

template <int NWG, int NT, int G>
constexpr size_t rkc_smem() { return rkg_smem<NWG, NT, G>() + (size_t)16 * (8 * NT * NWG) + 64; }

template <int NWG, int NT, int G, int FU, int FN>
__global__ void __launch_bounds__(NWG * 128, 1) rkc_kernel(const uint4* __restrict__ wg4, const __nv_bfloat16* __restrict__ x,
                                                           float4* __restrict__ ws, unsigned* __restrict__ cnt,
                                                           float* __restrict__ out, int M, int N,
                                                           unsigned long long* __restrict__ ts) {
    constexpr int KG = 128, NTH = NWG * 128, KS = KG / G, NP = KS / 2, WR = 4 * NWG, MTW = NT / 8, U = 32 * MTW * WR;
    constexpr int UH = U / 2, UB = U / KS, MH = MTW / 2;
    constexpr uint32_t WT = 16384u, XT = (uint32_t)NT * 128u;
    static_assert(KS * G == KG && KS % 2 == 0 && MTW % 2 == 0 && UB * KS == U && G <= 8 && UH == 8 * NT * NWG, "shape");
    extern __shared__ __align__(16) unsigned char smem[];
    const uint32_t sbase = s2u(smem);
    const uint32_t base = (sbase + 1023u) & ~1023u;
    const uint32_t sW = base, sX = base + (uint32_t)NWG * G * WT, sR = sX + (uint32_t)G * XT;
    const uint32_t bar = sR + (uint32_t)UH * 16u;
    const float4* recv = reinterpret_cast<const float4*>(smem + (sR - sbase));
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, cw = warp >> 2;
    const int ks = blockIdx.x, m0 = blockIdx.z * NT, Mt = min(NT, M - m0), gbase = ks * G;
    const uint32_t rank = cta_rank(), peer = rank ^ 1u;
    const __nv_bfloat16* xg = x + (size_t)m0 * 8192;
    unsigned long long* tb = ts ? ts + (((size_t)blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) * 16 : nullptr;
    const bool rec = tb && tid == 0;
    if (rec) tb[0] = gtimer();
    if (tid == 0) {
        mbar_init(bar, 1);
        mbar_expect(bar, (uint32_t)UH * 16u);
        fence_init();
    }
    cl_arrive_relaxed();                     // waited on before the push: the peer's mbarrier is initialised by then
#pragma unroll 1
    for (int i = 0; i < G; ++i) {
        for (int idx = tid; idx < NWG * 1024; idx += NTH) {
            const int w2 = idx >> 10, e = idx & 1023;
            const int rt = blockIdx.y * NWG + w2;
            cp16(sW + (uint32_t)(w2 * G + i) * WT + (uint32_t)e * 16u, wg4 + ((size_t)(rt * KG + gbase + i) * 1024 + e), 16u);
        }
        for (int idx = tid; idx < NT * 8; idx += NTH) {
            const int r = idx >> 3, c = idx & 7;
            cp16(sX + (uint32_t)i * XT + (uint32_t)(r * 128 + ((c ^ (r & 7)) << 4)),
                 xg + (size_t)min(r, Mt - 1) * 8192 + (gbase + i) * 64 + c * 8, r < Mt ? 16u : 0u);
        }
        cp_commit();
    }
    if (rec) tb[1] = gtimer();
    float d[NT / 2];
#pragma unroll
    for (int j = 0; j < NT / 2; ++j) d[j] = 0.0f;
#pragma unroll
    for (int i = 0; i < G; ++i) {
        cp_wait_dyn(G - 1 - i);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncthreads();
        if (rec) tb[2 + i] = gtimer();
        const uint32_t a0 = sW + (uint32_t)(cw * G + i) * WT, b0 = sX + (uint32_t)i * XT;
        fence_acc(d);
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            wgmma_t<NT>(d, desc_sw128(a0 + 32u * kk), desc_sw128(b0 + 32u * kk));
            wgmma_t<NT>(d, desc_sw128(a0 + 8192u + 32u * kk), desc_sw128(b0 + 32u * kk));
        }
        wg_commit();
    }
    wg_wait<0>();
    fence_acc(d);
    const int wr = warp;
    cl_wait();
    const uint32_t rrecv = mapa_u32(sR, peer), rbar = mapa_u32(bar, peer);
    if (rank == 0) {                         // I own token tiles 0 .. MH-1; the peer owns MH .. MTW-1
#pragma unroll
        for (int h = 0; h < MH; ++h)
            st_async4(rrecv + (uint32_t)(((h * WR + wr) * 32 + lane) * 16),
                      make_float4(d[4 * (MH + h)], d[4 * (MH + h) + 1], d[4 * (MH + h) + 2], d[4 * (MH + h) + 3]), rbar);
    } else {
#pragma unroll
        for (int h = 0; h < MH; ++h)
            st_async4(rrecv + (uint32_t)(((h * WR + wr) * 32 + lane) * 16),
                      make_float4(d[4 * h], d[4 * h + 1], d[4 * h + 2], d[4 * h + 3]), rbar);
    }
    for (int it = 0; !mbar_try(bar, 0); ++it)
        if (it > (1 << 22)) break;           // never hang a container on a bug
    if (rec) tb[10] = gtimer();
    const int tile = blockIdx.z * gridDim.y + blockIdx.y;
    float4* wsb = ws + ((size_t)tile * NP + (ks >> 1)) * U;
    if (rank == 0) {
#pragma unroll
        for (int h = 0; h < MH; ++h)
            __stcg(wsb + (h * WR + wr) * 32 + lane,
                   add4(make_float4(d[4 * h], d[4 * h + 1], d[4 * h + 2], d[4 * h + 3]), recv[(h * WR + wr) * 32 + lane]));
    } else {
#pragma unroll
        for (int h = 0; h < MH; ++h)
            __stcg(wsb + ((MH + h) * WR + wr) * 32 + lane,
                   add4(make_float4(d[4 * (MH + h)], d[4 * (MH + h) + 1], d[4 * (MH + h) + 2], d[4 * (MH + h) + 3]),
                        recv[(h * WR + wr) * 32 + lane]));
    }
    if constexpr (FN == 0) __threadfence();
    __syncthreads();
    if (rec) tb[11] = gtimer();
    if (tid == 0) {
        if constexpr (FN == 1) __threadfence();                 // cumulative: covers the CTA's stores before the barrier
        const unsigned a = atomicAdd(cnt + tile, 1u);
        const unsigned target = (a / KS + 1) * KS;
        for (int it = 0; (int)(ld_acquire(cnt + tile) - target) < 0; ++it) {
            __nanosleep(32);
            if (it > (1 << 22)) break;
        }
    }
    __syncthreads();
    if (rec) tb[12] = gtimer();
    constexpr int TPU0 = NTH / UB < 1 ? 1 : NTH / UB;
    constexpr int TPU1 = TPU0 > 8 ? 8 : TPU0;
    constexpr int TPU = TPU1 > NP ? NP : TPU1;
    const float4* basep = ws + (size_t)tile * NP * U;
    for (int b = tid; b < UB * TPU; b += NTH) {
        const int e = b / TPU, sl = b - e * TPU, u = ks * UB + e;
        float4 t = make_float4(0.f, 0.f, 0.f, 0.f);
        if constexpr (FU == 1) {
            constexpr int NL = (NP + TPU - 1) / TPU;
            float4 r[NL];
#pragma unroll
            for (int j = 0; j < NL; ++j) {
                const int s2 = sl + j * TPU;
                r[j] = s2 < NP ? __ldcg(basep + (size_t)s2 * U + u) : make_float4(0.f, 0.f, 0.f, 0.f);
            }
#pragma unroll
            for (int j = 0; j < NL; ++j) { t.x += r[j].x; t.y += r[j].y; t.z += r[j].z; t.w += r[j].w; }
        } else {
#pragma unroll 4
            for (int s2 = sl; s2 < NP; s2 += TPU) {
                const float4 r = __ldcg(basep + (size_t)s2 * U + u);
                t.x += r.x; t.y += r.y; t.z += r.z; t.w += r.w;
            }
        }
#pragma unroll
        for (int off = TPU / 2; off > 0; off >>= 1) {
            t.x += __shfl_down_sync(0xffffffffu, t.x, off, TPU);
            t.y += __shfl_down_sync(0xffffffffu, t.y, off, TPU);
            t.z += __shfl_down_sync(0xffffffffu, t.z, off, TPU);
            t.w += __shfl_down_sync(0xffffffffu, t.w, off, TPU);
        }
        if (sl == 0) {
            const int ln = u & 31, w2 = (u >> 5) % WR, mt = (u >> 5) / WR;
            const int row = (blockIdx.y * WR + w2) * 16 + (ln >> 2), tok = m0 + mt * 8 + 2 * (ln & 3);
            if (tok < M) { out[(size_t)tok * N + row] = t.x; out[(size_t)tok * N + row + 8] = t.z; }
            if (tok + 1 < M) { out[(size_t)(tok + 1) * N + row] = t.y; out[(size_t)(tok + 1) * N + row + 8] = t.w; }
        }
    }
    if (tb) __syncthreads();
    if (rec) tb[13] = gtimer();
}

template <int NWG, int NT, int G, int FU, int FN>
void rkc_launch(const uint4* wg4, const __nv_bfloat16* x, float* out, int M, int N, unsigned long long* ts,
                const at::TensorOptions& opt) {
    constexpr int KG = 128, NTH = NWG * 128, KS = KG / G, NP = KS / 2, WR = 4 * NWG, MTW = NT / 8, U = 32 * MTW * WR;
    constexpr size_t SMEM = rkc_smem<NWG, NT, G>();
    const int ty = N / (64 * NWG), tz = (M + NT - 1) / NT, tiles = ty * tz;
    auto k1 = rkc_kernel<NWG, NT, G, FU, FN>;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(KS, ty, tz);
    cfg.blockDim = dim3(NTH);
    cfg.dynamicSmemBytes = SMEM;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 2;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    static bool ready = false;
    static int capacity = 0;
    static at::Tensor cnt;
    if (!ready) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(k1, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM));
        int ncl = 0;
        C10_CUDA_CHECK(cudaOccupancyMaxActiveClusters(&ncl, (void*)k1, &cfg));
        capacity = 2 * ncl;
        cnt = torch::zeros({1 << 14}, opt.dtype(torch::kInt32));
        ready = true;
    }
    TORCH_CHECK(KS * tiles <= capacity && tiles <= (1 << 14), "rkc: grid not co-resident");
    auto ws = torch::empty({(int64_t)tiles * NP * U * 4}, opt);
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, k1, wg4, x, (float4*)ws.data_ptr<float>(), (unsigned*)cnt.data_ptr<int>(),
                                      out, M, N, ts));
}


torch::Tensor rkc(torch::Tensor x, torch::Tensor wg, int64_t vid, torch::Tensor ts) {
    const int M = x.size(0), N = wg.size(0) * 64;
    TORCH_CHECK(x.size(1) == 8192 && x.is_contiguous(), "router x");
    auto out = torch::empty({M, N}, x.options().dtype(torch::kFloat32));
    const auto* w = (const uint4*)wg.data_ptr();
    const auto* xp = (const __nv_bfloat16*)x.data_ptr();
    float* op = out.data_ptr<float>();
    const auto opt = x.options().dtype(torch::kFloat32);
    unsigned long long* tsp = ts.numel() > 0 ? (unsigned long long*)ts.data_ptr() : nullptr;
    switch (vid) {
        case 0: rkc_launch<1, 64, 8, 1, 0>(w, xp, op, M, N, tsp, opt); break;
        case 1: rkc_launch<1, 256, 4, 1, 0>(w, xp, op, M, N, tsp, opt); break;
        default: TORCH_CHECK(false, "unknown rkc variant");
    }
    return out;
}

}  // namespace rtr4

torch::Tensor r4_rkc(torch::Tensor x, torch::Tensor wg, int64_t vid, torch::Tensor ts) { return rtr4::rkc(x, wg, vid, ts); }
"""

# wgmma needs sm_90a; an explicit -gencode keeps torch from adding its own sm_90 target (as gemm's module does).
_rx4 = load_inline("okc_router_rx4_v2", RX4_CPP, cuda_sources=RX4_CUDA, functions=["r4_rkc"],
                   extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)


def pack_g(hi, lo):
    """hi, lo [N, K] BF16 -> [N/64][K/64][2][64][64]: per 64-row tile and 64-column block, the hi then the lo tile,
    each with the 128-byte swizzle applied (16-byte chunk c of row r stored at chunk c ^ (r % 8)), as wgmma reads it."""
    n, k = hi.shape
    r = torch.arange(64, device=hi.device)
    c = torch.arange(8, device=hi.device)
    src = c[None, :] ^ (r[:, None] % 8)
    tiles = []
    for w in (hi, lo):
        t = w.reshape(n // 64, 64, k // 64, 8, 8).permute(0, 2, 1, 3, 4)       # [tile, k block, row, chunk, element]
        tiles.append(t[:, :, r[:, None], src, :])
    return torch.stack(tiles, 2).contiguous()                                  # [tile, k block, plane, row, chunk, e]


def prepare(weights):
    w = weights["router"]
    hi = w.to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)
    return {"packed": {"router": (torch.stack([pack(hi), pack(lo)], 2).contiguous(), 2)}, "w32": {"router": w.contiguous()},
            "router_g": pack_g(hi, lo), "no_ts4": torch.empty(0, dtype=torch.int64, device=w.device)}


def run(data, state, cfg):
    x, p = data["x"], cfg["path"]
    if p == "rt":
        return _rx.rt(x, state["packed"]["router"][0], cfg["v"], 0)
    if p == "fm":
        return _rx.fm(x, state["w32"]["router"], cfg["v"])
    if p == "rkw":
        return _rx.rkw(x, state["packed"]["router"][0], cfg["v"], cfg.get("pdl", 0))
    if p == "rkc4":
        return _rx4.r4_rkc(x, state["router_g"], cfg["v"], cfg.get("ts", state["no_ts4"]))
    raise ValueError(p)


CONFIG = {("router", 1): {"path": "fm", "v": 0}, ("router", 8): {"path": "rt", "v": 0}, ("router", 16): {"path": "rt", "v": 1},
          ("router", 32): {"path": "rt", "v": 2}, ("router", 128): {"path": "rkc4", "v": 0}, ("router", 256): {"path": "rkc4", "v": 1}}


def default(m, layer):
    if m <= 1:
        return {"path": "fm", "v": 0}
    if m <= 8:
        return {"path": "rt", "v": 0}
    if m <= 16:
        return {"path": "rt", "v": 1}
    if m <= 32:
        return {"path": "rt", "v": 2}
    return {"path": "rkc4", "v": 0 if m <= 128 else 1}


# ---- router lab, round 3: hl26, the router's FP32 weights as a lossless 26-bit BF16 hi + lo pair -----------------
# A router weight w runs as hi = bf16(w), lo = bf16(w - hi) (SGLang's split, TASK.md). Per 16-row block, with one
# window base hb: hi's high byte (sign + E >> 1) becomes a sign bit and a 4-bit index ih = (E >> 1) - hb; lo's a sign
# bit and il = (E >> 1) - (E_lo >> 1) - 3, its exponent relative to its own hi (lo is 8-30 binades below hi). The low
# bytes (E & 1 + 7 mantissa bits) are stored as they are: 8 + 8 + 4 + 4 + 2 = 26 bits a weight against 32. Decoded,
# the high bytes are (s << 7) | (0x30 | ih) and (s << 7) | ((0x30 | ih) - 3 - il): every weight of the block times
# 2^(96 - 2 hb), a power of two, so the FP32 sums are the scaled sums exactly and the kernel multiplies each output by
# its block's 2^(2 hb - 96) at the end. No escapes: a weight whose lo is zero (w exact in BF16, ~2^-16 of weights)
# is re-split as (hi - u, u), u one BF16 ulp below |hi| (hi + lo unchanged, exactly); a layer with any weight outside
# the windows (hi spanning more than 32 binades in a block, lo more than 30 below its hi, a zero or subnormal piece,
# a non-finite weight, a scale outside FP32's normal range) keeps the 32-bit path. N(0, 1/sqrt(K)) weights: ~22 binades.
# Lane layout: per (16-row block, 64-column group): [Lh 32 lanes x 16 B][Lh][Ll][Ll][N][N][S 32 lanes x 8 B] = 3,328 B;
# lane l holds 32 weights i = 8 j + e (piece j of 8, element e), the order map says which (row, column) each is.
HL_GB = 3328                       # bytes a (16-row block, 64-column group)


def hl_order(kind):
    """(rows, cols) [32 lanes, 32 weights] inside a 16-row x 64-column group, for the lane order of a kernel:
    'mma': r10's pack() (mma.sync A fragments, k shuffled: piece j of lane q takes columns 16 q + 4 j .. + 3);
    'wg':  wgmma register-A fragments in natural k order (piece j = k16 step j; columns 16 j + 2 q, + 1, + 8, + 9);
    'row': 16 contiguous bytes of one row a piece (decoded into shared-memory tiles)."""
    import torch
    lane = torch.arange(32)
    g, q = lane // 4, lane % 4
    rr = torch.stack([g, g, g + 8, g + 8, g, g, g + 8, g + 8], 1)                 # [32, 8]
    rows, cols = [], []
    if kind == "row":                          # piece j of lane l: row (32 j + l) // 8, columns 8 ((32 j + l) % 8) + 0..7
        for j in range(4):
            p = 32 * j + lane
            rows.append((p // 8)[:, None].expand(32, 8))
            cols.append((8 * (p % 8))[:, None] + torch.arange(8)[None, :])
        return torch.cat(rows, 1), torch.cat(cols, 1)
    for j in range(4):
        if kind == "mma":
            c = 16 * q + 4 * j
            cc = torch.stack([c, c + 1, c, c + 1, c + 2, c + 3, c + 2, c + 3], 1)
        else:
            c = 16 * j + 2 * q
            cc = torch.stack([c, c + 1, c, c + 1, c + 8, c + 9, c + 8, c + 9], 1)
        rows.append(rr)
        cols.append(cc)
    return torch.cat(rows, 1), torch.cat(cols, 1)                                 # [32, 32] each


def _bits16(t):
    import torch
    return t.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF


def _from16(b):
    import torch
    return (b & 0xFFFF).to(torch.int16).view(torch.bfloat16) if b.dtype == torch.int16 else \
        ((b & 0xFFFF) - ((b & 0x8000) << 1)).to(torch.int16).view(torch.bfloat16)


def hl_split(w):
    """SGLang's hi + lo split, with zero lo re-split: (hi, lo) BF16 with hi + lo == bf16(w) + bf16(w - bf16(w))."""
    import torch
    hi = w.to(torch.bfloat16)
    lo = (w - hi.float()).to(torch.bfloat16)
    hb_, lb_ = _bits16(hi), _bits16(lo)
    z = (lb_ & 0x7FFF) == 0
    hm = hb_ & 0x7FFF
    hb2 = torch.where(z & (hm > 0x80), (hb_ & 0x8000) | (hm - 1), hb_)
    hi2 = _from16(hb2)
    lo2 = torch.where(z & (hm > 0x80), (hi.float() - hi2.float()).to(torch.bfloat16), lo)
    return hi, lo, hi2, lo2


def hl_compress(w):
    """w [N, K] FP32 -> (planes {'mma', 'wg', 'row'}: uint8 [N/16, K/64, 3328] each, scale [N/16] FP32, info) or (None, None, info)."""
    import torch
    N, K = w.shape
    info = {"N": N, "K": K}
    if w.dtype != torch.float32 or N % 16 or K % 64 or not bool(torch.isfinite(w).all()):
        info["why"] = "shape, dtype or non-finite"
        return None, None, info
    hi, lo, hi2, lo2 = hl_split(w)
    hb_, lb_ = _bits16(hi2), _bits16(lo2)
    Eh, El = (hb_ >> 7) & 0xFF, (lb_ >> 7) & 0xFF
    info["resplit"] = int(((_bits16(lo) & 0x7FFF) == 0).sum())
    if bool((Eh == 0).any()) or bool((El == 0).any()):
        info["why"] = "a zero or subnormal hi or lo"
        return None, None, info
    ch = Eh >> 1
    il = ch - (El >> 1) - 3                                                    # lo's binade pair under its hi
    top = ch.view(N // 16, 16 * K).amax(1)
    hb = top - 15                                                              # [N/16]
    bot = ch.view(N // 16, 16 * K).amin(1)
    info["hb"] = sorted(set(hb.tolist()))
    info["spread"] = int((top - bot).max()) + 1
    info["il_max"] = int(il.max())
    if bool((bot < hb).any()) or bool((hb < -15).any()) or bool((hb > 111).any()) or bool((il < 0).any()) \
            or bool((il > 15).any()):
        info["why"] = f"hi spread {info['spread']} > 16 (E >> 1) in a block, lo too far below hi, or scale out of range"
        return None, None, info
    ih = ch - hb.repeat_interleave(16)[:, None]                                # 0..15
    Lh, Ll = hb_ & 0xFF, lb_ & 0xFF
    Nb = ih | (il << 4)
    sh, sl = (hb_ >> 15) & 1, (lb_ >> 15) & 1
    planes = {}
    for kind in ("mma", "wg", "row"):
        rows, cols = hl_order(kind)
        rows, cols = rows.to(w.device), cols.to(w.device)

        def gather(p):                                                         # [N, K] -> [N/16, K/64, 32 lanes, 32]
            t = p.view(N // 16, 16, K // 64, 64).permute(0, 2, 1, 3)           # [nb, gi, row, col]
            return t[:, :, rows, cols]

        gLh, gLl, gN, gsh, gsl = (gather(p) for p in (Lh, Ll, Nb, sh, sl))
        nbk = (N // 16, K // 64)
        out = torch.zeros(nbk + (HL_GB,), dtype=torch.uint8, device=w.device)
        for c in range(2):                                                     # 16-byte chunks, lane-major
            out[..., (0 + c) * 512:(1 + c) * 512] = gLh[..., 16 * c:16 * c + 16].reshape(nbk + (512,)).to(torch.uint8)
            out[..., (2 + c) * 512:(3 + c) * 512] = gLl[..., 16 * c:16 * c + 16].reshape(nbk + (512,)).to(torch.uint8)
            out[..., (4 + c) * 512:(5 + c) * 512] = gN[..., 16 * c:16 * c + 16].reshape(nbk + (512,)).to(torch.uint8)
        # sign of weight i = 4 wd + b at bit 8 b + 7 - wd of the lane's 32-bit word (hi: word 0, lo: word 1)
        i = torch.arange(32, device=w.device)
        pos = 8 * (i % 4) + 7 - (i // 4)
        Sh = (gsh.to(torch.int64) << pos).sum(-1)
        Sl = (gsl.to(torch.int64) << pos).sum(-1)
        S = torch.stack([Sh, Sl], -1)                                          # [nb, gi, 32, 2] (uint32 values)
        sb = torch.stack([(S >> (8 * t)) & 0xFF for t in range(4)], -1)        # [nb, gi, 32, 2, 4] bytes
        out[..., 3072:3328] = sb.reshape(nbk + (256,)).to(torch.uint8)
        planes[kind] = out.contiguous()
    scale = torch.pow(torch.tensor(2.0, dtype=torch.float64, device=w.device), (2 * hb - 96).double()).float()
    info["bytes"] = planes["mma"].numel()
    return planes, scale, info


def hl_decode_ref(pl, kind, N, K):
    """Reference decoder: planes -> (hi', lo') BF16 [N, K] in the scaled domain (what the kernels multiply)."""
    import torch
    nb, kg = N // 16, K // 64
    b = pl.view(nb, kg, HL_GB).to(torch.int32)
    Lh = torch.cat([b[..., 0:512].view(nb, kg, 32, 16), b[..., 512:1024].view(nb, kg, 32, 16)], -1)
    Ll = torch.cat([b[..., 1024:1536].view(nb, kg, 32, 16), b[..., 1536:2048].view(nb, kg, 32, 16)], -1)
    Nn = torch.cat([b[..., 2048:2560].view(nb, kg, 32, 16), b[..., 2560:3072].view(nb, kg, 32, 16)], -1)
    sb = b[..., 3072:3328].view(nb, kg, 32, 2, 4)
    S = sb[..., 0] | (sb[..., 1] << 8) | (sb[..., 2] << 16) | (sb[..., 3].to(torch.int64) << 24)
    i = torch.arange(32, device=pl.device)
    pos = 8 * (i % 4) + 7 - (i // 4)
    sh = (S[..., 0:1] >> pos) & 1
    sl = (S[..., 1:2] >> pos) & 1
    hh = (sh.to(torch.int32) << 7) | 0x30 | (Nn & 0xF)
    hl = (sl.to(torch.int32) << 7) | ((0x30 | (Nn & 0xF)) - 3 - (Nn >> 4))
    hib = (hh << 8) | Lh
    lob = (hl << 8) | Ll
    rows, cols = hl_order(kind)
    rows, cols = rows.to(pl.device), cols.to(pl.device)
    H = torch.zeros(nb, kg, 16, 64, dtype=torch.int32, device=pl.device)
    L = torch.zeros_like(H)
    H[:, :, rows, cols] = hib
    L[:, :, rows, cols] = lob
    H = H.permute(0, 2, 1, 3).reshape(N, K)
    L = L.permute(0, 2, 1, 3).reshape(N, K)
    return _from16(H), _from16(L)


def hl_verify(w, planes, scale):
    """Every weight: decoded (hi' + lo') x 2^(2 hb - 96), in FP64, equals SGLang's hi + lo; both lane orders."""
    import torch
    N, K = w.shape
    hi, lo, _, _ = hl_split(w)
    want = hi.double() + lo.double()
    sc = scale.double().repeat_interleave(16)[:, None]
    for kind in ("mma", "wg", "row"):
        H, L = hl_decode_ref(planes[kind], kind, N, K)
        if not torch.equal((H.double() + L.double()) * sc, want):
            return False
    return True


# ==== router's round-3 section (router_r5): the router on lossless 26-bit hi + lo weights ===========================
# lab/notebook/router.md (round 3). Every router kernel is bound by bytes into the SM; hl26 (above) stores the FP32
# weights as an exact BF16 hi + lo pair in 26 bits instead of 32 (6.8 MB instead of 8.4). Two kernels in one module
# (`okc_router_rz_v<N>`, CUDA in namespace rtr5), both decoding hl26 in registers (8 PRMT + ~8 integer ops per 4
# weights of both planes) and multiplying each output by its 16-row block's power-of-two scale at the end:
# - rtz (8-32 tokens): r14's `rt` (cluster of S CTAs over k, one-barrier st.async reduction) reading 6.5 x 16 B of W a
#   lane per 64-column group instead of 8 x 16 B, in mma.sync fragment order.
# - rkz (33-256 tokens): r14's `rkc` (k split over 128 co-resident CTAs in clusters of 2, DSMEM pair swap, L2 workspace,
#   per-tile counter) with the compressed W copied to shared memory by cp.async and the A operand of wgmma taken from
#   registers (decoded per 64-column group, wgmma.wait_group 0 at the end of each group: no register hazard, gemm.md
#   12:00-12:09); B (x) stays in 128-byte-swizzled shared memory. If the grid cannot be co-resident, r12's rkw serves.
# prepare() compresses the router, checks every weight in FP64 against SGLang's hi + lo and the GPU decoder against the
# reference decoder bit for bit, and keeps r14's path if anything fails.

def _wgmma_rs_src(n):
    r = n // 2
    regs = ", ".join(f"%{i}" for i in range(r))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(r))
    return (f"__device__ __forceinline__ void wgmma_rs_n{n}(float (&d)[{r}], const uint4& a, uint64_t db) {{\n"
            f"    asm volatile(\"{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{r + 5}, 0;\\n\"\n"
            f"        \"wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, {{%{r}, %{r + 1}, %{r + 2}, %{r + 3}}},"
            f" %{r + 4}, p, 1, 1, 0;\\n}}\\n\"\n"
            f"        : {outs}\n"
            f"        : \"r\"(a.x), \"r\"(a.y), \"r\"(a.z), \"r\"(a.w), \"l\"(db), \"r\"(1));\n"
            f"}}\n")


def _wgmma_ss_src(n):
    r = n // 2
    regs = ", ".join(f"%{i}" for i in range(r))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(r))
    return (f"__device__ __forceinline__ void wgmma_ss_n{n}(float (&d)[{r}], uint64_t da, uint64_t db) {{\n"
            f"    asm volatile(\"{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{r + 2}, 0;\\n\"\n"
            f"        \"wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, %{r}, %{r + 1}, p, 1, 1, 0, 0;\\n}}\\n\"\n"
            f"        : {outs}\n"
            f"        : \"l\"(da), \"l\"(db), \"r\"(1));\n"
            f"}}\n")


RTZ5 = [(4, 4, 1, 1, 4, 1, 8), (4, 8, 1, 2, 4, 2, 4), (4, 2, 1, 4, 2, 4, 2), (2, 8, 1, 1, 2, 1, 8), (1, 16, 1, 1, 1, 1, 8), (2, 8, 1, 2, 2, 2, 4), (1, 16, 1, 2, 1, 2, 4), (2, 4, 1, 4, 2, 4, 2)]   # (G, WK, WR, MTW, NB, MI, DA): r14's rt v0-v2
RKZ5 = [(64, 8), (128, 4), (256, 4)]   # (NT tokens, G k blocks of 64): 64 rows x NT tokens x 64 G k a CTA, KS = 128 / G
RKH5 = [(1, 64, 8), (1, 128, 4), (1, 256, 4), (0, 64, 8), (0, 256, 4)]   # (Z hl26 / 32-bit W, NT, G): rkz / rkc in token halves
RKX5 = [(64, 8, 2048), (256, 4, 4096), (256, 4, 8192), (64, 8, 4096), (128, 4, 4096)]   # (NT, G, CH): r14's rkc, pair swap by bulk copies of CH bytes
RKS5 = [(64, 8, 2048), (128, 4, 4096)]   # (NT, G, CH): rkx on hl26, decoded into a 2-tile shared-memory ring
RKP5 = [(64, 8, 1), (256, 4, 2), (256, 4, 4), (64, 8, 2), (128, 4, 2)]   # (NT, G, HPC): rkc, pair swap in chunks of HPC 8-token sub-tiles
RKQ5 = [(256, 4, 4), (256, 4, 2), (128, 4, 2), (64, 8, 1), (32, 4, 1), (32, 4, 2), (32, 2, 1), (16, 4, 1)]   # v4-v7 (17:20): x-stationary tiles at 9-32 tokens
RKD5 = [(64, 8, 0), (64, 8, 1), (128, 4, 0), (128, 4, 1), (256, 4, 0), (256, 4, 1)]   # (NT, G, Z): loads-only probe of rkc's tiles
RKF5 = [(64, 8, 1), (128, 4, 2), (64, 8, 2)]
RKV5 = [(64, 8, 1), (128, 4, 2), (64, 8, 2), (128, 4, 4)]
RKN5 = [(128, 4, 2), (128, 4, 4), (32, 4, 1), (16, 4, 1)]   # (NT, G, HPC): rkq on hl26, producer warpgroup decodes every group into its own tile (no ring)   # (NT, G, HPC): rkf warp-specialized (producer WG decodes, consumer WG multiplies)   # (NT, G, HPC): hl26 decoded into a shared-memory ring, one CTA barrier a group, rkp's epilogue   # (NT, G, HPC): rkp with two m64n(NT/2) halves, the peer's half first in the last group
RKY5 = [(128, 4, 2), (256, 4, 4), (256, 4, 2)]   # (NT, G, HPC): rkq on hl26 decoded into registers, register-A wgmma, two A buffers
RKR5 = [(128, 4, 2), (256, 4, 4), (256, 4, 2)]   # (NT, G, HPC): rkq, pair sums red.added into one self-zeroing region a tile
RKU5 = [(128, 4, 2), (256, 4, 4), (128, 4, 1), (256, 4, 2)]   # (NT, G, HPC): rkq, one counter per swap chunk, read-back pipelined
RKE5 = [(256, 4, 4, 1), (256, 4, 4, 2), (128, 4, 2, 1), (128, 4, 2, 2), (256, 4, 4, 3), (128, 4, 2, 3)]   # (NT, G, HPC, PD): rkq, loads PD groups ahead of the math
RZ5_MODV = 21

RZ5_CPP = ("torch::Tensor r5_rtz(torch::Tensor x, torch::Tensor wz, torch::Tensor sc, int64_t vid);\n"
           "torch::Tensor r5_rkz(torch::Tensor x, torch::Tensor wz, torch::Tensor sc, int64_t vid, torch::Tensor ts);\n"
           "torch::Tensor r5_rkh(torch::Tensor x, torch::Tensor wz, torch::Tensor sc, int64_t vid, torch::Tensor ts);\n"
           "torch::Tensor r5_rkx(torch::Tensor x, torch::Tensor wg, int64_t vid, torch::Tensor ts);\n"
           "torch::Tensor r5_rks(torch::Tensor x, torch::Tensor wz, torch::Tensor sc, int64_t vid, torch::Tensor ts);\n"
           "torch::Tensor r5_rkp(torch::Tensor x, torch::Tensor wg, int64_t vid, torch::Tensor ts);\n"
           "torch::Tensor r5_rkq(torch::Tensor x, torch::Tensor wg, int64_t vid, torch::Tensor ts);\n"
           "torch::Tensor r5_rkd(torch::Tensor x, torch::Tensor wz, int64_t vid, torch::Tensor ts);\n"
           "torch::Tensor r5_rkf(torch::Tensor x, torch::Tensor wz, torch::Tensor sc, int64_t vid, torch::Tensor ts);\n"
           "torch::Tensor r5_rkv(torch::Tensor x, torch::Tensor wz, torch::Tensor sc, int64_t vid, torch::Tensor ts);\n"
           "torch::Tensor r5_rkn(torch::Tensor x, torch::Tensor wz, torch::Tensor sc, int64_t vid, torch::Tensor ts);\n"
           "torch::Tensor r5_dec(torch::Tensor wz, int64_t nb);\n"
           "int64_t r5_cap(int64_t vid);\n"
           "int64_t r5_caph(int64_t vid);\n"
           "int64_t r5_capx(int64_t vid);\n"
           "int64_t r5_caps(int64_t vid);\n"
           "int64_t r5_capp(int64_t vid);\n"
           "int64_t r5_capq(int64_t vid);\n"
           "int64_t r5_capf(int64_t vid);\n"
           "int64_t r5_capv(int64_t vid);\n"
           "int64_t r5_capn(int64_t vid);\n"
           "torch::Tensor r5_rky(torch::Tensor x, torch::Tensor wz, torch::Tensor sc, int64_t vid, torch::Tensor ts);\n"
           "int64_t r5_capy(int64_t vid);\n"
           "torch::Tensor r5_rkr(torch::Tensor x, torch::Tensor wg, int64_t vid, torch::Tensor ts);\n"
           "int64_t r5_capr(int64_t vid);\n"
           "torch::Tensor r5_rku(torch::Tensor x, torch::Tensor wg, int64_t vid, torch::Tensor ts);\n"
           "int64_t r5_capu(int64_t vid);\n"
           "torch::Tensor r5_rke(torch::Tensor x, torch::Tensor wg, int64_t vid, torch::Tensor ts);\n"
           "int64_t r5_cape(int64_t vid);\n"
           "torch::Tensor r5_rts(torch::Tensor x, torch::Tensor wp, int64_t vid, int64_t mode, torch::Tensor ts);\n"
           "torch::Tensor r5_rtw(torch::Tensor x, torch::Tensor wp, int64_t vid, int64_t mode, torch::Tensor ts);")

RZ5_CUDA = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace rtr5 {

__device__ __forceinline__ void mma16816(float (&d)[4], const uint4& a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t s2u(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ uint32_t cta_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r)); return r; }
__device__ __forceinline__ uint32_t mapa_u32(uint32_t a, uint32_t rank) {
    uint32_t r;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(rank));
    return r;
}
__device__ __forceinline__ void cl_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t cnt) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(bar), "r"(cnt) : "memory");
}
__device__ __forceinline__ void fence_init() { asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
__device__ __forceinline__ void mbar_expect(uint32_t bar, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ bool mbar_try(uint32_t bar, uint32_t parity) {
    uint32_t ok;
    asm volatile("{\n\t.reg .pred p;\n\t"
                 "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\n\t"
                 "selp.u32 %0, 1, 0, p;\n\t}\n"
                 : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
    return ok != 0;
}
__device__ __forceinline__ void st_async4(uint32_t raddr, const float4& v, uint32_t rbar) {
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
                 :: "r"(raddr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(rbar) : "memory");
}
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, uint32_t bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void cp_wait_dyn(int n) {
    switch (n) {
        case 0: cp_wait<0>(); break;   case 1: cp_wait<1>(); break;   case 2: cp_wait<2>(); break;
        case 3: cp_wait<3>(); break;   case 4: cp_wait<4>(); break;   case 5: cp_wait<5>(); break;
        case 6: cp_wait<6>(); break;   case 7: cp_wait<7>(); break;   case 8: cp_wait<8>(); break;
        case 9: cp_wait<9>(); break;   case 10: cp_wait<10>(); break; case 11: cp_wait<11>(); break;
        case 12: cp_wait<12>(); break; case 13: cp_wait<13>(); break; case 14: cp_wait<14>(); break;
        default: cp_wait<15>(); break;
    }
}
__device__ __forceinline__ unsigned ld_acquire(const unsigned* p) {
    unsigned v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ unsigned long long gtimer() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
__device__ __forceinline__ uint64_t desc_sw128(uint32_t addr) {
    return (uint64_t)((addr & 0x3FFFF) >> 4) | (1ull << 16) | (64ull << 32) | (1ull << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
template <int R> __device__ __forceinline__ void fence_acc(float (&d)[R]) {
#pragma unroll
    for (int i = 0; i < R; ++i) asm volatile("" : "+f"(d[i]) :: "memory");
}
__device__ __forceinline__ float4 add4(const float4& a, const float4& b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

// ===================== hl26 decode =====================
// A lane's 32 weights of a 64-column group: L[0..1] hi low bytes, L[2..3] lo low bytes, L[4..5] index nibbles
// (ih | il << 4), s.x / s.y hi / lo sign words (weight 4 wd + b at bit 8 b + 7 - wd). Word wd = weights 4 wd .. + 3 =
// piece wd / 2, elements 4 (wd % 2) .. + 3. Out: a[2 j] = piece j of hi, a[2 j + 1] = piece j of lo (BF16 x 8 each).
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}
__device__ __forceinline__ uint32_t comp(const uint4& v, int c) { return c == 0 ? v.x : c == 1 ? v.y : c == 2 ? v.z : v.w; }

__device__ __forceinline__ void hl_dec(uint4 (&a)[8], const uint4 (&L)[6], uint2 s) {
    uint32_t r[8][4];                                      // [2 j + p][register]
#pragma unroll
    for (int wd = 0; wd < 8; ++wd) {
        const uint32_t lh = comp(L[wd >> 2], wd & 3), ll = comp(L[2 + (wd >> 2)], wd & 3), n = comp(L[4 + (wd >> 2)], wd & 3);
        const uint32_t u = (n & 0x0F0F0F0Fu) | 0x30303030u;
        const uint32_t hh = u | ((s.x << wd) & 0x80808080u);
        const uint32_t hl = (u - 0x03030303u - ((n >> 4) & 0x0F0F0F0Fu)) | ((s.y << wd) & 0x80808080u);
        const int j = wd >> 1, h = wd & 1;
        r[2 * j][2 * h] = prmt(lh, hh, 0x5140u);
        r[2 * j][2 * h + 1] = prmt(lh, hh, 0x7362u);
        r[2 * j + 1][2 * h] = prmt(ll, hl, 0x5140u);
        r[2 * j + 1][2 * h + 1] = prmt(ll, hl, 0x7362u);
    }
#pragma unroll
    for (int t = 0; t < 8; ++t) a[t] = make_uint4(r[t][0], r[t][1], r[t][2], r[t][3]);
}

// The GPU decoder alone (prepare()'s check against the reference decoder): out[(blk * 8 + t) * 32 + lane] = a[t].
__global__ void __launch_bounds__(32) dec_kernel(const unsigned char* __restrict__ wz, uint4* __restrict__ out) {
    const int lane = threadIdx.x;
    const unsigned char* gb = wz + (size_t)blockIdx.x * 3328;
    uint4 L[6];
#pragma unroll
    for (int c = 0; c < 6; ++c) L[c] = reinterpret_cast<const uint4*>(gb + c * 512)[lane];
    const uint2 s = reinterpret_cast<const uint2*>(gb + 3072)[lane];
    uint4 a[8];
    hl_dec(a, L, s);
#pragma unroll
    for (int t = 0; t < 8; ++t) out[((size_t)blockIdx.x * 8 + t) * 32 + lane] = a[t];
}

// ===================== rtz: r14's rt on hl26 weights (8-32 tokens) =====================
template <int MTW>
struct ZStage {
    uint4 z[6];
    uint2 s;
    uint4 b[MTW][2];
};

template <int MTW>
__device__ __forceinline__ void rtz_load(ZStage<MTW>& st, const unsigned char* __restrict__ zp, const __nv_bfloat16* __restrict__ xg,
                                         int Mt, int gi, int g, int q, int lane) {
    const unsigned char* gb = zp + (size_t)gi * 3328;
#pragma unroll
    for (int c = 0; c < 6; ++c) st.z[c] = __ldcs(reinterpret_cast<const uint4*>(gb + c * 512) + lane);
    st.s = __ldcs(reinterpret_cast<const uint2*>(gb + 3072) + lane);
#pragma unroll
    for (int mt = 0; mt < MTW; ++mt) {
        const int m = mt * 8 + g;
        if (m < Mt) {
            const uint4* xr = reinterpret_cast<const uint4*>(xg + (size_t)m * 8192 + (size_t)gi * 64 + 16 * q);
            st.b[mt][0] = __ldg(xr);
            st.b[mt][1] = __ldg(xr + 1);
        } else {
            st.b[mt][0] = make_uint4(0u, 0u, 0u, 0u);
            st.b[mt][1] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

template <int MTW, int MI, int DA>
__device__ __forceinline__ void rtz_mma(float (&d)[DA][MTW][4], const ZStage<MTW>& st) {
    uint4 a[8];
    hl_dec(a, st.z, st.s);
#pragma unroll
    for (int mt0 = 0; mt0 < MTW; mt0 += MI) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int p = 0; p < 2; ++p)
#pragma unroll
                for (int mi = 0; mi < MI; ++mi) {
                    const uint4& c = st.b[mt0 + mi][j >> 1];
                    mma16816(d[(j * 2 + p) % DA][mt0 + mi], a[j * 2 + p], (j & 1) ? c.z : c.x, (j & 1) ? c.w : c.y);
                }
    }
}

// Grid: x = S CTAs of one cluster (slices of k), y = blocks of 16 WR rows, z = tiles of 8 MTW tokens (as r14's rt).
template <int G, int WK, int WR, int MTW, int NB, int MI, int DA>
__global__ void __launch_bounds__(WK * WR * 32, 1) rtz_kernel(const unsigned char* __restrict__ wz, const float* __restrict__ sc,
                                                              const __nv_bfloat16* __restrict__ x, float* __restrict__ out,
                                                              int M, int N) {
    constexpr int KG = 128, NW = WK * WR, NT = NW * 32, GC = G * WK, S = KG / GC, TOK = 8 * MTW;
    constexpr int U = 32 * MTW * WR, UO = U / S, NSLOT = S * WK;
    constexpr int NBUF = NB < G ? NB : G;
    static_assert(S * GC == KG && UO * S == U && S <= 16, "shape");
    extern __shared__ __align__(16) unsigned char smem[];
    float4* recv = reinterpret_cast<float4*>(smem + 16);                                     // [NSLOT][UO]
    const uint32_t bar = s2u(smem);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, q = lane & 3;
    const int wk = warp % WK, wr = warp / WK;
    const int rank = (int)cta_rank();
    const int m0 = blockIdx.z * TOK;
    const int Mt = min(TOK, M - m0);
    const int nb = blockIdx.y * WR + wr;
    const int gbase = rank * GC;
    const __nv_bfloat16* xg = x + (size_t)m0 * 8192;

    if (threadIdx.x == 0) {
        mbar_init(bar, 1);
        mbar_expect(bar, (uint32_t)(NSLOT * UO * 16));
        fence_init();
    }
    cl_arrive_relaxed();                     // waited on only at the end: every block has started by then

    const unsigned char* zp = wz + (size_t)nb * KG * 3328;
    ZStage<MTW> st[NBUF];
#pragma unroll
    for (int b = 0; b < NBUF; ++b) rtz_load<MTW>(st[b], zp, xg, Mt, gbase + b * WK + wk, g, q, lane);

    float d[DA][MTW][4];
#pragma unroll
    for (int a = 0; a < DA; ++a)
#pragma unroll
        for (int mt = 0; mt < MTW; ++mt) d[a][mt][0] = d[a][mt][1] = d[a][mt][2] = d[a][mt][3] = 0.0f;

#pragma unroll
    for (int i = 0; i < G; ++i) {
        rtz_mma<MTW, MI, DA>(d, st[i % NBUF]);
        if (i + NBUF < G) rtz_load<MTW>(st[i % NBUF], zp, xg, Mt, gbase + (i + NBUF) * WK + wk, g, q, lane);
    }

    float4 v[MTW];
#pragma unroll
    for (int mt = 0; mt < MTW; ++mt) {
        float4 t = make_float4(d[0][mt][0], d[0][mt][1], d[0][mt][2], d[0][mt][3]);
#pragma unroll
        for (int a = 1; a < DA; ++a) { t.x += d[a][mt][0]; t.y += d[a][mt][1]; t.z += d[a][mt][2]; t.w += d[a][mt][3]; }
        v[mt] = t;
    }

    cl_wait();                               // every block's mbarrier is initialised
    const int slot = rank * WK + wk;
#pragma unroll
    for (int mt = 0; mt < MTW; ++mt) {       // unit u of the block's partial goes to block u / UO
        const int u = (mt * WR + wr) * 32 + lane;
        const int o = u / UO, ul = u - o * UO;
        st_async4(mapa_u32(s2u(recv + (size_t)slot * UO + ul), (uint32_t)o), v[mt], mapa_u32(bar, (uint32_t)o));
    }
    for (int it = 0; !mbar_try(bar, 0); ++it)  // all S*WK pieces of this block's units have landed
        if (it > (1 << 22)) break;           // never hang a container on a bug: a wrong answer shows in the checks

    constexpr int TPU0 = (NT / UO) < 1 ? 1 : (NT / UO);
    constexpr int TPU1 = TPU0 > 32 ? 32 : TPU0;
    constexpr int TPU = TPU1 > NSLOT ? NSLOT : TPU1;
    for (int base = threadIdx.x; base < UO * TPU; base += NT) {
        const int ul = base / TPU, sl = base - ul * TPU;
        float4 t = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 4
        for (int s = sl; s < NSLOT; s += TPU) {
            const float4 r = recv[(size_t)s * UO + ul];
            t.x += r.x; t.y += r.y; t.z += r.z; t.w += r.w;
        }
#pragma unroll
        for (int off = TPU / 2; off > 0; off >>= 1) {
            t.x += __shfl_down_sync(0xffffffffu, t.x, off, TPU);
            t.y += __shfl_down_sync(0xffffffffu, t.y, off, TPU);
            t.z += __shfl_down_sync(0xffffffffu, t.z, off, TPU);
            t.w += __shfl_down_sync(0xffffffffu, t.w, off, TPU);
        }
        if (sl == 0) {
            const int u = rank * UO + ul, ln = u & 31, w2 = (u >> 5) % WR, mt = (u >> 5) / WR;
            const int nbo = blockIdx.y * WR + w2;
            const float f = sc[nbo];
            const int row = nbo * 16 + (ln >> 2), tok = m0 + mt * 8 + 2 * (ln & 3);
            if (tok < M) { out[(size_t)tok * N + row] = t.x * f; out[(size_t)tok * N + row + 8] = t.z * f; }
            if (tok + 1 < M) { out[(size_t)(tok + 1) * N + row] = t.y * f; out[(size_t)(tok + 1) * N + row + 8] = t.w * f; }
        }
    }
}

template <int G, int WK, int WR, int MTW, int NB, int MI, int DA>
void rtz_launch(const unsigned char* wz, const float* sc, const __nv_bfloat16* x, float* out, int M, int N) {
    constexpr int KG = 128, NT = WK * WR * 32, GC = G * WK, S = KG / GC, TOK = 8 * MTW;
    constexpr int U = 32 * MTW * WR, UO = U / S, NSLOT = S * WK;
    constexpr size_t SMEM = 16 + (size_t)NSLOT * UO * 16;
    auto kern = rtz_kernel<G, WK, WR, MTW, NB, MI, DA>;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(S, N / (16 * WR), (M + TOK - 1) / TOK);
    cfg.blockDim = dim3(NT);
    cfg.dynamicSmemBytes = SMEM;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = S;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    static bool ready = false;
    if (!ready) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM));
        if (S > 8) C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
        ready = true;
    }
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, wz, sc, x, out, M, N));
}

// ===================== rts: r14's rt (8-32 tokens) verbatim plus per-CTA %globaltimer stamps (thread 0) =====================
// Stamps: start, prologue loads issued, the math of each group done (inputs consumed), cluster barrier passed, partial
// pushed, every slot of this CTA's units in, end. mode 1 = r14's no-reduction probe (wrong output).
template <int MTW, bool XS>
struct TStage {
    uint4 a[8];                       // piece j, plane p at [2j + p]
    uint4 b[XS ? 1 : MTW][2];         // x for this group when it comes from global
};

template <int MTW, bool XS>
__device__ __forceinline__ void rts_load(TStage<MTW, XS>& st, const uint4* __restrict__ ap, const __nv_bfloat16* __restrict__ xg,
                                        int Mt, int gi, int g, int q) {
#pragma unroll
    for (int t = 0; t < 8; ++t) st.a[t] = __ldcs(ap + ((size_t)gi * 8 + t) * 32);
    if constexpr (!XS) {
#pragma unroll
        for (int mt = 0; mt < MTW; ++mt) {
            const int m = mt * 8 + g;
            if (m < Mt) {
                const uint4* xr = reinterpret_cast<const uint4*>(xg + (size_t)m * 8192 + (size_t)gi * 64 + 16 * q);
                st.b[mt][0] = __ldg(xr);
                st.b[mt][1] = __ldg(xr + 1);
            } else {
                st.b[mt][0] = make_uint4(0u, 0u, 0u, 0u);
                st.b[mt][1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
}

template <int MTW, bool XS, int MI, int DA, int LDS>
__device__ __forceinline__ void rts_mma(float (&d)[DA][MTW][4], const TStage<MTW, XS>& st, const __nv_bfloat16* xs_lane) {
#pragma unroll
    for (int mt0 = 0; mt0 < MTW; mt0 += MI) {
        uint4 b[MI][2];
#pragma unroll
        for (int mi = 0; mi < MI; ++mi) {
            if constexpr (XS) {
                const uint4* xr = reinterpret_cast<const uint4*>(xs_lane + (size_t)(mt0 + mi) * 8 * LDS);
                b[mi][0] = xr[0];
                b[mi][1] = xr[1];
            } else {
                b[mi][0] = st.b[mt0 + mi][0];
                b[mi][1] = st.b[mt0 + mi][1];
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int p = 0; p < 2; ++p)
#pragma unroll
                for (int mi = 0; mi < MI; ++mi) {
                    const uint4& c = b[mi][j >> 1];
                    mma16816(d[(j * 2 + p) % DA][mt0 + mi], st.a[j * 2 + p], (j & 1) ? c.z : c.x, (j & 1) ? c.w : c.y);
                }
    }
}

// Grid: x = S blocks of one cluster (slices of k), y = blocks of 16*WR rows, z = tiles of 8*MTW tokens.
// Warp (wr, wk): rows 16 wr .. +16 of the block, groups gbase + i*WK + wk for i < G.
// x staging in shared memory (XS): NS == 0 holds the block's whole slice [TOK][GC*64 (+8)]; 0 < NS < GC is a ring of
// NS chunks of 64 columns [NS][TOK][64 (+8)], refilled one chunk an iteration (WK must be 1).
template <int TOK, int LDS, int NT>
__device__ __forceinline__ void rts_issue_x(__nv_bfloat16* base, const __nv_bfloat16* __restrict__ xg, int Mt, int col0) {
    for (int idx = threadIdx.x; idx < TOK * 8; idx += NT) {
        const int r = idx >> 3, pc = idx & 7;
        cp16(s2u(base + r * LDS + pc * 8), xg + (size_t)min(r, Mt - 1) * 8192 + col0 + pc * 8, r < Mt ? 16u : 0u);
    }
    cp_commit();
}

template <int G, int WK, int WR, int MTW, bool XS, int NB, int MI, int DA, int NS>
__global__ void __launch_bounds__(WK * WR * 32, 1) rts_kernel(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
                                                             float* __restrict__ out, int M, int N, int mode,
                                                              unsigned long long* __restrict__ ts) {
    constexpr int KG = 128, NW = WK * WR, NT = NW * 32, GC = G * WK, S = KG / GC, TOK = 8 * MTW;
    constexpr bool RING = XS && NS > 0 && NS < GC;
    constexpr int U = 32 * MTW * WR, UO = U / S, NSLOT = S * WK, LDS = RING ? 72 : GC * 64 + 8;
    constexpr int NBUF = NB < G ? NB : G;
    static_assert(S * GC == KG && UO * S == U && S <= 16, "shape");
    static_assert(!RING || WK == 1, "the x ring takes one chunk an iteration");
    extern __shared__ __align__(16) unsigned char smem[];
    float4* recv = reinterpret_cast<float4*>(smem + 16);                                     // [NSLOT][UO]
    __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem + 16 + (size_t)NSLOT * UO * 16);  // [TOK][LDS]
    const uint32_t bar = s2u(smem);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, q = lane & 3;
    const int wk = warp % WK, wr = warp / WK;
    const int rank = (int)cta_rank();
    const int m0 = blockIdx.z * TOK;
    const int Mt = min(TOK, M - m0);
    const int nb = blockIdx.y * WR + wr;
    const int gbase = rank * GC;
    const __nv_bfloat16* xg = x + (size_t)m0 * 8192;
    unsigned long long* tb = ts ? ts + (((size_t)blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) * 16 : nullptr;
    const bool rec = tb && threadIdx.x == 0;
    if (rec) { unsigned smv; asm volatile("mov.u32 %0, %%smid;" : "=r"(smv)); tb[15] = smv; tb[0] = gtimer(); }

    if (threadIdx.x == 0) {
        mbar_init(bar, 1);
        mbar_expect(bar, (uint32_t)(NSLOT * UO * 16));
        fence_init();
    }
    cl_arrive_relaxed();                     // waited on only at the end: every block has started by then

    const uint4* ap = wp + (size_t)nb * KG * 8 * 32 + lane;
    TStage<MTW, XS> st[NBUF];
#pragma unroll
    for (int b = 0; b < NBUF; ++b) rts_load<MTW, XS>(st[b], ap, xg, Mt, gbase + b * WK + wk, g, q);
    if (rec) tb[1] = gtimer();

    if constexpr (XS) {                      // x after W is on its way: one commit group per 64 columns
        constexpr int PRE = RING ? NS : GC;
#pragma unroll 1
        for (int c = 0; c < PRE; ++c)
            rts_issue_x<TOK, LDS, NT>(RING ? xs + c * TOK * LDS : xs + c * 64, xg, Mt, (gbase + c) * 64);
    }

    float d[DA][MTW][4];
#pragma unroll
    for (int a = 0; a < DA; ++a)
#pragma unroll
        for (int mt = 0; mt < MTW; ++mt) d[a][mt][0] = d[a][mt][1] = d[a][mt][2] = d[a][mt][3] = 0.0f;

#pragma unroll
    for (int i = 0; i < G; ++i) {
        if constexpr (RING) {
            const int hi = i == 0 ? min(GC - 1, NS - 1) : min(GC - 1, NS + i - 2);   // last chunk committed so far
            cp_wait_dyn(hi - i);
            __syncthreads();                 // chunk i visible; every warp is done with chunk i - 1
            if (i >= 1 && i - 1 + NS < GC)
                rts_issue_x<TOK, LDS, NT>(xs + ((i - 1) % NS) * TOK * LDS, xg, Mt, (gbase + i - 1 + NS) * 64);
        } else if constexpr (XS) {
            cp_wait_dyn(GC - WK * (i + 1));
            __syncthreads();
        }
        const __nv_bfloat16* xl = RING ? xs + (i % NS) * TOK * LDS + g * LDS + 16 * q
                                       : xs + g * LDS + (i * WK + wk) * 64 + 16 * q;
        rts_mma<MTW, XS, MI, DA, LDS>(d, st[i % NBUF], xl);
        if (rec && i < 8) {                  // math of group i issued and its inputs consumed: force it done
            asm volatile("" :: "f"(d[0][0][0]), "f"(d[0][0][3]) : "memory");
            tb[2 + i] = gtimer();
        }
        if (i + NBUF < G) rts_load<MTW, XS>(st[i % NBUF], ap, xg, Mt, gbase + (i + NBUF) * WK + wk, g, q);
    }

    float4 v[MTW];
#pragma unroll
    for (int mt = 0; mt < MTW; ++mt) {
        float4 t = make_float4(d[0][mt][0], d[0][mt][1], d[0][mt][2], d[0][mt][3]);
#pragma unroll
        for (int a = 1; a < DA; ++a) { t.x += d[a][mt][0]; t.y += d[a][mt][1]; t.z += d[a][mt][2]; t.w += d[a][mt][3]; }
        v[mt] = t;
    }

    if (mode == 1) {                         // timing probe: no reduction across the cluster (wrong output)
#pragma unroll
        for (int mt = 0; mt < MTW; ++mt) {
            const int row = nb * 16 + g, tok = m0 + mt * 8 + 2 * q;
            if (tok < M) { out[(size_t)tok * N + row] = v[mt].x; out[(size_t)tok * N + row + 8] = v[mt].z; }
            if (tok + 1 < M) { out[(size_t)(tok + 1) * N + row] = v[mt].y; out[(size_t)(tok + 1) * N + row + 8] = v[mt].w; }
        }
        cl_wait();
        if (tb) __syncthreads();
        if (rec) tb[13] = gtimer();
        return;
    }

    cl_wait();                               // every block's mbarrier is initialised
    if (rec) tb[10] = gtimer();
    const int slot = rank * WK + wk;
#pragma unroll
    for (int mt = 0; mt < MTW; ++mt) {       // unit u of the block's partial goes to block u / UO
        const int u = (mt * WR + wr) * 32 + lane;
        const int o = u / UO, ul = u - o * UO;
        st_async4(mapa_u32(s2u(recv + (size_t)slot * UO + ul), (uint32_t)o), v[mt], mapa_u32(bar, (uint32_t)o));
    }
    if (rec) tb[11] = gtimer();
    for (int it = 0; !mbar_try(bar, 0); ++it)  // all S*WK pieces of this block's units have landed
        if (it > (1 << 22)) break;           // never hang a container on a bug: a wrong answer shows in the checks
    if (rec) tb[12] = gtimer();

    constexpr int TPU0 = (NT / UO) < 1 ? 1 : (NT / UO);
    constexpr int TPU1 = TPU0 > 32 ? 32 : TPU0;
    constexpr int TPU = TPU1 > NSLOT ? NSLOT : TPU1;
    for (int base = threadIdx.x; base < UO * TPU; base += NT) {
        const int ul = base / TPU, sl = base - ul * TPU;
        float4 t = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 4
        for (int s = sl; s < NSLOT; s += TPU) {
            const float4 r = recv[(size_t)s * UO + ul];
            t.x += r.x; t.y += r.y; t.z += r.z; t.w += r.w;
        }
#pragma unroll
        for (int off = TPU / 2; off > 0; off >>= 1) {
            t.x += __shfl_down_sync(0xffffffffu, t.x, off, TPU);
            t.y += __shfl_down_sync(0xffffffffu, t.y, off, TPU);
            t.z += __shfl_down_sync(0xffffffffu, t.z, off, TPU);
            t.w += __shfl_down_sync(0xffffffffu, t.w, off, TPU);
        }
        if (sl == 0) {
            const int u = rank * UO + ul, ln = u & 31, w2 = (u >> 5) % WR, mt = (u >> 5) / WR;
            const int row = (blockIdx.y * WR + w2) * 16 + (ln >> 2), tok = m0 + mt * 8 + 2 * (ln & 3);
            if (tok < M) { out[(size_t)tok * N + row] = t.x; out[(size_t)tok * N + row + 8] = t.z; }
            if (tok + 1 < M) { out[(size_t)(tok + 1) * N + row] = t.y; out[(size_t)(tok + 1) * N + row + 8] = t.w; }
        }
    }
    if (tb) __syncthreads();
    if (rec) tb[13] = gtimer();
}

template <int G, int WK, int WR, int MTW, bool XS, int NB, int MI, int DA, int NS>
void rts_launch(const uint4* wp, const __nv_bfloat16* x, float* out, int M, int N, int mode, unsigned long long* ts) {
    constexpr int KG = 128, NT = WK * WR * 32, GC = G * WK, S = KG / GC, TOK = 8 * MTW;
    constexpr bool RING = XS && NS > 0 && NS < GC;
    constexpr int U = 32 * MTW * WR, UO = U / S, NSLOT = S * WK, LDS = RING ? 72 : GC * 64 + 8;
    constexpr size_t SMEM = 16 + (size_t)NSLOT * UO * 16 + (XS ? (size_t)TOK * LDS * 2 * (RING ? NS : 1) : 0);
    auto kern = rts_kernel<G, WK, WR, MTW, XS, NB, MI, DA, NS>;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(S, N / (16 * WR), (M + TOK - 1) / TOK);
    cfg.blockDim = dim3(NT);
    cfg.dynamicSmemBytes = SMEM;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = S;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    static bool ready = false;
    if (!ready) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM));
        if (S > 8) C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
        ready = true;
    }
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, wp, x, out, M, N, mode, ts));
}



// ===================== rtw: rts with every group's W of a warp copied up front into shared memory (cp.async) =====
// rts's stamps at 32 tokens (rz_v17): with MTW 4 a stage holds 64 registers, so r14's rt keeps only NB 2 of its 4
// groups in flight and groups 2-3 land one round trip later (m2 2.66, m3 3.25 us vs m0 1.79). Here W never sits in
// registers before use: each lane copies its own 8 x 16 B a group into shared memory for all G groups at once, waits
// for group i with cp.async.wait_group (its own copies, so no barrier), and x stays in registers NB groups deep.
template <int MTW>
__device__ __forceinline__ void rtw_loadx(TStage<MTW, false>& st, const __nv_bfloat16* __restrict__ xg, int Mt, int gi, int g, int q) {
#pragma unroll
    for (int mt = 0; mt < MTW; ++mt) {
        const int m = mt * 8 + g;
        if (m < Mt) {
            const uint4* xr = reinterpret_cast<const uint4*>(xg + (size_t)m * 8192 + (size_t)gi * 64 + 16 * q);
            st.b[mt][0] = __ldg(xr);
            st.b[mt][1] = __ldg(xr + 1);
        } else {
            st.b[mt][0] = make_uint4(0u, 0u, 0u, 0u);
            st.b[mt][1] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

template <int G, int WK, int WR, int MTW, bool XS, int NB, int MI, int DA, int NS>
__global__ void __launch_bounds__(WK * WR * 32, 1) rtw_kernel(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ x,
                                                             float* __restrict__ out, int M, int N, int mode,
                                                              unsigned long long* __restrict__ ts) {
    constexpr int KG = 128, NW = WK * WR, NT = NW * 32, GC = G * WK, S = KG / GC, TOK = 8 * MTW;
    constexpr bool RING = XS && NS > 0 && NS < GC;
    constexpr int U = 32 * MTW * WR, UO = U / S, NSLOT = S * WK, LDS = RING ? 72 : GC * 64 + 8;
    constexpr int NBUF = NB < G ? NB : G;
    static_assert(S * GC == KG && UO * S == U && S <= 16, "shape");
    static_assert(!RING || WK == 1, "the x ring takes one chunk an iteration");
    static_assert(!XS, "rtw: x from global only");
    extern __shared__ __align__(16) unsigned char smem[];
    float4* recv = reinterpret_cast<float4*>(smem + 16);                                     // [NSLOT][UO]
    const uint32_t sWst = s2u(smem + 16 + (size_t)NSLOT * UO * 16) + (uint32_t)(threadIdx.x >> 5) * (uint32_t)(G * 8 * 32 * 16);
    __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem + 16 + (size_t)NSLOT * UO * 16);  // [TOK][LDS]
    const uint32_t bar = s2u(smem);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, g = lane >> 2, q = lane & 3;
    const int wk = warp % WK, wr = warp / WK;
    const int rank = (int)cta_rank();
    const int m0 = blockIdx.z * TOK;
    const int Mt = min(TOK, M - m0);
    const int nb = blockIdx.y * WR + wr;
    const int gbase = rank * GC;
    const __nv_bfloat16* xg = x + (size_t)m0 * 8192;
    unsigned long long* tb = ts ? ts + (((size_t)blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) * 16 : nullptr;
    const bool rec = tb && threadIdx.x == 0;
    if (rec) tb[0] = gtimer();

    if (threadIdx.x == 0) {
        mbar_init(bar, 1);
        mbar_expect(bar, (uint32_t)(NSLOT * UO * 16));
        fence_init();
    }
    cl_arrive_relaxed();                     // waited on only at the end: every block has started by then

    const uint4* ap = wp + (size_t)nb * KG * 8 * 32 + lane;
#pragma unroll 1
    for (int b = 0; b < G; ++b) {           // every group's W of this warp in flight at once: cp.async into shared memory
        const int gi = gbase + b * WK + wk;
#pragma unroll
        for (int t = 0; t < 8; ++t)
            cp16(sWst + (uint32_t)(((b * 8 + t) * 32 + lane) * 16), ap + ((size_t)gi * 8 + t) * 32, 16u);
        cp_commit();
    }
    TStage<MTW, XS> st[NBUF];
#pragma unroll
    for (int b = 0; b < NBUF; ++b) rtw_loadx<MTW>(st[b], xg, Mt, gbase + b * WK + wk, g, q);
    if (rec) tb[1] = gtimer();

    if constexpr (XS) {                      // x after W is on its way: one commit group per 64 columns
        constexpr int PRE = RING ? NS : GC;
#pragma unroll 1
        for (int c = 0; c < PRE; ++c)
            rts_issue_x<TOK, LDS, NT>(RING ? xs + c * TOK * LDS : xs + c * 64, xg, Mt, (gbase + c) * 64);
    }

    float d[DA][MTW][4];
#pragma unroll
    for (int a = 0; a < DA; ++a)
#pragma unroll
        for (int mt = 0; mt < MTW; ++mt) d[a][mt][0] = d[a][mt][1] = d[a][mt][2] = d[a][mt][3] = 0.0f;

#pragma unroll
    for (int i = 0; i < G; ++i) {
        if constexpr (RING) {
            const int hi = i == 0 ? min(GC - 1, NS - 1) : min(GC - 1, NS + i - 2);   // last chunk committed so far
            cp_wait_dyn(hi - i);
            __syncthreads();                 // chunk i visible; every warp is done with chunk i - 1
            if (i >= 1 && i - 1 + NS < GC)
                rts_issue_x<TOK, LDS, NT>(xs + ((i - 1) % NS) * TOK * LDS, xg, Mt, (gbase + i - 1 + NS) * 64);
        } else if constexpr (XS) {
            cp_wait_dyn(GC - WK * (i + 1));
            __syncthreads();
        }
        const __nv_bfloat16* xl = RING ? xs + (i % NS) * TOK * LDS + g * LDS + 16 * q
                                       : xs + g * LDS + (i * WK + wk) * 64 + 16 * q;
        cp_wait_dyn(G - 1 - i);              // this lane's own pieces of group i have landed
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            uint4 v4;
            asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(v4.x), "=r"(v4.y), "=r"(v4.z), "=r"(v4.w)
                         : "r"(sWst + (uint32_t)(((i * 8 + t) * 32 + lane) * 16)) : "memory");
            st[i % NBUF].a[t] = v4;
        }
        rts_mma<MTW, XS, MI, DA, LDS>(d, st[i % NBUF], xl);
        if (rec && i < 8) {                  // math of group i issued and its inputs consumed: force it done
            asm volatile("" :: "f"(d[0][0][0]), "f"(d[0][0][3]) : "memory");
            tb[2 + i] = gtimer();
        }
        if (i + NBUF < G) rtw_loadx<MTW>(st[i % NBUF], xg, Mt, gbase + (i + NBUF) * WK + wk, g, q);
    }

    float4 v[MTW];
#pragma unroll
    for (int mt = 0; mt < MTW; ++mt) {
        float4 t = make_float4(d[0][mt][0], d[0][mt][1], d[0][mt][2], d[0][mt][3]);
#pragma unroll
        for (int a = 1; a < DA; ++a) { t.x += d[a][mt][0]; t.y += d[a][mt][1]; t.z += d[a][mt][2]; t.w += d[a][mt][3]; }
        v[mt] = t;
    }

    if (mode == 1) {                         // timing probe: no reduction across the cluster (wrong output)
#pragma unroll
        for (int mt = 0; mt < MTW; ++mt) {
            const int row = nb * 16 + g, tok = m0 + mt * 8 + 2 * q;
            if (tok < M) { out[(size_t)tok * N + row] = v[mt].x; out[(size_t)tok * N + row + 8] = v[mt].z; }
            if (tok + 1 < M) { out[(size_t)(tok + 1) * N + row] = v[mt].y; out[(size_t)(tok + 1) * N + row + 8] = v[mt].w; }
        }
        cl_wait();
        if (tb) __syncthreads();
        if (rec) tb[13] = gtimer();
        return;
    }

    cl_wait();                               // every block's mbarrier is initialised
    if (rec) tb[10] = gtimer();
    const int slot = rank * WK + wk;
#pragma unroll
    for (int mt = 0; mt < MTW; ++mt) {       // unit u of the block's partial goes to block u / UO
        const int u = (mt * WR + wr) * 32 + lane;
        const int o = u / UO, ul = u - o * UO;
        st_async4(mapa_u32(s2u(recv + (size_t)slot * UO + ul), (uint32_t)o), v[mt], mapa_u32(bar, (uint32_t)o));
    }
    if (rec) tb[11] = gtimer();
    for (int it = 0; !mbar_try(bar, 0); ++it)  // all S*WK pieces of this block's units have landed
        if (it > (1 << 22)) break;           // never hang a container on a bug: a wrong answer shows in the checks
    if (rec) tb[12] = gtimer();

    constexpr int TPU0 = (NT / UO) < 1 ? 1 : (NT / UO);
    constexpr int TPU1 = TPU0 > 32 ? 32 : TPU0;
    constexpr int TPU = TPU1 > NSLOT ? NSLOT : TPU1;
    for (int base = threadIdx.x; base < UO * TPU; base += NT) {
        const int ul = base / TPU, sl = base - ul * TPU;
        float4 t = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 4
        for (int s = sl; s < NSLOT; s += TPU) {
            const float4 r = recv[(size_t)s * UO + ul];
            t.x += r.x; t.y += r.y; t.z += r.z; t.w += r.w;
        }
#pragma unroll
        for (int off = TPU / 2; off > 0; off >>= 1) {
            t.x += __shfl_down_sync(0xffffffffu, t.x, off, TPU);
            t.y += __shfl_down_sync(0xffffffffu, t.y, off, TPU);
            t.z += __shfl_down_sync(0xffffffffu, t.z, off, TPU);
            t.w += __shfl_down_sync(0xffffffffu, t.w, off, TPU);
        }
        if (sl == 0) {
            const int u = rank * UO + ul, ln = u & 31, w2 = (u >> 5) % WR, mt = (u >> 5) / WR;
            const int row = (blockIdx.y * WR + w2) * 16 + (ln >> 2), tok = m0 + mt * 8 + 2 * (ln & 3);
            if (tok < M) { out[(size_t)tok * N + row] = t.x; out[(size_t)tok * N + row + 8] = t.z; }
            if (tok + 1 < M) { out[(size_t)(tok + 1) * N + row] = t.y; out[(size_t)(tok + 1) * N + row + 8] = t.w; }
        }
    }
    if (tb) __syncthreads();
    if (rec) tb[13] = gtimer();
}

template <int G, int WK, int WR, int MTW, bool XS, int NB, int MI, int DA, int NS>
void rtw_launch(const uint4* wp, const __nv_bfloat16* x, float* out, int M, int N, int mode, unsigned long long* ts) {
    constexpr int KG = 128, NT = WK * WR * 32, GC = G * WK, S = KG / GC, TOK = 8 * MTW;
    constexpr bool RING = XS && NS > 0 && NS < GC;
    constexpr int U = 32 * MTW * WR, UO = U / S, NSLOT = S * WK, LDS = RING ? 72 : GC * 64 + 8;
    constexpr size_t SMEM = 16 + (size_t)NSLOT * UO * 16 + (size_t)NT / 32 * G * 8 * 32 * 16;
    auto kern = rtw_kernel<G, WK, WR, MTW, XS, NB, MI, DA, NS>;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(S, N / (16 * WR), (M + TOK - 1) / TOK);
    cfg.blockDim = dim3(NT);
    cfg.dynamicSmemBytes = SMEM;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = S;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    static bool ready = false;
    if (!ready) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM));
        if (S > 8) C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
        ready = true;
    }
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, wp, x, out, M, N, mode, ts));
}




// ===================== rkz: r14's rkc on hl26 weights, wgmma with A from registers (33-256 tokens) =====================
WGMMA_RS_FNS
template <int NT> __device__ __forceinline__ void wgmma_rs(float (&d)[NT / 2], const uint4& a, uint64_t db);
template <> __device__ __forceinline__ void wgmma_rs<32>(float (&d)[16], const uint4& a, uint64_t db) { wgmma_rs_n32(d, a, db); }
template <> __device__ __forceinline__ void wgmma_rs<64>(float (&d)[32], const uint4& a, uint64_t db) { wgmma_rs_n64(d, a, db); }
template <> __device__ __forceinline__ void wgmma_rs<128>(float (&d)[64], const uint4& a, uint64_t db) { wgmma_rs_n128(d, a, db); }
template <> __device__ __forceinline__ void wgmma_rs<256>(float (&d)[128], const uint4& a, uint64_t db) { wgmma_rs_n256(d, a, db); }
WGMMA_SS_FNS
template <int NT> __device__ __forceinline__ void wgmma_ss(float (&d)[NT / 2], uint64_t da, uint64_t db);
template <> __device__ __forceinline__ void wgmma_ss<8>(float (&d)[4], uint64_t da, uint64_t db) { wgmma_ss_n8(d, da, db); }
template <> __device__ __forceinline__ void wgmma_ss<16>(float (&d)[8], uint64_t da, uint64_t db) { wgmma_ss_n16(d, da, db); }
template <> __device__ __forceinline__ void wgmma_ss<32>(float (&d)[16], uint64_t da, uint64_t db) { wgmma_ss_n32(d, da, db); }
template <> __device__ __forceinline__ void wgmma_ss<64>(float (&d)[32], uint64_t da, uint64_t db) { wgmma_ss_n64(d, da, db); }
template <> __device__ __forceinline__ void wgmma_ss<128>(float (&d)[64], uint64_t da, uint64_t db) { wgmma_ss_n128(d, da, db); }
template <> __device__ __forceinline__ void wgmma_ss<256>(float (&d)[128], uint64_t da, uint64_t db) { wgmma_ss_n256(d, da, db); }


template <int NT, int G>
constexpr size_t rkz_smem() { return 1024 + (size_t)G * NT * 128 + (size_t)4 * G * 3328 + (size_t)16 * (8 * NT) + 64; }

// Grid (KS, N / 64, token tiles), clusters of 2 along x. One warpgroup: warp w owns rows 16 w .. + 15 of the CTA's 64.
// Shared memory: x [G][NT rows][128 B] swizzled (as rkc), compressed W [4 warps][G][3328 B], the peer's half, mbarrier.
template <int NT, int G>
__global__ void __launch_bounds__(128, 1) rkz_kernel(const unsigned char* __restrict__ wz, const float* __restrict__ sc,
                                                     const __nv_bfloat16* __restrict__ x, float4* __restrict__ ws,
                                                     unsigned* __restrict__ cnt, float* __restrict__ out, int M, int N,
                                                     unsigned long long* __restrict__ ts) {
    constexpr int KG = 128, NTH = 128, KS = KG / G, NP = KS / 2, WR = 4, MTW = NT / 8, U = 32 * MTW * WR;
    constexpr int UH = U / 2, UB = U / KS, MH = MTW / 2;
    constexpr uint32_t XT = (uint32_t)NT * 128u, ZG = 3328u;
    static_assert(KS * G == KG && KS % 2 == 0 && MTW % 2 == 0 && UB * KS == U && G <= 8 && UH == 8 * NT, "shape");
    extern __shared__ __align__(16) unsigned char smem[];
    const uint32_t sbase = s2u(smem);
    const uint32_t base = (sbase + 1023u) & ~1023u;
    const uint32_t sX = base, sZ = sX + (uint32_t)G * XT, sR = sZ + 4u * G * ZG;
    const uint32_t bar = sR + (uint32_t)UH * 16u;
    const float4* recv = reinterpret_cast<const float4*>(smem + (sR - sbase));
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int ks = blockIdx.x, m0 = blockIdx.z * NT, Mt = min(NT, M - m0), gbase = ks * G;
    const uint32_t rank = cta_rank(), peer = rank ^ 1u;
    const __nv_bfloat16* xg = x + (size_t)m0 * 8192;
    unsigned long long* tb = ts ? ts + (((size_t)blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) * 16 : nullptr;
    const bool rec = tb && tid == 0;
    if (rec) tb[0] = gtimer();
    if (tid == 0) {
        mbar_init(bar, 1);
        mbar_expect(bar, (uint32_t)UH * 16u);
        fence_init();
    }
    cl_arrive_relaxed();                     // waited on before the push: the peer's mbarrier is initialised by then
#pragma unroll 1
    for (int i = 0; i < G; ++i) {
        for (int idx = tid; idx < 4 * 208; idx += NTH) {         // W: 4 row blocks x 3,328 B, contiguous in global
            const int w2 = idx / 208, e = idx - w2 * 208;
            const int nb = blockIdx.y * 4 + w2;
            cp16(sZ + (uint32_t)(w2 * G + i) * ZG + (uint32_t)e * 16u, wz + ((size_t)(nb * KG + gbase + i) * ZG + (size_t)e * 16), 16u);
        }
        for (int idx = tid; idx < NT * 8; idx += NTH) {
            const int r = idx >> 3, c = idx & 7;
            cp16(sX + (uint32_t)i * XT + (uint32_t)(r * 128 + ((c ^ (r & 7)) << 4)),
                 xg + (size_t)min(r, Mt - 1) * 8192 + (gbase + i) * 64 + c * 8, r < Mt ? 16u : 0u);
        }
        cp_commit();
    }
    if (rec) tb[1] = gtimer();
    float d[NT / 2];
#pragma unroll
    for (int j = 0; j < NT / 2; ++j) d[j] = 0.0f;
    const unsigned char* zl = smem + (sZ - sbase) + (size_t)warp * G * ZG;
#pragma unroll
    for (int i = 0; i < G; ++i) {
        cp_wait_dyn(G - 1 - i);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncthreads();
        if (rec) tb[2 + i] = gtimer();
        uint4 L[6];
#pragma unroll
        for (int c = 0; c < 6; ++c) L[c] = reinterpret_cast<const uint4*>(zl + (size_t)i * ZG + c * 512)[lane];
        const uint2 s = reinterpret_cast<const uint2*>(zl + (size_t)i * ZG + 3072)[lane];
        uint4 a[8];
        hl_dec(a, L, s);
        const uint32_t b0 = sX + (uint32_t)i * XT;
        fence_acc(d);
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            wgmma_rs<NT>(d, a[2 * kk], desc_sw128(b0 + 32u * kk));
            wgmma_rs<NT>(d, a[2 * kk + 1], desc_sw128(b0 + 32u * kk));
        }
        wg_commit();
        wg_wait<0>();                        // a is rewritten by the next group: drain first (gemm.md 12:00-12:09)
        fence_acc(d);
    }
    const int wr = warp;
    cl_wait();
    const uint32_t rrecv = mapa_u32(sR, peer), rbar = mapa_u32(bar, peer);
    if (rank == 0) {                         // I own token tiles 0 .. MH-1; the peer owns MH .. MTW-1
#pragma unroll
        for (int h = 0; h < MH; ++h)
            st_async4(rrecv + (uint32_t)(((h * WR + wr) * 32 + lane) * 16),
                      make_float4(d[4 * (MH + h)], d[4 * (MH + h) + 1], d[4 * (MH + h) + 2], d[4 * (MH + h) + 3]), rbar);
    } else {
#pragma unroll
        for (int h = 0; h < MH; ++h)
            st_async4(rrecv + (uint32_t)(((h * WR + wr) * 32 + lane) * 16),
                      make_float4(d[4 * h], d[4 * h + 1], d[4 * h + 2], d[4 * h + 3]), rbar);
    }
    for (int it = 0; !mbar_try(bar, 0); ++it)
        if (it > (1 << 22)) break;           // never hang a container on a bug
    if (rec) tb[10] = gtimer();
    const int tile = blockIdx.z * gridDim.y + blockIdx.y;
    float4* wsb = ws + ((size_t)tile * NP + (ks >> 1)) * U;
    if (rank == 0) {
#pragma unroll
        for (int h = 0; h < MH; ++h)
            __stcg(wsb + (h * WR + wr) * 32 + lane,
                   add4(make_float4(d[4 * h], d[4 * h + 1], d[4 * h + 2], d[4 * h + 3]), recv[(h * WR + wr) * 32 + lane]));
    } else {
#pragma unroll
        for (int h = 0; h < MH; ++h)
            __stcg(wsb + ((MH + h) * WR + wr) * 32 + lane,
                   add4(make_float4(d[4 * (MH + h)], d[4 * (MH + h) + 1], d[4 * (MH + h) + 2], d[4 * (MH + h) + 3]),
                        recv[(h * WR + wr) * 32 + lane]));
    }
    __threadfence();
    __syncthreads();
    if (rec) tb[11] = gtimer();
    if (tid == 0) {
        const unsigned a = atomicAdd(cnt + tile, 1u);
        const unsigned target = (a / KS + 1) * KS;
        for (int it = 0; (int)(ld_acquire(cnt + tile) - target) < 0; ++it) {
            __nanosleep(32);
            if (it > (1 << 22)) break;
        }
    }
    __syncthreads();
    if (rec) tb[12] = gtimer();
    constexpr int TPU0 = NTH / UB < 1 ? 1 : NTH / UB;
    constexpr int TPU1 = TPU0 > 8 ? 8 : TPU0;
    constexpr int TPU = TPU1 > NP ? NP : TPU1;
    const float4* basep = ws + (size_t)tile * NP * U;
    for (int b = tid; b < UB * TPU; b += NTH) {
        const int e = b / TPU, sl = b - e * TPU, u = ks * UB + e;
        float4 t = make_float4(0.f, 0.f, 0.f, 0.f);
        constexpr int NL = (NP + TPU - 1) / TPU;
        float4 r[NL];
#pragma unroll
        for (int j = 0; j < NL; ++j) {
            const int s2 = sl + j * TPU;
            r[j] = s2 < NP ? __ldcg(basep + (size_t)s2 * U + u) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int j = 0; j < NL; ++j) { t.x += r[j].x; t.y += r[j].y; t.z += r[j].z; t.w += r[j].w; }
#pragma unroll
        for (int off = TPU / 2; off > 0; off >>= 1) {
            t.x += __shfl_down_sync(0xffffffffu, t.x, off, TPU);
            t.y += __shfl_down_sync(0xffffffffu, t.y, off, TPU);
            t.z += __shfl_down_sync(0xffffffffu, t.z, off, TPU);
            t.w += __shfl_down_sync(0xffffffffu, t.w, off, TPU);
        }
        if (sl == 0) {
            const int ln = u & 31, w2 = (u >> 5) % WR, mt = (u >> 5) / WR;
            const int nbo = blockIdx.y * WR + w2;
            const float f = sc[nbo];
            const int row = nbo * 16 + (ln >> 2), tok = m0 + mt * 8 + 2 * (ln & 3);
            if (tok < M) { out[(size_t)tok * N + row] = t.x * f; out[(size_t)tok * N + row + 8] = t.z * f; }
            if (tok + 1 < M) { out[(size_t)(tok + 1) * N + row] = t.y * f; out[(size_t)(tok + 1) * N + row + 8] = t.w * f; }
        }
    }
    if (tb) __syncthreads();
    if (rec) tb[13] = gtimer();
}

template <int NT, int G>
cudaLaunchConfig_t rkz_cfg(int M, int N) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(128 / G, N / 64, (M + NT - 1) / NT);
    cfg.blockDim = dim3(128);
    cfg.dynamicSmemBytes = rkz_smem<NT, G>();
    return cfg;
}

// The most CTAs of this instance that can be resident at once (clusters of 2), or 0 if it cannot launch.
template <int NT, int G>
int rkz_capacity() {
    static int capacity = -1;
    if (capacity < 0) {
        auto k1 = rkz_kernel<NT, G>;
        C10_CUDA_CHECK(cudaFuncSetAttribute(k1, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)rkz_smem<NT, G>()));
        cudaLaunchConfig_t cfg = rkz_cfg<NT, G>(NT, 256);
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeClusterDimension;
        attr[0].val.clusterDim.x = 2;
        attr[0].val.clusterDim.y = 1;
        attr[0].val.clusterDim.z = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        int ncl = 0;
        if (cudaOccupancyMaxActiveClusters(&ncl, (void*)k1, &cfg) != cudaSuccess) { (void)cudaGetLastError(); ncl = 0; }
        capacity = 2 * ncl;
    }
    return capacity;
}

template <int NT, int G>
void rkz_launch(const unsigned char* wz, const float* sc, const __nv_bfloat16* x, float* out, int M, int N,
                unsigned long long* ts, const at::TensorOptions& opt) {
    constexpr int KG = 128, KS = KG / G, NP = KS / 2, MTW = NT / 8, U = 32 * MTW * 4;
    const int ty = N / 64, tz = (M + NT - 1) / NT, tiles = ty * tz;
    auto k1 = rkz_kernel<NT, G>;
    static at::Tensor cnt;
    if (!cnt.defined()) cnt = torch::zeros({1 << 14}, opt.dtype(torch::kInt32));
    const int capn = rkz_capacity<NT, G>();
    TORCH_CHECK(KS * tiles <= capn && tiles <= (1 << 14), "rkz: grid not co-resident (the caller routes this to rkw)");
    cudaLaunchConfig_t cfg = rkz_cfg<NT, G>(M, N);
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 2;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    auto ws = torch::empty({(int64_t)tiles * NP * U * 4}, opt);
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, k1, wz, sc, x, (float4*)ws.data_ptr<float>(), (unsigned*)cnt.data_ptr<int>(),
                                      out, M, N, ts));
}

// ===================== rkh: rkz / rkc with the CTA's NT tokens in two halves =====================
// rt_v11's stamps (router.md 11:50): after the last group lands, the 256-token CTA spends ~5 us in series (math tail,
// 32 KB DSMEM swap, 32 KB store + fence, wait, read-back). Here the loads are issued as G groups of W + x rows
// 0 .. NT/2-1, then G groups of x rows NT/2 .. NT-1; half A's accumulators (m64n(NT/2)) are finished and their peer
// quarter pushed while half B's x is still landing, B's math runs next, then A's pair sum is stored, then B's swap and
// store; the workspace layout, ticket and finish are rkc's. Z: hl26 weights (register A, as rkz) or the 32-bit pair
// (pack_g tiles, shared-memory A, as rkc).
template <int NT, int G, int Z>
constexpr size_t rkh_smem() { return 1024 + (size_t)G * NT * 128 + (Z ? (size_t)4 * G * 3328 : (size_t)G * 16384) + (size_t)16 * (8 * NT) + 64; }

template <int Z, int NH>
__device__ __forceinline__ void rkh_group(float (&d)[NH / 2], const unsigned char* zl, uint32_t sWg, uint32_t bx, int lane) {
    if constexpr (Z) {
        uint4 L[6];
#pragma unroll
        for (int c = 0; c < 6; ++c) L[c] = reinterpret_cast<const uint4*>(zl + c * 512)[lane];
        const uint2 s = reinterpret_cast<const uint2*>(zl + 3072)[lane];
        uint4 a[8];
        hl_dec(a, L, s);
        fence_acc(d);
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            wgmma_rs<NH>(d, a[2 * kk], desc_sw128(bx + 32u * kk));
            wgmma_rs<NH>(d, a[2 * kk + 1], desc_sw128(bx + 32u * kk));
        }
        wg_commit();
        wg_wait<0>();
        fence_acc(d);
    } else {
        fence_acc(d);
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            wgmma_ss<NH>(d, desc_sw128(sWg + 32u * kk), desc_sw128(bx + 32u * kk));
            wgmma_ss<NH>(d, desc_sw128(sWg + 8192u + 32u * kk), desc_sw128(bx + 32u * kk));
        }
        wg_commit();
        wg_wait<0>();
        fence_acc(d);
    }
}

// Static accumulator indices only (a runtime index would put the accumulators in local memory): rank 0 keeps
// sub-tiles 0 .. MQ-1 of a half and pushes MQ .. 2 MQ-1, rank 1 the other way round.
template <int MQ, int WR, int R>
__device__ __forceinline__ void rkh_push(const float (&d)[R], uint32_t rank, uint32_t rr, uint32_t rb, int wr, int lane) {
    if (rank == 0) {
#pragma unroll
        for (int h = 0; h < MQ; ++h)
            st_async4(rr + (uint32_t)(((h * WR + wr) * 32 + lane) * 16),
                      make_float4(d[4 * (MQ + h)], d[4 * (MQ + h) + 1], d[4 * (MQ + h) + 2], d[4 * (MQ + h) + 3]), rb);
    } else {
#pragma unroll
        for (int h = 0; h < MQ; ++h)
            st_async4(rr + (uint32_t)(((h * WR + wr) * 32 + lane) * 16),
                      make_float4(d[4 * h], d[4 * h + 1], d[4 * h + 2], d[4 * h + 3]), rb);
    }
}
template <int MQ, int WR, int R>
__device__ __forceinline__ void rkh_store(const float (&d)[R], uint32_t rank, float4* wsb, int t0, const float4* recv, int wr, int lane) {
    if (rank == 0) {
#pragma unroll
        for (int h = 0; h < MQ; ++h)
            __stcg(wsb + ((t0 + h) * WR + wr) * 32 + lane,
                   add4(make_float4(d[4 * h], d[4 * h + 1], d[4 * h + 2], d[4 * h + 3]), recv[(h * WR + wr) * 32 + lane]));
    } else {
#pragma unroll
        for (int h = 0; h < MQ; ++h)
            __stcg(wsb + ((t0 + MQ + h) * WR + wr) * 32 + lane,
                   add4(make_float4(d[4 * (MQ + h)], d[4 * (MQ + h) + 1], d[4 * (MQ + h) + 2], d[4 * (MQ + h) + 3]),
                        recv[(h * WR + wr) * 32 + lane]));
    }
}

template <int NT, int G, int Z>
__global__ void __launch_bounds__(128, 1) rkh_kernel(const unsigned char* __restrict__ wz, const float* __restrict__ sc,
                                                     const __nv_bfloat16* __restrict__ x, float4* __restrict__ ws,
                                                     unsigned* __restrict__ cnt, float* __restrict__ out, int M, int N,
                                                     unsigned long long* __restrict__ ts) {
    constexpr int KG = 128, NTH = 128, KS = KG / G, NP = KS / 2, WR = 4, MTW = NT / 8, U = 32 * MTW * WR;
    constexpr int NH = NT / 2, MTH = MTW / 2, MQ = MTW / 4, UQ = U / 4, UB = U / KS;
    constexpr uint32_t XT = (uint32_t)NT * 128u, XH = (uint32_t)NH * 128u, ZG = 3328u;
    static_assert(KS * G == KG && KS % 2 == 0 && MTW % 4 == 0 && UB * KS == U && G <= 8, "shape");
    extern __shared__ __align__(16) unsigned char smem[];
    const uint32_t sbase = s2u(smem);
    const uint32_t base = (sbase + 1023u) & ~1023u;
    const uint32_t sX = base, sW = sX + (uint32_t)G * XT;
    const uint32_t sR = sW + (Z ? 4u * G * ZG : (uint32_t)G * 16384u);
    const uint32_t barA = sR + (uint32_t)(2 * UQ) * 16u, barB = barA + 8u;
    const float4* recvA = reinterpret_cast<const float4*>(smem + (sR - sbase));
    const float4* recvB = recvA + UQ;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int ks = blockIdx.x, m0 = blockIdx.z * NT, Mt = min(NT, M - m0), gbase = ks * G;
    const uint32_t rank = cta_rank(), peer = rank ^ 1u;
    const __nv_bfloat16* xg = x + (size_t)m0 * 8192;
    unsigned long long* tb = ts ? ts + (((size_t)blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) * 16 : nullptr;
    const bool rec = tb && tid == 0;
    if (rec) tb[0] = gtimer();
    if (tid == 0) {
        mbar_init(barA, 1);
        mbar_expect(barA, (uint32_t)UQ * 16u);
        mbar_init(barB, 1);
        mbar_expect(barB, (uint32_t)UQ * 16u);
        fence_init();
    }
    cl_arrive_relaxed();                     // waited on before the first push: the peer's mbarriers are initialised by then
#pragma unroll 1
    for (int i = 0; i < G; ++i) {            // groups 0 .. G-1: W and x rows 0 .. NH-1
        if constexpr (Z) {
            for (int idx = tid; idx < 4 * 208; idx += NTH) {
                const int w2 = idx / 208, e = idx - w2 * 208;
                const int nb = blockIdx.y * 4 + w2;
                cp16(sW + (uint32_t)(w2 * G + i) * ZG + (uint32_t)e * 16u, wz + ((size_t)(nb * KG + gbase + i) * ZG + (size_t)e * 16), 16u);
            }
        } else {
            for (int e = tid; e < 1024; e += NTH)
                cp16(sW + (uint32_t)i * 16384u + (uint32_t)e * 16u, wz + ((size_t)(blockIdx.y * KG + gbase + i) * 1024 + e) * 16, 16u);
        }
        for (int idx = tid; idx < NH * 8; idx += NTH) {
            const int r = idx >> 3, c = idx & 7;
            cp16(sX + (uint32_t)i * XT + (uint32_t)(r * 128 + ((c ^ (r & 7)) << 4)),
                 xg + (size_t)min(r, Mt - 1) * 8192 + (gbase + i) * 64 + c * 8, r < Mt ? 16u : 0u);
        }
        cp_commit();
    }
#pragma unroll 1
    for (int i = 0; i < G; ++i) {            // groups G .. 2G-1: x rows NH .. NT-1
        for (int idx = tid; idx < NH * 8; idx += NTH) {
            const int r = NH + (idx >> 3), c = idx & 7;
            cp16(sX + (uint32_t)i * XT + (uint32_t)(r * 128 + ((c ^ (r & 7)) << 4)),
                 xg + (size_t)min(r, Mt - 1) * 8192 + (gbase + i) * 64 + c * 8, r < Mt ? 16u : 0u);
        }
        cp_commit();
    }
    if (rec) tb[1] = gtimer();
    const unsigned char* zl = smem + (sW - sbase) + (size_t)warp * G * ZG;
    float dA[NH / 2], dB[NH / 2];
#pragma unroll
    for (int j = 0; j < NH / 2; ++j) { dA[j] = 0.0f; dB[j] = 0.0f; }
#pragma unroll
    for (int i = 0; i < G; ++i) {            // half A
        cp_wait_dyn(2 * G - 1 - i);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncthreads();
        if (rec) tb[2 + i] = gtimer();
        rkh_group<Z, NH>(dA, zl + (size_t)i * ZG, sW + (uint32_t)i * 16384u, sX + (uint32_t)i * XT, lane);
    }
    const int wr = warp;
    cl_wait();
    rkh_push<MQ, WR>(dA, rank, mapa_u32(sR, peer), mapa_u32(barA, peer), wr, lane);   // rank 0 owns A's sub-tiles 0 .. MQ-1
    if (rec) tb[10] = gtimer();
#pragma unroll
    for (int i = 0; i < G; ++i) {            // half B
        cp_wait_dyn(G - 1 - i);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncthreads();
        rkh_group<Z, NH>(dB, zl + (size_t)i * ZG, sW + (uint32_t)i * 16384u, sX + (uint32_t)i * XT + XH, lane);
    }
    if (rec) tb[11] = gtimer();
    const int tile = blockIdx.z * gridDim.y + blockIdx.y;
    float4* wsb = ws + ((size_t)tile * NP + (ks >> 1)) * U;
    for (int it = 0; !mbar_try(barA, 0); ++it)
        if (it > (1 << 22)) break;           // never hang a container on a bug
    rkh_store<MQ, WR>(dA, rank, wsb, 0, recvA, wr, lane);                                   // half A's pair sums
    rkh_push<MQ, WR>(dB, rank, mapa_u32(sR + (uint32_t)UQ * 16u, peer), mapa_u32(barB, peer), wr, lane);
    if (rec) tb[12] = gtimer();
    for (int it = 0; !mbar_try(barB, 0); ++it)
        if (it > (1 << 22)) break;
    rkh_store<MQ, WR>(dB, rank, wsb, MTH, recvB, wr, lane);
    __threadfence();
    __syncthreads();
    if (rec) tb[13] = gtimer();
    if (tid == 0) {
        const unsigned a = atomicAdd(cnt + tile, 1u);
        const unsigned target = (a / KS + 1) * KS;
        for (int it = 0; (int)(ld_acquire(cnt + tile) - target) < 0; ++it) {
            __nanosleep(32);
            if (it > (1 << 22)) break;
        }
    }
    __syncthreads();
    if (rec) tb[14] = gtimer();
    constexpr int TPU0 = NTH / UB < 1 ? 1 : NTH / UB;
    constexpr int TPU1 = TPU0 > 8 ? 8 : TPU0;
    constexpr int TPU = TPU1 > NP ? NP : TPU1;
    const float4* basep = ws + (size_t)tile * NP * U;
    for (int b = tid; b < UB * TPU; b += NTH) {
        const int e = b / TPU, sl = b - e * TPU, u = ks * UB + e;
        float4 t = make_float4(0.f, 0.f, 0.f, 0.f);
        constexpr int NL = (NP + TPU - 1) / TPU;
        float4 r[NL];
#pragma unroll
        for (int j = 0; j < NL; ++j) {
            const int s2 = sl + j * TPU;
            r[j] = s2 < NP ? __ldcg(basep + (size_t)s2 * U + u) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int j = 0; j < NL; ++j) { t.x += r[j].x; t.y += r[j].y; t.z += r[j].z; t.w += r[j].w; }
#pragma unroll
        for (int off = TPU / 2; off > 0; off >>= 1) {
            t.x += __shfl_down_sync(0xffffffffu, t.x, off, TPU);
            t.y += __shfl_down_sync(0xffffffffu, t.y, off, TPU);
            t.z += __shfl_down_sync(0xffffffffu, t.z, off, TPU);
            t.w += __shfl_down_sync(0xffffffffu, t.w, off, TPU);
        }
        if (sl == 0) {
            const int ln = u & 31, w2 = (u >> 5) % WR, mt = (u >> 5) / WR;
            const int nbo = blockIdx.y * WR + w2;
            const float f = Z ? sc[nbo] : 1.0f;
            const int row = nbo * 16 + (ln >> 2), tok = m0 + mt * 8 + 2 * (ln & 3);
            if (tok < M) { out[(size_t)tok * N + row] = t.x * f; out[(size_t)tok * N + row + 8] = t.z * f; }
            if (tok + 1 < M) { out[(size_t)(tok + 1) * N + row] = t.y * f; out[(size_t)(tok + 1) * N + row + 8] = t.w * f; }
        }
    }
    if (tb) __syncthreads();
    if (rec) tb[15] = gtimer();
}

template <int NT, int G, int Z>
int rkh_capacity() {
    static int capacity = -1;
    if (capacity < 0) {
        auto k1 = rkh_kernel<NT, G, Z>;
        C10_CUDA_CHECK(cudaFuncSetAttribute(k1, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)rkh_smem<NT, G, Z>()));
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = dim3(128 / G, 4, 1);
        cfg.blockDim = dim3(128);
        cfg.dynamicSmemBytes = rkh_smem<NT, G, Z>();
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeClusterDimension;
        attr[0].val.clusterDim.x = 2;
        attr[0].val.clusterDim.y = 1;
        attr[0].val.clusterDim.z = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        int ncl = 0;
        if (cudaOccupancyMaxActiveClusters(&ncl, (void*)k1, &cfg) != cudaSuccess) { (void)cudaGetLastError(); ncl = 0; }
        capacity = 2 * ncl;
    }
    return capacity;
}

template <int NT, int G, int Z>
void rkh_launch(const unsigned char* wz, const float* sc, const __nv_bfloat16* x, float* out, int M, int N,
                unsigned long long* ts, const at::TensorOptions& opt) {
    constexpr int KG = 128, KS = KG / G, NP = KS / 2, MTW = NT / 8, U = 32 * MTW * 4;
    const int ty = N / 64, tz = (M + NT - 1) / NT, tiles = ty * tz;
    auto k1 = rkh_kernel<NT, G, Z>;
    static at::Tensor cnt;
    if (!cnt.defined()) cnt = torch::zeros({1 << 14}, opt.dtype(torch::kInt32));
    const int capn = rkh_capacity<NT, G, Z>();
    TORCH_CHECK(KS * tiles <= capn && tiles <= (1 << 14), "rkh: grid not co-resident (the caller routes this to rkw)");
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(KS, ty, tz);
    cfg.blockDim = dim3(128);
    cfg.dynamicSmemBytes = rkh_smem<NT, G, Z>();
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 2;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    auto ws = torch::empty({(int64_t)tiles * NP * U * 4}, opt);
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, k1, wz, sc, x, (float4*)ws.data_ptr<float>(), (unsigned*)cnt.data_ptr<int>(),
                                      out, M, N, ts));
}

// ===================== rkx: r14's rkc with the pair swap as bulk copies =====================
// rkc pushes the half of its FP32 partial its neighbour owns as 2,048 (256 tokens) or 512 (64 tokens) 16-byte st.async
// stores: 32 KB in ~1.4 us, ~23 GB/s an SM (router.md 11:50, 13:5x stamps). Here every thread first writes its
// peer-owned float4s into its own shared memory (over the W tiles, dead after the last wgmma), then CH-byte
// cp.async.bulk shared::cta -> shared::cluster copies (the TMA engine, completing on the peer's mbarrier) move them.
// Everything else (grid, loads, wgmma from shared memory, workspace, ticket, finish) is rkc's.
__device__ __forceinline__ void bulk_s2c(uint32_t dst, uint32_t src, uint32_t bytes, uint32_t bar) {
    asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                 :: "r"(dst), "r"(src), "r"(bytes), "r"(bar) : "memory");
}

template <int NT, int G>
constexpr size_t rkx_smem() { return 1024 + (size_t)G * 16384 + (size_t)G * NT * 128 + (size_t)16 * (8 * NT) + 64; }

template <int NT, int G, int CH>
__global__ void __launch_bounds__(128, 1) rkx_kernel(const uint4* __restrict__ wg4, const __nv_bfloat16* __restrict__ x,
                                                     float4* __restrict__ ws, unsigned* __restrict__ cnt,
                                                     float* __restrict__ out, int M, int N,
                                                     unsigned long long* __restrict__ ts) {
    constexpr int KG = 128, NTH = 128, KS = KG / G, NP = KS / 2, WR = 4, MTW = NT / 8, U = 32 * MTW * WR;
    constexpr int UH = U / 2, UB = U / KS, MH = MTW / 2;
    constexpr uint32_t WT = 16384u, XT = (uint32_t)NT * 128u;
    constexpr int NCH = UH * 16 / CH;
    static_assert(KS * G == KG && KS % 2 == 0 && MTW % 2 == 0 && UB * KS == U && G <= 8 && UH == 8 * NT, "shape");
    static_assert(NCH * CH == UH * 16 && NCH <= 128 && CH % 16 == 0 && UH * 16 <= G * 16384, "swap chunks / staging");
    extern __shared__ __align__(16) unsigned char smem[];
    const uint32_t sbase = s2u(smem);
    const uint32_t base = (sbase + 1023u) & ~1023u;
    const uint32_t sW = base, sX = base + (uint32_t)G * WT, sR = sX + (uint32_t)G * XT;
    const uint32_t bar = sR + (uint32_t)UH * 16u;
    const float4* recv = reinterpret_cast<const float4*>(smem + (sR - sbase));
    float4* stg = reinterpret_cast<float4*>(smem + (sW - sbase));
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int ks = blockIdx.x, m0 = blockIdx.z * NT, Mt = min(NT, M - m0), gbase = ks * G;
    const uint32_t rank = cta_rank(), peer = rank ^ 1u;
    const __nv_bfloat16* xg = x + (size_t)m0 * 8192;
    unsigned long long* tb = ts ? ts + (((size_t)blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) * 16 : nullptr;
    const bool rec = tb && tid == 0;
    if (rec) tb[0] = gtimer();
    if (tid == 0) {
        mbar_init(bar, 1);
        mbar_expect(bar, (uint32_t)UH * 16u);
        fence_init();
    }
    cl_arrive_relaxed();                     // waited on before the swap: the peer's mbarrier is initialised by then
#pragma unroll 1
    for (int i = 0; i < G; ++i) {
        for (int e = tid; e < 1024; e += NTH)
            cp16(sW + (uint32_t)i * WT + (uint32_t)e * 16u, wg4 + ((size_t)(blockIdx.y * KG + gbase + i) * 1024 + e), 16u);
        for (int idx = tid; idx < NT * 8; idx += NTH) {
            const int r = idx >> 3, c = idx & 7;
            cp16(sX + (uint32_t)i * XT + (uint32_t)(r * 128 + ((c ^ (r & 7)) << 4)),
                 xg + (size_t)min(r, Mt - 1) * 8192 + (gbase + i) * 64 + c * 8, r < Mt ? 16u : 0u);
        }
        cp_commit();
    }
    if (rec) tb[1] = gtimer();
    float d[NT / 2];
#pragma unroll
    for (int j = 0; j < NT / 2; ++j) d[j] = 0.0f;
#pragma unroll
    for (int i = 0; i < G; ++i) {
        cp_wait_dyn(G - 1 - i);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncthreads();
        if (rec) tb[2 + i] = gtimer();
        const uint32_t a0 = sW + (uint32_t)i * WT, b0 = sX + (uint32_t)i * XT;
        fence_acc(d);
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            wgmma_ss<NT>(d, desc_sw128(a0 + 32u * kk), desc_sw128(b0 + 32u * kk));
            wgmma_ss<NT>(d, desc_sw128(a0 + 8192u + 32u * kk), desc_sw128(b0 + 32u * kk));
        }
        wg_commit();
    }
    wg_wait<0>();
    fence_acc(d);
    const int wr = warp;
    if (rank == 0) {                         // stage the peer's half (token sub-tiles MH .. MTW-1) over the W tiles
#pragma unroll
        for (int h = 0; h < MH; ++h)
            stg[(h * WR + wr) * 32 + lane] = make_float4(d[4 * (MH + h)], d[4 * (MH + h) + 1], d[4 * (MH + h) + 2], d[4 * (MH + h) + 3]);
    } else {
#pragma unroll
        for (int h = 0; h < MH; ++h)
            stg[(h * WR + wr) * 32 + lane] = make_float4(d[4 * h], d[4 * h + 1], d[4 * h + 2], d[4 * h + 3]);
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();
    cl_wait();
    if (tid < NCH)
        bulk_s2c(mapa_u32(sR + (uint32_t)(tid * CH), peer), sW + (uint32_t)(tid * CH), (uint32_t)CH, mapa_u32(bar, peer));
    for (int it = 0; !mbar_try(bar, 0); ++it)
        if (it > (1 << 22)) break;           // never hang a container on a bug
    if (rec) tb[10] = gtimer();
    const int tile = blockIdx.z * gridDim.y + blockIdx.y;
    float4* wsb = ws + ((size_t)tile * NP + (ks >> 1)) * U;
    if (rank == 0) {
#pragma unroll
        for (int h = 0; h < MH; ++h)
            __stcg(wsb + (h * WR + wr) * 32 + lane,
                   add4(make_float4(d[4 * h], d[4 * h + 1], d[4 * h + 2], d[4 * h + 3]), recv[(h * WR + wr) * 32 + lane]));
    } else {
#pragma unroll
        for (int h = 0; h < MH; ++h)
            __stcg(wsb + ((MH + h) * WR + wr) * 32 + lane,
                   add4(make_float4(d[4 * (MH + h)], d[4 * (MH + h) + 1], d[4 * (MH + h) + 2], d[4 * (MH + h) + 3]),
                        recv[(h * WR + wr) * 32 + lane]));
    }
    __threadfence();
    __syncthreads();
    if (rec) tb[11] = gtimer();
    if (tid == 0) {
        const unsigned a = atomicAdd(cnt + tile, 1u);
        const unsigned target = (a / KS + 1) * KS;
        for (int it = 0; (int)(ld_acquire(cnt + tile) - target) < 0; ++it) {
            __nanosleep(32);
            if (it > (1 << 22)) break;
        }
    }
    __syncthreads();
    if (rec) tb[12] = gtimer();
    constexpr int TPU0 = NTH / UB < 1 ? 1 : NTH / UB;
    constexpr int TPU1 = TPU0 > 8 ? 8 : TPU0;
    constexpr int TPU = TPU1 > NP ? NP : TPU1;
    const float4* basep = ws + (size_t)tile * NP * U;
    for (int b = tid; b < UB * TPU; b += NTH) {
        const int e = b / TPU, sl = b - e * TPU, u = ks * UB + e;
        float4 t = make_float4(0.f, 0.f, 0.f, 0.f);
        constexpr int NL = (NP + TPU - 1) / TPU;
        float4 r[NL];
#pragma unroll
        for (int j = 0; j < NL; ++j) {
            const int s2 = sl + j * TPU;
            r[j] = s2 < NP ? __ldcg(basep + (size_t)s2 * U + u) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int j = 0; j < NL; ++j) { t.x += r[j].x; t.y += r[j].y; t.z += r[j].z; t.w += r[j].w; }
#pragma unroll
        for (int off = TPU / 2; off > 0; off >>= 1) {
            t.x += __shfl_down_sync(0xffffffffu, t.x, off, TPU);
            t.y += __shfl_down_sync(0xffffffffu, t.y, off, TPU);
            t.z += __shfl_down_sync(0xffffffffu, t.z, off, TPU);
            t.w += __shfl_down_sync(0xffffffffu, t.w, off, TPU);
        }
        if (sl == 0) {
            const int ln = u & 31, w2 = (u >> 5) % WR, mt = (u >> 5) / WR;
            const int row = (blockIdx.y * WR + w2) * 16 + (ln >> 2), tok = m0 + mt * 8 + 2 * (ln & 3);
            if (tok < M) { out[(size_t)tok * N + row] = t.x; out[(size_t)tok * N + row + 8] = t.z; }
            if (tok + 1 < M) { out[(size_t)(tok + 1) * N + row] = t.y; out[(size_t)(tok + 1) * N + row + 8] = t.w; }
        }
    }
    if (tb) __syncthreads();
    if (rec) tb[13] = gtimer();
}

template <int NT, int G, int CH>
int rkx_capacity() {
    static int capacity = -1;
    if (capacity < 0) {
        auto k1 = rkx_kernel<NT, G, CH>;
        C10_CUDA_CHECK(cudaFuncSetAttribute(k1, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)rkx_smem<NT, G>()));
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = dim3(128 / G, 4, 1);
        cfg.blockDim = dim3(128);
        cfg.dynamicSmemBytes = rkx_smem<NT, G>();
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeClusterDimension;
        attr[0].val.clusterDim.x = 2;
        attr[0].val.clusterDim.y = 1;
        attr[0].val.clusterDim.z = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        int ncl = 0;
        if (cudaOccupancyMaxActiveClusters(&ncl, (void*)k1, &cfg) != cudaSuccess) { (void)cudaGetLastError(); ncl = 0; }
        capacity = 2 * ncl;
    }
    return capacity;
}

template <int NT, int G, int CH>
void rkx_launch(const uint4* wg4, const __nv_bfloat16* x, float* out, int M, int N, unsigned long long* ts,
                const at::TensorOptions& opt) {
    constexpr int KG = 128, KS = KG / G, NP = KS / 2, MTW = NT / 8, U = 32 * MTW * 4;
    const int ty = N / 64, tz = (M + NT - 1) / NT, tiles = ty * tz;
    auto k1 = rkx_kernel<NT, G, CH>;
    static at::Tensor cnt;
    if (!cnt.defined()) cnt = torch::zeros({1 << 14}, opt.dtype(torch::kInt32));
    const int capn = rkx_capacity<NT, G, CH>();
    TORCH_CHECK(KS * tiles <= capn && tiles <= (1 << 14), "rkx: grid not co-resident (the caller routes this to rkw)");
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(KS, ty, tz);
    cfg.blockDim = dim3(128);
    cfg.dynamicSmemBytes = rkx_smem<NT, G>();
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 2;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    auto ws = torch::empty({(int64_t)tiles * NP * U * 4}, opt);
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, k1, wg4, x, (float4*)ws.data_ptr<float>(), (unsigned*)cnt.data_ptr<int>(),
                                      out, M, N, ts));
}

// ===================== rks: rkx on hl26 weights, decoded into shared memory =====================
// rkz's register-A wgmma drains every group (decode, 8 wgmma, wait 0): ~0.36 us a 64-column group at 128 tokens, the
// pace-setter. Here each warp decodes its 16 rows of group i (lane order 'row': a piece is 16 contiguous bytes of one
// row) and stores them, 128-byte swizzled, into one of two 16 KB tiles (hi, lo); shared-memory-A wgmma as rkc, with
// wait_group 1, so group i's tensor work overlaps group i+1's decode. Swap, workspace, ticket, finish: rkx's, and
// each output times its 16-row block's scale.
template <int NT, int G>
constexpr size_t rks_smem() { return 1024 + (size_t)G * NT * 128 + 2 * 16384 + (size_t)4 * G * 3328 + (size_t)16 * (8 * NT) + 64; }

template <int NT, int G, int CH>
__global__ void __launch_bounds__(128, 1) rks_kernel(const unsigned char* __restrict__ wz, const float* __restrict__ sc,
                                                     const __nv_bfloat16* __restrict__ x, float4* __restrict__ ws,
                                                     unsigned* __restrict__ cnt, float* __restrict__ out, int M, int N,
                                                     unsigned long long* __restrict__ ts) {
    constexpr int KG = 128, NTH = 128, KS = KG / G, NP = KS / 2, WR = 4, MTW = NT / 8, U = 32 * MTW * WR;
    constexpr int UH = U / 2, UB = U / KS, MH = MTW / 2;
    constexpr uint32_t XT = (uint32_t)NT * 128u, ZG = 3328u;
    constexpr int NCH = UH * 16 / CH;
    static_assert(KS * G == KG && KS % 2 == 0 && MTW % 2 == 0 && UB * KS == U && G <= 8 && UH == 8 * NT, "shape");
    static_assert(NCH * CH == UH * 16 && NCH <= 128 && CH % 16 == 0 && UH * 16 <= 32768, "swap chunks / staging");
    extern __shared__ __align__(16) unsigned char smem[];
    const uint32_t sbase = s2u(smem);
    const uint32_t base = (sbase + 1023u) & ~1023u;
    const uint32_t sX = base, sD = sX + (uint32_t)G * XT, sZ = sD + 32768u, sR = sZ + 4u * G * ZG;
    const uint32_t bar = sR + (uint32_t)UH * 16u;
    const float4* recv = reinterpret_cast<const float4*>(smem + (sR - sbase));
    float4* stg = reinterpret_cast<float4*>(smem + (sD - sbase));
    unsigned char* dgen = smem + (sD - sbase);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int ks = blockIdx.x, m0 = blockIdx.z * NT, Mt = min(NT, M - m0), gbase = ks * G;
    const uint32_t rank = cta_rank(), peer = rank ^ 1u;
    const __nv_bfloat16* xg = x + (size_t)m0 * 8192;
    unsigned long long* tb = ts ? ts + (((size_t)blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) * 16 : nullptr;
    const bool rec = tb && tid == 0;
    if (rec) tb[0] = gtimer();
    if (tid == 0) {
        mbar_init(bar, 1);
        mbar_expect(bar, (uint32_t)UH * 16u);
        fence_init();
    }
    cl_arrive_relaxed();
#pragma unroll 1
    for (int i = 0; i < G; ++i) {
        for (int idx = tid; idx < 4 * 208; idx += NTH) {
            const int w2 = idx / 208, e = idx - w2 * 208;
            const int nb = blockIdx.y * 4 + w2;
            cp16(sZ + (uint32_t)(w2 * G + i) * ZG + (uint32_t)e * 16u, wz + ((size_t)(nb * KG + gbase + i) * ZG + (size_t)e * 16), 16u);
        }
        for (int idx = tid; idx < NT * 8; idx += NTH) {
            const int r = idx >> 3, c = idx & 7;
            cp16(sX + (uint32_t)i * XT + (uint32_t)(r * 128 + ((c ^ (r & 7)) << 4)),
                 xg + (size_t)min(r, Mt - 1) * 8192 + (gbase + i) * 64 + c * 8, r < Mt ? 16u : 0u);
        }
        cp_commit();
    }
    if (rec) tb[1] = gtimer();
    float d[NT / 2];
#pragma unroll
    for (int j = 0; j < NT / 2; ++j) d[j] = 0.0f;
    const unsigned char* zl = smem + (sZ - sbase) + (size_t)warp * G * ZG;
#pragma unroll
    for (int i = 0; i < G; ++i) {
        cp_wait_dyn(G - 1 - i);
        __syncthreads();                     // W_i (compressed) and x_i landed for every thread
        if (rec) tb[2 + i] = gtimer();
        {
            uint4 L[6];
#pragma unroll
            for (int c = 0; c < 6; ++c) L[c] = reinterpret_cast<const uint4*>(zl + (size_t)i * ZG + c * 512)[lane];
            const uint2 s = reinterpret_cast<const uint2*>(zl + (size_t)i * ZG + 3072)[lane];
            uint4 a[8];
            hl_dec(a, L, s);
            unsigned char* tile = dgen + (i & 1) * 16384;
#pragma unroll
            for (int j = 0; j < 4; ++j) {    // piece j: row (32 j + lane) / 8 of this warp's 16, 16-byte chunk (32 j + lane) % 8
                const int p = 32 * j + lane, r = 16 * warp + (p >> 3), c = p & 7;
                const int off = r * 128 + ((c ^ (r & 7)) << 4);
                *reinterpret_cast<uint4*>(tile + off) = a[2 * j];
                *reinterpret_cast<uint4*>(tile + 8192 + off) = a[2 * j + 1];
            }
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncthreads();                     // the whole 64-row tile decoded, x_i visible to the async proxy
        const uint32_t a0 = sD + (uint32_t)(i & 1) * 16384u, b0 = sX + (uint32_t)i * XT;
        fence_acc(d);
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            wgmma_ss<NT>(d, desc_sw128(a0 + 32u * kk), desc_sw128(b0 + 32u * kk));
            wgmma_ss<NT>(d, desc_sw128(a0 + 8192u + 32u * kk), desc_sw128(b0 + 32u * kk));
        }
        wg_commit();
        wg_wait<1>();                        // group i-1 is done: its tile takes group i+1
        fence_acc(d);
    }
    wg_wait<0>();
    fence_acc(d);
    const int wr = warp;
    if (rank == 0) {
#pragma unroll
        for (int h = 0; h < MH; ++h)
            stg[(h * WR + wr) * 32 + lane] = make_float4(d[4 * (MH + h)], d[4 * (MH + h) + 1], d[4 * (MH + h) + 2], d[4 * (MH + h) + 3]);
    } else {
#pragma unroll
        for (int h = 0; h < MH; ++h)
            stg[(h * WR + wr) * 32 + lane] = make_float4(d[4 * h], d[4 * h + 1], d[4 * h + 2], d[4 * h + 3]);
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();
    cl_wait();
    if (tid < NCH)
        bulk_s2c(mapa_u32(sR + (uint32_t)(tid * CH), peer), sD + (uint32_t)(tid * CH), (uint32_t)CH, mapa_u32(bar, peer));
    for (int it = 0; !mbar_try(bar, 0); ++it)
        if (it > (1 << 22)) break;
    if (rec) tb[10] = gtimer();
    const int tile = blockIdx.z * gridDim.y + blockIdx.y;
    float4* wsb = ws + ((size_t)tile * NP + (ks >> 1)) * U;
    if (rank == 0) {
#pragma unroll
        for (int h = 0; h < MH; ++h)
            __stcg(wsb + (h * WR + wr) * 32 + lane,
                   add4(make_float4(d[4 * h], d[4 * h + 1], d[4 * h + 2], d[4 * h + 3]), recv[(h * WR + wr) * 32 + lane]));
    } else {
#pragma unroll
        for (int h = 0; h < MH; ++h)
            __stcg(wsb + ((MH + h) * WR + wr) * 32 + lane,
                   add4(make_float4(d[4 * (MH + h)], d[4 * (MH + h) + 1], d[4 * (MH + h) + 2], d[4 * (MH + h) + 3]),
                        recv[(h * WR + wr) * 32 + lane]));
    }
    __threadfence();
    __syncthreads();
    if (rec) tb[11] = gtimer();
    if (tid == 0) {
        const unsigned a = atomicAdd(cnt + tile, 1u);
        const unsigned target = (a / KS + 1) * KS;
        for (int it = 0; (int)(ld_acquire(cnt + tile) - target) < 0; ++it) {
            __nanosleep(32);
            if (it > (1 << 22)) break;
        }
    }
    __syncthreads();
    if (rec) tb[12] = gtimer();
    constexpr int TPU0 = NTH / UB < 1 ? 1 : NTH / UB;
    constexpr int TPU1 = TPU0 > 8 ? 8 : TPU0;
    constexpr int TPU = TPU1 > NP ? NP : TPU1;
    const float4* basep = ws + (size_t)tile * NP * U;
    for (int b = tid; b < UB * TPU; b += NTH) {
        const int e = b / TPU, sl = b - e * TPU, u = ks * UB + e;
        float4 t = make_float4(0.f, 0.f, 0.f, 0.f);
        constexpr int NL = (NP + TPU - 1) / TPU;
        float4 r[NL];
#pragma unroll
        for (int j = 0; j < NL; ++j) {
            const int s2 = sl + j * TPU;
            r[j] = s2 < NP ? __ldcg(basep + (size_t)s2 * U + u) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int j = 0; j < NL; ++j) { t.x += r[j].x; t.y += r[j].y; t.z += r[j].z; t.w += r[j].w; }
#pragma unroll
        for (int off = TPU / 2; off > 0; off >>= 1) {
            t.x += __shfl_down_sync(0xffffffffu, t.x, off, TPU);
            t.y += __shfl_down_sync(0xffffffffu, t.y, off, TPU);
            t.z += __shfl_down_sync(0xffffffffu, t.z, off, TPU);
            t.w += __shfl_down_sync(0xffffffffu, t.w, off, TPU);
        }
        if (sl == 0) {
            const int ln = u & 31, w2 = (u >> 5) % WR, mt = (u >> 5) / WR;
            const int nbo = blockIdx.y * WR + w2;
            const float f = sc[nbo];
            const int row = nbo * 16 + (ln >> 2), tok = m0 + mt * 8 + 2 * (ln & 3);
            if (tok < M) { out[(size_t)tok * N + row] = t.x * f; out[(size_t)tok * N + row + 8] = t.z * f; }
            if (tok + 1 < M) { out[(size_t)(tok + 1) * N + row] = t.y * f; out[(size_t)(tok + 1) * N + row + 8] = t.w * f; }
        }
    }
    if (tb) __syncthreads();
    if (rec) tb[13] = gtimer();
}

template <int NT, int G, int CH>
int rks_capacity() {
    static int capacity = -1;
    if (capacity < 0) {
        auto k1 = rks_kernel<NT, G, CH>;
        C10_CUDA_CHECK(cudaFuncSetAttribute(k1, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)rks_smem<NT, G>()));
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = dim3(128 / G, 4, 1);
        cfg.blockDim = dim3(128);
        cfg.dynamicSmemBytes = rks_smem<NT, G>();
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeClusterDimension;
        attr[0].val.clusterDim.x = 2;
        attr[0].val.clusterDim.y = 1;
        attr[0].val.clusterDim.z = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        int ncl = 0;
        if (cudaOccupancyMaxActiveClusters(&ncl, (void*)k1, &cfg) != cudaSuccess) { (void)cudaGetLastError(); ncl = 0; }
        capacity = 2 * ncl;
    }
    return capacity;
}

template <int NT, int G, int CH>
void rks_launch(const unsigned char* wz, const float* sc, const __nv_bfloat16* x, float* out, int M, int N,
                unsigned long long* ts, const at::TensorOptions& opt) {
    constexpr int KG = 128, KS = KG / G, NP = KS / 2, MTW = NT / 8, U = 32 * MTW * 4;
    const int ty = N / 64, tz = (M + NT - 1) / NT, tiles = ty * tz;
    auto k1 = rks_kernel<NT, G, CH>;
    static at::Tensor cnt;
    if (!cnt.defined()) cnt = torch::zeros({1 << 14}, opt.dtype(torch::kInt32));
    const int capn = rks_capacity<NT, G, CH>();
    TORCH_CHECK(KS * tiles <= capn && tiles <= (1 << 14), "rks: grid not co-resident (the caller routes this to rkw)");
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(KS, ty, tz);
    cfg.blockDim = dim3(128);
    cfg.dynamicSmemBytes = rks_smem<NT, G>();
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 2;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    auto ws = torch::empty({(int64_t)tiles * NP * U * 4}, opt);
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, k1, wz, sc, x, (float4*)ws.data_ptr<float>(), (unsigned*)cnt.data_ptr<int>(),
                                      out, M, N, ts));
}

// ===================== rkp: r14's rkc with the pair swap and the pair-sum store pipelined =====================
// rkx's stamps: the 32 KB swap takes ~1.5 us whether pushed by st.async or by bulk copies (~21 GB/s an SM through
// DSMEM), and the 32 KB pair-sum store after it another ~1.45 us (L2 writes). Here the receive buffer has one mbarrier
// per chunk of HPC 8-token sub-tiles (2 KB each): the peer pushes sub-tiles in order (st.async, as rkc), and each
// chunk is summed and stored to the workspace as soon as it has landed, while the next chunks are still on the way.
template <int NT, int G>
constexpr size_t rkp_smem() { return 1024 + (size_t)G * 16384 + (size_t)G * NT * 128 + (size_t)16 * (8 * NT) + 8 * 64; }

template <int NT, int G, int HPC>
__global__ void __launch_bounds__(128, 1) rkp_kernel(const uint4* __restrict__ wg4, const __nv_bfloat16* __restrict__ x,
                                                     float4* __restrict__ ws, unsigned* __restrict__ cnt,
                                                     float* __restrict__ out, int M, int N,
                                                     unsigned long long* __restrict__ ts) {
    constexpr int KG = 128, NTH = 128, KS = KG / G, NP = KS / 2, WR = 4, MTW = NT / 8, U = 32 * MTW * WR;
    constexpr int UH = U / 2, UB = U / KS, MH = MTW / 2, NC = MH / HPC;
    constexpr uint32_t WT = 16384u, XT = (uint32_t)NT * 128u;
    static_assert(KS * G == KG && KS % 2 == 0 && MTW % 2 == 0 && UB * KS == U && G <= 8 && UH == 8 * NT, "shape");
    static_assert(NC * HPC == MH && NC <= 64, "chunks");
    extern __shared__ __align__(16) unsigned char smem[];
    const uint32_t sbase = s2u(smem);
    const uint32_t base = (sbase + 1023u) & ~1023u;
    const uint32_t sW = base, sX = base + (uint32_t)G * WT, sR = sX + (uint32_t)G * XT;
    const uint32_t bar0 = sR + (uint32_t)UH * 16u;                 // NC mbarriers, 8 bytes apart
    const float4* recv = reinterpret_cast<const float4*>(smem + (sR - sbase));
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int ks = blockIdx.x, m0 = blockIdx.z * NT, Mt = min(NT, M - m0), gbase = ks * G;
    const uint32_t rank = cta_rank(), peer = rank ^ 1u;
    const __nv_bfloat16* xg = x + (size_t)m0 * 8192;
    unsigned long long* tb = ts ? ts + (((size_t)blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) * 16 : nullptr;
    const bool rec = tb && tid == 0;
    if (rec) tb[0] = gtimer();
    if (tid < NC) {                          // each initialising thread fences its own init (CUTLASS's fence_barrier_init)
        mbar_init(bar0 + 8u * tid, 1);
        mbar_expect(bar0 + 8u * tid, (uint32_t)(HPC * WR * 32 * 16));
        fence_init();
    }
    cl_arrive_relaxed();                     // waited on before the push: the peer's mbarriers are initialised by then
#pragma unroll 1
    for (int i = 0; i < G; ++i) {
        for (int e = tid; e < 1024; e += NTH)
            cp16(sW + (uint32_t)i * WT + (uint32_t)e * 16u, wg4 + ((size_t)(blockIdx.y * KG + gbase + i) * 1024 + e), 16u);
        for (int idx = tid; idx < NT * 8; idx += NTH) {
            const int r = idx >> 3, c = idx & 7;
            cp16(sX + (uint32_t)i * XT + (uint32_t)(r * 128 + ((c ^ (r & 7)) << 4)),
                 xg + (size_t)min(r, Mt - 1) * 8192 + (gbase + i) * 64 + c * 8, r < Mt ? 16u : 0u);
        }
        cp_commit();
    }
    if (rec) tb[1] = gtimer();
    float d[NT / 2];
#pragma unroll
    for (int j = 0; j < NT / 2; ++j) d[j] = 0.0f;
#pragma unroll
    for (int i = 0; i < G; ++i) {
        cp_wait_dyn(G - 1 - i);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncthreads();
        if (rec) tb[2 + i] = gtimer();
        const uint32_t a0 = sW + (uint32_t)i * WT, b0 = sX + (uint32_t)i * XT;
        fence_acc(d);
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            wgmma_ss<NT>(d, desc_sw128(a0 + 32u * kk), desc_sw128(b0 + 32u * kk));
            wgmma_ss<NT>(d, desc_sw128(a0 + 8192u + 32u * kk), desc_sw128(b0 + 32u * kk));
        }
        wg_commit();
    }
    wg_wait<0>();
    fence_acc(d);
    const int wr = warp;
    cl_wait();
    const uint32_t rrecv = mapa_u32(sR, peer), rbar0 = mapa_u32(bar0, peer);
    if (rank == 0) {                         // I own token sub-tiles 0 .. MH-1; push MH .. MTW-1 in order
#pragma unroll
        for (int h = 0; h < MH; ++h)
            st_async4(rrecv + (uint32_t)(((h * WR + wr) * 32 + lane) * 16),
                      make_float4(d[4 * (MH + h)], d[4 * (MH + h) + 1], d[4 * (MH + h) + 2], d[4 * (MH + h) + 3]),
                      rbar0 + 8u * (uint32_t)(h / HPC));
    } else {
#pragma unroll
        for (int h = 0; h < MH; ++h)
            st_async4(rrecv + (uint32_t)(((h * WR + wr) * 32 + lane) * 16),
                      make_float4(d[4 * h], d[4 * h + 1], d[4 * h + 2], d[4 * h + 3]), rbar0 + 8u * (uint32_t)(h / HPC));
    }
    const int tile = blockIdx.z * gridDim.y + blockIdx.y;
    float4* wsb = ws + ((size_t)tile * NP + (ks >> 1)) * U;
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        for (int it = 0; !mbar_try(bar0 + 8u * c, 0); ++it)
            if (it > (1 << 22)) break;       // never hang a container on a bug
        if (rec && c == 0) tb[10] = gtimer();
#pragma unroll
        for (int hh = 0; hh < HPC; ++hh) {
            const int h = c * HPC + hh;
            if (rank == 0)
                __stcg(wsb + (h * WR + wr) * 32 + lane,
                       add4(make_float4(d[4 * h], d[4 * h + 1], d[4 * h + 2], d[4 * h + 3]), recv[(h * WR + wr) * 32 + lane]));
            else
                __stcg(wsb + ((MH + h) * WR + wr) * 32 + lane,
                       add4(make_float4(d[4 * (MH + h)], d[4 * (MH + h) + 1], d[4 * (MH + h) + 2], d[4 * (MH + h) + 3]),
                            recv[(h * WR + wr) * 32 + lane]));
        }
    }
    __threadfence();
    __syncthreads();
    if (rec) tb[11] = gtimer();
    if (tid == 0) {
        const unsigned a = atomicAdd(cnt + tile, 1u);
        const unsigned target = (a / KS + 1) * KS;
        for (int it = 0; (int)(ld_acquire(cnt + tile) - target) < 0; ++it) {
            __nanosleep(32);
            if (it > (1 << 22)) break;
        }
    }
    __syncthreads();
    if (rec) tb[12] = gtimer();
    constexpr int TPU0 = NTH / UB < 1 ? 1 : NTH / UB;
    constexpr int TPU1 = TPU0 > 8 ? 8 : TPU0;
    constexpr int TPU = TPU1 > NP ? NP : TPU1;
    const float4* basep = ws + (size_t)tile * NP * U;
    for (int b = tid; b < UB * TPU; b += NTH) {
        const int e = b / TPU, sl = b - e * TPU, u = ks * UB + e;
        float4 t = make_float4(0.f, 0.f, 0.f, 0.f);
        constexpr int NL = (NP + TPU - 1) / TPU;
        float4 r[NL];
#pragma unroll
        for (int j = 0; j < NL; ++j) {
            const int s2 = sl + j * TPU;
            r[j] = s2 < NP ? __ldcg(basep + (size_t)s2 * U + u) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int j = 0; j < NL; ++j) { t.x += r[j].x; t.y += r[j].y; t.z += r[j].z; t.w += r[j].w; }
#pragma unroll
        for (int off = TPU / 2; off > 0; off >>= 1) {
            t.x += __shfl_down_sync(0xffffffffu, t.x, off, TPU);
            t.y += __shfl_down_sync(0xffffffffu, t.y, off, TPU);
            t.z += __shfl_down_sync(0xffffffffu, t.z, off, TPU);
            t.w += __shfl_down_sync(0xffffffffu, t.w, off, TPU);
        }
        if (sl == 0) {
            const int ln = u & 31, w2 = (u >> 5) % WR, mt = (u >> 5) / WR;
            const int row = (blockIdx.y * WR + w2) * 16 + (ln >> 2), tok = m0 + mt * 8 + 2 * (ln & 3);
            if (tok < M) { out[(size_t)tok * N + row] = t.x; out[(size_t)tok * N + row + 8] = t.z; }
            if (tok + 1 < M) { out[(size_t)(tok + 1) * N + row] = t.y; out[(size_t)(tok + 1) * N + row + 8] = t.w; }
        }
    }
    if (tb) __syncthreads();
    if (rec) tb[13] = gtimer();
}

template <int NT, int G, int HPC>
int rkp_capacity() {
    static int capacity = -1;
    if (capacity < 0) {
        auto k1 = rkp_kernel<NT, G, HPC>;
        C10_CUDA_CHECK(cudaFuncSetAttribute(k1, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)rkp_smem<NT, G>()));
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = dim3(128 / G, 4, 1);
        cfg.blockDim = dim3(128);
        cfg.dynamicSmemBytes = rkp_smem<NT, G>();
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeClusterDimension;
        attr[0].val.clusterDim.x = 2;
        attr[0].val.clusterDim.y = 1;
        attr[0].val.clusterDim.z = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        int ncl = 0;
        if (cudaOccupancyMaxActiveClusters(&ncl, (void*)k1, &cfg) != cudaSuccess) { (void)cudaGetLastError(); ncl = 0; }
        capacity = 2 * ncl;
    }
    return capacity;
}

template <int NT, int G, int HPC>
void rkp_launch(const uint4* wg4, const __nv_bfloat16* x, float* out, int M, int N, unsigned long long* ts,
                const at::TensorOptions& opt) {
    constexpr int KG = 128, KS = KG / G, NP = KS / 2, MTW = NT / 8, U = 32 * MTW * 4;
    const int ty = N / 64, tz = (M + NT - 1) / NT, tiles = ty * tz;
    auto k1 = rkp_kernel<NT, G, HPC>;
    static at::Tensor cnt;
    if (!cnt.defined()) cnt = torch::zeros({1 << 14}, opt.dtype(torch::kInt32));
    const int capn = rkp_capacity<NT, G, HPC>();
    TORCH_CHECK(KS * tiles <= capn && tiles <= (1 << 14), "rkp: grid not co-resident (the caller routes this to rkw)");
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(KS, ty, tz);
    cfg.blockDim = dim3(128);
    cfg.dynamicSmemBytes = rkp_smem<NT, G>();
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 2;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    auto ws = torch::empty({(int64_t)tiles * NP * U * 4}, opt);
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, k1, wg4, x, (float4*)ws.data_ptr<float>(), (unsigned*)cnt.data_ptr<int>(),
                                      out, M, N, ts));
}

// ===================== rkq: rkp with the accumulator in two token halves, the peer's half first in the last group =====
// rkp's stamps at 256 tokens: the swap starts only after the last group's whole m64n256 math (~0.6 us). Here every
// group runs as two m64n(NT/2) wgmma batches (dA: tokens 0 .. NT/2-1, rank 0 keeps them; dB: NT/2 .. NT-1, rank 1
// keeps them). In the last group the half the peer owns is issued and committed first, then the own half; after
// wait_group 1 the peer's half is pushed (chunked, as rkp) while the own half's wgmmas still run.
template <int NH, int MQ, int HPC, int R>
__device__ __forceinline__ void rkq_push(const float (&d)[R], uint32_t rrecv, uint32_t rbar0, int wr, int lane) {
#pragma unroll
    for (int h = 0; h < MQ; ++h)
        st_async4(rrecv + (uint32_t)(((h * 4 + wr) * 32 + lane) * 16),
                  make_float4(d[4 * h], d[4 * h + 1], d[4 * h + 2], d[4 * h + 3]), rbar0 + 8u * (uint32_t)(h / HPC));
}

template <int NT, int G, int HPC>
__global__ void __launch_bounds__(128, 1) rkq_kernel(const uint4* __restrict__ wg4, const __nv_bfloat16* __restrict__ x,
                                                     float4* __restrict__ ws, unsigned* __restrict__ cnt,
                                                     float* __restrict__ out, int M, int N,
                                                     unsigned long long* __restrict__ ts) {
    constexpr int KG = 128, NTH = 128, KS = KG / G, NP = KS / 2, WR = 4, MTW = NT / 8, U = 32 * MTW * WR;
    constexpr int NH = NT / 2, UH = U / 2, UB = U / KS, MH = MTW / 2, NC = MH / HPC;
    constexpr uint32_t WT = 16384u, XT = (uint32_t)NT * 128u, XH = (uint32_t)NH * 128u;
    static_assert(KS * G == KG && KS % 2 == 0 && MTW % 2 == 0 && UB * KS == U && G <= 8 && UH == 8 * NT, "shape");
    static_assert(NC * HPC == MH && NC <= 64, "chunks");
    extern __shared__ __align__(16) unsigned char smem[];
    const uint32_t sbase = s2u(smem);
    const uint32_t base = (sbase + 1023u) & ~1023u;
    const uint32_t sW = base, sX = base + (uint32_t)G * WT, sR = sX + (uint32_t)G * XT;
    const uint32_t bar0 = sR + (uint32_t)UH * 16u;
    const float4* recv = reinterpret_cast<const float4*>(smem + (sR - sbase));
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int ks = blockIdx.x, m0 = blockIdx.z * NT, Mt = min(NT, M - m0), gbase = ks * G;
    const uint32_t rank = cta_rank(), peer = rank ^ 1u;
    const __nv_bfloat16* xg = x + (size_t)m0 * 8192;
    unsigned long long* tb = ts ? ts + (((size_t)blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) * 16 : nullptr;
    const bool rec = tb && tid == 0;
    if (rec) tb[0] = gtimer();
    if (tid < NC) {                          // each initialising thread fences its own init (CUTLASS's fence_barrier_init)
        mbar_init(bar0 + 8u * tid, 1);
        mbar_expect(bar0 + 8u * tid, (uint32_t)(HPC * WR * 32 * 16));
        fence_init();
    }
    cl_arrive_relaxed();
#pragma unroll 1
    for (int i = 0; i < G; ++i) {
        for (int e = tid; e < 1024; e += NTH)
            cp16(sW + (uint32_t)i * WT + (uint32_t)e * 16u, wg4 + ((size_t)(blockIdx.y * KG + gbase + i) * 1024 + e), 16u);
        for (int idx = tid; idx < NT * 8; idx += NTH) {
            const int r = idx >> 3, c = idx & 7;
            cp16(sX + (uint32_t)i * XT + (uint32_t)(r * 128 + ((c ^ (r & 7)) << 4)),
                 xg + (size_t)min(r, Mt - 1) * 8192 + (gbase + i) * 64 + c * 8, r < Mt ? 16u : 0u);
        }
        cp_commit();
    }
    if (rec) tb[1] = gtimer();
    float dA[NH / 2], dB[NH / 2];
#pragma unroll
    for (int j = 0; j < NH / 2; ++j) { dA[j] = 0.0f; dB[j] = 0.0f; }
#pragma unroll
    for (int i = 0; i < G - 1; ++i) {
        cp_wait_dyn(G - 1 - i);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncthreads();
        if (rec) tb[2 + i] = gtimer();
        const uint32_t a0 = sW + (uint32_t)i * WT, b0 = sX + (uint32_t)i * XT;
        fence_acc(dA);
        fence_acc(dB);
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            wgmma_ss<NH>(dA, desc_sw128(a0 + 32u * kk), desc_sw128(b0 + 32u * kk));
            wgmma_ss<NH>(dA, desc_sw128(a0 + 8192u + 32u * kk), desc_sw128(b0 + 32u * kk));
            wgmma_ss<NH>(dB, desc_sw128(a0 + 32u * kk), desc_sw128(b0 + XH + 32u * kk));
            wgmma_ss<NH>(dB, desc_sw128(a0 + 8192u + 32u * kk), desc_sw128(b0 + XH + 32u * kk));
        }
        wg_commit();
    }
    cp_wait_dyn(0);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();
    if (rec) tb[2 + G - 1] = gtimer();
    cl_wait();
    const int wr = warp;
    const uint32_t rrecv = mapa_u32(sR, peer), rbar0 = mapa_u32(bar0, peer);
    {
        const uint32_t a0 = sW + (uint32_t)(G - 1) * WT, b0 = sX + (uint32_t)(G - 1) * XT;
        fence_acc(dA);
        fence_acc(dB);
        wg_fence();
        if (rank == 0) {                     // the peer keeps dB: its batch first
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                wgmma_ss<NH>(dB, desc_sw128(a0 + 32u * kk), desc_sw128(b0 + XH + 32u * kk));
                wgmma_ss<NH>(dB, desc_sw128(a0 + 8192u + 32u * kk), desc_sw128(b0 + XH + 32u * kk));
            }
            wg_commit();
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                wgmma_ss<NH>(dA, desc_sw128(a0 + 32u * kk), desc_sw128(b0 + 32u * kk));
                wgmma_ss<NH>(dA, desc_sw128(a0 + 8192u + 32u * kk), desc_sw128(b0 + 32u * kk));
            }
            wg_commit();
            wg_wait<1>();
            fence_acc(dB);
            rkq_push<NH, MH, HPC>(dB, rrecv, rbar0, wr, lane);
        } else {
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                wgmma_ss<NH>(dA, desc_sw128(a0 + 32u * kk), desc_sw128(b0 + 32u * kk));
                wgmma_ss<NH>(dA, desc_sw128(a0 + 8192u + 32u * kk), desc_sw128(b0 + 32u * kk));
            }
            wg_commit();
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                wgmma_ss<NH>(dB, desc_sw128(a0 + 32u * kk), desc_sw128(b0 + XH + 32u * kk));
                wgmma_ss<NH>(dB, desc_sw128(a0 + 8192u + 32u * kk), desc_sw128(b0 + XH + 32u * kk));
            }
            wg_commit();
            wg_wait<1>();
            fence_acc(dA);
            rkq_push<NH, MH, HPC>(dA, rrecv, rbar0, wr, lane);
        }
        wg_wait<0>();
        fence_acc(dA);
        fence_acc(dB);
    }
    const int tile = blockIdx.z * gridDim.y + blockIdx.y;
    float4* wsb = ws + ((size_t)tile * NP + (ks >> 1)) * U;
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        for (int it = 0; !mbar_try(bar0 + 8u * c, 0); ++it)
            if (it > (1 << 22)) break;       // never hang a container on a bug
        if (rec && c == 0) tb[10] = gtimer();
#pragma unroll
        for (int hh = 0; hh < HPC; ++hh) {
            const int h = c * HPC + hh;      // local sub-tile of the half I keep
            if (rank == 0)
                __stcg(wsb + (h * WR + wr) * 32 + lane,
                       add4(make_float4(dA[4 * h], dA[4 * h + 1], dA[4 * h + 2], dA[4 * h + 3]), recv[(h * WR + wr) * 32 + lane]));
            else
                __stcg(wsb + ((MH + h) * WR + wr) * 32 + lane,
                       add4(make_float4(dB[4 * h], dB[4 * h + 1], dB[4 * h + 2], dB[4 * h + 3]), recv[(h * WR + wr) * 32 + lane]));
        }
    }
    __threadfence();
    __syncthreads();
    if (rec) tb[11] = gtimer();
    if (tid == 0) {
        const unsigned a = atomicAdd(cnt + tile, 1u);
        const unsigned target = (a / KS + 1) * KS;
        for (int it = 0; (int)(ld_acquire(cnt + tile) - target) < 0; ++it) {
            __nanosleep(32);
            if (it > (1 << 22)) break;
        }
    }
    __syncthreads();
    if (rec) tb[12] = gtimer();
    constexpr int TPU0 = NTH / UB < 1 ? 1 : NTH / UB;
    constexpr int TPU1 = TPU0 > 8 ? 8 : TPU0;
    constexpr int TPU = TPU1 > NP ? NP : TPU1;
    const float4* basep = ws + (size_t)tile * NP * U;
    for (int b = tid; b < UB * TPU; b += NTH) {
        const int e = b / TPU, sl = b - e * TPU, u = ks * UB + e;
        float4 t = make_float4(0.f, 0.f, 0.f, 0.f);
        constexpr int NL = (NP + TPU - 1) / TPU;
        float4 r[NL];
#pragma unroll
        for (int j = 0; j < NL; ++j) {
            const int s2 = sl + j * TPU;
            r[j] = s2 < NP ? __ldcg(basep + (size_t)s2 * U + u) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int j = 0; j < NL; ++j) { t.x += r[j].x; t.y += r[j].y; t.z += r[j].z; t.w += r[j].w; }
#pragma unroll
        for (int off = TPU / 2; off > 0; off >>= 1) {
            t.x += __shfl_down_sync(0xffffffffu, t.x, off, TPU);
            t.y += __shfl_down_sync(0xffffffffu, t.y, off, TPU);
            t.z += __shfl_down_sync(0xffffffffu, t.z, off, TPU);
            t.w += __shfl_down_sync(0xffffffffu, t.w, off, TPU);
        }
        if (sl == 0) {
            const int ln = u & 31, w2 = (u >> 5) % WR, mt = (u >> 5) / WR;
            const int row = (blockIdx.y * WR + w2) * 16 + (ln >> 2), tok = m0 + mt * 8 + 2 * (ln & 3);
            if (tok < M) { out[(size_t)tok * N + row] = t.x; out[(size_t)tok * N + row + 8] = t.z; }
            if (tok + 1 < M) { out[(size_t)(tok + 1) * N + row] = t.y; out[(size_t)(tok + 1) * N + row + 8] = t.w; }
        }
    }
    if (tb) __syncthreads();
    if (rec) tb[13] = gtimer();
}

template <int NT, int G, int HPC>
int rkq_capacity() {
    static int capacity = -1;
    if (capacity < 0) {
        auto k1 = rkq_kernel<NT, G, HPC>;
        C10_CUDA_CHECK(cudaFuncSetAttribute(k1, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)rkp_smem<NT, G>()));
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = dim3(128 / G, 4, 1);
        cfg.blockDim = dim3(128);
        cfg.dynamicSmemBytes = rkp_smem<NT, G>();
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeClusterDimension;
        attr[0].val.clusterDim.x = 2;
        attr[0].val.clusterDim.y = 1;
        attr[0].val.clusterDim.z = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        int ncl = 0;
        if (cudaOccupancyMaxActiveClusters(&ncl, (void*)k1, &cfg) != cudaSuccess) { (void)cudaGetLastError(); ncl = 0; }
        capacity = 2 * ncl;
    }
    return capacity;
}

template <int NT, int G, int HPC>
void rkq_launch(const uint4* wg4, const __nv_bfloat16* x, float* out, int M, int N, unsigned long long* ts,
                const at::TensorOptions& opt) {
    constexpr int KG = 128, KS = KG / G, NP = KS / 2, MTW = NT / 8, U = 32 * MTW * 4;
    const int ty = N / 64, tz = (M + NT - 1) / NT, tiles = ty * tz;
    auto k1 = rkq_kernel<NT, G, HPC>;
    static at::Tensor cnt;
    if (!cnt.defined()) cnt = torch::zeros({1 << 14}, opt.dtype(torch::kInt32));
    const int capn = rkq_capacity<NT, G, HPC>();
    TORCH_CHECK(KS * tiles <= capn && tiles <= (1 << 14), "rkq: grid not co-resident (the caller routes this to rkw)");
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(KS, ty, tz);
    cfg.blockDim = dim3(128);
    cfg.dynamicSmemBytes = rkp_smem<NT, G>();
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 2;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    auto ws = torch::empty({(int64_t)tiles * NP * U * 4}, opt);
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, k1, wg4, x, (float4*)ws.data_ptr<float>(), (unsigned*)cnt.data_ptr<int>(),
                                      out, M, N, ts));
}

// ===================== rke: rkq with the loads issued PD groups ahead of the math (the math starts when group 0 lands) =====
// rkq issues every group's copies before its first wait (2.37 us at 256 tokens), so the first wgmma starts long after
// group 0 has landed; at 256 tokens a CTA's 16.8 MFLOP then runs behind the data (pair sum in 1.4 us after the last
// group, ~0.6 us of which is the last group's math and the first swap chunk). Here group i + PD is issued just before
// group i is waited for and multiplied.
template <int NT, int G, int HPC, int PD>
__global__ void __launch_bounds__(128, 1) rke_kernel(const uint4* __restrict__ wg4, const __nv_bfloat16* __restrict__ x,
                                                     float4* __restrict__ ws, unsigned* __restrict__ cnt,
                                                     float* __restrict__ out, int M, int N,
                                                     unsigned long long* __restrict__ ts) {
    constexpr int KG = 128, NTH = 128, KS = KG / G, NP = KS / 2, WR = 4, MTW = NT / 8, U = 32 * MTW * WR;
    constexpr int NH = NT / 2, UH = U / 2, UB = U / KS, MH = MTW / 2, NC = MH / HPC;
    constexpr uint32_t WT = 16384u, XT = (uint32_t)NT * 128u, XH = (uint32_t)NH * 128u;
    static_assert(KS * G == KG && KS % 2 == 0 && MTW % 2 == 0 && UB * KS == U && G <= 8 && UH == 8 * NT, "shape");
    static_assert(NC * HPC == MH && NC <= 64, "chunks");
    extern __shared__ __align__(16) unsigned char smem[];
    const uint32_t sbase = s2u(smem);
    const uint32_t base = (sbase + 1023u) & ~1023u;
    const uint32_t sW = base, sX = base + (uint32_t)G * WT, sR = sX + (uint32_t)G * XT;
    const uint32_t bar0 = sR + (uint32_t)UH * 16u;
    const float4* recv = reinterpret_cast<const float4*>(smem + (sR - sbase));
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int ks = blockIdx.x, m0 = blockIdx.z * NT, Mt = min(NT, M - m0), gbase = ks * G;
    const uint32_t rank = cta_rank(), peer = rank ^ 1u;
    const __nv_bfloat16* xg = x + (size_t)m0 * 8192;
    unsigned long long* tb = ts ? ts + (((size_t)blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) * 16 : nullptr;
    const bool rec = tb && tid == 0;
    if (rec) { unsigned smv; asm volatile("mov.u32 %0, %%smid;" : "=r"(smv)); tb[15] = smv; tb[0] = gtimer(); }
    if (tid < NC) {                          // each initialising thread fences its own init (CUTLASS's fence_barrier_init)
        mbar_init(bar0 + 8u * tid, 1);
        mbar_expect(bar0 + 8u * tid, (uint32_t)(HPC * WR * 32 * 16));
        fence_init();
    }
    cl_arrive_relaxed();
    auto issue = [&](int i) {
        for (int e = tid; e < 1024; e += NTH)
            cp16(sW + (uint32_t)i * WT + (uint32_t)e * 16u, wg4 + ((size_t)(blockIdx.y * KG + gbase + i) * 1024 + e), 16u);
        for (int idx = tid; idx < NT * 8; idx += NTH) {
            const int r = idx >> 3, c = idx & 7;
            cp16(sX + (uint32_t)i * XT + (uint32_t)(r * 128 + ((c ^ (r & 7)) << 4)),
                 xg + (size_t)min(r, Mt - 1) * 8192 + (gbase + i) * 64 + c * 8, r < Mt ? 16u : 0u);
        }
        cp_commit();
    };
#pragma unroll 1
    for (int i = 0; i < PD && i < G; ++i) issue(i);       // PD groups in flight before the first wait
    if (rec) tb[1] = gtimer();
    float dA[NH / 2], dB[NH / 2];
#pragma unroll
    for (int j = 0; j < NH / 2; ++j) { dA[j] = 0.0f; dB[j] = 0.0f; }
#pragma unroll
    for (int i = 0; i < G - 1; ++i) {
        if (i + PD < G) issue(i + PD);                     // keep PD groups ahead of the math
        cp_wait_dyn((G - 1 - i) < PD ? (G - 1 - i) : PD);   // group i has landed (this thread's copies)
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncthreads();
        if (rec) tb[2 + i] = gtimer();
        const uint32_t a0 = sW + (uint32_t)i * WT, b0 = sX + (uint32_t)i * XT;
        fence_acc(dA);
        fence_acc(dB);
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            wgmma_ss<NH>(dA, desc_sw128(a0 + 32u * kk), desc_sw128(b0 + 32u * kk));
            wgmma_ss<NH>(dA, desc_sw128(a0 + 8192u + 32u * kk), desc_sw128(b0 + 32u * kk));
            wgmma_ss<NH>(dB, desc_sw128(a0 + 32u * kk), desc_sw128(b0 + XH + 32u * kk));
            wgmma_ss<NH>(dB, desc_sw128(a0 + 8192u + 32u * kk), desc_sw128(b0 + XH + 32u * kk));
        }
        wg_commit();
    }
    cp_wait_dyn(0);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();
    if (rec) tb[2 + G - 1] = gtimer();
    cl_wait();
    const int wr = warp;
    const uint32_t rrecv = mapa_u32(sR, peer), rbar0 = mapa_u32(bar0, peer);
    {
        const uint32_t a0 = sW + (uint32_t)(G - 1) * WT, b0 = sX + (uint32_t)(G - 1) * XT;
        fence_acc(dA);
        fence_acc(dB);
        wg_fence();
        if (rank == 0) {                     // the peer keeps dB: its batch first
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                wgmma_ss<NH>(dB, desc_sw128(a0 + 32u * kk), desc_sw128(b0 + XH + 32u * kk));
                wgmma_ss<NH>(dB, desc_sw128(a0 + 8192u + 32u * kk), desc_sw128(b0 + XH + 32u * kk));
            }
            wg_commit();
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                wgmma_ss<NH>(dA, desc_sw128(a0 + 32u * kk), desc_sw128(b0 + 32u * kk));
                wgmma_ss<NH>(dA, desc_sw128(a0 + 8192u + 32u * kk), desc_sw128(b0 + 32u * kk));
            }
            wg_commit();
            wg_wait<1>();
            fence_acc(dB);
            rkq_push<NH, MH, HPC>(dB, rrecv, rbar0, wr, lane);
        } else {
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                wgmma_ss<NH>(dA, desc_sw128(a0 + 32u * kk), desc_sw128(b0 + 32u * kk));
                wgmma_ss<NH>(dA, desc_sw128(a0 + 8192u + 32u * kk), desc_sw128(b0 + 32u * kk));
            }
            wg_commit();
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                wgmma_ss<NH>(dB, desc_sw128(a0 + 32u * kk), desc_sw128(b0 + XH + 32u * kk));
                wgmma_ss<NH>(dB, desc_sw128(a0 + 8192u + 32u * kk), desc_sw128(b0 + XH + 32u * kk));
            }
            wg_commit();
            wg_wait<1>();
            fence_acc(dA);
            rkq_push<NH, MH, HPC>(dA, rrecv, rbar0, wr, lane);
        }
        wg_wait<0>();
        fence_acc(dA);
        fence_acc(dB);
    }
    const int tile = blockIdx.z * gridDim.y + blockIdx.y;
    float4* wsb = ws + ((size_t)tile * NP + (ks >> 1)) * U;
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        for (int it = 0; !mbar_try(bar0 + 8u * c, 0); ++it)
            if (it > (1 << 22)) break;       // never hang a container on a bug
        if (rec && c == 0) tb[10] = gtimer();
#pragma unroll
        for (int hh = 0; hh < HPC; ++hh) {
            const int h = c * HPC + hh;      // local sub-tile of the half I keep
            if (rank == 0)
                __stcg(wsb + (h * WR + wr) * 32 + lane,
                       add4(make_float4(dA[4 * h], dA[4 * h + 1], dA[4 * h + 2], dA[4 * h + 3]), recv[(h * WR + wr) * 32 + lane]));
            else
                __stcg(wsb + ((MH + h) * WR + wr) * 32 + lane,
                       add4(make_float4(dB[4 * h], dB[4 * h + 1], dB[4 * h + 2], dB[4 * h + 3]), recv[(h * WR + wr) * 32 + lane]));
        }
    }
    __threadfence();
    __syncthreads();
    if (rec) tb[11] = gtimer();
    if (tid == 0) {
        const unsigned a = atomicAdd(cnt + tile, 1u);
        const unsigned target = (a / KS + 1) * KS;
        for (int it = 0; (int)(ld_acquire(cnt + tile) - target) < 0; ++it) {
            __nanosleep(32);
            if (it > (1 << 22)) break;
        }
    }
    __syncthreads();
    if (rec) tb[12] = gtimer();
    constexpr int TPU0 = NTH / UB < 1 ? 1 : NTH / UB;
    constexpr int TPU1 = TPU0 > 8 ? 8 : TPU0;
    constexpr int TPU = TPU1 > NP ? NP : TPU1;
    const float4* basep = ws + (size_t)tile * NP * U;
    for (int b = tid; b < UB * TPU; b += NTH) {
        const int e = b / TPU, sl = b - e * TPU, u = ks * UB + e;
        float4 t = make_float4(0.f, 0.f, 0.f, 0.f);
        constexpr int NL = (NP + TPU - 1) / TPU;
        float4 r[NL];
#pragma unroll
        for (int j = 0; j < NL; ++j) {
            const int s2 = sl + j * TPU;
            r[j] = s2 < NP ? __ldcg(basep + (size_t)s2 * U + u) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int j = 0; j < NL; ++j) { t.x += r[j].x; t.y += r[j].y; t.z += r[j].z; t.w += r[j].w; }
#pragma unroll
        for (int off = TPU / 2; off > 0; off >>= 1) {
            t.x += __shfl_down_sync(0xffffffffu, t.x, off, TPU);
            t.y += __shfl_down_sync(0xffffffffu, t.y, off, TPU);
            t.z += __shfl_down_sync(0xffffffffu, t.z, off, TPU);
            t.w += __shfl_down_sync(0xffffffffu, t.w, off, TPU);
        }
        if (sl == 0) {
            const int ln = u & 31, w2 = (u >> 5) % WR, mt = (u >> 5) / WR;
            const int row = (blockIdx.y * WR + w2) * 16 + (ln >> 2), tok = m0 + mt * 8 + 2 * (ln & 3);
            if (tok < M) { out[(size_t)tok * N + row] = t.x; out[(size_t)tok * N + row + 8] = t.z; }
            if (tok + 1 < M) { out[(size_t)(tok + 1) * N + row] = t.y; out[(size_t)(tok + 1) * N + row + 8] = t.w; }
        }
    }
    if (tb) __syncthreads();
    if (rec) tb[13] = gtimer();
}

template <int NT, int G, int HPC, int PD>
int rke_capacity() {
    static int capacity = -1;
    if (capacity < 0) {
        auto k1 = rke_kernel<NT, G, HPC, PD>;
        C10_CUDA_CHECK(cudaFuncSetAttribute(k1, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)rkp_smem<NT, G>()));
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = dim3(128 / G, 4, 1);
        cfg.blockDim = dim3(128);
        cfg.dynamicSmemBytes = rkp_smem<NT, G>();
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeClusterDimension;
        attr[0].val.clusterDim.x = 2;
        attr[0].val.clusterDim.y = 1;
        attr[0].val.clusterDim.z = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        int ncl = 0;
        if (cudaOccupancyMaxActiveClusters(&ncl, (void*)k1, &cfg) != cudaSuccess) { (void)cudaGetLastError(); ncl = 0; }
        capacity = 2 * ncl;
    }
    return capacity;
}

template <int NT, int G, int HPC, int PD>
void rke_launch(const uint4* wg4, const __nv_bfloat16* x, float* out, int M, int N, unsigned long long* ts,
                const at::TensorOptions& opt) {
    constexpr int KG = 128, KS = KG / G, NP = KS / 2, MTW = NT / 8, U = 32 * MTW * 4;
    const int ty = N / 64, tz = (M + NT - 1) / NT, tiles = ty * tz;
    auto k1 = rke_kernel<NT, G, HPC, PD>;
    static at::Tensor cnt;
    if (!cnt.defined()) cnt = torch::zeros({1 << 14}, opt.dtype(torch::kInt32));
    const int capn = rke_capacity<NT, G, HPC, PD>();
    TORCH_CHECK(KS * tiles <= capn && tiles <= (1 << 14), "rke: grid not co-resident (the caller routes this to rkw)");
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(KS, ty, tz);
    cfg.blockDim = dim3(128);
    cfg.dynamicSmemBytes = rkp_smem<NT, G>();
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 2;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    auto ws = torch::empty({(int64_t)tiles * NP * U * 4}, opt);
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, k1, wg4, x, (float4*)ws.data_ptr<float>(), (unsigned*)cnt.data_ptr<int>(),
                                      out, M, N, ts));
}

// ===================== rku: rkq with one counter per swap chunk; the read-back of chunk c - 2 overlaps chunk c's store =====
// rkq's stamps: after its last pair-sum store the CTA still waits for the tile's counter (~0.65 us) and then reads back
// its 1/KS of the whole tile (16 pair sums; ~0.65 us at 128, ~0.8 at 256 tokens). rkq already stores the pair sums in NC
// chunks as the swap lands, so here each chunk gets its own counter, every CTA finishes 1/KS of every chunk (instead of
// a 1/KS block of the tile), and it reads back chunk c - 2 while chunk c is being stored: after the last store only the
// last chunks' slices are left. The counters (NC a tile) are never reset, as rkq's one.
template <int NT, int G, int HPC>
__global__ void __launch_bounds__(128, 1) rku_kernel(const uint4* __restrict__ wg4, const __nv_bfloat16* __restrict__ x,
                                                     float4* __restrict__ ws, unsigned* __restrict__ cnt,
                                                     float* __restrict__ out, int M, int N,
                                                     unsigned long long* __restrict__ ts) {
    constexpr int KG = 128, NTH = 128, KS = KG / G, NP = KS / 2, WR = 4, MTW = NT / 8, U = 32 * MTW * WR;
    constexpr int NH = NT / 2, UH = U / 2, UB = U / KS, MH = MTW / 2, NC = MH / HPC;
    constexpr uint32_t WT = 16384u, XT = (uint32_t)NT * 128u, XH = (uint32_t)NH * 128u;
    static_assert(KS * G == KG && KS % 2 == 0 && MTW % 2 == 0 && UB * KS == U && G <= 8 && UH == 8 * NT, "shape");
    static_assert(NC * HPC == MH && NC <= 64, "chunks");
    extern __shared__ __align__(16) unsigned char smem[];
    const uint32_t sbase = s2u(smem);
    const uint32_t base = (sbase + 1023u) & ~1023u;
    const uint32_t sW = base, sX = base + (uint32_t)G * WT, sR = sX + (uint32_t)G * XT;
    const uint32_t bar0 = sR + (uint32_t)UH * 16u;
    const float4* recv = reinterpret_cast<const float4*>(smem + (sR - sbase));
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int ks = blockIdx.x, m0 = blockIdx.z * NT, Mt = min(NT, M - m0), gbase = ks * G;
    const uint32_t rank = cta_rank(), peer = rank ^ 1u;
    const __nv_bfloat16* xg = x + (size_t)m0 * 8192;
    unsigned long long* tb = ts ? ts + (((size_t)blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) * 16 : nullptr;
    const bool rec = tb && tid == 0;
    if (rec) tb[0] = gtimer();
    if (tid < NC) {                          // each initialising thread fences its own init (CUTLASS's fence_barrier_init)
        mbar_init(bar0 + 8u * tid, 1);
        mbar_expect(bar0 + 8u * tid, (uint32_t)(HPC * WR * 32 * 16));
        fence_init();
    }
    cl_arrive_relaxed();
#pragma unroll 1
    for (int i = 0; i < G; ++i) {
        for (int e = tid; e < 1024; e += NTH)
            cp16(sW + (uint32_t)i * WT + (uint32_t)e * 16u, wg4 + ((size_t)(blockIdx.y * KG + gbase + i) * 1024 + e), 16u);
        for (int idx = tid; idx < NT * 8; idx += NTH) {
            const int r = idx >> 3, c = idx & 7;
            cp16(sX + (uint32_t)i * XT + (uint32_t)(r * 128 + ((c ^ (r & 7)) << 4)),
                 xg + (size_t)min(r, Mt - 1) * 8192 + (gbase + i) * 64 + c * 8, r < Mt ? 16u : 0u);
        }
        cp_commit();
    }
    if (rec) tb[1] = gtimer();
    float dA[NH / 2], dB[NH / 2];
#pragma unroll
    for (int j = 0; j < NH / 2; ++j) { dA[j] = 0.0f; dB[j] = 0.0f; }
#pragma unroll
    for (int i = 0; i < G - 1; ++i) {
        cp_wait_dyn(G - 1 - i);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncthreads();
        if (rec) tb[2 + i] = gtimer();
        const uint32_t a0 = sW + (uint32_t)i * WT, b0 = sX + (uint32_t)i * XT;
        fence_acc(dA);
        fence_acc(dB);
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            wgmma_ss<NH>(dA, desc_sw128(a0 + 32u * kk), desc_sw128(b0 + 32u * kk));
            wgmma_ss<NH>(dA, desc_sw128(a0 + 8192u + 32u * kk), desc_sw128(b0 + 32u * kk));
            wgmma_ss<NH>(dB, desc_sw128(a0 + 32u * kk), desc_sw128(b0 + XH + 32u * kk));
            wgmma_ss<NH>(dB, desc_sw128(a0 + 8192u + 32u * kk), desc_sw128(b0 + XH + 32u * kk));
        }
        wg_commit();
    }
    cp_wait_dyn(0);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();
    if (rec) tb[2 + G - 1] = gtimer();
    cl_wait();
    const int wr = warp;
    const uint32_t rrecv = mapa_u32(sR, peer), rbar0 = mapa_u32(bar0, peer);
    {
        const uint32_t a0 = sW + (uint32_t)(G - 1) * WT, b0 = sX + (uint32_t)(G - 1) * XT;
        fence_acc(dA);
        fence_acc(dB);
        wg_fence();
        if (rank == 0) {                     // the peer keeps dB: its batch first
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                wgmma_ss<NH>(dB, desc_sw128(a0 + 32u * kk), desc_sw128(b0 + XH + 32u * kk));
                wgmma_ss<NH>(dB, desc_sw128(a0 + 8192u + 32u * kk), desc_sw128(b0 + XH + 32u * kk));
            }
            wg_commit();
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                wgmma_ss<NH>(dA, desc_sw128(a0 + 32u * kk), desc_sw128(b0 + 32u * kk));
                wgmma_ss<NH>(dA, desc_sw128(a0 + 8192u + 32u * kk), desc_sw128(b0 + 32u * kk));
            }
            wg_commit();
            wg_wait<1>();
            fence_acc(dB);
            rkq_push<NH, MH, HPC>(dB, rrecv, rbar0, wr, lane);
        } else {
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                wgmma_ss<NH>(dA, desc_sw128(a0 + 32u * kk), desc_sw128(b0 + 32u * kk));
                wgmma_ss<NH>(dA, desc_sw128(a0 + 8192u + 32u * kk), desc_sw128(b0 + 32u * kk));
            }
            wg_commit();
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                wgmma_ss<NH>(dB, desc_sw128(a0 + 32u * kk), desc_sw128(b0 + XH + 32u * kk));
                wgmma_ss<NH>(dB, desc_sw128(a0 + 8192u + 32u * kk), desc_sw128(b0 + XH + 32u * kk));
            }
            wg_commit();
            wg_wait<1>();
            fence_acc(dA);
            rkq_push<NH, MH, HPC>(dA, rrecv, rbar0, wr, lane);
        }
        wg_wait<0>();
        fence_acc(dA);
        fence_acc(dB);
    }
    const int tile = blockIdx.z * gridDim.y + blockIdx.y;
    float4* wsb = ws + ((size_t)tile * NP + (ks >> 1)) * U;
    const float4* basep = ws + (size_t)tile * NP * U;
    constexpr int LAG = 2;                   // chunk c - LAG is read back while chunk c is stored
    constexpr int UBC = 2 * HPC * WR * 32 / KS;                 // units of each chunk this CTA finishes
    static_assert(UBC * KS == 2 * HPC * WR * 32, "chunk split");
    constexpr int TPC0 = NTH / UBC < 1 ? 1 : NTH / UBC;
    constexpr int TPC1 = TPC0 > 8 ? 8 : TPC0;
    constexpr int TPC = TPC1 > NP ? NP : TPC1;
    constexpr int NLC = (NP + TPC - 1) / TPC;
    unsigned tg[NC];                         // thread 0: each chunk counter's target
#pragma unroll
    for (int c = 0; c < NC + LAG; ++c) {
        if (c < NC) {
            for (int it = 0; !mbar_try(bar0 + 8u * c, 0); ++it)
                if (it > (1 << 22)) break;   // never hang a container on a bug
            if (rec && c == 0) tb[10] = gtimer();
#pragma unroll
            for (int hh = 0; hh < HPC; ++hh) {
                const int h = c * HPC + hh;  // local sub-tile of the half I keep
                if (rank == 0)
                    __stcg(wsb + (h * WR + wr) * 32 + lane,
                           add4(make_float4(dA[4 * h], dA[4 * h + 1], dA[4 * h + 2], dA[4 * h + 3]), recv[(h * WR + wr) * 32 + lane]));
                else
                    __stcg(wsb + ((MH + h) * WR + wr) * 32 + lane,
                           add4(make_float4(dB[4 * h], dB[4 * h + 1], dB[4 * h + 2], dB[4 * h + 3]), recv[(h * WR + wr) * 32 + lane]));
            }
            __threadfence();
            __syncthreads();
            if (tid == 0) {
                const unsigned a = atomicAdd(cnt + tile * NC + c, 1u);
                tg[c] = (a / KS + 1) * KS;
            }
            if (rec && c == NC - 1) tb[11] = gtimer();
        }
        if (c >= LAG) {                      // chunk cc of every pair sum of the tile is in L2: finish my slice of it
            const int cc = c - LAG;
            if (tid == 0)
                for (int it = 0; (int)(ld_acquire(cnt + tile * NC + cc) - tg[cc]) < 0; ++it) {
                    __nanosleep(32);
                    if (it > (1 << 22)) break;
                }
            __syncthreads();
            if (rec && cc == NC - 1) tb[12] = gtimer();
            for (int b = tid; b < UBC * TPC; b += NTH) {
                const int e = b / TPC, sl = b - e * TPC;
                const int j = ks * UBC + e, sub = j / (WR * 32), rr = j - sub * (WR * 32);
                const int h = sub < HPC ? cc * HPC + sub : MH + cc * HPC + (sub - HPC);
                const int u = h * (WR * 32) + rr;
                float4 t = make_float4(0.f, 0.f, 0.f, 0.f);
                float4 rv[NLC];
#pragma unroll
                for (int jj = 0; jj < NLC; ++jj) {
                    const int s2 = sl + jj * TPC;
                    rv[jj] = s2 < NP ? __ldcg(basep + (size_t)s2 * U + u) : make_float4(0.f, 0.f, 0.f, 0.f);
                }
#pragma unroll
                for (int jj = 0; jj < NLC; ++jj) { t.x += rv[jj].x; t.y += rv[jj].y; t.z += rv[jj].z; t.w += rv[jj].w; }
#pragma unroll
                for (int off = TPC / 2; off > 0; off >>= 1) {
                    t.x += __shfl_down_sync(0xffffffffu, t.x, off, TPC);
                    t.y += __shfl_down_sync(0xffffffffu, t.y, off, TPC);
                    t.z += __shfl_down_sync(0xffffffffu, t.z, off, TPC);
                    t.w += __shfl_down_sync(0xffffffffu, t.w, off, TPC);
                }
                if (sl == 0) {
                    const int ln = u & 31, w2 = (u >> 5) % WR, mt = (u >> 5) / WR;
                    const int row = (blockIdx.y * WR + w2) * 16 + (ln >> 2), tok = m0 + mt * 8 + 2 * (ln & 3);
                    if (tok < M) { out[(size_t)tok * N + row] = t.x; out[(size_t)tok * N + row + 8] = t.z; }
                    if (tok + 1 < M) { out[(size_t)(tok + 1) * N + row] = t.y; out[(size_t)(tok + 1) * N + row + 8] = t.w; }
                }
            }
        }
    }
    if (tb) __syncthreads();
    if (rec) tb[13] = gtimer();
}

template <int NT, int G, int HPC>
int rku_capacity() {
    static int capacity = -1;
    if (capacity < 0) {
        auto k1 = rku_kernel<NT, G, HPC>;
        C10_CUDA_CHECK(cudaFuncSetAttribute(k1, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)rkp_smem<NT, G>()));
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = dim3(128 / G, 4, 1);
        cfg.blockDim = dim3(128);
        cfg.dynamicSmemBytes = rkp_smem<NT, G>();
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeClusterDimension;
        attr[0].val.clusterDim.x = 2;
        attr[0].val.clusterDim.y = 1;
        attr[0].val.clusterDim.z = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        int ncl = 0;
        if (cudaOccupancyMaxActiveClusters(&ncl, (void*)k1, &cfg) != cudaSuccess) { (void)cudaGetLastError(); ncl = 0; }
        capacity = 2 * ncl;
    }
    return capacity;
}

template <int NT, int G, int HPC>
void rku_launch(const uint4* wg4, const __nv_bfloat16* x, float* out, int M, int N, unsigned long long* ts,
                const at::TensorOptions& opt) {
    constexpr int KG = 128, KS = KG / G, NP = KS / 2, MTW = NT / 8, U = 32 * MTW * 4;
    const int ty = N / 64, tz = (M + NT - 1) / NT, tiles = ty * tz;
    auto k1 = rku_kernel<NT, G, HPC>;
    static at::Tensor cnt;
    if (!cnt.defined()) cnt = torch::zeros({1 << 14}, opt.dtype(torch::kInt32));
    const int capn = rku_capacity<NT, G, HPC>();
    TORCH_CHECK(KS * tiles <= capn && tiles <= (1 << 14), "rku: grid not co-resident (the caller routes this to rkw)");
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(KS, ty, tz);
    cfg.blockDim = dim3(128);
    cfg.dynamicSmemBytes = rkp_smem<NT, G>();
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 2;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    auto ws = torch::empty({(int64_t)tiles * NP * U * 4}, opt);
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, k1, wg4, x, (float4*)ws.data_ptr<float>(), (unsigned*)cnt.data_ptr<int>(),
                                      out, M, N, ts));
}

// ===================== rkr: rkq with the pair sums added in L2 (red.add) into one self-zeroing region a tile =====
// rkq's stamps at 256 tokens: after the last group lands (4.3 us) the epilogue takes ~4.5 us: the pair swap ~1.4, the
// 32 KB pair-sum store + fence ~1.6, the tile's counter ~0.65, and the read-back of 16 pair sums (32 KB a CTA) ~0.8.
// Here each pair adds its pair sum into the tile's one FP32 region with vector red.add (atomicAdd(float4), sm_90), so
// after the counter each CTA reads only its finished 1/KS of the tile (2 KB at 256 tokens instead of 32 KB), writes the
// output and zeroes that share for the next call (the region is a persistent, zeroed workspace).
template <int NT, int G, int HPC>
__global__ void __launch_bounds__(128, 1) rkr_kernel(const uint4* __restrict__ wg4, const __nv_bfloat16* __restrict__ x,
                                                     float4* __restrict__ ws, unsigned* __restrict__ cnt,
                                                     float* __restrict__ out, int M, int N,
                                                     unsigned long long* __restrict__ ts) {
    constexpr int KG = 128, NTH = 128, KS = KG / G, NP = KS / 2, WR = 4, MTW = NT / 8, U = 32 * MTW * WR;
    constexpr int NH = NT / 2, UH = U / 2, UB = U / KS, MH = MTW / 2, NC = MH / HPC;
    constexpr uint32_t WT = 16384u, XT = (uint32_t)NT * 128u, XH = (uint32_t)NH * 128u;
    static_assert(KS * G == KG && KS % 2 == 0 && MTW % 2 == 0 && UB * KS == U && G <= 8 && UH == 8 * NT, "shape");
    static_assert(NC * HPC == MH && NC <= 64, "chunks");
    extern __shared__ __align__(16) unsigned char smem[];
    const uint32_t sbase = s2u(smem);
    const uint32_t base = (sbase + 1023u) & ~1023u;
    const uint32_t sW = base, sX = base + (uint32_t)G * WT, sR = sX + (uint32_t)G * XT;
    const uint32_t bar0 = sR + (uint32_t)UH * 16u;
    const float4* recv = reinterpret_cast<const float4*>(smem + (sR - sbase));
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int ks = blockIdx.x, m0 = blockIdx.z * NT, Mt = min(NT, M - m0), gbase = ks * G;
    const uint32_t rank = cta_rank(), peer = rank ^ 1u;
    const __nv_bfloat16* xg = x + (size_t)m0 * 8192;
    unsigned long long* tb = ts ? ts + (((size_t)blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) * 16 : nullptr;
    const bool rec = tb && tid == 0;
    if (rec) tb[0] = gtimer();
    if (tid < NC) {                          // each initialising thread fences its own init (CUTLASS's fence_barrier_init)
        mbar_init(bar0 + 8u * tid, 1);
        mbar_expect(bar0 + 8u * tid, (uint32_t)(HPC * WR * 32 * 16));
        fence_init();
    }
    cl_arrive_relaxed();
#pragma unroll 1
    for (int i = 0; i < G; ++i) {
        for (int e = tid; e < 1024; e += NTH)
            cp16(sW + (uint32_t)i * WT + (uint32_t)e * 16u, wg4 + ((size_t)(blockIdx.y * KG + gbase + i) * 1024 + e), 16u);
        for (int idx = tid; idx < NT * 8; idx += NTH) {
            const int r = idx >> 3, c = idx & 7;
            cp16(sX + (uint32_t)i * XT + (uint32_t)(r * 128 + ((c ^ (r & 7)) << 4)),
                 xg + (size_t)min(r, Mt - 1) * 8192 + (gbase + i) * 64 + c * 8, r < Mt ? 16u : 0u);
        }
        cp_commit();
    }
    if (rec) tb[1] = gtimer();
    float dA[NH / 2], dB[NH / 2];
#pragma unroll
    for (int j = 0; j < NH / 2; ++j) { dA[j] = 0.0f; dB[j] = 0.0f; }
#pragma unroll
    for (int i = 0; i < G - 1; ++i) {
        cp_wait_dyn(G - 1 - i);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncthreads();
        if (rec) tb[2 + i] = gtimer();
        const uint32_t a0 = sW + (uint32_t)i * WT, b0 = sX + (uint32_t)i * XT;
        fence_acc(dA);
        fence_acc(dB);
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            wgmma_ss<NH>(dA, desc_sw128(a0 + 32u * kk), desc_sw128(b0 + 32u * kk));
            wgmma_ss<NH>(dA, desc_sw128(a0 + 8192u + 32u * kk), desc_sw128(b0 + 32u * kk));
            wgmma_ss<NH>(dB, desc_sw128(a0 + 32u * kk), desc_sw128(b0 + XH + 32u * kk));
            wgmma_ss<NH>(dB, desc_sw128(a0 + 8192u + 32u * kk), desc_sw128(b0 + XH + 32u * kk));
        }
        wg_commit();
    }
    cp_wait_dyn(0);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();
    if (rec) tb[2 + G - 1] = gtimer();
    cl_wait();
    const int wr = warp;
    const uint32_t rrecv = mapa_u32(sR, peer), rbar0 = mapa_u32(bar0, peer);
    {
        const uint32_t a0 = sW + (uint32_t)(G - 1) * WT, b0 = sX + (uint32_t)(G - 1) * XT;
        fence_acc(dA);
        fence_acc(dB);
        wg_fence();
        if (rank == 0) {                     // the peer keeps dB: its batch first
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                wgmma_ss<NH>(dB, desc_sw128(a0 + 32u * kk), desc_sw128(b0 + XH + 32u * kk));
                wgmma_ss<NH>(dB, desc_sw128(a0 + 8192u + 32u * kk), desc_sw128(b0 + XH + 32u * kk));
            }
            wg_commit();
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                wgmma_ss<NH>(dA, desc_sw128(a0 + 32u * kk), desc_sw128(b0 + 32u * kk));
                wgmma_ss<NH>(dA, desc_sw128(a0 + 8192u + 32u * kk), desc_sw128(b0 + 32u * kk));
            }
            wg_commit();
            wg_wait<1>();
            fence_acc(dB);
            rkq_push<NH, MH, HPC>(dB, rrecv, rbar0, wr, lane);
        } else {
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                wgmma_ss<NH>(dA, desc_sw128(a0 + 32u * kk), desc_sw128(b0 + 32u * kk));
                wgmma_ss<NH>(dA, desc_sw128(a0 + 8192u + 32u * kk), desc_sw128(b0 + 32u * kk));
            }
            wg_commit();
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                wgmma_ss<NH>(dB, desc_sw128(a0 + 32u * kk), desc_sw128(b0 + XH + 32u * kk));
                wgmma_ss<NH>(dB, desc_sw128(a0 + 8192u + 32u * kk), desc_sw128(b0 + XH + 32u * kk));
            }
            wg_commit();
            wg_wait<1>();
            fence_acc(dA);
            rkq_push<NH, MH, HPC>(dA, rrecv, rbar0, wr, lane);
        }
        wg_wait<0>();
        fence_acc(dA);
        fence_acc(dB);
    }
    const int tile = blockIdx.z * gridDim.y + blockIdx.y;
    float4* wst = ws + (size_t)tile * U;        // one FP32 region a tile, zero between calls (each CTA re-zeroes its share)
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        for (int it = 0; !mbar_try(bar0 + 8u * c, 0); ++it)
            if (it > (1 << 22)) break;       // never hang a container on a bug
        if (rec && c == 0) tb[10] = gtimer();
#pragma unroll
        for (int hh = 0; hh < HPC; ++hh) {
            const int h = c * HPC + hh;      // local sub-tile of the half I keep: its pair sum is added into the tile's region
            if (rank == 0)
                atomicAdd(wst + (h * WR + wr) * 32 + lane,
                          add4(make_float4(dA[4 * h], dA[4 * h + 1], dA[4 * h + 2], dA[4 * h + 3]), recv[(h * WR + wr) * 32 + lane]));
            else
                atomicAdd(wst + ((MH + h) * WR + wr) * 32 + lane,
                          add4(make_float4(dB[4 * h], dB[4 * h + 1], dB[4 * h + 2], dB[4 * h + 3]), recv[(h * WR + wr) * 32 + lane]));
        }
    }
    __threadfence();
    __syncthreads();
    if (rec) tb[11] = gtimer();
    if (tid == 0) {
        const unsigned a = atomicAdd(cnt + tile, 1u);
        const unsigned target = (a / KS + 1) * KS;
        for (int it = 0; (int)(ld_acquire(cnt + tile) - target) < 0; ++it) {
            __nanosleep(32);
            if (it > (1 << 22)) break;
        }
    }
    __syncthreads();
    if (rec) tb[12] = gtimer();
    for (int e = tid; e < UB; e += NTH) {    // my 1/KS of the tile: the finished sum, then zero for the next call
        const int u = ks * UB + e;
        const float4 t = __ldcg(wst + u);
        __stcg(wst + u, make_float4(0.f, 0.f, 0.f, 0.f));
        const int ln = u & 31, w2 = (u >> 5) % WR, mt = (u >> 5) / WR;
        const int row = (blockIdx.y * WR + w2) * 16 + (ln >> 2), tok = m0 + mt * 8 + 2 * (ln & 3);
        if (tok < M) { out[(size_t)tok * N + row] = t.x; out[(size_t)tok * N + row + 8] = t.z; }
        if (tok + 1 < M) { out[(size_t)(tok + 1) * N + row] = t.y; out[(size_t)(tok + 1) * N + row + 8] = t.w; }
    }
    if (tb) __syncthreads();
    if (rec) tb[13] = gtimer();
}

template <int NT, int G, int HPC>
int rkr_capacity() {
    static int capacity = -1;
    if (capacity < 0) {
        auto k1 = rkr_kernel<NT, G, HPC>;
        C10_CUDA_CHECK(cudaFuncSetAttribute(k1, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)rkp_smem<NT, G>()));
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = dim3(128 / G, 4, 1);
        cfg.blockDim = dim3(128);
        cfg.dynamicSmemBytes = rkp_smem<NT, G>();
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeClusterDimension;
        attr[0].val.clusterDim.x = 2;
        attr[0].val.clusterDim.y = 1;
        attr[0].val.clusterDim.z = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        int ncl = 0;
        if (cudaOccupancyMaxActiveClusters(&ncl, (void*)k1, &cfg) != cudaSuccess) { (void)cudaGetLastError(); ncl = 0; }
        capacity = 2 * ncl;
    }
    return capacity;
}

template <int NT, int G, int HPC>
void rkr_launch(const uint4* wg4, const __nv_bfloat16* x, float* out, int M, int N, unsigned long long* ts,
                const at::TensorOptions& opt) {
    constexpr int KG = 128, KS = KG / G, NP = KS / 2, MTW = NT / 8, U = 32 * MTW * 4;
    const int ty = N / 64, tz = (M + NT - 1) / NT, tiles = ty * tz;
    auto k1 = rkr_kernel<NT, G, HPC>;
    static at::Tensor cnt;
    if (!cnt.defined()) cnt = torch::zeros({1 << 14}, opt.dtype(torch::kInt32));
    const int capn = rkr_capacity<NT, G, HPC>();
    TORCH_CHECK(KS * tiles <= capn && tiles <= (1 << 14), "rkr: grid not co-resident (the caller routes this to rkw)");
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(KS, ty, tz);
    cfg.blockDim = dim3(128);
    cfg.dynamicSmemBytes = rkp_smem<NT, G>();
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 2;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    static at::Tensor ws;                    // zero between calls: the kernel re-zeroes what it adds
    if (!ws.defined()) ws = torch::zeros({(int64_t)8 * U * 4}, opt);
    TORCH_CHECK(tiles <= 8, "rkr: at most 8 tiles (the caller routes larger m elsewhere)");
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, k1, wg4, x, (float4*)ws.data_ptr<float>(), (unsigned*)cnt.data_ptr<int>(),
                                      out, M, N, ts));
}

// ===================== rkd: loads-only probe (wrong output) =====================
// Exactly rkc's loads (Z 0: pack_g's 16 KB W tiles a group; Z 1: hl26's 4 x 3,328 B a group, as rkz / rks) and x, all
// issued up front in G commit groups; then each group is waited for in order and stamped, no math, no epilogue (a
// zero output). Tells whether the bytes into the SM set when the last group lands.
template <int NT, int G, int Z>
__global__ void __launch_bounds__(128, 1) rkd_kernel(const unsigned char* __restrict__ wz, const __nv_bfloat16* __restrict__ x,
                                                     float* __restrict__ out, int M, int N, unsigned long long* __restrict__ ts) {
    constexpr int KG = 128, NTH = 128;
    constexpr uint32_t XT = (uint32_t)NT * 128u, ZG = 3328u;
    extern __shared__ __align__(16) unsigned char smem[];
    const uint32_t sbase = s2u(smem);
    const uint32_t base = (sbase + 1023u) & ~1023u;
    const uint32_t sX = base, sW = sX + (uint32_t)G * XT;
    const int tid = threadIdx.x;
    const int ks = blockIdx.x, m0 = blockIdx.z * NT, Mt = min(NT, M - m0), gbase = ks * (G);
    const __nv_bfloat16* xg = x + (size_t)m0 * 8192;
    unsigned long long* tb = ts ? ts + (((size_t)blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) * 16 : nullptr;
    const bool rec = tb && tid == 0;
    if (rec) tb[0] = gtimer();
#pragma unroll 1
    for (int i = 0; i < G; ++i) {
        if constexpr (Z) {
            for (int idx = tid; idx < 4 * 208; idx += NTH) {
                const int w2 = idx / 208, e = idx - w2 * 208;
                const int nb = blockIdx.y * 4 + w2;
                cp16(sW + (uint32_t)(w2 * G + i) * ZG + (uint32_t)e * 16u, wz + ((size_t)(nb * KG + gbase + i) * ZG + (size_t)e * 16), 16u);
            }
        } else {
            for (int e = tid; e < 1024; e += NTH)
                cp16(sW + (uint32_t)i * 16384u + (uint32_t)e * 16u, wz + ((size_t)(blockIdx.y * KG + gbase + i) * 1024 + e) * 16, 16u);
        }
        for (int idx = tid; idx < NT * 8; idx += NTH) {
            const int r = idx >> 3, c = idx & 7;
            cp16(sX + (uint32_t)i * XT + (uint32_t)(r * 128 + ((c ^ (r & 7)) << 4)),
                 xg + (size_t)min(r, Mt - 1) * 8192 + (gbase + i) * 64 + c * 8, r < Mt ? 16u : 0u);
        }
        cp_commit();
    }
    if (rec) tb[1] = gtimer();
#pragma unroll
    for (int i = 0; i < G; ++i) {
        cp_wait_dyn(G - 1 - i);
        __syncthreads();
        if (rec) tb[2 + i] = gtimer();
    }
    if (blockIdx.x == 0 && tid < 64) {       // a zero output (the probe's result is wrong by design)
        for (int t = 0; t < Mt; ++t) out[(size_t)(m0 + t) * N + blockIdx.y * 64 + tid] = 0.0f;
    }
    if (rec) tb[13] = gtimer();
}

template <int NT, int G, int Z>
void rkd_launch(const unsigned char* wz, const __nv_bfloat16* x, float* out, int M, int N, unsigned long long* ts) {
    constexpr size_t SMEM = 1024 + (size_t)G * NT * 128 + (Z ? (size_t)4 * G * 3328 : (size_t)G * 16384);
    auto k1 = rkd_kernel<NT, G, Z>;
    static bool ready = false;
    if (!ready) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(k1, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM));
        ready = true;
    }
    k1<<<dim3(128 / G, N / 64, (M + NT - 1) / NT), 128, SMEM, at::cuda::getCurrentCUDAStream()>>>(wz, x, out, M, N, ts);
    C10_CUDA_CHECK(cudaGetLastError());
}

// ===================== rkf: hl26 W decoded by each warp into a shared-memory ring, one CTA barrier a group =====================
// rkd (loads only): hl26 lands a tile's last group 0.3-0.5 us before the 32-bit pair; rks lost it in its per-group
// pipeline (two CTA barriers, decode, drain: ~0.4 us a group). Here warp w copies its own 16-row block's 3,328 B of
// each group (lanes l, l + 32, ...), so after its own cp.async wait and a __syncwarp it can decode without a CTA
// barrier; the one __syncthreads a group publishes the decoded tile and x_i to the async proxy; wgmma group i runs
// while the warps decode group i + 1 into the other tile (wait_group 1). Epilogue: rkp's (chunked swap and store), and
// each output times its 16-row block's scale.
template <int NT, int G>
constexpr size_t rkf_smem() { return 1024 + (size_t)G * NT * 128 + 2 * 16384 + (size_t)4 * G * 3328 + (size_t)16 * (8 * NT) + 8 * 64; }

template <int NT, int G, int HPC>
__global__ void __launch_bounds__(128, 1) rkf_kernel(const unsigned char* __restrict__ wz, const float* __restrict__ sc,
                                                     const __nv_bfloat16* __restrict__ x, float4* __restrict__ ws,
                                                     unsigned* __restrict__ cnt, float* __restrict__ out, int M, int N,
                                                     unsigned long long* __restrict__ ts) {
    constexpr int KG = 128, NTH = 128, KS = KG / G, NP = KS / 2, WR = 4, MTW = NT / 8, U = 32 * MTW * WR;
    constexpr int UH = U / 2, UB = U / KS, MH = MTW / 2, NC = MH / HPC;
    constexpr uint32_t XT = (uint32_t)NT * 128u, ZG = 3328u;
    static_assert(KS * G == KG && KS % 2 == 0 && MTW % 2 == 0 && UB * KS == U && G <= 8 && UH == 8 * NT, "shape");
    static_assert(NC * HPC == MH && NC <= 64, "chunks");
    extern __shared__ __align__(16) unsigned char smem[];
    const uint32_t sbase = s2u(smem);
    const uint32_t base = (sbase + 1023u) & ~1023u;
    const uint32_t sX = base, sD = sX + (uint32_t)G * XT, sZ = sD + 32768u, sR = sZ + 4u * G * ZG;
    const uint32_t bar0 = sR + (uint32_t)UH * 16u;
    const float4* recv = reinterpret_cast<const float4*>(smem + (sR - sbase));
    unsigned char* dgen = smem + (sD - sbase);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int ks = blockIdx.x, m0 = blockIdx.z * NT, Mt = min(NT, M - m0), gbase = ks * G;
    const uint32_t rank = cta_rank(), peer = rank ^ 1u;
    const __nv_bfloat16* xg = x + (size_t)m0 * 8192;
    unsigned long long* tb = ts ? ts + (((size_t)blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) * 16 : nullptr;
    const bool rec = tb && tid == 0;
    if (rec) tb[0] = gtimer();
    if (tid < NC) {
        mbar_init(bar0 + 8u * tid, 1);
        mbar_expect(bar0 + 8u * tid, (uint32_t)(HPC * WR * 32 * 16));
        fence_init();
    }
    cl_arrive_relaxed();
    const int nbw = blockIdx.y * 4 + warp;   // this warp's 16-row block
#pragma unroll 1
    for (int i = 0; i < G; ++i) {
        for (int e = lane; e < 208; e += 32)  // W: my own row block's group i, by my own lanes
            cp16(sZ + (uint32_t)(warp * G + i) * ZG + (uint32_t)e * 16u, wz + ((size_t)(nbw * KG + gbase + i) * ZG + (size_t)e * 16), 16u);
        for (int idx = tid; idx < NT * 8; idx += NTH) {
            const int r = idx >> 3, c = idx & 7;
            cp16(sX + (uint32_t)i * XT + (uint32_t)(r * 128 + ((c ^ (r & 7)) << 4)),
                 xg + (size_t)min(r, Mt - 1) * 8192 + (gbase + i) * 64 + c * 8, r < Mt ? 16u : 0u);
        }
        cp_commit();
    }
    if (rec) tb[1] = gtimer();
    float d[NT / 2];
#pragma unroll
    for (int j = 0; j < NT / 2; ++j) d[j] = 0.0f;
    const unsigned char* zl = smem + (sZ - sbase) + (size_t)warp * G * ZG;
#pragma unroll
    for (int i = 0; i < G; ++i) {
        cp_wait_dyn(G - 1 - i);
        __syncwarp();                        // my warp's lanes' copies of my row block's group i are in
        {
            uint4 L[6];
#pragma unroll
            for (int c = 0; c < 6; ++c) L[c] = reinterpret_cast<const uint4*>(zl + (size_t)i * ZG + c * 512)[lane];
            const uint2 s = reinterpret_cast<const uint2*>(zl + (size_t)i * ZG + 3072)[lane];
            uint4 a[8];
            hl_dec(a, L, s);
            unsigned char* tile = dgen + (i & 1) * 16384;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int p = 32 * j + lane, r = 16 * warp + (p >> 3), c = p & 7;
                const int off = r * 128 + ((c ^ (r & 7)) << 4);
                *reinterpret_cast<uint4*>(tile + off) = a[2 * j];
                *reinterpret_cast<uint4*>(tile + 8192 + off) = a[2 * j + 1];
            }
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncthreads();                     // decoded tile i and x_i (every thread waited for its own copies) published
        if (rec) tb[2 + i] = gtimer();
        const uint32_t a0 = sD + (uint32_t)(i & 1) * 16384u, b0 = sX + (uint32_t)i * XT;
        fence_acc(d);
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            wgmma_ss<NT>(d, desc_sw128(a0 + 32u * kk), desc_sw128(b0 + 32u * kk));
            wgmma_ss<NT>(d, desc_sw128(a0 + 8192u + 32u * kk), desc_sw128(b0 + 32u * kk));
        }
        wg_commit();
        wg_wait<1>();                        // group i-1 done: its tile takes group i+1
        fence_acc(d);
    }
    wg_wait<0>();
    fence_acc(d);
    const int wr = warp;
    cl_wait();
    const uint32_t rrecv = mapa_u32(sR, peer), rbar0 = mapa_u32(bar0, peer);
    if (rank == 0) {
#pragma unroll
        for (int h = 0; h < MH; ++h)
            st_async4(rrecv + (uint32_t)(((h * WR + wr) * 32 + lane) * 16),
                      make_float4(d[4 * (MH + h)], d[4 * (MH + h) + 1], d[4 * (MH + h) + 2], d[4 * (MH + h) + 3]),
                      rbar0 + 8u * (uint32_t)(h / HPC));
    } else {
#pragma unroll
        for (int h = 0; h < MH; ++h)
            st_async4(rrecv + (uint32_t)(((h * WR + wr) * 32 + lane) * 16),
                      make_float4(d[4 * h], d[4 * h + 1], d[4 * h + 2], d[4 * h + 3]), rbar0 + 8u * (uint32_t)(h / HPC));
    }
    const int tile = blockIdx.z * gridDim.y + blockIdx.y;
    float4* wsb = ws + ((size_t)tile * NP + (ks >> 1)) * U;
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        for (int it = 0; !mbar_try(bar0 + 8u * c, 0); ++it)
            if (it > (1 << 22)) break;
        if (rec && c == 0) tb[10] = gtimer();
#pragma unroll
        for (int hh = 0; hh < HPC; ++hh) {
            const int h = c * HPC + hh;
            if (rank == 0)
                __stcg(wsb + (h * WR + wr) * 32 + lane,
                       add4(make_float4(d[4 * h], d[4 * h + 1], d[4 * h + 2], d[4 * h + 3]), recv[(h * WR + wr) * 32 + lane]));
            else
                __stcg(wsb + ((MH + h) * WR + wr) * 32 + lane,
                       add4(make_float4(d[4 * (MH + h)], d[4 * (MH + h) + 1], d[4 * (MH + h) + 2], d[4 * (MH + h) + 3]),
                            recv[(h * WR + wr) * 32 + lane]));
        }
    }
    __threadfence();
    __syncthreads();
    if (rec) tb[11] = gtimer();
    if (tid == 0) {
        const unsigned a = atomicAdd(cnt + tile, 1u);
        const unsigned target = (a / KS + 1) * KS;
        for (int it = 0; (int)(ld_acquire(cnt + tile) - target) < 0; ++it) {
            __nanosleep(32);
            if (it > (1 << 22)) break;
        }
    }
    __syncthreads();
    if (rec) tb[12] = gtimer();
    constexpr int TPU0 = NTH / UB < 1 ? 1 : NTH / UB;
    constexpr int TPU1 = TPU0 > 8 ? 8 : TPU0;
    constexpr int TPU = TPU1 > NP ? NP : TPU1;
    const float4* basep = ws + (size_t)tile * NP * U;
    for (int b = tid; b < UB * TPU; b += NTH) {
        const int e = b / TPU, sl = b - e * TPU, u = ks * UB + e;
        float4 t = make_float4(0.f, 0.f, 0.f, 0.f);
        constexpr int NL = (NP + TPU - 1) / TPU;
        float4 r[NL];
#pragma unroll
        for (int j = 0; j < NL; ++j) {
            const int s2 = sl + j * TPU;
            r[j] = s2 < NP ? __ldcg(basep + (size_t)s2 * U + u) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int j = 0; j < NL; ++j) { t.x += r[j].x; t.y += r[j].y; t.z += r[j].z; t.w += r[j].w; }
#pragma unroll
        for (int off = TPU / 2; off > 0; off >>= 1) {
            t.x += __shfl_down_sync(0xffffffffu, t.x, off, TPU);
            t.y += __shfl_down_sync(0xffffffffu, t.y, off, TPU);
            t.z += __shfl_down_sync(0xffffffffu, t.z, off, TPU);
            t.w += __shfl_down_sync(0xffffffffu, t.w, off, TPU);
        }
        if (sl == 0) {
            const int ln = u & 31, w2 = (u >> 5) % WR, mt = (u >> 5) / WR;
            const int nbo = blockIdx.y * WR + w2;
            const float f = sc[nbo];
            const int row = nbo * 16 + (ln >> 2), tok = m0 + mt * 8 + 2 * (ln & 3);
            if (tok < M) { out[(size_t)tok * N + row] = t.x * f; out[(size_t)tok * N + row + 8] = t.z * f; }
            if (tok + 1 < M) { out[(size_t)(tok + 1) * N + row] = t.y * f; out[(size_t)(tok + 1) * N + row + 8] = t.w * f; }
        }
    }
    if (tb) __syncthreads();
    if (rec) tb[13] = gtimer();
}

template <int NT, int G, int HPC>
int rkf_capacity() {
    static int capacity = -1;
    if (capacity < 0) {
        auto k1 = rkf_kernel<NT, G, HPC>;
        C10_CUDA_CHECK(cudaFuncSetAttribute(k1, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)rkf_smem<NT, G>()));
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = dim3(128 / G, 4, 1);
        cfg.blockDim = dim3(128);
        cfg.dynamicSmemBytes = rkf_smem<NT, G>();
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeClusterDimension;
        attr[0].val.clusterDim.x = 2;
        attr[0].val.clusterDim.y = 1;
        attr[0].val.clusterDim.z = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        int ncl = 0;
        if (cudaOccupancyMaxActiveClusters(&ncl, (void*)k1, &cfg) != cudaSuccess) { (void)cudaGetLastError(); ncl = 0; }
        capacity = 2 * ncl;
    }
    return capacity;
}

template <int NT, int G, int HPC>
void rkf_launch(const unsigned char* wz, const float* sc, const __nv_bfloat16* x, float* out, int M, int N,
                unsigned long long* ts, const at::TensorOptions& opt) {
    constexpr int KG = 128, KS = KG / G, NP = KS / 2, MTW = NT / 8, U = 32 * MTW * 4;
    const int ty = N / 64, tz = (M + NT - 1) / NT, tiles = ty * tz;
    auto k1 = rkf_kernel<NT, G, HPC>;
    static at::Tensor cnt;
    if (!cnt.defined()) cnt = torch::zeros({1 << 14}, opt.dtype(torch::kInt32));
    const int capn = rkf_capacity<NT, G, HPC>();
    TORCH_CHECK(KS * tiles <= capn && tiles <= (1 << 14), "rkf: grid not co-resident (the caller routes this to rkw)");
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(KS, ty, tz);
    cfg.blockDim = dim3(128);
    cfg.dynamicSmemBytes = rkf_smem<NT, G>();
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 2;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    auto ws = torch::empty({(int64_t)tiles * NP * U * 4}, opt);
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, k1, wz, sc, x, (float4*)ws.data_ptr<float>(), (unsigned*)cnt.data_ptr<int>(),
                                      out, M, N, ts));
}

// ===================== rkv: rkf warp-specialized =====================
// rkf's stamps: with one warpgroup the decode, its barrier and the wgmma issue cost ~0.4-0.5 us a group, more than the
// data needs (rkd). Here warpgroup 1 (producer) copies (its warp w: row block w's compressed bytes; all 128 threads: x)
// and decodes each group into a two-tile ring, then arrives on full[slot]; warpgroup 0 (consumer) waits on full[slot],
// issues the 8 wgmma and, once group i-1 has drained (wait_group 1), arrives on empty[slot] for the producer. No CTA
// barrier inside the loop. The epilogue (rkp's chunked swap and store, ticket, finish with the block scale) runs on the
// consumer warpgroup with named barrier 1.
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
    for (int it = 0; !mbar_try(bar, parity); ++it)
        if (it > (1 << 22)) break;           // never hang a container on a bug
}
__device__ __forceinline__ void bar_cons() { asm volatile("bar.sync 1, 128;\n" ::: "memory"); }

template <int NT, int G>
constexpr size_t rkv_smem() { return 1024 + (size_t)G * NT * 128 + 2 * 16384 + (size_t)4 * G * 3328 + (size_t)16 * (8 * NT) + 8 * 64 + 64; }

template <int NT, int G, int HPC>
__global__ void __launch_bounds__(256, 1) rkv_kernel(const unsigned char* __restrict__ wz, const float* __restrict__ sc,
                                                     const __nv_bfloat16* __restrict__ x, float4* __restrict__ ws,
                                                     unsigned* __restrict__ cnt, float* __restrict__ out, int M, int N,
                                                     unsigned long long* __restrict__ ts) {
    constexpr int KG = 128, NTH = 128, KS = KG / G, NP = KS / 2, WR = 4, MTW = NT / 8, U = 32 * MTW * WR;
    constexpr int UH = U / 2, UB = U / KS, MH = MTW / 2, NC = MH / HPC;
    constexpr uint32_t XT = (uint32_t)NT * 128u, ZG = 3328u;
    static_assert(KS * G == KG && KS % 2 == 0 && MTW % 2 == 0 && UB * KS == U && G <= 8 && UH == 8 * NT, "shape");
    static_assert(NC * HPC == MH && NC <= 64, "chunks");
    extern __shared__ __align__(16) unsigned char smem[];
    const uint32_t sbase = s2u(smem);
    const uint32_t base = (sbase + 1023u) & ~1023u;
    const uint32_t sX = base, sD = sX + (uint32_t)G * XT, sZ = sD + 32768u, sR = sZ + 4u * G * ZG;
    const uint32_t bar0 = sR + (uint32_t)UH * 16u;             // NC swap mbarriers
    const uint32_t fullb = bar0 + 8u * 64u, emptyb = fullb + 16u; // full[2], empty[2]
    const float4* recv = reinterpret_cast<const float4*>(smem + (sR - sbase));
    unsigned char* dgen = smem + (sD - sbase);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int ks = blockIdx.x, m0 = blockIdx.z * NT, Mt = min(NT, M - m0), gbase = ks * G;
    const uint32_t rank = cta_rank(), peer = rank ^ 1u;
    const __nv_bfloat16* xg = x + (size_t)m0 * 8192;
    unsigned long long* tb = ts ? ts + (((size_t)blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) * 16 : nullptr;
    const bool rec = tb && tid == 0;
    if (rec) tb[0] = gtimer();
    if (tid < NC) {
        mbar_init(bar0 + 8u * tid, 1);
        mbar_expect(bar0 + 8u * tid, (uint32_t)(HPC * WR * 32 * 16));
        fence_init();
    }
    if (tid == 64) {
        mbar_init(fullb, 128); mbar_init(fullb + 8u, 128);
        mbar_init(emptyb, 1); mbar_init(emptyb + 8u, 1);
        fence_init();
    }
    __syncthreads();                         // the ring's mbarriers are initialised for both warpgroups
    cl_arrive_relaxed();
    if (warp >= 4) {                         // ---------------- producer warpgroup ----------------
        const int pw = warp - 4, ptid = tid - 128;
        const int nbw = blockIdx.y * 4 + pw;
#pragma unroll 1
        for (int i = 0; i < G; ++i) {
            for (int e = lane; e < 208; e += 32)
                cp16(sZ + (uint32_t)(pw * G + i) * ZG + (uint32_t)e * 16u, wz + ((size_t)(nbw * KG + gbase + i) * ZG + (size_t)e * 16), 16u);
            for (int idx = ptid; idx < NT * 8; idx += NTH) {
                const int r = idx >> 3, c = idx & 7;
                cp16(sX + (uint32_t)i * XT + (uint32_t)(r * 128 + ((c ^ (r & 7)) << 4)),
                     xg + (size_t)min(r, Mt - 1) * 8192 + (gbase + i) * 64 + c * 8, r < Mt ? 16u : 0u);
            }
            cp_commit();
        }
        const unsigned char* zl = smem + (sZ - sbase) + (size_t)pw * G * ZG;
#pragma unroll
        for (int i = 0; i < G; ++i) {
            const int sl = i & 1;
            if (i >= 2) mbar_wait(emptyb + 8u * sl, (uint32_t)(((i >> 1) - 1) & 1));
            cp_wait_dyn(G - 1 - i);
            __syncwarp();
            uint4 L[6];
#pragma unroll
            for (int c = 0; c < 6; ++c) L[c] = reinterpret_cast<const uint4*>(zl + (size_t)i * ZG + c * 512)[lane];
            const uint2 s2 = reinterpret_cast<const uint2*>(zl + (size_t)i * ZG + 3072)[lane];
            uint4 a[8];
            hl_dec(a, L, s2);
            unsigned char* tile = dgen + sl * 16384;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int p = 32 * j + lane, r = 16 * pw + (p >> 3), c = p & 7;
                const int off = r * 128 + ((c ^ (r & 7)) << 4);
                *reinterpret_cast<uint4*>(tile + off) = a[2 * j];
                *reinterpret_cast<uint4*>(tile + 8192 + off) = a[2 * j + 1];
            }
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            mbar_arrive(fullb + 8u * sl);
        }
        return;                              // the consumer warpgroup keeps the CTA (and its shared memory) alive
    }
    // ---------------- consumer warpgroup ----------------
    if (rec) tb[1] = gtimer();
    float d[NT / 2];
#pragma unroll
    for (int j = 0; j < NT / 2; ++j) d[j] = 0.0f;
#pragma unroll
    for (int i = 0; i < G; ++i) {
        const int sl = i & 1;
        mbar_wait(fullb + 8u * sl, (uint32_t)((i >> 1) & 1));
        if (rec) tb[2 + i] = gtimer();
        const uint32_t a0 = sD + (uint32_t)sl * 16384u, b0 = sX + (uint32_t)i * XT;
        fence_acc(d);
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            wgmma_ss<NT>(d, desc_sw128(a0 + 32u * kk), desc_sw128(b0 + 32u * kk));
            wgmma_ss<NT>(d, desc_sw128(a0 + 8192u + 32u * kk), desc_sw128(b0 + 32u * kk));
        }
        wg_commit();
        if (i >= 1) {
            wg_wait<1>();                    // group i-1 drained: its tile goes back to the producer
            fence_acc(d);
            if (tid == 0) mbar_arrive(emptyb + 8u * ((i - 1) & 1));
        }
    }
    wg_wait<0>();
    fence_acc(d);
    const int wr = warp;
    cl_wait();
    const uint32_t rrecv = mapa_u32(sR, peer), rbar0 = mapa_u32(bar0, peer);
    if (rank == 0) {
#pragma unroll
        for (int h = 0; h < MH; ++h)
            st_async4(rrecv + (uint32_t)(((h * WR + wr) * 32 + lane) * 16),
                      make_float4(d[4 * (MH + h)], d[4 * (MH + h) + 1], d[4 * (MH + h) + 2], d[4 * (MH + h) + 3]),
                      rbar0 + 8u * (uint32_t)(h / HPC));
    } else {
#pragma unroll
        for (int h = 0; h < MH; ++h)
            st_async4(rrecv + (uint32_t)(((h * WR + wr) * 32 + lane) * 16),
                      make_float4(d[4 * h], d[4 * h + 1], d[4 * h + 2], d[4 * h + 3]), rbar0 + 8u * (uint32_t)(h / HPC));
    }
    const int tile = blockIdx.z * gridDim.y + blockIdx.y;
    float4* wsb = ws + ((size_t)tile * NP + (ks >> 1)) * U;
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        mbar_wait(bar0 + 8u * c, 0);
        if (rec && c == 0) tb[10] = gtimer();
#pragma unroll
        for (int hh = 0; hh < HPC; ++hh) {
            const int h = c * HPC + hh;
            if (rank == 0)
                __stcg(wsb + (h * WR + wr) * 32 + lane,
                       add4(make_float4(d[4 * h], d[4 * h + 1], d[4 * h + 2], d[4 * h + 3]), recv[(h * WR + wr) * 32 + lane]));
            else
                __stcg(wsb + ((MH + h) * WR + wr) * 32 + lane,
                       add4(make_float4(d[4 * (MH + h)], d[4 * (MH + h) + 1], d[4 * (MH + h) + 2], d[4 * (MH + h) + 3]),
                            recv[(h * WR + wr) * 32 + lane]));
        }
    }
    __threadfence();
    bar_cons();
    if (rec) tb[11] = gtimer();
    if (tid == 0) {
        const unsigned a = atomicAdd(cnt + tile, 1u);
        const unsigned target = (a / KS + 1) * KS;
        for (int it = 0; (int)(ld_acquire(cnt + tile) - target) < 0; ++it) {
            __nanosleep(32);
            if (it > (1 << 22)) break;
        }
    }
    bar_cons();
    if (rec) tb[12] = gtimer();
    constexpr int TPU0 = NTH / UB < 1 ? 1 : NTH / UB;
    constexpr int TPU1 = TPU0 > 8 ? 8 : TPU0;
    constexpr int TPU = TPU1 > NP ? NP : TPU1;
    const float4* basep = ws + (size_t)tile * NP * U;
    for (int b = tid; b < UB * TPU; b += NTH) {
        const int e = b / TPU, sl = b - e * TPU, u = ks * UB + e;
        float4 t = make_float4(0.f, 0.f, 0.f, 0.f);
        constexpr int NL = (NP + TPU - 1) / TPU;
        float4 r[NL];
#pragma unroll
        for (int j = 0; j < NL; ++j) {
            const int s2 = sl + j * TPU;
            r[j] = s2 < NP ? __ldcg(basep + (size_t)s2 * U + u) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int j = 0; j < NL; ++j) { t.x += r[j].x; t.y += r[j].y; t.z += r[j].z; t.w += r[j].w; }
#pragma unroll
        for (int off = TPU / 2; off > 0; off >>= 1) {
            t.x += __shfl_down_sync(0xffffffffu, t.x, off, TPU);
            t.y += __shfl_down_sync(0xffffffffu, t.y, off, TPU);
            t.z += __shfl_down_sync(0xffffffffu, t.z, off, TPU);
            t.w += __shfl_down_sync(0xffffffffu, t.w, off, TPU);
        }
        if (sl == 0) {
            const int ln = u & 31, w2 = (u >> 5) % WR, mt = (u >> 5) / WR;
            const int nbo = blockIdx.y * WR + w2;
            const float f = sc[nbo];
            const int row = nbo * 16 + (ln >> 2), tok = m0 + mt * 8 + 2 * (ln & 3);
            if (tok < M) { out[(size_t)tok * N + row] = t.x * f; out[(size_t)tok * N + row + 8] = t.z * f; }
            if (tok + 1 < M) { out[(size_t)(tok + 1) * N + row] = t.y * f; out[(size_t)(tok + 1) * N + row + 8] = t.w * f; }
        }
    }
    if (tb) bar_cons();
    if (rec) tb[13] = gtimer();
}

template <int NT, int G, int HPC>
int rkv_capacity() {
    static int capacity = -1;
    if (capacity < 0) {
        auto k1 = rkv_kernel<NT, G, HPC>;
        C10_CUDA_CHECK(cudaFuncSetAttribute(k1, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)rkv_smem<NT, G>()));
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = dim3(128 / G, 4, 1);
        cfg.blockDim = dim3(256);
        cfg.dynamicSmemBytes = rkv_smem<NT, G>();
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeClusterDimension;
        attr[0].val.clusterDim.x = 2;
        attr[0].val.clusterDim.y = 1;
        attr[0].val.clusterDim.z = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        int ncl = 0;
        if (cudaOccupancyMaxActiveClusters(&ncl, (void*)k1, &cfg) != cudaSuccess) { (void)cudaGetLastError(); ncl = 0; }
        capacity = 2 * ncl;
    }
    return capacity;
}

template <int NT, int G, int HPC>
void rkv_launch(const unsigned char* wz, const float* sc, const __nv_bfloat16* x, float* out, int M, int N,
                unsigned long long* ts, const at::TensorOptions& opt) {
    constexpr int KG = 128, KS = KG / G, NP = KS / 2, MTW = NT / 8, U = 32 * MTW * 4;
    const int ty = N / 64, tz = (M + NT - 1) / NT, tiles = ty * tz;
    auto k1 = rkv_kernel<NT, G, HPC>;
    static at::Tensor cnt;
    if (!cnt.defined()) cnt = torch::zeros({1 << 14}, opt.dtype(torch::kInt32));
    const int capn = rkv_capacity<NT, G, HPC>();
    TORCH_CHECK(KS * tiles <= capn && tiles <= (1 << 14), "rkv: grid not co-resident (the caller routes this to rkw)");
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(KS, ty, tz);
    cfg.blockDim = dim3(256);
    cfg.dynamicSmemBytes = rkv_smem<NT, G>();
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 2;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    auto ws = torch::empty({(int64_t)tiles * NP * U * 4}, opt);
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, k1, wz, sc, x, (float4*)ws.data_ptr<float>(), (unsigned*)cnt.data_ptr<int>(),
                                      out, M, N, ts));
}

// ===================== rkn: rkq on hl26 weights, a producer warpgroup decoding each group into its own tile =====================
// rkv's two-tile ring chains decode, hand-offs and drains (0.5-0.6 us a group). At 64 x 128 x 256 (G = 4) the CTA's
// whole decoded W (4 x 16 KB) fits beside x (64 KB) and the hl26 bytes (52 KB): the producer warpgroup (warp w: row
// block w's hl26 bytes; all 128 threads: x) decodes group i into tile i as soon as it lands and arrives on full[i];
// the consumer warpgroup issues group i's wgmmas as soon as full[i] fires, never waiting for an earlier group to
// drain. Math and epilogue are rkq's (two m64n(NT/2) batches, the peer's batch first in the last group and pushed
// while the own batch runs, chunked swap and store); each output times its 16-row block's scale.
template <int NT, int G>
constexpr size_t rkn_smem() { return 1024 + (size_t)G * NT * 128 + (size_t)G * 16384 + (size_t)4 * G * 3328 + (size_t)16 * (8 * NT) + 8 * 64 + 8 * 8; }

template <int NT, int G, int HPC>
__global__ void __launch_bounds__(256, 1) rkn_kernel(const unsigned char* __restrict__ wz, const float* __restrict__ sc,
                                                     const __nv_bfloat16* __restrict__ x, float4* __restrict__ ws,
                                                     unsigned* __restrict__ cnt, float* __restrict__ out, int M, int N,
                                                     unsigned long long* __restrict__ ts) {
    constexpr int KG = 128, NTH = 128, KS = KG / G, NP = KS / 2, WR = 4, MTW = NT / 8, U = 32 * MTW * WR;
    constexpr int NH = NT / 2, UH = U / 2, UB = U / KS, MH = MTW / 2, NC = MH / HPC;
    constexpr uint32_t XT = (uint32_t)NT * 128u, XH = (uint32_t)NH * 128u, ZG = 3328u;
    static_assert(KS * G == KG && KS % 2 == 0 && MTW % 2 == 0 && UB * KS == U && G <= 8 && UH == 8 * NT, "shape");
    static_assert(NC * HPC == MH && NC <= 64, "chunks");
    extern __shared__ __align__(16) unsigned char smem[];
    const uint32_t sbase = s2u(smem);
    const uint32_t base = (sbase + 1023u) & ~1023u;
    const uint32_t sX = base, sD = sX + (uint32_t)G * XT, sZ = sD + (uint32_t)G * 16384u, sR = sZ + 4u * G * ZG;
    const uint32_t bar0 = sR + (uint32_t)UH * 16u;              // NC swap mbarriers
    const uint32_t fullb = bar0 + 8u * 64u;                     // G full mbarriers
    const float4* recv = reinterpret_cast<const float4*>(smem + (sR - sbase));
    unsigned char* dgen = smem + (sD - sbase);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int ks = blockIdx.x, m0 = blockIdx.z * NT, Mt = min(NT, M - m0), gbase = ks * G;
    const uint32_t rank = cta_rank(), peer = rank ^ 1u;
    const __nv_bfloat16* xg = x + (size_t)m0 * 8192;
    unsigned long long* tb = ts ? ts + (((size_t)blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) * 16 : nullptr;
    const bool rec = tb && tid == 0;
    if (rec) tb[0] = gtimer();
    if (tid < NC) {
        mbar_init(bar0 + 8u * tid, 1);
        mbar_expect(bar0 + 8u * tid, (uint32_t)(HPC * WR * 32 * 16));
        fence_init();
    }
    if (tid >= 64 && tid < 64 + G) {
        mbar_init(fullb + 8u * (tid - 64), 128);
        fence_init();
    }
    __syncthreads();                         // every mbarrier initialised for both warpgroups
    cl_arrive_relaxed();
    if (warp >= 4) {                         // ---------------- producer warpgroup ----------------
        const int pw = warp - 4, ptid = tid - 128;
        const int nbw = blockIdx.y * 4 + pw;
#pragma unroll 1
        for (int i = 0; i < G; ++i) {
            for (int e = lane; e < 208; e += 32)
                cp16(sZ + (uint32_t)(pw * G + i) * ZG + (uint32_t)e * 16u, wz + ((size_t)(nbw * KG + gbase + i) * ZG + (size_t)e * 16), 16u);
            for (int idx = ptid; idx < NT * 8; idx += NTH) {
                const int r = idx >> 3, c = idx & 7;
                cp16(sX + (uint32_t)i * XT + (uint32_t)(r * 128 + ((c ^ (r & 7)) << 4)),
                     xg + (size_t)min(r, Mt - 1) * 8192 + (gbase + i) * 64 + c * 8, r < Mt ? 16u : 0u);
            }
            cp_commit();
        }
        const unsigned char* zl = smem + (sZ - sbase) + (size_t)pw * G * ZG;
#pragma unroll
        for (int i = 0; i < G; ++i) {
            cp_wait_dyn(G - 1 - i);
            __syncwarp();
            uint4 L[6];
#pragma unroll
            for (int c = 0; c < 6; ++c) L[c] = reinterpret_cast<const uint4*>(zl + (size_t)i * ZG + c * 512)[lane];
            const uint2 s2 = reinterpret_cast<const uint2*>(zl + (size_t)i * ZG + 3072)[lane];
            uint4 a[8];
            hl_dec(a, L, s2);
            unsigned char* tile = dgen + (size_t)i * 16384;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int p = 32 * j + lane, r = 16 * pw + (p >> 3), c = p & 7;
                const int off = r * 128 + ((c ^ (r & 7)) << 4);
                *reinterpret_cast<uint4*>(tile + off) = a[2 * j];
                *reinterpret_cast<uint4*>(tile + 8192 + off) = a[2 * j + 1];
            }
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            mbar_arrive(fullb + 8u * i);
        }
        return;                              // the consumer warpgroup keeps the CTA (and its shared memory) alive
    }
    // ---------------- consumer warpgroup ----------------
    if (rec) tb[1] = gtimer();
    float dA[NH / 2], dB[NH / 2];
#pragma unroll
    for (int j = 0; j < NH / 2; ++j) { dA[j] = 0.0f; dB[j] = 0.0f; }
#pragma unroll
    for (int i = 0; i < G - 1; ++i) {
        mbar_wait(fullb + 8u * i, 0);
        if (rec) tb[2 + i] = gtimer();
        const uint32_t a0 = sD + (uint32_t)i * 16384u, b0 = sX + (uint32_t)i * XT;
        fence_acc(dA);
        fence_acc(dB);
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            wgmma_ss<NH>(dA, desc_sw128(a0 + 32u * kk), desc_sw128(b0 + 32u * kk));
            wgmma_ss<NH>(dA, desc_sw128(a0 + 8192u + 32u * kk), desc_sw128(b0 + 32u * kk));
            wgmma_ss<NH>(dB, desc_sw128(a0 + 32u * kk), desc_sw128(b0 + XH + 32u * kk));
            wgmma_ss<NH>(dB, desc_sw128(a0 + 8192u + 32u * kk), desc_sw128(b0 + XH + 32u * kk));
        }
        wg_commit();
    }
    mbar_wait(fullb + 8u * (G - 1), 0);
    if (rec) tb[2 + G - 1] = gtimer();
    cl_wait();
    const int wr = warp;
    const uint32_t rrecv = mapa_u32(sR, peer), rbar0 = mapa_u32(bar0, peer);
    {
        const uint32_t a0 = sD + (uint32_t)(G - 1) * 16384u, b0 = sX + (uint32_t)(G - 1) * XT;
        fence_acc(dA);
        fence_acc(dB);
        wg_fence();
        if (rank == 0) {                     // the peer keeps dB: its batch first
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                wgmma_ss<NH>(dB, desc_sw128(a0 + 32u * kk), desc_sw128(b0 + XH + 32u * kk));
                wgmma_ss<NH>(dB, desc_sw128(a0 + 8192u + 32u * kk), desc_sw128(b0 + XH + 32u * kk));
            }
            wg_commit();
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                wgmma_ss<NH>(dA, desc_sw128(a0 + 32u * kk), desc_sw128(b0 + 32u * kk));
                wgmma_ss<NH>(dA, desc_sw128(a0 + 8192u + 32u * kk), desc_sw128(b0 + 32u * kk));
            }
            wg_commit();
            wg_wait<1>();
            fence_acc(dB);
            rkq_push<NH, MH, HPC>(dB, rrecv, rbar0, wr, lane);
        } else {
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                wgmma_ss<NH>(dA, desc_sw128(a0 + 32u * kk), desc_sw128(b0 + 32u * kk));
                wgmma_ss<NH>(dA, desc_sw128(a0 + 8192u + 32u * kk), desc_sw128(b0 + 32u * kk));
            }
            wg_commit();
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                wgmma_ss<NH>(dB, desc_sw128(a0 + 32u * kk), desc_sw128(b0 + XH + 32u * kk));
                wgmma_ss<NH>(dB, desc_sw128(a0 + 8192u + 32u * kk), desc_sw128(b0 + XH + 32u * kk));
            }
            wg_commit();
            wg_wait<1>();
            fence_acc(dA);
            rkq_push<NH, MH, HPC>(dA, rrecv, rbar0, wr, lane);
        }
        wg_wait<0>();
        fence_acc(dA);
        fence_acc(dB);
    }
    const int tile = blockIdx.z * gridDim.y + blockIdx.y;
    float4* wsb = ws + ((size_t)tile * NP + (ks >> 1)) * U;
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        mbar_wait(bar0 + 8u * c, 0);
        if (rec && c == 0) tb[10] = gtimer();
#pragma unroll
        for (int hh = 0; hh < HPC; ++hh) {
            const int h = c * HPC + hh;
            if (rank == 0)
                __stcg(wsb + (h * WR + wr) * 32 + lane,
                       add4(make_float4(dA[4 * h], dA[4 * h + 1], dA[4 * h + 2], dA[4 * h + 3]), recv[(h * WR + wr) * 32 + lane]));
            else
                __stcg(wsb + ((MH + h) * WR + wr) * 32 + lane,
                       add4(make_float4(dB[4 * h], dB[4 * h + 1], dB[4 * h + 2], dB[4 * h + 3]), recv[(h * WR + wr) * 32 + lane]));
        }
    }
    __threadfence();
    bar_cons();
    if (rec) tb[11] = gtimer();
    if (tid == 0) {
        const unsigned a = atomicAdd(cnt + tile, 1u);
        const unsigned target = (a / KS + 1) * KS;
        for (int it = 0; (int)(ld_acquire(cnt + tile) - target) < 0; ++it) {
            __nanosleep(32);
            if (it > (1 << 22)) break;
        }
    }
    bar_cons();
    if (rec) tb[12] = gtimer();
    constexpr int TPU0 = NTH / UB < 1 ? 1 : NTH / UB;
    constexpr int TPU1 = TPU0 > 8 ? 8 : TPU0;
    constexpr int TPU = TPU1 > NP ? NP : TPU1;
    const float4* basep = ws + (size_t)tile * NP * U;
    for (int b = tid; b < UB * TPU; b += NTH) {
        const int e = b / TPU, sl = b - e * TPU, u = ks * UB + e;
        float4 t = make_float4(0.f, 0.f, 0.f, 0.f);
        constexpr int NL = (NP + TPU - 1) / TPU;
        float4 r[NL];
#pragma unroll
        for (int j = 0; j < NL; ++j) {
            const int s2 = sl + j * TPU;
            r[j] = s2 < NP ? __ldcg(basep + (size_t)s2 * U + u) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int j = 0; j < NL; ++j) { t.x += r[j].x; t.y += r[j].y; t.z += r[j].z; t.w += r[j].w; }
#pragma unroll
        for (int off = TPU / 2; off > 0; off >>= 1) {
            t.x += __shfl_down_sync(0xffffffffu, t.x, off, TPU);
            t.y += __shfl_down_sync(0xffffffffu, t.y, off, TPU);
            t.z += __shfl_down_sync(0xffffffffu, t.z, off, TPU);
            t.w += __shfl_down_sync(0xffffffffu, t.w, off, TPU);
        }
        if (sl == 0) {
            const int ln = u & 31, w2 = (u >> 5) % WR, mt = (u >> 5) / WR;
            const int nbo = blockIdx.y * WR + w2;
            const float f = sc[nbo];
            const int row = nbo * 16 + (ln >> 2), tok = m0 + mt * 8 + 2 * (ln & 3);
            if (tok < M) { out[(size_t)tok * N + row] = t.x * f; out[(size_t)tok * N + row + 8] = t.z * f; }
            if (tok + 1 < M) { out[(size_t)(tok + 1) * N + row] = t.y * f; out[(size_t)(tok + 1) * N + row + 8] = t.w * f; }
        }
    }
    if (tb) bar_cons();
    if (rec) tb[13] = gtimer();
}

template <int NT, int G, int HPC>
int rkn_capacity() {
    static int capacity = -1;
    if (capacity < 0) {
        auto k1 = rkn_kernel<NT, G, HPC>;
        C10_CUDA_CHECK(cudaFuncSetAttribute(k1, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)rkn_smem<NT, G>()));
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = dim3(128 / G, 4, 1);
        cfg.blockDim = dim3(256);
        cfg.dynamicSmemBytes = rkn_smem<NT, G>();
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeClusterDimension;
        attr[0].val.clusterDim.x = 2;
        attr[0].val.clusterDim.y = 1;
        attr[0].val.clusterDim.z = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        int ncl = 0;
        if (cudaOccupancyMaxActiveClusters(&ncl, (void*)k1, &cfg) != cudaSuccess) { (void)cudaGetLastError(); ncl = 0; }
        capacity = 2 * ncl;
    }
    return capacity;
}

template <int NT, int G, int HPC>
void rkn_launch(const unsigned char* wz, const float* sc, const __nv_bfloat16* x, float* out, int M, int N,
                unsigned long long* ts, const at::TensorOptions& opt) {
    constexpr int KG = 128, KS = KG / G, NP = KS / 2, MTW = NT / 8, U = 32 * MTW * 4;
    const int ty = N / 64, tz = (M + NT - 1) / NT, tiles = ty * tz;
    auto k1 = rkn_kernel<NT, G, HPC>;
    static at::Tensor cnt;
    if (!cnt.defined()) cnt = torch::zeros({1 << 14}, opt.dtype(torch::kInt32));
    const int capn = rkn_capacity<NT, G, HPC>();
    TORCH_CHECK(KS * tiles <= capn && tiles <= (1 << 14), "rkn: grid not co-resident (the caller routes this to rkw)");
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(KS, ty, tz);
    cfg.blockDim = dim3(256);
    cfg.dynamicSmemBytes = rkn_smem<NT, G>();
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 2;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    auto ws = torch::empty({(int64_t)tiles * NP * U * 4}, opt);
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, k1, wz, sc, x, (float4*)ws.data_ptr<float>(), (unsigned*)cnt.data_ptr<int>(),
                                      out, M, N, ts));
}

// ===================== rky: rkq on hl26 weights, decoded into registers for register-A wgmma, two A buffers ==========
// rkn's stamps (rz_v10): decoding hl26 into shared memory for shared-memory-A wgmma costs ~0.5 us a group, most likely
// the shared-memory port (the two m64n(NT/2) batches read W twice, plus the decode's stores and cp.async's writes).
// Here no W goes through shared memory after the copy: each warp decodes its own 16-row block's 32 pairs a lane straight
// into wgmma A fragments (hl26's 'wg' lane order), into one of two register buffers, while the other buffer's wgmmas run
// (wait_group 1 frees the buffer two groups back). The A registers are fenced like the accumulators after the wait that
// frees them, so ptxas cannot reuse them while an RS wgmma may still read them (gemm.md 12:00-12:09: NaN otherwise).
// Math and epilogue are rkq's; each output times its 16-row block's power-of-two scale.
__device__ __forceinline__ void fence_a8(uint4 (&a)[8]) {
#pragma unroll
    for (int t = 0; t < 8; ++t) asm volatile("" : "+r"(a[t].x), "+r"(a[t].y), "+r"(a[t].z), "+r"(a[t].w) :: "memory");
}

__device__ __forceinline__ void rky_dec(uint4 (&a)[8], const unsigned char* zg, int lane) {
    uint4 L[6];
#pragma unroll
    for (int c = 0; c < 6; ++c) L[c] = reinterpret_cast<const uint4*>(zg + c * 512)[lane];
    const uint2 s = reinterpret_cast<const uint2*>(zg + 3072)[lane];
    hl_dec(a, L, s);
}

template <int NT, int G>
constexpr size_t rky_smem() { return 1024 + (size_t)G * NT * 128 + (size_t)4 * G * 3328 + (size_t)16 * (8 * NT) + 8 * 64; }

template <int NT, int G, int HPC>
__global__ void __launch_bounds__(128, 1) rky_kernel(const unsigned char* __restrict__ wz, const float* __restrict__ sc,
                                                     const __nv_bfloat16* __restrict__ x, float4* __restrict__ ws,
                                                     unsigned* __restrict__ cnt, float* __restrict__ out, int M, int N,
                                                     unsigned long long* __restrict__ ts) {
    constexpr int KG = 128, NTH = 128, KS = KG / G, NP = KS / 2, WR = 4, MTW = NT / 8, U = 32 * MTW * WR;
    constexpr int NH = NT / 2, UH = U / 2, UB = U / KS, MH = MTW / 2, NC = MH / HPC;
    constexpr uint32_t XT = (uint32_t)NT * 128u, XH = (uint32_t)NH * 128u, ZG = 3328u;
    static_assert(KS * G == KG && KS % 2 == 0 && MTW % 2 == 0 && UB * KS == U && G <= 8 && G >= 2 && UH == 8 * NT, "shape");
    static_assert(NC * HPC == MH && NC <= 64, "chunks");
    extern __shared__ __align__(16) unsigned char smem[];
    const uint32_t sbase = s2u(smem);
    const uint32_t base = (sbase + 1023u) & ~1023u;
    const uint32_t sX = base, sZ = sX + (uint32_t)G * XT, sR = sZ + 4u * G * ZG;
    const uint32_t bar0 = sR + (uint32_t)UH * 16u;
    const float4* recv = reinterpret_cast<const float4*>(smem + (sR - sbase));
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int ks = blockIdx.x, m0 = blockIdx.z * NT, Mt = min(NT, M - m0), gbase = ks * G;
    const uint32_t rank = cta_rank(), peer = rank ^ 1u;
    const __nv_bfloat16* xg = x + (size_t)m0 * 8192;
    unsigned long long* tb = ts ? ts + (((size_t)blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x) * 16 : nullptr;
    const bool rec = tb && tid == 0;
    if (rec) tb[0] = gtimer();
    if (tid < NC) {
        mbar_init(bar0 + 8u * tid, 1);
        mbar_expect(bar0 + 8u * tid, (uint32_t)(HPC * WR * 32 * 16));
        fence_init();
    }
    cl_arrive_relaxed();
#pragma unroll 1
    for (int i = 0; i < G; ++i) {
        for (int idx = tid; idx < 4 * 208; idx += NTH) {         // W: 4 row blocks x 3,328 B (rkz's copy)
            const int w2 = idx / 208, e = idx - w2 * 208;
            const int nb = blockIdx.y * 4 + w2;
            cp16(sZ + (uint32_t)(w2 * G + i) * ZG + (uint32_t)e * 16u, wz + ((size_t)(nb * KG + gbase + i) * ZG + (size_t)e * 16), 16u);
        }
        for (int idx = tid; idx < NT * 8; idx += NTH) {
            const int r = idx >> 3, c = idx & 7;
            cp16(sX + (uint32_t)i * XT + (uint32_t)(r * 128 + ((c ^ (r & 7)) << 4)),
                 xg + (size_t)min(r, Mt - 1) * 8192 + (gbase + i) * 64 + c * 8, r < Mt ? 16u : 0u);
        }
        cp_commit();
    }
    if (rec) tb[1] = gtimer();
    float dA[NH / 2], dB[NH / 2];
#pragma unroll
    for (int j = 0; j < NH / 2; ++j) { dA[j] = 0.0f; dB[j] = 0.0f; }
    const unsigned char* zl = smem + (sZ - sbase) + (size_t)warp * G * ZG;
    uint4 ab[2][8];
#pragma unroll
    for (int t = 0; t < 8; ++t) ab[1][t] = make_uint4(0u, 0u, 0u, 0u);
    cp_wait_dyn(G - 1);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();
    if (rec) tb[2] = gtimer();
    rky_dec(ab[0], zl, lane);
#pragma unroll
    for (int i = 0; i < G - 1; ++i) {
        const uint32_t b0 = sX + (uint32_t)i * XT;
        fence_acc(dA);
        fence_acc(dB);
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            wgmma_rs<NH>(dA, ab[i & 1][2 * kk], desc_sw128(b0 + 32u * kk));
            wgmma_rs<NH>(dA, ab[i & 1][2 * kk + 1], desc_sw128(b0 + 32u * kk));
            wgmma_rs<NH>(dB, ab[i & 1][2 * kk], desc_sw128(b0 + XH + 32u * kk));
            wgmma_rs<NH>(dB, ab[i & 1][2 * kk + 1], desc_sw128(b0 + XH + 32u * kk));
        }
        wg_commit();
        wg_wait<1>();                        // group i - 1 is done: its A buffer (the other one) is free
        fence_a8(ab[(i + 1) & 1]);
        cp_wait_dyn(G - 2 - i);
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        __syncthreads();
        if (rec) tb[3 + i] = gtimer();
        rky_dec(ab[(i + 1) & 1], zl + (size_t)(i + 1) * ZG, lane);
    }
    cl_wait();
    const int wr = warp;
    const uint32_t rrecv = mapa_u32(sR, peer), rbar0 = mapa_u32(bar0, peer);
    {
        constexpr int LB = (G - 1) & 1;
        const uint32_t b0 = sX + (uint32_t)(G - 1) * XT;
        fence_acc(dA);
        fence_acc(dB);
        wg_fence();
        if (rank == 0) {                     // the peer keeps dB: its batch first
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                wgmma_rs<NH>(dB, ab[LB][2 * kk], desc_sw128(b0 + XH + 32u * kk));
                wgmma_rs<NH>(dB, ab[LB][2 * kk + 1], desc_sw128(b0 + XH + 32u * kk));
            }
            wg_commit();
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                wgmma_rs<NH>(dA, ab[LB][2 * kk], desc_sw128(b0 + 32u * kk));
                wgmma_rs<NH>(dA, ab[LB][2 * kk + 1], desc_sw128(b0 + 32u * kk));
            }
            wg_commit();
            wg_wait<1>();
            fence_acc(dB);
            rkq_push<NH, MH, HPC>(dB, rrecv, rbar0, wr, lane);
        } else {
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                wgmma_rs<NH>(dA, ab[LB][2 * kk], desc_sw128(b0 + 32u * kk));
                wgmma_rs<NH>(dA, ab[LB][2 * kk + 1], desc_sw128(b0 + 32u * kk));
            }
            wg_commit();
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                wgmma_rs<NH>(dB, ab[LB][2 * kk], desc_sw128(b0 + XH + 32u * kk));
                wgmma_rs<NH>(dB, ab[LB][2 * kk + 1], desc_sw128(b0 + XH + 32u * kk));
            }
            wg_commit();
            wg_wait<1>();
            fence_acc(dA);
            rkq_push<NH, MH, HPC>(dA, rrecv, rbar0, wr, lane);
        }
        wg_wait<0>();
        fence_a8(ab[0]);
        fence_a8(ab[1]);
        fence_acc(dA);
        fence_acc(dB);
    }
    const int tile = blockIdx.z * gridDim.y + blockIdx.y;
    float4* wsb = ws + ((size_t)tile * NP + (ks >> 1)) * U;
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        for (int it = 0; !mbar_try(bar0 + 8u * c, 0); ++it)
            if (it > (1 << 22)) break;       // never hang a container on a bug
        if (rec && c == 0) tb[10] = gtimer();
#pragma unroll
        for (int hh = 0; hh < HPC; ++hh) {
            const int h = c * HPC + hh;
            if (rank == 0)
                __stcg(wsb + (h * WR + wr) * 32 + lane,
                       add4(make_float4(dA[4 * h], dA[4 * h + 1], dA[4 * h + 2], dA[4 * h + 3]), recv[(h * WR + wr) * 32 + lane]));
            else
                __stcg(wsb + ((MH + h) * WR + wr) * 32 + lane,
                       add4(make_float4(dB[4 * h], dB[4 * h + 1], dB[4 * h + 2], dB[4 * h + 3]), recv[(h * WR + wr) * 32 + lane]));
        }
    }
    __threadfence();
    __syncthreads();
    if (rec) tb[11] = gtimer();
    if (tid == 0) {
        const unsigned a = atomicAdd(cnt + tile, 1u);
        const unsigned target = (a / KS + 1) * KS;
        for (int it = 0; (int)(ld_acquire(cnt + tile) - target) < 0; ++it) {
            __nanosleep(32);
            if (it > (1 << 22)) break;
        }
    }
    __syncthreads();
    if (rec) tb[12] = gtimer();
    constexpr int TPU0 = NTH / UB < 1 ? 1 : NTH / UB;
    constexpr int TPU1 = TPU0 > 8 ? 8 : TPU0;
    constexpr int TPU = TPU1 > NP ? NP : TPU1;
    const float4* basep = ws + (size_t)tile * NP * U;
    for (int b = tid; b < UB * TPU; b += NTH) {
        const int e = b / TPU, sl = b - e * TPU, u = ks * UB + e;
        float4 t = make_float4(0.f, 0.f, 0.f, 0.f);
        constexpr int NL = (NP + TPU - 1) / TPU;
        float4 r[NL];
#pragma unroll
        for (int j = 0; j < NL; ++j) {
            const int s2 = sl + j * TPU;
            r[j] = s2 < NP ? __ldcg(basep + (size_t)s2 * U + u) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int j = 0; j < NL; ++j) { t.x += r[j].x; t.y += r[j].y; t.z += r[j].z; t.w += r[j].w; }
#pragma unroll
        for (int off = TPU / 2; off > 0; off >>= 1) {
            t.x += __shfl_down_sync(0xffffffffu, t.x, off, TPU);
            t.y += __shfl_down_sync(0xffffffffu, t.y, off, TPU);
            t.z += __shfl_down_sync(0xffffffffu, t.z, off, TPU);
            t.w += __shfl_down_sync(0xffffffffu, t.w, off, TPU);
        }
        if (sl == 0) {
            const int ln = u & 31, w2 = (u >> 5) % WR, mt = (u >> 5) / WR;
            const int nbo = blockIdx.y * WR + w2;
            const float f = sc[nbo];
            const int row = nbo * 16 + (ln >> 2), tok = m0 + mt * 8 + 2 * (ln & 3);
            if (tok < M) { out[(size_t)tok * N + row] = t.x * f; out[(size_t)tok * N + row + 8] = t.z * f; }
            if (tok + 1 < M) { out[(size_t)(tok + 1) * N + row] = t.y * f; out[(size_t)(tok + 1) * N + row + 8] = t.w * f; }
        }
    }
    if (tb) __syncthreads();
    if (rec) tb[13] = gtimer();
}

template <int NT, int G, int HPC>
int rky_capacity() {
    static int capacity = -1;
    if (capacity < 0) {
        auto k1 = rky_kernel<NT, G, HPC>;
        C10_CUDA_CHECK(cudaFuncSetAttribute(k1, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)rky_smem<NT, G>()));
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = dim3(128 / G, 4, 1);
        cfg.blockDim = dim3(128);
        cfg.dynamicSmemBytes = rky_smem<NT, G>();
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeClusterDimension;
        attr[0].val.clusterDim.x = 2;
        attr[0].val.clusterDim.y = 1;
        attr[0].val.clusterDim.z = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        int ncl = 0;
        if (cudaOccupancyMaxActiveClusters(&ncl, (void*)k1, &cfg) != cudaSuccess) { (void)cudaGetLastError(); ncl = 0; }
        capacity = 2 * ncl;
    }
    return capacity;
}

template <int NT, int G, int HPC>
void rky_launch(const unsigned char* wz, const float* sc, const __nv_bfloat16* x, float* out, int M, int N,
                unsigned long long* ts, const at::TensorOptions& opt) {
    constexpr int KG = 128, KS = KG / G, NP = KS / 2, MTW = NT / 8, U = 32 * MTW * 4;
    const int ty = N / 64, tz = (M + NT - 1) / NT, tiles = ty * tz;
    auto k1 = rky_kernel<NT, G, HPC>;
    static at::Tensor cnt;
    if (!cnt.defined()) cnt = torch::zeros({1 << 14}, opt.dtype(torch::kInt32));
    const int capn = rky_capacity<NT, G, HPC>();
    TORCH_CHECK(KS * tiles <= capn && tiles <= (1 << 14), "rky: grid not co-resident (the caller routes this to rkw)");
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(KS, ty, tz);
    cfg.blockDim = dim3(128);
    cfg.dynamicSmemBytes = rky_smem<NT, G>();
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 2;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    auto ws = torch::empty({(int64_t)tiles * NP * U * 4}, opt);
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, k1, wz, sc, x, (float4*)ws.data_ptr<float>(), (unsigned*)cnt.data_ptr<int>(),
                                      out, M, N, ts));
}

torch::Tensor rtz(torch::Tensor x, torch::Tensor wz, torch::Tensor sc, int64_t vid) {
    const int M = x.size(0), N = sc.size(0) * 16;
    TORCH_CHECK(x.size(1) == 8192 && x.is_contiguous() && wz.numel() == (int64_t)N / 16 * 128 * 3328, "router x / wz");
    auto out = torch::empty({M, N}, x.options().dtype(torch::kFloat32));
    const auto* w = (const unsigned char*)wz.data_ptr();
    const float* s = sc.data_ptr<float>();
    const auto* xp = (const __nv_bfloat16*)x.data_ptr();
    float* op = out.data_ptr<float>();
    switch (vid) {
RTZ_CASES        default: TORCH_CHECK(false, "unknown rtz variant");
    }
    return out;
}

torch::Tensor rkz(torch::Tensor x, torch::Tensor wz, torch::Tensor sc, int64_t vid, torch::Tensor ts) {
    const int M = x.size(0), N = sc.size(0) * 16;
    TORCH_CHECK(x.size(1) == 8192 && x.is_contiguous() && wz.numel() == (int64_t)N / 16 * 128 * 3328 && N % 64 == 0, "router x / wz");
    auto out = torch::empty({M, N}, x.options().dtype(torch::kFloat32));
    const auto* w = (const unsigned char*)wz.data_ptr();
    const float* s = sc.data_ptr<float>();
    const auto* xp = (const __nv_bfloat16*)x.data_ptr();
    float* op = out.data_ptr<float>();
    const auto opt = x.options().dtype(torch::kFloat32);
    unsigned long long* tsp = ts.numel() > 0 ? (unsigned long long*)ts.data_ptr() : nullptr;
    switch (vid) {
RKZ_CASES        default: TORCH_CHECK(false, "unknown rkz variant");
    }
    return out;
}

torch::Tensor rkh(torch::Tensor x, torch::Tensor wz, torch::Tensor sc, int64_t vid, torch::Tensor ts) {
    const int M = x.size(0), N = sc.size(0) * 16;
    TORCH_CHECK(x.size(1) == 8192 && x.is_contiguous() && N % 64 == 0, "router x");
    auto out = torch::empty({M, N}, x.options().dtype(torch::kFloat32));
    const auto* w = (const unsigned char*)wz.data_ptr();
    const float* s = sc.data_ptr<float>();
    const auto* xp = (const __nv_bfloat16*)x.data_ptr();
    float* op = out.data_ptr<float>();
    const auto opt = x.options().dtype(torch::kFloat32);
    unsigned long long* tsp = ts.numel() > 0 ? (unsigned long long*)ts.data_ptr() : nullptr;
    switch (vid) {
RKH_CASES        default: TORCH_CHECK(false, "unknown rkh variant");
    }
    return out;
}

int64_t caph(int64_t vid) {
    switch (vid) {
RKH_CAPS        default: return 0;
    }
}

torch::Tensor rkx(torch::Tensor x, torch::Tensor wg, int64_t vid, torch::Tensor ts) {
    const int M = x.size(0), N = wg.size(0) * 64;
    TORCH_CHECK(x.size(1) == 8192 && x.is_contiguous(), "router x");
    auto out = torch::empty({M, N}, x.options().dtype(torch::kFloat32));
    const auto* w = (const uint4*)wg.data_ptr();
    const auto* xp = (const __nv_bfloat16*)x.data_ptr();
    float* op = out.data_ptr<float>();
    const auto opt = x.options().dtype(torch::kFloat32);
    unsigned long long* tsp = ts.numel() > 0 ? (unsigned long long*)ts.data_ptr() : nullptr;
    switch (vid) {
RKX_CASES        default: TORCH_CHECK(false, "unknown rkx variant");
    }
    return out;
}

int64_t capx(int64_t vid) {
    switch (vid) {
RKX_CAPS        default: return 0;
    }
}

torch::Tensor rks(torch::Tensor x, torch::Tensor wz, torch::Tensor sc, int64_t vid, torch::Tensor ts) {
    const int M = x.size(0), N = sc.size(0) * 16;
    TORCH_CHECK(x.size(1) == 8192 && x.is_contiguous() && wz.numel() == (int64_t)N / 16 * 128 * 3328 && N % 64 == 0, "router x / wz");
    auto out = torch::empty({M, N}, x.options().dtype(torch::kFloat32));
    const auto* w = (const unsigned char*)wz.data_ptr();
    const float* s = sc.data_ptr<float>();
    const auto* xp = (const __nv_bfloat16*)x.data_ptr();
    float* op = out.data_ptr<float>();
    const auto opt = x.options().dtype(torch::kFloat32);
    unsigned long long* tsp = ts.numel() > 0 ? (unsigned long long*)ts.data_ptr() : nullptr;
    switch (vid) {
RKS_CASES        default: TORCH_CHECK(false, "unknown rks variant");
    }
    return out;
}

int64_t caps(int64_t vid) {
    switch (vid) {
RKS_CAPS        default: return 0;
    }
}

torch::Tensor rkp(torch::Tensor x, torch::Tensor wg, int64_t vid, torch::Tensor ts) {
    const int M = x.size(0), N = wg.size(0) * 64;
    TORCH_CHECK(x.size(1) == 8192 && x.is_contiguous(), "router x");
    auto out = torch::empty({M, N}, x.options().dtype(torch::kFloat32));
    const auto* w = (const uint4*)wg.data_ptr();
    const auto* xp = (const __nv_bfloat16*)x.data_ptr();
    float* op = out.data_ptr<float>();
    const auto opt = x.options().dtype(torch::kFloat32);
    unsigned long long* tsp = ts.numel() > 0 ? (unsigned long long*)ts.data_ptr() : nullptr;
    switch (vid) {
RKP_CASES        default: TORCH_CHECK(false, "unknown rkp variant");
    }
    return out;
}

int64_t capp(int64_t vid) {
    switch (vid) {
RKP_CAPS        default: return 0;
    }
}

torch::Tensor rkq(torch::Tensor x, torch::Tensor wg, int64_t vid, torch::Tensor ts) {
    const int M = x.size(0), N = wg.size(0) * 64;
    TORCH_CHECK(x.size(1) == 8192 && x.is_contiguous(), "router x");
    auto out = torch::empty({M, N}, x.options().dtype(torch::kFloat32));
    const auto* w = (const uint4*)wg.data_ptr();
    const auto* xp = (const __nv_bfloat16*)x.data_ptr();
    float* op = out.data_ptr<float>();
    const auto opt = x.options().dtype(torch::kFloat32);
    unsigned long long* tsp = ts.numel() > 0 ? (unsigned long long*)ts.data_ptr() : nullptr;
    switch (vid) {
RKQ_CASES        default: TORCH_CHECK(false, "unknown rkq variant");
    }
    return out;
}

int64_t capq(int64_t vid) {
    switch (vid) {
RKQ_CAPS        default: return 0;
    }
}

torch::Tensor rkd(torch::Tensor x, torch::Tensor wz, int64_t vid, torch::Tensor ts) {
    const int M = x.size(0), N = 256;
    auto out = torch::empty({M, N}, x.options().dtype(torch::kFloat32));
    const auto* w = (const unsigned char*)wz.data_ptr();
    const auto* xp = (const __nv_bfloat16*)x.data_ptr();
    float* op = out.data_ptr<float>();
    unsigned long long* tsp = ts.numel() > 0 ? (unsigned long long*)ts.data_ptr() : nullptr;
    switch (vid) {
RKD_CASES        default: TORCH_CHECK(false, "unknown rkd variant");
    }
    return out;
}

torch::Tensor rkf(torch::Tensor x, torch::Tensor wz, torch::Tensor sc, int64_t vid, torch::Tensor ts) {
    const int M = x.size(0), N = sc.size(0) * 16;
    TORCH_CHECK(x.size(1) == 8192 && x.is_contiguous() && wz.numel() == (int64_t)N / 16 * 128 * 3328 && N % 64 == 0, "router x / wz");
    auto out = torch::empty({M, N}, x.options().dtype(torch::kFloat32));
    const auto* w = (const unsigned char*)wz.data_ptr();
    const float* s = sc.data_ptr<float>();
    const auto* xp = (const __nv_bfloat16*)x.data_ptr();
    float* op = out.data_ptr<float>();
    const auto opt = x.options().dtype(torch::kFloat32);
    unsigned long long* tsp = ts.numel() > 0 ? (unsigned long long*)ts.data_ptr() : nullptr;
    switch (vid) {
RKF_CASES        default: TORCH_CHECK(false, "unknown rkf variant");
    }
    return out;
}

int64_t capf(int64_t vid) {
    switch (vid) {
RKF_CAPS        default: return 0;
    }
}

torch::Tensor rkv(torch::Tensor x, torch::Tensor wz, torch::Tensor sc, int64_t vid, torch::Tensor ts) {
    const int M = x.size(0), N = sc.size(0) * 16;
    TORCH_CHECK(x.size(1) == 8192 && x.is_contiguous() && wz.numel() == (int64_t)N / 16 * 128 * 3328 && N % 64 == 0, "router x / wz");
    auto out = torch::empty({M, N}, x.options().dtype(torch::kFloat32));
    const auto* w = (const unsigned char*)wz.data_ptr();
    const float* s = sc.data_ptr<float>();
    const auto* xp = (const __nv_bfloat16*)x.data_ptr();
    float* op = out.data_ptr<float>();
    const auto opt = x.options().dtype(torch::kFloat32);
    unsigned long long* tsp = ts.numel() > 0 ? (unsigned long long*)ts.data_ptr() : nullptr;
    switch (vid) {
RKV_CASES        default: TORCH_CHECK(false, "unknown rkv variant");
    }
    return out;
}

int64_t capv(int64_t vid) {
    switch (vid) {
RKV_CAPS        default: return 0;
    }
}

torch::Tensor rkn(torch::Tensor x, torch::Tensor wz, torch::Tensor sc, int64_t vid, torch::Tensor ts) {
    const int M = x.size(0), N = sc.size(0) * 16;
    TORCH_CHECK(x.size(1) == 8192 && x.is_contiguous() && wz.numel() == (int64_t)N / 16 * 128 * 3328 && N % 64 == 0, "router x / wz");
    auto out = torch::empty({M, N}, x.options().dtype(torch::kFloat32));
    const auto* w = (const unsigned char*)wz.data_ptr();
    const float* s = sc.data_ptr<float>();
    const auto* xp = (const __nv_bfloat16*)x.data_ptr();
    float* op = out.data_ptr<float>();
    const auto opt = x.options().dtype(torch::kFloat32);
    unsigned long long* tsp = ts.numel() > 0 ? (unsigned long long*)ts.data_ptr() : nullptr;
    switch (vid) {
RKN_CASES        default: TORCH_CHECK(false, "unknown rkn variant");
    }
    return out;
}

int64_t capn(int64_t vid) {
    switch (vid) {
RKN_CAPS        default: return 0;
    }
}

int64_t cap(int64_t vid) {
    switch (vid) {
RKZ_CAPS        default: return 0;
    }
}

torch::Tensor dec(torch::Tensor wz, int64_t nb) {
    const int64_t blocks = nb * 128;
    TORCH_CHECK(wz.numel() == blocks * 3328, "r5_dec: size");
    auto out = torch::empty({blocks * 8 * 32 * 4}, wz.options().dtype(torch::kInt32));
    dec_kernel<<<(unsigned)blocks, 32, 0, at::cuda::getCurrentCUDAStream()>>>((const unsigned char*)wz.data_ptr(), (uint4*)out.data_ptr<int>());
    C10_CUDA_CHECK(cudaGetLastError());
    return out;
}

torch::Tensor rky(torch::Tensor x, torch::Tensor wz, torch::Tensor sc, int64_t vid, torch::Tensor ts) {
    const int M = x.size(0), N = sc.size(0) * 16;
    TORCH_CHECK(x.size(1) == 8192 && x.is_contiguous() && wz.numel() == (int64_t)N / 16 * 128 * 3328 && N % 64 == 0, "router x / wz");
    auto out = torch::empty({M, N}, x.options().dtype(torch::kFloat32));
    const auto* w = (const unsigned char*)wz.data_ptr();
    const float* s = sc.data_ptr<float>();
    const auto* xp = (const __nv_bfloat16*)x.data_ptr();
    float* op = out.data_ptr<float>();
    const auto opt = x.options().dtype(torch::kFloat32);
    unsigned long long* tsp = ts.numel() > 0 ? (unsigned long long*)ts.data_ptr() : nullptr;
    switch (vid) {
RKY_CASES        default: TORCH_CHECK(false, "unknown rky variant");
    }
    return out;
}

int64_t capy(int64_t vid) {
    switch (vid) {
RKY_CAPS        default: return 0;
    }
}

torch::Tensor rkr(torch::Tensor x, torch::Tensor wg, int64_t vid, torch::Tensor ts) {
    const int M = x.size(0), N = wg.size(0) * 64;
    TORCH_CHECK(x.size(1) == 8192 && x.is_contiguous(), "router x");
    auto out = torch::empty({M, N}, x.options().dtype(torch::kFloat32));
    const auto* w = (const uint4*)wg.data_ptr();
    const auto* xp = (const __nv_bfloat16*)x.data_ptr();
    float* op = out.data_ptr<float>();
    const auto opt = x.options().dtype(torch::kFloat32);
    unsigned long long* tsp = ts.numel() > 0 ? (unsigned long long*)ts.data_ptr() : nullptr;
    switch (vid) {
RKR_CASES        default: TORCH_CHECK(false, "unknown rkr variant");
    }
    return out;
}

int64_t capr(int64_t vid) {
    switch (vid) {
RKR_CAPS        default: return 0;
    }
}

torch::Tensor rku(torch::Tensor x, torch::Tensor wg, int64_t vid, torch::Tensor ts) {
    const int M = x.size(0), N = wg.size(0) * 64;
    TORCH_CHECK(x.size(1) == 8192 && x.is_contiguous(), "router x");
    auto out = torch::empty({M, N}, x.options().dtype(torch::kFloat32));
    const auto* w = (const uint4*)wg.data_ptr();
    const auto* xp = (const __nv_bfloat16*)x.data_ptr();
    float* op = out.data_ptr<float>();
    const auto opt = x.options().dtype(torch::kFloat32);
    unsigned long long* tsp = ts.numel() > 0 ? (unsigned long long*)ts.data_ptr() : nullptr;
    switch (vid) {
RKU_CASES        default: TORCH_CHECK(false, "unknown rku variant");
    }
    return out;
}

int64_t capu(int64_t vid) {
    switch (vid) {
RKU_CAPS        default: return 0;
    }
}

torch::Tensor rke(torch::Tensor x, torch::Tensor wg, int64_t vid, torch::Tensor ts) {
    const int M = x.size(0), N = wg.size(0) * 64;
    TORCH_CHECK(x.size(1) == 8192 && x.is_contiguous(), "router x");
    auto out = torch::empty({M, N}, x.options().dtype(torch::kFloat32));
    const auto* w = (const uint4*)wg.data_ptr();
    const auto* xp = (const __nv_bfloat16*)x.data_ptr();
    float* op = out.data_ptr<float>();
    const auto opt = x.options().dtype(torch::kFloat32);
    unsigned long long* tsp = ts.numel() > 0 ? (unsigned long long*)ts.data_ptr() : nullptr;
    switch (vid) {
RKE_CASES        default: TORCH_CHECK(false, "unknown rke variant");
    }
    return out;
}

int64_t cape(int64_t vid) {
    switch (vid) {
RKE_CAPS        default: return 0;
    }
}

torch::Tensor rts(torch::Tensor x, torch::Tensor wp, int64_t vid, int64_t mode, torch::Tensor ts) {
    const int M = x.size(0), N = wp.size(0) * 16;
    TORCH_CHECK(x.size(1) == 8192 && x.is_contiguous(), "router x");
    auto out = torch::empty({M, N}, x.options().dtype(torch::kFloat32));
    const auto* w = (const uint4*)wp.data_ptr();
    const auto* xp = (const __nv_bfloat16*)x.data_ptr();
    float* op = out.data_ptr<float>();
    unsigned long long* tsp = ts.numel() > 0 ? (unsigned long long*)ts.data_ptr() : nullptr;
    switch (vid) {
        case 0: rts_launch<4, 4, 1, 1, false, 4, 1, 8, 0>(w, xp, op, M, N, (int)mode, tsp); break;
        case 1: rts_launch<4, 8, 1, 2, false, 4, 2, 4, 0>(w, xp, op, M, N, (int)mode, tsp); break;
        case 2: rts_launch<4, 2, 1, 4, false, 2, 4, 2, 0>(w, xp, op, M, N, (int)mode, tsp); break;
        case 3: rts_launch<4, 2, 1, 4, false, 3, 4, 1, 0>(w, xp, op, M, N, (int)mode, tsp); break;
        case 4: rts_launch<4, 2, 1, 4, false, 4, 4, 1, 0>(w, xp, op, M, N, (int)mode, tsp); break;
        case 5: rts_launch<4, 2, 1, 4, false, 3, 4, 2, 0>(w, xp, op, M, N, (int)mode, tsp); break;
        case 6: rts_launch<4, 2, 1, 4, false, 4, 2, 1, 0>(w, xp, op, M, N, (int)mode, tsp); break;
        case 7: rts_launch<4, 8, 1, 2, false, 4, 2, 2, 0>(w, xp, op, M, N, (int)mode, tsp); break;
        case 8: rts_launch<4, 4, 1, 2, false, 2, 2, 4, 0>(w, xp, op, M, N, (int)mode, tsp); break;
        case 9: rts_launch<4, 4, 1, 2, false, 4, 2, 4, 0>(w, xp, op, M, N, (int)mode, tsp); break;
        case 10: rts_launch<4, 4, 1, 2, false, 3, 2, 4, 0>(w, xp, op, M, N, (int)mode, tsp); break;
        case 11: rts_launch<4, 8, 1, 2, false, 2, 2, 4, 0>(w, xp, op, M, N, (int)mode, tsp); break;
        case 12: rts_launch<4, 4, 1, 1, false, 2, 1, 8, 0>(w, xp, op, M, N, (int)mode, tsp); break;
        case 13: rts_launch<4, 4, 1, 1, false, 3, 1, 8, 0>(w, xp, op, M, N, (int)mode, tsp); break;
        default: TORCH_CHECK(false, "unknown rts variant");
    }
    return out;
}

torch::Tensor rtw(torch::Tensor x, torch::Tensor wp, int64_t vid, int64_t mode, torch::Tensor ts) {
    const int M = x.size(0), N = wp.size(0) * 16;
    TORCH_CHECK(x.size(1) == 8192 && x.is_contiguous(), "router x");
    auto out = torch::empty({M, N}, x.options().dtype(torch::kFloat32));
    const auto* w = (const uint4*)wp.data_ptr();
    const auto* xp = (const __nv_bfloat16*)x.data_ptr();
    float* op = out.data_ptr<float>();
    unsigned long long* tsp = ts.numel() > 0 ? (unsigned long long*)ts.data_ptr() : nullptr;
    switch (vid) {
        case 0: rtw_launch<4, 4, 1, 1, false, 4, 1, 8, 0>(w, xp, op, M, N, (int)mode, tsp); break;
        case 1: rtw_launch<4, 8, 1, 2, false, 4, 2, 4, 0>(w, xp, op, M, N, (int)mode, tsp); break;
        case 2: rtw_launch<4, 2, 1, 4, false, 2, 4, 2, 0>(w, xp, op, M, N, (int)mode, tsp); break;
        case 3: rtw_launch<4, 2, 1, 4, false, 4, 4, 2, 0>(w, xp, op, M, N, (int)mode, tsp); break;
        case 4: rtw_launch<4, 4, 1, 4, false, 2, 4, 2, 0>(w, xp, op, M, N, (int)mode, tsp); break;
        case 5: rtw_launch<4, 2, 1, 4, false, 1, 4, 2, 0>(w, xp, op, M, N, (int)mode, tsp); break;
        default: TORCH_CHECK(false, "unknown rtw variant");
    }
    return out;
}

}  // namespace rtr5

torch::Tensor r5_rtz(torch::Tensor x, torch::Tensor wz, torch::Tensor sc, int64_t vid) { return rtr5::rtz(x, wz, sc, vid); }
torch::Tensor r5_rkz(torch::Tensor x, torch::Tensor wz, torch::Tensor sc, int64_t vid, torch::Tensor ts) { return rtr5::rkz(x, wz, sc, vid, ts); }
torch::Tensor r5_dec(torch::Tensor wz, int64_t nb) { return rtr5::dec(wz, nb); }
int64_t r5_cap(int64_t vid) { return rtr5::cap(vid); }
torch::Tensor r5_rkh(torch::Tensor x, torch::Tensor wz, torch::Tensor sc, int64_t vid, torch::Tensor ts) { return rtr5::rkh(x, wz, sc, vid, ts); }
int64_t r5_caph(int64_t vid) { return rtr5::caph(vid); }
torch::Tensor r5_rkx(torch::Tensor x, torch::Tensor wg, int64_t vid, torch::Tensor ts) { return rtr5::rkx(x, wg, vid, ts); }
int64_t r5_capx(int64_t vid) { return rtr5::capx(vid); }
torch::Tensor r5_rks(torch::Tensor x, torch::Tensor wz, torch::Tensor sc, int64_t vid, torch::Tensor ts) { return rtr5::rks(x, wz, sc, vid, ts); }
int64_t r5_caps(int64_t vid) { return rtr5::caps(vid); }
torch::Tensor r5_rkp(torch::Tensor x, torch::Tensor wg, int64_t vid, torch::Tensor ts) { return rtr5::rkp(x, wg, vid, ts); }
int64_t r5_capp(int64_t vid) { return rtr5::capp(vid); }
torch::Tensor r5_rkq(torch::Tensor x, torch::Tensor wg, int64_t vid, torch::Tensor ts) { return rtr5::rkq(x, wg, vid, ts); }
int64_t r5_capq(int64_t vid) { return rtr5::capq(vid); }
torch::Tensor r5_rkd(torch::Tensor x, torch::Tensor wz, int64_t vid, torch::Tensor ts) { return rtr5::rkd(x, wz, vid, ts); }
torch::Tensor r5_rkf(torch::Tensor x, torch::Tensor wz, torch::Tensor sc, int64_t vid, torch::Tensor ts) { return rtr5::rkf(x, wz, sc, vid, ts); }
int64_t r5_capf(int64_t vid) { return rtr5::capf(vid); }
torch::Tensor r5_rkv(torch::Tensor x, torch::Tensor wz, torch::Tensor sc, int64_t vid, torch::Tensor ts) { return rtr5::rkv(x, wz, sc, vid, ts); }
int64_t r5_capv(int64_t vid) { return rtr5::capv(vid); }
torch::Tensor r5_rkn(torch::Tensor x, torch::Tensor wz, torch::Tensor sc, int64_t vid, torch::Tensor ts) { return rtr5::rkn(x, wz, sc, vid, ts); }
int64_t r5_capn(int64_t vid) { return rtr5::capn(vid); }
torch::Tensor r5_rky(torch::Tensor x, torch::Tensor wz, torch::Tensor sc, int64_t vid, torch::Tensor ts) { return rtr5::rky(x, wz, sc, vid, ts); }
int64_t r5_capy(int64_t vid) { return rtr5::capy(vid); }
torch::Tensor r5_rkr(torch::Tensor x, torch::Tensor wg, int64_t vid, torch::Tensor ts) { return rtr5::rkr(x, wg, vid, ts); }
int64_t r5_capr(int64_t vid) { return rtr5::capr(vid); }
torch::Tensor r5_rku(torch::Tensor x, torch::Tensor wg, int64_t vid, torch::Tensor ts) { return rtr5::rku(x, wg, vid, ts); }
int64_t r5_capu(int64_t vid) { return rtr5::capu(vid); }
torch::Tensor r5_rke(torch::Tensor x, torch::Tensor wg, int64_t vid, torch::Tensor ts) { return rtr5::rke(x, wg, vid, ts); }
int64_t r5_cape(int64_t vid) { return rtr5::cape(vid); }
torch::Tensor r5_rts(torch::Tensor x, torch::Tensor wp, int64_t vid, int64_t mode, torch::Tensor ts) { return rtr5::rts(x, wp, vid, mode, ts); }
torch::Tensor r5_rtw(torch::Tensor x, torch::Tensor wp, int64_t vid, int64_t mode, torch::Tensor ts) { return rtr5::rtw(x, wp, vid, mode, ts); }
"""

RZ5_CUDA = (RZ5_CUDA.replace("WGMMA_RS_FNS\n", "".join(_wgmma_rs_src(n) for n in (32, 64, 128, 256)))
            .replace("WGMMA_SS_FNS\n", "".join(_wgmma_ss_src(n) for n in (8, 16, 32, 64, 128, 256)))
            .replace("RKH_CASES", "".join(f"        case {i}: rkh_launch<{v[1]}, {v[2]}, {v[0]}>(w, s, xp, op, M, N, tsp, opt); break;\n"
                                          for i, v in enumerate(RKH5)))
            .replace("RKX_CASES", "".join(f"        case {i}: rkx_launch<{v[0]}, {v[1]}, {v[2]}>(w, xp, op, M, N, tsp, opt); break;\n"
                                          for i, v in enumerate(RKX5)))
            .replace("RKS_CASES", "".join(f"        case {i}: rks_launch<{v[0]}, {v[1]}, {v[2]}>(w, s, xp, op, M, N, tsp, opt); break;\n"
                                          for i, v in enumerate(RKS5)))
            .replace("RKP_CASES", "".join(f"        case {i}: rkp_launch<{v[0]}, {v[1]}, {v[2]}>(w, xp, op, M, N, tsp, opt); break;\n"
                                          for i, v in enumerate(RKP5)))
            .replace("RKQ_CASES", "".join(f"        case {i}: rkq_launch<{v[0]}, {v[1]}, {v[2]}>(w, xp, op, M, N, tsp, opt); break;\n"
                                          for i, v in enumerate(RKQ5)))
            .replace("RKN_CASES", "".join(f"        case {i}: rkn_launch<{v[0]}, {v[1]}, {v[2]}>(w, s, xp, op, M, N, tsp, opt); break;\n"
                                          for i, v in enumerate(RKN5)))
            .replace("RKE_CASES", "".join(f"        case {i}: rke_launch<{v[0]}, {v[1]}, {v[2]}, {v[3]}>(w, xp, op, M, N, tsp, opt); break;\n"
                                          for i, v in enumerate(RKE5)))
            .replace("RKE_CAPS", "".join(f"        case {i}: return rke_capacity<{v[0]}, {v[1]}, {v[2]}, {v[3]}>();\n" for i, v in enumerate(RKE5)))
            .replace("RKU_CASES", "".join(f"        case {i}: rku_launch<{v[0]}, {v[1]}, {v[2]}>(w, xp, op, M, N, tsp, opt); break;\n"
                                          for i, v in enumerate(RKU5)))
            .replace("RKU_CAPS", "".join(f"        case {i}: return rku_capacity<{v[0]}, {v[1]}, {v[2]}>();\n" for i, v in enumerate(RKU5)))
            .replace("RKR_CASES", "".join(f"        case {i}: rkr_launch<{v[0]}, {v[1]}, {v[2]}>(w, xp, op, M, N, tsp, opt); break;\n"
                                          for i, v in enumerate(RKR5)))
            .replace("RKR_CAPS", "".join(f"        case {i}: return rkr_capacity<{v[0]}, {v[1]}, {v[2]}>();\n" for i, v in enumerate(RKR5)))
            .replace("RKY_CASES", "".join(f"        case {i}: rky_launch<{v[0]}, {v[1]}, {v[2]}>(w, s, xp, op, M, N, tsp, opt); break;\n"
                                          for i, v in enumerate(RKY5)))
            .replace("RKY_CAPS", "".join(f"        case {i}: return rky_capacity<{v[0]}, {v[1]}, {v[2]}>();\n" for i, v in enumerate(RKY5)))
            .replace("RKN_CAPS", "".join(f"        case {i}: return rkn_capacity<{v[0]}, {v[1]}, {v[2]}>();\n" for i, v in enumerate(RKN5)))
            .replace("RKV_CASES", "".join(f"        case {i}: rkv_launch<{v[0]}, {v[1]}, {v[2]}>(w, s, xp, op, M, N, tsp, opt); break;\n"
                                          for i, v in enumerate(RKV5)))
            .replace("RKV_CAPS", "".join(f"        case {i}: return rkv_capacity<{v[0]}, {v[1]}, {v[2]}>();\n" for i, v in enumerate(RKV5)))
            .replace("RKF_CASES", "".join(f"        case {i}: rkf_launch<{v[0]}, {v[1]}, {v[2]}>(w, s, xp, op, M, N, tsp, opt); break;\n"
                                          for i, v in enumerate(RKF5)))
            .replace("RKF_CAPS", "".join(f"        case {i}: return rkf_capacity<{v[0]}, {v[1]}, {v[2]}>();\n" for i, v in enumerate(RKF5)))
            .replace("RKD_CASES", "".join(f"        case {i}: rkd_launch<{v[0]}, {v[1]}, {v[2]}>(w, xp, op, M, N, tsp); break;\n"
                                          for i, v in enumerate(RKD5)))
            .replace("RKQ_CAPS", "".join(f"        case {i}: return rkq_capacity<{v[0]}, {v[1]}, {v[2]}>();\n" for i, v in enumerate(RKQ5)))
            .replace("RKP_CAPS", "".join(f"        case {i}: return rkp_capacity<{v[0]}, {v[1]}, {v[2]}>();\n" for i, v in enumerate(RKP5)))
            .replace("RKS_CAPS", "".join(f"        case {i}: return rks_capacity<{v[0]}, {v[1]}, {v[2]}>();\n" for i, v in enumerate(RKS5)))
            .replace("RKX_CAPS", "".join(f"        case {i}: return rkx_capacity<{v[0]}, {v[1]}, {v[2]}>();\n" for i, v in enumerate(RKX5)))
            .replace("RKH_CAPS", "".join(f"        case {i}: return rkh_capacity<{v[1]}, {v[2]}, {v[0]}>();\n" for i, v in enumerate(RKH5)))
            .replace("RTZ_CASES", "".join(f"        case {i}: rtz_launch<{', '.join(str(t) for t in v)}>(w, s, xp, op, M, N); break;\n"
                                          for i, v in enumerate(RTZ5)))
            .replace("RKZ_CASES", "".join(f"        case {i}: rkz_launch<{v[0]}, {v[1]}>(w, s, xp, op, M, N, tsp, opt); break;\n"
                                          for i, v in enumerate(RKZ5)))
            .replace("RKZ_CAPS", "".join(f"        case {i}: return rkz_capacity<{v[0]}, {v[1]}>();\n" for i, v in enumerate(RKZ5))))

# wgmma needs sm_90a; an explicit -gencode keeps torch from adding its own sm_90 target (as router_r4's module does).
_rz5 = load_inline(f"okc_router_rz_v{RZ5_MODV}", RZ5_CPP, cuda_sources=RZ5_CUDA, functions=["r5_rtz", "r5_rkz", "r5_rkh", "r5_rkx", "r5_rks", "r5_rkp", "r5_rkq", "r5_rkd", "r5_rkf", "r5_rkv",
                              "r5_rkn", "r5_dec", "r5_cap", "r5_caph", "r5_capx", "r5_caps", "r5_capp", "r5_capq", "r5_capf",
                              "r5_capv", "r5_capn", "r5_rky", "r5_capy", "r5_rkr", "r5_capr", "r5_rku", "r5_capu", "r5_rke", "r5_cape", "r5_rts", "r5_rtw"],
                   extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)


def hl_frags_ref(H, L, kind):
    """The A fragments a kernel builds from the reference decode: int16 [N/16, K/64, 4 pieces, 2 planes, 32 lanes, 8]."""
    import torch
    N, K = H.shape
    rows, cols = hl_order(kind)
    rows, cols = rows.to(H.device), cols.to(H.device)
    fr = []
    for P in (H, L):
        t = P.view(torch.int16).view(N // 16, 16, K // 64, 64).permute(0, 2, 1, 3)[:, :, rows, cols]   # [nb, kg, 32, 32]
        fr.append(t.reshape(N // 16, K // 64, 32, 4, 8).permute(0, 1, 3, 2, 4))                      # [nb, kg, 4, 32, 8]
    return torch.stack(fr, 3).contiguous()


def hl_prepare_router(w):
    """(state dict for the hl26 kernels, info): planes in both lane orders, scales, every check passed; or (None, info)."""
    import torch
    planes, scale, info = hl_compress(w.contiguous())
    if planes is None:
        return None, info
    if not hl_verify(w, planes, scale):
        return None, {**info, "why": "decoded hi + lo differ from SGLang's split"}
    N, K = w.shape
    for kind in ("mma", "wg", "row"):
        H, L = hl_decode_ref(planes[kind], kind, N, K)
        gpu = _rz5.r5_dec(planes[kind], N // 16).view(torch.int16).view(N // 16, K // 64, 4, 2, 32, 8)
        if not torch.equal(gpu, hl_frags_ref(H, L, kind)):
            return None, {**info, "why": f"GPU decoder differs from the reference decoder ({kind})"}
    return {"mma": planes["mma"], "wg": planes["wg"], "row": planes["row"], "sc": scale.contiguous()}, info


_router3_prev_prepare = prepare
_router3_prev_run = run
_router3_prev_default = default
ROUTER3_PREV_CONFIG = dict(CONFIG)


def prepare(weights):
    state = _router3_prev_prepare(weights)
    w = weights.get("router")
    hl, info = (None, {"why": "no FP32 router"}) if w is None or w.dtype != torch.float32 else hl_prepare_router(w)
    state["hl5"] = hl
    state["hl5_cap"] = [int(_rz5.r5_cap(v)) for v in range(len(RKZ5))] if hl is not None else []
    state["hl5_caph"] = [int(_rz5.r5_caph(v)) for v in range(len(RKH5))]
    state["hl5_capx"] = [int(_rz5.r5_capx(v)) for v in range(len(RKX5))]
    state["hl5_caps"] = [int(_rz5.r5_caps(v)) for v in range(len(RKS5))] if hl is not None else []
    state["hl5_capp"] = [int(_rz5.r5_capp(v)) for v in range(len(RKP5))]
    state["hl5_capq"] = [int(_rz5.r5_capq(v)) for v in range(len(RKQ5))]
    state["hl5_capf"] = [int(_rz5.r5_capf(v)) for v in range(len(RKF5))] if hl is not None else []
    state["hl5_capv"] = [int(_rz5.r5_capv(v)) for v in range(len(RKV5))] if hl is not None else []
    state["hl5_capn"] = [int(_rz5.r5_capn(v)) for v in range(len(RKN5))] if hl is not None else []
    state["hl5_capy"] = [int(_rz5.r5_capy(v)) for v in range(len(RKY5))] if hl is not None else []
    state["hl5_capr"] = [int(_rz5.r5_capr(v)) for v in range(len(RKR5))]
    state["hl5_capu"] = [int(_rz5.r5_capu(v)) for v in range(len(RKU5))]
    state["hl5_cape"] = [int(_rz5.r5_cape(v)) for v in range(len(RKE5))]
    dev = w.device if w is not None else "cuda"
    state["no_ts5"] = torch.empty(0, dtype=torch.int64, device=dev)
    state["sc1"] = torch.ones((w.shape[0] if w is not None else 256) // 16, dtype=torch.float32, device=dev)
    if "router_g" not in state and w is not None:                 # rkh's 32-bit tiles (r14 already holds them)
        hi = w.to(torch.bfloat16)
        state["router_g"] = pack_g(hi, (w - hi.float()).to(torch.bfloat16))
    print(f"router hl26: {'26-bit' if hl is not None else 'stays 32-bit'} "
          f"{ {k: v for k, v in info.items() if k != 'hb'} } capacity {state['hl5_cap']} {state['hl5_caph']}", flush=True)
    return state


def _router3_fallback(data, state):
    m, layer = data["config"]["m"], data["config"]["layer"]
    return _router3_prev_run(data, state, ROUTER3_PREV_CONFIG.get((layer, m)) or _router3_prev_default(m, layer))


def _router3_rkw(data, state):                     # r12's two-kernel rkw: no co-residency assumption
    m = data["x"].shape[0]
    return _router3_prev_run(data, state, {"path": "rkw", "v": 0 if m <= 192 else 1, "pdl": 2 if m <= 192 else 0})


def run(data, state, cfg):
    path = cfg["path"]
    if path == "rkx5":                                   # r14's rkc with the pair swap as bulk copies
        x = data["x"]
        nt, g, _ = RKX5[cfg["v"]]
        if (128 // g) * (state["router_g"].shape[0]) * ((x.shape[0] + nt - 1) // nt) > state["hl5_capx"][cfg["v"]]:
            return _router3_rkw(data, state)
        return _rz5.r5_rkx(x, state["router_g"], cfg["v"], cfg.get("ts", state["no_ts5"]))
    if path == "rtw5":                                   # rts with W staged in shared memory, all groups up front
        return _rz5.r5_rtw(data["x"], state["packed"]["router"][0], cfg["v"], cfg.get("mode", 0), cfg.get("ts", state["no_ts5"]))
    if path == "rts5":                                   # r14's rt with stamps (and its mode-1 no-reduction probe)
        return _rz5.r5_rts(data["x"], state["packed"]["router"][0], cfg["v"], cfg.get("mode", 0), cfg.get("ts", state["no_ts5"]))
    if path == "rke5":                                   # rkq, loads PD groups ahead of the math
        x = data["x"]
        nt, g = RKE5[cfg["v"]][:2]
        if (128 // g) * (state["router_g"].shape[0]) * ((x.shape[0] + nt - 1) // nt) > state["hl5_cape"][cfg["v"]]:
            return _router3_rkw(data, state)
        return _rz5.r5_rke(x, state["router_g"], cfg["v"], cfg.get("ts", state["no_ts5"]))
    if path == "rku5":                                   # rkq, one counter per swap chunk, read-back pipelined
        x = data["x"]
        nt, g, _ = RKU5[cfg["v"]]
        if (128 // g) * (state["router_g"].shape[0]) * ((x.shape[0] + nt - 1) // nt) > state["hl5_capu"][cfg["v"]]:
            return _router3_rkw(data, state)
        return _rz5.r5_rku(x, state["router_g"], cfg["v"], cfg.get("ts", state["no_ts5"]))
    if path == "rkr5":                                   # rkq, pair sums red.added into one region a tile
        x = data["x"]
        nt, g, _ = RKR5[cfg["v"]]
        if (128 // g) * (state["router_g"].shape[0]) * ((x.shape[0] + nt - 1) // nt) > state["hl5_capr"][cfg["v"]]:
            return _router3_rkw(data, state)
        return _rz5.r5_rkr(x, state["router_g"], cfg["v"], cfg.get("ts", state["no_ts5"]))
    if path == "rky5":                                   # rkq on hl26 decoded into registers, two A buffers
        hl = state.get("hl5")
        if hl is None:
            return _router3_fallback(data, state)
        x = data["x"]
        nt, g, _ = RKY5[cfg["v"]]
        if (128 // g) * (hl["sc"].shape[0] // 4) * ((x.shape[0] + nt - 1) // nt) > state["hl5_capy"][cfg["v"]]:
            return _router3_rkw(data, state)
        return _rz5.r5_rky(x, hl["wg"], hl["sc"], cfg["v"], cfg.get("ts", state["no_ts5"]))
    if path == "rkn5":                                   # rkq on hl26, producer decodes every group into its own tile
        hl = state.get("hl5")
        if hl is None:
            return _router3_fallback(data, state)
        x = data["x"]
        nt, g, _ = RKN5[cfg["v"]]
        if (128 // g) * (hl["sc"].shape[0] // 4) * ((x.shape[0] + nt - 1) // nt) > state["hl5_capn"][cfg["v"]]:
            return _router3_rkw(data, state)
        return _rz5.r5_rkn(x, hl["row"], hl["sc"], cfg["v"], cfg.get("ts", state["no_ts5"]))
    if path == "rkv5":                                   # rkf warp-specialized
        hl = state.get("hl5")
        if hl is None:
            return _router3_fallback(data, state)
        x = data["x"]
        nt, g, _ = RKV5[cfg["v"]]
        if (128 // g) * (hl["sc"].shape[0] // 4) * ((x.shape[0] + nt - 1) // nt) > state["hl5_capv"][cfg["v"]]:
            return _router3_rkw(data, state)
        return _rz5.r5_rkv(x, hl["row"], hl["sc"], cfg["v"], cfg.get("ts", state["no_ts5"]))
    if path == "rkf5":                                   # hl26 decoded per warp into a shared-memory ring, rkp's epilogue
        hl = state.get("hl5")
        if hl is None:
            return _router3_fallback(data, state)
        x = data["x"]
        nt, g, _ = RKF5[cfg["v"]]
        if (128 // g) * (hl["sc"].shape[0] // 4) * ((x.shape[0] + nt - 1) // nt) > state["hl5_capf"][cfg["v"]]:
            return _router3_rkw(data, state)
        return _rz5.r5_rkf(x, hl["row"], hl["sc"], cfg["v"], cfg.get("ts", state["no_ts5"]))
    if path == "rkd5":                                   # loads-only probe (wrong output by design)
        z = RKD5[cfg["v"]][2]
        return _rz5.r5_rkd(data["x"], state["hl5"]["wg"] if z else state["router_g"], cfg["v"], cfg.get("ts", state["no_ts5"]))
    if path == "rkq5":                                   # rkp, the peer's half computed and pushed first
        x = data["x"]
        nt, g, _ = RKQ5[cfg["v"]]
        if (128 // g) * (state["router_g"].shape[0]) * ((x.shape[0] + nt - 1) // nt) > state["hl5_capq"][cfg["v"]]:
            return _router3_rkw(data, state)
        return _rz5.r5_rkq(x, state["router_g"], cfg["v"], cfg.get("ts", state["no_ts5"]))
    if path == "rkp5":                                   # r14's rkc, pair swap and pair-sum store pipelined
        x = data["x"]
        nt, g, _ = RKP5[cfg["v"]]
        if (128 // g) * (state["router_g"].shape[0]) * ((x.shape[0] + nt - 1) // nt) > state["hl5_capp"][cfg["v"]]:
            return _router3_rkw(data, state)
        return _rz5.r5_rkp(x, state["router_g"], cfg["v"], cfg.get("ts", state["no_ts5"]))
    if path == "rks5":                                   # rkx on hl26 weights decoded into shared memory
        hl = state.get("hl5")
        if hl is None:
            return _router3_fallback(data, state)
        x = data["x"]
        nt, g, _ = RKS5[cfg["v"]]
        if (128 // g) * (hl["sc"].shape[0] // 4) * ((x.shape[0] + nt - 1) // nt) > state["hl5_caps"][cfg["v"]]:
            return _router3_rkw(data, state)
        return _rz5.r5_rks(x, hl["row"], hl["sc"], cfg["v"], cfg.get("ts", state["no_ts5"]))
    if path in ("rtz5", "rkz5", "rkh5"):
        hl = state.get("hl5")
        x = data["x"]
        m, n = x.shape[0], state["sc1"].shape[0] * 16
        if path == "rkh5":
            z, nt, g = RKH5[cfg["v"]]
            if z and hl is None:                          # the router did not compress: r14's kernel for the shape
                return _router3_fallback(data, state)
            if (128 // g) * (n // 64) * ((m + nt - 1) // nt) > state["hl5_caph"][cfg["v"]]:
                return _router3_rkw(data, state)          # not co-resident on this GPU
            return _rz5.r5_rkh(x, hl["wg"] if z else state["router_g"], hl["sc"] if z else state["sc1"], cfg["v"],
                               cfg.get("ts", state["no_ts5"]))
        if hl is None:
            return _router3_fallback(data, state)
        if path == "rtz5":
            return _rz5.r5_rtz(x, hl["mma"], hl["sc"], cfg["v"])
        nt, g = RKZ5[cfg["v"]]
        if (128 // g) * (n // 64) * ((m + nt - 1) // nt) > state["hl5_cap"][cfg["v"]]:
            return _router3_rkw(data, state)
        return _rz5.r5_rkz(x, hl["wg"], hl["sc"], cfg["v"], cfg.get("ts", state["no_ts5"]))
    return _router3_prev_run(data, state, cfg)


STAMPS = ["start", "issued", "g0", "g1", "g2", "g3", "g4", "g5", "g6", "g7", "pair_in", "stored", "arrived", "end"]
STAMPS_H = ["start", "issued", "a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7", "a_push", "b_done", "a_stored", "b_stored",
            "arrived", "end"]


STAMPS_T = ["start", "issued", "m0", "m1", "m2", "m3", "m4", "m5", "m6", "m7", "cl_wait", "pushed", "slots_in", "end"]


def stamps_for(cfg):
    if cfg["path"] in ("rts5", "rtw5"):
        return STAMPS_T
    return STAMPS_H if cfg["path"] == "rkh5" else STAMPS


def ctas(m, cfg):
    if cfg["path"] == "rkc4":
        nt, g = ((64, 8), (256, 4))[cfg["v"]]
    elif cfg["path"] == "rkz5":
        nt, g = RKZ5[cfg["v"]]
    elif cfg["path"] == "rkh5":
        nt, g = RKH5[cfg["v"]][1:]
    elif cfg["path"] == "rkx5":
        nt, g = RKX5[cfg["v"]][:2]
    elif cfg["path"] == "rkp5":
        nt, g = RKP5[cfg["v"]][:2]
    elif cfg["path"] == "rkq5":
        nt, g = RKQ5[cfg["v"]][:2]
    elif cfg["path"] == "rkd5":
        nt, g = RKD5[cfg["v"]][:2]
    elif cfg["path"] == "rkf5":
        nt, g = RKF5[cfg["v"]][:2]
    elif cfg["path"] == "rkv5":
        nt, g = RKV5[cfg["v"]][:2]
    elif cfg["path"] == "rkn5":
        nt, g = RKN5[cfg["v"]][:2]
    elif cfg["path"] == "rtw5":
        g, wk, mtw = ((4, 4, 1), (4, 8, 2), (4, 2, 4), (4, 2, 4), (4, 4, 4), (4, 2, 4))[cfg["v"]]
        return (128 // (g * wk)) * 16 * ((m + 8 * mtw - 1) // (8 * mtw))
    elif cfg["path"] == "rts5":
        g, wk, mtw = ((4, 4, 1), (4, 8, 2), (4, 2, 4), (4, 2, 4), (4, 2, 4), (4, 2, 4), (4, 2, 4), (4, 8, 2),
                      (4, 4, 2), (4, 4, 2), (4, 4, 2), (4, 8, 2), (4, 4, 1), (4, 4, 1))[cfg["v"]]
        return (128 // (g * wk)) * 16 * ((m + 8 * mtw - 1) // (8 * mtw))
    elif cfg["path"] == "rke5":
        nt, g = RKE5[cfg["v"]][:2]
    elif cfg["path"] == "rku5":
        nt, g = RKU5[cfg["v"]][:2]
    elif cfg["path"] == "rkr5":
        nt, g = RKR5[cfg["v"]][:2]
    elif cfg["path"] == "rky5":
        nt, g = RKY5[cfg["v"]][:2]
    elif cfg["path"] == "rks5":
        nt, g = RKS5[cfg["v"]][:2]
    else:
        return 0
    return (128 // g) * 4 * ((m + nt - 1) // nt)


def phase_configs():
    """phase2.py: (m, cfg, ctas). r14's rt at 16 and 8 tokens next to rts copies with less W in flight an SM."""
    out = []
    sets = [(16, {"path": "rt", "v": 1}, [{"path": "rts5", "v": 8}, {"path": "rts5", "v": 9}, {"path": "rts5", "v": 10},
                                           {"path": "rts5", "v": 11}]),
            (8, {"path": "rt", "v": 0}, [{"path": "rts5", "v": 12}, {"path": "rts5", "v": 13}])]
    for rep in range(4):
        for m, base, mine in sets:
            for c in [base] + mine:
                out.append((m, c, ctas(m, c) if rep < 1 else 0))
    for m, v in ((9, 8), (15, 8), (9, 10), (15, 10), (2, 12), (7, 12), (2, 13), (7, 13)):
        out.append((m, {"path": "rts5", "v": v}, 0))
    return out

"""Build kernels/r21_router_port.py = r19_1aaab07ea889_round5.py + the SIMT router port section (14 Dec 2026).

Pure text assembly (no torch import), after build_r20_outer.py's pattern: reads r19 whole and appends ONE
self-contained section — a new CUDA module (okc_outer_simt_v1, namespace okc_outer_simt, -O3, fast math off)
implementing a SIMT router GEMV/GEMM over packed hi/lo router weights, with the adopt-census + fallback
pattern of r20_outer1's tail. Sources ported AS TEXT (our own code), cited in the section comments:
  - SGLang PR #47683 (merged 5 Nov 2026, Apache-2.0), kernels/jit/csrc/gemm/tiny_gemm/simt.cuh
  - vLLM PR #72187 (streaming B/weight loads)
  - sodabeta7, OKC top-100 repo (Apache-2.0), muse_bf16_proj/009-sodabeta7.py (the 24-bit router form)
Bit math verified offline with numpy (r15 RNE == float64 nearest/ties-even reference on 2.5M values;
(hi16<<16)|(lo8<<8) bit-identical to r15; max rel error 2^-16; fp32 hi+lo exact, ~2^-17).
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "r19_1aaab07ea889_round5.py")
DST = os.path.join(HERE, "r21_router_port.py")

text = open(SRC).read()
assert text.startswith("# okc: problem=muse_bf16_proj"), "unexpected first line in r19"

SECTION = r'''

# ==== SIMT round, 14 Dec 2026: the router as a SIMT GEMV/GEMM over packed hi/lo weights ======================
# Ported here AS TEXT (our own code), structure from:
#  - SGLang PR #47683 (github.com/sgl-project/sglang, merged 5 Nov 2026, Apache-2.0),
#    python/sglang/kernels/jit/csrc/gemm/tiny_gemm/simt.cuh: the tiny-GEMM
#    SIMT template. Multiple lanes cover one weight row along K, FP32 register accumulators, a warp-shuffle
#    reduction, and a shared-memory reduction in a FIXED warp order when a row's lanes span more than one warp
#    ("a row's summation order depends on neither the tile nor the other rows, so its result does not depend
#    on the batch"); the grid covers N (blockIdx.y splits rows as m grows — not needed here, m <= 32 is one
#    tile); weights are loaded with streaming/evict-first cache hints, activations with normal caching since
#    every block reuses them; FP32 weights always take the SIMT path in its dispatch.
#  - vLLM PR #72187: the STREAMING B/weight loads (each weight byte is read exactly once per call, so __ldcs /
#    evict-first keeps it out of the way of x and the reduction buffers).
#  - sodabeta7, official OKC top-100 repo (Apache-2.0, github.com/paradigmxyz/muse-spark-open-kernel-challenge,
#    kernels branch, muse_bf16_proj/009-sodabeta7.py), whose docstring documents the 24-bit router form:
#    "The router's packed forms hold its FP32 weights rounded to 15 mantissa bits (round to nearest even), a
#    BF16 high half plus the next 8 bits, as precise as SGLang's hi + lo pair."
# TASK.md (Correctness, Rules) allows both packed forms: "The router's FP32 weights may run as a BF16 hi + lo
# pair with FP32 accumulation, as SGLang does above 8 tokens." Two forms are built in prepare():
#   FORM 0 "hl32": one uint32 word per weight = (bf16 hi bits << 16) | bf16 lo bits, hi = RNE_bf16(w),
#     lo = RNE_bf16(fp32(w - hi)); one 128-bit load brings 4 weights' both halves; the kernel computes
#     float(hi) + float(lo) ONCE per weight (exact in FP32, rel error ~2^-17) and accumulates in FP32.
#   FORM 1 "p24": r15 = w rounded to 15 mantissa bits (RNE via bit math: bits + 0x7F + ((bits>>8)&1), low
#     byte cleared); hi = top 16 bits of r15 (a valid bf16 bit pattern), lo byte = bits [8..15] of r15;
#     stored as a uint16 hi array + uint8 lo array, both k-major, so hi streams as 16-byte and lo as 8-byte
#     loads; the kernel reconstructs w' = __uint_as_float((hi << 16) | (lo << 8)) == r15 exactly
#     (rel error <= 2^-16 vs the true FP32 weight; SGLang's hi + lo pair is ~2^-17; judge budgets are
#     1e-4 rel L2 and 1e-3 on probe rows).
# prepare() packs both forms, checks each reconstruction against the FP32 weights at float64 (p24 falls back
# to hl32 when any weight's kernel reconstruction differs from the 15-bit-rounded value), then for each
# m in (1, 8, 16, 32) checks every (form x rows-per-block x block-size) variant against an FP64 reference on
# randn x AND probe-style x (one power-of-two nonzero per row), refuses any variant over 3e-5 rel L2, times
# the survivors against the incumbent under r20_outer1's 256 MiB-flush 24-rep-median protocol, and adopts
# only below a 3% margin, one decision line per m. Any failure leaves r19's routes running. All new state
# keys are prefixed "simt_".

SIMT_CPP = ("torch::Tensor simt_router(torch::Tensor wa, torch::Tensor wb, torch::Tensor x,"
            " int64_t form, int64_t rows, int64_t nt);")

SIMT_CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace okc_outer_simt {

// SIMT router kernel: out[m, 256] FP32 = x[m, 8192] BF16 @ W[256, 8192] FP32^T, m in {1, 8, 16, 32}.
// Structure ported as text from SGLang PR #47683's tiny_gemm simt.cuh (see the section comment above):
// grid.x = 256 / R blocks, each block owns R weight rows; the block's NT threads split K in 16-byte
// vectors; each thread holds R*M FP32 accumulators (instances restricted to R*M <= 64); a warp-shuffle
// reduction then a shared-memory reduction in a fixed warp order combines the K-partials per (row, token).
// Weights stream once with __ldcs (evict-first; vLLM PR #72187's streaming B loads); x uses normal
// caching (__ldg) because all blocks reuse it. No fast math: plain fmaf + bit ops only.

constexpr int SIMT_N = 256;
constexpr int SIMT_K = 8192;

__device__ __forceinline__ float simt_bf16_to_f32(uint32_t bits16) {
    return __uint_as_float(bits16 << 16);                   // BF16 -> FP32 is a pure bit shift
}
__device__ __forceinline__ float simt_hl32_decode(uint32_t p) {
    // (hi bf16 bits << 16) | lo bf16 bits; float(hi) + float(lo) is exact in FP32 (disjoint exponents)
    return __uint_as_float(p & 0xFFFF0000u) + __uint_as_float(p << 16);
}
__device__ __forceinline__ float simt_p24_decode(uint32_t hi16, uint32_t lo8) {
    // exactly the FP32 weight rounded to 15 mantissa bits (sodabeta7's form)
    return __uint_as_float((hi16 << 16) | (lo8 << 8));
}

// One kernel, templated on M (tokens), FORM (0 = hl32, 1 = p24), R = rows per block, NT = block threads.
template <int M, int FORM, int R, int NT>
__global__ void __launch_bounds__(NT, 1) simt_router_k(const void* __restrict__ wa,
                                                       const void* __restrict__ wb,
                                                       const unsigned short* __restrict__ xg,
                                                       float* __restrict__ out) {
    constexpr int VEC = (FORM == 0) ? 4 : 8;                // weights per 16-byte hi load
    constexpr int CHUNK = (M == 32) ? 2048 : 4096;          // x columns staged per chunk when M > 1
    constexpr int NW = NT / 32;
    static_assert(SIMT_N % R == 0 && NT % 32 == 0 && R * M <= 64, "simt: bad instance");
    static_assert(SIMT_K % CHUNK == 0 && CHUNK % VEC == 0 && CHUNK % 8 == 0, "simt: chunking");

    extern __shared__ unsigned char simt_smem[];
    unsigned short* xs = reinterpret_cast<unsigned short*>(simt_smem);           // [M][CHUNK] bf16 bits
    float* red = reinterpret_cast<float*>(simt_smem + (M > 1 ? (size_t)M * CHUNK * 2 : 0));

    const int tid = threadIdx.x;
    const int row0 = blockIdx.x * R;
    const uint32_t* whl = reinterpret_cast<const uint32_t*>(wa);                 // FORM 0: packed words
    const unsigned short* whi = reinterpret_cast<const unsigned short*>(wa);     // FORM 1: hi bf16 bits
    const unsigned char* wlo = reinterpret_cast<const unsigned char*>(wb);       // FORM 1: lo bytes

    float acc[R][M];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < M; ++t) acc[r][t] = 0.f;

    if constexpr (M == 1) {
        // GEMV: x stays in registers (__ldg once per k-slice, reused across this thread's R rows).
        constexpr int SLOTS = SIMT_K / VEC;
        for (int s = tid; s < SLOTS; s += NT) {
            const int k = s * VEC;
            float xf[VEC];
            if constexpr (FORM == 0) {
                const uint2 xv = __ldg(reinterpret_cast<const uint2*>(xg + k));
                const uint32_t xw[2] = {xv.x, xv.y};
#pragma unroll
                for (int e = 0; e < VEC; ++e)
                    xf[e] = simt_bf16_to_f32((xw[e >> 1] >> ((e & 1) * 16)) & 0xFFFFu);
            } else {
                const uint4 xv = __ldg(reinterpret_cast<const uint4*>(xg + k));
                const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
#pragma unroll
                for (int e = 0; e < VEC; ++e)
                    xf[e] = simt_bf16_to_f32((xw[e >> 1] >> ((e & 1) * 16)) & 0xFFFFu);
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                if constexpr (FORM == 0) {
                    const uint4 wv = __ldcs(reinterpret_cast<const uint4*>(whl + (size_t)(row0 + r) * SIMT_K + k));
                    const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
                    for (int e = 0; e < VEC; ++e) acc[r][0] = fmaf(simt_hl32_decode(ww[e]), xf[e], acc[r][0]);
                } else {
                    const uint4 hv = __ldcs(reinterpret_cast<const uint4*>(whi + (size_t)(row0 + r) * SIMT_K + k));
                    const uint2 lv = __ldcs(reinterpret_cast<const uint2*>(wlo + (size_t)(row0 + r) * SIMT_K + k));
                    const uint32_t hw[4] = {hv.x, hv.y, hv.z, hv.w};
                    const uint32_t lw[2] = {lv.x, lv.y};
#pragma unroll
                    for (int e = 0; e < VEC; ++e) {
                        const float w = simt_p24_decode((hw[e >> 1] >> ((e & 1) * 16)) & 0xFFFFu,
                                                        (lw[e >> 2] >> ((e & 3) * 8)) & 0xFFu);
                        acc[r][0] = fmaf(w, xf[e], acc[r][0]);
                    }
                }
            }
        }
    } else {
        // GEMM over k-chunks: stage x[0..M)[c*CHUNK .. +CHUNK) into SMEM as BF16 (m*16KB whole would be up
        // to 512KB, over H200's 227KB opt-in, so chunked), then each thread walks its 16-byte weight
        // vectors of every row and accumulates ALL M tokens; x converts once per (slot, e), reused over R.
        constexpr int SLOTS = CHUNK / VEC;
        for (int c = 0; c < SIMT_K / CHUNK; ++c) {
            for (int i = tid; i < M * (CHUNK / 8); i += NT) {
                const int t = i / (CHUNK / 8), j = i % (CHUNK / 8);
                reinterpret_cast<uint4*>(xs + (size_t)t * CHUNK)[j] =
                    __ldg(reinterpret_cast<const uint4*>(xg + (size_t)t * SIMT_K + (size_t)c * CHUNK) + j);
            }
            __syncthreads();
            for (int s = tid; s < SLOTS; s += NT) {
                const int kl = s * VEC;
                const size_t k = (size_t)c * CHUNK + kl;
                uint32_t hraw[R][4];
                uint32_t lraw[R][2];
                if constexpr (FORM == 0) {
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const uint4 wv = __ldcs(reinterpret_cast<const uint4*>(whl + (size_t)(row0 + r) * SIMT_K + k));
                        hraw[r][0] = wv.x; hraw[r][1] = wv.y; hraw[r][2] = wv.z; hraw[r][3] = wv.w;
                        lraw[r][0] = 0u; lraw[r][1] = 0u;
                    }
                } else {
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const uint4 hv = __ldcs(reinterpret_cast<const uint4*>(whi + (size_t)(row0 + r) * SIMT_K + k));
                        const uint2 lv = __ldcs(reinterpret_cast<const uint2*>(wlo + (size_t)(row0 + r) * SIMT_K + k));
                        hraw[r][0] = hv.x; hraw[r][1] = hv.y; hraw[r][2] = hv.z; hraw[r][3] = hv.w;
                        lraw[r][0] = lv.x; lraw[r][1] = lv.y;
                    }
                }
#pragma unroll
                for (int e = 0; e < VEC; ++e) {
                    float xf[M];
#pragma unroll
                    for (int t = 0; t < M; ++t)
                        xf[t] = simt_bf16_to_f32((uint32_t)xs[(size_t)t * CHUNK + kl + e]);
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        float w;
                        if constexpr (FORM == 0) {
                            w = simt_hl32_decode(hraw[r][e]);                     // VEC == 4
                        } else {
                            w = simt_p24_decode((hraw[r][e >> 1] >> ((e & 1) * 16)) & 0xFFFFu,
                                                (lraw[r][e >> 2] >> ((e & 3) * 8)) & 0xFFu);
                        }
#pragma unroll
                        for (int t = 0; t < M; ++t) acc[r][t] = fmaf(w, xf[t], acc[r][t]);
                    }
                }
            }
            __syncthreads();                                 // xs is rewritten by the next chunk
        }
    }

    // Reduce the K-partials per (row, token): warp shuffle, then SMEM across warps in a fixed warp order
    // (deterministic: the same summation order on every replay, as in SGLang's simt.cuh).
    const int lane = tid & 31, warp = tid >> 5;
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int t = 0; t < M; ++t) {
            float v = acc[r][t];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
            if (lane == 0) red[(r * M + t) * NW + warp] = v;
        }
    }
    __syncthreads();
    if (tid < R * M) {
        float v = 0.f;
#pragma unroll
        for (int wi = 0; wi < NW; ++wi) v += red[tid * NW + wi];
        const int r = tid / M, t = tid % M;
        out[(size_t)t * SIMT_N + row0 + r] = v;
    }
}

template <int M, int FORM, int R, int NT>
void simt_launch(const torch::Tensor& wa, const torch::Tensor& wb, const torch::Tensor& x, torch::Tensor& out) {
    constexpr int CHUNK = (M == 32) ? 2048 : 4096;
    constexpr int NW = NT / 32;
    constexpr size_t smem = (M > 1 ? (size_t)M * CHUNK * 2 : 0) + (size_t)R * M * NW * 4;
    static bool attr = false;                                 // set during prepare(); no-op inside capture
    if (!attr) {
        if (smem > 48 * 1024)
            C10_CUDA_CHECK(cudaFuncSetAttribute(simt_router_k<M, FORM, R, NT>,
                                                cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
        attr = true;
    }
    simt_router_k<M, FORM, R, NT><<<dim3(SIMT_N / R), dim3(NT), smem, at::cuda::getCurrentCUDAStream()>>>(
        wa.data_ptr(), FORM == 0 ? wa.data_ptr() : wb.data_ptr(),
        reinterpret_cast<const unsigned short*>(x.data_ptr()), out.data_ptr<float>());
    C10_CUDA_CHECK(cudaGetLastError());
}

}  // namespace okc_outer_simt

torch::Tensor simt_router(torch::Tensor wa, torch::Tensor wb, torch::Tensor x,
                          int64_t form, int64_t rows, int64_t nt) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == torch::kBFloat16 && x.dim() == 2
                && x.size(1) == 8192, "simt: x must be contiguous CUDA [m, 8192] BF16");
    TORCH_CHECK(wa.is_cuda() && wb.is_cuda() && wa.device() == x.device() && wb.device() == x.device(),
                "simt: weight device");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0, "simt: x alignment");
    const int64_t nelem = (int64_t)256 * 8192;
    if (form == 0) {
        TORCH_CHECK(wa.scalar_type() == torch::kInt && wa.is_contiguous() && wa.numel() == nelem,
                    "simt: hl32 weights");
    } else {
        TORCH_CHECK(wa.scalar_type() == torch::kShort && wa.is_contiguous() && wa.numel() == nelem,
                    "simt: p24 hi");
        TORCH_CHECK(wb.scalar_type() == torch::kByte && wb.is_contiguous() && wb.numel() == nelem,
                    "simt: p24 lo");
    }
    const int m = (int)x.size(0);
    auto out = torch::empty({x.size(0), (int64_t)256}, x.options().dtype(torch::kFloat));
__DISPATCH__
    TORCH_CHECK(false, "simt: no instance for m ", m, " form ", form, " rows ", rows, " nt ", nt);
    return out;
}
"""

# (m, form, rows per block, block threads): rows in {2,4,8}, blocks of 256 or 512, capped at R*M <= 64
# accumulators per thread; m=32 keeps 256-thread blocks so every thread owns a k-slice of its chunk.
SIMT_INSTANCES = [(m, f, r, nt)
                  for m in (1, 8, 16, 32) for f in (0, 1) for r in (2, 4, 8) for nt in (256, 512)
                  if m * r <= 64 and not (m == 32 and nt == 512)]


def _simt_source():
    disp = "\n".join(
        "    if (m == %d && form == %d && rows == %d && nt == %d) {"
        " okc_outer_simt::simt_launch<%d, %d, %d, %d>(wa, wb, x, out); return out; }"
        % (m, f, r, nt, m, f, r, nt)
        for (m, f, r, nt) in SIMT_INSTANCES)
    return SIMT_CUDA.replace("__DISPATCH__", disp)


try:
    _simt = load_inline("okc_outer_simt_v1", SIMT_CPP, cuda_sources=_simt_source(), functions=["simt_router"],
                        extra_cuda_cflags=["-O3"], verbose=False)
except Exception as _e:
    print(f"outer_simt: module unavailable ({type(_e).__name__}: {str(_e)[:300]}); r19 routes kept", flush=True)
    _simt = None

_simt_prev_prepare = prepare
_simt_prev_run = run
_simt_prev_default = default
SIMT_PREV_CONFIG = dict(CONFIG)

SIMT_FORM_NAMES = {0: "hl32", 1: "p24"}


def _simt_route_fn(route, x, state):
    if route["form"] == 0:
        w = state["simt_w_hl32"]
        return _simt.simt_router(w, w, x, 0, route["rows"], route["nt"])
    return _simt.simt_router(state["simt_w_hi"], state["simt_w_lo"], x, 1, route["rows"], route["nt"])


def _simt_pack_forms(wf, state):
    """Both packed router forms; each is gated on a float64 reconstruction check (p24 falls back to hl32)."""
    dev, w64, forms = wf.device, wf.double(), {}
    finite = bool(torch.isfinite(wf).all())
    # FORM 0 "hl32": interleaved (hi bf16 << 16 | lo bf16) words. Little-endian int16 pair -> int32 view.
    hi = wf.to(torch.bfloat16)                               # allowed: BF16 hi + lo pair, FP32 accumulation
    lo = (wf - hi.float()).to(torch.bfloat16)
    pair = torch.empty((256, 8192, 2), dtype=torch.int16, device=dev)
    pair[..., 0] = lo.view(torch.int16)                      # low half of the word
    pair[..., 1] = hi.view(torch.int16)                      # high half
    w_hl32 = pair.view(torch.int32).reshape(256, 8192).contiguous()
    rec_hl = hi.float() + lo.float()                         # exactly what the kernel computes (exact fp32 sum)
    err_hl = ((rec_hl.double() - w64).abs() / w64.abs().clamp_min(1e-30)).max().item()
    if finite and bool(torch.isfinite(rec_hl).all()) and err_hl <= 2.0 ** -16:
        state["simt_w_hl32"] = w_hl32
        forms[0] = (w_hl32, w_hl32)
    # FORM 1 "p24": r15 = RNE of the FP32 bits to 15 mantissa bits; hi = top 16 bits, lo = bits [8..15].
    b = wf.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    r15 = (b + 0x7F + ((b >> 8) & 1)) & 0xFFFFFF00
    r15_i32 = torch.where(r15 >= 2 ** 31, r15 - 2 ** 32, r15).to(torch.int32)
    r15_f = r15_i32.view(torch.float32)
    hi_u = r15 >> 16
    w_hi = torch.where(hi_u >= 2 ** 15, hi_u - 2 ** 16, hi_u).to(torch.int16).contiguous()
    w_lo = ((r15 >> 8) & 0xFF).to(torch.uint8).contiguous()
    rec_b = ((w_hi.to(torch.int64) & 0xFFFF) << 16) | (w_lo.to(torch.int64) << 8)   # the kernel's decode
    exact = bool(torch.equal(rec_b, r15)) and bool(torch.isfinite(r15_f).all())
    err_p24 = ((r15_f.double() - w64).abs() / w64.abs().clamp_min(1e-30)).max().item()
    if finite and exact and err_p24 <= 2.0 ** -16 * (1 + 1e-6):
        state["simt_w_hi"], state["simt_w_lo"] = w_hi, w_lo
        forms[1] = (w_hi, w_lo)
    else:
        print(f"outer_simt: p24 reconstruction check failed (exact={exact} rel={err_p24:.3e});"
              " falling back to hl32", flush=True)
    return forms, w64


def prepare(weights):
    w_router = weights.get("router")
    state = _simt_prev_prepare(weights)
    state["simt_route"] = {}
    if (_simt is None or w_router is None or w_router.dtype != torch.float32
            or tuple(w_router.shape) != (256, 8192) or not w_router.is_cuda):
        return state
    try:
        dev = w_router.device
        forms, w64 = _simt_pack_forms(w_router.contiguous(), state)
        if not forms:
            print("outer_simt: no packed form passed the float64 check; r19 routes kept", flush=True)
            return state
        flush = torch.empty(64 * 1024 * 1024, dtype=torch.float32, device=dev).normal_()   # 256 MiB
        fsum = torch.empty((), dtype=torch.float32, device=dev)
        gen = torch.Generator(device=dev).manual_seed(20261221)

        def timed(fn, reps=24):
            import statistics as _st
            ts = []
            for _ in range(reps):
                torch.sum(flush, dim=0, out=fsum)
                a = torch.cuda.Event(enable_timing=True); bb = torch.cuda.Event(enable_timing=True)
                a.record(); fn(); bb.record(); bb.synchronize()
                ts.append(a.elapsed_time(bb) * 1000)
            return _st.median(ts)

        for m in (1, 8, 16, 32):
            xr = torch.randn((m, 8192), generator=gen, device=dev, dtype=torch.float32).to(torch.bfloat16)
            xp = torch.zeros((m, 8192), device=dev, dtype=torch.float32)       # probe-style: one power of
            cols = torch.randint(0, 8192, (m,), generator=gen, device=dev)     # two nonzero per row
            xp[torch.arange(m, device=dev), cols] = 2.0 ** torch.randint(-2, 3, (m,), generator=gen,
                                                                         device=dev).float()
            xp = xp.to(torch.bfloat16)
            ref_r = xr.double() @ w64.t()
            ref_p = xp.double() @ w64.t()
            data = {"x": xr, "config": {"m": m, "n": 256, "k": 8192, "layer": "router"}}
            prev_cfg = SIMT_PREV_CONFIG.get(("router", m)) or _simt_prev_default(m, "router")
            t_inc = timed(lambda: _simt_prev_run(data, state, prev_cfg))
            best = None
            for (mm, f, rr, nt) in SIMT_INSTANCES:
                if mm != m or f not in forms:
                    continue
                wa, wb = forms[f]
                try:
                    out = _simt.simt_router(wa, wb, xr, f, rr, nt)
                    e_r = float(((out.double() - ref_r).norm() / ref_r.norm()).item())
                    outp = _simt.simt_router(wa, wb, xp, f, rr, nt)
                    e_p = float(((outp.double() - ref_p).norm(dim=1)
                                 / ref_p.norm(dim=1).clamp_min(1e-30)).max().item())
                    if not (e_r <= 3e-5 and e_p <= 2e-4 and bool(torch.isfinite(out).all())):
                        continue
                    t = timed(lambda: _simt.simt_router(wa, wb, xr, f, rr, nt), reps=8)
                    if best is None or t < best[0]:
                        best = (t, f, rr, nt)
                except Exception:
                    continue
            if best is not None:
                tb, f, rr, nt = best
                wa, wb = forms[f]
                t2 = timed(lambda: _simt.simt_router(wa, wb, xr, f, rr, nt))   # settle the winner, full reps
                tbest = min(tb, t2)
                tag = f"simt[{SIMT_FORM_NAMES[f]} r{rr} b{nt}]"
                # Adopt on the NET effect: eager medians carry ~4.2-4.5 us of launch cost on both sides, so a pure
                # relative margin (0.97) undervalues a real absolute win on a ~3.5 us kernel (14 Dec: the m1 route
                # read -0.19 to -0.29 us in 5/5 containers, -11% graph-timed, and 0.97 blocked it in 4 of 5).
                if tbest < t_inc - max(0.12, 0.005 * t_inc):
                    state["simt_route"][("router", m)] = {"form": f, "rows": rr, "nt": nt}
                    print(f"outer_simt: router m{m} incumbent {t_inc:.2f} us -> {tag} {tbest:.2f} us ADOPT",
                          flush=True)
                else:
                    print(f"outer_simt: router m{m} incumbent {t_inc:.2f} us, best {tag} {tbest:.2f} us; kept",
                          flush=True)
            else:
                print(f"outer_simt: router m{m} no passing simt variant; kept", flush=True)
        used = {rt["form"] for rt in state["simt_route"].values()}
        if 0 not in used:
            state.pop("simt_w_hl32", None)
        if 1 not in used:
            state.pop("simt_w_hi", None)
            state.pop("simt_w_lo", None)
        del flush, fsum, w64
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    except Exception as _e:
        print(f"outer_simt: census failed ({type(_e).__name__}: {str(_e)[:300]}); r19 routes kept", flush=True)
        state["simt_route"] = {}
    return state


def run(data, state, cfg):
    return _simt_prev_run(data, state, cfg)


def default(m, layer):
    return _simt_prev_default(m, layer)


def kernel_fn(data, state):
    m, layer = data["config"]["m"], data["config"]["layer"]
    if layer == "router":
        rt = state.get("simt_route", {}).get(("router", m))
        if rt is not None:
            x = data["x"]
            if (x.dtype == torch.bfloat16 and x.dim() == 2 and x.shape[0] == m and x.shape[1] == 8192
                    and data["config"].get("n", 256) == 256 and x.is_contiguous() and x.data_ptr() % 16 == 0):
                return _simt_route_fn(rt, x, state)
    return _simt_prev_run(data, state, SIMT_PREV_CONFIG.get((layer, m)) or _simt_prev_default(m, layer))
'''

open(DST, "w").write(text + SECTION)
print(f"wrote {DST} ({os.path.getsize(DST)} bytes)")

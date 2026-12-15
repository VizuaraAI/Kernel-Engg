// engine.metal - every GPU kernel of the engine except the matrix-vector product.
// Compiled at run time by engine.m with -[MTLDevice newLibraryWithSource:].
// The matvec kernel (the one the AI loop climbs) lives in its own file under kernels/.
// Residual stream, norms, attention and the KV cache are float32; weights are float16.
#include <metal_stdlib>
using namespace metal;

#define HD 64        // head dimension (checked on the host)
#define MAXP 512     // longest sequence the attention scratch holds

// x = E[token]   (token read from the GPU token list, so steps can chain without the CPU)
kernel void embed(device const half* E [[buffer(0)]], device const int* tok [[buffer(1)]],
                  device float* x [[buffer(2)]], constant uint2& p [[buffer(3)]],  // p = (token index, dim)
                  uint i [[thread_position_in_grid]]) {
    if (i >= p.y) return;
    x[i] = float(E[(ulong)tok[p.x] * p.y + i]);
}

// y = w * x / sqrt(mean(x^2) + eps), one threadgroup
kernel void rmsnorm(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                    device float* y [[buffer(2)]], constant uint& dim [[buffer(3)]],
                    constant float& eps [[buffer(4)]],
                    uint t [[thread_position_in_threadgroup]], uint tn [[threads_per_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    threadgroup float part[32];
    float s = 0.0f;
    for (uint i = t; i < dim; i += tn) { float v = x[i]; s += v * v; }
    s = simd_sum(s);
    if (ln == 0) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        uint nsg = (tn + 31) / 32;
        float v = ln < nsg ? part[ln] : 0.0f;
        v = simd_sum(v);
        if (ln == 0) part[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = precise::rsqrt(part[0] / float(dim) + eps);
    for (uint i = t; i < dim; i += tn) y[i] = w[i] * (x[i] * r);
}

// Rotary embedding (Llama rotate_half layout) on q in place and on k; k and v go into the cache.
// p = (pos, n_heads, n_kv_heads, kv_dim)
kernel void rope_store(device float* q [[buffer(0)]], device const float* k [[buffer(1)]],
                       device const float* v [[buffer(2)]], device float* kc [[buffer(3)]],
                       device float* vc [[buffer(4)]], device const float* invf [[buffer(5)]],
                       constant uint4& p [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    const uint H2 = HD / 2;
    uint pos = p.x, nq = p.y * H2, nk = p.z * H2, kvdim = p.w;
    if (i < kvdim) vc[pos * kvdim + i] = v[i];
    if (i < nq) {
        uint h = i / H2, j = i % H2;
        float a = float(pos) * invf[j], c = precise::cos(a), s = precise::sin(a);
        float x1 = q[h * HD + j], x2 = q[h * HD + j + H2];
        q[h * HD + j] = x1 * c - x2 * s;
        q[h * HD + j + H2] = x2 * c + x1 * s;
    } else if (i < nq + nk) {
        uint ii = i - nq, h = ii / H2, j = ii % H2;
        float a = float(pos) * invf[j], c = precise::cos(a), s = precise::sin(a);
        float x1 = k[h * HD + j], x2 = k[h * HD + j + H2];
        kc[pos * kvdim + h * HD + j] = x1 * c - x2 * s;
        kc[pos * kvdim + h * HD + j + H2] = x2 * c + x1 * s;
    }
}

// One query head per threadgroup of 64 threads (= head dim). p = (n_pos, kv_dim, group, 0)
kernel void attn(device const float* q [[buffer(0)]], device const float* kc [[buffer(1)]],
                 device const float* vc [[buffer(2)]], device float* o [[buffer(3)]],
                 constant uint4& p [[buffer(4)]],
                 uint h [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]],
                 uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    threadgroup float sc[MAXP];
    threadgroup float red[2];
    uint npos = p.x, kvdim = p.y, kvh = h / p.z;
    device const float* qh = q + h * HD;
    float m = -INFINITY;
    for (uint s = t; s < npos; s += HD) {
        device const float* kr = kc + s * kvdim + kvh * HD;
        float d = 0.0f;
        for (uint j = 0; j < HD; j++) d += qh[j] * kr[j];
        d *= 0.125f;                       // 1/sqrt(64)
        sc[s] = d; m = max(m, d);
    }
    m = simd_max(m);
    if (ln == 0) red[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m = max(red[0], red[1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float l = 0.0f;
    for (uint s = t; s < npos; s += HD) { float e = precise::exp(sc[s] - m); sc[s] = e; l += e; }
    l = simd_sum(l);
    if (ln == 0) red[sg] = l;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    l = red[0] + red[1];
    float acc = 0.0f;
    for (uint s = 0; s < npos; s++) acc += sc[s] * vc[s * kvdim + kvh * HD + t];
    o[h * HD + t] = acc / l;
}

// g = silu(g) * u
kernel void silu_mul(device float* g [[buffer(0)]], device const float* u [[buffer(1)]],
                     constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    float a = g[i];
    g[i] = a / (1.0f + precise::exp(-a)) * u[i];
}

// x += t
kernel void add_inplace(device float* x [[buffer(0)]], device const float* t [[buffer(1)]],
                        constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n) x[i] += t[i];
}

// ---- outer-loop round 2 (14 Dec 2026): fused dispatch kernels -------------------------------
// Math copied EXACTLY from kernels/k03_unroll_k.metal (same rowdot, same reduction order), so
// every value these kernels produce is bit-identical to the unfused path. They are engine-level
// (they change WHAT is dispatched, not the judged matvec) and launch with threads=128 rows=4,
// k03's geometry. If a later kernel promotion changes kernels/current.metal, these copies keep
// k03's math and must be revisited.
template <uint K4>
inline float rowdot(device const half4* w, device const float4* x4, uint ln) {
    float a[(K4 + 31) / 32];
#pragma unroll
    for (uint i = 0; i < (K4 + 31) / 32; i++) {
        uint k = ln + 32 * i;
        a[i] = (k < K4) ? dot(float4(w[k]), x4[k]) : 0.0f;
    }
    float s = 0.0f;
#pragma unroll
    for (uint i = 0; i < (K4 + 31) / 32; i++) s += a[i];
    return s;
}

// E6 (llama.cpp Metal MUL_MAT_ADD fusion, ggml-metal-fusion.h: "residual added in the few-row
// MMA store"): y[row] = y[row] + W[row,:] . x — the residual add folded into the matvec store.
kernel void matvec_add(device const half* W [[buffer(0)]], device const float* x [[buffer(1)]],
                       device float* y [[buffer(2)]], constant uint& K [[buffer(3)]],
                       constant uint& N [[buffer(4)]],
                       uint tg [[threadgroup_position_in_grid]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    uint row = tg * 4 + sg;
    if (row >= N) return;
    device const half4* w = (device const half4*)(W + (ulong)row * K);
    device const float4* x4 = (device const float4*)x;
    float acc;
    if (K == 576) acc = rowdot<144>(w, x4, ln);
    else if (K == 1536) acc = rowdot<384>(w, x4, ln);
    else { acc = 0.0f; for (uint k = ln; k < K / 4; k += 32) acc += dot(float4(w[k]), x4[k]); }
    acc = simd_sum(acc);
    if (ln == 0) y[row] = y[row] + acc;
}

// E7 (llama.cpp OpenCL fused gate/up GLU, ggml-opencl.cpp: "glu(mul_mat(Wg,x), mul_mat(Wu,x))
// ... byte-identical to the per-op path"): one SIMD-group computes the gate row dot AND the up
// row dot (Wu starts N*K halfs after Wg; the host verified they are contiguous) and writes
// y[row] = silu(g) * u. Replaces gate matvec + up matvec + silu_mul (3 dispatches -> 1).
kernel void matvec_glu(device const half* W [[buffer(0)]], device const float* x [[buffer(1)]],
                       device float* y [[buffer(2)]], constant uint& K [[buffer(3)]],
                       constant uint& N [[buffer(4)]],
                       uint tg [[threadgroup_position_in_grid]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    uint row = tg * 4 + sg;
    if (row >= N) return;
    device const half4* wg = (device const half4*)(W + (ulong)row * K);
    device const half4* wu = (device const half4*)(W + ((ulong)N + row) * K);
    device const float4* x4 = (device const float4*)x;
    float g, u;
    if (K == 576) { g = rowdot<144>(wg, x4, ln); u = rowdot<144>(wu, x4, ln); }
    else {
        g = 0.0f; u = 0.0f;
        for (uint k = ln; k < K / 4; k += 32) { g += dot(float4(wg[k]), x4[k]); u += dot(float4(wu[k]), x4[k]); }
    }
    g = simd_sum(g);
    u = simd_sum(u);
    if (ln == 0) y[row] = g / (1.0f + precise::exp(-g)) * u;
}

// tok[p.y] = argmax(x[0..p.x)), lowest index wins ties (as torch.argmax). One threadgroup.
kernel void argmax(device const float* x [[buffer(0)]], device int* tok [[buffer(1)]],
                   constant uint2& p [[buffer(2)]],
                   uint t [[thread_position_in_threadgroup]], uint tn [[threads_per_threadgroup]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint ln [[thread_index_in_simdgroup]]) {
    threadgroup float bv[32];
    threadgroup int bi[32];
    float best = -INFINITY; int idx = 0x7fffffff;
    for (uint i = t; i < p.x; i += tn) { float v = x[i]; if (v > best) { best = v; idx = int(i); } }
    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_down(best, off); int oi = simd_shuffle_down(idx, off);
        if (ov > best || (ov == best && oi < idx)) { best = ov; idx = oi; }
    }
    if (ln == 0) { bv[sg] = best; bi[sg] = idx; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        uint nsg = tn / 32;
        best = ln < nsg ? bv[ln] : -INFINITY; idx = ln < nsg ? bi[ln] : 0x7fffffff;
        for (ushort off = 16; off > 0; off >>= 1) {
            float ov = simd_shuffle_down(best, off); int oi = simd_shuffle_down(idx, off);
            if (ov > best || (ov == best && oi < idx)) { best = ov; idx = oi; }
        }
        if (ln == 0) tok[p.y] = idx;
    }
}

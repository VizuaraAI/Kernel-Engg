# compress notebook (lossless weight compression; BF16 layers at 1-8 tokens)

Entries newest last, in the format of `lab/README.md`.

## 2026-10-28 11:40 Restart after the outage; the format (cfmt v2) and what it changes in the coordinator's proposal
State at restart: started 10:41, stopped by the outage at 10:56 right after a first `kernels/lab/compress/cfmt.py`; no
runs, no notebook. Nothing of mine in results/. Base from now on: `kernels/r12_round1.py` (real judge x1.3022).
Hypothesis: a fixed 12-bit format (coordinator 11:30) holds every reference weight exactly in 25% fewer bytes, and
its decode is cheap enough to hide under the stream at 1-8 tokens, where r12 sits near the pure-read time: measure's
stream study (`results/stream_20261028_105412.json`, finished after the outage, not yet written up by measure; I read
the JSON) gives the best pure read of W, judge-style, as 37.7 MB 10.21 us -> 28.3 MB (12 bits) 8.16; 67.1 MB 16.90 ->
50.3 MB 13.10; 16.8 MB 5.68 -> 12.6 MB 4.82; 8.4 MB 3.58 -> 6.3 MB 3.26. So the most a 12-bit kernel can gain is
~2.0 us on qkv_gate, ~3.8 on pooler, ~0.9 on o, ~0.3 on the sliced unpooler, per shape at m1 and m8 (+0.39% of score
a us). Its stage D (C dependent integer ops per 32-bit word on a 50.3 MB read): C 0 13.09, 2 13.01, 4 13.12, 6 13.25,
8 13.41, 12 13.81 us: ~4 dependent ops a word hide for free, ~8 cost 0.3 us.
Format (kernels/lab/compress/cfmt.py, pure torch; build.py pastes it into every entry):
- Per 16-row block (one CTA of the kernel) a window of 16 exponents, E >> 1 in [hb, hb + 7]. Plane L = the BF16 low
  byte exactly (e0 + 7 mantissa bits); plane N = a nibble, sign + j = (E >> 1) - hb. 12 bits a weight.
- Change 1 (decode): instead of adding hb to the exponent (coordinator: IADD3 per word), the kernel writes the high
  byte as (s << 7) | (0x38 | j), i.e. every weight times 2^(2 (56 - hb)), a power of two per block. FP32 sums of
  power-of-two-scaled products are the scaled sums exactly, so the epilogue multiplies by scale = 2^(2 (hb - 56)) once.
  With the sign bits placed in the nibble word so that one LOP3 makes four high bytes ((n & 0x87878787) | 0x38383838,
  and the same on rotr(n, 4) for the other four), a piece of 8 weights costs 1 SHF + 2 LOP3 + 4 PRMT = 7 integer ops,
  0.875 a weight (2.3 a 32-bit word of the stream), each op independent of the others but for the rotate.
- Change 2 (range): the window must hold the block's largest exponent (argmax of in-window count over those hb only).
  For N(0, s) weights this is the argmax anyway (hb 54 for the K 8192 layers); it removes every escape above the window
  and keeps every decoded weight below 2.0 in the scaled domain, so the scaled FP32 sums cannot overflow where the
  unscaled ones would not (an earlier version let a huge escape overflow FP32 in the scaled domain: caught by a test).
- Escapes (zeros, tiny values) decode to +-2^-15 scaled; a per-block table (512 B: count, scale, row offsets off[0..16],
  up to 60 entries (row << 13 | k, FP32 delta = w' - decoded), sorted by row) is applied in the epilogue as
  t = fmaf(x[t][k], delta, t) per entry of the row, after the block's partial sums and before the scale. A nonzero
  weight more than 2^16 below the window takes two entries (-decoded, then w'). Probe rows stay exact:
  x*dec + x*delta = x*w' with one rounding (fmaf). More than 60 entries in a block, any non-finite weight, or a
  largest exponent outside [2, 253]: that layer stays on r12's BF16 path. "Lossless" is value-exact (-0.0 -> +0.0).
Experiment: CPU tests (scratchpad test_cfmt.py): ccompress -> cverify (rebuild W in FP64 from the planes and the table
in table order, compare every weight) and a torch emulation of the kernel's arithmetic against x @ W in FP64, with
probe rows on random columns and on every escape column.
Measured (CPU, torch.randn weights, not the CUDA generator's):

| weights | result | escapes (fraction) | entries max / block | hb |
|---|---|---|---|---|
| N(0, 1/sqrt(K)) 256x8192 | exact | 288 (1.37e-4) | 23 | 54 |
| N(0, 1/sqrt(K)) 512x1024 | exact | 75 (1.43e-4) | 8 | 54-55 |
| N(0, 1/sqrt(K)) 256x4096 | exact | 105 (1.0e-4) | 10 | 54 |
| randn x 1e-30 ... x 1e35 (7 scales) | exact | 0.7-1.6e-4 | 3-4 | 7 ... 115 |
| 16-row blocks at 1e-20 .. 1e20 | exact | 1.1e-4 | 5 | 24-87 |
| zeros, FP32-subnormal and 1e-30 weights mixed in | exact (5 two-entry escapes) | 39 | 34 | 54 |
| one 40-sigma outlier in a block | exact | 17 | 12 | 54-55 |
| uniform(-1, 1) | exact | 5.3e-5 | 3 | 56 |
| a 5000-sigma outlier; 100 zeros a row; all zero; inf; Cauchy-like; per-row scales 1e-20..1e20 | fall back (BF16 path) | | | |

Every probe row (random column, and one probe per escape column) came out exactly x * w.
Conclusion: the format is exact on every distribution that fits a 16-exponent window per block and falls back
cleanly on the others; the window rule costs nothing on the reference distribution.
Next: the CUDA side (cproj_k: r12's proj_cta reading 3 uint4 a lane per 64 columns, decode in registers, escapes in
the epilogue; cdec_k: the decoder alone for prepare()'s bit-for-bit check), the GPU test (`ctest.py`: escape counts on
the real weights and other seeds/scales, the kernel at m 1-8 against the reference with probes on escape columns),
then a sweep against r12's proj_cta with a no-decode variant (mode 1) to time the decode on its own.

## 2026-10-28 11:45 The format on the real weights, and the compressed kernel cproj_k against r12's proj_cta
Hypothesis: the reference weights (seed 5151) escape at ~1.4e-4 (coordinator: 1.0-1.3e-4), every block fits the
60-entry table, and cproj_k (r12's proj_cta with 3 uint4 of W a lane per 64 columns instead of 4, decoded in
registers) reads the planes close to measure's 12-bit pure-read times: qkv_gate ~-2 us, pooler ~-3.6, o ~-0.9, sliced
unpooler ~-0.3 against r12 at m1 and m8.
Experiment: build.py composes `kernels/lab/compress/ck1.py` = r12_round1 verbatim (its four modules under r12's
names) + cfmt + cmp_part (module `okc_compress_cproj_v1`, all CUDA in namespace okc_compress_cproj_v1, no static
locals). (1) `kernels/lab/compress/ctest.py lab/compress/ck1` (results/ctest_20261028_114019_lab_compress_ck1.json,
log results/ctest_ck1_run1.log): statistics, then the kernel at m 1-8 (normal and outliers) on every layer against
reference.check_implementation, with probe rows placed on the escape columns of the block with the most escapes.
(2) `harness/sweep.py lab/compress/ck1 --only m1,m8 --pairs 6` (results/sweep_20261028_114105_lab_compress_ck1.json):
r12's config, then cproj (ug, s) in {1, 2, 4} x {4, 8, 16}, plus mode 1 (same loads and mma, decode skipped: wrong
results, flagged by the check) to time the decode alone.
Measured (1) escapes, all exact, no two-entry escape anywhere:

| weights | qkv_gate | o | pooler | unpooler 1,024 rows (all 8,192) |
|---|---|---|---|---|
| seed 5151: escapes (fraction) | 2,661 (1.41e-4) | 1,220 (1.45e-4) | 4,559 (1.36e-4) | 391 (9.3e-5) (3,299) |
| entries a block: max / mean | 30 / 18.5 | 9 / 2.4 | 31 / 17.8 | 15 / 6.1 (17 / 6.4) |
| seeds 1, 2, 3, 2026: max a block | 28-34 | 9-10 | 29-34 | 14-17 |
| hb | 54 | 54-55 | 54 | 54 |

Scaled copies of o and pooler (x 1e-6, 1e-2, 1e2, 1e6) compress with 0.8-1.8e-4 escapes, max 40 a block (pooler x
1e-2). One false fallback in this first run (o x 100: "in-window decode mismatch") came from torch.ldexp on CUDA, which
is x * pow(2, e) and not exact for every e; cfmt now builds the powers of two from their exponent bits, and the rerun
(results/ctest_c_r2_run1.log) compresses o x 100 (1,050 escapes, hb 58). Kernel: 320/320 checks pass (4 layers x m 1-8
x 2 inputs x 5 configs), and every probe on an escape column equals the reference exactly.
Measured (2), sweep-style us (5.31 us replay subtracted, ~0.9 below judge-style), 6 pairs:

| shape | r12 config, us | best cproj (ug, s) | us | no decode (same ug, s) | others |
|---|---|---|---|---|---|
| qkv_gate m1 | cta ug1 s8, 10.08 | 2, 8 | **8.89** | 8.23 | 4,4 9.40; 1,8 9.95; 2,16 10.55; 2,4 10.67 |
| qkv_gate m8 | cta ug2 s8, 9.97 | 2, 8 | **9.14** | 8.92 | 4,4 9.48; 1,8 10.01 |
| pooler m1 | cta ug2 s8, 15.59 | 2, 8 | **13.16** | 13.00 | 4,4 13.21; 1,8 13.29; 2,4 13.57 |
| pooler m8 | cta ug2 s8, 15.87 | 2, 8 | **13.27** | 13.15 | 1,8 13.50; 4,4 13.67 |
| o m1 | cta ug2 s4, 4.56 | 2, 4 | **4.11** | 3.98 | 1,4 4.32; 1,8 4.85 |
| o m8 | cta ug2 s4, 4.55 | 2, 4 | 4.54 | 4.43 | 1,4 4.70 |
| unpooler m1 | fma r4 (skinny's gemv1), **2.52** | 2, 16 | 2.90 | 2.82 | r12 cta ug2 s16 2.97 |
| unpooler m8 | cta ug2 s16, 3.32 | 2, 16 | **2.88** | 2.96 | 4,8 3.31 |

Conclusion: 25% fewer bytes buys 1.2 (qkv_gate m1), 0.8 (m8), 2.4-2.6 (pooler), 0.45 (o m1) and 0.45 us (unpooler m8),
and the decode costs 0.1-0.2 us (0.66 on qkv_gate m1, inside 6-pair noise): it hides under the stream, as measure's
stage D said it would (2.3 ops a word here). The same block shapes win as in r12 (ug 2, 8 warps for the K-8192
layers, 4 for o, 16 for the sliced unpooler); 16 warps and 4 groups a batch with 8 warps lose (registers, two waves).
Two shapes do not move: o m8, where each of 512 blocks also reads all 16 KB of x from L2 (x is 2/3 of W's bytes
there, and compression does not touch x), and unpooler m1, where skinny's CUDA-core gemv1 (2.52) beats both block
kernels (2.90 compressed, 2.97 plain). Against measure's 12-bit pure reads (sweep-style ~7.3 / 12.2 / 3.9 / 2.4 us)
the kernel is 1.6 us above on qkv_gate, ~1.0 on pooler, 0.2 on o, 0.5 on the unpooler.
Next: c_r2 = r12 + these six shapes; check_entry, then the claim run.

## 2026-10-28 11:50 c_r2 (module v1) checked and claimed against r12_round1
Experiment: `kernels/lab/compress/c_r2.py` (built by build.py, variant c_r2: module okc_compress_cproj_v1, CUDA
identical to ck1's; CONFIG = r12's plus cmp ug2 s8 for qkv_gate and pooler at m1 and m8, ug2 s4 for o m1, ug2 s16 for
unpooler m8; 2-7 tokens take the 8-token kernel of a layer that has one; o m8 and unpooler m1 stay on r12's code).
`harness/check_entry.py lab/compress/c_r2` (results/check_20261028_114336_lab_compress_c_r2.json): **134/134 pass**
(nine tests, 30 scored shapes with outliers, 19 nearby token counts a layer, eager and in a CUDA graph); prepare
compresses all four layers and checks them in 3.5 s. Claim: `harness/judge.py lab/compress/c_r2 r12_round1
lab/compress/c_r2 r12_round1 --only m1,m8 --pairs 15`
(results/20261028_114526_lab_compress_c_r2+r12_round1+lab_compress_c_r2+r12_round1.json). Nine tests pass for both
files in both listings, 30/30 checks on every timed shape.
Measured (judge-style us, the judge's own 2 one - two subtraction; speedup with its 95% CI):

| shape | SGLang | c_r2 #1 | r12 #1 | c_r2 #2 | r12 #2 |
|---|---|---|---|---|---|
| qkv_gate m1 | 15.22 | **10.18** (1.498, 1.489-1.520) | 11.35 (1.344, 1.323-1.366) | **10.24** (1.475, 1.434-1.502) | 11.34 (1.347, 1.327-1.377) |
| o m1 | 7.10 | **5.15** (1.340, 1.310-1.360) | 6.04 (1.197, 1.154-1.240) | **5.25** (1.329, 1.326-1.350) | 5.90 (1.234, 1.226-1.301) |
| pooler m1 | 21.58 | **14.32** (1.526, 1.476-1.573) | 16.90 (1.263, 1.256-1.277) | **14.07** (1.531, 1.516-1.552) | 16.55 (1.304, 1.294-1.312) |
| unpooler m1 (same code) | 6.99 | 3.72 | 3.69 | 3.62 | 3.73 |
| qkv_gate m8 | 14.40 | **10.77** (1.344, 1.321-1.381) | 11.48 (1.244, 1.223-1.306) | **10.91** (1.330, 1.304-1.369) | 11.33 (1.267, 1.245-1.312) |
| o m8 (same code) | 6.71 | 6.03 | 5.83 | 5.47 | 5.54 |
| pooler m8 | 21.42 | **14.27** (1.492, 1.483-1.515) | 17.19 (1.233, 1.215-1.260) | **14.76** (1.457, 1.453-1.499) | 17.44 (1.243, 1.234-1.266) |
| unpooler m8 | 7.21 | 3.94 (1.762, 1.689-1.822) | 4.82 (1.544, 1.568-1.648) | 4.53 (1.627, 1.653-1.718) | 4.33 (1.631, 1.576-1.663) |
| m1 + m8 loads, judge-style | | **x1.784** | x1.595 | **x1.761** | x1.615 |

Conclusion: the compressed shapes win with CIs apart in both listings: pooler -2.6 / -2.7 us (m1 / m8), qkv_gate -1.1 /
-0.6, o m1 -0.7; unpooler m8 is mixed (-0.9 then +0.2: inside the shape's noise). On the two loads: x1.773 vs x1.605
(means of the listings, +10.4%); per load (4.4 subtracted) m1 1.677 / 1.656 vs 1.478 / 1.501, m8 1.933 / 1.915 vs
1.749 / 1.765. As a share of the six-load score: about (1.125 x 1.090)^(1/6) = +3.5%, i.e. ~x1.35 if r12's x1.302 on the
real judge carries over. The real judge has not seen it (that is the coordinator's call).
Next: the layout. measure's stream study reads a buffer faster grid-stride (mode 1) than one chunk per CTA (mode 0):
28.3 MB 8.18 vs 8.54 us, 50.3 MB 12.93 vs 13.33, 6.3 MB 3.14 vs 3.39. cproj reads one chunk per warp; a step-major
copy of the planes (step i of every CTA's warps side by side) makes its reads look like mode 1 at no decode cost.

## 2026-10-28 11:52 Step-major layout (il 1) and two 16-row blocks a CTA (nbw 2): neither is a clear win
Hypothesis: (a) storing the planes step-major (step i of every CTA's warps side by side, so concurrent loads fall in
one contiguous ~1.7-3 MB stretch, like measure's grid-stride read) saves ~0.3-0.4 us on qkv_gate and pooler (stream
study: mode 1 vs mode 0 at 28.3 / 50.3 MB: -0.36 / -0.40 us). (b) At 8 tokens every lane also loads 32 B of x a group
against 48 B of W (all 16 KB of x for each of o's 512 CTAs), so two 16-row blocks a CTA (x read once for both)
should help o m8 (the shape compression did not move).
Experiment: module v3 (`okc_compress_cproj_v3`, ck2.py; v2 did not compile: an if/else around TORCH_CHECK) adds
template IL: blocked (il 0) or step-major (il 1; prepare builds a reordered copy per warp count and checks it decodes
to the same weights); module v4 (ck3.py) adds NBW 2 (two row blocks, two escape tables a CTA).
`harness/sweep.py lab/compress/ck2 --only m1,m8 --pairs 8` (results/sweep_20261028_115105_lab_compress_ck2.json) and
`... lab/compress/ck3 ...` (results/sweep_20261028_115219_lab_compress_ck3.json).
Measured (sweep-style us, 8 pairs, one listing each):

| shape | r12 | cmp il 0 | cmp il 1 | nbw 2 (best) |
|---|---|---|---|---|
| qkv_gate m1 (ug2 s8) | 10.16 | **8.93** | 9.30 | |
| qkv_gate m8 (ug2 s8) | 10.38 | 9.68 | 9.45 | 11.19 (ug1 s8, il 1) |
| pooler m1 (ug2 s8) | 15.90 | 13.50 | **12.92** | |
| pooler m8 (ug2 s8) | 16.08 | 13.56 | 13.41 (ug1 s8: 13.32) | 13.87 (ug1 s8, il 1) |
| o m1 (ug2 s4) | 4.76 | **4.13** | 4.32 | 5.17 |
| o m8 (ug2 s4) | 5.95 (ck3: 4.58) | 4.56 (ck3: **4.16**) | 4.58 | 4.44 (ug1 s8) |
| unpooler m8 (ug2 s16) | 3.56 | 3.36 | 3.18 | |
| unpooler m1 | fma 2.75 | 3.09 | 2.85 | |

Conclusion: (b) is ruled out: two row blocks a CTA lose on every shape (o m8 +0.3, qkv_gate m8 +2.0, pooler m8 +0.6;
half the CTAs and one group a batch). (a) moves shapes by 0.15-0.6 us in both directions (helps pooler m1, unpooler m8;
hurts qkv_gate m1, o m1): inside one listing's noise, so not adopted on this evidence. Side result: o m8 compressed
was at or below r12 in all three sweeps (4.54 vs 4.55, 4.56 vs 5.95, 4.16 vs 4.58), so it joins the compressed shapes.
Next: qkv_gate's gap to the pure read (1.6 us) fits its 144 CTAs on 132 SMs: 12 SMs carry 393 KB while the rest carry
196 KB, and those 12 finish last. A cluster of 2 CTAs a row block (k split, sums through distributed shared memory)
caps the busiest SM at 3 x 98 KB.

## 2026-10-28 11:56 Cluster split-K (k split over 2 or 4 CTAs of a cluster, sums through DSMEM): no clear gain
Hypothesis: qkv_gate's 144 CTAs on 132 SMs leave 12 SMs with two 196 KB blocks; with a cluster of 2 CTAs a row block
(288 CTAs of half the k, 2-3 a SM) the busiest SM carries 295 KB instead of 393 KB, so qkv_gate m1/m8 drop ~1 us.
Experiment: module v5 (ck4.py) adds template CS: cluster dims (CS, 1, 1) through cudaLaunchKernelEx, rank r takes the
r-th CS-th of k, ranks 1.. store their sums into rank 0's shared memory (map_shared_rank) between a relaxed cluster
arrive at the start and an arrive.release / wait.acquire at the end; rank 0 alone handles the escapes (no static
locals, namespace okc_compress_cproj_v5). `harness/sweep.py lab/compress/ck4 --only m1,m8 --pairs 8`
(results/sweep_20261028_115534_lab_compress_ck4.json), all configs pass their checks.
Measured (sweep-style us, 8 pairs): qkv_gate m1 cmp ug2 s8 9.12; cs 2 ug2 s4 **8.91**, cs 2 ug1 s8 9.00, cs 4 ug2 s2
9.31, cs 2 ug2 s8 10.78 (two waves), cs 2 ug4 s4 12.05. qkv_gate m8: 9.30; cs 2 ug1 s8 **9.11**, cs 2 ug2 s4 9.30, cs 4
ug2 s2 9.49. pooler m1 12.80 vs best cluster 13.53; m8 13.23 vs 13.70; unpooler m1 2.89 (fma 2.57) vs 3.30-3.35; m8
3.15 vs 3.32-3.44. In the same run, step-major vs blocked again: pooler m1 12.94 vs 12.80, m8 13.19 vs 13.23,
unpooler m8 3.06 vs 3.15.
Conclusion: balancing the bytes per SM buys at most 0.2 us on qkv_gate (inside the noise) and costs 0.5-4.5 us on the
other layers, so the 12 doubly loaded SMs are not what holds qkv_gate back. Ruled out for these shapes: k split over a
cluster with DSMEM sums. The step-major layout stays inconclusive (its sign flips between runs, except unpooler m8,
0.1-0.2 us better in both). One clue: in ck1, the no-decode variant ran qkv_gate m1 0.66 us faster than the real decode
(other shapes: 0.1-0.2 us). qkv_gate is the only K-8192 layer with one CTA (8 warps) on most SMs, so the decode
between a batch's arrival and the next batch's loads is less hidden there.
Next: a ring of 3-4 single-group buffers a warp (skinny's proj_wide loop), so more groups stay on the way during
each decode.

## 2026-10-28 12:00 A ring of single-group buffers a warp (skinny's proj_wide loop): clearly worse
Hypothesis: (11:56 next) with NBUF - 1 single-group loads on the way during each decode, qkv_gate's one-CTA SMs keep
more bytes in flight and the decode hides better.
Experiment: module v6 (ck5.py) adds cprojr_k<S, NBUF> (blocked layout, skinny's unrolled ring, same epilogue).
`harness/sweep.py lab/compress/ck5 --only m1,m8 --pairs 8` (results/sweep_20261028_120034_lab_compress_ck5.json).
Measured (sweep-style us, 8 pairs; cmp = the ug2 double buffer): qkv_gate m1 cmp 8.84, ring s8 nbuf 3 11.67, nbuf 4
11.00, s4 nbuf 4 17.11; qkv_gate m8 9.17 vs 11.10-11.37; pooler m1 12.95 vs 14.44-14.86; m8 13.22 vs 14.15-14.48; o m1
4.09 vs 4.56-4.73; o m8 4.47 vs 4.70-4.95 (r12 4.65); unpooler m8 3.16 vs 3.89-5.06.
Conclusion: ruled out. Two groups' loads issued back to back (6 x 16-byte loads a lane, then 4 for x) beat a deeper
ring of one-group batches by 1-2 us on the K-8192 layers, for the same or more bytes in flight; whatever limits these
kernels, it is not the depth of the per-warp pipeline. o m8 compressed is below r12 for the fourth sweep in a row.

## 2026-10-28 12:02 The 1-token unpooler on a compressed CUDA-core gemv: inside the noise, not adopted
Hypothesis: skinny's gemv1 (unpooler m1, 2.5-2.85 us sweep-style, every compressed block kernel 2.85-3.1) is at the
latency floor of an 8.4 MB read (router 10:40); on 6.3 MB of 12-bit planes the same kernel shape might shave ~0.2 us.
Experiment: module v7 (ck6.py): cgemv_k<R, 256>, the gemv1 structure (a CTA owns R rows and all of k, thread t
columns 16t..16t+15, all R rows' loads in flight at once) on natural-order planes (cfmt.cgemv_planes: GL [N, K] low
bytes, GN [N, K/8] nibble words, same windows and escape tables; prepare checks their reference decode equals the
packed planes' decode), dec8 per 8 weights, FP32 FMAs, escapes staged by cp.async and added before the scale.
`harness/sweep.py lab/compress/ck6 --only m1 --pairs 10` (results/sweep_20261028_120202_lab_compress_ck6.json).
Measured (sweep-style us, 10 pairs): fma r4 (skinny) 2.74; cgemv r2 **2.65**, r4 2.90, r8 3.07; cproj ug2 s16 3.04.
Conclusion: -0.09 us at best (r2), 3%, inside one listing's noise, and r4 (the plain kernel's best shape) is slower
compressed: a 1-token read of 6-8 MB is set by latency, not bytes. Not adopted; unpooler m1 stays on skinny's gemv1.
(cfmt.py keeps cgemv_planes / cdecode_gemv_ref for whoever wants the natural-order planes.)

## 2026-10-28 12:04 Final c_r2 (module v1, + o m8) checked and claimed against r12_round1 (and the 11:50 c_r2)
Hypothesis: the 11:50 entry plus o m8 on the compressed kernel (at or below r12 in all four sweeps: 4.54/4.55,
4.56/5.95, 4.16/4.58, 4.47/4.65) keeps the 11:50 gains and adds ~0.3 us; nothing else from v3-v7 earned a place.
Experiment: `kernels/lab/compress/c_r2.py` rebuilt by build.py (variant c_r2): CUDA byte-identical to the 11:50 file
and to ck1 (module okc_compress_cproj_v1); CONFIG = r12's + cmp ug2 s8 (qkv_gate, pooler at m1 and m8), ug2 s4 (o at
m1 and m8), ug2 s16 (unpooler m8); 2-7 tokens take the layer's 8-token kernel; unpooler m1 stays on skinny's gemv1;
every other shape is r12's code under r12's module names. `kernels/lab/compress/c_r2_v1.py` = the 11:50 entry rebuilt
(same CUDA and CONFIG; it differs from the claimed file, sha1 251edd04, only in its docstring line and two unused
cfmt helpers added at 12:02). `harness/check_entry.py lab/compress/c_r2` (results/check_20261028_120300_lab_compress_c_r2.json):
**134/134 pass**, every 2/3/7-token case of the four layers on the compressed kernel. Claim:
`harness/judge.py lab/compress/c_r2 r12_round1 lab/compress/c_r2_v1 lab/compress/c_r2 r12_round1 lab/compress/c_r2_v1
--only m1,m8 --pairs 15` (results/20261028_120324_lab_compress_c_r2+r12_round1+lab_compress_c_r2_v1+lab_compress_c_r2+r12_round1+l.json):
nine tests pass and 30/30 checks a shape for all six listings.
Measured (judge-style us, the judge's 2 one - two subtraction; speedup and 95% CI):

| shape | SGLang | c_r2 #1 | r12 #1 | c_r2 #2 | r12 #2 | c_r2_v1 #1 / #2 |
|---|---|---|---|---|---|---|
| qkv_gate m1 | 15.10 | **9.94** (1.532, 1.485-1.570) | 11.19 (1.345, 1.308-1.395) | **9.95** (1.531, 1.508-1.553) | 11.53 (1.305, 1.266-1.325) | 9.99 / 10.05 |
| o m1 | 7.15 | **5.60** (1.300, 1.283-1.355) | 5.66 (1.230, 1.201-1.263) | **5.49** (1.317, 1.315-1.371) | 5.84 (1.192, 1.155-1.228) | 5.51 / 5.76 |
| pooler m1 | 21.62 | **14.40** (1.526, 1.479-1.566) | 16.94 (1.272, 1.257-1.294) | **14.40** (1.483, 1.452-1.509) | 17.08 (1.272, 1.270-1.308) | 14.25 / 14.50 |
| unpooler m1 (gemv1 in all) | 7.15 | 3.76 | 3.96 | 3.91 | 3.86 | 4.01 / 3.71 |
| qkv_gate m8 | 14.39 | **10.46** (1.367, 1.294-1.401) | 11.22 (1.281, 1.259-1.299) | **10.49** (1.392, 1.354-1.462) | 11.57 (1.255, 1.244-1.305) | 10.37 / 10.22 |
| o m8 | 6.82 | **5.64** (1.209, 1.194-1.308) | 5.97 (1.164, 1.152-1.193) | **5.42** (1.225, 1.193-1.275) | 5.82 (1.155, 1.102-1.165) | 5.71 / 6.06 (r12 code) |
| pooler m8 | 21.46 | **14.66** (1.465, 1.421-1.495) | 17.36 (1.244, 1.237-1.259) | **14.53** (1.470, 1.427-1.486) | 16.89 (1.266, 1.241-1.295) | 14.65 / 14.41 |
| unpooler m8 | 7.32 | 4.38 (1.680, 1.699-1.798) | 4.73 (1.576, 1.596-1.678) | 4.63 (1.615, 1.632-1.700) | 4.56 (1.564, 1.545-1.588) | 4.42 / 4.08 |
| loads m1 + m8, judge-style | | **x1.7869** | x1.6047 | **x1.7774** | x1.5937 | x1.7749 / x1.7703 |

Per load (judge-style, means of the two listings): decode 1 c_r2 1.650 vs r12 1.462 (+12.8%), verify 1 1.925 vs
1.749 (+10.1%). Saved per shape (means): pooler m1 2.61 us, m8 2.53, qkv_gate m1 1.41, m8 0.92, o m8 0.37, o m1 0.20,
unpooler m8 0.14 (unpooler m1 runs the same code: 0.08, noise); 8.25 us in all, worth (1.128 x 1.101)^(1/6) = +3.7% on
the six-load score: ~x1.350 if r12's x1.3022 on the real judge carries over (the other four loads unchanged).
Conclusion: the claim holds in a second container: x1.782 vs x1.599 on the two loads (+11.4%), every compressed
shape but the sliced unpooler with CIs apart from r12 in both listings. o m8 cannot be told apart from the 11:50 file
(c_r2 vs c_r2_v1: decode 1 +1.3%, verify 1 -0.2%, both inside the run's noise; o m8 5.64 / 5.42 vs 5.71 / 6.06), so
the gain over r12 is the 11:50 entry's; o m8 is kept on the compressed kernel because it never lost in five runs.
The real judge has not run it: an `okc check` of `kernels/lab/compress/c_r2.py` is the coordinator's call.

## 2026-10-28 12:05 Profile: what bounds the compressed kernel (measure's harness/profile.py)
Experiment: `harness/profile.py r12_round1 lab/compress/c_r2 --only m1:qkv_gate,m1:pooler,m8:qkv_gate,m8:o`
(results/prof_20261028_120423_r12_round1+lab_compress_c_r2.json; used: measure 10:05, nsys spans = judge-style time).
Measured (nsys span in judge-style replays, us; ncu: registers, DRAM % of peak, achieved / theoretical occupancy, top
stalls):

| shape | r12 proj_cta | c_r2 cproj_k<2,8> (o: <2,4>) |
|---|---|---|
| qkv_gate m1 | 11.33; 72 regs; DRAM 63%; occ 13/38; long_scoreboard 71, wait 12 | **9.73**; 124 regs; DRAM 55%; occ 13/25; long_scoreboard 53, wait 15, barrier 6 |
| pooler m1 | 16.58; 124 regs; DRAM 76%; occ 24/25; long_scoreboard 82, wait 7 | **13.89**; 124 regs; DRAM 66%; occ 24/25; long_scoreboard 68, wait 10 |
| qkv_gate m8 | 11.04; 124 regs; DRAM 66% | **10.62**; 124 regs; DRAM 49%; long_scoreboard 56, wait 14 |
| o m8 | 5.66; DRAM 53% | **5.34**; 126 regs; DRAM 41%; long_scoreboard 54, wait 11, barrier 8 |

Conclusion: the compressed kernels read W at 2.4-3.2 TB/s (49-66% of peak) where r12 reached 63-76%: they are less
memory-stalled (long_scoreboard 53-68% vs 71-82%) and more stalled on fixed-latency dependencies ("wait" 10-15%,
the decode and the chain of four dependent mma.sync a group into one accumulator). qkv_gate keeps one CTA (8 warps,
13% occupancy) on most SMs, so it hides the least: still 1.6 us above its 28.3 MB pure read (8.16 us, measure).
Next: two accumulators (pieces 1 and 3 into a second set) halve the dependent mma chain; a 4-register test.

## 2026-10-28 12:06 How skinny (16/32 tokens) and gemm (128 tokens) can adopt the format and decoder
Everything below is in `kernels/lab/compress/`: `cfmt.py` (the format, pure torch: `ccompress`, `cverify`,
`cdecode_ref`, `cgemv_planes`) and `cmp_part.py` (the CUDA: `dec8`, `cproj_k`, `cdec_k`, `cgemv_k`; Python
`cmp_layer`, `prepare`, `run`). `build.py` shows how an entry pastes both after r12's body.
In prepare() (both researchers):
1. `wc, tab, info = ccompress(w)` (w: one BF16 layer [N, K], N % 16 == 0, K % 64 == 0, K <= 8192). wc is
   [N/16, K/64, 3, 32, 4] int32 (per 16-row block and 64-column group, 32 lanes x 3 uint4: L01, L23, NN), tab is
   [N/16, 128] int32 (count, FP32 scale, row offsets, hb, up to 60 escape entries). None means "stay BF16".
2. Check it the way `cmp_layer` does: `cverify(w, wc, tab)` (rebuilds W in FP64, every weight) and the GPU decoder
   against the reference decoder (`torch.equal(cdec(wc), cdecode_ref(wc))`, cdec being a copy of `cdec_k` in your
   module); on any failure keep the layer on your BF16 path. The check costs ~0.05 s a layer on the H200.
3. Copy `dec8` (12 lines: one SHF, two LOP3, four PRMT per 8 weights; `MODE 0` only) into your module's namespace.
skinny, proj_wide_k (16/32 tokens, MT token tiles, 16 * NBW rows a block):
- Per group and 16-row block a lane loads 3 uint4 instead of r10's 4: `L01 = wc4[((rb * KG + grp) * 3 + 0) * 32 +
  lane]`, `L23 = ... + 1`, `NN = ... + 2` (wc4 = wc as uint4). Decode piece j once (j 0: L01.x, L01.y, NN.x; 1: L01.z,
  L01.w, NN.y; 2: L23.x, L23.y, NN.z; 3: L23.z, L23.w, NN.w) into the four A registers, then run all MT mma.sync with it:
  the decode is shared by the token tiles, so its cost per token falls as MT grows.
- Epilogue, per output (row, token m), after the warps' sums and before the BF16 store: add the row's escapes in table
  order, `t = fmaf(x[m][k], delta, t)` for entries off[row] .. off[row + 1] - 1 of the block's table (code =
  row << 13 | k, delta = FP32 bits), then `t *= scale` (tab word 1). Stage the x values in shared memory early: warp
  0 copies the 512-byte table with one cp.async per lane at the start and, after its first batch, cp.async's the
  4-byte pair holding x[m][k] for each entry and token (xs[60][M]: 7.5 KB at 32 tokens). See `esc_issue` and the end
  of `cproj_k`. Probe rows stay exact (one fmaf).
- What to expect: at 16/32 tokens a lane reads 2 x MT uint4 of x a group (64-128 B) against 48 B of W, so the per-SM
  traffic falls only 6-12%; DRAM traffic falls 25%. The DRAM-bound shapes are the ones to try first: pooler m32
  (18.0 us, 72% DRAM in measure's profile) and unpooler m16 (73%).
gemm, register-sourced wgmma at 128 tokens:
- A warp's A fragment for `wgmma.mma_async ... m64nNk16` with A in registers is mma.sync m16n8k16's A layout for that
  warp's 16 rows, which is r10's packed order: warp w of a warpgroup takes 16-row block 4 * tile + w, and the four A
  registers of k-step j of a 64-column group come out of `dec8` exactly as above.
- Stream wc's 64-column groups of the tile's 4 row blocks (4 x 1.5 KB, contiguous per row block in the blocked layout,
  or one 6 KB copy if you re-layout per 64-row tile in prepare) into shared memory with TMA; each lane reads its 48 B
  (3 x LDS.128), decodes 4 k-steps (28 integer ops) and issues 4 wgmma with B (x) from shared memory. Overlap the
  decode of step i+1 with wgmma i (wgmma.wait_group 1).
- Epilogue: the accumulators are in the scaled domain: add each row block's escapes first (acc[t][row] += x[t][k] *
  delta for ~18 entries a block x 128 tokens, x from the B tiles or global) and only then multiply by the block's scale.
- Expect less than at 1-8 tokens: the m128 shapes are partly tensor-pipe and latency bound (measure 10:25), but every
  byte of W read from DRAM drops by a quarter.
Nothing here needs a new format: the same wc and tab serve every token count, so one prepare() can feed all paths.

## 2026-10-28 12:08 Two accumulators a warp: no change
Hypothesis (12:05 next): the four dependent mma.sync a group into one accumulator are part of the "wait" stalls; a
second accumulator for pieces 1 and 3 halves the chain (+4 registers).
Experiment: module v8 (ck7.py), template DA on the blocked 16-row kernel. `harness/sweep.py lab/compress/ck7 --only
m1,m8 --pairs 10` (results/sweep_20261028_120717_lab_compress_ck7.json).
Measured (sweep-style us, 10 pairs, da 1 / da 2 at the same ug, s): qkv_gate m1 8.98 / 9.01, m8 9.09 / 9.14; pooler
m1 13.10 / 13.29, m8 13.23 / 13.31; o m1 4.22 / 4.14, m8 4.40 / 4.41; unpooler m8 3.12 / 3.17 (ug1 s8 da 2 on qkv_gate:
10.07 / 10.17).
Conclusion: ruled out; the mma chain is not what keeps qkv_gate 1.6 us above its pure read.

## 2026-10-28 12:10 State at the end of the round-2 session
Deliverable: `kernels/lab/compress/c_r2.py` (module `okc_compress_cproj_v1`; build: `python3
kernels/lab/compress/build.py c_r2`): r12_round1 verbatim plus the compressed kernel on qkv_gate, o and pooler at 1
and 8 tokens and the sliced unpooler at 8 (2-7 tokens take the 8-token kernel; unpooler m1 stays on skinny's
gemv1). check_entry 134/134; claim (12:04): judge-style x1.787 / x1.777 vs r12 x1.605 / x1.594 on the m1 + m8 loads,
8.25 us saved per step's shape set, ~+3.7% on the six-load score (~x1.350 from r12's real-judge x1.3022). Not yet
seen by the real judge.
Format: 12 bits a weight (low byte + sign/3-bit exponent index in a 16-exponent window per 16-row block), escapes
0.9-1.5e-4 of the weights on the reference weights and four other seeds (max 34 entries in a block, cap 60, no
two-entry escape), exact for every weight (checked in FP64 at prepare time, GPU decoder checked bit for bit against
the reference decoder); a layer that fails any check, has a non-finite weight, a block over 60 escapes or an exponent
spread wider than the window per block (heavy tails, per-row scales inside a block) stays on r12's BF16 path.
Ruled out this round (all in this notebook): step-major plane layout (sign flips between runs), two row blocks a CTA
for x reuse, k split over clusters of 2-4 CTAs with DSMEM sums, a ring of single-group buffers, a compressed gemv for
the 1-token unpooler, two accumulators.
Modal spend this round (compress): 15 runs (2 ctest, 8 sweeps of which one failed to compile, 2 check_entry, 2
claims, 1 profile), roughly 45 minutes of H200: about $3.5 of the $25.
Next: qkv_gate is the one shape well above its pure read (9.7 us span vs 8.2): one 8-warp CTA on most SMs, 124
registers. The experiment I would run next is a register diet for the ug2 batch (x for m 1 as one uint4 a group in
lanes 0-3 only, or the two batches sharing the x registers) to get under 80 registers, then 12 warps a CTA, which
fits two CTAs a SM (2 x 12 warps x 2,560 registers) without a second wave, measured with profile.py's occupancy and stall columns. After that: give
skinny's proj_wide the decoder (pooler m32 and unpooler m16 are DRAM-bound) per the 12:06 entry.

## 2026-10-28 17:15 Round 3 (H4), resumed: how many bits these weights need, and what an 11-bit code with escapes costs
State at resume: my predecessor ran `kernels/lab/compress/c11_stats.py` (local CPU, torch.randn weights of the judge's
distribution, other values; log `lab/handoff/compress_c11_stats.log`) and wrote `kernels/lab/compress/c11fmt.py`
(11-bit encoder + reference decoder, untested), then stopped (usage limit 14:12, pause 16:25). No Modal in round 3.
Hypothesis: a BF16 weight here carries ~10.5 bits (sign 1 + exponent entropy ~2.5 + mantissa ~7); an 8-exponent window
(2-bit index of E >> 1 + e0 in the low byte: 11 bits) leaves ~1.3% of the weights outside, and those escapes, not the
main code, decide how far below 12 bits a format can go.
Experiment: c11_stats.py on the four layers (seed 5151), three pooler-shaped seeds, scaled copies (x 1e-6, 0.03, 7,
1e6), Student-t df 3, Laplace, uniform and a matrix with per-row scales 1e-2..1e2 (logspace over 4,096 rows). It
counts the entropy of the exponent, of E >> 1 and of the mantissa given the exponent, the escapes of a 4-pair window
of E >> 1 per 16-row block (window = argmax of the in-window count), the escapes per 16 x 64 group, and the honest
bits of two side-stream designs: C 16-bit patches a group + an FP32 table for the overflow (8 bytes an entry), and a
variable list (16 bits an escape + a 16-bit offset a group).
Measured (bits a weight; escape fraction; 12-bit format now = 12 + its 512-byte table a block):

| matrix | H(exp) | H(m top bit given e) | total entropy | 11-bit escapes (above / below) | C 16 / 20 / 24 slots | variable list | 12-bit now |
|---|---|---|---|---|---|---|---|
| qkv_gate 2304x8192 | 2.544 | 0.943 | 10.464 | 1.355% (0.475 / 0.881) | 11.318 / 11.334 / 11.384 | 11.232 | 12.031 |
| o 8192x1024 | 2.545 | 0.943 | 10.465 | 1.249% (0.007 / 1.242) | 11.367 / 11.359 / 11.398 | 11.215 | 12.250 |
| pooler 4096x8192 | 2.543 | 0.943 | 10.464 | 1.354% (0.476 / 0.878) | 11.322 / 11.335 / 11.382 | 11.232 | 12.031 |
| unpooler 8192x4096 (slice: same) | 2.545 | 0.943 | 10.464 | 2.486% (0.000 / 2.486) | 11.951 / 11.770 / 11.627 | 11.413 | 12.062 |
| pooler-like, seeds 1-3 | 2.543 | 0.943 | 10.464 | 1.351-1.357% | 11.32 / 11.33 / 11.38 | 11.232 | 12.031 |
| x 1e-6 / 0.03 / 7 / 1e6 | 2.543-2.546 | 0.94 | 10.464 | 1.55 / 1.83 / 2.01 / 1.23% | C 24: 11.39 / 11.41 / 11.44 / 11.38 | 11.26 / 11.31 / 11.34 / 11.21 | 12.031 |
| Student-t df 3 / Laplace | 2.765 / 2.832 | 0.96 | 10.71 / 10.78 | 3.04 / 3.40% | C 24: 11.91 / 12.15 | 11.50 / 11.56 | 12.031 |
| uniform | 2.285 | 0.706 | 9.917 | 1.100% | 11.28 / 11.32 / 11.38 | 11.192 | 12.031 |
| per-row scales 1e-2..1e2 | **4.039** | 0.975 | **12.004** | 1.756% (0.217 / 1.539) | 12.09 / 11.91 / 11.74 | 11.297 | 12.031 |

Conclusion:
- The weights carry 10.46 bits; the mantissa's top bit is nearly full (0.943 bits: 0.06 bits of redundancy, only in the
  top binades where the density falls across the binade; not worth a code). An 8-binade window cannot do better than
  ~1.25-1.36% escapes on N(0, 1/sqrt(K)): 0.8 x 2^-a below plus the Gaussian tail above, with the best 8 binades
  [2^-6.5, 2^1.5) sigma. So the side stream, not the main code, sets the bits: 16 bits an escape (10-bit position in
  the 1,024-weight group + 6-bit exponent code; sign and low byte stay in the main code) at 1.35% is 0.22 bits, i.e.
  ~11.23 bits with a variable list, ~11.33 with fixed slots. The FP32 table of the 12-bit format (8 bytes an escape)
  would cost 0.86 bits at this rate: escapes this frequent must be patches, not corrections.
- The ~12.0-bit matrix is the per-row-scales one, and the 12.0 is an artifact of counting the exponent histogram over
  the whole matrix: its rows span 13.3 octaves of scale, so the global histogram is a mixture of shifted Gaussians
  (H 4.04 bits), while inside a 16-row block the scale changes by only 10^(4 x 15 / 4095) = 1.034x and the block's own
  exponent entropy is 2.57 bits (c11_test.py, 17:20 entry). A per-block window pays the block entropy, not the global
  one. What raised its overflow in c11_stats is the window's alignment: c11_stats places windows on pairs of exponents
  (E >> 1), so a block whose scale puts the distribution half an octave off the pair grid escapes 1.8-2.5% instead of
  1.35%. The same alignment hits the whole unpooler (sigma = 1/64 = 2^-6 sits on an even exponent: 2.49%) and the x 0.03
  and x 7 copies. Fix: place the 8-exponent window at any exponent E0 and scale the block by 2^(120 - E0) (c11fmt.py
  does this), which makes every Gaussian block escape ~1.35%.
- Heavy tails (Student-t, Laplace: 3-3.4% escapes) cannot use an 8-binade code profitably; they must fall back to the
  12-bit format (per layer).
Next: test c11fmt.py (E-granular windows, C patch slots a group chosen per layer, FP32 table for the rest), then the
CUDA decoder.

## 2026-10-28 17:20 c11fmt.py (11 bits + patch slots + FP32 table) is exact on every Gaussian matrix: 11.28-11.37 bits
Hypothesis: my predecessor's c11fmt.py (written 16:25, never run) holds every weight exactly at ~11.33 bits: per
16-row block an 8-exponent window placed at any exponent E0 (block scaled by 2^(120 - E0), in-window high byte
(s << 7) | 0x3C | j2); per weight the scaled low byte (8 bits) + sign + j2 (3 words a lane a group, piece 3's fields in
the free bits 2 and 6 of the nibbles); per 16 x 64 group C 16-bit patch slots (byte offset in a warp's 1 KB high-byte
buffer << 6 | sign << 5 | code, code 1..30 -> E' >> 1 = code + 44, 31 -> zero), C chosen per layer from 16-32 to
minimise bytes; escapes beyond C in a group and unpatchable ones (subnormals, > 30 octaves below) in a per-block FP32
table (<= 60 entries, the 12-bit format's two-entry rule for inexact deltas).
Experiment: `kernels/lab/compress/c11_test.py` (new; my predecessor's test with paths fixed, a vectorised emulation,
per-block and global exponent entropy): c11_compress -> c11_verify (reference decoder + patches + table rebuilt in FP64,
every weight compared) and an FP64 emulation of the kernel's sums with two probe rows (a power of two on a table-entry
column, one on a random column). `python3 kernels/lab/compress/c11_test.py small` (seconds) and `... layers`
(results/compress_c11_test_layers.log). CPU, torch.randn weights.
Measured (bits a weight with every overhead: 11-bit planes + C slots a group + the table at its padded size):

| matrix | exact | C | escapes | patched / table entries (max a block) | E0 | bits | H(exp) global / per block |
|---|---|---|---|---|---|---|---|
| qkv_gate 2304x8192 | yes | 20 | 1.355% | 254,005 / 1,817 (39) | 114 | **11.334** | 2.54 / 2.54 |
| o 8192x1024 | yes, probes exact | 18 | 1.249% | 103,553 / 1,213 (14) | 116 | **11.352** | 2.54 / 2.54 |
| pooler 4096x8192 | yes | 20 | 1.354% | 450,901 / 3,298 (42) | 114 | **11.335** | 2.54 / 2.54 |
| unpooler rows 0-1023 (x4096) | yes, probes exact | 16 | 1.241% | 50,589 / 1,454 (48) | 115 | **11.301** | 2.54 / 2.54 |
| per-row scales 1e-2..1e2 | yes | 22 | 1.317% | 440,279 / 1,507 (40) | 108-121 | 11.365 | **4.04 / 2.54** |
| pooler-like x 0.03 / x 7 | yes | 18 / 16 | 1.245 / 1.132% | table max 38 / 58 | 109 / 117 | 11.302 / 11.280 | 2.54 / 2.55 |
| 256-row blocks x 1e-30 ... 1e30 (6 scales) | yes, probes exact | 16-22 | 1.13-1.54% | table max 25-60 | 15 ... 214 | 11.27-11.36 | 2.54 |
| zeros, +-0, subnormals, 1e-30, a 2.0 outlier mixed in | yes, probes exact | 28 | 1.313% (3 two-entry) | table max 56 | 115-116 | 11.496 | 2.54 |
| uniform | yes | 16 | 0.552% | table 0 | 113 | 11.253 | 2.28 |
| Student-t df 3, Laplace, 1/15 zeros, inf | fall back (12-bit path) | | | table > 60 for every C | | | |

Conclusion: the format is exact on every distribution that fits an 8-octave window and falls back cleanly on the
rest; on the four reference layers it stores 11.30-11.35 bits a weight against 12.03 (o 12.25) for the 12-bit format,
i.e. 5.8-7.3% fewer bytes. The E-granular window removes c11_stats' alignment penalty (unpooler 2.49% -> 1.24%; x 0.03
and x 7 copies 1.83 / 2.01% -> 1.25 / 1.13%), and the per-row-scales matrix, at 12.0 bits of global entropy, compresses
like the others (11.365) because its per-block entropy is 2.54. Patch slots cost 16 C / 1024 = 0.28-0.31 bits; a
variable list would save ~0.1 bit more but needs a per-group offset load before the patch load; not this round.
Next: the CUDA kernel (c11_part.py, module okc_compress_c11_v1): cproj_k with the decode through a 1 KB shared
buffer a warp (patches as one st.shared.u8 a lane), swept against r14 at m1/m8.

## 2026-10-28 17:25 c11proj_k v1 (11-bit decode through a 1 KB shared buffer a warp): exact, but 150 registers, slower
Hypothesis: on the GPU c11fmt stores qkv_gate / o / pooler / unpooler slice at 11.33 / 11.35 / 11.33 / 11.30 bits
(5.8-7.3% fewer bytes than r14's 12-bit planes), and cproj_k with the decode routed through a per-warp 1 KB buffer
(2 st.shared.v4 + one st.shared.u8 patch a lane + 2 ld.shared.v4, 17 integer ops for the high-byte words, 16 PRMT;
about 1.4 ops a weight against the 12-bit decoder's 0.875) still runs at the 12-bit kernel's pace, so the 6% fewer bytes
show as -0.35 us on qkv_gate and -0.6 us on pooler at m1/m8.
Experiment: `kernels/lab/compress/ck11.py` (built by build_r3.py: r14_round2 verbatim + c11fmt + c11_part with module
okc_compress_c11_v1; nothing routed). `MODAL_PROFILE=rajatdandekar python3 harness/sweep.py lab/compress/ck11 --only
m1,m8 --pairs 6` (results/sweep_20261028_172023_lab_compress_ck11.json, log results/compress_sweep_ck11_run1.log); then
skinny's `kernels/lab/skinny/ptxas_info.py lab/compress/ck11 C11_CUDA CMP_CUDA` (results/compress_ptxas_ck11.log).
prepare() on the H200 (reference weights): all four layers 11-bit and checked bit for bit (CPU-identical counts:
qkv_gate C 20, 1.357% escapes, 254,172 patched, 1,955 in tables, max 37 a block; o C 16, 102,004 / 3,202, max 21;
pooler C 20, 450,782 / 3,277, max 31; unpooler slice C 16, 51,061 / 1,603, max 46). Every config passed its check.
Measured (sweep-style us, 6 pairs; base = r14's config for the shape):

| shape | r14 (12-bit cmp; unpooler m1 gemv1) | best c11 (ug, s) | c11 (2, 8) | c11 (4, 4) | c11 (2, 16) | c11 (1, 4) |
|---|---|---|---|---|---|---|
| qkv_gate m1 | 8.74 | 9.83 (4, 4) | 13.53 | 9.83 | 11.13 | 18.56 |
| o m1 | 4.18 | 5.36 (1, 4) | 8.22 | 6.35 | 8.53 | 5.36 |
| pooler m1 | 12.88 | 12.97 (4, 4) | 15.77 | 12.97 | 14.01 | 20.65 |
| unpooler m1 | 2.66 | 3.62 (2, 16) | 4.03 | 4.77 | 3.62 | 9.74 |
| qkv_gate m8 | 9.24 | 10.37 (4, 4) | 14.18 | 10.37 | 12.45 | 19.07 |
| o m8 | 4.25 | 4.77 (1, 4) | 8.42 | 6.33 | 8.73 | 4.77 |
| pooler m8 | 12.94 | **12.90** (4, 4) | 15.66 | 12.90 | 14.17 | 20.66 |
| unpooler m8 | 2.91 | 4.04 (4, 8) | 4.25 | 4.95 | 4.47 | 9.84 |

ptxas: c11proj_k<2, 8> 150 registers (12-bit cproj_k<2, 8>: 124), <2, 4> 156 (126-128), <4, 4> 238 (208), <2, 16>
128 (capped by 512 threads), no spills anywhere.
Conclusion: the decode is exact on the GPU (prepare's bit-for-bit checks and every output check pass), but v1 loses
on every shape but pooler m8 (a tie). The cause is visible in ptxas: 150 registers at 8 warps put one CTA on an SM
instead of two (65,536 / (256 x 150) = 1.7), so qkv_gate's 144 CTAs run in two waves (13.5 us vs 8.7) and o's 512 CTAs
in four; only the 4-warp, 4-group shape (238 registers, still two CTAs an SM) keeps the 12-bit kernel's occupancy and
it ties on pooler. The extra ~26 registers are the second group's high-byte words and read-back words, live at the
same time as the next batch's loads. Not a verdict on the format yet: occupancy has to match first.
Next: v2 (ck11b, module okc_compress_c11_v2): __launch_bounds__ minimum blocks (2 at 8 warps caps at 128 registers),
an option to run the shared-memory round trip one group at a time (seq 1), 32-bit load offsets.

## 2026-10-28 17:30 c11proj_k v2 (registers capped at 128): 11 bits win pooler m1/m8 by ~0.33 us, lose qkv_gate, o, unpooler
Hypothesis (17:25 next): with __launch_bounds__(256, 2) the 11-bit kernel keeps two 8-warp CTAs an SM like the 12-bit
one, and then its 5.8% fewer bytes show: pooler -0.6 us, qkv_gate -0.35 us at m1/m8, minus whatever the shared-memory
round trip costs.
Experiment: `kernels/lab/compress/ck11b.py` (module okc_compress_c11_v2: template MINB for the launch bounds; SEQ 1 =
each group's round trip on its own, two __syncwarp a group instead of a batch; 32-bit load offsets).
ptxas (skinny's ptxas_info.py, results/compress_ptxas_ck11b.log): <2, 8, minb 2> 126 registers (seq 0 and 1), <2, 4,
minb 4> 126, <2, 16> 126, <4, 4, minb 2> 220, <1, 8, minb 3> 77, all without spills; <4, 4, minb 3, seq 1> 168 with 220
bytes of spills. `harness/sweep.py lab/compress/ck11b --only m1,m8 --pairs 6`
(results/sweep_20261028_172637_lab_compress_ck11b.json, log results/compress_sweep_ck11b_run1.log). All checks pass.
Measured (sweep-style us, 6 pairs; c11 (ug, s, minb, seq)):

| shape | r14 (12-bit cmp; unpooler m1 gemv1) | c11 (2, 8, 2, 0) | c11 (2, 8, 2, 1) | c11 (2, 4, 4, 0 / 1) | c11 (4, 4, 2, 0) | c11 (2, 16, 1, 0) |
|---|---|---|---|---|---|---|
| qkv_gate m1 | **8.69** | 9.60 | 9.34 | 12.35 / 12.32 | 9.73 | 11.85 |
| o m1 | **4.13** | 5.51 | 5.45 | 4.68 / 4.37 | 5.95 | 8.49 |
| pooler m1 | 12.81 | 12.62 | **12.47** | 15.24 / 14.88 | 12.94 | 14.20 |
| unpooler m1 | **2.65** | 4.19 | 4.31 | 6.26 / 6.13 | 4.65 | 3.68 |
| qkv_gate m8 | **9.05** | 9.99 | 9.72 | 12.93 / 12.26 | 10.16 | 12.77 |
| o m8 | 4.45 | 5.78 | 5.57 | **4.40** / 4.48 | 6.33 | 8.98 |
| pooler m8 | 13.00 | 12.85 | **12.67** | 15.02 / 14.80 | 12.80 | 14.25 |
| unpooler m8 | **2.94** | 4.20 | 4.26 | 6.39 / 6.20 | 4.96 | 3.84 |

Conclusion: with the occupancy fixed (126 registers, two CTAs an SM) the 11-bit kernel beats r14 on the pooler only:
-0.34 us at m1 and -0.33 at m8 (2.6%), seq 1 a little ahead of seq 0 (0.15-0.18 us) in both. The bytes alone are worth
~-0.6 us there (50.3 -> 47.5 MB at ~4.7 TB/s), so the round trip through shared memory costs about half the gain on the
largest layer and more than all of it elsewhere: qkv_gate +0.65 us (144 CTAs, one 8-warp CTA on most SMs: the decode
latency is the least hidden, as in round 2), o +0.24 at m1 (tie at m8, 4.40 vs 4.45), the 64-CTA unpooler slice
+0.9-1.0 us (its read is mostly fixed cost, and a 16-warp CTA's decode chain sits on it). So the decoder this design
needs, about 1.4 ops a weight with a dependent st.shared -> __syncwarp -> st.shared.u8 -> __syncwarp -> ld.shared chain
a group, does not hide under the stream except where two CTAs an SM and a 47-50 MB read leave the most slack, in line
with measure's 14:05 warning (+0.2 us of decode a shape removes ~40% of the 11-bit gain).
Next: c_r3 = r14 + c11 (2, 8, 2, 1) on the pooler at 1-8 tokens only (module okc_compress_c11_v3, one instantiation;
prepare compresses only the pooler at 11 bits); check_entry, IO account, claim against r14.

## 2026-10-28 17:33 c_r3 (pooler at 1-8 tokens on 11 bits): check 134/134, IO account, claim against r14
Hypothesis: from ck11b, the 11-bit pooler (c11 (2, 8, minb 2, seq 1)) beats r14's 12-bit cproj_k by ~0.3 us at m1 and
m8, reading 0.71 x W16 from DRAM instead of 0.75.
Experiment: `kernels/lab/compress/c_r3.py` = r14_round2 verbatim (all eight modules under their names and sources) +
c11fmt + c11_part (one new module, okc_compress_c11_v3: the v2 template, one instantiation <2, 8, 2, 1>, and the
decoder); built by `python3 kernels/lab/compress/build_r3.py c_r3`. CONFIG = r14's + ("pooler", 1) and ("pooler", 8) on
c11 (2, 8, 2, 1); 2-7 tokens take the 8-token entry; prepare() compresses only the pooler at 11 bits (47.52 MB, 11.330
bits, C 20, table max 31 a block, bit-exact, GPU decoder = reference); if it fails, the pooler stays on r14's 12-bit
path. Saved names: _compress3_prev_prepare / _run / _default, COMPRESS3_PREV_CONFIG.
(1) `harness/check_entry.py lab/compress/c_r3`: **134/134 pass** (results/check_20261028_172848_lab_compress_c_r3.json;
loaded and prepared in 54.6 s). (2) `harness/profile.py r14_round2 lab/compress/c_r3 --only m1:pooler,m8:pooler`
(results/prof_20261028_173018_r14_round2+lab_compress_c_r3.json, $0.17), then `harness/io_account.py` (it looks for
`<stem>_<file>.csv`, which a two-file profile does not write, so I ran it on scratch copies named after each CSV).
(3) Claim: `harness/judge.py lab/compress/c_r3 r14_round2 lab/compress/c_r3 r14_round2 --only m1,m8 --pairs 15`
(results/20261028_173034_lab_compress_c_r3+r14_round2+lab_compress_c_r3+r14_round2.json, wall 98 s): nine tests pass
in all four listings, all checks ok.
Measured, IO account (W16 = 67.1 MB; per shape, the one kernel):

| shape, kernel | judge-style us (profile) | DRAM / W16 | L2->SM / W16 | L1 loads / W16 | DRAM % | L1 % | top stalls |
|---|---|---|---|---|---|---|---|
| pooler m1, r14 cproj_k<2,8> (124 regs) | 14.03 | 0.75 | 0.77 | 0.88 | 68 | 13 | long_scoreboard 68, wait 9 |
| pooler m1, c_r3 c11proj_k<2,8,2,1> (126 regs) | **13.31** | **0.71** | 0.73 | 0.85 | 66 | 31 | long_scoreboard 56, wait 13 |
| pooler m8, r14 | 14.30 | 0.75 | 0.91 | 1.77 | 67 | 25 | long_scoreboard 68, wait 9 |
| pooler m8, c_r3 | **13.81** | **0.71** | 0.84 | 1.73 | 66 | 45 | long_scoreboard 58, wait 12 |

Measured, claim (judge-style us; x = speedup_judge with its 95% CI):

| shape | SGLang | c_r3 #1 | r14 #1 | c_r3 #2 | r14 #2 |
|---|---|---|---|---|---|
| pooler m1 | 20.95 | **13.95** (x1.504, 1.505-1.530) | 14.28 (x1.480, 1.488-1.540) | **13.67** (x1.537, 1.542-1.571) | 14.04 (x1.472, 1.466-1.498) |
| pooler m8 | 21.13 | **13.80** (x1.520, 1.457-1.558) | 14.29 (x1.482, 1.484-1.515) | **13.72** (x1.541, 1.546-1.606) | 14.57 (x1.457, 1.451-1.518) |
| qkv_gate m1 (same code) | 14.30 | 10.38 | 10.00 | 9.90 | 10.10 |
| o m1 (same code) | 6.90 | 5.04 | 5.43 | 5.36 | 5.39 |
| unpooler m1 (same code) | 7.08 | 3.65 | 3.93 | 3.86 | 3.79 |
| qkv_gate m8 (same code) | 14.19 | 10.51 | 10.44 | 10.55 | 10.25 |
| o m8 (same code) | 6.69 | 5.49 | 5.63 | 5.50 | 5.47 |
| unpooler m8 (same code) | 7.18 | 4.05 | 4.29 | 4.03 | 4.28 |
| load decode 1 / verify 1 | | 1.624 / 1.955 | 1.613 / 1.943 | 1.633 / 1.970 | 1.601 / 1.918 |
| m1 + m8 loads, judge-style | | **x1.7818** | x1.7706 | **x1.7936** | x1.7520 |

Conclusion: the 11-bit pooler is faster in both listings, -0.33 / -0.37 us at m1 and -0.49 / -0.84 us at m8 (means
-0.35 and -0.67; intervals apart in listing 2, overlapping in listing 1); the eight shapes on identical code moved by up
to 0.39 us (o m1), so read the pooler's gain as ~0.35-0.5 us a shape, ~2.5-3.5%. On the two loads x1.787 vs x1.761
(+1.5%), of which the pooler explains ~+1.3% (0.35 + 0.67 us of 37-39 us a load); on six loads ~+0.4% (x1.3940 ->
~x1.400 if it carries to the real judge). The mechanism shows in the counters: DRAM / W16 0.75 -> 0.71 (11.33 / 16 =
0.708, so the stream is now the planes, the 20 patch slots a group and the tables, nothing else), long_scoreboard 68 ->
56-58%, and L1 throughput 13 -> 31% (m1) and 25 -> 45% (m8): the shared-memory round trip of the decode is the new cost,
visible as "wait" 9 -> 12-13% and not_selected 4-5%.

## 2026-10-28 17:41 v4: the shared-memory round trip prepared one batch ahead (seq 2): much slower, ruled out as built
Hypothesis: the round trip (st.shared -> __syncwarp -> st.shared.u8 -> __syncwarp -> ld.shared) sits in front of
every batch's mma.sync; if a batch's sign/index words and patch slots (P) are loaded one batch ahead of its low bytes
and x (M), and its high-byte words are written and patched in a second buffer set one batch before they are read, the
chain overlaps the previous batch's mma and the decode cost (~0.3 us on pooler, ~1 us on qkv_gate, from 17:30) shrinks.
Experiment: module okc_compress_c11_v4 (ck11c.py): SEQ 2 path in c11proj_k (two 1 KB buffer sets a group a warp;
P11 = 3 words + slot, M11 = 2 uint4 W + 2 uint4 x; prologue P0 M0 P1 M1, prep 0, P2; per pair of batches: prep i+1,
mma i, load M i+2 / P i+3, prep i+2, mma i+1, load M i+3 / P i+4), used when a warp's batches are even and >= 2.
ptxas: <2, 8, 2, 2> 128 registers, <2, 4, 4, 2> 128, no spills; 39 KB static shared memory at 8 warps.
`harness/sweep.py lab/compress/ck11c --only m1,m8 --pairs 6` (results/sweep_20261028_173833_lab_compress_ck11c.json);
all checks pass.
Measured (sweep-style us): seq 2 against seq 1 at the same (ug, s, minb): qkv_gate m1 12.97 vs 9.42 (r14 8.90), m8
13.97 vs 9.64; pooler m1 15.36 vs 12.71 (r14 12.78), m8 15.51 vs 12.46 (r14 13.01); o m1 (2, 4) 5.21 vs 4.32; unpooler
m8 5.75 vs 4.36. UG 1 and UG 4 pipelines were worse still (17-22 us on the K-8192 layers).
Conclusion: as built, the pipeline costs 2.6-4 us. Two candidate reasons: P(i+2) is issued only half a batch before
its prep in the first pair (one extra DRAM wait a warp at the start), and the W loads are plain `asm`/__ldcs, which
the compiler may sink towards their use, so a prefetch two batches ahead need not stay ahead. Not adopted; the
claimed c_r3 keeps seq 1. Same sweep: seq 1 again beat r14 on pooler (m1 12.71 vs 12.78, m8 12.46 vs 13.01) and lost
qkv_gate (9.42 vs 8.90, 9.64 vs 9.42) and o.
Next: v5 = the same code with every W-stream load as `asm volatile` (issued where written), seq 1 and seq 2.

## 2026-10-28 17:47 v5 (volatile W loads) and v6 (maximum shared-memory carveout): neither rescues seq 2; v6 hurts all
Hypothesis: (v5) seq 2 is slow because the compiler sinks the prefetches of P and M next to their use; issuing every
W-stream load as `asm volatile` pins them where written. (v6) seq 2 needs 39 KB of static shared memory a CTA at
8 warps, so two CTAs an SM need a carveout of >= 78.6 KB; if the driver keeps a smaller one, one CTA an SM runs
(v1's occupancy loss again); setting cudaFuncAttributePreferredSharedMemoryCarveout = MaxShared for every
instantiation in prepare() would restore two.
Experiment: module okc_compress_c11_v5 (ck11d.py: ldcs_v4 / ldcs_u32 / ldcs_u16 as asm volatile) and v6 (ck11e.py: v5
+ c11init(), called once in prepare()). ptxas (results/compress_ptxas_ck11d.log): unchanged, 126 / 128 registers, no
spills. `harness/sweep.py lab/compress/ck11d --only m1,m8 --pairs 6` (results/sweep_20261028_174235_lab_compress_ck11d.json)
and `... ck11e ...` (results/sweep_20261028_174605_lab_compress_ck11e.json); all checks pass.
Measured (sweep-style us; seq 1 / seq 2 at (2, 8, minb 2); r14's cmp in the same run):

| shape | r14 (v5 run) | v5 seq 1 / seq 2 | r14 (v6 run) | v6 seq 1 / seq 2 |
|---|---|---|---|---|
| qkv_gate m1 | 8.84 | 9.45 / 12.98 | 8.75 | 12.14 / 13.52 |
| pooler m1 | 12.86 | **12.67** / 15.37 | 12.85 | 15.09 / 15.58 |
| o m1 (2, 4, minb 4) | 4.09 | 4.41 / 5.40 | 4.22 | 4.88 / 5.31 |
| qkv_gate m8 | 9.17 | 9.86 / 13.92 | 8.95 | 15.08 / 16.05 |
| pooler m8 | 13.26 | **12.83** / 15.59 | 13.17 | 16.33 / 18.57 |
| unpooler m8 | 3.24 | 4.17 / 5.88 | 3.16 | 5.05 / 6.49 |

Conclusion: (v5) pinning the loads changes nothing measurable (seq 1 pooler 12.67 / 12.83 against 12.71 / 12.46 in
v4's run; seq 2 still +2.7 us), so the prefetches were not being sunk. (v6) the maximum carveout makes every
configuration slower, seq 1 by 2.4-6 us: these kernels need the L1 (x is read through it, 2 uint4 a lane a group, and
the round trip's buffers live beside it), so a carveout chosen for shared memory costs more than it gives. Ruled out:
the carveout attribute for this kernel family. What makes seq 2 slow is still open (the second buffer set doubles the
shared memory a warp touches, 2 KB a group in flight; a guess, not measured). The claimed c_r3 (seq 1, default
carveout, plain __ldcs) stands; in this run's same-container comparison seq 1 again beat r14 on the pooler by 0.19 /
0.43 us.

## 2026-10-28 17:50 How skinny's 16-32 token kernels can adopt the 11-bit format (and what to watch)
The format and its checks are in `kernels/lab/compress/c11fmt.py` (pure torch: `c11_compress`, `c11_verify`,
`c11_decode_ref`, `c11_entries`); the device code in `kernels/lab/compress/c11_part.py` (`hwords`, `patch_val`,
`put_hwords`, `mma_group`, `c11dec_k`; Python `c11_layer`). c_r3.py shows the whole section pasted after r14.
prepare() (per BF16 layer, the unpooler's 8,192 rows in full):
1. `planes, info = c11_compress(w)`; planes = (WL, WN, WE, TAB) or None (heavy tails, non-finite weights, a block
   over 60 table entries: stay on your 12-bit planes). WL [nbk, G, 2, 32, 4] int32 (L01, L23 as in the 12-bit wc's first
   two uint4: the scaled low bytes), WN [nbk, G, 3, 32] int32 (three sign/index words a lane), WE [nbk, G, C] int16 (C
   patch slots a group, C in 16-32 chosen per layer; lane i reads slot i), TAB [nbk, TW] int32 with the 12-bit table's
   layout (word 0 count, 1 the FP32 scale = 2^(E0 - 120), 2-6 row offsets, 7 E0, then (row << 13 | k, FP32 delta)
   pairs, <= 60 entries). TW <= 128: pad TAB to 128 columns (`torch.nn.functional.pad(TAB, (0, 128 - TW))`) and your
   epilogue, table copy and escape-x staging run unchanged (the entries and scale mean the same thing).
2. Check as `c11_layer` does: `c11_verify(w, planes)` (every weight rebuilt in FP64) and your module's decoder against
   `c11_decode_ref` (copy `c11dec_k`; ~0.05 s a layer); fall back per layer.
Kernel (cw2_k at 16 tokens, cpx_k at 32): per group and row block a lane loads `L01 = wl4[((rb * G + grp) * 2) * 32 +
lane]`, `L23 = ... + 32`, `n_c = wn[((rb * G + grp) * 3 + c) * 32 + lane]` (c 0-2) and, if lane < C, `e =
we[(rb * G + grp) * C + lane]` (u16): 12 registers a row block a group, as many as the 12-bit planes' 3 uint4. Decode:
`put_hwords(buf_rb, n0, n1, n2, lane)` into a 1 KB buffer per row block per warp (2 KB a warp for cw2's two row blocks),
`__syncwarp()`, `if (e) ((uint8_t*)buf_rb)[e >> 6] = patch_val(e)`, `__syncwarp()`, then `H0 = buf_rb[lane]`, `H1 =
buf_rb[32 + lane]` and piece j's four A registers are `prmt(Lw, Hw, 0x5140)`, `prmt(Lw, Hw, 0x7362)` for the (L, H)
word pairs (L01.x, H0.x), (L01.y, H0.y) [piece 0], (L01.z, H0.z), (L01.w, H0.w) [1], (L23.x, H1.x), (L23.y, H1.y) [2],
(L23.z, H1.z), (L23.w, H1.w) [3], exactly as `mma_group`; each decoded piece then feeds all MT token tiles, so the
round trip is paid once per 2 (16 tokens) or 4 (32 tokens) mma.sync instead of once per one. A lane writes only its
own two slots, so the next batch can reuse the buffer without a third barrier; the patch byte must sit between the
two `__syncwarp`.
What to watch, from my four sweeps at 1-8 tokens:
- Registers decide it. v1 at 150 registers (one 8-warp CTA an SM) lost up to 2x; with `__launch_bounds__(threads,
  minblocks)` capping at 126-128 registers and no spills, the same code won on the pooler. Check ptxas_info first.
- Do not raise the shared-memory carveout: MaxShared made every configuration 2-6 us slower (v6, 17:47).
- One group's round trip at a time (seq 1) beat both groups of a batch together by 0.15-0.2 us; preparing a batch
  ahead into a second buffer (seq 2) lost 2.6-4 us (cause open).
- Expectation: 67 MB layers read 47.5 MB instead of 50.3 MB (-0.6 us at the marginal rate if the decode were free). At
  1-8 tokens the pooler kept ~0.35-0.5 us of that with two 8-warp CTAs an SM; layouts with one CTA an SM (qkv_gate) or
  very few CTAs (the 64-CTA unpooler slice) lost. pooler m16 (cw2, 128 CTAs of 16 warps: one an SM) is therefore the
  risky one; unpooler m16 (cw2 W2(8, 2, 2): 256 CTAs, two an SM) and unpooler m32 (cpx PX(8, 2)) look most like the
  pooler case here and are the ones to try first.

## 2026-10-28 17:52 Second claim run of c_r3 (new container): the pooler gain is real but small and noisy
Experiment: the same command as 17:33 (`harness/judge.py lab/compress/c_r3 r14_round2 lab/compress/c_r3 r14_round2
--only m1,m8 --pairs 15`), results/20261028_174800_lab_compress_c_r3+r14_round2+lab_compress_c_r3+r14_round2.json; nine
tests pass in all four listings, all checks ok.
Measured (judge-style us; x = speedup_judge with CI):

| shape | SGLang | c_r3 #1 | r14 #1 | c_r3 #2 | r14 #2 |
|---|---|---|---|---|---|
| pooler m1 | 21.82 | **14.26** (x1.533, 1.531-1.567) | 14.56 (x1.505, 1.498-1.538) | 14.32 (x1.538, 1.534-1.573) | **14.14** (x1.517, 1.483-1.551) |
| pooler m8 | 21.43 | **14.12** (x1.506, 1.460-1.538) | 14.34 (x1.497, 1.484-1.540) | 14.49 (x1.496, 1.490-1.531) | **14.15** (x1.507, 1.489-1.540) |
| identical-code shapes, largest move | | unpooler m1 4.19 vs 3.74 (listing 2) | | qkv_gate m1 9.89 vs 10.55 | |
| m1 + m8 loads, judge-style | | x1.7753 | x1.7637 | x1.7810 | x1.7902 |

Over both runs (four listing pairs) the pooler moves -0.33, -0.37, -0.30, +0.18 us at m1 (mean -0.21) and -0.49, -0.84,
-0.22, +0.34 at m8 (mean -0.30), while shapes on identical code move by up to 0.45-0.66 us between listings. Judge-style
on the two loads, mean of four listings: c_r3 x1.7829, r14 x1.7691 (+0.8%, most of it the noise of the identical-code
shapes; the pooler alone explains ~+0.65% on the two loads, ~+0.2% on six).
Conclusion: in the same container the 11-bit pooler is ahead in seven of eight comparisons (four sweep pairs, four of
four claim listings in run 1 and the first of run 2), but one listing of run 2 reverses both pooler shapes, so the gain
is ~0.2-0.3 us a shape, at the edge of what two listings resolve (measure 10:35: weight placement alone moves a shape
by up to 5.7%). A placement-averaged A/B (measure's ab.py --copies 4) is running to settle it.

## 2026-10-28 17:58 Placement-averaged A/B (measure's ab.py --copies 4), and the round-3 state (final entry)
Experiment: `kernels/lab/measure/ab.py lab/compress/c_r3 lab/compress/c_r3 r14_round2 r14_round2 --only
m1:pooler,m8:pooler,m1:qkv_gate --pairs 15 --copies 4` (results/ab_20261028_174952_...json, 48 s) and `... c_r3 r14 c_r3
r14 c_r3 r14 --only m1:pooler,m8:pooler --pairs 20 --copies 4` (results/ab_20261028_175522_...json, 50 s): every
repetition replays every listing on the same input in alternating order, each listing averaged over 4 weight copies.
Measured (speed vs r14, mean over listings, +/- 2 standard errors; raw replay medians in us):

| shape | A/B 1 (2 + 2 listings) | A/B 2 (3 + 3 listings) | raw c_r3 / r14 (A/B 2) |
|---|---|---|---|
| pooler m1 | +0.82% +/- 1.80 | +0.72% +/- 1.47 | 18.06, 18.06, 18.34 / 18.27, 18.24, 18.42 |
| pooler m8 | +2.65% +/- 3.10 | **+2.55% +/- 1.47** | 18.14, 18.30, 18.26 / 18.59, 18.62, 18.51 |
| qkv_gate m1 (same code, control) | -1.02% +/- 3.57 | | |

Conclusion of the round (H4, fewer than 12 bits per weight, losslessly):
- Format (c11fmt.py): 11 bits a weight (scaled low byte + sign + 2-bit index of E >> 1 in an 8-exponent window placed at
  any exponent per 16-row block) + 16-bit patch slots per 16 x 64 group + a per-block FP32 table. With every overhead:
  pooler 11.330 bits (47.52 MB; r14's 12-bit planes 12.031), qkv_gate 11.333, o 11.352, unpooler slice 11.299; escapes
  1.25-1.36% of the weights (the floor of any 8-octave window on N(0, 1/sqrt(K))), 99.3% of them patches (C 16-20 slots
  a group), 0.7% in the table (max 21-46 entries a block of 60); bit-exact on the reference weights, other seeds,
  scales 1e-30 to 1e30, per-row scales, zeros/subnormals/outliers mixed in; Student-t, Laplace, 1/15 zeros and inf
  fall back per layer. The 12.0-bit "outlier" was the per-row-scales matrix measured globally (per block: 2.54 bits).
- Kernel: decoding the patches needs a shared-memory round trip a group (write 32 B of high bytes a lane, one byte
  patch a slot, read back), ~1.4 integer ops a weight with a dependent st.shared -> st.shared.u8 -> ld.shared chain.
  It pays only on the pooler (two 8-warp CTAs an SM, 47-50 MB): c_r3 routes pooler m1-m8 to it (check_entry 134/134;
  DRAM / W16 0.75 -> 0.71; pooler m8 -0.3 us, +2.5% +/- 1.5 in the placement-averaged A/B; m1 -0.15 us, +0.7% +/- 1.5,
  not resolved). Claim runs (two containers, judge-style, m1 + m8 loads): c_r3 x1.782 / x1.794 / x1.775 / x1.781 vs
  r14 x1.771 / x1.752 / x1.764 / x1.790. Worth ~+0.2% on six loads: small; the coordinator's call whether one more
  module and a 48 MB copy of the pooler are worth it.
- Ruled out (this round): 150-register c11 (one CTA an SM: up to 2x slower); preparing the next batch's buffer ahead
  (seq 2: +2.6-4 us, cause open; not load sinking: volatile loads change nothing; no local memory in the SASS); the
  MaxShared carveout (all configs 2-6 us slower: these kernels need L1); 11 bits on qkv_gate (+0.5-0.65 us: one 8-warp
  CTA on most SMs, decode latency exposed), o (+0.1-0.25 at m1, tie at m8) and the 64-CTA unpooler slice (+0.9 us);
  FP32 corrections for 1.35% escapes (0.86 bits) and a lane-local register patch (16-24 select ops a patch, worse than
  the round trip on paper).
- Modal (round 3, compress): 5 sweeps, 1 check_entry, 1 profile ($0.17), 2 claim runs, 2 A/B runs on the H200 (~25
  minutes in all) and 5 CPU containers (4 ptxas reports, 1 SASS dump): about $2 of the $25.
Next: (1) skinny's unpooler m16 / m32 on the 11-bit planes (17:50 entry): the decode is shared by 2-4 token tiles there.
(2) For 1-8 tokens, a patch path without the shared-memory round trip on the critical path that actually works (the
seq 2 idea, understood first with a microbenchmark), or a variable-length patch list (11.23 bits, -0.1 bit more). (3)
qkv_gate needs more warps an SM than 144 CTAs give (k split over a cluster of 2: 288 CTAs) before any sub-12-bit
decode can hide there.

## 2026-10-28 18:01 v7: patches as XOR deltas (seq 3), the high-byte words never leave registers: a little faster
Hypothesis: the round trip writes and reads 32 B of high bytes a lane a group although only ~14 bytes a group change.
An escape's main-code high byte is always (s << 7) | 0x3C (j2 = 0), so its patch is an XOR with a sign-free byte
(0x3C ^ (code + 0x2C), or 0x3C for a zero). Keep per warp a zeroed 1 KB buffer a group: the lanes holding a patch write
its delta byte, every lane reads its 32 bytes of deltas and XORs them into the words it built in registers, the patch
lanes clear their byte. Shared-memory traffic falls from 2 st.shared.v4 + 1 st.shared.u8 + 2 ld.shared.v4 to 2
st.shared.u8 + 2 ld.shared.v4 a lane, and the 17-op high-byte build comes off the chain (it overlaps the smem ops).
Experiment: module okc_compress_c11_v7 (ck11f.py, SEQ 3 in cmma11, buffers zeroed once at kernel start; a third
__syncwarp only for one-group batches, where consecutive groups share a buffer). `harness/sweep.py lab/compress/ck11f
--only m1,m8 --pairs 8` (results/sweep_20261028_175911_lab_compress_ck11f.json); all checks pass.
Measured (sweep-style us, 8 pairs, same container):

| shape | r14 cmp | c11 (2, 8, 2) seq 1 | seq 3 | c11 (2, 4, 4) seq 1 / seq 3 |
|---|---|---|---|---|
| qkv_gate m1 | 9.04 | 9.19 | 9.14 | 12.00 / 12.30 |
| qkv_gate m8 | 9.62 | 9.55 | **9.38** | 12.20 / 12.47 |
| pooler m1 | 12.79 | 12.78 | **12.72** | 14.76 / 15.62 |
| pooler m8 | 13.19 | 12.98 | **12.80** | 14.70 / 14.92 |
| o m1 | **4.07** | 5.35 | 5.24 | 4.21 / 4.26 |
| o m8 | **4.43** | 5.60 | 5.48 | 4.56 / 4.48 |
| unpooler m1 / m8 | **2.52 / 2.96** | 3.80 / 4.09 | 3.93 / 4.27 | 5.85 / 6.34 |

Conclusion: seq 3 is 0.05-0.18 us ahead of seq 1 at (2, 8) on qkv_gate and pooler, and in this container qkv_gate m8
(-0.24 us) and pooler m8 (-0.39) beat r14; qkv_gate m1 is a tie (+0.10), o and the unpooler still lose. This
container's r14 ran qkv_gate ~0.3 us slower than earlier ones, so qkv_gate m8 needs the placement-averaged A/B before
it counts. Next: c_r3b (module v8: seq 3 on pooler m1 / m8 and qkv_gate m8; prepare() also checks a decoder that runs
the XOR path, c11decx_k, bit for bit), check_entry, ab.py --copies 4 (three listings each), claim.

## 2026-10-28 18:04 c_r3b (seq 3 on pooler m1 / m8 + qkv_gate m8): check 134/134; A/B drops qkv_gate m8
Experiment: `kernels/lab/compress/c_r3b.py` (build_r3.py c_r3b; module okc_compress_c11_v8 = v7 + c11decx_k, the
XOR-path decoder, checked bit for bit against c11_decode_ref in prepare() next to c11dec_k). prepare() compresses
qkv_gate (26.74 MB, 11.333 bits) and pooler (47.52 MB, 11.330) at 11 bits. `harness/check_entry.py lab/compress/c_r3b`:
**134/134** (results/check_20261028_180148_lab_compress_c_r3b.json; prepared in 65.3 s). `kernels/lab/measure/ab.py
lab/compress/c_r3b r14_round2 (x3) --only m1:pooler,m8:pooler,m8:qkv_gate --pairs 20 --copies 4`
(results/ab_20261028_180214_...json).
Measured (speed vs r14, mean of three listings +/- 2 SE; raw replay medians, us):

| shape | c_r3b vs r14 | raw c_r3b | raw r14 |
|---|---|---|---|
| pooler m1 | +2.54% +/- 3.01 (one r14 listing noisy) | 18.02, 18.18, 18.08 | 18.38, 18.42, 18.45 |
| pooler m8 | **+2.04% +/- 1.47** | 18.02, 18.21, 17.98 | 18.43, 18.34, 18.43 |
| qkv_gate m8 | **-2.80% +/- 2.60** | 14.70, 14.77, 14.62 | 14.50, 14.54, 14.37 |

Conclusion: qkv_gate m8 on 11 bits is slower once placement is averaged (+0.23 us; the sweep's -0.24 was one
placement), so it is dropped: c_r3c = c_r3b with only the pooler routed (identical CUDA, same module). The pooler on
seq 3: m1 -0.32 us, m8 -0.33 us (raw), against c_r3's seq 1 -0.16 / -0.31 in the same kind of A/B.

## 2026-10-28 18:10 c_r3c (pooler m1-m8 on 11 bits, XOR-delta decode): check, A/B against c_r3 and r14, IO account, claim
Experiment: `kernels/lab/compress/c_r3c.py` (build_r3.py c_r3c; sha1 dfd868c6) = r14_round2 verbatim + c11fmt + the
v8 section (module okc_compress_c11_v8, CUDA identical to c_r3b's: one instantiation c11proj_k<2, 8, minb 2, seq 3>,
c11dec_k, c11decx_k; saved names _compress3_prev_* / COMPRESS3_PREV_CONFIG). Routes ("pooler", 1) and ("pooler", 8);
2-7 tokens take the 8-token entry; prepare() compresses only the pooler at 11 bits and checks the planes in FP64, the
overwrite decoder and the XOR decoder bit for bit; any failure leaves the pooler on r14's 12-bit path.
(1) `harness/check_entry.py lab/compress/c_r3c`: **134/134** (results/check_20261028_180353_lab_compress_c_r3c.json;
the first launch died at Modal's mount on router's edits, relaunched). (2) `ab.py lab/compress/c_r3c lab/compress/c_r3
r14_round2 (x2) --only m1:pooler,m8:pooler --pairs 20 --copies 4` (results/ab_20261028_180442_...json). (3)
`harness/profile.py r14_round2 lab/compress/c_r3c --only m1:pooler,m8:pooler` (results/prof_20261028_180822_...json) +
io_account.py. (4) Claim: `harness/judge.py lab/compress/c_r3c r14_round2 lab/compress/c_r3c r14_round2 --only m1,m8
--pairs 15` (results/20261028_180600_lab_compress_c_r3c+r14_round2+lab_compress_c_r3c+r14_round2.json): nine tests pass
in all four listings, all checks ok.
Measured, A/B (speed vs r14, mean of two listings +/- 2 SE): pooler m1 c_r3c **+2.60% +/- 2.00**, c_r3 +2.04% +/- 2.00;
pooler m8 c_r3c **+2.86% +/- 2.40**, c_r3 +2.47% +/- 2.40 (raw medians m1 17.82 / 18.08, 17.94 / 17.97 vs r14 18.22 /
18.34; m8 17.97 / 18.29, 18.10 / 18.06 vs 18.43 / 18.45): seq 3 and seq 1 are the same within noise, both ~0.3 us ahead.
Measured, IO account (W16 = 67.1 MB):

| shape, kernel | judge-style us (profile) | DRAM / W16 | L2->SM / W16 | L1 loads / W16 | DRAM % | L1 % | top stalls |
|---|---|---|---|---|---|---|---|
| pooler m1, r14 cproj_k<2,8> | 13.82 | 0.75 | 0.77 | 0.88 | 70 | 13 | long_scoreboard 67, wait 10 |
| pooler m1, c_r3c c11proj_k<2,8,2,3> | **13.15** | **0.71** | 0.73 | 0.85 | 63 | 26 (seq 1: 31) | long_scoreboard 58, wait 11 |
| pooler m8, r14 | 14.21 | 0.75 | 0.91 | 1.77 | 69 | 27 | long_scoreboard 69, wait 10 |
| pooler m8, c_r3c | **13.41** | **0.71** | 0.84 | 1.73 | 67 | 40 (seq 1: 45) | long_scoreboard 58, wait 11 |

Measured, claim (judge-style us; x = speedup_judge with CI):

| shape | SGLang | c_r3c #1 | r14 #1 | c_r3c #2 | r14 #2 |
|---|---|---|---|---|---|
| pooler m1 | 20.81 | **13.71** (x1.512, 1.464-1.523) | 14.02 (x1.499, 1.463-1.516) | **13.60** (x1.524, 1.504-1.566) | 14.11 (x1.473, 1.430-1.505) |
| pooler m8 | 20.96 | **14.09** (x1.509, 1.479-1.559) | 14.27 (x1.470, 1.429-1.480) | **13.87** (x1.503, 1.459-1.551) | 14.26 (x1.456, 1.399-1.480) |
| qkv_gate m1 / m8 (same code) | 14.45 / 14.28 | 9.99 / 10.10 | 9.69 / 10.41 | 9.89 / 10.54 | 9.84 / 10.37 |
| o m1 / m8 (same code) | 6.54 / 6.58 | 4.99 / 5.26 | 4.95 / 5.44 | 4.93 / 5.22 | 5.07 / 5.30 |
| unpooler m1 / m8 (same code) | 6.84 / 6.93 | 3.62 / 4.01 | 3.65 / 3.88 | 3.80 / 4.01 | 3.47 / 4.09 |
| load decode 1 / verify 1 | | 1.641 / 1.987 | 1.643 / 1.950 | 1.655 / 1.969 | 1.629 / 1.938 |
| m1 + m8 loads, judge-style | | **x1.8056** | x1.7901 | **x1.8049** | x1.7768 |

Conclusion: the pooler on 11 bits is ahead in both listings, -0.31 / -0.51 us at m1 and -0.18 / -0.39 at m8; over the
three claim runs (c_r3 twice, c_r3c once; six listing pairs) -0.27 us at m1 and -0.30 at m8 on average, and +2.0-2.9%
in every placement-averaged A/B: ~0.3 us a shape, ~2.2%. On the m1 + m8 loads c_r3c x1.805 vs r14 x1.783 (+1.2% in this
run, part of it noise on identical code); the pooler alone is worth ~+0.75% on these two loads, ~+0.25% on six. DRAM / W16
0.75 -> 0.71; the XOR deltas cut the decode's extra L1/shared traffic by about a quarter (L1 % +13 / +13 points over
r14 instead of +18). c_r3c supersedes c_r3 (same speed, less shared-memory traffic, both decoders checked); either can
be merged; it drops nothing from r14 (the 12-bit cproj stays for every other layer and as the pooler's fallback).

## 2026-10-28 18:12 Round 3 (compress), final state: supersedes the 17:58 summary
Deliverable: `kernels/lab/compress/c_r3c.py` (sha1 dfd868c6; build: `python3 kernels/lab/compress/build_r3.py c_r3c`):
r14_round2 verbatim (its eight modules) + one new module, okc_compress_c11_v8, which runs the pooler at 1-8 tokens on
lossless 11-bit weights. check_entry 134/134. Claim (18:10): pooler m1 13.71 / 13.60 vs r14 14.02 / 14.11 us, m8 14.09 /
13.87 vs 14.27 / 14.26; m1 + m8 loads judge-style x1.8056 / x1.8049 vs r14 x1.7901 / x1.7768. Over three claim runs and
four placement-averaged A/Bs the pooler gains ~0.3 us a shape (+2.0-2.9% in every A/B), ~+0.25% on six loads. IO
account: DRAM / W16 0.75 -> 0.71 on pooler m1 / m8. `c_r3.py` (seq 1 decode, module v3) is the same speed; keep one.
Format: 11.330 bits a weight on the pooler with every overhead (47.52 MB against r14's 12.031-bit 50.47 MB; qkv_gate
11.333, o 11.352, unpooler slice 11.299); escapes 1.25-1.36% (99.3% as 16-bit patches, 0.7% in an FP32 table of at most
46 entries a block); exact on every Gaussian-like matrix tested, per-layer fallback otherwise.
Not routed: qkv_gate (m1 +0.1-0.65 us depending on run; m8 -2.8% +/- 2.6 in the A/B), o (+0.05-0.25 us), the
unpooler slice (+0.9 us) and unpooler m1 (skinny's gemv1 stays). The decode's shared-memory step only hides where two
8-warp CTAs share an SM and the read is 47-50 MB.
Modal (round 3, compress, rajatdandekar): 6 sweeps, 3 check_entry (+1 relaunch after a mount error), 2 profiles, 3
claim runs, 4 A/B runs (+1 relaunch) on the H200, about 40 minutes in all, and 5 CPU containers (4 ptxas, 1 SASS):
about $3 of the $25.
Next: (1) skinny's unpooler m16 / m32 on these planes (17:50 entry), where one decode feeds 2-4 token tiles; (2) for
1-8 tokens, understand why preparing the next batch's buffer (seq 2) lost 2.6-4 us before trying to take the
shared-memory step off the critical path again; (3) qkv_gate needs more than one 8-warp CTA on most SMs (k split
over a cluster of 2) before any sub-12-bit decode can pay there.

## 2026-10-28 18:13 GPU test of c_r3c beyond check_entry's seed: other seeds, scales, and held-out weights through the kernel
Hypothesis: the format holds every Gaussian layer of any seed or scale at ~11.3 bits on the GPU too, and the routed
kernel is exact for held-out weights prepared from scratch (the organizers rerun top entries on held-out weights).
Experiment: `kernels/lab/compress/c11test.py lab/compress/c_r3c` (new; adapted from round 2's ctest.py): (1) the entry's
own c11_layer() on the four layers of seeds 5151, 1, 2, 3, 2026 (unpooler slice and all 8,192 rows) and o / pooler x
1e-6, 1e-2, 1e2, 1e6; (2) prepare() on the reference weights and, separately, on seed 2026, then kernel_fn on pooler
m1-m8 (normal and outlier inputs) through reference.check_implementation, with probe rows (one power of two) on columns
holding FP32 table entries and on a group with many patches, which must equal the reference exactly.
results/c11test_20261028_181112_lab_compress_c_r3c.json, log results/compress_c11test_c_r3c_run1.log.
Measured: all 29 layers 11-bit and bit-exact: 11.278-11.422 bits (seeds: qkv_gate 11.312-11.333, o 11.352-11.375,
pooler 11.330-11.338, unpooler 11.299-11.320; scaled o / pooler 11.278-11.422), escapes 1.15-1.60%, table max 14-58
entries a block (cap 60), no two-entry escapes; 0.02-0.5 s a layer. Kernel: 32/32 checks pass (16 on the reference
weights, 16 on held-out seed 2026), every probe row exact.
Conclusion: the 11-bit path generalises over seeds and scales on the GPU; the closest call is the table cap (58 of 60
on qkv_gate seed 3, which C 18 chose), and a layer that crosses it falls back to the 12-bit planes, not to an error.

## 2026-10-28 18:15 v9: XOR deltas for both groups of a batch per round trip (seq 4): slower everywhere; the round closes
Hypothesis: one pair of __syncwarp a batch instead of a group lets the two groups' shared-memory steps overlap.
Experiment: module okc_compress_c11_v9 (ck11g.py, SEQ 4 in cmma11: both groups' delta bytes, both groups' high-byte
words in registers, one barrier, both reads, one barrier, both clears). `harness/sweep.py lab/compress/ck11g --only
m1,m8 --pairs 8` (results/sweep_20261028_181356_lab_compress_ck11g.json); all checks pass.
Measured (sweep-style us; r14 cmp / seq 3 / seq 4 at (2, 8, minb 2)): qkv_gate m1 8.85 / 9.30 / 9.84, m8 9.22 / 9.57 /
10.16; pooler m1 13.40 / **12.88** / 13.29, m8 13.08 / **12.93** / 14.29; o m1 (2, 4) 4.39 / 4.53 / 4.76; unpooler m8
3.34 / 4.38 / 4.98.
Conclusion: seq 4 is 0.3-1.4 us slower than seq 3 (two groups' high-byte words and deltas live at once under the
128-register cap); ruled out. seq 3 again beat r14 on the pooler (-0.52 / -0.15 us) and lost qkv_gate. c_r3c (18:10) stays
the deliverable. Modal for the round, final: about 47 H200-minutes (7 sweeps, 3 check_entry, 2 profiles, 3 claim runs,
4 A/B runs, 1 GPU test) and 5 CPU containers: about $3.6 of the $25.

## 2026-10-28 18:23 qkv_gate / o with k split over a cluster of 2 on the 11-bit planes (coordinator 18:17): slower, ruled out
Hypothesis (coordinator 18:17): qkv_gate's 144 row blocks leave one 8-warp CTA on most SMs, so the 11-bit decode's
shared-memory step is not hidden; a cluster of 2 CTAs a row block (k split in two, partial sums added through DSMEM)
puts more warps and CTAs on each SM and takes the busiest SM from 256 to 192 groups, so the decode should hide and
qkv_gate m1 / m8 should drop below r14's 12-bit kernel (8.7-9.5 us sweep-style); o (512 row blocks, K 1,024) may gain too.
Experiment: `kernels/lab/compress/c11clu_part.py` (module okc_compress_c11clu_v1, namespace of its own): c11clu_k<UG, S,
MINB, CS> = c_r3c's kernel with the XOR-delta decode (seq 3), grid (N/16) x CS in clusters of CS through
cudaLaunchKernelEx, rank r streaming the r-th CS-th of k, ranks 1.. writing their four sums a lane into rank 0's shared
memory (map_shared_rank) between a relaxed cluster arrive at the start and arrive.release / wait.acquire at the end;
rank 0 alone copies the table, stages the escapes' x, adds the escapes and the scale and stores. Built by
`kernels/lab/compress/build_r4.py ck12` = r14_round2 verbatim + c_r3c's section verbatim + this section (prepare() puts
qkv_gate and o on 11 bits with c_r3c's checked c11_layer; nothing routed). ptxas (results/compress_ptxas_ck12.log):
<2, 4, 4, 2> and <2, 8, 2, 2> 128 registers with 12-16 bytes of spills, <2, 2, 8, 2> 128 with 32 bytes, <1, 8, 3, 2>
and <1, 4, 6, 2> 80 without spills. `harness/sweep.py lab/compress/ck12 --only m1,m8 --pairs 8`
(results/sweep_20261028_182027_lab_compress_ck12.json); all checks pass.
Measured (sweep-style us, 8 pairs, one container; c11c (ug, s, minb, cs)):

| shape | r14 (12-bit cmp) | c_r3c's c11 single CTA (2, 8, 2) seq 3 | c11c (2, 4, 4, 2) | c11c (1, 8, 3, 2) | c11c (2, 8, 2, 2) | c11c (1, 4, 6, 2) | c11c (2, 2, 8, 2) |
|---|---|---|---|---|---|---|---|
| qkv_gate m1 | **8.72** | 9.28 | 9.59 | 9.60 | 11.43 | 12.00 | |
| qkv_gate m8 | 9.47 | **9.25** | 9.84 | 9.93 | 12.14 | 12.15 | |
| o m1 | **4.11** | | 6.78 | | | 6.64 | 5.74 |
| o m8 | **4.50** | | 6.98 | | | 7.13 | 6.00 |

Conclusion: the cluster split is 0.3-0.7 us slower than the single-CTA 11-bit kernel on qkv_gate and 1.5-2.9 us slower
than r14 on o. Doubling the warps an SM (UG 1 at 80 registers: 288 CTAs x 8 warps, 17.5 warps an SM) did not help
either (9.60), and balancing the busiest SM's groups (256 -> 192) did not, so qkv_gate's 11-bit deficit is neither
too few warps to hide the decode nor the 12 doubly loaded SMs; the cluster's two barriers and the DSMEM hand-off add
~0.3 us on top. o's row blocks are short (16 groups, 8 a rank): the per-CTA fixed work dominates. Ruled out: k split
over a cluster for the 11-bit qkv_gate and o at 1-8 tokens. (qkv_gate m8 on the single-CTA kernel again reads ahead of
r14 in a sweep, 9.25 vs 9.47, as at 18:01; the placement-averaged A/B at 18:04 had it -2.8% +/- 2.6, so sweeps cannot
settle that shape.) No c_r4: nothing new routes, and c_r3c stays the deliverable. A profile of qkv_gate m8 (r14 against
the 11-bit kernel) is running to show where the time goes.

## 2026-10-28 18:27 Profile of qkv_gate m8 (r14's 12-bit kernel vs the 11-bit one): both are latency-bound at 13% occupancy
Experiment: `harness/profile.py r14_round2 lab/compress/c_r3b --only m8:qkv_gate` (c_r3b routes qkv_gate m8 to
c11proj_k<2, 8, 2, 3>; results/prof_20261028_182346_r14_round2+lab_compress_c_r3b.json) + io_account.py.
Measured:

| kernel (144 CTAs x 8 warps) | judge-style us | nsys span | DRAM MB (/ W16) | DRAM % / GB/s | L1 % | occupancy | top stalls |
|---|---|---|---|---|---|---|---|
| r14 cproj_k<2,8> (124 regs) | 10.37 | 10.69 | 28.5 (0.76) | 54 / 2,593 | 20 | 13% | long_scoreboard 56, wait 14, barrier 7 |
| 11-bit c11proj_k<2,8,2,3> (125 regs) | 10.48 | 10.34 | 26.9 (0.71) | 47 / 2,261 | 29 | 13% | long_scoreboard 46, wait 16, barrier 5 |

Conclusion: on qkv_gate both kernels stream at only 2.3-2.6 TB/s (the pooler's run at 3.2-3.3) with one 8-warp CTA on
most SMs (13% achieved occupancy): the shape is latency-bound per CTA, and the 11-bit decode's extra fixed-latency
waits (16% vs 14%) eat the 6% fewer bytes. More CTAs of the same depth (cluster split, 18:23) or more warps of half
the depth (UG 1) keep the bytes in flight an SM about the same, which is why neither helped. What would help both the
12- and the 11-bit kernel here is more bytes in flight an SM at 144 row blocks: fewer registers a batch (x held once
for M = 1, round 2's 12:10 suggestion) so that three batches or two CTAs of 8 warps fit, then the 11-bit planes on top.

## 2026-10-28 18:35 qkv_gate at 1 token with x in shared memory and three batches of W in flight: slower, ruled out
Hypothesis (from the 18:27 profile): qkv_gate is latency-bound at one 8-warp CTA an SM; at M = 1 only lanes 0-3 hold
real x, so staging the token's x in shared memory once a CTA (16 KB, one cp.async a thread at the start) frees the 8 x
registers a group and lets a warp keep three batches of W (6 groups, 8.4 KB) in flight instead of two, +50% bytes in
flight at the same register budget; the 11-bit qkv_gate m1 should drop below r14 (8.6-9.0 us sweep-style).
Experiment: module okc_compress_c11clu_v2 / v3 (ck13.py, ck13b.py; build_r4.py): c11m1_k<UG, S, MINB> (seq 3 decode,
W-only batches of 12 registers a group, three rotating batch sets, B fragments read from shared memory by lanes 0-3,
escapes' x read straight from the staged token), 115 registers, no spills, 37.4 KB of shared memory at (2, 8, 2) and
27.1 KB at (2, 4, 4); v3 also sets the carveout to 58% (132 KB) so two or four CTAs fit. `harness/sweep.py
lab/compress/ck13 --only m1 --pairs 10` (results/sweep_20261028_183027_lab_compress_ck13.json) and `... ck13b ...`
(results/sweep_20261028_183335_lab_compress_ck13b.json); all checks pass.
Measured (sweep-style us; r14 / c_r3c's c11 (2, 8, 2) seq 3 / c11m1 default carveout / c11m1 58%):
qkv_gate m1 9.04 / 9.56 / 10.96, and 8.61 / 9.30 / 11.31 in the second run; pooler m1 (c11 is the base there) 12.93 /
13.65, 12.58 / 13.73; o m1 (2, 4, 4) 4.27 / 5.25, 4.21 / 5.08.
Conclusion: three batches in flight with x in shared memory cost 1.4-2 us on qkv_gate m1 and 0.7-1.1 us on the
pooler, with or without the larger carveout (so it is not shared-memory occupancy). The likeliest cost is the start:
every CTA waits at a __syncthreads for its 16 KB of x before the first mma, and the per-group B reads join the decode's
chain. Ruled out as built. No new path pays at 1-8 tokens, so no c_r4: c_r3c (pooler m1 / m8 on 11 bits) is the
round's deliverable, verified by the coordinator at 18:17.

## 2026-10-28 18:37 Round 3 (compress), final state after the coordinator's 18:17 follow-up
- Deliverable unchanged: `kernels/lab/compress/c_r3c.py` (sha1 dfd868c6; r14 + okc_compress_c11_v8; pooler m1-m8 on
  11.330-bit lossless weights), verified by the coordinator at 18:17 for the r16 candidate. No c_r4: neither follow-up
  path pays, so nothing new routes and there is nothing to claim beside c_r3c.
- qkv_gate at 1-8 tokens stays on r14's 12-bit kernel. Tried this session, all with every check passing: the
  single-CTA 11-bit kernel (+0.1-0.65 us at m1; m8 -2.8% +/- 2.6 in the placement-averaged A/B), k split over a
  cluster of 2 (+0.3-0.7 us over the single-CTA kernel), twice the warps at half the depth (no change), x in shared
  memory with three batches of W in flight at m1 (+1.4-2 us). The profile (18:27) shows both the 12- and 11-bit kernels
  latency-bound at 13% occupancy, 2.3-2.6 TB/s; the 11-bit decode's fixed-latency chain cancels its 6% fewer bytes.
  o: every 11-bit variant is 0.1-2.9 us slower than r14.
- Tools left in kernels/lab/compress/: c11fmt.py (format), c11_part.py (single-CTA kernel, v9 with seq 1-4 and the
  experiments), c11clu_part.py (cluster and 1-token kernels), build_r3.py / build_r4.py (frozen variants), c11_test.py
  (CPU), c11test.py (GPU, held-out weights), sass_dump.py (SASS on a CPU container), c11_stats.py.
- Modal for the round: about 58 H200-minutes (10 sweeps, 3 check_entry, 3 profiles, 3 claim runs, 4 A/B runs, 1 GPU
  test; 3 launches relaunched after mount errors) and 8 CPU containers: about $4.5 of the $25.
- Next: qkv_gate needs more bytes in flight an SM at 144 row blocks without a start barrier: e.g. the 12-bit kernel's
  x registers trimmed for M = 1 (one uint4 a group in lanes 0-3) and three batches, measured first on the 12-bit planes,
  then the 11-bit ones; skinny's unpooler m16 / m32 on the 11-bit planes (17:50 entry).

## 2026-10-28 18:39 Profile: qkv_gate m1, r14's 12-bit kernel vs the 1-token 11-bit kernel with three batches in flight
Experiment: `harness/profile.py r14_round2 lab/compress/ck13p --only m1:qkv_gate` (ck13p = ck13b's module with qkv_gate
m1 routed to c11m1_k<2, 8, 2>; results/prof_20261028_183736_r14_round2+lab_compress_ck13p.json).
Measured: r14 cproj_k<2,8>: judge-style 9.84 us, nsys span 9.89, DRAM 28.4 MB at 51% of peak (2,447 GB/s), 124 regs,
13% occupancy, stalls long_scoreboard 56 / wait 15 / barrier 6. c11m1_k: judge-style 12.05, span 12.86, DRAM 26.8 MB
at 43% (2,047 GB/s), 115 regs, 13% occupancy, stalls long_scoreboard 36 / wait 16 / not_selected 6.
Conclusion: three batches in flight do cut the time warps wait on global memory (long_scoreboard 56 -> 36%), yet the
kernel streams slower; the time went to stalls outside the top three (the start __syncthreads on x, the LSU queue under
36 back-to-back loads a warp, the shared-memory B reads), not to occupancy. Finding which needs ncu --full on this
kernel: the first experiment for next round's qkv_gate work, before any further restructuring. Final round state as in
the 18:37 entry; Modal for the round now about $4.7.

## 2026-10-28 18:42 ncu --full of the 1-token three-batch kernel (qkv_gate m1): no single stall, instruction-side costs grow
Experiment: `harness/profile.py lab/compress/ck13p --only m1:qkv_gate --full --no-time --no-timeline`
(results/prof_20261028_183923_lab_compress_ck13p_details.txt).
Measured (c11m1_k<2, 8, 2>): 7.53 warp cycles per issued instruction, 2.14 active and 0.42 eligible warps a scheduler,
issue slots 20% busy; stalls per instruction: long scoreboard 2.74 (36%), wait 1.25, not selected 0.48, math pipe
throttle 0.43, no instruction 0.43, branch resolving 0.36, short scoreboard 0.35, instruction-cache miss 0.34, barrier
0.32; LG and MIO throttle ~0.
Conclusion: the third batch did take memory waits off the warps, but the three-way unrolled loop with its guards adds
instruction-fetch stalls (no instruction + I-cache miss + branch resolving ~1.1 cycles an instruction) and more
instructions, and the start barrier and shared-memory B reads add the rest: no lever big enough to fix in this round.
For next round: the same three-batch idea with a branch-free steady-state loop (peel the tails) and x kept in lanes
0-3's registers instead of shared memory, on the 12-bit planes first.

## 2026-10-28 18:43 Close of round 3 (compress)
Deliverable: c_r3c.py (pooler m1-m8 on 11 bits), verified by the coordinator. The follow-up paths for qkv_gate and o
(cluster split, 1-token kernel with three batches) are slower and not routed; no c_r4. Modal for the round, final:
about 64 H200-minutes and 8 CPU containers, about $5 of the $25.

## 2026-10-29 15:40 Round 4: 11-bit planes at 9-32 tokens (C = 32 patch slots, no table), first sweep: 16 tokens win, 32 lose
Hypothesis: at 16-32 tokens the 12-bit kernels pay twice for escapes: 4-6% more bytes than 11 bits, and an x gather per
token for every FP32 table entry (skinny s24: 1.4-1.8 us of a 32-token 67 MB shape). The 11-bit format's escapes are
patches applied in the W domain, whose cost does not grow with tokens; made with C = 32 slots a 16 x 64 group, its
tables are empty on these weights, so no gathers at all. Counted before the sweep (unpooler, 132 SMs):
- Bits (CPU, torch.randn, c11_compress with one C; scratchpad cdist.py): unpooler C 16 11.31 (table max 60 a block),
  C 20 11.33 (364 of 512 blocks hold entries), C 24 11.39 (41), C 28 11.44 (1), **C 32 11.51, no table entry**; pooler
  C 28 11.44 (8 blocks), **C 32 11.50, none**. 48.26 MB against the 12-bit planes' 50.6 MB (12.06 bits): -4.6%.
- Integer ops a lane a group (32 weights): 12-bit dec8 28 (0.875 a weight); 11-bit 33 (piece 3's word 5, per piece 1
  SHF + 2 LOP3 + 4 PRMT: the round-3 XOR step is fused into the high-byte build, h = (n & 0x83838383) ^ D, with the
  delta buffer prefilled with 0x3C and a patch writing the escape's new high byte) + the patch step (pbyte, a
  predicated st.shared.u8, 2 ld.shared.v4, the reset st.shared.u8: ~8) = ~1.28 a weight, shared by 2 (16 tokens) or
  4 (32 tokens) token tiles: ~5.1 / ~2.6 ops an mma.sync against 12-bit's 3.5 / 1.75.
- Bytes an SM: W from DRAM 366 KB (12-bit 383); x through L1 248 KB at 16 tokens (each warp both row blocks, one x),
  496 KB at 32 (pair kernel); shared memory: 12-bit cw2 0, cpx 993 KB (x swap); the 11-bit patch step adds 248 KB
  (1 KB a row block a group) to either.
Design (`kernels/lab/compress/c4_part.py`, module okc_compress_c4_v1, built on r17_round3 verbatim by
`build_c4.py`): c4w2_k = r14's cw2_k on the 11-bit planes (each warp both row blocks of its CTA, one set of x, the
decode of each row block's group done once for both tiles), c4px_k = r14's cpx_k on them (pair of warps swaps x halves
under a 64-thread barrier; the patch bytes are written before that barrier, so the pair kernel needs no __syncwarp).
NDB 3 = three delta buffers a row block, the patch byte reset one group later (no second sync); NDB 1 = one buffer,
reset between two __syncwarp. Escape table entries (none here) are gathered after the stream (skinny's EL 7), at most
16 a block (else the layer stays on r17). prepare() compresses unpooler and pooler at C 32, checks every weight in
FP64 (c11_verify) and this module's decoder c4dec_k (the kernels' own piece11 and patch step) against
c11_decode_ref. ptxas (`kernels/lab/compress/ptxas1.py`, a copy of skinny's ptxas_info.py that mounts one file;
results/compress_ptxas_ck14.log): c4w2_k 128 registers, c4px_k 110-114, no spills anywhere.
Experiment: `kernels/lab/compress/ck14.py` (nothing routed), skinny's `bench3.py lab/compress/ck14 --only
unpooler,pooler --pairs 6` (results/compress_bench3_ck14_run1.log, results/skinny_bench3_20261029_153800_lab_compress_ck14.json).
prepare: unpooler 11.506 bits (48.26 MB, 1.252% escapes, all 420,145 patched, table 0), pooler 11.503 (1.353%, all
patched); every config passes its check.
Measured (judge-style us, 6 pairs, one container; x = paired speedup over SGLang):

| shape | r17 kernel | 11-bit NDB 3 | 11-bit NDB 1 |
|---|---|---|---|
| unpooler m16 | cw2 (8,2,2) 15.73 x1.192 | c4w2 (8,2) 14.51 x1.254 | **13.91 x1.286** |
| pooler m16 | cw2 (16,2,1) 15.60 x1.370 | c4w2 (16,1) 14.68 x1.442 | **14.33 x1.465** |
| unpooler m32 | cpx (8,2) **17.25 x1.057** | c4px (8,2) 18.03 x1.023 | 18.52 x1.027 |
| pooler m32 | cpxl (16,1,7) 18.78 x1.207 | c4px (16,1) 17.87 x1.203 | 18.08 x1.211 |

Conclusion: at 16 tokens the 11-bit kernel wins both 67 MB shapes by 6-8% on the paired ratio (unpooler -1.2 to -1.8
us, pooler -0.9 to -1.3), more than the bytes alone (-0.45 us): the empty tables also remove r17's escape gathers.
NDB 1 (18 KB a CTA) beats NDB 3 (50-98 KB a CTA) at 16 tokens, so the larger shared-memory footprint costs more than
the second __syncwarp. At 32 tokens the pair kernel loses (unpooler -3%) or ties (pooler): there the x swap already
puts ~1 MB an SM through shared memory, and the patch step adds a quarter more to the same L1 data path.
Next: a 32-token kernel without the x swap: the two warps of a k stretch each take both row blocks and half the
tokens (W read twice through L1, decoded twice, no pair barrier, no shared-memory x); then the m16 claim.

## 2026-10-29 15:50 v2: 32 tokens with the warps of a k stretch on token halves (c4t2, no x swap): much worse; m16 repeats
Hypothesis (15:40 next): if the 32-token pair kernel loses because the x swap and the patch step share the L1 / shared
memory data path (~1.2 MB an SM), a kernel without the swap (each warp of a pair takes both row blocks and 16 of the
32 tokens; W read twice through L1 and decoded twice, no pair barrier) beats it.
Experiment: module okc_compress_c4_v2 (c4w2_k with a template TH; TH 2 = c4t2), `kernels/lab/compress/ck15.py`;
ptxas (results/compress_ptxas_ck15.log): c4t2 and c4w2 128 registers, c4px 114, no spills. `bench3.py lab/compress/ck15
--only unpooler,pooler --pairs 8` (results/compress_bench3_ck15_run1.log,
results/skinny_bench3_20261029_154431_lab_compress_ck15.json); all checks pass.
Measured (judge-style us, 8 pairs, one container):

| shape | r17 kernel | 11-bit | others |
|---|---|---|---|
| unpooler m16 | cw2 15.03 x1.207 | **c4w2 (8,2,1) 14.73 x1.235** | |
| pooler m16 | cw2 15.07 x1.414 | **c4w2 (16,1,1) 14.43 x1.472** | |
| unpooler m32 | **cpx 17.37 x1.060** | c4px (8,2,3) 17.80 x1.034 | c4t2 (8,2,1) 20.81 x0.879, (8,2,3) 21.32 x0.866 |
| pooler m32 | **cpxl 17.43 x1.235** | c4px (16,1,3) 17.77 x1.214 | c4t2 (16,1,1) 19.62 x1.095, (16,1,3) 20.32 x1.065 |

Conclusion: reading and decoding W twice costs far more than the swap saves (c4t2 +3.4 us on the unpooler): ruled out.
The pair kernel is 2-2.5% behind r17 at 32 tokens in a second container. At 16 tokens the 11-bit kernel is ahead
again (+2.3% unpooler, +4.1% pooler on the paired ratio; ck14's +7.9% / +6.9% were one placement each), so c_r4
routes unpooler and pooler at 9-16 tokens to c4w2_k NDB 1 and keeps r17 at 17-32 tokens (module okc_compress_c4_v3 =
v2's source with only those two instantiations; check_entry and the held-out-weights test are running).
A reading of c4px for the next step: its patch byte is written before the pair barrier, so the barrier waits for the
group's patch slot, which comes from DRAM with W; r17's cpx_k barrier waits only for x (L2), and its W latency runs
under the swap. Next: c4px with the patch step after the barrier (PW 1) or one group ahead (PW 2, slot entries loaded
a group early, the deltas of the next group read after this group's mma).

## 2026-10-29 16:00 c_r4 (unpooler and pooler at 9-16 tokens on c4w2_k): check 134/134, held-out weights 192/192
Experiment: `kernels/lab/compress/c_r4.py` (`python3 kernels/lab/compress/build_c4.py c_r4`) = r17_round3 verbatim +
the c4 section with module okc_compress_c4_v3 (v2's CUDA, asserted identical to the swept ck15 but for the module
name and the instantiation lists: only c4w2_k<8, 2, NDB 1> and <16, 1, NDB 1>). Routes ("unpooler", 16) C4W(8, 2, 1)
and ("pooler", 16) C4W(16, 1, 1); 9-15 tokens take them; 17-32 tokens and every other shape run r17's code. Saved
names _compress4_prev_prepare / _run / _default, COMPRESS4_PREV_CONFIG. prepare() adds two 48.3 MB plane sets.
(1) `harness/coord_snap.py check_entry lab/compress/c_r4`: **134/134** (results/check_20261029_154728_lab_compress_c_r4.json;
c4w2 at m 9, 12, 15 and 16 with outliers, eager and in a graph, probe rows exact). (2) `kernels/lab/compress/c4test.py
lab/compress/c_r4` (new; c11test.py's GPU test for these planes, one-file mount; results/c4test_20261029_154725_lab_compress_c_r4.json,
log results/compress_c4test_c_r4_run1.log): c4_layer() on the four layers of seeds 5151, 1, 2, 3, 2026 and unpooler /
pooler x 1e-6, 1e-2, 1e2, 1e6: **29/29 at 11 bits and bit-exact**, 11.503-11.523 bits, escapes 1.16-1.59%, all patched
but 0-4 table entries a layer (max 2 a block: seed 1 pooler, the x 1e-6 / 1e-2 / 1e2 copies); then prepare() from
scratch on the reference weights and on seed 2026, kernel_fn at every m 9-32, normal and outlier inputs, half the rows
probes (a power of two on the patched columns of the group with the most patches, 22-26 columns): **192/192 pass, every
probe row equal to the reference** (seed 2026's pooler has a table entry, gathered and applied by its CTA).

## 2026-10-29 16:02 v4: where the pair kernel's patch step sits (PW): none beats r17 at 32 tokens
Hypothesis (15:50): c4px writes its patch byte before the pair barrier, so the barrier waits for the slot entry (W,
from DRAM); after the barrier (PW 1) or one group ahead (PW 2: slot entries loaded a group before their W, the next
group's deltas read into registers after this group's mma) the barrier waits only for x, as in r14's cpx_k.
Experiment: module okc_compress_c4_v4 (template PW), `kernels/lab/compress/ck16.py`; ptxas
(results/compress_ptxas_ck16.log): PW 0 114, PW 1 116, PW 2 126 registers, no spills. `bench3.py lab/compress/ck16
--only m32 --pairs 8` (results/compress_bench3_ck16_run1.log, results/skinny_bench3_20261029_155012_lab_compress_ck16.json).
Measured (paired speedup over SGLang, 8 pairs): unpooler m32 r17 cpx x1.056; c4px (8,2) NDB 3 PW 0 x1.030, PW 1 x0.924,
PW 2 x1.023, NDB 1 PW 1 x1.035. pooler m32 r17 cpxl x1.233; c4px (16,1,3) PW 0 x1.219, PW 1 x1.057, PW 2 x1.199.
Conclusion: the barrier's wait on W is not the cost: taking the patch step off it (PW 2) changes nothing (-0.7 / -1.6%
vs PW 0), and putting a __syncwarp between the barrier and the mma (PW 1, NDB 3) costs 10-14%. In four containers
the 11-bit pair kernel is 1.3-3% behind r17's 12-bit one at 32 tokens whatever the patch placement, although it reads
4.6% fewer bytes and gathers no escapes. A profile of c4px against cpx (ck16p routes the 32-token shapes to PW 0) and
the claim run of c_r4 are running.

## 2026-10-29 16:08 Claim: c_r4 (unpooler, pooler m16 on 11-bit planes) against r17_round3, each listed twice
Experiment: `MODAL_PROFILE=rajatdandekar python3 harness/coord_snap.py judge lab/compress/c_r4 r17_round3
lab/compress/c_r4 r17_round3 --only m16,m32 --pairs 15`
(results/20261029_155223_lab_compress_c_r4+r17_round3+lab_compress_c_r4+r17_round3.json, log
results/compress_claim_c_r4_run1.log, wall 70 s): nine tests pass in all four listings, 30/30 checks on every shape.
Measured (judge-style us; x = speedup_judge with its 95% CI; SGLang = listing 1's):

| shape | SGLang | c_r4 #1 | r17 #1 | c_r4 #2 | r17 #2 |
|---|---|---|---|---|---|
| unpooler m16 (11-bit c4w2) | 18.78 | **14.87** x1.263 (1.256-1.279) | 15.46 x1.219 (1.212-1.230) | **14.81** x1.270 (1.233-1.317) | 15.55 x1.207 (1.167-1.231) |
| pooler m16 (11-bit c4w2) | 21.46 | **14.87** x1.443 (1.441-1.469) | 15.51 x1.374 (1.368-1.398) | **15.19** x1.401 (1.396-1.413) | 15.25 x1.391 (1.347-1.397) |
| unpooler m32 (same code) | 18.96 | 17.75 | 17.90 | 17.84 | 17.48 |
| pooler m32 (same code) | 21.89 | 17.73 | 18.05 | 17.93 | 17.99 |
| qkv_gate / o m16 (same code) | 14.40 / 6.96 | 11.39 / 6.18 | 11.46 / 6.34 | 11.59 / 6.27 | 11.75 / 6.33 |
| load decode 16 | | **x1.4751** | x1.4305 | **x1.4570** | x1.4268 |
| load decode 32 (same code) | | x1.2563 | x1.2558 | x1.2576 | x1.2693 |
| judge-style, two loads | | **x1.3533** | x1.3322 | **x1.3454** | x1.3394 |

Conclusion: unpooler m16 gains in both listings with intervals apart (-0.59 / -0.74 us, +3.6% / +5.2% on the paired
ratio); pooler m16 gains -0.64 us with intervals apart in listing 1 and ties in listing 2 (-0.06 us). The m32 shapes
and the other m16 shapes run identical code and moved by up to 0.45 us (o m32 6.95 vs 6.50). Decode 16 +3.1% / +2.1%;
the two loads x1.349 vs x1.336 (+1.0%, listing 2 diluted by decode 32's noise on identical code). What c_r4 itself
earns: ~0.65 us on unpooler m16 and ~0.35 on pooler m16, about +0.3% on the six-load score (x1.4078 -> ~x1.412 if it
carries to the real judge); the m16 sweeps of ck14 / ck15 (+2.3-7.9%) say the same direction in two more containers.

## 2026-10-29 16:20 IO account: c_r4's 16-token kernels and the 11-bit pair kernel against r17 (one profile container)
Experiment: `kernels/lab/compress/snap_profile.py lab/compress/c_r4 lab/compress/ck16p r17_round3 --only
m16:unpooler,m16:pooler,m32:unpooler,m32:pooler` (new: harness/profile.py with only the named files mounted, the
coord_snap trick; results/prof_20261029_155437_lab_compress_c_r4+lab_compress_ck16p+r17_round3.json, $0.24; copied to
results/prof_20261029_155437_{lab_compress_c_r4,lab_compress_ck16p,r17_round3}.json so that `harness/io_account.py`
finds each file's CSV). ck16p routes the 32-token shapes to c4px PW 0 (ck16's module, CUDA identical).
Measured (W16 = 67.1 MB; judge-style us from the profile's timing pass; cpi = warp cycles per issued instruction; SM% =
ncu's SM throughput):

| shape, kernel | us | DRAM / W16 | L2>SM / W16 | L1 loads / W16 | L1 % | cpi | SM % | top stalls (cycles an instruction) |
|---|---|---|---|---|---|---|---|---|
| unpooler m16, r17 cw2_k<2,8,2,2> (12-bit) | 15.23 | 0.76 | 0.93 | 1.78 | 27 | 14.3 | 23 | long_scoreboard 8.5, wait 1.8, barrier 1.2 |
| unpooler m16, c_r4 c4w2_k<8,2,1> (11-bit) | 15.01 | **0.72** | 0.82 | 1.72 | 38 | 9.3 | 34 | long_scoreboard 4.3, wait 1.5, math 0.4 |
| pooler m16, r17 cw2_k<2,16,2,1> | 15.44 | 0.76 | 1.06 | 1.79 | 27 | 14.8 | 23 | long_scoreboard 8.9, wait 1.8, barrier 1.0 |
| pooler m16, c_r4 c4w2_k<16,1,1> | **14.46** | **0.72** | 0.94 | 1.72 | 40 | 9.4 | 36 | long_scoreboard 4.2, wait 1.6, math 0.5 |
| unpooler m32, r17 cpx_k<8,2> (12-bit) | 17.78 | 0.76 | 1.14 | 2.80 | 65 | 11.7 | 28 | long_scoreboard 4.4, wait 2.1, barrier 1.7 |
| unpooler m32, c4px_k<8,2,3,0> (11-bit) | 18.27 | **0.72** | 1.04 | 2.72 | 68 | 7.6 | 42 | wait 1.4, long_scoreboard 1.3, barrier 0.8, short_scoreboard 0.8 |
| pooler m32, r17 cpx_k<16,1,7> | 17.50 | 0.76 | 1.20 | 2.82 | 61 | 13.4 | 25 | long_scoreboard 5.5, barrier 2.5, wait 2.1 |
| pooler m32, c4px_k<16,1,3,0> | 17.90 | **0.73** | 1.26 | 2.72 | 69 | 7.9 | 42 | long_scoreboard 1.5, wait 1.4, barrier 0.9 |

Conclusion: the 11-bit planes do what they should on every shape: DRAM / W16 0.76 -> 0.72 (11.5 / 16), L2>SM down 0.1,
no escape gathers. What separates 16 from 32 tokens is the instruction stream: the 12-bit kernels are memory-stalled
(long_scoreboard 4.4-8.9 cycles an instruction), the 11-bit ones issue far more instructions (6 W loads a group
instead of 3, the decode's 33 ops instead of 28, the patch step's ~10), so their cpi falls to 7.6-9.4 and SM
throughput rises to 34-42%. At 16 tokens the memory stall was large enough to absorb that (net -0.2 to -1.0 us in
this container); at 32 tokens the pair kernel already spends 28% of the SM on the x swap and its barrier, and the extra
instructions cost more than the 4.6% of bytes and the escape gathers save. The 32-token lever is therefore fewer
instructions a weight, not fewer bytes: the 12-bit main code (dec8, 3 loads a group) with its escapes as rare W-domain
patches (the 12-bit window leaves ~0.1 escapes a 1,024-weight group), applied in a warp-uniform branch that is
almost never taken, would drop r17's escape gathers (skinny s24: 1.4-1.8 us) for ~3 instructions a group.

## 2026-10-29 16:25 v5: the 16-token patch reset after the mma (NDB 2): no gain; c_r4 keeps NDB 1
Experiment: module okc_compress_c4_v5 (c4w2_k NDB 2 = one delta buffer, the reset and its two __syncwarp after the
group's mma), `kernels/lab/compress/ck17.py`, `bench3.py lab/compress/ck17 --only m16 --pairs 10`
(results/compress_bench3_ck17_run1.log, results/skinny_bench3_20261029_155630_lab_compress_ck17.json).
Measured (paired speedup, 10 pairs): unpooler m16 r17 cw2 x1.184 (15.65 us), c4w2 NDB 1 **x1.267** (14.51), NDB 2
x1.274 (14.53); pooler m16 r17 x1.376 (15.33), NDB 1 **x1.484** (14.41), NDB 2 x1.424 (14.87).
Conclusion: NDB 2 ties on the unpooler and loses 4% on the pooler, so the reset's place is not what the 16-token
kernel pays for; c_r4 (NDB 1) stands. Third container in a row with c4w2 NDB 1 ahead of r17 at 16 tokens: +7.0%
unpooler, +7.8% pooler (ck14 +7.9 / +6.9%, ck15 +2.3 / +4.1%, claim +3.6-5.2% / +0.7-5.0%).

## 2026-10-29 16:45 12-bit planes with the escapes as patch words (c12p v1): 2-4% behind r17 everywhere, a local frame
Hypothesis (16:20): r17's 12-bit kernels are memory-stalled with spare issue slots; the 12-bit main code (dec8, 3 W
loads a group) plus P = 2 patch words a 16 x 64 group (valid << 31 | lane << 21 | piece << 19 | value << 16 | the
escape's scaled BF16) removes the escape table, and so the x gathers, for one broadcast 8-byte load a group and a
warp-uniform branch taken by ~10% of the groups.
Format (`kernels/lab/compress/c12p_part.py`, c12p_compress on top of ccompress): an escape is patched when its scaled
value is a normal BF16 or zero, two a group; the rest keep their FP32 table entries (<= 16 a block, else the layer
stays on r17). CPU test (scratchpad c12p_cpu.py, torch.randn): exact on 1024 x 4096, 512 x 8192 and per-row-scale
matrices, 99.5% of escapes patched, 2 table entries a matrix (max 1 a block), 10.5-14% of groups with a patch, 12.065-
12.068 bits; one corrupted patch word -> verify False; a row of 40 zeros -> table over 16 -> falls back. On the GPU
(ck18's prepare, reference weights): unpooler 3,293 of 3,299 escapes patched, 6 table entries (max 1 a block), 3,134
groups of 32,768 with a patch, 12.07 bits; pooler 4,545 of 4,559, 14 in tables.
Kernels: module okc_compress_c12p_v1, c12px_k = r14's cpx_k (EL 7) and c12w2_k = r14's cw2_k (EL 7) with the patch
words; `kernels/lab/compress/ck18.py` = c_r4.py verbatim + this section (`build_c4.py ck18`). ptxas
(results/compress_ptxas_ck18.log): 124-127 registers, no spills, but a 16-byte stack frame in both kernels.
`bench3.py lab/compress/ck18 --only unpooler,pooler --pairs 10` (results/compress_bench3_ck18_run1.log,
results/skinny_bench3_20261029_160448_lab_compress_ck18.json).
Measured (paired speedup, 10 pairs): unpooler m16 c4w2 **x1.237**, r17 cw2 x1.206, c12w2 x1.167; pooler m16 c4w2
**x1.409**, r17 x1.310, c12w2 x1.259; unpooler m32 r17 cpx **x1.050**, c12px x1.026; pooler m32 r17 cpxl **x1.196**, c12px
x1.148.
Conclusion: as built, the patch words cost more than the gathers they remove (-2 to -4% against r17 on all four
shapes). The 16-byte frame (the patch's 4-register array) means local-memory traffic in the decode; v2 applies the
patch to scalars with selects (ptxas: frame gone, 122-128 registers) and is being swept. c4w2 led r17 at 16 tokens
for the fourth container (+2.6% unpooler, +7.6% pooler).

## 2026-10-29 17:00 c12p v2 (patch applied to scalars): unpooler m16 ahead of c4w2 and r17; the pair kernel collapses
Experiment: c12p_part.py v2 (patch12 on four scalar registers with selects; dec8 into scalars), module
okc_compress_c12p_v2, `kernels/lab/compress/ck19.py` (c_r4.py verbatim + this section; ptxas
results/compress_ptxas_ck19.log: no stack frame, c12w2_k 128 registers, c12px_k 122). `bench3.py lab/compress/ck19
--only unpooler,pooler --pairs 10` (results/compress_bench3_ck19_run1.log, results/skinny_bench3_20261029_161044_lab_compress_ck19.json).
Measured (paired speedup, 10 pairs, one container):

| shape | r17 (12-bit, FP32 table) | c4w2 (11-bit, C 32) | 12-bit + patch words |
|---|---|---|---|
| unpooler m16 | cw2 x1.204 (14.95 us) | x1.223 (14.71) | **c12w2 (8,2,2) x1.271 (14.10)** |
| pooler m16 | cw2 x1.386 (15.27) | x1.482 (14.29) | **c12w2 (16,2,1) x1.490 (14.19)** |
| unpooler m32 | **cpx x1.058** | | c12px (8,2) x0.964 |
| pooler m32 | **cpxl x1.238** | | c12px (16,1) x1.118 |

Conclusion: with the local frame gone the 16-token kernel on 12-bit planes + patch words is ahead of r17 by 5.6% /
7.5% and ties or beats the 11-bit c4w2 (unpooler +3.9%, pooler +0.5%): at 16 tokens the instruction count matters as
much as the bytes, and two broadcast patch words a group are cheaper than both the 11-bit patch step and the 12-bit
table's gathers. The 32-token pair kernel got worse (-9 to -10% against r17; v1 -2 to -4%): the two decode copies
under a warp-uniform branch inside the pair loop are not what they are at 16 tokens (not investigated: no time; the
32-token shapes stay on r17). c_r4b = c_r4.py verbatim + this section (module okc_compress_c12p_v3 = v2's source with
only c12w2_k<2, 8, 2, 2>) routes unpooler at 9-16 tokens to c12w2; pooler stays on c4w2. check_entry and a three-way
claim (c_r4b, c_r4, r17, each twice) are running.

## 2026-10-29 17:25 c_r4b (unpooler 9-16 on 12-bit + patch words, pooler 9-16 on 11-bit): 134/134, 192/192, three-way claim
Experiment: `kernels/lab/compress/c_r4b.py` (`build_c4.py c_r4b`) = c_r4.py as claimed at 16:08 verbatim (now saved
as `c_r4a.py`, sha1 965c53aa) + the c12p section (module okc_compress_c12p_v3 = ck19's v2 source with only
c12w2_k<2, 8, 2, 2>; prepare() makes the unpooler's 12-bit + patch-word planes, 50.6 MB, 12.068 bits; saved names
_compress4p_prev_prepare / _run / _default, COMPRESS4P_PREV_CONFIG, _c12p_prev_configs_for). Routes ("unpooler", 16) to
c12w2 (9-15 tokens too); pooler 9-16 stays on c4w2 (11-bit), 17-32 on r17. Two new modules in the file.
(1) `coord_snap.py check_entry lab/compress/c_r4b`: **134/134** (results/check_20261029_161519_lab_compress_c_r4b.json).
(2) `c4test.py lab/compress/c_r4b` (now also c12p_layer on 29 layers; results/c4test_20261029_161616_lab_compress_c_r4b.json,
log results/compress_c4test_c_r4b_run1.log): every layer of seeds 5151, 1, 2, 3, 2026 and unpooler / pooler x 1e-6 ..
1e6 exact on the patched 12-bit planes, 12.065-12.086 bits, 99.2-100% of escapes patched, 0-42 table entries a layer
(max 2 a block); kernel 192/192 with the reference weights and held-out seed 2026, every probe row (the patched
escapes' columns) equal to the reference. (3) `coord_snap.py judge lab/compress/c_r4b lab/compress/c_r4 r17_round3`
(each twice) `--only m16,m32 --pairs 15` (results/20261029_161612_lab_compress_c_r4b+lab_compress_c_r4+r17_round3+lab_compress_c_r4b+lab_compress_.json,
wall 143 s; nine tests and every check pass in all six listings; here c_r4 = the 16:08 file, now c_r4a).
Measured (judge-style us; x = speedup_judge, 95% CI):

| shape | SGLang | c_r4b #1 | c_r4(a) #1 | r17 #1 | c_r4b #2 | c_r4(a) #2 | r17 #2 |
|---|---|---|---|---|---|---|---|
| unpooler m16 | 18.46 | **14.30** x1.291 (1.286-1.302) | 15.16 x1.214 (1.181-1.255) | 15.71 x1.185 (1.175-1.203) | **14.24** x1.288 (1.279-1.309) | 15.19 x1.231 (1.188-1.273) | 15.35 x1.195 (1.187-1.238) |
| pooler m16 (c4w2 in both) | 21.04 | 14.51 x1.450 | 15.08 x1.414 | 15.27 x1.371 | 14.22 x1.483 | 14.96 x1.401 | 15.17 x1.397 |
| unpooler / pooler m32 (r17 code) | 18.48 / 21.97 | 17.70 / 17.92 | 17.67 / 18.00 | 17.50 / 17.77 | 17.62 / 17.67 | 17.82 / 17.81 | 17.58 / 17.98 |
| load decode 16 | | **x1.4771** | x1.4396 | x1.4196 | **x1.4805** | x1.4408 | x1.4320 |
| load decode 32 (r17 code) | | x1.2404 | x1.2477 | x1.2527 | x1.2562 | x1.2513 | x1.2497 |
| judge-style, two loads | | **x1.3477** | x1.3333 | x1.3268 | **x1.3588** | x1.3360 | x1.3303 |

Conclusion: unpooler m16 on the patched 12-bit planes is 1.1-1.4 us under r17 and 0.9 us under the 11-bit c4w2, with
intervals apart in both listings (+8.9% / +7.8% over r17 on the paired ratio). Pooler m16 runs identical code in c_r4b
and c_r4(a) and still differs by 0.6-0.7 us between them (placement: c_r4b allocates one more 50 MB plane set), so read
its gain over r17 as the mean of the four listings, -0.5 us (+3.9%). Decode 16 +4.0% / +3.4% over r17 (c_r4(a): +1.4% /
+0.6% in this container). c_r4b is the deliverable: `c_r4.py` is now a byte-for-byte copy of it (sha1 26641e54); the
16:08 c_r4 lives on as c_r4a.py. check_entry of the new c_r4.py, its profile, and the official claim run follow.

## 2026-10-29 17:35 Final c_r4 (= c_r4b): check 134/134, IO account, official claim, placement-averaged A/B
Experiment: `kernels/lab/compress/c_r4.py` (sha1 26641e54, byte for byte c_r4b.py). (1) `coord_snap.py check_entry
lab/compress/c_r4`: **134/134** (results/check_20261029_161740_lab_compress_c_r4.json). (2) `snap_profile.py
lab/compress/c_r4 r17_round3 --only m16:unpooler,m16:pooler` (results/prof_20261029_161905_lab_compress_c_r4+r17_round3.json,
$0.13; per-file copies for io_account.py). (3) The claim, `MODAL_PROFILE=rajatdandekar python3 harness/coord_snap.py
judge lab/compress/c_r4 r17_round3 lab/compress/c_r4 r17_round3 --only m16,m32 --pairs 15`
(results/20261029_161851_lab_compress_c_r4+r17_round3+lab_compress_c_r4+r17_round3.json, wall 64 s; nine tests and all
checks pass in all four listings). (4) measure's ab.py through `kernels/lab/compress/snap_ab.py` (one-file mounts):
`lab/compress/c_r4 lab/compress/c_r4 r17_round3 r17_round3 --only m16:unpooler,m16:pooler --pairs 20 --copies 4`
(results/ab_20261029_162102_lab_compress_c_r4+lab_compress_c_r4+r17_round3+r17_round3.json, 54 s).
Measured, IO account (W16 = 67.1 MB; the one kernel of each shape):

| shape, kernel | us | DRAM / W16 | L2>SM / W16 | L1 loads / W16 | L1 % | cpi | SM % | top stalls |
|---|---|---|---|---|---|---|---|---|
| unpooler m16, r17 cw2_k<2,8,2,2> (12-bit, FP32 table) | 15.17 | 0.76 | 0.93 | 1.78 | 29 | 14.2 | 24 | long_scoreboard 8.5, wait 1.8 |
| unpooler m16, c_r4 c12w2_k<2,8,2,2> (12-bit + patch words) | **14.30** | 0.76 | **0.84** | 1.77 | 30 | 11.7 | 32 | long_scoreboard 6.2, wait 2.1 |
| pooler m16, r17 cw2_k<2,16,2,1> | 15.47 | 0.76 | 1.06 | 1.79 | 29 | 15.9 | 24 | long_scoreboard 9.9, wait 1.8 |
| pooler m16, c_r4 c4w2_k<16,1,1> (11-bit, C 32) | **14.48** | **0.72** | **0.96** | 1.72 | 39 | 9.6 | 35 | long_scoreboard 4.5, wait 1.6 |

Measured, claim (judge-style us; x = speedup_judge with 95% CI):

| shape | SGLang | c_r4 #1 | r17 #1 | c_r4 #2 | r17 #2 |
|---|---|---|---|---|---|
| unpooler m16 | 18.85 | **14.71** x1.281 (1.280-1.331) | 15.76 x1.178 (1.152-1.212) | **14.37** x1.303 (1.291-1.346) | 15.55 x1.206 (1.207-1.225) |
| pooler m16 | 21.52 | **15.04** x1.431 (1.402-1.454) | 15.37 x1.395 (1.354-1.428) | **15.12** x1.420 (1.377-1.447) | 15.52 x1.376 (1.372-1.389) |
| unpooler / pooler m32 (r17 code) | 18.93 / 21.95 | 17.77 / 17.88 | 17.81 / 17.97 | 17.75 / 17.95 | 17.27 / 17.84 |
| load decode 16 | | **x1.4711** | x1.4245 | **x1.4715** | x1.4252 |
| load decode 32 (r17 code) | | x1.2591 | x1.2596 | x1.2561 | x1.2669 |
| judge-style, two loads | | **x1.3517** | x1.3325 | **x1.3509** | x1.3365 |

A/B (placement-averaged, 4 copies a listing, two listings a file): unpooler m16 **+5.42% +/- 1.80**, pooler m16
**+4.46% +/- 2.71** against r17 (raw replay medians 18.67 / 18.72 vs 19.58 / 19.50 us; 18.94 / 18.96 vs 19.68 / 19.50).
Conclusion: unpooler m16 -1.05 / -1.18 us (intervals apart in both listings), pooler m16 -0.33 / -0.40 us (intervals
touch; resolved by the A/B); decode 16 +3.3% / +3.2%, the two loads +1.4% / +1.1%. Attributable to c_r4: ~1.1 us on
unpooler m16 and ~0.4-0.6 on pooler m16, about +0.4% on the six-load score (x1.4078 -> ~x1.413 if it carries to the
real judge). The mechanism differs by shape: on the pooler the 11-bit planes cut DRAM / W16 0.76 -> 0.72 and the
escape gathers (L2>SM 1.06 -> 0.96); on the unpooler the patch words keep 12-bit bytes (0.76) and remove the gathers
(L2>SM 0.93 -> 0.84) at fewer instructions than the 11-bit decode (cpi 11.7 vs 9.3 with c4w2: less issue pressure).

## 2026-10-29 17:40 Round 4 (compress), final state
Deliverable: `kernels/lab/compress/c_r4.py` (sha1 26641e54; = c_r4b.py; built by `python3
kernels/lab/compress/build_c4.py c_r4b` on c_r4a.py) = r17_round3 verbatim + two new modules:
- okc_compress_c4_v3 (c4_part.py): pooler at 9-16 tokens on 11-bit planes with C = 32 patch slots (11.503 bits a
  weight with every overhead, 48.25 MB; no FP32 table entry on the reference weights): c4w2_k, r14's cw2_k grid on
  them, the patch step through a 1 KB delta buffer a row block (prefilled with 0x3C, the XOR fused into the high-byte
  build). Its unpooler planes (11.506 bits) are made too but no longer routed (the coordinator may drop "unpooler"
  from C4_LAYERS at the merge: 48 MB and 0.1 s of prepare).
- okc_compress_c12p_v3 (c12p_part.py): unpooler at 9-16 tokens on the 12-bit planes with two patch words a 16 x 64
  group for the escapes (12.068 bits; 3,293 of 3,299 escapes patched, 6 FP32 table entries): c12w2_k.
- Saved names _compress4_prev_* / COMPRESS4_PREV_CONFIG and _compress4p_prev_* / COMPRESS4P_PREV_CONFIG; 17-32 tokens and
  every other shape run r17's code. prepare() checks every routed layer in FP64 and both GPU decoders bit for bit, with
  a per-layer fallback to r17; check_entry 134/134; held-out seeds 192/192 for both formats (probe rows exact).
- Claim (17:35): unpooler m16 14.71 / 14.37 vs r17 15.76 / 15.55 us, pooler m16 15.04 / 15.12 vs 15.37 / 15.52;
  placement-averaged A/B +5.4% +/- 1.8 and +4.5% +/- 2.7; decode 16 +3.2%; ~+0.4% on the score.
Ruled out this round: the 11-bit pair kernel at 32 tokens with the patch step before the barrier, after it, or a group
ahead (c4px, -1.3 to -3% vs r17 in four containers; it is instruction-bound: cpi 7.6-7.9, SM 42%); token halves without
the x swap (c4t2, -10 to -17%); three delta buffers or the reset after the mma at 16 tokens (NDB 3 / 2: no gain); the
12-bit + patch-word pair kernel at 32 tokens (c12px, -2 to -10%, not understood: v1 had a local frame, v2 is worse).
Modal (round 4, compress): 6 bench3 sweeps, 3 check_entry, 2 held-out tests, 3 claim runs, 2 profiles ($0.37), 1 A/B,
5 CPU ptxas containers: about 55 H200-minutes, ~$5 of the $25.
Next: (1) the 32-token pair kernels: profile c12px against cpx with ncu --full (its 12-bit main code and two words a
group should cost ~3 instructions a group, yet it lost 10%: look for if-conversion of the two decode copies or a
scheduling change around the pair barrier) and, if fixed, unpooler / pooler m32 (r17 17.3-17.9 us, 12-bit target
14.4 / 13.8); (2) pooler m16 on c12w2 (ck19: x1.490 vs c4w2 x1.482, a tie in one container); (3) qkv_gate m1 / m8's
three-batch loop (round 3's Next), not started.
Correction (16:31 by date): the round-4 headers from 15:50 on are later than the runs they describe (clock estimated, not read); the results landed at '15:50' 15:44, '16:00' 15:47, '16:02' 15:50, '16:08' 15:52, '16:20' 15:54, '16:25' 15:56, '16:45' 16:04, '17:00' 16:10, '17:25' 16:15-16:16, '17:35' 16:17-16:21, '17:40' 16:21 (c_r4.py saved 16:16:59, frozen from now on; new work goes in new files).

## 2026-10-29 16:40 Why the 12-bit patch-word pair kernel loses at 32 tokens (ncu --full, nsys, SASS)
Experiment: `kernels/lab/compress/ck19p.py` (ck19's module v2, CUDA identical; routes unpooler m32 to c12px_k<8,2>
and pooler m32 to c12px_k<16,1>). `snap_profile.py lab/compress/ck19p r17_round3 --only m32:unpooler,m32:pooler --full`
(results/prof_20261029_163518_lab_compress_ck19p+r17_round3.json, _details.txt and _nsys.csv per file, $0.21), and the
SASS of c12px_k / c12w2_k against r14's cpx_k / cw2_k (`kernels/lab/compress/sass1.py`, sass_dump.py with one file
mounted; results/compress_sass_lab_compress_ck19_C12P_CUDA_*.txt, results/compress_sass_r17_round3_SKR2_CUDA_*.txt).
Measured:

| kernel (32 tokens) | in-graph us (nsys median) | ncu us | executed warp instructions | IPC | cpi | registers |
|---|---|---|---|---|---|---|
| unpooler, r14 cpx_k<8,2> | **17.34** | 20.13 | 4.82 M | 1.24 | 12.1 | 112 |
| unpooler, c12px_k<8,2> | 18.80 | 20.54 | 6.02 M (+25%) | 1.42 | 10.2 | 122 |
| pooler, r14 cpx_k<16,1,7> | **17.46** | 20.10 | 4.62 M | 1.20 | 13.1 | 112 |
| pooler, c12px_k<16,1> | 19.23 | 20.67 | 5.99 M (+30%) | 1.48 | 10.7 | 122 |

SASS: the two decode copies sit under a real warp-uniform branch after the pair barrier (no if-conversion); the
patched copy is ~178 instructions and runs for ~10% of the groups (~18 instructions a group on average), and at 122
registers the loop head recomputes the x addresses (64-bit IMAD.WIDE / LEA chains, kernel constants reloaded with LDC)
on every group where r14's 112-register loop keeps them. Together ~37 instructions a group (+1.2 M over 32,768 groups).
Conclusion: the patch words cost the 32-token pair kernel ~25-30% more instructions, and it has no memory stall left
to hide them in (cpi 12 -> 10, issue slots 27 -> 31%). The gap shows much more in graph replays (+1.5-1.8 us in nsys)
than under ncu's serialized replays (+0.4-0.5 us). Next: take the patch words out of the registers (staged in shared
memory once a warp at kernel start: one cp.async of the stretch's 16 words, an LDS.64 broadcast a group), which frees
4 registers and the per-group 8-byte load; swept on both the 32- and the 16-token kernels.

## 2026-10-29 16:43 Head-to-head at 16 tokens: c_r4c (pooler too on the 12-bit patch kernel) vs c_r4 vs r17, each twice
Experiment: `kernels/lab/compress/c_r4c.py` (`build_c4.py c_r4c`, built 16:38) = c_r4a.py verbatim + the c12p section
(module okc_compress_c12p_v4 = ck19's v2 source with c12w2_k<2,8,2,2> and <2,16,2,1>; C12P_LAYERS unpooler and pooler)
routing unpooler 9-16 to c12w2 (8,2,2) and pooler 9-16 to c12w2 (16,2,1). (1) `coord_snap.py check_entry
lab/compress/c_r4c`: **134/134** (results/check_20261029_164118_lab_compress_c_r4c.json). (2) `coord_snap.py judge
lab/compress/c_r4c lab/compress/c_r4 r17_round3` (each twice) `--only m16 --pairs 15`
(results/20261029_164204_lab_compress_c_r4c+lab_compress_c_r4+r17_round3+lab_compress_c_r4c+lab_compress_.json; nine
tests and all checks pass in all six listings).
Measured (judge-style us; x = speedup_judge, 95% CI):

| shape | SGLang | c_r4c #1 | c_r4 #1 | r17 #1 | c_r4c #2 | c_r4 #2 | r17 #2 |
|---|---|---|---|---|---|---|---|
| pooler m16 | 21.33 | **14.46** x1.475 (1.425-1.510) | 14.82 x1.438 (1.416-1.452) | 15.60 x1.368 (1.342-1.392) | **14.54** x1.471 (1.468-1.499) | 14.53 x1.458 (1.443-1.474) | 15.50 x1.378 (1.370-1.422) |
| unpooler m16 (c12w2 in both) | 18.64 | 14.39 x1.295 | 14.55 x1.289 | 15.50 x1.208 | 14.55 x1.289 | 14.35 x1.299 | 15.24 x1.226 |
| load decode 16 | | **x1.4894** | x1.4693 | x1.4318 | **x1.4873** | x1.4809 | x1.4301 |

Conclusion: pooler m16 on the 12-bit patch kernel is ahead of c_r4's 11-bit c4w2 in both listings, +2.6% / +0.9% on
the paired ratio with overlapping intervals (ck19: +0.5%), so ahead but not resolved; both are 5.5-7.8% ahead of r17.
Decode 16: c_r4c +1.4% / +0.4% over c_r4 (the unpooler, identical code, moved 0.2 us either way). c_r4c would also
let the merge drop the 11-bit module and its two 48 MB plane sets (c_r4a's section is still in the file, unused). For
skinny's contest on pooler m16: c12w2 (16,2,1) at 14.46 / 14.54 us is this lab's best here. Held-out test of c_r4c
and the shared-memory patch words (ck20, PS) are running.

## 2026-10-29 16:46 c_r4c held-out weights 192/192; v5 patch words staged in shared memory (PS 1): worse at 16, no help at 32
(1) `c4test.py lab/compress/c_r4c` (results/c4test_20261029_164419_lab_compress_c_r4c.json): reference weights and
held-out seed 2026 prepared from scratch, pooler and unpooler at m 9-32 (9-16 on c12w2), normal and outlier inputs:
**192/192**, every probe row on the patched escapes' columns equal to the reference.
(2) Hypothesis (16:4x): the patch words cost the 32-token pair kernel 4 registers (two groups in flight) and a
per-group global load; staged once a warp in shared memory (one 8-byte cp.async a group at the start, an LDS.64
broadcast a group) the loop would recompute fewer addresses. Module okc_compress_c12p_v5 (template PS),
`kernels/lab/compress/ck20.py`, `bench3.py lab/compress/ck20 --only unpooler,pooler --pairs 10`
(results/compress_bench3_ck20_run1.log, results/skinny_bench3_20261029_164535_lab_compress_ck20.json).
Measured (paired speedup, 10 pairs): unpooler m32 r17 cpx **x1.045**, c12px PS 0 x0.971, PS 1 x0.967; pooler m32 r17
cpxl **x1.248**, c12px PS 0 x1.122, PS 1 x1.134; unpooler m16 r17 x1.202, c4w2 x1.236, c12w2 PS 0 **x1.289**, PS 1
x1.189; pooler m16 r17 x1.395, c4w2 x1.464, c12w2 PS 0 **x1.490**, PS 1 x1.342.
Conclusion: PS 1 changes nothing at 32 tokens (c12px stays 7-10% behind r17) and costs 8-10% at 16 tokens: every warp
waits for its staged words before its first W load (one DRAM round trip at the start of a 14 us kernel). Ruled out.
So the register pressure is not the 32-token cost; what remains is the patched copy (~10% of groups x ~100 extra
instructions). In this container c12w2 PS 0 again leads at 16 tokens: unpooler +4.3%, pooler +1.8% over c4w2.

## 2026-10-29 16:53 c_r4d (r17 + the 12-bit patch-word module only): check 134/134, held-out 192/192, head-to-head
Experiment: `kernels/lab/compress/c_r4d.py` (`build_c4.py c_r4d`, 16:48) = r17_round3 verbatim + the c12p section
alone (module okc_compress_c12p_v6 = ck20's swept v5 source with the two routed PS 0 kernels c12w2_k<2,8,2,2,0> and
<2,16,2,1,0>; 14 modules in the file, r17 + 1; no 11-bit planes). Routes unpooler and pooler at 9-16 tokens to c12w2;
17-32 tokens and every other shape run r17's code. (1) `coord_snap.py check_entry lab/compress/c_r4d`: **134/134**
(results/check_20261029_165020_lab_compress_c_r4d.json). (2) `c4test.py lab/compress/c_r4d` (fixed for files without
the 11-bit section; the first launch died on that, results/compress_c4test_c_r4d_run1.log): c12p_layer on 29 layers
exact (12.065-12.086 bits, 0-42 table entries a layer, max 2 a block); kernel **192/192** on the reference weights and
held-out seed 2026, every probe row on 32 patched-escape columns equal to the reference (log
results/compress_c4test_c_r4d_run2.log). (3) `coord_snap.py judge lab/compress/c_r4d lab/compress/c_r4 r17_round3`
(each twice) `--only m16,m32 --pairs 15` (results/20261029_165101_lab_compress_c_r4d+lab_compress_c_r4+r17_round3+lab_compress_c_r4d+lab_compress_.json;
nine tests and all checks pass in all six listings).
Measured (judge-style us; x = speedup_judge, 95% CI):

| shape | SGLang | c_r4d #1 | c_r4 #1 | r17 #1 | c_r4d #2 | c_r4 #2 | r17 #2 |
|---|---|---|---|---|---|---|---|
| pooler m16 | 21.41 | **14.59** x1.468 (1.458-1.521) | 15.28 x1.402 (1.394-1.442) | 15.51 x1.366 (1.342-1.415) | 14.41 x1.474 (1.403-1.524) | **14.42** x1.481 (1.488-1.529) | 15.27 x1.386 (1.388-1.403) |
| unpooler m16 (c12w2 in both) | 18.35 | 14.04 x1.307 | 14.50 x1.282 | 15.32 x1.224 | 14.53 x1.282 | 14.46 x1.284 | 15.41 x1.212 |
| load decode 16 | | **x1.4918** | x1.4689 | x1.4294 | **x1.4968** | x1.4870 | x1.4365 |
| load decode 32 (r17 code) | | x1.2590 | x1.2663 | x1.2653 | x1.2684 | x1.2561 | x1.2610 |
| judge-style, two loads | | **x1.3593** | x1.3523 | x1.3339 | **x1.3656** | x1.3551 | x1.3362 |

Conclusion: pooler m16 on the 12-bit patch kernel against c_r4's 11-bit c4w2: +4.7% (intervals apart) and -0.5% here,
+2.6% / +0.9% in the 16:40 run, +0.5% / +1.8% in the ck19 / ck20 sweeps: ahead in five of six comparisons, by ~1.7% on
average. Decode 16: c_r4d +1.6% / +0.7% over c_r4, +4.4% / +4.2% over r17. c_r4d is therefore a candidate to replace
c_r4 in the merge (same routing, one module instead of two, ~100 MB less GPU memory and no 11-bit prepare). It is
not frozen, c_r4.py is untouched (sha1 26641e54). An exhaustive one-hot exactness test of c_r4 and c_r4d (every column
of each routed layer, both weight sets) is running; until it lands, the exactness evidence is c4test's probe rows on
patched columns plus check_entry.

## 2026-10-29 16:54 Exhaustive one-hot exactness of c_r4 and c_r4d (every column, both weight sets), with a negative control
Why (coordinator ~16:55): skinny found that the judge's tolerance passes a kernel that drops every escape term, so a
claim on a compressed path needs its own exactness test on the escape columns, not only check_entry's relative L2.
Experiment: `kernels/lab/compress/c4exact.py` (new; one-file mount): for every routed 9-16 token layer, every column k
of W is driven by a one-hot input row (x[t, k] = +-2^(3..7), all else 0), so each output row must be W[:, k] * 2^p
exactly; torch.equal against reference.ref_kernel over the whole output, 16 columns a call at m 16 (all 8,192 pooler /
4,096 unpooler columns) and 1,024 random columns at m 9; the reference weights and held-out seed 2026, each prepared
from scratch. `--control` zeroes every patch slot (11-bit) and patch word (12-bit) in the prepared state first.
Measured: c_r4 (results/c4exact_20261029_165321_lab_compress_c_r4.json): pooler (c4w2, 11-bit) and unpooler (c12w2,
12-bit + patch words) **all columns exact** at m 16 and m 9, both weight sets. c_r4d (results/c4exact_20261029_165327_lab_compress_c_r4d.json):
pooler and unpooler (both c12w2) **all columns exact**, both weight sets. Control on c_r4
(results/c4exact_control_20261029_165428_lab_compress_c_r4.json): **8,192 / 8,192 pooler columns and 2,275 / 4,096
unpooler columns differ** (reference weights; 8,192 and 2,240 on seed 2026): the 11-bit format has escapes in every
column, the 12-bit one in ~55% of them (3,293 patched escapes over 4,096 columns), so the test sees any dropped escape.
Conclusion: every weight of the routed layers decodes exactly through the shipped kernels, patched and table escapes
included; the test fails loudly when the patches are dropped. Together with c4test's probe rows and check_entry this is
the exactness evidence for c_r4 (in the trial merge) and c_r4d.

## 2026-10-29 17:01 c_r4d IO account and placement-averaged A/B against c_r4
Experiment: (1) `snap_profile.py lab/compress/c_r4d r17_round3 --only m16:pooler,m16:unpooler`
(results/prof_20261029_165615_lab_compress_c_r4d+r17_round3.json, $0.16; per-file copies for io_account.py). (2)
`snap_ab.py lab/compress/c_r4d lab/compress/c_r4d lab/compress/c_r4 lab/compress/c_r4 --only m16:unpooler,m16:pooler
--pairs 20 --copies 4` (results/ab_20261029_165750_lab_compress_c_r4d+lab_compress_c_r4d+lab_compress_c_r4+lab_compress_c_r4.json, 59 s).
Measured, IO account (W16 = 67.1 MB): pooler m16 r17 cw2_k<2,16,2,1> 15.31 us, DRAM / W16 0.76, L2>SM 1.06, cpi 15.1,
long_scoreboard 9.1; c_r4d c12w2_k<2,16,2,1,0> **14.74**, DRAM 0.76, **L2>SM 0.95**, cpi 11.9, long_scoreboard 6.2.
unpooler m16 r17 15.18, L2>SM 0.93; c_r4d c12w2_k<2,8,2,2,0> **14.42**, L2>SM 0.84 (DRAM 0.76 for both). (For the
pooler the 11-bit c4w2 in c_r4 read DRAM 0.72, L2>SM 0.96, 14.48 us at 16:19.)
Measured, A/B vs c_r4 (mean of two listings, +/- 2 SE): pooler m16 **+1.39% +/- 1.80** (c4w2 -> c12w2), unpooler m16
-0.38% +/- 1.80 (identical kernel: the A/A floor).
Conclusion: on the pooler the 12-bit patch kernel keeps r17's bytes and removes the gathers (L2>SM 1.06 -> 0.95, as
c4w2's 11 bits do with 0.72 DRAM), at fewer instructions than the 11-bit decode; it is ~1.4-1.7% ahead of c4w2 over
seven comparisons but not resolved in any single placement-averaged one. c_r4d remains an optional replacement for
c_r4 in the merge (simpler: one module), not a resolved speed-up over it.

## 2026-10-29 17:04 unpooler m32 on skinny's escape-warp pair kernel at r17's grid (8 + 1 warps): +1.5-3% in two sweeps
Hypothesis: skinny's s34 escape warp (a warp that streams nothing and handles the 12-bit escapes off the stream; sk_r4,
pooler m32 -0.7 us; skinny's kernels and finding) is layer-generic but instantiated only at 16 + 1 warps (the pooler's
grid: 128 CTAs); on the unpooler's grid (256 CTAs of 8 + 1 warps, two an SM) it should remove part of r17's escape cost
at unpooler m32 too, though the unpooler has 6.4 table entries a block against the pooler's 17.8.
Experiment: `kernels/lab/compress/build_esc.py` (new): r17 verbatim + sk_r4.py's escape-warp section copied with its
namespace, module name (okc_compress_esc_v1) and saved names moved to compress's, and cpx_k instances (8,2,EL 11),
(8,2,EL 9), (16,1,EL 11). ptxas (results/compress_ptxas_ck21.log): 96 registers, no spills. `bench3.py lab/compress/ck21
--only m32 --pairs 10` (results/skinny_bench3_20261029_170223_lab_compress_ck21.json) and ck21b (same module, other
delays; `--only unpooler --pairs 15`, results/skinny_bench3_20261029_170326_lab_compress_ck21b.json).
Measured (paired speedup over SGLang): ck21: unpooler m32 r17 cpx x1.080 (17.09 us); escape warp EL 11 dly 4 us x1.068,
**dly 2 us x1.096** (16.87), EL 9 x1.081; pooler m32 r17 cpxl x1.237, skinny's PXH(16,1,11, 4 us) x1.268. ck21b:
unpooler m32 r17 x1.057 (17.39); EL 11 dly 1 / **2** / 3 us x1.089 / **x1.088** / x1.086 (16.90-16.93), EL 9 x1.090.
Conclusion: on the unpooler the escape warp is ahead of r17's cpx in 5 of 7 comparisons (dly 2 us: +1.5%, +2.9%), a
smaller gain than on the pooler, as its fewer table entries predict. c_r4e = r17 + this section (module
okc_compress_esc_v2: only cpx_k<8,2,EL 11>; the section's paths, helpers, strings and handle renamed so that it cannot
collide with sk_r4's section at the merge) routes unpooler at 17-32 tokens to it with the gathers 2 us in; check_entry
and the claim against r17 (each twice) are running.

## 2026-10-29 17:11 c_r4e (unpooler 17-32 on the escape-warp pair kernel): 134/134, every column exact, claim, A/B, IO
Experiment: `kernels/lab/compress/c_r4e.py` (`build_esc.py c_r4e`) = r17_round3 verbatim + skinny's escape-warp
section (sk_r4, s34; renamed: module okc_compress_esc_v2 with only cpx_k<8,2,EL 11>, namespace okc_compress_esc_v2,
paths c4ex / c4ew / c4ews, handle _c4e, saved names _compress4e_prev_* / COMPRESS4E_PREV_CONFIG) + compress's routing:
("unpooler", 32) on cpx_k<8,2,11> with the escape gathers 2 us in (dly 3,960 cycles); 17-31 tokens take it.
(1) `coord_snap.py check_entry lab/compress/c_r4e`: **134/134** (results/check_20261029_170555_lab_compress_c_r4e.json).
(2) `c4exact.py lab/compress/c_r4e` (now also the C4E routes, m 32 all 4,096 columns and m 17 1,024):
**all columns exact**, reference weights and held-out seed 2026 (results/c4exact_20261029_170758_lab_compress_c_r4e.json);
control with every 12-bit table count zeroed: **2,278 / 4,096** columns differ at m 32 (602 / 1,024 at m 17; 2,242 and
548 on seed 2026) (results/c4exact_control_20261029_170830_lab_compress_c_r4e.json). (3) Claim:
`coord_snap.py judge lab/compress/c_r4e r17_round3 lab/compress/c_r4e r17_round3 --only m32 --pairs 15`
(results/20261029_170644_lab_compress_c_r4e+r17_round3+lab_compress_c_r4e+r17_round3.json; nine tests and all checks
pass in all four listings). (4) `snap_ab.py lab/compress/c_r4e (x2) r17_round3 (x2) --only m32:unpooler --pairs 20
--copies 4` (results/ab_20261029_170959_lab_compress_c_r4e+lab_compress_c_r4e+r17_round3+r17_round3.json). (5)
`snap_profile.py lab/compress/c_r4e r17_round3 --only m32:unpooler` (results/prof_20261029_171103_lab_compress_c_r4e+r17_round3.json, $0.15).
Measured, claim (judge-style us; x = speedup_judge, 95% CI): unpooler m32, SGLang 18.42: c_r4e **16.95** x1.086
(1.076-1.092) / **16.83** x1.082 (1.073-1.087) vs r17 17.37 x1.056 (1.047-1.061) / 17.61 x1.042 (1.033-1.050); decode 32
x1.2592 / x1.2600 vs x1.2449 / x1.2491 (the other m32 shapes run r17's code; o m32 moved 0.7 us between listings).
A/B (placement-averaged): **+2.73% +/- 1.80**. IO account: r17 cpx_k<8,2> 17.63 us, DRAM / W16 0.76, L2>SM 1.13, L1
2.80, 112 registers, cpi 11.7; c_r4e cpx_k<8,2,11> 17.20 us, DRAM 0.76, L2>SM 1.10, L1 2.80, 96 registers, 9 warps,
cpi 13.3 (long_scoreboard 4.3, barrier 2.5): the same bytes, with the escape gathers taken off warps 0 and 1's stream.
Conclusion: unpooler m32 -0.42 / -0.78 us (intervals apart in both listings, +2.7% placement-averaged), ~+0.15% on the
score. The kernel is skinny's (s34); compress's part is the grid (8 + 1 warps, two CTAs an SM), the delay, the
claim and the exactness test on this shape.

## 2026-10-29 17:16 c_r4f = every compress route of round 4 in one file: 134/134, exact, 192/192, claim vs c_r4 and r17, A/B
Experiment: `kernels/lab/compress/c_r4f.py` (sha1 49f05458; `build_esc.py c_r4f`) = c_r4d.py verbatim (r17 + the
12-bit patch-word section, module okc_compress_c12p_v6) + c_r4e's escape-warp section (module okc_compress_esc_v2,
CUDA identical to c_r4e's): unpooler and pooler at 9-16 tokens on c12w2_k (12-bit planes, two patch words a group),
unpooler at 17-32 on the escape-warp cpx_k<8,2,EL 11> (skinny's kernel, 2 us delay); everything else r17's code; 15
modules (r17 + 2). (1) `coord_snap.py check_entry lab/compress/c_r4f`: **134/134**
(results/check_20261029_171235_lab_compress_c_r4f.json). (2) `c4exact.py lab/compress/c_r4f`: **every column exact**
on all three routes (pooler m16 / m9, unpooler m16 / m9, unpooler m32 / m17), reference weights and held-out seed 2026
(results/c4exact_20261029_171321_lab_compress_c_r4f.json). (3) `c4test.py lab/compress/c_r4f`: **192/192**, probe
rows exact (results/c4test_20261029_171433_lab_compress_c_r4f.json). (4) `coord_snap.py judge lab/compress/c_r4f
lab/compress/c_r4 r17_round3` (each twice) `--only m16,m32 --pairs 15`
(results/20261029_171326_lab_compress_c_r4f+lab_compress_c_r4+r17_round3+lab_compress_c_r4f+lab_compress_.json; nine
tests and all checks pass in all six listings). (5) `snap_ab.py` c_r4f, c_r4, r17 (each twice) `--only
m16:unpooler,m16:pooler,m32:unpooler --pairs 20 --copies 4` (results/ab_20261029_171518_lab_compress_c_r4f+lab_compress_c_r4f+lab_compress_c_r4+lab_compress_c_r4+r17_ro.json).
Measured, claim (judge-style us; x = speedup_judge, 95% CI):

| shape | SGLang | c_r4f #1 | c_r4 #1 | r17 #1 | c_r4f #2 | c_r4 #2 | r17 #2 |
|---|---|---|---|---|---|---|---|
| unpooler m16 (c12w2 in c_r4f and c_r4) | 18.64 | **14.38** x1.296 (1.286-1.339) | 14.60 x1.264 | 15.28 x1.204 (1.172-1.213) | **14.30** x1.293 (1.282-1.308) | 14.43 x1.276 | 15.30 / 14.84 x1.225 |
| pooler m16 (c12w2 / c4w2 / r17 cw2) | 21.54 | **14.42** x1.493 (1.472-1.517) | 15.11 x1.418 (1.392-1.431) | 15.26 x1.402 | **14.41** x1.467 (1.437-1.478) | 14.56 x1.474 (1.457-1.510) | 15.22 x1.400 |
| unpooler m32 (escape warp / r17 cpx) | 18.93 | **17.02** x1.112 (1.095-1.129) | 17.39 x1.069 | 17.75 x1.056 (1.027-1.072) | **17.37** x1.086 (1.079-1.100) | 17.73 x1.059 | 17.59 x1.062 (1.044-1.080) |
| load decode 16 | | **x1.4998** | x1.4761 | x1.4546 | **x1.4998** | x1.4989 | x1.4633 |
| load decode 32 | | **x1.2827** | x1.2688 | x1.2710 | **x1.2761** | x1.2669 | x1.2660 |
| judge-style, two loads | | **x1.3902** | x1.3715 | x1.3607 | **x1.3868** | x1.3811 | x1.3653 |

A/B (placement-averaged, vs r17): pooler m16 c_r4f **+5.24% +/- 1.80** (c_r4 +4.27% +/- 1.80); unpooler m16 c_r4f
+4.27% +/- 2.14 (c_r4 +5.13%: the same kernel, the A/A spread); unpooler m32 c_r4f **+2.41% +/- 1.80** (c_r4 +0.25%: r17's
code). Conclusion: c_r4f carries c_r4's 16-token gains (pooler a little more: the 12-bit patch kernel, ~+1% over c4w2
in six of eight comparisons) and adds unpooler m32 (-0.4 to -0.7 us, resolved in the A/B). Two loads +2.2% / +1.6% over
r17 in this run (c_r4 +0.8% / +1.2%); about +0.55% on the six-load score from the three shapes (unpooler m16 ~-0.7 us,
pooler m16 ~-0.8, unpooler m32 ~-0.5). For the merge: c_r4f replaces c_r4 (frozen, sha1 26641e54, unchanged) with one
module fewer of compress's own (the 11-bit c4 module goes) plus the escape-warp module; c_r4d / c_r4e are its halves.

## 2026-10-29 17:17 Round 4 (compress), final state (supersedes the "17:40" entry)
- In the trial merge: `kernels/lab/compress/c_r4.py` (frozen since 16:16, sha1 26641e54): pooler 9-16 on 11-bit C 32
  planes (c4w2_k), unpooler 9-16 on 12-bit planes with two patch words a group (c12w2_k). measure's merge test +0.52%
  +/- 0.05; exact on every column (c4exact, 16:53) with a negative control that fails as it should.
- Proposed replacement: `kernels/lab/compress/c_r4f.py` (sha1 49f05458) = r17 + okc_compress_c12p_v6 (unpooler and
  pooler 9-16 on c12w2_k, 12.065-12.068 bits) + okc_compress_esc_v2 (unpooler 17-32 on skinny's escape-warp cpx_k at
  r17's 8 + 1 warp grid). Same container: two loads x1.3902 / x1.3868 vs c_r4 x1.3715 / x1.3811 vs r17 x1.3607 /
  x1.3653; A/B vs r17: pooler m16 +5.2%, unpooler m16 +4.3%, unpooler m32 +2.4% (+/- 1.8-2.1). check_entry 134/134,
  every column exact on all routes and both weight sets, held-out 192/192. Its halves: c_r4d (16 tokens only) and c_r4e
  (unpooler m32 only), each checked, exact and claimed separately.
- Not routed: the 32-token pair kernels on 11 bits (c4px, -1.3 to -3%: instruction-bound) and on 12 bits + patch words
  (c12px, -7 to -10%: +25-30% executed instructions, the patched copy and the address arithmetic of the patch words;
  patch words staged in shared memory do not help); pooler m32 stays with skinny's sk_r4 (17.07 / 17.11 us).
- Tools: c4exact.py (exhaustive one-hot exactness, --control), c4test.py (held-out weights, probe rows), snap_profile.py
  and snap_ab.py (profile.py / ab.py with one-file mounts), sass1.py and ptxas1.py (one-file mounts), build_c4.py,
  build_esc.py.
- Modal, round 4 (compress): ~13 bench3 sweeps, 7 check_entry, 6 held-out tests, 7 exactness runs (2 controls), 7
  claim / head-to-head runs, 6 profiles (one ncu --full), 5 A/B runs, ~9 CPU ptxas / SASS containers: about $12 of the $25.
- Next: (1) the escape warp on the 12-bit 16-token kernel is moot (c12w2 has no gathers), but the c12px instruction
  overhead could be cut by keeping the patch words at a fixed offset from the W group (one base pointer, immediate
  offsets) and by a lighter patched copy (the word's piece and register are warp-uniform: a uniform branch per piece
  instead of selects); (2) pooler m32 on c12px only if (1) brings it under skinny's escape-warp cpx; (3) qkv_gate m1 /
  m8's three-batch loop, still not started.

## 2026-10-29 17:19 Review notes on c_r4 (coordinator ~17:20): what the numbers above mean; c_r4f frozen
c_r4f.py is frozen (sha1 49f05458, in the r18c trial merge); the builders refuse to rewrite it or c_r4d. None of the
review's code items is in c_r4f (it keeps _c12p_prev_configs_for / _c4e_prev_configs_for, the empty-switch entry points
c12px / sk4h_cw2 / sk4h_cw2s, prepare() without a per-layer try/except); they go into a new file.
- The intervals in this notebook's claim tables, written "x1.281 (1.280-1.331)", are judge.py's statistic: the median
  of 15 paired ratios (each ratio over two replays, one of each order) and its 95% interval from 400 bootstrap
  resamples of those ratios (random.Random(0); harness/judge.py lines 210-225). The "+x% +/- y" lines are measure's
  ab.py (mean over listings, 2 standard errors of the spread between listings, 4 weight placements a listing).
- "192/192" (c4test.py) means: the routed layers' kernels at every m 9-32, normal and outlier inputs, with the
  reference weights and with held-out seed 2026 (2 weight sets x 2 layers x 24 m x 2 inputs). Seeds 1, 2, 3 and the
  scaled copies (x 1e-6 .. 1e6) went through the format only (compress, FP64 rebuild of every weight, GPU decoder
  against the reference decoder), not through the kernels. Where an entry above says "held-out seeds 192/192" it
  means this. The exhaustive one-hot test (c4exact.py) also ran on the reference weights and seed 2026 only.
- Multi-container effect (paired speedup over SGLang, the file's kernel vs r17's in the same container):
  unpooler m16, c12w2 (12-bit + patch words) vs cw2: +5.6% (ck19, 16:10), +8.9% / +7.8% (16:16 three-way), +8.7% /
  +8.0% (c_r4 claim 16:18), +7.2% / +5.1% (16:42), +7.2% (ck20 16:45), +6.8% / +5.8% (16:51), +7.6% / +5.6% (c_r4f
  17:13); placement-averaged +5.4% +/- 1.8 (16:21), +4.3% +/- 2.1 (17:15); measure's merge test confirmed c_r4.
  pooler m16, c12w2 vs cw2: +7.5% (ck19), +6.8% (ck20), +7.8% / +6.8% (16:42), +7.5% / +6.3% (16:51), +6.5% / +4.8%
  (17:13); placement-averaged +5.2% +/- 1.8 (17:15). (11-bit c4w2 vs cw2: +6.9%, +4.1%, +7.8% in sweeps, +3.4% /
  +0.6% / +3.1% / +0.3% in claims, +4.5% +/- 2.7 and +4.3% +/- 1.8 placement-averaged.)
  unpooler m32, escape-warp cpx vs cpx: +1.5% (ck21), +2.9% (ck21b), +2.8% / +3.8% (c_r4e claim 17:06), +5.3% / +2.3%
  (c_r4f claim 17:13); placement-averaged +2.7% +/- 1.8 (17:09), +2.4% +/- 1.8 (17:15).

## 2026-10-29 17:25 Table-heavy exactness (review item): the escape-warp routes lose two-entry escapes; c_r4 / 16 tokens exact
Experiment: `c4exact.py --table` (new option; table_heavy() in the file): copies of the routed layers where every 8th
16-row block gets 4 zeros in group 0 (12-bit: 2 past the 2 patch words), three normals 2^-60 times the layer's scale in
group 1 (12-bit: one past the words, a two-entry FP32 correction; 11-bit: below the patch codes, table), one BF16
subnormal 2^-133 in group 2 (no format patches it: two entries); t2 adds 22 zeros to group 3 (11-bit: past the 32
slots; 12-bit: over the cap of 16 table entries, so that path must fall back). Sets: t1 and t2 on seed 5151, t1 on
seed 2026, each prepared from scratch; every column driven one-hot as before. `--routes layer:m` tests another file's
routes. Runs: c_r4f (results/c4exact_table_20261029_172144_lab_compress_c_r4f.json), c_r4
(results/c4exact_table_20261029_172145_lab_compress_c_r4.json), skinny's sk_r4 with `--routes pooler:32`
(results/c4exact_table_20261029_172411_lab_skinny_sk_r4.json).
Measured: the formats take these weights as intended (t1: 12-bit patch words 99.9% of escapes, 215-412 table entries,
128-256 two-entry, max 9 a block, compressed; 11-bit C 32: 256-512 table entries, max 8 a block, compressed; t2: the
12-bit patch-word planes fall back ("29 table entries in a block > 16"), the 11-bit ones too ("over 16 entries"),
r17's 12-bit planes for the pooler too ("65 escape entries > 60")). Exactness:
- c_r4 (pooler c4w2 11-bit, unpooler c12w2): **every column exact** on t1, t2 and t1 seed 2026 at m 16 and m 9.
- c_r4f's 16-token routes (c12w2): **every column exact** on all three sets. Its unpooler 17-32 route (the escape-warp
  cpx_k): **4 columns differ at m 32** (67, 78, 89, 145: the three tiny normals and the subnormal, i.e. exactly the
  two-entry escapes) on t1, t2 and t1 seed 2026; 1 at m 17 (column 78; the sample holds one of them).
- sk_r4's pooler 17-32 route (the same escape-warp kernel, PXH(16,1,11)): **the same 4 columns differ at m 32** on t1
  and t1 seed 2026; t2 is exact only because r17's 12-bit pooler planes fall back to BF16 there.
Conclusion: the escape warp sums each output's escape terms apart from the stream's running sum and adds them at the
end. A two-entry escape (first -decoded, then w', used where w' - decoded is not exact in FP32) needs the order
((t - x d) + x w'): summed apart, x w' vanishes against x d (2^-45 smaller) and the output loses the weight's term, so
a one-hot probe gives 0 instead of x w'. The judge's tolerance cannot see it (a 2^-60 weight), and Gaussian weights of
any seed tested have no two-entry escapes (split 0), so the reference and held-out runs were exact. Fix in c_r4g (new
file, 17:27): the escape-warp route only for layers whose 12-bit table has no two-entry escapes (ccompress's info
"split" == 0), else r17's cpx (table order on the running sum). sk_r4's pooler route needs the same guard (skinny's
file). The 16-token kernels apply their tables on the running sum in table order and are exact.

## 2026-10-29 17:30 c_r4g = c_r4f + the review items + the two-entry guard: 134/134, exact on table-heavy weights, claim
Experiment: `kernels/lab/compress/c_r4g.py` (sha1 ab430acf; `python3 kernels/lab/compress/build_g.py`, text edits of
the frozen c_r4f.py, r17 head untouched): the saved configs_for renamed (_compress4p_prev_configs_for,
_compress4e_prev_configs_for); the unreachable empty-switch entry points removed (c12px, sk4h_cw2, sk4h_cw2s, their
launches and run() branches; modules renamed okc_compress_c12p_v7 and okc_compress_esc_v3, every __global__ kernel and
__device__ function byte for byte c_r4f's, asserted); prepare(): each layer's compression in a try/except (an exception
leaves the layer on r17's path); the escape-warp route (unpooler 17-32) only when the layer's 12-bit table has no
two-entry escapes (skc_info "split" == 0), else r17's cpx. Same routes and kernels as c_r4f otherwise.
(1) `coord_snap.py check_entry lab/compress/c_r4g`: **134/134** (results/check_20261029_172754_lab_compress_c_r4g.json).
(2) `c4exact.py lab/compress/c_r4g --table`: **every column exact** on t1, t2 and t1 seed 2026, all routes
(results/c4exact_table_20261029_172733_lab_compress_c_r4g.json); `c4exact.py lab/compress/c_r4g`: **every column
exact** on the reference weights and seed 2026, the escape warp active (results/c4exact_20261029_172930_lab_compress_c_r4g.json).
(3) `c4test.py lab/compress/c_r4g`: **192/192** (reference weights and seed 2026), probe rows exact. (4)
`coord_snap.py judge lab/compress/c_r4g lab/compress/c_r4f r17_round3` (each twice) `--only m16,m32 --pairs 15`
(results/20261029_173019_lab_compress_c_r4g+lab_compress_c_r4f+r17_round3+lab_compress_c_r4g+lab_compress.json; nine
tests and all checks pass in all six listings).
Measured (judge-style us; x = speedup_judge with judge.py's 95% bootstrap interval):

| shape | SGLang | c_r4g #1 | c_r4f #1 | r17 #1 | c_r4g #2 | c_r4f #2 | r17 #2 |
|---|---|---|---|---|---|---|---|
| unpooler m16 | 18.67 | 14.90 x1.253 (1.182-1.309) | 14.15 x1.304 (1.267-1.325) | 14.97 x1.238 | 14.52 x1.292 (1.286-1.326) | 14.70 x1.287 | 15.80 x1.180 |
| pooler m16 | 20.54 | 14.51 x1.416 (1.370-1.457) | 14.63 x1.410 | 15.57 x1.326 | 14.36 x1.428 (1.411-1.451) | 14.59 x1.428 | 15.43 x1.338 |
| unpooler m32 | 18.75 | 17.12 x1.096 (1.044-1.125) | 17.25 x1.086 | 17.52 x1.076 | 17.07 x1.101 (1.078-1.109) | 16.92 x1.123 | 17.89 x1.064 |
| two loads, judge-style | | x1.3471 | x1.3511 | x1.3235 | x1.3512 | x1.3569 | x1.3173 |

Conclusion: c_r4g runs at c_r4f's speed within the listing noise (identical kernels; two loads -0.3% / -0.4%, the
unpooler m16 listing 1 is the noisiest cell) and both are +1.8-2.6% over r17 here. Unlike c_r4f, c_r4g is exact for
any weights that compress, including two-entry escapes (tiny and subnormal weights), and a compression exception
cannot abort prepare(). c_r4g is the file to merge in place of c_r4f; sk_r4's pooler 17-32 route needs the same
two-entry guard.

## 2026-10-29 17:33 c_r4g rebuilt to the coordinator's 17:35 spec: c_r4f + the Python split guard only (sha1 99f14270; CUDA strings and module names byte-identical to c_r4f; the 17:30 entry's file with the review items is now c_r4h.py, sha1 ab430acf); check_entry 134/134 (results/check_20261029_173321_lab_compress_c_r4g.json); c4exact --split (the review's splitsparse / splitdense sets, generator copied from verify2/exact_sweep/exact_sweep.py; results/c4exact_split_20261029_173318_lab_compress_c_r4g.json): every column exact on all routes, unpooler 17-32 falls back to r17's cpx (r17 planes split 116 / 128), and the c12p v6 paths (pooler / unpooler 9-16, table entries in table order) are exact unguarded.

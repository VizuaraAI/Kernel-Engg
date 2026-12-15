# skinny notebook (BF16 layers at 1-32 tokens)

Entries newest last, in the format of `lab/README.md`.

## 2026-10-28 10:00 Where r10's block kernel loses: bytes on the busiest SM
Hypothesis: r10's `proj_cta` is limited by what one SM can pull through `ld.global`, not by HBM. Fitting r10's
judge-style times (27 Oct paired run) as a + bytes/BW over o and pooler at 1 token gives BW 4.58 TB/s and
a = 1.7 µs. qkv_gate (a = 2.95) and unpooler at 1-8 tokens sit above that line, and both are the shapes where
one SM carries more than its share: qkv_gate's 144 blocks put 2 blocks (524 KB of W) on 12 SMs, and the sliced
unpooler's 64 blocks leave 68 SMs idle, so 64 SMs pull 131 KB each. The implied per-SM rate is ~56-60 GB/s,
about what 32-64 KB in flight per block gives at ~1 µs of loaded latency. At 16-32 tokens the same path also
carries x from L2: a 16-row block reads all of x, so at 32 tokens the busiest SM moves 524 KB of W plus 1,049 KB
of x, and pooler m32 (21.5 µs) works out at ~79 GB/s per SM. (Used: the coordinator's okc-check profile, where
cuBLAS's qkv_gate m32 main kernel takes 8.7 µs and its split-k reduce 1.7 µs, yet the shape costs 14.5 µs.)
Prediction: moving W (and x) by TMA bulk copies into a deep shared-memory ring lifts the per-SM cap, and owning
16·NB rows per block cuts x traffic by NB. Expect qkv_gate m1/m8 ~10 µs (from 11.1), unpooler m≤8 ~3.2 (from
3.9-4.4), and at 32 tokens pooler ~16.5 (from 21.5), qkv_gate ~10 (from 14.2), unpooler ~16.5 (from 17.6).
Experiment: `kernels/lab/skinny/s01_tma.py`, path `tma`: one producer warp issues `cp.async.bulk` copies of r10's
packed W (a 16-row block's 64 columns are one 2 KB piece, so a stage is NB contiguous copies) and of x (one copy
per token row, padded rows so a warp's reads hit distinct banks) into `st` stages with full/empty mbarriers;
4·P consumer warps read W and x from shared memory into r10's mma.sync m16n8k16; a block owns NB row blocks and
a cluster of C blocks splits k, adding through distributed shared memory. Swept nb ∈ {1,2,4}, c ∈ {1,2,3,4},
p ∈ {1,2}, stages filling 52-216 KB by blocks per SM.
Command: `harness/sweep.py lab/skinny/s01_tma --only m1,m8,m16,m32 --pairs 6`, results/sweep_20261028_100029_lab_skinny_s01_tma.json
(sweep-style: the measured 5.2 µs replay cost is subtracted, not 4.4, so these read ~0.8 µs below judge-style).
Measured (µs, sweep-style, exploration pairs; every config passed its check):

| shape | r10 config | best TMA config | TMA µs | worst TMA µs |
|---|---|---|---|---|
| qkv_gate m1 | 10.26 | nb2 c2 p1 st6 | 11.64 | 17.99 (nb2 c1 p2) |
| unpooler m1 | 3.02 | nb1 c4 p1 st4 | 4.78 | 7.61 (nb1 c1, all 16 stages in flight) |
| o m1 | 4.72 | nb1 c1 p1 st4 | 5.68 | 10.31 |
| pooler m1 | 16.99 | nb1 c1 p1 st12 | 16.81 | 21.89 |
| qkv_gate m32 | 13.33 (cuBLAS) | nb4 c4 p2 st2 | 17.45 | 52.87 |
| pooler m32 | 20.08 | nb4 c3 p2 st2 | 24.34 | 54.79 |

Conclusion: negative. The TMA ring loses on 15 of 16 shapes and only ties on pooler m1, where every SM carries the
same bytes. Two things show it is the copy engine, not the consumers: (1) unpooler m1 with the block's whole
128 KB requested at t = 0 (16 stages) still takes 7.6 µs, ~18 GB/s per block, and halving the bytes per block
(c 2, c 4) cuts the time roughly in proportion; (2) time grows with the number of bulk copies, not bytes: qkv_gate
nb1 c1 goes 15.8 / 22.4 / 33.3 / 50.4 µs at 1 / 8 / 16 / 32 tokens as each stage gains one 512 B copy per token
row, ~25-35 ns per copy. On this H200, 1D `cp.async.bulk` from DRAM delivers ~32-40 GB/s per SM, below the
~58 GB/s that r10's ld.global reaches, so TMA does not lift the per-SM cap; it lowers it. Ruled out for these
shapes: TMA bulk W streaming, TMA per-row x copies, and (with them) the k-split cluster with DSMEM sums as a way
to spread the load (c 2-4 helped only by putting more SMs on the copy engine).
Next: keep ld.global and fix the two causes directly: wide row tiles with double buffering at 16-32 tokens (x
reuse), and 8-row blocks for qkv_gate and the sliced unpooler at 1-8 tokens (balance, no reduction).
Cross-check (gemm 10:10): gemm's wgmma kernel, W pre-swizzled into 16 KB tiles moved by one `cp.async.bulk` a stage,
also reads only ~22 GB/s of W per SM with ~80 KB in flight, while cuBLAS's 2D-TMA kernel fills shared memory at ~77
GB/s per SM. Together: the 1D bulk-copy path is slow per SM on this GPU; 2D tensor-map TMA may not be (untested by me).
Also from gemm: at 1 CTA per SM only 30 clusters of 4 fit at once, so my c 4 configs with ~200 KB of shared memory
ran in two waves; c 2 (66 clusters) fits.

## 2026-10-28 10:15 Wide row tiles (x reused over 32-64 rows), double-buffered: pooler m32 -2.7 µs
Hypothesis: at 16-32 tokens the per-SM load path carries W from DRAM plus x from L2; r10 gives a block 16 rows (x read
twice per byte of W at 32 tokens) and its 32-row tile ran single-buffered with 8 warps at 32 tokens because the sums
did not fit 48 KB of static shared memory. Owning 32 or 64 rows with two groups in flight per warp should cut the
per-SM bytes by a third to a half: pooler m32 ~17 µs (sweep-style) from ~20.
Experiment: `kernels/lab/skinny/s02_wide.py`, path `wide` (nbw rows-of-16 per block, s warps, db = 2 groups in flight
or 1), sums in dynamic shared memory. `harness/sweep.py lab/skinny/s02_wide --only m8,m16,m32 --pairs 6`,
results/sweep_20261028_100958_lab_skinny_s02_wide.json.
Measured (µs, sweep-style, 6 pairs):

| shape | r10 config | wide nbw2 s8 db1 | wide nbw2 s4 db1 | wide nbw4 s8 db1 | best single-buffered |
|---|---|---|---|---|---|
| pooler m32 | 20.31 | **17.62** | 21.93 | n/a | 22.60 (nbw2 s16) |
| unpooler m32 | 17.06 (cuBLAS) | 18.43 | 17.48 | n/a | 19.58 (nbw2 s8) |
| o m32 | 5.50 (cuBLAS) | 7.04 | 5.74 | n/a | 6.20 |
| qkv_gate m32 | 13.22 (cuBLAS) | 13.38 | 20.85 | n/a | 19.63 |
| pooler m16 | 17.27 | 17.04 | 19.80 | 17.75 | 23.20 |
| unpooler m16 | 16.45 | 17.26 | 16.44 | 16.54 | 18.24 |
| o m8 | 4.63 | 4.53 | 5.00 | - | - |

Conclusion: x reuse plus two groups in flight wins pooler m32 by 2.7 µs (13%). Single-buffered loops are 1.3-3x slower
at every shape (nbw4 s8 db0 at pooler m32: 40.9 µs), so bytes in flight per warp decide these shapes, and 64-row tiles
at 32 tokens (which only fit single-buffered in registers) are ruled out in this form. With 8 double-buffered warps a
32-row block needs ~180 registers a thread, so only one block fits per SM: on the 256-block layers (o, unpooler) that
is two waves, which is why s4 (two blocks per SM) beats s8 there.
Next: three groups in flight (nbuf 3) for the 32-row tile; 8-row blocks for the 1-8 token imbalance (s03).

## 2026-10-28 10:25 8-row blocks for balance (s03) and a profile: the 1-8 token shapes are latency-bound
Hypothesis: qkv_gate at 1-8 tokens loses ~1 µs to its 12 doubly-loaded SMs, and the sliced unpooler to its 64 busy
SMs. Swapping the mma roles (A = x, B = W) makes 8 rows of the plain row-major W one n8 tile, so the last rows can
go to 8-row blocks with no cross-block sums: qkv_gate as 96-120 blocks of 16 rows plus 48-96 of 8 (busiest SM 393 KB
instead of 524 KB), the unpooler as 128 blocks of 8. Expect qkv_gate ~9.0 sweep-style (from 9.8).
Experiment: `kernels/lab/skinny/s03_mix.py` (path `mix`, plus `wide` with nbuf 2-3 groups in flight);
`harness/sweep.py lab/skinny/s03_mix --only m1,m8,m16,m32 --pairs 6` → results/sweep_20261028_101646_lab_skinny_s03_mix.json;
then measure's `harness/profile.py r10_cluster lab/skinny/p03_prof --only <7 shapes>` (used: measure 10:05; p03_prof
is s03 with its CONFIG pointed at the candidates) → results/prof_20261028_102000_r10_cluster+lab_skinny_p03_prof.json.
Measured (sweep µs are sweep-style; span = nsys kernel time inside a judge-style replay; regs/occupancy from ncu):

| shape | kernel | sweep µs | span µs | regs | th. occ. | DRAM % (ncu) | top stall |
|---|---|---|---|---|---|---|---|
| qkv_gate m1 | r10 cta ug1 s8 (144 blocks) | 9.80 | 11.20 | 72 | 38% | 60 | long_scoreboard 72% |
| qkv_gate m1 | mix 96+96 blocks s8 ug1 | 10.27 | 11.36 | 100 | 25% | 61 | long_scoreboard 68% |
| qkv_gate m8 | r10 cta ug2 s8 | 10.19 | 11.17 | 124 | 25% | 65 | long_scoreboard 75% |
| qkv_gate m8 | mix 144+0 s8 ug2 (= r10's math) | 12.89 | 14.11 | 162 | 12% (two waves) | 52 | long_scoreboard 71% |
| unpooler m1 | r10 cta ug2 s16 (64 blocks) | 3.17 | 4.06 | 124 | 25% | 34 | long_scoreboard 54% |
| unpooler m1 | mix 0+128 blocks of 8, s16 ug1 | 3.09 | 4.06 | 100 | 25% | 34 | long_scoreboard 52% |
| pooler m32 | r10 cta ug2 s4 | 19.94 | 21.12 | 140 | 19% | 63 | long_scoreboard 60% |
| pooler m32 | wide nbw1 s8 nbuf2 | **17.07** | **18.18** | 124 | 25% | 72 | long_scoreboard 64% |
| qkv_gate m32 | cuBLAS split-k + reduce | 12.83 | 11.90 + 2.34 | 168 | 19% | 60 | long_scoreboard 70% |
| qkv_gate m32 | wide nbw2 s8 nbuf2 (72 blocks) | 14.00 | 15.17 | 173 | 12% | 50 | long_scoreboard 49% |

Conclusion: the balance hypothesis is wrong for these shapes. Halving the busiest SM's bytes changed nothing (qkv_gate
m1 11.36 vs 11.20 µs; unpooler m1 4.06 vs 4.06 with twice the SMs busy), so they are not limited per SM; every kernel
here waits on memory latency (long_scoreboard 50-75%, occupancy 12-25%, DRAM 34-72%). The unpooler's 8.4 MB is
read at ~2 TB/s: one round of loads plus start-up and the tail. What hurts is losing a wave: a kernel whose registers
let only one block per SM fit runs 144 blocks in two waves (+3 µs, mix 144+0 at 162 registers). The one solid win is
pooler m32 with 16-row blocks, two groups in flight and the sums in dynamic shared memory (124 registers, two blocks
per SM, one wave of 256): -2.9 µs against r10's choice, the same math as r10's ug1 s8 kernel (22.1 µs in r10's own
sweep), so register count and occupancy are the difference. Ruled out: 8-row balancing at 1-8 tokens (s03 mix),
3 groups in flight on 32-row tiles (W2/8/3 slower at every shape), 32-row tiles at m32 on o/unpooler/qkv_gate.
Next: s04 sweeps 16-row blocks with 2-4 groups in flight and a min-blocks bound (2 per SM) at every m, plus the 8-row
path with contiguous 64-byte loads, to see whether any 1-16 token shape is in-flight-limited after all.

## 2026-10-28 10:30 s04: groups in flight, 2-blocks-per-SM bound, contiguous 8-row loads: nothing new at 1-8 tokens
Experiment: `kernels/lab/skinny/s04_sweep.py` (wide with nbuf 2-4 and `__launch_bounds__(.., minb)`, mix with
64-byte-contiguous 8-row loads); `harness/sweep.py lab/skinny/s04_sweep --only m1,m8,m16,m32 --pairs 6` →
results/sweep_20261028_102149_lab_skinny_s04_sweep.json.
Measured (µs, sweep-style, 6 pairs; W a/b/c = nbw/warps/groups in flight, m2 = 2 blocks per SM forced):

| shape | r10 | best of mine | others |
|---|---|---|---|
| qkv_gate m1 | 9.98 | 10.03 (W1/16/2) | mix 96+96 s8 ug1 10.16, W1/8/4 11.30 |
| qkv_gate m8 | 10.40 | 10.41 (W1/16/2) | mix 120+48 s8 ug1 10.65 |
| unpooler m1 | 3.20 | 3.23 (mix 0+128 s16 ug2) | W1/16/2 3.46 |
| o m1 | 4.59 | 4.53 (W1/8/2m2) | W1/8/4 5.22 |
| pooler m16 | 16.78 | **16.02** (W1/8/2m2) | W1/8/2 16.05 |
| unpooler m16 | 16.28 | 16.02 (W2/8/2) | W1/8/2m2 16.41 |
| pooler m32 | 19.97 | **16.87** (W1/8/2) | W2/8/2 18.09 |
| unpooler m32 | 16.85 (cuBLAS) | 16.99 (W1/4/2) | W2/4/2m2 17.64 |
| o m32 | 5.52 (cuBLAS) | 5.66 (W1/4/2) | W2/4/2m2 6.39 |
| qkv_gate m32 | 13.23 (cuBLAS) | 14.04 (W1/8/2m2) | W2/8/2 14.10 |

Conclusion: at 1-8 tokens no variant of warps, groups in flight (2-4) or block shape beats r10 by more than noise,
so these shapes are not limited by the bytes one warp can hold in flight; a fourth group in flight is slower
(registers). The pooler wins hold (m32 -3.1, m16 -0.8), and the 32-row tile helps unpooler m16 a little (-0.3).
r10's unpooler kernel (64 blocks, the whole of W requested at t = 0) reads at ~43 GB/s per SM, which says an SM
keeps only ~40-60 KB of loads outstanding whatever the code asks for.
Next: s05, a fire-and-forget L2 prefetch (`prefetch.global.L2`) pf groups ahead of the loads, so DRAM fills L2 at its
own pace while the capped loads hit L2 at a third of the latency.

## 2026-10-28 10:35 L2 prefetch ahead of the loads (s05): negative, and a register trap
Hypothesis: if an SM keeps only ~40-60 KB of loads outstanding, a fire-and-forget `prefetch.global.L2` of W, pf
groups ahead (or all of a warp's stretch up front), lets DRAM fill L2 at full speed while the capped demand loads
hit L2 at a third of DRAM's latency: expect qkv_gate m1 -0.8 µs, the sliced unpooler and o -0.3-0.5 µs.
Experiment: `kernels/lab/skinny/s05_pf.py` (proj_wide with a runtime prefetch distance pf; 32 lanes x 64 B prefetch
one 2 KB piece); `harness/sweep.py lab/skinny/s05_pf --only m1,m8,m16,m32 --pairs 6` →
results/sweep_20261028_102513_lab_skinny_s05_pf.json.
Measured (µs, sweep-style, 6 pairs):

| shape | r10 | pf 0 | pf on (distance) |
|---|---|---|---|
| qkv_gate m1 | 10.07 | 10.26 (W1/8/2) | 12.63 (16 = all) |
| unpooler m1 | 2.94 | 3.21 (W1/16/2) | 3.46 (4 = all), 4.70 (W1/8/2, 8) |
| o m1 | 4.49 | 4.63 (W1/8/2m2) | 5.66 (2 = all) |
| pooler m1 | 15.41 | 15.87 (W1/8/2) | 19.98 (8), 20.60 (16) |
| pooler m32 | 19.96 | 24.43 (W1/8/2; 16.87 in s04) | 24.76 (4), 27.72 (16) |

Conclusion: negative on every shape, by 1-5 µs; the prefetches compete with the demand loads instead of running
beside them (consistent with the per-SM cap being on requests, not on registers). Ruled out: L2 prefetch of W at
any distance. Trap worth knowing: merely compiling the prefetch code into the kernel slowed its pf 0 path on
pooler m32 from 16.87 to 24.43 µs (register count pushed past what two blocks per SM allow, so 256 blocks ran in
two waves). Keep the final kernel's code byte-identical to the swept one.

## 2026-10-28 10:40 Paired run of the candidate s06_final (pooler m16/m32 on the double-buffered block kernel)
Hypothesis: s04's pooler wins hold in a paired run: m32 -3 µs, m16 -0.5 µs; every other shape runs r10's code.
Experiment: `kernels/lab/skinny/s06_final.py` = r10_cluster (copied, module `okc_skinny_r10base_v2`) + `proj_wide`
(module `okc_skinny_final_v2`, the kernel byte-identical to s04's) with CONFIG ("pooler", 16): wide nbw1 s8 nbuf2
minb2, ("pooler", 32): wide nbw1 s8 nbuf2. `harness/judge.py lab/skinny/s06_final r10_cluster --only m1,m8,m16,m32
--pairs 15` → results/20261028_103300_lab_skinny_s06_final+r10_cluster.json. Nine tests pass, 30/30 checks a shape.
Measured (judge-style µs, 4.4 µs off, 15 pairs, one container; speedup over SGLang with its 95% interval):

| shape | SGLang | r10 | s06 | s06 × (CI) | r10 × (CI) |
|---|---|---|---|---|---|
| pooler m32 | 21.47 | 21.34 | **17.87** | 1.202 (1.196-1.223) | 1.008 (0.984-1.026) |
| pooler m16 | 21.15 | 17.75 | 17.53 | 1.206 (1.168-1.242) | 1.185 (1.178-1.190) |
| (14 shapes on identical code) | | | | within ±1-7% of r10 | |
| loads (4) | | | | 1.383 (decode 32: 1.191) | 1.372 (decode 32: 1.146) |

Conclusion: pooler m32 is a real win, -3.5 µs (CIs apart); pooler m16 is inside the noise. The 14 shapes that run the
same code in both files differ by up to 7% (o m32, the identical cuBLAS call: 6.77 vs 6.30), so single-shape
differences under ~7% in one container are not evidence.
Bug found on the way (worth knowing for every merged entry): the first paired run
(results/20261028_102847_lab_skinny_s06_final+r10_cluster.json) failed r10_cluster's m8 router test with
"cluster size 16 exceeds portable size 8 and non-portable sizes are not enabled". r10's router `launch<MT,UG,WPC>`
sets NonPortableClusterSizeAllowed once behind a function-local `static bool wide`; a static local of a template
instance is one process-wide symbol, so when two loaded modules both hold r10's router code they share the flag,
and the second module never sets the attribute on its own kernel. My copy now sets it on every launch (no static
flags in my code); any entry built from r10's source and paired with r10 in one process needs the same change.

## 2026-10-28 10:45 TMA + ld.global hybrid (s07): negative; the request paths are not independent
Hypothesis: every result so far fits "an SM keeps ~50 KB of ld.global outstanding" (s03 balancing and s04 extra warps
leave the GPU-wide in-flight bytes unchanged, and both tied). If TMA's request path is separate, issuing the last T
groups of a block's W as bulk copies at launch, while warps stream the rest by ld.global, raises the bytes in flight
per SM (used: router 10:40, their 1-token win came from putting a block's whole slice in flight at once).
Experiment: `kernels/lab/skinny/s07_hyb.py`, path `hyb` (thread 0 issues ceil(T/16) bulk copies of <= 32 KB into
shared memory at launch, one mbarrier each; warps do their ld.global stretch, then their share of the TMA groups);
`harness/sweep.py lab/skinny/s07_hyb --only m1,m8,m16,m32 --pairs 6` → results/sweep_20261028_103721_lab_skinny_s07_hyb.json.
Measured (µs, sweep-style; t = groups by TMA out of 128 / 64 / 16 for K 8192 / 4096 / 1024):

| shape | r10 | t 0 | t > 0 |
|---|---|---|---|
| qkv_gate m1 | 9.68 | 10.42 | 14.23 (t 32), 14.18 (t 48) |
| qkv_gate m8 | 10.39 | 10.29 | 16.27 (t 32) |
| unpooler m1 | 3.21 | 3.47 | 3.68 (t 16), 4.21 (t 32) |
| o m1 | 4.41 | 5.29 | 6.79 (t 4) |
| pooler m32 | 20.64 | 22.30 | 25.24 (t 16) |

Conclusion: negative at every shape and every TMA share; the more bytes go by TMA, the slower. TMA traffic competes with
the loads instead of adding to them, so the per-SM limit sits on a path both share. With s01 (TMA alone) and s05
(L2 prefetch) this rules out, for this round, every way I know to put more bytes in flight per SM than ld.global
does. What is left at 1-8 tokens is first-byte latency and the tail: the router's pure-read kernel for 8.4 MB
takes ~3.3 µs judge-style (router 10:40), so the sliced unpooler (3.9-4.2) can gain at most ~0.7 µs and its 2.95
target is below a pure read in this harness.

## 2026-10-28 10:50 1 token on CUDA cores (s08): the sliced unpooler -0.6 µs, o loses
Hypothesis: router 10:40 found its 1-token winner without tensor cores or a cross-block step: FP32 FMAs, a few rows
a block, many warps splitting k, within 0.1 µs of a pure read (used: router 10:40). For a BF16 layer with K <= 4096
a thread can own one 16-byte chunk of k (K/8 threads a block) for R rows, with all R loads in flight at once and x
loaded once; the sliced unpooler's 8.4 MB is the router's exact byte count, so expect ~2.6 µs sweep-style (from 3.2).
Experiment: `kernels/lab/skinny/s08_fma.py`, path `fma` (gemv1_k<R, K/8>, plain row-major W, warp-shuffle sums, then
R sums over the block's warps); `harness/sweep.py lab/skinny/s08_fma --only m1 --pairs 8` →
results/sweep_20261028_104202_lab_skinny_s08_fma.json.
Measured (µs, sweep-style, 8 pairs): unpooler m1: r10 3.19, **fma R4 2.61** (256 blocks x 512 threads), R8 4.42,
R16 6.06; o m1: r10 4.42, fma R8 4.75, R16 6.96, R32 7.45.
Conclusion: the sliced unpooler at 1 token gains 0.58 µs (18%) and lands on the router's pure-read floor for 8.4 MB
(2.46-2.55 sweep-style): small blocks with every load in flight and no cross-block step is the right shape for a
latency-bound read. More rows a block is sharply worse (the loads are issued back to back but the block's sums
serialise behind them), and o (K 1024: 128 threads a block) loses at any R. Not tried: m 2-8 on CUDA cores (8x the
FMAs; mma.sync is the right unit there).

## 2026-10-28 10:55 Round-1 deliverable `kernels/lab/skinny/sk_r1.py` on r11_router: claim runs
Hypothesis: on the new base (r11_router, coordinator's note), skinny's shapes keep their wins: pooler m32 ~-3.3 µs,
pooler m16 ~-0.6, unpooler m1 ~-0.5; unpooler m16 on the 32-row tile (W2/8/2) was marginal in sweeps.
Experiment: `sk_r1.py` = r11_router + skinny's kernels, built by `kernels/lab/skinny/build_sk_r1.py` from
kernels/r11_router.py, s06_final.py and s08_fma.py. r11's two extensions are copied with a C++ namespace each
(`okc_skinny_r11base_v1`, `okc_skinny_r11rx_v1`) so that no function-local static is shared with r11's own modules in
one process (see 10:40; r11's router launchers keep `static bool ready` flags around cudaFuncSetAttribute); kernel
bodies unchanged. skinny's module `okc_skinny_r1_v1` (with WIDE(2,2,8,2,1) for unpooler m16) holds proj_wide_k
(byte-identical to s04/s06) and gemv1_k (byte-identical to s08). Claim commands, each file listed twice:
`harness/judge.py lab/skinny/sk_r1 r11_router lab/skinny/sk_r1 r11_router --only m16,m32 --pairs 15` →
results/20261028_105006_lab_skinny_sk_r1+r11_router+lab_skinny_sk_r1+r11_router.json, and the same with `--only m1`
→ results/20261028_105048_lab_skinny_sk_r1+r11_router+lab_skinny_sk_r1+r11_router.json. All nine tests pass for both
files in both runs, every timed call checks.
Measured (µs; listing 1 / listing 2; judge-style = the judge's own overhead subtraction, judge.py's speedup_judge):

| shape | SGLang | sk_r1 | r11 | sk_r1 judge-style | r11 judge-style | sk_r1 × (CI), sj | r11 × (CI), sj |
|---|---|---|---|---|---|---|---|
| pooler m32 | 21.58 | **18.13 / 18.23** | 21.42 / 21.62 | 18.50 / 18.60 | 21.79 / 21.95 | 1.191 (1.176-1.209), 1.187 | 1.006 (0.994-1.021), 1.006 |
| pooler m16 | 20.98 | **17.25 / 17.27** | 17.95 / 17.90 | 17.62 / 17.42 | 18.31 / 18.25 | 1.216 (1.184-1.223), 1.212 | 1.164 (1.153-1.179), 1.161 |
| unpooler m1 | 6.96 | **3.69 / 3.57** | 4.13 / 4.20 | 3.70 / 3.86 | 4.08 / 4.32 | 1.888 (1.848-1.929), 1.884 | 1.662 (1.645-1.699), 1.669 |
| unpooler m16 | 18.37 | 17.42 / 17.56 | 17.36 / 17.10 | 17.73 / 17.92 | 17.73 / 17.46 | 1.054 (1.051-1.070), 1.053 | 1.048 (1.045-1.061), 1.047 |
| loads m16 + m32 | | 1.272 / 1.270 | 1.224 / 1.225 | 1.265 / 1.263 | 1.217 / 1.219 | decode 32: 1.220 / 1.222 | decode 32: 1.151 / 1.140 |
| load m1 | | 1.487 / 1.481 | 1.462 / 1.463 | 1.476 / 1.470 | 1.459 / 1.456 | | |

Conclusion: three wins hold with intervals apart in both listings: pooler m32 -3.3 µs (15%), pooler m16 -0.66 µs
(3.7%), unpooler m1 -0.53 µs (13%). Unpooler m16 on the 32-row tile does not hold (listing 2: 17.56 vs 17.10), so it
is dropped: sk_r1 now has three skinny shapes and module `okc_skinny_r1_v2` without that instantiation (rebuilt by
the builder; final three-way run below). The other shapes run r11's code in both files; their listing-to-listing
spread (e.g. o m32 6.53 / 6.35 vs 6.59 / 6.66, qkv_gate m32 13.91 / 13.81 vs 14.34 / 14.21 on the identical cuBLAS
call) is the noise floor of a single-shape comparison.

## 2026-10-28 11:00 sk_r1 (final: three skinny shapes, module okc_skinny_r1_v2) against r10 and r11 in one run
Experiment: `harness/judge.py lab/skinny/sk_r1 r10_cluster r11_router --only m1,m8,m16,m32 --pairs 15` →
results/20261028_105321_lab_skinny_sk_r1+r10_cluster+r11_router.json. All nine tests pass for all three files; every
timed call checks. sk_r1 CONFIG for skinny's shapes: ("pooler", 16) wide nbw1 s8 nbuf2 minb2; ("pooler", 32) wide
nbw1 s8 nbuf2; ("unpooler", 1) fma r4; every other shape is r11's (= r10's for the BF16 layers).
Measured (judge-style µs, 4.4 µs off, 15 pairs, one container):

| shape | SGLang | r10 | r11 | sk_r1 | sk_r1 × (CI) | floor |
|---|---|---|---|---|---|---|
| qkv_gate m1 | 14.40 | 11.00 | 11.09 | 11.04 | 1.305 (1.293-1.344) | 7.9 |
| o m1 | 6.80 | 5.64 | 5.25 | 5.62 | 1.209 (1.178-1.324) | 3.5 |
| pooler m1 | 19.97 | 16.53 | 16.58 | 16.27 | 1.227 (1.148-1.231) | 14.0 |
| unpooler m1 | 6.82 | 3.84 | 3.94 | **3.43** | 1.986 (1.968-2.052) | 1.7 |
| qkv_gate m8 | 13.95 | 10.99 | 11.21 | 10.86 | 1.285 (1.245-1.300) | 7.9 |
| o m8 | 6.46 | 5.67 | 5.43 | 5.56 | 1.163 (1.113-1.180) | 3.5 |
| pooler m8 | 19.79 | 16.68 | 16.30 | 16.48 | 1.201 (1.196-1.211) | 14.0 |
| unpooler m8 | 6.88 | 4.08 | 4.20 | 4.29 | 1.603 (1.577-1.652) | 1.8 |
| qkv_gate m16 | 13.90 | 11.20 | 11.34 | 11.46 | 1.213 (1.176-1.238) | 7.9 |
| o m16 | 6.50 | 5.85 | 5.81 | 5.86 | 1.109 (1.093-1.134) | 3.6 |
| pooler m16 | 19.98 | 17.73 | 18.11 | **17.10** | 1.169 (1.156-1.185) | 14.1 |
| unpooler m16 | 18.02 | 17.17 | 17.26 | 17.28 | 1.043 (1.041-1.055) | 14.1 |
| qkv_gate m32 | 14.18 | 14.29 | 14.21 | 14.29 | 0.992 (0.983-1.008) | 8.0 |
| o m32 | 6.58 | 6.43 | 6.48 | 6.35 | 1.035 (0.995-1.055) | 3.6 |
| pooler m32 | 20.34 | 20.93 | 21.55 | **17.82** | 1.141 (1.116-1.180) | 14.1 |
| unpooler m32 | 17.97 | 17.86 | 17.90 | 18.18 | 0.988 (0.974-1.014) | 14.1 |

Loads (4 of 6, router included): sk_r1 1.415x (judge's overhead subtraction: 1.402x), r11 1.384x (1.372x), r10
1.350x (1.339x); decode 32: 1.196 / 1.133 / 1.129; decode 1: 1.461 / 1.436 / 1.364. The three skinny shapes:
judge-style with the judge's overhead (speedup_judge) pooler m32 18.06 (r10 21.29, r11 21.93), pooler m16 17.36
(17.97, 18.39), unpooler m1 3.79 (4.24, 4.31).
Conclusion: the three wins hold against both bases in one container (13 other shapes run identical code and differ
by up to ~4-7%, the noise of a single-shape comparison). sk_r1 is the round-1 deliverable.

## 2026-10-28 11:40 s09 (finished during the outage): x staged in shared memory over 64-row blocks: negative
Hypothesis (s09_xs.py, written 10:56): at 32 tokens a 16-row block reads 64 KB of x for every 32 KB of W, so x is two
thirds of what an SM pulls. A block owning 4 row blocks (64 rows), whose 4 row warps per k slice copy each x chunk
(G groups, all tokens) into shared memory once with cp.async and all read it there, while each warp streams its own
16 rows of W into registers a chunk ahead, cuts x to half of W's bytes; expected pooler m32 ~-1 us and wins on the
three cuBLAS shapes at 32 tokens.
Experiment: `kernels/lab/skinny/s09_xs.py`, path `xs` (grid N/64, KS k slices x 4 row warps a block, x double-buffered
in shared memory, two 128-thread named barriers per chunk), (ks, g) in {(4, 2), (2, 2), (4, 4)};
`harness/sweep.py lab/skinny/s09_xs --only m16,m32 --pairs 6` -> results/sweep_20261028_105740_lab_skinny_s09_xs.json
(launched 10:56, round 1's budget). Every config passed its check.
Measured (sweep-style us, 5.28 subtracted, 6 pairs; base = the r10/r11 config of the shape):

| shape | base | skinny wide | xs ks4 g2 | xs ks2 g2 | xs ks4 g4 |
|---|---|---|---|---|---|
| qkv_gate m16 | 10.08 (cta tile2 s16) | | 26.10 | 46.10 | 37.58 |
| o m16 | 4.73 (cta) | | 6.94 | 7.96 | 7.54 |
| pooler m16 | 16.20 (cta) | 17.39 (W1/8/2m2) | 28.24 | 47.46 | 40.99 |
| unpooler m16 | 17.15 (cta) | | 21.08 | 27.06 | 28.82 |
| qkv_gate m32 | 12.62 (cuBLAS) | | 38.22 | 56.16 | 52.42 |
| o m32 | 5.30 (cuBLAS) | | 8.39 | 9.83 | 9.80 |
| pooler m32 | 19.76 (cta) | 18.05 (W1/8/2) | 38.05 | 56.07 | 56.56 |
| unpooler m32 | 17.91 (cuBLAS) | | 22.56 | 31.36 | 37.44 |

Conclusion: negative on all eight shapes, 1.2-4.5x slower; the base configs stay. Two causes, both visible in the
numbers: (1) the grid is N/64 blocks, so qkv_gate runs 36 blocks and pooler 64 (most SMs idle; qkv_gate m16 moves
1.28 MB through each of 36 SMs, ~49 GB/s each); (2) the per-chunk named barriers tie the 4 row warps of a slice
together, so a chunk waits for the slowest of four W loads, and halving the warps a block (ks 2, same rows) is ~2x
slower: in-flight-bound, as everything at these shapes. Ruled out: x through a block-wide shared-memory ring with
per-chunk barriers. Note on reading sweeps: pooler m16 shows cta 16.20 vs wide 17.39 here, but SGLang's own time
moved 19.86 -> 20.91 us between the two configs' timings (same weights, so not placement): the speedups differ by 2%,
inside 6-pair noise; the three paired runs and the real judge (r11 18.27 -> r12 17.48) stand.
Next: share x without block-wide barriers and without taking warps off W: s10 (pairs of warps on one k stretch,
x through L1 or a 2-warp swap).

## 2026-10-28 11:50 s10: x shared between the warps of a k stretch (pairs): negative; x traffic is not what binds
Hypothesis (router 12:05/11:35 and my 10:15): at 32 tokens a 16-row warp reads 64 KB of x per 32 KB of W, so x is
two thirds of an SM's load traffic. Router's rt2 (NBW 2) halved x by giving a warp 32 rows and lost, but it also
halved the warps streaming W. Here every warp keeps its own 16 rows (as many W streams as proj_wide) and only x is
shared: a block owns NR row blocks and NR x KSW warps, warp w takes row block w % NR and k stretch w / NR, so NR warps
ask for the same x lines. Variants: x through L1 (__ldg; the partner may hit), stag (the partner starts half a stretch
later, so its x lines should be L1 hits, not a second miss), wna (W loads with L1::no_allocate so W does not evict x),
xs (NR 2: each warp loads half of x's token tiles and the pair swaps halves through shared memory under a 64-thread
named barrier: x leaves L2 once a pair, guaranteed). Expected pooler/unpooler m32 -1 us, o m32 -0.3.
Experiment: `kernels/lab/skinny/s10_pair.py` = r12_round1.py verbatim + section `sec_s10.txt` (module
`okc_skinny_pair_v1`, namespace skr2, entry `sk2_pair`), built by `build_sweep.py`; compile-checked on a Modal CPU
container (`compile_check.py`, 109 s). `harness/sweep.py lab/skinny/s10_pair --only m16,m32 --pairs 6` ->
results/sweep_20261028_114428_lab_skinny_s10_pair.json. Every config passed its check.
Measured (sweep-style us, 5.28 subtracted, 6 pairs; P(nr, ksw, minb); x = speedup over SGLang in that timing):

| shape | r12 config | pair 2,4,2 | 2,4,2 stag | 2,4,2 xs | 2,8,1 | 2,8,1 stag | 2,8,1 wna | 2,8,1 xs | other |
|---|---|---|---|---|---|---|---|---|---|
| pooler m32 | wide 16.89 x1.211 | | | | 17.64 x1.168 | 19.10 x1.082 | 17.54 x1.172 | 17.70 x1.182 | |
| unpooler m32 | cuBLAS 16.93 x1.013 | 17.10 x1.016 | 17.16 x1.015 | 17.84 x0.964 | 19.06 x0.907 | | | 19.20 x0.899 | 1,4,4 17.06 x1.007; 4,4,1 17.08 x1.013 |
| o m32 | cuBLAS 5.65 x1.010 | 5.92 x0.962 | 5.58 x0.977 | 5.56 x0.993 | | | | | 1,4,4 5.75 x0.954; 2,2,4 6.88; 4,4,1 6.17 |
| pooler m16 | wide 16.52 x1.219 | | | | 16.54 x1.245 | | | | |
| unpooler m16 | cta 16.48 x1.048 | 16.52 x1.050 | | 17.42 x1.000 | | | | | |
| o m16 | cta 6.04 x1.111 | 5.54 x0.971 | | 5.35 x0.998 | | | | | |

Conclusion: negative. No way of sharing x beats the r12 config of any shape by more than noise, and the one that
certainly halves x's L2 traffic (xs) is slower than proj_wide on pooler m32 (x1.182 vs x1.211) and than cuBLAS on
unpooler m32 (x0.964 vs x1.013). With router's rt2 (11:35) this rules out x re-reads as the limit at 16-32 tokens; the
32-row-a-block layouts lose the in-flight depth of 2 blocks of 8 warps an SM (pooler 2,8,1 runs 128 blocks of 16 warps,
one an SM). The stagger is worse than plain pairs everywhere, so a late partner does not get L1 hits that pay.
For scale (measure's stream study, read from compress 11:40): a pure read of W takes 16.90 us judge-style for 67.1
MB and 10.21 for 37.7 MB, so pooler m32 (r12 18.02) and unpooler m32 (cuBLAS 18.68) sit 1.1-1.8 us above a pure read,
qkv_gate m32 (13.86) 3.65 us above: the imbalance of qkv_gate's 144 row blocks on 132 SMs is the biggest uncompressed
gap left at 32 tokens. Next: s11 (stream-K, one CTA an SM).

## 2026-10-28 11:58 s11: stream-K for qkv_gate (one CTA an SM, hand-off through L2): correct but slower everywhere
Hypothesis: qkv_gate's 144 row blocks on 132 SMs put two blocks on 12 SMs; at 32 tokens a 16-row block pulls 256 KB of
W and 512 KB of x, so those SMs carry 1.5 MB while the average is 0.84 MB, and W1/8/2m2 (s04: 14.04 sweep-style vs
cuBLAS 13.23) is set by them. With P = 132 CTAs taking equal ranges of the 144 x 128 (16-row, 64-column) units, every
SM carries 139.6 units: expect qkv_gate m32 ~10.5 sweep-style (pure read of 37.7 MB: 10.21 judge-style, measure's
stream study), m16 ~9.5.
Experiment: `kernels/lab/skinny/s11_sk.py` = r12 + sec_s10 + `sec_s11.txt` (module `okc_skinny_skq_v1`, namespace
skr2q): skq_k<MT, 15 warps + 1 hand-off warp>, units in row-block-major order, each range covering one to two row
blocks (a row block has at most two owners). Each CTA's units are dealt round-robin over its warps in the order
producer segment (head of its last row block), whole row block, consumer segment (tail of its first), so the hand-off is
ready early; the hand-off warp waits on an mbarrier for the producer sums, reduces them, stores them to an L2
workspace, fences, sets a flag; the consumer's hand-off warp polls its flag (ld.acquire.gpu + nanosleep), loads the
sums and resets the flag. Waits are bounded (a broken hand-off fails the check instead of hanging the graph).
`harness/sweep.py lab/skinny/s11_sk --only m16,m32 --pairs 6` -> results/sweep_20261028_114741_lab_skinny_s11_sk.json.
ptxas (`kernels/lab/skinny/ptxas_info.py`, new: nvcc -Xptxas -v on a CPU container, results/skinny_ptxas_s11.log):
skq MT4 128 registers, MT2 96, no spills, no stack; pair kernels 80-126, proj_wide 86/126, no spills.
Measured (sweep-style us, 6 pairs; every config passed its check):

| shape | r12 config | skq P132 | skq P128 | skq P120 |
|---|---|---|---|---|
| qkv_gate m32 | cuBLAS 13.13 x0.970 | 17.48 x0.748 | 17.44 x0.742 | 17.15 x0.772 |
| qkv_gate m16 | cta tile2 s16 9.90 x1.286 | 13.93 x0.938 | 13.71 x0.925 | |
| pooler m32 | wide 16.98 x1.174 | 23.07 x0.893 | | |
| pooler m16 | wide 16.20 x1.211 | 18.99 x1.053 | | |

Conclusion: negative. The kernel is 2.8-6.1 us slower on pooler, where it changes no SM's bytes (256 row blocks are
already balanced), so its loop structure costs more than the balance could give on qkv_gate. Not spills (ptxas). The
lead suspect: the consumer's hand-off warp polls with ld.acquire.gpu from launch until the flag rises, and a GPU-scope
acquire may invalidate the SM's L1 on every poll (x then always comes from L2). s11b tests that (relaxed polling, one
fence). Whatever s11b says, the hand-off chain (fence, flag, poll, load: ~1.2-1.5 us) exceeds the margin qkv_gate's
ranges leave (8% of the kernel, ~0.8 us), so qkv_gate would need P < 132 or a cheaper signal.

## 2026-10-28 12:00 s11b: the same stream-K with relaxed polling: no better (L1 invalidation by polling ruled out)
Experiment: `kernels/lab/skinny/s11b_sk.py` = r12 + `sec_s11b.txt` (module `okc_skinny_skq_v2`, namespace skr2q2): s11
with the consumer polling by ld.relaxed.gpu, 1 us sleeps, one __threadfence after the flag is up.
`harness/sweep.py lab/skinny/s11b_sk --only qkv_gate,pooler --pairs 6` -> results/sweep_20261028_115540_lab_skinny_s11b_sk.json.
Measured (sweep-style us): qkv_gate m32 cuBLAS 13.20 / skq P132 18.11, P128 18.18, P120 18.21; m16 cta 10.71 / 14.88,
14.69; pooler m32 wide 17.05 / skq 22.76; pooler m16 wide 16.11 / skq 19.25. All checks pass.
Conclusion: within noise of s11, so the acquire polling was not the cost. Stream-K as built (one CTA of 15 + 1 warps an
SM, units dealt round-robin, three segments, an L2 hand-off) is 3-6 us slower than 16-row blocks even where it moves
the same bytes per SM (pooler). I stop it here; what is left untested: the round-robin dealing itself (a warp's units
15 apart) against contiguous stretches per warp, and two CTAs of 8 warps an SM.

## 2026-10-28 12:00 s12: compress's 12-bit W in skinny's block kernel at 16 and 32 tokens: 16 tokens win, 32 lose
Hypothesis: compress's format (lab/notebook/compress.md 11:40-11:50: exact on the reference weights, decoder checked
bit for bit, c_r2 claimed at 1-8 tokens) cuts W by 25%; at 16-32 tokens the 67 MB layers sit 0.4-1.8 us above a pure
read of 16.90 us, and a 12-bit pure read is 13.10 (measure's stream study via compress), so pooler and unpooler at 16
and 32 tokens should each gain ~2-3 us, qkv_gate ~1-2, o ~0.5.
Experiment: `kernels/lab/skinny/s12_cw.py` = r12 + `sec_cfmt.txt` (compress's format section, byte for byte from
kernels/lab/compress/c_r2.py) + `sec_s12.txt` (module `okc_skinny_cwide_v1`, namespace skr2c): cwide_k = proj_wide's
block (one 16-row block a CTA, S warps on stretches of k, NBUF groups in flight, sums in shared memory) reading 3 uint4
a lane per 64 columns, compress's dec8 (the decoded piece serves all MT token tiles), compress's escape epilogue widened
to 32 tokens (warp 0 copies x[t][k] of every entry and token into shared memory during the stream), the block scale.
prepare() compresses all four BF16 layers in full (the unpooler's 8,192 rows too) and checks each like compress
(cverify; this module's cdec = cdecode_ref); every layer compressed (escapes 1.0-1.45e-4, max 9-31 entries a block).
`harness/sweep.py lab/skinny/s12_cw --only m16,m32 --pairs 6` -> results/sweep_20261028_115448_lab_skinny_s12_cw.json.
All checks pass. ptxas (results via ptxas_info.py): MT2 96-124 registers; MT4 128 at minb 2, 135 at minb 1; no spills.
Measured (sweep-style us; C(s, nbuf, minb)):

| shape | r12 config | best 12-bit | others |
|---|---|---|---|
| pooler m16 | wide 16.41 x1.213 | **C(8,3,2) 15.03 x1.345** | C(8,2,2) 15.23; C(16,2,1) 16.90 |
| unpooler m16 | cta 16.49 x1.045 | **C(4,2,4) 15.05 x1.153** | C(8,2,2) 15.72; C(8,3,2) 15.59 |
| qkv_gate m16 | cta tile2 s16 10.53 x1.227 | C(8,3,2) 12.44 x1.039 | C(8,2,2) 12.83; C(16,2,1) 15.16 |
| o m16 | cta 5.06 x1.098 | C(4,2,4) 5.21 x1.062 | C(8,2,2) 6.30 |
| pooler m32 | wide 17.10 x1.195 | C(8,2,2) 18.89 x1.092 | C(8,2,1) 26.92 |
| unpooler m32 | cuBLAS 17.05 x1.026 | C(4,2,4) 18.25 x0.963 | C(8,2,2) 19.79; C(8,2,1) 27.87 |
| qkv_gate m32 | cuBLAS 13.00 x1.009 | C(8,2,2) 17.61 x0.751 | C(4,2,4) 23.09; C(8,2,1) 25.18 |
| o m32 | cuBLAS 5.51 x1.007 | C(4,2,4) 6.97 x0.808 | C(8,2,2) 8.08 |

Conclusion: at 16 tokens the 12-bit kernel wins pooler by 1.4 us and unpooler by 1.4 us (10%, beyond 6-pair noise);
qkv_gate m16 loses (16-row blocks put two blocks on 12 SMs; r12's 32-row tile with 16 warps is better) and o m16 ties.
At 32 tokens it loses everywhere: minb 1 needs 135 registers, so one block of 8 warps fits an SM and 256-512 blocks run
in two waves (26-28 us); minb 2 squeezes it to 128 registers without spills but still loses ~1.8 us on pooler. At
32 tokens two groups of x (64 registers) dominate the warp. Next: s13 (one set of x registers at 32 tokens); claim
the two 16-token wins now.

## 2026-10-28 12:01 sk_r2 (r12 + 12-bit pooler and unpooler at 9-16 tokens): check 134/134, claim run
Experiment: `kernels/lab/skinny/sk_r2.py`, built by `kernels/lab/skinny/build_sk_r2.py` = r12_round1.py (code verbatim,
docstring replaced; its four modules under their own names) + `sec_cfmt.txt` (compress's format, byte for byte) +
`sec_s12.txt` (module `okc_skinny_cwide_v1`, CW_CUDA identical to the swept s12, asserted) + `sec_r2.txt` (SKINNY2:
("pooler", 16) C(8,3,2), ("unpooler", 16) C(4,2,4); 9-15 tokens take the 16-token entry; a layer that does not
compress falls back to r12's config). `harness/check_entry.py lab/skinny/sk_r2`: **134/134 pass**
(results/check_20261028_115936_lab_skinny_sk_r2.json). Claim: `harness/judge.py lab/skinny/sk_r2 r12_round1
lab/skinny/sk_r2 r12_round1 --only m16,m32 --pairs 15` ->
results/20261028_115959_lab_skinny_sk_r2+r12_round1+lab_skinny_sk_r2+r12_round1.json (H200, 1980 MHz). Nine tests pass
in all four listings; 30/30 checks on every timed shape; nothing errored.
Measured (judge-style us = ours_us_judge; x = speedup_judge with judge.py's 95% CI):

| shape | SGLang | sk_r2 #1 | r12 #1 | sk_r2 #2 | r12 #2 |
|---|---|---|---|---|---|
| pooler m16 | 21.18 | **16.06** x1.310 (1.295-1.324) | 17.47 x1.219 (1.178-1.229) | **16.17** x1.308 (1.296-1.349) | 17.48 x1.215 (1.190-1.222) |
| unpooler m16 | 18.54 | **16.50** x1.119 (1.108-1.160) | 17.98 x1.033 (1.029-1.065) | **16.02** x1.157 (1.097-1.190) | 17.63 x1.054 (1.048-1.072) |
| qkv_gate m16 (same code) | 14.36 | 11.73 | 11.61 | 11.52 | 11.46 |
| o m16 (same code) | 6.74 | 6.01 | 6.12 | 6.17 | 5.86 |
| qkv_gate m32 (same code) | 14.43 | 14.14 | 14.30 | 14.13 | 14.50 |
| o m32 (same code) | 6.56 | 6.64 | 6.58 | 6.58 | 6.58 |
| pooler m32 (same code) | 21.91 | 18.33 | 18.27 | 18.32 | 18.28 |
| unpooler m32 (same code) | 18.62 | 18.29 | 18.41 | 18.36 | 18.05 |
| load decode 16 | | x1.373 | x1.304 | x1.380 | x1.313 |
| load decode 32 | | x1.214 | x1.216 | x1.221 | x1.220 |
| judge-style, these two loads | | **x1.292** | x1.260 | **x1.299** | x1.267 |

Conclusion: both 16-token shapes win with intervals apart in both listings: pooler m16 -1.36 us (8%), unpooler m16
-1.5 us (8.5%). The decode-16 load gains 5.2%; on the six-load score that is a factor ~1.0085 (r12's x1.302 on the
real judge -> ~x1.313 if it carries over). The shapes on identical code moved by up to 0.35 us (the noise floor).

## 2026-10-28 12:06 s13: the 12-bit kernel at 32 tokens with one set of x registers: 104 registers, ties r12
Hypothesis: s12 lost at 32 tokens because two groups of x (64 registers) plus two of 12-bit W need 135 registers (one
block an SM) or a squeeze to 128. Keep W (the DRAM stream) two groups deep but give x one set of registers, refilled as
it is used: multiply a group in two halves of its token tiles (decode the W pieces again for the second half, 28 integer
ops), and ask for the next group's x of a half right after that half's last mma; with 16 warps an SM a warp may take
~0.9 us a group before the SM's load path idles, so x's shorter lead should not show. Expect pooler and unpooler m32
-2 to -3 us against r12.
Experiment: `kernels/lab/skinny/s13_cwx.py` = r12 + sec_cfmt + sec_s12 + `sec_s13.txt` (module `okc_skinny_cwx_v1`,
namespace skr2x, cwx_k<S, MINB>; the escape copies moved before the loop, lane = token, no division);
`harness/sweep.py lab/skinny/s13_cwx --only m32 --pairs 6` -> results/sweep_20261028_120238_lab_skinny_s13_cwx.json.
ptxas (results/skinny_ptxas_s13.log): S 8 / minb 2 and S 4 / minb 4: 104 registers, no spills; minb 3 (85) and S 16
minb 2 (64) spill 132-368 bytes. All checks pass.
Measured (sweep-style us, 6 pairs; X(s, minb)):

| shape | r12 config | cwx X(8,2) | cwx X(4,4) | others |
|---|---|---|---|---|
| pooler m32 | wide 18.48 x1.132 | **17.09 x1.146** | | X(8,3) 30.68 (spills); X(16,2) 48.65 (spills); s12's C(8,2,2) 18.49 x1.053 |
| unpooler m32 | cuBLAS 16.90 x1.016 | 18.15 x0.971 | **16.67 x1.038** | X(8,3) 37.45 (spills) |
| qkv_gate m32 | cuBLAS 13.37 x0.968 | 15.75 x0.834 | 22.34 x0.580 | X(16,2) 42.33 |
| o m32 | cuBLAS 5.35 x1.040 | 7.18 x0.794 | 5.98 x0.965 | |

Conclusion: one set of x registers fixes the register problem (104, no spills) and beats s12's 12-bit kernel by ~9% on
pooler m32 in the same container, but only ties r12: pooler x1.146 vs x1.132 (wide was slow in this container:
18.48 here, 16.9-17.1 elsewhere), unpooler x1.038 vs x1.016 cuBLAS, both inside 6-pair noise; qkv_gate (16-row blocks:
two on 12 SMs) and o lose. At 32 tokens a warp's group is 1.5 KB of 12-bit W and 4 KB of x, so a quarter off W is
~8% off what an SM pulls, and that is about what moved: the 32-token shapes behave as limited by an SM's total load
traffic (W from DRAM + x from L2, ~88-90 GB/s an SM here), where 12-bit W helps little. Not adopted (no evidence above
noise). The profile under way (pooler/unpooler m32, r12 vs cwx, L1 hit rate and L2-to-SM bytes) is to test that.

## 2026-10-28 12:08 Profile of the 32-token shapes, and s14: the 12-bit 32-row tile wins pooler and unpooler at 16 tokens
Profile: `kernels/lab/skinny/p13_prof.py` (s13 with ("pooler", 32) X(8,2), ("unpooler", 32) X(4,4) as CONFIG);
`harness/profile.py r12_round1 lab/skinny/p13_prof --only m32:pooler,m32:unpooler --metrics
l1tex__t_sector_hit_rate.pct,l1tex__m_xbar2l1tex_read_bytes.sum,...` -> results/prof_20261028_120502_r12_round1+lab_skinny_p13_prof.json
(+ .csv). ncu, one replay each (judge-style span from nsys):

| shape, kernel | span us | DRAM MB, % peak | L1 hit % | L2->L1 MB (per SM) | instructions | top stalls |
|---|---|---|---|---|---|---|
| pooler m32, r12 proj_wide W1/8/2 | 18.02 | 67.7, 73% | 58 | 139.7 (1.06) | 4.30 M | long_scoreboard 64, wait 14 |
| pooler m32, cwx X(8,2) 12-bit | 17.86 | 51.0, 56% | 62 | 123.4 (0.93) | 6.22 M | long_scoreboard 41, wait 23, not_selected 6 |
| unpooler m32, cuBLAS 64x32 | 18.21 | 67.4, 71% | 0 | 100.7 (0.76) | 1.82 M | long_scoreboard 75 |
| unpooler m32, cwx X(4,4) 12-bit | 18.08 | 50.9, 57% | 73 | 87.7 (0.66) | 6.40 M | long_scoreboard 40, wait 24 |

Reading: L1 already absorbs much of x (58-73% sector hits: the 2-4 blocks on an SM read the same x lines), and the
12-bit kernels pull only 0.66-0.93 MB an SM from L2 at ~37-52 GB/s with DRAM at 56%: neither DRAM nor an SM's load
path is full. What grew is the instruction stream (+45%: the second decode of s13's two token halves) and the
fixed-latency waits (23-24%), and long_scoreboard is still the top stall: cwx keeps too few bytes in flight, not too
many moved. So at 32 tokens a 12-bit kernel needs x double-buffered without doubling registers (s15: half of x a warp)
or fewer instructions a group, not more x sharing for its own sake.

s14: `kernels/lab/skinny/s14_cw2.py` = r12 + sec_cfmt + sec_s12 + `sec_s14.txt` (module `okc_skinny_cw2_v1`, namespace
skr2w): cw2_k = r10's 32-row tile (r12's qkv_gate m16 shape) on 12-bit W: a CTA owns row blocks 2b, 2b+1; each warp
streams both blocks' 3 uint4 a lane per group with one set of x for both (x read once per 32 rows, in registers, no
barrier), two groups in flight, compress's dec8; per row block its table, escape x (warps 0 and 1, lane = token) and
scale in the epilogue. ptxas not run (MT 2 only). `harness/sweep.py lab/skinny/s14_cw2 --only m16 --pairs 8` ->
results/sweep_20261028_120505_lab_skinny_s14_cw2.json; all checks pass.
Measured (sweep-style us, 8 pairs; W2(s, nbuf, minb)):

| shape | r12 config | cw2 best | s12's cw | others |
|---|---|---|---|---|
| pooler m16 | wide 16.67 x1.222 | **W2(16,2,1) 14.15 x1.421** | C(8,3,2) 14.96 x1.340 | |
| unpooler m16 | cta 17.89 x1.036 | **W2(8,2,2) 14.16 x1.232** | C(4,2,4) 14.98 x1.153 | |
| qkv_gate m16 | cta tile2 s16 10.40 x1.252 | W2(16,2,1) 10.84 x1.199 | | W2(16,3,1) 16.05; W2(8,2,2) 13.51 |
| o m16 | cta 5.03 x1.093 | W2(8,2,2) 5.42 x1.016 | | W2(16,2,1) 6.37 |

Conclusion: reading x once per 32 rows in registers is worth another 0.8 us on both 67 MB layers at 16 tokens (6-7%
over s12's 16-row 12-bit kernel, same container), so the 16-token shapes move to cw2: sk_r2 is rebuilt with pooler m16
W2(16,2,1) and unpooler m16 W2(8,2,2) (module okc_skinny_cw2_v1 added; cwide_v1 stays for prepare's decoder check);
check and claim follow. qkv_gate m16 (37.7 MB) is still 4% behind r12's uncompressed tile 2 and o m16 behind r12.

## 2026-10-28 12:10 sk_r2 v2 (16-token shapes on cw2): check 134/134, claim; and s15 (12-bit + x shared by a pair)
sk_r2 v2: `build_sk_r2.py` with sec_s14 added and SKINNY2 = ("pooler", 16) W2(16,2,1), ("unpooler", 16) W2(8,2,2)
(modules okc_skinny_cwide_v1 for the decoder check and okc_skinny_cw2_v1, CUDA identical to s12/s14, asserted).
`harness/check_entry.py lab/skinny/sk_r2`: **134/134** (results/check_20261028_120731_lab_skinny_sk_r2.json). Claim:
`harness/judge.py lab/skinny/sk_r2 r12_round1 lab/skinny/sk_r2 r12_round1 --only m16,m32 --pairs 15` ->
results/20261028_120840_lab_skinny_sk_r2+r12_round1+lab_skinny_sk_r2+r12_round1.json; nine tests pass in all four
listings, 30/30 checks everywhere. Judge-style us (x = speedup_judge, CI):

| shape | SGLang | sk_r2 v2 #1 | r12 #1 | sk_r2 v2 #2 | r12 #2 |
|---|---|---|---|---|---|
| pooler m16 | 21.32 | **15.31** x1.393 (1.361-1.411) | 17.50 x1.211 (1.166-1.220) | **15.69** x1.360 (1.328-1.399) | 17.63 x1.214 (1.209-1.234) |
| unpooler m16 | 18.56 | **15.03** x1.238 (1.220-1.251) | 17.47 x1.063 (1.058-1.069) | **15.62** x1.185 (1.171-1.210) | 17.52 x1.058 (1.045-1.086) |
| other 8 shapes (same code) | | | | | within 0.4 us of r12 |
| load decode 16 | | x1.434 | x1.313 | x1.406 | x1.305 |
| judge-style, these two loads | | **x1.317** | x1.267 | **x1.310** | x1.265 |

pooler m16 -2.1 us (12%), unpooler m16 -2.2 us (12.6%), intervals apart in both listings; decode 16 +8.5%, i.e. a
factor ~1.014 on the six-load score (r12 x1.302 -> ~x1.320 if it carries to the real judge).

s15: `kernels/lab/skinny/s15_cpx.py` = r12 + cfmt + s12 + s13 + `sec_s15.txt` (module `okc_skinny_cpx_v1`, namespace
skr2p): cpx_k = 12-bit W and x shared by a pair (a CTA owns two row blocks; the two warps of a k stretch each load half
of the token tiles, double-buffered, and swap halves through shared memory under a 64-thread named barrier; each warp
streams its own block's 12-bit W two groups deep; per row block its table, escape x and scale). The test of the
profile's reading (12-bit W alone and shared x alone each lift one limit at 32 tokens; both together should move).
`harness/sweep.py lab/skinny/s15_cpx --only m32 --pairs 8` -> results/sweep_20261028_120807_lab_skinny_s15_cpx.json.
Measured (sweep-style us, 8 pairs; PX(s, minb)): unpooler m32 **PX(8,2) 16.50 x1.056** vs cuBLAS 17.30 x0.998 and s13's
cwx X(4,4) 16.92 x1.021 (PX(4,4) 23.21, PX(16,1) 18.37); pooler m32 PX(16,1) 17.06 x1.195 vs wide 16.88 x1.200 and
cwx 17.21 x1.199 (PX(8,2) 23.72); qkv_gate m32 PX(16,1) 15.64 vs cuBLAS 13.55; o m32 PX(8,2) 6.20 vs 5.35.
Conclusion: on the unpooler at 32 tokens (512 row blocks: 256 CTAs of 8 warps, two an SM) both limits move and it
gains 0.8 us (5.8%, at the edge of 8-pair noise); on the pooler (128 CTAs of 16 warps, one an SM) it ties. It goes into
sk_r2 v3 for the claim run to decide. v3 also packs skinny's round-2 CUDA into one module (okc_skinny_r2_v1 = the CUDA
of s12, s14 and s15 concatenated, each kernel's text unchanged): each load_inline module costs ~55-65 s of nvcc in a
cold compile (ptxas_info timings), and r12 already used 222 of the judge's 600 s.

## 2026-10-28 12:15 Round-2 deliverable `kernels/lab/skinny/sk_r2.py` (v3): claim run, and the round in short
Experiment: `sk_r2.py`, built by `kernels/lab/skinny/build_sk_r2.py` = r12_round1.py (code verbatim, docstring replaced;
its four modules under their own names) + `sec_cfmt.txt` (compress's format, byte for byte from c_r2.py) + one module
`okc_skinny_r2_v1` (namespaces skr2c / skr2w / skr2p: the CUDA of s12, s14, s15 concatenated, each kernel's text
unchanged, asserted by the builder; one nvcc run instead of three) + the sections' Python + `sec_r2.txt`. SKINNY2:
("pooler", 16) cw2 W2(16,2,1); ("unpooler", 16) cw2 W2(8,2,2); ("unpooler", 32) cpx PX(8,2); 9-15 tokens take the
16-token entry and 17-31 the 32-token one; any layer that fails prepare's bit-for-bit check falls back to r12's config.
Claim: `MODAL_PROFILE=rajatdandekar python3 harness/judge.py lab/skinny/sk_r2 r12_round1 lab/skinny/sk_r2 r12_round1
--only m16,m32 --pairs 15` -> results/20261028_121141_lab_skinny_sk_r2+r12_round1+lab_skinny_sk_r2+r12_round1.json
(H200 1980 MHz, wall 104 s). Nine tests pass in all four listings; 30/30 checks on every timed shape; no errors.
Measured (judge-style us = ours_us_judge, x = speedup_judge with judge.py's 95% CI):

| shape | SGLang | sk_r2 #1 | r12 #1 | sk_r2 #2 | r12 #2 |
|---|---|---|---|---|---|
| pooler m16 | 21.32 | **15.23** x1.395 (1.387-1.403) | 17.63 x1.211 (1.199-1.230) | **15.52** x1.378 (1.363-1.423) | 17.67 x1.205 (1.192-1.210) |
| unpooler m16 | 18.61 | **15.19** x1.221 (1.176-1.227) | 17.65 x1.061 (1.040-1.073) | **15.19** x1.219 (1.180-1.235) | 17.75 x1.050 (1.027-1.062) |
| unpooler m32 | 18.68 | **17.58** x1.057 (1.051-1.061) | 18.51 x1.015 (1.003-1.050) | **17.62** x1.063 (1.043-1.066) | 18.24 x1.020 (1.006-1.031) |
| qkv_gate m16 (r12 code) | 14.27 | 11.41 | 11.76 | 11.36 | 11.77 |
| o m16 (r12 code) | 6.82 | 6.12 | 6.30 | 5.98 | 6.11 |
| qkv_gate m32 (r12 code) | 14.54 | 14.37 | 14.32 | 14.27 | 14.62 |
| o m32 (r12 code) | 6.76 | 6.77 | 6.70 | 6.80 | 6.75 |
| pooler m32 (r12 code) | 21.88 | 18.27 | 18.08 | 18.06 | 18.24 |
| load decode 16 | | x1.435 | x1.314 | x1.428 | x1.306 |
| load decode 32 | | x1.233 | x1.217 | x1.239 | x1.217 |
| judge-style, these two loads | | **x1.3312** | x1.2637 | **x1.3312** | x1.2600 |

Conclusion: three shapes win with intervals apart in both listings: pooler m16 -2.3 us (13%), unpooler m16 -2.5 us
(14%), unpooler m32 -0.8 us (4.4%); the five shapes on r12's code moved by at most 0.35 us. On the two loads x1.331 vs
x1.262 (+5.5%); on six loads a factor ~1.018 (decode 16 +9.3%, decode 32 +1.6%): r12's x1.302 on the real judge ->
~x1.325 if it carries over. `harness/check_entry.py lab/skinny/sk_r2` (this file): **134/134 pass**
(results/check_20261028_121237_lab_skinny_sk_r2.json): the 12-bit paths at 9, 12, 15, 16 (outliers), 17, 24, 31 and
32 (outliers) tokens, eager and in a CUDA graph; prepare compressed and checked all four layers.

What adopting compress's format at 16-32 tokens needed (task 2; compress's decoder validated 11:45-11:50):
- prepare(): compress every BF16 layer in full (the unpooler's 8,192 rows, not compress's 1,024), check it as compress
  does (cverify; GPU decoder = cdecode_ref), fall back per layer.
- compress's cproj_k serves one token tile; at 9-32 tokens the escape epilogue takes 2-4 tiles (escape x for up to 32
  tokens: CAP x 32 words of shared memory, copied before the loop, lane = token).
- 12-bit W alone does not pay at 16-32 tokens in a 16-row block (s12: 16 tokens -8%, 32 tokens a loss): x is 57% of a
  warp's loads at 16 tokens and 73% at 32, and two groups of x need 64 registers at 32 tokens. What turns the quarter
  of W into time is reading x once per 32 rows: in registers at 16 tokens (cw2, one x for two row blocks), through a
  64-thread swap of halves at 32 tokens (cpx, which also keeps a warp at 16 x registers a group).
Ruled out this round: x shared between warps on BF16 W (s10: through L1, staggered, or swapped through shared memory;
x traffic is not what limits BF16 at 16-32 tokens); stream-K over one CTA an SM with an L2 hand-off (s11, s11b: 3-6 us
slower even where it moves the same bytes; not spills, not acquire polling); x through a block-wide shared-memory ring
(s09); 12-bit W in 16-row blocks at 32 tokens (s12, s13: ties at best); cpx on the pooler (one CTA of 16 warps an SM:
ties) and on qkv_gate and o; cw2 on qkv_gate m16 (-4%) and o m16.
Modal this round (rajatdandekar): 7 H200 sweeps (s10, s11, s11b, s12, s13, s14, s15; 3-4 min each), 1 profile (58 s
of GPU), 3 check_entry and 3 claim runs (sk_r2 v1, v2, v3; 1-3 min each), 5 CPU containers (a compile check, 4 ptxas
reports): about 45 H200-minutes, ~$3.5 of the $25.
Next: the 32-token shapes hold the most 12-bit headroom (measure's 12-bit targets: pooler m32 13.83 vs 18.1 now,
qkv_gate m32 9.11 vs 14.3, unpooler m32 14.39 vs 17.6). The pooler needs cpx's pairs at two CTAs an SM: split k
in two over a cluster of 2 (256 CTAs of 8 warps, each pair-sharing x over half of k, partial sums through DSMEM);
qkv_gate needs cw2/cpx with its 144 row blocks balanced (72 x 2 k-halves) the same way. Then qkv_gate m16 on 12-bit.

## 2026-10-28 17:10 Round 3 (resumed): the x-stationary runs of 13:30-16:26, read back (s16 xsk, s17 xsp v1-v4)
Hypothesis (H2, round3_brief.md; written by my predecessor, whose runs these are): holding x on chip while W streams
past cuts L1 loads (r14: pooler m32 5.0x the stored W, unpooler m32 3.7x) and L2->SM traffic (1.47-1.52x) toward 1.0x,
and that frees the 32-token shapes to gain from 12-bit W. Design (both kernels, 12-bit W in compress's format): a
cluster of CL CTAs splits k; each CTA copies its x slice (M x K/CL, 64 KB at K 8192 / CL 8 / 32 tokens) into shared
memory once; warps stream 12-bit W over it; partials summed on chip (s16: shared-memory slots; s17: a warp owns a pair
of row blocks over 1/WPP of the slice, partials stored by st.shared::cluster into the owner CTA, one cluster barrier).
Grid CL x ncl at one CTA an SM (cl 8: 15 clusters, 120 SMs; cl 4: 30; cl 2: 66).
Experiment: `kernels/lab/skinny/bench3.py` (mounts only the candidate; judge-style timing, 4.4 us off, 6 pairs; r14's
config of the shape timed first in the same container), files `s16_xsk.py` (= r14 + sec_s16.txt + sec_s16_sweep.txt,
module okc_skinny_xsk_v1/v2) and `s17_xsp.py` (= r14 + sec_s17.txt + sec_s17_sweep.txt, okc_skinny_xsp_v1..v4; v2 adds
%globaltimer stamps, v3 stages x in 4 one-shot mbarrier stages so a warp starts once its first stage is in, v4 hands all
x copies to one producer warp; checked: s17_xsp.py on disk = r14 + the two v4 section files byte for byte, so run 4 is
v4). Results: results/skinny_bench3_s16_run{1,2}.log (+ JSONs 13:31, 13:49), skinny_bench3_s17_run{1,2,3,4}.log (JSONs
14:03, 14:06, 14:11, 16:26). Every timed config passed its check; s16 runs also passed 32/32 nearby-m tests.
IO account of xsk v2 (results/prof_20261028_135211_lab_skinny_p16_prof.json via harness/io_account.py; ratios to the
16-bit W): qkv_gate m32 DRAM 0.77, L2->SM 0.87, L1 loads 0.97; pooler m32 0.76 / 0.82 / 0.88; unpooler m32 0.76 / 0.84 /
1.02. Against the stored 12-bit W that is L2->SM 1.09-1.16x and L1 1.17-1.36x (r14: 1.47-1.52x and 3.7-5.0x). The
bytes fell as H2 predicts; the time did not.
Measured (judge-style us from bench3, best config of each kernel; r14 = r14's own kernel in the same container, range
over the runs; xsp v3 = run 3 unless noted):

| shape | SGLang | r14 (its kernel) | xsk v2 best | xsp v1-v2 best | xsp v3 best | xsp v4 |
|---|---|---|---|---|---|---|
| qkv_gate m16 | 13.8-14.5 | 10.71-11.78 (cta) | 13.43 | 12.77 | 11.99 (cl8 wpp4) | 15.33 |
| pooler m16 | 20.2-21.3 | 14.98-15.41 (cw2) | 19.38 | 17.46 | 16.78 (cl8 wpp2) | 21.31 |
| unpooler m16 | 17.6-18.7 | 14.79-15.68 (cw2) | 18.98 | 17.27 | 16.54 (cl2 wpp4) | 20.95 |
| o m16 | 6.5 | 6.02 (cta) | 8.57 | - | - | - |
| qkv_gate m32 | 13.9-14.4 | 14.15-14.40 (cuBLAS) | 14.57 | 13.85 | **13.18** (cl8 wpp2 nbuf3) | 13.86 |
| pooler m32 | 20.6-21.8 | 17.77-18.29 (wide) | 20.78 | 20.39 | 19.57 (cl8 wpp1) | 20.27 |
| unpooler m32 | 17.9-19.1 | 17.21-17.65 (cpx) | 20.41 | 20.12 | 19.33 (cl2 wpp2) | 19.84 |
| o m32 | 6.5 | 6.58 (cuBLAS) | 9.50 | - | - | - |

Phase stamps of xsp v3 (us from the first CTA's start, median / max over warps): qkv_gate m32 x landed 2.0/2.6, stream
done 9.5/11.3, cluster barrier 11.3/12.0, end 11.8/12.5; pooler m32 2.0/2.6, 15.4/17.7, 17.4/18.4, 17.9/19.2;
unpooler m32 (cl 2) 2.8/3.8, 15.4/17.4, 16.9/17.9, 17.7/18.7. v4's producer warp needs 3.6-10.8 us to issue a CTA's
x (one warp issuing 4-8 K cp.async): it is the slowest version everywhere and is dropped.
Conclusion: x-stationary moves the bytes H2 asks for (L1 and L2->SM near 1.1-1.4x the stored W) but is 1.5-2 us slower
than r14 on every balanced shape. The stream itself runs at about the same ~31 GB/s of W an SM as r14's kernels; what
it adds is a ~2 us x prologue (64-128 KB an SM, during which the warps hold only NBUF-1 W units), a ~2 us tail (the
cluster barrier waits for the slowest warp), ~0.5-1.3 us of barrier, reduction and store, and 12 idle SMs at cl 4/8.
The one shape where it wins is qkv_gate m32, where r14 runs cuBLAS split-k plus a reduce kernel and every 16- or 32-row
grid is unbalanced on 132 SMs: xsp v3 13.18 vs cuBLAS 14.30 (runs 1, 2, 4: -0.03, -0.55, -0.29). So bytes are not what
limits these shapes; balance and latency are (as round 1 said for BF16).
Next: (a) xsp v3 rebuilt (v4's producer warp reverted) with the W loads issued before x and a stamp for the first
multiply; (b) the same grid with x loaded per unit from L1/L2 instead of a staged prologue (keeps the balance, drops
the prologue); both on qkv_gate m16/m32 first, then pooler/unpooler m32.
Modal so far in round 3 (predecessor): 6 H200 bench runs (~3-4 min each), 2 profiles (~$0.07 each), 4 CPU ptxas
containers: about $2.5 of the $25.

## 2026-10-28 17:20 s18: xsp v3 rebuilt (xsq), W-first vs x-first, x stages, and x loaded per unit (xsd)
Hypothesis: (a) v3 (x staged in NXS one-shot mbarrier stages, copied by every thread) was the best version; issuing the
warps' first W loads before x (ORD 1) or finer stages (NXS 8) should shorten the ~2 us before the stream runs. (b) If the
prologue is the cost, loading each pair-unit's x fragments with its W (xsd: __ldg, the CTA's other pair-warps hit the same
lines in L1; same grid, clusters and DSMEM reduction) removes it and keeps the balance.
Experiment: `kernels/lab/skinny/s18_xsq.py` = r14 + `sec_s18.txt` (module okc_skinny_xsq_v1, namespace skr3q: xsq_k<MT,
NBUF, MAXW, XS> is both kernels, XS = staged or direct; a stamp after each warp's first multiply) + `sec_s18_sweep.txt`.
ptxas (results/skinny_ptxas_s18.log): no spills; xsq MT4 NBUF3 162 registers, NBUF4 168, MT2 NBUF2 (20 warps) 93; xsd
MT4 NBUF2 168, MT2 127-167. `kernels/lab/skinny/bench3.py lab/skinny/s18_xsq --pairs 6 --only qkv_gate,pooler,unpooler`
-> results/skinny_bench3_s18_run1.log and the JSON beside it. Every config passed its check.
Measured (judge-style us, 6 pairs, one container; XQ(cl, wpp, nbuf, nxs, ord), XD(cl, wpp, nbuf); ncl 15 at cl 8):

| shape | SGLang | r14 kernel | best xsq | other xsq | best xsd |
|---|---|---|---|---|---|
| qkv_gate m32 | 14.1-14.6 | 14.12 (cuBLAS + reduce) | **13.27** XQ(8,2,3,4,0) | nxs 8: 13.32; nxs 2: 13.69; ord 1: 13.92; nbuf 4: 14.58 | 17.47 XD(8,2,2) |
| qkv_gate m16 | 13.9-14.3 | 11.64 (cta tile2) | 12.22 XQ(8,4,2,4,0) | cl 4 ncl 30: 12.29; nxs 2: 12.46; ord 1: 12.95 | 13.68 XD(4,4,2) |
| pooler m32 | 21.4-21.7 | 18.20 (wide, BF16) | 19.82 XQ(8,1,3,4,0) | ord 1: 20.48 | 25.74 |
| unpooler m32 | 18.1-18.8 | 18.06 (cpx) | 19.49 XQ(2,2,3,4,0) | ord 1: 19.71; cl 4: 19.67 | 23.04 XD(1,4,2) |
| pooler m16 | 20.9 | 15.33 (cw2) | - | - | 21.28 |
| unpooler m16 | 18.0 | 14.88 (cw2) | - | - | 19.02 |

Phase stamps (us from the first CTA's start, median / max over warps), qkv_gate m32 XQ(8,2,3,4,0): first multiply
3.58/4.86, stream done 9.73/11.26, cluster barrier 11.52/11.78, end 11.78/12.54; xsd XD(8,2,2): 3.58/4.10, 11.01/15.36,
14.34/15.87, 14.85/16.64.
Conclusion: (a) x first (ORD 0) beats W first by 0.65 us on qkv_gate m32 and 0.7 on m16, and 2, 4 or 8 stages make no
difference: the first multiply comes at ~3.3-3.6 us in every variant, xsd included, so that delay is the cold start of
the whole GPU's first W requests (~7 MB at once), not the x copy. (b) Loading x per unit is 3-6 us slower everywhere:
with one CTA of 8-10 warps an SM, x requests from L1/L2 queue behind W on the same path and the slowest warps finish
4-5 us after the median (stream done max 15.36 vs median 11.01). So staging x pays exactly where a warp count this low
is forced, and the remaining loss is the per-SM stream rate (~28 GB/s of W an SM over 120 SMs, 3.4 TB/s) plus a ~1.5 us
tail. Only qkv_gate m32 wins (-0.85 us, as in s17 v3: -1.1); every balanced shape stays on r14's kernels.
Next: sk_r3 = r14 + this section trimmed to the one instance it routes (qkv_gate at 17-32 tokens on XQ(8,2,3,15,4,0));
check_entry, profile + IO account vs r14, claim.

## 2026-10-28 17:25 sk_r3 = r14 + qkv_gate at 17-32 tokens on the x-stationary xsq_k: check 134/134, IO account, claim
Hypothesis: qkv_gate m32 on XQ(8, 2, 3, 15, 4, 0) keeps its -0.85 us (s18) / -1.1 us (s17 v3) in a 15-pair claim run,
in one kernel where r14 runs two (cuBLAS split-k + its reduce kernel; H3), with every other shape on r14's code.
Experiment: `kernels/lab/skinny/sk_r3.py`, built by `kernels/lab/skinny/build_sk_r3.py` = r14_round2.py verbatim +
sec_s18.txt with its module trimmed to the one instance sk_r3 runs (xsq_k<MT 4, NBUF 3, MAXW 10, staged>; every
device helper, the kernel template and the launch code are the swept text byte for byte, asserted by the builder; the
x-direct entry point and the sweep-only occupancy query dropped; module okc_skinny_xsq_v2, one nvcc instance instead of
seven) + the routing (SKINNY3: ("qkv_gate", 32); 17-31 tokens take it too, 9-16 stay on r14). One new load_inline
module; saved names _skinny3_prev_run / _skinny3_prev_default / _skinny3_prev_prepare / SKINNY3_PREV_CONFIG.
`harness/check_entry.py lab/skinny/sk_r3`: **134/134 pass** (results/check_20261028_172339_lab_skinny_sk_r3.json; xsq
at m 17, 24, 31 and 32 with outliers, eager and in a graph). Profile: `harness/profile.py lab/skinny/sk_r3 r14_round2
--only m16,m32` (results/prof_20261028_172456_lab_skinny_sk_r3+r14_round2.json, $0.17; io_account.py finds each file's
CSV only under a per-file JSON name, so the JSON is also copied to results/prof_20261028_172456_{lab_skinny_sk_r3,
r14_round2}.json). Claim: `harness/judge.py lab/skinny/sk_r3 r14_round2 lab/skinny/sk_r3 r14_round2 --only m16,m32
--pairs 15` -> results/20261028_172500_lab_skinny_sk_r3+r14_round2+lab_skinny_sk_r3+r14_round2.json (H200 1980 MHz,
wall 69 s). Nine tests pass in all four listings; 30/30 checks on every timed shape; nothing errored.
Measured (judge-style us = ours_us_judge; x = speedup_judge with judge.py's 95% CI):

| shape | SGLang | sk_r3 #1 | r14 #1 | sk_r3 #2 | r14 #2 |
|---|---|---|---|---|---|
| qkv_gate m32 | 14.55 | **13.77** x1.072 (1.063-1.097) | 14.56 x0.998 (0.986-1.020) | **13.68** x1.075 (1.069-1.084) | 14.13 x1.004 (0.986-1.021) |
| qkv_gate m16 (r14 code) | 14.46 | 11.49 | 11.86 | 11.12 | 12.07 |
| o m16 / m32 (r14 code) | 6.75 / 6.70 | 6.08 / 6.82 | 5.90 / 6.80 | 6.10 / 6.74 | 6.05 / 6.84 |
| pooler m16 / m32 (r14 code) | 21.28 / 21.81 | 15.30 / 18.34 | 15.78 / 18.30 | 15.01 / 18.27 | 15.21 / 18.47 |
| unpooler m16 / m32 (r14 code) | 18.16 / 18.33 | 14.80 / 17.41 | 15.18 / 17.34 | 15.24 / 17.34 | 15.27 / 17.38 |
| load decode 16 | | x1.4348 | x1.4065 | x1.4366 | x1.4117 |
| load decode 32 | | x1.2352 | x1.2177 | x1.2465 | x1.2236 |
| judge-style, these two loads | | **x1.3349** | x1.3115 | **x1.3408** | x1.3176 |

IO account, qkv_gate m32 (io_account.py; ratios to the 16-bit W, 37.7 MB; the stored 12-bit W is 0.75 of it):
r14 (cuBLAS 64x32 split-k + splitKreduce, 2 kernels): 14.48 us, DRAM 1.04, L2->SM 1.15, L1 loads 0.02 (TMA), L2 writes
1.6 MB (partials), DRAM 60%, long_scoreboard 68. sk_r3 (xsq_k, 1 kernel): 13.70 us, DRAM 0.77, L2->SM 0.88, L1 0.97,
L2 writes 0.3 MB (the output only), DRAM 42%, long_scoreboard 31, wait 21. Against the stored W: DRAM 1.03x, L2->SM
1.17x, L1 1.29x. The other nine shapes run identical code in both files and their accounts agree to +-0.03.
Conclusion: qkv_gate m32 wins in both listings with intervals apart, -0.79 / -0.45 us (-5.4% / -3.2%); one kernel
replaces two and the split-k partials no longer go through L2. But read the decode-16 load with care: it runs identical
code in both files and still differs by 2% (qkv_gate m16 11.49 / 11.12 vs 11.86 / 12.07), so most of the two-load gap
(x1.335 / x1.341 vs x1.311 / x1.318, +1.8%) is placement noise. What sk_r3 itself earns is qkv_gate m32's 0.45-0.79 us:
x weight 62 in decode 32, ~+0.7-1.3% on that load, about +0.15% on the six-load score (~x1.396 from r14's x1.3940).
Note for the merge: on qkv_gate at 17-32 tokens this section makes cuBLAS's split-k reduce kernel unnecessary.

## 2026-10-28 17:30 s19 probe: where xsq_k's 32-token time goes (W-only stream, no x, no mma)
Hypothesis: s18 put xsq_k's stream at ~28 GB/s of W an SM (120 SMs), but did not say whether the grid itself (120 SMs,
9-10 warps an SM each streaming its own pair of row blocks, cluster barrier, owner reduction), the x path (staging copies,
stage waits, shared-memory reads) or the multiply (decode + 32 mma a pair-unit) holds it there. Removing each in turn
should price them.
Experiment: `kernels/lab/skinny/s19_probe.py` = r14 + `sec_s19.txt` (module okc_skinny_probe_v1, namespace skr3x: s18's
xsq_k with a compile-time MODE: 0 as swept; 1 no decode or mma, W and x words folded by XOR; 2 no x (no copies, waits or
shared reads), mma on constant x; 3 W only; MODE 3 also at NBUF 4 and 6). Outputs of MODE > 0 are wrong on purpose and
timed with the new `kernels/lab/skinny/bench4.py --time-wrong` (bench3 + that flag). `bench4.py lab/skinny/s19_probe
--pairs 6 --only m32 --time-wrong` -> results/skinny_bench4_s19_run1.log, results/skinny_bench4_20261028_172942_lab_skinny_s19_probe.json.
Measured (judge-style us, 6 pairs, one container; pure reads from measure's stream study: 28.3 MB 8.16, 50.3 MB 13.10):

| shape | r14 kernel | MODE 0 (full) | 1 (no mma) | 2 (no x) | 3 (W only), NBUF 3 / 4 / 6 | 12-bit pure read |
|---|---|---|---|---|---|---|
| qkv_gate m32 (cl 8, wpp 2) | 14.25 (cuBLAS) | 13.89 | 12.98 | 12.51 | 11.66 / **11.28** / 11.53 | 8.16 |
| pooler m32 (cl 8, wpp 1) | 18.02 (wide) | 20.61 | 19.59 | 18.08 | 18.14 / **17.37** / 17.43 | 13.10 |

Stamps, qkv_gate m32 W only NBUF 4 (median / max): first fold 3.84/4.61, stream done 7.94/8.96, cluster barrier
9.22/9.73, end 9.73/10.50; full kernel: 3.33/4.61, 9.73/11.26, 11.26/11.78, 11.78/12.54.
Conclusion: of xsq_k's 5.7 us over the 12-bit pure read on qkv_gate m32, ~3.1 us is the grid with nothing in it (W only,
best NBUF: 11.28 vs 8.16: 12 idle SMs, each warp streaming its own 2 x 12 KB, a ~1 us spread between the median and the
last warp, ~1 us of cluster barrier, reduction and stores), ~1.3-1.4 us the x path (MODE 1 vs 3, MODE 0 vs 2) and ~0.9
us the decode + mma (MODE 2 vs 3, MODE 0 vs 1). On pooler m32 the empty grid alone (17.37) already costs as much as r14's
whole BF16 kernel (18.02): no x-stationary kernel on this grid can win the 67 MB shapes, whatever its x and mma cost.
More W in flight helps the bare stream a little (NBUF 3 -> 4: -0.4 / -0.8 us) and 6 not at all (the first units wait
longer). So the next x-stationary design has to start from a grid that streams like the pure read (all 132 SMs, no
idle cluster slots, a short tail) and only then add x; the x path, not the multiply, is the larger of the two costs.

## 2026-10-28 17:35 s20: the cluster finish by st.async (the router's one-barrier reduction): stamps move, time does not
Hypothesis (s19: ~1.3 us between the slowest warp's last unit and the kernel's end on qkv_gate m32): replacing the second
cluster barrier by st.async pushes counted on the owner's mbarrier (every CTA expects its owned partials' bytes before
the start barrier; the owner sums as soon as its own bytes are in; used: router's rt_kernel in r14) takes ~0.5 us off.
Experiment: `kernels/lab/skinny/s20_xsf.py` = r14 + `sec_s20.txt` (module okc_skinny_xsq_v3, namespace skr3f: s18's
xsq_k with a FIN template, FIN 0 = s18's finish, FIN 1 = st.async; everything else as swept).
`bench3.py lab/skinny/s20_xsf --pairs 8 --only qkv_gate,pooler` -> results/skinny_bench3_s20_run1.log and
results/skinny_bench3_20261028_173615_lab_skinny_s20_xsf.json. All configs pass their checks.
Measured (judge-style us, 8 pairs; stamps: end median / max):

| shape | r14 kernel | FIN 0 | FIN 1 | stamps FIN 0 -> FIN 1 |
|---|---|---|---|---|
| qkv_gate m32 | 14.64 (cuBLAS) | **13.58** | 13.76 | end 11.78/12.54 -> 11.26/12.29 |
| qkv_gate m16 | 11.54 (cta) | 12.63 | 12.31 | 10.50/11.78 -> 10.24/11.26 |
| pooler m32 | 18.35 (wide) | 19.99 | 19.99 | 17.92/18.94 -> 17.41/19.20 |

Conclusion: the st.async finish moves the median end 0.25-0.5 us earlier but not the last CTA (max -0.25..+0.26 us) and
not the judge-style time (qkv_gate m32 +0.18, m16 -0.32, pooler 0.00: inside 8-pair noise). Not adopted; sk_r3 keeps
s18's finish. The tail that matters is the slowest warp's stream (stream done max - median = 1.5-2.5 us), not the
reduction after it. qkv_gate m32 on xsq beat cuBLAS again (13.58 vs 14.64: the sixth container in a row).

## 2026-10-28 17:40 Round 3 (skinny) final: sk_r3 delivered; H2 at 16-32 tokens in short
Deliverable: `kernels/lab/skinny/sk_r3.py` (`python3 kernels/lab/skinny/build_sk_r3.py`) = r14_round2 verbatim + one
module okc_skinny_xsq_v2 (the swept xsq_k, one instance) + routing: qkv_gate at 17-32 tokens on XQ(8, 2, 3, 15, 4, 0);
every other shape is r14's. check_entry 134/134 (results/check_20261028_172339_lab_skinny_sk_r3.json). Claim (17:25
entry, results/20261028_172500_lab_skinny_sk_r3+r14_round2+...): qkv_gate m32 13.77 / 13.68 us vs r14 14.56 / 14.13
(x1.072 (1.063-1.097) / x1.075 (1.069-1.084) vs x0.998 / x1.004); two loads judge-style x1.3349 / x1.3408 vs r14
x1.3115 / x1.3176, of which only decode 32's qkv_gate term is sk_r3's (decode 16 runs identical code and moved 2%):
~+0.15% on six loads. Stacks on r15 with no shared names (checked against kernels/r15_round3.py and r15f_round3.py);
no r14 module becomes unnecessary (cuBLAS's split-k reduce kernel drops out of qkv_gate at 17-32 tokens).
IO account, qkv_gate m32 (to the 16-bit W): r14 DRAM 1.04, L2->SM 1.15, L1 0.02 (TMA), 2 kernels, 1.6 MB of partials
written to L2; sk_r3 DRAM 0.77, L2->SM 0.88, L1 0.97, 1 kernel, 0.3 MB written (the output). The other 9 shapes: identical.
What round 3 showed about H2 (s16-s20, this notebook 17:10-17:35):
- x-stationary does what the IO account asks (L2->SM 1.1-1.2x and L1 1.2-1.4x the stored W, from 1.5x and 3.7-5x) and
  still loses 1.5-2 us on every balanced shape (pooler, unpooler at 16 and 32 tokens; qkv_gate at 16; o). Bytes are not
  the limit at 16-32 tokens; it wins only where it also fixes balance (qkv_gate m32: 120 SMs evenly loaded, one kernel).
- Priced by s19: on qkv_gate m32 the cluster grid with nothing but the W stream costs 3.1 us over the 12-bit pure read
  (11.28 vs 8.16: 12 idle SMs at clusters of 4-8, a ~1-1.5 us spread between the median and the slowest warp, ~1 us of
  barrier, reduction and stores); staging and reading x adds ~1.3 us, decode + mma ~0.9. On pooler m32 the empty grid
  alone (17.37) costs as much as r14's whole BF16 kernel (18.02).
- Ruled out: x loaded per unit with the W (xsd, +3-6 us: with 8-10 warps an SM, x requests queue behind W); one producer
  warp for x (v4, +3-4 us at 16 tokens); W issued before x (+0.65 us); 2 vs 4 vs 8 x stages (no change); NBUF 4 (+1.3 us
  with x, -0.4 us W-only); the st.async finish (median end -0.3 us, no judge-style change).
Modal in round 3: predecessor ~$2.5 (6 benches, 2 profiles, 4 ptxas); this session 3 benches (s18, s19 probe, s20), 1
ptxas, 1 check_entry, 1 profile ($0.17), 1 claim (69 s wall): ~$1.5. About $4 of the $25.
Next: price grids empty before adding x. For qkv_gate at 16-32 tokens: a 132-SM grid whose W-only stream is within ~1 us
of the 8.16 us pure read (stream-K over (row block, group) units with the hand-off in DSMEM, or 2 CTAs an SM of 5 warps
in clusters of 8 if their occupancy query allows more than 15 clusters), measured with s19's MODE 3 first; then stage x
per k-range as xsq does (x first, 4 stages). For the 67 MB shapes at 32 tokens no cluster grid can win (s19); their
lever is W bytes in flight per SM (every 12-bit kernel there streams 25-28 GB/s an SM against the pure read's ~34).

## 2026-10-28 17:43 s21 probe: the same decomposition for r14's own 12-bit 32-token kernel (cpx_k)
Hypothesis: if r14's cpx_k (no cluster, 2 CTAs of 8 warps an SM on the unpooler) is also mostly grid, the 32-token
gap to the 12-bit pure read (unpooler m32 17.6 vs 13.1) is not x either.
Experiment: `kernels/lab/skinny/s21_cpxp.py` = r14 + `sec_s21.txt` (module okc_skinny_cpxprobe_v1, namespace skr3c:
r14's cpx_k copied with a MODE: 0 as r14; 1 no mma (W and both x halves folded, swap + pair barrier kept); 2 no x (no x
loads, no swap, no barrier; mma on constant x); 3 W only). `bench4.py lab/skinny/s21_cpxp --pairs 6 --only
pooler,unpooler --time-wrong` -> results/skinny_bench4_s21_run1.log, results/skinny_bench4_20261028_174332_lab_skinny_s21_cpxp.json.
Measured (judge-style us, 6 pairs, one container):

| shape | r14 kernel | cpx MODE 0 | 1 (no mma) | 2 (no x) | 3 (W only) | 12-bit pure read |
|---|---|---|---|---|---|---|
| unpooler m32, PX(8, 2) (r14's) | 17.32 (cpx) | 17.28 | 16.73 | 16.46 | 15.62 | 13.10 |
| pooler m32, PX(16, 1) | 18.34 (wide, BF16) | **17.79** | 17.13 | 18.85 | 18.88 | 13.10 |

Conclusion: on the unpooler r14's cpx grid with W alone takes 15.62 us, 2.5 us over the pure read; x adds ~0.8 and the
mma ~0.55. So at 32 tokens r14's kernels, like xsq, lose most of their gap in the stream itself (the per-SM W rate of
these warp layouts), not in x: H2 attacks the smaller part. On the pooler (128 CTAs of 16 warps, one an SM) dropping x
makes the stream slower (18.9 vs 17.8): with the pair barrier gone the warps' W requests are no longer paced, which
hurts. And cpx PX(16,1) itself ran 0.55 us under r14's BF16 kernel here (round 2, s15: +0.18 sweep-style): a free
candidate (r14's own kernel, no new code), checked next in a claim run as sk_r3b.

## 2026-10-28 17:46 sk_r3b (sk_r3 + pooler at 17-32 tokens on r14's cpx_k PX(16,1)): tie on the pooler; qkv_gate m32 holds
Experiment: `kernels/lab/skinny/sk_r3b.py` (`build_sk_r3.py sk_r3b.py`: sk_r3 + two lines routing ("pooler", 32) to r14's
own cpx path, no new code). check_entry 134/134 (results/check_20261028_174534_lab_skinny_sk_r3b.json). `judge.py
lab/skinny/sk_r3b r14_round2 lab/skinny/sk_r3b r14_round2 --only m16,m32 --pairs 15` ->
results/20261028_174543_lab_skinny_sk_r3b+r14_round2+lab_skinny_sk_r3b+r14_round2.json (wall 49 s; 9/9 tests, all checks).
Measured (judge-style us, x with 95% CI): pooler m32 18.39 x1.202 (1.183-1.227) / 18.44 x1.198 (1.174-1.212) vs r14
18.57 x1.194 (1.190-1.238) / 18.35 x1.207 (1.198-1.241): a tie, not adopted (s21's -0.55 us did not repeat).
qkv_gate m32 (xsq, as sk_r3) 13.85 x1.067 (1.039-1.081) / 14.04 x1.073 (1.060-1.100) vs 14.59 x1.007 (0.997-1.023) /
14.16 x1.008 (0.982-1.032): the xsq gain holds in a second container (+6% on the paired ratio). Loads judge-style:
x1.3332 / x1.3324 vs x1.3262 / x1.3297; decode 16 (identical code) 1.4366 / 1.4347 vs 1.4374 / 1.4369, decode 32 1.2535 /
1.2531 vs 1.2344 / 1.2435. sk_r3 stays the deliverable.
Next (from reading cpx_k and cw2_k for s21): warps 0 and 1 wait for their escape table and issue every escape-x copy
(cnt x 32 four-byte cp.async) BEFORE their stream starts; in cpx_k they are one k-stretch pair tied by the pair barrier,
so one pair of every CTA starts ~1 us late. Moving those copies after the first group (as round 2's cwide_k did) is s22.

## 2026-10-28 17:53 s22: r14's cw2_k / cpx_k with the escape-x copies after the first group: no change
Hypothesis (17:46): warps 0 and 1 of r14's 12-bit kernels wait for their escape table and issue every escape-x copy
before their stream; issuing them after the first group (EL 1) should let that pair start with the others: -0.3-1 us.
Experiment: `kernels/lab/skinny/s22_esc.py` (`python3 kernels/lab/skinny/build_s22.py`: r14's skr2w + skr2p copied into
namespace skr3e, module okc_skinny_r3esc_v1, template EL; everything else r14's text) + sec_s22_sweep.txt.
`bench3.py lab/skinny/s22_esc --pairs 8 --only pooler,unpooler` -> results/skinny_bench3_s22_run1.log and
results/skinny_bench3_20261028_175341_lab_skinny_s22_esc.json; all configs pass their checks.
Measured (judge-style us, x = speedup in that timing): pooler m16 r14 15.05 x1.390 / EL 0 15.01 x1.392 / EL 1 15.01
x1.403; unpooler m16 15.05 x1.208 / 14.92 x1.217 / 14.79 x1.219; unpooler m32 17.29 x1.054 / 17.16 x1.051 / 17.37
x1.052; pooler m32 (cpx 16,1; r14 wide 17.68 x1.205) 17.92 x1.190 / 17.94 x1.201.
Conclusion: within 8-pair noise everywhere (<= 1%): the late start of one warp pair is hidden (the other pairs and CTAs
keep the SM's loads busy), so the escape copies are not part of the 32-token gap. Not adopted. With s21 this leaves the
per-SM W rate of the warp layouts as the gap at 16-32 tokens.

## 2026-10-28 17:55 Round 3 (skinny), closing: sk_r3 is the deliverable
State: `kernels/lab/skinny/sk_r3.py` (sha1 d8062915; rebuilt identically by `python3 kernels/lab/skinny/build_sk_r3.py`)
= r14_round2 verbatim + module okc_skinny_xsq_v2 + qkv_gate at 17-32 tokens on xsq_k. check_entry 134/134. Two claim
containers agree on qkv_gate m32 (paired speedup x1.072 / x1.075 vs x0.998 / x1.004 at 17:25; x1.067 / x1.073 vs
x1.007 / x1.008 at 17:45 with the same kernel in sk_r3b): ~-0.6 to -0.9 us, ~+0.15% on six loads; every other shape
is r14's. Coordinator's 17:30 note (one-module rule lifted, fold at merge) changes nothing here: sk_r3 adds one module.
Tried after the claim, none adopted: the st.async cluster finish (s20), pooler m32 on r14's cpx_k (sk_r3b, tie), the
escape-x copies after the first group in cw2_k / cpx_k (s22, tie). Probes s19 / s21: at 32 tokens most of the gap to
the 12-bit pure read is the W stream of the warp layout itself (xsq grid +3.1 us on qkv_gate, cpx grid +2.5 us on the
unpooler), x is ~0.8-1.4 us and the mma ~0.55-0.9.
Modal, round 3 in all: predecessor ~$2.5; this session 5 benches (s18, s19, s20, s21, s22; ~3-4 min each), 2
check_entry, 2 claims (49-69 s wall), 1 profile ($0.17), 1 CPU ptxas: ~$2.4. About $5 of the $25.
Next: measure W-only streams of candidate layouts first (s19's MODE 3 recipe: bare stream, then + x, then + mma), aiming
at a layout within ~1 us of the pure read: a cp.async W ring in shared memory (more W in flight without registers) for
the 67 MB shapes at 32 tokens, and a 132-SM grid for qkv_gate at 16-32 tokens; only then add staged x.

## 2026-10-28 18:03 s23: the bare W stream in cpx_k's layout runs at the pure-read speed (correction to s21's reading)
Hypothesis (closing entry's next): a cp.async ring of D units a warp keeps more W in flight than two register units
and lifts the 25-29 GB/s an SM of the 32-token kernels toward the pure read.
Experiment: `kernels/lab/skinny/s23_wring.py` = r14 + `sec_s23.txt` (module okc_skinny_wring_v1, namespace skr3w:
wring_k = cpx_k's grid and warp layout streaming 12-bit W only, MODE 0 ld.global two units a warp (cpx_k's W loop),
MODE 1 a cp.async ring of D units a warp; no table, no escapes, a one-store epilogue). `bench4.py lab/skinny/s23_wring
--pairs 6 --only pooler,unpooler --time-wrong` -> results/skinny_bench4_s23_run1.log,
results/skinny_bench4_20261028_175851_lab_skinny_s23_wring.json. Times below are raw replay medians - 4.4 us: for these
wrong-output probes the paired-ratio "ours" column of bench3/4 wandered (one row printed 8.40 us for 50 MB, faster than
HBM allows), while the raw medians are steady; s19 and s21 checked the same way agree with their printed values to 0.2 us.
Measured (judge-style us, 50.3 MB of 12-bit W; 12-bit pure read 13.10):

| layout | MODE 0 (ld.global, 2 units) | ring D 2 | D 3-4 | D 6-8 |
|---|---|---|---|---|
| unpooler m32: 256 CTAs x 8 warps, 2 an SM | 13.07 | 14.54 | 12.99 (D 4) | 13.52 (D 8) |
| unpooler m32: 256 CTAs x 16 warps, 2 an SM | 12.77 | - | 13.33 (D 3) | - |
| pooler m32: 128 CTAs x 16 warps, 1 an SM | 13.25 | 14.61 | 13.01 (D 4) | 12.75 (D 6) |

Conclusion: the bare W stream of cpx_k's warp layout already runs at the pure-read speed (12.8-13.3 vs 13.10) with two
register units a warp, and a deeper cp.async ring adds nothing. So s21's "W only 15.54 / 19.01" was not the stream:
cpx_k with no x and no mma still carries ~2.5 us (unpooler) and ~5.8 us (pooler) of something else, and the per-SM rate
quoted in the closing entry is the rate of the whole kernel, not of its stream. The suspects left are what s21's MODE 3
kept and wring_k drops: warps 0 and 1 waiting for their table and issuing every escape-x copy (uncoalesced 4-byte
cp.async, 18-31 entries x 32 tokens) before their stream, and the shared-memory epilogue. s24 removes the escapes alone.

## 2026-10-28 18:13 s24-s26: the escapes cost cpx_k 1.4-1.8 us at 32 tokens, and moving or spreading the gathers does not help
Hypothesis (s23): what s21's W-only cpx_k kept and wring_k dropped is the escape handling: warps 0 and 1 wait for their
table, then gather x[t][k] of every escape entry (cnt x 32 uncoalesced 4-byte cp.async.ca), and the epilogue adds them.
Experiments (each r14 + one diagnostic section, bench3/bench4, 8 pairs except s24's probe; times = raw medians - 4.4):
- s24 `s24_cpxe.py` (module okc_skinny_cpxprobe_v2): s21's cpx_k probe + MODE 4 / 5 = MODE 0 / 3 with no escape gathers
  and no escape FMAs (table still loaded for the scales). results/skinny_bench4_20261028_180257_lab_skinny_s24_cpxe.json.
- s25 `s25_esc.py` (`build_s25.py`, module okc_skinny_r3esc_v2): EL 3 = the tables land on an mbarrier filled by warps 0
  and 1, and after its first group every warp gathers its share (entries w, w + NW, ...) of both row blocks.
  results/skinny_bench3_20261028_180845_lab_skinny_s25_esc.json.
- s26 `s26_esc.py` (`build_s26.py`, module okc_skinny_r3esc_v3): EL 4 = the gathers as 16-byte cp.async.cg (the aligned
  chunk, L2 only, no L1 allocation; 4x the shared memory for them). results/skinny_bench3_20261028_181217_lab_skinny_s26_esc.json.
Measured (judge-style us; one container per row; r14 = r14's own kernel in that container):

| shape (cpx_k layout) | r14 | as r14 | no escapes (s24 MODE 4, lossy) | W only / W only no escapes (s24) | EL 3 (s25) | EL 4 (s26) |
|---|---|---|---|---|---|---|
| unpooler m32, PX(8, 2) | 17.47 / 17.34 / 17.52 | 17.39 / 17.30 / 17.47 | **15.95** | 15.47 / 13.55 | 17.47 | 22.14 |
| pooler m32, PX(16, 1) (r14: BF16 wide) | 18.08 / 18.17 / 18.24 | 17.89 / 17.97 / 18.33 | **16.06** | 19.02 / 13.94 | 17.93 | 18.54 |
| pooler m16 cw2 W2(16,2,1) (s25) | 15.25 | 15.32 | - | - | 15.28 | - |
| unpooler m16 cw2 W2(8,2,2) (s25) | 15.30 | 15.03 | - | - | 15.33 | - |

Conclusion: with the escapes removed (MODE 4: wrong in the last bits, so not a submission; it even passes the check's
tolerance) cpx_k runs 1.4 us faster on the unpooler and 1.8 us on the pooler, where it would beat r14's BF16 kernel by
2 us; with W only, removing the escapes takes the kernel to the bare-stream time (13.55 / 13.94 vs wring 13.07 / 13.25).
So the escape handling is the largest single cost of r14's 32-token 12-bit kernel after the stream itself. But issuing
the gathers later (s22), from every warp (s25) or through L2 only (s26; worse, its 4x larger shared memory shrinks L1)
does not recover any of it: the cost is having the gathers at all, not where or by whom they are issued. Not adopted.
Next (the one I would run first in round 4, for compress and skinny together): take every escape's x[t][k] from data
the stream already holds instead of gathering it, e.g. in cpx_k from the pair's swap slot (all 32 tokens x 64 columns
of the group sit in shared memory between two pair barriers): per group, the warp applies the entries of its row block
whose column falls in it (per-warp entry list built from the table once it lands). Worth up to ~1.4-1.8 us a 32-token
67 MB shape (~+0.35-0.45% each) and probably the m16 cw2 shapes too.

## 2026-10-28 18:17 s27: escapes added from the pair's swap slot inside the stream: correct, and 4.5-6 us slower
Hypothesis (18:13 next): with no gathers at all (every warp waits for the tables once its first group is on the way,
keeps a bit mask of its row block's entries in its k-stretch, and after each group's mma adds those entries from the
swap slot, where the group's x for all 32 tokens sits between two pair barriers) cpx_k keeps most of s24's 1.4-1.8 us.
Experiment: `kernels/lab/skinny/s27_esc.py` (`build_s27.py` on s25's section; module okc_skinny_r3esc_v4, namespace
skr3i, EL 5). `bench3.py lab/skinny/s27_esc --pairs 10 --only m32` ->
results/skinny_bench3_s27_run1.log, results/skinny_bench3_20261028_181606_lab_skinny_s27_esc.json. EL 5 passes the
check (exact probe rows: the in-stream fmaf gives x*dec + x*delta = x*w' as the epilogue did).
Measured (judge-style us, 10 pairs): unpooler m32 r14 17.59 / EL 0 17.49 / EL 5 23.40; pooler m32 r14 (wide) 18.19 /
EL 0 18.21 / EL 5 22.67.
Conclusion: much slower. Two changes rode together and were not separated (no time left today): every warp now waits
for the tables before its stream, and the per-group mask scan with its shared-memory reads sits inside the unrolled
loop next to the pair barrier (registers and scheduling not checked with ptxas). Not adopted. The escape cost of s24
stands as the open lever; next round should first time each half alone (tables waited for by every warp, with the old
gathers; then the slot path with the masks built after the first group and that group's entries gathered).

## 2026-10-28 18:20 s28: s27's first change alone (every warp waits for the tables) costs nothing; the in-loop slot code is the cost
Experiment: `kernels/lab/skinny/s28_esc.py` (`build_s28.py` on s27's section; module okc_skinny_r3esc_v5, namespace
skr3j): cpx_k EL 6 = r14's escape handling plus only the wait of every warp for the tables (mbarrier) once its first
group is on the way. `bench3.py lab/skinny/s28_esc --pairs 10 --only m32` -> results/skinny_bench3_s28_run1.log,
results/skinny_bench3_20261028_181857_lab_skinny_s28_esc.json.
Measured (judge-style us, 10 pairs): unpooler m32 r14 17.78 / EL 0 17.28 / EL 6 17.46; pooler m32 r14 (wide) 18.06 /
EL 0 17.88 / EL 6 18.07.
Conclusion: the wait costs <= 0.2 us (noise), so s27's +4.5-6 us is the per-group escape code inside the unrolled
stream loop (mask scan, shared reads, divergent FMAs next to the pair barrier). The slot idea needs a lighter body: one
compare per group against the warp's next entry (entries pre-sorted by column into a short per-warp list once the table
lands), and inside the loop only a copy of the 32 x values of a matching entry into a small per-warp buffer, the FMAs
left to the epilogue. That is the experiment to start round 4 with.

## 2026-10-28 18:26 s29: the slot escapes with a group mask, added after the next group's loads: still +2.6-3.1 us
Experiment: `kernels/lab/skinny/s29_esc.py` (`build_s29.py` on s27's section; module okc_skinny_r3esc_v6, namespace
skr3k): EL 5 reworked as s28 suggested: one bit per group of the warp's stretch that holds one of its row block's
escape columns (`__reduce_or_sync` once the tables land), a one-bit test per group, and the group's escapes added from
its swap slot at the top of the next iteration, after that iteration's loads are issued (the slot is intact until the
partner passes the next pair barrier). ptxas for s27's EL 5: 117-119 registers, no spills (EL 0: 112), so registers were
not s27's problem either. `bench3.py lab/skinny/s29_esc --pairs 10 --only m32` -> results/skinny_bench3_s29_run1.log,
results/skinny_bench3_20261028_182528_lab_skinny_s29_esc.json; passes the check.
Measured (judge-style us, 10 pairs): unpooler m32 r14 17.27 / EL 0 17.23 / EL 5 20.36; pooler m32 r14 (wide) 18.11 /
EL 0 17.88 / EL 5 20.53.
Conclusion: better than s27 (23.40 / 22.67) but 2.6-3.1 us slower than r14's gathers, for ~2 escape groups a warp: any
escape work inside the pair loop costs far more than its instructions (it delays the pair's barrier, and the partner
waits with it). Ruled out for this round: escapes inside cpx_k's stream in any of the three forms tried. What remains of
s24's 1.4-1.8 us is outside the loop: e.g. the escape x for a row block gathered by idle warps of a CTA after their
stretch (cpx_k's k-stretches finish at different times), or compress's format holding the few escape columns' x of a
CTA in its table (x is per call, so that needs a tiny pre-pass, H3's 1.1 us). Not tried.

## 2026-10-28 18:30 Round 3 (skinny), final: sk_r3 delivered; what limits the 16-32 token shapes (supersedes 17:40 / 17:55)
Deliverable: `kernels/lab/skinny/sk_r3.py` (sha1 d8062915, `python3 kernels/lab/skinny/build_sk_r3.py`) = r14_round2
verbatim + module okc_skinny_xsq_v2 (s18's x-stationary xsq_k, the one routed instance) + qkv_gate at 17-32 tokens on
XQ(8, 2, 3, 15, 4, 0). check_entry 134/134. Claim (results/20261028_172500_lab_skinny_sk_r3+r14_round2+...): qkv_gate
m32 13.77 x1.072 (1.063-1.097) / 13.68 x1.075 (1.069-1.084) vs r14 14.56 x0.998 (0.986-1.020) / 14.13 x1.004
(0.986-1.021); repeated in sk_r3b's run (x1.067 / x1.073 vs x1.007 / x1.008). Two loads judge-style x1.3349 / x1.3408 vs
x1.3115 / x1.3176 (decode 16 is identical code: placement noise); sk_r3's own part ~+0.15% on six loads. IO account,
qkv_gate m32 (to W16): DRAM 1.04 -> 0.77, L2->SM 1.15 -> 0.88, L1 0.02 (TMA) -> 0.97, 2 kernels -> 1, L2 writes 1.6 ->
0.3 MB. Stacks on r15 with no shared names; no r14 module becomes unnecessary.
What round 3 found at 16-32 tokens (entries 17:10-18:26):
- H2 (x-stationary) moves the bytes (L2->SM 1.1-1.2x, L1 1.2-1.4x the stored W) and wins only where it also fixes
  balance (qkv_gate m32). On balanced shapes the cluster grid itself costs too much (s19: W only 11.28 vs 8.16 on qkv_gate,
  17.37 vs r14's whole 18.02 on the pooler).
- s23: the bare W stream in r14's own warp layout (cpx_k's) runs at the pure-read speed (12.8-13.3 vs 13.10 us for 50.3
  MB): the stream is not the 32-token limit. s24: the escape handling is: without it cpx_k runs 1.4 us (unpooler) and
  1.8 us (pooler) faster (W only: to the bare stream). Moving the gathers (s22), spreading them (s25), L2-only 16-byte
  gathers (s26), adding escapes from the swap slot inside the loop (s27, s29) all fail; every warp waiting for the tables
  costs nothing (s28). Also ruled out: x per unit (xsd), a producer warp for x, W-first, x-stage count, NBUF 4, the
  st.async cluster finish, pooler m32 on cpx_k as it is (tie).
Modal, round 3: predecessor ~$2.5; this session 12 benches (s18-s29, ~3-4 min each), 2 check_entry, 2 claims, 1 profile
($0.17), 3 CPU ptxas: ~$4.5. About $7 of the $25.
Next: the escape cost of the 12-bit kernels at 16-32 tokens, outside the stream loop: escape x gathered by the warps of
a CTA whose k-stretch ends first (or a compress-format change that keeps the gather off the critical path); prize ~1.4-1.8
us on unpooler m32 and on pooler m32 (cpx_k would then beat r14's BF16 kernel by ~2 us), likely ~1 us on the m16 cw2
shapes: ~+1% on six loads. Time it W-only first (s24's MODE 5 is the target: 13.55 / 13.94 us).

## 2026-10-28 18:32 s30: escape gathers after each warp's stream (EL 7): pooler m32 on cpx_k -0.7 us, a candidate
Hypothesis (18:30 next): s24's escape cost comes from gathers that run while x is cold and the stream is at full load;
issued by warps 0 and 1 after their own stream (x is in L2 by then) they should cost little.
Experiment: `kernels/lab/skinny/s30_esc.py` (`build_s30.py` on s22's section; module okc_skinny_r3esc_v7, namespace
skr3l: EL 7 keeps warps 0 and 1's gathers until after their stream; everything else r14's text). `bench3.py
lab/skinny/s30_esc --pairs 10 --only pooler,unpooler` -> results/skinny_bench3_s30_run1.log,
results/skinny_bench3_20261028_182945_lab_skinny_s30_esc.json; all configs pass their checks.
Measured (judge-style us, x = speedup in that timing, 10 pairs):

| shape | r14 kernel | copy as r14 (EL 0) | EL 7 |
|---|---|---|---|
| pooler m32 (cpx 16,1; r14 = BF16 wide) | 17.93 x1.199 | 18.28 x1.183 | **17.57 x1.234** |
| unpooler m32 (cpx 8,2) | 17.49 x1.056 | 17.40 x1.058 | 17.39 x1.062 |
| pooler m16 (cw2 16,2,1) | 15.23 x1.390 | 15.08 x1.406 | 15.26 x1.394 |
| unpooler m16 (cw2 8,2,2) | 15.32 x1.195 | 15.07 x1.205 | **14.89 x1.224** |

Conclusion: the first escape placement that moves the time: on the pooler at 32 tokens cpx_k with late gathers runs
0.7 us under its r14-placement copy and 0.36 us under r14's BF16 kernel (+2.9% on the paired ratio); the unpooler at 16
tokens +1.6-2.4%; the other two tie. One 10-pair container, so both go into sk_r3c (sk_r3 + this module trimmed to the
two routed instances, PXL(16,1,7) for pooler 17-32 and W2L(8,2,2,7) for unpooler 9-16) for a claim run.

## 2026-10-28 18:36 sk_r3c = sk_r3 + s30's late escape gathers on pooler 17-32 and unpooler 9-16: check 134/134, claim
Experiment: `kernels/lab/skinny/sk_r3c.py` (`python3 kernels/lab/skinny/build_sk_r3.py sk_r3c.py`) = sk_r3 + s30's
module okc_skinny_r3esc_v7 trimmed to its two routed instances (cpx_k<16, 1, EL 7>, cw2_k<2, 8, 2, 2, EL 7>; the
kernel text is s30's, asserted by the builder) + SKINNY3E (pooler 32 -> PXL(16,1,7), unpooler 16 -> W2L(8,2,2,7)) with
its own default() over sk_r3's, saved names _skinny3e_prev_run / _skinny3e_prev_default / SKINNY3E_PREV_CONFIG (so a
layer that does not compress falls back to sk_r3's choice, not to the new entries). Two new modules in all (rule
lifted at 17:30). check_entry **134/134** (results/check_20261028_183322_lab_skinny_sk_r3c.json; cpxl at m 17, 24, 31,
32 outliers; cw2l at m 9, 12, 15, 16 outliers). Claim: `judge.py lab/skinny/sk_r3c r14_round2 lab/skinny/sk_r3c
r14_round2 --only m16,m32 --pairs 15` -> results/20261028_183332_lab_skinny_sk_r3c+r14_round2+lab_skinny_sk_r3c+r14_round2.json
(wall 113 s; 9/9 tests in all four listings; all checks).
Measured (judge-style us, x = speedup_judge with 95% CI):

| shape | SGLang | sk_r3c #1 | r14 #1 | sk_r3c #2 | r14 #2 |
|---|---|---|---|---|---|
| qkv_gate m32 (xsq) | 14.65 | 13.98 x1.053 (1.028-1.075) | 14.37 x1.000 (0.993-1.046) | 13.98 x1.056 (1.038-1.069) | 14.75 x1.000 (0.980-1.029) |
| pooler m32 (cpx EL 7) | 21.96 | 17.70 x1.237 (1.223-1.255) | 18.02 x1.218 (1.204-1.234) | 17.92 x1.229 (1.206-1.243) | 18.52 x1.186 (1.156-1.212) |
| unpooler m16 (cw2 EL 7) | 18.69 | 15.18 x1.236 (1.232-1.263) | 15.46 x1.205 (1.192-1.243) | 15.35 x1.221 (1.213-1.247) | 15.31 x1.217 (1.195-1.237) |
| load decode 16 | | x1.4372 | x1.4276 | x1.4371 | x1.4228 |
| load decode 32 | | x1.2650 | x1.2317 | x1.2639 | x1.2214 |
| judge-style, two loads | | **x1.3401** | x1.3187 | **x1.3385** | x1.3110 |

Conclusion: pooler m32 gains in both listings (+1.6% / +3.6% on the paired ratio, -0.3 / -0.6 us) but the intervals
touch; with s30's +2.9% it is three for three. Unpooler m16 is +2.6% / +0.3%: not shown. The other shapes run sk_r3's
code. A three-way run (sk_r3c, sk_r3, r14, each twice) is under way to separate sk_r3c's two new shapes from sk_r3's.

## 2026-10-28 18:40 Three-way run, then sk_r3d (sk_r3 + the late-gather cpx_k on pooler 17-32 only): check 134/134, claim
Three-way run: `judge.py lab/skinny/sk_r3c lab/skinny/sk_r3 r14_round2` (each twice) `--only m16,m32 --pairs 15` ->
results/20261028_183603_lab_skinny_sk_r3c+lab_skinny_sk_r3+r14_round2+lab_skinny_sk_r3c+lab_skinny_sk_r3.json (6 listings,
9/9 tests and all checks each). pooler m32: sk_r3c x1.175 / x1.187 vs sk_r3 (wide) x1.156 / x1.163 vs r14 x1.145 / x1.172
(+1.3-2.6%); unpooler m16: sk_r3c x1.258 / x1.224 vs sk_r3 x1.222 / x1.235 vs r14 x1.202 / x1.234 (+3-5%, then -1%:
noise, dropped); qkv_gate m32: sk_r3c x1.063 / x1.072, sk_r3 x1.044 / x1.081, r14 x0.994 / x1.016.
IO account (`harness/profile.py lab/skinny/sk_r3c r14_round2 --only m16:unpooler,m32:pooler,m32:qkv_gate`,
results/prof_20261028_183700_lab_skinny_sk_r3c+r14_round2.json, copied per file for io_account.py; ratios to W16):
pooler m32 r14 proj_wide (BF16) 18.27 us, DRAM 1.01, L2->SM 1.49, L1 5.00, DRAM 74%; cpx_k<16,1,EL 7> (12-bit) 17.47 us,
DRAM 0.76, L2->SM 1.23, L1 2.82, DRAM 57%, long_scoreboard 39, barrier 18. unpooler m16 cw2 EL 7 14.88 vs 15.34 (bytes
identical: 0.76 / 0.89-0.93 / 1.78). qkv_gate m32 as at 17:25.
sk_r3d: `kernels/lab/skinny/sk_r3d.py` (`build_sk_r3.py sk_r3d.py`) = sk_r3 + s30's module trimmed to cpx_k<16, 1, EL 7>
(module okc_skinny_r3esc_v8, kernel text as swept) + SKINNY3E = {("pooler", 32): PXL(16,1,7)}; 17-31 tokens take it.
check_entry **134/134** (results/check_20261028_183826_lab_skinny_sk_r3d.json). Claim: `judge.py lab/skinny/sk_r3d
r14_round2 lab/skinny/sk_r3d r14_round2 --only m16,m32 --pairs 15` ->
results/20261028_183851_lab_skinny_sk_r3d+r14_round2+lab_skinny_sk_r3d+r14_round2.json (wall 96 s; 9/9 tests, all checks).
Measured (judge-style us, x = speedup_judge with 95% CI):

| shape | SGLang | sk_r3d #1 | r14 #1 | sk_r3d #2 | r14 #2 |
|---|---|---|---|---|---|
| pooler m32 (cpx EL 7, 12-bit) | 21.01 | **17.78** x1.184 (1.147-1.193) | 18.41 x1.141 (1.111-1.161) | **17.71** x1.181 (1.181-1.222) | 18.36 x1.147 (1.130-1.166) |
| qkv_gate m32 (xsq) | 14.74 | **14.02** x1.054 (1.031-1.071) | 14.58 x1.008 (0.978-1.015) | **13.86** x1.067 (1.051-1.084) | 14.47 x1.016 (0.976-1.040) |
| load decode 16 (identical code) | | x1.4342 | x1.4133 | x1.4175 | x1.4119 |
| load decode 32 | | x1.2445 | x1.2174 | x1.2490 | x1.2160 |
| judge-style, two loads | | **x1.3267** | x1.3047 | **x1.3233** | x1.3003 |

Conclusion: pooler m32 on the late-gather cpx_k wins in both listings (+3.8% / +3.0%, -0.63 / -0.65 us; intervals apart
in listing 2), the sixth favourable comparison of six; qkv_gate m32 holds (+4.6% / +5.0%, apart in both). Decode 32
+2.2% / +2.7% (sk_r3 alone: +1.4-1.9%): about +0.4% on six loads. sk_r3d is the round-3 deliverable (sk_r3 unchanged as
its first step); unpooler m16 stays on r14 (sk_r3c's extra entry not shown). sha1 of sk_r3d.py: ece35cc4.

## 2026-10-28 18:45 Round 3 (skinny), closing (supersedes 17:40, 17:55 and 18:30): sk_r3d is the deliverable
Deliverable: `kernels/lab/skinny/sk_r3d.py` (sha1 ece35cc4; `python3 kernels/lab/skinny/build_sk_r3.py sk_r3d.py`,
which needs `build_s22.py` then `build_s30.py` run first for sec_s30.txt) = r14_round2 verbatim + two new modules:
okc_skinny_xsq_v2 (x-stationary xsq_k: qkv_gate at 17-32 tokens) and okc_skinny_r3esc_v8 (r14's 12-bit cpx_k with the
escape-x gathers issued after each warp's stream: pooler at 17-32 tokens, which r14 ran in BF16). `kernels/lab/skinny/
sk_r3.py` (sha1 d8062915) is the same file without the pooler entry. check_entry 134/134 for both. Claims (each file
twice against r14 in one container): sk_r3 at 17:25 (qkv_gate m32 x1.072 / x1.075 vs x0.998 / x1.004), sk_r3d at 18:40
(qkv_gate m32 x1.054 / x1.067 vs x1.008 / x1.016; pooler m32 x1.184 / x1.181 vs x1.141 / x1.147; two loads judge-style
x1.3267 / x1.3233 vs x1.3047 / x1.3003, decode 32 +2.2-2.7%: about +0.4% on six loads). Stacks on r15 with no shared
names; no r14 module becomes unnecessary (cuBLAS's split-k reduce drops out of qkv_gate at 17-32 tokens).
IO account (to W16): qkv_gate m32 DRAM 1.04 -> 0.77, L2->SM 1.15 -> 0.88, L1 0.02 (TMA) -> 0.97, 2 kernels -> 1; pooler
m32 DRAM 1.01 -> 0.76, L2->SM 1.49 -> 1.23, L1 5.00 -> 2.82.
Findings of round 3 at 16-32 tokens: H2 (x-stationary) moves the bytes but pays only where it also fixes balance; the
bare W stream of r14's warp layout runs at the pure-read speed (s23); the largest removable cost found is the 12-bit
escape handling (s24: 1.4-1.8 us at 32 tokens), of which issuing the gathers after the stream recovers ~0.4-0.7 us on
the pooler (s30) and nothing measurable on the unpooler; in-loop escape work (s27, s29) costs 2.6-6 us.
Ruled out: listed in the 17:20-18:32 entries (xsd, producer warp, W-first, stage count, NBUF 4, st.async finish, early,
spread, L2-only and in-loop escape variants, cpx_k with r14's escapes on the pooler).
Modal, round 3: predecessor ~$2.5; this session 13 benches (s18-s30), 4 check_entry, 5 claim-type runs (sk_r3, sk_r3b,
sk_r3c, the three-way, sk_r3d), 2 profiles ($0.35), 3 CPU ptxas: ~$5.5. About $8 of the $25.
Next: the rest of the escape cost (s24's MODE 4 is 1.4 us under r14 on unpooler m32, 1.8 on the pooler; the late gathers
recover 0-0.7 of it): gather only what the CTA's warps still need after their stream, by the warps that finish first,
or fold the escape x into the pair's swap without touching the stream loop; and the same late gathers in cw2_k at 16
tokens with a longer claim (s30: +1.6-2.4% on unpooler m16, not shown in two runs).

## 2026-10-29 15:40 Round 4 starts: the account of the six shapes, and s31: an escape warp for r14's 12-bit kernels
Account (r17, judge us now / 16-bit target [12-bit]; CTAs and the busiest SM's bytes from the code, 12-bit W = 0.75 W16):
| shape | r17 kernel | grid | busiest SM moves | now | target |
|---|---|---|---|---|---|
| qkv_gate m16 | r10 proj_cta tile 2 (BF16) | 72 CTAs x 16 warps: **60 SMs idle** | 512 KB W + 256 KB x | 11.58 | 10.66 [8.75] |
| qkv_gate m32 | xsq (12-bit, x on chip) | 15 clusters x 8 = 120 CTAs x 10 warps | 240 KB W (ideal 214) + 64 KB x staged | 13.61 | 10.89 [9.11] |
| o m16 | r10 proj_cta (BF16) | 512 CTAs x 4 warps, 4 an SM | 128 KB W + 128 KB x | 5.84 | 5.66 [5.05] |
| o m32 | cuBLAS | | | 6.98 | 6.36 [5.83] |
| pooler m16 | cw2 W2(16,2,1) (12-bit) | 128 CTAs x 16 warps, 4 SMs idle | 384 KB W + 256 KB x | 15.22 | [13.58] |
| pooler m32 | cpx EL 7 PXL(16,1,7) (12-bit) | 128 CTAs x 16 warps | 384 KB W + 512 KB x | 17.66 | [13.83] |
Only qkv_gate m16 has the grid imbalance qkv_gate m32 had (x on chip paid there because it fixed balance): 72 of 132 SMs
busy, each moving 1.8x the average W. o m16/m32 are balanced (512 / 256 CTAs, 4 / 2 an SM).
Hypothesis (s31): round 3's escape cost (s24: 1.4-1.8 us at 32 tokens; s22-s30: wherever a streaming warp issued the
gathers) disappears if one extra warp that streams nothing loads the two tables and gathers the escape x (EL 8), and,
with EL 9, also sums each (row, token)'s escape terms in table order into corr[2][16][TOK + 1] so the epilogue adds
one number instead of looping over the row's entries. Expect pooler m32 -1 us, pooler m16 -0.5, and qkv_gate m16 on
12 bits (r14's cw2 W2(16,2,1), +0.4 us behind BF16 in round 2) to pass the BF16 tile.
Experiment: `kernels/lab/skinny/s31_ew.py` (`build_s31.py`: r17_round3 verbatim + `sec_s31.txt`, module
okc_skinny_r4e_v1, namespace skr4e: r14's cw2_k / cpx_k stream loops unchanged + warp S as the escape warp).
`bench4.py lab/skinny/s31_ew --pairs 8 --only pooler,qkv_gate,o` -> results/skinny_bench4_s31_run1.log,
results/skinny_bench4_20261029_153618_lab_skinny_s31_ew.json; every config passed its check. ptxas
(results/skinny_ptxas_s31.log): **every instance 96 registers**: a 17th warp puts 5 warps on one of the SM's four
register-file partitions (16,384 / (5 x 32) = 102 -> 96 a thread); cpx_k fits without spills (r14's used 112), cw2_k
spills 64-72 bytes.
Measured (judge-style us, 8 pairs, one container; x = speedup in that timing):

| shape | r17 | r14's 12-bit kernel (EL 0) | EL 8 | EL 9 |
|---|---|---|---|---|
| pooler m32 (cpx 16,1) | 17.82 x1.234 (EL 7) | | 17.59 x1.233 | **17.40 x1.252** |
| o m32 (cpx 8,2) | 6.47 x1.024 (cuBLAS) | 7.05 x0.978 | 7.15 x0.966 | 6.69 x1.040 |
| pooler m16 (cw2 16,2,1) | 15.43 x1.391 (EL 0) | | 19.58 (spills) | 19.22 (spills) |
| qkv_gate m16 (cw2 16,2,1) | 11.31 x1.250 (BF16 tile 2) | 11.89 x1.198 | 15.62 (spills) | 15.15 (spills) |
| o m16 (cw2 8,2,2) | 5.94 x1.116 (BF16 cta) | 6.32 x1.060 | 7.22 (spills) | 7.06 (spills) |

Conclusion: on cpx_k the escape warp takes 0.2 us (EL 8) and, with the per-row sums done off the critical path, 0.4 us
(EL 9) off pooler m32, and 0.36 us off cpx on o m32 (still 0.2 behind cuBLAS); the epilogue's per-row escape loop is
~0.2 us of it. Far less than s24's 1.4-1.8 us lossy bound, so most of the escape cost is not who issues the gathers.
On cw2_k the 96-register cap makes the stream spill: +4 us, useless as built; a cw2 escape warp needs 16 warps in all
(15 streaming) or 8 + 8 at two CTAs an SM. Next: s33 separates what is left (the warp itself vs its gathers vs their
L1 allocation vs their timing) and tries qkv_gate m16 with k split over clusters of 3 (s32: 216 CTAs, 7 + 1 warps).

## 2026-10-29 15:50 s32 + s33: qkv_gate m16 on a k split over clusters of 3 wins; what the escapes cost on cpx_k
Hypothesis: (s32) qkv_gate m16's 72-CTA grid leaves 60 SMs idle; splitting k three ways over a cluster of 3 (216 CTAs of
7 + 1 warps, two an SM: 16 warps keep 128 registers) cuts the busiest SM from 512 KB W + 256 KB x (BF16) to 2 x 129 KB +
2 x 88 KB (12-bit), so it should beat the BF16 tile by 1-2 us if the cluster finish costs < 1 us. (s33) Split s31's
remaining escape cost on pooler m32 into the extra warp, its gathers, their L1 allocation and their timing.
Experiment: `kernels/lab/skinny/s33_diag.py` (`build_s33.py`: r17 + sec_s31 + `sec_s32.txt` (module okc_skinny_r4s_v1,
namespace skr4s: cw2s_k<MT 2, S 7, CS 3, MINB 2, GM>, rank r streams its third of k with r14's cw2 loop, partials into
rank 0 by st.shared::cluster, one cluster barrier; rank 0's extra warp does s31's EL 9 escape work; GM 1 = the gathers
as ld.global.cg) + `sec_s33.txt` (module okc_skinny_r4f_v1: cpx_k EL 9 as s31; EL 10 escape warp, tables only (lossy);
EL 11 = EL 9 after dly cycles; EL 12 no escape warp, no escape terms (lossy, s24's MODE 4); EL 13 gathers as
ld.global.cg, 16 a batch, summed from registers)). ptxas (results/skinny_ptxas_s33.log): cw2s 119 registers, no spills;
cpx EL 9-13 96 (EL 12: 108), no spills. `bench4.py lab/skinny/s33_diag --pairs 8 --time-wrong` ->
results/skinny_bench4_s33_run1.log, results/skinny_bench4_*_lab_skinny_s33_diag.json; every correct config passed.
Measured (judge-style us, 8 pairs, one container):

| shape | config | us | x |
|---|---|---|---|
| qkv_gate m16 | r17: r10 tile 2 (BF16, 72 CTAs) | 11.51 | 1.246 |
| qkv_gate m16 | **cw2s CS 3, S 7 (12-bit, 216 CTAs), GM 0** | **10.78** | **1.316** |
| qkv_gate m16 | cw2s GM 1 (ld.global.cg gathers) | 12.13 | 1.181 |
| pooler m32 | r17: cpx EL 7 | 17.46 | 1.254 |
| pooler m32 | EL 9 (s31's module / this module) | 17.35 / 17.28 | 1.252 / 1.263 |
| pooler m32 | EL 10: escape warp, no gathers (lossy probe) | 16.38 | 1.323 |
| pooler m32 | EL 11: EL 9 gathers after 4 us / 8 us | **17.00** / 18.26 | 1.291 / 1.196 |
| pooler m32 | EL 12: no escape warp, no escape terms (lossy probe, 108 regs) | 16.01 | 1.359 |
| pooler m32 | EL 13: ld.global.cg gathers, 16 a batch | 19.25 | 1.132 |
| o m32 | cuBLAS / cpx EL 9 / EL 13 | 6.51 / 6.73 / 7.45 | |

Conclusion: (s32) the cluster split wins qkv_gate m16 by 0.73 us (+5.6% on the paired ratio) in its first container:
the first balanced grid for that shape. (s33) On pooler m32 the escape terms cost 1.27 us over the lossy bound
(EL 9 17.28 vs EL 12 16.01): the extra warp with its 96-register cap 0.37 (EL 10 - EL 12), its gathers 0.9 (EL 9 -
EL 10), although no streaming warp issues them. When they run matters: 4 us after the start they cost 0.6, at 8 us
they end after the stream (+1 over EL 9). ld.global.cg gathers, 16 at a time, serialize 4+ round trips and put the
escape warp on the critical path (+2 us), so "no L1 allocation" is not tested yet. Next (s34): the delay (3-6 us),
the gathers non-allocating but all in flight at once (32 a batch), cw2 with an escape warp inside 16 warps (15 + 1)
for pooler m16, a lossy cw2 probe to price the escapes at 16 tokens, and cw2s with its escape work delayed.

## 2026-10-29 15:55 s34: the escape warp tuned; cw2 with 15 + 1 warps; the escape cost at 16 tokens priced
Hypothesis (s33): the escape warp's gathers cost least issued 3-5 us in (after the cold start, finished before the
stream); non-allocating loads (ld.global.nc.L1::no_allocate, 32 in flight) might take the rest; cw2_k needs the escape
warp inside 16 warps (15 streaming) to keep 128 registers; the escapes at 16 tokens are priced by a lossy cw2 with none.
Experiment: `kernels/lab/skinny/s34_esc.py` (`build_s34.py`: r17 + sec_s32 (the s32 control) + `sec_s34.txt`, module
okc_skinny_r4h_v1, namespace skr4h: cpx_k / cw2_k / cw2s_k with the escape warp, EL 9 at once, EL 11 after dly cycles,
EL 14 after dly as ld.global.nc.L1::no_allocate, EL 12 no escape terms (lossy)). ptxas (results/skinny_ptxas_s34.log):
cw2_k S 15 + 1 119 registers, cw2_k EL 12 (16 warps) 117, cw2s 119, cpx EL 11 96, no spills; **EL 14 spills** (cpx
192 bytes, cw2s 8): its 32 gather registers raise the whole kernel's pressure. `bench4.py lab/skinny/s34_esc --pairs 8
--only pooler,qkv_gate --time-wrong` -> results/skinny_bench4_s34_run1.log + JSON; every correct config passed.
Measured (judge-style us, 8 pairs, one container):

| shape | config | us | x |
|---|---|---|---|
| qkv_gate m16 | r17 (BF16 tile 2) | 11.29 | 1.253 |
| qkv_gate m16 | **s32's cw2s CS 3, S 7 (okc_skinny_r4s_v1)** | **10.49** | **1.350** |
| qkv_gate m16 | the same algorithm in this module / its escapes after 2 us / EL 14 | 10.86 / 11.87 / 13.94 | 1.301 / 1.186 / 1.010 |
| pooler m16 | r17 (cw2 W2(16,2,1), EL 0) | 15.21 | 1.389 |
| pooler m16 | lossy probe: cw2, 16 warps, no escape terms | 14.05 | 1.501 |
| pooler m16 | **cw2 15 + 1 warps, EL 9** / EL 11 after 3 us | **14.72** / 14.85 | **1.437** / 1.423 |
| pooler m32 | r17 (cpx EL 7) | 17.53 | 1.230 |
| pooler m32 | **cpx + escape warp, EL 11 after 4 us** / 3 us / 5 us / 6 us | **16.98** / 16.98 / 17.18 / 17.49 | 1.271 / 1.269 / 1.272 / 1.248 |
| pooler m32 | EL 14 after 4 us / at once (spilled) | 26.87 / 23.38 | |

Conclusion: three candidates, each repeated or bracketed: qkv_gate m16 on cw2s -0.80 us (second container: -0.73 in
s33); pooler m32 on cpx + escape warp with its gathers 3-4 us in -0.55 us (s33: -0.46 at 4 us); pooler m16 on cw2 with
15 + 1 warps -0.49 us. At 16 tokens the escapes cost 1.16 us (EL 12 bound), of which the escape warp takes back 0.49
despite one streaming warp fewer. Delaying the escape work hurts where the stream is short (qkv_gate m16, ~7 us: +1 us
at 2 us), so cw2s keeps EL 9. Ruled out: non-allocating gathers as built (EL 14, spills). Next: s35 (qkv_gate m32 on
cpx with the same 3-way cluster split), then sk_r4 with the three routed instances.

## 2026-10-29 15:55 s35: qkv_gate m32 on r14's pair kernel with k split over clusters of 3: loses to xsq
Hypothesis: s32's 3-way cluster split, applied to cpx_k (two row blocks a CTA, x halves swapped by a pair of warps;
216 CTAs of 8 + 1 warps, two an SM, 96 registers without spills), moves 258 KB of W and 352 KB of x on the busiest SM;
scaling pooler m32's cpx time (896 KB an SM in 17.3 us) by bytes gives ~12.6 us with the cluster finish, under xsq's 13.5.
Experiment: `kernels/lab/skinny/s35_cpxs.py` (`build_s35.py`: r17 + `sec_s35.txt`, module okc_skinny_r4x_v1, namespace
skr4x: cpxs_k<8, 3, 2, EL>, each CTA sums its stretches in shared memory and pushes 4 KB into rank 0, one cluster
barrier). `bench4.py lab/skinny/s35_cpxs --pairs 8 --only qkv_gate` -> results/skinny_bench4_s35_run1.log + JSON.
Measured (judge-style us, 8 pairs): qkv_gate m32 xsq (r17) 13.48 x1.072; cpxs EL 9 14.39 x1.014; EL 11 after 2 / 3 us
15.14 / 15.38. (qkv_gate m16 r17 11.57 in the same container.)
Conclusion: negative, -0.9 us behind xsq. At 32 tokens x is the larger stream for any grid of two row blocks a CTA
(qkv_gate: 72 pairs, each reading its k-range of x once: 36 MB of x against 28 MB of 12-bit W); xsq reads x once per
cluster k-slice of 4-5 pairs (7.5 MB), which is why it wins there despite its start and tail. Ruled out: cluster-split
pair kernels for qkv_gate m32. sk_r4 routes qkv_gate m16, pooler m16 and pooler m32.

## 2026-10-29 16:00 sk_r4 (r17 + qkv_gate m9-16 on cw2s, pooler m9-16 / m17-32 with the escape warp): check 134/134, claim
Experiment: `kernels/lab/skinny/sk_r4.py` (`python3 kernels/lab/skinny/build_sk_r4.py`) = r17_round3 verbatim + two new
modules, each the swept section with only its instance list cut and a new name (asserted by the builder: every other
line identical): okc_skinny_r4s_v2 (sec_s32: cw2s_k<2, 7, 3, 2, GM 0>) and okc_skinny_r4h_v2 (sec_s34: cpx_k<16, 1,
EL 11>, cw2_k<2, 15, 2, 1, EL 9>). Routing SKINNY4: ("qkv_gate", 16) W2S(7, 3, 2, 0); ("pooler", 16) W2H(15, 2, 1, 9);
("pooler", 32) PXH(16, 1, 11, dly = 4 x 1980 cycles); 9-15 tokens take the 16-token entry, 17-31 the 32-token one; a
layer that does not compress falls back to r17's choice (saved names _skinny4_prev_default / SKINNY4_PREV_CONFIG and a
_skinny4?_prev_run per section). `harness/coord_snap.py check_entry lab/skinny/sk_r4`: **134/134**
(results/check_20261029_155519_lab_skinny_sk_r4.json; cw2s at m 9, 12, 15, 16 outliers; cw2h at 9, 12, 15, 16; cpxh at
17, 24, 31, 32 outliers). Claim: `coord_snap.py judge lab/skinny/sk_r4 r17_round3 lab/skinny/sk_r4 r17_round3 --only
m16,m32 --pairs 15` -> results/20261029_155633_lab_skinny_sk_r4+r17_round3+lab_skinny_sk_r4+r17_round3.json (H200
1980 MHz, wall 71 s; 9/9 tests in all four listings, 30/30 checks on every timed shape).
Measured (judge-style us = ours_us_judge; x = speedup_judge with its 95% CI):

| shape | SGLang | sk_r4 #1 | r17 #1 | sk_r4 #2 | r17 #2 |
|---|---|---|---|---|---|
| qkv_gate m16 (cw2s) | 14.4 | **10.90** x1.330 (1.320-1.385) | 11.74 x1.220 (1.210-1.270) | **10.96** x1.317 (1.304-1.338) | 11.47 x1.250 (1.235-1.272) |
| pooler m16 (cw2 15 + 1) | 21.4 | **15.07** x1.416 (1.406-1.447) | 15.48 x1.393 (1.364-1.437) | **15.25** x1.403 (1.409-1.424) | 15.71 x1.367 (1.352-1.397) |
| pooler m32 (cpx + escape warp) | 22.0 | **17.32** x1.276 (1.272-1.313) | 17.70 x1.238 (1.198-1.254) | **17.17** x1.276 (1.275-1.293) | 18.00 x1.223 (1.202-1.267) |
| o m16 / m32 (same code) | 7.0 / 6.8 | 6.35 / 6.78 | 6.21 / 6.88 | 6.23 / 6.85 | 6.23 / 7.00 |
| qkv_gate m32 (same code) | 14.7 | 13.82 | 13.75 | 13.91 | 13.92 |
| unpooler m16 / m32, router m16 / m32 (same code) | | 15.44 / 17.71, 5.09 / 5.89 | 15.48 / 17.73, 5.16 / 5.79 | 15.57 / 17.90, 5.13 / 5.96 | 15.63 / 17.88, 5.01 / 5.91 |
| load decode 16 | | x1.4688 | x1.4298 | x1.4545 | x1.4256 |
| load decode 32 | | x1.2732 | x1.2645 | x1.2697 | x1.2493 |
| judge-style, these two loads | | **x1.3579** | x1.3368 | **x1.3496** | x1.3273 |

Conclusion: the three routed shapes win in both listings: qkv_gate m16 -0.84 / -0.51 us (intervals apart in both),
pooler m16 -0.41 / -0.46 (apart in listing 2), pooler m32 -0.38 / -0.83 (apart in both). Counting only those three
(the other shapes run identical code), decode 16 gains ~2.0% and decode 32 ~1.0%: about +0.5% on six loads (r17's
x1.4078 -> ~x1.415 if it carries to the real judge). The two-load judge-style ratio is +1.6% / +1.7%.

## 2026-10-29 16:05 IO account of sk_r4 vs r17, and s36 (escape gathers paced by __nanosleep): negative
IO account: `harness/profile.py lab/skinny/sk_r4 r17_round3 --only m16:qkv_gate,m16:pooler,m32:pooler` ->
results/prof_20261029_160048_lab_skinny_sk_r4+r17_round3.json (129 s of GPU, $0.16; copied per file for
io_account.py), `harness/io_account.py` (ratios to W16; judge-style us from the profile's own timing pass):

| shape | kernel | us | DRAM/W | L2>SM/W | L1ld/W | DRAM % | occ % | top stalls |
|---|---|---|---|---|---|---|---|---|
| qkv_gate m16 | r17 proj_cta tile 2 (BF16, 72 CTAs x 16 warps) | 11.76 | 1.01 | 1.21 | 2.00 | 65 | 25 | long_scoreboard 65, wait 11 |
| qkv_gate m16 | sk_r4 cw2s_k<2,7,3,2,0> (12-bit, 216 CTAs, clusters of 3) | **11.07** | **0.76** | **1.04** | 1.79 | 51 | 21 | long_scoreboard 44, barrier 14 |
| pooler m16 | r17 cw2_k<2,16,2,1> (EL 0) | 15.33 | 0.76 | 1.06 | 1.79 | 66 | 25 | long_scoreboard 62, wait 12 |
| pooler m16 | sk_r4 cw2_k<2,15,2,1,9> (15 + escape warp) | **15.23** | 0.76 | 1.07 | 1.79 | 67 | 25 | long_scoreboard 58, wait 12 |
| pooler m32 | r17 cpx_k<16,1,7> | 17.54 | 0.76 | 1.22 | 2.82 | 56 | 25 | long_scoreboard 38, barrier 20 |
| pooler m32 | sk_r4 cpx_k<16,1,11> (escape warp, gathers at 4 us) | **17.18** | 0.76 | 1.35 | 2.82 | 59 | 26 | long_scoreboard 35, wait 18 |

Reading: on qkv_gate m16 the 12-bit planes cut DRAM to 0.76 W and L2->SM to 1.04 W, and the 3-way split spreads the
reads over all 132 SMs (DRAM 51% busy for less time); the cluster barrier shows as 14% of stalls. On the poolers the
bytes do not change (same planes, same x path); the time moves because no streaming warp waits for a table or issues a
gather any more (cpx: barrier stalls 20 -> wait 18; L2->SM +0.13 W from the escape warp's sector-sized gathers).
s36: `kernels/lab/skinny/s36_pace.py` (`build_s36.py`: r17 + `sec_s36.txt`, module okc_skinny_r4p_v1 = s34's module +
EL 15: the escape warp's gathers one entry at a time with __nanosleep(pace) between). `bench4.py lab/skinny/s36_pace
--pairs 8 --only pooler,qkv_gate` -> results/skinny_bench4_s36_run1.log + JSON. pooler m32 EL 15 (3 us + 150 / 300 ns
a gap) 21.09 / 33.51 us against EL 11's 17.00 (r17 17.42); pooler m16 20.23 / 32.64 against EL 9's 14.75 (r17 15.26);
qkv_gate m16 13.04 against cw2s EL 9 10.62 (r17 11.27). Negative: __nanosleep overshoots its request many times over
(36 sleeps cost 4-16 us), so the escape warp ends after the stream. Ruled out as built.

## 2026-10-29 16:15 s37: the escape warp's gathers in two bursts or clock-paced; cw2s's escape cost priced
Experiment: `kernels/lab/skinny/s37_sched.py` (`build_s37.py`: r17 + sec_s32 + `sec_s37.txt`, module okc_skinny_r4q_v1:
s34's escape warp with EL 10 (tables only, lossy), EL 16 (row block 0's gathers at d0, row block 1's at d1), EL 17
(entry i at d0 + i x pace, absolute clock64 targets, __nanosleep(32) between checks)); ptxas: no spills (cpx 96, cw2 /
cw2s 119). `bench4.py lab/skinny/s37_sched --pairs 8 --only pooler,qkv_gate --time-wrong` ->
results/skinny_bench4_s37_run1.log + JSON.
Measured (judge-style us, x, 8 pairs, one container): qkv_gate m16 r17 11.49 x1.244, sk_r4's cw2s 10.55 x1.348, cw2s
lossy (no escape terms) 10.49 x1.371; pooler m16 r17 15.33 x1.398, sk_r4's EL 9 15.33 x1.401, EL 16 (2 / 5 us) 14.89
x1.433, EL 17 18.82; pooler m32 r17 17.50 x1.230, sk_r4's EL 11 17.05 x1.268, EL 16 (3 / 6 us) 17.18 x1.279, (2 / 5)
17.06 x1.273, EL 17 18.73 / 21.63.
Conclusion: the escapes cost cw2s (qkv_gate m16) only ~0.06 us: its escape warp sits in one CTA of three. On the
poolers, splitting the burst in two moves nothing beyond 8-pair noise (pooler m16 +2.3% in this container, where EL 9
itself tied r17; pooler m32 within 0.9%), and clock-paced gathers lose 1.7-4.6 us (the escape warp's sleeps overshoot
and it ends after the stream). sk_r4 stays as claimed. What is left of the pooler escape cost is the escape warp on the
streaming SM itself (96 registers, its sector gathers): lossy bounds 16.01 (pooler m32) and 14.05 (pooler m16) against
17.05 and 14.7-15.3. Next: s38, the escape work on the 4 SMs the 128-CTA pooler grids leave idle.

## 2026-10-29 16:20 s38: escape CTAs on the 4 SMs the pooler grids leave idle: correct, but they finish after the stream
Hypothesis: the pooler's 12-bit kernels run 128 CTAs on 132 SMs. Four more CTAs (blockIdx 0-3, launched first, waiting
for nothing) can do all the escape work off the streaming SMs: each stages 4 token rows of x in shared memory
(coalesced, no gathers) and sums every output's escape terms for its tokens into an FP32 buffer in L2, then counts in
per pair; the 128 streaming CTAs run all 16 warps with no escape work (110 / 119 registers, no 96 cap) and their
first-finishing warp waits for the pair's count, copies 4 KB of sums and resets the count. Bounds: the lossy probes,
16.01 (pooler m32) and 14.05 (pooler m16) against sk_r4's 17.0-17.3 and 14.7-15.3.
Experiment: `kernels/lab/skinny/s38_ecta.py` (`build_s38.py`: r17 + sec_s34 (sk_r4's kernels, the control) +
`sec_s38.txt`, module okc_skinny_r4c_v1, namespace skr4c: cpxe_k<16, 1> and cw2e_k<2, 16, 2, 1>, escape CTAs staging
the padded 512-byte tables 32 row blocks at a time, double-buffered; prepare() routes them only if occupancy x SMs >=
the grid; the wait is bounded and traps instead of hanging). ptxas (results/skinny_ptxas_s38.log): cpxe 110, cw2e 119,
no spills. `bench4.py lab/skinny/s38_ecta --pairs 10 --only pooler` -> results/skinny_bench4_s38_run1.log + JSON.
Measured (judge-style us, 10 pairs): pooler m32 r17 17.82 x1.220, sk_r4 17.36 x1.257, **cpxe 49.59 x0.450**; pooler
m16 r17 15.46 x1.376, sk_r4 15.04 x1.409, **cw2e 24.29 x0.873**. Both correct (every check passed).
Conclusion: the escape CTAs take 22 us a pass of 4 tokens: 8 chunks of 16 KB of tables, each one DRAM round trip
behind the 128 streaming CTAs' W (the CTA keeps one chunk in flight), so the streaming CTAs wait for them. The padded
tables are 128 KB for ~36 KB of entries. Next (s39): prepare() repacks the escape tables into one compact list (codes,
deltas, per-row offsets: a repacking of the same entries in the same order, checked entry by entry), staged by each
escape CTA in one burst with its x rows.

## 2026-10-29 16:30 s39-s40: escape CTAs on a compact escape list: still slow by themselves; the bound leaves little
Experiment: s39 (`build_s39.py`: r17 + sec_s34 + `sec_s39.txt`, module okc_skinny_r4c_v3 after a compile fix: prepare()
repacks the pooler's escape tables into one list, 4,559 entries + 256 x 17 offsets = 53 KB, checked entry by entry
against the table; each escape CTA stages it in one burst with 4 token rows of x, 119 KB of shared memory) and s40
(`build_s40.py`, module okc_skinny_r4c_v4: probes P 1 = streaming CTAs do not wait (lossy), P 2 = streaming CTAs exit
at once (the kernel lasts as long as the escape CTAs), P 3 = no escape work at all (lossy)). ptxas: cpxe 110, cw2e 119,
no spills. `bench4.py lab/skinny/s39_ecta --pairs 10 --only pooler` (results/skinny_bench4_s39_run2.log) and
`bench4.py lab/skinny/s40_probe --pairs 8 --only pooler --time-wrong` (results/skinny_bench4_s40_run1.log).
Measured (judge-style us):

| shape | r17 | sk_r4's kernel | escape CTAs (s39) | P 1 no wait | P 2 escape CTAs alone | P 3 no escapes (lossy) |
|---|---|---|---|---|---|---|
| pooler m32 (cpxe) | 17.86 / 17.57 | 17.14 | 43.49 / 42.11 | 42.14 | 39.57 | 16.57 |
| pooler m16 (cw2e) | 15.31 / 15.38 | 15.01 | 19.02 / 19.32 | 17.86 | 13.58 | 14.90 |

Conclusion: negative. The escape CTAs alone take 13.6 us for one 4-token pass (pooler m16) and 39.6 us for two
(pooler m32), far over the few microseconds their bytes (117 KB) and FMAs (~10 k) need; I did not find out why in the
time left (suspects: 4-byte cp.async throughput on one SM, cold-page TLB walks on four separate buffers). More to the
point, the bound of this grid is close to what sk_r4 already has: with no escape work at all (P 3) pooler m16 is 14.90
against sk_r4's 15.01 in the same container (its 119 KB of shared memory also shrinks the streaming CTAs' L1), pooler
m32 16.57 against 17.14. So escape CTAs could buy at most ~0.1 us on pooler m16 and ~0.5 us on pooler m32, for a
cross-CTA wait (co-residency assumption) that the judge would also run. Stopped; noted as a lead for pooler m32 only.
"Every check passed" does not validate escape handling: the check's tolerance (relative L2 1e-2, probe rows 1e-3)
also passes when the escape terms are dropped (s24, the lossy probes here), so the 12-bit paths keep relying on
prepare()'s bit-for-bit format checks and on the escape code being the swept one.

## 2026-10-29 16:35 sk_r4: second claim container, and an exactness test of the escape terms (the judge cannot see them)
Claim 2: `coord_snap.py judge lab/skinny/sk_r4 r17_round3 lab/skinny/sk_r4 r17_round3 --only m16,m32 --pairs 15` ->
results/20261029_162719_lab_skinny_sk_r4+r17_round3+lab_skinny_sk_r4+r17_round3.json (H200 1980 MHz, wall 62 s; 9/9 tests,
30/30 checks in all four listings). Judge-style us, x = speedup_judge (95% CI):

| shape | SGLang | sk_r4 #1 | r17 #1 | sk_r4 #2 | r17 #2 |
|---|---|---|---|---|---|
| qkv_gate m16 | 14.1 | **10.67** x1.309 (1.295-1.333) | 11.46 x1.225 (1.213-1.266) | **10.54** x1.329 (1.306-1.340) | 11.32 x1.258 (1.240-1.292) |
| pooler m16 | 20.9 | **15.00** x1.378 (1.360-1.391) | 15.88 x1.319 (1.271-1.349) | 15.59 x1.350 (1.344-1.389) | 15.35 x1.359 (1.345-1.403) |
| pooler m32 | 21.1 | **17.13** x1.229 (1.221-1.243) | 18.04 x1.186 (1.183-1.204) | **17.09** x1.225 (1.188-1.240) | 17.78 x1.187 (1.167-1.224) |
| loads decode 16 / decode 32 | | x1.4617 / x1.2672 | x1.4214 / x1.2528 | x1.4507 / x1.2627 | x1.4378 / x1.2444 |
| judge-style, these two loads | | **x1.3551** | x1.3285 | **x1.3494** | x1.3324 |

Both claim runs (four listing pairs): qkv_gate m16 -0.84 / -0.51 / -0.79 / -0.78 us (mean -0.73, intervals apart in all
four), pooler m32 -0.38 / -0.83 / -0.91 / -0.69 (mean -0.70, apart in three), pooler m16 -0.41 / -0.46 / -0.88 / +0.24
(mean -0.38, three of four; with s34, s38, s39 seven of nine same-container comparisons favour it). Two loads
judge-style: sk_r4 x1.3579 / x1.3496 / x1.3551 / x1.3494 (mean x1.3530) vs r17 x1.3368 / x1.3273 / x1.3285 / x1.3324 (mean
x1.3313): +1.6%; from the three shapes alone decode 16 +2.1%, decode 32 +1.1%, about +0.5% on six loads.
Exactness (s41): the judge's tolerance passes a kernel that drops every escape term (s24, s33, s40), so `s41_exact.py`
(`build_s41.py`: sk_r4 + a phases() hook for bench4) feeds each config one-hot token rows (1.0 on an escape column of
a different row block per token), where every output must equal the BF16 weight W[n][k] exactly. `bench4.py
lab/skinny/s41_exact --pairs 3 --only pooler,qkv_gate` -> results/skinny_bench4_s41_run1.log: **0 mismatches** for
r17's and sk_r4's paths on all three shapes (qkv_gate m16: 0 / 36,864 outputs, 0 / 16 escape rows; pooler m16 0 / 65,536,
0 / 16; pooler m32 0 / 131,072, 0 / 32; also r17's xsq on qkv_gate m32, 0 / 73,728). Control (`s41b_exact.py`, the
lossy cw2 EL 12 probe): 27 / 65,536 outputs and **16 / 16 escape rows wrong**, while it passes the judge's check. So
the test sees what the judge does not, and sk_r4's escape handling is value-exact.

## 2026-10-29 16:40 s42: xsq_k's phase stamps on qkv_gate m32 (what its 3.5 us start is)
Experiment: `kernels/lab/skinny/s42_xsqstamps.py` (`build_s42.py`: sk_r4 + a phases() hook that runs r17's xsq_k with its
stamp buffer, cold L2 before each of 5 calls). `bench4.py lab/skinny/s42_xsqstamps --pairs 3 --only qkv_gate` ->
results/skinny_bench4_s42_run1.log. qkv_gate m32 (judge-style 13.55 us in this container), us from the first warp's
start, median / max over warps: start 0.13 / 0.29 (CTA start spread 0.26 / 0.29), first multiply 3.46 / 4.83, stream
done 9.63 / 11.39, cluster barrier 11.42 / 11.90, end 11.78 / 12.67.
Conclusion: the 15 clusters of 8 launch within 0.3 us, so cluster launch is not xsq's start cost; its first multiply
waits ~3.3 us for the first W unit and x stage under the GPU-wide cold start (every warp's first requests at once,
L2 flushed), then a 6.2 us stream (median) with a 1.8 us spread to the slowest warp, and ~1.3 us of barrier and
finish. For next round: the start and the spread, not cluster launch or bytes, are what separates xsq from the 12-bit
pure read (8.16 us) on qkv_gate m32.
Coordinator, 16:35: pooler m9-16 now has compress's c_r4 (11-bit planes, 15.04-15.12 us in the trial merge), so the
pooler m16 claim goes head to head: sk_r4, lab/compress/c_r4 (sha1 26641e54) and r17, each twice, in one run (running).

## 2026-10-29 16:45 Head to head with compress's c_r4 (coordinator 16:35): pooler m16 goes to c_r4; final sk_r4 = 2 shapes
Experiment: `coord_snap.py judge lab/skinny/sk_r4 lab/compress/c_r4 r17_round3` (each twice) `--only m16,m32 --pairs 15`
-> results/20261029_163321_lab_skinny_sk_r4+lab_compress_c_r4+r17_round3+lab_skinny_sk_r4+lab_compress_c_r4.json (H200
1980 MHz, wall 82 s; 9/9 tests and 30/30 checks in all six listings; sk_r4 = the three-shape file, now sk_r4_v1.py,
sha1 ea785675; c_r4 sha1 26641e54). Judge-style us, x = speedup_judge (95% CI):

| shape | SGLang | sk_r4 #1 | c_r4 #1 | r17 #1 | sk_r4 #2 | c_r4 #2 | r17 #2 |
|---|---|---|---|---|---|---|---|
| pooler m16 | 21.2 | 14.90 x1.431 (1.400-1.465) | **14.52** x1.462 (1.448-1.486) | 15.10 x1.387 | 14.64 x1.442 (1.422-1.472) | **14.59** x1.457 (1.433-1.470) | 15.30 x1.388 |
| qkv_gate m16 | 14.0 | **10.61** x1.330 (1.294-1.342) | 11.18 (r17 code) | 11.25 x1.260 (1.207-1.289) | **10.36** x1.351 (1.316-1.388) | 11.40 | 11.01 x1.272 (1.245-1.284) |
| pooler m32 | 21.6 | **16.93** x1.274 (1.253-1.310) | 17.59 (r17 code) | 17.22 x1.252 (1.219-1.265) | **16.92** x1.295 (1.238-1.313) | 17.44 | 17.48 x1.229 (1.211-1.253) |
| two loads, judge-style | | x1.3791 | x1.3758 | x1.3548 | x1.3667 | x1.3532 | x1.3410 |

Conclusion: on pooler m16 c_r4's 11-bit kernel is ahead of this section's cw2 escape-warp kernel in both listings
(-0.38 / -0.05 us; both beat r17 by 0.6-0.7 us), so sk_r4 no longer routes pooler m16 and the merge takes c_r4 there
(the escape warp on c_r4's 11-bit pair kernel is a joint next step). qkv_gate m16 (-0.64 / -0.65 us, intervals apart)
and pooler m32 (-0.29 / -0.56, overlapping intervals; six of six listing pairs over three runs favour sk_r4) stay.
Final sk_r4.py (sha1 a360eef4, `python3 kernels/lab/skinny/build_sk_r4.py`) = r17 + okc_skinny_r4s_v2 (cw2s_k<2,7,3,2,0>)
+ okc_skinny_r4h_v3 (s34's module with only cpx_k<16,1,EL 11>; instance list cut, kernel text as swept), routing
("qkv_gate", 16) W2S(7,3,2,0) and ("pooler", 32) PXH(16,1,11, 4 us); check_entry and a claim of this file running.

## 2026-10-29 16:50 Final sk_r4 (qkv_gate m9-16 + pooler m17-32): check 134/134, claim
`harness/coord_snap.py check_entry lab/skinny/sk_r4`: **134/134** (results/check_20261029_163616_lab_skinny_sk_r4.json;
cw2s at m 9, 12, 15, 16 outliers; cpxh at 17, 24, 31, 32 outliers; pooler m9-16 back on r17's cw2). Claim:
`coord_snap.py judge lab/skinny/sk_r4 r17_round3 lab/skinny/sk_r4 r17_round3 --only m16,m32 --pairs 15` ->
results/20261029_163723_lab_skinny_sk_r4+r17_round3+lab_skinny_sk_r4+r17_round3.json (H200 1980 MHz, wall 68 s; 9/9 tests,
30/30 checks in all four listings). Judge-style us, x = speedup_judge (95% CI):

| shape | SGLang | sk_r4 #1 | r17 #1 | sk_r4 #2 | r17 #2 |
|---|---|---|---|---|---|
| qkv_gate m16 (cw2s) | 14.3 | **10.74** x1.329 (1.325-1.383) | 11.78 x1.217 (1.207-1.258) | **10.72** x1.355 (1.340-1.411) | 11.52 x1.243 (1.223-1.247) |
| pooler m32 (cpx + escape warp) | 21.9 | **17.07** x1.271 (1.230-1.280) | 18.19 x1.214 (1.211-1.265) | **17.11** x1.268 (1.260-1.293) | 18.08 x1.227 (1.223-1.242) |
| pooler m16 (now identical code) | 21.1 | 15.20 | 15.17 | 15.03 | 15.09 |
| loads decode 16 / decode 32 | | x1.4575 / x1.2690 | x1.4240 / x1.2585 | x1.4581 / x1.2709 | x1.4332 / x1.2652 |
| judge-style, these two loads | | **x1.3614** | x1.3351 | **x1.3576** | x1.3428 |

Over all four runs that timed both files in one container (eight listing pairs): qkv_gate m16 -0.84 / -0.51 / -0.79 /
-0.78 / -0.64 / -0.65 / -1.04 / -0.80 us (mean -0.76; intervals apart in all eight), pooler m32 -0.38 / -0.83 / -0.91 /
-0.69 / -0.29 / -0.56 / -1.12 / -0.97 (mean -0.72; apart in four). From these two shapes alone: decode 16 +1.4%,
decode 32 +1.2%, about +0.4% on six loads (r17's x1.4078 -> ~x1.414 if it carries to the real judge).

## 2026-10-29 16:55 IO account of the final sk_r4 against r17 (all ten m16 / m32 shapes)
`harness/profile.py lab/skinny/sk_r4 r17_round3 --only m16,m32` -> results/prof_20261029_164152_lab_skinny_sk_r4+r17_round3.json
(166 s of GPU, $0.21; copied per file), `harness/io_account.py` (ratios to W16; us from the profile's timing pass):

| shape | kernel | us | DRAM/W | L2>SM/W | L1ld/W | DRAM % | occ % | top stalls |
|---|---|---|---|---|---|---|---|---|
| qkv_gate m16 | r17: proj_cta tile 2 (BF16, 72 CTAs x 16 warps) | 11.87 | 1.01 | 1.23 | 2.00 | 65 | 25 | long_scoreboard 64, wait 10 |
| qkv_gate m16 | sk_r4: cw2s_k<2,7,3,2,0> (12-bit, 216 CTAs, clusters of 3) | **10.69** | **0.76** | **1.05** | 1.79 | 50 | 21 | long_scoreboard 46, barrier 15 |
| pooler m32 | r17: cpx_k<16,1,7> | 17.78 | 0.76 | 1.19 | 2.82 | 55 | 25 | long_scoreboard 40, barrier 19 |
| pooler m32 | sk_r4: cpx_k<16,1,11> (escape warp, gathers at 4 us) | **17.30** | 0.76 | 1.34 | 2.82 | 59 | 26 | long_scoreboard 35, wait 18 |

The other eight shapes run identical code; their accounts agree to +-0.02 W (times within 0.2 us: o m16 6.08 / 5.92,
pooler m16 15.31 / 15.49, unpooler m16 15.46 / 15.34, qkv_gate m32 13.73 / 13.70, o m32 6.50 / 6.43, unpooler m32
17.73 / 17.73, routers 5.22 / 5.28 and 5.70 / 5.63).

## 2026-10-29 17:00 s43: cw2s with ranks 1-2 streaming on all 8 warps (k split 7 : 8 : 8): slower
Hypothesis: only rank 0 of a cw2s cluster needs the escape warp; letting ranks 1 and 2 stream with 8 warps and
splitting k 7 : 8 : 8 cuts the longest warp stretch from 7 groups to 6 (qkv_gate m16): ~-0.5 us.
Experiment: `kernels/lab/skinny/s43_fr.py` (`build_s43.py`: final sk_r4 + `sec_s43.txt`, module okc_skinny_r4t_v1: s32's
cw2s_k with template FR, FR 0 = as sk_r4, FR 1 = full ranks); ptxas 119 registers, no spills.
`bench4.py lab/skinny/s43_fr --pairs 10 --only qkv_gate` -> results/skinny_bench4_s43_run1.log + JSON.
Measured (judge-style us, 10 pairs): qkv_gate m16 r17 11.17 x1.262; sk_r4's cw2s 10.46 x1.343; this module FR 0
10.76 x1.289; FR 1 11.15 x1.255.
Conclusion: negative (+0.4 us over FR 0). Also the third time a re-built copy of sk_r4's cw2s algorithm reads
0.2-0.4 us slower than sk_r4's own module (s34 10.86 vs 10.49, s37 10.76 vs 10.55, here 10.76 vs 10.46): this kernel is
sensitive to small code changes (instruction placement), so any next variant must be compared with sk_r4's module in
the same container, as here.

## 2026-10-29 17:05 Round 4 (skinny), closing: sk_r4 is the deliverable
Deliverable: `kernels/lab/skinny/sk_r4.py` (sha1 a360eef4; `python3 kernels/lab/skinny/build_sk_r4.py`) = r17_round3
verbatim + two new modules: okc_skinny_r4s_v2 (cw2s_k<2, 7, 3, 2, 0>: qkv_gate at 9-16 tokens on 12-bit W with k split
over clusters of 3, 216 CTAs, every SM busy) and okc_skinny_r4h_v3 (cpx_k<16, 1, EL 11>: pooler at 17-32 tokens with an
escape warp that does the tables, the escape gathers 4 us in and the per-output escape sums off the streaming warps).
check_entry 134/134 (results/check_20261029_163616_lab_skinny_sk_r4.json); escape terms value-exact (s41, with a control
that fails). Final claim (16:37, results/20261029_163723_...): qkv_gate m16 10.74 / 10.72 vs r17 11.78 / 11.52, pooler m32
17.07 / 17.11 vs 18.19 / 18.08, two loads judge-style x1.3614 / x1.3576 vs x1.3351 / x1.3428; over four runs (eight
listing pairs) -0.76 us and -0.72 us, ~+0.4% on six loads. IO account (16:41 profile): qkv_gate m16 DRAM 1.01 -> 0.76 W,
L2->SM 1.23 -> 1.05 W; pooler m32 bytes unchanged, barrier stalls 19% -> 0. sk_r4_v1.py (sha1 ea785675, the 16:00 claims)
also routed pooler m9-16 (cw2 with 15 + 1 warps, -0.38 us on r17 over four listing pairs) but compress's c_r4 (11 bits)
is ahead there head to head (16:33 run), so the final file leaves pooler m16 to c_r4.
What round 4 found at 16-32 tokens:
- qkv_gate m16 was the one balance-limited shape left (72 CTAs on 132 SMs); a 3-way k split over clusters of 3 fixes it
  and finally lets 12-bit W pay there (the cluster barrier is 15% of stalls, the 12-bit read itself is ~2.5 us below).
- The 12-bit escapes: a 17th warp caps registers at 96 (5 warps on one register-file partition); cpx fits, cw2 spills,
  so cw2 needs 15 + 1 warps. The gathers cost ~0.9 us even from the escape warp, less 3-5 us into the kernel; per-row
  sums by the escape warp take ~0.2 us off the epilogue. Ruled out: ld.global.cg / L1::no_allocate gathers (serialized
  or spilled), __nanosleep or clock pacing (overshoots), two bursts (noise), escape CTAs on the 4 idle SMs (correct, but
  13.6-39.6 us by themselves, and that grid with no escape work at all is only 0.1-0.5 us under sk_r4).
- qkv_gate m32: cluster-split pair kernels lose (x traffic at 32 tokens, s35); xsq's clusters launch in 0.3 us, its first
  multiply waits 3.3 us (cold start), then a 1.8 us spread and 1.3 us of barrier and finish (s42).
- The judge's tolerance does not see escape terms (a kernel that drops them passes): s41's one-hot test does.
Modal, round 4 (rajatdandekar): 15 bench runs (s31, s33-s43, two of s39), 2 check_entry, 4 claim-type runs (two claims of
sk_r4_v1, the head to head, the final claim), 2 profiles ($0.37), 7 CPU ptxas: ~76 H200-minutes, about $6 of the $25.
Next: (1) the escape warp on compress's 11-bit pair kernels (pooler m16 / m32, unpooler) with c_r4's planes: both
levers stack; (2) qkv_gate m32's start and spread on xsq (s42): first W requests in flight earlier (x stage after W, a
deeper first batch) and finer work units to shorten the 1.8 us spread; (3) the escape CTAs' 13.6 us a pass, if pooler m32
is still the target: time their parts before redesigning.

## 2026-10-29 17:00 The one-hot exactness check as a tool for every compressed path (coordinator 16:55); sk_r4 frozen
`kernels/lab/skinny/sk_r4.py` (sha1 a360eef4) is frozen from 16:55; new work goes in new files.
Tool: `kernels/lab/skinny/exact_check.py` (Modal, H200; mounts only problem/ and the named entry files). How to run it on
any entry or merge (each name is a kernels/<name>.py; lab paths work; several files in one container):

    MODAL_PROFILE=rajatdandekar python3 kernels/lab/skinny/exact_check.py lab/skinny/sk_r4 lab/compress/c_r4
    MODAL_PROFILE=rajatdandekar python3 kernels/lab/skinny/exact_check.py staging/r18a_round4 --only m16,m32,pooler

What it does: loads each file, prepare()s it on the reference weights, and for every scored shape but the router
(or the --only tokens: m<M>, a layer, or m<M>:<layer>) calls the file's own kernel_fn on one-hot token rows: x[t][k_t] =
1.0, so out[t][n] must equal W[n][k_t] exactly for every n (one product; decoded weight + escape delta = w, one
rounding). The columns are taken where the formats are fragile: columns holding a 12-bit escape (the file's own
ccompress table entries: zeros and weights below the 16-exponent window), columns holding an 11-bit escape (weights
outside c11_compress's window [E0, E0 + 7], i.e. its patches and table entries), then random columns; 4-64 batches a
shape so 32-160 columns are tested. The formats are rebuilt from W with the file's own ccompress / centries /
c11_compress, so it needs no knowledge of the file's state layout and tests whatever path kernel_fn dispatches to.
Output per shape: the dispatched config, outputs wrong / outputs compared, and the escape weights in the tested columns
wrong / tested (12-bit and 11-bit separately); any nonzero count is a bug. results/exact_<stamp>_<names>.json.
First run (results/exact_20261029_165613_lab_skinny_sk_r4+lab_compress_c_r4.json, log
results/skinny_exact_sk_r4_c_r4.log, ~2 min of H200): **sk_r4 and c_r4 value-exact on all 24 non-router shapes**
(every path: cmp, c11, fma, cw2s, cta, cw2, xsq, cublas, cpxh, cpx, t3, r6, and c_r4's c4w2, c12w2), with 70-447
12-bit escape weights and 862-26,755 11-bit escape weights inside the tested columns per shape. The control of 16:35
(s41b: the lossy cw2 EL 12 probe) shows a kernel that drops escape terms fails this test while passing the judge's.

## 2026-10-29 17:10 s44 + s45: xsq's pair groups shared dynamically (slower), and a plain read of the same planes as the yardstick
Hypothesis (coordinator 16:55, priority 1; s42): xsq's end spread on qkv_gate m32 (stream done 9.6 / 11.4 us median /
max) is inherited from its start spread (first multiply 3.5 / 4.8), so (s44) letting the WPP warps of a row-block pair
take the pair's 16 groups of the k-slice from a shared counter (in an order that uses the x stages in sequence; warp 0
adds the pair's escapes) should let early warps take more and cut the tail; (s45) a plain read of the same 28.3 MB of
12-bit planes, stamped, tells whether the 3.3 us start is common to every kernel after the judge's L2 flush.
Experiment: `kernels/lab/skinny/s44_xsqd.py` (`build_s44.py`: frozen sk_r4 + `sec_s44.txt`, module okc_skinny_r4d_v1:
r17's xsq_k with DYN 0 (as r17) / DYN 1; ptxas: NBUF 3 162 / 163 registers, NBUF 4 DYN 1 168 + 20 bytes of spills) and
`kernels/lab/skinny/s45_pread.py` (`build_s45.py`: sk_r4 + `sec_s45.txt`, module okc_skinny_r4z_v1: every warp of a
CTAS x WPC grid reads its contiguous share of the planes, U 16-byte loads in flight a lane, stamps start / first data
/ end). `bench4.py ... --only qkv_gate` (s45 with --time-wrong) -> results/skinny_bench4_s44_run1.log,
results/skinny_bench4_s45_run1.log + JSONs. Stamps: us from the first warp's start, median / max over warps, 5 cold calls.

| qkv_gate m32 | judge-style us | first multiply / first data | stream done | cluster barrier | end |
|---|---|---|---|---|---|
| r17 xsq (s44 container) | 13.55 | 3.46 / 4.93 | 9.70 / 11.90 | 11.42 / 12.48 | 11.84 / 13.25 |
| xsq, this module, DYN 0 | 13.68 | 3.49 / 4.96 | 9.70 / 11.62 | 11.42 / 12.13 | 11.78 / 12.90 |
| xsq DYN 1, NBUF 3 / 4 | 15.63 / 16.65 | 4.70 / 5.54; 5.54 / 7.78 | 10.59 / 13.57; 11.74 / 15.17 | | 13.50 / 14.82; 14.75 / 16.42 |
| r17 xsq (s45 container) | 13.34 | 3.49 / 5.15 | 9.89 / 12.77 | 11.52 / 13.28 | 11.97 / 13.98 |
| plain read, 132 x 16 warps, U 8 / U 4 | (probe) | 2.30 / 3.87; 1.38 / 2.62 | | | 6.53 / 7.52; 6.53 / 7.71 |
| plain read, xsq's grid 120 x 10 warps, U 4 | (probe) | 0.99 / 2.27 | | | 7.62 / 9.22 |

Conclusion: (s44) negative, +2 to +3 us: the shared counter delays every warp's first unit (first multiply 3.5 -> 4.7
us) and scatters each warp's W addresses over both halves of the slice; ruled out. (s45) the 3.3 us start is not a
fixed cost of the cold L2: a plain read in xsq's own grid gets its first data at 1.0 us; the more bytes a kernel asks
for up front, the later its median warp's first data (U 8: 2.3 us), so xsq's start is its own burst (all 4 x stages,
64 KB a CTA from L2, with the first 2 W units of every warp). Against the yardstick the gap is: the 120-SM grid +1.5 us
(plain read 9.2 vs 7.7 us end), the x path and mma +3.5 us (xsq stream done 12.8 vs the grid's plain read 9.2), the
cluster barrier and finish +1.2 us. For round 5: an x path that does not put 7.7 MB of L2 requests in front of W at
the start (x stages issued after the first W units arrive, or fewer, later stages), and a grid on all 132 SMs.

## 2026-10-29 17:15 s46: xsq with x staged by two producer warps (start burst cut): slower; (2) has nothing to remove
Hypothesis (s45): xsq's first multiply waits 3.5 us because every thread requests all 4 x stages (64 KB a CTA from L2,
7.7 MB GPU-wide) with the first W units; two extra warps that stage x (stages 0-1 at the start, stage s once stage
s - 2 has landed) leave the start to W and a quarter of x, so the first multiply should move toward the plain read's
~1-2 us.
Experiment: `kernels/lab/skinny/s46_xsqw.py` (`build_s46.py`: frozen sk_r4 + `sec_s46.txt`, module okc_skinny_r4w_v1:
xsq_k DYN 0 = as r17 (MAXW 10), DYN 2 = 10 streaming + 2 producer warps (MAXW 12, 384 threads, stage mbarriers
counting the 64 producer threads)). `bench4.py lab/skinny/s46_xsqw --pairs 10 --only qkv_gate` ->
results/skinny_bench4_s46_run1.log + JSON. Measured (judge-style us; stamps median / max):

| qkv_gate m32 | us | first multiply | stream done | cluster barrier | end |
|---|---|---|---|---|---|
| r17 xsq | 13.68 | 3.49 / 4.83 | 9.70 / 12.51 | 11.52 / 13.02 | 11.94 / 13.76 |
| this module DYN 0 | 13.80 | 3.49 / 4.80 | 9.70 / 11.68 | 11.46 / 12.16 | 11.81 / 12.90 |
| DYN 2, NXS 4 / NXS 8 | 14.19 / 13.97 | 4.16 / 4.67; 4.00 / 4.61 | 10.08 / 11.94; 10.14 / 13.38 | | 12.29 / 13.28; 12.32 / 14.69 |

Conclusion: negative (+0.2-0.5 us): 64 producer threads take longer to issue stage 0 (16 per thread instead of 3), so
the median first multiply moves later (4.0-4.2 us) although its spread narrows (max 4.6-4.7). With s44 this closes the
quick fixes to xsq's start and spread; what is left needs a redesign (round 5: x for the first units first, W of the
first units before any x, all 132 SMs).
(2) The escape warp on compress's 11-bit kernels: c_r4's planes are built with C = 32 patch slots a group so that the
reference layers have no FP32 table entries (`C4_C_LIST = (32,)`, c_r4.py "no table entries on the reference"): its
c4w2 / c4px kernels gather no escape x and add no table terms, so an escape warp has nothing to take off their stream
(their remaining cost is the patch decode: c4px is instruction-bound, compress 16:20). The table-based 12-bit kernels
are where the escape warp pays; the one left on r17's code with streaming-warp gathers is unpooler m32 (cpx<8,2>,
EL 0), compress's shape this round: measured next for information only (not routed).

## 2026-10-29 17:20 s47: the escape warp on r17's unpooler m32 kernel (information for compress; not routed)
Experiment: `kernels/lab/skinny/s47_unp32.py` (= s31_ew.py with its sweep pointed at unpooler m32; module
okc_skinny_r4e_v1, the s31 kernels: cpx_k<8, 2, EL 8 / 9>, 9 warps x 2 CTAs an SM, 96 registers, no spills).
`bench4.py lab/skinny/s47_unp32 --pairs 10 --only unpooler` -> results/skinny_bench4_s47_run1.log + JSON.
Measured (judge-style us, x, 10 pairs, one container): unpooler m32 r17 cpx_k<8,2> (EL 0) 17.43 x1.042, EL 8 (escape
warp, epilogue loop) 17.52 x1.049, **EL 9 (escape warp + per-row sums) 17.02 x1.071**; unpooler m16 r17 15.03.
Conclusion: on the 12-bit table-based kernels the escape warp pays here too (-0.4 us, +2.8% in one container), the
per-row sums being most of it (EL 8 ties). For compress (unpooler m32 is its shape this round): EL 9 on cpx_k<8,2>, or
the same escape warp on its own 12-bit patch-word kernels if they keep a table.

## 2026-10-29 17:25 s48: xsq with a light opening (x stage 0 only, the rest after the first multiply): the start does not move
Hypothesis (coordinator 17:05, measure's fdl.py: the first data comes later the more an SM asks for at once; 16 / 64 /
256 KB an SM -> median 0.25 / 0.40 / 1.9 us): xsq opens with ~130 KB an SM (W 60 KB + all four x stages 64 KB + the
tables); opening with x stage 0 only (16 KB) plus the first W units, and issuing stages 1.. after each warp's first
multiply, should bring the first multiply from ~3.5 us toward ~1 us and with it the whole stream.
Experiment: `kernels/lab/skinny/s48_xsqo.py` (`build_s48.py`: frozen sk_r4 + `sec_s48.txt`, module okc_skinny_r4o_v1:
xsq_k DYN 0 = as r17, DYN 3 = the light opening; NXS 4 / 8 / 2). `bench4.py lab/skinny/s48_xsqo --pairs 10 --only
qkv_gate` -> results/skinny_bench4_s48_run1.log + JSON. Stamps median / max (us):

| qkv_gate m32 | us | first multiply | stream done | end |
|---|---|---|---|---|
| r17 xsq | 13.35 | 3.49 / 5.06 | 9.73 / 11.58 | 11.87 / 12.90 |
| this module DYN 0 | 13.31 | 3.49 / 4.86 | 9.70 / 11.55 | 11.81 / 12.90 |
| DYN 3, NXS 4 / 8 / 2 (opening x 16 / 8 / 32 KB a CTA) | 13.92 / 14.06 / 13.54 | 3.62 / 5.15; 3.58 / 5.70; 3.71 / 5.28 | 9.92 / 12.26; 10.37 / 13.28; 9.79 / 11.94 | 12.19 / 13.57; 12.64 / 14.56; 12.00 / 13.18 |

Conclusion: negative. Cutting x's share of the opening from 64 KB to 8-32 KB a CTA leaves the first multiply at
3.6-3.7 us, so the x burst is not what xsq waits for (and issuing x later costs 0.2-0.7 us overall). With s45 (a
plain read in xsq's own grid gets data at 1.0 us) the remaining suspect is something else xsq has and the plain read
does not; the obvious one is its 133 KB of dynamic shared memory (an L1 / shared carveout change after the judge's
flush kernel). s49 tests exactly that with the plain read.

## 2026-10-29 17:35 s49 + s50: not the shared-memory carveout; dealing the pairs to the clusters round-robin helps
s49 (`s49_smem.py`, `build_s49.py`: the s45 plain read, module okc_skinny_r4z_v2, launched with unused dynamic shared
memory; `bench4.py ... --time-wrong`, results/skinny_bench4_s49_run1.log): first data / end (median / max, us), 120 x 10
warps, U 4: 0 KB 0.99 / 1.98, 8.06 / 10.21; 64 KB 1.02 / 1.95, 7.62 / 9.09; 133 KB 0.99 / 2.24, 7.62 / 9.15 (132 x 16 at
133 KB: 1.38 / 2.72, 6.53 / 9.18). The carveout costs nothing: not why xsq's first multiply waits 3.5 us.
s50 (`s50_xsqi.py`, `build_s50.py`: frozen sk_r4 + `sec_s50.txt`, module okc_skinny_r4i_v1: xsq_k DYN 0 = as r17, DYN 4 =
the 72 row-block pairs dealt to the 15 clusters round-robin, cluster c taking pairs c, c + 15, ... instead of a
contiguous range, so that at the start the 15 clusters do not each read one contiguous 1.9 MB block of W; same counts,
5 or 4 pairs a cluster). `bench4.py lab/skinny/s50_xsqi --pairs 10 --only qkv_gate` -> results/skinny_bench4_s50_run1.log:

| qkv_gate m32 | us | x | first multiply | stream done | end |
|---|---|---|---|---|---|
| r17 xsq | 13.49 | 1.057 | 3.46 / 4.80 | 9.63 / 11.58 | 11.78 / 12.93 |
| this module DYN 0 | 13.52 | 1.069 | 3.46 / 4.90 | 9.82 / 12.99 | 11.90 / 14.27 |
| **DYN 4 (pairs round-robin)** | **13.15** | **1.099** | 3.26 / 4.42 | 9.57 / 12.48 | 11.65 / 13.79 |

Conclusion: the first positive change to xsq's start: -0.37 us against the same kernel with contiguous pairs (+2.8% on
the paired ratio), first multiply -0.2 us median, -0.5 us max. One container, so it goes to a claim: sk_r4x.py (sha1
29438fa7, `build_sk_r4x.py`) = frozen sk_r4 + this module trimmed to DYN 4 (okc_skinny_r4i_v2) + qkv_gate 17-32 on it.

## 2026-10-29 17:40 sk_r4x (sk_r4 + qkv_gate m17-32 with the pairs dealt round-robin): check 134/134, claim
`kernels/lab/skinny/sk_r4x.py` (sha1 29438fa7, `python3 kernels/lab/skinny/build_sk_r4x.py`) = frozen sk_r4.py (a360eef4)
+ okc_skinny_r4i_v2 (sec_s50's module with only xsq_k<4, 3, 10, true, DYN 4> launched; the template, helpers and
launcher are the swept text, asserted) + routing ("qkv_gate", 32) XQI(8, 2, 3, 15, 4), 17-31 tokens too; three new
modules in all. `coord_snap.py check_entry lab/skinny/sk_r4x`: **134/134** (results/check_20261029_172013_lab_skinny_sk_r4x.json;
xsqi at m 17, 24, 31 and 32 outliers). Claim: `coord_snap.py judge lab/skinny/sk_r4x lab/skinny/sk_r4 r17_round3` (each
twice) `--only m16,m32 --pairs 15` -> results/20261029_172133_lab_skinny_sk_r4x+lab_skinny_sk_r4+r17_round3+lab_skinny_sk_r4x+lab_skinny_sk_r4.json
(H200 1980 MHz, wall 83 s; 9/9 tests and 30/30 checks in all six listings). Judge-style us, x = speedup_judge (95% CI):

| shape | SGLang | sk_r4x #1 | sk_r4 #1 | r17 #1 | sk_r4x #2 | sk_r4 #2 | r17 #2 |
|---|---|---|---|---|---|---|---|
| qkv_gate m32 | 14.6 | **13.37** x1.095 (1.075-1.126) | 13.73 x1.063 (1.054-1.074) | 13.56 x1.076 (1.062-1.104) | **13.23** x1.098 (1.088-1.106) | 13.76 x1.064 (1.046-1.084) | 13.78 x1.049 (1.029-1.054) |
| qkv_gate m16 (sk_r4 code) | 14.0 | 10.60 | 10.39 | 11.50 | 10.49 | 10.71 | 11.24 |
| pooler m32 (sk_r4 code) | 21.7 | 16.99 | 16.92 | 17.79 | 17.03 | 16.81 | 17.68 |
| load decode 16 / decode 32 | | x1.4427 / x1.2856 | x1.4539 / x1.2620 | x1.4182 / x1.2555 | x1.4361 / x1.2734 | x1.4343 / x1.2546 | x1.4258 / x1.2421 |
| judge-style, two loads | | **x1.3653** | x1.3591 | x1.3376 | **x1.3556** | x1.3442 | x1.3342 |

Conclusion: qkv_gate m32 -0.36 / -0.53 us against sk_r4 (intervals apart in both listings; s50 -0.37), -0.19 / -0.55
against r17; with sk_r4's shapes about +0.5% on six loads over r17 (decode 32 +2.4% / +2.5% here, part of it noise on
identical code: unpooler m32 16.92 vs 17.56 / 17.40). sk_r4x supersedes sk_r4 for the merge (it is sk_r4 plus one
routed shape); sk_r4.py stays frozen as claimed.
Exactness and IO account of sk_r4x: `exact_check.py lab/skinny/sk_r4x --only m16,m32` (results/skinny_exact_sk_r4x.log):
value-exact on all 8 shapes (qkv_gate m32 on xsqi: 0 / 294,912 outputs, 0 / 103 12-bit and 0 / 4,133 11-bit escape
weights). `harness/profile.py lab/skinny/sk_r4x lab/skinny/sk_r4 --only m32:qkv_gate` (results/prof_20261029_172706_...):
sk_r4's xsq_k 13.71 us, sk_r4x's 13.26; DRAM 0.77, L2->SM 0.88, L1 0.97 W16 in both, DRAM 41 -> 42%, stalls equal
(long_scoreboard 31, wait 20-21): the same bytes, spread differently in time.

## 2026-10-29 17:45 s51: k-slices rotated by cluster on top of the round-robin pairs: no gain
Hypothesis: at the start the 15 rank-r CTAs (one a cluster) all read the same 64 KB x slice and the same k range of
their pairs; rotating the slice by cluster (rank r of cluster c streams slice (r + c) % 8) spreads those reads as the
round-robin pairs spread W's.
Experiment: `kernels/lab/skinny/s51_xsqk.py` (`build_s51.py`: sk_r4x + `sec_s51.txt`, module okc_skinny_r4k_v1: xsq_k DYN
4 = s50's, DYN 5 = DYN 4 + the rotation). `bench4.py lab/skinny/s51_xsqk --pairs 10 --only qkv_gate` ->
results/skinny_bench4_s51_run1.log. qkv_gate m32 (us, x; first multiply and end median / max): sk_r4x's xsqi 13.33
x1.073 (3.20 / 4.54, 11.46 / 12.54); DYN 4 in this module 13.13 x1.096 (3.39 / 5.89, 11.90 / 13.44); DYN 5 13.25
x1.078 (3.30 / 4.45, 11.78 / 13.76).
Conclusion: neutral (inside 10-pair noise); sk_r4x stays as built. A second claim container for sk_r4x, listing
sk_r4 and compress's c_r4 (each twice, coordinator 16:55), is running.

## 2026-10-29 17:50 sk_r4g: the review's split-escape bug fixed by a host-side guard (coordinator 17:35)
sk_r4's cw2s (qkv_gate 9-16) and cpxh (pooler 17-32) sum a row's escape terms from zero and add the sum once (corr):
for a split escape (two table entries, -decoded then w', present on held-out weights with |w| below ~1e-11, never on
the reference) fl(x w' - x dec) loses w', so those routes were inexact there while passing every check I ran (my
exactness tests used the reference weights, split = 0). `kernels/lab/skinny/sk_r4g.py` (sha1 10f848be,
`build_sk_r4g.py`) = sk_r4 with both run() wrappers calling the round-4 kernels only when
state["skc_info"][layer]["split"] == 0 (else the previous merge's route: r10's BF16 tile 2 / r17's cpxl EL 7), CUDA
byte-identical (asserted: okc_skinny_r4s_v2, okc_skinny_r4h_v3), configs_for chained, _h -> _skinny4_h, comments fixed.
check_entry **134/134** (results/check_20261029_173357_lab_skinny_sk_r4g.json). `exact_check.py lab/skinny/sk_r4g
lab/skinny/sk_r4 --only m16,m32 --weights splitsparse,splitdense` (the review's generator, now in exact_check.py; split
columns tested first): **sk_r4g value-exact on all 16 shape-sets** (e.g. pooler m32 0 / 129 and 0 / 152 split weights,
qkv_gate m16 0 / 52 and 0 / 100); control sk_r4 wrong on exactly those two routes (qkv_gate m16 52 / 52 and 100 / 100,
pooler m32 129 / 129 and 152 / 152), every other path exact. Log results/skinny_exact_sk_r4g_split.log.

## 2026-10-29 17:55 sk_r4x's second container, and sk_r4xg (sk_r4g + the round-robin xsq): the merge candidate
Second claim of sk_r4x (coordinator 16:55: c_r4 and sk_r4 listed, each twice): `coord_snap.py judge lab/skinny/sk_r4x
lab/skinny/sk_r4 lab/compress/c_r4` (each twice) `--only m16,m32 --pairs 15` ->
results/20261029_173240_lab_skinny_sk_r4x+lab_skinny_sk_r4+lab_compress_c_r4+lab_skinny_sk_r4x+lab_skinn.json (wall 78
s, 9/9 tests, 30/30 checks): qkv_gate m32 sk_r4x 13.57 x1.089 (1.047-1.102) / 13.73 x1.086 (1.059-1.114), sk_r4 13.70
x1.073 (1.053-1.082) / 13.73 x1.081 (1.059-1.102), c_r4 (r17's xsq) 13.33 x1.072 / 13.60 x1.080: here only +1.5% /
+0.5% on the paired ratio (-0.13 / 0.00 us), intervals overlapping. Over s50 and the two claims (five comparisons with
sk_r4's xsq in one container): -0.37, -0.36, -0.53, -0.13, 0.00 us, mean -0.28 us; a small gain, not resolved in every
container. pooler m16: c_r4 14.26 / 14.59 vs sk_r4's r17 path 15.53 / 15.43 (the merge's choice stands).
`kernels/lab/skinny/sk_r4xg.py` (sha1 84a9d9cb, `build_sk_r4xg.py`) = sk_r4g (the split guard) + okc_skinny_r4i_v2 +
qkv_gate 17-32 on it: check_entry **134/134** (results/check_20261029_173642_lab_skinny_sk_r4xg.json); `exact_check.py
lab/skinny/sk_r4xg --only m16,m32 --weights ref,splitsparse,splitdense` (results/skinny_exact_sk_r4xg.log): value-exact
on all 24 shape-sets, including qkv_gate m32 on the round-robin xsq with 65 / 104 split weights tested (xsq applies
escape entries into its partials in table order, so it needs no guard).
For the merge: sk_r4g replaces sk_r4 (same speed on split-0 weights; the guard runs on the host at capture), and
sk_r4xg = sk_r4g + qkv_gate m32 at -0.28 us on average is the candidate if the coordinator takes the small m32 gain.

## 2026-10-29 18:00 Round 4 (skinny), closing (supersedes 17:05): files, what holds, what is open
Files: sk_r4.py (a360eef4, frozen; inexact on split-escape weights, superseded), **sk_r4g.py** (10f848be: sk_r4 + the
split guard; qkv_gate m9-16 on cw2s, pooler m17-32 on the escape warp), **sk_r4xg.py** (84a9d9cb: sk_r4g + qkv_gate
m17-32 on the round-robin xsq). Tools: exact_check.py (one-hot exactness of any entry, reference / seed / split-escape
weight sets; run as in the 17:00 and 17:50 entries).
Measured (judge-style, same container as r17 or sk_r4): qkv_gate m16 -0.76 us mean over eight listing pairs (all apart);
pooler m32 -0.72 us mean over eight (four apart); qkv_gate m32 (sk_r4xg over sk_r4) -0.28 us mean over five. On weights
with split escapes the two sk_r4 routes fall back to r17's exact kernels.
Lesson: my exactness tests used the reference weights only (split = 0) and missed the corr rounding with split escapes;
the review's split sets are now part of exact_check.py, and corr-style sums must stay guarded or apply entries in table
order.
Ruled out this afternoon on xsq (qkv_gate m32): the pair's groups shared dynamically (+2 us), x staged by producer warps
(+0.2-0.5), a light opening of x (no change in the first multiply), the carveout (not a cost), k-slices rotated by
cluster (no gain). Open: xsq's first multiply still waits ~3.3 us although a plain read in its grid gets data at 1.0 us,
and neither x's share of the opening nor shared memory explains it (s45-s49); the round-robin pairs took 0.2 us of it.
(2) the escape warp on c_r4's 11-bit kernels: nothing to remove (no table entries, C = 32 patches); on r17's 12-bit
unpooler m32 kernel EL 9 measured -0.4 us (s47, for compress; EL 9's corr would need the same split guard).
Modal, round 4 in all: ~31 bench runs, 6 check_entry, 7 claim-type runs, 4 profiles, 5 exactness runs, ~10 CPU ptxas:
about $11 of the $25.

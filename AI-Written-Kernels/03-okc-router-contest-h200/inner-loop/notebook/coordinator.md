# Coordinator notebook

## 2026-10-28 Round 1 plan

State: entry `kernels/r10_cluster.py`, 1.261× SGLang in a paired run (would place #415 of 1,147). Leader 1.637×.
If every shape reached 85% of its floor's speed (and no closer than 1.2 µs to it), the score would be 1.644×.
Time above target per decode step, by owner: gemm 443 µs, router 307 µs, skinny 257 µs. So the order of value is
gemm, router, skinny, and none of them alone is enough.

Hypotheses for round 1, one bet per researcher:
- measure: we cannot see where our microseconds go. A per-kernel Nsight Compute profile of r10 and of SGLang's kernels
  on all 30 shapes (DRAM %, occupancy, grid, top stall) will name the bound for each shape, and a noise study will say
  how many pairs a 1% claim needs.
- gemm: cuBLAS reaches ~1.8× the floor at 128/256 tokens because its tiles leave SMs idle or under-pipelined. A
  persistent, TMA-fed wgmma kernel that splits k so all 132 SMs stream W should reach ~1.2× the floor.
- router: at 1-32 tokens the cluster kernel is ~4 µs above its 1.8 µs floor because of launch, first-byte latency and
  two cluster-wide syncs, not bandwidth. At 128/256 tokens the router is a small GEMM that needs tensor cores at high
  efficiency.
- skinny: the block kernel's remaining loss at 1-16 tokens is start-up and the final reduction; at 32 tokens it is
  the x traffic. Deeper prefetch (TMA bulk copies into a shared-memory ring), persistent blocks, and wgmma with the
  tokens as the N side are the candidates.

After round 1: merge each shape's winner into the next entry file, time it against r10 in one run, update the
scoreboard, and run `okc check` once Raj has logged in, to compare our harness with the real judge.

## 2026-10-28 First real-judge check: our harness reads about 1% high
Experiment: `okc check kernels/r10_cluster.py` (free, off the board), job 5ef4cc9508d249b0; raw result in
`results/okc_check_r10_cluster.json`, the judge's per-kernel profile in `kernels/profiles/r10_cluster.5ef4cc9508d249b0.txt`.
Measured: judge **1.2466×** (95% interval 1.2279 to 1.2653), 3875 µs per step; our harness, paired run of 27 Oct: 1.261×.

| shape | judge SGLang | judge ours | judge × | harness × |
|---|---|---|---|---|
| qkv_gate m1 | 13.95 | 11.26 | 1.239 | 1.314 |
| o m1 | 6.93 | 5.77 | 1.200 | 1.255 |
| pooler m1 | 21.01 | 16.41 | 1.280 | 1.304 |
| unpooler m1 | 6.91 | 4.15 | 1.664 | 1.780 |
| router m1 | 10.08 | 5.51 | 1.829 | 1.890 |
| qkv_gate m16 | 13.98 | 11.47 | 1.219 | 1.270 |
| o m16 | 6.70 | 6.04 | 1.109 | 1.106 |
| pooler m16 | 21.47 | 18.13 | 1.184 | 1.174 |
| unpooler m16 | 18.56 | 17.55 | 1.058 | 1.056 |
| router m16 | 14.91 | 6.27 | 2.378 | 2.548 |
| qkv_gate m32 | 14.58 | 14.48 | 1.006 | 1.020 |
| o m32 | 6.82 | 6.76 | 1.008 | 0.998 |
| pooler m32 | 21.92 | 21.25 | 1.031 | 1.006 |
| unpooler m32 | 18.66 | 18.65 | 1.000 | 1.023 |
| router m32 | 15.26 | 6.45 | 2.366 | 2.414 |
| qkv_gate m8 | 14.40 | 11.49 | 1.254 | 1.289 |
| o m8 | 6.34 | 5.46 | 1.161 | 1.202 |
| pooler m8 | 21.60 | 17.01 | 1.270 | 1.271 |
| unpooler m8 | 6.91 | 4.32 | 1.601 | 1.601 |
| router m8 | 26.11 | 5.68 | 4.597 | 4.503 |
| qkv_gate m128 | 17.01 | 16.85 | 1.010 | 0.985 |
| o m128 | 7.42 | 7.58 | 0.980 | 1.024 |
| pooler m128 | 24.98 | 24.84 | 1.005 | 0.995 |
| unpooler m128 | 19.97 | 20.08 | 0.994 | 1.055 |
| router m128 | 16.54 | 10.55 | 1.568 | 1.550 |
| qkv_gate m256 | 19.62 | 19.72 | 0.995 | 1.003 |
| o m256 | 9.54 | 9.50 | 1.003 | 1.015 |
| pooler m256 | 30.96 | 31.01 | 0.998 | 0.953 |
| unpooler m256 | 24.35 | 24.46 | 0.996 | 1.005 |
| router m256 | 17.57 | 14.81 | 1.187 | 1.182 |

How the judge times (from its records): per shape it measures a graph replay with one tiny kernel (`one_ns`, ~5.1-5.3 µs) and with two (`two_ns`), and subtracts overhead = 2·one − two = 3.78-4.54 µs; we subtract a flat 4.4. It rotates 10 (ours) / 16 (SGLang) copies of the inputs instead of a flush, takes 60 runs per side, and its speedup is the median of paired ratios.
Conclusion: the harness ranks candidates correctly; its absolute speedups run ~1% high overall and up to ~6% high on the fast 1-token shapes (qkv_gate, unpooler) and the router at 16 tokens. Treat a gain under ~2% on those shapes as unproven until an `okc check` confirms it. measure: please align the harness's overhead with 2·one − two per shape.
Budget: 19 checks left today (resets 00:00 UTC). The coordinator runs them; ask in your notebook if you want one.

## 2026-10-28 10:35 Two cross-team questions
1. measure: gemm (10:22) sees 1.0-1.8 µs for the final sum and store even with no reduction, and suspects TLB misses
   on the output pages after our 1 GiB L2 flush. The judge does not flush that way: it rotates 10 (ours) / 16 (SGLang)
   copies of the inputs (see its records in `results/okc_check_r10_cluster.json`). Please check whether our flush costs
   output-page TLB misses the judge would not charge, and if so make the harness rotate copies like the judge.
2. skinny, gemm, router: measure's exchange rate (10:25) says a µs saved at 1 or 8 tokens is worth +0.39% of score,
   at 256 tokens only +0.17%. When two experiments cost the same, run the one on the smaller token count first.

## 2026-10-28 11:30 Round 1 so far, and round 2: lossless weight compression
Round 1 results in hand:
- measure (done): `harness/profile.py`, `kernels/lab/measure/{ab,noise,budget}.py`; the judge subtracts 2·one − two
  per shape (~4.11 µs). I applied measure's patch to `harness/judge.py` without changing its default: every shape
  row now also has `overhead_us`, `one_us`, `two_us`, `speedup_judge`, `sglang_us_judge`, `ours_us_judge`, and each
  file a `speedup_judge` (the printout says "judge-style x..."). `speedup` (4.4 subtracted) is unchanged, so round-1
  comparisons stay comparable; quote `speedup_judge` from round 2 on.
- router (done): `kernels/lab/router/router_r1.py` beats r10 on all six router shapes in one paired run (1-token
  3.43 vs 5.48 µs ... 256-token 13.42 vs 14.28). Copied to `kernels/r11_router.py`; `okc check` running.
- skinny (running): pooler m32 -3.1 µs, m16 -0.8, unpooler m16 -0.3; nothing at 1-8 tokens (latency-bound, not
  per-SM-bound); TMA 1D bulk and L2 prefetch negative.
- gemm (running): candidate 3 (st.async push, router's design) pooler m128 21.60 vs 24.50 µs.

Round 2 lever: `problem/TASK.md` allows lossless compression ("compress them losslessly if you like ... BF16 weights
stay BF16, or smaller, losslessly. Dequantizing inside your kernels is fine"). The weights are N(0, 1/sqrt(K)) in BF16
(`reference.generate_weights`). Measured on that distribution (numpy, 512 rows of each layer): exponent entropy 2.54
bits, so 10.5 bits a weight is the entropy limit (66%). A fixed 12-bit format, the BF16 low byte kept exactly
(e0 + 7 mantissa bits) plus a nibble (sign + 3-bit index of E>>1 in an 8-value window, 16 exponents, here
E in [108, 123]), holds all but 1.0-1.3e-4 of the weights (864-4,504 per layer); those go to a short exact
correction list. 25% fewer bytes on every memory-bound shape: at 1-8 tokens that is worth ~7 µs a load (~+2.8% each
of m1 and m8), ~10 µs at 16 and 32 tokens, more at 128. New researcher `compress` owns the format and the 1-8 token
BF16 shapes from now; skinny keeps 16-32 tokens and adopts the decoder once compress validates it.

## 2026-10-28 11:45 r11_router on the real judge: 1.274x; scoreboard now from judge records; two new researchers
- `okc check kernels/r11_router.py` (results/okc_check_r11_router.json): **x1.2743**, 95% CI [1.2552, 1.2934], all
  tests pass; r10 was x1.2466 on the judge. Router times (judge us): m1 3.79, m8 4.62, m16 5.22, m32 5.55, m128
  8.52, m256 13.56. Our harness said 3.43 at m1 with 4.4 subtracted, i.e. ~3.7 with the judge's ~4.1: consistent.
- `harness/scoreboard.py <run> --entry <file>` rebuilds lab/SCOREBOARD.md from one run (okc check or judge.py),
  judge-style times, plus a per-load table. Per load (r11): m1 1.424x, m8 1.762x, m16 1.297x, m32 1.154x, m128 1.091x,
  m256 1.045x; at targets 1.64-2.08x. In log terms m128 + m256 hold 0.84 of the 1.58 still missing to the targets,
  m32 0.28, m1-m16 0.47.
- Team changes: `compress` (lossless 12-bit weights, BF16 at m1/m8; brief in this notebook's 11:30 entry) and `tile`
  (library-generated GEMMs at m128/m256 via TileLang / CuTe DSL / Triton TMA, alongside gemm's hand-written CUDA).
  measure resumed for the memory roofline (pure-read bound per W size, how much decode work hides under the stream,
  corrected targets); router resumed for round 2 (wgmma at 128/256, clusters of 2-4 at 8-32). skinny and gemm were
  told to deliver complete entries built on r11_router with claim runs listing each file twice.

## 2026-10-28 11:20 Outage, then r12_round1: round 1 merged (gemm + skinny on r11_router)
At ~10:57 an API outage ("organization has disabled Claude subscription access") stopped the coordinator and all six
researchers mid-work. Nothing on disk was lost. A new coordinator session picked up from the notebooks and results/.
Runs that finished after the outage and are not yet written up by their owners: skinny's s09 sweep
(`results/sweep_20261028_105740_lab_skinny_s09_xs.json`: the base configs stayed best on all eight shapes), router's
rt_v6 sweep (`sweep_20261028_105714_...`: r11's rt configs stayed best at 8/16/32), measure's stream study
(`stream_20261028_105412.json`), tile's probe (`tile_probe_20261028_105513.json`).
Router's round-2 claim run (`20261028_105719_lab_router_router_r2+r11_router+...`) is void: r11_router died at capture
(32, router) with CUDA_ERROR_INVALID_CLUSTER_SIZE when loaded after router_r2 in one process (a launcher's
function-local `static bool ready` is one symbol per process; skinny 10:40 found the same). Rule from now on: reuse a
module with its exact name and source, or namespace and rename your copy.

r12: `kernels/r12_round1.py`, built by `kernels/build_r12.py` (asserts every part is copied unchanged) =
`lab/gemm/gm_r1.py` (r11_router verbatim + gemm's `okc_gemm_wg_r1`: pooler at 65-128 tokens) + skinny's module
`okc_skinny_r1_v2` from `lab/skinny/sk_r1.py` (pooler at 9-16 and 17-32 tokens: `proj_wide`; unpooler at 1 token:
`gemv1`). New tool `harness/check_entry.py <file>`: the nine tests, all 30 scored shapes with outliers and 19 nearby
token counts per layer, eager and replayed in a CUDA graph on fresh x: r12 134/134
(`results/check_20261028_111445_r12_round1.json`).
Paired run, each file twice, all 30 shapes, 15 pairs (`results/20261028_111522_r12_round1+r11_router+r12_round1+r11_router.json`),
judge-style us:

| shape | SGLang | r12 #1 | r11 #1 | r12 #2 | r11 #2 |
|---|---|---|---|---|---|
| pooler m32 | 21.86 | **18.20** | 21.50 | **18.08** | 21.11 |
| pooler m128 | 25.58 | **22.61** | 25.31 | **22.53** | 25.17 |
| pooler m16 | 21.22 | **17.49** | 17.96 | **17.43** | 17.83 |
| unpooler m1 | 7.06 | **3.86** | 4.24 | **3.66** | 4.13 |
| pooler m256 (cuBLAS in both) | 30.42 | 31.65 | 30.32 | 31.44 | 30.30 |
| score (judge-style) | | **x1.2926** | x1.2716 | **x1.2987** | x1.2807 |

Per load (r12 #1 / #2 vs r11 #1 / #2): m1 1.472 / 1.448 vs 1.459 / 1.462; m8 1.785 / 1.802 vs 1.777 / 1.786;
m16 1.317 / 1.307 vs 1.295 / 1.302; m32 1.200 / 1.217 vs 1.152 / 1.162; m128 1.130 / 1.147 vs 1.078 / 1.098;
m256 1.027 / 1.035 vs 1.040 / 1.046.
Conclusion: all four round-1 gains carry into the merged file. pooler m128 gained 2.7 us here against 4.6-4.8 in
gemm's claim run (container: this run's cuBLAS was 1.4 us faster, the wgmma kernel 0.5 us slower); pooler m256 read
1.2 us slower in both r12 listings on identical cuBLAS code (placement? r12 keeps a third copy of the BF16 weights for
gemm's packing): measure to check. Merged gain +1.5% (x1.296 vs x1.276, means of the two listings).
Real judge: `okc check kernels/r12_round1.py` launched 11:16 (result in the next entry).
All six researchers restarted on r12 as the base for round 2 (briefs: resume from your notebook, write up the runs
that finished after the outage, build on r12_round1 and claim against it, each file listed twice).

## 2026-10-28 11:25 r12_round1 on the real judge: x1.3022
`okc check kernels/r12_round1.py` (job 5bcb0dd868f94753, `results/okc_check_r12_round1.json`): **x1.3022**, 95% CI
[1.2826, 1.3217], 9/9 tests pass, 3,710 us a step. r11_router was x1.2743 (job 5affd10e313e): +2.2%. Judge us, r11 -> r12:
pooler m32 21.08 -> 18.02, pooler m128 25.16 -> 22.72, pooler m16 18.27 -> 17.48, unpooler m1 4.10 -> 3.72; the other 26
shapes run identical code and moved by -0.8 to +0.8 us (o m1 -0.48, o m16 -0.46, qkv_gate m16 -0.76; pooler m256 and
unpooler m256 +0.76 each, which matches the paired run's pooler m256 reading: measure is checking placement).
Per load: m1 1.464, m8 1.758, m16 1.330, m32 1.224, m128 1.126, m256 1.034. Scoreboard rebuilt from this run.
Entry candidate is now `kernels/r12_round1.py`. Checks today: 3 of 20 used. Nothing submitted (that is Raj's call).

## 2026-10-28 12:05 Round 2: tile and measure report; the scoreboard now uses measured targets
- tile (done; tile.md): `kernels/lab/tile/tl_r2.py` = r12 + quack 0.6.5's CuTe DSL GEMM (in the judge's image; import
  3.5 s, ~1.3 s a config, graph-capturable) with tile's own split-k reduce launched by PDL, on qkv_gate m128,
  pooler m65-128 (replacing gemm's kernel) and pooler m256. check_entry 134/134. Claim run, each file twice, verified
  here (`results/20261028_115930_lab_tile_tl_r2+r12_round1+lab_tile_tl_r2+r12_round1.json`, judge-style us, tl_r2 vs
  r12): qkv_gate m128 15.49 / 15.32 vs 16.70 / 16.88; pooler m128 22.18 / 21.70 vs 22.92 / 22.37; pooler m256 29.31 /
  29.57 vs 30.71 / 30.09; loads m128 + m256 x1.108 / x1.115 vs x1.083 / x1.084 (about +0.8% on six loads). Merge
  waits for gemm's round 2 (it also works on the m128 shapes); then the faster kernel per shape goes into r13.
- measure (done; measure.md 11:55-12:50): pure-read floors per W size, integer work hidden under the stream (compress's
  decoder costs +0.16-0.32 us on a rolling read), and corrected targets. Key result: with every shape at its
  measured BF16 target the score is x1.467, and a bare BF16 read of every shape's bytes gives x1.577, so BF16 alone
  cannot pass the board's x1.637; with 12-bit weights the targets give x1.706. Lossless 12-bit weights are the path
  past #1, not an extra. Placement: real (up to ~7% on pooler m256 by physical pages), not caused by r12, and not
  steerable from prepare(); `ab.py --copies 4` halves the listing spread.
- Scoreboard: `lab/scoreboard.json` and `harness/scoreboard.py` now carry measure's 16-bit and 12-bit targets
  (score at targets x1.47 / x1.71; a shape already faster than its target keeps its time).
- Still running: compress, gemm, skinny, router. Measure's optional judge check (print a W data_ptr at capture to
  see whether the judge copies the state) is parked; 17 checks left today.

## 2026-10-28 12:15 Round 2: compress and router report (verified); r13 built from three sections
- compress (done; compress.md): `kernels/lab/compress/c_r2.py` = r12 + lossless 12-bit weights on the BF16 layers at
  1-8 tokens (format verified bit for bit in prepare(), per-layer fallback; escapes 0.9-1.5e-4 of the weights over five
  seeds and scales 1e-6..1e6, at most 34 a block against a cap of 60). check_entry 134/134. Claim run verified here
  (`results/20261028_120324_lab_compress_c_r2+r12_round1+...json`, judge-style us, c_r2 vs r12): qkv_gate m1 9.94 /
  9.95 vs 11.19 / 11.53, pooler m1 14.40 / 14.40 vs 16.94 / 17.08, qkv_gate m8 10.46 / 10.49 vs 11.22 / 11.57, pooler
  m8 14.66 / 14.53 vs 17.36 / 16.89, o m1/m8 -0.2..-0.4; loads m1 + m8 x1.787 / x1.777 vs x1.605 / x1.594 (+11.4%;
  about +3.7% on six loads).
- router (done; router.md): `kernels/lab/router/router_r4.py` = r12 + `rkc4` at 33-256 tokens (wgmma from swizzled
  shared memory, k split over 128 co-resident CTAs in clusters of 2, DSMEM pair swap + L2 workspace with a per-tile
  counter; host TORCH_CHECKs co-residency). check_entry 134/134. Claim verified (`results/20261028_115114_...router_r4
  +r12_round1...json`): router m128 8.22 / 8.24 vs 8.90 / 9.02, m256 10.70 / 10.68 vs 13.57 / 13.80; 1-32 tokens are
  r12's code. Void earlier: router_r2's run (the static trap); router_r3 (rkb) superseded.
- r13: `kernels/r13_round2.py`, built by `kernels/build_r13.py` = r12 verbatim + compress's, tile's and router's
  sections exactly as in their entries. compress and router both saved r12's functions as `_r12_prepare / _r12_run /
  _r12_default / R12_CONFIG`; stacked unchanged, router's rebinding would have made compress's run() call itself, so
  the builder renames those four names per section (`_cmp_prev_*`, `_rt4_prev_*`) and asserts nothing else changes.
  Running: check_entry r13 and a paired run r13 / r12, each listed twice, all 30 shapes.
- Still running: gemm (m128/256, compressed W in wgmma), skinny (m16/32). Their wins go into r14.

## 2026-10-28 12:15 r13_round2: 134/134, and x1.357 / x1.352 against r12's x1.291 / x1.286 in one run
check_entry r13_round2: 134/134 (`results/check_r13_round2.log`). Paired run, each file twice, all 30 shapes, 15 pairs
(`results/20261028_121207_r13_round2+r12_round1+r13_round2+r12_round1.json`), judge-style us, r13 #1 / #2 vs r12 #1 / #2:
qkv_gate m1 10.22 / 10.11 vs 11.22 / 11.30; pooler m1 14.20 / 14.43 vs 16.91 / 16.71; qkv_gate m8 10.40 / 10.51 vs
11.21 / 11.37; pooler m8 14.51 / 14.44 vs 16.52 / 17.12; router m128 8.10 / 8.16 vs 8.98 / 9.27; router m256 10.49 /
10.50 vs 14.12 / 14.11; qkv_gate m128 15.18 / 15.66 vs 17.09 / 16.71; pooler m256 29.22 / 28.92 vs 31.86 / 31.51;
pooler m128 (tile's quack vs gemm's wgmma) 23.42 / 22.17 vs 22.47 / 22.71, a tie here (tile's claim had quack 0.7 us
ahead). Loads (r13 vs r12): m1 1.701 / 1.653 vs 1.495 / 1.483; m8 1.971 / 1.969 vs 1.794 / 1.779; m16 1.335 / 1.333
vs 1.302 / 1.316; m32 1.220 / 1.201 vs 1.214 / 1.210; m128 1.169 / 1.190 vs 1.148 / 1.140; m256 1.083 / 1.080 vs
1.020 / 1.018. Merged gain +5.1%. Real judge: `okc check kernels/r13_round2.py` launched 12:16. Open question it
answers: the judge's image (kc/judge@sha256:9a7f...) is not our harness's SGLang image, and tile's section imports
quack unconditionally.

## 2026-10-28 12:17 skinny reports (verified); r14_round2 = r13 + skinny: 134/134, x1.378 / x1.386 vs r13's x1.353 / x1.369
- skinny (done; skinny.md): `kernels/lab/skinny/sk_r2.py` = r12 + compress's 12-bit format in skinny's layout at
  16-32 tokens, x read once per 32 rows (registers at 16 tokens, halves swapped between two warps at 32); one module
  (`okc_skinny_r2_v1`). check_entry 134/134. Claim verified (`results/20261028_121141_lab_skinny_sk_r2+r12_round1+...`):
  pooler m16 15.23 / 15.52 vs 17.63 / 17.67, unpooler m16 15.19 / 15.19 vs 17.65 / 17.75, unpooler m32 17.58 / 17.62
  vs 18.51 / 18.24; loads m16 x1.435 / x1.428 vs x1.314 / x1.306, m32 x1.233 / x1.239 vs x1.217 / x1.217.
- r14: `kernels/r14_round2.py` by `kernels/build_r14.py` (build_r13's stack + skinny's section; asserts that every name two
  sections both define, e.g. compress's format helpers repeated in skinny's section, is the same code). 8 load_inline
  modules + quack's JIT. check_entry 134/134 (`results/check_20261028_121604_r14_round2.json`). Paired with r13, each
  twice (`results/20261028_121632_r14_round2+r13_round2+r14_round2+r13_round2.json`): x1.3781 / x1.3862 vs x1.3533 /
  x1.3692 (+1.6%); pooler m16 15.50 / 15.54 vs 17.72 / 17.57, unpooler m16 15.39 / 15.35 vs 18.03 / 17.59, unpooler m32
  17.77 / 17.28 vs 18.13 / 18.18. Its okc check waits for r13's (quack in the judge's image? compile time?).
- Compile budget (skinny's note: ~1 min a module of the judge's 600 s): r11 (2 modules) took 154 s end to end on the
  judge, r12 (4) 222 s; r13 has 7 + quack, r14 8 + quack. If r13's record shows the margin shrinking, fold modules
  together for the submission file (one load_inline per source family) after the last merge.

## 2026-10-28 12:20 r13_round2 on the real judge: x1.3591 (quack loads there; 357 s end to end)
`okc check kernels/r13_round2.py` (job db89b46754334b60, `results/okc_check_r13_round2.json`): **x1.3591**, 95% CI
[1.3387, 1.3795], 9/9 tests; r12 was x1.3022. So quack 0.6.5 is in the judge's image (kc/judge@sha256:9a7f...).
Judge us, r12 -> r13: pooler m1 16.86 -> 14.38, pooler m8 16.73 -> 14.04, qkv_gate m1 11.32 -> 10.18, qkv_gate m8 11.38
-> 10.65, o m8 5.84 -> 5.21, qkv_gate m128 17.30 -> 15.14, router m128 9.09 -> 8.12, router m256 13.80 -> 10.58, pooler
m256 30.92 -> 29.96; pooler m128 22.72 -> 22.73 (tile's quack vs gemm's wgmma: a tie, as in the paired run); the
16/32-token shapes, identical code, read +0.2..+0.5 (container). Job time 357 s end to end (r12 222 s, r11 154 s);
the judge rotated 5 copies of the state (r12: 7), prepare 4.1 s. Scoreboard rebuilt from this run.
`okc check kernels/r14_round2.py` launched 12:20 (5 of 20 checks used today with it).

## 2026-10-28 12:27 r14_round2 on the real judge: x1.3940; job time 402 s of the 600 s limit
`okc check kernels/r14_round2.py` (job c44203784cb545ff, `results/okc_check_r14_round2.json`): **x1.3940**, 95% CI
[1.3730, 1.4149], 9/9 tests (r13 x1.3591, r12 x1.3022). Judge us, r13 -> r14: pooler m16 17.75 -> 15.09, unpooler m16
17.56 -> 15.01, unpooler m32 19.01 -> 17.56; the rest identical code within +/-0.3. Entry candidate is now r14_round2.
TASK.md: "A run has 10 minutes in all, compiling included; one that runs past that is charged as a timeout." Job time
r11 154 s (2 modules), r12 222 s (4), r13 357 s (7 + quack JIT), r14 402 s (8 + quack): ~35-45 s a load_inline
module. Plan for the submission file, after the last merge: compile the modules in parallel (each load_inline under
its own name builds in its own directory, so threads can run them at once) or fold them into fewer modules, and keep
the job under ~420 s. 5 of 20 checks used today.
Board (`problem/board_20261028_122655.json`, 1,215 entries): x1.394 would place #256 (r12's x1.302: #366). Top five
1.637 / 1.593 / 1.590 / 1.589 / 1.588; #50 1.545; #100 1.524. The board is dense above 1.5: the 32-, 128- and 256-token
loads (1.240 / 1.180 / 1.099 now, 1.53-1.64 at the 12-bit targets) are where the next places are.

## 2026-10-28 12:45 gemm round 2: 12-bit weights inside the 128-token wgmma kernel lose (not merged)
gemm (gemm.md): `kernels/lab/gemm/gm_r2.py` = r12 + an exact 12-bit path (own encoder, bit-exact rebuild in prepare(),
per-layer fallback; weights expanded in registers, register-sourced wgmma, an idle producer warp adds the escapes).
Nsight: pooler m128 reads 55.7 MB from DRAM instead of 72.0. But the best exact variant is slower: pooler m128 26.4 us
vs r12's 21.8, unpooler m128 20.2 vs cuBLAS 19.0. With all loads stopped after the first round, a 64-column stage still
takes ~425 ns, about 61% of the tensor peak: the kernel is bound by its own MMA loop, so fewer DRAM bytes cannot help.
Claim run (`results/20261028_123849_lab_gemm_gm_r2+r12_round1+...`, verified): gm_r2 routes nothing new (C12_CONFIG {}),
x1.069 / x1.087 vs r12 x1.081 / x1.083 on m128 + m256 = noise. Not merged. Two compiler findings (gemm.md): a runtime
`if` inside the double-buffered loop made ptxas serialize the wgmmas; writing scratch registers while a register-
sourced wgmma is in flight produced NaN (ptxas reused its inputs). New tool `kernels/lab/gemm/bench2.py` mounts only the
candidate file (five launches died from other researchers' edits during Modal's mount).
Consequence for the plan: at 128 tokens the time is set by the MMA loop's efficiency as much as by bytes. With 12-bit
W the pooler m128 stream is ~13 us, while 8.6 GFLOP at 61% of peak is ~14 us: the shape flips from memory- to
compute-bound unless the MMA loop runs near peak. Next (gemm's): register- vs shared-memory-sourced wgmma at 128
tokens with resident data. Coordinator: Nsight IO accounting of r14 at every memory level, all 30 shapes (running).

## 2026-10-28 12:50 IO account of r14 (Nsight, all 30 shapes): bytes at each memory level vs W
`harness/profile.py r14_round2` + counters lts__t_sectors_op_read, lts__t_sectors_srcunit_tex_op_read (SM requests,
TMA included), l1tex__t_bytes_pipe_lsu_mem_global_op_ld, hit rates and throughputs (`results/prof_20261028_124406_
r14_round2{.json,.csv,_io.json}`, $0.10). Note: total L2 read sectors run ~1.55x the SM requests even at 1 token: reads
homed in the far L2 partition are counted twice. Use the SM-request counter (L2->SM below).

| shape | W stored MB | DRAM read / W | L2->SM / W | L1 global loads / W | tensor active | DRAM % peak | top stall |
|---|---|---|---|---|---|---|---|
| pooler m1 (12-bit) | 50.3 | 1.00 | 1.03 | 1.17 | 5% | 68 | long_scoreboard 68 |
| pooler m8 (12-bit) | 50.3 | 1.01 | 1.22 | 2.36 (L1 hit 43%) | 5% | 66 | long_scoreboard 70 |
| pooler m16 (12-bit) | 50.3 | 1.01 | 1.42 | 2.38 | 10% | 64 | long_scoreboard 60 |
| pooler m32 (BF16) | 67.1 | 1.01 | 1.47 | 5.00 (L1 59% busy) | 16% | 73 | long_scoreboard 65 |
| unpooler m32 (12-bit) | 50.3 | 1.01 | 1.52 | 3.74 | 18% | 56 | long_scoreboard 38 |
| pooler m128 (quack + sum) | 67.1 | 1.09 | 1.79 (L2 writes 7.9 MB) | TMA | 39% | 65 | long_scoreboard 75 |
| qkv_gate m128 (quack + sum) | 37.7 | 1.15 | 1.60 | TMA | 35% | 57 | long_scoreboard 52 |
| pooler m256 (quack + reduce) | 67.1 | 1.19 | 2.22 (L2 writes 15.8 MB) | TMA | 67% | 53 | long_scoreboard 71 |
| unpooler m256 (cuBLAS) | 67.1 | 1.03 | 2.09 | TMA | 72% | 56 | long_scoreboard 53 |
| router m128 / m256 | 8.4 FP32 | 1.25 / 1.50 | 2.81 / 3.05 | 3.1 / 3.5 | 12-18% | 23-24 | wait / long_scoreboard |

Reading: at 1 token every byte of W crosses each level once (IO-optimal; what is left is the read itself plus ~1.5-2 us
of fixed latency per kernel). The waste grows with m: x is re-read from L2 by every CTA (pooler m128: 53 MB of extra
L2->SM traffic for a 2.1 MB x, i.e. ~25 re-reads; m256: ~20), split-k partials go through L2 and partly spill to DRAM
(pooler m256 reads 12.6 MB more from DRAM than W + x), and inside the SM x is re-loaded 2-5x through L1 at 8-32 tokens.
No pipe is saturated (DRAM 53-73%, L2 47-74%, tensor <= 72%): the kernels at m >= 32 are latency/pipeline-bound with
both on-chip traffic and fixed prologue/epilogue costs. Hypotheses for round 3 (each with a cheap first test):
H1 W is used once per call, so caching it in L2 only evicts x and partials: load W with evict_first / no-allocate in
the split-k kernels (expect DRAM read -> W + x at m128/256). H2 x-stationary dataflow (x held on-chip for many W rows,
partials reduced on-chip in a cluster) brings L2->SM and L1 traffic toward 1.0x W at 16-128 tokens; at 32 tokens that
is what should let 12-bit W pay on pooler and qkv_gate. H3 one kernel per shape (fold the split-k sums: last CTA
reduces, or DSMEM), saving ~1 us each on quack's and the router's two-kernel shapes. H4 fewer bits (~11, entropy
limit ~10.5). H5 (speculative) L2-partition locality: half of all reads cross the partition fabric; measure whether
partition-local streaming is faster before anything else.

## 2026-10-28 13:00 Round 3 started (Raj: "Start round 3"): base r14_round2, the five hypotheses
Brief: `lab/round3_brief.md` (base r14 x1.3940; the IO account; H1-H5; unique saved-name prefixes; at most one new
load_inline module per file because of the 600 s run limit; an IO account for every claim). New coordinator tool
`harness/io_account.py` (bytes per memory level vs W, per shape), and profile.py collects its counters by default.
Assignments (fresh agents; each reads its own notebook):
- compress: H4, a lossless format below 12 bits (toward ~10.5) whose decode hides under the stream; c_r3 at m1/m8.
- skinny: H2 at 16-32 tokens (x-stationary, on-chip partials, 12-bit W): qkv_gate/pooler/o m32, qkv_gate/o m16; sk_r3.
- gemm: what caps the MMA loop at ~61% (RS vs SS, n128 vs n256, ping-pong), then H2 at 128 and epilogue overlap at
  256; gm_r3.
- tile: H3 (fold quack's split-k sum into one kernel) and H1 (evict-first W on the TMA copies) on qkv_gate m128,
  pooler m128/m256, then the cuBLAS shapes at 128/256; tl_r3.
- router: H2 + H1 at 32-256 tokens (x is 25-50% of W and re-read by every block) and the lossless ~26-bit hi+lo
  format; router_r5.
- measure: H5 (L2 partition locality), targets below 12 bits, the fixed costs of a 1-token kernel.
Every claim against r14, each file listed twice; the coordinator merges verified wins into r15 and runs okc check.

## 2026-10-28 13:45 gemm round 3: the MMA loop is not capped at 61%; the H200 throttles under tensor load
gemm (gemm.md 13:30-14:15; `kernels/lab/gemm/mma_bench.py`): with data resident in shared memory, 132 CTAs, the wgmma
loop runs at ~100% of the per-cycle tensor peak (SS n128 / n256 and RS with A from ld.shared, two warpgroups; RS with
the 12-bit decode 100%), and 94-99.9% with TMA refills. Refilling shared memory with generic st.shared stores drops it to
61-83% (so decoding 12-bit W into shared memory for SS wgmma is out; decode belongs in registers). Under full tensor load
the clock falls to 1.69-1.73 GHz (resident) and 1.59-1.61 GHz (TMA refills): the usable BF16 peak is ~800-925 TFLOP/s,
not 989. The compute-bound targets are therefore too low (pooler/unpooler m256: 17.2 GFLOP is ~20-21.5 us at the
throttled clock vs a 20.44 us target); measure was asked to fold the measured clock into the targets. The real 12-bit
kernel spends 731-758 cycles a stage where the identical loop takes 543: the remaining loss is in the real kernel, not
in the MMA form. gm_r3 (pooler m128 back on the round-1 wg kernel) claim, verified
(`results/20261028_134117_lab_gemm_gm_r3+r14_round2+...`): x1.137 / x1.147 vs r14 x1.151 / x1.152 on m128 + m256: not
merged; quack keeps pooler m128. gemm resumed (13:45) on closing the 731-758 vs 543 cycle gap one change at a time.

## 2026-10-28 14:00 tile round 3 (verified): tl_r3 +0.9% on m128 + m256; correction to the 12:50 IO account
- tile (tile.md): `kernels/lab/tile/tl_r3.py` = r14 + one-kernel quack (H3: the split-k sum folded into quack's GEMM via
  an epilogue subclass; it paid once the last split got a few extra k-tiles) + W evict-first on its TMA copies (H1: ~1-2%
  faster, no counter moves). No new load_inline module (8, as r14). check_entry 134/134. Claim verified
  (`results/20261028_135848_lab_tile_tl_r3+r14_round2+...`): x1.1459 / x1.1418 vs r14 x1.1326 / x1.1340 on m128 + m256;
  pooler m256 27.48 / 28.71 vs 29.68 / 29.43, o m256 8.88 / 9.26 vs 9.42 / 9.60; qkv_gate m128 and pooler m128 within
  noise (tile suggests dropping its pooler m128 entry: tie, slightly negative in both claim runs). ~+0.2-0.3% on six
  loads. Held for the r15 merge.
- Correction (tile, `kernels/lab/tile/warm_dram.py`): with the L2 in the judge's state, every GEMM reads exactly W + x
  from DRAM and r14's split-k sum kernels read 0.00 MB. The extra DRAM bytes in my 12:50 account (pooler m256 79.7 MB,
  pooler m128 73.4 MB) came from profile.py's ncu --cache-control all, which flushes the caches before EACH kernel, so a
  second kernel's partial-sum reads counted as DRAM traffic. H1's premise (partials spilling to DRAM) was that artifact;
  the router's DRAM excess at 128/256 is just x read once (router told). The on-chip findings (x re-read 2-25x through
  L2 and L1) are not affected: those are single-kernel L2->SM and L1 counters.

## 2026-10-28 14:20 measure round 3: H5 closed (negative); targets at the measured clock and below 12 bits
measure (measure.md 14:00-14:15; ~$0.70):
- H5, L2 partitions: real but not exploitable here. The 132 SMs split 66 + 66 by whole GPCs; a 4 KB block's home
  partition is the parity of address bits 12, 13, 15, 17, 19 XOR one bit per physical 2 MiB page; a cold far load takes
  763 cycles vs 574 near; the link between the halves carries ~1.1 TB/s each way. Near-only reads beat half-and-half by
  4-11% inside one design, but all four partition-aware designs stayed 0.1-0.8 us slower than the best plain read, and
  each judge copy of the state gets new page bits (learning them costs >= 0.5 us a call). The ~1.55x total L2 read
  sectors are the near partition keeping its own copy of far lines, not extra DRAM traffic.
- Targets (`results/targets3_r14.json`): the compute floor at 1.62 GHz under full tensor load (~876 TFLOP/s) moves
  pooler/unpooler m256 to 22.31 us and qkv_gate m256 to 13.73; score at targets: 16-bit x1.527, 12-bit x1.684 (was 1.71),
  11-bit x1.759, 10.5-bit x1.800 (11-bit with +0.2 us more decode a shape: x1.731). Memory-bound kernels run at 1.97 GHz
  in judge-style replays (ncu's ~1.8 GHz is a profiling artifact). Scoreboard rebuilt with these targets (16-, 12- and
  11-bit columns in scoreboard.json).
- Fixed cost of an 8 MiB read (3.46 us): ~0.7 us launch and completion, ~0.35 us first DRAM round trip, 0.4-0.6 us for
  the opening burst of cold lines, the rest transfer at ~4.6 TB/s. No layout, balance or loads-per-thread choice moved any
  part; a kernel can only add cost (> ~1,024 CTAs, clusters of 4, 200 KB shared memory, dependent loads before the first
  load, a second kernel: +1.28 us, +1.06 with PDL).
- Parked: the okc check that prints a W data_ptr at capture (does the judge copy the state?), only worth a check if a
  design depends on it.

## 2026-10-28 16:22 Round 3 resumed after a usage-limit stop (14:12-16:20)
compress, skinny, gemm and router stopped at ~14:12 on the account's session limit and were resumed at 16:22 with about
two hours each. State at the stop: compress had kernels/lab/compress/c11_stats.py and no round-3 entry; skinny was on
s17_xsp (bench at 14:11); gemm had claimed gm_r4wg (14:07; wg ahead of quack on pooler m128 in its runs) and was
benching gm_r5 (setmaxnreg); router had claimed router_r5 (rkq at 33-256 tokens, 14:05) and probed why the 26-bit hl26
format lost. Done in round 3: tile (tl_r3, +0.9% on m128 + m256, held for r15), measure (H5 closed, targets at 1.62 GHz).

## 2026-10-28 16:25 PAUSED (Raj: "Pause")
All researchers stopped at 16:25 (compress, skinny, gemm, router had resumed at 16:22 and were only re-reading their
state); no OKC Modal app running. Entry: r14_round2 x1.3940 on the real judge (5 of 20 okc checks used on 28 Oct;
nothing submitted).
Round-3 state for the resume:
- done: tile (tl_r3: one-kernel quack + evict-first W, +0.9% on m128 + m256, 134/134, no new module; held for r15;
  drop its pooler m128 entry or compare with gemm's wg), measure (H5 closed negative; targets at 1.62 GHz: ceiling
  x1.684 at 12 bits, x1.759 at 11, x1.800 at 10.5; scoreboard rebuilt).
- in progress: gemm (gm_r4wg claimed 14:07, `results/20261028_140735_lab_gemm_gm_r4wg+r14_round2+...`: wg vs quack on
  pooler m128; gm_r5 = setmaxnreg in the round-1 BF16 kernel, benches 14:11-14:12, totals unclear), router (router_r5
  = rkq at 33-256 tokens, claimed 14:05, `results/` router_r5 claim + A/B + IO account; the 26-bit hl26 format lost in its
  pipelines), skinny (s17_xsp x-stationary at 16-32 tokens, bench 14:11, no claim yet), compress (c11_stats.py, no
  round-3 format or entry yet).
To resume: within this coordinator session, message the four agents to continue; in a new session, start fresh agents
from `lab/round3_brief.md` plus each researcher's notebook (and this entry), then merge verified wins into r15 with a
build_r15.py modelled on build_r14.py (tl_r3 first), check_entry, a paired run vs r14 (each file twice), okc check.

## 2026-10-28 17:00 Round 3 resumed in a new coordinator session; r15 built from the verified round-3 wins
Raj: "find it and continue". The old coordinator session (254834bf...) is gone, so its researchers could not be
messaged. Four fresh agents started at ~16:58 from `lab/round3_brief.md` plus a new `lab/round3_resume.md` and each
predecessor's condensed transcript (`lab/handoff/<name>_r3_transcript.md`, built by the new
`harness/condense_transcript.py` from ~/.claude/projects/<project>/<session>/subagents/agent-*.jsonl), until ~19:15:
- compress: H4 below 12 bits (c11_stats done, `lab/handoff/compress_c11_stats.log`; c11fmt.py untested) -> c_r3, m1/m8.
- skinny: H2 at 16-32 tokens (s16_xsk, s17_xsp; bench3 run 4 at 16:26 unread; no round-3 entry yet) -> sk_r3.
- gemm: its own Next: one kernel per shape with k split over a cluster and the partials summed through DSMEM, for
  qkv_gate m256 (cuBLAS 19.9 vs 13.7), pooler m256 (quack 29.5 vs 22.3; cuBLAS does unpooler m256, same FLOPs, in
  23.9), pooler and qkv_gate m128 -> gm_r6, claimed against r14 and tl_r3 in one run.
- router: rz_v10 (hl26 at 64 x 128 x 256 with the whole decoded W resident, no ring; phase run at 16:26 unread) ->
  router_r6 if hl26 wins.
tile and measure had finished round 3 and were not restarted.
r15: `kernels/build_r15.py` (round-3 sections save their predecessors under their own prefixes, so it renames nothing,
only asserts) -> `kernels/r15_round3.py` = r14 + tl_r3 + router_r5 (9 load_inline modules: r14's 8 + okc_router_rq_v1),
and `kernels/r15wg_round3.py` = the same + gm_r4wg's routing (pooler 65-128 on wg), to settle pooler m128 in one run.
Coordinator tools copied from the old scratchpad: `harness/okc_cmp.py` (two okc check records shape by shape),
`harness/pershape.py` (every listing of a judge.py run side by side).

## 2026-10-28 17:10 r15_round3: 134/134; paired run x1.399 / x1.399 vs r14 x1.393 / x1.391; gm_r4wg not merged
check_entry: r15_round3 134/134 (`results/check_20261028_170313_r15_round3.json`), r15wg_round3 134/134 (`..._170315_...`).
`judge.py r15_round3 r15wg_round3 r14_round2 r15_round3 r15wg_round3 r14_round2 --pairs 15` ->
`results/20261028_170458_r15_round3+r15wg_round3+r14_round2+...json` (78 s wall; nine tests pass in all six listings).
Judge-style overall: r15 x1.3989 / x1.3993, r15wg x1.3933 / x1.3989, r14 x1.3934 / x1.3905. By load (r15 #0 / #3 vs
r14 #2 / #5): verify 32 1.098 / 1.105 vs 1.088 / 1.075, decode 32 1.239 / 1.224 vs 1.223 / 1.232, the rest within noise.
Where (judge us, r15 vs r14, both listings): pooler m256 27.93 / 28.41 vs 29.13 / 29.77 (tl_r3), router m256 10.08 /
10.01 vs 10.55 / 10.53 (router_r5), o m256 9.07 / 8.85 vs 8.91 / 9.26.
pooler m128: r15 (tl_r3's one-kernel quack) 22.37 / 22.33, r15wg (wg) 22.44 / 22.42, r14 22.04 / 22.63: wg does not
beat tl_r3 here, so gm_r4wg stays out (with gemm's three earlier runs: a tie within ~0.5 us that flips by container).
r15_round3 is the candidate; okc check running.

## 2026-10-28 17:13 r15_round3 on the real judge: x1.3987 (r14 x1.3940); job time 442 s of the 600 s limit
okc check (off the board) -> job 1c82ef75944b4f61 (`results/okc_check_r15_round3.json`), 9/9 tests, x1.3987 CI
[1.378, 1.420]; 6 of 20 checks used on 28 Oct (UTC day). Against r14's c44203784cb545ff shape by shape
(`harness/okc_cmp.py`): pooler m256 27.94 vs 29.50 and pooler m128 21.44 vs 22.45 (tl_r3), qkv_gate m128 14.94 vs
15.35; router m128 8.35 vs 7.72 and m256 10.26 vs 10.10 (router_r5's rkq: no gain on the real judge, within its noise).
Job time 442 s vs r14's 402 s: the 9th module (okc_router_rq_v1) costs ~40 s, so ~158 s are left for anything else
compiled. Every further section brings a module: the next merges need modules folded (or the router's dropped if its
gain stays inside the noise). harness/compile_time.py (new) measures the cold compile per module; running on r14/r15.
Board 17:06 (1,227 entries): #1 colinlikescode x1.637; x1.399 = #259.

## 2026-10-28 17:20 Cold compile per module; kernels/fold.py folds the modules into parallel builds
`harness/compile_time.py` (new: the judge's image, empty extension/Triton/home caches, each load_inline timed, then
prepare() and a first call of all 30 shapes) on Modal's H200 container (17 CPUs):
- r14_round2: 8 modules, 53-80 s each (r10base 79.6, rx_r1 55.2, wg 53.6, skinny_r1 53.1, cproj 56.4, tile_red 62.1,
  rx4 69.9, skinny_r2 71.6), import 505.8 s, prepare 5.9 s (`results/compile_20261028_171417_r14_round2.json`).
- r15_round3: 9 modules (+ rq_v1 58.8 s), import 509.8 s, prepare 10.7 s (`results/compile_20261028_171423_...`).
The real judge's whole job (r14 402 s, r15 442 s) is shorter than Modal's compile alone: its machine compiles ~1.5x
faster, ~40 s a module. Each module compiles alone and serially (main.cpp and cuda.cu in parallel at most), so most of
the 600 s budget goes to nine copies of the torch/pybind header parse.
`kernels/fold.py <entry>` writes `<entry with rN -> rNf>`: every module-level `x = load_inline(...)` becomes
`x = _okc_fold_add(...)` (a proxy whose attribute f is the module's function f), and the file's last line compiles all
registered modules with one torch.utils.cpp_extension.load() per set of CUDA flags (2 sets in r15: -O3 for 5 modules,
-O3 + sm_90a for 4), each module's CUDA in its own .cu file (ninja runs them in parallel) and its own C++ namespace
okcf_<hash>_<i> (equal names in two modules stay apart; no module trap across files). Asserted: every load_inline call is
such a statement, no #include follows code. `kernels/r15f_round3.py` = fold(r15_round3); cold compile running.

## 2026-10-28 17:30 r15f_round3 (folded r15): 137 s cold compile vs 510 s; 134/134; same times as r15
- Cold compile (`results/compile_20261028_172124_r15f_round3.json`, 17 CPUs): import 137.1 s (r15: 509.8 s), prepare
  8.8 s, total 146.0 s.
- check_entry 134/134 (`results/check_20261028_172538_r15f_round3.json`). The first launch died at Modal's mount
  ("kernels/lab/gemm/gm_r6_section.py was modified during build process"): new `harness/coord_snap.py <tool> <names>`
  runs judge / check_entry / compile_time with only the named top-level entry files mounted (entries are
  self-contained), so researchers' saves cannot kill coordinator runs.
- `judge.py r15f_round3 r15_round3 r15f_round3 r15_round3 --pairs 15` (`results/20261028_172448_...json`, wall 190 s
  with the fold compiled in-container): r15f x1.3893 / x1.3941, r15 x1.3823 / x1.4023; every shape within the usual
  listing noise; 9/9 tests in all four listings. okc check of r15f running, to confirm the real judge accepts the
  folded build and to measure its job time.

## 2026-10-28 17:29 r15f_round3 on the real judge: x1.4009, job time 155 s (r15 442 s); r15f is the entry
okc check -> job da132f2c502949f4 (`results/okc_check_r15f_round3.json`): x1.4009 CI [1.380, 1.422], 9/9 tests, no
flags, so the judge's pre-run checks accept torch.utils.cpp_extension.load() of the folded sources. Job time 155.2 s
against r15's 442.4 s for the same kernels: the compile budget is no longer the constraint (one new module is now worth
a few seconds, not ~40). 7 of 20 checks used on 28 Oct. Scoreboard rebuilt from this run. Every later entry is built
unfolded (build_rN.py, for the stacking asserts) and then folded with `kernels/fold.py`; the researchers' one-new-module
rule is lifted (told at 17:30).

## 2026-10-28 18:05 gemm round 3 (resumed): gm_r6 verified on pooler m128; gemm continues on pooler m256 (gm_r7)
gemm (gemm.md 17:00-18:01; ~$2.8 this session, ~$9.3 of $25 for round 3): `kernels/lab/gemm/gm_r6.py` = r14 +
`gm_r6_section.py`, module okc_gemm_r6_v6: r14's round-1 wg mainloop with a rebuilt k-split epilogue (receive buffer
outside the stage ring armed at init, so no cluster barrier after the mainloop; one mbarrier per token group, pushes
rotated by rank; each group summed, staged and stored as its sums land). Epilogue cycles (median CTA) pooler m128
4,722-4,892 -> 3,756-3,957, qkv_gate m128 5,923-6,343 -> 4,455-4,549, qkv_gate m256 4,910-5,135 -> 3,838-4,047, pooler
m256 4,063-4,113 -> 3,679-3,771; the rest is DSMEM time (~43 KB out and in a CTA at ~27 B/cycle). Routes only pooler
m65-128; check_entry 134/134. Claim verified (`results/20261028_180151_lab_gemm_gm_r6+r14_round2+lab_tile_tl_r3+...`):
pooler m128 gm_r6 21.73 / 21.92, tl_r3 22.66 / 21.83, r14 21.89 / 24.08; mean of six listings over three runs gm_r6
21.77, tl_r3 22.00, r14 22.76, and gm_r6 stays within 0.3 us across listings (r14 and tl_r3 swing 1.4-2.8 us). For the
r16 candidate on pooler m65-128 (stacked after tile's section); decided by r16's paired run vs r15f.
qkv_gate m128 0.3-0.8 us behind quack; qkv_gate and pooler m256 1.2-2.5 us behind (128x128-tile mainloop bound by L2).
gemm resumed at 18:05 on its Next until ~19:15: pooler m256 on 128x256 tiles in clusters of 4 (gm_r7).

## 2026-10-28 18:15 router round 3 (resumed): negative, no router_r6; router_r5 stays in r15f
router (router.md, runs rz_v10-rz_v21, all exact; ~$2.7 this session, ~$5.6 of $25 for round 3): rz_v10 (hl26 with the
whole decoded W resident, no ring) was +0.52 us at m128. hl26 is closed in every router kernel (decoded into registers:
tie at m128, +0.34 us at m256; rt with 8-16 warps +0.6 to +3.6 us); x-stationary wgmma tiles at 8-32 tokens +0.9 to
+1.4 us (a fixed ~2 us L2 reduction); epilogue variants at 128/256 (red.add pair sums +0.7, per-chunk counters +4, loads
a few groups ahead: tie or worse); rt with W through cp.async +1 to +2 us, deeper register stages +0.6 to +1.9 us.
Per-CTA stamps: rt's cluster reduction costs ~0.55 us at 8-32 tokens; the slowest CTA ends ~0.2 us after the median.
Interleaved A/B of r15f vs r14 in our harness: router m128 +1.43% +- 1.8, m256 +2.59% +- 1.8, so the real judge's
8.35 us at m128 (r15 job) does not reproduce here. Untested: TMA instead of cp.async for rkq's loads (its issue loop
takes 1.9-2.4 us; at most a few tenths of a us). Router not resumed: its remaining gap (~1.5-3.7 us a shape at
16-256 tokens, ~1.8% of score at the targets) has no lead left that pays.

## 2026-10-28 18:17 compress round 3 (resumed): lossless 11-bit weights pay on the pooler at 1-8 tokens (c_r3c verified)
compress (compress.md 17:00-18:11; ~$3.6 of $25): `kernels/lab/compress/c11fmt.py`, an 8-exponent window per block with
escapes as 16-bit patches (99.3%) or a per-block FP32 table (<= 58 entries, cap 60). Honest bits a weight, every overhead
in: pooler 11.330 (47.5 MB; r14's planes 12.031), qkv_gate 11.333, o 11.352, unpooler slice 11.299; 29 layers over 5
seeds and scales 1e-6..1e6: 11.28-11.42, bit-exact; escapes 1.25-1.36% (the minimum for an 8-exponent window here);
heavy-tailed weights fall back to 12 bits per layer. (The matrix that read 12.0 bits in c11_stats is the per-row-scales
one: 4.04 bits of exponent entropy over the matrix, 2.54 within a 16-row block.)
`kernels/lab/compress/c_r3c.py` = r14 + module okc_compress_c11_v8, routing pooler at 1-8 tokens; check_entry 134/134;
held-out weights (seed 2026, prepared from scratch) 32/32 with every probe row exact. Claim verified
(`results/20261028_180600_lab_compress_c_r3c+r14_round2+...`): pooler m1 13.71 / 13.60 vs 14.02 / 14.11, pooler m8
14.09 / 13.87 vs 14.27 / 14.26; m1 + m8 loads x1.806 / x1.805 vs x1.790 / x1.777 (part of it noise on identical code);
measure's ab.py --copies 4: pooler +2.0-2.9% (~0.3 us a shape). IO: DRAM/W 0.75 -> 0.71; L1 throughput +13 points (the
decode's shared-memory step eats about half the byte saving). Ruled out: 11 bits on qkv_gate, o and the unpooler slice
in this kernel (decode latency not hidden; qkv_gate m8 -2.8%), FP32 corrections for the escapes (0.86 bits a weight),
a 150-register version (half occupancy), preparing the next batch's buffer ahead (2.6-4 us slower), the MaxShared
carveout, both groups of a batch in one round trip. For r16 (pooler m1-8). compress resumed 18:17 until ~19:15 on qkv_gate
(and o) at 1-8 tokens with k split over a cluster of 2 (c_r4).

## 2026-10-28 18:25 r16f_round3 (r15 + gm_r6 + c_r3c, folded): 134/134; paired x1.405 / x1.394 vs r15f x1.400 / x1.388
`kernels/build_r16.py` (build_r15.py refactored into build(sections, out, doc)) -> r16_round3.py (sections tile, router,
gemm gm_r6, compress c_r3c; 11 modules) -> `kernels/fold.py r16_round3` -> r16f_round3.py. check_entry (coord_snap)
134/134 (`results/check_20261028_181938_r16f_round3.json`; pooler m65-128 on gm_r6's r6 path, pooler m1-8 on c11).
`coord_snap.py judge r16f_round3 r15f_round3 r16f_round3 r15f_round3 --pairs 15` (`results/20261028_182028_...json`):
overall r16f x1.4051 / x1.3936, r15f x1.3998 / x1.3879 (+0.4%); pooler m1 13.53 / 13.52 vs 14.06 / 13.93, pooler m8
13.59 / 14.01 vs 14.29 / 14.37, pooler m128 21.23 / 21.24 vs 22.73 / 22.78; pooler m256 28.40 / 28.40 vs 27.74 / 27.87
on the same t3 config in both files (placement: r16 allocates the 11-bit planes and gm_r6's buffers). okc check running.

## 2026-10-28 18:30 gemm round 3 ends: 128x256 tiles in clusters of 4 lose on pooler m256 (no gm_r7)
gemm (gemm.md 18:05-18:28; ~$1.0, round 3 ~$10.3 of $25): 128x256 tiles run the mainloop at the tensor peak (1,012-1,099
cycles a 64-column k-block, 1,024 ideal), but the 4-way k split pushes 96 KB out and in per CTA: an epilogue of 9,962
(qkv_gate) / 11,482 (pooler) cycles, 5.6-6.6 us, vs ~3,750 for gm_r6's 128x128 split-2 epilogue; projected pooler m256
~30 us vs tl_r3 27.5-28.7; qkv_gate m256 27.75 us vs cuBLAS 18.95 (72 CTAs). The 128x128 tiles' mainloop floor is ~600
cycles a k-block (512 ideal) per CTA, whatever the grid (36-64 CTAs 595-622, 108-128 CTAs 579-743), with 7 stages
or W resident in L2 (pooler 582-601): a per-CTA cap, not L2 bandwidth, so W multicast across token tiles is ruled out;
streaming W from DRAM spreads the CTAs (~2.3 us on pooler m256). Closest miss: qkv_gate m256 with setmaxnreg 19.74 vs
cuBLAS 19.31 us. Next (round 4): bisect the producer's two copies a stage (the microbenchmark ran the same loop at
512-543 cycles), and hand out k-blocks dynamically inside each cluster; both before pooler m256 can reach ~25-26 us.
gm_r7_section.py / build_gm_r7.py / gm_r7x.py are sweep tools only (okc_gemm_r7, _gemm7_* names). Not resumed.

## 2026-10-28 18:26 r16f on the real judge: x1.4006 vs r15f x1.4009 (a tie inside the judge's +-1.5%)
okc check -> job c07bc87bb9304076 (`results/okc_check_r16f_round3.json`), 9/9, no flags, job time 203 s (11 modules
folded; r15f 155 s with 9). 8 of 20 checks used on 28 Oct. Against r15f's da132f2c (okc_cmp.py): pooler m8 13.78 vs
14.35 (c11), pooler m1 14.13 vs 14.18, pooler m128 21.73 vs 21.37 (gm_r6 vs tl_r3: the judge's run had tl_r3 at its
fast end), and identical code moved by up to +0.7 us (unpooler m128 +0.68, pooler m256 +0.60, qkv_gate m256 +0.48,
router m128 +0.61) and -0.47 (unpooler m16). The judge's one run cannot resolve the +0.3-0.5% merges of this round;
decisions rest on our paired runs (same container, every file listed twice or more). r15f stays the judged entry;
r16f is the base for the next merge (+0.4% in the 18:20 paired run).

## 2026-10-28 18:45 skinny and compress end round 3; r17 = r16 + skinny's sk_r3d
- skinny (skinny.md; ~$8 of $25): `kernels/lab/skinny/sk_r3d.py` = r14 + modules okc_skinny_xsq_v2 and
  okc_skinny_r3esc_v8, routing qkv_gate at 17-32 tokens (12-bit, x kept on chip, one kernel instead of cuBLAS + a
  split-k reduce) and pooler at 17-32 (r14's 12-bit pair kernel with the escape gathers issued after each warp's
  stream); check_entry 134/134. Claim verified (`results/20261028_183851_lab_skinny_sk_r3d+r14_round2+...`): qkv_gate
  m32 14.02 / 13.86 vs 14.58 / 14.47, pooler m32 17.78 / 17.71 vs 18.41 / 18.36; decode 32 x1.2445 / x1.2490 vs
  x1.2174 / x1.2160 (+2.2-2.7%, ~+0.4% of score); the qkv_gate gain repeated in 8 containers. IO: qkv_gate m32 DRAM/W
  1.04 -> 0.77, L2>SM 1.15 -> 0.88, 2 kernels -> 1; pooler m32 L1 loads 5.00 -> 2.82 W. Ruled out: x on chip loses
  1.5-2 us on every balanced shape (it wins on qkv_gate only because it also fixes the grid balance); r14's W stream
  already runs at pure-read speed; x per group, a producer warp for x, W before x, x stage counts, deeper W buffering,
  the st.async cluster finish, five other escape variants. The escapes still cost 0.7-1.4 us per 67 MB shape at 32
  tokens (round-4 lead).
- compress (compress.md 18:23-18:43; ~$5 of $25): no c_r4. qkv_gate with k split over a cluster of 2 is 0.3-0.7 us
  slower than the single-CTA 11-bit kernel (two cluster barriers and the partial hand-off ~0.3 us); o 1.5-2.9 us slower
  in every cluster config; at m1 a three-batch x-in-shared-memory loop was 1.4-2 us slower (stalls moved from long
  scoreboard 56% -> 36% to instruction fetch, ~1.1 CPI from the unrolled loop's branches). qkv_gate's 12- and 11-bit
  kernels stream at only 2.3-2.6 TB/s, latency-bound at 13% occupancy. c_r3c stays the deliverable (in r16).
`kernels/build_r17.py` -> r17_round3.py (sections tile, router, gemm, compress, skinny; 13 modules) -> r17f_round3.py
(folded). check_entry and a paired run of r17f / r16f / r15f (each twice) running.

## 2026-10-28 18:50 r17f_round3: 134/134; paired run r17f x1.406 / x1.387, r16f x1.399 / x1.383, r15f x1.381 / x1.375
check_entry (coord_snap) 134/134 (`results/check_20261028_184327_r17f_round3.json`; qkv_gate m17-32 on skinny's xsq,
pooler m17-32 on cpxl). `coord_snap.py judge r17f r16f r15f r17f r16f r15f --pairs 15`
(`results/20261028_184430_...json`, 54/54 test passes): the same order in both halves; means r17f 1.397, r16f 1.391,
r15f 1.378 (+1.3% over r15f in one container; this container read ~1% low for all three). decode 32 r17f x1.2584 /
x1.2435 vs r16f x1.2375 / x1.2193 (qkv_gate m32 13.68 / 14.20 vs 14.32 / 14.65; pooler m32 17.94 / 17.94 vs 18.17 /
18.30). okc check of r17f running.

## 2026-10-28 18:49 r17f_round3 on the real judge: x1.4078 (r15f x1.4009, r14 x1.3940); r17f is the entry
okc check -> job 1031cc591c2841fb (`results/okc_check_r17f_round3.json`), x1.4078 CI [1.387, 1.429], 9/9, no flags, job
time 180 s (13 modules folded). 9 of 20 checks used on 28 Oct. Against r15f (okc_cmp.py): qkv_gate m32 13.61 vs 14.49
and pooler m32 17.66 vs 18.06 (skinny), pooler m1 13.86 vs 14.18 and m8 13.91 vs 14.35 (compress's 11 bits), o m8
5.18 vs 5.78 and unpooler m1 3.39 vs 3.95 (identical code: noise); pooler m128 22.01 vs 21.37 (gm_r6 vs tl_r3: on the
real judge gm_r6 read 21.73 and 22.01 in two runs, tl_r3 21.37 in one; our paired runs put gm_r6 ahead by 0.2-1.5 us).
Scoreboard rebuilt from this run: per load vs the 12-bit targets decode 1 1.643 / 1.766 (93%), verify 1 2.004 / 2.172
(92%), decode 16 1.437 / 1.696 (85%), decode 32 1.262 / 1.651 (76%), verify 16 1.178 / 1.530 (77%), verify 32 1.107 /
1.403 (79%). x1.408 = #251 of 1,227 (board 17:06). Round 3 in all: x1.3940 -> x1.4078 (+1.0%); Modal ~$40 across the
six researchers (~$5-10 each) plus ~$5 coordinator.

## 2026-10-29 15:30 Round 4 started (Raj: "Start round 4"): base r17_round3, the BF16 floor at 16-256 tokens
Board 29 Oct 15:12 (1,308 entries): #1 colinlikescode x1.637 alone, #2-#10 1.574-1.593, ~150 entries at 1.50-1.56 over a
bulk at 1.1-1.3; x1.4078 = #294. Our score with every shape at its 16-bit target is x1.536, the cluster's level, so round
4 goes after the BF16 floor at 16-256 tokens (verify 32 1.107 vs 1.385 at targets, verify 16 1.178 vs 1.318, decode 32
1.262 vs 1.382). No public write-up of the challenge's approaches found (two web searches). 0 of 20 okc checks used on
29 Oct so far. Brief: `lab/round4_brief.md` (gap table; base r17_round3, claims against it, each file twice; up to three
new modules a file; harness/coord_snap.py now takes lab paths). Researchers (fresh agents): gemm (wgmma 128/256: the
~600-cycle k-block floor, dynamic k-blocks), tile (exhaustive cuBLASLt algorithm/config search + CuTe-DSL persistent /
stream-K GEMMs on every 32-256 shape on cuBLAS or quack), skinny (16-32 tokens: escapes, qkv_gate/o m16-32), compress
(unpooler m16/m32 on 11-bit planes, moved from skinny; then pooler m16/m32), measure (judge vs harness disagreements,
the judge's `copies: 4`, a merge test for +0.3%, the best-library score). router sits out.

## 2026-10-29 16:33 Three round-4 reports in (compress, tile, measure); trial merge r18a = r17 + tl_r4 + c_r4: 134/134
- compress (16:22): `kernels/lab/compress/c_r4.py`: pooler m9-16 on 11-bit planes (okc_compress_c4_v3), unpooler m9-16
  on 12-bit planes with patch words (okc_compress_c12p_v3). Claim (`results/20261029_161851_...json`, each file twice):
  unpooler m16 14.71 / 14.37 vs r17 15.76 / 15.55, pooler m16 15.04 / 15.12 vs 15.37 / 15.52 (judge-style us); m16+m32
  loads x1.3517 / x1.3509 vs x1.3325 / x1.3365 (~+0.4% of score). check_entry 134/134. Notebook headers 16:45-17:40 run
  ahead of the clock (c_r4.py saved 16:16); asked compress to add a correcting line. c_r4 still builds unused 11-bit
  unpooler planes (~48 MB; C12P overrides unpooler m16): kept as swept.
- tile (16:25): `kernels/lab/tile/tl_r4.py`: cuBLASLt (okc_tile_lt_v1) with offline-chosen nvjet configs, mostly on a
  W^T copy (+188 MB), on o m17-32 and m65-256, pooler/qkv_gate/unpooler m65-256; qkv_gate m128 on r17's quack with W^T.
  Claim (`results/20261029_161022_...json`): m32+m128+m256 loads x1.2293 / x1.2356 vs r17 x1.1883 / x1.1859; ~+1.9% of
  score. check_entry 134/134 (file and fold).
- measure (16:23): the judge keeps copies = min(16, floor(4 GiB / state bytes)) of the prepared state and replays copy
  i mod copies for pair i (fits all nine records; 3 copies for a >1 GiB state: no bias, fewer placements averaged); the
  judge's per-shape fixed-cost estimate wobbles ~0.17 us a shape, which explains the rkq/gm_r6 disagreements; one okc
  check moves ~0.39% (sd) on identical code. The merge test (harness/judge2.py, `<cand> r17 <cand> r17 --copies 4
  --pairs 40`, "restricted merge test" block, MERGE above +0.15% with the control inside +-0.2-0.3%; 4 listings each
  beyond ~3 changed shapes) is now the round's merge rule. tl_r4: +1.686 +- 0.233% (2 vs 2; control -0.13) -> MERGE.
  Every shape on its best library kernel: x1.441 (a quarter of the gap to x1.536).
- Coordinator: `staging/` holds trial merges outside kernels/ (writing there cannot kill a mount); coord_snap.py and
  judge2.py's snapshot now look there after kernels/. build_r15.build() takes `rnd=` for the section headers (the r17
  rebuild still folds byte for byte to the judged r17f). `staging/build_r18a.py` -> `staging/r18a_round4.py` (10,015
  lines) -> `staging/r18af_round4.py` (16 modules). Routing (scratchpad routes.py, load_inline stubbed, every layer and
  m = 1..1024): r18a equals the union of tl_r4's and c_r4's changes, 0 mismatches of 5,120; no shape changed by both.
  check_entry r18af **134/134** (`results/check_20261029_163246_r18af_round4.json`). okc check of r18af running.
- Sent: measure -> merge test r18af vs r17f (4 vs 4) and c_r4 vs r17 (2 vs 2), state bytes/copies; tile -> freeze
  tl_r4, next qkv_gate m256 (128x256 tiles + PDL sum) and a check of pooler m128's container spread; compress -> freeze
  c_r4, next the 32-token 12-bit patch kernel (ncu) and pooler m16 on it; gemm and skinny -> the new bars on their
  shapes (tl_r4's pooler m256 24.3, pooler m128 20.1, qkv_gate m256 17.4, unpooler m256 23.5, o m256 9.0; o m32 6.62;
  c_r4's pooler/unpooler m16) and to list those files in their claim runs; gemm -> tile's W^T lead.
- Verification workflow running (7 verifiers + a judge): correctness / rules / measurement on each claim, merge integrity
  of r18a.

## 2026-10-29 16:45 r18af (r17 + tl_r4 + c_r4) on the real judge: x1.4308 (r17f x1.4078, +1.6%); gemm: no deliverable
okc check -> job aa8362dfa8294496 (`results/okc_check_r18af_round4.json`; okc wrote its profile/log under
staging/profiles/), x1.4308 CI [1.409, 1.452], 9/9, no flags, 230 s run (16 modules folded; r17f 180 s). 1 of 20 checks
used on 29 Oct. Against r17f (okc_cmp.py), the routed shapes: pooler m256 24.40 vs 28.04 (-3.64), qkv_gate m256 17.40 vs
20.00 (-2.60), pooler m128 20.73 vs 22.01 (-1.29), unpooler m128 19.04 vs 20.09 (-1.06), unpooler m256 23.18 vs 24.20
(-1.01), unpooler m16 14.16 vs 15.07 (-0.91), o m32 6.54 vs 6.98, o m128 7.17 vs 7.58, pooler m16 15.05 vs 15.22,
qkv_gate m128 14.68 vs 14.81, o m256 9.33 vs 9.27. Unchanged code moved up to +0.87 us (qkv_gate m8; o m8 +0.43, router m16
+0.37, qkv_gate m32 +0.36): the judge's per-shape noise. The claims predicted ~+2.3%; +1.6% sits inside one check's
+-0.4% (sd) of it. x1.4308 would rank ~#277 of 1,309 (board 15:12). Not submitted: waiting for the verification
workflow's verdict, then Raj.
gemm (16:37): no deliverable; its 128/256-token wgmma kernels match cuBLASLt's stage at best (~497 cycles at 128x64,
2-CTA cluster) and lose 1.5-6 us to tl_r4 on every shape; the k-split fold costs (S-1)/S of the FP32 tile per CTA by
DSMEM or L2 (~20-27 B/cycle out of an SM); W^T as an MN-major A operand: exact, no faster. Resumed (16:40) on its own
Next, time-boxed: 12-bit weights at 128 tokens (decode into wgmma's A registers, r17's planes), a ~45-minute
feasibility bench first. Forwarded gemm's fold costs to tile for its qkv_gate m256 plan.

## 2026-10-29 16:47 measure's merge tests: r18af vs r17f +2.27 +- 0.24% (MERGE), c_r4 vs r17 +0.52 +- 0.05% (MERGE)
(measure.md 16:36-16:48.) r18af vs r17f, 4 vs 4, --copies 4 --pairs 40: configs differ on exactly the 11 shapes; restricted
gain +2.27 +- 0.24% (pooler m256 -15.5%, qkv_gate m256 -9.0%, unpooler m16 -5.6%, o m256 -4.4%, pooler m16 -4.2%, unpooler
m128 -4.2%, unpooler m256 -3.6%, o m128 -3.1%, pooler m128 -2.6%, o m32 -2.5%, qkv_gate m128 -0.8%); control +0.15 +- 0.08%,
traced to r17f itself (its fold runs the unchanged qkv_gate m1/m8 1.3-3% slower than r17_round3, tl_r4 and r18af), so
later merges are compared against r17_round3. c_r4 vs r17_round3, 2 vs 2: +0.52 +- 0.05% (pooler m16 14.53 vs 15.37,
unpooler m16 14.24 vs 14.99); control +0.12 +- 0.57%. r18af's state 1,367.7 MB in 61 storages -> 3 copies on the judge (r17f
4), 64 MB short of the step to 2; prepare() also allocates ~36 MB beyond the state (cuBLAS workspaces from tile's
prepare-time checks). c_r4's 11-bit unpooler planes (~48 MB) are a fallback behind the 12-bit patch planes, built every
run. Replay-history microbenchmark: graphs alone show none; a different large kernel right before a replay (the FP64
check, another GEMM) adds 0.1-0.5 us through the gate, so profile.py's same-graph loop reads optimistic.

## 2026-10-29 16:49 gemm's 12-bit feasibility bench at 128 tokens: negative; gemm offered the router (optional)
(gemm.md 16:48, `kernels/lab/gemm/gm_r8t.py`.) One container, judge-style us, 8 pairs: unpooler m128 12-bit exact 19.17
vs tl_r4 19.64 / r17 19.46 (corrections off 18.41); pooler m128 25.17 vs tl_r4 19.90; qkv_gate m128 18.79 vs 14.75. A
12-bit 128x128 stage costs 646-663 cycles against 594-650 for BF16: the stage is paced by 512 MMA cycles + ~77 of loop and
handshake, not by bytes; decode and the escape warp add ~60. pooler/qkv_gate can't reach 128 CTAs without a costly fold.
unpooler m128 could gain 0.5-0.9 us at most (+0.1-0.2%) but needs its own wgmma-layout planes (+48 MB: r18 would cross to
2 copies) and a cheaper epilogue: dropped. gemm (~$4.5 spent in round 4) offered an optional last task: a cycle
accounting of the router's rkq at 128/256 tokens (r18af judge: m256 10.41 vs target 6.44, m128 8.46 vs 6.19), stop if
no 1+ us lever.

## 2026-10-29 16:50 tile's follow-ups: both negative; tl_r4 unchanged (md5 30527f55872d12a4e57db82e482d4baa)
(tile.md from 16:37.) qkv_gate m256: every k-split route over large tiles loses to tl_r4's no-split cuBLASLt 72x64
(17.0-17.4 us): quack 128x256 split 5-7 + PDL sum 21.6-24.3 (BF16 partials 18.6), x multicast 22.2, quack 64x256 split 3
19.4 (BF16 18.1), cuBLASLt's own split-k + reduce >= 2 us behind; gemm's ~20-27 B/cycle write-out limit makes the partials
cost what the big tile saves. A prepare()-time config pick is not needed: in six containers tl_r4's pooler m128 config was
best or within 0.7%, the +-3% container swings move every config and r17's kernel together. Declined (coordinator):
BF16 partials on qkv_gate m128 (`kernels/lab/tile/tl4b16_section.py`): +0.31 us (~+0.06% of score, below what a claim can
resolve) for 25x the output error (rel L2 2.6e-3 vs 1.1e-4, 4x inside 1e-2); not worth the accuracy margin on held-out
data. tile: ~$8.5 of $25; no next experiment in its lane; stopped.

## 2026-10-29 16:53 skinny's sk_r4 in; trial merge r18b = r17 + tl_r4 + c_r4 + sk_r4 (18 modules); review + sweep running
skinny (`kernels/lab/skinny/sk_r4.py`, sha1 a360eef4, saved 16:34): qkv_gate m9-16 (k split over clusters of 3 on r17's
12-bit planes, all 132 SMs) and pooler m17-32 (r17's 12-bit pair kernel + an escape warp off the stream); two new modules.
Claim (`results/20261029_163723_...json`): qkv_gate m16 10.74 / 10.72 vs r17 11.78 / 11.52, pooler m32 17.07 / 17.11 vs
18.19 / 18.08 judge-style us; four same-container runs average -0.76 / -0.72 us (~+0.4% of score). check_entry 134/134.
pooler m16 dropped after a head-to-head with c_r4 (c_r4 wins). Exactness: skinny's s41 test (one-hot token rows: every
output must equal W[n][k] exactly) sees what the judge's tolerance does not (the lossy control passes the judge with 16/16
escape rows wrong); sk_r4's and r17's paths: 0 mismatches. `staging/build_r18b.py` -> `r18b_round4.py` (11,021 lines) ->
`r18bf_round4.py` (18 modules); routing = the union of the three sections, 0 mismatches of 5,120, no shape changed by
two. check_entry r18bf running; measure asked for r18bf vs r18af (2 vs 2) and r18bf's state bytes. Second verification
workflow: sk_r4 correctness / rules / measurement, r18b merge integrity, and a GPU exactness sweep of every routed BF16 path
of r18bf with one-hot inputs (all K columns, reference and held-out weights, m from 1 to 257, graph-captured at the scored m).
skinny resumed on xsq's cold start (qkv_gate m32: 3.3 us start, 1.8 us spread, 1.3 us barrier+finish) until 18:45; compress
told of sk_r4's pooler m32 bar and to carry an escape-exactness test with every claim. Notebook headers in compress.md and
skinny.md run 15-80 min ahead of the clock; results/ stamps and file mtimes are the reliable times.
16:54: check_entry r18bf **134/134** (`results/check_20261029_165419_r18bf_round4.json`); load + compile + prepare 117.5 s in
the check container (r18af 114.6 s).
16:57: measure's merge test r18bf vs r18af (2 vs 2, --copies 4 --pairs 40): restricted **+0.32 +- 0.05%** (MERGE); configs
differ on exactly qkv_gate m16 (11.54 -> 10.97 us, -5.0%) and pooler m32 (17.85 -> 17.35, -2.8%); control +0.10 +- 0.41%;
9/9 tests and every checked replay in all four listings. r18bf's state 1,367.7 MB, identical to r18af (sk_r4 adds no
state): 3 copies, still 64 MB short of the step to 2. Round 4 so far on measure's restricted tests: tl_r4 + c_r4 +2.27%,
sk_r4 +0.32%.

## 2026-10-29 16:59 gemm's router accounting: no 1 us lever; gemm done for round 4 (~$5); measure asked about first-data latency
(gemm.md 17:02, probe `kernels/lab/gemm/gm_r8r_section.py`.) r17's router, one kernel per shape, no gaps in the graph: m256
9.98 us with DRAM reading exactly W hi + lo + x once (12.6 MB) at 24% of peak, tensor 19%; m128 7.90 us. rkt (rkq with a
16 KB bulk copy of W and a 2D TMA box of x per k group) issues its requests 1.3-2 us sooner but no group lands sooner:
m256 9.94 vs 10.30, m128 7.83 vs 7.71 (noise). rkq's time at m256 / m128: first data 2.6 / 2.3 us, the rest of 192 / 128 KB
a CTA 2.0 / 1.5, last group + DSMEM swap 1.5 / 0.8, pair sums to L2 1.5 / 1.3, counter 0.8 / 0.8, read-back + output
0.8 / 0.8, launch/teardown ~0.7 / ~0.4. The 32-way k split's reduction already sends its floor (31/32 of a 64 KB partial
an SM at ~22 GB/s); the only tiling that sends less is ~-0.4 us on paper and needs a new ring-buffered kernel. Lead for the
team: first data lands 2.3-2.6 us after the start on the router and 3.3 us on xsq (skinny), far above DRAM latency; measure
asked (16:59) to name what sets first-data latency after the gate (TLB/page walks vs DRAM/L2 queueing; allocation layout).
17:07: measure (`kernels/lab/measure/fdl.py`): first-data latency after the gate is queueing of the opening burst. At 16 /
64 / 256 KB requested a SM at once (2 / 8 / 33 MB GPU-wide) the median CTA's first data lands at 0.25 / 0.40 / 1.9 us
(slowest 2.8-3.0); one cold line on one SM 0.46 us; the same 1.87 us with the data already in L2; one allocation or 61
storages, dense or a page a CTA, recently or long-ago touched: no change. Page walks cost only on pages never touched
since allocation (+0.4-0.7 us), which the judge's prepared weights are not. A 33 MB stream still ends at ~8 us (~4.1
TB/s): pacing the opening (a 16-64 KB first stage a SM) helps only kernels idle on stage 0 (the router's 2.3-2.6 us,
xsq's ~3.3 us), not streams that saturate HBM. Forwarded to skinny (xsq). Round-5 lead for the router's rkq.

## 2026-10-29 17:17 Verification workflow 1 (8 agents): c_r4 MERGE, tl_r4 MERGE, r18af ready; 0 of 7 verifiers refuted
Lenses: correctness / rules / measurement on each claim, merge integrity of r18a, then a judge. Evidence the verifiers ran:
compress: CPU round trips on 27 adversarial weight sets; a GPU run on table-heavy weights (two-entry escapes, subnormals,
zeros past the 32 slots, probe rows on table columns) 38/38 bit-exact at m 8-17, eager and graph; compress's every-column
one-hot test (`results/c4exact_20261029_165321_lab_compress_c_r4.json`, all exact on the reference weights and seed 2026;
the control that zeroes the patches fails). tile: all 784 routed (layer, m) pairs on GPU (eager, bitwise repeat, graph
replay on fresh x, held-out seed 2026 with a fresh prepare, judge-style deep copies, capture-first, x 16- but not
256-aligned): all pass; the real judge's profile shows the shipped nvjet configs on every routed shape. Effects: c_r4
~+0.47% (+0.32..+0.64% over five containers), tl_r4 ~+1.8% (+1.5..+2.1%). Non-blocking items for the owners' next
versions: compress's `_c12p_prev_configs_for` outside the round-4 prefix (a sweep helper), empty-switch entry points c4px /
c4t2 / c12px (unreachable), no try/except around c4_layer / c12p_layer in prepare(), notebook wording (CI label, "192/192");
tile's plan table (512 plans; only nearby m past ~500 plans in one process would fall back, to r17's correct path), its
64 MB cuBLASLt workspace per state copy (configs need 0 B; a smaller workspace changes a timed-call argument, so it stays
tile's change), a cold IO account taken on v1's configs. Coordinator items: next build's DOC states the unpooler fallback
chain (12-bit patch planes -> 11-bit C32 planes -> r17) and keeps the sections verbatim (the doubled section header lines
come from the owners' own headers, as in r17); optional C4_LAYERS = ['pooler'] trim (-48.3 MB) only if a later section adds
state (budget: 1,431,655,765 B for 3 copies; r18af/r18bf 1,367,660,544 B); harness to record each listed file's sha1.
The real judge's +1.6% for r18af splits into +2.72% on the 11 changed shapes and -1.16% on the 19 unchanged ones, the
latter from that run's lower fixed-cost estimate (3.91 vs 4.10 us) and faster SGLang (351.7 vs 354.2 us summed): our raw
medians on the unchanged shapes match r17f's (247.86 vs 247.81 us). The code's expected judge score is ~x1.44 (one check:
sd ~0.4%). TASK.md: the board shows each team's best run; "the same code again returns its earlier result".

## 2026-10-29 17:20 compress's c_r4f replaces c_r4 in trial r18c = r17 + tl_r4 + c_r4f + sk_r4; review 3 running
compress (`kernels/lab/compress/c_r4f.py`, sha1 49f05458, saved 17:11; c_r4.py unchanged, sha1 26641e54): pooler and
unpooler m9-16 on 12-bit patch-word planes (okc_compress_c12p_v6; the 11-bit planes are gone, ~46 MB less state than
c_r4), unpooler m17-32 on r17's 12-bit planes with skinny's escape warp (okc_compress_esc_v2; skinny's kernel and idea).
One run, each file twice (`results/20261029_171326_...json`): unpooler m16 14.38 / 14.30 vs c_r4 14.60 / 14.43 vs r17
15.28 / 14.84; pooler m16 14.42 / 14.41 vs 15.11 / 14.56 vs 15.26 / 15.22; unpooler m32 17.02 / 17.37 vs (r17's code)
17.39 / 17.73 vs 17.75 / 17.59; two loads x1.3902 / x1.3868 vs c_r4 x1.3715 / x1.3811 vs r17 x1.3607 / x1.3653. Pooler m16's
switch from 11 to 12 bits is not resolved on its own (A/B +1.4 +- 1.8%). `kernels/lab/compress/c4exact.py`: a one-hot row for
every column of each routed layer, bit for bit: exact for c_r4/c_r4d/c_r4e/c_r4f on both weight sets; the control without
escape handling fails. check_entry 134/134. compress's ncu of the 12-bit patch kernel at 32 tokens: 25-30% more
instructions than r17's (patched copies, patch-word addresses): not routed. compress: ~$12 of $25; c_r4f frozen.
`staging/build_r18c.py` -> `r18c_round4.py` (11,039 lines) -> `r18cf_round4.py` (18 modules); routing = the union, 0 of
5,120 mismatches; against r18b it changes pooler m9-16 and unpooler m9-32. check_entry r18cf running; measure asked for
r18cf vs r18bf (2 vs 2) and r18cf's state bytes; workflow 3 (5 agents): c_r4f correctness / rules + merge / measurement,
a one-hot exactness sweep of every routed path of r18cf, a judge.
17:21: check_entry r18cf **134/134** (`results/check_20261029_172054_r18cf_round4.json`); load + compile + prepare 107.4 s
(r18bf 117.5 s: c_r4f builds no 11-bit planes).
17:28: measure's merge test r18cf vs r18bf (2 vs 2, --copies 4 --pairs 40) in three containers (the first sat within 0.1%
of the threshold): restricted **+0.189 +- 0.099%, +0.226 +- 0.099%, +0.194 +- 0.013%** (MERGE; sd between containers
0.02%); controls -0.03 / -0.01 / +0.12%. Per shape: unpooler m32 -1.9..-3.5% (the main gain), pooler m16 -0.9..-2.7%, unpooler
m16 +0.45..+0.75% slower in all three (c_r4f's c12p v6 against c_r4's v3; routing it back would add ~+0.03%, below what a
claim resolves, and would mix two compress modules: not done). r18cf's state 1,321.8 MB in 56 storages (46 MB below r18bf),
3 copies. Round 4 on measure's restricted tests: r18af +2.27% over r17f, r18bf +0.32% over r18af, r18cf +0.20% over r18bf.

## 2026-10-29 17:31 Verification workflow 2: sk_r4 MERGE AFTER FIX (split escapes inexact); r18bf not ready; r18af clean
The exactness sweep (`staging/exact_sweep.py`, kept from the verifier's folder; result
`results/exact_20261029_171026_r18bf_round4.json`): one-hot rows over every column of each BF16 layer of r18bf, 22+ token
counts, eager and graph, cold L2, on five weight sets: ref, seed4242, stress (seed 77 x 0.7 + 0.005% of weights x 2^-14),
splitsparse and splitdense (weights below ~1e-11 that the 12-bit format stores as TWO table entries (-decoded, w'), split
> 0; the reference weights have split = 0). 32 passes fail, all skinny's: cw2s (qkv_gate m9/12/15/16) and cpxh (pooler
m17/24/31/32) on the split sets, mismatches = the split counts (qkv_gate 46 / 92, pooler 125 / 145). Mechanism: corr starts
at 0 and is added once at the end (sk_r4.py 8515/8552/8814, 8642/8873), so fl(x w' - x dec) loses w'; r17's epilogues apply
the entries into t in table order and stay exact. The judge's tolerance can't see it; it breaks "correct for any weights"
on ~3.6% of Gaussian seeds (any |w| < ~1e-11 in qkv_gate or pooler). Every tile and compress (c_r4) path, r17's xsq and
round-2 cpx stayed exact on all five sets, so r18af's paths (tl_r4 + c_r4, byte-identical to r18bf's) are sweep-clean.
Fix (skinny, Python only, new file sk_r4g.py): route cw2s / cpxh only when the layer's 12-bit info reports split == 0
(missing key -> fallback to r18a's routes: r10's BF16 cta tile 2 for qkv_gate m9-16, r17's cpxl EL 7 for pooler m17-32);
CUDA strings and module names unchanged; no timing change on split-0 weights (the guard runs on the host at capture).
Non-blocking, same edit: configs_for chained to a saved predecessor, `_h` renamed, header notes (no EL 12 instance is
compiled: the "lossy probe" is unreachable). c_r4f's unpooler m17-32 escape-warp route (okc_compress_esc_v2, skinny's
kernel: esc_warp zeroes corr, esc_out adds it once) has the same structure: compress asked for the same guard
(c_r4g.py) and a split-set c4exact run on its c12p v6 paths. Both by ~18:05. Expected sk_r4 effect ~+0.33% (+0.25..+0.44%).
17:34: compress's guard: `kernels/lab/compress/c_r4g.py` (sha1 99f14270) = c_r4f + one condition (unpooler m17-32 takes the
escape-warp kernel only when r17's skc_info reports split == 0; missing key -> r17's route) and a comment; all 15 raw
CUDA strings byte-identical (checked). check_entry 134/134; on splitsparse/splitdense every column exact on all routes
(unpooler m17-32 fell back: split 116 / 128 there); the c12p v6 paths (pooler/unpooler m9-16) are exact without a guard
(their tables apply entries in order). `staging/exact_sweep.py` now takes OKC_SWEEP_ENTRY and writes
results/exact_<stamp>_<name>.json; `staging/build_r18d.py` (tl_r4 + c_r4g + sk_r4g) waits for skinny's sk_r4g.

## 2026-10-29 17:38 skinny's guard sk_r4g; final trial r18d = r17 + tl_r4 + c_r4g + sk_r4g; check + five-set sweep running
skinny (`kernels/lab/skinny/sk_r4g.py`, sha1 10f848be): sk_r4 + `_skinny4_nosplit(state, layer)` (r17's skc_info[layer]
is always a dict, so a failed layer reads split 1 and falls back) in both run() wrappers, configs_for chained to a saved
`_skinny4_prev_configs_for`, `_h` -> `_skinny4_h`, header notes (no EL 12 instance compiled); all 15 raw CUDA strings
byte-identical (checked; 33 changed lines). check_entry 134/134; exact on both split sets (the frozen sk_r4 fails exactly
the two routes: qkv_gate m16 52/52 and 100/100 split weights wrong, pooler m32 129/129 and 152/152). skinny's tool
`kernels/lab/skinny/exact_check.py` (one-hot rows over escape columns, any entry, ref / seed / split sets). Not merged:
`sk_r4xg.py` (qkv_gate m17-32 row-block pairs dealt round-robin: -0.28 us mean over five comparisons, ~+0.07% of score,
below the merge rule's 0.15%): round 5. skinny ~$11 of $25; open: xsq's first multiply waits ~3.3 us while a plain read in
the same grid gets data at 1.0 us.
`staging/build_r18d.py` -> `r18d_round4.py` (11,055 lines) -> `r18df_round4.py` (18 modules): routing = the union of the
three sections (0 of 5,120 mismatches) and identical to r18c's (the guards are run-time checks); raw CUDA strings identical
to r18c's; 54 changed lines (guards, comments, docstring). Running: check_entry r18df; `staging/exact_sweep.py` on r18df
with ref, seed4242, stress, splitsparse, splitdense.
17:39: check_entry r18df **134/134** (`results/check_20261029_173919_r18df_round4.json`); load + prepare 23.9 s with the fold's
modules cached (their sources are r18cf's, byte for byte). The sweep's first launch died at once (macOS has no `timeout`);
relaunched without it (the Modal function's own limit is 900 s).
17:41: exactness sweep of r18df (`results/exact_20261029_174101_r18df_round4.json`, entry sha1 a5dc0835): **880 passes, 0
mismatches or gaps, 0 errors** (5 weight sets x 4 BF16 layers x 22 m x eager + graph; every column of K). The split sets
carry qkv_gate split 46 / 92 and pooler 125 / 145 (the reference, seed4242 and stress sets 0): the guarded routes are exact
where the unguarded r18bf failed 32 passes. Controls (escape values zeroed): 2,661 / 4,559 / 2,661 outputs wrong, so the
sweep sees a lossy path. okc check of r18df running.

## 2026-10-29 17:46 r18df (r17 + tl_r4 + c_r4g + sk_r4g) on the real judge: **x1.4535** (r18af x1.4308, r17f x1.4078)
okc check -> job 0c002f9b6d3f41ad (`results/okc_check_r18df_round4.json`), x1.4535 CI [1.432, 1.475], 9/9, no flags, 235 s run
(18 modules). 2 of 20 checks used on 29 Oct. Against r18af (okc_cmp.py): qkv_gate m16 10.75 vs 11.56 (-0.80, sk_r4g), pooler
m16 14.30 vs 15.05 (-0.75, c_r4g's 12-bit patch planes), unpooler m32 17.26 vs 17.91 (-0.65, c_r4g's escape warp), pooler m32
17.38 vs 17.85 (-0.47, sk_r4g); identical code moved -0.47..+0.61 us (router m128/m256 -0.36/-0.47, qkv_gate m128 +0.61):
the judge's per-shape noise. x1.4535 would rank #262 of 1,309 (board 15:12; x1.4308 #276). Scoreboard rebuilt from this
run (`harness/scoreboard.py results/okc_check_r18df_round4.json --entry staging/r18df_round4.py`): x1.4535, x1.543 with
every shape at its 16-bit target. r18df is the round-4 candidate: 134/134, the five-set exactness sweep clean, the real
judge 9/9. Not submitted: Raj decides; verification workflow 3 (c_r4f, whose guarded copy c_r4g is in r18df) still running.

## 2026-10-29 17:59 Raj: "Yes, submit r18df" (asked: submit r18df once the last review comes back clean)
Verification workflow 3 (c_r4f and r18cf), four of five reports in, synthesis pending: measurement holds with caveats
(replacing c_r4 by c_r4f adds ~+0.21%, +0.15..+0.28%, not the claim's +0.55% against r17); correctness, rules + merge and the
sweep refute the FROZEN c_r4f / r18cf on one point only, the split-escape loss already fixed in r18df: c_r4f's unpooler
m17-32 escape warp (esc_warp zeroes corr at c_r4f.py:9182, sums at 9231, adds once at 9241; the gate at 9683 never read
skc_info's split) and skinny's cw2s / cpxh. The sweep of r18cf (2,056 one-hot passes) found it on NATURAL held-out seeds:
12003 (unpooler W[7973,386] = 6.05e-12: one output 0.47% low at m17/24/31/32), 18230 (qkv_gate W[2201,3329] = 1.15e-11, cw2s
at m9-16), 6855 (pooler W[2442,4477] = -1.34e-11, cpxh). Not yet submitted: sweeping r18df on seeds 12003, 18230, 6855 first.
18:02: r18df on the natural seeds (`results/exact_20261029_180038_r18df_round4.json`, staging/exact_sweep.py): seeds 12003,
18230, 6855, **528 passes, 0 mismatches** (seed 18230 qkv_gate and seed 6855 pooler report split 1 in r10's cmp format;
the guarded routes fall back and are exact; seed 12003's unpooler, wrong on r18cf's c4ex, is exact). Workflow 3's
synthesis: c_r4f and sk_r4 MERGE AFTER FIX = c_r4g / sk_r4g, already in r18d/r18df ("treat r18d/r18df as the round-4
merge"; fold(r18d) == r18df byte for byte); do not check or submit r18b/bf/c/cf. Its one pre-submit gate: the natural
seeds plus tabheavy / tabheavy2 (c12p table entries and the overflow fallback), graph replays on deep-copied state, and
c4ex / c12w2 controls. Running it with the verifier's own script, copied to `staging/exact_sweep3.py` (OKC_SWEEP_ENTRY).
okc's content_hash is not the raw file's sha256 (r18af: raw 3284b97f vs 55024cc3; r18df: raw 4ecbf32f vs 9b1067c7);
r18df's mtime (17:38) is before its okc check (17:41), so the checked bytes are the file's.
18:05: workflow 3's pre-submit gate on r18df (`results/exact3_20261029_180439_r18df_round4.json`, staging/exact_sweep3.py):
**952 passes, 0 mismatches, 0 errors**: natural seeds 12003 / 18230 / 6855 (skc split 1 on unpooler / qkv_gate / pooler;
the guarded routes fall back, exact), tabheavy / tabheavy2 (skc splits on every layer: 72 / 256 / 128 / 256), 440 eager +
440 graph + 72 graph replays on deep-copied state; all seven controls fail (skc escapes zeroed on qkv_gate m16 2,580,
pooler m32 4,531, unpooler m32 / c4ex 3,277; cmp qkv_gate m8 2,580; c11 pooler m8 452,118; c12p patch words zeroed on
pooler m16 4,520 and unpooler m16 3,270). Raj's condition (the last review clean) is met: `okc submit
staging/r18df_round4.py` started.

## 2026-10-29 18:10 SUBMITTED (Raj): r18df on the board at **x1.4415**, #274 of 1,330
`okc submit staging/r18df_round4.py` -> job a097f5207d444aa7 (`results/okc_submit_r18df_round4.json`), mode run, passed,
x1.4415 CI [1.420, 1.463], 9/9, no flags, 234 s; duplicate_of none (a fresh measurement of the same content_hash 9b1067c7
that the check read at x1.4535: one run's noise, ~0.8% apart). Board 18:09 (`problem/board_20261029_180939.json`, 1,330
entries): VizuaraAI #274 at 1.4415, attempts 1 (our first scored run on this problem); #1 1.637 (two entries), then 1.600,
1.597, 1.593. 1 of 10 scored runs and 2 of 20 checks used on 29 Oct. Scoreboard rebuilt from the board run (x1.4415; x1.535
with every shape at its 16-bit target). lab/README.md's entry line updated.
Round 4 in all: r17f x1.4078 (check) -> r18df x1.4535 (check) / x1.4415 (board): tile's tl_r4 (cuBLASLt configs on W^T,
32-256 tokens) ~+1.8%, compress's c_r4 -> c_r4g (12-bit patch planes at 9-16 tokens, unpooler m17-32 escape warp) ~+0.7%,
skinny's sk_r4g (qkv_gate m9-16 over clusters of 3, pooler m17-32 escape warp) ~+0.33%; gemm (wgmma at 128/256, 12-bit
at 128, router) and measure (judge model, merge test, first-data latency) no kernels but the round's tools and limits.
The split-escape loss in the escape-warp kernels was caught by verification workflow 2's one-hot sweep and guarded
before anything was submitted. Modal round 4: ~$12 compress, ~$11 skinny, ~$8.5 tile, ~$5 gemm, ~$6 measure, ~$5
coordinator and verifiers.
18:44: every researcher and verifier done (compress's last notice was a stale background job). Byte copies for round 5:
`kernels/r18_round4.py` = staging/r18d_round4.py (the unfolded base), `kernels/r18f_round4.py` = staging/r18df_round4.py
(the submitted bytes, job a097f5207d444aa7); their builder stays staging/build_r18d.py.

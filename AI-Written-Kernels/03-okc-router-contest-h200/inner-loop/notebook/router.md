# router notebook (the router)

Entries newest last, in the format of `lab/README.md`.

## 2026-10-28 10:20 Round 1 plan: what r10's router pays for, and the four kernels that test it
Hypothesis: (1) At 1-32 tokens about 1.7 µs of r10's 5.6-6.3 µs is the cluster reduction itself, not bandwidth:
r10's unpooler at 1 token streams the same 8.4 MB as the router with a plain 64-block kernel (`proj_cta`, no
cross-block step) in 3.87 µs, against 5.57 µs for the router's cluster kernel. The reduction does two full
`cluster.sync()`s, and its remote reads `for r < S: t += map_shared_rank(part, r)[e]` are a dependent chain of S
DSMEM round trips (S is a runtime value, so nothing overlaps). measure's first profile agrees: r10's router reads at
1.26 TB/s, 19% of its stalls on the barrier (used: measure 10:05). (2) At 128/256 tokens r10 still runs 16-row blocks
whose warps split k, so every block reads its own x and W is re-read by every 32-token group: about 67 MB (m128)
and 134 MB (m256) of L2-to-SM traffic for 10-13 MB of data. A block that owns 64 W rows x 64-128 tokens, with x
staged once in shared memory, moves 25-34 MB, and the 1.1-2.1 GFLOP of hi + lo is ~1.7-3.5 µs of mma.sync on 128 SMs.
Prediction: 1-32 tokens ~4.0-4.5 µs (from 5.6-6.3); 128 tokens ~5 µs (from 10.6); 256 tokens ~6 µs (from 14.7).
Experiment: `kernels/lab/router/rt_v1.py` (router only, for `harness/sweep.py`), four paths in one module:
- `cluster`: r10's `router_cluster`, copied verbatim, so every sweep has the baseline in the same container.
- `stream`: diagnostic, a plain grid that only reads the 8.4 MB of packed hi + lo (wrong output): the floor of this
  harness for 8.4 MB, at five grid shapes.
- `rt`: new cluster kernel. Warps own 16 rows each (WR) and/or split k (WK); x comes from global like r10 (XS 0) or is
  copied once per block into shared memory by `cp.async` after W's loads are issued (XS 1; skinny's and the
  coordinator's note that "the x copy delayed W" is why W goes first). One cluster barrier, arrived at the start and
  waited at the end (so its latency hides behind the loads). Then every warp pushes its float4 partials straight from
  registers with `st.async ... mbarrier::complete_tx` into the owning block's shared memory, and each block waits on
  its own mbarrier, sums its slice and writes it: no second cluster barrier, no serial remote loads. `mode 1` skips
  the reduction (timing probe, wrong output).
- `fm`: the FP32 weights as given, FP32 FMAs on CUDA cores, R rows per block and all of k: no cross-block reduction at
  all (exact, like SGLang's own FP32 path at <= 8 tokens). Only sensible at 1-8 tokens (x is re-read by every block).
Command: `MODAL_PROFILE=rajatdandekar python3 harness/sweep.py lab/router/rt_v1 --only router --pairs 6`.

## 2026-10-28 10:40 Sweeps 1-2: the reduction was the small-m problem; the 128/256-token tile is still slow
Experiment: `rt_v1.py` and `rt_v2.py` (same paths; v2 re-tunes the winners, adds an x ring `NS`, deeper W prefetch
and blocks small enough for two per SM), `harness/sweep.py lab/router/rt_v{1,2} --only router --pairs 6`, results
`results/sweep_20261028_100530_lab_router_rt_v1.json`, `results/sweep_20261028_101355_lab_router_rt_v2.json`.
Sweep-style times (the sweep subtracts its measured replay cost, 5.1-5.3 µs, so these read ~0.8 µs lower than judge
times; compare within a column, r10's kernel ran in the same container):

| m | SGLang | r10 cluster | best new (v2 run) | config | stream floor | no-reduce probe (v1) |
|---|---|---|---|---|---|---|
| 1 | 9.3 | 4.78 | **2.54** | fm R2 WPC32 (FP32 FMA, 2 rows a block) | 2.46 | 2.89 |
| 8 | 25.0 | 4.79 | **3.57** | rt G4 WK4 MTW1 (S 8, 128 blocks x 4 warps) | | 3.28 |
| 16 | 13.7 | 5.12 | **4.05** | rt G4 WK8 MTW2 (S 4, 64 x 8 warps) | | 3.59 |
| 32 | 14.3 | 5.33 | **4.67** | rt G4 WK2 MTW4 (S 16, 256 x 2 warps) | | 4.11 |
| 128 | 15.4 | 9.50 | 10.15 | rt G8 WK1 WR4 MTW8 XS NB3 | 2.32 | |
| 256 | 16.2 | 13.58 (r10's Triton) | 15.66 | rt G8 WK1 WR4 MTW16 XS NB3 NS3 | | |

- The stream kernel (a plain grid that only reads the 8.4 MB) takes 2.32-2.55 µs sweep-style, ~3.3 judge-style: the
  router's 3.0 µs target is below what a pure read achieves in this harness.
- 1 token: no cross-block step at all wins. FP32 FMA with 1-2 rows per block and 16-32 warps splitting k is within
  0.1 µs of the stream floor. It is exact (the FP32 weights as given), so the probe rows are exact too.
- 8-32 tokens: the one-barrier st.async reduction costs 0.15 µs at 8 tokens over the no-reduce probe, against ~1.5 µs
  for r10's reduction (r10 minus probe). It grows with the partial's size (~0.6-1.1 µs at 32 tokens).
- Occupancy (printed by the kernels): a cluster of 16 fits only 7 times at one block per SM, 14 at two; clusters of 8:
  15 at one block per SM. v1's large-m grids of 8 clusters therefore ran in two waves.
- Ruled out at 128/256 tokens: the second wave (v2 fits 14 clusters, no change), W prefetch depth (NB 2-4, no
  change), x ring vs whole slice (no change). Both stay at ~10% of mma.sync peak and ~1 TB/s from DRAM, so the stall
  is elsewhere. Next: Nsight Compute on the v2 best configs (`kernels/lab/router/prof_rt2.py`).
- Negative: x in shared memory for 8-32 tokens (two row warps sharing x) lost to x from L1 (5.0-9.7 vs 3.4-4.9).

## 2026-10-28 10:50 Profile at 128/256 tokens: the cluster of 16 is the problem, not the instruction
Experiment: `harness/profile.py lab/router/prof_rt2 r10_cluster --only m128:router,m256:router,m32:router,m1:router
--no-timeline` (used: measure's profiler, 10:05; `prof_rt2.py` loads rt_v2 and runs its best config per shape).
Result `results/prof_20261028_101611_lab_router_prof_rt2+r10_cluster.json` and the two `.csv` raw pages.
Measured (ncu, one judge-style replay; columns from the raw page):

| shape | kernel | ncu µs | DRAM GB/s | tensor active avg / max SM | warps active avg / max SM | top stalls |
|---|---|---|---|---|---|---|
| m1 | fm<2,1,32> | 5.02 | 1674 | - | 30.5 / 33.4 | long_scoreboard 58%, barrier 24% |
| m32 | rt<4,2,1,4> | 6.53 | 1368 | 6% / 10% | 4.6 / 7.5 | long_scoreboard 53%, wait 16% |
| m128 | rt<8,1,4,8,XS> | 11.87 | 885 | 13.5% / 27.9% | 4.7 / 12.1 | long_scoreboard 32%, wait 28% |
| m256 | rt<8,1,4,16,XS,NS3> | 17.28 | 731 | 18.5% / 38.2% | 4.7 / 12.5 | wait 32%, long_scoreboard 22% |
| m128 | r10 router_cluster<4,1,8> | 11.36 | 925 | 15% | | long_scoreboard 45% |
| m256 | r10 fill + Triton _xwt | 2.05 + 14.34 | 897 | 15% | | long_scoreboard 35% |

Conclusion: the busiest SM does twice the average SM's tensor work. A cluster of 16 can be placed on only 7 of the
H200's 8 GPCs (the kernels' own `cudaOccupancyMaxActiveClusters`: 7 at one block per SM, 14 at two; clusters of 8:
15 = 7 x 2 + 1, so one GPC is small), so a grid of 8 clusters always puts two on one GPC, and that GPC sets the time,
while every other SM runs 4 warps, one per scheduler, latency-bound. r10's large-m kernels sit at the same ~11 µs.
Next: no clusters at 128/256 tokens.

## 2026-10-28 11:05 rk and rkw: k split over plain blocks, partials summed by a second kernel
Hypothesis: without clusters any grid shape uses all 132 SMs; a block of 64 rows x 64-128 tokens over 1/16-1/32 of k
writes its FP32 partial to an L2-resident workspace (2-8 MB) and a 256-thread kernel adds the k slices. Programmatic
dependent launch (PDL) should hide the second launch.
Experiment: `rt_v3.py` (`rk`: W in registers, NB groups in flight) and `rt_v4.py` (`rkw`: all of a block's W and x
copied to shared memory by cp.async before any math, 165-199 KB, one block per SM). `pdl` 0 = plain launch, 1 =
trigger at the start of kernel 1, 2 = trigger after its main loop. Sweeps `results/sweep_20261028_102106_lab_router_rt_v3.json`,
`results/sweep_20261028_102517_lab_router_rt_v4.json` (`--only m128,m256 --pairs 6`; sweep-style µs):

| m | r10 | rt (v2 cluster) | rk best | rkw best |
|---|---|---|---|---|
| 128 | 9.45-9.52 | 10.14 | 8.82 (G8 WK1, pdl 2) | **7.66** (G8 WR4 MTW8 MI8, pdl 2) |
| 256 | 13.50-13.52 (Triton) | 15.58 | 11.74 (v3) / 12.59 (v4), G4 WK2 MTW16 NB3, pdl 0 | **12.44** (G4 WR8 MTW16 MI4, pdl 0) |

Conclusion: dropping the cluster and putting the whole W slice in flight at once (rkw) is what moved 128 tokens
(-1.8 µs vs r10). PDL with the trigger at kernel start hurt by 1.2-2.6 µs (pdl 1 vs 0); with the trigger after the
main loop it helped at 128 tokens (7.66 vs 8.16) and not at 256. More warps per block (16 instead of 4-8) and MI 8
vs 4 made little difference. Still ~3x the floor at 128-256 tokens: the 8-16 MB of workspace and L2 traffic and one
DRAM round trip per block remain; wgmma (gemm's g1_wgmma, once it works) or TMA multicast of x would be next.
The same rk configuration moved 7% between two containers (11.74 vs 12.59) at 256 tokens: only the paired judge
run below counts.

## 2026-10-28 11:35 Round-1 deliverable `kernels/lab/router/router_r1.py`, paired with r10 (15 pairs)
Experiment: `router_r1.py` is r10_cluster for every layer (its extension compiled as `okc_router_r10base_v1`) with
the router replaced (`okc_router_rx_r1`): `fm` at 1 token, `rt` (one-barrier st.async cluster) at 2-32, `rkw` (no
cluster, W + x in shared memory, k split, PDL sum kernel) at 33+. Built by `kernels/lab/router/build_entry.py` from
r10_cluster.py and rt_v4.py (rebuild after changing its lists). `CONFIG` (router rows):
1: fm (R2, 32 warps); 8: rt (G4 WK4 MTW1, S 8); 16: rt (G4 WK8 MTW2, S 4); 32: rt (G4 WK2 MTW4, S 16);
128: rkw (G8 WR4 MTW8 MI8, grid 16x4x2, pdl 2); 256: rkw (G4 WR8 MTW16 MI4, grid 32x2x2, pdl 0). Any other m maps
to the nearest scored size's kernel (`default`); `configs_for` adds three candidates for harness/sweep.py.
Command: `harness/judge.py lab/router/router_r1 r10_cluster --only router --pairs 15`, result
`results/20261028_103025_lab_router_router_r1+r10_cluster.json`. All nine tests pass; every timed call checks (30/30).
Measured (judge-style µs; speedup over SGLang with its 95% interval):

| m | SGLang | r10 | router_r1 | router_r1 × (CI) | r10 × (CI) | saved |
|---|---|---|---|---|---|---|
| 1 | 10.10 | 5.48 | **3.43** | 2.941 (2.904-3.005) | 1.844 (1.826-1.858) | 2.05 |
| 8 | 26.02 | 5.60 | **4.28** | 6.073 (5.935-6.127) | 4.662 (4.598-4.711) | 1.32 |
| 16 | 14.82 | 5.83 | **4.87** | 3.043 (3.023-3.107) | 2.539 (2.484-2.569) | 0.96 |
| 32 | 15.02 | 6.19 | **5.32** | 2.825 (2.778-2.885) | 2.420 (2.393-2.476) | 0.88 |
| 128 | 16.27 | 10.30 | **8.64** | 1.883 (1.871-1.931) | 1.571 (1.561-1.574) | 1.66 |
| 256 | 17.15 | 14.28 | **13.42** | 1.278 (1.262-1.288) | 1.210 (1.189-1.223) | 0.86 |

Router loads alone: 2.679x SGLang vs r10's 2.156x. With the scoreboard's other 24 shapes unchanged, the entry would go
from 1.261x to ~1.293x (estimate across runs; the coordinator's merged run decides). Router time above target per
decode step: 307 -> 214 µs. 1 token is now 0.5 µs from target (and ~0.1 µs from this harness's pure-read floor);
128/256 tokens hold 80% of what is left.
Ruled out this round: r10's second cluster.sync and serial DSMEM reads (the whole 1.5 µs is recoverable); clusters of
16 for big blocks (7 GPCs only); x in shared memory below 33 tokens; deeper register prefetch of W at 128/256 tokens
(NB 2-4); an x ring vs the whole slice; 16 warps vs 4-8 a block; PDL triggered at kernel start (hurts 1-2.6 µs).
Next: (1) 128/256 tokens, wgmma with W from registers or shared memory and a TMA multicast of x across a cluster of
row blocks (gemm's `g1_wgmma.py` once their notebook calls it working), and a cheaper k reduction than the 4-8 MB
workspace (2 CTAs a tile through DSMEM, clusters of 2 fit everywhere); (2) 8-32 tokens, the rt reduction over a
cluster of 2-4 (smaller clusters pack the small GPC) or no cluster with rows of 4-8 per block; (3) an `okc check` of
router_r1 by the coordinator, since the 1-token shapes read up to 6% high in our harness.
Modal this round (rajatdandekar): 1 CPU compile check, 4 sweeps (~5-8 min each), 1 profile (32 s GPU), 1 paired judge
run (199 s wall): about 30 H200-minutes, ~$2.5 of the $25.

## 2026-10-28 12:05 Round 2: one kernel at 128/256 tokens (rkb), and why wgmma is not the next lever there
Brief (coordinator 11:45): r11_router (= router_r1) scored x1.2743 on the real judge; router judge times m1 3.79,
m8 4.62, m16 5.22, m32 5.55, m128 8.52, m256 13.56 us. Read since: gemm 10:10-10:35 (wgmma + TMA mainloop at
4.2-4.4 TB/s; ~2 us before the first stage lands; st.async push ~1 us per 32 KB a CTA; output writes ~42 GB/s an SM;
cluster occupancy 66 of 2, 30 of 4, 15 of 8 at one CTA per SM), measure 10:25-10:45 (each extra kernel in a graph
~1.1 us; exchange rate +0.39% a us at 1/8 tokens ... +0.17% at 256; weight placement moves one file's shape by up to
5%, hence claim runs list each file twice), skinny 10:45 (TMA and ld.global share one per-SM request path).
Hypothesis: the PDL-launched sum kernel of rkw costs ~1 us of the 128/256-token times (measure's per-kernel cost), so
the same blocks finishing the sum themselves save ~1 us. rkb: every block writes its FP32 partial to the workspace
(`st.global.cg`), fences, takes a ticket on its tile's counter, waits for the next multiple of KS (the grid is
co-resident: 128 blocks of ~200 KB, one per SM, checked on the host against SMs x blocks per SM, else rkw), then
finishes 1/KS of the tile from L2 (`ld.global.cg`). Counters are never reset; one array per variant keeps them aligned.
Experiment: `kernels/lab/router/rt_v5.py`, `harness/sweep.py lab/router/rt_v5 --only m8,m16,m32,m128,m256 --pairs 8`,
`results/sweep_20261028_105108_lab_router_rt_v5.json` (sweep-style us; r11's own kernel in the same container):

| m | r11 kernel | rkb, r11's tile | rkb, W read once (64 rows x all tokens x 256 k) |
|---|---|---|---|
| 128 | rkw 7.75 | **7.49** | 7.93 |
| 256 | rkw 12.48 | **12.01** | 12.55 / 12.58 (MI 2 / 4) |

Also in that run, 8-32 tokens: r11's configs stayed best (m8 3.48, m16 3.87, m32 4.34); clusters of 4 with 16 warps
(3.80 / 4.53), of 16 with 2-4 warps (3.64), and S 8 at 32 tokens (8.03-10.05) all lost.
Conclusion: one kernel saves 0.26 us (128) and 0.47 us (256), less than the 1.1 us a kernel costs in measure's
calibration (PDL had already hidden part of it). The data says the 256-token shape is data-bound, not math-bound:
every block shape that fills 128 SMs moves ~320 KB through each SM (W + x in, FP32 partial out and back in; e.g.
128 x 128 x 256 k: 128 + 64 + 64 + 64 KB; 64 x 256 x 256: 64 + 128 + 64 + 64), and at the 55-77 GB/s an SM that
skinny and gemm measured that is ~4-6 us plus ~2 us to the first byte, before any math. wgmma would shorten the
~2-3 us of mma.sync that already overlaps the loads, so I am not porting gemm's wgmma mainloop this round.
Next: at 32 tokens the same per-SM count says x is the excess (r11: 64 KB of W + 64 KB of x an SM, against 64 KB at
1 token): warps owning 32 rows (rt2, NBW 2) halve x's re-reads without shared memory.

## 2026-10-28 11:31 After the outage: the void claim run, the rt_v6 sweep, and router_r3 (rkb on r12) claimed
(Times from here on are the wall clock; the 12:05 label above was written at ~10:55.)
Hypothesis: (a) the rt_v6 sweep tests my 12:05 Next, warps owning 32 rows (rt2, NBW 2) so x is re-read 8 times
instead of 16 at 8-32 tokens; (b) rkb (one kernel at 128/256 tokens, rt_v5) keeps its 0.26 / 0.47 us when built on
r12 with its CUDA in its own namespace.
Experiment:
- Void: `results/20261028_105719_lab_router_router_r2+r11_router+...json`. router_r2 ran all six shapes in both
  listings (m128 8.56 / 8.85, m256 13.24 / 13.10 judge-style us), but r11_router died at capture (32, router) with
  CUDA_ERROR_INVALID_CLUSTER_SIZE: router_r2's module (`okc_router_rx_r2`) carried r11's launcher templates under the
  same mangled names, so the process-wide `static bool ready` was already true for r11's 16-CTA rt kernel and its
  NonPortableClusterSizeAllowed attribute was never set (round2_brief). No same-container comparison exists: no claim.
- `results/sweep_20261028_105714_lab_router_rt_v6.json` (sweep-style us, 6 pairs; r11's rt in the same container).
- `kernels/lab/router/build_r3.py` -> `router_r3.py` = r12_round1.py byte for byte + module `okc_router_rx3_v1`
  (rt_v6's CUDA from "PTX helpers" to the end of rkb, unchanged but for the first-launch prints, inside
  `namespace rtr3`, global forwarder `r3_rkb`); CONFIG router 128 -> rkb (G8 WR4 MTW8 MI8), 256 -> rkb (G4 WR8
  MTW16 MI4); any m > 32 maps by ROUTER_R3_BOUNDS (rkb falls back to rkw when the grid is not co-resident).
  `harness/check_entry.py lab/router/router_r3`: **134/134 pass** (`results/check_20261028_113058_lab_router_router_r3.json`).
  Claim: `harness/judge.py lab/router/router_r3 r12_round1 lab/router/router_r3 r12_round1 --only router --pairs 15`
  -> `results/20261028_113057_lab_router_router_r3+r12_round1+lab_router_router_r3+r12_round1.json` (85 s wall).
  Nine tests pass for all four listings; every timed call checks (30/30); nothing errored.
Measured (rt_v6 sweep, sweep-style us):

| m | r11 rt | rt2 G1 WK8 | rt2 G2 WK4 | rt2 G2 WK8 |
|---|---|---|---|---|
| 8 | **3.66** | | 4.32 | 3.78 |
| 16 | **4.01** | 6.09 | 4.67 | 4.53 |
| 32 | **4.47** | 8.19 | 6.36 | 5.86 |

Claim run (judge-style us = ours_us_judge; x = speedup_judge; CI = judge.py's 95% interval on the 4.4-us speedup):

| m | SGLang | r12 #1 / #2 | router_r3 #1 / #2 | router_r3 x (CI) #1 | router_r3 x (CI) #2 |
|---|---|---|---|---|---|
| 128 | 16.26 | 8.85 / 8.75 | **8.67 / 8.68** | 1.878 (1.858-1.937) | 1.873 (1.897-1.921) |
| 256 | 17.53 | 13.85 / 13.76 | **13.10 / 13.10** | 1.337 (1.335-1.359) | 1.338 (1.338-1.362) |
| 1, 8, 16, 32 (same code) | | 3.59-3.74, 4.37-4.68, 5.05-5.09, 5.62-5.70 | 3.72-3.86, 4.52-4.56, 4.94-5.00, 5.61-5.63 | | |
| router loads (judge-style) | | x2.620 / x2.569 | x2.620 / x2.618 | | |

Conclusion: (a) rt2 loses everywhere, worst with one group a warp (G1): halving x's re-reads is not what limits
8-32 tokens, and doubling a warp's W in flight (NBW 2) while halving the warps that stream W costs more; with
rt_v5's runs (clusters of 4 and 16, more warps, S 8 at 32 tokens all lost) r11's rt configs stand at 8-32 tokens.
(b) rkb on r12 holds: m256 -0.70 us in both listings, CIs apart (x1.337 vs x1.268-1.274); m128 -0.13 us, inside
the noise. Worth about +0.15% of score; the 1-32 token rows are identical code and moved by up to 0.27 us (m1),
the noise floor of a single shape. The namespaced module and r12's modules load together without error.
Next: where rkb's 8.7 / 13.1 us go at 128 / 256 tokens (floor-ish pure read of 10.5 / 12.6 MB: ~4.2 / ~4.8 us,
measure's stream study): per-block phase stamps (first group landed, all landed, math done, partial stored,
all k slices arrived, end) and three probes (no math, no loads, no reduction), then a kernel that removes the
largest phase.
Modal (round 2 so far): rt_v5 sweep, rt_v6 sweep, the void claim (108 s), this check (~4 min) and claim (85 s):
about 25 H200-minutes, ~$1.9 of the $25.

## 2026-10-28 11:39 Where rkb's time goes at 128/256 tokens: per-block stamps and probes (rt_v7)
(rt_v8's source and router_r4's CUDA cite this entry as "router.md 11:50".)
Hypothesis: my 12:05 entry called the 256-token shape data-bound (~320 KB through each SM). If so, a no-math probe
should run nearly as long as the full kernel, and the last group of W and x should land just before the math ends.
Experiment: `kernels/lab/router/rt_v7.py` (module `okc_router_rt_v7`): rkb unchanged plus `rkbt`, the same kernel
with `%globaltimer` stamps per block (loads issued, each 64-k group visible, partial stored + fenced, all k slices
of the tile arrived, end) and probes (mode 1 no math, 2 no loads, 4 no cross-block wait, 3 = 1 + 2). New tool
`kernels/lab/router/phase.py` (judge-style graph time per config: median of 40 replays after the 1 GiB read minus
2 one - two; stamps from 10 eager calls after the same read; per column the median and max over blocks, us from the
first block's start). Result `results/phase_20261028_113450_lab_router_rt_v7.json` (log `router_phase_v7.log`).
Measured (us; stamps median / max over the 128 blocks; rkbt carries ~0.6-1.1 us of stamping cost):

| m, kernel | judge-style | loads issued | group 0 | last group | partial stored | all arrived | end |
|---|---|---|---|---|---|---|---|
| 128 rkb (G8 WR4 MTW8) | 8.62 | | | | | | |
| 128 rkbt full | 9.73 | 2.72 / 2.82 | 2.74 / 2.82 | g7 5.65 / 5.74 | 7.23 / 7.33 | 7.87 / 8.00 | 8.61 / 8.77 |
| 128 no math | 8.24 | 2.69 / 2.78 | 2.70 / 2.78 | 4.74 / 4.83 | 5.68 / 5.89 | 6.40 / 6.58 | 7.12 / 7.31 |
| 128 no loads | 7.02 | 0.16 / 0.26 | 0.18 / 0.26 | 3.07 / 3.14 | 4.58 / 4.69 | 5.25 / 5.38 | 5.98 / 6.14 |
| 128 neither | 3.87 | | | 0.38 / 0.48 | 1.34 / 1.41 | 2.14 / 2.34 | 2.88 / 3.06 |
| 256 rkb (G4 WR8 MTW16) | 12.80 | | | | | | |
| 256 rkbt full | 13.44 | 2.21 / 2.91 | 2.34 / 2.94 | g3 6.26 / 7.06 | 9.66 / 10.29 | 10.61 / 10.85 | 12.10 / 12.37 |
| 256 no math | 10.91 | 2.22 / 3.01 | 2.42 / 3.09 | 5.02 / 5.18 | 7.52 / 7.95 | 8.30 / 8.54 | 9.73 / 10.06 |
| 256 no loads | 10.90 | 0.13 / 0.21 | 0.14 / 0.22 | 3.94 / 4.03 | 7.46 / 7.82 | 8.22 / 8.45 | 9.68 / 9.95 |
| 256 neither | 6.26 | | | 0.32 / 0.38 | 2.94 / 3.20 | 3.62 / 3.86 | 5.10 / 5.38 |

Conclusion: my 12:05 call was wrong in its split. Three costs of similar size, in series:
1. The math. With data in place (no-loads probe) a 64-k group takes 0.43 us at 128 tokens (64 rows x 64 tokens,
   4 warps) and ~1.2 us at 256 (128 x 128, 8 warps): mma.sync at 30% and 43% of the tensor peak. In the full kernel
   group i+1 becomes visible one math step after group i (0.4-0.5 us apart at 128, 1.2-1.5 at 256) while the
   no-math probe has all data in by 4.8 / 5.2 us: the math sets the pace, ~1 us (128) and ~3 us (256) past the data.
2. Getting the data in: issuing 192 KB of cp.async a block takes 2.6-2.8 us (back-pressure; the first group is
   ready when the issue loop ends); the last byte lands at ~4.8 / 5.2 us, ~40 GB/s an SM.
3. The k reduction through L2: in the neither probe, storing the FP32 partial and fencing costs 1.2 us (16 KB a
   block, 128 tokens) and 3.0 us (64 KB, 256), the wait for the tile's slowest block 0.7-0.9, and reading the KS
   slices back 0.7 / 1.5 us: 2.6 us at 128 and ~5 us at 256 tokens of pure epilogue.
Next: (1) wgmma for the math (rt_v8 `rkg`: same grid, loads and epilogue as rkb; one warpgroup per 64 rows, A = W
pre-swizzled, B = x swizzled as it is copied), expected ~1 us (128) and ~2.5-3 us (256) off; (2) then a cheaper k
reduction (pairs of CTAs adding halves through DSMEM before the L2 workspace).

## 2026-10-28 11:44 wgmma in rkb's place (rkg, rt_v8) and router_r4 on r12
Hypothesis: with the math on wgmma (~85% of the tensor peak instead of 30-43%) it hides under the data, so the
last group's math ends ~1 us (128 tokens) and ~2.5-3 us (256) earlier; the epilogue is unchanged.
Experiment: `kernels/lab/router/rt_v8.py` (module `okc_router_rt_v8`, built with -gencode sm_90a): `rkg<NWG, NT, G>`
keeps rkb's grid, cp.async loads (all groups up front), workspace and per-tile counter; W is repacked in prepare as
[N/64][K/64][hi, lo][64 rows][64 k] tiles with the 128-byte swizzle (chunk c of row r at c ^ (r % 8)), x is swizzled
the same way as cp.async copies it (then `fence.proxy.async`), and each warpgroup issues 8 wgmma m64nNTk16 a 64-k
group (4 k steps x hi, lo) with A = W and B = x read from shared memory, using gemm's descriptor (`desc_sw128`) and
wgmma wrapper from r12's okc_gemm_wg_r1 (used: gemm 10:10-10:45). The m64nN accumulator is mma.sync m16n8's tiled
over N/8, so rkb's units, workspace layout and finishing code are unchanged. `phase.py lab/router/rt_v8` ->
`results/phase_20261028_114009_lab_router_rt_v8.json`. All configs exact at m 128/256 and at m 65, 96, 120, 129,
200, 255 (probe rows to 3e-6).
Measured (judge-style us, one container, 40 cold replays; stamps median / max over blocks, us):

| m | kernel (rows x tokens x k a block) | judge-style | last group visible | partial stored | all arrived | end |
|---|---|---|---|---|---|---|
| 128 | rkb (64 x 64 x 512) | 8.70 | | | | |
| 128 | rkg v0 (64 x 64 x 512, m64n64) | **8.16** | 4.61 / 4.77 | 5.87 / 6.00 | 6.48 / 6.64 | 7.23 / 7.42 |
| 128 | rkg v1 (64 x 128 x 256, m64n128) | 8.38 | 3.36 / 3.49 | 5.23 / 5.38 | 5.84 / 6.03 | 7.14 / 7.42 |
| 256 | rkb (128 x 128 x 256) | 13.06 | | | | |
| 256 | rkg v2 (128 x 128 x 256, 2 x m64n128) | **11.55** | 4.94 / 5.26 | 8.08 / 8.43 | 8.78 / 8.96 | 10.30 / 10.54 |
| 256 | rkg v3 (64 x 256 x 256, m64n256) | 11.66 | 4.26 / 4.40 | 7.57 / 7.94 | 8.29 / 8.50 | 10.21 / 10.67 |

Then `kernels/lab/router/build_r4.py` -> `router_r4.py` = r12_round1.py byte for byte + module `okc_router_rx4_v1`
(rt_v8's CUDA, prints stripped, in `namespace rtr4`, forwarder `r4_rkg`): router 33-128 tokens -> rkg v0, 129-256 ->
rkg v2 (both at most 128 co-resident blocks), 1-32 and > 256 -> r12's kernels. `check_entry.py lab/router/router_r4`:
**134/134** (`results/check_20261028_114310_lab_router_router_r4.json`). Claim run
`results/20261028_114328_lab_router_router_r4+r12_round1+lab_router_router_r4+r12_round1.json` (15 pairs, nine
tests pass for all four listings, 30/30 checks everywhere) in a noisy container (r12's two listings differ by 0.8 us
at m1 on identical code):

| m | SGLang | r12 #1 / #2 | router_r4 #1 / #2 | r4 x judge (CI) #1 / #2 | r12 x judge (CI) #1 / #2 |
|---|---|---|---|---|---|
| 128 | 16.3 | 9.10 / 8.82 | **8.51 / 7.70** | 1.923 (1.806-1.977) / 2.034 (1.889-2.000) | 1.831 (1.819-1.876) / 1.850 (1.842-1.903) |
| 256 | 17.8 | 13.96 / 13.66 | **12.57 / 11.33** | 1.453 (1.469-1.499) / 1.536 (1.455-1.561) | 1.273 (1.273-1.304) / 1.292 (1.266-1.314) |

Conclusion: wgmma removes the math from the critical path: groups now land at the data's pace (rkg v0's groups 4-7
0.2-0.4 us apart vs 0.43 us of mma.sync each), and the kernel gains 0.5 us at 128 and 1.5 us at 256 tokens in the
phase run, 0.6-1.1 and 1.4-2.3 us in the claim run (CIs apart at 256 in both listings, at 128 in one). The 64 x 128
tile (W read once) gets its data in 1.3 us sooner but pays it back in a 32 KB partial (store 1.9 us, read 1.3).
What is left is the FP32 partial's trip through L2: ~2.6 us at 128 and ~5.3 us at 256 tokens after the last group.
Next: rkc (rt_v9), the k reduction started in clusters of 2 (each CTA pushes the half of its partial its neighbour
owns through DSMEM, writes one pair sum of its half), halving the L2 bytes both ways.

## 2026-10-28 11:48 rkc: the k reduction started in clusters of 2 (rt_v9); and two row warps sharing x through L1 (rt_v10)
Hypothesis: (a) rkg's epilogue is the FP32 partial's trip through L2 (store + fence, wait, read back); if the two
CTAs of a cluster hold neighbouring k slices and each pushes the half of its partial the other owns through DSMEM
(st.async from registers into the neighbour's receive buffer, counted by its mbarrier: my rt kernel's one-barrier
scheme), each writes and reads half the bytes; clusters of 2 fit 66 at a time, so 128 CTAs still run in one wave.
(b) At 8-32 tokens x is re-read once per 16-row block; with two row warps a block taking x from global (XS 0, never
tried: rt_v1's WR > 1 runs all staged x in shared memory) the second warp's loads hit L1.
Experiment: (a) `kernels/lab/router/rt_v9.py` (module `okc_router_rkc_v2`; the first build, `okc_router_rt_v9`,
failed a static_assert of mine on the receive buffer's size and never compiled), `phase.py lab/router/rt_v9` ->
`results/phase_20261028_114643_lab_router_rt_v9.json`; correct at m 128/256 and 33, 65, 96, 120, 129, 200, 255.
(b) `kernels/lab/router/rt_v10.py` (rt_v6's code, module `okc_router_rt_v10`), `harness/sweep.py lab/router/rt_v10
--only m8,m16,m32 --pairs 8` -> `results/sweep_20261028_114714_lab_router_rt_v10.json`.
Measured (a) (judge-style us, one container; stamps median / max over blocks):

| m | kernel, tile | judge-style | last group | pair sum in | stored | all arrived | end |
|---|---|---|---|---|---|---|---|
| 128 | rkg v0, 64 x 64 x 512 | 8.42 | | | | | |
| 128 | rkc v0, same tile | **8.06** | 4.22 / 4.42 | 4.86 / 4.98 | 5.58 / 5.68 | 6.18 / 6.34 | 6.78 / 6.94 |
| 128 | rkc v1, 64 x 128 x 256 | 8.29 | 3.39 / 3.50 | 4.48 / 4.64 | 5.54 / 5.63 | 6.16 / 6.34 | 7.07 / 7.23 |
| 256 | rkg v2, 128 x 128 x 256 | 11.70 | | | | | |
| 256 | rkc v2, same tile | 11.25 | 4.70 / 5.04 | 6.69 / 7.01 | 8.29 / 8.58 | 8.94 / 9.17 | 10.02 / 10.21 |
| 256 | rkc v3, 64 x 256 x 256 | **10.82** | 4.21 / 4.35 | 6.22 / 6.50 | 7.68 / 7.94 | 8.37 / 8.59 | 9.62 / 9.87 |

Measured (b) (sweep-style us, 8 pairs): m8 r12's rt 3.38, WR2 WK4 3.35, WR2 WK2 3.70; m16 r12's 3.81, WR2 4.05 /
4.39 / 9.46 (512 threads, 504 B of local memory); m32 r12's 4.20, WR2 5.24 / 4.85 / 8.03, WR4 4.84.
Conclusion: (a) rkc gains 0.36 us at 128 and 0.45 (same tile) to 0.88 us (64 x 256 tile) at 256 tokens over rkg in
one container. The exchange costs ~1.5 us at 256 tokens (32 KB a CTA, with the last group's math) and saves ~1.5 us
of store and ~0.3 of read-back; the 64 x 256 tile wins at 256 tokens now because W is read once and the halved
partial no longer punishes its 64 KB tile. Read-back is still 1.25 us for 32 KB: the finish loop keeps only 4 of
its 16 pair-sum loads in flight (unroll 4, one thread a unit at 256 tokens), so it pays ~4 L2 round trips.
(b) Negative: x from L1 shared by two or four row warps loses at 16 and 32 tokens (0.2-1 us) and ties at 8; with
rt2 (12:05 Next, rt_v6) that rules out x's re-reads as the 8-32 token limit. r12's rt configs stand.
Next: rt_v11: rkc with the finish loop fully unrolled (FU) and the CUTLASS-style single fence by thread 0 after the
CTA barrier (FN), then router_r4 on the winner.

## 2026-10-28 11:50 rkc's finish loop fully unrolled (FU) and a single fence (FN) (rt_v11)
Hypothesis: (FU) at 256 tokens one thread finishes a unit and keeps 4 of its 16 pair-sum loads in flight, so the
read-back pays ~4 L2 round trips (1.25 us); all 16 in flight should cut it to ~0.5 us. (FN) one gpu-scope fence by
thread 0 after the CTA barrier (CUTLASS's semaphore pattern; release is cumulative over the barrier) instead of a
__threadfence in all threads might shorten the store phase.
Experiment: `kernels/lab/router/rt_v11.py` (module `okc_router_rkc_v3`; rkc gains template flags FU, FN; FU 0 FN 0
is rt_v9's rkc), `phase.py lab/router/rt_v11` -> `results/phase_20261028_114911_lab_router_rt_v11.json`; all
configs correct, also at m 33, 65, 96, 120, 129, 200, 255.
Measured (judge-style us, one container; stamps median / max):

| m | kernel | judge-style | pair sum in | stored | all arrived | end |
|---|---|---|---|---|---|---|
| 128 | rkg 64 x 64 x 512 | 8.14 | | | | |
| 128 | rkc 64 x 64 x 512, FU0 FN0 | 7.87 | 4.75 / 4.90 | 5.50 / 5.60 | 6.14 / 6.30 | 6.74 / 6.88 |
| 128 | rkc 64 x 64 x 512, FU1 FN0 | **7.81** | 4.77 / 4.83 | 5.52 / 5.60 | 6.18 / 6.34 | 6.75 / 6.91 |
| 128 | rkc 64 x 64 x 512, FU1 FN1 | 7.81 | 4.72 / 4.85 | 4.88 / 5.02 | 6.08 / 6.26 | 6.64 / 6.82 |
| 128 | rkc 64 x 128 x 256, FU1 FN1 | 7.87 | 4.45 / 4.64 | 4.70 / 4.94 | 6.11 / 6.26 | 6.77 / 6.94 |
| 256 | rkg 128 x 128 x 256 | 11.28 | | | | |
| 256 | rkc 64 x 256 x 256, FU0 FN0 | 10.70 | 6.21 / 6.53 | 7.65 / 7.84 | 8.27 / 8.45 | 9.50 / 9.76 |
| 256 | rkc 64 x 256 x 256, FU1 FN0 | **10.19** | 6.16 / 6.48 | 7.66 / 7.82 | 8.29 / 8.50 | 9.09 / 9.33 |
| 256 | rkc 64 x 256 x 256, FU1 FN1 | 10.27 | 6.18 / 6.50 | 6.77 / 7.14 | 8.24 / 8.42 | 9.07 / 9.31 |
| 256 | rkc 128 x 128 x 256, FU1 FN1 | 10.62 | 6.59 / 6.88 | 7.01 / 7.55 | 8.72 / 8.86 | 9.63 / 9.84 |

Conclusion: FU takes 0.5 us off 256 tokens (read-back 1.23 -> 0.8 us) and nothing at 128 (there each thread already
had its 4 loads in flight). FN only moves the store's cost from "stored" to "all arrived": thread 0's fence waits
for the whole CTA's stores, as the per-thread fences did; no gain, so the entry keeps FN 0. Best per shape: 64 x 64
x 512 (KS 16) at 33-128 tokens and 64 x 256 x 256 (KS 32) at 129-256, both FU 1 FN 0, 7.81 and 10.19 us against
rkg's 8.14 / 11.28 and rkb's 8.6-8.7 / 12.8-13.1 in earlier containers.
What is left at 256 tokens after the last group lands (4.35 us): its math ~0.5, the 32 KB pair exchange ~1.6, the
32 KB store + fence ~1.35, the wait ~0.7, the read-back ~0.8. At 128: data in by 4.26 us (192 KB a CTA at ~42 GB/s
an SM), exchange 0.6, store 0.8, wait 0.7, read 0.6.
Next: router_r4 on these two instances (module `okc_router_rx4_v2`), check, claim.

## 2026-10-28 11:54 router_r4 = r12 + rkc (FU) at 33-256 tokens: check and claim
Hypothesis: rt_v11's in-container gains over r12's rkw (~1 us at 128, ~3 us at 256 tokens) hold in a paired run.
Experiment: `OKC_ROUTER_SRC=rt_v11.py OKC_ROUTER_KERNEL=rkc OKC_ROUTER_VARIANTS="1,64,8,1,0;1,256,4,1,0"
OKC_ROUTER_MODV=2 python3 kernels/lab/router/build_r4.py` -> `kernels/lab/router/router_r4.py` = r12_round1.py byte for
byte + module `okc_router_rx4_v2` (rt_v11's CUDA, prints stripped, `namespace rtr4`, forwarder `r4_rkc`). Router
33-128 tokens: rkc (64 rows x 64 tokens x 512 k, KS 16, FU 1); 129-256: rkc (64 x 256 x 256, KS 32, FU 1), each at
most 128 co-resident CTAs in clusters of 2; 1-32 and > 256 tokens: r12's kernels. (router_r4 of 11:44, rkg, is
superseded; its module `okc_router_rx4_v1` stays in the cache.)
`check_entry.py lab/router/router_r4`: **134/134** (`results/check_20261028_115055_lab_router_router_r4.json`; router
m 33, 48, 64, 65, 96, 127 on instance 0, 129, 192, 255 on instance 1, 257 on r12's rkw, all eager and in a graph).
Claim: `harness/judge.py lab/router/router_r4 r12_round1 lab/router/router_r4 r12_round1 --only router --pairs 15`
-> `results/20261028_115114_lab_router_router_r4+r12_round1+lab_router_router_r4+r12_round1.json` (90 s wall). Nine
tests pass for all four listings, 30/30 checks on every shape.
Measured (judge-style us = ours_us_judge; x = speedup_judge; CI = judge.py's 95% interval on the 4.4-us speedup):

| m | SGLang | r12 #1 / #2 | router_r4 #1 / #2 | r4 x (CI) #1 | r4 x (CI) #2 | r12 x (CI) #1 / #2 |
|---|---|---|---|---|---|---|
| 128 | 16.47 | 8.90 / 9.02 | **8.22 / 8.24** | 1.979 (1.880-2.004) | 2.022 (2.075-2.118) | 1.847 (1.859-1.908) / 1.833 (1.841-1.924) |
| 256 | 17.69 | 13.57 / 13.80 | **10.70 / 10.68** | 1.666 (1.671-1.709) | 1.661 (1.671-1.714) | 1.286 (1.276-1.299) / 1.285 (1.284-1.321) |
| 1 / 8 / 16 / 32 (same code) | | 3.88-3.87 / 4.53-4.48 / 4.97-5.18 / 5.65-5.77 | 4.06-3.98 / 4.56-4.71 / 5.07-5.32 / 5.82-5.64 | | | |
| router loads | | x2.611 / x2.579 | **x2.719 / x2.712** | | | |

Conclusion: router_r4 takes 0.7-0.8 us off 128 tokens and 2.9-3.1 us off 256 tokens against r12 in both listings
(CIs apart at 256 in both, at 128 in listing 2); the 1-32 token rows run identical code and differ by up to 0.25 us.
In exchange-rate terms (measure 10:40): 0.75 x 0.21% + 3.0 x 0.17% = about +0.67% of score, i.e. x1.302 -> ~x1.311 if
it carries to the real judge. Since round 1 the router at 256 tokens went 14.8 -> 10.7 us (r10 -> r4) and at 128
tokens 10.6 -> 8.2.
Next: W multicast between the two token tiles (rt_v12 `rkm`): rt_v7's no-math probe moved ~5.3 TB/s over 128 SMs,
close to the L2's output rate rather than an SM's port, so halving W's L2 reads may shorten the data phase.

## 2026-10-28 11:57 W multicast between the two token tiles (rkm, rt_v12): negative
Hypothesis: (11:54 Next) the data phase runs at ~5.3 TB/s over 128 SMs, near the L2's output rate; the two token
tiles at 128 and 256 tokens read the same W, so a cluster of 2 along the token tiles, each CTA issuing half of the
block's 16 KB W tiles as a `cp.async.bulk ... .multicast::cluster` to both (per-group mbarriers, a cluster barrier
before the first copy and one before exit), halves W's L2 reads and should shorten the data phase by ~1.5 us.
Experiment: `kernels/lab/router/rt_v12.py` (module `okc_router_rkm_v1`): `rkm` = rkg (FP32 partial through the L2
workspace, FU finish) + the multicast; grid z padded to an even number of token tiles (a padded tile loads zeros and
writes nothing). `phase.py lab/router/rt_v12` -> `results/phase_20261028_115551_lab_router_rt_v12.json`; correct at
m 128/256 and 33, 64, 65, 96, 120, 129, 200, 255.
Measured (judge-style us, one container; stamps median / max):

| m | kernel | judge-style | x issued | group 0 visible | last group visible | stored | end |
|---|---|---|---|---|---|---|---|
| 128 | rkg 64 x 64 x 512 | 8.42 | | | | | |
| 128 | rkc (router_r4's) | **8.00** | 2.58 / 2.66 | 2.61 / 2.70 | 4.19 / 4.37 | 5.55 / 5.63 | 6.75 / 6.91 |
| 128 | rkm 64 x 64 x 512 | 8.38 | 1.98 / 2.08 | 3.36 / 3.58 | 4.77 / 4.96 | 5.90 / 6.03 | 7.25 / 7.39 |
| 256 | rkg 128 x 128 x 256 | 11.73 | | | | | |
| 256 | rkc (router_r4's) | **10.45** | 2.14 / 2.24 | 2.16 / 2.30 | 4.19 / 4.32 | 7.68 / 7.81 | 9.12 / 9.31 |
| 256 | rkm 128 x 128 x 256 | 12.26 | 1.34 / 1.97 | 3.79 / 4.13 | 5.49 / 5.81 | 8.56 / 8.83 | 10.70 / 11.06 |

Conclusion: negative. With half of W's L2 reads gone the last group lands no sooner (4.8-5.8 us against rkg's
4.6-5.3 in rt_v8), and the first group lands ~0.8-1.6 us later (the start-up cluster barrier and the bulk copies
queue behind the x copies). So the ~40-45 GB/s an SM is a per-SM ingress limit, not the L2's output rate: only
fewer bytes into each SM shorten the data phase (as gemm found for x multicast, 10:55). Also measured: the same rkc
reads 8.00 / 10.45 here against 7.81 / 10.19 in rt_v11's container.

## 2026-10-28 12:00 Arrival without the atomic's return trip (rt_v13): negative; router_r4 in a second container
Hypothesis: rkc's "all arrived" phase (0.6-0.7 us) is partly the atomicAdd's round trip before the first poll; if
thread 0 reads its tile's counter at kernel start (off the critical path: the value lies in [e KS, e KS + KS - 1]
because this block has not arrived) and at the end adds its arrival with `red.relaxed.gpu` (no return) and polls at
once for (e + 1) KS, about one L2 round trip (~0.3 us) goes.
Experiment: `kernels/lab/router/rt_v13.py` (module `okc_router_rkc_v4`; rkc gains RD; RD 0 = router_r4's kernel),
each config timed twice in the container: `phase.py lab/router/rt_v13` ->
`results/phase_20261028_115818_lab_router_rt_v13.json`; all correct, also at m 33, 64, 65, 96, 120, 129, 200, 255.
Then router_r4's claim command again in a fresh container ->
`results/20261028_115945_lab_router_router_r4+r12_round1+lab_router_router_r4+r12_round1.json` (nine tests pass for
all four listings, 30/30 checks on every shape).
Measured (rt_v13, judge-style us, two samples): m128 RD0 8.03 / 8.03, RD1 8.06 / 8.13, RD1 on 64 x 128 x 256 8.18 /
8.22; m256 RD0 10.37 / 10.43, RD1 10.51 / 10.56. Stamps: "stored" to "all arrived" stays 0.6-0.65 us with RD1, and the
start-of-kernel read delays the copy issue by ~0.2 us.
Second claim container (judge-style us; x judge; CI on the 4.4-us speedup):

| m | SGLang | r12 #1 / #2 | router_r4 #1 / #2 | r4 x (CI) #1 | r4 x (CI) #2 | r12 x (CI) #1 / #2 |
|---|---|---|---|---|---|---|
| 128 | 16.36 | 9.09 / 8.70 | **7.93 / 8.33** | 2.039 (1.998-2.114) | 1.988 (2.026-2.086) | 1.827 (1.835-1.893) / 1.849 (1.796-1.879) |
| 256 | 17.55 | 13.75 / 13.64 | **10.60 / 10.41** | 1.674 (1.669-1.710) | 1.674 (1.669-1.689) | 1.281 (1.254-1.310) / 1.276 (1.265-1.293) |
| 1 / 8 / 16 / 32 (same code) | | 3.54-3.75 / 4.32-4.38 / 4.86-4.93 / 5.49-5.60 | 4.16-3.99 / 4.73-4.65 / 4.91-5.11 / 5.85-5.65 | | | |
| router loads | | x2.650 / x2.622 | **x2.716 / x2.720** | | | |

Conclusion: RD is negative (the wait is the tile's slowest block, not the atomic's return); router_r4 keeps RD 0.
The second container repeats the first: m128 -0.4 to -1.2 us and m256 -3.1 to -3.2 us against r12, CIs apart in all
four listings. One thing to watch: on identical code (r12's fm and rt, the shared module okc_router_rx_r1) router_r4's
listings read 0.1-0.6 us slower than r12's at 1 and 8 tokens in both containers (4 of 4 listings at m1). Placement
(measure 10:35) moves a shape by up to ~6%, which is 0.2-0.3 us here; an interleaved A/B with three listings each is
running to tell placement from a systematic effect.

## 2026-10-28 12:03 Round 2 summary (router): router_r4 delivered; interleaved A/B settles the 1-8 token question
Hypothesis: router_r4's slower 1- and 8-token rows in both claim containers (12:00) are placement, not the file:
those rows run r12's own kernels from the shared module `okc_router_rx_r1`.
Experiment: `kernels/lab/measure/ab.py lab/router/router_r4 r12_round1 (x3, alternating) --only m1:router,m8:router,
m128:router,m256:router --pairs 40` (measure's tool: every repetition replays every listing on the same fresh input,
order reversed each repetition; each listing loaded and prepared on its own) ->
`results/ab_20261028_120114_lab_router_router_r4+r12_round1+lab_router_router_r4+r12_round1+lab_router_route.json`.
Measured (router_r4 vs r12, mean over three listings each, +/- two standard errors between listings): m1 +0.90%
+/- 2.12, m8 +0.30% +/- 3.45, m128 **+9.38% +/- 1.47**, m256 **+26.60% +/- 1.47**. Raw replay us: m128 12.22-12.29
vs 13.02-13.09, m256 14.66-14.69 vs 17.78-17.95.
Conclusion: no 1-8 token difference once listings are interleaved; the gains at 128/256 tokens hold.

Deliverable: `kernels/lab/router/router_r4.py` = r12_round1.py byte for byte + module `okc_router_rx4_v2`, built at
11:50 by build_r4.py with `OKC_ROUTER_KERNEL=rkc OKC_ROUTER_VARIANTS="1,64,8,1,0;1,256,4,1,0"` (since generalized:
`OKC_ROUTER_SRC=rt_v11.py OKC_ROUTER_PLAN="rkc:1,64,8,1,0;rkc:1,256,4,1,0" OKC_ROUTER_MODV=2 python3
kernels/lab/router/build_r4.py` reproduces the module's CUDA byte for byte, checked, and differs from the claimed
file in three Python lines: the plan string, a comment and default()'s return expression). Router at 33-128 tokens: rkc 64 rows x 64 tokens x 512 k (KS 16); 129-256: rkc
64 x 256 x 256 (KS 32); both: wgmma m64nN from 128-byte-swizzled shared memory (W repacked in prepare as
[N/64][K/64][hi, lo][64][64]), all loads up front by cp.async, k split over 128 co-resident CTAs in clusters of 2,
half the partial exchanged through DSMEM, pair sums through an L2 workspace, per-tile arrival counter, finish loop
fully unrolled. 1-32 tokens and > 256 tokens: r12's kernels. check_entry 134/134. Claims (each file twice):

| m | SGLang | r12 (4 listings, 2 containers) | router_r4 (4 listings) | router_r4 x judge (CI, 4.4-us) |
|---|---|---|---|---|
| 128 | 16.2-16.7 | 8.70-9.09 | **7.93-8.33** | 1.979-2.039 (1.880-2.118) |
| 256 | 17.4-17.8 | 13.57-13.80 | **10.41-10.70** | 1.661-1.674 (1.669-1.714) |
| router loads (judge-style) | | x2.579-2.650 | **x2.712-2.720** | |

Estimated effect on the six-load score (measure's exchange rates): ~0.8 us x 0.21% + ~3.1 us x 0.17% = about +0.7%
(x1.302 -> ~x1.311), to be confirmed by the coordinator's merged run and `okc check`.
For the coordinator: (1) rkc spins on a per-tile counter, so it needs all 128 CTAs co-resident (66 clusters of 2 fit
on our H200s at one CTA per SM; the launcher checks `cudaOccupancyMaxActiveClusters` and raises rather than
launching a grid that could hang, and every spin gives up after 2^22 polls). r12's rkw (two kernels) has no such
assumption; it still serves > 256 tokens. (2) The counter array and capacity are function-local statics in
`namespace rtr4`: safe next to r12's modules (the 10:57 trap), and the counters never need resetting (each launch adds
KS a tile and waits for the next multiple of KS). (3) Merging needs only the appended section (module + pack_g +
prepare/run/CONFIG/default wrappers) on top of whatever entry comes next.
Ruled out this round: x re-reads as the 8-32 token limit (rt2 NBW 2; WR 2/4 with x through L1); W multicast between
token tiles (the ~40-45 GB/s an SM is an ingress limit, not the L2's output rate); the cheaper ticket (red + epoch
read); one fence by thread 0 instead of all threads (FN); the 64 x 128 x 256 tile at 128 tokens (data in 1.3 us
sooner, epilogue 1 us longer); the 128 x 128 x 256 tile at 256 tokens (0.4 us behind 64 x 256 x 256); rkb (one
mma.sync kernel) superseded by rkg/rkc.
Where the 256-token kernel still spends its time (rt_v11 stamps): data in by 4.3 us (192 KB a CTA), last group's
math 0.5, pair exchange 1.5, store + fence 1.5, wait 0.65, read-back 0.8. At 128 tokens: data 4.3, then a ~2.5 us
latency-bound epilogue.
Modal, round 2 (rajatdandekar): before this session's restart ~$1.9 (rt_v5/rt_v6 sweeps, the void claim, router_r3's
check and claim); since: phase runs rt_v7, v8, v9 (one failed compile), v11, v12, v13, sweep rt_v10, checks of r4
(twice), claims of r4 (three), one A/B: about 52 H200-minutes, ~$3.9. Total ~$5.8 of $25.
Next: the 256-token epilogue is now the largest router item (5 of 10.5 us); (b) of this list, a bulk store of the
summed half, was run at 12:06 (below) and lost. Left: (a) split the m64n256 accumulator into two n128 halves and
compute the neighbour's half first in the last group, so its DSMEM push overlaps the own half's math (~0.25 us).
Bigger: lossless 24-bit hi + lo (the 12-bit format idea) cuts W from 64 to 48 KB a CTA at 256 tokens and from 128 to
96 KB at 128 (~0.4 / ~0.8 us of the data phase, which is bound by ~40-45 GB/s into each SM), and helps 1-32 tokens.

## 2026-10-28 12:06 The pair-sum store: plain st.global or one bulk store per CTA (rt_v14): negative
Hypothesis: rkc's "pair sum in" to "stored" phase (0.75 us at 128, 1.5 us at 256 tokens) moves 8 / 32 KB a CTA at
~21-26 GB/s an SM, while gemm's output stores ran at ~42 GB/s (10:35); either the 16-byte `st.global.cg` stream
or the per-thread fences are slow. ST 1: plain `st.global`; ST 2: the summed half written into the (idle) receive
buffer, `fence.proxy.async.shared::cta`, then one thread stores it as 4 `cp.async.bulk.global.shared::cta` pieces,
waits for the bulk group, `fence.proxy.async.global` + gpu fence, ticket.
Experiment: `kernels/lab/router/rt_v14.py` (module `okc_router_rkc_v5`; ST 0 = router_r4's kernel), each config
timed twice: `phase.py lab/router/rt_v14` -> `results/phase_20261028_120600_lab_router_rt_v14.json`; all correct
(ST 2 also at m 33, 65, 96, 120, 129, 200, 255).
Measured (judge-style us, two samples; stamps median "stored" / "all arrived"):

| m | tile | ST 0 (router_r4) | ST 1 | ST 2 |
|---|---|---|---|---|
| 128 | 64 x 64 x 512 | **8.13 / 8.16** (5.54 / 6.14) | 8.16 / 8.18 (5.63 / 6.24) | 8.22 / 8.29 (5.28 / 6.32) |
| 128 | 64 x 128 x 256 | 8.05 / 8.16 (5.44 / 6.08) | | 8.32 / 8.42 (5.15 / 6.34) |
| 256 | 64 x 256 x 256 | **10.48 / 10.59** (7.58 / 8.35) | 10.45 / 10.53 (7.63 / 8.32) | 10.98 / 10.99 (7.47 / 8.69) |

Conclusion: negative. The bulk store returns earlier but its completion wait lands in the ticket phase and costs
more than it saves (+0.1 to +0.5 us); plain stores tie with .cg. The cost is the writes' completion in L2, not how
they are issued. The 64 x 128 x 256 tile ties the 64 x 64 x 512 tile at 128 tokens again. router_r4 stands as built.
Modal round-2 total now ~$6.2 of $25.

## 2026-10-28 12:08 Final (round 2, router)
Deliverable: `kernels/lab/router/router_r4.py` (r12_round1 + module `okc_router_rx4_v2`: rkc at 33-256 tokens; details,
caveats for the merge and the build command in the 12:03 entry). check_entry 134/134. Claim run
`results/20261028_115114_...router_r4+r12_round1+...json` (judge-style us, listing 1 / 2): m128 8.22 / 8.24 vs r12
8.90 / 9.02 (SGLang 16.47), m256 10.70 / 10.68 vs 13.57 / 13.80 (SGLang 17.69); 1-32 tokens identical code; router
loads x2.719 / x2.712 vs x2.611 / x2.579. Second container (11:59:45) and the interleaved A/B (12:01) agree: +9.4% at
128 and +26.6% at 256 tokens, 1 and 8 tokens unchanged. Estimated +0.7% on the six-load score (x1.302 -> ~x1.311).
Negative this round: rt2 and WR 2/4 (x re-reads at 8-32 tokens), W multicast, RD ticket, FN fence, ST bulk store,
the 64 x 128 tile at 128 and the 128 x 128 tile at 256 tokens. Modal round 2: ~$6.2 of $25.
Next experiment: lossless hi + lo at ~26 bits (5-bit hi exponent window [96, 127], 5-bit lo exponent offset with a
zero code; a prepare-time check falls back if any weight falls outside, none expected for N(0, 1/sqrt(8192))): every
router kernel is bound by bytes into the SM, so ~19% fewer W bytes is the largest lever left at 1-256 tokens.

## 2026-10-28 13:50 Round 3 plan: the router by bytes (hl26 weights, and the 256-token epilogue overlapped)
Brief: `lab/round3_brief.md` (base r14_round2: router judge us m1 3.59, m8 4.50, m16 5.11, m32 5.77, m128 7.72, m256
10.10; 16-bit targets 3.65 / 3.85 / 3.72 / 4.04 / 6.19 / 6.44). Read: coordinator 12:45 (gemm's 12-bit wgmma kernel
loses at 128 tokens: register-sourced wgmma runs a 64-column stage in ~440 ns, 60% of peak) and 12:50 (IO account of
r14), compress.md (12-bit format, dec8), gemm.md 11:53-12:09 (RS wgmma: drain each stage, a register written while an
RS wgmma is in flight gives NaN).
Bytes, counted before building (per CTA into the SM; L2->SM over the whole grid in units of W's 8.4 MB):

| m | r14 kernel, tile | W in | x in | in | FP32 partial | L2->SM / W (IO account) |
|---|---|---|---|---|---|---|
| 8 | rt v0, 16 rows x 1024 k, 128 CTAs | 64 KB | 16 KB | 80 KB | (DSMEM) | 1.25 (1.13 measured, L1 hits) |
| 16 | rt v1, 16 x 2048 k, 64 CTAs | 128 | 64 | 192 | | 1.50 (1.25) |
| 32 | rt v2, 16 x 512 k, 256 CTAs | 32 | 32 | 64 | | 2.00 (1.44) |
| 128 | rkc 64 rows x 64 tok x 512 k | 128 | 64 | 192 | 16 KB | 3.00 (2.82) |
| 256 | rkc 64 x 256 x 256 | 64 | 128 | 192 | 64 KB | 3.00 (3.05) |

H1 does not apply to the router: DRAM already reads W + x once at 128/256 tokens (1.25x / 1.50x W = (W + x) / W).
H2 by multicast does not either: my rkm (11:57) and gemm (10:55) showed the ~40-45 GB/s an SM is an ingress limit,
so x or W multicast leaves the bytes each SM receives unchanged. Owning more rows a CTA (x read fewer times) doubles
the FP32 partial for each halving of x (64 x 256 x 256 -> 128 x 256 x 128: in 192 -> 128 KB, partial 64 -> 128 KB), a
wash by the 11:50 phase costs. So: (1) fewer W bytes: hl26, an exact 26-bit hi + lo format (kernels/lab/router/hl26.py:
per 16-row block a 4-bit index of hi's E >> 1 in a 16-pair window, lo's exponent stored relative to its own hi, low
bytes as they are, sign bits; zero lo re-split as (hi - u, u); no escapes, the layer falls back if any weight does not
fit). CPU check on N(0, 1/sqrt(8192)) weights, five seeds and scales 1e-20..1: all exact in FP64, hi spread 12-13 of
16 index values, lo offset at most 9 of 15; zeros and a 1e-12 outlier fall back as designed. W in per CTA: m8 64 -> 52
KB, m128 128 -> 104, m256 64 -> 52. (2) The 256-token epilogue (~5 us after the last group: swap 32 KB, store 32 KB,
wait, read back) overlapped with the data phase: tokens in two halves, half A's swap and store while half B's x lands.
Experiment: `kernels/lab/router/build_r5.py lab` -> `rz_v2.py` (r14's two router modules byte for byte + module
`okc_router_rz_v2`, namespace rtr5): `rtz` = r14's rt reading hl26 (6.5 x 16 B a lane per group instead of 8), `rkz` =
r14's rkc with hl26 in shared memory and wgmma A from registers (decode per group, wait_group 0 per group), `rkh` = rkz
or rkc (32-bit, shared-memory A) in token halves. New tool `kernels/lab/router/phase2.py` = phase.py mounting only
problem/ and the candidate file. (rz_v1 failed to compile: a template comma inside TORCH_CHECK.)

## 2026-10-28 13:55 hl26 in every router kernel: exact, and slower everywhere; what the stamps say instead
Experiment: `phase2.py lab/router/rz_v2` .. `rz_v6` (40 cold replays a config, judge-style us, r14's own kernel in the
same container each time; results/phase_20261028_13*_lab_router_rz_v*.json, logs results/router_phase_rz_v*.log). Every
config below is exact on its shape and at the odd token counts listed in the files (m 2-31, 33-255). hl26 on the GPU:
prepare compresses the reference router in ~0.2 s, 28 zero-lo re-splits, hi spread 13 of 16, lo offset <= 9 of 15; the
GPU decoder equals the reference decoder bit for bit in all three lane orders. ptxas (`kernels/lab/router/ptxas_stats.py`,
CPU container): no spills, no local memory, no wgmma serialization warning in any kernel (rtz 149-246 registers).
Measured (judge-style us, means of 2-4 samples; r14 = the same container's rt / rkc):

| m | r14 | hl26 kernel (bytes into the CTA) | us | other variant | us |
|---|---|---|---|---|---|
| 8 | rt 4.70 | rtz v0 (80 -> 68 KB) | 4.86 | | |
| 16 | rt 5.15 | rtz v1 (192 -> 168 KB) | 5.37 | | |
| 32 | rt 5.62 | rtz v2 (64 -> 58 KB) | 6.48 | | |
| 128 | rkc 7.82-7.97 | rkz 64x64x512, register-A wgmma (192 -> 168) | 9.87 | rkh token halves, 32-bit | 9.76-11.3 |
| 128 | | rkz 64x128x256 (116 KB) | 8.64 | rkx bulk-copy swap | 7.95-8.05 |
| 128 | | rks 64x64x512, decoded into shared memory, SS wgmma | 10.20 | rkp chunked swap + store | **7.65-7.78** |
| 128 | | rks 64x128x256 | 8.55 | rkq 64x128x256 (below) | **7.74** |
| 256 | rkc 10.26-10.35 | rkz 64x256x256 (192 -> 180) | 11.19 | rkh halves | 10.50 |
| 256 | | | | rkx bulk-copy swap | 10.54-10.74 |
| 256 | | | | rkp chunked, HPC 4 | 10.20 |
| 256 | | | | rkq peer half first, HPC 4 / 2 | **10.01 / 10.03** |

Conclusion (hl26): negative on every shape, for two reasons the stamps show. (1) The data phase does not shrink with
the bytes: rks 64x128x256 (116 KB a CTA) has its last group visible at 3.42 us, rkp's uncompressed 64x128x256 (128 KB)
at 3.39; rkz 64x64x512 issues its 168 KB later than rkc its 192 KB (3.14 vs 2.59 us). The ~40-45 GB/s an SM is not a
pure byte rate. (2) The decode lands on a critical path: in rt (4 warps an SM at 8-32 tokens, NB 2 at 32 tokens) it
sits between a warp's consecutive loads (+0.9 us at m32); with register-A wgmma every group must drain before the next
decode (0.36 us a group at 128 tokens against ~0.2 us of data); decoded into shared memory with SS wgmma (rks) the
extra barrier and stores per group still cost more than 24 KB of W save. gemm's 12-bit finding (coordinator 12:45)
holds for the router too. Not shipped; the format, encoder, verifier and kernels stay in kernels/lab/router/ (hl26.py,
sec_r5.py, rz_v6.py) for a kernel whose decode is off the critical path (more warps an SM than 4).
Also negative: rkh, the CTA's tokens in two halves so half A's swap and store overlap half B's loads (the bug that
put accumulators in local memory fixed in v3): half B's math (1-1.5 us at 256 tokens) becomes fully exposed; rkx, the
32 KB swap by TMA bulk copies instead of st.async: the same ~1.5 us (DSMEM ~22 GB/s an SM whatever issues it).
What helps is overlap inside the epilogue: rkp (one mbarrier per 2-8 KB chunk of the swap, each chunk summed and stored
as it lands) -0.15 us at 128 tokens, ~-0.1 at 256; rkq (rkp + every group as two m64n(NT/2) batches, the peer's batch
first in the last group and pushed while the own batch runs): -0.29 us at 256 (pair sum in 5.70 vs 6.22 us, end 8.78
vs 9.12), -0.2 us at 128 on the 64 x 128 x 256 tile (W read once).

## 2026-10-28 14:05 router_r5 (rkq at 33-256 tokens): check, claim, interleaved A/B, IO account
Hypothesis: rkq's in-container gains (13:55: -0.29 us at 256, -0.2 us at 128 tokens) hold in the judge's pairing.
Experiment: `python3 kernels/lab/router/build_r5.py entry` -> `kernels/lab/router/router_r5.py` = r14_round2.py byte for
byte + `sec_r5_entry.py` (cut from sec_r5.py's CUDA: helpers, rkq only): one module `okc_router_rq_v1` (namespace rtr5,
2 instances: rkq<128,4,2> 64 rows x 128 tokens x 256 k at 33-128 tokens, rkq<256,4,4> 64 x 256 x 256 at 129-256);
saved names `_router3_prev_*`, `ROUTER3_PREV_CONFIG`. rkc4's TORCH_CHECK on co-residency is replaced by a route: prepare()
asks the occupancy API once, and a grid that cannot be co-resident runs r12's two-kernel rkw. 1-32 and > 256 tokens:
r14's kernels. `harness/check_entry.py lab/router/router_r5`: **134/134** (`results/check_20261028_135813_lab_router_router_r5.json`;
router at m 33, 48, 64, 65, 96, 127 on rkq<128>, 129, 192, 255 on rkq<256>, 257 on rkw, eager and in a graph).
Claim: `harness/judge.py lab/router/router_r5 r14_round2 lab/router/router_r5 r14_round2 --only router --pairs 15` ->
`results/20261028_135819_lab_router_router_r5+r14_round2+lab_router_router_r5+r14_round2.json` (83 s wall; nine tests
pass in all four listings, 30/30 checks on every shape). Then measure's interleaved A/B (`kernels/lab/measure/ab.py`,
r5 / r14 x 3 alternating, 40 pairs, m 1, 8, 32, 128, 256) -> `results/ab_20261028_140007_lab_router_router_r5+...json`, and
`harness/profile.py lab/router/router_r5 r14_round2 --only router` -> `results/prof_20261028_140123_lab_router_router_r5+r14_round2.json`
($0.13; io_account.py looks for `<stem>_<file>.csv`, which a two-file profile does not write: I copied the two CSVs to
those names under results/).
Measured, claim run (judge-style us = ours_us_judge; x = speedup_judge with judge.py's 95% CI on the 4.4-us speedup):

| m | SGLang | r14 #1 / #2 | router_r5 #1 / #2 | r5 x (CI) #1 / #2 | r14 x (CI) #1 / #2 | code |
|---|---|---|---|---|---|---|
| 1 | 10.42-10.58 | 3.51 / 3.56 | 3.56 / 3.66 | 2.887 / 2.854 | 2.931 / 2.932 | same |
| 8 | 26.22-26.32 | 4.46 / 4.53 | 5.04 / 4.91 | 5.306 / 5.399 | 5.853 / 5.776 | same |
| 16 | 14.83-14.93 | 5.09 / 5.14 | 4.95 / 5.33 | 2.968 / 2.845 | 2.931 / 2.916 | same |
| 32 | 15.31-15.42 | 5.68 / 5.87 | 5.89 / 5.81 | 2.659 / 2.691 | 2.676 / 2.658 | same |
| 128 | 16.32-16.46 | 7.93 / 7.96 | 7.99 / 8.05 | 2.059 (2.040-2.071) / 2.032 (1.981-2.036) | 2.040 (1.996-2.036) / 2.051 (2.006-2.056) | rkq |
| 256 | 17.52-17.63 | 10.59 / 10.58 | **10.45 / 10.09** | **1.705 (1.708-1.736) / 1.728 (1.722-1.738)** | 1.650 (1.624-1.682) / 1.658 (1.621-1.666) | rkq |
| router loads | | | | **x2.741 / x2.730** | **x2.771 / x2.764** | |

Interleaved A/B (judge statistics per listing, x vs SGLang; r5 / r14 for each of the three listing pairs):
m1 2.918/2.894, 2.881/2.908, 2.886/2.863; m8 6.101/6.082, 6.155/6.126, 5.867/5.812; m32 2.683/2.690, 2.741/2.715,
2.742/2.702; m128 1.915/1.897, 2.055/2.033, 2.075/2.025 (+0.9, +1.1, +2.5%); m256 1.671/1.619, 1.740/1.692, 1.745/1.697
(+3.2, +2.8, +2.8%). Judge-style us (means): m128 8.09 vs 8.21, m256 10.19 vs 10.49; identical code m1 3.54 / 3.55, m8
4.34 / 4.36, m32 5.65 / 5.70.
IO account (Nsight, one container; L2>SM = bytes the SMs requested from L2, over W's 8.4 MB):

| m | r14: kernel, ncu-span us | DRAM/W | L2>SM/W | L2 writes | router_r5 | DRAM/W | L2>SM/W | L2 writes |
|---|---|---|---|---|---|---|---|---|
| 1-32 | fm / rt (same code), 3.9-5.6 | 1.00-1.06 | 1.09-1.44 | <= 0.2 MB | same | same | same | same |
| 128 | rkc 64x64x512, 8.32 | 1.25 | **2.82** | 1.9 MB | rkq 64x128x256, 7.87 | 1.25 | **2.00** | 3.5 MB |
| 256 | rkc 64x256x256, 10.34 | 1.50 | 3.05 | 6.7 MB | rkq, 10.11 | 1.50 | 3.04 | 6.7 MB |

Conclusion: m256 -0.30 us holds in both the claim (CIs apart in both listings) and the A/B (+2.8-3.2% in each listing
pair): the mechanism is overlap (the peer's half pushed while the own half's wgmmas run, the pair-sum store chunked
behind the DSMEM receive), not bytes (L2>SM 3.04x W unchanged). m128 -0.1 us: +0.9-2.5% in the A/B, a tie in the claim
run; there L2>SM falls 2.82x -> 2.00x W (the 64 x 128 tile reads W once), paid back in a 32 KB partial (L2 writes 1.9 ->
3.5 MB). The claim run's router score is lower for r5 (x2.741 / x2.730 vs x2.771 / x2.764) because m8 read 0.4-0.6 us
slower in both r5 listings on byte-identical code (r12's rt): the interleaved A/B puts every identical-code shape within
+-1% (m8 +0.3..+0.9% for r5), the same listing artefact as round 2 (12:00, 12:03). DRAM: W + x once at 128/256 tokens,
as the coordinator's 14:0x note says; H1 has nothing to remove on the router. Estimated effect on the six-load score:
0.30 us x 0.17% + 0.1 us x 0.21% = about +0.07%. For the merge: okc_router_rq_v1 serves every shape okc_router_rx4_v2
served (33-256 tokens), so that module can be dropped (2 kernel instances either way).

## 2026-10-28 14:07 Loads-only probe (rkd, rz_v7): the bytes do set the data phase; hl26 lost in its pipelines
Hypothesis (the brief's): the router's data phase is bound by bytes into the SM, so hl26's 12-24 KB fewer a CTA land
proportionally sooner. My 13:55 reading (rks's last group no sooner) mixed data with compute: rks stamps a group only
after the previous group's decode and math.
Experiment: `rkd` in `kernels/lab/router/rz_v7.py` (module okc_router_rz_v7): exactly rkc's loads (32-bit pack_g tiles)
or rkz's (hl26, 4 x 3,328 B a group) plus the same swizzled x, all issued up front, each group waited for and stamped,
no math, no epilogue (zero output, so the check fails by design). `phase2.py lab/router/rz_v7` ->
`results/phase_20261028_1405*_lab_router_rz_v7.json` (log results/router_phase_rz_v7.log), 4 samples each.
Measured (judge-style us of the loads-only kernel; last group landed, median / max over CTAs, us from the first start):

| tile | 32-bit: bytes a CTA, us, last group | hl26: bytes, us, last group | saved |
|---|---|---|---|
| 64 x 64 x 512 (m128) | 192 KB, 5.82-5.89, 4.16-4.42 / 4.26-4.51 | 168 KB, 5.31-5.50, 3.79 / 3.90 | 0.47 us |
| 64 x 128 x 256 (m128) | 128 KB, 5.10-5.18, 3.33 / 3.42 | 116 KB, 4.80-4.86, 3.04 / 3.10 | 0.30 us |
| 64 x 256 x 256 (m256) | 192 KB, 6.61-6.70, 4.26 / 4.38 | 180 KB, 6.30-6.34, 3.92-3.94 / 4.00 | 0.36 us |

Conclusion: confirmed for the data phase: 12-24 KB fewer bytes a CTA land the last group 0.3-0.5 us sooner (~40-60
GB/s marginal an SM). So hl26's losses (13:55) are its pipelines, not the format: register-A wgmma drains each group,
rt's decode sits between loads, rks spends two CTA barriers and a drain a group. The full kernels spend 2.2-4.3 us
after the last group (math tail, swap, store, ticket, read-back) on top of these loads-only times.
Next: rkf, hl26 decoded per warp into a two-tile ring with one CTA barrier a group (each warp copies its own row
block's compressed bytes, so a __syncwarp suffices before decoding), wgmma of group i overlapping the decode of i+1.

## 2026-10-28 14:12 hl26 decoded into shared memory with fewer barriers (rkf) and warp-specialized (rkv): still slower
Hypothesis (14:07 Next): with the decode off the wgmma critical path the hl26 tiles keep the probe's 0.3-0.5 us.
Experiment: `rz_v8.py` `rkf` (each warp copies and decodes its own row block's hl26 bytes: __syncwarp, decode into a
two-tile ring, one __syncthreads a group, wgmma wait_group 1, rkp's chunked epilogue); `rz_v9.py` `rkv` (rkf split into
a producer warpgroup that copies and decodes and a consumer warpgroup that issues wgmma, full/empty mbarriers on the
two-tile ring, no CTA barrier in the loop, epilogue on the consumer warpgroup with named barrier 1). phase2.py ->
`results/phase_20261028_140845_lab_router_rz_v8.json`, `results/phase_20261028_141215_lab_router_rz_v9.json`
(logs router_phase_rz_v8/v9.log); all exact, also at m 33, 65, 100, 127.
Measured (judge-style us, m128, 4 samples each, r14's rkc and my rkq / rkp in the same container):

| kernel | v8 container | v9 container | group interval (us) |
|---|---|---|---|
| rkc (r14) | 7.82-7.87 | 7.90-7.98 | 0.16-0.35 (data-bound) |
| rkq 64 x 128 x 256 | 7.65-7.74 | 7.81-7.90 | |
| rkp 64 x 64 x 512 | 7.63-7.73 | 7.74-7.84 | |
| rkf 64 x 64 x 512 / 64 x 128 x 256 | 9.28-9.38 / 7.78-7.90 | | 0.45 / 0.5-0.58 |
| rkv 64 x 64 x 512 / 64 x 128 x 256 | | 9.90-9.97 / 8.22-8.32 | 0.45 / 0.5-0.64 |

Conclusion: negative. The stamps show why the ring, not the decode alone, sets the pace: with two decoded tiles the
producer may decode group i+1 only after the consumer has issued group i and group i-1 has drained, so every group
costs a decode plus two mbarrier hand-offs plus (at 128 tokens a tile) the wgmma itself, 0.45-0.6 us, against data
that lands every 0.16-0.5 us (rkd). Warp specialization moved the work but not the chain. A deeper ring does not fit
at 64 x 64 x 512 (x 64 KB + hl26 104 KB + 3 x 16 KB decoded is the limit).
Next: at 64 x 128 x 256 the whole decoded W of a CTA (4 x 16 KB) fits beside x and the hl26 bytes (196 KB): no ring,
no empty barrier, the producer decodes each group as it lands and the consumer issues each group's wgmma as soon as
its full barrier fires.

## 2026-10-28 17:15 rkn (rz_v10): hl26 without a ring is still 0.5 us slower; what the stamps say (written by the resumed router)
(The 14:12 session's last run; its phase run landed at 16:26, after Raj's pause, unread until now. From here on a fresh
agent writes this notebook: I read round3_brief, round3_resume, the handoff transcript and every entry above.)
Hypothesis (14:12 Next): at 64 x 128 x 256 the CTA's whole decoded W (4 x 16 KB) fits beside x (64 KB) and the hl26
bytes (52 KB), so with no ring and no empty barrier the producer warpgroup decodes each group as it lands and the
consumer issues its wgmmas when the group's full barrier fires; the loads-only probe's 0.3 us should then survive.
Experiment: `rkn` in `kernels/lab/router/rz_v10.py` (module okc_router_rz_v10; sec_r5.py RKN5 (128, 4, HPC 2 / 4):
256 threads, warps 4-7 copy and decode, warps 0-3 multiply and run rkq's epilogue; each output times its 16-row block's
scale). `phase2.py lab/router/rz_v10` -> `results/phase_20261028_162620_lab_router_rz_v10.json` (log
results/router_phase_rz_v10.log), 5 samples each, r14's rkc and router_r5's rkq in the same container. Exact at m 128
and 33, 64, 65, 100, 127 (8.35-8.53 us there).
Measured (judge-style us, mean of 5; stamps median / max over CTAs, us from the first CTA's start):

| m128 kernel | us (5 samples) | g0 | g1 | g2 | g3 | pair in | stored | arrived | end |
|---|---|---|---|---|---|---|---|---|---|
| rkc (r14), 64 x 64 x 512 | 7.98 (7.94-8.05) | 2.59 | g1-g7 2.77 ... 4.21 | | | 4.83 | 5.57 | 6.18 | 6.74 / 6.88 |
| rkq (router_r5), 64 x 128 x 256 | **7.94** (7.90-7.97) | 1.92 | 2.58 | 3.07 | 3.46 / 3.55 | 4.22 | 5.39 | 6.06 | 6.75 / 6.88 |
| rkn HPC 2, hl26 | 8.46 (8.38-8.50) | 2.18 | 2.85 | 3.39 | 3.90 / 4.05 | 4.61 | 5.78 | 6.42 | 7.20 / 7.36 |
| rkn HPC 4, hl26 | 8.50 (8.45-8.54) | 2.14 | 2.82 | 3.38 | 3.87 / 4.03 | 4.72 | 5.79 | 6.43 | 7.20 / 7.36 |
| rkd v3, hl26 loads only (wrong output) | 4.84 | 1.76 | 1.95 | 2.59 | 3.04 / 3.10 | | | | 3.14 / 3.78 |

Conclusion: negative, +0.52 us against rkq. The decode, not the data, sets rkn's pace: its groups become visible
0.42 / 0.90 / 0.80 / 0.86 us after the hl26 bytes land (rkd), one every 0.51-0.67 us, against data every 0.19-0.64 us.
The producer starts decoding only after issuing all four groups' copies (1.76 us, as rkd's issue loop), and every
group then costs it ~0.5 us. ~110 instructions a lane per group cannot take that long by issue alone; the shared-memory
port can: a 64-k group at 64 x 128 makes rkn move ~122 KB through shared memory (the two m64n64 wgmma batches read W
twice and x once, 64 KB; cp.async writes 29 KB; the decode reads 13 KB and writes 16 KB), ~950 cycles at 128 B a
cycle, ~0.48 us at 1.97 GHz; rkq moves 96 KB a group (0.38 us) under data that takes ~0.6 us. This is gemm's finding
(coordinator 13:45: st.shared refills cut wgmma to 61-83%) for the router. With rkz (register A, drained every group),
rks / rkf (ring, CTA barriers) and rkv (warp-specialized ring) that closes hl26 decoded into shared memory for SS
wgmma at 64-256 tokens. Left untested: register-A wgmma with two A register sets (decode group i + 1 while group i's
wgmmas run, wait_group 1, the A operands fenced like the accumulators so ptxas cannot reuse them: gemm's NaN). It
reads no W through shared memory at all; the most it can win is the probe's 0.3 us at 128 tokens.
Not routed; router_r5 stands at 33-256 tokens.
Next: the same bytes count says where the router's largest gap is: 16 and 32 tokens (r14 5.11 / 5.77 us against
3.72 / 4.04 targets). r14's rt there moves 192 KB into each of 64 SMs (m16: 16 rows x 2048 k, W 128 + x 64 KB a CTA)
and 128 KB into each of 128 SMs (m32: two 16 x 512 CTAs an SM, W 32 + x 32 KB each). rkq's x-stationary tile at
NT 32 / 16 (64 rows x NT tokens x 256 k, 128 CTAs: W 64 KB + x 16 / 8 KB, an 8 / 4 KB partial) moves 80 / 72 KB into
each SM, x read by 4 CTAs instead of 16. Expect -0.5 us or more at both, if the L2 epilogue (~1.5 us at 8 KB) does not
eat it. rkn at NT 32 / 16 in the same run: there the wgmma reads only 24-40 KB a group, so hl26's decode may hide.
Modal (round 3, the 14:12 session, from the results files): 10 phase runs (rz_v1-v10), router_r5's check, claim, A/B
and profile, ptxas on CPU: ~37 H200-minutes, ~$2.9 of the $25.

## 2026-10-28 17:22 x-stationary wgmma tiles at 8-32 tokens (rkq at NT 32 / 16, rz_v11): negative, the L2 epilogue is a fixed ~2 us
Hypothesis (17:15 Next, H2 by bytes): at 16 / 32 tokens r14's rt moves 192 / 128 KB into each SM; rkq's tile at NT 32 /
16 (64 rows x NT tokens x 256 k, 128 CTAs in clusters of 2: W 64 KB + x 16 / 8 KB a CTA, x read by 4 CTAs instead of
16, L2->SM ~1.25x W) moves 80 / 72 KB, so the data phase should shrink by ~1 us, more than rkq's epilogue costs at an
8 / 4 KB partial.
Experiment: sec_r5.py RKQ5 v4-v7 = (32, 4, HPC 1), (32, 4, 2), (32, G 2, 1) and (16, 4, 1) (wgmma m64n16 / m64n8
halves: new n8 / n16 wrappers, the kernel unchanged), RKN5 v2 / v3 = hl26 rkn at (32, 4, 1) / (16, 4, 1); module
okc_router_rz_v11. `phase2.py lab/router/rz_v11` -> `results/phase_20261028_171512_lab_router_rz_v11.json` (log
results/router_phase_rz_v11.log), 4 samples each, r14's rt in the same container. All exact, also at m 2, 9, 12, 15,
17, 20, 24, 31.
Measured (judge-style us, mean of 4-5; stamps median of rep 1):

| m | r14 rt | rkq 64 x NT x 256 (32-bit) | rkq G 2 (256 CTAs) | rkn hl26 | rkq stamps: last group / pair in / stored / arrived / end |
|---|---|---|---|---|---|
| 32 | **5.59** (5.52-5.68) | 6.58 (HPC 1), 6.50 (HPC 2) | 7.24 | 7.10 | 2.85 / 3.39 / 3.94 / 4.56 / 5.20 (max 5.38) |
| 16 | **5.22** (5.14-5.26) | 6.30 | | 6.66 | 2.80 / 3.26 / 3.71 / 4.37 / 4.94 (5.12) |
| 8 | **4.78** (4.69-4.86) | 6.22 (the NT 16 kernel; m 2: 6.29) | | | 2.78 / 3.23 / 3.68 / 4.34 / 4.90 |

Conclusion: negative, +0.9 to +1.4 us. rkq's pipeline has a floor of ~6.2 us whatever the token count (m 2 and m 32
differ by 0.3 us): ~2.8 us until 64 KB of W a CTA has landed (the first group only at 1.6-2.1 us) and then ~2.1-2.4 us of
epilogue even for a 4-8 KB partial (the pair push and last math ~0.5, the store and fence ~0.5, the tile's counter
~0.65, the read-back ~0.6): the k reduction through L2 is a fixed cost, not a byte cost. rt avoids it with its whole
reduction inside a cluster (st.async into DSMEM, one mbarrier), so it wins below 33 tokens even with 1.6-2.4x the bytes
into each SM. H2 at 8-32 tokens therefore needs the partials reduced inside a cluster, i.e. at most 16 k slices a tile,
which with 64-row wgmma tiles means 64 or fewer CTAs; with rt's 16-row tiles that is what r14 already runs. hl26 (rkn)
adds 0.4-0.6 us on top at NT 16-32 too. Not routed.
Next: hl26 decoded into registers (register-A wgmma, two A buffers) at 128 / 256 tokens (rky, rz_v12, running): the one
hl26 pipeline that moves no W through shared memory after the copy.

## 2026-10-28 17:26 hl26 decoded into registers (rky, rz_v12): a tie at 128 tokens, +0.34 us at 256; hl26 closed for 33-256
Hypothesis (17:15): the one hl26 pipeline that moves no W through shared memory after the copy: each warp decodes its
16-row block's 32 pairs a lane straight into wgmma A fragments (hl26's 'wg' order), into one of two register buffers,
while the other buffer's register-A wgmmas run; wait_group 1 frees the buffer two groups back, and those A registers
are fenced ("+r") after that wait, as the accumulators are, so ptxas cannot reuse them early (gemm's NaN). Math and
epilogue are rkq's; each output times its block's scale. Expect the loads-only probe's ~0.3 us at both shapes.
Experiment: `rky` in sec_r5.py (RKY5 (128, 4, 2), (256, 4, 4), (256, 4, 2)), module okc_router_rz_v12. ptxas (CPU,
`ptxas_stats.py lab/router/rz_v12`, results/router_ptxas_rz_v12.log): 155 / 218 registers, no spills, no stack, no
wgmma serialization warning. `phase2.py lab/router/rz_v12` -> `results/phase_20261028_172154_lab_router_rz_v12.json`,
4 samples each; exact at m 128, 256 and 33, 65, 100, 127, 129, 200, 255.
Measured (judge-style us, mean of 4; stamps median, us):

| m | r14 rkc | router_r5 rkq | rky (hl26, register A) | last group: rkq / rky | end: rkq / rky |
|---|---|---|---|---|---|
| 128 | 8.08 | **7.95** (7.89-8.03) | 7.96 (7.90-8.00) | 3.47 / 3.36 | 6.72 / 6.72 |
| 256 | 10.45 | **10.06** (10.03-10.14) | 10.40 (HPC 4), 10.58 (HPC 2) | 4.27 / 4.50 | 8.78 / 9.15 |

Conclusion: negative. At 128 tokens the last group is visible 0.11 us sooner and the kernel ends at the same time (the
finish now waits for each block's scale, one more dependent load after the counter); at 256 tokens the groups land
0.2 us later than rkq's: a 64 x 256 x 256 CTA does 16.8 MFLOP of hi + lo (2.1-2.6 us at the measured 1.6-1.97 GHz), so
the math is as critical as the data there, and a decode in the warps that issue the wgmmas delays it. With rkz, rks,
rkf, rkv and rkn that closes hl26 at 33-256 tokens for this lab: its 12-24 KB a CTA are worth <= 0.3 us of data phase,
and every place to decode costs about that much. What would make it pay is a kernel whose data phase is long and whose
math and decode run in different warps without touching shared memory twice; none of the router's tiles is that.

## 2026-10-28 17:31 Pair sums added in L2 by vector red.add into one self-zeroing region a tile (rkr, rz_v13): negative
Hypothesis: rkq's epilogue after the last group (m256: 4.5 us = swap ~1.4, 32 KB store + fence ~1.65, counter ~0.65,
read-back of 16 pair sums ~0.8) could drop the read-back to 1/16 of its bytes if the pairs add into one FP32 region a
tile in L2 (atomicAdd(float4) = red.global.add.v4.f32, sm_90) and each CTA, after the counter, reads only its finished
1/KS of the tile (2 KB at 256 tokens instead of 32 KB), writes the output and re-zeroes that share for the next call
(a persistent zeroed workspace; the order of the 16 adds varies, ~1e-7 relative).
Experiment: `rkr` = rkq with that epilogue (sec_r5.py RKR5 (128, 4, 2), (256, 4, 4), (256, 4, 2)), module
okc_router_rz_v13; `phase2.py lab/router/rz_v13` -> `results/phase_20261028_172714_lab_router_rz_v13.json`, 4-5 samples;
exact at m 128, 256 and at 33, 65, 100, 127, 128, 129, 200, 255, 256 checked after hundreds of calls of the same
instance (the self-zeroing holds).
Measured (judge-style us, mean; stamps median): m128 rkc 7.70, rkq **7.61**, rkr 8.33 (rky 7.68); m256 rkc 10.18, rkq
**9.92**, rkr 10.67 / 10.87 (HPC 4 / 2). At 256 tokens rkr's "pair in" -> "stored" (the adds + fence) takes 2.62 us
against rkq's 1.71 for plain stores, and the read-back after the counter shrinks from 0.83 to 0.51 us.
Conclusion: negative (+0.7 us at both): L2 runs these vector reductions ~1.5x slower than the stores they replace, more
than the read-back saves (tile's quack SERIAL turnstile found the same cost of red.add commits, tile.md 13:56). The
partial sums' trip through L2 stays rkq's plain store + gather.

## 2026-10-28 17:45 hl26 in rt with 8-16 warps a CTA at 8-32 tokens (rtz v3-v7, rz_v14): negative; hl26 closed
Hypothesis (the 13:55 note: "a kernel whose decode is off the critical path, more warps an SM than 4"): rtz (r14's rt
on hl26) lost 0.1-0.8 us with r14's 2-8 warps a CTA; with 8-16 warps a CTA each warp decodes fewer groups and latency
hides behind the other warps.
Experiment: sec_r5.py RTZ5 v3-v7 = (G, WK, WR, MTW, NB, MI, DA) (2, 8, 1, 1, 2, 1, 8), (1, 16, 1, 1, 1, 1, 8) at 8 tokens,
(2, 8, 1, 2, 2, 2, 4), (1, 16, 1, 2, 1, 2, 4) at 16, (2, 4, 1, 4, 2, 4, 2) at 32; module okc_router_rz_v14; ptxas
54-151 registers, no spills (results/router_ptxas_rz_v14.log). `phase2.py lab/router/rz_v14` ->
`results/phase_*_lab_router_rz_v14.json` (log results/router_phase_rz_v14.log), 4 samples; all exact, also at m 2, 5,
7, 9, 13, 15, 17, 25, 31.
Measured (judge-style us, mean of 4): m8 rt **4.65**, rtz v0 (r14's shape) 4.78, v3 5.37, v4 5.34; m16 rt **5.11**,
rtz v1 5.30, v5 5.93, v6 8.73; m32 rt **5.59**, rtz v2 6.35, v7 6.60.
Conclusion: negative; more warps a CTA make rtz slower, not faster (the extra warps split the same k range more
finely, so every warp has fewer groups in flight, and the 16-warp CTAs reduce over 64-128 receive slots). With
17:26 this closes hl26 for every router kernel here: rt-style (rtz, 2-16 warps), register-A wgmma (rkz, rky), and
shared-memory-A wgmma (rks, rkf, rkv, rkn). The format, encoder, verifier and kernels stay in kernels/lab/router/.
Next: the epilogue at 128 / 256 tokens, the largest cost left (3.2 / 4.5 us after the last group lands): the tile's
counter and the read-back (~1.3-1.45 us) wait for the last chunk of every pair sum, although rkq stores the pair
sums in 4 chunks as the swap lands. rku: one counter per chunk, and each CTA owns 1/KS of every chunk, so it reads
back chunk c - 2 while it stores chunk c, and only the last chunk's slice (1/4 of the read-back) is left after the
last store.

## 2026-10-28 17:40 One counter per swap chunk, read-back pipelined behind the store (rku, rz_v15): strongly negative
Hypothesis (17:35 Next): rkq waits after its last pair-sum store for one counter of the whole tile (~0.65 us) and then
reads back its 1/KS block (0.65-0.8 us); with a counter per swap chunk and each CTA finishing 1/KS of every chunk, the
read-back of chunk c - 2 hides behind the store of chunk c and only ~1/4 of the read-back is left at the end: expect
-0.3 to -0.5 us at 128 and 256 tokens.
Experiment: `rku` = rkq with that epilogue (per chunk: stores, __threadfence, __syncthreads, thread 0's atomicAdd on
the chunk's counter; then thread 0 polls chunk c - 2's counter, __syncthreads, every thread finishes its units of that
chunk), sec_r5.py RKU5 (128, 4, HPC 2 / 1), (256, 4, HPC 4 / 2), module okc_router_rz_v15. `phase2.py lab/router/rz_v15`
-> `results/phase_*_lab_router_rz_v15.json` (log results/router_phase_rz_v15.log), 4 samples; exact at m 128, 256 and
at 33, 65, 100, 127, 129, 200, 255.
Measured (judge-style us, mean of 4): m128 rkc 7.82, rkq **7.68**, rku 11.97 (4 chunks) / 16.57 (8 chunks); m256 rkc
10.25, rkq **9.95**, rku 13.80 / 19.54. Stamps (m128, 4 chunks): pair in 4.22, last chunk stored 7.97 (rkq 5.28).
Conclusion: strongly negative: every chunk now pays a full chain of dependent L2 round trips (fence, atomic with
return, poll, read), ~0.9 us a chunk, and nothing overlaps because each step blocks the CTA. The ~1.3-1.5 us after
rkq's last store is that chain paid once; it is the floor of a counter-based k reduction (fence, ticket, poll,
gather: ~4 round trips of ~0.3 us). Ruled out with it: anything that adds round trips to the epilogue (per-chunk or
per-sub-tile counters, last-arriver schemes, which also load one CTA with the whole tile's read-back).

## 2026-10-28 17:44 The entry's router (r15f_round3, router_r5's rkq folded) against r14, interleaved: rkq still ahead
Why: the coordinator (17:30) reports router_r5's rkq on the real judge at m128 8.35 us vs r14's 7.72 (m256 10.26 vs
10.10) and calls it noise; every harness run so far had rkq ahead at both shapes, but none timed the folded entry.
Experiment: measure's `kernels/lab/measure/ab.py r15f_round3 r14_round2 r15f_round3 r14_round2 --only
m128:router,m256:router,m32:router --pairs 40` -> `results/ab_20261028_174140_r15f_round3+r14_round2+r15f_round3+r14_round2.json`
(log results/router_ab_r15f.log; 60 s wall; H200 at 1980 MHz).
Measured (judge statistics per listing, x vs SGLang; then mean over listings vs r14 +/- 2 SE): m32 (identical code)
r15f 2.816 / 2.780, r14 2.833 / 2.798: -0.63% +/- 1.80; m128 r15f **2.050 / 2.041**, r14 2.011 / 2.022: **+1.43% +/- 1.80**;
m256 r15f **1.707 / 1.716**, r14 1.661 / 1.674: **+2.59% +/- 1.80**. Raw replay us: m128 12.03 / 12.06 vs 12.22 / 12.18,
m256 14.24 / 14.18 vs 14.53 / 14.43.
Conclusion: folded inside the entry, rkq is ahead of r14's rkc at 128 and 256 tokens by the same ~0.1-0.3 us as in the
14:00 A/B; the real judge's single m128 reading is not reproduced here (placement or that run's noise). No reason
from this side to route m128 back to rkc.

## 2026-10-28 17:50 Loads issued only PD groups ahead of the math (rke, rz_v16): negative; the 256-token tail is the swap
Hypothesis: at 256 tokens rkq's "pair in" comes 1.45 us after the last group lands, against ~0.6 us for the last
group's half of the math plus the first 8 KB swap chunk; if the 16.8 MFLOP a CTA runs behind the data because the
first wgmma waits for the whole issue loop (2.37 us; group 0 lands much earlier), issuing group i + PD just before
waiting for group i starts the math ~1 us sooner and should pull "pair in" (and the end) forward by up to ~0.7 us.
Experiment: `rke<NT, G, HPC, PD>` = rkq with that issue order (sec_r5.py RKE5 (256, 4, 4, PD 1 / 2), (128, 4, 2, PD 1 /
2)), module okc_router_rz_v16; `phase2.py lab/router/rz_v16` -> `results/phase_*_lab_router_rz_v16.json` (log
results/router_phase_rz_v16.log), 4 samples; exact at m 128, 256, 33, 65, 100, 127, 129, 200, 255.
Measured (judge-style us, mean of 4; stamps median):

| m | kernel | us | issued | g0 | g3 | pair in | end |
|---|---|---|---|---|---|---|---|
| 256 | rkq (router_r5) | **9.96** | 2.37 | 2.40 | 4.29 | 5.73 | 8.85 |
| 256 | rke PD 1 | 10.37 | 0.80 | 1.90 | 4.80 | 6.18 | 9.26 |
| 256 | rke PD 2 | 9.96 | 1.46 | 1.98 | 4.29 | 5.76 | 8.83 |
| 128 | rkq (router_r5) | **7.79** | 1.84 | 1.89 | 3.42 | 4.19 | 6.70 |
| 128 | rke PD 1 / PD 2 | 8.46 / 7.85 | 0.67 / 1.09 | 1.73 / 1.78 | 4.08 / 3.47 | 4.94 / 4.27 | 7.36 / 6.74 |

Conclusion: negative. PD 2 starts the math 0.4 us sooner and changes nothing after the last group (pair in 5.76 vs
5.73), so the 1.45 us is not a math backlog: it is the last group's half (~0.3-0.4 us at the throttled clock) and the
swap itself (the peer's first 8 KB chunk behind a 32 KB push at the ~20-25 GB/s an SM DSMEM gives, rkx 13:55). PD 1
(two groups in flight) starves the data phase (last group 0.5-0.65 us later). rkq's all-up-front issue stands.

## 2026-10-28 17:55 Where r14's rt spends 8-32 tokens: per-CTA stamps (rts, rz_v17)
Why: the 16 / 32-token router shapes are 1.4 / 1.7 us above their targets, more than 128 tokens, and rt was never stamped.
Experiment: `rts` = r14's rt_kernel verbatim (v0-v2 = r14's three instances) plus %globaltimer stamps by thread 0 (start,
prologue loads issued, the math of each group done, cluster barrier passed, partial pushed, every slot of the CTA's units
in, end) and r14's mode-1 no-reduction probe; module okc_router_rz_v17. `phase2.py lab/router/rz_v17` ->
`results/phase_*_lab_router_rz_v17.json` (log results/router_phase_rz_v17.log), 4 samples. This container's 2 one - two
was 4.93 us (usually 4.0-4.4), so its judge-style times read ~0.5 us low; compare within it. %globaltimer ticks every
256 ns here (measure), so a phase under ~0.5 us is coarse.
Measured (judge-style us, mean of 4; stamps median / max over CTAs):

| m, config | rt | rts | no-reduction probe | issued | group 0 / 1 / 2 / 3 math done | cl wait | slots in | end |
|---|---|---|---|---|---|---|---|---|
| 8, G4 WK4 MTW1 NB4 (128 CTAs x 4 warps, S 8) | 4.20 | 4.26 | 3.70 | 0.54 | 2.56 / 2.59 / 2.62 / 2.66 (3.02) | 2.69 | 3.04 | 3.46 / 3.71 |
| 16, G4 WK8 MTW2 NB4 (64 x 8, S 4) | 4.56 | 4.69 | 4.07 | 1.09 | 2.82 / 2.94 / 3.07 / 3.17 (3.33) | 3.23 | 3.55 | 4.21 / 4.26 |
| 32, G4 WK2 MTW4 NB2 (256 x 2, S 16) | 5.09 | 5.20 | 4.63 | 0.42 | 1.79 / 2.02 / 2.66 / 3.25 (3.76) | 3.28 | 3.86 | 4.46 / 4.64 |

Reading: (1) The cluster reduction costs ~0.5-0.6 us at all three (rt minus probe), the push itself nothing; most is
waiting for the slowest CTA of the cluster (slots in) and the finish. (2) At 8 and 16 tokens all groups are in flight
from the start (NB 4) and land together, ~2.6-3.2 us after the start (the DRAM stream of W). (3) At 32 tokens a stage
holds 64 registers (MTW 4), so rt keeps only 2 of its 4 groups in flight: groups 2 and 3 land one and two round trips
later (2.66, 3.25 us; max 3.76) while groups 0-1 are in by 2.0: the data phase is latency-serialized, ~0.6-1.0 us
longer than it needs to be.
Next: rtw (rz_v18, running): rt with every group's W copied up front into shared memory by cp.async (each lane its own
8 x 16 B a group, waited for with its own wait_group, no barrier), x in registers NB deep: all of W in flight at 32 tokens.

## 2026-10-28 17:58 rt with W staged in shared memory by cp.async, all groups up front (rtw, rz_v18): negative
Hypothesis (17:55 Next): at 32 tokens rt keeps 2 of 4 groups in flight (64 registers a stage); copying every group's
W into shared memory up front (each lane its own 8 x 16 B a group, own wait_group, no barrier) puts all of W in flight.
Experiment: `rtw` (rts with that prologue; x in registers NB deep), module okc_router_rz_v18, instances = r14's rt v0 /
v1 / v2 shapes plus (G4 WK2 MTW4) NB 4 / NB 1 and (G4 WK4 MTW4) NB 2. `phase2.py lab/router/rz_v18` ->
`results/phase_*_lab_router_rz_v18.json` (log results/router_phase_rz_v18.log); all exact (also m 2, 7, 9, 15, 17, 24, 31).
Measured (judge-style us, mean of 4): m32 rt **5.44**, rtw 7.42-7.68 (all four); m16 rt **4.92**, rtw 6.08; m8 rt
**4.53**, rtw 5.65. Stamps: issuing the cp.async copies takes until 3.0-3.1 us (m32, m16; rt's register loads: 0.4-1.1
us) and the first group is in only at 3.3-3.6 us.
Conclusion: negative by 1.1-2 us: 16-byte cp.async issues far slower than ld.global into registers here (the per-SM
request path skinny and gemm measured, README), so the latency rt hides with register loads comes back as issue time.
Next (running, rz_v19): r14's rt with deeper register stages at 32 tokens (NB 3-4 with one accumulator set, DA 1, to
make room), ptxas checked for spills.

## 2026-10-28 18:03 r14's rt with deeper register stages at 32 tokens (rts v3-v7, rz_v19): negative
Hypothesis (17:58 Next): 3-4 groups in flight a warp at 32 tokens (NB 3 / 4, with one accumulator set, DA 1, to make
room) land groups 2-3 a round trip sooner.
Experiment: rts instances (G, WK, WR, MTW, XS, NB, MI, DA, NS) v3 (4, 2, 1, 4, 0, 3, 4, 1, 0), v4 NB 4 DA 1, v5 NB 3 DA 2,
v6 NB 4 MI 2 DA 1, and at 16 tokens v7 = r14's v1 with DA 2; module okc_router_rz_v19. ptxas (results/router_ptxas_rz_v19.log):
v3 230 / v5 248 registers without spills; v4 / v6 255 registers and 92 B of spills. `phase2.py lab/router/rz_v19` ->
`results/phase_*_lab_router_rz_v19.json` (log results/router_phase_rz_v19.log), 4 samples; all exact (m 9, 15, 17, 24, 31 too).
Measured (judge-style us, mean of 4): m32 rt **5.31**, rts v2 (= rt) 5.27, NB 3 DA 1 5.87, NB 3 DA 2 5.99, NB 4 7.18 /
6.89 (spills); m16 rt **4.72**, rts v1 4.83, DA 2 4.91. Stamps (m32 NB 3): loads issued at 0.93 us (NB 2: 0.42), group 0
in at 2.19 (1.81), group 1 at 3.49 (2.05).
Conclusion: negative: more loads in flight a warp make every group land later, not sooner (the same per-SM request
path rtw hit); NB 2 is rt's optimum at 32 tokens, as the round-1 sweeps found. With rtw this leaves r14's rt configs at
8-32 tokens in place: the remaining 1.4-1.7 us to the 16-bit targets at 16-32 tokens sits in the W stream itself
(groups land 1.8-3.3 us after the start) and ~0.5-0.6 us of cluster reduction.

## 2026-10-28 18:09 rt at 8 / 16 tokens with less or more W in flight, on 128 SMs (rts v8-v13, rz_v20): ties at best
Hypothesis: the stamps (17:55) show r14's m16 config (64 CTAs x 8 warps, S 4) landing W at 2.8-3.2 us against 2.6 at
m8 (128 CTAs): on all 128 SMs with S 8, and with 2-3 instead of 4 groups in flight a warp (32 tokens: less in flight
landed sooner), 16 tokens should approach 8 tokens' data phase.
Experiment: rts instances v8 (G4 WK4 MTW2 NB2, S 8, 128 CTAs x 4 warps), v9 (same, NB 4), v10 (NB 3), v11 (G4 WK8 MTW2
NB2, S 4), v12 / v13 = r14's m8 config with NB 2 / 3; module okc_router_rz_v20. `phase2.py lab/router/rz_v20` ->
`results/phase_*_lab_router_rz_v20.json` (log results/router_phase_rz_v20.log), 4 samples; all exact (m 2, 7, 9, 15 too).
Measured (judge-style us, mean of 4): m16 rt **5.04**, v9 5.14, v11 5.18, v8 5.25, v10 5.30; m8 rt **4.64**, v13 4.67,
v12 4.82. Stamps: v9 lands its last group at 2.83 us (r14's m16 config 3.17 in rz_v17) and still ends no sooner (max
4.19 vs 4.26 us); NB 2 at 8 / 16 tokens lands group 1 one round trip late, as at 32 tokens with NB 2.
Conclusion: negative / ties; r14's rt configs stand at 8 and 16 tokens (the round-1 and round-2 sweeps found the same).

## 2026-10-28 18:11 Which CTAs end late, and always the same ones? (skew.py, rz_v21)
Why: every router kernel ends when its slowest CTA does; if the late CTAs were the same every call, giving them less k
would pull the end forward.
Experiment: new tool `kernels/lab/router/skew.py` (phase2.py's mount pattern): 30 eager calls a config, each after the
1 GiB read, raw per-CTA stamps with %smid in column 15 (added to rke / rts in rz_v21; rke PD 3 = rkq). Configs: m256 and
m128 rkq, m8 rt v0, m32 rt v2. -> `results/skew_20261028_180918_lab_router_rz_v21.json` (log results/router_skew_rz_v21.log).
Measured (us, medians over calls): last data stamp max - median over CTAs m256 0.19, m128 0.13, m8 0.36, m32 0.42; end
max - median 0.18-0.22 at all four; Spearman rank correlation of a CTA's last-data time between calls, by CTA index /
by SM: m256 +0.08 / +0.15, m128 +0.15 / +0.21, m8 +0.23 / +0.21, m32 +0.38 / +0.55; a CTA lands on the same SM as in call
0 in 0-12% of calls. Latest SMs on average: m8 SMs 0, 1, 48, 49, 32, 33 (+0.13-0.20 us), m32 36, 80, 78, 34 (+0.18-0.21).
Conclusion: the skew is small (the slowest CTA ends ~0.2 us after the median one) and mostly random per call; only at
32 tokens is it partly tied to the SM (rho 0.55), and the CTA-to-SM mapping changes every call, so a static grading of k
by CTA index cannot target it (a grading by %smid at run time could win at most ~0.2 us at 32 tokens). rt's ~0.55 us of
reduction (rt minus its probe) is therefore the latency chain itself (push, remote mbarrier, finish), not waiting for
stragglers. Closes the 18:08 Next.

## 2026-10-28 18:08 Final (round 3, router)
Deliverable: `kernels/lab/router/router_r5.py` (claimed 14:05; rkq at 33-256 tokens; in r15 / r15f_round3 now). No
router_r6: nothing in the resumed session (rz_v10 read, rz_v11-v19 run) beat router_r5's rkq at 33-256 tokens or r14's
rt at 8-32, so there is no claim run; `kernels/lab/router/build_r6.py` (r14 + an rku section in namespace rtr6, module
okc_router_ru_v1) stays as the builder for the next section; the router_r6.py / sec_r6_entry.py it wrote (rku routed,
the 4-us loser) were removed at 18:05 so nobody mistakes them for a candidate.
Router table, router_r5's claim run (`results/20261028_135819_lab_router_router_r5+r14_round2+...json`, 15 pairs, each
file twice; judge-style us; x = speedup_judge, CI = judge.py's 95% interval on the 4.4-us speedup):

| m | SGLang | r14 #1 / #2 | router_r5 #1 / #2 | r5 x (CI) #1 / #2 | r14 x (CI) #1 / #2 | code |
|---|---|---|---|---|---|---|
| 1 | 10.27-10.43 | 3.51 / 3.56 | 3.56 / 3.66 | 2.887 / 2.854 | 2.931 / 2.932 | same |
| 8 | 26.10-26.72 | 4.46 / 4.53 | 5.04 / 4.91 | 5.306 / 5.399 | 5.853 / 5.776 | same |
| 16 | 14.69-15.17 | 5.09 / 5.14 | 4.95 / 5.33 | 2.968 / 2.845 | 2.931 / 2.916 | same |
| 32 | 15.20-15.66 | 5.68 / 5.87 | 5.89 / 5.81 | 2.659 / 2.691 | 2.676 / 2.658 | same |
| 128 | 16.18-16.45 | 7.93 / 7.96 | 7.99 / 8.05 | 2.059 (2.040-2.071) / 2.032 (1.981-2.036) | 2.040 (1.996-2.036) / 2.051 (2.006-2.056) | rkq |
| 256 | 17.44-17.82 | 10.59 / 10.58 | **10.45 / 10.09** | **1.705 (1.708-1.736) / 1.728 (1.722-1.738)** | 1.650 (1.624-1.682) / 1.658 (1.621-1.666) | rkq |

Same-run score of the router loads: r5 x2.741 / x2.730 vs r14 x2.771 / x2.764 (the gap is m8 on byte-identical code, a
listing artefact). Interleaved A/Bs, which cancel it: 14:00 (r5 vs r14) m128 +0.9 / +1.1 / +2.5%, m256 +2.8 / +2.8 / +3.2%,
1-32 tokens within +-1%; 17:41 (the folded entry r15f vs r14) m128 +1.43% +/- 1.80, m256 +2.59% +/- 1.80, m32 -0.63%.
IO account (Nsight, `results/prof_20261028_140123_lab_router_router_r5+r14_round2.json`, io_account.py; L2->SM = bytes
the SMs requested from L2, over W's 8.4 MB): m128 r14 rkc 2.82x W -> r5 rkq **2.00x** (L2 writes 1.9 -> 3.5 MB); m256
3.05x -> 3.04x (6.7 MB); DRAM 1.25x / 1.50x = W + x read once in both; 1-32 tokens identical (1.09-1.44x).
This session (all exact, none routed):

| run | idea | result vs the incumbent in the same container |
|---|---|---|
| rz_v10 (rkn) | hl26 decoded by a producer warpgroup into whole tiles, no ring | m128 +0.52 us (decode ~0.5 us a group, shared-memory port) |
| rz_v11 | x-stationary wgmma tiles at NT 32 / 16 (80 / 72 KB a CTA) | +0.9 to +1.4 us at m8-32: ~2.1-2.4 us fixed L2 epilogue |
| rz_v12 (rky) | hl26 into registers, register-A wgmma, two A buffers | m128 tie, m256 +0.34 us |
| rz_v13 (rkr) | pair sums red.added into one self-zeroing region a tile | +0.7 us (vector red ~1.5x slower than stores) |
| rz_v14 | hl26 rt with 8-16 warps a CTA | +0.6 to +3.6 us |
| rz_v15 (rku) | one counter per swap chunk, read-back pipelined | +4 us (a chain of L2 round trips a chunk) |
| rz_v16 (rke) | loads issued PD groups ahead of the math | PD 2 tie, PD 1 +0.4-0.7 us |
| rz_v17 (rts) | r14's rt with stamps (diagnostic) | reduction ~0.55 us at 8-32; m32 data latency-serialized (NB 2) |
| rz_v18 (rtw) | rt with W staged up front by cp.async | +1.1 to +2 us (cp.async issue) |
| rz_v19 | rt with NB 3-4 at 32 tokens | +0.6 to +1.9 us |
| rz_v20 | rt at 8 / 16 tokens on 128 SMs, NB 2-4 | ties or +0.1 to +0.25 us |
| rz_v21 (skew.py) | per-CTA lateness across calls (diagnostic) | end spread ~0.2 us, mostly random |

Ruled out (with the 13:55-14:12 entries): hl26 in every router pipeline (rt-style 2-16 warps, register-A and
shared-memory-A wgmma, rings, warp specialization, whole-tile decode); the k reduction through L2 below 33 tokens; L2
vector reductions; more counters or round trips in the epilogue; issuing loads behind the math; deeper register stages
or cp.async staging in rt. What sets the router now: at 128 / 256 tokens bytes into and out of each SM (~45-50 GB/s in,
~32 GB/s out over DSMEM + L2 stores) and ~4 dependent L2 round trips of the counter reduction; at 8-32 tokens the W
stream from DRAM and ~0.55 us of cluster reduction (its latency chain: push, remote mbarrier, finish; 18:11).
Modal, round 3: the 14:12 session ~$2.9 (37 H200-minutes); this session 10 phase runs, one skew run, 3 CPU ptxas runs,
one A/B: ~35 H200-minutes, ~$2.7. Total ~$5.6 of $25.
Next: nothing inside this design family looks worth a router round: what is left is set by bytes into and out of each
SM (~45-50 GB/s in, ~32 GB/s out over DSMEM + L2 stores, DSMEM ~20-25 GB/s), the 4 dependent L2 round trips of the
k reduction at 33-256 tokens, the latency chain of the cluster reduction (~0.55 us) at 8-32, and the DRAM stream of W
(the skew between CTAs is ~0.2 us and mostly random, 18:11). The one untested lever I would still try: rkq's loads by
TMA (W as 1D bulk tiles, x through a 2D tensor map with the 128-byte swizzle), since rtw showed 16-byte cp.async issue is
slow and rkq spends 1.9-2.4 us in its cp.async issue loop; gemm's TMA mainloop streams ~33 GB/s an SM, so expect at
most a few tenths of a us. Otherwise the router's time is better spent on shapes with larger gaps per us of work.

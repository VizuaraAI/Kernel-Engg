# gemm notebook (BF16 layers at 128/256 tokens)

Entries newest last, in the format of `lab/README.md`.

## 2026-10-28 09:50 How cuBLAS runs the 128/256-token shapes
Hypothesis: cuBLAS loses at 1.8x the floor because its tile and split choices leave SMs idle or starve them
(few output tiles at N 2304/4096), not because of the instruction.
Experiment: `kernels/lab/gemm/probe_cublas.py` (SGLang's `_bf16_gemm_dispatch_impl`, torch.profiler kernel names,
grids and durations; judge-style time = graph replay, cold L2, 4.4 us off). Result
`results/20261028_095142_gemm_probe_cublas.json`. measure's `harness/profile.py` did not exist yet.
Measured (one container; bandwidth = all bytes / judge-style time):

| m | layer | judge-style us | TB/s | TFLOP/s | cuBLAS kernel (nvjet tile, stages, cluster) | grid (CTAs) |
|---|---|---|---|---|---|---|
| 128 | qkv_gate | 16.38 | 2.47 | 295 | 96x64, 10 st, 4x2, **splitK** 13.5 us + `splitKreduce_kernel` **3.3 us** | 8x12 (96) |
| 128 | o | 6.74 | 2.84 | 319 | 128x64, 8 st, 1x2 | 2x64 (128) |
| 128 | pooler | 24.98 | 2.81 | 344 | **64x64**, 13 st, 2x1 | 2x64 (128) |
| 128 | unpooler | 18.90 | 3.72 | 455 | 128x64, 8 st, 1x2 | 2x64 (128) |
| 256 | qkv_gate | 18.93 | 2.28 | 511 | 96x64, 10 st, 2x4 | 8x12 (96) |
| 256 | o | 8.56 | 2.51 | 502 | 128x128, 6 st, 2x1 | 2x64 (128) |
| 256 | pooler | 28.72 | 2.56 | 598 | 128x64, 8 st, 1x2 | 2x64 (128) |
| 256 | unpooler | 23.52 | 3.12 | 730 | 128x128, 6 st, 2x1 | 2x64 (128) |

Conclusion: cuBLAS fills the GPU with small tiles instead of splitting k: 64x64 tiles for pooler at 128 tokens,
so x is re-read from L2 by 64 column tiles and W by both token tiles (128 MB + 128 MB of L2-to-SM traffic for
64 MB of W). Only qkv_gate at 128 tokens splits k, and it pays a separate 3.3 us reduce kernel. qkv_gate at 256
tokens runs 96 CTAs on 132 SMs. Unpooler (N 8192, twice the tiles of pooler) is the one shape near 3.7 TB/s.
At 256 tokens pooler/unpooler are compute-bound at the floor (17.4 us is the FLOP floor), so the kernel needs
big per-SM tiles (smem bandwidth) and a k split to give every SM one.
Next: one wgmma + TMA kernel, CTA = 128 W rows x all tokens (wgmma m64nNk16 with tokens as N), k split over a
cluster, partial sums added through distributed shared memory (no atomics, no counter, no second kernel).

## 2026-10-28 10:10 Candidate 1: wgmma + TMA, k split over a cluster: correct, but slower than cuBLAS
Hypothesis: CTA = 128 W rows (two consumer warpgroups, m64nNk16 with W as the M side) x all tokens (N = 128 or
256, TMA zero-fills past m), k split over the S CTAs of a cluster, partial sums added through distributed shared
memory, W pre-swizzled into contiguous 16 KB tiles (one `cp.async.bulk` a stage), x by 2D TMA. Expected ~1.2x floor.
Experiment: `kernels/lab/gemm/g1_wgmma.py` (r10 copied as module `okc_gemm_r10copy_v1`, kernel `okc_gemm_wg_v1`);
my bench `kernels/lab/gemm/bench.py` (sweep.py's pairing, 4.4 us off, hang watchdog, `--tests` = the nine tests +
nearby m + outliers). Results `results/gemm_bench_20261028_100222_lab_gemm_g1_wgmma.json`; profile with measure's
`harness/profile.py` (used: measure 10:05) `results/prof_20261028_100558_lab_gemm_g1_wgmma.json`.
Measured (6 pairs, one container; best config per shape):

| shape | SGLang | cuBLAS (ours) | wg best (split) | note |
|---|---|---|---|---|
| m128 qkv_gate | 18.2 | 18.3 | 16.7 (4) | split 6/7: 24.5-26 (clusters do not all fit) |
| m128 o | 7.3 | 7.1 | 10.0 (2) | |
| m128 pooler | 26.7 | 27.5 | 33.6 (4) | two waves, see below |
| m128 unpooler | 19.5 | 19.6 | 21.5 (2) | ncu: DRAM 63%, L2 67%, tensor 38% |
| m256 qkv_gate | 19.2 | 19.0 | 26.7 (4) | |
| m256 o | 9.5 | 8.8 | 14.5 (2) | |
| m256 pooler | 30.7 | 29.1 | 46.4 (2) | |
| m256 unpooler | 24.2 | 24.3 | 29.2 (2) | ncu: DRAM 50%, tensor 59% |

All nine tests, m 65/120/136/200/250/257 and outlier inputs pass (probe rows exact). ptxas: 90 / 154 registers, no
spills, no wgmma serialization.
Conclusion: (1) Cluster occupancy is a hard limit: `cudaOccupancyMaxActiveClusters` at 1 CTA/SM gives 66 clusters
of 2, 39 of 3, **30 of 4 (120 CTAs), 17 of 6, 15 of 7 or 8**. So split 4 on pooler (32 clusters) and split 6-8 on
qkv_gate run in two waves; only split 2 (and 3) fill the GPU in one wave. (2) Even in one wave the mainloop is
latency-bound, not bandwidth-bound: unpooler m128 reads W at 2.9 TB/s (60% of DRAM peak) with L2 at 67% and the
crossbar-to-SM read rate at 19%; per SM that is ~22 GB/s of W with ~80 KB of W in flight. cuBLAS's unpooler kernel
fills shared memory at ~77 GB/s per SM. Ruled out: register spills, wgmma serialization, L2 evict-first on W (no change).
Next: find what caps the per-SM load rate: the W load path (one 16 KB `cp.async.bulk` vs 4 KB pieces vs 2D TMA on the
packed tiles vs 2D TMA on W as given), with per-CTA phase timestamps (start skew, first data, mainloop, reduction).

## 2026-10-28 10:15 Candidate 2: where the time goes (per-CTA phase timestamps), and the W load path
Hypothesis: the per-SM load rate is capped by the single 16 KB `cp.async.bulk` per stage.
Experiment: `kernels/lab/gemm/g2_wload.py` (module `okc_gemm_wg_v2`): wmode 0 = one 16 KB bulk copy, 1 = four 4 KB,
2 = 2D TMA over the packed tiles (no swizzle), 3 = 2D TMA over W as given (128B swizzle, cuBLAS's way); plus
`%globaltimer` stamps per CTA. Pooler/qkv_gate at split 3 (32/18 clusters of 3 fit). Result
`results/gemm_bench_20261028_101232_lab_gemm_g2_wload.json`.
Measured (us after the first CTA starts, median over CTAs, wmode 0):

| shape | first stage lands | mainloop ends | partials + barrier | reduction loop | end | judge-style | cuBLAS |
|---|---|---|---|---|---|---|---|
| m128 o (split 2) | 2.05 | 5.38 | 5.89 | 8.45 | 8.96 | 9.89 | 6.89 |
| m128 pooler (3) | 2.05 | 17.41 | 18.43 | 20.22 | 20.74 | **21.98** | 24.57 |
| m128 unpooler (2) | 2.30 | 16.90 | 17.66 | 19.97 | 20.48 | 21.67 | 18.94 |
| m256 unpooler (2) | 2.30 | 23.30 | 24.32 | 28.93 | 29.44 | 29.96 | 24.30 |
| m256 o (2) | 2.30 | 7.17 | 8.45 | 13.06 | 13.57 | 14.47 | 9.02 |

Conclusion: the W load path is not the problem (the four modes are within noise). The mainloop is good: unpooler
m128 streams W at 4.4 TB/s, pooler m128 at 4.2 TB/s on only 96 CTAs, and unpooler m256 runs the tensor pipe at ~84%
of peak in the mainloop. The losses are fixed costs: ~2 us before the first stage lands (cold DRAM, same for cuBLAS),
and **3-6 us of reduction epilogue**: the DSMEM pull loop is a chain of round trips (runtime S, nothing overlaps),
the stores are 2-byte scatters, and there are two full cluster barriers. Pooler m128 already beats cuBLAS (21.98 vs
24.57) despite this. Ruled out: the W load mode, evict-first.
Next: push the partials with `st.async` into the owner's shared memory, completing on the owner's mbarrier (router's
design in its 10:20 entry, used here), one relaxed cluster barrier, compile-time S, 16-byte staged stores.

## 2026-10-28 10:22 Candidate 3: partial sums pushed by st.async (router's design), token tiles in grid z
Hypothesis: pushing the partials from registers with `st.async ... mbarrier::complete_tx` into the owner's idle
stage buffers (one relaxed cluster barrier first, no second barrier, compile-time S), then 16-byte staged stores,
cuts the 3-6 us epilogue to under 1 us. Grid z now carries token tiles, so any m runs (m 512/1000 too).
Experiment: `kernels/lab/gemm/g3_push.py` (`okc_gemm_wg_v3`), result
`results/gemm_bench_20261028_101955_lab_gemm_g3_push.json`. All 23 checks pass.
Measured (us; phases are medians over CTAs after the first CTA starts):

| shape (nt, split) | SGLang | cuBLAS | wg | mainloop ends | sums arrived | end |
|---|---|---|---|---|---|---|
| m128 qkv_gate (128, 4) | 16.59 | 16.45 | 16.60 | 12.54 | 14.59 | 15.62 |
| m128 o (128, 2) | 7.18 | 6.84 | 8.81 | 5.12 | 6.40 | 7.42 |
| m128 o (128, 1) | 7.18 | 6.84 | 9.58 | 7.17 | 7.17 | 8.70 |
| m128 pooler (128, 3) | 24.50 | 25.60 | **21.60** | 18.43 | 20.22 | 21.25 |
| m128 unpooler (128, 2) | 20.26 | 19.68 | 20.70 | 16.90 | 18.18 | 19.20 |
| m256 qkv_gate (128x2 tiles, 3) | 19.14 | 19.08 | 21.43 | 17.15 | 18.94 | 19.97 |
| m256 pooler (128x2 tiles, 2) | 29.04 | 31.59 | 31.03 | 27.14 | 28.42 | 29.44 |
| m256 unpooler (256, 2) | 24.00 | 23.66 | 26.92 | 22.02 | 24.32 | 26.11 |

Conclusion: better, not enough. The push phase is bandwidth-bound on the SM-to-SM network: 4 MB (128 CTAs x 32 KB)
in ~1.0-1.3 us and 8 MB in ~2.0 us, i.e. ~3.5-4 TB/s aggregate for 16-byte `st.async`. The final sum + stage + store
costs 1.0-1.8 us even with no reduction at all (o m128, split 1), far more than 32 KB of stores should take; my
guess is TLB misses on the output pages after the judge's 1 GiB flush. pooler m128 is now 1.13x SGLang.
Next: (a) bulk smem-to-peer-smem copies on the TMA engine instead of 16-byte st.async; (b) prefetch the output rows'
translations at kernel start (idle producer warp).

## 2026-10-28 10:35 Candidates 4 and 5: bulk DSMEM copies and output prefetch do nothing; where the epilogue goes
Hypothesis (4): (a) one bulk `cp.async.bulk.shared::cluster.shared::cta` per peer (TMA engine) moves the partial sums
faster than 16-byte `st.async`; (b) the slow final phase is TLB misses on the output after the flush, so an idle
producer warp prefetching the output rows (`prefetch.global.L2`) at kernel start removes it.
Experiment: `kernels/lab/gemm/g4_bulkred.py` (`okc_gemm_wg_v4`), rmode 0/1 x pf 0/1 on all eight shapes,
`results/gemm_bench_20261028_102532_lab_gemm_g4_bulkred.json`; then `g5_epi.py` (`okc_gemm_wg_v5`) with stamps inside
the epilogue, `results/gemm_bench_20261028_103905_lab_gemm_g5_epi.json`. (One launch of g5 died at mount time: skinny edited
`kernels/lab/skinny/s06_final.py` while Modal was building the mount; rerun.)
Measured: all four variants within noise of each other on every shape (e.g. pooler m128 21.69/21.73/21.89/21.83 us,
unpooler m256 27.23/27.31/27.42/27.65). Inside the epilogue (o m128, split 1, no reduction at all): staging 64
BF16 values a thread with `st.shared.b16` 0.77 us, the 16-byte copy-out of 32 KB a CTA 0.77 us; the push phase is
~1.0 us per 32 KB of partials a CTA (~3.5-4 TB/s over the whole cluster network, for either copy method).
Conclusion: ruled out the copy method and output TLB misses. The push is network-bandwidth-bound (inherent to an
in-cluster k split: (S-1)/S of a 64-128 KB FP32 tile a CTA); the output write is ~42 GB/s an SM (cuBLAS pays it
too); the staging is instruction-bound. Back-of-envelope for an L2 (cluster-free) reduction, which would allow
split 4-7: writes plus reads through L2 at ~42 GB/s an SM cost more than the DSMEM push, so not pursued.
Next: stmatrix.trans staging (4x fewer instructions) and a 7-stage pipeline at 128 tokens (17% more in flight).

## 2026-10-28 10:45 Candidate 6: stmatrix staging and a 7-stage ring: neither helps
Hypothesis: `stmatrix.m8n8.x2.trans` (one instruction a thread per 8 tokens x 16 rows instead of four 2-byte stores)
cuts the ~0.8 us staging, and 7 stages (224 KB) lift the per-SM load rate at 128 tokens.
Experiment: `kernels/lab/gemm/g6_stm.py` (`okc_gemm_wg_v6`), result `results/gemm_bench_20261028_104259_lab_gemm_g6_stm.json`.
Measured (us, one container): pooler m128 split 3: 22.53 (6 stages) / 23.94 (7) vs cuBLAS 25.29, SGLang 26.18;
qkv_gate m128 split 4: 16.97 / 16.88 vs cuBLAS 16.77; unpooler m128: 20.38 / 20.45 vs 19.29; o m128: 8.76 / 9.01 vs
7.17; m256: qkv_gate 21.48, o 12.92, pooler 30.75, unpooler 27.39 vs cuBLAS 19.02, 8.87, 31.25, 24.20.
Staging is now within one 256 ns tick of the timer; the total moved by <0.3 us. 7 stages: no gain anywhere.
Conclusion: bytes in flight do not limit the mainloop (with 96-128 CTAs it is DRAM-bound at 4.4-4.7 TB/s; with 72 it
is capped at ~47 GB/s of W per SM). What remains is structural: ~2 us before the first stage lands (cuBLAS pays it
too), and a ~2.3-2.6 us epilogue for any k split (cluster barrier, ~1 us of network per 32 KB pushed, staging,
~0.5 us of output stores). cuBLAS avoids k splits on unpooler and o (64- or 128-token tiles), so it wins those; it
splits badly on pooler (64x64 tiles) and qkv_gate (96 CTAs, or a 3.3 us reduce kernel), so we win or tie there. At
256 tokens our 128-token tiles re-read W from L2 and 256-token tiles cannot get past 96 CTAs (cluster limits), so
cuBLAS stays ahead.
Next: split 5 for qkv_gate m128 (90 CTAs, if 18 clusters of 5 fit), then the round-1 entry on r11_router.

## 2026-10-28 10:50 Round-1 entry `kernels/lab/gemm/gm_r1.py` (r11_router + pooler m128 on wgmma): claim run
Hypothesis: only pooler at 65-128 tokens clearly beats cuBLAS (3-5 us in every container so far); qkv_gate m128 ties at
split 4 or 5 (the 5-CTA clusters fit, the mainloop ends 1.5 us earlier, but stragglers and a bigger push give it
back), so it stays on cuBLAS, as does every 256-token shape.
Experiment: `gm_r1.py` = `kernels/r11_router.py` verbatim (its extensions keep r11's names, identical sources) plus
`okc_gemm_wg_r1` (the candidate-6 kernel, instances nt 128 x split 2/3/4/5 and nt 256 x split 2). GEMM_CONFIG:
`('pooler', 128): {'path': 'wg', 'nt': 128, 'stages': 6, 'split': 3}`; `default()` sends pooler at 65-128 tokens there.
Before the claim, `kernels/lab/gemm/bench.py lab/gemm/gm_r1 --only m128 --tests`: 23/23 checks pass.
Command (the coordinator's): `harness/judge.py lab/gemm/gm_r1 r11_router lab/gemm/gm_r1 r11_router --only m128,m256
--pairs 15` -> `results/20261028_105006_lab_gemm_gm_r1+r11_router+lab_gemm_gm_r1+r11_router.json`. Nine tests pass
for both files.
Measured (us; speedup vs SGLang with 95% CI; speedup_judge equals speedup to 0.001 on every row):

| shape | gm_r1 #1 | r11 #1 | gm_r1 #2 | r11 #2 |
|---|---|---|---|---|
| m128 pooler | **21.80** x1.225 [1.210, 1.246] | 26.61 x0.981 | **21.62** x1.231 [1.201, 1.243] | 26.18 x1.002 |
| m128 qkv_gate | 16.88 | 17.15 | 16.53 | 16.75 |
| m128 o | 7.17 | 7.26 | 7.07 | 7.35 |
| m128 unpooler | 19.37 | 19.92 | 19.70 | 19.77 |
| m256 qkv_gate | 19.07 | 19.28 | 18.92 | 19.15 |
| m256 o | 8.99 | 9.01 | 9.04 | 8.85 |
| m256 pooler | 30.94 | 30.91 | 31.03 | 30.16 |
| m256 unpooler | 24.50 | 24.32 | 24.27 | 24.32 |
| verify 16 + verify 32 loads | x1.108 | x1.060 | x1.108 | x1.075 |

Conclusion: pooler m128 is 4.6-4.8 us (18%) faster than r11 in the same container, outside both CIs; every other
row runs the same code as r11 and differs only by noise. On the six-load score this is a factor of ~1.011-1.014
(verify 16 load from 1.086-1.107 to 1.180-1.183), i.e. about 1.274 -> ~1.29 on the judge if the gain carries over.
Next: x multicast between neighbouring row tiles (clusters of 6 or 8 fit) to test whether the ~47 GB/s-per-SM cap
at 72-96 CTAs is TMA issue or delivery.

## 2026-10-28 10:55 Candidate 7: x multicast between neighbouring row tiles: slower (negative)
Hypothesis: the ~47 GB/s-of-W-per-SM cap at 72-96 CTAs is TMA issue; if each pair of row tiles loads half of every x
tile and multicasts it (clusters of split x 2: 8 for qkv_gate, 9 needed / 15 fit; 6 for pooler, 16 / 17), each SM
issues 25% fewer bytes and the W rate rises.
Experiment: `kernels/lab/gemm/g7_mc.py` (`okc_gemm_wg_v7`, then `_v7b`): x box of 64 rows a CTA,
`.multicast::cluster`, empty barriers counting 8 x 2 consumer warps (remote arrives), a cluster barrier after init.
Results `results/gemm_bench_20261028_105320_lab_gemm_g7_mc.json` (first) and `..._105457_...` (fixed arrive). Correct (23/23 checks).
Measured (us, same container): with `mbarrier.arrive.release.cluster` on the remote arrives: qkv_gate m128 40.15,
pooler m128 52.80 (2.4x slower: a cluster-scope release on every arrive, two per warp per stage). With CUTLASS's
plain `mbarrier.arrive.shared::cluster`: qkv_gate 19.25 (no multicast 16.82, cuBLAS 16.51), pooler 23.50 (22.18;
cuBLAS 25.44). The mainloop gets longer (qkv_gate ends at 15.6 vs 12.8 us).
Conclusion: ruled out x multicast for this kernel: the two CTAs must release every stage together, and that lockstep
costs more than the halved x issue saves. The per-SM cap is not TMA x issue; I did not find what it is (in the
mainloop DRAM runs at ~71% of peak with 72 CTAs, qkv_gate, and ~91% with 96, pooler).

## Round 1 summary (gemm)
- Deliverable: `kernels/lab/gemm/gm_r1.py` (r11_router + pooler at 65-128 tokens on the wgmma kernel), claimed above:
  pooler m128 21.62-21.80 us vs r11 26.18-26.61 (x1.225-1.231 vs SGLang); other rows unchanged.
- The kernel family is correct for any m (token tiles in grid z; tested 65, 120, 130, 136, 200, 250, 257, 512, 1000)
  and offered by `configs_for()` on all eight shapes for `harness/sweep.py`.
- What bounds it: ~2 us to the first stage (cold DRAM; cuBLAS pays it too); the k-split epilogue ~2.3-3.9 us
  (cluster barrier, a push bound by the SM-to-SM network at ~3.5-4 TB/s, staging, ~0.5 us of stores); cluster
  occupancy (66/39/30/>=18/17/15/15 clusters of 2/3/4/5/6/7/8 at 1 CTA per SM); at 256 tokens the tensor pipe at ~84%
  in the mainloop, so cuBLAS's 128x128 tiles without a k split are as good.
- For round 2 (compress): W is wgmma's A operand here, so a decode stage fits as the register-sourced form (RS
  wgmma: consumers read 12-bit W from shared memory, expand to BF16 fragments, no second pass through shared
  memory); the 128-token mainloops are DRAM-bound at 4.4-4.7 TB/s, so 25% fewer bytes should take ~3.5 us off
  pooler and unpooler m128 and turn unpooler m128 (and qkv_gate m128) into wins.
- Modal: 15 runs (probe, 9 bench runs including one that failed at load and one that failed at mount, 2 profiles,
  the claim run, 2 multicast runs), about 55 minutes of H200, roughly $4-5.

## 2026-10-28 11:45 Round 2, candidate 8: 12-bit W in registers (RS wgmma): exact, but ptxas serialized it
Resumed after the 10:57 outage; none of my runs was in flight, and nothing in results/ was left unrecorded except the
gm_r1 profile already counted in the round-1 summary. compress has no notebook yet, so per the brief I implemented the
spec myself (compress's cfmt.py docstring for the rules: window of 16 exponents per 16-row block holding the block's
largest exponent, escapes only below it).
Hypothesis: with W read as 12 bits (low byte + nibble of sign and window index), expanded in registers into the A
operand of register-sourced wgmma (no second pass through shared memory), the 128-token mainloops, DRAM-bound at
4.1-4.7 TB/s, lose 25% of their bytes: ~3-4 us off pooler and unpooler m128. Caveat found while designing: at 128
tokens the tensor floor on 96 SMs (pooler split 3) is 11.0 us at 1.98 GHz, and shared-memory traffic per k16 (x fill,
W fill, W loads, B reads by both warpgroups) is ~144 B/cycle against 128, so the mainloop cannot drop below ~12-13 us.
Experiment: `kernels/lab/gemm/gm_r2.py` built by `build_gm_r2.py` = r12_round1 verbatim + `gm_r2_section.py`
(module `okc_gemm_wgc_v1`, all CUDA in `namespace okc_gemm_r2`). Format and kernel:
- per 128-row tile and 64-column k block, 12 KB: 3 planes x 256 consumer threads x 16 B, each thread's words in the
  order of its A fragment (rows g, g+8; columns 2q, 2q+1, 2q+8, 2q+9 of each k16 step); three 16-byte loads and 7
  integer instructions per k16 step (LOP3, SHF, LOP3, 4 PRMT) give the four BF16x2 registers;
- decoded weights are w * 2^(2 (56 - hb)) (exact); the epilogue multiplies each warp's sums by 2^(2 (hb - 56));
- weights below the window (1.2-1.4e-4 here: qkv 2,661, o 1,220, pooler 4,559, unpooler 3,299) decode to +-2^-15;
  a per-CTA table (<= 128 entries, <= 96 distinct rows) lists them by k block; the idle producer warp 1 waits on
  each stage, adds x[t][k] * w' - x[t][k] * decoded for its 128 tokens into a per-CTA FP32 buffer (slot per row),
  and the consumers add that buffer to their two rows before the cluster push (named barrier between them);
- prepare(): encode on the GPU, rebuild W from the words with the kernel's decoder + table + scales and require every
  weight back exactly; any failure (non-finite, table over capacity) leaves that layer on r12's paths.
  CPU test first (`scratchpad/test_c12.py`): an independent emulation of the kernel (PTX fragment layout written out
  separately) gives x @ W^T exactly for splits 2-5, probe rows exact; a zero row or a 1e30 weight falls back, an inf
  layer falls back, denormal / -0 / tiny / std-100 / std-1e-30 weights encode exactly.
`kernels/lab/gemm/bench.py lab/gemm/gm_r2 --only m128 --pairs 8 --verbose` ->
`results/gemm_bench_20261028_114435_lab_gemm_gm_r2.json` (log `results/gemm_bench_gm_r2_run1.log`).
Measured (us, 4.4 subtracted, one container; tables: max entries / rows a CTA qkv 49/44 at split 4, pooler 71/57 at 3,
unpooler 39/35 at 2, o 19/17):

| shape | SGLang | cuBLAS | r12 (wg, BF16) | wgc v1 (12-bit) | wgc mainloop (first data -> end, median CTA) |
|---|---|---|---|---|---|
| m128 qkv_gate split 4 / 5 | 17.12 / 16.94 | 16.83 | | 24.02 / 21.43 | 15.9 / 13.0 |
| m128 o split 2 | 6.99 | 6.80 | | 11.85 | 4.1 |
| m128 pooler split 3 | 25.14 | 25.72 | 22.01 (mainloop 15.4) | 29.71 | 22.0 |
| m128 unpooler split 2 | 19.18 | 18.87 | | 22.63 | 16.4 |

All outputs check (relative error and probe rows). ptxas (116 registers, no spills) warned C7513: "wgmma.mma_async
instructions are serialized due to non wgmma instructions defining input registers of a wgmma between start and end
of the pipeline stage": my double-buffered A (decode stage it+1 while stage it's group is in flight, wait_group 1)
is exactly what ptxas refuses to pipeline.
Conclusion: the format, encoder, table and correction path are right on the GPU; the mainloop is 40% slower than the
BF16 kernel because every wgmma waits for the one before it.
Next: wait_group 0 at the end of each stage (a single A buffer; the other consumer warpgroup keeps the tensor cores
busy while this one expands the next stage), and the same kernel at 256 tokens, where register-sourced A also
removes the A reads that made my round-1 kernel shared-memory bound.

## 2026-10-28 11:53 Candidate 8, v3-v4: no serialization, table by bulk copy, ping-pong turns: still 415 ns a stage
Hypothesis: (v3) with wait_group 0 per stage ptxas stops serializing and the mainloop reaches the BF16 kernel's pace or
better; (v4) the correction warp's table load (a chain of dependent cold loads, ~10 round trips) delays its first
empty-barrier arrival, so the ring stalls after 6 stages: one 2,192-byte bulk copy by the producer at kernel start
removes it; ping-pong turns (named barriers 3/4 ordering the two warpgroups' wgmma batches, CUTLASS/FA3 style) let one
warpgroup expand its next stage while the other's batch runs.
Experiment: `okc_gemm_wgc_v3` (wait 0, one A buffer, plus split 1 and the 256-token shapes), `_v4` (+ table bulk copy,
+ runtime flag pp). bench.py --only m128,m256 --pairs 8: `results/gemm_bench_gm_r2_run2.log` (v3),
`results/gemm_bench_gm_r2_run3.log` (v4; json `gemm_bench_20261028_12*`). No C7513 warning from v3 on; 110-116 regs.
Measured (us, 4.4 subtracted; mainloop = first data -> main_end, median CTA; per stage = mainloop / k blocks):

| shape (split) | SGLang | cuBLAS | v1 | v3 | v4 pp 0 | v4 pp 1 | v4 mainloop, per stage |
|---|---|---|---|---|---|---|---|
| m128 qkv_gate (5) | 17.2 | 16.7 | 21.43 | 22.03 | 20.33 | 20.52 | 11.3 us, 440 ns |
| m128 o (2) / (1) | 7.1 | 7.1 | 11.85 / | 11.77 / 13.86 | 10.43 / 12.98 | 10.56 / 13.02 | (1): 6.7 us, 415 ns |
| m128 pooler (3) | 25.5 | 24.8 | 29.71 | 30.05 | 28.46 | 29.10 | 19.2 us, 447 ns |
| m128 unpooler (2) | 19.4 | 18.9 | 22.63 | 22.21 | 21.20 | 21.31 | 14.1 us, 440 ns |
| m256 qkv_gate (3) | 19.3 | 19.1 | | 28.90 | 27.85 | 28.14 | |
| m256 o (1) | 8.9 | 8.8 | | 14.73 | 13.62 | 13.80 | |
| m256 pooler (2) | 29.0 | 30.6 | | 40.98 | 38.79 | 39.30 | 29.5 us, 460 ns |
| m256 unpooler (1) | 24.2 | 24.2 | | 35.72 | 33.90 | 34.04 | 26.9 us, 420 ns |

(r12's BF16 kernel in the same runs: pooler m128 21.78-22.36, mainloop 15.1-15.4 us = 351 ns a stage.)
Conclusion: the table copy is worth ~1-1.6 us everywhere; ping-pong turns change nothing. Every configuration, DRAM-bound
or not (o at split 1 streams only 1.8 TB/s), now runs ~415-460 ns a stage where the tensor work is 259 ns at 1.98 GHz:
each warpgroup's stage is serial (wait for data, load, expand, issue, wait for its wgmmas to finish), and both
warpgroups wait on the same stage, so they expand at the same time and the tensor cores idle in between, whatever
order they issue in (the turns order the issue, not the execution). FA3's RS GEMM also writes its A registers only with
no wgmma in flight, so the way out is to expand ahead into registers no wgmma reads.
Next (v5): expand stage it+1 into 16 temporaries while stage it's wgmmas run, wait 0, then copy them into the A
registers with explicit movs (16 instructions instead of the whole expansion on the critical path).

## 2026-10-28 12:00 Candidate 8, v5-v6: expanding ahead while the wgmmas run gives NaN (a ptxas register hazard)
Hypothesis: expand stage it+1 into 16 temporaries t while stage it's four wgmmas run (t is not a wgmma operand, so
ptxas has no reason to serialize), wait 0, copy t into the A registers with explicit movs: the expansion leaves the
critical path and a stage costs ~mov + issue + 256 cycles of tensor work per warpgroup.
Experiment: `okc_gemm_wgc_v5` (movs `asm volatile("mov.b32")`, plus the ping-pong flag), `_v6` (+ CUTLASS-style
`warpgroup_fence_operand` on a after the wait, ping-pong removed, correction warp and epilogue correction adds through
plain shared-memory pointers so their loads batch). Logs `results/gemm_bench_gm_r2_run4.log` (v5; the first launch
died at mount: skinny edited build_sk_r2.py while Modal packaged kernels/), `results/gemm_bench_gm_r2_run5.log` (v6).
Measured: every wgc configuration on all eight shapes returns NaN/Inf (bench marks them WRONG; v4 was exact on all of
them); no C7513 warning; 112-117 registers. r12's kernels in the same runs check fine.
Conclusion: the only change from v4 is that registers are written while this warpgroup's wgmmas are in flight. An
empty asm with "+r" emits nothing into the PTX, so ptxas never sees a used after the wait: it either renames the movs
away (the wgmma then reads t, which the next expansion overwrites) or treats a as dead once the wgmma is issued and
hands its registers to the expansion. Either way the in-flight wgmmas read garbage. C7513 only catches the case where
the PTX itself redefines a wgmma operand inside the window.
Next (v7): make the copy a real instruction (a = t ^ kz with kz = (uint32_t)M >> 31, an opaque zero) and add a real
use of all 16 A registers after the wait (XOR them, store only if M < 0), so a stays live, apart from t, through the
async window.

## 2026-10-28 12:09 Candidate 8, v7-v8: exact again, but every RS variant runs ~440-460 ns a stage
Hypothesis: (v7) a real copy (a = t ^ kz, kz = (uint32_t)M >> 31) and a real use of a after the wait (XOR of the
16 registers, stored only if M < 0) keep a live and apart from t, so the expand-ahead becomes exact and takes the
expansion off the critical path; (v8) better still, no copies at all: two A buffers, each k block its own wgmma
pipeline stage (wait_group 0 at its end), the next block expanded into the buffer last read by the previous, drained
stage. Reading CUTLASS's RS mainloop, that is what C7513 actually forbids: writing a register that an already-issued
wgmma of the same pipeline stage reads; my v1 never drained, so its whole loop was one stage.
Experiment: `okc_gemm_wgc_v7`, `_v8`; bench --only m128,m256 --pairs 8: `results/gemm_bench_gm_r2_run6.log` (v7; one
launch died at mount, skinny's sec_s13.txt), `results/gemm_bench_gm_r2_run7.log` (v8; two launches died at mount,
compress's build.py, so this one went through my new `kernels/lab/gemm/bench2.py`: bench.py's code, its own image
mounting only problem/ and the candidate file). Both exact on all eight shapes, no C7513, 122-123 registers (v8).
Measured (us, 4.4 subtracted; per stage = (main_end - first_data) / k blocks, median CTA):

| shape (split) | SGLang | cuBLAS | r12 | v4 | v7 | v8 | v8 per stage |
|---|---|---|---|---|---|---|---|
| m128 qkv_gate (5) | 17.6 | 17.1 | | 20.33 | 19.99 | 20.06 | 455 ns |
| m128 o (2) / (1) | 7.5 | 7.5 | | 10.43 / 12.98 | 9.99 / 12.43 | 10.28 / 12.61 | (1) 432 ns |
| m128 pooler (3) | 25.4 | 25.4 | 22.33 (357 ns a stage) | 28.46 | 27.07 | 26.98 | 447 ns |
| m128 unpooler (2) | 20.1 | 19.4 | | 21.20 | 21.41 | 21.62 | 448 ns |
| m256 qkv_gate (3) | 19.9 | 19.5 | | 27.85 | 26.51 | 26.50 | |
| m256 o (1) | 9.3 | 9.3 | | 13.62 | 12.90 | 13.08 | |
| m256 pooler (2) | 31.5 | 29.7 | | 38.79 | 37.48 | 37.55 | 448 ns |
| m256 unpooler (1) | 24.9 | 25.2 | | 33.90 | 34.33 | 33.89 | 444 ns |

The correction-warp fix of v6 shows in the epilogue (main_end -> bar_done 0.25-0.8 us, was ~1.0-2.3 us).
Conclusion: the register hazard was the bug (v7 exact with the same structure that gave NaN in v5-v6). But neither the
copy-free double buffer nor the expand-ahead moves the stage time: 430-460 ns on every shape, DRAM-bound or not (o at
split 1 streams 1.7 TB/s), where 8 wgmmas of m64n128k16 need 259 ns and r12's SS kernel takes 357 ns while moving
more bytes a stage (32 KB vs 28). Whatever sets it is per stage and independent of where the expansion sits.
Next: remove one phase at a time (debug bits: no corrections in the correction warp, no expansion, no wgmma), timed
even though the output is wrong, to see which one the ~450 ns belongs to.

## 2026-10-28 12:12 Candidate 8, phase probes: the per-stage drain of the RS wgmmas is the cost
Hypothesis: one of three phases sets the ~450 ns a stage: the correction warp (it must arrive on every stage), the
expansion, or the RS wgmmas themselves.
Experiment: `okc_gemm_wgc_v9` = v8 + a runtime bitmask dbg (1: the correction warp skips its entries; 2: no expansion,
the raw words go to the wgmma; 4: no wgmma). bench2.py --time-wrong (times configs whose output fails, as these
probes must), --only m128 --pairs 6: `results/gemm_bench_gm_r2_run8.log`. (Probes are only offered with
OKC_GEMM_PROBE=1 from v10 on.)
Measured (ns a stage = (main_end - first_data) / k blocks, median CTA; total us with 4.4 subtracted):

| probe | pooler m128 (3), 43 blocks | unpooler m128 (2), 32 | o m128 (1), 16 |
|---|---|---|---|
| full kernel (exact) | 476 (27.82 us) | 480 (21.89) | 464 (12.52) |
| 1: no corrections | 464 (27.29) | 472 (21.70) | 464 (11.94) |
| 2: no expansion | 429 (25.49) | 440 (19.47) | 416 (11.83) |
| 4: no wgmma | 280 (20.01) | 344 (17.77) | 256 (9.61) |
| 7: loads only | 262 (18.65) | 320 (17.14) | 207 (8.16) |
| r12 / cuBLAS, same run | r12 SS kernel 357 (22.40) | cuBLAS 18.64 | cuBLAS 6.99 |

Conclusion: the correction warp costs ~10 ns a stage and the expansion ~45; the data movement alone runs 260-345 ns a
stage (unpooler at 4.6 TB/s of 12-bit W, DRAM-bound as planned; pooler at 4.2 TB/s); the RS wgmmas add 150-200 ns
on top instead of hiding under it. Every variant so far ends each k block with wait_group 0 (the C7513 rule allows
writing A registers only for wgmmas of a later pipeline stage), so both warpgroups drain the tensor pipe once a stage;
r12's SS kernel waits with 1 group in flight and never drains. The loads-only time (pooler 18.65 us total vs r12's
22.40) is the ceiling this format could reach on these shapes if the math hid completely.
Next (v10): two k blocks per pipeline stage (A buffers of 32 registers, double-buffered: 64 + 64 accumulators), so a
drain every 128 columns instead of 64.

## 2026-10-28 12:15 Candidate 8, v10 (two k blocks per drain) slower; a check and a null claim of gm_r2 as it stood
Experiment: `okc_gemm_wgc_v10`: two k blocks per wgmma pipeline stage (4 A buffers of 16 registers, 154 registers),
both stages released after the pair's wait_group 0. bench2 --only m128,m256 --pairs 6:
`results/gemm_bench_gm_r2_run9.log`. Exact everywhere, but slower: pooler m128 31.41 us (571 ns a stage), unpooler
m128 24.51, qkv_gate m128 (5) 22.36, m256 pooler 43.22. Holding each stage until its pair is done leaves ~4 of the 6
stages loading instead of 5.
Then, believing (wrongly, my clock was off) that time was short, I froze gm_r2 with nothing routed to the 12-bit kernel
(C12_CONFIG empty, the v9 kernel compiled but unused) and ran the deliverable checks:
- `harness/check_entry.py lab/gemm/gm_r2`: **134/134** (`results/check_20261028_121515_lab_gemm_gm_r2.json`).
- `harness/judge.py lab/gemm/gm_r2 r12_round1 lab/gemm/gm_r2 r12_round1 --only m128,m256 --pairs 15` (46 s wall,
  modules cached) -> `results/20261028_121545_lab_gemm_gm_r2+r12_round1+lab_gemm_gm_r2+r12_round1.json`: nine tests
  pass for all four listings; judge-style x1.0785 / x1.0839 (gm_r2) vs x1.0901 / x1.0882 (r12) over the m128 and m256
  loads. Same kernels on every shape, so this is placement and noise: gm_r2 read slower on unpooler m128 (20.44 /
  19.78 vs 19.42 / 19.48), router m128 (8.91 / 9.15 vs 8.75 / 8.76) and pooler m256 (30.50 / 31.24 vs 29.87 / 30.51).
  Its prepare() allocates ~140 MB of 12-bit copies plus encoder temporaries after r12's state; that may move where
  later buffers land (measure 10:35: placement alone moves a shape up to 5.7%).

## 2026-10-28 12:22 Candidate 8, SS-form probe: the drain, not the register-sourced form, costs the time
Hypothesis: if RS wgmmas themselves are slow, the same kernel issuing SS-form wgmmas (A from shared memory) runs a
stage faster; if the per-stage drain (wait_group 0) is the cost, SS in this structure is just as slow.
Experiment: `okc_gemm_wgc_v11` = v9 + dbg bit 8 (four SS wgmmas with A = 64 rows of the x tile: wrong values, the same
smem layout and descriptors as r12's A). bench2 --probe --time-wrong --only m128 --pairs 6:
`results/gemm_bench_gm_r2_run10.log`. ns a stage (median CTA):

| | pooler m128 (3) | unpooler m128 (2) | o m128 (1) |
|---|---|---|---|
| RS, full (exact) | 500 | 504 | 496 |
| RS, no expansion (2) | 417 | 448 | 432 |
| SS, with expansion (8) | 518 | 528 | 528 |
| SS, no expansion (10) | 465 | 480 | 464 |
| r12's SS kernel (wait_group 1, never drains) | 357 | | |

Conclusion: SS in this kernel's structure is no faster than RS (slightly slower: its A comes from shared memory too).
The structure is the cost: every 64 columns both consumer warpgroups drain the tensor pipe (wait_group 0), ~100-150 ns
a stage against r12's kernel. RS is fine; the drain per stage, which C7513 forces when A registers are rewritten, is
not. Next (v12): two k blocks per pipeline stage committed as two groups; after wait_group 1 release the first stage
and expand the second half of the next pair, so stages are held no longer than in v8 and the drain comes once a pair.

## 2026-10-28 12:30 Candidate 8, v12 (pairs, early release) slower; PIPE 1: v1's pipeline without the branch is not serialized
Experiment 1: `okc_gemm_wgc_v12`: two k blocks a pipeline stage committed as two groups, the first stage released after
wait_group 1 (`results/gemm_bench_gm_r2_run11.log`). Exact, 156 registers, slower again: pooler m128 31.81 us,
unpooler m128 24.79, qkv_gate m128 (5) 22.44, m256 pooler 41.90; and the one-block loop compiled into the same kernel
(dbg 16) also slowed (pooler 32.87 vs ~27 in v8/v9): the 64 A registers cost more than the drains they save.
After this I reverted to the exact v9 kernel and reran the deliverable checks on it (cached module):
`harness/check_entry.py lab/gemm/gm_r2` **134/134** (`results/check_20261028_122528_lab_gemm_gm_r2.json`); claim
`results/20261028_122554_lab_gemm_gm_r2+r12_round1+lab_gemm_gm_r2+r12_round1.json`: judge-style x1.083 / x1.082
(gm_r2, nothing routed) vs x1.085 / x1.081 (r12).
Experiment 2: `okc_gemm_wgc_v13`, template PIPE (separate kernel instances): PIPE 1 = v1's pipeline (decode into the
free buffer, wait_group 1, release the previous stage) with the loop body straight-line: pairs of k blocks
unconditionally, the odd block peeled after the loop. `results/gemm_bench_gm_r2_run12.log`, --pairs 6.
Measured: **no C7513**, 128 registers, exact. pooler m128 split 3: 26.19 us (PIPE 0: 27.27; r12's SS kernel 21.79),
mainloop 429 ns a stage (PIPE 0 483); unpooler m128 split 2: 20.26 (PIPE 0 21.73; cuBLAS 18.99), 432 ns a stage.
Conclusion: ptxas serialized v1 because of the runtime-conditional second step inside the loop body (`if (it + 1 < nkb)`),
not because of the double-buffered wait_group 1 pipeline: the C7513 "pipeline stage" theory of my 12:09 and 12:22
entries is wrong, and that also explains why CUTLASS's RS mainloops work. Removing the drain is worth only ~50 ns a stage
though; the RS kernel still runs ~430 ns where r12's SS kernel runs 357, and SS-form wgmmas in this kernel were no
faster (12:22). So something in this kernel's structure other than RS or the drain costs ~70+ ns a stage.
Next: PIPE 1 probes: raw words (2), SS form (8), both (10), and the correction warp taken out of the empty barriers (32).

## 2026-10-28 12:50 Candidate 8: PIPE 1 probes, an Nsight profile, PIPE 2 (loads a stage ahead): still ~430 ns a stage
Experiment: (a) `okc_gemm_wgc_v14` PIPE 1 probes (`results/gemm_bench_gm_r2_run13.log`); (b) measure's profiler on
`kernels/lab/gemm/g8_prof.py` (gm_r2 with pooler/unpooler m128 routed to PIPE 1; profiling only) against r12:
`harness/profile.py r12_round1 lab/gemm/g8_prof --only m128:pooler,m128:unpooler --no-timeline` ->
`results/prof_20261028_123245_r12_round1+lab_gemm_g8_prof.json`; (c) `okc_gemm_wgc_v15` PIPE 2 = PIPE 1 with the next
stage's three 16-byte loads issued right after this stage's wgmmas (12 spare registers), straight-line pairs again
(`results/gemm_bench_gm_r2_run14.log`). All exact, no C7513, 116-128 registers.
Measured, (a) pooler m128, ns a stage: r12's SS kernel 357; PIPE 1 RS 464; raw words 417; SS form 512; SS raw 447;
correction warp out of the barriers (32) 464; loads only (PIPE 0, 7) 274.
(b) ncu, pooler m128: r12 wg_kernel 24.83 us, DRAM 72.0 MB at 60% of peak, tensor pipe 36%, stalls barrier 26 /
long_scoreboard 20 / wait 16; wgc PIPE 1 28.35 us, **55.7 MB** from DRAM (the 12-bit format works) at 41%, tensor 32%,
stalls barrier 30 / wait 18 / short_scoreboard 11. unpooler m128: cuBLAS 22.18 us, wgc 22.91 us (51.7 MB).
(c) PIPE 2 (us, 4.4 off; ns a stage): pooler m128 26.71 (435; PIPE 0 27.23, PIPE 1 27.30, r12 21.87); unpooler m128
20.40 (432; cuBLAS 18.96); qkv_gate m128 split 5 19.91 (cuBLAS 17.00); o m128 10.22; m256 unpooler (1) 33.00 (cuBLAS
23.87); m256 pooler (2) 37.36 (30.62).
Conclusion: none of the expansion (~45 ns), the drain (~50), the correction warp (~0), the RS form, or the latency of
the consumers' shared loads explains the gap: this kernel runs ~430 ns a stage on every shape with every variant, while
the bytes it moves would allow ~270-340. With the wgmmas removed, the same pipeline runs 274; with them, ~430: the
wgmmas and the data movement do not overlap here, and SS wgmmas reading the same tile (my probe) are no better.
Next: stop refilling x (or W) after the first ring (stale data): if the stage time falls to the tensor time, the
shared-memory/L2 traffic per stage is what the wgmmas wait on.

## 2026-10-28 12:57 Candidate 8, refill probes: the 12-bit kernel is compute-bound at ~61% of tensor peak (negative)
Hypothesis: if the wgmmas wait on data movement into shared memory, stopping the refills lets the stage time fall to
the tensor time (8 x m64n128k16 = 259 ns at 1.98 GHz).
Experiment: `okc_gemm_wgc_v16` = v15 + dbg 64 (the producer stops refilling x after the first ring, stale data), 128
(stops refilling W), 192 (both), 96 (no x refill, correction warp out). PIPE 2, bench2 --probe --time-wrong
--only pooler,unpooler --pairs 6: `results/gemm_bench_gm_r2_run15.log`.
Measured (ns a stage, median CTA):

| PIPE 2 | pooler m128 (3) | unpooler m128 (2) |
|---|---|---|
| normal (exact) | 447 | 480 |
| no x refill (64) | 428 | 424 |
| no W refill (128) | 422 | 424 |
| no refill at all (192) | 423 | 432 |
| no x refill, correction warp out (96) | 411 | 424 |

Conclusion: with nothing loaded after the first ring, the consumers still take ~425 ns a stage: the register-sourced
kernel is compute-bound in its own consumer loop at ~61% of tensor peak (259 ns of math in ~425), independent of the
data. r12's SS kernel at the same shape runs 357 ns a stage including its DRAM wait, so >= 73%. Cutting W's DRAM
bytes by 25% (ncu: 55.7 vs 72.0 MB) therefore cannot pay at 128 tokens on this kernel: it is not waiting on them.
Ruled out, with measurements, as the cause: the C7513 serialization (fixed: straight-line loop), the per-stage drain
(~50 ns), the expansion (~45 ns, hidden by PIPE 2), the correction warp (~0-15 ns), the latency of the consumers'
shared loads (PIPE 2), the x and W refills (this entry). What remains is the issue rate of 128-token RS wgmmas
(m64n128k16, two consumer warpgroups) together with the per-stage instruction stream; I did not separate those two.
Deliverable: `kernels/lab/gemm/gm_r2.py` routes nothing to the 12-bit kernel (C12_CONFIG empty); it is r12_round1
plus an unused, exact 12-bit path, and should not be merged.

## Round 2 summary (gemm)
- Built a lossless 12-bit path end to end: my own encoder for the coordinator's format (window of 16 exponents per
  16-row block holding the block's largest exponent; low byte + nibble; escapes as w' and -decoded in a per-CTA table),
  with a bit-exact rebuild of W in prepare() and per-layer fallback; a wgmma kernel that expands 12-bit W into
  register-sourced A fragments (7 integer instructions per k16 step) and applies the escapes from the shared x tile
  through the idle producer warp. Exact on every shape and check (check_entry 134/134 with the path compiled in).
- It loses everywhere: best exact variant (PIPE 2) pooler m128 26.4-26.7 us vs r12 21.8-22.3; unpooler m128 20.2-20.4
  vs cuBLAS 19.0; qkv_gate m128 19.9 vs 17.0; m256 33-37 vs 24-31. Compute-bound at ~425 ns a 64-column stage.
- Findings worth reusing: (1) ptxas C7513 serializes wgmmas when the loop body around a double-buffered RS pipeline
  has a runtime-conditional step; the same pipeline written straight-line (pairs + peeled tail) is not serialized.
  (2) Writing registers during an RS wgmma's flight that no wgmma names is not safe: an empty asm "+r" fence emits
  nothing into the PTX, ptxas reuses the A registers and the in-flight wgmma reads garbage (NaN); a real use after the
  wait (or the A buffer itself as the target) fixes it. (3) `kernels/lab/gemm/bench2.py`: bench.py with its own image
  mounting only problem/ and the candidate file, immune to "modified during build process" (5 of my launches died of it).
- gm_r2 claim runs (nothing routed): parity with r12 within noise (judge-style x1.083/x1.082 vs x1.085/x1.081, and
  12:15's x1.079/x1.084 vs x1.090/x1.088, where gm_r2 read slower on a few cuBLAS shapes: placement of its extra
  ~140 MB, if anything).
- Modal, round 2: 15 bench launches (5 died at mount, no GPU time), 1 profile, 3 check_entry and 3 claim runs, about
  45 minutes of H200, roughly $4.5 of $25.
- Final file checks (gm_r2 as delivered: the v16 kernel compiled in, nothing routed): `harness/check_entry.py
  lab/gemm/gm_r2` **134/134** (`results/check_20261028_123819_lab_gemm_gm_r2.json`); claim `harness/judge.py
  lab/gemm/gm_r2 r12_round1 lab/gemm/gm_r2 r12_round1 --only m128,m256 --pairs 15` ->
  `results/20261028_123849_lab_gemm_gm_r2+r12_round1+lab_gemm_gm_r2+r12_round1.json`: judge-style **x1.069 / x1.087**
  (gm_r2) vs **x1.081 / x1.083** (r12) over the 128- and 256-token loads; same kernels on every shape, so noise and
  placement (unpooler m128 #1 read 20.58 vs 19.50-19.66 on identical cuBLAS code).
- Next experiment: separate the RS wgmma issue rate from the rest of the consumer loop with a microbenchmark (one CTA,
  data resident, m64n128k16 RS vs SS, 1-4 groups in flight). If RS at 128 tokens is inherently ~60% of peak, the 12-bit
  format belongs on mma.sync kernels (compress's m1/m8, skinny's m16/m32) and not on these shapes.

## 2026-10-28 13:30 Round 3, MMA-rate microbenchmark: the wgmma loop is not capped at 61%; the clock and st.shared are
Hypothesis (round 3 brief, step 1): round 2's 12-bit kernel ran ~425 ns a 64-column stage even with no loads after the
first ring, ~61% of the tensor peak at 1.98 GHz. Either register-sourced (RS) m64n128k16 wgmma is inherently slow at
128 tokens, or something in that kernel is. A microbenchmark with the data resident in shared memory separates them.
Experiment: `kernels/lab/gemm/mma_bench.py` (module `okc_gemm_mmab_v1..v3`, own Modal image mounting only itself):
132 CTAs (one per SM, ~197 KB of shared memory each), warpgroup 0 producer, 1-3 consumer warpgroups looping wgmma over
a ring of 2-8 stages (64 k-columns each, 128-byte swizzle, r14's descriptors). Forms: SS; RS with A loaded once
(issue rate); RS with A by ld.shared.v4 each stage (fragment order, double-buffered in straight-line stage pairs);
RS 12-bit (3 ld.shared.v4 + round 2's decode8 into the free buffer after wait_group 1); RS 12-bit in round 2's PIPE 2
order (words a stage ahead, expansion at the top of the next stage), written straight-line. Pipelines: none; a
full/empty mbarrier handshake per stage; refills by cp.async.bulk from an L2-resident buffer (132 and 33 CTAs); refills
by st.shared.v4 from the producer warpgroup (with / without fence.proxy.async). Utilization = ideal cycles (64 per
m64n128k16, 128 per m64n256k16 per SM) / measured clock64 cycles, median CTA (spread over CTAs within 1% unless noted);
GHz = cycles / globaltimer ns. Results `results/gemm_mmab_20261028_132455.json` (run 2) and `..._132924.json` (run 3),
logs `results/gemm_mmab_run{1,2,3}.log`. Run 1 measured nothing (my size check compared bf16 elements with bytes) but
its ptxas log showed C7514 serialization on 11 variants: my epilogue summed the accumulators without a fence after the
last wait_group 0, so the reads could be hoisted into the async window; with the fence (runs 2-3) no variant is
serialized.
Measured (per-cycle utilization of the tensor peak; GHz under that load; TFLOP/s over the 132-CTA grid):

| loop (2 consumer WGs unless noted) | no barriers | + mbarrier per stage | + TMA refills from L2 (132 CTAs) | + st.shared refills |
|---|---|---|---|---|
| SS m64n128k16, 1 WG | 100.0% 1.70 GHz 911 | 100.0% | | |
| SS m64n128k16 | 100.0% 1.70 908 | 97.3% 1.71 | 99.9% 1.59-1.61 GHz 848-862 | 61.2% (62.7 without the proxy fence) |
| SS m64n128k16, separate B a WG (pingpong data) | 100.0% 1.69 904 | | | |
| SS m64n128k16, 3 WGs / 2 m-blocks a WG | 99.9% / 100.0% | | 2 m-blocks: 99.9% 1.61 860 | |
| SS m64n256k16, 1 WG / 2 WGs | 100.0% 1.72 921 / 99.9% 918 | 99.9% | 99.9% 1.63 873-876 | 82.6% (85.3) |
| RS, A in registers once, n128 / n256 | 100.0% 1.73 924 / 99.9% 924 | | | |
| RS, A by ld.shared, n128 1 WG / 2 WGs / n256 | 80.0% / 99.9% / 99.9% | 2 WGs 97.0% | 98.2-98.5% 1.59 802-826 | 61.7-63.2% |
| RS 12-bit (load + expand after the wait), n128 | 100.0% | 89.0% | 94.2% 1.60 GHz 755 | |
| RS 12-bit, n128, 2 m-blocks a WG (256 rows) / n256 | | | 99.9% 1.61 862 / 99.9% 1.63 878 | |
| RS 12-bit in round 2's PIPE 2 order, straight-line | 99.9% | | 95.7% 1.59 813 | |
| commit group 1 wgmma with wait 0 / 1, 2 with wait 1, 4 with wait 0, 8 with wait 1 (SS n128) | 93.7 / 100 / 100 / 99.9 / 100% | | | |

Conclusion: (1) every wgmma form reaches 94-100% of the per-cycle tensor peak with the data in shared memory, with a
barrier per stage and with TMA refills, at 128 and at 256 tokens, with one or two consumer warpgroups (one RS
warpgroup that loads its own A reaches only 80%: two are needed to hide the loads). RS is not slower than SS; m64n128
is not slower than m64n256; ping-pong data layouts and commit-group size (>= 2 wgmmas, or wait 1) do not matter.
(2) What does cap the rate is the clock: under full tensor load the H200 runs 1.69-1.73 GHz with data resident and
1.59-1.64 GHz with TMA refills (power: 700 W limit), not 1.98. The real ceiling is ~850-925 TFLOP/s on 132 SMs, so
"% of peak at 1.98 GHz" overstates every loss by ~20%: round 2's 425 ns a stage at ~1.6 GHz is ~680 cycles, 75% per cycle,
and the 12-bit stream at 128 tokens is right at the compute floor (pooler m128 on 128 SMs at 1.6 GHz: 10.3 us of MMA
vs 10.9 us for 50 MB at 4.6 TB/s). (3) Refilling shared memory with st.shared (generic proxy) while wgmmas read it cuts
the MMA rate to 61-63% at n128 and 83-85% at n256, with or without fence.proxy.async: TMA writes cost nothing, generic
writes do. Ruled out by measurement: decoding 12-bit W into swizzled BF16 shared memory for SS wgmma (brief step 2,
first option) would write 16 KB a stage through that path. (4) Round 2's loop lost ~20% per cycle to something in
that kernel, not to RS or the decode: the same decode in the same order runs 95.7% here when straight-line.
Next: round 2's exact 12-bit kernel with this benchmark's loop (decode after the wait, tail peeled, arrive predicated in
the asm, no fence on the A registers) as PIPE 3, next to round 2's PIPE 2 in one module (`gm_r3`).

## 2026-10-28 13:34 gm_r3 PIPE 3 (the microbenchmark's loop in the real 12-bit kernel): no faster than round 2's loop
Hypothesis: round 2's exact 12-bit kernel with the microbenchmark's consumer loop (PIPE 3: issue stage it, wait_group
1, release stage it-1 by a predicated arrive, wait for stage it+1, load and expand it into the free A buffer; pairs
straight-line, tail peeled; 94% per cycle in the microbenchmark with TMA refills) runs ~340 ns a stage instead of
round 2's ~435, which would put unpooler m128 at ~17.5 us (cuBLAS ~19.5) and pooler m128 at ~22.5.
Experiment: `kernels/lab/gemm/gm_r3.py` = r14_round2 verbatim + `gm_r3_section.py` (made from gm_r2_section.py by
`make_gm_r3_section.py`, asserted replacements only; module `okc_gemm_r3c_v1`, namespace `okc_gemm_r3`, PIPE 3 on splits
2/3/5 and round 2's PIPE 2 on splits 2/3 in the same module), built by `build_gm_r3.py`. ptxas: 122-127 registers, no
spills, no C7513/C7514. `bench2.py lab/gemm/gm_r3 --only m128 --pairs 6 --verbose`,
`results/gemm_bench_20261028_133346_lab_gemm_gm_r3.json` (log `results/gemm_bench_gm_r3_run1.log`). All outputs exact.
Measured (us, 4.4 subtracted, one container; ns a stage = (main_end - first_data) / k blocks, median CTA):

| shape | SGLang | r14 (its path) | cuBLAS | 12-bit PIPE 3 | 12-bit PIPE 2 (round 2) |
|---|---|---|---|---|---|
| m128 qkv_gate (split 5) | 17.34 | 15.46 (quack) | 16.90 | 19.80, 440 ns a stage | |
| m128 pooler (split 3) | 25.31 | 22.21 (quack) | 26.23 | 26.69, 456 ns | 26.42, 438 ns |
| m128 unpooler (split 2) | 19.82 | 19.52 (cuBLAS) | 19.52 | 20.75, 432 ns | 20.54, 432 ns |
| m128 o | 6.94 | 7.05 (cuBLAS) | 7.05 | | |

Conclusion: the loop that runs 94% per cycle in the microbenchmark runs exactly as slowly as round 2's in the real
kernel (432-456 ns a stage either way). So the ~25% gap between the microbenchmark (341 ns at 1.60 GHz) and the real
kernel is not the loop's code; it is the conditions: data from DRAM rather than an L2-resident buffer, the 2D TMA of x,
the correction warp, or the clock under the judge's timing (a 1 GiB read before every replay).
Next: clock64 stamps in the real kernel (first data and main end) give its SM clock and cycles a stage directly.

## 2026-10-28 13:37 gm_r3 clock stamps: the real kernel runs 1.70-1.73 GHz and 731-758 cycles a stage (68-70%)
Hypothesis: the gap between the microbenchmark (543 cycles a stage, 94%) and the real kernel (~435 ns) is the clock
under the judge's timing (a 1 GiB read before every replay), not the loop.
Experiment: `okc_gemm_r3c_v2` = v1 + clock64 at first data and main end (consumer thread 128, ts slots 11-12); phases()
reports the SM clock and cycles a stage; r14's BF16 SS kernel (gemm round 1, `wg`) in the same container; probe dbg 32
(correction warp out of the barriers, no escape corrections: off by at most x * 2^-15 a weight, so it still passes).
`bench2.py lab/gemm/gm_r3 --only pooler,unpooler --pairs 6 --probe`, log `results/gemm_bench_gm_r3_run2.log`.
Measured (us, 4.4 subtracted; median CTA):

| shape | SGLang | r14 path | wg (BF16 SS) | 12-bit PIPE 3 | PIPE 2 | PIPE 3, dbg 32 | SM clock | cycles a stage (ideal 512) |
|---|---|---|---|---|---|---|---|---|
| m128 pooler (split 3) | 25.23 | 22.35 (quack) | 22.21 | 26.87 | 26.49 | 24.77 | 1.72-1.73 GHz | 758 / 748 / 751 |
| m128 unpooler (split 2) | 18.83 | 19.23 (cuBLAS) | 20.22 | 20.53 | 20.56 | 19.54 | 1.70 GHz | 739 / 734 / 731 |

Conclusion: the clock is not it: the real kernel runs at 1.70-1.73 GHz (higher than the microbenchmark under TMA
refills) and spends 731-758 cycles a stage, 68-70% per cycle, against 543 for the identical loop in the microbenchmark.
The correction warp does not slow the loop (dbg 32: same cycles a stage) but its lag costs 1-2 us at the end (the
consumers wait for it at bar.sync 2 before adding the corrections): pooler 24.77 vs 26.87, unpooler 19.54 vs 20.53.
Remaining structural difference: during the mainloop the real kernel's idle producer warps (2, 3, then the TMA and
correction warps) sit in barrier.cluster.wait; the microbenchmark's exit.
Next: probe 512, the idle producer warps park on an mbarrier with try_wait + nanosleep until the consumers' mainloops end.

## 2026-10-28 13:41 Probe 512 (idle producer warps parked off barrier.cluster.wait): no change; IO account of the 12-bit kernel
Hypothesis: the idle producer warps sitting in barrier.cluster.wait during the mainloop steal issue slots from the
consumer warps (the microbenchmark's idle warps exit), costing the ~200 cycles a stage.
Experiment: `okc_gemm_r3c_v3` = v2 + dbg 512: those warps wait on an mbarrier (try_wait + __nanosleep 256) that the 8
consumer warps arrive on after their mainloop, then do the cluster barrier. `bench2.py lab/gemm/gm_r3 --only
pooler,unpooler --pairs 6 --probe`, log `results/gemm_bench_gm_r3_run3.log`. Then `harness/profile.py r14_round2
lab/gemm/g8_r3prof --only m128:pooler,m128:unpooler` (g8_r3prof = gm_r3 with both shapes routed to the 12-bit kernel,
profiling only; `results/prof_20261028_133925_*`, 149 s of GPU, $0.19) and `harness/io_account.py` per file.
Measured (us, 4.4 subtracted; cycles a stage at 1.69-1.75 GHz):

| shape | quack / cuBLAS (r14) | wg (BF16 SS, round 1) | 12-bit PIPE 3 | dbg 32 | dbg 512 | dbg 544 (512 + 32) |
|---|---|---|---|---|---|---|
| m128 pooler | 23.21 | **21.50** | 26.62 (801 cycles) | 24.83 (724) | 27.01 (755) | 24.53 (721) |
| m128 unpooler | 18.98 | 20.10 | 20.78 (730) | 19.70 (727) | 20.87 (730) | 19.98 (723) |

IO account (judge-style us from the profile's timing pass; bytes against the BF16 W):

| shape, kernel | us | DRAM / W | L2>SM / W | L2 writes MB | DRAM % | L2 % | tensor % | top stalls |
|---|---|---|---|---|---|---|---|---|
| m128 pooler, r14 (quack + PDL sum) | 23.52 | 1.09 | 1.75 | 7.9 | 66 | 74 | 40 | long_scoreboard 76 |
| m128 pooler, 12-bit split 3 | 27.86 | **0.79** | 1.57 | 1.6 | 41 | 47 | 32 | barrier 20, wait 18 |
| m128 unpooler, r14 (cuBLAS) | 19.31 | 1.02 | 1.45 | 3.2 | 66 | 72 | 41 | long_scoreboard 68 |
| m128 unpooler, 12-bit split 2 | 20.72 | **0.77** | 1.28 | 3.2 | 51 | 57 | 42 | wait 18, barrier 18 |

Conclusion: ruled out: the cluster wait of idle warps (dbg 512: 755 / 730 cycles a stage, unchanged). The 12-bit kernel
does what H1/H4 ask at the IO level (DRAM 0.77-0.79 W, L2->SM down 10-12%, partial-sum writes 5x lower on pooler) and
still loses: its consumer loop needs ~730-800 cycles a stage in the real kernel where the same loop needs 543 in the
microbenchmark, and neither the clock (1.70-1.75 GHz), the correction warp, round 2's loop order, nor the idle warps
explain the difference. Not yet tested: the 2D tensor-map TMA of x (the microbenchmark refills with 1D bulk copies of
an L2-resident buffer), the producer thread's empty-barrier spin, and register allocation (the microbenchmark's
consumers ran with setmaxnreg 232, the real kernel at 122-127 registers without it).

## 2026-10-28 13:43 Claim run of gm_r3 (pooler m128 back on the round-1 wg kernel): r14's quack routing stays; round 3 summary
Hypothesis: my bench containers had r14's own BF16 wgmma kernel (`wg`, okc_gemm_wg_r1, gemm round 1) ahead of quack on
pooler m128 (21.50 vs 23.21 us in run 3; 22.21 vs 22.35 in run 2), against tile's 12:01 claim (quack ahead by
0.5-0.7 us); a claim run in one container settles it. The 12-bit kernel is routed nowhere (it loses on every shape).
Experiment: `kernels/lab/gemm/gm_r3.py` = r14_round2 verbatim + my section (module `okc_gemm_r3c_v3`, compiled, unrouted)
with GEMM3_CONFIG `('pooler', 128): wg, nt 128, 6 stages, split 3` (65-128 tokens). `harness/check_entry.py lab/gemm/gm_r3`:
**134/134** (`results/check_20261028_134100_lab_gemm_gm_r3.json`; pooler 65/96/127/128 on wg). Claim:
`harness/judge.py lab/gemm/gm_r3 r14_round2 lab/gemm/gm_r3 r14_round2 --only m128,m256 --pairs 15` ->
`results/20261028_134117_lab_gemm_gm_r3+r14_round2+lab_gemm_gm_r3+r14_round2.json`; nine tests pass for all four.
Profile of the claimed shape: `harness/profile.py lab/gemm/gm_r3 --only m128:pooler` -> `results/prof_20261028_134213_*`.
Measured (judge-style us: SGLang / ours, speedup_judge [95% CI]):

| shape | gm_r3 #1 | r14 #1 | gm_r3 #2 | r14 #2 |
|---|---|---|---|---|
| m128 pooler (gm_r3: wg) | 26.00 / 22.61 x1.151 [1.142, 1.169] | 26.00 / **22.12** x1.176 [1.159, 1.184] | 26.02 / 22.45 x1.161 [1.149, 1.166] | 26.00 / **21.98** x1.186 [1.168, 1.203] |
| m128 qkv_gate | 15.44 | 15.60 | 15.95 | 15.87 |
| m128 o | 7.14 | 7.17 | 7.07 | 7.20 |
| m128 unpooler | 20.20 | 19.38 | 19.00 | 19.36 |
| m256 qkv_gate / o / pooler / unpooler | 19.09 / 9.29 / 29.46 / 24.11 | 19.17 / 8.80 / 29.17 / 24.39 | 19.10 / 9.02 / 29.70 / 24.46 | 19.12 / 9.07 / 29.47 / 24.78 |
| m128 + m256 loads, judge-style | x1.137 | **x1.151** | x1.147 | **x1.152** |

IO account, pooler m128: r14's quack + PDL sum 23.52 us, DRAM 1.09 W, L2->SM 1.75 W, L2 writes 7.9 MB (profile 13:39);
wg 22.34 us, DRAM 1.03 W, L2->SM 1.46 W, L2 writes 1.6 MB, tensor 38%, stalls barrier 27 / long_scoreboard 19.
Conclusion: quack keeps pooler m128 (by 0.5 us, intervals disjoint in both listings): the merge decision of round 2 is
confirmed, and my bench-run lead for wg was container-to-container noise (the round-1 kernel moves 17% fewer bytes from
L2 and 5x fewer partial-sum bytes, and is still not faster). Every other row runs r14's code; unpooler m128 #1 read 0.8
us slow on identical cuBLAS code (placement: gm_r3's prepare() still builds ~125 MB of 12-bit copies). gm_r3 should not
be merged; nothing in r14 becomes unnecessary.

## Round 3 summary (gemm)
- MMA-rate table (13:30): with data in shared memory every wgmma form reaches 94-100% of the per-cycle tensor peak
  (SS/RS, m64n128k16/m64n256k16, 1-3 consumer warpgroups, barriers, TMA refills; one RS warpgroup loading its own A
  80%). The H200 runs 1.59-1.73 GHz under that load (850-925 TFLOP/s on 132 SMs), so "% of peak at 1.98 GHz" overstates
  losses by ~20%. st.shared refills while wgmmas read shared memory cut the rate to 61-63% (n128) / 83-85% (n256),
  fence or no fence: decoding into shared memory for SS wgmma is ruled out.
- The 12-bit kernel at 128 tokens (exact, DRAM 0.77-0.79 W) still loses: its loop runs 730-800 cycles a stage at
  1.70-1.75 GHz in the real kernel, where the identical loop runs 543 in the microbenchmark. Ruled out as the cause:
  RS, the decode, round 2's loop order (PIPE 2 = PIPE 3 within noise), the clock, the correction warp (dbg 32: same
  cycles, though its lag costs 1-2 us at the end), idle warps in barrier.cluster.wait (dbg 512). Untested: the 2D TMA of
  x, register allocation (setmaxnreg), DRAM-sourced W.
- pooler m128 on the round-1 wg kernel vs quack: quack wins in a claim run (x1.176-1.186 vs x1.151-1.161).
- Modal, round 3: 3 microbenchmark runs, 3 bench2 runs, 2 profiles (+1 launch that died at mount), 1 check_entry,
  1 claim run: about 35 minutes of H200, roughly $2.5 of $25.
- Next experiment: bisect the real kernel toward the microbenchmark one change at a time (x by 1D bulk copy of a
  pre-swizzled x, setmaxnreg 232 for the consumers, W from an L2-resident buffer), timed in cycles a stage with the
  clock64 stamps, until the 730 -> 543 gap is found. Then unpooler m128 at 12 bits is worth ~1.5-3 us (DRAM-bound at
  ~11 us of mainloop). At 256 tokens the loop is not the limit (n256 at 100% per cycle): the k-split epilogue and the
  number of work units are, so the ping-pong/persistent tile has to remove partial sums, not raise the MMA rate.

## 2026-10-28 13:50 Bisection (coordinator's next step): register allocation is ~120 of the ~220 cycles; data paths are not
Hypothesis: one of the differences between the real 12-bit kernel and the microbenchmark accounts for 731-758 vs 543
cycles a stage: x by 2D tensor-map TMA (microbenchmark: 1D bulk), W from DRAM (L2-resident buffer), registers (the
microbenchmark's consumers run under setmaxnreg 232, the real kernel at 122-127 registers without it), the cluster.
Experiment: `kernels/lab/gemm/gm_r4.py` = r14_round2 verbatim + `gm_r4_section.py` (made from gm_r3_section.py by
`make_gm_r4_section.py`; module `okc_gemm_r4c_v1`, namespace `okc_gemm_r4`, entry g4_wgc_gemm), built by `build_gm_r4.py`.
Switches: REG (template: setmaxnreg.dec 56 in the producer warpgroup, .inc 224 in the consumers), PROBE (template:
consumer thread 128 adds up clock64 cycles in the full-barrier waits and in wait_group 1; the first stage's wait
excluded), dbg 1024 (x by one 16 KB 1D bulk copy a stage, wrong values), dbg 2048 (W always from this CTA's first stage,
L2-resident, wrong values), split 1 launched without a cluster. ptxas: no spills in any of the 9 instances. The same
two counters added to the microbenchmark (`okc_gemm_mmab_v4`; the clock reads cost it ~30 cycles a stage: 572 vs 543).
`bench2.py lab/gemm/gm_r4 --only pooler,unpooler --pairs 6 --probe --time-wrong --verbose`
(`results/gemm_bench_20261028_134929_lab_gemm_gm_r4.json`, log `results/gemm_bench_gm_r4_run1.log`) and `mma_bench.py`
(`results/gemm_mmab_20261028_134940.json`, log `results/gemm_mmab_run4.log`).
Measured (cycles a stage, median CTA; full = in full-barrier waits, mma = in wait_group 1; us with 4.4 subtracted):

| variant | pooler m128 (split 3) | unpooler m128 (split 2) |
|---|---|---|
| r14's path (quack / cuBLAS), same container | 22.42 us | 19.23 us |
| 12-bit, as gm_r3 (no counters) | 754 cycles, 26.93 us | 730, 21.08 us |
| + setmaxnreg (REG 1, no counters) | **673, 25.26 us** | **652, 19.72 us** |
| counters: as gm_r3 | 793: full 131, mma 10 | 790: full 131, mma 10 |
| counters: x by 1D bulk (1024) / W L2-resident (2048) / both | 810 / 791 / 807: full 137 / 128 / 135 | 802 / 787 / 799: full 134 / 128 / 132 |
| counters: REG 1 / REG 1 + both | 677: full 154 / 729: full 215 | 655: full 124 / 718: full 193 |
| counters: split 1 without a cluster (64 CTAs) | | 789: full 132, mma 10 |
| microbenchmark rs12 + TMA refills, 132 / 128 / 96 CTAs | 572: full 84, mma 7 (all three) | |

Conclusion: register allocation is the largest piece: setmaxnreg takes 81-78 cycles off a stage (754 -> 673, 730 ->
652; pooler -1.7 us, unpooler -1.4 us); ptxas had kept the consumers at 122-127 registers with no spills, so this is
scheduling, not spilling. Ruled out: the 2D TMA of x, W from DRAM, the cluster launch, the grid size (the counters do
not move). What is left (~80-100 cycles) sits mostly in the full-barrier wait (124-154 vs 84 in the microbenchmark), and it
grows when the consumers get faster, which points at the producer side; the one producer-side difference left is the
correction warp, a ninth arriver on every empty barrier (gm_r3's dbg 32 probe barely moved the cycles at REG 0, but
then the consumers were the limit).
Next: REG 1 with the correction warp out of the barriers (dbg 32), counters on.

## 2026-10-28 13:58 Bisection, part 2: with setmaxnreg, the correction warp in every empty barrier is the next ~60-70 cycles
Hypothesis: at REG 1 the consumers are fast enough that the correction warp (a ninth arriver on every empty barrier,
which processes its escapes before arriving) delays the refills; taking it out (dbg 32, corrections skipped: off by at
most x * 2^-15 a weight, so not lossless and not shippable) shows the cost; splitting the escapes between three warps
by row slot (NCW 3, template switch, `okc_gemm_r4c_v2`) might remove it exactly.
Experiment: `bench2.py lab/gemm/gm_r4 --only pooler,unpooler --probe` twice: `results/gemm_bench_gm_r4_run2.log` (v1:
REG 1 + dbg 32) and `results/gemm_bench_gm_r4_run3.log` (v2: NCW 1 vs 3, `--pairs 8`).
Measured (cycles a stage, median CTA; full = full-barrier wait; us with 4.4 subtracted; same container per column pair):

| variant | pooler m128 run 2 | unpooler m128 run 2 | pooler m128 run 3 | unpooler m128 run 3 |
|---|---|---|---|---|
| r14's path (quack / cuBLAS) | 23.26 | 18.35 | 23.28 | 19.23 |
| wg (BF16 SS, round 1) | 22.03 | 19.82 | 21.75 | 20.19 |
| 12-bit REG 1 (1 correction warp) | 702, 25.07 | 646, 19.26 | 667, 25.17 | 649, 19.47 |
| counters: REG 1 | 676: full 154 | 657: full 123 | 670: full 147 | 657: full 125 |
| counters: REG 1, correction warp out (dbg 32) | 660: full **90** | 727: full 178 | | |
| REG 1, correction warp out (dbg 32), no counters | **646, 22.24** | **624, 18.04** | 601, 23.16 | 641, 19.33 |
| REG 1, three correction warps (NCW 3) | | | 683, 25.69 (counters 692: full 178) | 647, 20.04 (659: full 139) |

Conclusion: with the correction warp out of the barriers the pooler full-barrier wait drops to 90 cycles (the
microbenchmark's 84) and the kernel runs 601-646 cycles a stage; its upper bound then ties or beats r14's paths (pooler
22.24 vs quack 23.26 in run 2, 23.16 vs 23.28 in run 3; unpooler 18.04 vs 18.35, 19.33 vs 19.23). Splitting the
escapes between three warps does not help (more arrivers, more chances one is late: full 178). So the cost is having a
correction warp in the stage handshake at all, not the amount of correction work. (The unpooler dbg-32 counter row,
727 cycles / full 178, is the one outlier; that probe's container ran its other rows normally.)
Next: corrections off the pipeline (CX 1: three warps read x for their escapes from global memory, the same fmaf
sequence per correction cell in table order, so exact as before), and three A buffers (LA 2: each stage loaded and
expanded two stages ahead), one switch at a time.

## 2026-10-28 14:02 Bisection, part 3: corrections from global x (CX) and three A buffers (LA 2) both lose
Hypothesis: (CX 1) three correction warps that read x for their escapes from global memory (L2), with the same fmaf
sequence per correction cell in table order (exact), never touch the stage handshake, so the kernel runs at the dbg-32
bound (601-646 cycles); (LA 2) three A buffers, each stage loaded and expanded two stages ahead, hide the remaining
full-barrier wait and load latency.
Experiment: `okc_gemm_r4c_v3` (CX, LA template switches, REG 1, 12 instances; the CX instances spill 12 bytes, in the
correction warps under the 56-register budget). `bench2.py lab/gemm/gm_r4 --only pooler,unpooler --pairs 8 --probe`,
log `results/gemm_bench_gm_r4_run4.log`.
Measured (cycles a stage; us with 4.4 subtracted; one container):

| variant | pooler m128 | unpooler m128 |
|---|---|---|
| r14's path (quack / cuBLAS) | 22.88 | 19.08 |
| wg (BF16 SS, round 1) | 22.24 | 20.74 |
| REG 1 (CX 0, LA 1) | 702, 25.03 | 642, 19.47 |
| REG 1 + CX 1 | 735, 27.60 (counters: full 91) | 784, 22.58 (counters: full 95) |
| REG 1 + LA 2 | 703, 25.98 | 701, 19.87 |
| REG 1 + CX 1 + LA 2 | 719, 27.49 (counters: full 86) | 768, 22.29 (counters: full 111) |

Conclusion: CX takes the correction warp out of the handshake (full-barrier wait 86-111 cycles) but its ~9,000
scattered 2-byte L2 loads a CTA (one 32-byte sector each) delay the first stages (first data 3.07 us median, up to
5.4) and slow the whole pipeline: ruled out. LA 2 changes nothing on pooler and costs 60 cycles on unpooler: the
consumers' own load + expand is not on the critical path at REG 1; ruled out.
Next: keep the corrections in shared memory, but let the correction warp release each stage as soon as its escapes'
x values are in registers (EA 1), the read-modify-writes after the release.

## 2026-10-28 14:05 Bisection, part 4: early release by the correction warp loses; where the cycles went
Hypothesis: the correction warp gates a stage for the whole read-modify-write chain of its escapes; loading the
escapes' x values (four escapes at a time) into registers and releasing the stage right after the last group's loads
(EA 1, the read-modify-writes after the release, same entry order and fmaf sequence) cuts the gate to one shared-memory
round trip.
Experiment: `okc_gemm_r4c_v4` (EA switch; REG 1, NCW 1, CX 0, LA 1; 6 instances, no spills).
`bench2.py lab/gemm/gm_r4 --only pooler,unpooler --pairs 8 --probe`, log `results/gemm_bench_gm_r4_run5.log`.
Measured (cycles a stage; us with 4.4 subtracted; one container): pooler m128: quack 22.80, wg 21.96, REG 1 702 /
24.82, REG 1 + EA 848 / 30.87 (counters: full 369), EA with the corrections off (dbg 32) 610 / 22.96. Unpooler m128:
cuBLAS 18.79, REG 1 650 / 19.22, + EA 746 / 23.30 (counters: full 294), EA + dbg 32 640 / 18.90.
Conclusion: EA as written is far worse (the per-stage scan of the table and the predicated groups make the gate longer,
not shorter); ruled out. Where the gap of 731-758 vs 543 cycles a stage went, over runs 1-5 of gm_r4:

| piece | pooler m128 (split 3, 71 escapes / CTA) | unpooler m128 (split 2, 39) |
|---|---|---|
| real kernel as in gm_r3 | 754-755 | 729-730 |
| register allocation (setmaxnreg 56/224) | -50 to -88 -> 667-702 | -79 to -88 -> 642-652 |
| correction warp in the stage handshake (dbg 32 bound) | -56 to -101 -> 601-646 | -8 to -22 -> 624-641 |
| not explained (vs the microbenchmark's 543) | ~60-100 | ~80-100 |
| ruled out | x by 2D TMA, W from DRAM, cluster launch, grid size, idle warps in cluster wait, three correction warps, corrections from global x, three A buffers, early release | |

The exact 12-bit kernel's best (REG 1) still loses: pooler 24.82-25.26 us vs quack 22.4-23.3 in the same containers,
unpooler 19.22-19.72 vs cuBLAS 18.35-19.23. Even its inexact bound (corrections off) only ties r14's paths (pooler
22.24-23.16 vs 22.80-23.28, unpooler 18.04-19.33 vs 18.35-19.23): at 128 tokens this design pays ~2 us to first data,
2.8-3.9 us of k-split epilogue, and pooler runs on 96 CTAs (32 clusters of 4 do not fit), so 25% fewer W bytes buy
back only what those cost. No gm_r4 claim: the 12-bit kernel wins no 128-token shape.

## 2026-10-28 14:10 Pooler m128, wg vs quack once more, without gm_r3's allocations: wg ahead in both judge runs
Hypothesis: the gm_r3 claim (quack ahead of r14's round-1 BF16 kernel `wg` on pooler m128 by 0.5 us) was confounded
by gm_r3's prepare() (~125 MB of 12-bit copies, which moves r14's buffers); every bench2 container today had wg ahead
(by 0.14-1.71 us, seven containers).
Experiment: `kernels/lab/gemm/gm_r4wg.py` = r14_round2 verbatim + `gm_r4wg_section.py` (routing only: pooler at 65-128
tokens to `wg`, nt 128, 6 stages, split 3; no module of its own, okc_gemm_wg_r1 is r14's). `harness/check_entry.py
lab/gemm/gm_r4wg`: **134/134** (`results/check_20261028_140721_lab_gemm_gm_r4wg.json`; pooler 65/96/127/128 on wg).
`harness/judge.py lab/gemm/gm_r4wg r14_round2 lab/gemm/gm_r4wg r14_round2 --pairs 15`, twice in separate containers:
`--only m128` -> `results/20261028_140621_*`, `--only m128,m256` -> `results/20261028_140735_*`; nine tests pass for all.
Measured (pooler m128, judge-style us: SGLang / ours, speedup_judge [95% CI]):

| run | gm_r4wg #1 (wg) | r14 #1 (quack) | gm_r4wg #2 (wg) | r14 #2 (quack) |
|---|---|---|---|---|
| 14:06 (m128) | 25.38 / 22.54 x1.148 [1.128, 1.166] | 25.34 / 23.83 x1.094 [1.079, 1.108] | 25.47 / 22.71 x1.141 [1.128, 1.166] | 25.31 / 23.66 x1.088 [1.083, 1.108] |
| 14:07 (m128, m256) | 26.03 / 22.21 x1.183 [1.171, 1.207] | 26.03 / 22.12 x1.165 [1.149, 1.166] | 25.89 / 21.52 x1.191 [1.179, 1.206] | 25.98 / 22.20 x1.174 [1.159, 1.182] |
| 13:41 gm_r3 claim (with the 12-bit allocations) | 26.00 / 22.61 x1.151 | 26.00 / 22.12 x1.176 | 26.02 / 22.45 x1.161 | 26.00 / 21.98 x1.186 |

Loads (judge-style): 14:06 m128 x1.1985 / x1.1822 vs r14 x1.1753 / x1.1607; 14:07 m128 + m256 x1.131 / x1.1425 vs
x1.1384 / x1.1353 (identical code on every other row; unpooler m128 #1 read 20.32 vs 19.31 there, placement noise).
Conclusion: on pooler m128 wg leads quack in both new judge runs (intervals disjoint in three of four listings, touching
in the fourth), by 0.1-1.3 us; quack's own time is what swings (21.98-23.83 across containers, wg 21.52-22.71). With
the seven bench2 containers that is 9 of 10 same-container comparisons for wg, the exception being the confounded gm_r3
claim. Recommendation for the coordinator: route pooler at 65-128 tokens back to `wg` (a routing change, no new module;
worth ~0.5-0.9 us, +0.1-0.2% of score); it makes tile's `okc_tile_red_v2` reduce kernel unused at 128 tokens only if
qkv_gate m128 also leaves quack (it does not: keep it).

## Round 3 summary, continued (gemm)
- Bisection of the real 12-bit kernel vs the microbenchmark (731-758 vs 543 cycles a stage): register allocation
  ~50-90 cycles (setmaxnreg 56/224 fixes it), the correction warp's place in the stage handshake ~10-100 cycles (more
  escapes, more cost; no exact remedy found among three correction warps, corrections from global x, early release),
  ~60-100 not explained. Not the x TMA, W from DRAM, the cluster, the grid, the clock, or idle warps.
- The exact 12-bit kernel (setmaxnreg) still loses at 128 tokens: pooler 24.8-25.3 vs quack 22.4-23.3, unpooler
  19.2-19.7 vs cuBLAS 18.4-19.2 us; even with the corrections off it only ties. No gm_r4 claim.
- Modal after the gm_r3 claim: 5 bench2 runs, 1 microbenchmark run, 1 check_entry, 2 judge runs: about 40 minutes
  of H200, ~$3; round 3 in all ~$5.5 of $25.
- Next: (1) the routing change above; (2) setmaxnreg in r14's own round-1 wg kernel (same structure, consumers at
  default registers), which matters most where that kernel is compute-bound (the 256-token instances); (3) for 12 bits at
  128 tokens, a design without a k split or with a cheaper one (the 2.8-3.9 us epilogue and 96-CTA pooler cap what
  fewer W bytes can buy).

## 2026-10-28 14:11 gm_r5: setmaxnreg in r14's own round-1 BF16 kernel shortens MMA-bound mainloops, totals unclear
Hypothesis: the bisection's largest piece (register allocation, 50-90 cycles a stage) applies to r14's round-1 BF16
kernel (`wg`, same three-warpgroup structure, consumers at default registers): where that kernel is MMA-bound (pooler
m128 on 96 CTAs, pooler m256) its mainloop gets shorter; where it is DRAM-bound (unpooler m128) nothing changes.
Experiment: `kernels/lab/gemm/gm_r5.py` = r14_round2 verbatim + `gm_r5_section.py` (r14's WG_CUDA string compiled
unchanged except setmaxnreg.dec 40 in the producer warpgroup and .inc 232 in the consumers, namespace okc_gemm_r5w,
module `okc_gemm_r5w_v1`, path `wgr`; same packed W, no new state), built by `build_gm_r5.py`; ptxas: 168 registers
(the setmaxnreg pool), no spills. `bench2.py lab/gemm/gm_r5 --only m128,m256 --pairs 8`, log
`results/gemm_bench_gm_r5_run1.log`.
Measured (us, 4.4 subtracted; phases from one cold call, median CTA):

| shape (nt, split) | r14 path | wg: us, main_end, end | wgr (setmaxnreg): us, main_end, end |
|---|---|---|---|
| m128 pooler (128, 3) | 22.48 (quack) | 21.95, 18.69, 21.25 | 22.82, **17.15**, **19.71** |
| m128 qkv_gate (128, 5) | 15.18 (quack) | 16.98, 11.52, 14.85 | 16.89, 11.52, 14.34 |
| m128 unpooler (128, 2) | 18.80 (cuBLAS) | 20.35, 16.64, 18.94 | 20.47, 16.64, 18.94 |
| m256 pooler (128 x 2 tiles, 2) | 29.29 (quack) | 31.89, 27.39, 29.70 | 31.51, **26.11**, 28.42 |
| m256 unpooler (256, 2) | 23.94 (cuBLAS) | 27.19, 22.27, 26.11 | 27.10, 22.27, 26.11 |

Conclusion: as predicted for the mainloops (pooler m128 -1.5 us, pooler m256 -1.3 us; DRAM-bound unpooler m128 and the
nt-256 instance unchanged); but the paired timing of pooler m128 (8 pairs) reads wgr 0.9 us slower while its phase
stamps finish 1.5 us earlier, so more pairs are needed before believing either.

## 2026-10-28 14:12 gm_r5, 20 pairs: setmaxnreg does not make r14's BF16 kernel faster end to end (negative)
Experiment: `bench2.py lab/gemm/gm_r5 --only pooler --pairs 20`, `results/gemm_bench_20261028_141224_lab_gemm_gm_r5.json`
(log `results/gemm_bench_gm_r5_run2.log`). (The session hit a usage limit right after this run; resumed 16:22. gm_r5.py
was rebuilt then with a clean docstring; its code and module are unchanged.)
Measured (us, 4.4 subtracted, one container; phases median CTA): pooler m128: quack (r14) 22.15, wg 22.26 (main_end
17.41, end 19.97), wgr 22.89 (17.41, 19.97); pooler m256: quack 29.41, wg 31.08 (26.62, 28.67), wgr 31.40 (27.39, 29.44).
Conclusion: with 20 pairs wgr reads 0.3-0.6 us slower than wg on both shapes (8 pairs: +0.87 at m128, -0.38 at m256), and
its phase stamps finish no earlier in this container (17.41 / 19.97 for both at m128). The 1.3-1.5 us shorter mainloops
of run 1 did not repeat: unlike the 12-bit kernel (decode + expand in the consumers), the BF16 SS kernel's consumers
gain nothing from more registers. Ruled out; gm_r5 is not a candidate. In this container quack and wg tie on pooler m128
(22.15 vs 22.26), the one bench2 container of eight where wg was not ahead.

## 2026-10-28 16:27 Pooler m128, wg vs quack, third judge run and a same-container IO account: wg ahead by ~0.5 us on average
Experiment (after the usage-limit stop; resumed 16:22, results/ checked first): `harness/judge.py lab/gemm/gm_r4wg
r14_round2 lab/gemm/gm_r4wg r14_round2 --only m128,m256 --pairs 15` -> `results/20261028_162500_*` (nine tests pass for
all four); `harness/profile.py lab/gemm/gm_r4wg r14_round2 --only m128:pooler` -> `results/prof_20261028_162537_*`
($0.08), split per file and read with `harness/io_account.py`.
Measured: pooler m128 (judge-style us, speedup_judge [95% CI]): gm_r4wg 22.33 x1.177 [1.175, 1.195] / 22.37 x1.187
[1.173, 1.202]; r14 22.41 x1.179 [1.179, 1.192] / 22.69 x1.158 [1.135, 1.178]. Loads m128 + m256: gm_r4wg x1.1424 /
x1.1398 vs r14 x1.1366 / x1.1364. All gm_r4wg claims, wg - quack on pooler m128 per listing: 14:06 -1.29 / -0.95,
14:07 +0.09 / -0.68, 16:25 -0.08 / -0.32 us: mean -0.54 us (speedup_judge +0.028, ~+2.4% on the shape); the gm_r3
claim (with the 12-bit allocations) +0.49 / +0.47.
IO account, same container (profile timing pass, judge-style us; bytes against W):

| pooler m128 | us | kernels | DRAM / W | L2>SM / W | L2 writes MB | DRAM % | L2 % | tensor % | top stalls |
|---|---|---|---|---|---|---|---|---|---|
| r14 (quack + PDL sum) | 21.54 | 2 | 1.09 | 1.72 | 7.9 | 64 | 72 | 42 | long_scoreboard 76 |
| gm_r4wg (wg, split 3 over a cluster) | 22.43 | 1 | **1.03** | **1.47** | **1.6** | 62 | 65 | 37 | barrier 27, long_scoreboard 20 |

Conclusion: the two kernels are within ~1 us of each other on pooler m128 and the sign depends on the container (this
profile's timing pass: quack 0.9 us faster; the claim run in another container: wg 0.1-0.3 faster). Over every
same-container judge listing without the allocation confound wg leads by ~0.5 us; it reads fewer bytes at every level and is
one kernel. For the merge: compare wg against tl_r3's one-kernel quack in one run (tl_r3's pooler m128 tied r14).

## Round 3, final summary (gemm)
- MMA rate (13:30): every wgmma form runs 94-100% of the per-cycle peak in a microbenchmark; the H200 clocks to 1.59-1.73
  GHz under that load; generic st.shared writes into shared memory cut wgmma to 61-85% (decode-to-smem ruled out).
- 12-bit kernel bisection (13:50-14:05): of 731-758 vs 543 cycles a stage, register allocation ~50-90 (setmaxnreg),
  the correction warp in the stage handshake ~10-100, ~60-100 unexplained; no exact variant wins a 128-token shape.
- setmaxnreg in r14's BF16 kernel (gm_r5): no end-to-end gain (negative).
- Claims: gm_r3 (13:41, not merged); gm_r4wg, a routing-only file (pooler 65-128 tokens to r14's round-1 kernel), three
  judge runs at 14:06, 14:07, 16:25: wg ahead by ~0.5 us on average; check_entry 134/134. No new module.
- Modal, round 3 in all: 4 microbenchmark runs, 10 bench2 runs, 3 profiles (+1 launch that died at mount), 2
  check_entry, 4 claim runs: about 85 minutes of H200, ~$6.5 of $25.
- Next: a 128-token design whose epilogue does not cost 2.5-3.9 us (the k-split reduction) and that uses all SMs for
  pooler (96 CTAs today); only then do 12-bit weights pay at 128 tokens. At 256 tokens, the MMA loop is at the clock's
  peak; the gap to cuBLAS on pooler m256 (quack 29.4 vs unpooler's 23.9 us for the same FLOPs) is the k-split reduction.

## 2026-10-28 17:30 Round 3 resumed (gm_r6): the k-split epilogue, cycle by cycle; EP1 (no barrier after the mainloop) -0.3..-1.1k cycles, LAG loses
Resumed at 17:00 from round3_resume.md (fresh agent; predecessor's transcript read; nothing of mine in flight; results/
had nothing unrecorded). Job: the k-split reduction at 128/256 tokens, one kernel per shape, sums through DSMEM.
Hypothesis: r14's round-1 kernel (`wg`) loses 2.0-3.8 us after its mainloop (gemm 10:15-10:45). Part of that is the
cluster barrier after the mainloop (every CTA waits for its slowest peer before anyone pushes); with a receive buffer of
its own outside the stage ring, armed at init and published by a cluster arrive right after init, each warpgroup can
push the moment its own mainloop ends (EP1), so early CTAs push while late ones compute. LAG j (warpgroup 1 trails
warpgroup 0 by j stages) would overlap half of each CTA's push with the other half's last stages.
Experiment: `kernels/lab/gemm/gm_r6.py` = r14_round2 verbatim + `gm_r6_section.py` (built by `build_gm_r6.py`): r14's
WG_CUDA helpers and mainloop, new epilogue, namespace okc_gemm_r6, module `okc_gemm_r6_v1`, entry g6_gemm, template
(nt, stages, split, EP, LAG); EP0 = round 1's epilogue as the control in the same module; clock64 stamps of consumer
threads 128/256 at first data, mainloop end, after the cluster wait, after the st.async issue, after the receive wait,
after staging, at the end. ptxas: 90-94 registers (156 at nt 256), no spills, no serialization warnings. EP1 needs the
receive buffer (32-64 KB), so 5 stages at split 3/5 (6 at split 2). `bench2.py lab/gemm/gm_r6 --only
pooler,qkv_gate,unpooler --pairs 8 --verbose` -> `results/gemm_bench_20261028_172447_lab_gemm_gm_r6.json` (log
`results/gemm_bench_gm_r6_run1.log`); every config's output passes the reference check.
Measured (us, 4.4 subtracted, one container; epilogue in SM cycles, median CTA, consumer warpgroup 0, at 1.71-1.73 GHz):

| shape (split) | r14 path | wg (round 1) | EP0 us | EP0 epilogue: wait / push / rbar / stage / store = total | EP1 us | EP1 epilogue | EP1 + LAG 2 us |
|---|---|---|---|---|---|---|---|
| m128 pooler (3) | 22.79 quack | 22.13 | 22.25 | 452 / 1418 / 945 / 967 / 649 = **4847** | **21.86** | 118 / 1385 / 1171 / 933 / 673 = **4240** | 32.14 |
| m128 qkv_gate (5) | 15.10 quack | 17.04 | 16.88 | 533 / 3054 / 417 / 1026 / 512 = 6029 | 16.26 | 124 / 2054 / 967 / 1114 / 520 = 4944 | |
| m256 qkv_gate (3, 2 token tiles) | 18.95 cuBLAS | 21.69 | 21.89 | 460 / 1674 / 903 / 957 / 656 = 4964 | 20.70 | 119 / 1404 / 1117 / 946 / 671 = 4346 | 32.61 |
| m256 pooler (2, 2 token tiles) | 29.42 quack | 30.34 | 31.27 | 273 / 871 / 1094 / 887 / 851 = 4042 | 31.36 | 124 / 717 / 1011 / 895 / 876 = 3738 | 32.97 |
| m256 unpooler (2, nt 256) | 23.95 cuBLAS | 27.16 | 27.59 | 348 / 2852 / 977 / 1860 / 1544 = 7694 | 29.58 (3 stages) | 6649 | |

(wait = mainloop end to cluster wait done; push = issuing the st.async of the peers' groups; rbar = waiting for the
peers' sums; stage = sums + stmatrix; store = bar.sync + 16-byte copy-out.)
Conclusion: EP1 takes 300-1,100 cycles off the epilogue (the barrier wait goes from 270-530 to ~120 cycles; at split 5
the push shrinks too, 3,054 -> 2,054, as pushes no longer start all at once) and 0.4-1.2 us off three shapes; it is not
enough to pass quack or cuBLAS anywhere but pooler m128. What is left is ~3,700-4,900 cycles of four serial pieces of
similar size: the push (one SM sends ~32 B a cycle: 43 KB in ~1,400 cycles at split 3), waiting for the peers' sums
(~1,000), staging (~950: a 16-way predicated loop, since a CTA's groups depend on its runtime rank) and the copy-out
(~650). LAG is ruled out: the lagging warpgroup gates every refill, so the ring prefetches only ~2 stages and the
mainloop takes 44-47k cycles instead of 27-28k.
Next: EP2 = EP1 + one mbarrier per owned group + pushes rotated by rank (each owner fed by one sender at a time) + the
sum/stage/store done group by group as each group's sums land, each warpgroup storing its own half-rows (no 256-thread
barrier per group), with the per-rank code made straight-line (templated on the rank). That overlaps the staging and
the stores with the network time instead of adding them after it.

## 2026-10-28 17:32 EP2, first build (okc_gemm_r6_v2): NaN at split 3 and 5 from my own bug, not from the design
Experiment: `bench2.py lab/gemm/gm_r6 --only pooler,qkv_gate --pairs 10 --verbose` ->
`results/gemm_bench_20261028_173010_lab_gemm_gm_r6.json` (log `results/gemm_bench_gm_r6_run2.log`; EP2 instances: 96
registers, no spills). EP2 output had NaN at split 3/5 (pooler m128, qkv_gate m128/m256) and passed at split 2.
Cause: three tests read `EP == 1` where EP2 needs the same (`EP >= 1`): r6_recv() gave EP2 no receive buffer (so the
peers' sums landed in the live stage ring, recv = base) and the cluster arrive after init was skipped (so the consumers'
barrier.cluster.wait had nothing to wait for: it returned at once, and peers pushed into CTAs still in their mainloop).
Split 2 passing was luck. Fixed in `okc_gemm_r6_v3`. The EP0/EP1 rows of that run are valid and repeat run 1 (pooler
m128: wg 21.82, EP0 21.97, EP1 21.42 vs quack 22.43; qkv_gate m256: EP1 20.44 vs cuBLAS 18.91; pooler m256: EP1 30.91
vs quack 28.43; qkv_gate m128: EP1 15.97 vs quack 14.96).

## 2026-10-28 17:35 EP2 (per-group mbarriers, rotated pushes, group-by-group finish): exact, epilogue -0.4..-1.5k cycles vs EP0
Experiment: `okc_gemm_r6_v3` (the fix above), `bench2.py lab/gemm/gm_r6 --only pooler,qkv_gate --pairs 10 --verbose` ->
`results/gemm_bench_20261028_173433_lab_gemm_gm_r6.json` (log `results/gemm_bench_gm_r6_run3.log`). All outputs pass.
Measured (us, 4.4 subtracted, one container, 10 pairs; epilogue cycles median CTA, warpgroup 0, 1.70-1.74 GHz; for EP2
"finish" = waits + sums + staging + stores, group by group):

| shape (split) | r14 path | wg | EP0 us / epilogue | EP1 us / epilogue | EP2 us / epilogue: wait + push + finish |
|---|---|---|---|---|---|
| m128 pooler (3) | 23.45 quack | 22.34 | 22.72 / 4892 | 22.41 / 4215 | 22.36 / **3756** = 116 + 1597 + 1883 |
| m128 qkv_gate (5) | 15.09 quack | 16.99 | 17.13 / 5923 | 16.24 / 5289 | 15.76 / **4455** = 111 + 2302 + 1818 |
| m256 qkv_gate (3) | 19.38 cuBLAS | 21.73 | 21.83 / 4910 | 20.93 / 4309 | 20.70 / **3838** = 124 + 1586 + 1923 |
| m256 pooler (2) | 28.88 quack | 30.85 | 30.91 / 4063 | 31.09 / 3766 | 30.95 / 3679 = 120 + 1035 + 2379 |

Conclusion: the epilogue is now 3.7-4.5k cycles (EP0 4.1-5.9k); in us the gain is 0.3-1.4 over EP0 and passes no
reference path except pooler m128 (EP2 22.36 vs quack 23.45, but r14's own wg 22.34 in this container). The push is
the largest piece (1.0-2.3k cycles: ~28-32 B a cycle out of an SM); the group-by-group finish costs ~1.9k cycles after
it, because every group pays a 128-thread barrier between staging and the stores. Next: EP3, each warp stores the 16
rows it staged (32 bytes a token), __syncwarp only; stamps of when the first and last group's sums land.

## 2026-10-28 17:39 EP3 (each warp stores its own 16 rows, no 128-thread barrier): no gain; the finish waits on inbound sums
Experiment: `okc_gemm_r6_v4` (EP3; stamps when my first / last group's sums are all in), `bench2.py lab/gemm/gm_r6 --only
pooler,qkv_gate --pairs 12 --verbose` -> `results/gemm_bench_20261028_173745_lab_gemm_gm_r6.json` (log
`results/gemm_bench_gm_r6_run4.log`). All outputs pass.
Measured (us, 4.4 subtracted, one container, 12 pairs; cycles median CTA, warpgroup 0; "last" = from the start of the
finish, right after my own push, until my last group's sums are all in):

| shape (split) | r14 path | wg | EP0 | EP2 us / push / last / finish | EP3 us / finish |
|---|---|---|---|---|---|
| m128 pooler (3) | 22.36 quack | 22.06 | 22.04 | **21.66** / 1633 / 1722 / 1995 | 21.70 / 2353 |
| m128 qkv_gate (5) | 15.14 quack | 16.98 | 17.00 | 15.47 / 2273 / 1528 / 1845 | 16.08 / 2016 |
| m256 qkv_gate (3) | 19.14 cuBLAS | 21.27 | 21.56 | 20.53 / 1435 / 1732 / 2010 | 20.82 / 2460 |
| m256 pooler (2) | 29.05 quack | 31.21 | 31.66 | 31.11 / 792 / 2196 / 2434 | 31.49 / 2887 |

Conclusion: EP3 is ruled out (the per-group barrier was not the cost). The stamps show what the finish is: waiting for
inbound sums. A CTA's last group lands 1,500-2,200 cycles after its own push ends, and only ~250-450 cycles of sums,
staging and stores follow. At split 3 push + wait (~3,350 cycles for 43 KB out and 43 KB in) is what one SM's DSMEM
traffic costs if in and out share ~26-28 B a cycle; at split 2 (pooler m256, 32 KB each way) the wait is mostly the
peer CTA finishing its mainloop later. So the epilogue left is network time plus peer skew; only overlapping it with
compute can remove more. Next: skew the k split by rank (SK), so the first ranks push while the last still computes.

## 2026-10-28 17:43 SK (k split skewed by rank, EP2): slower at every skew (negative)
Hypothesis: if rank r of a cluster gets KB/S + (r - (S-1)/2) SK k-blocks, the first ranks push while the last still
computes, and the last rank finds its groups' sums already there (tile's skew finding for quack, tile 13:44).
Experiment: `okc_gemm_r6_v5` (SK template), `bench2.py lab/gemm/gm_r6 --only pooler,qkv_gate --pairs 12 --verbose` ->
`results/gemm_bench_20261028_174153_lab_gemm_gm_r6.json` (log `results/gemm_bench_gm_r6_run5.log`). All outputs pass.
Measured (us, 4.4 subtracted, one container, 12 pairs): pooler m128: quack 23.59, wg 21.60, EP0 21.35, EP2 SK 0/1/2
21.39 / 21.64 / 21.74; qkv_gate m128: quack 14.86, EP2 SK 0/1 15.44 / 15.45; qkv_gate m256: cuBLAS 19.10, EP2 SK 0/1/2
20.65 / 20.74 / 20.95; pooler m256: quack 29.07, EP2 SK 0/2/4 31.44 / 31.92 / 32.32. Mainloop cycles per CTA vary by
3-8k (min to max) within one call, more than any skew moves them.
Conclusion: ruled out; the skew lengthens the last rank's mainloop by more than it hides. In this container EP2 ties
EP0 and wg on pooler m128 in us although its median epilogue is ~870 cycles shorter (3,848 vs 4,722): the end is set by
the slowest CTAs, whose mainloops run 1-2k cycles long. Deliverable: route pooler at 65-128 tokens to EP2 split 3
(the only shape where this kernel family leads its reference path), claim against r14 and tl_r3.

## 2026-10-28 17:45 Final gm_r6 (pooler 65-128 tokens on EP2 split 3): check_entry 134/134; claim and IO account launched
Experiment: `python3 kernels/lab/gemm/build_gm_r6.py gm_r6 "('pooler', 128): {'path': 'r6', 'nt': 128, 'stages': 5,
'split': 3, 'ep': 2, 'lag': 0, 'sk': 0},"` -> `kernels/lab/gemm/gm_r6.py` = r14_round2 verbatim + `gm_r6_section.py`;
module `okc_gemm_r6_v6` (the swept kernel code, only the routed instance compiled: (128, 5, 3, EP2, LAG 0, SK 0)),
namespace okc_gemm_r6, saved names `_gemm6_prev_run/_default/_phases`, `GEMM6_PREV_CONFIG`; no new state (it reads
r14's packed W, state["wg"]). default() sends pooler at 65-128 tokens there. `harness/check_entry.py lab/gemm/gm_r6`:
**134/134**, load + prepare 59.1 s (`results/check_20261028_174402_lab_gemm_gm_r6.json`; pooler 65/96/127/128 and the
outlier case on r6). (The docstring was reworded after the check; code identical.) Claim:
`harness/judge.py lab/gemm/gm_r6 r14_round2 lab/tile/tl_r3 lab/gemm/gm_r6 r14_round2 lab/tile/tl_r3 --only m128,m256
--pairs 15` (log `results/gemm_claim_gm_r6.log`); IO account: `harness/profile.py lab/gemm/gm_r6 r14_round2 lab/tile/tl_r3
--only m128:pooler` (log `results/gemm_prof_r6.log`). Coordinator 17:30 noted: the one-module rule is lifted; gm_r6
needs only one.

## 2026-10-28 17:50 gm_r6 claim run 1 and the IO account: pooler m128 steady at 21.6-21.7 us; vs quack the sign depends on the container
Experiment: `harness/judge.py lab/gemm/gm_r6 r14_round2 lab/tile/tl_r3 lab/gemm/gm_r6 r14_round2 lab/tile/tl_r3 --only
m128,m256 --pairs 15` -> `results/20261028_174531_lab_gemm_gm_r6+r14_round2+lab_tile_tl_r3+lab_gemm_gm_r6+r14_round2+lab_tile_tl_r.json`
(wall 58 s); nine tests pass for all six listings. IO account: `harness/profile.py lab/gemm/gm_r6 r14_round2 lab/tile/tl_r3
--only m128:pooler` -> `results/prof_20261028_174734_*` (139 s of GPU, $0.18), split per file, `harness/io_account.py`.
Measured, pooler m128 (judge-style SGLang us / ours us, speedup_judge [95% CI]):

| listing | gm_r6 (r6 EP2, split 3) | r14 (quack + PDL sum) | tl_r3 (quack, sum folded in, skew 4) |
|---|---|---|---|
| #1 | 25.52 / 21.70 x1.175 [1.154, 1.188] | 25.36 / 21.31 x1.183 [1.158, 1.195] | 25.52 / 22.27 x1.143 [1.134, 1.153] |
| #2 | 25.38 / 21.63 x1.166 [1.153, 1.205] | 25.50 / 23.82 x1.065 [1.051, 1.082] | 25.34 / 21.27 x1.185 [1.168, 1.209] |
| m128 + m256 loads, judge-style | x1.1284 / x1.1443 | x1.1318 / x1.1296 | x1.1407 / x1.1566 |

(Every other shape runs identical code in gm_r6 and r14; gm_r6 #1 read unpooler m128 at 20.32 vs 19.29-19.73 elsewhere on
the same cuBLAS kernel, placement noise that alone moves its load score by ~0.5%. tl_r3 also differs on pooler m256 and o
m256, its wins.)
IO account (ncu with profile.py's cold caches; bytes against W = 67.1 MB; judge-style us from the profile's timing pass):

| pooler m128 | us | kernels | DRAM / W | L2>SM / W | L2 writes MB | DRAM % | L2 % | tensor % | top stalls |
|---|---|---|---|---|---|---|---|---|---|
| r14 (quack + PDL sum) | 21.22 | 2 | 1.09 | 1.95 | 7.9 | 64 | 72 | 37 | long_scoreboard 77 |
| tl_r3 (quack, folded) | 21.82 | 1 | 1.03 | 1.65 | 4.8 | 63 | 71 | 38 | long_scoreboard 74 |
| gm_r6 (r6 EP2) | 23.07 | 1 | **1.03** | **1.54** | **1.6** | 64 | 67 | 38 | long_scoreboard 27, wait 23 |

Conclusion: gm_r6 moves the fewest bytes at every level (its partial sums go through DSMEM, so L2 writes are the output
alone) and is one kernel, but this profile container runs it at 23.0-23.3 us (nsys, in-graph) against 21.6-21.7 in the
claim container, while quack's times swing the other way (r14 21.31 / 23.82 inside one claim container). Over the claim:
gm_r6 - r14 = +0.39 / -2.19 us (mean -0.90), gm_r6 - tl_r3 = -0.57 / +0.36 (mean -0.10): ahead of r14 on average, level
with tl_r3. A second claim run is going to settle the sign.

## 2026-10-28 17:55 gm_r6 claim run 2, DRAM with the judge's warm L2, and W evict-first (EF, negative)
Experiment: (a) the same claim command again, another container -> `results/20261028_175000_lab_gemm_gm_r6+r14_round2+lab_tile_tl_r3+lab_gemm_gm_r6+r14_round2+lab_tile_tl_r.json`
(wall 56 s; nine tests pass for all six). (b) tile's `kernels/lab/tile/warm_dram.py lab/gemm/gm_r6 r14_round2 lab/tile/tl_r3
--only m128:pooler` -> `results/warmdram_20261028_174945.json`. (c) EF: W's bulk copies with an L2 evict-first policy
(createpolicy + `.L2::cache_hint`, tile's H1), module `okc_gemm_r6_v7` in a sweep-only copy `kernels/lab/gemm/gm_r6x.py`
(section kept as `gm_r6x_section.py`), `bench2.py lab/gemm/gm_r6x --only pooler,qkv_gate --pairs 12` ->
`results/gemm_bench_20261028_175259_lab_gemm_gm_r6x.json` (log `results/gemm_bench_gm_r6_run6.log`). gm_r6.py is unchanged.
Measured: (a) pooler m128, judge-style us, speedup_judge [CI]: gm_r6 21.95 x1.154 [1.145, 1.187] / 21.66 x1.167
[1.161, 1.180]; r14 21.74 x1.169 [1.161, 1.179] / 23.70 x1.066 [1.047, 1.072]; tl_r3 22.67 x1.119 [1.102, 1.152] / 21.28
x1.186 [1.182, 1.192]. Loads m128 + m256: gm_r6 x1.1341 / x1.1414, r14 x1.1399 / x1.1217, tl_r3 x1.1345 / x1.1567.
Over both claim runs (four listings each) on pooler m128: gm_r6 21.63-21.95 (mean **21.74**), r14 21.31-23.82 (mean 22.64),
tl_r3 21.27-22.67 (mean 21.87); in both runs r14's first listing and tl_r3's second were the fast ones (placement), while
gm_r6 stayed within 0.3 us. Load scores, means of four: gm_r6 x1.1371, r14 x1.1308, tl_r3 x1.1471 (tl_r3 also wins pooler
m256 and o m256; the other rows are identical code with ~1% placement noise).
(b) DRAM read with the L2 as the judge leaves it: gm_r6 69.25 / 69.22 MB, r14 69.21 (+ 0.00 for its sum kernel), tl_r3
69.21: all exactly W + x (69.21 MB); no DRAM bytes differ between the three.
(c) EF on / off (us, one container): pooler m128 21.78 / 21.84 (quack 22.00, wg 22.43); qkv_gate m128 15.68 / 15.56
(quack 15.13); qkv_gate m256 20.58 / 20.73 (cuBLAS 19.20); pooler m256 EF 32.13 (quack 29.34). Ruled out for this kernel
(within noise everywhere; its W stream already reads W once).
Conclusion: on pooler m128 gm_r6 is ahead of r14 by 0.9 us on average (-0.39 to +2.16 per listing) and level with tl_r3
(+0.14 us on average, -0.57 to +0.36), and it is the one of the three whose time does not move with placement. For the
merge: tl_r3's pooler m128 entry and mine are interchangeable on the mean; gm_r6's is steadier (and moves 3-5x fewer
partial-sum bytes through L2). Route it only if the coordinator values the lower variance; otherwise keep tl_r3's.

## 2026-10-28 18:00 EP4 (half of each CTA's partial sums through an L2 slot, half through DSMEM): slower (negative)
Hypothesis: if a CTA's DSMEM traffic in and out shares ~26-28 B a cycle (EP2's stamps: the last group lands ~1,400-1,700
cycles after even the earliest push ends), sending half of the sums through L2 at the same time (st.global, then
fence.acq_rel.cluster and one remote mbarrier.arrive.release.cluster per warp on the owner's L2 barrier; the owner
acquires it and reads with ld.global.cg) cuts push + wait, and the halved receive buffer gives split 3 six stages again.
Experiment: `okc_gemm_r6_v8` in the sweep copy `kernels/lab/gemm/gm_r6x.py` (section `gm_r6x_section.py`, built by
`build_gm_r6x.py`; an 8 MB L2 workspace in state), `bench2.py lab/gemm/gm_r6x --only pooler,qkv_gate --pairs 12
--verbose` -> `results/gemm_bench_20261028_175832_lab_gemm_gm_r6x.json` (log `results/gemm_bench_gm_r6_run7.log`).
All outputs pass.
Measured (us, 4.4 subtracted, one container; cycles median CTA): pooler m128: quack 22.58, wg 22.58, EP2 **21.56**
(epilogue 3,866: push 1,610, last group in 1,705 later), EP4 5 / 6 stages 22.94 / 23.12 (epilogue 6,686 / 6,558: push
3,084 / 2,896, last 2,695 / 2,851). qkv_gate m128: quack 15.40, EP2 15.92 (4,368), EP4 16.88 (6,467). qkv_gate m256: cuBLAS
19.35, EP2 20.84 (3,973), EP4 22.21 / 22.31 (6,509 / 6,433).
Conclusion: ruled out. The L2 path costs more than the DSMEM bytes it replaces: the fence after the L2 stores
lengthens the push by ~1,300-1,500 cycles, and the L2-path sums land later than DSMEM ones. Six stages instead of
five do nothing at split 3 either. So DSMEM is the cheaper path for a 64 KB partial at these sizes, and EP2 stays.

## Round 3 (resumed 17:00-18:05), final summary (gemm): the k-split epilogue
- Deliverable: `kernels/lab/gemm/gm_r6.py` = r14_round2 verbatim + `gm_r6_section.py` (built by `build_gm_r6.py`; rebuilding
  is byte-identical), one new module `okc_gemm_r6_v6` (namespace okc_gemm_r6, entry g6_gemm, one instance), no new state.
  It routes pooler at 65-128 tokens to EP2 split 3. check_entry **134/134** (`results/check_20261028_174402_lab_gemm_gm_r6.json`).
- The epilogue, cycle by cycle (SM cycles at 1.70-1.75 GHz, median CTA, warpgroup 0, runs 1-7; before = round 1's
  epilogue (EP0) compiled in the same module, the code r14's `wg` runs; after = EP2):

| shape (split) | before: barrier wait / push / wait for sums / staging / store = total | after (EP2): wait / push / finish = total |
|---|---|---|
| m128 pooler (3) | 442-683 / 1342-1433 / 934-986 / 960-967 / 646-653 = **4722-4892** | 116-146 / 1597-1633 / 1883-1995 = **3756-3957** |
| m128 qkv_gate (5) | 5923-6343 | 4455-4549 |
| m256 qkv_gate (3) | 4910-5135 | 3838-4047 |
| m256 pooler (2) | 4063-4113 | 3679-3771 |

  The finish is ~1,700 cycles of waiting for the last group's sums plus ~250-300 of sums, staging and stores. What
  remains is DSMEM time: 43 KB out and 43 KB in per CTA at split 3, at ~26-28 B a cycle.
- Claim (three judge runs, each file twice; judge-style SGLang / ours us, speedup_judge [CI]), pooler m128:

| run | gm_r6 | r14 (quack + PDL sum) | tl_r3 (quack, sum folded, skew 4) |
|---|---|---|---|
| 17:45 | 25.52/21.70 x1.175 [1.154,1.188]; 25.38/21.63 x1.166 [1.153,1.205] | 25.36/21.31 x1.183 [1.158,1.195]; 25.50/23.82 x1.065 [1.051,1.082] | 25.52/22.27 x1.143 [1.134,1.153]; 25.34/21.27 x1.185 [1.168,1.209] |
| 17:50 | 25.09/21.95 x1.154 [1.145,1.187]; 24.94/21.66 x1.167 [1.161,1.180] | 25.09/21.74 x1.169 [1.161,1.179]; 25.06/23.70 x1.066 [1.047,1.072] | 25.17/22.67 x1.119 [1.102,1.152]; 25.02/21.28 x1.186 [1.182,1.192] |
| 18:01 | 24.91/21.73 x1.168 [1.159,1.183]; 25.06/21.92 x1.158 [1.139,1.191] | 25.07/21.89 x1.164 [1.154,1.190]; 24.93/24.08 x1.044 [1.039,1.066] | 25.23/22.66 x1.134 [1.120,1.164]; 25.41/21.83 x1.169 [1.166,1.201] |
| mean of six | **21.77** (21.63-21.95) | 22.76 (21.31-24.08) | 22.00 (21.27-22.67) |

  m128 + m256 loads, judge-style: 17:45 gm_r6 x1.1284 / x1.1443, r14 x1.1318 / x1.1296, tl_r3 x1.1407 / x1.1566; 17:50 gm_r6
  x1.1341 / x1.1414, r14 x1.1399 / x1.1217, tl_r3 x1.1345 / x1.1567; 18:01 (`results/20261028_180151_*`) gm_r6 x1.1307 /
  x1.1419, r14 x1.1385 / x1.1118, tl_r3 x1.1436 / x1.1475. Means of six: gm_r6 **x1.1368**, r14 x1.1289 (+0.7%), tl_r3
  x1.1466 (tl_r3 also wins pooler m256 and o m256; the other rows are identical code with ~1% placement noise).
- IO account, pooler m128 (ncu, cold): gm_r6 one kernel, DRAM 1.03 W, L2>SM 1.54 W, L2 writes 1.6 MB; r14 two kernels,
  1.09 / 1.95 / 7.9 MB; tl_r3 one kernel, 1.03 / 1.65 / 4.8 MB. With the L2 as the judge leaves it, all three read exactly
  W + x (69.21 MB) from DRAM. The profile container timed gm_r6 at 23.07 us (nsys 23.0-23.3), r14 21.22, tl_r3 21.82.
- Ruled out: LAG (the lagging warpgroup gates the refills, so the mainloop runs 1.7x slower), EP3 (per-warp stores),
  SK (k skewed by rank), EF (W evict-first: no change for this kernel), EP4 (half the sums through L2: epilogue 6.4-6.7k
  cycles). EP1/EP2 do not pass quack on qkv_gate m128 (15.4-15.9 vs 14.9-15.4) or cuBLAS on qkv_gate m256 (20.5-20.9 vs
  19.1-19.4); pooler m256 stays far behind (30.9-31.4 vs 28.4-29.3): at 256 tokens the 128x128-tile mainloop is the limit
  (640-700 cycles a stage against 512 ideal; ~10.5 TB/s from L2 by byte count), not the epilogue.
- Merge notes: on pooler m128 gm_r6 leads tl_r3 by 0.23 us on the mean of six listings (21.77 vs 22.00; ahead in
  every #1 listing, behind by 0.09-0.38 in every #2) and r14 by 0.99. It moves 3x fewer L2 bytes and stays within
  0.3 us across placements (tl_r3 21.3-22.7). If it is taken, stack it after tl_r3. tl_r3's
  (and r14's) quack kernel for pooler m128 is then compiled but unused (drop its T3_CONFIG / TQ_CONFIG entry). Nothing
  else in r14 becomes unnecessary. Sweep-only files, not deliverables: `gm_r6x.py`, `gm_r6x_section.py`, `build_gm_r6x.py`.
- Modal (this session): 7 bench2 runs, 1 check_entry, 3 claim runs, 1 profile ($0.18), 1 warm-DRAM run: about 37
  H200-minutes, ~$2.8; round 3 in all ~$9.3 of $25.
- Next: at 256 tokens the mainloop has to change first. The 128x128 tiles are L2-bound, and the tilings that fix that
  (W multicast across the two token tiles plus the k split in one cluster: 4 CTAs for pooler, 6 for qkv_gate) are each
  one cluster short (30 of 4 and 17 of 6 fit; 32 and 18 needed). The experiment: pooler m256 on 128x256 tiles with the
  30 clusters of 4 that fit, each taking one whole tile (k split 4 ways, EP2's DSMEM fixup inside the cluster), and the
  2 leftover tiles split across all 120 CTAs as extra k-blocks with an L2 fixup (tile's skewed one-kernel slots), timed
  by this section's stamps.

## 2026-10-28 18:10 (coordinator 18:05: gm_r7, 128x256 tiles at 256 tokens) Probe: the mainloop runs at the MMA peak, the 4-way split's epilogue costs 10-11.5k cycles
Hypothesis (coordinator's design: pooler m256 on 128x256 tiles, 30 clusters of 4 each taking one tile, the 2 leftover
tiles spread over all CTAs with an L2 fixup): 128x256 tiles ingest 48 B a cycle (128x128: 64), so the mainloop
should run at the MMA rate; the risk is the epilogue, since a 128x256 FP32 partial is 128 KB and a 4-way split moves
3/4 of it each way per CTA. Measure both before building the schedule. (Spreading the leftover tiles over all 120 CTAs
would give every CTA a full 128 KB partial for ~2 k-blocks of work, ~15 MB through L2. The variant worth building would
put the 2 leftover tiles on the 12 SMs the clusters of 4 leave free, as a second kernel launched with PDL.)
Experiment: `kernels/lab/gemm/gm_r7_section.py` = gm_r6's section with every name renamed (namespace okc_gemm_r7, module
`okc_gemm_r7_v1`, entry g7_gemm, `_gemm7_prev_*`, `GEMM7_*`, path r7) so both sections can stack; build
`build_gm_r7.py`; probe file `gm_r7x.py` with instances (nt 256, stages 4, split 2/4, EP0), (256, 2, 4, EP2), (128, 6, 2,
EP2). `bench2.py lab/gemm/gm_r7x --only m256 --pairs 8 --verbose` -> `results/gemm_bench_20261028_180756_lab_gemm_gm_r7x.json`
(log `results/gemm_bench_gm_r7_run1.log`); 154-166 registers, no spills; all outputs pass. pooler m256 at split 4 needs
32 clusters of 4 and 30 fit, so two run in a second wave: its us are not meaningful, its first-wave stamps are.
Measured (cycles median CTA; mainloop per 64-column k-block, ideal 1,024 at nt 256 and 512 at nt 128; us 4.4 subtracted):

| shape, tile (split) | CTAs | us | mainloop cycles / k-block | epilogue: wait / push / rbar / stage / store = total |
|---|---|---|---|---|
| pooler m256, 128x256 (4) EP0 | 128 (30+2 clusters) | 53.71 (2 waves) | **1,028-1,099** | 579 / 5,907 / 1,247 / 1,962 / 857 = **11,482** |
| pooler m256, 128x256 (4) EP2, 2 stages | 128 | 73.84 | 1,607-1,700 | push 4,698, finish 2,933 = 8,464 |
| pooler m256, 128x256 (2) EP0 | 64 | 44.48 | 1,020 | 7,382 |
| pooler m256, 128x128 (2) EP2 (gm_r6 kernel) | 128 | 30.49 | 613-729 | 3,748 |
| qkv_gate m256, 128x256 (4) EP0 | 72 | 27.75 | **1,012-1,030** | 454 / 5,178 / 1,050 / 2,064 / 885 = **9,962** |
| qkv_gate m256, 128x256 (2) EP0 | 36 | 43.70 | 1,020 | 7,292 |
| reference paths, same container | | quack pooler 28.56; cuBLAS qkv_gate 18.95; wg 30.51 / 21.72 | | |

Conclusion: the 128x256 tile does run at the MMA peak (1,012-1,099 cycles a k-block at 1.73-1.80 GHz), confirming that
the 128x128 tile's 613-729 cycles are an on-chip bandwidth cap. But the 4-way split costs 10-11.5k cycles of epilogue
(5.6-6.6 us; the push of 96 KB alone is 5.2-5.9k), against the ~4.5 us (pooler: 128x128 ~24.8 us mainloop vs 128x256 at
120 CTAs ~20.3 us) the faster mainloop saves. Pooler m256 on the coordinator's schedule would come to ~2.3 + 20.3 + 6.6
+ ~1 = ~30 us against tl_r3's 27.5-28.7, so I am not building it. qkv_gate m256 cannot use the tiling well either (18
tiles: split 4 = 72 CTAs, split 5 = 90; split 6/7 clusters do not fit), and at 72 CTAs it is 27.75 vs cuBLAS 18.95.
Ruled out: 128x256 tiles with a 4-way DSMEM split at 256 tokens (any reduce-scatter there moves 96 KB each way per CTA).
Next (cheap, decides the remaining idea): is the 128x128 mainloop capped by total L2 bandwidth (then W multicast across
the two token tiles would lift it) or by what one SM can take in (then nothing that keeps 128x128 tiles helps)? Run it
on half the CTAs (split 1) and compare cycles per k-block.

## 2026-10-28 18:14 Probe: the 128x128 mainloop's cap is per CTA, not total L2 bandwidth (so W multicast would not lift it)
Experiment: `okc_gemm_r7_v2` (128x128 tiles, EP0, split 1/2/3), `bench2.py lab/gemm/gm_r7x --only pooler,qkv_gate,unpooler
--pairs 4` -> `results/gemm_bench_20261028_181105_lab_gemm_gm_r7x.json` (log `results/gemm_bench_gm_r7_run2.log`).
Measured (cycles a 64-column k-block, min-max over CTAs; ideal 512; 1.69-1.80 GHz):

| shape (split) | CTAs | cycles / k-block | us |
|---|---|---|---|
| qkv_gate m256 (1) | 36 | 595-617 | 46.99 |
| pooler m256 (1) | 64 | 595-622 | 48.11 |
| qkv_gate m256 (3) | 108 | 579-671 (median 610) | 21.26 (cuBLAS 18.76) |
| unpooler m256 (1, no cluster) | 128 | 590-640 (median 605) | 27.12 (cuBLAS 24.77) |
| pooler m256 (2) | 128 | 611-710 (median 679) | 31.45 (quack 30.00) |

Conclusion: with 36-64 CTAs, a quarter to a half of the L2 demand, the 128x128 tile still takes ~600 cycles a k-block
(85% of the MMA rate); at 108-128 CTAs it takes 605-680. So the cap is per CTA (its own per-stage overhead or the SM's
fill rate), not total L2 bandwidth. Multicasting W across the two token tiles, which only cuts L2 reads, would recover
at most the 600 -> 680 part at 128 CTAs: ruled out as the main lever. The microbenchmark ran the same SS loop at 512-543
cycles with TMA refills (13:30), and the 12-bit bisection put ~50-90 cycles of the same gap on register allocation.
Next: setmaxnreg (producer 40, consumers 232) in this kernel with the clock64 stamps (gm_r5 tried it with 256 ns
globaltimer stamps only; inconclusive): on pooler m256 600 -> ~540 cycles a k-block is worth ~2-3 us.

## 2026-10-28 18:17 setmaxnreg in the r7 kernel, measured in cycles a k-block: -20..-40 at best (negative); no gm_r7 claim
Experiment: `okc_gemm_r7_v3` (REG switch: setmaxnreg.dec 40 producer / .inc 232 consumers, gm_r5's values; 168-register
pool, no spills), `bench2.py lab/gemm/gm_r7x --only m256 --pairs 10 --verbose` ->
`results/gemm_bench_20261028_181409_lab_gemm_gm_r7x.json` (log `results/gemm_bench_gm_r7_run3.log`). All outputs pass.
Measured (cycles a k-block min/median/max over CTAs; us 4.4 subtracted; one container):

| shape (tile, split, epilogue) | REG 0: cycles, us | REG 1: cycles, us | reference path |
|---|---|---|---|
| qkv_gate m256 (128x128, 3, EP2) | 584/607/636, 20.50 | 563/587/624, **19.74** | cuBLAS 19.31 |
| pooler m256 (128x128, 2, EP2) | 637/708/752, 30.95 | 634/736/764, 31.33 | quack 28.73 |
| unpooler m256 (128x128, 1, no cluster) | 623/651/673, 27.50 | 573/609/636, 27.41 | cuBLAS 23.99 |

Conclusion: setmaxnreg takes 20-40 cycles off a k-block where it helps at all (none on pooler m256), not the 60-90 the
12-bit kernel showed, so the 128x128 tile's ~590-740 cycles are not mainly register allocation. Ruled out, as gm_r5
found by time. qkv_gate m256 comes within 0.4 us of cuBLAS (19.74 vs 19.31) and still loses. At 256 tokens no variant
of this kernel family beats its reference path: 128x128 tiles are capped at ~600+ cycles a k-block per CTA, and 128x256
tiles run at the peak but pay 10-11.5k cycles for a 4-way DSMEM split. So I built no gm_r7 deliverable and made no claim
run (a file routing nothing would only confirm the bench). `gm_r7_section.py`, `build_gm_r7.py` and `gm_r7x.py` stay as
sweep tools (names okc_gemm_r7 / `_gemm7_*` / `GEMM7_*`, safe to stack with gm_r6).

## Round 3 (continued 18:05-18:20), summary (gemm): 256 tokens
- Coordinator's design (pooler m256 on 128x256 tiles, 30 clusters of 4): measured, not built. The tile's mainloop runs at
  the MMA peak (1,012-1,099 cycles a k-block vs 1,024), but the 4-way split's epilogue costs 9,962-11,482 cycles (push of
  96 KB 5.2-5.9k), so the schedule would land at ~30 us against tl_r3's 27.5-28.7. Spreading the 2 leftover tiles over all
  CTAs would add a 128 KB partial per CTA; the variant worth building would run them as a PDL kernel on the 12 free SMs.
  It cannot rescue the 4-way epilogue, so I did not build it.
- 128x128 tiles: capped per CTA at ~590-740 cycles a k-block (36-128 CTAs alike), not by total L2 bandwidth (so W multicast
  is not the lever) and only 20-40 cycles of it by register allocation (setmaxnreg).
- Modal this part: 3 bench2 runs, ~10 H200-minutes, ~$0.8; round 3 in all ~$10.1 of $25.
- Next: find the 128x128 mainloop's per-stage overhead (~80-230 cycles over the 512 ideal; the microbenchmark ran the
  same SS loop at 512-543 with TMA refills). Bisect the real kernel toward it as round 3 did for the 12-bit kernel, now
  with per-k-block clock64 stamps: W refills from an L2-resident copy, the producer's empty-barrier wait, one copy per
  stage instead of two. At 540 cycles a k-block, pooler m256 (128x128, split 2, EP2) would be ~25 us and qkv_gate m256
  ~18.6 us, both ahead of their reference paths.

## 2026-10-28 18:22 Bisection of the 128x128 mainloop at 256 tokens: not prefetch depth; W from DRAM adds a CTA spread; the floor is ~600 cycles a k-block
Experiment: `okc_gemm_r7_v4` (EP0; 7 stages; DBG 1 = W always refilled from the CTA's first k-block, so it stays in L2:
wrong values, timed with --time-wrong), `bench2.py lab/gemm/gm_r7x --only pooler,unpooler --pairs 6 --time-wrong` ->
`results/gemm_bench_20261028_181835_lab_gemm_gm_r7x.json` (log `results/gemm_bench_gm_r7_run4.log`).
Measured (cycles a k-block, min/median/max over CTAs; us 4.4 subtracted):

| shape (split, CTAs) | 6 stages | 7 stages | 6 stages, W L2-resident (wrong values) | reference |
|---|---|---|---|---|
| pooler m256 (2, 128) | 624/676/743, 31.53 us | 588/674/740, 31.95 | 582/**599/601**, 29.24 | quack 29.23 |
| unpooler m256 (1, 128) | 595/623/644, 27.65 | 586/616/636, 28.60 | 592/598/608, 27.52 | cuBLAS 24.11 |

Conclusion: (1) not prefetch depth (7 stages change nothing). (2) Streaming W from DRAM spreads the CTAs: the slowest run
up to ~740 cycles a k-block where an L2-resident W gives all of them ~600, and since the slowest CTA sets the end, that
spread is ~2.3 us of pooler m256 (31.53 -> 29.24). (3) Even with everything on chip the kernel's floor is ~600 cycles a
k-block (85%; the microbenchmark's SS loop ran 512-543), the same unexplained ~60-90 cycles the 12-bit bisection left.
Best case for pooler m256 on this family (600 cycles, no spread, EP2): ~2 + 22.3 + 2.2 + 0.5 = ~27 us, about tl_r3's
27.5-28.7, so it cannot clear the reference path by much even if both problems were solved.

## Round 3, final summary (gemm, 17:00-18:25)
- Delivered: `kernels/lab/gemm/gm_r6.py` (pooler 65-128 tokens on EP2; check 134/134; three claim runs: 21.77 us mean vs
  r14 22.76 and tl_r3 22.00; coordinator verified, 18:05, for r16).
- 256 tokens (coordinator's 18:05 ask): no deliverable. 128x256 tiles run at the MMA peak but a 4-way DSMEM split costs
  10-11.5k cycles of epilogue (~30 us projected for pooler m256 vs tl_r3 27.5-28.7), so the 30-clusters-of-4 schedule was
  not built. 128x128 tiles are capped per CTA (~600 cycles a k-block on 36-128 CTAs alike), so W multicast is not the
  lever. setmaxnreg gives back only 20-40 cycles; 7 stages nothing. W streamed from DRAM spreads the CTAs (up to ~740
  cycles), worth ~2.3 us on pooler m256. Closest miss: qkv_gate m256 EP2 + setmaxnreg 19.74 vs cuBLAS 19.31.
- Modal, round 3 in all: ~$10.3 of $25 (this session ~$3.8: 11 bench2 runs, 1 check_entry, 3 claim runs, 1 profile,
  1 warm-DRAM run).
- Next: the 128x128 kernel's ~600-cycle floor against the microbenchmark's 512-543: bisect the remaining structural
  differences (the single producer thread issuing two copies a stage behind an empty-barrier wait, versus the
  microbenchmark's one copy), and balance the W stream across CTAs (dynamic k-block hand-out inside each cluster) to
  remove the DRAM spread. Only both together would put pooler m256 clearly ahead (~25-26 us).

## 2026-10-29 15:35 Round 4, r8: the k split without a cluster, partial sums folded through L2 (any S): no faster than DSMEM
Started 15:15 from `lab/round4_brief.md` (base r17_round3). Nothing of mine was in flight; results/ had nothing unrecorded.
Hypothesis: gm_r6's DSMEM fold ties the split S to the cluster sizes that fit (66/39/30 clusters of 2/3/4: pooler m128
runs 96 CTAs, qkv_gate m256 108, 128x256 tiles cannot split 4 ways on pooler m256). With the S CTAs of a tile not a
cluster and the sums folded through L2 (each CTA writes the groups the others own into L2 slots, one thread a warpgroup
releases them with fence.acq_rel.gpu + red.add on the owner's flag, the owner acquires, loads with ld.global.cg, adds,
stages, stores; CUTLASS's barrier pattern), any S fits. Counted before the build: pooler m256 on 128x256 tiles split 4
(128 CTAs): 32 k-blocks x ~1,050 cycles = 33.6k (19.5 us at 1.72 GHz) + ~2 us to first data + a fold of 96 KB out and
96 KB in a CTA (~4k cycles if L2 takes ~50 B/cycle each way) = ~24.5 us vs tl_r3 28.04 (judge); qkv_gate m256 on 128x256
split 7 (126 CTAs): 19 x 1,050 = 20k cycles (11.6 us) + 2 + fold of 110 KB each way (~2.6 us) = ~16.6 vs cuBLAS 20.00;
pooler m128 on 128x128 split 4 (128 CTAs instead of 96): DRAM-bound mainloop (64 MB / 4.4 TB/s = 14.5 us) + 2 + fold
of 48 KB each way (~1.2 us) = ~18 vs gm_r6 22.01.
Experiment: `kernels/lab/gemm/gm_r8_section.py` (module `okc_gemm_r8l_v1`, namespace okc_gemm_r8, entry g8_gemm; r14's
round-1 mainloop unchanged, new launch without a cluster and the L2 fold; state: a 16 MB FP32 slot workspace and 4,096
int32 flags that every owner zeroes after use), built onto r17_round3 verbatim by `kernels/lab/gemm/build_gm_r8.py` as
the sweep file `kernels/lab/gemm/gm_r8x.py`. Instances (nt, stages, split): (256, 4, {2, 4, 7}), (128, 6, {2, 3, 4, 7});
ptxas 102-116 registers at nt 128, 166-168 at nt 256, no spills. `bench2.py lab/gemm/gm_r8x --only m128,m256 --pairs 6
--verbose` -> `results/gemm_bench_20261029_153152_lab_gemm_gm_r8x.json` (log `results/gemm_bench_gm_r8_run1.log`). Every
output passes the reference check.
Measured (us, 4.4 subtracted, one container; cycles median CTA, consumer warpgroup 0, 1.72-1.78 GHz; epilogue = slot
stores issued / barrier + fence + flag adds / waiting for my flag / slot loads + sums + staging + stores):

| shape | r17's path | r8 tile, split (CTAs) | r8 us | k-block cycles min/med/max | epilogue cycles: store / release / acquire / finish = total |
|---|---|---|---|---|---|
| pooler m256 | tl_r3 26.81 | 128x256, 4 (128) | 29.26 | 1,016 / 1,030 / 1,045 | 4,251 / 2,130 / 907 / 4,152 = **11,461** |
| pooler m256 | | 128x128, 2 (128) | 30.59 | 597 / 640 / 692 | 898 / 1,225 / 750 / 1,627 = 4,832 |
| qkv_gate m256 | cuBLAS 18.85 (r6 EP2 split 3: 20.50) | 128x256, 7 (126) | 22.42 | 994 / 1,021 / 1,099 | 5,358 / 3,201 / 1,111 / 3,578 = **13,582** |
| qkv_gate m256 | | 128x128, 3 (108) | 20.59 | 618 / 639 / 663 | 719 / 2,092 / 1,187 / 1,736 = 5,881 |
| unpooler m256 | cuBLAS 23.25 | 128x256, 2 (128) | 27.65 | 1,015 / 1,019 / 1,032 | 2,131 / 2,816 / 998 / 3,268 = 9,505 |
| o m256 | tl_r3 8.35 | 128x256, 2 (128) | 13.15 | 991 / 1,053 / 1,059 | 9,350 |
| pooler m128 | gm_r6 EP2 split 3: 21.07 | 128x128, 4 (128) | 22.00 | 655 / 835 / 879 | 6,331 |
| pooler m128 | | 128x128, 3 (96) | 20.95 | 586 / 607 / 632 | 999 / 2,053 / 812 / 1,924 = 6,152 |
| qkv_gate m128 | tl_r3 14.36 | 128x128, 7 (126) / 4 (72) | 16.01 / 16.78 | 824 / 641 | 7,143 / 5,613 |
| unpooler m128 | cuBLAS 19.07 | 128x128, 2 (128) | 19.97 | 777 | 4,674 |
| o m128 | cuBLAS 6.76 | 128x128, 2 (128) | 9.14 | 709 | 7,501 |

Conclusion: (1) the 128x256 mainloop runs at the MMA peak without a cluster too (1,016-1,030 cycles a k-block, 128
CTAs; qkv_gate's mainloop ends at 13.57 us against 17.66 for 128x128 split 3), but the L2 fold costs as much as DSMEM
did: 11.5k cycles for 96 KB a CTA (pooler m256), 13.6k for 110 KB (qkv_gate m256). The slot stores alone take 4.3-5.4k
cycles plus 2-3k for the fence to drain them: summed over the grid that is 12-14 MB in 3.7-4.8 us, ~3 TB/s, and the
128x128 rows give the same rate (qkv_gate m256 split 3: 4.6 MB in 1.6 us; unpooler m128 split 2: 4.2 MB in 1.3 us). So an
SM gets ~20-27 bytes a cycle out, by st.async into a peer or st.global into L2 alike: the k split's cost is the bytes
leaving each SM, (S-1)/S of the FP32 tile, and no path for them is cheaper than DSMEM. (2) More CTAs do not help the
128-token shapes: pooler m128 at split 4 (128 CTAs) streams at 835 cycles a k-block where 96 CTAs take 607; both
mainloops end at ~17.2-17.9 us, i.e. ~64 MB in ~15 us, DRAM-bound at ~4.3 TB/s. The L2 fold at split 3 ties gm_r6's
DSMEM EP2 (20.95 vs 21.07). (3) Ruled out: 128x256 tiles with any k split at 256 tokens (the fold eats more than the
faster mainloop gives), more CTAs at 128 tokens, the L2 fold in place of DSMEM.
Next: the other half of the 128x128 tile's problem, its ~600-640-cycle k-block (512 ideal). cuBLAS runs unpooler m256 on
the same 128x128 tiles in clusters of 2 at ~565 cycles a k-block ((23.25 - ~2.5 us) / 64 at 1.74 GHz), and its qkv_gate
m256 tiles (96 x 64, clusters of 2 x 4) receive ~107 B/cycle at ~85% of the MMA rate: multicast cuts what each SM
requests. MC: the two token tiles as a cluster of 2 sharing W (each CTA multicasts half of every W stage), on pooler
m256 (split 2, L2 fold), qkv_gate m256 (split 3, L2 fold), unpooler and o m256 (no split).

## 2026-10-29 15:41 MC (W multicast between the two token tiles, clusters of 2): the k-block gets slower, not faster (negative)
Hypothesis: if the 128x128 tile's ~600-640-cycle k-block is a cap on what one SM requests (32 KB a stage), a cluster of
the two token tiles that share W (each CTA multicasts half of every 16 KB W stage into both, so it requests 24 KB a
stage and still receives 32 KB) runs near the 512-cycle MMA rate: unpooler m256 (no split) ~22 us vs cuBLAS 23.3-24.3,
pooler m256 (split 2, L2 fold) ~24.5 vs tl_r3 26.8.
Experiment: `okc_gemm_r8l_v2` (MC template switch: `cp.async.bulk ... .multicast::cluster` of 8 KB W a stage from each
CTA, x by its own 2D TMA, empty barriers of 16 arrivals with the peer's 8 warps arriving remotely, releases of the last
STAGES k-blocks skipped so no arrive targets an exited peer; clusters (1, 1, 2) over grid z), MC 0 controls in the same
module. `bench2.py lab/gemm/gm_r8x --only m256,pooler --pairs 8 --verbose` ->
`results/gemm_bench_20261029_153939_lab_gemm_gm_r8x.json` (log `results/gemm_bench_gm_r8_run2.log`). All outputs pass.
Measured (us, 4.4 subtracted, one container; k-block cycles min/median/max over CTAs):

| shape (split) | r17's path | MC 0: us, k-block | MC 1: us, k-block |
|---|---|---|---|
| unpooler m256 (1) | cuBLAS 24.33 | 27.39, 609 / 634 / 671 | 29.09, 638 / 659 / 697 |
| pooler m256 (2, L2 fold) | tl_r3 26.87 | 31.23, 644 / 690 / 730 | 31.42, 667 / 693 / 724 |
| qkv_gate m256 (3, L2 fold) | cuBLAS 18.93 (r6 EP2 20.49) | 20.66, 572 / 595 / 622 | 22.70, 656 / 678 / 695 |
| o m256 (1) | tl_r3 8.73 | 9.42, 592 / 642 / 698 | 10.02, 601 / 624 / 666 |
| pooler m128 (3, L2 fold) | gm_r6 21.57 | 22.63 | |

Conclusion: ruled out as built: halving each SM's W requests leaves the k-block at 624-693 cycles (and costs 80 on
qkv_gate), so what an SM requests is not the cap, or the pair's lockstep (a stage is refilled only when both CTAs'
consumers released it) eats what it saves; the same lockstep sank round 1's x multicast. Without a split (unpooler,
o) my epilogue is ~1.7k cycles (staging + 32 KB of stores at ~19 B/cycle), so the gap to cuBLAS on unpooler m256
(27.4 vs 24.3) is the mainloop: 634 cycles a k-block against cuBLAS's ~565-585 on the same tile (inferred from its
time). Next: bisect that k-block directly (W / x pinned in L2, shared lines, one copy a stage).

## 2026-10-29 15:46 Bisection of the 128x128 k-block (brief lead 1): not bytes, not placement, not the copy count
Hypothesis: the k-block's ~600 cycles (512 ideal; the microbenchmark's identical SS loop with TMA refills ran 512-543)
come from one of: the bytes a stage (32 KB), W streamed from DRAM, the two copies a stage (1D bulk W + 2D TMA x),
distinct lines per CTA (the microbenchmark's 132 CTAs all re-read one 192 KB buffer), or registers.
Experiment: `okc_gemm_r8l_v3`, DBG probes in the producer of the unsplit 128x128 kernel (unpooler m256: 128 CTAs, no
fold, 64 k-blocks each; wrong values, timed with --time-wrong): 1 W always from the CTA's first k-block; 2 x always from
the CTA's first k-block; 3 both; 4 every CTA reads one W block and one x box (shared lines); 5 no x copy (16 KB a
stage); 6 no W copy; 7 x by a 1D bulk copy of 16 contiguous KB; REG 1 = setmaxnreg 40/232. `bench2.py lab/gemm/gm_r8x
--only m256 --pairs 6 --verbose --time-wrong` -> `results/gemm_bench_20261029_154420_lab_gemm_gm_r8x.json` (log
`results/gemm_bench_gm_r8_run3.log`).
Measured (unpooler m256, one container; cycles a k-block min / median / max over CTAs; us 4.4 subtracted; cuBLAS 24.12):

| variant | k-block cycles | us | variant | k-block cycles | us |
|---|---|---|---|---|---|
| as built (DBG 0) | 588 / 594 / 604 | 26.89 | 4 shared lines | 586 / 587 / 600 | 26.69 |
| 1 W pinned | 597 / 603 / 639 | 28.59 | 5 W only (16 KB a stage) | 592 / 604 / 630 | 26.15 |
| 2 x pinned | 594 / 600 / 618 | 27.01 | 6 x only (16 KB a stage) | 594 / 599 / 600 | 25.45 |
| 3 both pinned | 589 / 596 / 641 | 29.25 | 7 x by 1D bulk | 766 / 776 / 788 | 32.56 |
| REG 1 | 582 / 599 / 668 | 26.44 | | | |

Also: qkv_gate m256 split 3 (L2 fold) with REG 1: 551 / 569 / 596 cycles, 20.23 us (REG 0 in run 2: 595, 20.66);
pooler m256 split 2 with REG 1: 587 / 644 / 691, 29.54 (tl_r3 27.50).
Conclusion: the k-block takes ~590-600 cycles whatever the data: with half the bytes a stage (only W, or only x), with W
and x pinned in L2, with every CTA on the same lines, with or without setmaxnreg. So it is not inbound bandwidth, DRAM,
L2 placement, the two copies a stage, or registers; the 16 KB 1D bulk copy of x is slower than the 2D TMA box (776).
What is left is in the consumer loop itself: mine stamps inside the loop (`if (rec && it == 0)`) and releases through
a branch (`if (lane == 0) arrive`), where the microbenchmark stamps before the loop and releases with a predicated
arrive in asm. Next: that loop, exactly (DBG 8, exact values), on the four 256-token shapes.

## 2026-10-29 15:51 DBG 8 (the microbenchmark's consumer loop, exact) changes nothing (negative)
Experiment: `okc_gemm_r8l_v4`: DBG 8 = the consumer loop of `mma_bench.py` (first full barrier waited once before the
loop, no timestamp branch inside it, release by a predicated arrive in asm), exact values, against DBG 0 in the same
module. `bench2.py lab/gemm/gm_r8x --only m256 --pairs 8 --verbose` -> `results/gemm_bench_20261029_154930_lab_gemm_gm_r8x.json`
(log `results/gemm_bench_gm_r8_run4.log`). All outputs pass.
Measured (us, 4.4 subtracted; k-block cycles min / median / max): unpooler m256 (split 1): DBG 0 27.79, 617 / 644 / 673;
DBG 8 28.03, 656 / 678 / 713; DBG 8 + REG 1 28.02, 599 / 643 / 694 (cuBLAS 23.88). pooler m256 (2, L2 fold): 31.05, 683
vs 31.54, 696 (tl_r3 27.41). qkv_gate m256 (3, L2 fold): 21.19, 619 vs 20.96, 598 (cuBLAS 18.87, r6 EP2 20.43). o m256 (1):
9.74, 642 vs 9.79, 640 (tl_r3 8.47).
Conclusion: ruled out: the loop's code. The same container-to-container swing as before (unpooler's DBG 0 594 in run 3,
644 here). With bytes, placement, copies, registers and the loop all ruled out, the one structural difference left is
the ring: 6 stages x 512 MMA cycles leave ~2.5k cycles for a refill to come back, and 128x256 tiles (4 stages x 1,024)
leave ~3k and run at the peak. If a refill's round trip is ~3k cycles whatever its size, the 128x128 k-block is
~3k / (stages - 1) = 600. Next: 4, 5, 6, 7 stages on unpooler m256 (the model predicts ~1,000 / 750 / 600 / 500).

## 2026-10-29 16:00 Ring depth 4-7 on the 128x128 kernel: 654 / 592 / 598 / 661 cycles a k-block (the latency model fails)
Experiment: `okc_gemm_r8l_v5` (stages 4/5/6/7 at split 1; 6/7 at split 2 and 3, L2 fold), `bench2.py lab/gemm/gm_r8x
--only m256 --pairs 6 --verbose` -> `results/gemm_bench_20261029_155259_lab_gemm_gm_r8x.json` (log
`results/gemm_bench_gm_r8_run5.log`). All outputs pass.
Measured (us, 4.4 subtracted; k-block cycles min / median / max): unpooler m256 (split 1): 4 stages 27.79, 647 / 654 /
667; 5: 27.05, 584 / 592 / 600; 6: 27.04, 588 / 598 / 612; 7: 29.05, 587 / 661 / 703 (cuBLAS 23.68). pooler m256 (2):
6 stages 30.29, 597 / 624 / 701; 7: 31.74, 605 / 697 / 771 (tl_r3 27.73). qkv_gate m256 (3): 6: 21.51, 616; 7: 22.32, 603
(cuBLAS 19.21, r6 EP2 20.81).
Conclusion: a refill round trip does not set the k-block: 4 stages (1.5k cycles of slack) still run 654, 5-6 run ~595,
and a 7th stage makes the spread worse. Bisection result for the brief's lead 1, all in one place: the 128x128 k-block
sits at ~590-600 cycles (512 ideal) in this kernel for every variant tried (bytes a stage halved, either copy alone, W
or x pinned in L2, shared lines, 4-7 stages, setmaxnreg, the microbenchmark's own loop); only the 1D bulk copy of x is
slower (776). The microbenchmark's 512-543 is not reproduced by any of them, so its number does not transfer to a kernel
reading real operands; the difference is not in the producer's two copies. With 128x256 tiles the same code runs at
1,016-1,030 cycles (1,024 ideal), so the tile shape, not the pipeline, decides it. What does vary, by up to 100 cycles a
k-block, is the spread across CTAs when other CTAs' epilogues write to L2 at the same time (pooler m256 split 2: max 701-771
vs median 624-697), and the slowest CTA sets the end.
Next: the brief's lead 2 on the DSMEM kernel: k-blocks handed out dynamically inside each cluster (a counter in rank 0's
shared memory, the first lap static), so a slow CTA takes fewer k-blocks and the cluster ends together.

## 2026-10-29 16:03 r9 DYN (k-blocks handed out inside the cluster, gm_r6's EP2 epilogue): slower everywhere (negative)
Hypothesis (brief lead 2): the CTAs of a cluster end 1.4-2.3k cycles apart (pooler m128 c_main 26.8-29.1k, qkv_gate m256
25.7-27.7k); if a CTA whose stages land late takes fewer k-blocks, the cluster ends at its average: -0.6..-0.8 us.
Experiment: `okc_gemm_r8l_v6`, entry g9_gemm: gm_r6's EP2 kernel rewritten in my namespace (the consumers stop at a stage
whose k-block word is -1), DYN 1 = first lap static (k-block it * S + rank), then `atom.relaxed.cluster.shared::cluster.add`
on a counter in rank 0's shared memory (initialized before the release-arrive of the init cluster barrier; rank 0 cannot
exit before every peer has pushed its sums). `bench2.py lab/gemm/gm_r8x --only pooler,qkv_gate --pairs 8 --verbose` ->
`results/gemm_bench_20261029_160110_lab_gemm_gm_r8x.json` (log `results/gemm_bench_gm_r8_run6.log`). All outputs pass.
Measured (us, 4.4 subtracted; k-blocks a CTA min / median / max; cycles a k-block median; c_main min-max):

| shape (split) | r17 | static (DYN 0) | DYN 1 | DYN 1 + REG 1 |
|---|---|---|---|---|
| pooler m128 (3) | gm_r6 21.26 | 21.87; 42-43; 649; 26.8-29.1k | 23.43; 40 / 41 / 46; 761; 31.0-32.4k | 22.61; 720 |
| qkv_gate m256 (3) | cuBLAS 18.78 (gm_r6 kernel 20.27) | 20.86; 625; 25.7-27.7k | 23.18; 754; 30.6-32.2k | 22.27; 723 |
| qkv_gate m128 (5) | tl_r3 14.35 | 15.52; 648 | 16.70; 745 | |
| pooler m256 (2) | tl_r3 27.18 | | 32.25; 60 / 62 / 68; 702 | |

Conclusion: the hand-out does even out the CTAs (c_main range 2.3k -> 1.4k cycles; 40-46 k-blocks a CTA) but every
k-block costs ~100 more cycles: the producer waits for each grab's remote atomic before its next copy (the loop tests
the grabbed index right away), so the producer, not the MMA, paces the loop. Grabbing two ahead would hide that, but the
most it can recover is the spread (~0.6-0.8 us), and tile's tl_r4 (cuBLASLt configured by hand, W^T) already runs pooler
m128 at 19.3-20.6 us, qkv_gate m256 17.4-17.9, pooler m256 23.7-24.8 (tile.md 15:47-15:56), out of this family's reach.
tile's lead for hand-written kernels: the N-major W^T alone is worth -3.0 us on pooler m128 (DRAM 62 -> 68% of peak),
because at any moment all CTAs stream the same few K rows. My packed W ([N/128][K/64] blocks of 16 KB) has each CTA in
its own 0.7-2 MB region; the same 16 KB blocks ordered k-block-major ([K/64][N/128]) put every CTA of a rank inside
one 512 KB region at a time, which is W^T's access pattern with one contiguous copy a stage. Next: WL 1 (that order).

## 2026-10-29 16:10 WL 1 (W's 16 KB blocks stored k-block-major): no change in the timed runs (negative)
Experiment: `okc_gemm_r8l_v7`: a runtime switch wl in both kernels (W block (kb, n-tile) at kb * N/128 + n-tile instead of
n-tile * K/64 + kb), the copy made in prepare() from r14's packed W (`pack_wk`, asserted to be the same blocks reordered).
`bench2.py lab/gemm/gm_r8x --only m128,m256 --pairs 8 --verbose` -> `results/gemm_bench_20261029_160426_lab_gemm_gm_r8x.json`
(log `results/gemm_bench_gm_r8_run7.log`). All outputs pass.
Measured (us, 4.4 subtracted, WL 0 -> WL 1; one-call phase stamps in brackets: k-block cycles median, kernel end us):
pooler m128 L2 fold split 3: 21.56 -> 21.21 [655 -> 603; 21.25 -> 19.97]; pooler m128 DSMEM EP2 split 3: 22.52 -> 22.48
[649 -> 710]; qkv_gate m128 EP2 split 5: 15.93 -> 15.91; unpooler m128 split 2: 20.65 -> 20.78; qkv_gate m256 EP2 split
3: 21.97 -> 21.81; pooler m256 EP2 split 2: 30.18 -> 30.72; unpooler m256 split 1: 28.50 -> 28.35 [674 -> 604; 27.9 ->
25.86]; o m256: 9.93 -> 10.00 (r17's paths: tl_r3 14.47 / 27.79 / 8.55, gm_r6 21.65, cuBLAS 19.27 / 19.12 / 24.08).
Conclusion: the timed medians move by -0.35..+0.54 us with no sign (the one-call stamps swing 1-2 us either way, so
they cannot decide it). For this kernel, whose W stage is already one contiguous 16 KB copy, the order of the blocks
across CTAs does not change DRAM throughput; tile's W^T gain is against nvjet's K-major boxes (64-128 rows of 128 B,
8-16 KB apart). Ruled out.

## 2026-10-29 16:14 NT 64 (64-token tiles at 128 tokens: twice the tiles, half the k split): the stage costs ~550-600 cycles anyway (negative)
Hypothesis: at 128 tokens (DRAM-bound) 64-token tiles halve the k split and the partials (pooler m128: 128 CTAs at
split 2, 16 KB out a CTA; unpooler / o m128 no split at all), so the epilogue nearly vanishes; per stage 24 KB, 256 MMA
cycles. Expected pooler m128 ~17.5-19 us, unpooler m128 ~17-18.5, if a stage costs its bytes at ~55 B/cycle (436).
Experiment: `okc_gemm_r8l_v8` (wgmma m64n64k16, NT 64 instances of both kernels: r8 split 1 / 2 / 3, r9 EP2 split 2 / 3
with 7-8 stages). `bench2.py lab/gemm/gm_r8x --only m128 --pairs 8 --verbose` ->
`results/gemm_bench_20261029_161010_lab_gemm_gm_r8x.json` (log `results/gemm_bench_gm_r8_run8.log`). All outputs pass
(the r8 split-2 unpooler row was refused by my own grid check, 256 CTAs).
Measured (us, 4.4 subtracted; k-block cycles min / median / max): pooler m128: gm_r6 21.35; r9 NT 64 split 2 27.05 (8
stages, 514 / 606 / 633) and 26.24 (7, 626); r8 split 2 28.14 (673). qkv_gate m128: tl_r3 14.55; r9 NT 64 split 3 19.24
(553) / 18.50 (602); r8 19.42 (563). unpooler m128: cuBLAS 18.75; r8 NT 64 split 1 25.96 (569). o m128: cuBLAS 6.77; r8
NT 64 split 1 8.51 (544). Epilogues are small as planned (EP2 split 2: 1.85k cycles; split 1: ~1k).
Conclusion: a 64-token stage (256 MMA cycles, 24 KB) takes 545-625 cycles, the same as a 128-token stage (512 MMA
cycles, 32 KB) and as the 16 KB probe stages: this kernel pays a fixed ~550-600 cycles a stage whatever the bytes, the
MMA work, the stage count (4-7), the copies or the data placement, and only a tile with more MMA work than that a
stage (128x256: 1,024) hides it. The microbenchmark ran the same loop at 512 (and a fully serialized chain of single
wgmmas at 94%), so the cost is not the wgmma chain. Next: separate producer from consumer with two probes in the real
kernel: DBG 9 (consumers never wait on the full barriers: the pure consumer loop) and DBG 10 (the full/empty handshake
with no copies at all).

## 2026-10-29 16:18 DBG 9 / 10: where a stage's cycles go (the cycle accounting of lead 1)
Experiment: `okc_gemm_r8l_v9`: DBG 9 = the consumers never wait on a full barrier after the first lap (the bare consumer
loop on stale shared memory); DBG 10 = the full / empty handshake of every stage with no copy at all (the producer
arrives on the full barrier). unpooler shapes, split 1 (no fold), wrong values, `bench2.py lab/gemm/gm_r8x --only
unpooler --pairs 4 --verbose --time-wrong` -> `results/gemm_bench_20261029_161334_lab_gemm_gm_r8x.json` (log
`results/gemm_bench_gm_r8_run9.log`).
Measured (cycles a stage, min / median / max over CTAs; 64 stages a CTA at 128x128 and 128 at 64-token tiles):

| tile (MMA cycles a stage) | bare consumer loop (DBG 9) | + handshake, no data (DBG 10) | real copies (DBG 0, runs 3-9) |
|---|---|---|---|
| 128 x 64 tokens (256) | 316 / 329 / 335 | 336 / 337 / 349 | 545-625 (24 KB a stage) |
| 128 x 128 (512) | 554 / 566 / 572 | 585 / 589 / 590 | 594-736 (32 KB; 594-644 in five containers, 736 in this one) |
| 128 x 256 (1,024) | 1,016 / 1,030 / 1,032 | | 1,016-1,030 (48 KB) |

Conclusion: a 128x128 stage is 512 MMA cycles + ~55 of consumer loop (fence, four wgmma issues, commit, wait, over a
64-stage loop with its fill and drain) + ~23 of full/empty handshake = ~589 with no data at all, and the copies (32 KB
at the ~50-55 B/cycle one SM receives here) need about as long, so the two limits meet at ~590-600: no single fix
(producer, ring, registers, layout) moves it, which is what the bisection found. At 64-token tiles the floor without
data is 337 but the 24 KB stage takes 545-625: there the copies (~40-44 B/cycle) are the limit. At 128x256 the 1,024 MMA
cycles cover both. cuBLASLt's winning 64x64 tiles (tile.md 15:47) receive ~70 B/cycle per SM with 1x2 clusters: each
SM requests ~52 B/cycle and the multicast delivers the rest. That is where multicast can pay in this kernel: on a stage
whose copies are the limit (64-token tiles), not on 128x128 where the MMA and loop overhead already take ~589 (MC's
negative at 15:41). Next: NT 64 + MC (the two token tiles of a 128-token shape share W): requests 16 KB a stage, receives
24 KB; unpooler / o m128 with no split, pooler / qkv_gate m128 with the L2 fold.

## 2026-10-29 16:20 NT 64 + MC (128-token shapes, the two token tiles share W): multicast pays where copies are the limit, still 2-3 us short
Experiment: `okc_gemm_r8l_v10` (r8 NT 64, 8 stages, MC 0/1; split 1 for unpooler / o, split 2 / 3 with the L2 fold for
pooler / qkv_gate). `bench2.py lab/gemm/gm_r8x --only m128 --pairs 8 --verbose` ->
`results/gemm_bench_20261029_161739_lab_gemm_gm_r8x.json` (log `results/gemm_bench_gm_r8_run10.log`). All outputs pass.
Measured (us, 4.4 subtracted, one container; stage cycles min / median / max):

| shape (split) | r17's path | NT 64, MC 0 | NT 64, MC 1 |
|---|---|---|---|
| unpooler m128 (1) | cuBLAS 19.16 | 25.34; 468 / 563 / 583 | **22.10**; 489 / 497 / 508 |
| pooler m128 (2, L2 fold) | gm_r6 21.37 | 27.85; 499 / 612 / 654 | **24.29**; 491 / 500 / 510 |
| o m128 (1) | cuBLAS 7.09 | 8.74; 544 | 8.06; 458 |
| qkv_gate m128 (3, L2 fold) | tl_r3 14.97 | | 17.72; 488 |
| pooler m128 (2, DSMEM EP2, r9, 7 stages) | | 26.53; 561 | |

Conclusion: with 64-token stages, where the copies set the pace, sharing W between the two token tiles takes 60-110
cycles off a stage and tightens the CTAs (unpooler -3.2 us, pooler -3.6, o -0.7), the opposite of its effect on
128x128 stages (15:41). But a stage still takes ~490-500 cycles for 256 of MMA (each SM now requests 16 KB and receives
24 KB a stage, ~48 B/cycle), so the mainloops run at ~3.5 TB/s instead of the DRAM-bound ~4.4 and every row stays
2-3 us behind its reference, further still behind tile's tl_r4 (unpooler m128 18.5-19.1, pooler m128 19.3-20.6).
Ruled out for this round: 64-token tiles in this kernel family.

## 2026-10-29 16:26 IO account of the r8 variants against r17 (one profile container)
Experiment: probe file `kernels/lab/gemm/gm_r8p.py` (build_gm_r8.py with GEMM8_CONFIG routing pooler m256 to 128x256
split 4 (L2 fold), qkv_gate m256 to 128x256 split 7, unpooler m128 to NT 64 + MC, pooler m128 to NT 64 + MC split 2;
not a deliverable). `harness/profile.py lab/gemm/gm_r8p r17_round3 --only m256:pooler,m256:qkv_gate,m128:unpooler,m128:pooler`
-> `results/prof_20261029_162151_lab_gemm_gm_r8p+r17_round3.json` (172 s of GPU, $0.22; log `results/gemm_prof_r8p.log`),
CSVs copied to io_account.py's names, `harness/io_account.py ... --file <name>`.
Measured (judge-style us from the profile's timing pass; bytes against W; L2wr = bytes written to L2):

| shape | r17: kernel, us, DRAM/W, L2>SM/W, L2wr MB, DRAM% | r8 variant: us, DRAM/W, L2>SM/W, L2wr MB, DRAM%, top stalls |
|---|---|---|
| pooler m256 | tl_r3 quack slots, 27.84, 1.06, 2.15, 9.5, 50% | 128x256 split 4, L2 fold: 30.00, 1.06, **1.84**, **22.1**, 50%; barrier 30, long_scoreboard 27 |
| qkv_gate m256 | cuBLAS 96x64 2x4, 19.15, 1.11, 2.33, 1.8, 44% | 128x256 split 7, L2 fold: 22.82, 1.12, 2.39, **23.8**, 38%; long_scoreboard 29, barrier 26 |
| pooler m128 | gm_r6 EP2 split 3, 21.68, 1.03, 1.54, 1.6, 63% | NT 64 + MC split 2, L2 fold: 23.65, 1.03, 1.63, 4.8, 61%; wait 27 |
| unpooler m128 | cuBLAS 128x64 1x2, 19.97, 1.02, 1.42, 3.2, 67% | NT 64 + MC, no split: 22.14, 1.02, 1.46, 3.2, 64%; wait 29 |

Conclusion: no variant moves fewer DRAM bytes (every kernel reads W + x once). The 128x256 tiles read 15% less from L2
than quack on pooler m256 but write 2.3x as much into it (the fold's 12 MB of FP32 partials), and those writes are the
3-7 us the variant loses; on qkv_gate m256 the 7-way fold writes 13x cuBLAS's bytes. The 128-token variants have the
same bytes as r17's kernels at every level and lose on time alone (the per-stage cost, 15:51-16:20).

## Round 4, final summary (gemm, 15:15-16:30): no deliverable; the cycle accounting of the 128/256-token kernels
- Deliverable: none. Nothing I built beats r17's path on any of my shapes in the same container (bench rows above), and
  tile's tl_r4 (cuBLASLt configured by hand, W^T; tile.md 15:47-15:56) is 1.5-6 us further ahead on every one of them,
  so a gm_r8 would route nothing; no claim run (a file that routes nothing would only confirm the bench). gm_r6 (r17's
  pooler m128) is superseded by tl_r4's pooler m128 (19.3-20.6 us vs gm_r6's 21.3-22.0) if tile's claim holds.
- Cycle accounting of one stage of r14's round-1 mainloop (the kernel family of gm_r1/gm_r6), cycles median CTA:

| tile | MMA | bare consumer loop | + full/empty handshake | with the copies (bytes a stage) | binding limit |
|---|---|---|---|---|---|
| 128 W rows x 128 tokens | 512 | 566 | 589 | 594-650 (32 KB) | MMA + ~77 of loop and handshake, and the copies at ~50-55 B/cycle, both ~590 |
| 128 x 64 tokens | 256 | 329 | 337 | 545-625 (24 KB); 490-500 with W multicast | the copies (~41-48 B/cycle received) |
| 128 x 256 tokens | 1,024 | 1,030 | | 1,016-1,030 (48 KB) | MMA (at the peak) |

  The k split's fold, per CTA after the mainloop: DSMEM EP2 (gm_r6) 3.7-4.0k cycles at split 2-3 of a 128x128 tile;
  the L2 fold 4.7k (split 2), 5.9-6.2k (split 3), 11.5k (128x256 split 4: 96 KB out), 13.6k (split 7: 110 KB out). An SM
  gets ~20-27 B/cycle out by either path, and the grid's slot stores reach ~3 TB/s of L2 writes, so the fold costs
  (S-1)/S of the FP32 tile per CTA whichever way it goes.
- So at 256 tokens 128x128 tiles are capped at ~590+ cycles a stage and 128x256 tiles pay 5.5-8 us of fold; at 128
  tokens the shapes are DRAM-bound and my per-SM receive rate (~48-55 B/cycle) is below what cuBLASLt's 64x64 / 128x64
  1x2-cluster kernels get (~68 B/cycle received for ~29-31 requested).
- Ruled out this round (all measured, results/gemm_bench_20261029_15*/16*_lab_gemm_gm_r8x.json, logs gemm_bench_gm_r8_run1-10.log):
  the L2 fold in place of DSMEM (any S; 128x256 at split 4 / 7; 128x128 at split 2-7); W multicast between token tiles at
  128x128 (k-block +25..+80 cycles); the producer's copies (half the bytes, either copy alone), W or x pinned in L2,
  shared lines, 4-7 stages, setmaxnreg, the microbenchmark's exact loop (the bisection of lead 1); dynamic k-block
  hand-out inside the cluster (lead 2: +100 cycles a k-block from the grab's atomic, the spread it removes is 0.6-0.8 us);
  W's blocks k-block-major (tile's W^T lead does not carry to a contiguous 16 KB copy); 64-token tiles, with or without
  W multicast (2-3 us behind).
- Modal, round 4 (gemm): 10 bench2 runs (~3.5 min each, compile included) and 1 profile ($0.22): ~40 H200-minutes, ~$3
  of $25.
- Next experiment: the gap to cuBLASLt at 128 tokens is the per-SM receive rate. Its winning kernels use 2D TMA boxes
  for both operands, 1x2 clusters that multicast, and ~10-stage rings of 16 KB. One run settles whether my mainloop can
  get there: 128 x 64-token tiles with W's 16 KB stage as a 2D tensor-map box (the packed W as a [rows, 64] tensor) and
  10 stages, with and without MC, against the 1D bulk copy, on unpooler m128 (no split, no fold): if it reaches ~68 B/cycle
  (a stage at ~350 cycles), unpooler / o / pooler m128 come within reach of tl_r4; if not, these shapes belong to
  cuBLASLt and gemm's hand-written work should move to what no library does (the 12-bit weights at 128 tokens).

## 2026-10-29 16:29 W2D (W's stage by a 2D tensor-map box) and 9 stages on 64-token tiles: no faster (negative)
Experiment (the Next of the 16:26 summary): `okc_gemm_r8l_v12`: W2D 1 = W's 16 KB stage (MC: 8 KB multicast half) as
a 2D tensor-map box over r14's packed W viewed as [N*K/64][64] without swizzle (the blocks are pre-swizzled), the
copy path cuBLASLt uses for both operands; 9 stages (216 KB). `bench2.py lab/gemm/gm_r8x --only unpooler --pairs 8
--verbose` -> `results/gemm_bench_20261029_162702_lab_gemm_gm_r8x.json` (log `results/gemm_bench_gm_r8_run11.log`; the
first launch failed at load on my own source-splitting marker, fixed). All outputs pass.
Measured (us, 4.4 subtracted; stage cycles min / median / max): unpooler m128 (cuBLAS 19.09), NT 64 split 1: 1D bulk
25.96 (469 / 551 / 611), 2D box 28.09 (609); MC + 1D 21.96 (499), MC + 2D 21.73 (474 / 488 / 501); 9 stages MC + 2D
23.98 (544), MC + 1D 23.96 (547). unpooler m256 (cuBLAS 23.94), 128x128: 1D 28.23 (606), 2D 29.95 (728).
Conclusion: the copy path is not it (2D boxes are no faster, slower without MC), and a 9th stage makes it worse, so
the 64-token stage is not latency-bound either: with MC it receives ~48 B/cycle and the W stream runs at ~3.6 TB/s
(64 MB in ~18.4 us) where cuBLAS's 128x64 1x2 kernel streams ~4.0 and tile's tl_r4 ~4.2. Last probe of the producer
(the brief's "two copies a stage", now where copies bind): DBG 11, the W and x copies issued by two producer warps.

## 2026-10-29 16:32 DBG 11 (W and x copies issued by two producer warps): no faster; closing note for round 4
Experiment: `okc_gemm_r8l_v13` (DBG 11, exact: thread 0 issues W and sets each stage's byte count, thread 32 issues x,
both on the same empty barriers). `bench2.py lab/gemm/gm_r8x --only unpooler --pairs 8 --verbose` ->
`results/gemm_bench_20261029_163026_lab_gemm_gm_r8x.json` (log `results/gemm_bench_gm_r8_run12.log`; a duplicate launch
of run 11's module at 16:28 was stopped by me within seconds, before its timing). All outputs pass.
Measured (us, 4.4 subtracted; stage cycles min / median / max): unpooler m128 (cuBLAS 19.30), NT 64: one producer 25.62
(583), two 26.09 (641); with MC one 22.05 (497), two 21.74 (487). unpooler m256 (cuBLAS 24.35), 128x128: one 28.48 (608),
two 28.04 (643).
Conclusion: ruled out; the producer's issue is not what paces a stage, with one copy or two, one thread or two, 1D or
2D. One comparison closes the account: cuBLAS's unpooler m128 kernel (nvjet 128x64, 8 stages, 2x1 cluster: the same
tile, ring and W sharing as my NT 64 + MC) spends ~497 cycles a stage too ((20.42 us span - ~2.1) / 64 stages at 1.74
GHz, profile 16:21), so on that tiling my mainloop matches the library's; the ~2 us it is behind end to end is the start
(first stage at 1.8-2.05 us), the slowest CTAs (max end 0.6-0.8 us after the median) and the epilogue. tile's faster
lt4 configuration (128x64, 1x1, "v" raster: 18.5-19.1 us) gains from the CTA order, not a faster stage. The remaining
levers at these shapes are placement and order, which a library sweep explores far faster than hand-written variants.
Modal, round 4 (gemm) in all: 12 bench2 launches (one died at load on my own bug, one stopped) and 1 profile: ~45
H200-minutes, ~$3.5 of $25. No deliverable, no claim run.

## 2026-10-29 16:37 W^T as wgmma's MN-major A operand (coordinator 16:35, tile's lead): exact, no faster (negative)
Hypothesis (tile.md 15:55: in nvjet the N-major W^T alone is worth -3.0 us on pooler m128, -1.4 on pooler m256, -0.6 on
unpooler m256): if my kernels gain the same, pooler m128 drops below tl_r4's 20.1 us.
Experiment: `okc_gemm_r8l_v14`, W2D 2: W^T [K, N] made in prepare() (`weights[layer].t().contiguous()`, lossless; pooler
and unpooler), a tensor map with boxes of 64 n (128 contiguous bytes) x 64 k and the 128-byte swizzle, two boxes a stage
(MC: each CTA multicasts one), wgmma with tnsp-a 1 (A MN-major), descriptor SBO 1,024 B, k16 step +2 KB; the same kernel
on r14's packed W (W2D 0) in the same module. `bench2.py lab/gemm/gm_r8x --only pooler,unpooler --pairs 8 --verbose` ->
`results/gemm_bench_20261029_163445_lab_gemm_gm_r8x.json` (log `results/gemm_bench_gm_r8_run13.log`). Every W^T output
passes the reference check (so the MN-major descriptors are right).
Measured (us, 4.4 subtracted; stage cycles median):

| shape (tile, split) | r17's path | packed W (16 KB contiguous a stage) | W^T (two 64 n x 64 k boxes a stage) |
|---|---|---|---|
| pooler m128 (128x128, 3, L2 fold) | gm_r6 21.44 | 21.42 (616) | 23.71 (635; max 720) |
| unpooler m128 (128x64 + MC, 1) | cuBLAS 18.89 | 21.69 (498) | 21.71 (491) |
| unpooler m256 (128x128, 1) | cuBLAS 24.01 | 27.83 (663) | 29.57 (753) |
| pooler m256 (128x128, 2, L2 fold) | tl_r3 28.58 | 30.29 (run 5) | 33.68 (676) |

Conclusion: ruled out for these kernels: W^T ties at best (unpooler m128) and costs 0.9-3.4 us elsewhere. nvjet's gain
from W^T is against its own K-major boxes (128 rows of 128 B, 8-16 KB apart); my packed layout already makes each
stage one contiguous 16 KB run, and splitting it into W^T's 64 runs of 128 B (N * 2 bytes apart) is the worse request,
as the k-block-major order (16:10) found from the other side. tl_r4 (coordinator's bars: pooler m256 24.3, pooler m128
20.1, qkv_gate m256 17.4, unpooler m256 23.5, unpooler m128 19.0, o m256 9.0) stays ahead of every kernel I built this
round by 1.5-6 us, so there is nothing to claim against it.
Modal, round 4 (gemm) in all: 13 bench2 launches (one died at load on my own marker, one stopped at once) and 1
profile: ~50 H200-minutes, ~$4 of $25.

## 2026-10-29 16:48 12-bit weights at 128 tokens (coordinator 16:40): feasibility bench against tl_r4 in one container: no (unpooler a marginal maybe)
Hypothesis (coordinator's question): a 12-bit stage beats cuBLASLt's BF16 stage per W byte at 128 tokens, so the
12-bit register-sourced kernel (W rows as M, tokens N = 128, x by TMA as B; decode into the A fragments, no
st.shared) passes tl_r4 (bars, judge-style: pooler m128 20.1, unpooler m128 19.0, qkv_gate m128 14.9).
Experiment: one bench. `kernels/lab/gemm/gm_r8t.py` (probe, built by `kernels/lab/gemm/build_gm_r8t.py`) = tile's
`kernels/lab/tile/tl_r4.py` verbatim + my round-3 12-bit section (`gm_r4_section.py`: exact 12-bit planes in my own
layout with a bit-exact rebuild in prepare(), PIPE 3 loop, setmaxnreg 56/224, one correction warp for the escapes, k
split over a cluster with round 1's epilogue; module `okc_gemm_r4c_v5`, instances split 2 / 3 / 5), so tl_r4's routes,
r17's routes and the 12-bit kernel (exact, and with the escape corrections off as an upper bound: dbg 32, off by at
most x * 2^-15 a weight) are timed in one container. `bench2.py lab/gemm/gm_r8t --only m128 --pairs 8 --verbose` ->
`results/gemm_bench_20261029_164508_lab_gemm_gm_r8t.json` (log `results/gemm_bench_gm_r8t_run1.log`); all outputs pass.
Escapes (my encoder, 16-exponent window): qkv_gate 2,661 (at most 40 a CTA at split 5), pooler 4,559 (71 at split 3),
unpooler 3,299 (39 at split 2).
Measured (us, 4.4 subtracted, one container; cycles a 64-column stage, median CTA, at 1.66-1.71 GHz):

| shape (12-bit split, CTAs) | tl_r4 | r17 | 12-bit exact: us, cycles a stage, main_end / end us | corrections off (bound) |
|---|---|---|---|---|
| unpooler m128 (2, 128) | lt4 19.64 (cuBLAS 19.46) | cuBLAS 19.46 | **19.17**, 646, 14.59 / 17.41 (max 18.69) | 18.41, 631 |
| pooler m128 (3, 96) | lt4 19.90 | gm_r6 21.26 | 25.17, 663, 18.69 / 22.27 | 22.15, 595 |
| qkv_gate m128 (5, 90) | t3w 14.75 | tl_r3 (quack) | 18.79, 656, 12.03 / 16.13 | 17.38, 593 |
| (BF16, same tiles: r14's wg) | | | pooler split 3 22.06, unpooler split 2 20.27 (main_end 18.18) | |

Conclusion: no, not per stage: a 12-bit 128x128 stage costs 646-663 cycles exact (593-631 with the corrections off)
against 594-650 for the BF16 stage of the same tile (and the 589-cycle BF16 floor with no data at all, 16:18), because at
128x128 the stage is paced by the MMA plus ~77 cycles of loop and handshake, not by its bytes, and the decode and the
escape warp add ~60 more. A 12-bit stream therefore only pays where the BF16 kernel is DRAM-bound and the 12-bit one is
not split into many CTAs: pooler m128 (96 CTAs, stage-bound) and qkv_gate m128 (90) lose by 5.3 and 4.0 us to tl_r4 and
by 2.2 / 2.6 even with the corrections off. unpooler m128 is the one case: its 12-bit mainloop ends 3.6 us before the
BF16 one on the same tiles (14.59 vs 18.18 us: 48 MB instead of 64 at ~4.0 TB/s), and the whole kernel reads 19.17 us
against lt4's 19.64 here, but the bar from tile's claim is 19.0 (lt4 runs 18.5-19.6 across containers) and the bound
with the corrections off is 18.41: at most ~0.5-0.9 us (+0.1-0.2% of score) even with gm_r6's EP2 epilogue and free
escapes, and it would need my own planes (+48 MB, my own lossless check): r17's 12-bit planes are compress's layout,
m16n8k16 fragments with k shuffled inside each 64 columns for the mma.sync kernels, which a wgmma B operand loaded by
TMA in natural k order cannot use without a second copy. That is outside ground rule (1) for a gain inside the bar's
own noise, so I stop here, as the brief allows. Ruled out: 12-bit weights in this kernel at 128 tokens for pooler and
qkv_gate; unpooler left as a +0.1-0.2% maybe that needs EP2 + end-of-loop escapes + a planes decision.
Modal, round 4 (gemm) in all: 14 bench2 launches and 1 profile, ~55 H200-minutes, ~$4.5 of $25.

## 2026-10-29 17:02 The router at 33-256 tokens (coordinator 16:52, optional): rkq's cycle accounting, and its loads by TMA (rkt): no lever (negative)
Read first: router.md's round-3 entries and its 18:08 "nothing inside this design family" note; router_r5's rkq in
r17_round3.py (one warpgroup a CTA, 64 rows x NT tokens x 256 k, 128 CTAs in clusters of 2, W hi + lo and x requested
by 16-byte cp.async from all 128 threads, the peer's half swapped through DSMEM, pair sums through L2, a counter, the
read-back). Its one untested lead: the loads by TMA (its issue loop takes 1.8-2.6 us).
Experiment: (a) profile of r17's router: `harness/profile.py r17_round3 --only m256:router,m128:router,m32:router,m16:router`
-> `results/prof_20261029_165250_r17_round3.json` (74 s of GPU, $0.09; log `results/gemm_prof_router.log`). (b) rkt =
router_r5's kernel byte for byte except the loads (thread 0 issues each k group as one 16 KB bulk copy of the packed W
and one 2D box of x, 64 k x NT tokens with the 128-byte swizzle that rkq's cp.async writes, on one mbarrier a group;
the consumers wait on it): `kernels/lab/gemm/gm_r8r_section.py` (module `okc_gemm_rkt_v1`, made from RQ5_CUDA by asserted
replacements; ptxas 94 / 167 registers as rkq), built onto r17 by `kernels/lab/gemm/build_gm_r8r.py` as `gm_r8rx.py`;
bench2.py now also takes `--only router`. `bench2.py lab/gemm/gm_r8rx --only router --pairs 12 --verbose` ->
`results/gemm_bench_20261029_165717_lab_gemm_gm_r8rx.json` (log `results/gemm_bench_gm_r8r_run1.log`). Both exact.
Measured: (a) one kernel a shape, no launch gaps inside the graph: m256 rkq<256,4,4> nsys span 9.98 us (judge-style
10.14), DRAM 12.6 MB = W hi + lo + x once, DRAM 24% of peak, tensor 19%; m128 rkq<128,4,2> span 7.90 (7.62), 10.5 MB,
24%, 12%; m32 / m16 rt 5.47 / 4.93 us spans, DRAM 28-30%. (b) judge-style us and one-call stamps (us from the first
CTA's start, median / max over CTAs):

| m | kernel | us | issued | group 0 | last group | pair sums in | stored | counted | end |
|---|---|---|---|---|---|---|---|---|---|
| 256 | rkq (r17) | **9.94** | 2.56 | 2.56 / 2.82 | 4.61 / 5.12 | 6.14 | 7.68 | 8.45 | 9.22 / 9.47 |
| 256 | rkt (TMA) | 10.30 | **0.51** | 2.56 / 3.07 | 4.86 / 5.12 | 6.14 | 7.94 | 8.45 | 9.22 / 9.47 |
| 128 | rkq (r17) | 7.83 | 2.05 | 2.30 / 2.56 | 3.84 / 4.10 | 4.61 | 5.89 | 6.66 | 7.42 / 7.42 |
| 128 | rkt (TMA) | 7.71 | **0.77** | 2.30 / 2.82 | 3.84 / 4.10 | 4.61 | 6.14 | 6.66 | 7.42 / 7.42 |

Conclusion: ruled out: TMA takes the issue loop from 2.0-2.6 us to 0.5-0.8 but no group lands sooner (group 0 at 2.3-2.6
us, the last at 3.84 / 4.6-4.9 either way), so the router's data phase is set by the first bytes' latency after the
flush and the per-SM receive rate (~60-70 GB/s once data flows), not by the requests; +0.36 / -0.12 us, noise. Cycle
accounting of rkq (m256 / m128, us): first data 2.6 / 2.3; the rest of 192 / 128 KB a CTA 2.0 / 1.5; the last group's
math and the 32 / 16 KB DSMEM swap 1.5 / 0.8; the pair-sum store 1.5 / 1.3; the counter 0.8 / 0.8; the read-back and
output 0.8 / 0.8; launch and teardown ~0.7 / ~0.4. The swap and the store move 64 KB out of each SM at m256 (32 to the
peer, 32 into L2), at ~22 GB/s an SM whichever path: that is the 31/32 of a 64 KB partial a 32-way k split must
send, so the fold is at its outbound floor for this tiling, and the counter and read-back are the ~4 dependent L2 round
trips router.md measured. The one tiling that sends less (64 x 128 tokens x 512 k: 30 KB out, 256 KB in, ~-0.6 us on
paper) needs 8 groups resident and does not fit in shared memory without a ring, which is a new kernel. I found no
1-us lever at 33-256 tokens, and router.md's 8-32-token entries (rt's W stream and 0.55 us of cluster reduction, 18:03-
18:11) leave none there; stopping here, as the coordinator allows.
Modal, round 4 (gemm) in all: 15 bench2 launches, 2 profiles: ~60 H200-minutes, ~$5 of $25.

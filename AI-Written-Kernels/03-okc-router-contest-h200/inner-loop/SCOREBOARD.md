# Scoreboard

Entry: `staging/r18df_round4.py`, **1.442× SGLang** (okc check a097f5207d44). Board #1: **1.637×**.
If every shape reached its 16-bit target below, the score would be **1.53×**; at the 12-bit targets
(lossless 12-bit weights, BF16 layers) **1.68×**. Targets are measure's (notebook 14:05): the measured
pure read of the shape's bytes plus an epilogue allowance (plus the decoder at 12 bits), or the compute floor at the
clock the H200 holds under full tensor load (1.62 GHz, ~876 TFLOP/s; gemm 13:30), whichever is higher. A bare BF16 read
of every shape gives only x1.577, so BF16 alone cannot pass the board's top score; 11-bit weights would lift the
ceiling to ~x1.76 (10.5 bits ~x1.80).

Times are µs per shape from that one run, with the judge's own replay-cost subtraction (2·one − two per shape, ~4.1 µs).
Rebuilt by `harness/scoreboard.py` (2026-10-29 18:09); the coordinator reruns it after each merged entry's check.

| layer | tokens | owner | SGLang | best now | speedup | floor | target 16-bit | gap | target 12-bit | gap at 12 bits |
|---|---|---|---|---|---|---|---|---|---|---|
| qkv_gate | 1 | compress | 14.30 | 10.38 | 1.378 | 7.9 | 10.84 | -0.46 | 8.88 | +1.50 |
| o | 1 | compress | 6.78 | 5.23 | 1.296 | 3.5 | 5.19 | +0.04 | 4.68 | +0.55 |
| pooler | 1 | compress | 20.98 | 13.88 | 1.512 | 14.0 | 16.86 | -2.98 | 13.32 | +0.56 |
| unpooler | 1 | compress | 7.04 | 4.00 | 1.760 | 1.8 | 3.59 | +0.41 | 3.40 | +0.60 |
| router | 1 | router | 10.53 | 3.92 | 2.686 | 1.8 | 3.65 | +0.27 | - | - |
| qkv_gate | 8 | compress | 13.92 | 10.27 | 1.355 | 7.9 | 11.13 | -0.86 | 9.24 | +1.03 |
| o | 8 | compress | 6.51 | 5.34 | 1.219 | 3.5 | 5.66 | -0.32 | 5.18 | +0.16 |
| pooler | 8 | compress | 21.04 | 13.58 | 1.549 | 14.0 | 16.62 | -3.04 | 13.12 | +0.46 |
| unpooler | 8 | compress | 7.26 | 4.29 | 1.692 | 1.8 | 3.62 | +0.67 | 3.43 | +0.86 |
| router | 8 | router | 26.19 | 4.21 | 6.221 | 1.8 | 3.85 | +0.36 | - | - |
| qkv_gate | 16 | skinny | 13.89 | 10.88 | 1.277 | 7.9 | 10.66 | +0.22 | 8.75 | +2.13 |
| o | 16 | skinny | 6.69 | 6.20 | 1.079 | 3.6 | 5.66 | +0.54 | 5.05 | +1.15 |
| pooler | 16 | skinny | 21.09 | 14.25 | 1.480 | 14.1 | 17.08 | -2.83 | 13.58 | +0.67 |
| unpooler | 16 | skinny | 18.22 | 14.31 | 1.273 | 14.1 | 17.13 | -2.82 | 13.64 | +0.67 |
| router | 16 | router | 14.85 | 5.13 | 2.895 | 1.8 | 3.72 | +1.41 | - | - |
| qkv_gate | 32 | skinny | 14.18 | 13.81 | 1.027 | 8.0 | 10.89 | +2.92 | 9.11 | +4.70 |
| o | 32 | skinny | 6.82 | 6.63 | 1.029 | 3.6 | 6.36 | +0.27 | 5.83 | +0.80 |
| pooler | 32 | skinny | 21.82 | 17.24 | 1.266 | 14.1 | 17.42 | -0.18 | 13.83 | +3.41 |
| unpooler | 32 | skinny | 18.19 | 16.85 | 1.080 | 14.1 | 17.98 | -1.13 | 14.39 | +2.46 |
| router | 32 | router | 15.39 | 5.74 | 2.681 | 1.9 | 4.04 | +1.70 | - | - |
| qkv_gate | 128 | gemm | 17.23 | 15.19 | 1.134 | 8.4 | 13.24 | +1.95 | 11.26 | +3.93 |
| o | 128 | gemm | 7.33 | 6.89 | 1.064 | 4.0 | 8.05 | -1.16 | 7.41 | -0.52 |
| pooler | 128 | gemm | 25.92 | 20.69 | 1.253 | 14.6 | 19.17 | +1.52 | 15.60 | +5.09 |
| unpooler | 128 | gemm | 19.71 | 18.92 | 1.042 | 14.6 | 19.00 | -0.08 | 15.67 | +3.25 |
| router | 128 | router | 16.21 | 7.86 | 2.062 | 2.2 | 6.19 | +1.67 | - | - |
| qkv_gate | 256 | gemm | 19.68 | 17.16 | 1.147 | 9.8 | 14.12 | +3.04 | 13.73 | +3.43 |
| o | 256 | gemm | 9.50 | 8.93 | 1.064 | 4.5 | 8.15 | +0.78 | 7.60 | +1.33 |
| pooler | 256 | gemm | 30.66 | 23.82 | 1.287 | 17.4 | 22.31 | +1.51 | 22.31 | +1.51 |
| unpooler | 256 | gemm | 24.14 | 23.17 | 1.042 | 17.4 | 22.31 | +0.86 | 22.31 | +0.86 |
| router | 256 | router | 17.55 | 10.01 | 1.753 | 2.7 | 6.44 | +3.57 | - | - |

| load | SGLang µs/step | ours | speedup | speedup at 16-bit targets | speedup at 12-bit targets |
|---|---|---|---|---|---|
| decode 1 | 3697 | 2319 | 1.594 | 1.625 | 1.757 |
| verify 1 | 4645 | 2337 | 1.988 | 2.044 | 2.152 |
| decode 16 | 4634 | 3148 | 1.472 | 1.538 | 1.671 |
| decode 32 | 4737 | 3737 | 1.268 | 1.380 | 1.619 |
| verify 16 | 5357 | 4312 | 1.242 | 1.341 | 1.554 |
| verify 32 | 6295 | 5152 | 1.222 | 1.385 | 1.403 |

## 14 Dec 2026 — outer round (post-contest sources), scored on harness/judge.py

The contest concluded 7 Dec. Base and best remain `kernels/r19f_1aaab07ea889_round5.py` (the 5 Nov ara winner,
real-judge mean **1.4699** over 4 okc checks, board 1.4856). Today's same-judge, same-day reruns (judge-style
speedup, `lab/outer_ledger.jsonl`, results/20261214_*):

| run | r19f (anchor/final) | r20_outer1 (candidate) |
|---|---|---|
| 20:33 solo | 1.4848 | — |
| 20:42 paired, cand first | 1.4819 | 1.4768 |
| 20:45 paired, anchor first | 1.4744 | 1.4643 |
| 20:50 solo | 1.4736 | — |
| **mean** | **1.4787** (4 runs) | 1.4705 (2 runs) — not promoted |

Per-load, 20:50 run: decode1 1.700, decode16 1.509, decode32 1.410, verify1 1.964, verify16 1.252, verify32 1.184.
Spend: $0.48 Modal (383 s H200 wall over 4 runs; prepare races included). The official final #1 (sodabeta7 rerun
1.7275) remains 17% above us; its published source (fetched as text, card o2) is the next round's port list:
20/24-bit packed router (FP32 as BF16 hi + next 8 bits) at m≤32, COMP(12-bit) wgmma at qkv/pooler/unpooler m128,
the qkv_t/unpooler_t transposed-cuBLAS census, phase-flag K-split epilogues.

Outer scouting: **15 cards** in `scout/IDEAS.jsonl`, every source fetched and verified. Highlights: the organisers
published the **top-100 muse_bf16_proj submissions as source** (github.com/paradigmxyz/muse-spark-open-kernel-challenge,
kernels branch, Apache-2.0) with official rerun CSVs — final #1 is **sodabeta7 1.7275** (the 1.637 "board #1" we chased
was an interim peak; colinlikescode finished #46); Paradigm's conclusion post (7 Dec); six entrant writeups with
concrete tricks; SGLang TinyGEMM rewrite (PR 47683, 5 Nov); vLLM SM90 CuTe-DSL skinny GEMM (PR 72187, 6 Dec);
FlashInfer tinygemm2; ISCA'26 tile-aligned ANS lossless weights. DeepGEMM/CUTLASS 4.9/cuBLAS 13.1-13.5 verified to add
nothing for SM90 skinny BF16 (card o13 closes that branch).

**Raced tonight: 1 card, 0 kept.** o1 (router as BF16 hi|lo pair through cuBLASLt with one FP32 accumulator, from the
vjeux HL path + georgxzh + shouryamaanjain writeups) lost everywhere: best lt5 pair 22.5-23.1 µs eager vs r19's
rqa/rt 8.8-13.4 µs at m8-256; the prepare()-race margin kept every r19 route (`kernels/r20_outer1.py`, built by
`kernels/build_r20_outer.py`, stays a valid fallback-clean candidate). Lesson recorded on the card: mid-board writeup
tricks measured against SGLang's 26 µs FP32 router do not transfer to a kernel already at 2.7-6× SGLang there.

Next round (queued, verified sources): port from the official winner kernels (009-sodabeta7, 001-pjmullin3,
004-LeshengJin) for qkv_gate m256 (+4.1 µs to 16-bit target), pooler/unpooler m128-256; SGLang-TinyGEMM-style SIMT
hi|lo router at m≤32 (card o5, the one path shown faster than our level at N=256); maxgrev's unpooler-m128 12-bit;
launch-attr audit on oc1/rqa.

## 14 Dec 2026, round o2 (21:00-24:00) — the winner ports, raced

Two ports built and raced (cards o16, o17 in `scout/IDEAS.jsonl`; every judge run in `lab/outer_ledger.jsonl`).

**Kept: o16.** `kernels/r21_router_port.py` (**the new entry**) = r19 + a SIMT router module
(`okc_outer_simt_v1`): SGLang TinyGEMM PR 47683's SIMT structure (lanes split K per weight row, FP32 accumulators,
evict-first weight stream) carrying **sodabeta7's 24-bit router pack** (FP32 rounded to 15 mantissa bits = BF16 hi +
next 8 bits, from the official Apache-2.0 top-100 repo), 34 instances raced in prepare() against the incumbent with
a clean fallback. Adopted at **m1 only** (m8/16/32 SIMT lost 1.4-3.5x — SGLang's small-N claims do not transfer at
m≥8 against tuned mma kernels under a cold-L2 judge). Attribution by paired null runs (4 containers with the route
blocked = pure listing-order bias, 4 with it adopted): router m1 **−0.26 µs net** (+0.072 sd 0.094 null vs −0.185
sd 0.135 adopted, negative 4/4), predicted +0.12% of score — real at shape level, below the ±0.4-0.7% whole-score
run noise (first-listed order bias measured at +0.46%). Lesson kept in the card: a 0.97 relative margin on eager
times blocked this real win 4/4 until the adopt rule was made absolute (`t_inc − max(0.12, 0.005·t_inc)`).

**Lost: o17** (recorded). `kernels/r22_outer2.py` = r21 + our own 12-bit wgmma m128 kernel (branch-2 lineage,
`okc_outer_w12g_v1`) with sodabeta7's k-split epilogue ported as text (no cluster: rank 0's store zeroes-by-overwrite
and releases a per-tile flag, other ranks spin then atomicAdd `__nv_bfloat162` partials, last adder resets — probe
rows exact, L2 err 2.4-3.4e-3 = BF16-partials rounding, inside the judge's 1e-2). Raced at qkv/pooler/unpooler m128:
**27.5/32.7/25.6 µs vs incumbents 22.3/23.7/19.2** (eager, 256 MiB flush). The epilogue was not the binding
constraint: branch-2's register-sourced wgmma issue wall (~118 cyc/WG per m64 wgmma) stands, and the atomic+spin
epilogue costs more than the DSMEM fold it replaced at this tile volume. The door sodabeta7 used is producer-side
decode into smem + SS wgmma (his wg family is absent from his "decode into registers" list) — a new mainloop, queued.

| same-session judge-style runs | scores | mean |
|---|---|---|
| r21_router_port, route adopted (4 full runs) | 1.489, 1.496, 1.488, 1.488 | **1.4903** |
| r19f anchor (12 full-run listings, both sessions) | 1.4848, 1.4819, 1.4744, 1.4736, 1.481, 1.452, 1.475, 1.493, 1.499, 1.493, 1.475, 1.478 | **1.4801** |

r21 per-load (mean of the 4 adopted runs): decode1 1.714, decode16 1.503, decode32 1.389, verify1 1.992,
verify16 1.282, verify32 1.209. Round-o2 spend ≈ $1.4 Modal (day total ≈ $1.7); all correctness suites 9/9 and
30/30 checks on every promoted run. One results JSON was lost to a stamp-collision of two parallel runs finishing
in the same second (scores recovered from the run logs; noted in the ledger — judge.py is frozen, so parallel runs
should start ≥2 s apart next time).

## 14 Dec 2026, round o3 (21:50-22:30) — the winner's m128 mainloop, read and part-ported

Reading `009-sodabeta7.py` (lines 3128-3560) before porting corrected the premise: his wg kernel does **not**
decode producer-side into smem for SS wgmma. It keeps the 12-bit units in smem and decodes into **registers**
(RS wgmma — the same class as our g3c), with per-CTA exception lists precomputed into kernel params for two
dedicated correction warps, consumers at setmaxnreg 232, and a k-split that meets in **global memory**: the out
tile is zeroed at entry while memory is quiet, then every rank lands its BF16 partial with
`red.global.add.noftz.v4.bf16x2` (4 pairs per instruction) or a whole-tile `cp.reduce.async.bulk.tensor.2d..add`.

Ported the epilogue scheme as `kernels/r23_outer3.py` (`okc_outer_w12g_v2`: entry-zeroing by rank 0's consumer
threads + v4 red adds for all ranks + a flag poll that in practice never waits). **Validated**: it recovered
2.5-3.7 µs per shape over round o2's v1 epilogue (unpooler m128 27.5→25.0, pooler 32.7→29.8, qkv 21.8 eager).
**Still lost**: the 12-bit register-decode mainloop stays 2.1-5.9 µs behind the lt4/t3w incumbents
(w12gc 25.0/29.8/21.8 vs 22.9/23.8/18.8) — branch-2's wall confirmed a third time, now with the epilogue ruled
out. What separates sodabeta7 at m128-320 is his decode microcode and warp budget themselves — an
instruction-level port for a profiled lab round, not an evening. All w12gc routes census-kept; **r21 stays the
entry** (r23 ≡ r21 behavior; m128-only smoke: r23 1.2943 vs r19f 1.2871 judge-style on those 5 shapes).

### Official standing for the book (organisers' rerun CSV, kernels branch, fetched 14 Dec)

| who | board | final rerun median | place (muse_bf16_proj) |
|---|---|---|---|
| sodabeta7 | 1.7124 | **1.7275** (5/5, reruns 1.7167-1.7427) | **1** |
| gogowhy | 1.7277 (highest board) | 1.7109 | 2 |
| dolanzhao | 1.6872 | 1.6827 | 3 |
| colinlikescode (the stale "board #1 1.637") | 1.6367 | 1.6142 | 26 |
| rank 50 / 100 / 250 (CSV floor) | | 1.5899 / 1.5801 / 1.5336 | |
| **ours: r19f** (best board run 5 Nov) | **1.4856** (#421 of ~1,330) | real-judge 4-check mean 1.4699 | below the top-250 rerun floor |
| **ours: r21** (14 Dec, local judge) | — | session mean 1.4903 local ≈ +0.12% over r19f | |

The chapter's "board top ×1.637" should read: **final #1 = sodabeta7 ×1.7275 rerun median** (×1.637 was
colinlikescode's interim 29-Oct board peak; he finished #26 at ×1.6142).

# The outer loop on FlashAttention-3: ideas from outside, 10 December 2026

The inner loop of this lab (rounds r1 to r7, 19 and 20 November) climbed FlashAttention-3 3.0.1 on one H100 by
letting agents read the code and the profiles and propose changes from their own knowledge. It promoted six steps,
from c01_selfreset to c06_relay, and then stopped: rounds r5, r6 and r7 promoted nothing. The question for this run
was whether ideas taken from the outside world, published or changed after the pin (FA3 3.0.1, commit bb25ba3),
could break that plateau.

They did not. The scout found 16 ideas, of which three were ported and raced on 10 December. None came close to a
promotion: every attempt was slower than c06_relay, and the third was also less accurate. The lab's stop rule (three
ideas in a row without a promotion after a fair try) was met at 18:48 IST, about 30 minutes into the climb.

## 1. The scout

The scout read the FlashAttention repository (commits and pull requests after the pin in `hopper/` and
`flash_attn/cute`, through 10 December), CUTLASS 4.8 and 4.9 and its example 77 and 88 history, the cuDNN frontend
1.34 and 1.35 release notes, ThunderKittens and FlashInfer activity, arXiv (listing search; the export API returned
HTTP 429), Hacker News (Algolia API), and web and X searches for blog posts. About 17 searches and fetches went to
the web, under the limit of 25. No fetched code was run; the KernelSeek kernel was read as text and deleted.

What the scout found is mostly not about dense Hopper forward speed. Since October the Hopper work in FlashAttention
has been bug fixes in `hopper/` and, in `flash_attn/cute`, FA4's Hopper path catching up with FA3 (persistence,
max-first softmax, L2 sections). cuDNN's Hopper changes are for other head dimensions and for decode. Every idea is in `scout/IDEAS.jsonl`, one line each, with its source,
date, claim, how it applies to c06_relay, the expected gain and whether the ledger had already tried it.

| rank | idea | source | date | verdict before racing |
|---:|---|---|---|---|
| 1 | O1: size the causal scheduler's L2 sections for 16 MB of K and V, not 32 MB | [FA PR #2989](https://github.com/Dao-AILab/flash-attention/pull/2989) | 11 Oct 2026 | untried knob with an H100 measurement behind it |
| 2 | O2: the first scheduler-barrier signal to WG1 comes from the last MMA warp group | [FA PR #3010](https://github.com/Dao-AILab/flash-attention/pull/3010) | 16 Oct 2026 | untried; a PTX-rule fix with no speed claim |
| 3 | O3: conditional O rescale, with the normalizer taken from the rounded P | [FA PR #3024](https://github.com/Dao-AILab/flash-attention/pull/3024) (merged 4 Dec), FA4 paper, [arXiv 2610.02229](https://arxiv.org/abs/2610.02229) | 4 Dec 2026 | tried in r1 without the rounding fix, which is new |
| 4 | O4: compute some exp2 calls with a polynomial on the FMA pipe | [FA PR #3005](https://github.com/Dao-AILab/flash-attention/pull/3005) | 15 Oct 2026 | ruled out by argument in r1, never built |
| 5 | O5: `__syncwarp()` after the producer's `barrier_O` wait | [FA PR #3225](https://github.com/Dao-AILab/flash-attention/pull/3225) | 25 Nov 2026 | correctness only |
| 6 | O6: zero K and V rows past seqlen_k before the GEMMs read them | [FA commit bef2e4e](https://github.com/Dao-AILab/flash-attention/commit/bef2e4e) | 17 Nov 2026 | correctness only |
| 7 | persistent forward, next tile's loads under the epilogue (sO aliases sV) | [FA PR #2990](https://github.com/Dao-AILab/flash-attention/pull/2990) | 12 Oct 2026 | already in FA3 (smem_o aliases smem_v); A3r5 tried a variant |
| 8 | reduce every row max before any exp2 | [FA PR #2991](https://github.com/Dao-AILab/flash-attention/pull/2991) | 12 Oct 2026 | already FA3's order |
| 9 | one `setmaxnreg` per warp group | [CUTLASS 87a5dc6](https://github.com/NVIDIA/cutlass/commit/87a5dc6), FA PR #3216 | 6 Nov 2026 | FA3 already does this |
| 10 | KernelSeek, an agent-written FA3-style kernel | [arXiv 2611.03517](https://arxiv.org/abs/2611.03517) | 2 Nov 2026 | nothing to port, see below |
| 11 | fixed-shift softmax | [arXiv 2610.02229](https://arxiv.org/abs/2610.02229) | 24 Sep 2026 | assumes bounded logits; its guarded form is O3 |
| 12 | skip fully masked diagonal work | arXiv 2610.02229 | 24 Sep 2026 | the inner loop tried the narrow diagonal five times |
| 13 | declared-reference softmax (FoldAttention) | [arXiv 2609.33410](https://arxiv.org/abs/2609.33410) | Sep 2026 | data assumption, decode and backward |
| 14 | three-role warp specialization (FlashMask-3) | [arXiv 2610.17901](https://arxiv.org/abs/2610.17901) | 13 Oct 2026 | for mask data; dense causal has none |
| 15 | cuDNN frontend 1.35 | [release notes](https://github.com/NVIDIA/cudnn-frontend/releases/tag/v1.35.0) | 10 Dec 2026 | no dense BF16 d128 forward change |
| 16 | missing `__syncwarp()` in FlashInfer's write-back | [FlashInfer PR #10662](https://github.com/flashinfer-ai/flashinfer/pull/10662) | 10 Dec 2026 | correctness, same family as O5 |

KernelSeek deserves a sentence of its own, because the field history lists it as "1.16x over FA3". The 1.16x is a
geometric mean over 182 H200 scenarios against vLLM's FA3 build, and the gains sit in ragged prefill, paged and
speculative decode, masking variants and small shapes, partly from dispatch overhead. On the paper's own dense
"claim" set it is at parity, and at head dimension 128 dense prefill its README reports it slower than FA3:
0.928x at 4,096, 0.946x at 8,192 and 0.958x at 16,384. Its mechanisms (a TMA and mbarrier ring, `setmaxnreg`,
persistent ping-pong) are FA3's own, so there was nothing to bring to the scored cells.

Ideas 1 to 6 were selected as the ones the ledger had not settled. Only 1 to 4 had any chance of a speed gain, and
the honest expectation for all six was between a small loss and +0.3%.

## 2. The climb

Setup: `swarm/limits.json` set to `{"cap_usd": 130, "per_agent_evals": 30, "per_agent_profiles": 10, "round":
"o1"}` (the r7 values are kept in `swarm/limits_r7_backup.json`). Trees are in `swarm/o1/O1/`, gzipped
disassembly in `swarm/o1/O1/sass/`, the running notes in `swarm/o1/O1/RESEARCH_CHECKPOINT.md`. Every note in the
ledger starts with `[outer:<idea id>]`. Scores are against c06_relay; "total" is c06_relay's x1.0288 times the
score.

| time | idea | tree, key | mode | score | total | what the cells say |
|---|---|---|---|---:|---:|---|
| 18:25 | O1 16 MB | t1, 6af120c361f7 | smoke | x0.9897 | x1.0182 | c2048 -1.8% |
| 18:26 | O1 16 MB | t1, 6af120c361f7 | full | x0.9984 | x1.0271 | c2048 -2.4%, c4096 -0.4%, c16384 +1.35% (s.e. 1.2%) |
| 18:28 | O1 64 MB | t2, d2a42e9d528b | full | x0.9968 | x1.0255 | c4096 -3.2% |
| 18:29 | O1 16 MB, seed 11 | t1, 6af120c361f7 | full | x0.9963 | x1.0250 | c2048 -2.3%; c16384 now -0.3% |
| 18:31 | O2 | t3, d7549fa2c58d | smoke | x0.9926 | x1.0211 | c2048 -1.4% |
| 18:32 | O2 | t3, d7549fa2c58d | full | x0.9869 | x1.0153 | causal -2.0%, -2.4%, -5.6%; non-causal unchanged |
| 18:35 | O2, `!= 1` form | t4, e6e89e675134 | smoke | x0.9931 | x1.0217 | c2048 -1.2% |
| 18:39 | O2, arrive moved into the kernel | t5, 11eaf935ffe2 | smoke | x0.9951 | x1.0237 | c2048 -1.1% |
| 18:45 | O3 | t6, 001e60ed2179 | smoke | invalid | | nc1024 -5.3%; LSE off by 3.6e-3 on 6 stress inputs |
| 18:47 | O3, LSE fixed | t7, 7b491268a07c | smoke | invalid | | nc1024 -5.4%, c2048 -1.6%; max error 1.8x FA3's on one random block |

Nothing reached the confirmation stage, so `lab.py confirm` was never called and nothing needed an audit for
promotion. Each diff was still read before racing: all three are honest kernel changes (no caching, no shape
branches, BF16 operands throughout). Their types would have been K for O1 (a constant FA3 already has) and P for O2
and O3 (published in the pull requests named above).

**O1, the L2 section budget.** FA3's causal scheduler hands out tiles longest first, but only within a group of
heads whose K and V fit a 32 MB budget, so that the K and V in flight stay in the 50 MB L2. The pull request found
16 MB best for FA4's Hopper scheduler. Here 16 MB splits the 32 heads of c2048 into two groups, which pushes long
tiles of the second group to the end of the call, and c2048 lost 2.3 to 2.4% in both races. The other direction
failed too: 64 MB puts all 64 MB of c4096's K and V in flight at once and c4096 lost 3.2%. The +1.35% at c16384 in
the first race did not repeat (-0.3% in the second). FA3's 32 MB is already the best value on both sides for this
kernel; the pull request's measurement does not carry over from FA4 to FA3.

**O2, the barrier priming.** The change does not alter which warp group runs when, and the non-causal cells did
not move. The causal cells lost 2 to 5.6% because ptxas scheduled the causal kernel's steady loop differently: the
same 469 instructions, with 193 of them in a different order (`tools/loopcmp.py --rot`) and the wait for the P*V
GEMM one slot later. Two more forms, one with the condition written as `!= 1` and one with the arrive moved out of
`mma_init()` into the kernel, gave the identical reordering and the same smoke loss. So the PTX-rule fix is not free
on c06_relay. Any edit to the causal kernel's start-up seems to move that loop, which is the round 4 and 5 lesson
again.

**O3, conditional rescale with a rounded-P normalizer.** In round 1 the plain FA4 conditional rescale failed four
accuracy checks, because a stale row maximum means the largest P in a row is no longer exactly 1 in BF16. FA4
merged a fix on 4 December: normalize with the sum of the rounded P that the GEMM reads. The port keeps the row
maximum as a reference until some row of the warp grows by more than 2^8, skips the O rescale in between, and adds
the rounding error of each tile's largest P to a separate sum. The first build added that correction to the row sum
itself, which put the log-sum-exp off by 3.6e-3 (FA3: 1.5e-5); the second kept it apart and fixed the LSE. Neither
was fast: nc1024 lost 5.3 to 5.4% and c2048 1.6 to 2.8%. The warp-uniform branch that skips the O-rescale multiplies splits
the softmax into separate basic blocks, and the schedule ptxas builds around the tied rescale of c05 does not
survive that. The second build also still exceeded the maximum-error bound once on random inputs (1.8x FA3's),
most likely because only the largest P of each tile is corrected. A full race would have been invalid, so none was run.

O4 to O6 were not tried, as the stop rule requires. O5 and O6 are correctness fixes with no expected gain, and O4
was expected to lose: on the H100 the exp2 unit is busy about 44% of the time and is not the limit, while each
emulated exp2 costs about eight issue slots.

## 3. Final numbers

Nothing was promoted, so `lab.py final` was not run again; the control is still c06_relay (1f90e552bb49). Its direct
races against FA3 3.0.1, from 20 November 12:40 IST (`ledger/coord_only/final_20nov.json`), still describe it:

| race | vs FA3 3.0.1 |
|---|---:|
| scored cells, repeat regime, three races | x1.0336, x1.0330, x1.0319 |
| scored cells, cold L2 | x1.0355 |
| scored cells, fresh inputs | x1.0310 |
| old held-out set | x1.0371 |
| fresh held-out set (two races, then cold) | x1.0321, x1.0341, x1.0307 |

## 4. Spend

The ten evaluations of round o1 cost an estimated $0.76 (`ledger/spend.tsv`), which takes the lab's total from
$57.47 to $58.24 of the $130 cap. Wall time for the climb was 18:22 to 18:48 IST, with a pause at about 18:40 when
the Mac's free disk fell under the lab's 1.5 GB build gate. Swap had grown to 7 GB. Updater downloads (Claude and
Antigravity ShipIt caches) and Chrome's HTTP cache were cleared to get back above the gate; nothing in the project,
in other labs or in `~/Downloads` was touched.

## 5. Did outside ideas break the plateau?

No. The inner loop's last three rounds (r5, r6, r7) produced no promotion. Its best near miss was A1r7's
non-causal hand-over, which failed the rule at a mean of x1.0016. The outer loop's best attempt was x0.9984, a
loss. The inner loop was also not short of outside knowledge: its promoted steps already include ports of FA4's
self-resetting scheduler counter (c01), FA4's O-in-Q-buffer staging (c04) and Stream-K (c06). In October to
December the outside world published little that is both new and aimed at dense BF16 forward attention on Hopper,
because the field's attention has moved to Blackwell, FP8 and FP4, decode and sparse attention. What was published
for Hopper is mostly FA4 catching up with FA3, or fixes that cost speed here.

Two lessons carry over. First, a measurement on a related kernel did not transfer: the 16 MB budget that helped
FA4 hurt FA3, because the two schedulers interact differently with L2 and with the end of the call. Second, the
plateau is held in place by the compiler as much as by ideas. Two of the three ports lost through ptxas reordering
the steady loops of c06_relay, not through what they computed. That is the same wall rounds 4 to 7 hit, and it
suggests the next useful step is control over the loop schedule (or a different compiler path) rather than more
ideas.

Files: `scout/IDEAS.jsonl`, `swarm/o1/O1/` (trees t1 to t7, SASS, checkpoint), ledger round `o1`, and
`l24-rebuild/research/demo_series/fa3_outer.json`.

# The outer loop, round two: a new compiler for the same source, 14 December 2026

Round o1 ended with a pointed conclusion: two of its three ports lost not through what they computed but through
ptxas rescheduling c06_relay's steady loops, and the next useful step would be control over the loop schedule, or a
different compiler path, rather than more ideas. Round o2 took that literally. The judge's image compiles every
candidate with nvcc and ptxas 13.0, from an image published in August 2025. Since then NVIDIA has shipped five minor
releases of the toolkit, each with a new ptxas. Rebuilding the same pinned sources with the newest one is a
legitimate outer-loop acquisition: the world shipped a new compiler, and the lab had never raced it.

The result is a clean split. Stock FlashAttention-3 gets a real, free gain from the new compiler (x1.0035). Our
tuned control gets nothing (x0.9982): six promoted steps calibrated its loops to the old ptxas, and the new one
does not transfer. The two 10 December losers stay lost, for a reason the disassembly now states precisely, and the
near miss from round 7 lands on the same near miss to the fourth decimal. Nothing was promoted. The plateau held,
and it is now better explained.

## 1. The scout, 10 to 14 December

Six cards were added to `scout/IDEAS.jsonl`, each verified against its source on 14 December. One was raced.

| rank | idea | source | date | verdict |
|---:|---|---|---|---|
| 1 | o2-T1: rebuild the same sources with CUDA 13.5.1 (nvcc/ptxas 13.5.79) | [Docker Hub nvidia/cuda](https://hub.docker.com/r/nvidia/cuda/tags?name=devel-ubuntu24.04), [release notes](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html) | image pushed 9 Dec 2026 | raced, see below |
| 2 | o2-S1: published ptxas schedule control | [NVIDIA forum 197973](https://forums.developer.nvidia.com/t/ptx-instructions-are-reordered/197973) | 14 Dec 2026 | none exists: only reverse-engineered internals of 13.0.88 (nvopen-tools, site now 404), no documented interface |
| 3 | o2-R1: flash-attention rescan 20 Nov to 14 Dec | [commit 21f9ed08f](https://github.com/Dao-AILab/flash-attention/commit/21f9ed08f) | 12 Dec 2026 | nothing to port: `hopper/` untouched since 18 Nov; PR #2989 (o1's O1 card) merged into FA4's SM90 path, confirming it is FA4-specific |
| 4 | o2-R2: race FA4's CuTe Hopper forward wholesale | [flash_attn/cute](https://github.com/Dao-AILab/flash-attention/tree/main/flash_attn/cute) | 13 Dec 2026 | protocol-incompatible: the worker loads `flash_attn_3/_C.abi3.so`; the cute path is a CuTe-DSL JIT package whose pins the frozen judge image lacks. Skipped for that reason, not on the merits |
| 5 | o2-P1: papers, 20 Nov to 14 Dec | arXiv, web | 14 Dec 2026 | nothing on dense BF16 d128 Hopper forward; the field is on Blackwell, decode and sparsity |
| 6 | o2-X1: a raced X-post candidate | x.com search | 14 Dec 2026 | none found that is real, concrete and applicable; recorded as not found |

The timeline behind card 1, from the official Docker Hub tags: 13.1.0 (13 Dec 2025), 13.2.1 (20 Apr 2026), 13.3.1
(28 Jul 2026), 13.4.3 (17 Oct 2026), 13.5.1 (9 Dec 2026, nvcc V13.5.79, PTX ISA 9.5). The judge builds with
13.0.0. FlashAttention's own `hopper/setup.py` is precedent that the ptxas version is a performance choice: for
CUDA 12 builds it downloads ptxas 12.8 with the comment "ptxas 12.8 gives the best perf currently", and on CUDA 13
systems it uses whatever the system ships.

## 2. How a new compiler raced under a frozen judge

Nothing in the judge was touched. The frozen `judge()` races two builds by key: it loads
`/vol/builds/<key>/_C.abi3.so` and knows nothing else about how that file was made. The build recipe is therefore
part of the candidate, not of the protocol. A parallel Modal app (`tools/tc_build.py`, app `fa-rsi-tc`, same
volume) is a verbatim copy of the judge's own build function with exactly two differences: the base image is
`nvidia/cuda:13.5.1-devel-ubuntu24.04` instead of `13.0.0-devel-ubuntu24.04`, and the meta records the nvcc and
ptxas versions. The pip pins, the FA3 clone at commit bb25ba3, its cutlass submodule, FA3's own `setup.py` with the
same feature switches, CC and CXX: all identical. On CUDA 13 systems `setup.py` takes the system toolchain, so the
image swap is the whole toolchain swap. `tools/o2.py` then drives races of pre-built keys through `lab.py`'s own
`spec_for`, `do_judge` and `record`, so cells, seeds layout, stress checks, X Y Y X blocks and the ledger are the
lab's own. Toolchain keys are prefixed `tc51_` and cannot collide with the 12-hex keys.

## 3. The races

Both toolchain builds were submitted at about 17:10 IST and completed on Modal (stock 88.1 s, c06_relay 100.3 s)
while this Mac lost its network from about 17:15 to 20:25; their cost was added to `spend.tsv` by hand when the
volume was checked at 20:27. One race was fired before the t8 build had landed and was recorded INVALID
(FileNotFoundError, no GPU time); it stays in the ledger and was rerun. Scores above 1 mean the candidate arm is
faster. Per-cell noise is the lab's usual: about 0.1% at N = 4,096 and 8,192, up to 0.7% s.e. at the N = 16,384
cells in these runs.

| time | race (control vs candidate) | score | what the cells say |
|---|---|---:|---|
| 20:29 | stock 13.0 vs stock 13.5.79 | x1.0035 (s.e. 0.11%) | all five non-causal cells faster (nc2048 +1.0%, nc16384 +1.1%); causal flat to -0.45%; 36/36 checks |
| 20:29 | c06_relay 13.0 vs c06_relay 13.5.79 | x0.9982 (s.e. 0.12%) | nc4096 -0.74%, nc8192 -0.58%; causal flat; 36/36 checks |
| 20:30 | c06 13.0 vs t8 13.5.79 | INVALID | fired before the build landed; rerun below |
| 20:31 | stock 13.5.79 vs c06 13.5.79 | x1.0264 (s.e. 0.10%) | the honest same-compiler quote, race 1 |
| 20:32 | c06 13.0 vs t8 13.5.79 (rerun) | x1.0017 (s.e. 0.14%) | nc1024 +2.7%, nc2048 +1.2%, nc8192 -0.5%, nc16384 -2.1% (s.e. 0.7%); same near miss as 20 Nov (mean x1.0016) |
| 20:34 | stock 13.5.79 vs c06 13.5.79 | x1.0246 (s.e. 0.13%) | quote race 2 |
| 20:34 | stock 13.5.79 vs c06 13.5.79 | x1.0237 (s.e. 0.11%) | quote race 3 |
| 20:35 | same, held-out set | x1.0299 (s.e. 0.12%) | 13 unseen shapes, candidate faster |

**The toolchain on stock FA3.** Rebuilding unchanged FlashAttention-3 with ptxas 13.5.79 is worth +0.35% on the
scored geomean, with every non-causal cell faster and the causal cells flat to slightly slower. All 36 correctness
checks pass, so a December 2026 recompile is a real, free, judge-approved gain for stock FA3 on this judge. That is
the toolchain card's own step ratio on stock: x1.0035.

**The toolchain on c06_relay.** The same recompile costs our control 0.18%. The disassembly says why the two
numbers differ: ptxas 13.5 leaves c06's three main steady loops almost exactly as 13.0 scheduled them (causal
loop: 1 of 469 instructions in a different order; non-causal: 8 of 593; cluster: 8 of 589) but rewrites the tail
relay kernel's loop wholesale (344 of 591 positions). The loops that six rounds of hill climbing tuned against
ptxas 13.0 stay pinned, so none of the stock path's non-causal gains appear, and the rescheduled relay plus small
out-of-loop changes cost a fraction of a percent at nc4096 and nc8192. A hill-climbed kernel overfits its compiler;
the measured size of that overfit here is the 0.5% gap between x1.0035 and x0.9982.

**Does the new ptxas un-stick the schedule?** No, and the test is direct. The O2 barrier-priming port lost round o1
because any edit to the causal kernel's start-up made ptxas 13.0 reorder the causal steady loop, 193 of its 469
instructions. The same tree rebuilt with 13.5.79 shows the identical 193-of-469 reorder against the 13.5-built
control (`tools/loopcmp.py`, `swarm/o2/SASS_*.txt.gz`). The sensitivity is inherited, not fixed, so the O1 and O2
loser races were skipped: the condition for retrying them failed, and O1's loss was scheduler semantics rather than
instruction order in the first place (its merge into FA4's SM90 path on 12 December confirms whose scheduler that
measurement belongs to). Both rebuilt trees sit on the volume (`tc51_6af120c3`, `tc51_d7549fa2`) if anyone wants
the races anyway. The A1r7 near miss did get its retry, because its hand-over kernel is new non-causal code and
13.5 moved non-causal performance: rebuilt with 13.5.79 it races x1.0017 against the control, against x1.0016 on
20 November. Its gains still live only at nc1024 and nc2048, so it still cannot meet the rule of three races at
or above x1.001 with a mean at or above x1.003. It was not sent to confirmation.

## 4. Final numbers, two comparisons kept separate

Nothing was promoted, so the control is still c06_relay (1f90e552bb49) and the product of confirmed steps is still
x1.0288. The 20 November final (x1.0336, x1.0330, x1.0319 scored; x1.0321, x1.0341 fresh held-out) remains the
direct quote against stock FA3 on the judge's own compiler.

The new, separate number this round adds is the same-compiler quote, with both arms rebuilt with ptxas 13.5.79:

| comparison | result |
|---|---:|
| same source, new vs old ptxas: stock FA3 | x1.0035 |
| same source, new vs old ptxas: c06_relay | x0.9982 |
| c06_relay vs stock FA3, both on 13.5.79, three races | x1.0264, x1.0246, x1.0237 (geomean x1.0249) |
| same, held-out set | x1.0299 |

Read together: on the newest compiler the world can ship, the lab's six steps are worth about x1.025 on the scored
cells and x1.030 held out, against about x1.033 on the pinned compiler. Roughly half a percent of the edge was the
old compiler's, not ours, and an honest lecture should say so.

## 5. Spend

Round o2 cost $0.80: five CPU builds (the two orphaned build costs were re-added by hand after the network outage),
one volume check, seven valid GPU races, one invalid race, and two disassemblies. The lab total is $59.04 of the
$98.24 cap set for this round ($58.24 at the start plus the $40 budget). Wall time 16:55 to 21:05 IST, of which
about 3 hours 10 minutes was a DNS outage on this Mac while the builds completed on Modal; disk stayed above 13 GB
free throughout.

## 6. Did a different compiler path break the plateau?

No, and the failure is more informative than the o1 one. The o1 conclusion left open the hope that the plateau was
partly an artifact of one ptxas, so that a newer scheduler might free the stuck ports or find the loops a better
order on its own. Both halves are now measured. The newer scheduler does find real speed in stock FA3's kernels,
which says the compiler path is a genuine outer-loop acquisition and the judge's checks accept its output. And it
changes almost nothing in c06_relay's steady loops while reacting to the old poison edits with the identical
reorder, which says the plateau is structural: those loops are pinned by dependences and barriers, FA3 shipped them
near that compiler family's fixed point, and our six steps moved the kernel to a nearby fixed point of the old
ptxas that the new one slightly disagrees with. Schedule control through a published interface does not exist
(card 2), so the honest options left are the ones o1 named minus one: new mechanisms that tolerate reordering, or
hardware the scheduler treats differently. For the lecture, round o2 contributes the cleanest number pair of the
study: recompiling the world's kernel with sixteen months of compiler progress is worth +0.35%, and six rounds of
judged hill climbing are worth +2.5 to +3.0% on top of whichever compiler you hold fixed.

Files: `scout/IDEAS.jsonl` (cards o2-T1 to o2-X1), `tools/tc_build.py`, `tools/o2.py`, `swarm/o2/` (checkpoint,
SASS, volume check), ledger round `o2` (notes tagged `[outer:o2-T1]`), and
`l24-rebuild/research/demo_series/fa3_outer_dec14.json`.

# The outer loop, round three: retuning the climbed kernel for the new compiler, 14 December 2026, evening

Round o2 left one move open. It measured the control overfit to ptxas 13.0 (the same source rebuilt with 13.5.79
races x0.9982) while stock FA3 gains from the new compiler (x1.0035). If the overfit lives in the lab's own knob
settings, re-tuning them under the new compiler should recover it: the acquisition is the toolchain, the retune is
the adaptation, the same pattern as c04's port plus retune. Round o3 tested that. One card, `o3-tc-retune` in
`scout/IDEAS.jsonl`, five one-knob variants of c06_relay, every one built with ptxas 13.5.79 by the o2 plumbing and
raced by the frozen judge against the frozen control at its 13.0 build (1f90e552bb49), promotion rule unchanged.
The knobs are the ones rounds 2 to 4 tuned against 13.0: c03's cluster thresholds, c05's never-cluster choice for
the tied-rescale family, the causal scheduler's 32 MB L2 section budget, and c06's relay threshold of 12 net steps.

| variant (one knob each) | mode | score | what the cells say |
|---|---|---:|---|
| v1: cluster kernel allowed again (c03 rule decides) | full | x0.9892 (s.e. 0.10%) | nc4096 -1.8%, nc8192 -2.9%, nc16384 -4.2%; causal unchanged |
| v2: causal L2 section budget 32 to 40 MB | smoke | x1.0052 (s.e. 0.05%) | c2048 +0.9%; sent to full |
| v2: the same, full | full | x0.9984 (s.e. 0.17%) | c2048 +0.0% (s.e. 0.6%); the smoke reading did not hold |
| v3: causal L2 section budget 32 to 24 MB | smoke | x0.9920 (s.e. 0.15%) | c2048 -1.5%, the o1 16 MB family again |
| v4: relay threshold 12 to 18 net steps | full | x0.9978 (s.e. 0.17%) | nc4096 -1.0%, nc8192 -1.1% |
| v5: relay off | full | x0.9920 (s.e. 0.12%) | nc8192 -2.0%, nc16384 -3.6% |

Ledger note: these rows carry the tag `[outer:o3-tc-retune]` in round `o2` of `ledger/evals.jsonl`; the round field
was not bumped between the two same-evening rounds.

Three of the five answers close their whole axis, not just the value tried. The cluster kernel (v1) loses at every
scored non-causal length under 13.5, including N = 16,384 where the c03 measurements had it winning on 13.0 before
c05 retired it, so no threshold rescues it and stock FA3's non-causal 13.5 gains cannot be reached by switching
kernels: they live inside kernels this control no longer uses in that regime, or in interactions the tied-rescale
kernel does not share. The relay (v4, v5) is still strongly positive on 13.5 even though 13.5 rewrote its loop
(turning it off costs 3.6% at nc16384), and both neighbouring threshold values lose, so 12 stays the local optimum
and the relay reschedule is not the source of the nc4096 and nc8192 regression. The L2 budget (v2, v3) was already
known to be a sharp optimum at 32 MB on 13.0; on 13.5 the 24 MB side loses the same way 16 MB did, and the 40 MB
side is arithmetically a no-op at the scored shapes (the head sections come out identical, the constant is host
side), which makes its full race a free replication of o2's baseline: x0.9984 against x0.9982 for two semantically
identical trees, two independent containers. The one positive reading of the round, v2's smoke, is also the round's
best cautionary tale: +0.9% at c2048 with a within-run standard error of 0.07% evaporated to +0.0% with a 0.6%
spread in the ten-block race, which is why the lab races smokes before trusting them and fulls before confirming
anything.

The tie position of c05 was not re-raced: it is a code variant rather than a constant, its kernel's steady loop is
schedule-identical under 13.5 (8 of 593 opcode positions), and the 13.0 measurement of the neighbouring variants
(middle best by 1.7 to 1.9 percent) therefore still applies. A1r7-t8 on top of a winning retune was planned and had
no winner to stand on.

So the retune does not recover the 0.18%. Every knob the lab tuned against ptxas 13.0 is still at or above its
13.5-best value, which means the control's settings are not stale: the overfit sits in the compiled interaction
between the kernel's code and the compiler, exactly where the o2 disassembly put it (unchanged steady loops, a
rewritten relay loop, small out-of-loop shifts). Round o3 cost $0.55 (five builds, four full races, two smokes),
taking the two-round total to $1.35 of the $40 allowance and the lab to $59.59. Nothing met the promotion rule;
the control, its x1.0288 product and the o2 final numbers stand unchanged. The honest sentence for the lecture is
one sentence longer than o2's: the world's new compiler gives stock FA3 +0.35% for free and the climbed kernel
nothing, and the climbed kernel's own knobs, re-swept under the new compiler, confirm its settings were never the
stale part.

Files: `swarm/o3/` (variant trees v1 to v5, build and race logs), ledger notes tagged `[outer:o3-tc-retune]`, card
`o3-tc-retune` in `scout/IDEAS.jsonl`, and the updated `l24-rebuild/research/demo_series/fa3_outer_dec14.json`.

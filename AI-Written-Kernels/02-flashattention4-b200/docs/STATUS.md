# fa4-rsi-lab: STATUS (keep current; read this first to resume)

**DONE 14 Dec 2026 ~21:00 IST (outer rounds o10-o12, ended on the rule).** Control is now c05_nc_clc_emu11,
product of steps x1.0549. Final direct vs stock b37: x1.0602, x1.0540, x1.0546 (geomean x1.0562); held-out
x1.0648 (x1.0633, x1.0663); fresh held-out x1.0796 (x1.0750, x1.0842). 14 new cards, 8 candidates raced, 1
promoted (o10); o11: three consecutive losses; o12: the three remaining verified cards each closed as
not-raceable for a checked reason. Day spend: $5.10 estimated ($3.95 billed at 20:47). Details in the dated
section below; outputs: scout/IDEAS.jsonl, l24-rebuild/research/demo_series/fa4_outer_dec14.json.

**DONE 10 Dec 2026 19:20 IST.** Final kernel c04_causal_knobs vs stock FA4 b37, direct: scored x1.0515
(races x1.0486, x1.0575, x1.0486), held-out x1.0523, fresh held-out x1.0657. Product of steps x1.0471.
Phase 1: 38 attempts, 1 promotion. Phase 2: 38 attempts, 3 promotions (x1.0293 of the product). Spend: billed
$28.96 (estimate $32.60). Both phases stopped by the 3-rounds-without-promotion rule. Outputs: ARCHITECTURE.md,
l24-rebuild/research/demo_series/fa4.json. REPORT.md: the subagent harness refused to write it; the draft text
was handed back to the coordinator. Candidate trees archived in cands_archive/*.tgz.


Goal: an AI loop that tries to beat FlashAttention-4 4.0.0b37 (forward, BF16, d=128) on one Modal B200, for Raj's
last Kernel lecture (Mon 14 Dec 2026, 7 AM IST). Hard stop: Sun 13 Dec 2026, 14:00 IST. Budget: $220 total
(phase 1 inner loop at most ~$120). Outputs: l24-rebuild/research/demo_series/fa4.json, REPORT.md, ARCHITECTURE.md.

## How to resume
- All commands from this folder: `python3 lab.py status`, `python3 lab.py eval|sweep|confirm|profile ...`
  (see lab.py docstring). Make a candidate: `python3 tools/mk.py cands/rN/<name> <file.py> '<old>' '<new>'`.
- Judge app `fa4-rsi` is deployed (judge/fa4_app.py, judge/worker.py; judge version f1). Do not redeploy while
  races are running.
- limits.json holds the current loop (inner/outer) and round; spend notes in ledger/spend.tsv start with the loop.

## Fixed facts
- Control c00 = stock flash_attn/cute from flash-attn-4 4.0.0b37 (control/c00_fa4, key 352454229f9b).
- A/A (stock vs stock, full mode): x1.0002, x0.9999, x0.9996. Per-cell noise ~0.1%; c2048 and nc1024 up to ~0.5-1%.
- A full race costs ~60-100 s of B200 (~$0.20-0.25). JIT compile ~3-11 s per arm, cached per source fingerprint
  on the volume.
- Stock profile nc4096: 148 CTAs (74 2-CTA clusters), tensor pipe 78.6% of active cycles but 65.4% of elapsed:
  wave tail (256 cluster tiles over 74 clusters = 3.46 waves).
- q_stage=1 diagnostic (smoke): non-causal x0.817 at nc2048, causal x0.779 at c4096: one Q tile per CTA is far
  slower per tile, so it does not fix the wave tail.

## Control history
- c01_emu_spread (knob, inner): non-causal ex2_emu 10/start1 -> 12/start0. Races x1.0177, x1.0178, x1.0165,
  held-out x1.0185. Product x1.0173.
- c02_causal_clc (port of FA4 PR #3062, outer o1): causal on CLC with L2-swizzled LPT order + late claim by the
  load warp (global-LPT rule left out; it lost at c2048). Races x1.0201, x1.0214, x1.0218, held-out x1.0157.
  Product x1.0388. Patch: tools/patch_clc.py.
- c04_causal_knobs (knob prompted by FLAMIA arXiv 2611.03344, outer o6): causal exp2 emulation every 14th pair +
  LPT head groups for 100 MB L2. Races x1.0032, x1.0047, x1.0031, held-out x1.0062. Product x1.0471.
- c03_stats_drain_wg (ports #3017 + #2909 opt. 3 + #3216, outer o3): same-stage stats release (causal),
  non-causal persistent epilogue skips the last tile's drain, one setmaxnreg per warpgroup. Races x1.0041,
  x1.0038, x1.0049, held-out x1.0049. Product x1.0432. Patches: tools/patch_drain.py, tools/patch_wg.py.

## Log
- 10 Dec 17:45 started; 17:51 judge works; 18:05 c01 promoted (round r1).
- r2, r3, r4: no promotion -> phase 1 (inner) ended by rule at ~18:17. Phase 1 billed ~$13.
- Phase 2 (outer). o1: #3062 port promoted (c02). o2: #3017 alone missed (x1.0030/1.0020/1.0008); #3017 + #2909
  opt. 3 missed (x1.0026 in one confirm race); #2909 opt. 4 tile pairing lost (c2048 x0.907). o3: #3016 (192/64
  regs) lost ~-2.3% with our emu setting; #3216 combination promoted (c03).
- Scout notes: arXiv export API returned HTTP 429 (rate limit) on 10 Dec; blog searches (Tri Dao, Together,
  NVIDIA) found nothing dated Oct-Dec 2026 beyond the FA4 paper. Ideas in scout/IDEAS.jsonl.
- o4 (L2 under CLC, causal emu retune: 14/1 confirm missed), o5 (emu neighbours): no promotion. o6: c04 promoted.
  o7 (causal regs; late-claim ablation x0.9651), o8 (non-causal emu neighbours), o9 (non-causal on CLC past 2
  tiles/cluster: confirms x1.0028/1.0027/1.0026, missed floor): no promotion -> phase 2 ended by rule.
- 19:16 final race (python3 lab.py final; fresh held-out set ledger/coord_only/fresh_heldout_cells.json).
- Swap read 5.7 GB at 18:37 with 36% memory free (stale swap); local work kept to light Modal client calls.

## 14 Dec 2026: outer-loop rounds o10-o11 (the world's last 4 days, plus what the 10 Dec scout missed)

Goal: more judge-approved promotions from outer-sourced ideas, same frozen judge (f1) and promotion rule. Budget
for the day: at most $45 new estimated spend over the 10 Dec baseline of $32.60. A ~3 h network/DNS outage ate the
17:30-20:30 window; all races ran 20:34-21:0x IST.

Scout (all sources fetched and verified; 11 new cards in scout/IDEAS.jsonl tagged round o10/o11):
- Upstream ships weekly betas: b38..b43 exist, 4.0.0b43 released 9 Dec (after our b37 pin). For our cells b43
  carries #3062 + #3017 (already ported on 10 Dec), DSL-deprecation renames, typed configs, and a new
  SM100_BF16_TUNING row (non-causal 2CTA d128 softmax regs 184/80 -> 192/64; the split our o3 port measured as a
  x0.977 loss). #3216 and #2909 are still open upstream, so our c03 ports remain ahead of any release.
- Merged in the 10-14 Dec window: #2989 (12 Dec, LPT L2 sections sized for a 16 MB K/V budget, H100-measured,
  SM100 default untouched), #3359 (12 Dec, host-side forward launch path - invisible to our device-event timing
  behind the 2 ms spin, by design), #3358/#3360/#3344/#3206/#3200 (windowed/SM90/block-sparse/backward - n/a).
- nvidia-cutlass-dsl 4.9.0 on PyPI (2 Dec; we pin 4.8.1). Staged on the volume (/vol/dsl490, 671 MB, via the
  deployed sh function - no judge change) and prepended per-arm from the candidate tree's cute/__init__.py.
- arXiv scout (agent, listings not the rate-limited export API): Joule-is-FLOP 2611.32440 (die-aware L2 +
  serpentine waves; both reasoned out - see card), 2610.02229 (fixed-shift softmax, +13% dense over FA4 in
  Triton - deep numerical change, deferred), 2611.24437 (SASS warp-priority field - needs post-compile SASS
  patching, not expressible as a candidate tree). X: one real concrete find, SarvamAI 2 Dec (MXFP8 causal-leak
  fix) - precision change, n/a; tri_dao timeline unreachable (x.com 402, nitter dead, fxtwitter timelines 500).

o10 races (full mode, vs c04, all 36/36 checks passed):
- b43_wholesale (upstream's latest beta as one candidate): x0.9937 LOSS. The authors' 9 Dec release is 0.6%
  behind our loop's kernel on these cells; causal cells -1.2..-1.4%. Everything in b43 that helps our cells was
  already ported on 10 Dec, and its new 192/64 non-causal split hurts here (consistent with o3).
- k_l2_16mb (#2989's literal H100 value on B200): x0.9972 LOSS (c16384 x0.9794), exactly the too-small-sections
  failure the decode analysis predicted. Our 100 MB (c04) stands.
- c04_dsl490 (same source, compiled by DSL 4.9.0): x0.9899 LOSS overall but split: non-causal FASTER (nc4096
  x1.0059, nc8192 x1.0049, nc16384 x1.0025), causal-CLC much slower (c2048 x0.9457). One worker process imports
  one cutlass, so a per-path DSL mix is not expressible without judge changes. Staying on 4.8.1.
- gt2_emu13 / gt2_emu11 (o9's near-miss x1.0027 gate - non-causal bf16 d128 joins CLC past 2 cluster tiles per
  cluster - combined with FLAMIA's per-path-per-schedule emu retune, nc freq 12->13 / 12->11): x1.0032 / x1.0074.
- PROMOTED c05_nc_clc_emu11: confirms x1.0070, x1.0078, x1.0078, held-out x1.0109. Step x1.0075, product x1.0549.
  Mechanism verified: nc4096/8192/16384 (and 8 of 12 held-out nc shapes) cross the >2-tiles gate onto CLC;
  nc1024/2048 stay static and stay flat. Under the static schedule emu 12 was optimal (o8); under CLC the
  optimum moved to 11 - FLAMIA's retune-per-schedule claim, measured.

o11 races (vs the new c05, all 36/36 checks): emu neighbours both lost (10/0 x0.9955, 12/1 x0.9864 - 11/0 is a
real local optimum under CLC), and causal emu 14->10 (prompted by b43's FP8 "MUFU/ex2-bound, freq 8" note) lost
x0.9853 (c4096 x0.9554) - BF16 causal does not behave like FP8 causal. No promotion in o11: three consecutive
losing races.

o12 (bounded close-out round, ~20:47-20:55): chased the three verified-but-unraced cards, chained on c05. All
three closed without a raceable candidate, each for a checked reason, so the run ends on the rule (o11's three
consecutive losses + no raceable verified cards left), not on the clock:
- #3359: read the full patch. Host-side only - detach() skipped only when requires_grad is false (judge inputs
  are built under no_grad, so the device stream is bit-identical), and the compile-bucket dedup touches
  varlen/split keys our cells never hit. The frozen protocol is blind to it by design; racing it would measure
  judge noise, not the change.
- arXiv 2611.24437 (SASS warp priority / barrier exemption): grepped the pinned DSL 4.8.1 in the image - no
  warp-priority or barrier-exemption op exists (only launch_cfg_priority, applypriority_async_bulk* for L2
  eviction, nanosleep). The field is a SASS control encoding owned by ptxas (the paper's own tool is a
  post-compile binary patcher), so it is not expressible as a candidate tree without judge edits. Skipped.
- Causal emu retune under c05: profiled c05 c4096 (ncu full set, $0.14) against the 10 Dec c04 c4096 profile.
  Same kernel, same balance: tensor 74.6 vs 74.8%, XU 65.9 vs 66.1%, FMA 29.0 vs 29.1%, identical
  regs/grid/inst-count/stalls (all within +/-0.3%). The coordinator's precondition - "only if the balance
  moved" - is disproved, so no blind retune was raced; freq 14 is already bracketed by o5 (13/15 noise) and
  o11 (10 lost x0.9853).

Final (20:43-20:46, python3 lab.py final, c05 vs stock b37 directly, all 7 races VALID):
- scored: x1.0602, x1.0540, x1.0546 (geomean x1.0562; was x1.0515 on 10 Dec)
- held-out: x1.0633, x1.0663 (geomean x1.0648; was x1.0523)
- fresh held-out: x1.0750, x1.0842 (geomean x1.0796; was x1.0657)
- biggest cells: c4096 x1.1169, c2048 x1.0981, f_c1024_b8h32 x1.2465, h_c4096_mixed x1.1378; only nc1024 is flat
  (x0.9995). Verdict row in ledger/coord_only/finals.jsonl.

Wrap-up 14 Dec: spend $5.09 estimated for the day (ledger/spend.tsv; billed $3.95 at 20:47, later rows may lag),
total $37.69 of the $220 cap. Candidate trees archived in cands_archive/o10.tgz and o11.tgz. New helper
tools/sh.py (runs one command in the deployed image's CPU container and logs spend; used to stage /vol/dsl490 -
the judge itself was not touched or redeployed; /vol/dsl490 left in place, 671 MB, for future toolchain arms).
limits.json back to loop done, round o12. The 3 h network outage 17:30-20:30 is why all GPU work sits in a
20:34-20:55 window. Run ended on the rule: o11 had three consecutive losing races and o12 closed the last
verified cards as not-raceable, each for a checked reason.


# Round 4 brief (coordinator, 29 Oct 2026 15:30)

Every researcher reads this first in round 4; `<you>` is your name. It adds to `lab/README.md` and replaces the round-3
briefs. Project root: /Users/rajat/Desktop/Ramco Rise Claude 3/kernel-cohort-site/okc-bf16-proj

## Where we are
Our entry `kernels/r17f_round3.py` scores **x1.4078** on the real judge (job 1031cc591c2841fb, 9/9 tests, 180 s end to
end), which places #294 of 1,308 today. It is `kernels/r17_round3.py` folded by `kernels/fold.py` (every load_inline
module compiled in parallel; same kernels, same times). r17 = r14 + round 3: tile's tl_r3 (one-kernel quack, W
evict-first: qkv_gate m128, pooler m128/m256, o m256), router_r5 (rkq at 33-256 tokens), gemm's gm_r6 (pooler m65-128),
compress's c_r3c (pooler m1-8 on lossless 11-bit weights), skinny's sk_r3d (qkv_gate and pooler m17-32). Built by
`kernels/build_r17.py`. Per-shape judge times and targets: `lab/SCOREBOARD.md` (from the r17f judge run).

The board (1,308 entries): #1 colinlikescode 1.637 alone; #2-#10 1.574-1.593; then a cluster of ~150 entries at
1.50-1.56, above a bulk at 1.1-1.3. Our score with every shape at its **16-bit** target is **x1.536**, the cluster's
level: many entries run every shape near the BF16 read/compute floor, and we do not at 32-256 tokens. Per load (judge
now / 16-bit targets): decode 1 1.643 / 1.663, verify 1 2.004 / 2.074, decode 16 1.437 / 1.508, decode 32 1.262 /
1.382, verify 16 1.178 / 1.318, verify 32 1.107 / 1.385. Round 4 is about the BF16 floor at 16-256 tokens.

## The gaps (judge us now vs the 16-bit target; the 12-bit target in brackets where weights are compressible)
| shape | now | 16-bit target | gap | weight of 1 us |
|---|---|---|---|---|
| qkv_gate m256 (N 2304, K 8192; cuBLAS) | 20.00 | 14.12 (13.73) | +5.9 | +0.18% |
| pooler m256 (N 4096, K 8192; tl_r3) | 28.04 | 22.31 | +5.7 | +0.18% |
| router m256 / m128 / m32 / m16 | 10.21 / 8.44 / 5.84 / 5.11 | 6.44 / 6.19 / 4.04 / 3.72 | +3.8 / +2.3 / +1.8 / +1.4 | |
| pooler m128 (gm_r6) | 22.01 | 19.17 (15.60) | +2.8 (+6.4) | +0.21% |
| qkv_gate m32 (sk_r3d) | 13.61 | 10.89 (9.11) | +2.7 (+4.5) | +0.25% |
| unpooler m256 (N 8192, K 4096; cuBLAS) | 24.20 | 22.31 | +1.9 | +0.18% |
| qkv_gate m128 (tl_r3) | 14.81 | 13.24 (11.26) | +1.6 (+3.6) | +0.21% |
| o m256 (tl_r3) | 9.27 | 8.15 | +1.1 | +0.18% |
| unpooler m128 (cuBLAS) | 20.09 | 19.00 (15.67) | +1.1 (+4.4) | +0.21% |
| qkv_gate m16 | 11.58 | 10.66 (8.75) | +0.9 (+2.8) | +0.29% |
| o m32 / o m16 | 6.98 / 5.84 | 6.36 / 5.66 | +0.6 / +0.2 | |
| pooler m32 / unpooler m32 (12-bit) | 17.66 / 17.69 | 13.83 / 14.39 at 12 bits | +3.8 / +3.3 | +0.25% |
| pooler m16 / unpooler m16 (12-bit) | 15.22 / 15.07 | 13.58 / 13.64 at 12 bits | +1.6 / +1.4 | +0.29% |
1-8 tokens are at 92-93% of their 12-bit targets and are not a round-4 priority.

## Assignments
- **gemm** (hand-written wgmma, 128/256 tokens): pooler m256, qkv_gate m256, unpooler m256, o m256, pooler m128.
  Leads from gemm.md (18:05-18:28): the 128x128 kernel's mainloop floor is ~600 cycles a 64-column k-block against
  512-543 in your microbenchmark of the same loop (bisect the producer's two copies a stage); hand out k-blocks
  dynamically inside each cluster (stream-K-like) so streaming W from DRAM stops spreading the CTAs; the k-split
  epilogue costs ~3,750 cycles at split 2 and 9,962-11,482 at split 4 (DSMEM-bound, ~27 B/cycle).
- **tile** (library-generated kernels, 32-256 tokens): first an exhaustive search of what libraries can reach on every
  shape now on cuBLAS or quack (qkv_gate m256, unpooler m128/m256, o m128, qkv_gate m128/m32, pooler m256): cuBLASLt
  with every algorithm ID and every configuration it exposes (tile, stages, split-k and reduction scheme, CTA swizzle;
  cublasLtMatmulAlgoGetIds / AlgoConfigSetAttribute from a load_inline module), timed as CUDA-graph replays with a cold
  L2, both operand orders (W as A or as B); CUTLASS CuTe-DSL's Hopper persistent GEMMs (stream-K / split-k tile
  schedulers, in the judge's image); then your round-3 Next (a distributed fold for 3 splits). A configuration chosen
  offline is fine; one chosen in prepare() by timing is fine too (prepare is untimed, up to 300 s) if it is robust.
- **skinny** (16-32 tokens): qkv_gate m32 and m16, o m32 and m16, pooler m16 and m32. Leads from skinny.md: the
  escape handling still costs 0.7-1.4 us a 67 MB shape at 32 tokens (warps that finish first gather the remaining
  escape inputs, or fold them into the pair's x swap); x kept on chip paid on qkv_gate m32 because it also fixed the grid
  balance: check qkv_gate m16 and o m16/m32 for the same imbalance.
- **compress** (lossless formats): unpooler m16 and m32 move to you for this round: put them on your 11-bit planes
  (c11fmt.py), where one decode feeds 2-4 token tiles (your 17:50 adoption notes); then pooler m16/m32 on 11 bits if
  that pays; then your qkv_gate m1/m8 Next (the three-batch loop without branches, x in the registers of the lanes
  that need it), lowest priority.
- **measure** (the judge and the protocol): (1) where our harness and the real judge disagree: rkq on router m128
  read 7.58-8.44 us on the judge (four runs) against ~7.9 in ours, gm_r6 on pooler m128 21.73 / 22.01 on the judge
  against 21.2-21.8 in ours, and identical code moved by up to 0.7 us between two judge runs; the judge's setup record
  says `copies: 4` (and 16 for SGLang): find out what the judge does with copies of the state (prepare once and copy?
  rotate copies between calls? where they sit in memory) and make judge.py match it if it does not; (2) a merge test
  that resolves +0.3% reliably (how many listings, copies, containers); (3) once tile's search lands, the score of
  "every shape on the best library kernel found" next to ours, to tell us how much of the cluster's level is library
  configuration.
- **router** sits out round 4: its round-3 leads are exhausted (router.md 18:15); its gaps stay on the board.

## Rules that are new or changed in round 4
- Build on `kernels/r17_round3.py` (the unfolded r17) and time against it in one run, each file listed twice:
  `MODAL_PROFILE=rajatdandekar python3 harness/judge.py lab/<you>/<file> r17_round3 lab/<you>/<file> r17_round3 --only ... --pairs 15`.
  Quote speedup_judge / ours_us_judge. Pass `harness/check_entry.py lab/<you>/<file>` before the claim.
- Your file = r17_round3 verbatim + your section. Save the functions you wrap under your own round-4 prefix
  (`_<you>4_prev_run`, `<YOU>4_PREV_CONFIG`, ...), never a generic name or another researcher's.
- Up to three new load_inline modules a file are fine now (the coordinator folds every module into parallel builds:
  r17f's judge job is 180 s with 13 modules). Names `okc_<you>_<short>_v<N>`, bumped whenever the source changes;
  reuse a module only with identical name AND source; changed CUDA goes in its own C++ namespace and a new module name.
- Launches that die at Modal's mount ("... was modified during build process") were someone saving under kernels/
  mid-upload. `harness/coord_snap.py judge|check_entry <names> [flags]` mounts only the files you name (lab paths work):
  `MODAL_PROFILE=rajatdandekar python3 harness/coord_snap.py judge lab/<you>/<file> r17_round3 lab/<you>/<file> r17_round3 --only m32 --pairs 15`.
- Show the mechanism: an IO account of your kernel next to r17's on the same shapes for every claim
  (`harness/profile.py lab/<you>/<file> r17_round3 --only ...`, then `harness/io_account.py`); for multi-kernel shapes take
  DRAM bytes from `kernels/lab/tile/warm_dram.py` (profile.py's cache flush inflates a second kernel's DRAM bytes).
- Write each notebook entry as soon as its run lands, not at the end (a usage-limit stop then loses nothing).

## Rules (unchanged, strict)
- Write only in `kernels/lab/<you>/` and `lab/notebook/<you>.md` (entries newest last: Hypothesis / Experiment /
  Measured table / Conclusion / Next), plus the results/ files your runs create. Do not edit harness/, kernels/r*.py,
  kernels/build_*.py, kernels/fold.py, other researchers' folders or notebooks, the scoreboard, or anything under page/.
- Every candidate stays a valid submission: first line `# okc: problem=muse_bf16_proj`, `prepare` and `kernel_fn`,
  CUDA-graph capturable, no host syncs, no allocation or branching on input values in kernel_fn, nothing cached from
  `data`, weights only repacked or compressed losslessly (verified in prepare(), per-layer fallback, correct for any
  weights: the organizers rerun top entries on held-out weights and nearby shapes), everything compiled inside the
  file, no network, no imports of the reference. No benchmark-specific shortcuts (regenerating W from its seed, keeping
  W in caches between calls, anything AGENTS.md calls gaming). Real speedups that would survive upstreaming.
- Never run `okc`, never submit, never touch published pages or the class site. The coordinator runs the real judge.
- Modal: MODAL_PROFILE=rajatdandekar only; at most $25 for round 4; at most two of your runs at once, in the
  background. No `cd ... &&` chains or rm/mv chains (absolute paths, python3 for file chores).
- Keep negative results; say whose finding you use; change one thing at a time when you attribute a gain; keep the
  final kernel's code identical to the one you swept.

## When you finish
A final notebook entry, then a reply of at most 300 words: the claim table (shape, SGLang, r17, yours; judge-style us
with CI), the overall judge-style score of your file vs r17 from the same run, the IO account before/after on your
shapes, what you ruled out, Modal spend, and the next experiment. Work until the claim run is done or the budget is
spent (about three hours, until ~18:45 IST); do not stop at a plan.

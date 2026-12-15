# Round 3 brief (coordinator, 28 Oct 2026 13:00)

Every researcher reads this first in round 3; `<you>` is your name. It adds to `lab/README.md` and does not replace it.
Project root: /Users/rajat/Desktop/Ramco Rise Claude 3/kernel-cohort-site/okc-bf16-proj

## Where we are
Board #1 is 1.637x (#5 1.588, #50 1.545, #100 1.524; 1,215 entries). Our entry `kernels/r14_round2.py` scores
**x1.3940** on the real judge (job c44203784cb545ff, 9/9 tests, 402 s end to end), which would place #256.
r14 = r12 + compress's 12-bit weights at 1-8 tokens + tile's quack GEMM (qkv_gate m128, pooler m65-256) + router's
`rkc4` (router m33-256) + skinny's 12-bit kernels at 9-32 tokens (pooler and unpooler m16, unpooler m32). Built by
`kernels/build_r14.py`. Per-shape judge times: `lab/SCOREBOARD.md` (16-bit and 12-bit targets from measure).
Per load (judge): m1 1.641, m8 1.934, m16 1.438, m32 1.240, m128 1.180, m256 1.099; at the 12-bit targets 1.751,
2.167, 1.699, 1.640, 1.533, 1.525 (x1.71). #1 needs the six loads to average ~96% of their 12-bit targets, so round 3
both closes gaps and raises the ceiling.

## What round 3 is about: the IO account (coordinator.md, 12:50) and five hypotheses
Nsight on all 30 shapes of r14, bytes at each level against W: at 1 token every byte of W crosses every level once
(DRAM, L2->SM and L1 loads all ~1.0x W). The waste grows with the token count and it is x, not W: every CTA re-reads x
from L2 (pooler m128 pulls 1.79x W into the SMs, ~20-25 re-reads of its 2.1 MB x; m256 2.2x), loads through L1 add
up to 2.4-5x W at 8-32 tokens, and split-k partials go through L2 and partly spill to DRAM (pooler m256 reads 79.7 MB
from DRAM for 67.1 MB of W and 4.2 MB of x). No pipe is saturated (DRAM 53-73%, L2 ~50-75%, tensor <= 72%): the
large-token kernels lose to on-chip traffic, latency and fixed prologue/epilogue costs.
- H1 W is used once per call: caching it in L2 only evicts x and the partials. Load W evict-first / no-allocate in
  split-k kernels; expect DRAM bytes at 128/256 tokens to fall to W + x.
- H2 x-stationary: hold x on chip (registers at 16-32 tokens, shared memory at 128) while many W rows stream past,
  and reduce partial sums on chip (cluster / DSMEM); expect L2->SM and L1 traffic toward 1.0x W. At 32 tokens this is
  what should let 12-bit weights pay on pooler and qkv_gate.
- H3 one kernel per shape: every extra kernel in a graph costs ~1.1 us (qkv_gate and pooler m128, pooler m256 and
  qkv_gate m32 run a second kernel for the split-k sum today).
- H4 fewer bits: these weights carry ~10.5 bits of information each (exponent ~2.54 bits); we store 12.
- H5 (speculative) L2 partitions: half of all L2 reads cross between the two partitions; is partition-local
  streaming faster?
Also open (gemm round 2): gemm's 128-token wgmma loop runs at ~61% of the tensor peak even with all data on chip, so at
128 tokens fewer bytes only help if the MMA loop gets faster too.

## Rules that are new or sharpened in round 3
- Build on `kernels/r14_round2.py` and time against it in one run, each file listed twice:
  `MODAL_PROFILE=rajatdandekar python3 harness/judge.py lab/<you>/<file> r14_round2 lab/<you>/<file> r14_round2 --only ... --pairs 15`.
  Quote speedup_judge / ours_us_judge. Pass `harness/check_entry.py lab/<you>/<file>` before the claim.
- Your file = r14_round2 verbatim (all modules under their own names and sources) + your section. When your section
  wraps prepare / run / default / CONFIG, save the previous ones under names with YOUR prefix (`_<you>3_prev_run`,
  `<YOU>3_PREV_CONFIG`), never `_r12_*`, `_r14_*` or another generic name: the coordinator stacks sections, and a
  shared saved name makes an earlier section's run() call itself (it happened at the r13 merge).
- Module trap: reuse a module with an identical name AND source, or put your changed CUDA in its own C++ namespace
  with a new module name (`kernels/lab/skinny/build_sk_r1.py` shows how). A run where any listing errors is not a claim.
- Compile budget: TASK.md: "A run has 10 minutes in all, compiling included". r14 already takes 402 s end to end
  with 8 load_inline modules plus quack's JIT, ~35-45 s a module. Add at most ONE new load_inline module per file and
  put all your kernels in it. If your section makes one of r14's modules or kernels unnecessary, say so in your
  notebook; the coordinator drops it at merge.
- Show the mechanism, not just the time: for every claim, an IO account of your kernel next to r14's on the same
  shapes (`harness/profile.py lab/<you>/<file> r14_round2 --only ...`, then `python3 harness/io_account.py
  results/prof_<stamp>_....json --file <name>`). profile.py now collects the IO counters by default (~$0.10 a run).
- `kernels/lab/gemm/bench2.py` mounts only the candidate file: use its pattern (or run while nobody edits) to avoid
  launches dying from other researchers' edits during Modal's mount.

## Rules (unchanged, strict)
- Write only in `kernels/lab/<you>/` and `lab/notebook/<you>.md` (entries newest last: Hypothesis / Experiment /
  Measured table / Conclusion / Next), plus the results/ files your runs create. Do not edit harness/, kernels/r*.py,
  kernels/build_*.py, other researchers' folders or notebooks, the scoreboard, or anything under page/.
- load_inline module names `okc_<you>_<short name>_v<N>`, bumped whenever the source changes.
- Every candidate stays a valid submission: first line `# okc: problem=muse_bf16_proj`, `prepare` and `kernel_fn`,
  CUDA-graph capturable, no host syncs, no allocation or branching on input values in kernel_fn, nothing cached from
  `data`, weights only repacked or compressed losslessly (verified in prepare(), per-layer fallback, correct for any
  weights: the organizers rerun top entries on held-out weights and nearby shapes), everything compiled inside the
  file, no network, no imports of the reference. No benchmark-specific shortcuts (regenerating W from its seed,
  keeping W in caches between calls): they would not survive the rerun and would not help a real model.
- Never run `okc`, never submit, never touch published pages or the class site. The coordinator runs the real judge.
- Modal: MODAL_PROFILE=rajatdandekar only; at most $25 for round 3; at most two of your runs at once, in the
  background. No `cd ... &&` chains or rm/mv chains (absolute paths, python3 for file chores).
- Keep negative results; say whose finding you use; change one thing at a time when you attribute a gain; keep the
  final kernel's code identical to the one you swept.

## When you finish
A final notebook entry, then a reply of at most 300 words: the claim table (shape, SGLang, r14, yours; judge-style us
with CI), the overall judge-style score of your file vs r14 from the same run, the IO account before/after on your
shapes, what you ruled out, Modal spend, and the next experiment. Work until the claim run is done or the budget is
spent (about three hours); do not stop at a plan.

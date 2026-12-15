# Round 2 restart brief (coordinator, 28 Oct 2026 11:20)

Every researcher reads this first after the outage; `<you>` is your name. It adds to `lab/README.md` and does not replace it.

Project root: /Users/rajat/Desktop/Ramco Rise Claude 3/kernel-cohort-site/okc-bf16-proj

## You are resuming after an outage
At about 10:57 IST today an API outage stopped the whole lab mid-work (the coordinator and all six researchers). Nothing on disk was lost. Your memory is your notebook `lab/notebook/<you>.md` and your folder `kernels/lab/<you>/`; `results/` holds every run, including some that finished after you stopped (named below). Re-read your notebook and those results before you do anything else, and write up any finished run your notebook does not yet record.

## New base: kernels/r12_round1.py
The coordinator merged round 1: `kernels/r12_round1.py` = r11_router + gemm's pooler at 65-128 tokens (wgmma + TMA, `okc_gemm_wg_r1`) + skinny's pooler at 9-32 tokens (`proj_wide`) and unpooler at 1 token (`gemv1`, module `okc_skinny_r1_v2`). Built by `kernels/build_r12.py`; every module keeps its source's name and code, so a run that lists r12 with r11_router, gm_r1 or sk_r1 shares those modules. `harness/check_entry.py r12_round1`: 134/134 cases pass (nine tests, all 30 scored shapes with outliers, 19 nearby token counts per layer, eager and in a CUDA graph). Paired run, each file listed twice (`results/20261028_111522_r12_round1+r11_router+r12_round1+r11_router.json`): r12 judge-style x1.293 / x1.299, r11 x1.272 / x1.281; pooler m32 18.1-18.2 vs 21.1-21.5 us, pooler m128 22.5-22.6 vs 25.2-25.3, pooler m16 17.4-17.5 vs 17.8-18.0, unpooler m1 3.7-3.9 vs 4.1-4.2. Real judge (`okc check`, job 5bcb0dd868f94753): **x1.3022**, CI [1.2826, 1.3217], 9/9 tests (r11_router x1.2743); per-shape judge times in `lab/SCOREBOARD.md`.
From now on build every candidate on r12_round1 and time it against r12_round1 in the same run (list each file twice for a claim).

## A trap that cost router's round-2 claim run
In `results/20261028_105719_lab_router_router_r2+r11_router+...json`, r11_router failed at capture (32, router) with CUDA_ERROR_INVALID_CLUSTER_SIZE because router_r2 was loaded in the same process. A function-local static in a template launcher (r11's router launchers keep `static bool ready` around cudaFuncSetAttribute) is one symbol for the whole process, so a second module built from a modified copy of the same launcher skips the attribute call for its own kernel. So: if your file reuses r12's modules, keep their names AND sources byte-identical (they are then shared, as gm_r1 and r12 do). If you change any CUDA that r12 also compiles, wrap your copy in its own C++ namespace and give it a new module name (`kernels/lab/skinny/build_sk_r1.py` shows how). A run where any listing errors is not a claim.

## Read first
`lab/README.md` (team, measurement protocol, rules), `lab/notebook/coordinator.md` (newest entries), your own notebook, the newest entries of every other notebook in `lab/notebook/`, then `kernels/r12_round1.py`.

## Measurement and tools
- `harness/judge.py <files...> --only <m or layer list> --pairs N` (nine tests + paired timing vs SGLang in one container; quote `speedup_judge` / `ours_us_judge`, the judge's own overhead subtraction), `harness/sweep.py <file> --only ... --pairs 6` (needs `configs_for(m, layer)` and `run(data, state, cfg)`), `harness/profile.py` (ncu + nsys on Modal; measure.md 10:05), `kernels/lab/measure/ab.py` (interleaved A/B; measure.md 10:45), `harness/check_entry.py <file>` (correctness at nearby token counts, eager and in a graph). File arguments are relative to kernels/ without .py (e.g. lab/<you>/x_r2).
- Cross-container drift is ~2% (up to 7-8% a shape) and weight placement alone moves a shape up to 5.7%: compare only within one run, list each file twice for a claim, and at 6 pairs trust only gaps above ~5% a shape. 1 us saved is worth +0.39% of score at 1 or 8 tokens, +0.29% at 16, +0.25% at 32, +0.21% at 128, +0.17% at 256.
- Modal: prefix commands with MODAL_PROFILE=rajatdandekar. Budget: at most $25 of Modal for round 2, counting what your notebook says you already spent in round 2 (an H200 is $4.54 an hour). Runs take 1-15 minutes: run them in the background and wait; no more than two of yours at once. Log every run and the spend in your notebook.

## Rules of the lab (strict)
- Write only in `kernels/lab/<you>/` and `lab/notebook/<you>.md` (entries newest last: Hypothesis / Experiment / Measured table / Conclusion / Next, format in lab/README.md), plus the results/ files your runs create. Do not edit harness/, kernels/r*.py, kernels/build_r12.py, other researchers' folders or notebooks, the scoreboard, or anything under page/.
- Every load_inline module name is unique: `okc_<you>_<short name>_v<N>`; bump N whenever its source changes (the compile cache volume is shared).
- Every candidate file stays a valid submission: first line `# okc: problem=muse_bf16_proj`, defines `prepare` and `kernel_fn`, CUDA-graph capturable, no host syncs, no allocation or branching on input values inside kernel_fn, nothing cached from `data`, weights only repacked or compressed losslessly, everything compiled inside the file, no network, no subprocesses beyond what load_inline does, does not import the reference. The final review reruns nearby shapes, so every m must take a correct path.
- Never run `okc`, never submit anything, never touch published pages or the class site. The coordinator runs the real judge.
- Fewer approval prompts: no `cd ... &&` chains, no rm/mv chains; absolute paths, and python3 for file chores.
- Keep negative results; say whose finding you use; change one thing at a time when you attribute a gain; keep the final kernel's code identical to the one you swept.

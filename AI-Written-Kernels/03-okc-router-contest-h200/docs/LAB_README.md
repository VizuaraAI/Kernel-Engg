# The muse_bf16_proj lab

Goal: beat the leader of the muse_bf16_proj board of the Muse Spark Open Kernel Challenge, **1.637× SGLang**.
Our entry today is `staging/r18df_round4.py` (round 4: r17 + tile's tl_r4 + compress's c_r4g + skinny's sk_r4g, folded),
on the board at **1.4415×** (#274 of 1,330, job a097f5207d44, 29 Oct 18:09; its okc check read 1.4535×). Round 4's brief:
`lab/round4_brief.md`. Kernel submissions close on **4 November 2026, 11:59 pm PT**.

Read, in this order: `problem/TASK.md` (the rules and how the judge times), `lab/SCOREBOARD.md` (every shape: SGLang,
our best, the floor, the target, the owner), the other researchers' notebooks in `lab/notebook/`, then
`kernels/r14_round2.py` (the entry) and `README.md` (what each earlier rung taught us).

## The team

| Researcher | Owns | Shapes |
|---|---|---|
| measure | measurement: profiling harness, time budgets, noise, the A/B protocol, the memory roofline | all 30, read only |
| skinny | BF16 layers at 16 and 32 tokens (1 and 8 until round 1 ends) | qkv_gate, o, pooler, unpooler × m 16, 32 |
| compress | lossless weight compression (from round 2): the format, its decoder, and the BF16 layers at 1 and 8 tokens | qkv_gate, o, pooler, unpooler × m 1, 8 |
| gemm | BF16 layers at 128 and 256 tokens, hand-written CUDA (wgmma + TMA) | qkv_gate, o, pooler, unpooler × m 128, 256 |
| tile | the same shapes as gemm, through library-generated kernels (TileLang, CuTe DSL, Triton TMA), from round 2 | qkv_gate, o, pooler, unpooler × m 128, 256 |
| router | the router (FP32 weights, BF16 hi + lo allowed) | router × all six m |
| coordinator | integration, paired runs of the entry, the scoreboard, `okc check` on the real judge | |

Round 2 (from 28 Oct, 11:30): the rules allow lossless compression of the weights ("compress them losslessly if you
like ... BF16 weights stay BF16, or smaller, losslessly. Dequantizing inside your kernels is fine", `problem/TASK.md`).
A BF16 weight's exponent carries only ~2.5 bits here, so a 12-bit format holds every weight exactly in 25% fewer bytes.
compress builds it; once its decoder is validated, every owner of a memory-bound shape should try it.

## What we already know (from the 27 Oct climb, see `README.md` and the coordinator notebook)

- The floor (4.8 TB/s, or 989 TFLOP/s) over SGLang is 2.03× as a geometric mean; the leader is at 81% of it, we are at 62%.
- At 1-16 tokens, one thread block per 16 rows of W, warps splitting k, sums added in shared memory (`proj_cta` in
  r10) beat cuBLAS by 1.1-1.8×. Ending kernels with atomics plus a counter cost 2-3 µs: avoid cross-block atomics.
- `pack()` in r10 stores W in mma.sync m16n8k16 A-register order with k shuffled inside every 64 columns, so a lane
  loads its 8 weights and its 16 values of x in 16-byte pieces. Reuse it.
- The router over a thread-block cluster, partial sums added through distributed shared memory: 5.6-6.3 µs at
  1-32 tokens (SGLang 10.5-26.4), still 3× its floor.
- At 128/256 tokens, cuBLAS, cuBLASLt and DeepGEMM's `bf16_gemm_nt` all run at about 1.8× the floor; our Triton tiles
  reach only 0.6-0.97× of cuBLAS. Splitting k over a cluster for the BF16 layers at 16/32 tokens (warps owning rows,
  x through L1 or through shared memory) lost to cuBLAS: bigger clusters were slower and the x copy delayed W.
- Libraries in the judge's image: PyTorch 2.14, Triton 3.8, CUTLASS CuTe DSL 4.8 (`cutlass`), TileLang 0.1.12,
  DeepGEMM (`deep_gemm`), FlashInfer 0.7, nvcc (CUDA 13.0). No network at judge time.
- From round 1 (details in the notebooks): the judge subtracts 2·one − two per shape (~4.11 µs), not 4.4; `judge.py`
  now prints that score too (`speedup_judge`, "judge-style x..."), and reproduces the judge to 0.01% (measure 10:40).
  Two copies of the same file can differ by up to 5.7% on one shape from where their weights sit in memory (measure
  10:35): list each file twice in a claim run. Any kernel costs ~1.1 µs just by existing in the graph. 1D
  `cp.async.bulk` streams only ~32-40 GB/s per SM here (skinny 10:00, gemm 10:10); L2 prefetch of W is slower
  (skinny 10:35); clusters of 16 fit on only 7 of the 8 GPCs (router 10:50).
- The entry candidate after round 1 is `kernels/r12_round1.py`: r11_router (router's `router_r1`) + gemm's pooler at
  65-128 tokens + skinny's pooler at 9-32 and unpooler at 1 token. Real judge x1.3022 (r11 x1.2743, r10 x1.2466).
  Build new candidates on it and claim against it. After the 10:57 outage read `lab/round2_brief.md` first.

## How to measure (every claim needs these numbers)

```bash
cd ~/Desktop/"Ramco Rise Claude 3"/kernel-cohort-site/okc-bf16-proj
MODAL_PROFILE=rajatdandekar python3 harness/judge.py lab/<you>/<file> r10_cluster --only <tokens or layer, comma list> --pairs 15
MODAL_PROFILE=rajatdandekar python3 harness/sweep.py lab/<you>/<file> --only <...> --pairs 6     # needs configs_for() and run()
```

- `judge.py` runs the judge's nine tests, then times every listed file against SGLang on the chosen shapes, in one
  container: CUDA-graph replays, a cold L2 before each, paired with SGLang, median of paired ratios, 4.4 µs of replay
  cost subtracted. Results go to `results/<stamp>_<names>.json` (per shape: `sglang_us`, `ours_us`, `speedup`, `ci`).
- **Always time your candidate and `r10_cluster` in the same run.** Runs on different containers drift by about 2%
  overall and up to 7% on one shape, so a comparison across runs proves nothing below that.
- Exploration: `--pairs 6` and `--only` a few shapes. A claim in the notebook: `--pairs 15` or more, with the CI.
- Profile before you optimize. `harness/profile.py` (built by measure, see its notebook) runs Nsight Compute on Modal
  and tells you DRAM throughput, occupancy and what the warps wait for. If it is not ready yet, reason from bytes and
  times: achieved bandwidth = bytes moved / µs.
- Correctness: `judge.py` runs the nine tests (512 and 1,000 tokens, outlier inputs); a file that fails them is not a
  result. The final review also reruns nearby shapes, so a shape-specific kernel must still be sane at m ± a few.

## Rules of the lab

1. Change one thing at a time when you attribute a gain, and keep negative results: they save the others a run.
2. Write only in `kernels/lab/<you>/` and `lab/notebook/<you>.md` (plus the `results/` files your runs create). The
   coordinator owns `harness/judge.py`, `harness/sweep.py`, the scoreboard and the entry files. New tools go in new
   files (for example `harness/profile.py` by measure).
3. Give every `load_inline` module a unique name, `okc_<you>_<short name>_v<N>`: the compile cache volume is shared.
4. Budget: at most **$25 of Modal per researcher per round** (an H200 is $4.54 an hour). Note the runs you made in
   your notebook. No other GPUs or workspaces.
5. Never run `okc`, never submit anything, never touch the class site or the published pages.
6. Read the other notebooks before you start and before each new experiment; when you use someone's finding, say so.
7. Every candidate file must stay a valid submission: first line `# okc: problem=muse_bf16_proj`, `prepare` and
   `kernel_fn`, CUDA-graph capturable, no host syncs, weights repacked losslessly only, compiled inside the file.

## Notebook entries (`lab/notebook/<you>.md`, newest last)

```
## <date time> <short title>
Hypothesis: what you expect and why, in numbers.
Experiment: file, configs, command, result file.
Measured: a table (shape, SGLang µs, r10 µs, yours µs, CI).
Conclusion: what this says, including what it rules out.
Next: the experiment this points to.
```

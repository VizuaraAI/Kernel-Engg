# measure notebook (measurement)

Entries newest last, in the format of `lab/README.md`.

## 2026-10-28 10:05 harness/profile.py is ready (usage)
Hypothesis: a per-kernel Nsight Compute profile, taken the way the judge times (CUDA-graph replay, cold caches, floating
clocks), shows what bounds each shape. `ncu` 2025.3.1 and `nsys` 2026.4.1 are already in SGLang's image
(`/usr/local/cuda/bin/ncu`, `/opt/nvidia/nsight-systems-cli/`), so the profiler runs in the judge's exact image.
Experiment: `harness/profile.py` (new). Usage, from `okc-bf16-proj/`:
```bash
MODAL_PROFILE=rajatdandekar python3 harness/profile.py r10_cluster --only m1,router            # judge.py's --only (OR)
MODAL_PROFILE=rajatdandekar python3 harness/profile.py baseline r10_cluster --only m128:qkv_gate  # exact shape m<M>:<layer>
MODAL_PROFILE=rajatdandekar python3 harness/profile.py lab/gemm/<file> --only m128,m256 --full   # ncu --set full + text
```
- Names: `baseline` (or `sglang`) is `problem/baseline.py`; anything else is `kernels/<name>.py`. Several files run in
  one container, one after another.
- Three passes per file. (1) Timing, no profiler: each shape captured as a graph like judge.py (3 warm-ups, capture),
  checked once against the reference, then 30 replays with the 1 GiB read before each; prints the raw median and
  raw - 4.4 us. (2) nsys timeline: 10 judge-style replays a shape under Nsight Systems with `--cuda-graph-trace=node`:
  every kernel's real duration inside the replay, the gaps between kernels, the launch gap. (3) ncu: exactly one replay
  a shape inside an NVTX range (`--nvtx-include okc_profile/`), so warm-ups and input generation are never profiled;
  `--graph-profiling node --cache-control all --clock-control none`; sections SpeedOfLight, LaunchStats, Occupancy,
  WarpStateStats, MemoryWorkloadAnalysis, SchedulerStats plus DRAM bytes and L2 hit rate.
- Per kernel: name, grid, block, cluster, registers, shared memory, duration, DRAM MB read/written, DRAM % of peak and
  GB/s, SM % and tensor-pipe %, achieved and theoretical occupancy, L2 hit %, top 3 warp stalls (share of the cycles
  between issued instructions), and ncu's own rule advice (in the JSON, `rules`).
- Output: a table on stdout; `results/prof_<stamp>_<names>.json`; per file `results/prof_<stamp>_<name>.csv` (ncu's raw
  page, about 1,000 metrics a kernel, for grepping). Flags: `--full`, `--eager` (direct call, not a graph replay),
  `--calib` (replay-cost micro-benchmarks), `--no-timeline`, `--no-time`, `--metrics a,b`, `--keep-report`, `--reps N`.
- Cost: 3 shapes x 2 files took 66 s of GPU (about $0.08). All 30 shapes for 2 files: about 8 minutes (about $0.60).
- Read ncu durations of single-kernel shapes directly. For multi-kernel graphs (cuBLAS split-k + reduce, SGLang's router
  above 8 tokens) use the nsys durations: ncu flushes the caches before every kernel, so later kernels run colder than
  in the judge (cuBLAS's split-k reduce at m128 qkv_gate: 5.5 us under ncu, while the whole replay is 22.4 us raw).
- Gotcha I hit: the file is called profile.py, which shadows the standard library's `profile` module for anything that
  runs with `/root` on its path inside the container (torch._dynamo imports cProfile). The profiled process now runs
  with `/root` removed from its path. Do not import harness/profile.py from other code.
Measured (first test, results/prof_20261028_095759_baseline+r10_cluster.json; judge-style = raw replay - 4.4 us):

| shape | file | kernels (ncu duration, us) | grid, cluster | DRAM % | occ % ach/th | top stalls | judge-style us |
|---|---|---|---|---|---|---|---|
| m1 router | SGLang | x.float() 4.51, cublas dot_kernel 5.95, reduce_1Block 2.78 | dot (8,1,256) | 30 (dot) | 85/100 | long_scoreboard 51% | 10.02 |
| m16 router | SGLang | 2 x (nvjet splitK 5.9 + splitKreduce 3.8), add 2.5 | (4,6,1), cl 4 | 16 | 14/19 | long_scoreboard 50% | 15.07 |
| m128 qkv_gate | SGLang | nvjet_sm90_tst_96x64_64x10_4x2_h_bz_splitK 16.9, splitKreduce 5.6 | (8,12,1) = 96 CTAs, cl 8 | 52 | 14/19 | long_scoreboard 65% | 18.00 |
| m1 router | r10 | router_cluster<1,1,8> 6.69 | (8,16,1), cl 8 | 26 | 13/25 | long_scoreboard 35%, barrier 19% | 5.57 |
| m16 router | r10 | router_cluster<2,1,8> 7.23 | (8,16,1), cl 8 | 25 | 13/25 | long_scoreboard 42%, barrier 14% | 6.05 |

Conclusion: the tool works on our kernels and on SGLang's. Two first facts: cuBLAS at m128 qkv_gate fills only 96 of
132 SMs and adds a split-k reduce kernel; our router reads its 8.4 MB at about 1.26 TB/s (26% of peak) with one
256-thread block per SM (theoretical occupancy 25%), so it waits on memory latency, not bandwidth.
Next: all 30 shapes for r10 and SGLang (time budget, next entry), the noise study, the calibration notes.


## 2026-10-28 10:25 Time budget of all 30 shapes, r10 and SGLang: which kernels run, how long, what bounds them
Hypothesis: the profile names one bound per shape: DRAM bandwidth where a kernel streams W with enough bytes in
flight, latency where it does not (few CTAs, one CTA per SM), the tensor pipe at 256 tokens, and kernel count
where a graph runs more than one kernel.
Experiment: `harness/profile.py baseline r10_cluster --calib` (ncu, all 30 shapes,
`results/prof_20261028_100417_baseline+r10_cluster.json` and `.csv` files), the same with `--no-ncu` for the nsys
timeline (`results/prof_20261028_100704_baseline+r10_cluster.json`), merged by `kernels/lab/measure/budget.py`.
The us columns are judge-style (4.4 subtracted, as on the scoreboard), the mean of 11 placements of r10 on 5 GPUs
(the 8 judge.py runs of the noise study plus 3 ab.py copies). Kernel durations are nsys's, inside judge-style
replays (ncu's own durations run 1.6 us high on average and 2x high for a graph's second kernel; see the
calibration entry). "us/step" = sum over the owner's shapes of 62 x us, over 6 loads (the coordinator's measure).
Measured, per owner:

| owner | shapes | SGLang us/step | r10 us/step | floor us/step | r10 above floor | r10 / floor | score if all its shapes hit target |
|---|---|---|---|---|---|---|---|
| skinny | 16 | 2270 | 1939 | 1383 | 556 | 1.40x | x1.365 (+8.8%) |
| gemm | 8 | 1554 | 1567 | 937 | 630 | 1.67x | x1.380 (+10.0%) |
| router | 6 | 1038 | 500 | 125 | 375 | 4.00x | x1.349 (+7.5%) |
| all | 30 | 4861 | 4006 | 2445 | 1561 | 1.64x | x1.643 (from x1.2545) |

Exchange rate (score change per 1 us saved on one shape, r10's load times): decode 1 and verify 1 (m1, m8)
+0.39%, decode 16 +0.29%, decode 32 +0.25%, verify 16 (m128) +0.21%, verify 32 (m256) +0.17%. A microsecond at
1 or 8 tokens is worth 2.3x a microsecond at 256 tokens, because the score is a geometric mean of load ratios.

cuBLAS at 128/256 tokens (the same kernels in SGLang and r10). The name holds the tile, rows of W x tokens (96x64 =
96 rows of W by 64 tokens): every grid is the number of output tiles, one CTA per SM, 384 threads (12 warps,
achieved occupancy 14%), 168 registers, 208-224 KB of shared memory, a 2- or 8-CTA cluster. No split-k except
qkv_gate at 128 tokens.

| shape | kernel (nvjet_sm90_tst_...) | grid (CTAs) | cluster | in-graph us | DRAM % | tensor % | SM active % | L2 hit % |
|---|---|---|---|---|---|---|---|---|
| qkv_gate m128 | 96x64_64x10_4x2_h_bz_splitK_TNN + cublasLt::splitKreduce_kernel (72,8,1) | (8,12,1) 96 | 8 | 13.06 + 3.39 | 55 | 31 | 57 | 20 |
| o m128 | 128x64_64x8_1x2_h_bz_TNT | (2,64,1) 128 | 2 | 6.85 | 43 | 27 | 73 | 25 |
| pooler m128 | 64x64_64x13_2x1_v_bz_TNT | (2,64,1) 128 | 2 | 26.46 | 56 | 33 | 81 | 55 |
| unpooler m128 | 128x64_64x8_1x2_h_bz_TNT | (2,64,1) 128 | 2 | 19.65 | 68 | 42 | 82 | 24 |
| qkv_gate m256 | 96x64_64x10_2x4_h_bz_TNN | (8,12,1) 96 | 8 | 18.69 | 44 | 48 | 65 | 43 |
| o m256 | 128x128_64x6_2x1_v_bz_TNT | (2,64,1) 128 | 2 | 8.70 | 36 | 45 | 77 | 47 |
| pooler m256 | 128x64_64x8_1x2_h_bz_TNT | (2,64,1) 128 | 2 | 30.91 | 50 | 60 | 86 | 53 |
| unpooler m256 | 128x128_64x6_2x1_v_bz_TNT | (2,64,1) 128 | 2 | 23.97 | 58 | 72 | 85 | 43 |

Why cuBLAS sits at ~1.8x the floor there: (1) it makes at most 128 tiles, so it never splits k to fill the GPU:
qkv_gate gets 96 CTAs (36 SMs idle; ncu's LaunchConfiguration rule estimates 27%), and at 128 tokens it splits k
in two and pays a separate reduce kernel (3.4 us in the graph, 40% of the shape's floor); (2) one CTA per SM with
the k loop in series: DRAM 36-68% and tensor pipe 27-72%, neither saturated, warps waiting on long scoreboard
50-70% of their cycles; SMs are active only 57-86% of the elapsed time (start-up and tail); (3) o (k = 1,024, only
16 steps of 64) is prologue and epilogue: 6.9/8.7 us for a 4.0/4.5 us floor. This matches gemm's 10:15 per-CTA
timestamps (about 2 us before the first stage lands, 3-6 us of epilogue in their split-k kernel).

Per shape (us; floor from TASK.md; r10 bound from its longest kernel: "DRAM" if DRAM >= 70% of peak, "tensor pipe"
if that pipe is >= 55% busy, "grid" if fewer than 119 CTAs, else "latency", plus any extra kernels):

| shape | floor | SGLang us | SGLang kernels in the graph (nsys us) | r10 us | r10 kernels (nsys us) | r10/floor | r10 bound | r10 main kernel: grid, DRAM %, GB/s, TC %, occ ach/th, top stall |
|---|---|---|---|---|---|---|---|---|
| m1 qkv_gate | 7.87 | 14.57 | nvjet_sm90_tst_128x8_64x12_4x1_v_b 11.49 + splitKreduce 1.98 (gaps 0.03) | 11.14 | proj_cta 11.17 | 1.42 | latency: DRAM 62%, occ 14% | (144,1,1), 62%, 2967, 4%, 14/38, long_scoreboard 72% |
| m1 o | 3.50 | 6.76 | nvjet_sm90_tst_64x8_64x16_2x1_v_bz 6.56 | 5.50 | proj_cta 5.57 | 1.57 | latency: DRAM 53%, occ 22% | (512,1,1), 53%, 2547, 3%, 22/25, long_scoreboard 71% |
| m1 pooler | 13.99 | 21.30 | nvjet_sm90_tst_128x8_64x12_4x1_v_b 17.86 + splitKreduce 2.11 (gaps 0.03) | 16.75 | proj_cta 16.80 | 1.20 | DRAM 76% | (256,1,1), 76%, 3670, 4%, 23/25, long_scoreboard 83% |
| m1 unpooler | 1.75 | 6.79 | nvjet_sm90_tst_64x8_64x16_4x1_v_bz 4.96 + splitKreduce 1.82 (gaps 0.03) | 3.98 | proj_cta 4.22 | 2.27 | grid: 64 CTAs on 132 SMs, DRAM 35% | (64,1,1), 35%, 1663, 2%, 24/25, long_scoreboard 54% |
| m1 router | 1.75 | 10.36 | unrolled_elementwise_kernel 3.36 + dot_kernel 4.61 + reduce_1Block_kernel 1.89 (gaps 0.13) | 5.55 | router_cluster 5.60 | 3.17 | latency: DRAM 26%, occ 14% | (8,16,1) cl8, 26%, 1242, 1%, 14/25, long_scoreboard 37% |
| m16 qkv_gate | 7.93 | 14.24 | nvjet_sm90_tst_64x16_64x16_4x1_v_b 11.62 + splitKreduce 2.08 (gaps 0.03) | 11.32 | proj_cta 11.58 | 1.43 | grid: 72 CTAs on 132 SMs, DRAM 61% | (72,1,1), 61%, 2931, 7%, 25/25, long_scoreboard 64% |
| m16 o | 3.56 | 6.60 | nvjet_sm90_tst_64x16_64x16_2x1_v_b 6.30 | 5.94 | proj_cta 5.82 | 1.67 | latency: DRAM 50%, occ 24% | (512,1,1), 50%, 2423, 6%, 24/31, long_scoreboard 64% |
| m16 pooler | 14.06 | 21.19 | nvjet_sm90_tst_128x16_64x11_4x1_v_ 17.76 + splitKreduce 2.24 (gaps 0.03) | 17.87 | proj_cta 19.07 | 1.27 | DRAM 72% | (256,1,1), 72%, 3456, 8%, 12/19, long_scoreboard 74% |
| m16 unpooler | 14.06 | 18.25 | nvjet_sm90_tst_64x16_64x16_2x1_v_b 17.95 | 17.35 | proj_cta 18.62 | 1.23 | DRAM 73% | (512,1,1), 73%, 3506, 8%, 25/31, long_scoreboard 77% |
| m16 router | 1.81 | 14.96 | nvjet_sm90_tss_64x16_64x16_4x1_v_b 4.58 + splitKreduce 1.98 + nvjet_sm90_tss_64x16_64x16_4x1_v_b 4.67 + splitKreduce 1.95 + vectorized_elementwise_kernel 1.22 (gaps 0.77) | 5.90 | router_cluster 5.92 | 3.27 | latency: DRAM 25%, occ 13% | (8,16,1) cl8, 25%, 1210, 3%, 13/25, long_scoreboard 42% |
| m32 qkv_gate | 8.00 | 14.23 | nvjet_sm90_tst_64x32_64x16_4x1_v_b 12.00 + splitKreduce 2.24 (gaps 0.00) | 14.24 | nvjet_sm90_tst_64x32_64x16_4x1_v_b 11.87 + splitKreduce 2.18 (gaps 0.00) | 1.78 | grid: 108 CTAs on 132 SMs, DRAM 59%; +1 kernel(s) 2.2 us | (4,27,1) cl4, 59%, 2844, 9%, 14/19, long_scoreboard 68% |
| m32 o | 3.62 | 6.60 | nvjet_sm90_tst_64x32_64x16_2x1_v_b 6.37 | 6.52 | nvjet_sm90_tst_64x32_64x16_2x1_v_b 6.40 | 1.80 | latency: DRAM 45%, occ 14% | (2,64,1) cl2, 45%, 2133, 7%, 14/19, long_scoreboard 62% |
| m32 pooler | 14.14 | 21.84 | nvjet_sm90_tst_128x32_64x10_4x1_v_ 18.08 + splitKreduce 2.43 (gaps -0.03) | 21.29 | proj_cta 21.18 | 1.51 | latency: DRAM 63%, occ 12% | (256,1,1), 63%, 3007, 14%, 12/19, long_scoreboard 59% |
| m32 unpooler | 14.14 | 18.23 | nvjet_sm90_tst_64x32_64x16_2x1_v_b 18.02 | 18.14 | nvjet_sm90_tst_64x32_64x16_2x1_v_b 18.18 | 1.28 | DRAM 70% | (2,64,1) cl2, 70%, 3376, 11%, 15/19, long_scoreboard 75% |
| m32 router | 1.86 | 15.28 | nvjet_sm90_tss_32x64_64x16_4x1_v_b 4.67 + splitKreduce 1.98 + nvjet_sm90_tss_32x64_64x16_4x1_v_b 4.77 + splitKreduce 1.95 + vectorized_elementwise_kernel 1.31 (gaps 0.80) | 6.33 | router_cluster 6.24 | 3.40 | latency: DRAM 25%, occ 13% | (16,16,1) cl16, 25%, 1204, 5%, 13/19, long_scoreboard 37% |
| m8 qkv_gate | 7.90 | 14.29 | nvjet_sm90_tst_128x8_64x12_4x1_v_b 11.52 + splitKreduce 2.02 (gaps 0.03) | 11.15 | proj_cta 11.20 | 1.41 | latency: DRAM 65%, occ 13% | (144,1,1), 65%, 3119, 4%, 13/25, long_scoreboard 72% |
| m8 o | 3.53 | 6.58 | nvjet_sm90_tst_64x8_64x16_2x1_v_bz 6.21 | 5.47 | proj_cta 5.63 | 1.55 | latency: DRAM 53%, occ 22% | (512,1,1), 53%, 2537, 3%, 22/25, long_scoreboard 71% |
| m8 pooler | 14.02 | 21.23 | nvjet_sm90_tst_128x8_64x12_4x1_v_b 17.86 + splitKreduce 2.18 (gaps 0.03) | 16.71 | proj_cta 16.67 | 1.19 | DRAM 77% | (256,1,1), 77%, 3687, 4%, 25/25, long_scoreboard 83% |
| m8 unpooler | 1.76 | 6.97 | nvjet_sm90_tst_64x8_64x16_4x1_v_bz 4.96 + splitKreduce 1.92 (gaps 0.03) | 4.30 | proj_cta 4.26 | 2.44 | grid: 64 CTAs on 132 SMs, DRAM 33% | (64,1,1), 33%, 1593, 2%, 26/25, long_scoreboard 57% |
| m8 router | 1.78 | 26.20 | unrolled_elementwise_kernel 3.58 + sm80_xmma_gemm_f32f32_f32f32_f32_t 12.35 + sm80_xmma_gemm_f32f32_f32f32_f32_t 9.92 (gaps 0.13) | 5.63 | router_cluster 5.47 | 3.17 | latency: DRAM 27%, occ 14% | (16,16,1) cl16, 27%, 1302, 2%, 14/25, long_scoreboard 38% |
| m128 qkv_gate | 8.42 | 16.73 | nvjet_sm90_tst_96x64_64x10_4x2_h_b 13.15 + splitKreduce 3.39 (gaps -0.03) | 16.78 | nvjet_sm90_tst_96x64_64x10_4x2_h_b 13.06 + splitKreduce 3.39 (gaps -0.03) | 1.99 | grid: 96 CTAs on 132 SMs, DRAM 55%; +1 kernel(s) 3.4 us | (8,12,1) cl8, 55%, 2632, 32%, 14/19, long_scoreboard 62% |
| m128 o | 3.99 | 7.13 | nvjet_sm90_tst_128x64_64x8_1x2_h_b 6.88 | 7.04 | nvjet_sm90_tst_128x64_64x8_1x2_h_b 6.85 | 1.77 | latency: DRAM 43%, occ 14% | (2,64,1) cl2, 43%, 2050, 27%, 14/19, long_scoreboard 57% |
| m128 pooler | 14.64 | 25.22 | nvjet_sm90_tst_64x64_64x13_2x1_v_b 25.66 | 25.65 | nvjet_sm90_tst_64x64_64x13_2x1_v_b 26.46 | 1.75 | latency: DRAM 55%, occ 14% | (2,64,1) cl2, 55%, 2653, 33%, 14/19, long_scoreboard 69% |
| m128 unpooler | 14.64 | 19.64 | nvjet_sm90_tst_128x64_64x8_1x2_h_b 19.30 | 19.52 | nvjet_sm90_tst_128x64_64x8_1x2_h_b 19.65 | 1.33 | latency: DRAM 67%, occ 14% | (2,64,1) cl2, 67%, 3207, 41%, 14/19, long_scoreboard 67% |
| m128 router | 2.21 | 16.34 | nvjet_sm90_tss_64x32_64x16_2x4_h_b 5.12 + splitKreduce 1.98 + nvjet_sm90_tss_64x32_64x16_2x4_h_b 4.99 + splitKreduce 2.02 + vectorized_elementwise_kernel 1.47 (gaps 0.90) | 10.46 | router_cluster 10.37 | 4.73 | latency: DRAM 19%, occ 13% | (2,16,4) cl2, 19%, 920, 15%, 13/12, long_scoreboard 46% |
| m256 qkv_gate | 9.77 | 19.19 | nvjet_sm90_tst_96x64_64x10_2x4_h_b 18.66 | 19.08 | nvjet_sm90_tst_96x64_64x10_2x4_h_b 18.69 | 1.95 | grid: 96 CTAs on 132 SMs, DRAM 43% | (8,12,1) cl8, 43%, 2042, 46%, 14/19, long_scoreboard 56% |
| m256 o | 4.48 | 8.99 | nvjet_sm90_tst_128x128_64x6_2x1_v_ 8.67 | 8.91 | nvjet_sm90_tst_128x128_64x6_2x1_v_ 8.70 | 1.99 | latency: DRAM 36%, occ 14% | (2,64,1) cl2, 36%, 1719, 45%, 14/19, long_scoreboard 49% |
| m256 pooler | 17.37 | 29.36 | nvjet_sm90_tst_128x64_64x8_1x2_h_b 30.98 | 30.54 | nvjet_sm90_tst_128x64_64x8_1x2_h_b 30.91 | 1.76 | tensor pipe 59% | (2,64,1) cl2, 50%, 2422, 59%, 14/19, long_scoreboard 64% |
| m256 unpooler | 17.37 | 24.13 | nvjet_sm90_tst_128x128_64x6_2x1_v_ 24.06 | 24.12 | nvjet_sm90_tst_128x128_64x6_2x1_v_ 23.97 | 1.39 | tensor pipe 69% | (2,64,1) cl2, 56%, 2699, 69%, 14/19, long_scoreboard 53% |
| m256 router | 2.68 | 17.27 | nvjet_sm90_tss_64x32_64x16_1x2_h_b 5.82 + splitKreduce 1.63 + nvjet_sm90_tss_64x32_64x16_1x2_h_b 6.27 + splitKreduce 1.60 + vectorized_elementwise_kernel 1.41 (gaps 0.93) | 14.48 | vectorized_elementwise_kernel 0.77 + _xwt 13.25 (gaps 0.29) | 5.41 | latency: DRAM 18%, occ 6%; +1 kernel(s) 1.1 us | (16,8,1), 18%, 884, 15%, 6/0, long_scoreboard 35% |

Conclusion: r10 spends 4006 us a step against a 2445 us floor. Only 5 of its 30 shapes are DRAM-bound (pooler at
1/8/16 tokens, unpooler at 16 and 32, 70-77% of peak, about the practical ceiling); 2 are tensor-pipe-bound (pooler
and unpooler at 256); the other 23 are latency- or grid-bound: the kernel does not keep enough bytes in flight, either
because it has too few CTAs (64-108) or because it runs one CTA of 4-12 warps per SM. Each extra kernel in a graph
costs 1-3.4 us (SGLang's split-k reduce 1.6-2.4 us, its router's five kernels about 6 us of the 15 us).
Where to look:
- skinny: (1) decode 32 is the weakest decode load (x1.145): qkv_gate, o and unpooler still run cuBLAS (qkv_gate =
  split-k 11.87 + reduce 2.18 us, 108 CTAs) and pooler's block kernel reaches only 63% DRAM; pooler m32 (7.2 us over
  the floor) and qkv_gate m32 (6.2 us) are the two largest skinny gaps. skinny's 10:15 wide tiles (-2.7 us on pooler
  m32) attack the first. (2) The sliced unpooler at 1 and 8 tokens runs 64 CTAs (1,024 rows / 16): half the GPU
  idle, DRAM 33-35%, 2.3-2.4x its floor. (3) qkv_gate at 1/8 tokens: 144 CTAs on 132 SMs, so 12 SMs carry two blocks
  and set the time (DRAM 62-65%); at 16 tokens 72 CTAs (tile 2). 8-row blocks or a k split that gives every SM equal
  bytes (skinny's s03 plan) is the fix for both (2) and (3). (4) o (k = 1,024) at 1-16 tokens: 512 short CTAs at
  50-53% DRAM, 2.0-2.4 us over the floor; it is start-up latency, not bandwidth.
- gemm: pooler m128 and m256 are the largest gaps of the whole problem (11.0 and 13.2 us over the floor, 2.3% of
  score each); then qkv_gate m128/m256 (8.4 and 9.3 us: 96 CTAs, plus the split-k reduce at 128); o m128/m256 is
  fixed cost (16 k steps). gemm's mainloop already streams W at 4.2-4.4 TB/s (their 10:15 entry), so the win is in
  the 2 us start and the 3-6 us epilogue, and in one wave that fills 132 SMs.
- router: m256 (14.5 us, 5.4x: Triton split-8 at 884 GB/s, 6% occupancy, plus a zero-fill) and m128 (10.5 us, 4.7x:
  cluster kernel at 920 GB/s, tensor pipe 15%) are worth 2.0% and 1.7% of score, the most per shape of all router
  work. At 1-32 tokens the cluster kernel moves 8.4 MB at 1.2-1.3 TB/s (25-27% of peak) with 13-14% occupancy,
  long-scoreboard 37-42% and barrier 14-19% of stall cycles; router's 10:40 sweeps (1 token 2.54 us, 8-32 tokens
  3.6-4.7 us sweep-style) already cut most of that.
Next: the noise study and the calibration (next two entries) say how to read these numbers.


## 2026-10-28 10:35 Noise study: sampling, weight placement and GPU-to-GPU drift, and the A/B protocol
Hypothesis: the 2% (one shape: 7%) drift between containers is GPU-to-GPU variation, and inside one container more
pairs shrink the error as 1/sqrt(pairs).
Experiment: (a) four containers of `harness/judge.py r10_cluster r10_cluster --pairs 40 --no-tests` (the same file
listed twice: results/20261028_095516, _095726, _095830, _095947 `_r10_cluster+r10_cluster.json`); the CIs at 6 and
15 pairs are judge.py's own bootstrap on the first 6 or 15 pairs of each 40-pair run, and the real spread of a
k-pair estimate comes from disjoint windows. (b) `kernels/lab/measure/ab.py r10_cluster r10_cluster r10_cluster
--pairs 40` (new, below): three separately prepared copies of r10 timed interleaved, every repetition replaying
SGLang and all three copies on the same input, order reversed every repetition, so time drift cancels
(results/ab_20261028_100643_r10_cluster+r10_cluster+r10_cluster.json). Analysis: `kernels/lab/measure/noise.py`.
Measured: overall score per listing: [1.2444, 1.2408], [1.2573, 1.2657], [1.2555, 1.2578], [1.2467, 1.2493],
interleaved [1.2467, 1.2551, 1.2479]. Per shape (CI = judge.py's 95% half-width, mean over 8 runs; the last three
columns are standard deviations of a shape's speedup, in %):

| shape | CI half-width, 6 pairs | 15 pairs | 40 pairs | sd: sampling at 40 pairs | weight placement | GPU to GPU |
|---|---|---|---|---|---|---|
| m1 qkv_gate | 4.0% | 2.5% | 1.3% | 0.66% | 0.40% | 2.15% |
| m1 o | 5.4% | 2.1% | 1.2% | 0.62% | 1.20% | 1.63% |
| m1 pooler | 2.7% | 1.2% | 0.7% | 0.42% | 0.29% | 1.13% |
| m1 unpooler | 5.6% | 2.7% | 1.5% | 0.74% | 1.14% | 3.01% |
| m1 router | 4.8% | 2.0% | 1.3% | 0.60% | 1.09% | 0.65% |
| m16 qkv_gate | 3.6% | 2.0% | 1.3% | 0.62% | 0.21% | 1.25% |
| m16 o | 5.4% | 2.6% | 1.0% | 0.56% | 0.69% | 1.17% |
| m16 pooler | 2.9% | 1.5% | 0.9% | 0.48% | 0.31% | 0.00% |
| m16 unpooler | 3.3% | 1.8% | 1.0% | 0.50% | 0.62% | 1.49% |
| m16 router | 4.6% | 1.9% | 1.3% | 0.68% | 1.23% | 1.14% |
| m32 qkv_gate | 2.6% | 1.6% | 1.1% | 0.56% | 0.88% | 0.33% |
| m32 o | 4.1% | 1.7% | 1.1% | 0.58% | 1.02% | 1.32% |
| m32 pooler | 2.4% | 1.1% | 0.8% | 0.41% | 0.88% | 0.00% |
| m32 unpooler | 2.5% | 1.9% | 0.9% | 0.49% | 0.69% | 1.67% |
| m32 router | 3.4% | 1.4% | 0.8% | 0.41% | 0.62% | 0.95% |
| m8 qkv_gate | 3.8% | 2.2% | 1.3% | 0.61% | 0.23% | 1.47% |
| m8 o | 4.2% | 1.5% | 1.0% | 0.53% | 1.08% | 1.87% |
| m8 pooler | 2.5% | 1.4% | 0.9% | 0.47% | 0.00% | 0.72% |
| m8 unpooler | 5.8% | 2.3% | 1.2% | 0.68% | 0.00% | 1.87% |
| m8 router | 3.3% | 1.8% | 0.7% | 0.38% | 0.92% | 1.78% |
| m128 qkv_gate | 3.2% | 2.1% | 1.0% | 0.53% | 0.69% | 0.14% |
| m128 o | 7.1% | 1.5% | 1.0% | 0.64% | 1.06% | 2.57% |
| m128 pooler | 2.1% | 1.3% | 0.8% | 0.43% | 1.15% | 1.24% |
| m128 unpooler | 2.6% | 1.8% | 1.2% | 0.60% | 1.04% | 1.49% |
| m128 router | 3.3% | 1.7% | 1.1% | 0.53% | 0.00% | 0.67% |
| m256 qkv_gate | 2.5% | 1.6% | 0.8% | 0.44% | 0.00% | 0.32% |
| m256 o | 4.6% | 1.6% | 0.9% | 0.54% | 0.81% | 3.11% |
| m256 pooler | 3.4% | 2.5% | 1.3% | 0.75% | 1.56% | 1.50% |
| m256 unpooler | 1.9% | 0.9% | 0.4% | 0.26% | 0.00% | 0.62% |
| m256 router | 3.2% | 1.7% | 0.9% | 0.43% | 0.63% | 0.66% |

overall score CI half-width (bootstrap over pairs inside every shape): 6 pairs 0.72%, 15 pairs 0.40%, 40 pairs 0.22%

- Weight placement is the surprise. Interleaved on one GPU, the three copies of the same file differ by up to
  5.1% on a shape with tight CIs (m256 pooler +5.11% [+1.71, +5.81]; m128 unpooler +4.04% [+3.28, +5.31]; m32
  qkv_gate -3.09% [-4.68, -1.68]), and these are cuBLAS shapes: same kernel, same inputs, same moment; only the
  addresses of each copy's weights differ. A second container repeated it (m256 pooler +5.73% between two copies,
  results/ab_20261028_102106_r10_cluster+r10_cluster.json). It is not time drift: in judge.py the second listing
  is not faster or slower than the first (mean +0.09% over 120 shape pairs, 53% positive), and interleaving cuts
  the per-copy sd only from 0.81% to 0.62% (medians).
- Medians over shapes: sampling 0.54% at 40 pairs (so 0.88% at 15, 1.40% at 6), placement 0.69% (up to 1.56%),
  GPU to GPU 1.25% (up to 3.1%). On the score: sampling 0.11% / 0.20% / 0.37% at 40 / 15 / 6 pairs, placement
  0.31%, GPU to GPU 0.55%. Two containers differed by 0.87% on the score on average (max 2.0%) and by up to 8.6% on
  a shape: that is the drift we saw on 27 Oct.
Conclusion: more pairs do not buy a 1% per-shape claim, because placement does not average out with pairs; only
more listings (new placements) or more containers do. Same container, n listings of each file, k pairs, the 95%
half-width of a candidate/r10 difference is about 2 x sqrt(2 (0.54^2 x 40/k + 0.69^2) / n) per shape and
2 x sqrt(2 (s_k^2 + 0.31^2) / n) on the score (s_k as above):

| listings of each file, pairs | per shape (median shape) | overall score |
|---|---|---|
| 1, 6 | +/- 4.3% | +/- 1.4% |
| 1, 15 | +/- 3.1% | +/- 1.0% |
| 1, 40 | +/- 2.4% | +/- 0.9% |
| 2, 15 | +/- 2.2% | +/- 0.7% |
| 2, 40 | +/- 1.7% | +/- 0.7% |
| 6, 40 | +/- 1.0% | +/- 0.4% |
| scores from two different runs | +/- 4-5% | +/- 1.8% |

Protocol:
1. Exploration: `judge.py <cand> r10_cluster --pairs 6 --only ...`; believe a per-shape gap above 5%.
2. A claim: list each file twice, alternating, in one container, 15 pairs:
   `judge.py <cand> r10_cluster <cand> r10_cluster --pairs 15` (or `ab.py <cand> <cand> r10_cluster r10_cluster
   --pairs 15`, which prints the means by file with an honest +/-). Good for +/- 0.7% on the score and +/- 2.2% per
   shape. For a 1% claim on the score, repeat it in a second container (+/- 0.5% combined).
3. A 1% claim on one shape: 6 listings of each at 40 pairs (`--only` that shape; under a minute of GPU), or 3 each
   in two containers.
4. Never compare numbers from different runs below 2% on the score or 5% on a shape. The judge's own check has a
   +/- 1.5% CI (1.2279 to 1.2653 for r10) and the same placement lottery.
Next: placement is big enough to matter for the gemm shapes (m256 pooler swings 5-6% with the same cuBLAS kernel):
worth a look at whether it follows L2 hits on re-read W tiles (its W, 67 MB, is larger than the 60 MB L2 and each
W tile is read by four token tiles).

## 2026-10-28 10:40 Calibration: what the replay cost is, how the judge removes it, and how to read small shapes
Hypothesis: the 4.4 us we subtract and the 5.2-5.3 us that a one-kernel graph costs differ by that kernel's own
run time, and the judge's raw times match ours.
Experiment: `harness/profile.py --calib` micro-benchmarks (graphs of 1, 2, 3, 4, 8 tiny kernels, with and without the
1 GiB read) and the nsys timeline of every shape (results/prof_20261028_100704_baseline+r10_cluster.json), against
the coordinator's `okc check` of r10 (results/okc_check_r10_cluster.json: per shape the judge records `one_ns`,
`two_ns`, `overhead_ns` = 2 one - two, a 299 us `gate_ns` before each replay, and raw medians for both sides).
Measured:
- Two events with nothing between, after the 1 GiB read: 3.2 us. A one-kernel graph: 5.1-5.4 us raw; under nsys
  the tiny kernel starts 4.1-4.2 us after the read ends and runs about 1.1 us. Each extra tiny kernel adds 1.1-1.3 us
  raw (1.0-1.15 us of kernel, 0.03-0.3 us gaps). So 2 one - two = 3.9-4.3 us here (five containers): the launch
  alone.
- Every shape: raw replay = 4.33 us (sd 0.39) of launch after the read + the in-graph span (first kernel start to
  last kernel end) - 0.3 us. raw - 4.4 = span - 0.35 us (sd 0.58, 40 single-kernel cases). raw - (2 one - two),
  measured per shape, equals the span: 4.13 vs 4.13 us (unpooler m1), 5.54 vs 5.54 us (router m8).
- ncu durations are 1.6 us (sd 0.75) longer than in-graph durations for single kernels, and a graph's second kernel
  runs about 2x long under ncu (cuBLAS split-k reduce 3.7 vs 2.0 us), because ncu flushes and serializes before
  every kernel. ncu says why; nsys (profile.py's "nsys" line) says how long.
- The judge: 2 one - two = 4.11 us (sd 0.16, 3.78-4.54 over the 30 shapes); its raw medians = ours - 0.16 us
  (slope 1.01 on SGLang's 30 shapes). Our 8 runs re-scored with the judge's per-shape overhead give x1.2465; the
  judge said x1.2466. With 4.4 the same raw data give x1.2523 (+0.46%). Score vs the subtracted constant:
  x1.2430 at 4.0, x1.2522 at 4.4, x1.2622 at 4.8, x1.2752 at 5.28: about 2% per us.
Conclusion: the judge times like we do, and with its own subtraction our harness reproduces its score to 0.01%.
The coordinator's "about 1% high" is 0.46% from subtracting 4.4 instead of ~4.1 and about 0.7% from 27 Oct's
container being a fast one. Subtracting 5.28 (the whole tiny graph) would also remove the tiny kernel's own 1.1 us.
What this means for the 5-8 us shapes:
- About 1.1 us of any shape is the cost of a kernel existing in a graph. A shape whose floor is 1.75-1.86 us
  (router m1-32, unpooler m1/m8) cannot go below about 2.9 us; the scoreboard's floor + 1.2 us target is right.
  Every kernel you fuse away saves at least 1 us.
- Speedups there are ratios of two small numbers that each carry the subtracted constant. Sensitivity of the
  speedup to it: unpooler m1 10.4% per us, m8 unpooler 8.9%, router m1 8.4%, m16 10.3%, m32 9.2%, m8 13.9%, o m1
  3.4%, o m8 3.1%. Moving from 4.4 to the judge's ~4.1 lowers unpooler m1 from x1.736 to x1.704 (the judge, on its
  own GPU and placement, said x1.664).
- Read them in microseconds saved, which do not depend on the constant: 1 us saved = +0.39% of score at 1 or
  8 tokens (+0.29% at 16, +0.25% at 32, +0.21% at 128, +0.17% at 256).
Done for the coordinator's request ("align the harness's overhead with 2 one - two per shape"): `harness/profile.py`
(timing pass) and `kernels/lab/measure/ab.py` now measure one and two per shape (30 replays each, after the 1 GiB
read) and subtract 2 one - two; profile.py also prints raw - 4.4. judge.py is yours, so here is the patch: after
capturing a shape's graphs, `one = median(cold(g1) for 30)`, `two = median(cold(g2) for 30)` with g1, g2 graphs of
one and two `tiny.add_(1)`, and use `fixed_shape = 2 * one - two` in place of `fixed_us` for sb and sc (keep
`--fixed 4.4` as an option). On the same raw data that moves judge.py from x1.2523 to x1.2465.

## 2026-10-28 10:45 kernels/lab/measure/ab.py: interleaved A/B with several listings (usage)
```bash
MODAL_PROFILE=rajatdandekar python3 kernels/lab/measure/ab.py lab/<you>/<file> lab/<you>/<file> r10_cluster r10_cluster --pairs 15
MODAL_PROFILE=rajatdandekar python3 kernels/lab/measure/ab.py lab/<you>/<file> r10_cluster --only m128:pooler --pairs 40
```
- Every repetition replays SGLang's graph and every listing's graph on the same fresh input, each after the 1 GiB
  read, in an order that reverses every repetition. Each listing is loaded and prepared on its own (its own weights).
- Subtracts the judge's 2 one - two per shape (`--fixed 4.4` for judge.py's constant). Prints each listing vs SGLang,
  each listing vs the last one, and, when a file is listed more than once, the mean by file with a +/- of two
  standard errors from the spread between listings (never below a 0.9% per-listing sd).
- It checks each output once per shape against the reference; it does not run the nine tests (use judge.py for those).
- Cost: 30 shapes, 3 listings, 40 pairs: 45 s wall (about $0.06).
Modal spend this round (measure): about $1.30 so far (probe, 6 profile.py runs, 4 judge.py runs, 3 ab.py runs).

## 2026-10-28 11:55 Round 2, Q2 (for compress): how much integer work per weight hides under the W stream, and what compress's decoder costs
Hypothesis: the ALU pipe (64 lanes a clock an SM, ~16.7 T ops/s over 132 SMs at 1.98 GHz) can do about 7 ops per BF16
weight, or 5.5 per 12-bit weight, while HBM streams at ~4.5 TB/s. So 1-2 dependent INT ops per weight should hide on
the large layers. On the 6-8 MB reads the stream lasts only ~1.5-2 us, and the work on the last bytes cannot hide.
Experiment: `kernels/lab/measure/intwork.py` (new; module `okc_measure_intw_v1`). In its CUDA string, `intw_k<KIND, U, T>`
is the kernel and `dec8()` is compress's decoder; both are free to copy. Plain ld.global.v4, U loads in flight a lane,
grid stride. KIND 0 = T dependent LOP3 / IADD3 / PRMT per 16-byte load in four chains, then folded (T = 8k for k ops
per BF16 weight, 10.67k per 12-bit weight). KIND 1 = compress's decoder from `kernels/lab/compress/cfmt.py`: a unit
is L01, L23, NN (48 bytes, 32 weights); per 8 weights LOP3, SHF, LOP3 and 4 PRMT, the BF16x2 words folded. KIND 2 =
KIND 1 plus the 1-token CUDA-core work (split each BF16x2 word into two FP32, 2 FFMA; x held in registers, so no x
loads). KIND 3 = the same 1-token work on plain BF16. Every k: 18 layouts (1-4 CTAs an SM, 128-1024 threads, U 2/4/8)
timed judge-style; the best two re-timed interleaved with every other k of that size (60 replays, shuffled).
`MODAL_PROFILE=rajatdandekar python3 kernels/lab/measure/intwork.py` -> results/intwork_20261028_114142.json and
results/intwork_run1.log (55 s in the function, $0.07). In this container 2 one - two = 4.67 us (4.42 in stream.py's
run), so its judge-style numbers read ~0.25 us lower than that run's; compare within a row.
Measured, synthetic ops (judge-style us; k = ops per decoded weight; cost against k = 0 in the same interleaved set):

| W read | k = 0 | k = 1 | k = 2 | k = 3 | k = 4 | k = 6 |
|---|---|---|---|---|---|---|
| 8.4 MB, BF16 | 3.30 | +0.00 | +0.19 (+5.8%) | +0.45 (+13.6%) | +0.61 (+18.4%) | +0.78 (+23.8%) |
| 16.8 MB, BF16 | 5.41 | +0.18 (+3.3%) | +0.22 (+4.1%) | +0.32 (+5.9%) | +0.45 (+8.3%) | +0.82 (+15.1%) |
| 37.7 MB, BF16 | 9.92 | +0.00 | +0.19 (+1.9%) | +0.35 (+3.5%) | +0.26 (+2.6%) | +0.61 (+6.1%) |
| 67.1 MB, BF16 | 16.40 | +0.03 | -0.02 | +0.24 (+1.5%) | +0.02 | +0.74 (+4.5%) |
| 6.3 MB (8.4 at 12 bits) | 3.07 | +0.13 (+4.2%) | +0.10 (+3.1%) | +0.45 (+14.6%) | +0.51 (+16.7%) | +0.94 (+30.7%) |
| 12.6 MB (16.8 at 12 bits) | 4.45 | +0.10 (+2.2%) | +0.19 (+4.3%) | +0.45 (+10.1%) | +0.83 (+18.7%) | +1.41 (+31.7%) |
| 28.3 MB (37.7 at 12 bits) | 7.71 | +0.10 (+1.2%) | +0.61 (+7.9%) | +0.74 (+9.5%) | +0.77 (+10.0%) | +1.46 (+18.9%) |
| 50.3 MB (67.1 at 12 bits) | 12.58 | +0.03 (+0.3%) | +0.21 (+1.7%) | +0.35 (+2.8%) | +0.66 (+5.2%) | +1.28 (+10.2%) |

Measured, the real work (each row one interleaved set, 60 replays; the pure read of that row in its own set):

| W | pure read | compress decoder | decoder + 1-token FFMA | BF16 + 1-token FFMA (8.4 / 16.8 / 37.7 / 67.1 MB) |
|---|---|---|---|---|
| 6.3 MB (unpooler m1-8, at 12 bits) | 2.85 | 3.09 (+0.24, +8.4%) | 3.23 (+0.38) | 3.73 (pure read 3.42) |
| 12.6 MB (o) | 4.29 | 4.61 (+0.32, +7.5%) | 4.78 (+0.49) | 5.47 (pure read 5.47) |
| 28.3 MB (qkv_gate) | 7.71 | 7.90 (+0.19, +2.5%) | 8.05 (+0.34) | 10.05 (pure read 9.89) |
| 50.3 MB (pooler, unpooler) | 12.48 | 12.64 (+0.16, +1.3%) | 13.01 (+0.53) | 16.21 (pure read 16.26) |

Noise: within a set two layouts of the same k agree to ~0.05-0.15 us; the same pure read differs by up to ~0.2 us between
sets (8.4 MB: 3.30, 3.42, 3.23 in three sets), so read the cross-set columns to +/- 0.2 us.
Conclusion:
- About one ALU op per decoded weight hides: at most +0.13 us at any size. Two ops cost +0.1-0.2 us (one set gave +0.6 at
  28.3 MB). Three or four ops cost +0.35-0.8 us, which is 10-19% of the small reads. There the work on the last bytes
  runs after the stream ends: at 8.4 MB, k = 4 lengthens the tail from 0.26 to 0.56 us and the stream from 1.41 to 1.54.
- compress's decoder as specified (7 ops per 8 weights, then the result consumed) costs +0.16 to +0.32 us over a pure
  12-bit read (1.3-8.4%), about what k = 1-2 costs. With it, a layer at 12 bits reads, against the same layer in BF16
  (cross-set, +/- 0.2 us): 8.4 -> 6.3 MB 3.30 -> 3.09 (-0.2 us), 16.8 -> 12.6 MB 5.41 -> 4.61 (-0.8), 37.7 -> 28.3 MB
  9.92 -> 7.90 (-2.0), 67.1 -> 50.3 MB 16.40 -> 12.64 (-3.8).
- On CUDA cores at 1 token, the split and FFMA add another 0.15-0.37 us on top of the decoder. 12 bits + decoder +
  FFMA against BF16 + FFMA: 3.23 vs 3.73 (-0.5 us) at the 8.4 MB layers, 4.78 vs 5.47 (-0.7) for o, 8.05 vs 10.05
  (-2.0) for qkv_gate, 13.01 vs 16.21 (-3.2) for pooler.
- For compress: keep the decoder at about one ALU op per weight; the present design already is. Each further op per
  weight costs ~0.1-0.2 us. On the 8.4 MB layers (unpooler m1/m8, where a us is worth +0.39% of score), a 3-op decoder
  would cost about as much as 12 bits saves there (~0.2-0.5 us). The fold in this kernel stands in for feeding mma.sync;
  a real kernel also loads x and writes the output, which these numbers do not include.
- Best layouts for the decoder: 2 CTAs x 256 threads with one unit (48 bytes) in flight a lane at 6-13 MB (24 KB a
  SM); 3-4 CTAs of 128-256 threads with two units at 28-50 MB.
Next: the per-shape read floors at 16 and 12 bits in the same container as r12 (Q3). Note for that: the rolling
kernel here computes a 64-bit division per thread before its first load, so its small-size floor may be high (being
checked with `oneshot.py`); the relative costs above are not affected.

## 2026-10-28 12:10 Round 2, Q4: weight placement is real for pooler m256, set by W's physical pages, not by r12, and not steerable from prepare()
Hypothesis (coordinator 11:41): r12's pooler and unpooler m256 slowdown (paired run 31.4-31.7 vs 30.3 us on identical
cuBLAS code; real judge +0.76 us each) comes from where r12's weights sit, since r12's prepare() keeps a third copy of
every BF16 weight (gemm's packing).
Experiment:
(a) `kernels/lab/measure/placement.py` (written before the outage, first run now; I added a third pass and slimmed its
ncu pass). Per shape, 8 copies of W with random 1-48 MB pads between them, SGLang's call (F.linear, cuBLAS) captured
on each, the copies timed interleaved judge-style (40 rounds) three times: pass 1, pass 2, and pass 3 after
re-capturing every graph (new output buffers). Then W at 8 offsets inside one 2 MB page of one buffer. Then ncu (L2
hit rate, DRAM bytes) on 8 new copies in a child process. `placement.py --only m256:pooler,m256:unpooler,
m128:unpooler,m32:qkv_gate,m256:o,m128:qkv_gate` -> results/placement_20261028_114400.json, results/placement_run1.log
(139 s wall, about $0.17).
(b) `ab.py` with r12_round1 and r11_router listed four times each, alternating, all 30 shapes, 20 pairs, in one
container (with the read-floor diagnostics of Q3) -> results/ab_20261028_114653_lab_measure_readfloor+...json,
results/ab_readfloor_run1.log (98 s wall).
(c) The judge's records shape by shape (overhead_ns, paired_ratio, raw medians) in okc_check_r11_router.json and
okc_check_r12_round1.json, and the coordinator's paired run results/20261028_111522_...json.
Measured, (a), per-copy mean of the three passes (sd within a copy = between passes):

| shape (cuBLAS) | spread over 8 copies | sd between copies | sd within a copy | corr. pass 1/2 | corr. pass 1/3 (new graphs) | 8 offsets in one page |
|---|---|---|---|---|---|---|
| pooler m256 | 8.7% (29.28-31.81 us) | 2.9% | 0.9% | 0.89 | 0.96 | 2.9% (sd 0.9%) |
| qkv_gate m128 | 3.1% (one slow copy) | 0.9% | 0.35% | 0.95 | 0.75 | 2.0% |
| o m256 | 2.9% | 1.1% | 1.0% | 0.91 | 0.47 | 5.2% |
| unpooler m128 | 2.8% | 0.8% | 0.5% | 0.42 | 0.82 | 1.5% |
| qkv_gate m32 | 2.2% | 0.8% | 0.5% | 0.87 | 0.56 | 1.1% |
| unpooler m256 | 1.2% | 0.4% | 0.3% | 0.60 | 0.59 | 1.3% |

pooler m256's copies fall into two groups, five at 29.3-30.2 us and three at 31.0-31.8. ncu on 8 new copies: every
copy reads 71.3 MB from DRAM, L2 hit 49.0-51.6%, 31.2-33.7 us under ncu, and the hit rate does not track the time
(correlation 0.07).
(b) r12 against r11, four listings each in one container (mean over listings, +/- two standard errors): pooler m256
+0.43% +/- 1.60, unpooler m256 -0.58% +/- 1.27. pooler m256 speedup over SGLang per listing: r12 1.039, 1.037, 1.055,
1.067; r11 1.039, 1.036, 1.057, 1.047. Score: r12 x1.3264, r11 x1.3016 (+1.9%; the judge said +2.2%).
(c) Between r11's and r12's judge runs, ours' raw median on unpooler m256 moved by +0.06 us. The +0.76 us in its
judge-style time is the judge's own overhead estimate for that shape, 2 one - two = 3.55 us in r12's job against 4.19
in r11's (this adds 0.64 us to both sides' judge-style time), plus SGLang reading 0.24 us faster in r12's job. On
pooler m256 the estimate was 3.71 against 4.16 us (+0.45 us both sides) and the paired ratio moved -1.5%. Over the
26 shapes that run identical code in both jobs the paired ratio moved with an sd of 2.2% (r10 to r11 jobs: 1.2%), so
-1.5% is ordinary. In the coordinator's paired run, r12 - r11 over those 26 shapes has mean -0.10% and sd 2.0%:
pooler m256 (-3.6%) is the low end, o m256 (+3.6%) and o m128 (+3.9%) the high end.
Conclusion:
- Placement is systematic for pooler m256 (cuBLAS 128x64 tiles, two token tiles reading every W tile). One allocation
  of W is fast or slow by up to ~7% and stays so across passes and after re-capture, so the effect follows W's memory,
  not the graph or the output buffer. Moving W inside the same pages changes it by only 2-3%, so it follows which
  physical pages W gets, not an alignment that prepare() could choose. It is not L2 hits or extra DRAM bytes. My guess,
  not verified, is how the slow allocations' pages spread over HBM channels for this pattern (128 CTAs reading
  16 KB-strided rows at once). On the other cuBLAS shapes copies differ by 1-3%, mostly noise.
- r12 does not slow the m256 shapes: with four listings each, r12 and r11 agree within 0.6% on pooler and unpooler
  m256. The coordinator's run drew two slow placements for r12. On the judge, the +0.76 us is mostly the judge's
  overhead estimate, and the rest is ordinary job-to-job movement.
- prepare() cannot steer it on the judge, for two reasons. The effect follows W's physical pages, which no offset
  chooses. And the judge seems to time rotating copies of the whole state: its records give `copies` = 10 for r10 and
  r11, 7 for r12 and 16 for SGLang, which fits a ~4.3 GB budget divided by the state's size (r11 ~412 MB counting the
  weights it holds, r12 ~600 MB with gemm's packed copy, SGLang ~205 MB, capped at 16). If so, every judge run
  already averages over 7-16 placements, and whatever prepare() places is copied elsewhere before timing. This is an
  inference from the records; one check run of a file whose kernel_fn prints `state["w"]["pooler"][0].data_ptr()`
  while being captured would settle it (7-10 different pointers per shape if the state is copied).
- What follows for the lab: one listing of pooler m256 can read +/- 3% on placement alone, so claims there need 3-4
  listings (the 10:35 protocol stands). And if the copies inference holds, a bigger state only means fewer copies to
  average over on the judge (r12 got 7 instead of 10): no speed cost, slightly more noise, so dropping tensors that
  nothing reads is cheap insurance.
Next: an ab.py option that rotates K copies of each listing's state the way the judge seems to, so one listing
averages several placements.

## 2026-10-28 12:25 Round 2, Q1: the pure-read floor per W size, and why my first floors were 0.2-0.5 us high at 4-17 MB
Hypothesis: a kernel that only reads W streams at ~4.5 TB/s once running, so a size's judge-style floor is ~1.5-2 us of
fixed cost (launch residue, first byte, tail) plus bytes / 4.5 TB/s. No ld.global variant should change the stream,
and ~30 KB in flight per SM (4.5 TB/s x ~0.9 us loaded latency / 132 SMs) should saturate HBM.
Experiment (four runs, all judge-style: graph replay after the 1 GiB read, the container's 2 one - two subtracted):
1. `kernels/lab/measure/stream.py`, run 1, finished at the outage (results/stream_20261028_105412.json and
   results/stream_run1.log; its report crashed on a format bug, fixed, reprinted with `--report`; 173 s, $0.22;
   2 one - two 4.42 us). Rolling read (`stream_k`: U loads in flight a thread, consume the oldest, issue the next).
   Stage A: plain and .cs loads, U 1-16, 1-4 CTAs an SM x 128-1024 threads, one contiguous slice per CTA or the grid
   sweeping W, ten sizes. Stage B: ten load variants (plain, .nc, .cs, .L1::no_allocate, .L2::128B, .L2::256B, both
   combined with .nc, createpolicy evict_first, evict_first with .nc .L1::no_allocate .L2::256B) on each size's five
   best layouts. Stage C: the best six re-timed interleaved (60 replays), phases, four separate buffers.
2. `intwork.py` (Q2 entry): the plain rolling read again in a second container (2 one - two 4.67), phases with a
   timer that waits on the first load (run 1's did not wait, so its first-byte column was too early), chunk against
   sweep interleaved (stage L), and grids of 8-132 CTAs (stage E: the per-SM rate).
3. `kernels/lab/measure/oneshot.py` (new): every load issued at kernel start (G blocks x T threads x L loads cover the
   buffer, 32-bit indexing), with and without the rolling kernels' per-thread 64-bit division in front, interleaved
   with the rolling read (results/oneshot_20261028_115137.json, results/oneshot_run1.log; 66 s, $0.08).
4. `kernels/lab/measure/readfloor2.py` (new, a diagnostic file for ab.py; its output is garbage): per shape it moves
   W + x + out once, one-shot for W up to 17 MB at up to 32 tokens, otherwise a rolling read without device-side
   division; `readfloor2_12.py` the same with the BF16 layers at 12 bits. Timed beside r12_round1 (listed twice) in
   one container: `ab.py lab/measure/readfloor lab/measure/readfloor2 lab/measure/readfloor2_12 r12_round1 r12_round1
   --pairs 20` -> results/ab_20261028_115427_...json, results/ab_readfloor_run2.log (94 s wall). readfloor.py (v1, the
   rolling read with the division) ran first, beside r12 and r11 x 4 (Q4 entry).
Raw replay times of the same read agree across containers to ~0.1-0.25 us (8.4 MB rolling: 8.00, 7.97, 7.94 us in three
containers), while 2 one - two varied from 4.13 to 4.67 us between containers. So I quote floors on the judge's scale:
raw - 4.21 us (the judge's raw medians run 0.16 us below ours, 10:40, and its 2 one - two averaged 4.05 in its three
runs). Per shape, the judge's own 2 one - two moves by +/- 0.3 us around that.
Measured: the floor per size (W only, at 1 token; run 4 unless marked):

| W | which layers | floor, judge scale (us) | TB/s | design | rolling read with the division (runs 1 / 2, judge-style) |
|---|---|---|---|---|---|
| 6.3 MB | unpooler m1-8, at 12 bits | 2.85 | 2.21 | one-shot 192 x 1024 x 2 | 3.14 / 3.07 |
| 8.4 MB | unpooler m1-8; the router (FP32) | 3.25-3.28 | 2.57 | one-shot 512 x 256 x 4 | 3.58 / 3.30 |
| 12.6 MB | o, at 12 bits | 4.30 | 2.93 | one-shot 384 x 1024 x 2 | 4.70 / 4.45 |
| 16.8 MB | o | 5.13 | 3.27 | one-shot 1024 x 512 x 2 | 5.68 / 5.41 |
| 28.3 MB | qkv_gate, at 12 bits | 8.27 | 3.42 | rolling, 4 x 256 x U2 | 8.16 / 7.71 |
| 37.7 MB | qkv_gate | 10.41 | 3.63 | rolling, 4 x 256 x U2 | 10.21 / 9.92 |
| 50.3 MB | pooler, unpooler at 12 bits | 12.86 | 3.91 | rolling, 1 x 1024 x U4 | 12.93 / 12.58 |
| 67.1 MB | pooler, unpooler | 16.56 | 4.05 | rolling, 1 x 1024 x U4 | 16.69 / 16.40 |
| 134 MB | (curve) | 31.4 (run 1: raw - 4.21) | 4.27 | rolling | 31.20 |

Split of the read (phases, per-CTA %globaltimer, medians of 20 replays; us from the first CTA's start):

| W, design | first data, earliest CTA | first data, median CTA | median CTA done | last CTA done | outside the kernel (container-dependent) | TB/s over the transfer |
|---|---|---|---|---|---|---|
| 8.4 MB, one-shot | 0.42 | 1.50 | 2.26 | 2.72 | 0.72 | 3.65 |
| 8.4 MB, rolling | 0.59 | 1.15 | 2.59 | 2.88 | 0.90 | 3.66 |
| 16.8 MB, one-shot | 0.42 | 2.40 | 3.42 | 4.50 | 0.86 | 4.11 |
| 37.7 MB, rolling (run 2) | 0.64 | 1.58 | 8.70 | 9.34 | 0.61 | 4.34 |
| 67.1 MB, rolling (run 2) | 0.75 | 1.73 | 14.88 | 15.68 | 0.83 | 4.49 |

Fixed part, with the judge's subtraction: ~0.5-0.9 us of launch residue outside the kernel, ~0.4 us to the first data
(0.6 with the division), ~0.3-0.8 us tail after the median CTA. The transfer itself runs at 3.7-4.5 TB/s; the marginal
rate between 67 and 134 MB is 4.68 TB/s. A linear fit of runs 1-2 over 6-67 MB gives 1.6-1.8 us + MB / 4.5 TB/s.
- One-shot against rolling (run 3, interleaved, us): 4.2 MB 2.40 vs 2.70, 6.3 MB 2.85 vs 3.33, 8.4 MB 3.42 vs 3.65,
  12.6 MB 4.26 vs 4.61, 16.8 MB 5.15 vs 5.57. Putting the 64-bit division in front of the same one-shot loads costs
  0.13-0.45 us (median ~0.25), and the earliest first data moves from 0.42 to ~0.6 us: the division delays every
  thread's first load. readfloor2's rolling path (no division, 32-bit addresses) is also 0.3-0.4 us faster than v1 at
  37.7 and 67.1 MB.
- Load variants (run 1, stage B, best of five layouts each): every variant within +/- 2% of plain ld.global.v4 at every
  size, except the .L2::256B forms, 2-5% slower at 28 MB and above. evict_first, .nc, .cs, .L1::no_allocate and
  .L2::128B do not help.
- Bytes in flight (run 1, stage A; nominal U x threads x 16 B, and the compiler keeps up to ~2x more in flight at
  U <= 4, 54-56 registers): flat from 24 to 64 KB a SM at every size; 16 KB +3-7%, 8 KB +12-20%, 96 KB +2-6%.
  Threads: 512-1024 a SM in 1-4 CTAs all do as well; one 256-thread CTA a SM reading its own slice is 7-17% slower
  with 8 loads in flight a thread and 26-33% slower with 4 (run 2, stage L).
- One contiguous slice per CTA against the grid sweeping W (run 2, stage L, same layouts, interleaved): 1-7% slower,
  median ~2% (8.4 MB 3.47 vs 3.23, 37.7 MB 9.98 vs 9.79, 67.1 MB 16.38 vs 16.16).
- Per SM (run 2, stage E; grid of G CTAs, one per SM, marginal rate between 8.4 and 37.7 MB): the rate follows bytes in
  flight over a ~0.55 us latency. 8 warps x 8 loads (32 KB) 56 GB/s; 16 x 4 (32 KB) 63; 32 warps x 2-4 loads (32-64 KB)
  117-127 GB/s on 8-16 SMs and 102-107 on 32 SMs. At 66 SMs it is 70 GB/s a SM, which is 4.6 TB/s, HBM-bound already;
  at 132 SMs 35 GB/s a SM.
Conclusion:
- The judge-scale floor: 8.4 MB 3.25 us, 16.8 MB 5.1, 37.7 MB 10.4, 67.1 MB 16.6; at 12 bits 6.3 MB 2.85, 12.6 MB 4.3,
  28.3 MB 8.3, 50.3 MB 12.9 (+/- ~0.2 us between containers). Router's ~3.3 us for 8.4 MB (10:40) agrees.
- At 4-17 MB the floor needs every load issued at kernel start and no long prologue: a 64-bit division in front costs
  ~0.25 us, and the rolling loop ~0.2 us more. The lab's 1-token kernels that already do this (skinny's gemv1,
  router's fm) sit 0.3-0.4 us above this floor; proj_cta-style kernels at 8.4-16.8 MB sit higher. Any kernel that
  computes a per-thread trip count with 64-bit division before its first load pays the 0.13-0.45 us measured here.
- No load variant is worth using; plain ld.global.v4 (or .cs) is the floor instruction.
- skinny's "an SM keeps only ~40-60 KB of ld.global outstanding" (10:45): I see no cap up to 64 KB, the most I could
  put in registers. An SM reached ~120-127 GB/s with 32 warps and 64 KB in flight (about 64 bytes a clock, which may
  be the SM's own return limit). What r10's 8-warp CTAs hit is their ~32 KB in flight at ~0.55 us, i.e. ~56 GB/s.
  It only matters when fewer than ~40 SMs carry the read: 66 SMs already saturate HBM.
- A CTA reading its own contiguous slice costs ~2% against a grid sweep; packing W so that a CTA's 64-column groups
  interleave with its neighbours' (group-major over row blocks) should recover it. Small; low priority.
Next: the per-shape floors and targets (next entry).

## 2026-10-28 12:30 Round 2, Q3: corrected per-shape targets (16-bit and 12-bit), for the scoreboard
Hypothesis: TASK.md's floor (4.8 TB/s, 989 TFLOP/s) is below what a pure read reaches on the 1-32 token shapes, so the
scoreboard's targets (85% of the floor's speed, at least 1.2 us above it) are out of reach there; the measured pure
read plus a small epilogue is the honest target, and the score at those targets says whether BF16 alone can pass the
board's x1.637.
Experiment: per shape, read16 = r12's real-judge time - (r12 raw - readfloor2 raw), the raw difference measured in one
container (run 4 of the Q1 entry; the difference does not depend on anyone's 2 one - two), and read12 the same with
readfloor2_12. Then target16 = max(floor / 0.85, read16 + epilogue) and target12 = max(floor12 / 0.85, read12 +
epilogue + decode), where floor12 counts W at 0.75 of its bytes and decode is compress's decoder over a pure 12-bit
read (Q2: 0.24 / 0.32 / 0.19 / 0.16 us at 6.3 / 12.6 / 28.3 / 50.3 MB). Epilogue, us after the reads: 0.3 at 1 and 8
tokens (the best measured excess of a real kernel over this floor: router's fm at m1 0.31, proj_cta at pooler m8
0.28), 0.5 at 16, 0.8 at 32 (partial sums and x re-read from L2; router's reduction costs 0.6-1.1 us at 32 tokens),
1.5 at 128 and 256 (gemm's tile epilogue: staging 0.77 + stores 0.77 us). Script: `kernels/lab/measure/targets2.py
results/ab_20261028_115427_...json --judge results/okc_check_r12_round1.json` (local; table also in
results/targets2_r12.json). The score lines use the scoreboard's rule: a shape already faster than its target keeps its
time.
Measured (us on the judge's scale; gap = r12 - target):

| layer | tokens | SGLang | r12 (judge) | floor (TASK) | old target | pure read, 16-bit | target, 16-bit | gap | pure read, 12-bit | target, 12-bit | gap at 12 bits |
|---|---|---|---|---|---|---|---|---|---|---|---|
| qkv_gate | 1 | 14.22 | 11.32 | 7.87 | 9.26 | 10.54 | 10.84 | +0.48 | 8.39 | 8.88 | +2.44 |
| o | 1 | 6.67 | 5.30 | 3.50 | 4.70 | 4.89 | 5.19 | +0.11 | 4.06 | 4.68 | +0.62 |
| pooler | 1 | 21.70 | 16.86 | 13.99 | 16.45 | 16.56 | 16.86 | +0.00 | 12.86 | 13.32 | +3.54 |
| unpooler | 1 | 6.99 | 3.72 | 1.75 | 2.95 | 3.29 | 3.59 | +0.13 | 2.86 | 3.40 | +0.32 |
| router | 1 | 10.26 | 3.68 | 1.75 | 2.95 | 3.35 | 3.65 | +0.03 | - | - | - |
| qkv_gate | 8 | 14.42 | 11.38 | 7.90 | 9.29 | 10.83 | 11.13 | +0.25 | 8.75 | 9.24 | +2.14 |
| o | 8 | 6.72 | 5.84 | 3.53 | 4.73 | 5.36 | 5.66 | +0.18 | 4.56 | 5.18 | +0.66 |
| pooler | 8 | 21.46 | 16.73 | 14.02 | 16.50 | 16.32 | 16.62 | +0.11 | 12.66 | 13.12 | +3.61 |
| unpooler | 8 | 6.93 | 4.43 | 1.76 | 2.96 | 3.32 | 3.62 | +0.81 | 2.89 | 3.43 | +1.00 |
| router | 8 | 26.34 | 4.77 | 1.78 | 2.98 | 3.55 | 3.85 | +0.92 | - | - | - |
| qkv_gate | 16 | 13.78 | 11.14 | 7.93 | 9.33 | 10.16 | 10.66 | +0.48 | 8.06 | 8.75 | +2.39 |
| o | 16 | 6.72 | 5.89 | 3.56 | 4.76 | 5.16 | 5.66 | +0.23 | 4.23 | 5.05 | +0.84 |
| pooler | 16 | 21.60 | 17.48 | 14.06 | 16.54 | 16.58 | 17.08 | +0.40 | 12.92 | 13.58 | +3.91 |
| unpooler | 16 | 18.53 | 17.31 | 14.06 | 16.54 | 16.63 | 17.13 | +0.18 | 12.98 | 13.64 | +3.67 |
| router | 16 | 14.74 | 4.86 | 1.81 | 3.01 | 3.22 | 3.72 | +1.14 | - | - | - |
| qkv_gate | 32 | 14.13 | 13.86 | 8.00 | 9.42 | 10.09 | 10.89 | +2.97 | 8.12 | 9.11 | +4.75 |
| o | 32 | 7.02 | 6.79 | 3.62 | 4.82 | 5.56 | 6.36 | +0.43 | 4.71 | 5.83 | +0.96 |
| pooler | 32 | 21.90 | 18.02 | 14.14 | 16.64 | 16.62 | 17.42 | +0.61 | 12.87 | 13.83 | +4.19 |
| unpooler | 32 | 18.77 | 18.68 | 14.14 | 16.64 | 17.18 | 17.98 | +0.70 | 13.43 | 14.39 | +4.29 |
| router | 32 | 15.01 | 5.40 | 1.86 | 3.06 | 3.24 | 4.04 | +1.37 | - | - | - |
| qkv_gate | 128 | 17.09 | 17.30 | 8.42 | 9.91 | 11.74 | 13.24 | +4.05 | 9.57 | 11.26 | +6.04 |
| o | 128 | 7.44 | 7.57 | 3.99 | 5.19 | 6.55 | 8.05 | -0.48 | 5.59 | 7.41 | +0.16 |
| pooler | 128 | 25.22 | 22.72 | 14.64 | 17.22 | 17.67 | 19.17 | +3.55 | 13.94 | 15.60 | +7.12 |
| unpooler | 128 | 19.70 | 19.70 | 14.64 | 17.22 | 17.50 | 19.00 | +0.70 | 14.01 | 15.67 | +4.03 |
| router | 128 | 16.54 | 9.09 | 2.21 | 3.41 | 4.69 | 6.19 | +2.90 | - | - | - |
| qkv_gate | 256 | 19.86 | 19.96 | 9.77 | 11.50 | 12.62 | 14.12 | +5.84 | 10.30 | 11.99 | +7.97 |
| o | 256 | 9.25 | 9.31 | 4.48 | 5.68 | 6.65 | 8.15 | +1.16 | 5.72 | 7.54 | +1.77 |
| pooler | 256 | 30.78 | 30.92 | 17.37 | 20.44 | 19.86 | 21.36 | +9.56 | 16.10 | 20.44 | +10.48 |
| unpooler | 256 | 24.53 | 24.72 | 17.37 | 20.44 | 18.18 | 20.44 | +4.28 | 14.84 | 20.44 | +4.28 |
| router | 256 | 17.63 | 13.80 | 2.68 | 3.88 | 4.94 | 6.44 | +7.36 | - | - | - |

Score if every shape reached (judge's SGLang times, per-load sums, geometric mean):

| case | score | decode 1 | decode 16 | decode 32 | verify 1 | verify 16 | verify 32 |
|---|---|---|---|---|---|---|---|
| r12 today (judge) | x1.302 | 1.464 | 1.330 | 1.224 | 1.758 | 1.126 | 1.034 |
| every shape at its 16-bit target | x1.467 | 1.491 | 1.389 | 1.356 | 1.856 | 1.320 | 1.447 |
| every shape at the bare 16-bit pure read | x1.577 | 1.549 | 1.456 | 1.459 | 1.926 | 1.479 | 1.639 |
| every BF16 shape at its 12-bit target | x1.706 | 1.763 | 1.684 | 1.628 | 2.179 | 1.532 | 1.527 |
| every BF16 shape at the bare 12-bit read | x1.930 | 1.892 | 1.820 | 1.813 | 2.337 | 1.800 | 1.969 |
| (the scoreboard's old targets) | x1.660 | | | | | | |

Conclusion:
- In BF16 the lab cannot reach the board's x1.637: with every shape at its measured target the score is x1.467, and
  even a bare read of every shape's bytes with no compute, no sums and no store gives x1.577. The leader moves fewer
  bytes than BF16 W, or does something we have not measured. At 12 bits with compress's decoder the targets give
  x1.706, so the 12-bit format is the path past x1.637, not an extra.
- The old targets were below what a pure read reaches on 18 of the 20 shapes at 1-32 tokens (unpooler m1: old 2.95, pure
  read 3.29). With the new targets, 11 of the 12 BF16 shapes at 1-16 tokens are within 0.5 us of target already (pooler
  m1 is at it; unpooler m8 is +0.81); their remaining value is in 12 bits (+2.1 to +3.9 us a shape on qkv_gate and
  pooler/unpooler).
- In BF16 the large gaps are the 128-256 token GEMMs (pooler m256 +9.6 us, qkv_gate m256 +5.8, qkv_gate m128 +4.1, pooler
  m128 +3.6, unpooler m256 +4.3), the router at 128/256 (+2.9 / +7.4) and qkv_gate m32 (+3.0, still cuBLAS).
- For the scoreboard: replace the target column with "target, 16-bit" and add "target, 12-bit" for the BF16 layers;
  the line "if every shape reached its target" becomes x1.47 (16-bit) and x1.71 (12-bit). Pooler and unpooler m256 are
  compute-bound at the 85% rule (20.44 us) in both columns, so 12 bits does not lower them.
- Caveats: the epilogue allowances are my judgment from the lab's measurements, not measured floors (0.3 us at 1 and
  8 tokens is what two real kernels already achieve; 0.5-1.5 us at 16-256 tokens is plausible, not demonstrated); the
  absolute values carry the judge's per-shape +/- 0.3 us overhead noise (the gaps do not); at 12 bits the escape list
  is not counted.
Next: decoder cost in the one-shot design for the 6-17 MB shapes (compress's unpooler and o at 1-8 tokens).

## 2026-10-28 12:40 Round 2, Q2 addendum (for compress): in a one-shot kernel the decoder is almost free at 6-17 MB
Hypothesis: when every load is issued first (the floor design at 4-17 MB, Q1), each thread decodes while the other
threads' loads are still arriving, so the decoder's ~1 op per weight should hide better than in the rolling read
(+0.24 / +0.32 us at 6.3 / 12.6 MB, Q2).
Experiment: `kernels/lab/measure/oneshot2.py` (new; module `okc_measure_oneshot2_v1`, kernel `o2_k<KIND, L>`, free to
copy): G blocks x T threads, every thread issues all of its L units first (a 12-bit unit = L01, L23, NN, three 16-byte
loads; a BF16 unit = one load; a block owns L x T units in a row, gemv1's layout), then P = fold only, D = compress's
`dec8` + fold, DF = decoder + split + 2 FFMA per BF16x2 word (x in registers), B / BF = the same on plain BF16. All
G x T x L layouts that cover the buffer with 64-4096 blocks; the best two per kind re-timed interleaved per size (80
replays). results/oneshot2_20261028_120034.json, results/oneshot2_run1.log (55 s, $0.07; 2 one - two 4.51 us).
Measured (judge-style us in this container; each size one interleaved set):

| W | pure read | + decoder | + decoder + 1-token FFMA | BF16 layer: pure read | BF16 + 1-token FFMA |
|---|---|---|---|---|---|
| unpooler m1-8: 8.4 MB, 6.3 MB at 12 bits | 2.75 | 2.78 (+0.03) | 2.88 (+0.13) | 3.10 | 3.10 (+0.00) |
| o: 16.8 MB, 12.6 MB at 12 bits | 4.10 | 4.06 (-0.03) | 4.26 (+0.16) | 4.90 | 5.02 (+0.13) |

Best layouts: 12 bits, 256 x 512 x 1 unit or 512 x 256 x 1 (6.3 MB) and 1024 x 256 x 1 (12.6 MB); BF16 256 x 1024 x 2 or
512 x 512 x 2 (8.4 MB) and 1024 x 512 x 2 (16.8 MB).
Conclusion:
- In the one-shot design the decoder costs nothing measurable (+/- 0.03 us), and the 1-token FFMA work adds 0.13-0.19 us
  whether the weights are 12-bit or BF16.
- So at 1 token on CUDA cores, 12 bits against BF16 is 2.88 vs 3.10 us (-0.22) for the unpooler and 4.26 vs 5.02 us
  (-0.76) for o, before the reduction and store that a real kernel adds to both. The unpooler gains little because a
  6-8 MB read is mostly fixed cost; o gains about 15%.
- For compress's 1-8 token kernels on these two layers: issue every load at kernel start (no loop, no 64-bit trip-count
  arithmetic before the loads), then decode. The decoder then costs about nothing, against 0.2-0.3 us in a rolling loop.
Next: the ab.py `--copies` option (Q4 follow-up), then the round summary.

## 2026-10-28 12:50 ab.py --copies K: one listing averages K weight placements (validated), and the round-2 summary
Hypothesis: if each listing times K deep copies of its prepared state (new placements), rotated over the repetitions,
the placement part of a listing's noise (Q4: sd 2.9% between copies on pooler m256) shrinks by about sqrt(K).
Experiment: `kernels/lab/measure/ab.py --copies K` (new option, default 1 = the old behaviour): after prepare(), K - 1
deep copies of the state (every reachable tensor cloned, a random 1-32 MB pad before each), one graph per copy and
shape, repetition r replays copy r mod K, outputs checked on copy 0. Same command twice, r11_router listed four times:
`ab.py r11_router r11_router r11_router r11_router --only m256:pooler,m256:unpooler,m256:o,m128:qkv_gate,
m128:unpooler,m32:qkv_gate --pairs 20 --copies 4` (results/ab_20261028_120116_...json, 48 s wall) and `--copies 1`
(results/ab_20261028_120135_...json, 39 s wall).
Measured (sd of the four listings' speedups over SGLang, %):

| shape | --copies 1 | --copies 4 |
|---|---|---|
| pooler m256 | 3.31 | 1.86 |
| qkv_gate m128 | 1.38 | 0.55 |
| unpooler m128 | 1.59 | 0.27 |
| qkv_gate m32 | 0.90 | 1.03 |
| o m256 | 0.73 | 0.55 |
| unpooler m256 | 0.40 | 0.50 |
| median over the six | 1.14 | 0.55 |

Conclusion: `--copies 4` halves the listing-to-listing spread on the placement-sensitive shapes for ~25% more wall time
(memory: K copies of every state, ~2.4 GB a listing for r12 at K = 4). For a claim on a cuBLAS-heavy shape,
`ab.py <cand> <cand> r12_round1 r12_round1 --copies 4 --pairs 15` now does about what four listings of each did.
judge.py is the coordinator's: the same change there (clone the state K times after prepare, one graph per copy, rotate)
would make its two-listing claims tighter.

Round 2 summary (measure), for the coordinator:
- Q1, the floor per W size (12:25): on the judge's scale 8.4 MB 3.25 us, 16.8 MB 5.1, 37.7 MB 10.4, 67.1 MB 16.6; at 12
  bits 6.3 MB 2.85, 12.6 MB 4.3, 28.3 MB 8.3, 50.3 MB 12.9. Fixed part ~1.5 us (launch residue ~0.5-0.9, first data
  ~0.4, tail ~0.3-0.8), then 3.7-4.5 TB/s. At 4-17 MB the floor needs every load issued at kernel start: a 64-bit
  per-thread division before the loads costs 0.13-0.45 us. No ld.global variant helps. No 40-60 KB outstanding cap: an
  SM pulls ~120 GB/s with 32 warps and 64 KB in flight.
- Q2, integer work (11:55, 12:40): about one ALU op per decoded weight hides; 3-4 ops cost 0.35-0.8 us on the small
  layers. compress's decoder: +0.16-0.32 us on a rolling read, about +0.0 us in a one-shot kernel. Kernels in
  `intwork.py` (`intw_k`, `dec8`) and `oneshot2.py` (`o2_k`).
- Q3, targets (12:30): table for the scoreboard in that entry. Every shape at its 16-bit target gives x1.467; at the
  bare BF16 read x1.577; every BF16 shape at its 12-bit target x1.706. BF16 alone cannot reach the board's x1.637.
- Q4, placement (12:10): systematic on pooler m256 (a W allocation is fast or slow by up to ~7%, set by its physical
  pages), not r12's doing (four listings each: within 0.6%), not steerable from prepare(); the judge seems to rotate
  7-16 copies of the state already. `--copies` (above) averages it in our harness.
- New tools this round (all in kernels/lab/measure/): intwork.py, oneshot.py, oneshot2.py, readfloor.py and
  readfloor12.py (v1 floors), readfloor2.py and readfloor2_12.py (the floors used for targets), targets2.py, placement.py
  (first run), ab.py --copies. readfloor*.py are diagnostics for ab.py whose output is garbage; never list them as
  candidates.
- Modal this round: 9 runs (stream run 1, intwork, placement, two read-floor ab runs, oneshot, oneshot2, two --copies
  checks), 848 s of container wall time, about $1.10 at $4.54 an hour (plus container start-up), of the $25.
- What I would measure next: (1) one okc check (coordinator's call) of a file whose kernel_fn prints a W data_ptr at
  capture, to confirm that the judge times copies of the state; (2) the epilogue allowances at 8-256 tokens, which are
  judgments: a one-shot read plus the minimal CTA or cluster reduction and the store per token class would turn them
  into measured floors; (3) a wgmma-only microbenchmark of the 128/256-token shapes, to replace the 85% rule there
  with what the tensor pipe reaches judge-style; (4) the per-SM read ceiling above 64 KB in flight with cp.async into
  shared memory; (5) how a 10-11 bit format (the exponent entropy limit is ~10.5 bits) would move the 12-bit targets.

## 2026-10-28 14:00 Round 3, H5: the two L2 partitions are real, but partition-local streaming does not beat the plain read (closed)
Hypothesis (brief H5, coordinator 12:50): the IO account counts ~1.55x as many L2 read sectors as the SMs request even
at 1 token, as if half of every read were homed in the far L2 partition and crossed between the two halves of the chip.
If each SM read only data homed near it, an 8-67 MB stream should run faster. To test it I need the address-to-partition
map, near and far timings, and a view of whether a kernel can use the map when the judge copies the state.
Experiment: four runs, each in one container. Streams are timed judge-style (graph replay after the 1 GiB read, the
container's 2 one - two subtracted), all modes of a size interleaved, 80 replays; d = median of per-replay differences.
1. `kernels/lab/measure/l2part.py` (module okc_measure_l2part_v1). GPCs from thread-block clusters (CTAs of one cluster
   share a GPC; sizes 2-16, union-find). From every SM in turn, after a 1 GiB read, one thread chases 2,048 random
   128-byte lines cold and then warm, clock64 around each `ld.global.cg` (each address depends on the previous value).
   The SMs split by the leading principal component of the centred latency matrix. Then 10 SMs of each group probe all
   524,288 lines of a 64 MiB buffer (line home = lower mean latency), and streams over that buffer from per-CTA granule
   lists: near (each SM reads only data homed on its side), far, mix (half of each) and one-sided (only group A reads).
   results/l2part_20261028_132725.json and .npz, log results/l2part_run1.log.
2. `l2part2.py` (v2): list-free kernels (the near blocks computed from address bits and one bit per page, below), the
   plain floor kernels, and the run-time cost of learning the page bits. results/l2part2_20261028_133936.json.
3. `l2part3.py` (v3): the same with stream.py's loop (issue the next load, then use the oldest). Run 2's loop used a
   value before issuing its replacement and read 64 MiB in ~20 us instead of ~16.5. One packed lookup per SM at start.
   results/l2part3_20261028_134556.json.
4. `l2part4.py` (v4): partition-local grid sweeps. Each group's SMs sweep their own two blocks of every 16 KB chunk in
   address order, so both groups read the same address window at once, like the plain sweep; group and rank come
   from SM bit masks in the parameters, with no table lookup. results/l2part4_20261028_135022.json.
Measured, the hardware (run 1 unless marked):
- The 132 SMs split 66 + 66 by whole GPCs (leading eigenvalue 2.8e9, next 1.8e8). Group A: the GPCs that hold SMs 0-1
  (eight SMs plus the pairs 124-131), 8-9, 10-11 and 12-13 (18 SMs). Group B: those that hold 2-3, 4-5, 6-7 and 14-15,
  plus the pair 122-123. A different H200 will have different floor-swept TPCs, so the map is per chip.
- Cold loads (from DRAM, otherwise idle GPU): 574 cycles when the line is homed near the reading SM, 763-768 when far
  (+190 cycles, +96 ns at 1.98 GHz), the same for both groups. Warm loads (the same SM reading the line again): 318 near,
  324 far. After the first far read a copy of the line sits in the reader's own partition, and that copy is the second
  count behind the IO account's ~1.55x L2 read sectors.
- The map: a line's home is constant over each aligned 4 KB block. It flips with address bits 12, 13, 15, 17 and 19 (98%
  of line pairs l and l xor 2^b) and never with bits 7-11, 14, 16, 18 or 20, and every 2 MiB page shows either page 0's
  pattern or its complement. So home(block) = parity(address bits 12, 13, 15, 17, 19) xor c(page), with one unknown bit
  per physical 2 MiB page. The model fits 97.2-99.8% of probed lines in four buffers (95.5% in one probed from only 8 + 8
  SMs). c(page) changes with the allocation (runs 2 and 3: 11010011... and 01011001...), and 51% / 49% of the lines are
  homed on each side.
- The link between the halves: when only group A's 66 SMs read far data they get 0.76-1.10 TB/s (8-64 MiB), against
  1.08-1.66 TB/s for near data. With both groups reading far data the total is 2.20 TB/s at 64 MiB, i.e. ~1.1 TB/s each way.
Measured, streams (judge-style us; best plain = the fastest of one-shot and rolling grid sweeps in the same container;
territory = each SM pair shares a run of 16 KB chunks; all CIs within +/- 0.1 us):

| MiB (layer) | best plain (run 3) | territory mix | territory near | far | near - mix | near - best plain | sweep mix (run 4) | sweep near | sweep near - sweep mix | sweep near - best plain |
|---|---|---|---|---|---|---|---|---|---|---|
| 6 (unpooler m1-8, 12-bit) | 2.83 | 3.42 | 3.06 | 4.32 | -0.43 | +0.26 | 3.97 | 3.58 | -0.35 | +0.77 |
| 8 (unpooler m1-8; router) | 3.30 | 3.71 | 3.39 | 4.96 | -0.34 | +0.10 | 4.42 | 3.97 | -0.45 | +0.67 |
| 12 (o, 12-bit) | 4.26 | 4.77 | 4.30 | 6.62 | -0.45 | +0.10 | 5.44 | 4.96 | -0.58 | +0.59 |
| 16 (o) | 5.02 | 5.89 | 5.38 | 8.22 | -0.54 | +0.35 | 6.40 | 5.76 | -0.70 | +0.61 |
| 27 (qkv_gate, 12-bit) | 7.81 | 8.45 | 7.97 | 12.66 | -0.45 | +0.22 | 9.06 | 8.54 | -0.51 | +0.64 |
| 36 (qkv_gate) | 9.82 | 10.43 | 9.95 | 16.38 | -0.51 | +0.13 | 11.07 | 10.59 | -0.51 | +0.38 |
| 48 (pooler, unpooler, 12-bit) | 12.54 | 13.60 | 13.01 | 21.82 | -0.56 | +0.45 | 13.79 | 13.28 | -0.61 | +0.35 |
| 64 (pooler, unpooler) | 16.13 | 17.34 | 16.66 | 28.74 | -0.72 | +0.58 | 17.57 | 16.90 | -0.66 | +0.42 |

Territory near with 8 loads in flight was the one exception: -0.21 us against the best plain read at 27 MiB, worse at
every other size. Run 1's list kernels showed the same pattern (near - mix -0.19 to -1.74 us, far +1.4 to +8.2 us).
Run 2, learning c(page) at run time: a probe kernel (one CTA a page, four timed cold loads each) followed by the near
kernel costs +2.1 to +3.7 us over the plain read (+2.1 to +3.1 with programmatic dependent launch); the near kernel
with the bits read from memory instead of a kernel parameter costs +0.48 to +0.61 us (run 3: +0.44 to +0.63). The probe
also misjudged 0-6 of 32 pages per try (median 2), because a single cold load lands on the wrong side of the threshold
~7% of the time.
Conclusion:
- H5 is real at the hardware level. Half of a plain stream's bytes cross between the two halves of the L2, each far load
  waits ~96 ns longer, and one direction of the link carries only ~1.1 TB/s, so a far-only stream takes 50-78% longer
  than the best plain read. Inside one kernel design, reading only near data is 4-11% faster than reading half and half
  (-0.34 to -0.72 us at 6-64 MiB).
- It does not pay here. Every partition-aware kernel I wrote (lists, territories, sweeps) had to learn its SM's group
  before its first load, compute each block address, and give up some of the plain sweep's access order. Those costs
  exceeded the locality gain at every size: 0.1-0.8 us slower than the best plain read. The plain read at 64 MiB already
  reaches 4.16 TB/s with half its bytes crossing, so the link is not what limits our streams.
- On the judge it would cost more. The judge calls prepare() once (r14's log prints compress's per-layer lines once) and
  times `copies` = 4-10 copies of the state (the count falls as the state grows, 12:10), so each copy of W most likely
  lands on new physical pages with new c(page) bits. A kernel would have to learn one bit per 2 MiB page of every W
  (3-32 per layer) for every copy: +0.5 us a call with the bits kept in memory (which also needs a lazy probe the first
  time each copy is seen), +2.1 to +3.7 us with a probe kernel. Held-out weights would not change anything; another
  H200 needs its own SM map (prepare() could measure it in ~0.3 s); other GPU models may hash differently.
- For the lab: no kernel change. The numbers explain the IO account's 1.55x (the near copy, not extra DRAM traffic).
Next: none for H5.

## 2026-10-28 14:05 Round 3, Q2: targets at 11 and 10.5 bits, and the compute part at the measured clock
Hypothesis: below 12 bits a memory-bound target falls by the bytes saved at the marginal rate of a read (4-5 TB/s), so the
score at the targets should rise from ~x1.70 at 12 bits to ~x1.76 at 11 and ~x1.80 at 10.5 bits, if the decoder costs
no more than the 12-bit one. Separately (coordinator 13:45, from gemm 13:30 and 13:37): the H200 holds only 1.59-1.75
GHz under tensor load, while TASK.md's 989 TFLOP/s is 132 SMs x 4,096 FLOP a clock at 1.83 GHz, so the compute part of
the 256-token targets is too optimistic.
Experiment: (a) `kernels/lab/measure/fixedcost.py` set C: read floors of the four W sizes at 16, 12, 11 and 10.5 bits a
weight, every one-shot and rolling layout, interleaved per W size, 60 replays (results/fixedcost_20261028_134506.json;
this container's 2 one - two was 4.22 us, the judge's scale is raw - 4.21). (b) `kernels/lab/measure/targets3.py`
(new, local, no GPU): read_b = read12 (12:30) - slope x (W12 - W_b), with the slope from a line through each W size's
four floors; target_b = max(read_b + epilogue + decode, TASK floor at b bits / 0.85, compute target). Compute target =
0.7 (an empty kernel, Q3 entry below) + 0.5 (first W tile in) + FLOPs / (132 x 4,096 x 1.62 GHz = 876 TFLOP/s) +
epilogue. Epilogues as in 12:30 (0.3 / 0.3 / 0.5 / 0.8 / 1.5 / 1.5 us at 1 / 8 / 16 / 32 / 128 / 256 tokens). Decode =
the 12-bit decoder's measured cost (0.16-0.32 us by size) as a placeholder, because compress has not yet settled a
round-3 format (compress.md's last entry is 12:10). SGLang and r14 times from r14's okc check. Output:
results/targets3_r14.json. (c) The SM clock: profile.py's sm_mhz for r14's kernels (results/prof_20261028_124406_
r14_round2.json), and clock64 / %globaltimer inside judge-style replays (`fixedcost2.py`, results/fixedcost2_
20261028_135535.json).
Why 1.62 GHz: with TMA refills gemm's wgmma loop runs at 94-100% of the per-cycle peak and the chip then holds 1.59-1.64
GHz (700 W limit); the real 128/256-token kernels run 1.70-1.75 GHz at 68-70% per cycle. The clock falls as the tensor
pipe fills, so a kernel near the compute floor will run near 1.6 GHz. Checks at 1.70 and 1.83 GHz are below.
Measured, read floors (judge-style us, best layout):

| W | 16 bits | 12 bits | 11 bits | 10.5 bits | marginal rate |
|---|---|---|---|---|---|
| unpooler m1-8 | 8.39 MB 3.36 | 6.29 MB 2.82 | 5.77 MB 2.72 | 5.51 MB 2.62 | 3.98 TB/s |
| o | 16.78 MB 5.06 | 12.58 MB 4.26 | 11.53 MB 4.00 | 11.01 MB 3.90 | 5.01 TB/s |
| qkv_gate | 37.75 MB 10.10 | 28.31 MB 8.05 | 25.95 MB 7.42 | 24.77 MB 7.22 | 4.48 TB/s |
| pooler, unpooler | 67.11 MB 16.48 | 50.33 MB 12.90 | 46.14 MB 12.00 | 44.04 MB 11.65 | 4.73 TB/s |

The 16- and 12-bit floors agree with 12:25 within 0.1-0.3 us.
Measured, targets (us, judge scale; compute target at 1.62 GHz; bold = compute-bound):

| layer | tokens | SGLang | r14 (judge) | compute target | target 16-bit | target 12-bit | pure read 11-bit | target 11-bit | pure read 10.5-bit | target 10.5-bit |
|---|---|---|---|---|---|---|---|---|---|---|
| qkv_gate | 1 | 14.35 | 10.08 | 1.54 | 10.84 | 8.88 | 7.87 | 8.36 | 7.60 | 8.09 |
| o | 1 | 6.46 | 4.84 | 1.52 | 5.19 | 4.68 | 3.85 | 4.47 | 3.75 | 4.37 |
| pooler | 1 | 21.26 | 13.94 | 1.58 | 16.86 | 13.32 | 11.98 | 12.44 | 11.53 | 11.99 |
| unpooler | 1 | 6.88 | 3.67 | 1.51 | 3.59 | 3.40 | 2.72 | 3.26 | 2.66 | 3.20 |
| router | 1 | 10.34 | 3.59 | 1.50 | 3.65 | - | - | - | - | - |
| qkv_gate | 16 | 14.24 | 11.57 | 2.39 | 10.66 | 8.75 | 7.54 | 8.23 | 7.27 | 7.96 |
| o | 16 | 6.83 | 6.07 | 2.01 | 5.66 | 5.05 | 4.02 | 4.84 | 3.92 | 4.74 |
| pooler | 16 | 21.50 | 15.09 | 2.93 | 17.08 | 13.58 | 12.03 | 12.69 | 11.59 | 12.25 |
| unpooler | 16 | 18.56 | 15.01 | 2.93 | 17.13 | 13.64 | 12.10 | 12.76 | 11.65 | 12.31 |
| router | 16 | 14.88 | 5.11 | 1.78 | 3.72 | - | - | - | - | - |
| qkv_gate | 32 | 14.24 | 14.11 | 3.38 | 10.89 | 9.11 | 7.60 | 8.59 | 7.33 | 8.32 |
| o | 32 | 6.85 | 6.83 | 2.61 | 6.36 | 5.83 | 4.50 | 5.62 | 4.39 | 5.51 |
| pooler | 32 | 22.16 | 18.18 | 4.45 | 17.42 | 13.83 | 11.98 | 12.94 | 11.54 | 12.50 |
| unpooler | 32 | 18.83 | 17.56 | 4.45 | 17.98 | 14.39 | 12.55 | 13.51 | 12.10 | 13.06 |
| router | 32 | 15.33 | 5.77 | 2.15 | 4.04 | - | - | - | - | - |
| qkv_gate | 8 | 14.05 | 10.44 | 1.84 | 11.13 | 9.24 | 8.22 | 8.71 | 7.96 | 8.45 |
| o | 8 | 6.53 | 5.34 | 1.65 | 5.66 | 5.18 | 4.35 | 4.97 | 4.25 | 4.87 |
| pooler | 8 | 21.50 | 14.38 | 2.11 | 16.62 | 13.12 | 11.77 | 12.23 | 11.33 | 11.79 |
| unpooler | 8 | 7.20 | 4.34 | 1.58 | 3.62 | 3.43 | 2.76 | 3.30 | 2.69 | 3.23 |
| router | 8 | 26.16 | 4.50 | 1.54 | 3.85 | - | - | - | - | - |
| qkv_gate | 128 | 17.02 | 15.35 | 8.22 | 13.24 | 11.26 | 9.04 | 10.73 | 8.78 | 10.47 |
| o | 128 | 7.33 | 7.27 | 5.15 | 8.05 | 7.41 | 5.38 | 7.20 | 5.28 | 7.10 |
| pooler | 128 | 25.33 | 22.45 | 12.51 | 19.17 | 15.60 | 13.05 | 14.71 | 12.61 | 14.27 |
| unpooler | 128 | 20.02 | 20.00 | 12.51 | 19.00 | 15.67 | 13.12 | 14.78 | 12.68 | 14.34 |
| router | 128 | 16.16 | 7.72 | 3.31 | 6.19 | - | - | - | - | - |
| qkv_gate | 256 | 19.90 | 19.94 | 13.73 | 14.12 | **13.73** | 9.77 | **13.73** | 9.51 | **13.73** |
| o | 256 | 9.60 | 9.34 | 7.60 | 8.15 | **7.60** | 5.51 | **7.60** | 5.41 | **7.60** |
| pooler | 256 | 31.30 | 29.50 | 22.31 | **22.31** | **22.31** | 15.22 | **22.31** | 14.77 | **22.31** |
| unpooler | 256 | 24.03 | 23.88 | 22.31 | **22.31** | **22.31** | 13.95 | **22.31** | 13.51 | **22.31** |
| router | 256 | 17.12 | 10.10 | 3.93 | 6.44 | - | - | - | - | - |

Score if every shape reached its target (judge's SGLang times; a shape already faster keeps its time):

| case | score | decode 1 | decode 16 | decode 32 | verify 1 | verify 16 | verify 32 |
|---|---|---|---|---|---|---|---|
| r14 (judge) | x1.394 | 1.641 | 1.438 | 1.239 | 1.934 | 1.179 | 1.099 |
| 16-bit targets | x1.527 | 1.645 | 1.516 | 1.376 | 2.005 | 1.324 | 1.390 |
| 12-bit targets | x1.684 | 1.751 | 1.699 | 1.640 | 2.167 | 1.534 | 1.408 |
| 11-bit targets | x1.759 | 1.846 | 1.800 | 1.732 | 2.282 | 1.601 | 1.408 |
| 10.5-bit targets | x1.800 | 1.898 | 1.855 | 1.782 | 2.344 | 1.640 | 1.408 |
| 11-bit, decoder +0.2 / +0.5 us a shape over the 12-bit one | x1.731 / x1.693 | | | | | | |
| 10.5-bit, decoder +0.2 / +0.5 us | x1.769 / x1.727 | | | | | | |
| 12-bit with the compute part at 1.70 / 1.83 GHz | x1.694 / x1.708 | | | | | 1.534 | 1.457 / 1.531 |

Clocks: under ncu, r14's memory-bound kernels at 1-32 tokens report 1.78-1.81 GHz and its 128/256-token GEMMs 1.71-1.79
GHz, but measured inside judge-style replays with clock64 / %globaltimer (sum of cycles over sum of ns, all CTAs) an 8
MiB one-shot read runs at 1,968 MHz, a 64 MiB rolling read at 1,971-1,976 MHz and an idle spin at 1,974 MHz (20 replays
each, all within 1,963-1,979). So streams run at the full clock in the judge's conditions; ncu's lower readings come
from its own replay conditions, and only tensor-heavy kernels throttle (gemm's 1.59-1.75 GHz).
Conclusion:
- With the compute part at the measured clock, the score at the 12-bit targets is x1.684, not x1.71. Pooler and unpooler
  at 256 tokens are compute-bound at any width (22.31 us; the old target was 20.44), qkv_gate m256 becomes compute-bound
  at 12 bits (13.73, was 11.99), and o m256 moves from 7.54 to 7.60. Every other target is unchanged. The board's x1.637
  is 97% of x1.684.
- Below 12 bits the memory-bound targets fall by 0.1-0.9 us a shape at 11 bits and 0.2-1.3 us at 10.5 bits, which gives
  x1.759 and x1.800 if the decoder costs what the 12-bit one does. The gain is fragile: 0.2 us more decoding per shape
  removes ~40% of the 11-bit gain (x1.731) and 0.5 us removes nearly all of it (x1.693). For compress: an 11-bit decoder
  has to stay within ~0.2 us of the 12-bit decoder on the 6-17 MB layers, which round 2's Q2 entry puts at about one
  extra integer op per weight. Otherwise keep 12 bits there and use the smaller format only on qkv_gate and
  pooler/unpooler, where the read saves 0.6-0.9 us at 11 bits.
- The memory-bound targets need no clock correction: they come from measured reads, and reads run at the full clock.
- For the scoreboard: results/targets3_r14.json holds target16, target12, target11, target10.5, the bound and the score
  lines per shape (rebuild with `python3 kernels/lab/measure/targets3.py --json ...`; `--clock`, `--decode-extra`).
Next: the decode cost of compress's round-3 format, once settled, in the one-shot and rolling designs (as in 12:40).

## 2026-10-28 14:10 Round 3, Q3: the fixed cost of a 1-token read, and which parts a kernel can move
Hypothesis (brief): between a pure read's judge-style time and its bytes at full bandwidth lie ~1.5-2 us of launch,
first byte, a tail when SMs finish unevenly, and completion. A kernel might shorten the first byte with fewer, larger
loads at the start and the tail with balanced work.
Experiment: three runs, all judge-style, every set interleaved, 80 replays, d = median per-replay difference with a
bootstrap 95% CI.
1. `kernels/lab/measure/fixedcost.py` (module okc_measure_fixedcost_v1, plus okc_measure_fcimm_v1_<address>, compiled
   after the buffers exist so that the buffer address and slice size are immediates and the kernel reads no parameter
   before its loads). Set A, kernels without bandwidth: empty kernels of several shapes, with 200 KB of shared memory,
   in clusters; a branch on a pointer parameter; chains of 1, 2 and 4 dependent cold loads; graphs of two and three
   empty kernels. Set B, an 8 MiB one-shot read (the 1-8 token unpooler and the router): nine layouts, shared memory,
   clusters, stores, an immediate address, and a second kernel after it, plain or with programmatic dependent launch
   (PDL); per-CTA phases. results/fixedcost_20261028_134506.json, log results/fixedcost_run1.log.
2. `fixedcost2.py` (v2): one-shot reads of 0.25-16 MiB beside an empty kernel and one cold load, and the clocks of the
   Q2 entry. results/fixedcost2_20261028_135535.json.
3. `fixedcost3.py` (v3): what separates a 0.25 MiB read from one cold load. results/fixedcost3_20261028_135913.json.
   Its instruction-fetch probe failed (ptxas placed both clock reads together and every case read 2 cycles), so
   nothing below rests on it.
Absolute judge-style values move by up to ~0.35 us between containers with their 2 one - two (4.22, 4.74 and 4.32 us
in these three runs); differences inside one container do not.
Measured, set A (run 1; d against an empty kernel of one 32-thread CTA, 0.70 us):

| kernel | judge-style us | d |
|---|---|---|
| empty, 132 x 1,024 | 0.70 | +0.00 [+0.00, +0.03] |
| empty, 512 x 256 | 0.93 | +0.22 [+0.19, +0.24] |
| empty, 2,048 x 256 / 4,096 x 128 | 1.70 / 3.01 | +0.99 / +2.30 |
| empty, 132 x 1,024 with 200 KB shared memory | 0.61 | -0.10 [-0.10, -0.02] |
| empty, 512 x 256 in clusters of 2 / 8 | 1.06 / 0.83 | +0.35 / +0.13 |
| branch on a pointer parameter, 512 x 256 | 0.83 | +0.13 (the empty 512 x 256: +0.22) |
| 1 / 2 / 4 dependent cold loads, one thread | 1.02 / 1.41 / 2.08 | +0.32 / +0.83 / +1.41 |
| one cold load, address immediate | 0.83 | +0.13 [+0.13, +0.24] |
| torch add_ (the judge's own probe kernel) | 1.02 | +0.32 |
| two / three empty kernels in one graph | 1.28 / 2.34 | +0.74 / +1.63 |

Measured, set B (run 1; 8 MiB one-shot; d against 512 x 256 x 4 loads, 3.46 us):

| variant | judge-style us | d |
|---|---|---|
| 132 x 1,024 x 4 (one equal slice an SM) | 3.49 | +0.06 [+0.03, +0.11] |
| 264 x 512 x 4 / 528 x 256 x 4 / 128 x 1,024 x 4 (4 SMs idle) | 3.55 / 3.52 / 3.52 | +0.08 / +0.06 / +0.10 |
| 1,024 x 256 x 2 / 2,048 x 256 x 1 / 256 x 256 x 8 | 3.49 / 3.46 / 3.52 | +0.00 / -0.02 / +0.10 |
| 4,096 x 128 x 1 | 4.06 | +0.64 [+0.61, +0.67] |
| 48 KB shared memory / 132 x 1,024 x 4 with 200 KB | 3.55 / 3.68 | +0.10 / +0.26 [+0.19, +0.32] |
| clusters of 2 / 4 | 3.46 / 3.62 | +0.00 / +0.18 [+0.13, +0.21] |
| one 16-byte store a CTA (8 KB out) / one a thread (2 MiB out) | 3.46 / 3.97 | +0.05 [+0.00, +0.10] / +0.51 |
| address and slice size immediate | 3.42 | +0.03 [-0.03, +0.06] |
| then a second kernel (8 CTAs sum the 8 KB of partials) / the same with PDL | 4.70 / 4.51 | +1.28 / +1.06 |

Phases (%globaltimer ticks every 256 ns on this GPU, so they are coarse): up to 1,024 CTAs, all CTAs start within
0.26-0.51 us, first data arrives 0.51 us after the first start, the last CTA ends at 2.82 us, and per-SM finish times
spread 0.26 us; judge-style time minus that span is 0.70-0.83 us, the empty kernel's cost.
Measured, the small end (run 2; in that container an empty kernel scores 0.35 and one cold load 0.72):

| MiB | 0.25 | 0.5 | 1 | 2 | 3 | 4 | 6 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|---|---|---|---|
| one-shot read, judge-style us (best of 256 x 4 and 512 x 2 a CTA) | 1.34 | 1.36 | 1.47 | 1.79 | 2.02 | 2.21 | 2.85 | 3.23 | 4.16 | 5.04 |

From 2 MiB up the reads lie on 1.33 us + MB / 4.52 TB/s within 0.1 us. Below 0.5 MiB they stay at ~1.35, 0.62 us
above one cold load, although such a read needs almost no bandwidth.
Measured, what that 0.62 us is (run 3; d against one cold load in one thread, 1.12 us in that container):

| kernel | d |
|---|---|
| empty | -0.38 [-0.45, -0.26] |
| 64 CTAs, one cold load each, all in one 2 MiB page / each in its own page | +0.26 [+0.22, +0.40] / +0.29 [+0.24, +0.32] |
| the 0.25 MiB read's code and grid, every warp reading the same 512 bytes | +0.10 [+0.10, +0.26] |
| the same, only thread 0 of each CTA loading (256 distinct cold lines) | +0.42 [+0.38, +0.45] |
| the 0.25 MiB read (2,048 distinct cold lines) | +0.51 [+0.32, +0.54] |
| the 8 MiB read | +2.37 [+2.30, +2.43] |

Conclusion: the ~1.6 us of fixed cost in a one-shot 8 MiB read (3.46 us judge-style in run 1, 1.82 us of bytes at
4.6 TB/s) breaks down as follows.
- Launch and completion, ~0.7 us: what the judge's subtraction leaves of any kernel (an empty kernel scores 0.67-0.70,
  the judge's own probe kernel 1.02). No kernel reduces it. A kernel can add to it: more than ~1,024 CTAs (+0.64 us at
  4,096 in the read), clusters of 4 (+0.18; clusters of 2 cost nothing in the read), a 200 KB shared-memory request
  (+0.19 to +0.26).
- The first byte, one DRAM round trip, ~0.35 us; each further dependent load costs another 0.33-0.39. A kernel can only
  lengthen it, by making its first load wait for something: a table or mask in memory (+0.5 us in the H5 runs), a
  64-bit division (+0.13-0.45, 12:25). A pointer held in a kernel parameter costs nothing measurable in a real read.
- The opening burst, ~0.4-0.6 us: touching many cold DRAM lines at once costs more than touching one, even with no
  bandwidth involved (64 lines +0.26 us, 256 lines +0.42, 2,048 lines +0.51). It is not the code, the CTA count or the L2
  requests (the same kernel reading one 512-byte region: +0.10), and not TLB misses (64 pages instead of one: +0.03). My
  reading, not verified at the DRAM level: many row activations at once queue in the banks. Any read of 0.25 MiB or more
  pays it, and the only way to pay less is to touch fewer lines, i.e. fewer bytes.
- The transfer then runs at 4.5-4.6 TB/s, and no layout changes it: one equal slice per SM, 512 CTAs on 132 SMs (16 SMs
  with 3, 116 with 4), and 1, 2, 4 or 8 loads a thread all land within 0.1 us. Fewer, larger loads at the start do not
  help, and the tail is not SM imbalance (per-SM finish times spread 0.26 us, and balancing them changes nothing).
- Completion: an 8 KB output store costs nothing measurable (+0.05); 2 MiB of stores +0.51. A second kernel costs +1.28
  us, or +1.06 with PDL (PDL saves 0.22). That is H3's price for a split-k sum kernel.
So a kernel cannot shorten any part of the fixed cost; it can only avoid adding to it: issue the loads first with
nothing to wait for, stay at or below ~1,024 CTAs, use clusters of 4 or more and large shared memory only where they
pay for themselves, and keep each shape to one kernel. On the 1-8 token shapes the remaining lever is bytes (Q2).
Next: nothing further here.

## 2026-10-28 14:15 Round 3 summary (measure)
- H5, L2 partitions (14:00): real at the hardware level and closed for this problem. The SMs split 66 + 66 by GPC; a 4 KB
  block's home is parity(address bits 12, 13, 15, 17, 19) xor one bit per physical 2 MiB page; far cold loads take +96
  ns; the link between the halves carries ~1.1 TB/s each way, so far-only streams take 50-78% longer than the plain
  read. Near-only streams beat half-and-half by 4-11% inside one kernel design, but every partition-aware kernel stayed
  0.1-0.8 us slower than the plain read, and on the judge each state copy has new page bits that cost >= 0.5 us a call
  to learn. The IO account's 1.55x L2 read sectors is the near copy of far lines, not extra DRAM traffic.
- Q2, targets (14:05): with the compute part at the measured clock (1.62 GHz under full tensor load, 876 TFLOP/s) the
  12-bit targets give x1.684 (was x1.71): pooler/unpooler m256 are compute-bound at 22.31 us, qkv_gate m256 at 13.73
  from 12 bits down. At 11 bits x1.759, at 10.5 bits x1.800, if the decoder costs what the 12-bit one does; +0.2 us of
  extra decode a shape gives x1.731 / x1.769, +0.5 us x1.693 / x1.727. Table and score lines in results/targets3_r14.json.
  Memory-bound kernels run at the full 1.97 GHz in judge-style replays (ncu's 1.78-1.81 GHz is a profiling artifact);
  only tensor-heavy kernels throttle. compress's round-3 format is not settled yet, so its own line is still open.
- Q3, fixed costs (14:10): ~0.7 us launch and completion (no kernel moves it), ~0.35 us first DRAM round trip, ~0.4-0.6
  us opening burst of cold lines, then ~4.6 TB/s. Grid shape, balance, loads per thread, a parameter pointer and an 8 KB
  output do not move it; >1,024 CTAs, clusters of 4, 200 KB of shared memory, dependent loads before the first load,
  2 MB of stores and a second kernel (+1.28 us, +1.06 with PDL) add to it.
- On my profile.py (harness/, so a note only): its ncu pass flushes the caches before every kernel (10:05), which tile
  (14:00) showed inflates the DRAM bytes of a graph's second kernel; for multi-kernel shapes take DRAM bytes from tile's
  warm_dram.py and times from the nsys pass. Its sm_mhz also reads ~1.8 GHz for streams that run at 1.97 GHz in
  judge-style replays (Q2 entry), so read clocks from in-kernel stamps.
- New tools (kernels/lab/measure/): l2part.py, l2part2.py, l2part3.py, l2part4.py (partition probes and streams),
  fixedcost.py, fixedcost2.py, fixedcost3.py (fixed costs, floors at 11 and 10.5 bits, clocks), targets3.py (targets).
- Modal this round: 7 runs, 550 s of wall time in all (76, 72, 124, 65, 67, 82, 64 s), about $0.70 at $4.54 an hour,
  of the $25.
- What I would measure next: (1) the decode cost of compress's sub-12-bit format in one-shot and rolling reads once it
  is settled, which decides whether 11 bits pays on the 6-17 MB layers; (2) the one okc check that prints a W data_ptr
  at capture (parked since 12:10), to confirm that the judge copies the state; (3) whether a kernel can trim the
  opening burst by ordering its first wave of loads by DRAM row (the plain grid sweep's lead over per-CTA territories in
  the H5 runs hints that row order matters).

## 2026-10-29 15:35 Round 4, Q1a: what the judge does with copies, read from its own records (no GPU)
Hypothesis: the judge's setup record (`copies: 4` for r14-r17, 16 for SGLang, `prepare_pad`) means it prepares once,
keeps `copies` copies of the state and rotates them between replays. If so, the per-run times (60 per shape and side
in every record) should repeat with the rotation's period, and SGLang's per-shape times should vary less from run to
run than in our single-copy harness.
Experiment: the nine okc check records (results/okc_check_r10_cluster ... r17f_round3.json), analysed locally (scripts
in my scratchpad; the tools that matter are now harness/judge2.py and kernels/lab/measure/merge_null.py).
Measured:
- Rotation per pair, not per repetition. After removing the order (even/odd) means, the correlation between run r and
  run r + L, averaged over the 30 shapes, at the lags where pair i and pair i + L/2 use the same copy (L a multiple of
  2 x copies) against all other lags (2 x copies +- 1 left out):

| record | copies (ours) | same-copy lags | r at them | r elsewhere (sd) | SGLang (16): r at lag 32 | elsewhere |
|---|---|---|---|---|---|---|
| r10 / r11 | 10 | 20, 40 | +0.068 / +0.036 | -0.022 / -0.015 (0.03) | +0.113 / +0.143 | -0.02 |
| r12 | 7 | 14, 28, 42 | +0.131 | -0.030 (0.035) | +0.075 | -0.01 |
| r13 | 5 | 10, 20, 30, 40 | +0.028 | -0.027 (0.036) | +0.153 | -0.02 |
| r14 / r15 / r15f / r16f / r17f | 4 | 8, 16, 24, 32, 40 | +0.055 / +0.054 / +0.034 / +0.057 / +0.028 | -0.03 (0.03-0.05) | +0.037 / +0.118 / +0.128 / +0.135 / +0.103 | -0.02 |

  Pooled: ours +0.052 at same-copy lags vs -0.025 (sd 0.035) elsewhere, z = 13; SGLang +0.111 vs -0.017, z = 10. SGLang's
  lag 16 (copy + 8 under per-pair rotation, the same copy under per-repetition rotation) averages -0.03: so the copy
  advances once per pair (both orders of a pair replay the same copy), copy = pair mod copies.
- prepare() runs once: compress's per-layer lines appear once in every judge log. `prepare_pad` is new every run
  (0.29-31.96 MB, always a multiple of 512 B): a random pad allocated before prepare.
- copies = min(16, 4 GiB / state bytes): judge2.py's smoke run measured r17f's state at 964.7 MB in 45 storages
  (4 GiB / 964.7 MB = 4.45 -> 4, the record's 4) and SGLang's at 205.5 MB (20.9 -> capped at 16). Older entries: next entry.
- Placement averaging shows on SGLang (identical code in every run): its raw per-shape median varies across the nine
  judge runs by sd 0.115 us (median shape, 0.73%), across our 7 full judge.py containers by 0.242 us (1.45%); the
  placement-sensitive cuBLAS shapes most of all: pooler m256 0.32 vs 0.75 us, unpooler m128 0.09 vs 0.50, pooler m32
  0.06 vs 0.41, pooler m1/m8/m16 0.09-0.10 vs 0.33-0.36. Our containers also read SGLang's raw times +0.23 us higher
  (median shape; pooler m128 +0.99, qkv_gate m1 +0.67).
- The statistic: the judge's paired_ratio is the median over the 30 pairs of sqrt(ratio_2i x ratio_2i+1), with ratio =
  (SGLang - ov) / (ours - ov): it reproduces every record to 3e-6. judge.py's (sum of the pair's times) is off by up to
  7e-4. SGLang's time = median(runs) - ov, ours = that / paired_ratio, score = geometric mean over loads: exact.
- Fresh weights every run (compress's qkv_gate escape count 2514-2687 across the judge logs; 2661 with our seed 5151)
  and fresh 63-bit input seeds. The gate (cold L2) takes 298-300 us on the judge; our 1 GiB torch.sum takes 261 us.
- The judge's run-to-run noise on identical code (109 shape pairs from r14->r15, r15->r15f, r15f->r16f, r16f->r17f,
  changed shapes left out): 0.208 us a shape a run (2.9%), of which the overhead estimate 2 one - two moves 0.217 us and
  our raw median only 0.118 us (they partly cancel). Within one judge run the per-shape ov has sd 0.155-0.19 us across
  shapes, around a run mean of 3.90-4.13 us. Our judge.py: the same estimator, the same noise (sd 0.22 us between its
  ov and the judge's, shape by shape).
- The brief's three disagreements are mostly that estimator. rkq on router m128 (r15, r15f, r16f, r17f): judge us 8.35 /
  7.58 / 8.19 / 8.44, raw 12.29 / 12.00 / 12.06 / 12.29 (spread 0.29), ov 3.97 / 4.42 / 3.90 / 3.84 (spread 0.58): the
  7.58 is r15f's high ov. gm_r6 on pooler m128, 21.73 (r16f) vs 22.01 (r17f): raw 25.94 vs 26.10 (+0.16), ov 4.16 vs
  3.94 (-0.22). unpooler m128 r15f -> r16f +0.68 us: raw +0.35, ov -0.32. Our judge.py run of r17f (coordinator 18:44,
  two listings) against the judge's r17f, per shape: mean +0.17 us (our raw +0.16, ov -0.02), sd 0.35 us.
- Re-scoring each judge record with one run-wide ov (the median of its 30 per-shape values) moves the score by -0.40%
  to +0.15%: r17f x1.4078 -> x1.4055 (x1.4022 with 2 med(one) - med(two)), r15f x1.4009 -> x1.4019, r16f x1.4006 ->
  x1.3993. So ~0.1-0.4% of any one judge score is the per-shape ov draw.
Conclusion: the judge prepares once (after a random 0-32 MB pad), keeps min(16, 4 GiB / state) copies of each side's
state, and replays copy (pair mod copies) for both orders of a pair: 4 placements for us, 16 for SGLang, averaged inside
every shape's median. judge.py times one placement of each side, with sums instead of the geometric pair statistic.
The larger source of disagreement, though, is not copies: the judge's own per-shape overhead estimate carries ~0.17 us
of noise per shape per run, which is the biggest part of its 0.21 us run-to-run noise on identical code, moves 5-8 us
shapes by 3-6%, and moves a whole score by 0.1-0.4%. judge.py has the same estimator, drawn independently per listing.
Next: harness/judge2.py (written; smoke run results/j2_20261029_154042_r17f_round3+r17f_round3@1.json) does the
judge's copies, pads, pair rotation and statistic, interleaves listings, and also reads with one container-wide ov.
Running: r17f x 12 listings (6 at 4 copies, 6 at 1) against the judge's r17f record, and the state sizes of r10-r16.

## 2026-10-29 15:41 Round 4, Q1b: copies = min(16, floor(4 GiB / state bytes)) fits all nine judge records
Hypothesis (15:35): the judge's copy count is a 4 GiB budget over the state's bytes, capped at 16.
Experiment: `harness/judge2.py r10_cluster r11_router r12_round1 r13_round2 r14_round2 r15_round3 r15f_round3
r16f_round3 --sizes` (pad, load, prepare, distinct CUDA storages reachable from the state through dicts/lists/tuples,
one deepcopy) -> results/j2s_20261029_154224_...json, log results/j2_sizes_r10_r16.log (55 s wall, ~$0.07); r17f and
SGLang from the 15:40 smoke run.
Measured:

| file | state MB (storages) | 4 GiB / state | judge's copies |
|---|---|---|---|
| SGLang | 205.5 (7) | 20.9 -> 16 (cap) | 16 |
| r10_cluster, r11_router | 412.1 (15) | 10.42 | 10 |
| r12_round1 | 600.8 (20) | 7.15 | 7 |
| r13_round2 | 741.1 (31) | 5.80 | 5 |
| r14_round2 | 883.3 (39) | 4.86 | 4 |
| r15_round3, r15f_round3 | 917.2 (41) | 4.68 | 4 |
| r16f_round3, r17f_round3 | 964.7 (45) | 4.45 | 4 |

All nine match; the records bound the budget to 4.21-4.42 GB, and 4 GiB = 4.295 GB sits inside. A deepcopy allocates the
state's bytes again (prepare's own allocation equals the state: no hidden tensors outside it).
Conclusion: the judge's copies count is min(16, floor(4 GiB / state bytes)). r17 is 109 MB below the step to 3 copies
(1,073.7 MB); a merge that adds 110 MB or more (one more packed copy of pooler or unpooler W is 67 MB, a 12-bit copy
50 MB) gets 3 copies on the judge, 2 above 1,431.7 MB: no bias, only fewer placements averaged in each judge run.
judge2.py uses this rule by default (`name@K` overrides).
Next: the r17f x 12 run against the judge's record.

## 2026-10-29 15:47 Round 4, Q1c: judge2.py on r17f, 12 interleaved listings (6 at the judge's 4 copies, 6 at 1)
Hypothesis: with the judge's protocol (16 SGLang copies, 4 of ours rotated per pair, geometric pair statistic, pads,
fresh weights) our readings of r17f should sit closer to the judge's r17f record shape by shape than judge.py's, and a
4-copy listing should vary less between listings than a 1-copy listing (placement averaged).
Experiment: `harness/judge2.py r17f_round3 r17f_round3@1 (x6, alternating) --pairs 30 --judge-seeds --cmp
results/okc_check_r17f_round3.json` -> results/j2_20261029_154337_...json, log results/j2_run1_r17f_x12.log (129 s
wall, ~$0.20). All 12 listings pass the nine tests and every checked replay. Analysis: `kernels/lab/measure/
merge_null.py <json> --cmp ...` (new) and two scratch scripts (copy-by-copy and first/second repetition of a pair).
Measured:
- Container: gate 265 us (judge 298-300), container-wide ov 4.224 us, per-shape ov sd 0.163 us (judge 0.155-0.19).
  This GPU is fast: every listing reads 0.36-0.45 us a shape below the judge's r17f (scores x1.427-1.438 against the
  judge's x1.4078; SGLang qkv_gate m1 13.89 vs 14.43). The coordinator's judge.py container (18:44) read +0.17 us.
- Shape pattern against the judge's r17f (sd over the 30 shapes of ours - judge): judge2 single listings 0.30-0.36 us
  (fixed ov 0.28-0.34), mean of 6 listings 0.28-0.34; judge.py (18:44, 2 listings) 0.35. The judge's own run-to-run
  noise is 0.21 us a shape (15:35), and GPU-to-GPU differences add per-shape offsets, so one judge record cannot tell
  the two protocols apart at this level; neither tool predicts a judge run's shapes better than ~0.3 us.
- 4 copies vs 1 (same container, interleaved, fixed ov): score x1.4312 (mean of 6) vs x1.4360: -0.33%, 3.8 standard
  errors. Raw medians +0.22% a shape on average, most on the small shapes (unpooler m1 +1.9%, router m8 +1.1%, o m1 /
  m8 / m32 +0.7-0.9%). The deep copies are not slower than the prepared original (copies 1-3 vs copy 0: -0.18%).
- It is reuse distance. The first repetition of a pair replays a copy last used 2 x copies - 1 repetitions earlier,
  the second the copy just used. First minus second: 1-copy listings -0.20% (se 0.06; the odd repetitions follow
  judge2's every-4th check), 4-copy listings +0.21% (se 0.05), SGLang's 16 copies +0.97% (se 0.16). Net of the
  1-copy baseline: a copy unused for 7 repetitions x 13 graphs replays ~0.4% slower, one unused for 31 x 13 ~1.2%.
  On the judge (one listing; between two uses of our copy: 3 other copies of ours and 8 of SGLang's) the same
  first-minus-second averages +0.04% for us and +0.19% for SGLang over the nine records (r15f's SGLang +1.04% alone):
  its reuse distances are short enough to keep the copies warm. My guess for the mechanism is the GPU TLB (W's 2 MB
  page translations evicted by the other listings' pages, while the 1 GiB gate reuses the same 512 pages); not tested.
- Between-listing sd of the log score: 1 copy 0.125% (30 pairs) / 0.174% (first 15 pairs); 4 copies 0.187% / 0.208%.
  At 1 copy nearly all of it is pair sampling (0.174 / sqrt 2 = 0.123): interleaved listings of r17 differ by little
  else. Per shape, 4 copies do shrink the listing spread on 22 of 30 shapes (pooler m256 0.21 vs 0.72%, pooler m32
  0.23 vs 0.51, qkv_gate m256 0.30 vs 0.60, o m128 0.42 vs 1.52), but the cold-copy mixture adds sampling noise.
- judge ov vs fixed ov: the same listing spread (0.125 / 0.125%, 0.187 / 0.189%): judge2 measures 2 one - two once per
  shape for all listings, so it cancels between listings; judge.py measures it per listing, so there it does not.
Conclusion: the judge's copies are now replicated (and validated: copies count, rotation, statistic), but the closest
replica of a judge run is one listing per container. Many interleaved listings at the judge's copy count put the copies
at reuse distances the judge never has, which costs ~0.3% of score. For merge decisions, interleaved listings at 1
copy are both closer to the judge's (warm) state and the least noisy: 0.125% per listing at 30 pairs, almost all of it
pair sampling, so more pairs is the cheap lever. The judge.py listing spread of 0.58% (16 same-file pairs in the
coordinator's and researchers' runs) is mostly time drift between sequential listings: both halves of a run move
together (18:44: r17f -1.37%, r16f -1.19%, r15f -0.43% between halves).
Next: the merge test's power on a known handicap (r17 + one extra elementwise kernel on qkv_gate m17-32,
kernels/lab/measure/r17_hc.py, ~-0.28%), 4 listings each at 1 copy and 60 pairs, in two containers (running).

## 2026-10-29 15:53 Round 4, Q2a: a known -0.39% handicap in two containers: the score difference is unreliable, the changed shapes are not
Hypothesis: interleaved listings at 1 copy carry ~0.125% per listing (15:47), so 4 listings each of r17 and of r17 with
a known handicap should read the handicap within +-0.18% (95%) in any container.
Experiment: `kernels/lab/measure/r17_hc.py` = r17_round3 verbatim + one extra elementwise kernel (out.add_(0)) on
qkv_gate at 17-32 tokens; `harness/judge2.py lab/measure/r17_hc r17_round3 (x4, alternating) --copies 1 --pairs 60` in
two containers -> results/j2_20261029_154843_...json (log results/j2_run2_hc_vs_r17_c1.log, 95 s) and
results/j2_20261029_154850_...json (log ..._run3_..., 100 s); ~$0.25 together. All 16 listings 9/9 and every check.
Measured (fixed ov; share = the shape's weight in the score, t_s / T_load / 6):

| container | whole-score difference, hc - r17 | qkv_gate m32 hc vs r17 | its contribution | the 29 unchanged shapes | per-listing sd of score |
|---|---|---|---|---|---|
| B | -0.46% | 14.86 vs 13.43 us (+10.11% +- 0.43) | -0.380% +- 0.032 | -0.079% +- 0.309 | 0.21% |
| C | -0.01% | 14.64 vs 13.19 us (+10.41% +- 0.70) | -0.389% +- 0.051 | +0.381% +- 0.236 | 0.26% |

(+- = 95% from the spread between listings.) The extra kernel costs 1.43 / 1.45 us here, a little more than the 1.1-1.3 us of
a tiny kernel (14:10). The listing-to-listing noise is placement luck shared by many shapes of one listing: a listing
reads +-0.2-0.6% on the mean of its 29 identical shapes, with 31-66% of them slower than the across-listing mean; the
last-prepared listing (#8, r17, prepared just before SGLang) was the slowest in both containers (+0.38%, +0.58%).
Conclusion: the plain score difference of 4 vs 4 listings missed a -0.39% change completely in one container out of two
(-0.01%): the placement noise of 29 unchanged shapes (+0.38% here) swamps it, and its size varies by container (per-listing
sd 0.11-0.26% in three containers, not the 0.125% of the first). Restricted to the shape whose code changed, the
same data read -0.380% +- 0.032 and -0.389% +- 0.051: the change itself replicates across containers to 0.01% of score.
So a merge test should sum the per-shape changes over the shapes the candidate routes differently, and use the rest
only as a control. judge2.py now does this (`restricted merge test`): it records every listing's dispatch config per
shape (CONFIG.get((layer, m)) or default(m, layer)) and takes the changed shapes from where the configs differ
(or --changed). Also new: --order shuffle (a random order per pair, reversed in its second repetition).
Next: the same handicap at the judge's 4 copies with shuffled orders, and r16f vs r15f, where judge.py and the judge
disagreed on pooler m128 (gm_r6 vs tl_r3): which does the restricted test at 4 copies side with? (Both running.)

## 2026-10-29 15:56 Round 4, Q2b: the restricted merge test at the judge's 4 copies: the handicap in a third container, and r16f vs r15f
Hypothesis (15:53): summed over the shapes whose dispatch config differs, a change replicates across containers to a few
hundredths of a percent of score, at 4 copies too, and with shuffled replay orders the control (unchanged shapes)
stays within its noise.
Experiment: `harness/judge2.py lab/measure/r17_hc r17_round3 (x4, alternating) --copies 4 --pairs 40 --order shuffle
--changed m32:qkv_gate` -> results/j2_20261029_155446_...json (log results/j2_run4_hc_vs_r17_c4_shuffle.log, 108 s);
`harness/judge2.py r16f_round3 r15f_round3 (x4) --copies 4 --pairs 40 --order shuffle` (changed shapes found from the
configs) -> results/j2_20261029_155445_...json (log results/j2_run5_r16f_vs_r15f_c4.log, 104 s). ~$0.27 together.
All listings 9/9 and every check.
Measured (fixed ov; +- = 95%):

| comparison | container | changed shapes (auto) | restricted sum | control (unchanged) | whole score | per-listing sd |
|---|---|---|---|---|---|---|
| r17_hc - r17, 1 copy, 60 pairs | B | qkv_gate m32 | -0.380 +- 0.032% | -0.079 +- 0.309 | -0.46% | 0.21% |
| r17_hc - r17, 1 copy, 60 pairs | C | qkv_gate m32 | -0.389 +- 0.051% | +0.381 +- 0.236 | -0.01% | 0.26% |
| r17_hc - r17, 4 copies, 40 pairs, shuffled | D | qkv_gate m32 | -0.373 +- 0.038% | -0.187 +- 0.198 | -0.56% | 0.14% |
| r16f - r15f, 4 copies, 40 pairs, shuffled | E | pooler m1, m8, m128 | +0.321 +- 0.095% | -0.088 +- 0.303 | +0.23% | 0.23% |

- r16f vs r15f per shape (judge2, 4 copies): pooler m1 13.63 vs 13.85 us (c_r3c's 11 bits, -1.6%, +0.105% of score),
  pooler m8 13.82 vs 14.15 (-2.4%, +0.151%), pooler m128 21.46 vs 21.74 (gm_r6 vs tl_r3, -1.3%, +0.065%).
  The judge's own records: pooler m1 14.13 vs 14.18, m8 13.78 vs 14.35, m128 21.73 vs 21.37 (with r15's 21.44 and r17f's
  22.01: tl_r3 21.40, gm_r6 21.87). The same restricted sum over the judge's two records reads +0.19%, with ~+-0.43% of
  noise (2.9% a shape a run x the three shares): one judge run pair cannot resolve it either way. On pooler m128 judge2
  at 4 copies still puts gm_r6 ahead (by 0.28 us, against judge.py's 0.2-1.5 us); the judge's four runs put tl_r3
  ahead by 0.47 us with a standard error of ~0.4 us on that difference: not a significant disagreement.
Conclusion: the restricted sum replicates: the handicap reads -0.380 / -0.389 / -0.373% of score in three containers
(sd 0.008%) at 1 or 4 copies, rotated or shuffled order, 40 or 60 pairs. The control's +-0.2-0.3% (95%) is the placement
luck of whole listings: it does not shrink much with 4 copies or shuffled orders, which is why the plain score
difference of 4 vs 4 listings cannot call 0.3% reliably (it missed the handicap in one container out of four). judge2
finds the changed shapes by itself from the files' configs.
Next: r16f vs r15f in a second container (does a real kernel change replicate like the handicap?), and the recipe on
tile's tl_r4 vs r17 (running).

## 2026-10-29 15:56 Round 4, Q3: every shape on the faster of r17 and the best library kernel: x1.441 on the judge's scale
Hypothesis (brief): part of the 1.50-1.56 cluster's level is library configuration that our 128/256-token shapes do not use.
Experiment: `kernels/lab/measure/bestlib.py` (new, local): tile's round-4 per-shape speedups over SGLang (tile.md 15:47,
search 2: the best cuBLASLt configuration found and r17's kernel_fn in the same container, 12 pairs; and tile.md 15:50,
the tl_r4 claim run: fixed configs, each file listed twice, 15 pairs). Each searched shape's judge time = r17f's judge
time x min(1, x_r17 / x_library); every other shape, SGLang's times and the loads stay as in the judge's r17f record.
The 18 shapes tile did not search (1-16 tokens, the router) keep r17: there r17 runs 1.15-5.7x SGLang's cuBLAS.
Measured:

| case | score | decode 1 | decode 16 | decode 32 | verify 1 | verify 16 | verify 32 |
|---|---|---|---|---|---|---|---|
| r17f on the judge | x1.4078 | 1.643 | 1.437 | 1.262 | 2.004 | 1.178 | 1.107 |
| faster of r17 and tl_r4's fixed configs (claim run) | x1.4349 (+1.9%) | 1.643 | 1.437 | 1.269 | 2.004 | 1.220 | 1.192 |
| faster of r17 and search 2's best config a shape | x1.4408 (+2.3%) | 1.643 | 1.437 | 1.275 | 2.004 | 1.238 | 1.199 |
| every shape at its 16-bit target (brief) | x1.536 | 1.663 | 1.508 | 1.382 | 2.074 | 1.318 | 1.385 |

Per shape (search 2): pooler m256 28.04 -> 24.31 us, pooler m128 22.01 -> 19.63, qkv_gate m256 20.00 -> 18.03, o m256
9.27 -> 8.82, o m128 7.58 -> 7.24, unpooler m128 20.09 -> 19.30, unpooler m256 24.20 -> 23.36, o m32 6.98 -> 6.77,
qkv_gate m32 13.61 -> 13.36, unpooler m32 17.69 -> 17.53; r17 keeps qkv_gate m128 (quack) and pooler m32 (12-bit).
Conclusion: library configuration is worth ~+2% (x1.435-1.441), about a quarter of the log distance from r17f to the
16-bit targets (2.3 of 8.7 points) and less than a third of the way to the cluster's 1.50-1.56. The rest is outside
what a library configures: verify 32 stays at 1.20 against 1.385 (pooler/unpooler m256 compute-bound at 22.3 us; even
the best library pooler m256 is 24.3), and decode 16/32 (1.437 / 1.275 against 1.508 / 1.382) are 16-32-token shapes
the libraries do not reach. Caveat: search 2's best is a maximum over thousands of configs at 12 pairs (optimistic
by its selection); the claim-run line uses configs fixed beforehand. tl_r4's state is 964.7 + 151 MB = 1,116 MB: on
the judge it gets 3 copies, not 4 (15:41), which changes only how many placements each judge run averages.

## 2026-10-29 15:57 Correction to 15:56 (Q2b): "--order shuffle" shuffled only the first shape
judge2.py's replay loop reused the name of the --order argument as its loop variable, so from the second shape on the
mode was a list and every shape after qkv_gate m1 ran in the rotated order. Runs 4-7 (results/j2_20261029_155446,
_155445, and the two started at 15:55) are therefore rotate-order runs on 29 of 30 shapes; nothing above depends on
the shuffle, and the restricted results stand. Fixed in harness/judge2.py (loop variable renamed). Error rates of
designs from the four A/B runs so far (`kernels/lab/measure/merge_design.py`, new; pooled within-file spread):

| run | changed shapes | per-listing sd: restricted R | control U | whole score | restricted se at 2 vs 2 | whole-score se at 4 vs 4 |
|---|---|---|---|---|---|---|
| B (hc, 1 copy, 60 pairs) | 1 | 0.023% | 0.223% | 0.203% | 0.023% | 0.144% |
| C (hc, 1 copy, 60 pairs) | 1 | 0.037% | 0.170% | 0.185% | 0.037% | 0.131% |
| D (hc, 4 copies, 40 pairs) | 1 | 0.027% | 0.143% | 0.141% | 0.027% | 0.100% |
| E (r16f/r15f, 4 copies, 40 pairs) | 3 | 0.068% | 0.219% | 0.234% | 0.068% | 0.166% |

Halving the pairs (60 -> 30, 40 -> 20) leaves these spreads within their noise: the listing, not the pair count, sets
them. With threshold 0.15% of score: the restricted test at 2 listings each calls 0 vs +0.3% wrongly 0.0-1.4% of the time
(E: se 0.068%), at 1 listing each 0-6%; the whole-score difference at 4 listings each 7-18%.

## 2026-10-29 15:58 Round 4, Q2c: a real change replicates across containers like the handicap; the recipe on tl_r4
Hypothesis: the restricted sum is as reproducible for real kernel changes as for the handicap, and gives the
coordinator a decision on tile's tl_r4 that its 2 x 2 judge.py claim cannot (+1.8% there, inside listing noise of ~1%).
Experiment: `harness/judge2.py r16f_round3 r15f_round3 (x4) --copies 4 --pairs 40` in a second container ->
results/j2_20261029_155723_...json (log results/j2_run6_r16f_vs_r15f_c4.log, 112 s); `harness/judge2.py lab/tile/tl_r4
r17_round3 (x4) --copies 4 --pairs 40` -> results/j2_20261029_155708_...json (log results/j2_run7_tlr4_vs_r17_c4.log,
93 s; tl_r4 as saved at 15:47, copy in my scratchpad). Both in rotate order (the 15:57 bug). ~$0.27. All listings 9/9.
Measured (fixed ov, 4 vs 4 listings, +- = 95%):

| comparison | container | restricted sum (changed shapes) | control | whole score |
|---|---|---|---|---|
| r16f - r15f | E (15:56) | +0.321 +- 0.095% (pooler m1 -1.6%, m8 -2.4%, m128 -1.3%) | -0.088 +- 0.303 | +0.23% |
| r16f - r15f | F | +0.423 +- 0.162% (pooler m1 -1.8%, m8 -3.1%, m128 -2.2%) | -0.138 +- 0.175 | +0.29% |
| tl_r4 - r17 | G | **+1.969 +- 0.099%** (8 shapes found from the configs) | -0.137 +- 0.213 | +1.83% |

tl_r4 per shape (judge2 us, tl_r4 vs r17): pooler m256 24.41 vs 27.84 (-13.1%, +0.68% of score), qkv_gate m256 17.11 vs
19.01 (-10.5%, +0.37%), pooler m128 20.07 vs 21.51 (-6.9%, +0.35%), unpooler m128 18.40 vs 19.38 (-5.2%, +0.24%),
unpooler m256 23.47 vs 24.21 (-3.1%, +0.14%), o m128 6.82 vs 7.18 (-5.2%, +0.09%), o m256 8.54 vs 8.81 (-3.2%, +0.05%),
o m32 6.30 vs 6.48 (-2.9%, +0.05%). Scores x1.4511-1.4531 vs x1.4226-1.4297.
The judge's own resolution, for scale: on identical code (109 shape pairs, 15:35) one judge run's per-shape speedup
moves 1.93% (sd), so one okc check's score moves ~0.39% (sum of squared shares 0.040) and two checks differ by ~0.55%.
Conclusion: r16f - r15f replicates across two containers (+0.32 / +0.42%, a difference of 0.10 +- 0.19%), like the
handicap; on pooler m128 judge2 has gm_r6 ahead of tl_r3 in both (-1.3%, -2.2%). tl_r4 gains +1.97 +- 0.10% of score
on the shapes it routes, with no change elsewhere (control -0.14 +- 0.21%): MERGE. On r17f's judge record that predicts
~x1.436 (x1.4078 x e^0.0197), +- ~0.8% (95%) for any single okc check of it. A +0.3% merge cannot be confirmed by okc
checks at all (one check's noise 0.39%); the restricted test resolves it to +-0.05-0.15% (95%) in one container.
Next: one listing per container (the judge's own setting) to see whether judge2 then shows the judge's warm copies
(first-vs-second of a pair ~0), and the merge-test recipe for the coordinator.

## 2026-10-29 16:04 Round 4, Q1d: one listing per container, judge2.py vs judge.py, against the judge's r17f
Hypothesis: with one listing (the judge's own setting: SGLang's 16 copies and our 4 rotated per pair, nothing else in
the container) judge2.py reproduces the judge's per-shape readings of r17f better than judge.py (1 placement a side).
Experiment: two containers each: `harness/judge2.py r17f_round3 --pairs 30 --judge-seeds` -> results/j2_20261029_155955
and _160001_r17f_round3.json (logs results/j2_run8/run9_r17f_single.log) and `harness/coord_snap.py judge r17f_round3
--pairs 30` -> results/20261029_160131 and _160202_r17f_round3.json (logs results/jpy_run10/run11_r17f_single.log);
~$0.25 in all. Compared with `kernels/lab/measure/judge_fidelity.py` (new), `sglang_probe.py` (new) and a scratch
script for raw medians; "pattern" = the sd over the 30 shapes after removing the container's mean offset.
Measured:

| tool, container | score (judge x1.4078) | ours judge-style us - judge: mean / pattern | speedup pattern | raw pattern, ours / SGLang | first-minus-second of a pair, ours / SGLang |
|---|---|---|---|---|---|
| judge2, run 8 | x1.3950 | +0.145 / 0.355 us | 3.02% | 1.55% / 1.15% | -0.02% / +1.38% |
| judge2, run 9 | x1.3976 | +0.121 / 0.325 us | 2.90% | 1.47% / 1.21% | -0.01% / +1.19% |
| judge.py, run 10 | x1.3983 | +0.047 / 0.246 us | 2.43% | 1.84% / 1.73% | -0.64% / +0.46% |
| judge.py, run 11 | x1.4135 | -0.197 / 0.297 us | 2.22% | 1.68% / 1.74% | -0.50% / +0.50% |
| judge.py, 18:44 (2 listings, 15 pairs) | x1.4062 | +0.070 / 0.297 us | 3.00% | | -0.48% / +0.69% |
| the judge's own records (identical code) | sd 0.39% a run | 0.21 us a shape a run | 1.93% | SGLang 0.74% | ours +0.07%, SGLang -0.01% (r17f) |

SGLang's raw pattern over all harness containers: judge.py 18 containers 1.34-2.13% (mean 1.62%); judge2 single listings
1.15 / 1.21%; judge2 with 12 interleaved listings (15:47) 1.58%.
- Raw times: judge2 single listings sit closer to the judge's per-shape pattern on both sides (ours 1.5 vs 1.7-1.8%,
  SGLang 1.2 vs 1.6-1.7%): averaging 16 SGLang placements (and 4 of ours) removes part of the per-container placement
  pattern, as the judge's 16 copies do.
- Speedups: judge2 single listings are worse (2.9-3.0% vs 2.2-2.4%). SGLang's 16 copies replay ~1.2-1.4% slower at the
  first repetition of each pair in judge2 (unused for 31 repetitions), while the judge's SGLang shows no such step
  (-0.01%, +0.19% over nine records; its parent runs are flat too, +0.06%). This cold-copy step varies by shape, so it
  puts a shape pattern into judge2's speedups that the judge does not have. Our 4 copies are warm with one listing
  (-0.01 / -0.02%, the judge +0.07%).
- judge.py has its own step the judge lacks: the replay right after its every-repetition reference check is ~0.5-0.6%
  slower (ours -0.5 / -0.64% when second, SGLang +0.46 / +0.69% when first).
- Scores: both tools land within -0.9 / +0.4% of the judge's x1.4078; container offsets (-0.6 to +3.8% on raw times)
  dominate any one reading.
Conclusion: judge2.py replicates the judge's copies and its statistic (the raw per-shape patterns agree better), but
as written it does not reproduce the judge's per-shape speedups of r17f better than judge.py: its 16 SGLang copies go
cold between uses in our containers and the judge's do not. Neither tool reads one judge run's shapes better than ~2.2%
in speedup / ~0.25 us, against the judge's own 1.93% / 0.21 us run to run. Testing a fix now: --prewarm (one untimed
replay of the copy, after the gate, before its first timed replay in a pair), two single-listing containers.

## 2026-10-29 16:08 Round 4, Q1e: --prewarm overshoots: a replay right after its own replay is 1-2% fast through our gate
Hypothesis (16:04): one untimed replay of a copy (after the gate) before its first timed replay in a pair removes the
cold-copy step, and judge2's single-listing speedups then match the judge's like judge.py's or better.
Experiment: `harness/judge2.py r17f_round3 --pairs 30 --judge-seeds --prewarm` in two containers ->
results/j2_20261029_160426 and _160440_r17f_round3.json (logs results/j2_run12/run13_r17f_single_prewarm.log), ~$0.12.
Measured: score x1.3883 / x1.3891; speedup pattern 3.30 / 3.07%; first-minus-second of a pair now -1.44 / -1.30% (ours)
and -1.89 / -1.95% (SGLang): the prewarmed first repetition is the fast one, by 0.03-0.62 us a shape (ours) and up to
0.89 us (SGLang pooler m8; o m256 0.53, pooler m1 0.50, qkv_gate m16 0.50).
Conclusion: with only our gate (torch.sum over 1 GiB, 265 us) between two replays of the same graph, the second replay
is 1-2% faster than one that had another graph's replay in between: the gate does not erase everything the previous
replay left (my guess: L2 lines of its W; not tested). So prewarm is wrong as built, and the off default stays.
Consequences for our tools: judge.py, sweep.py and judge2 alternate (b, c), (c, b), so every graph is replayed twice
back to back once a pair (at the boundary of the two repetitions). In judge.py that step is hidden by a larger one:
the replay right after its every-repetition reference check is ~0.5% slow. profile.py's timing pass replays one graph
30 times in a row after the 1 GiB read, so its "raw" times are the back-to-back kind (optimistic by up to ~1-2%;
profile.py is in harness/, so I only flag it). The judge's per-run times show none of these steps (first-minus-second
of a pair +0.07% / -0.01% in r17f's record; its parent runs too). Testing next: two other gates (two 1 GiB buffers in
turn, one 2 GiB buffer), with the prewarm as the probe.

## 2026-10-29 16:10 Round 4, Q1f: the residue survives two other torch.sum gates (two 1 GiB buffers in turn, one 2 GiB buffer)
Hypothesis (16:08): if the back-to-back warmth is L2 lines of the previous replay that a 1 GiB read fails to evict, a
2 GiB read, or a read of a buffer that was not the last one read, removes it (first-minus-second with --prewarm -> ~0).
Experiment: `harness/judge2.py r17f_round3 --pairs 30 --judge-seeds --prewarm --gate sum1g2` (alternate two 1 GiB
buffers) -> results/j2_20261029_160847_r17f_round3.json, and `--gate sum2g` (one 2 GiB buffer, gate 512 us) ->
results/j2_20261029_160913_r17f_round3.json (logs results/j2_run14 / run15_*.log), ~$0.12. (In these two files the
saved "gate" field is the list of gate timings, a name clash fixed since; the gate mode itself was applied.)
Measured: first-minus-second of a pair (the prewarmed first repetition against the second): two buffers ours -1.47%,
SGLang -1.92%; 2 GiB ours -1.46%, SGLang -1.98%; one 1 GiB buffer (16:08) -1.30 / -1.44% and -1.89 / -1.95%.
Scores x1.3927 and x1.3982; speedup pattern 3.25 / 3.44%.
Conclusion: neither more data nor a different buffer in torch.sum's gate removes the warmth that one replay leaves for
the next replay of the same graph, while one replay of another graph does. That fits an L2 insertion policy (the
reduction's lines entering at low priority, so no amount of them displaces the previous graph's W lines) better than
a capacity effect; not proven. Testing a gate with ordinary loads: cuBLAS gemv over a 1 GiB matrix (--gate mv1g), with
and without the prewarm.

## 2026-10-29 16:13 Round 4, Q1g: a cuBLAS gemv gate (ordinary loads) does not remove it either; SGLang's cold copies stay
Hypothesis (16:10): with a gate whose loads allocate normally in L2, the back-to-back warmth goes away.
Experiment: `harness/judge2.py r17f_round3 --pairs 30 --judge-seeds --gate mv1g` (torch.mv over a 1 GiB BF16
matrix, 266 us) with --prewarm -> results/j2_20261029_161111_r17f_round3.json and without ->
results/j2_20261029_161059_r17f_round3.json (logs results/j2_run16 / run17_*.log), ~$0.07.
Measured: with the prewarm, first-minus-second ours -1.46%, SGLang -1.61% (sum gates -1.3 to -1.5% / -1.9 to -2.0%);
without, ours +0.20%, SGLang +1.31% (sum gate +1.19 / +1.38%). Scores x1.4021 / x1.4088 (judge x1.4078); speedup
pattern 2.28 / 2.93%; ours judge-style us - judge: mean -0.10 / +0.02, pattern 0.30 / 0.31 us.
Conclusion: four gates (torch.sum over 1 GiB, two 1 GiB buffers in turn, 2 GiB; cuBLAS gemv over 1 GiB) leave the
same 1.5-2% warmth for a graph replayed right after itself, and SGLang's 16 copies keep their +1.2-1.4% first-of-pair
step: neither effect is the gate's data. What one other graph's replay evicts but 2 GiB of reads do not is
code or launch state rather than data, if it is either; the next test puts a tiny unrelated kernel (no data) between
the prewarm and the timed replay. The judge2-vs-judge numbers with this gate are no better than with judge.py's gate.

## 2026-10-29 16:15 Round 4, Q1h: a tiny unrelated kernel between the two replays does not evict the warmth either
Experiment: `harness/judge2.py r17f_round3 --pairs 30 --judge-seeds --prewarm decoy` (prewarm, gate, one tiny add_
kernel, gate, timed replay) in two containers -> results/j2_20261029_161401 and _161403_r17f_round3.json (logs
results/j2_run18 / run19_prewarm_decoy.log), ~$0.07.
Measured: first-minus-second ours -1.39 / -1.42%, SGLang -1.96 / -1.91% (as without the decoy). Scores x1.3799 /
x1.3981, speedup pattern 3.43 / 3.67%.
Conclusion: neither data volume (1-2 GiB of gate reads, two kinds of kernel) nor another kernel's code or launch evicts
what a graph's replay leaves for its next replay; only another real graph's replay does, i.e. dozens of fresh 2 MiB
pages of weights. That points at the GPU's address translation (TLB): the gate's one contiguous 1-2 GiB buffer may
cost few entries, the copy's 45 storages many. Testing now: a decoy that touches 2,048 fresh 2 MiB pages with 2 bytes
each (--prewarm pages).

## 2026-10-29 16:18 Round 4, Q1i: 2,048 fresh pages do not evict it either; the mechanism stays open
Experiment: `harness/judge2.py r17f_round3 --pairs 30 --judge-seeds --prewarm pages` (prewarm, gate, a strided read
of one BF16 element from each 2 MiB of a separate 4 GiB buffer, gate, timed replay) in two containers ->
results/j2_20261029_161746 and _161748_r17f_round3.json (logs results/j2_run20 / run21_prewarm_pages.log; a first
launch of each died on a torch.sum signature error after loading, ~$0.02). ~$0.08.
Measured: first-minus-second ours -1.31 / -1.32%, SGLang -1.87 / -2.04%; scores x1.3909 / x1.4021.
Conclusion: what makes a graph's second replay 1.3-2% fast survives 1-2 GiB of reads (two kernels, one or two buffers),
a tiny kernel and 2,048 fresh pages touched, and only another real graph's replay removes it. I cannot name it with
these probes (it could still be translation state if the 4 GiB buffer is mapped with larger pages). Not worth more
GPU time for round 4: it is a property of our containers, not of a kernel, and A/B comparisons in judge2 put both
files through the same sequence.
All single-listing r17f readings against the judge's r17f record (x1.4078; pattern = sd over shapes):

| tool | runs | score vs the judge | ours us pattern | speedup pattern | SGLang raw pattern |
|---|---|---|---|---|---|
| judge2, no prewarm (gate sum1g x2, mv1g x1) | 3 | -0.91, -0.72, +0.07% | 0.31-0.36 us | 2.90-3.02% | 0.84-1.21% (mean 1.07) |
| judge2, the four prewarm variants | 8 | -2.00 .. -0.40% | 0.27-0.38 us | 2.28-3.67% | |
| judge.py (30, 30, 15 pairs) | 3 | +0.40, -0.68, -0.11% | 0.25-0.30 us | 2.22, 2.43, 3.00% | 1.34-2.13% (18 containers, mean 1.62) |
| the judge itself, run to run | 9 records | sd 0.39% | 0.21 us | 1.93% | 0.74% |

## 2026-10-29 16:18 Round 4 summary (measure)
Q1, what the judge does with copies (15:35-15:47, records of all nine okc checks; judge2.py runs):
- prepare() once per side, after a random pad (`prepare_pad` 0.3-32 MB, 512 B steps, new every run); then
  copies = min(16, floor(4 GiB / state bytes)) copies of the prepared state (fits all nine records: r10/r11 412 MB -> 10,
  r12 601 -> 7, r13 741 -> 5, r14-r17 883-965 -> 4, SGLang 205 -> 16); pair i of the 30 replays copy i mod copies on
  both sides, both orders (lag correlations at multiples of 2 x copies, z = 13 ours / 10 SGLang; SGLang lag 32 not 16).
  Statistic: median over pairs of sqrt(ratio_2i x ratio_2i+1), exact to 3e-6. Fresh weights and input seeds every run.
  r17 is 109 MB below the step to 3 copies (tl_r4, +151 MB, gets 3 on the judge: no bias, fewer placements averaged).
- The judge's own noise on identical code: 0.21 us (1.93% in speedup) a shape a run, mostly its per-shape 2 one - two
  estimate (sd ~0.17 us a shape); one okc check's score moves ~0.39% (sd). That, not copies, explains rkq on router
  m128 (7.58 = r15f's ov 4.42), gm_r6 21.73 / 22.01 (ov 4.16 / 3.94) and the 0.7 us moves of identical code.
- harness/judge2.py (new) replicates copies, rotation, pads, statistic and seeds; with one listing its raw per-shape
  patterns sit closer to the judge's than judge.py's (SGLang 1.07% vs 1.62%, ours ~1.5 vs ~1.75%), its per-shape
  speedups do not (2.9-3.0% vs judge.py 2.2-3.0%, the judge's own 1.93%). Our containers have replay-history effects
  the judge's records lack: a graph replayed after its own replay is 1.3-2% fast whatever the gate, and SGLang's 16
  copies unused for 31 repetitions replay 1.2-1.4% slow; four gates and three prewarm variants did not remove either.
  Scores from either tool land within -0.9 / +0.4% of the judge's x1.4078; container offsets dominate.
Q2, the merge test (15:53-15:58): judge2.py with each file listed twice or more, interleaved, `--copies 4 --pairs 40`,
read on the shapes whose dispatch config differs ("restricted merge test"), MERGE above 0.15% of score, control within
its +-0.2-0.3%. A known -0.39% handicap read -0.380 / -0.389 / -0.373% in three containers (sd 0.008%); r16f - r15f
+0.32 / +0.42% in two; tl_r4 - r17 +1.97 +- 0.10% (MERGE; ~x1.436 on r17f's record). Per-listing sd of the restricted
sum 0.02-0.07% of score for 1-3 changed shapes: 2 vs 2 listings call 0 vs +0.3% wrongly <= 1.4% of the time; with
8-9 changed shapes 0.07-0.12%, so use 4 listings each there (~4%; Q2d below). One container suffices; repeat
in a second one when the result is within ~0.1% of the threshold. The whole-score difference needs ~8 listings each
(placement luck of whole listings, 0.14-0.26% each); okc checks cannot resolve 0.3% at all.
Q3, library configuration (15:56): every shape on the faster of r17 and tile's best cuBLASLt configuration: x1.441
(tl_r4's fixed configs x1.435) against r17f's x1.408 and x1.536 at the 16-bit targets: ~a quarter of the gap. The rest
is verify 32 (1.20 vs 1.385) and decode 16/32, beyond what a library configures.
Tools (new): harness/judge2.py; kernels/lab/measure/merge_null.py, merge_design.py, judge_fidelity.py, sglang_probe.py,
bestlib.py, r17_hc.py (a diagnostic handicap file, never a candidate). Modal round 4: 24 runs + 2 crashed launches,
~1,940 s of container wall time, ~$2.4 of the $25.
Next experiment: ask what the judge runs between replays (or read okc's docs for it); short of that, a microbenchmark
that times one graph after k other graphs (k = 0, 1, 4, 16) and after a list of decoys, to name the replay-history
state; and for the team, the restricted merge test on every round-4 candidate before the coordinator's okc check.

## 2026-10-29 16:21 Round 4, Q2d: the exact recipe (2 vs 2) on tl_r4 as tile saved it at 16:06: MERGE, and the error rate grows with the shapes
Experiment: `harness/judge2.py lab/tile/tl_r4 r17_round3 lab/tile/tl_r4 r17_round3 --copies 4 --pairs 40` ->
results/j2_20261029_162047_lab_tile_tl_r4+r17_round3+lab_tile_tl_r4+r17_round3.json (log
results/j2_run22_recipe_tlr4_2x2.log, 88 s, ~$0.11). tile changed tl_r4 after my 15:55 run (TL4_T3W: qkv_gate m128
now routed too), so this is a new file, not a replication.
Measured: 9 changed shapes found; restricted sum +1.686 +- 0.233% (95%) -> MERGE; control -0.132 +- 0.261%; whole score
+1.555%. Per shape: pooler m256 -14.4% (+0.74% of score), qkv_gate m256 -8.7% (+0.31), unpooler m128 -4.5% (+0.21),
pooler m128 -3.3% (+0.17), unpooler m256 -2.8% (+0.12), o m32 -2.9%, qkv_gate m128 -1.1%, o m256 -2.3%, o m128 -0.7%.
(15:55, old file, 4 vs 4, another container: +1.969 +- 0.099%, with pooler m128 -6.9% and o m128 -5.2%.)
Per-listing sd of the restricted sum here 0.119% (`kernels/lab/measure/merge_design.py`): with nine changed shapes 2 vs 2 calls 0 vs
+0.3% wrongly ~10% of the time, 3 vs 3 ~6%, 4 vs 4 ~4%.
Conclusion: the recipe works on a real candidate in one command; its precision depends on how many shapes the
candidate routes. Rule for the coordinator: 2 listings each for up to ~3 changed shapes, 4 each beyond, and read the
wrong-call estimate the block prints (it uses the observed spread). tl_r4's gain (+1.7-2.0%) is far from any
threshold in both versions; its pooler m128 and o m128 gains differ between the two versions/containers by 3.6 and 4.5
points, which tile's next claim run should pin down.

## 2026-10-29 16:36 Round 4, coordinator (1): the trial merge staging/r18af_round4.py against r17f_round3
Hypothesis (coordinator 16:35): r18af = r17 + tile's tl_r4 + compress's c_r4, folded (16 modules), changes 11 judged
shapes (o m32/m128/m256, pooler m128/m256, qkv_gate m128/m256, unpooler m128/m256 from tile; pooler m16, unpooler m16
from compress); the restricted test should show tile's ~+1.7-2.0% plus compress's two shapes, with the control at ~0.
Experiment: `harness/judge2.py r18af_round4 r17f_round3 (x4, alternating) --copies 4 --pairs 40` ->
results/j2_20261029_163444_r18af_round4+r17f_round3+...json (log results/j2_coord1_r18af_vs_r17f.log, 207 s wall with
the fold's cold compile, ~$0.26); `harness/judge2.py r18af_round4 r17f_round3 --sizes` ->
results/j2s_20261029_163330_r18af_round4+r17f_round3.json (log results/j2_coord1_sizes_r18af.log, 131 s, ~$0.17).
Static checks of staging/r18a_round4.py: both sections byte-identical to the owners' files as saved (tl_r4 16:06:34,
c_r4 16:16:59); 16 folded modules, flag groups as in r17f plus the three new ones in the "-O3" group; the sections share
only the chain names (CONFIG, default, kernel_fn, prepare, run; compress also redefines the sweep helper configs_for).
Measured: 9/9 tests in all eight listings, every checked replay correct. The changed shapes found from the configs are
exactly the coordinator's 11:

| shape | r18af us | r17f us | change | % of score |
|---|---|---|---|---|
| pooler m256 | 23.95 | 27.96 | -15.5% | +0.800 |
| qkv_gate m256 | 17.32 | 18.95 | -9.0% | +0.317 |
| unpooler m16 | 14.39 | 15.22 | -5.6% | +0.268 |
| pooler m16 | 14.66 | 15.28 | -4.2% | +0.200 |
| unpooler m128 | 18.67 | 19.48 | -4.2% | +0.194 |
| unpooler m256 | 23.49 | 24.34 | -3.6% | +0.161 |
| pooler m128 | 21.01 | 21.57 | -2.6% | +0.134 |
| o m256 | 8.55 | 8.93 | -4.4% | +0.072 |
| o m128 | 7.02 | 7.24 | -3.1% | +0.053 |
| o m32 | 6.44 | 6.60 | -2.5% | +0.045 |
| qkv_gate m128 | 14.97 | 15.09 | -0.8% | +0.029 |

Restricted sum **+2.272 +- 0.237% (95%) -> MERGE**. Control (19 unchanged shapes) **+0.149 +- 0.078%**: not zero. It
is qkv_gate m1 9.75 vs 10.04 us (-2.95 +- 1.13%, +0.135% of score) and qkv_gate m8 10.38 vs 10.55 (-1.58 +- 1.08%,
+0.072%), both on r14's 12-bit 'cmp' path with identical configs; every other unchanged shape is within +-0.8%. Whole
score +2.42%; per listing x1.444-1.449 vs x1.408-1.414.
State: r18af 1,367.7 MB in 61 storages -> **3 copies on the judge** (4 GiB / 1,367.7 = 3.14; r17f 964.7 MB, 4), 64 MB
below the step to 2 copies (1,431.7 MB). prepare() allocates 1,403.8 MB, 36 MB beyond the state: most likely PyTorch's
cuBLAS / cuBLASLt workspaces (32 + 4 MiB on sm90), created when tile's prepare() checks each config against F.linear
(r17f's prepare makes no cuBLAS call: 0.2 MB beyond its state); harmless. Compress's c4 step prepares 11-bit planes
for the unpooler too, which no shape routes to while c12p (12-bit + patches) holds the unpooler at 9-16 tokens; they
are c12p's fallback, so not dead, but they cost memory in every run.
Conclusion: r18af is a MERGE on its changed shapes, +2.27% (the sum of tile's 9 and compress's 2). Two things to
watch: (1) the 3 judge copies (any further ~64 MB of state gives 2); (2) the control: identical qkv_gate m1/m8 code runs
1.6-3.0% faster in r18af across all four listings, which no placement draw explains; c_r4 alone against r17 (running)
tells whether compress's section causes it.

## 2026-10-29 16:39 Round 4, coordinator (2): compress's c_r4 against r17_round3 (the recipe, 2 vs 2)
Experiment: `harness/judge2.py lab/compress/c_r4 r17_round3 lab/compress/c_r4 r17_round3 --copies 4 --pairs 40` ->
results/j2_20261029_163752_lab_compress_c_r4+r17_round3+lab_compress_c_r4+r17_round3.json (log
results/j2_coord2_c_r4_vs_r17.log, 111 s, ~$0.14). 9/9 tests in all four listings, every checked replay correct.
Measured: the configs differ on exactly compress's two shapes: pooler m16 14.53 vs 15.37 us (-5.63%, +0.276% of
score) and unpooler m16 14.24 vs 14.99 us (-5.14%, +0.246%). Restricted sum **+0.522 +- 0.048% (95%) -> MERGE**;
control (28 unchanged shapes) +0.117 +- 0.565% (2 vs 2: wide, consistent with 0); whole score +0.64%. qkv_gate m1 and
m8 (r14's 'cmp' path) do not move here (both within +-0.5%).
Conclusion: c_r4 is a MERGE on its own: +0.52%. Inside r18af the same two shapes read -4.2% / -5.6% (+0.47% of score),
so r18af's restricted +2.27% = tile's nine shapes ~+1.80% (tl_r4 alone at 16:20: +1.69 +- 0.23%) + compress's ~+0.47%:
the two sections add. Compress's section does not cause r18af's faster qkv_gate m1/m8: next, those two shapes alone
with r18af, r17f, tl_r4 and r17_round3 in one container.

## 2026-10-29 16:43 Round 4, coordinator (1b): r18af's non-zero control is r17f's fold, not r18af
Hypothesis (16:36): the identical qkv_gate m1/m8 code (r14's 12-bit 'cmp' path) reads 1.6-3.0% faster in r18af than in
r17f because of tile's section, r18af's fold, or chance; c_r4 alone does not show it (16:40).
Experiment: `harness/judge2.py r18af_round4 r17f_round3 lab/tile/tl_r4 r17_round3 (x3, alternating) --only
m1:qkv_gate,m8:qkv_gate,m16:qkv_gate --copies 4 --pairs 60 --no-tests` -> results/j2_20261029_164201_...json (log
results/j2_coord_qkvm1m8_check.log), ~$0.15. All four files dispatch these shapes to the same config.
Measured (us, fixed ov, mean of three listings [each listing]):

| shape (config) | r18af (folded) | r17f (folded) | tl_r4 (unfolded) | r17_round3 (unfolded) |
|---|---|---|---|---|
| qkv_gate m1 (cmp) | 9.67 [9.50, 9.60, 9.91] | **9.89** [9.87, 9.78, 10.00] | 9.68 [9.72, 9.72, 9.60] | 9.76 [9.68, 9.66, 9.94] |
| qkv_gate m8 (cmp) | 10.15 [10.10, 10.12, 10.23] | **10.45** [10.38, 10.46, 10.50] | 10.21 [10.20, 10.31, 10.13] | 10.20 [10.15, 10.16, 10.28] |
| qkv_gate m16 (cta) | 11.34 | 11.27 | 11.18 | 11.15 |

Conclusion: r17f is the odd one: its folded build runs the 'cmp' path for qkv_gate m1/m8 1.3-2.5% slower than the
unfolded r17_round3 in this container (2.95% / 1.58% behind r18af at 16:36), while r18af's fold (16 modules, a larger
"-O3" group) runs it like the unfolded files, and the 'cta' path at 16 tokens is the same in all four. The kernel's
source and flags are the same in both folds; my guess is code placement in the folded binary, not tested. So nothing in
r18af is wrong: its control (+0.15%) is r17f's fold penalty, and the merge gain is the restricted +2.27%. For the
coordinator: compare candidates with r17_round3 (or a fold of the same set) rather than r17f, and recheck each new
fold's 'cmp' shapes, since a fold can cost ~0.2% of score on identical code. On the judge this would be inside one
run's noise (r15 unfolded 9.79 / 9.96 us vs r15f folded 9.96 / 10.42 on qkv_gate m1 / m8: suggestive, not proof).

## 2026-10-29 16:45 Round 4, coordinator (3a): replay-history microbenchmark: pure graph sequences show no history at all
Hypothesis (16:04-16:18): a graph replayed right after its own replay is 1.3-2% fast, and one unused for many
replays is slow, because of some GPU state that the gate leaves; then a minimal benchmark with only graphs and gates
shows both.
Experiment: `kernels/lab/measure/replay_hist.py` (new; no kernel files, torch only): target X = F.linear (cuBLAS, as
SGLang) on o m8 (16.8 MB), the 1,024-row unpooler slice at m1 (8.4 MB), pooler m8 and unpooler m128 (67.1 MB). Before
the timed replay of X, after X's own untimed replay, each sequence runs (every graph after the 1 GiB torch.sum gate):
nothing (k0), a tiny add_, two more gates, 2 bytes from each 2 MiB page of X's weights, torch.sum over X's weights,
torch.sum or an elementwise add over separate buffers of W's size, F.linear of another layer, or the same F.linear on
k = 1, 2, 4, 8, 16 other weight copies; 40 repetitions, all sequences shuffled per repetition. MODAL_PROFILE=rajatdandekar
python3 kernels/lab/measure/replay_hist.py -> results/rhist_20261029_164306.json (log results/rhist_run1.log, 20 s
of GPU, ~$0.03).
Measured: every sequence within ~+-0.1-0.2 us of k1 (one other graph between), on all four shapes: back to back
(k0) +0.06 / +0.00 / -0.10 / +0.05 us, 16 other copies between (k16) +0.03 / +0.00 / -0.02 / -0.03 us; no CI excludes 0
except "other" on unpooler m128 (+0.29 us [+0.05, +1.06]).
Conclusion: with nothing but graphs and gates, the GPU keeps no replay history at the 1-2% level: neither the
back-to-back warmth nor the cold-copy step appears. Both effects in judge2 and judge.py must come from what those
loops do between repetitions: a fresh x generated on the GPU and copied into the graphs' input, and the FP64 reference
check (x and W converted to FP64: hundreds of MB of temporaries written). Run 2 adds exactly those as decoys.

## 2026-10-29 16:46 Round 4, coordinator (3b): the slow replay follows a different big kernel (the reference check), not a gate or data
Experiment: replay_hist.py with four more decoys between X's previous replay and the timed one (each after a gate):
judge2's fresh input (randn on the GPU, copied into X's x), judge2's reference check (x and W to FP64, one matmul, a
host read), a 256 MB zero_(), and the check followed by one replay of the same F.linear on other weights (check+k1) ->
results/rhist_20261029_164504.json (log results/rhist_run2.log, 18 s, ~$0.03).
Measured (us vs k1; 95% CI), shapes o m8 / unpooler m1 slice / pooler m8 / unpooler m128:
check +0.21 [+0.13, +0.32] / +0.11 [-0.06, +0.18] / +0.48 [+0.24, +0.58] / +0.38 [-0.05, +0.53];
check+k1 +0.03 / -0.03 / -0.18 / -0.10; other (F.linear of another layer and size) +0.11 [+0.03, +0.22] / +0.03 /
+0.43 [+0.29, +0.74] / +0.08; regen -0.05 / -0.03 / +0.11 / +0.02; write256 -0.02 / 0.00 / -0.02 / -0.06; k0 -0.03 / 0.00 /
-0.10 / -0.06; k16 0.00 / 0.00 / -0.14 / +0.06.
Conclusion: what slows a replay is a different large kernel run before it (the FP64 reference GEMM, another cuBLAS
GEMM shape), by 0.1-0.5 us (1-2%), through the 1 GiB gate; one replay of X's own kernel on other data in between undoes
it, while data volume, writes, fresh inputs, tiny kernels and 16 other weight copies do nothing. That points at state
tied to the kernel itself (instruction or constant caches: the gate's small reduction kernel leaves X's code in place,
a GEMM's code evicts it), not at data, TLB or L2. It explains the 15:47-16:18 steps: judge.py and judge2 replay each
graph twice in a row once a pair (same kernel: warm) and right after the reference check (cold). The judge's
per-run times show neither, so its loop puts other kernels before every timed replay or none. For the lab: a replay
that follows the same kernel (profile.py's 30-in-a-row timing pass, any sweep that loops one graph) is optimistic by
up to ~0.5 us on big-code kernels, and in the judge's alternation our kernels start after SGLang's: code size and
start-up are part of the cost of a 3-10 us kernel. The cold-copy step of SGLang's 16 copies in judge2 is not
reproduced here (k16 flat): it too must come from judge2's loop. Modal round 4 so far: ~$3.4 of the $25.

## 2026-10-29 16:55 Round 4, coordinator (4): skinny's sk_r4 inside the second trial merge, r18bf against r18af
Hypothesis (coordinator 17:00): r18bf = r18a + skinny's sk_r4 (folded, 18 modules) changes only qkv_gate m9-16 and pooler
m17-32 against r18af (judged: qkv_gate m16, pooler m32); 2 vs 2 listings suffice for two shapes.
Experiment: `harness/judge2.py r18bf_round4 r18af_round4 r18bf_round4 r18af_round4 --copies 4 --pairs 40` ->
results/j2_20261029_165544_r18bf_round4+r18af_round4+r18bf_round4+r18af_round4.json (log
results/j2_coord3_r18bf_vs_r18af.log, 101 s, ~$0.13); `harness/judge2.py r18bf_round4 --sizes` (log
results/j2_coord3_sizes_r18bf.log, ~$0.05). Static: skinny's section in r18b is byte-identical to kernels/lab/skinny/
sk_r4.py as saved at 16:34:29, appended to r18a's body.
Measured: 9/9 tests in all four listings, every checked replay correct; the configs differ on exactly the two shapes:
qkv_gate m16 10.97 vs 11.54 us (-4.98%, +0.184% of score), pooler m32 17.35 vs 17.85 us (-2.83%, +0.136%). Restricted sum
**+0.321 +- 0.048% (95%) -> MERGE**; control (28 unchanged shapes) +0.098 +- 0.412% (consistent with 0; no qkv_gate m1/m8
step between these two folds); whole score +0.42%. State: r18bf 1,367.7 MB in 61 storages, the same as r18af (sk_r4
reuses existing planes): **3 copies** on the judge, still 64 MB below the step to 2.
Conclusion: sk_r4 is a MERGE (+0.32% on its two shapes) and costs no memory; r18bf stays at 3 judge copies.

## 2026-10-29 17:07 Round 4, coordinator (5): first-data latency after the gate is the opening burst's queue, not DRAM latency or translation
Hypothesis (coordinator 17:00): gemm's router (first group at 2.3-2.6 us after the first CTA's start, TMA or cp.async)
and skinny's xsq (first multiply at ~3.3 us) wait on something beyond a DRAM round trip (~0.35-0.5 us): page walks
after the gate, many storages, or many SMs at once.
Experiment: `kernels/lab/measure/fdl.py` (new; module okc_measure_fdl_v1): G CTAs of T threads, every thread issues L
16-byte-apart ld.global.cg loads at once (L x T x 16 bytes a CTA); thread 0 stamps clock64 when its first load's value
is in a register and when its last one is; CTA region bases (up to 64) come in the kernel parameters, so no load
precedes the first data load. Each launch: the state's setup, judge2's 1 GiB torch.sum gate, the kernel (plain
launches). States: warm (region read again right after the gate: lines in L2), touched (read just before the gate),
pagetouch (one line per 2 MiB page read before the gate, the kernel reads other lines of those pages), fresh (pages
never touched since allocation: a new slice of a 40 GiB pool each launch), rot4 (four regions in turn: last read
~140 launches and gates earlier), st61 (CTA i reads storage i % 61 of 61 allocations), dense (all CTAs in one span).
24 launches each, all shuffled. `MODAL_PROFILE=rajatdandekar python3 kernels/lab/measure/fdl.py --reps 24` ->
results/fdl_20261029_170521.json (log results/fdl_run1.log, 68 s, ~$0.09).
Measured (us from the CTA's own start at 1.97 GHz; median over launches of the median CTA, [slowest CTA]):

| request at once | warm (L2) | touched | pagetouch | fresh | rot4 | st61 | dense |
|---|---|---|---|---|---|---|---|
| 1 line, 1 SM | 0.31 | 0.46 | 0.46 | 0.57 | 0.54 | 0.55 | 0.48 |
| 1 line on each of 132 SMs | 0.56 [0.85] | 0.56 [0.83] | 0.56 | **1.29 [1.73]** | 0.55 | 0.55 | 0.56 |
| 16 KB a CTA (2 MB) | 0.25 [0.28] | 0.25 | 0.25 | 0.20 | 0.20 | 0.25 | 0.25 |
| 64 KB a CTA (8.3 MB) | 0.40 [0.46] | 0.40 [0.48] | 0.40 | **1.03 [1.50]** | 0.40 | 0.41 | 0.40 |
| 256 KB a CTA (33 MB) | **1.87 [2.83]** | 1.96 [2.97] | 1.99 | 2.36 [4.79] | 2.04 | 1.88 | 1.81 |

Thread 0's last data at 256 KB a CTA: 7.95-8.01 us in every touched state (33 MB at ~4.1 TB/s), 8.27 fresh; at 64 KB
2.33-2.42 (fresh 2.57); at 16 KB ~1.0 (fresh 1.49).
Conclusion: what sets the first data after the gate is how much the SMs request at once. With 256 KB a CTA (33 MB
GPU-wide) the first line lands ~1.9 us after the CTA starts (2.8-3.0 us for the slowest CTA) even when the region is
in L2 (warm 1.87), for one allocation or 61 storages, dense or one page per CTA, just touched or last touched ~140
launches ago: the first request waits in the same queues as everything issued with it, and the stream behind it
still runs at the HBM rate (8 us for 33 MB). That is the router's 2.3-2.6 us and xsq's ~3.3 us: both issue their whole
opening (12.6 MB / ~7 MB GPU-wide, deep stages a CTA) at once. It is plain memory-system queueing, not DRAM latency
(one cold line: 0.46 us) and not translation: page walks cost only on pages never touched since allocation (+0.1 us
on one SM, +0.4-0.7 us median and +1.0-1.9 us for the slowest CTA when every SM walks at once), and the judge's
weights are touched by prepare(), the copies and the capture before any timed replay; st61 and dense show that the
storage count and layout do not matter. No legal layout fix is needed. For a kernel the lever is the opening order: a
first stage of 16-64 KB a CTA lands in 0.25-0.4 us, so a kernel that idles until stage 0 can start computing ~1.5 us
earlier, but a stream that saturates HBM ends at the same time either way. (Odd but small: one line on each of 132 SMs
takes 0.56 us even from L2, 0.31 on one SM; probably the 132 simultaneous constant-bank fetches of the kernel
parameters, not tested.) Stopping here, as the coordinator asked for the queueing case.

## 2026-10-29 17:24 Round 4, coordinator (6): r18cf (c_r4f in place of c_r4) against r18bf, first container
Experiment: `harness/judge2.py r18cf_round4 r18bf_round4 r18cf_round4 r18bf_round4 --copies 4 --pairs 40` ->
results/j2_20261029_172317_r18cf_round4+r18bf_round4+r18cf_round4+r18bf_round4.json (log
results/j2_coord4_r18cf_vs_r18bf.log, 249 s with the new fold's compile, ~$0.31); `--sizes` on r18cf (log
results/j2_coord4_sizes_r18cf.log, ~$0.10). Static: tile's, compress's (c_r4f, saved 17:11:50) and skinny's sections in
staging/r18c_round4.py are byte-identical to their owners' files.
Measured: 9/9 tests in all four listings, every checked replay correct. Changed shapes from the configs: pooler m16
(11-bit c4w2 -> 12-bit c12w2) 14.71 vs 15.12 us (-2.71%, +0.132% of score); unpooler m16 (c12w2 with the new ps key)
14.57 vs 14.46 us (+0.72%, -0.034%); unpooler m32 (new c4ex) 17.50 vs 17.84 us (-1.90%, +0.091%). Restricted sum
+0.189 +- 0.099% (95%) -> MERGE, but within 0.1% of the 0.15% threshold; control -0.030 +- 0.342%. State: r18cf
1,321.8 MB in 56 storages (45.9 MB below r18bf's 1,367.7) -> 3 copies on the judge (3.25), 110 MB below the 2-copy step.
Next: the same comparison in two more containers (running), as the recipe asks near the threshold.

## 2026-10-29 17:28 Round 4, coordinator (6b): r18cf against r18bf in two more containers: MERGE, +0.20%
Experiment: the same command twice more -> results/j2_20261029_172646_... and _172647_r18cf_round4+r18bf_round4+
r18cf_round4+r18bf_round4.json (logs results/j2_coord4b / coord4c_r18cf_vs_r18bf.log, 141 / 140 s, ~$0.35 together).
9/9 tests in every listing, every checked replay correct.
Measured (restricted sum, 95%; per shape r18cf vs r18bf):

| container | restricted | pooler m16 | unpooler m16 | unpooler m32 | control |
|---|---|---|---|---|---|
| 1 (17:23) | +0.189 +- 0.099% | 14.71 vs 15.12 (-2.71%) | 14.57 vs 14.46 (+0.72%) | 17.50 vs 17.84 (-1.90%) | -0.030 +- 0.342 |
| 2 | +0.226 +- 0.099% | 14.50 vs 14.77 (-1.90%) | 14.47 vs 14.37 (+0.75%) | 17.06 vs 17.67 (-3.48%) | -0.014 +- 0.317 |
| 3 | +0.194 +- 0.013% | 14.51 vs 14.65 (-0.93%) | 14.37 vs 14.30 (+0.45%) | 16.81 vs 17.42 (-3.53%) | +0.117 +- 0.264 |

Mean +0.203% (sd between containers 0.020; ~+-0.05% at 95% over the three), all three above 0.15%.
Conclusion: r18cf is a MERGE over r18bf: +0.20% of score, from unpooler m32 (c4ex, -1.9 to -3.5%) and pooler m16 (12-bit
c12w2 in place of 11-bit c4w2, -0.9 to -2.7%, smaller and container-dependent). unpooler m16 is slower in all three
containers (+0.45 to +0.75%, ~0.07-0.11 us, -0.02 to -0.035% of score): c_r4f's new c12w2 version loses to c_r4's there,
so routing unpooler m9-16 back to c_r4's version would add ~+0.03%. State 1,321.8 MB, 3 judge copies.

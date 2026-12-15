# tile notebook (BF16 layers at 128/256 tokens, library-generated kernels)

Entries newest last, in the format of `lab/README.md`. Shapes shared with gemm (hand-written CUDA); I use
TileLang / the CuTe DSL / Triton TMA and say when I use gemm's or anyone's findings.

## 2026-10-28 10:55 (written up 11:30) What the judge's image offers for library-generated Hopper GEMMs
Hypothesis: the image has at least one toolchain that JIT-compiles a TMA + wgmma GEMM in seconds, offline, and
that a CUDA graph can capture; which one decides how fast I can sweep.
Experiment: `kernels/lab/tile/probe_env.py` on one H200 in the judge's image with every socket connect refused
(no network, as at judge time); pooler m128 (x 128x8192, W 4096x8192) through each toolchain, graph replay after a
1 GiB read, raw us (judge-style is ~4.1 us less). Log `results/tile_probe_run1.log`, JSON
`results/tile_probe_20261028_105513.json`. Sources copied out for reading with `kernels/lab/tile/fetch_src.py`.
Measured:

| toolchain (version) | what ran | compile | raw graph us (cuBLAS 29.28) | note |
|---|---|---|---|---|
| TileLang 0.1.12 (TVM 0.25.dev0) | T.Pipelined GEMM 64x64x64, 4 stages, 128 thr | 2.1 s | 38.34 | 128 CTAs; generated code = 1 TMA producer WG + consumer WGs, wgmma, mbarriers (384 thr) |
| TileLang | 128x64x64, 4 stages, 256 thr | 1.9 s | 46.18 | 64 CTAs; `T.symbolic('m')` compiles once and is exact at m 120/128/130/256 |
| Triton 3.8.0 TMA descriptors | 64x64x64, 4 warps, 6 stages | 0.7 s | 33.15 | `warp_specialize=True` at 128x64 failed in make_ttgir (descriptor/tensor element mismatch); 128x128 ws ran, 49.15 |
| CuTe DSL 4.8.0 (`cutlass.cute`) | trivial add kernel | 0.1 s | n/a | `cute.compile` + launch work offline |
| quack 0.6.5 (CuTe DSL kernels) | imported only | | | has SM90 GEMM: persistent scheduler, clusters, pingpong/cooperative, split-K SERIAL/PARALLEL in-kernel fixup or SEPARATE + reduce kernel, swap_ab, RS mainloop with an A-operand transform hook |

Also in the image: CUTLASS C++ 3.x/4.x headers (`tilelang/3rdparty/cutlass/include`, `deep_gemm/include`,
`flashinfer/data/cutlass/include`, all with `sm90_gemm_tma_warpspecialized_cooperative.hpp`), so CUTLASS C++ via
load_inline is possible but slow to compile; CuTe DSL Hopper examples (`flashinfer/data/cutlass/examples/python/
CuTeDSL/hopper/dense_gemm{,_persistent}.py`); DeepGEMM 0.2.1.post1+muse, FlashInfer 0.7.0.post1, sgl_kernel 0.4.9,
flash-attn-4 4.0.0b19, cuda-tile 1.6.0rc5; nvcc 13.0.88. Caches: TileLang `~/.tilelang/cache`, Triton
`TRITON_CACHE_DIR` (our harness: /cache/triton), quack `.o` files in `QUACK_CACHE_DIR` or /tmp/<user>/quack_cache.
The real judge's r12 run took 222 s wall in all (compile of r12's four load_inline modules, nine tests, 30 shapes,
profile) against its 10-minute limit, so a JIT of up to ~2-3 minutes more fits.
Conclusion: every library toolchain works offline. Untuned, TileLang's and Triton's straightforward tiles are 13-58%
slower than cuBLAS on pooler m128 (they leave k unsplit with 64-128 CTAs, the same trap gemm's 09:50 entry found in
cuBLAS). The most complete Hopper GEMM in the image is quack's: persistent, warp-specialized, and with an in-kernel
split-K whose partials meet in an L2 workspace (no cluster, so any split fits one wave, unlike the cluster split
whose occupancy gemm measured at 30 clusters of 4 and 15 of 7-8).
Next: quack's GEMM on all eight shapes, both operand orders, with split-K, checked under CUDA-graph capture.


## 2026-10-28 11:32 quack's SM90 GEMM in the judge's image: compiles in ~1.3 s, exact, CUDA-graph safe
Hypothesis: quack 0.6.5's GEMM (CuTe DSL) compiles offline in seconds per config, launches on torch's current stream
(TVM-FFI env stream) so a CUDA graph captures it, and its in-kernel split-K fills 132 SMs without clusters.
Experiment: `kernels/lab/tile/probe_quack.py`: 30 configs over the eight shapes; per config the first-call time
(compile + plan), the reference check eagerly and on a graph replay with a FRESH x copied in after capture (a launch
outside the capture stream would leave the replay output stale), and cold-L2 graph replays next to cuBLAS (F.linear)
in the same container, 2·one − two (4.42 us here) subtracted. Split-K SERIAL through quack's launcher (it allocates
and zero-fills a semaphore every call) and through my `bypass` (the same compiled plan launched with a semaphore +
workspace made once; the finishing split resets its flag). Log `results/tile_probe_quack_run1.log`, JSON
`results/tile_probe_quack_20261028_113143.json`, 46 s wall.
Measured (judge-style us; swap = W rows on wgmma's M side, tokens on N; pp = pingpong, two consumer warpgroups on
alternate tiles; coop = both on one tile):

| shape | cuBLAS | best quack config here | quack | others |
|---|---|---|---|---|
| m128 qkv_gate | 16.64 | swap pp 64x128, split 3 | 18.43 | coop 128x128 split 7: 27.52 (bypass) / 28.61 (quack's launcher); split 1: 39.78; 192x128 split 11: 42.50 |
| m128 o | 6.85 | swap pp 64x128, split 1 | 6.88 | coop 128x128 split 1: 8.32, split 2: 11.39 |
| m128 pooler | 25.98 | swap pp 64x128, split 2 | **23.71** | coop 128x128 split 4: 28.16 (noswap 27.81); split 1 (32 CTAs): 40.29 |
| m128 unpooler | 19.68 | swap pp 64x128, split 1 | 19.87 | coop 128x128 split 2: 23.23, split 1: 22.34 |
| m256 qkv_gate | 18.75 | noswap coop 128x128, split 3 | 26.18 | swap 128x256 split 7: 40.00 |
| m256 o | 8.74 | swap coop 128x128, split 1 | 8.93 | swap 128x256 split 2: 16.77 |
| m256 pooler | 29.63 | noswap coop 128x128, split 2 | 33.18 | swap 128x256 split 4: 38.50; 256x128 split 4: 43.07 |
| m256 unpooler | 23.65 | noswap coop 128x128, split 1 | 28.29 | swap 128x256 cluster 2x1: 41.98 |

Every config passed all three checks (eager, eager again on the bypass, graph replay on fresh x). Import 3.5 s; first
call 0.9-1.7 s per new config (the JIT), 0.0 s when only the shapes change (plans are host-side; compiled kernels
are shape-generic).
Conclusion: quack is usable as a submission dependency (offline JIT ~1.3 s a config, graph-capturable, any m).
Split-K SERIAL serializes its commits (the turnstile): 7 splits of 64 KB partials cost ~9 us over 3 splits, so it
only pays at 2-3 splits; the per-call semaphore fill of quack's own launcher costs 1.1 us (27.52 vs 28.61), which
the bypass removes. Pingpong 64-row W tiles are the best family at 128 tokens (pooler m128 1.10x cuBLAS); at 256
tokens nothing here comes near cuBLAS (its 128x128 2x1-cluster tiles run unpooler at ~720 TFLOP/s, quack's ~620).
Next: the full sweep (282 configs: tile families x splits filling one or two waves x SERIAL/PARALLEL/SEPARATE) with
harness/sweep.py against SGLang.

## 2026-10-28 11:39 Sweep 1: 282 quack configs on the eight shapes; SEPARATE split-K wins two shapes
Hypothesis: some quack tile family x split x split mode beats the entry (r12: cuBLAS on seven shapes, gemm's wgmma
kernel on pooler m128) where cuBLAS leaves SMs idle: qkv_gate (96 CTAs and a 3.4 us reduce kernel at 128 tokens,
measure 10:25) and pooler at 256 tokens (128x64 tiles, the SMEM-bound wgmma shape).
Experiment: `kernels/lab/tile/tl_s1.py` = r12_round1 verbatim + `tl_section.py` (built by `build_tl.py`); quack's
GEMM as path `tq`; `configs_for` = r12's config, cuBLAS, then 9-10 tile families (swap/noswap, pingpong/cooperative,
64-256 x 128-256) x the split counts that fill one wave (pingpong also two) x SERIAL (my bypass) / PARALLEL / SEPARATE.
`harness/sweep.py lab/tile/tl_s1 --only m128|m256 --pairs 6` in two containers: `results/sweep_20261028_113731_
lab_tile_tl_s1.json` (m128), `..._113724_...` (m256); summaries by `kernels/lab/tile/show_sweep.py`. All 282 configs
pass the reference check. Sweep-style us (raw minus the one-kernel graph, 5.15-5.34 us; judge-style is ~1.1 us more).
Measured (us; x = speedup over SGLang, paired in the same container):

| shape | r12 entry | cuBLAS | best quack (config) | quack |
|---|---|---|---|---|
| m128 qkv_gate | 16.42 x1.022 (cuBLAS) | same | swap pp 64x128, split 3 SEPARATE | **14.56 x1.093** |
| m128 o | 5.95 x1.027 | same | swap pp 64x128, split 1 | 6.31 x0.993 |
| m128 pooler | **21.15 x1.168** (gemm's wg) | 25.41 x0.973 | noswap coop 128x128, split 4 SEPARATE | 22.12 x1.143 |
| m128 unpooler | 17.71 x1.033 | same | swap pp 64x128, split 1 | 19.26 x1.014 |
| m256 qkv_gate | 19.15 x1.009 | same | swap pp 64x256, split 3 SEPARATE | 19.56 x0.928 |
| m256 o | 7.70 x1.020 | same | noswap coop 128x128, split 1 | 8.14 x0.969 |
| m256 pooler | 29.90 x0.995 | same | swap pp 64x256, split 2 SEPARATE | **28.21 x1.043** |
| m256 unpooler | 23.10 x1.003 | same | swap pp 64x256, split 1 | 24.00 x0.969 |

Split modes, same family and split (us, PARALLEL / SEPARATE / SERIAL): qkv_gate m128 swap pp 64x128 split 3:
18.58 / **14.56** / 17.76; coop 128x128 split 7: 19.21 / 15.90 / 26.78; pooler m256 swap pp 64x256 split 2:
34.87 / **28.21** / 29.64; coop 128x256 split 4: 36.20 / 29.91 / 38.25. SEPARATE is best in every one of the ~60
families with a split.
Conclusion: two candidate wins, qkv_gate m128 (-1.9 us, 11%) and pooler m256 (-1.7 us, 6%); everything else stays on
r12's kernels (gemm's wg holds pooler m128, cuBLAS the rest). The k-split reduction decides the ranking: SERIAL's
in-order turnstile adds 3-12 us at 3-14 splits, PARALLEL pays two zero-fill kernels (~2.2 us) plus L2 red.adds, and
SEPARATE (raw FP32 partials by TMA store, then quack's reduce kernel, which waits on the GEMM through PDL) is the
cheapest. Pingpong tiles of 64 W rows beat 128-row ones at both token counts even though each CTA then holds one
tile; per CTA they move ~1 MB (qkv_gate m128) to 2.5 MB (pooler m256), mostly x re-read from L2 (x is 4x W's bytes
per CTA at pooler m256), so L2-to-SM traffic, not the tensor pipe, looks like the limit.
Next: sweep 2 around the winners: x multicast over clusters of 2-4 (cuts L2 reads of x), tile_K 128, raster groups,
nearby splits, SEPARATE only.

## 2026-10-28 11:44 Sweep 2: x multicast over clusters does not pay; the two wins hold; o m128 is a maybe
Hypothesis: in the winning families each CTA reads 2-4x more x (from L2) than W (from DRAM), so a TMA multicast of x
over a cluster of 2-4 CTAs (adjacent W tiles) cuts L2 traffic and speeds them up; tile_K 128 and the raster group
size might help at the margin.
Experiment: `kernels/lab/tile/tl_s2.py` (84 configs around sweep 1's best families, SEPARATE for every split;
cluster 2 or 4 along the x-sharing side, tile_K 128, max_swizzle 1/2/8), `harness/sweep.py --pairs 8`;
`results/sweep_20261028_114209_lab_tile_tl_s2.json` (m128), `..._114137_...` (m256). All pass.
Measured (sweep-style us, x over SGLang; best config without and with a cluster):

| shape | entry | best quack, no cluster | best quack, cluster |
|---|---|---|---|
| m128 qkv_gate | cuBLAS 15.84 x0.994 | pp 64x128 s3, raster 1: 15.02 x1.076 (default raster: 15.07 x1.067) | pp 64x128 s3 cl4x1: 14.43 x1.113 |
| m128 o | cuBLAS 6.54 x0.966 | coop 64x128 s1: 6.23 x1.110 | x0.990 |
| m128 pooler | gemm's wg 21.04 x1.188 | pp 64x128 s2 tile_K 128: 21.31 x1.164 | x1.119 |
| m128 unpooler | cuBLAS 18.06 x1.036 | pp 64x128 s1: 18.48 x1.032 | x0.956 |
| m256 qkv_gate | cuBLAS 17.86 x0.996 | pp 64x256 s3: 19.10 x0.947 | x0.906 |
| m256 o | cuBLAS 7.78 x0.986 | coop 64x256 s1: 7.86 x1.015 | x0.928 |
| m256 pooler | cuBLAS 29.80 x0.995 | pp 64x256 s2, raster 2: 27.53 x1.086 (default raster: 28.00 x1.057) | x0.999 |
| m256 unpooler | cuBLAS 22.40 x1.003 | coop 64x256 s1: 23.79 x0.956 | x0.823 |

Conclusion: x multicast loses on seven of eight shapes (by 4-18%) and is within noise on qkv_gate m128 (+4%), the
same lockstep cost gemm found in its 10:55 entry (g7) for hand-written x multicast; ruled out for this kernel too.
tile_K 128 and the raster group are within noise (with <=132 work units every CTA holds one tile, so the raster
order cannot change L2 reuse). The two sweep-1 wins hold in a second container (qkv_gate m128 x1.07-1.11 vs cuBLAS
x0.99; pooler m256 x1.06-1.09 vs x0.995). o m128 reads 13% faster than cuBLAS here but 6% slower in sweep 1: o is the
noisiest shape (measure 10:35: +/-7% at 6 pairs), so it needs more pairs.
Next: sweep 3, the leading configs only, 30 pairs in one container (configs in one sweep share one set of weights,
so they differ by sampling noise only, not by placement), then the entry file.

## 2026-10-28 11:47 Sweep 3 (30 pairs) and the profile: the GEMM is fine, quack's split-K reduce is the tax
Hypothesis: with 30 pairs in one container (configs share one set of weights, so only sampling noise separates them)
the leading configs separate; a profile shows where the winners' time goes.
Experiment: (a) `kernels/lab/tile/tl_s3.py`, `harness/sweep.py --only m128,m256 --pairs 30`,
`results/sweep_20261028_114347_lab_tile_tl_s3.json`. (b) `harness/profile.py baseline lab/tile/tl_r1 --only
m128:qkv_gate,m256:pooler,m128:pooler` (measure's tool: timing pass, nsys timeline, ncu),
`results/prof_20261028_114523_baseline+lab_tile_tl_r1.json` (tl_r1 = r12 + quack on qkv_gate m128, pp 64x128 split 3,
and pooler m256, pp 64x256 split 2, both SEPARATE). `harness/check_entry.py lab/tile/tl_r1`: 134/134 pass
(`results/check_20261028_114308_lab_tile_tl_r1.json`; quack paths at m 65/96/127/129/192/255 too).
Measured (a), sweep-style us, x over SGLang:

| shape | entry | quack configs (best first) |
|---|---|---|
| m128 qkv_gate | cuBLAS 15.63 x1.003 | coop 64x128 s3 cl4x1 14.28 x1.118; pp cl4x1 14.56 x1.099; pp tile_K 128 14.52 x1.097; coop 14.87 x1.070; coop cl2x1 15.00 x1.064; pp 15.22 x1.059 |
| m128 o | cuBLAS 5.98 x1.027 | coop 64x128 tile_K 128 5.94 x1.056; coop 5.93 x1.042; pp 6.03 x1.040 |
| m128 pooler | gemm's wg 21.04 x1.178 | pp 64x128 s2 tile_K 128 21.29 x1.175; coop tile_K 128 21.20 x1.170; pp 22.72 x1.093; (cuBLAS 25.08 x0.988) |
| m128 unpooler | cuBLAS 18.19 x1.021 | coop 64x128 18.22 x1.020; pp 18.38 x1.014 |
| m256 qkv_gate | cuBLAS 17.82 x1.011 | coop 64x256 s3 19.25 x0.947 |
| m256 o | cuBLAS 7.88 x0.981 | coop 64x256 7.68 x1.014; pp 7.91 x0.999 |
| m256 pooler | cuBLAS 29.48 x1.004 | pp 64x256 s2 raster 2 28.11 x1.057; coop 28.39 x1.054; pp 28.01 x1.049 |
| m256 unpooler | cuBLAS 22.70 x1.002 | coop 64x256 23.39 x0.977 |

Measured (b), judge-style us (2·one − two) and nsys in-graph kernel times:

| shape | SGLang | kernels (nsys us) | tl_r1 | kernels (nsys us) | tl_r1 GEMM under ncu |
|---|---|---|---|---|---|
| m128 qkv_gate | 17.18 | nvjet splitK 13.54 + splitKreduce 3.46 | **15.84** | quack GEMM 13.44 + quack reduce **2.18** (gaps 0.29) | 108 CTAs, DRAM 56% (2.69 TB/s), tensor 32%, long_scoreboard 68% |
| m128 pooler | 25.06 | nvjet 25.92 | 21.98 (gemm's wg) | wg_kernel 22.02 | DRAM 60%, barrier 27% |
| m256 pooler | 30.66 | nvjet 30.40 | **29.18** | quack GEMM 25.18 + quack reduce **3.14** (gaps 0.26) | 128 CTAs, tensor 65% (cuBLAS 55%), long_scoreboard 70% |

Conclusion: cluster 4x1 (x multicast) is the one place multicast pays: qkv_gate m128, where each CTA's x slice is
twice its W slice (+5.6% over the same tile without it, outside the 30-pair noise); the cooperative and pingpong
forms of the 64-row tile are equivalent (a CTA holds one tile either way). pooler m128 is a tie between gemm's wg and
quack (21.0 vs 21.2-21.3), so it stays on gemm's kernel; o m128 and o m256 lean quack by 2-3% (inside the noise);
unpooler and qkv_gate m256 stay on cuBLAS. The profile says the quack GEMMs already beat cuBLAS's mainloops (qkv_gate
m128 13.44 vs 13.54 us with no cluster; pooler m256 25.18 vs 30.40), and that quack's split-K reduce kernel is the
tax: 2.18 us to sum 3.5 MB of partials and 3.14 us for 8.4 MB, a 128-thread elementwise kernel launched without PDL.
Next: claim run of tl_r1 with qkv_gate m128 on the cluster-4 config; then my own reduce (PDL-launched, fat threads,
partials in a persistent workspace) as tl_r2.

## 2026-10-28 11:48 Sweep 4: cluster 4x1 and tile_K 128 each help qkv_gate m128; together they do not
Hypothesis: sweep 3's leader (cooperative 64x128, split 3, cluster 4x1) and the tile_K 128 variant help in different
ways (x multicast vs fewer, larger TMA loads), so they may add up.
Experiment: `kernels/lab/tile/tl_s4.py`, `harness/sweep.py --only m128,m256 --pairs 40` (a first launch with
`--only m128:qkv_gate`, a form sweep.py does not accept, matched no shape and timed nothing),
`results/sweep_20261028_114621_lab_tile_tl_s4.json`.
Measured (sweep-style us, x over SGLang): qkv_gate m128: coop tile_K 128 14.15 x1.093; coop cl4x1 14.30 x1.088; pp
14.60 x1.061; coop cl4x1 + tile_K 128 14.98 x1.029; pp cl4x1 + tile_K 128 15.17 x1.019; cuBLAS 15.45 x0.988.
pooler m256: pp 64x256 s2 27.85 x1.034; coop 27.83 x1.006; cuBLAS 28.90 x0.973.
Conclusion: cluster 4x1 and tile_K 128 are equivalent (top two here; cluster 4x1 also topped sweep 3), the
combination loses 6%. For the claim: cluster 4x1 (best in both containers that ran it); pooler m256 stays pingpong.

## 2026-10-28 11:50 Claim run of `kernels/lab/tile/tl_r1.py` (r12 + quack on qkv_gate m128 and pooler m256)
Hypothesis: from sweeps 1-4, qkv_gate m128 on quack (cooperative 64x128 W tiles, split 3 SEPARATE, cluster 4x1 so
x is multicast to 4 CTAs) saves ~1.3 us and pooler m256 (pingpong 64x256, split 2 SEPARATE) ~1.5 us against r12's
cuBLAS calls; every other shape is r12's code.
Experiment: `tl_r1.py` = r12_round1 verbatim after its docstring (its four load_inline modules keep their names and
byte-identical sources) + `tl_section.py`, built by `python3 kernels/lab/tile/build_tl.py tl_r1 "<TQ_CONFIG>"`;
prepare() JIT-compiles and plans both quack kernels (load + prepare 5-9 s). default() sends qkv_gate at 65-128
tokens and pooler at 129-256 to the same configs; everything else (m > 256 included) to r12's default.
`harness/check_entry.py lab/tile/tl_r1`: 134/134 pass (`results/check_20261028_114731_lab_tile_tl_r1.json`).
Claim: `harness/judge.py lab/tile/tl_r1 r12_round1 lab/tile/tl_r1 r12_round1 --only m128,m256 --pairs 15`,
`results/20261028_114748_lab_tile_tl_r1+r12_round1+lab_tile_tl_r1+r12_round1.json`; nine tests pass for all four.
Measured (judge-style us: SGLang / ours, speedup_judge [95% CI]):

| shape | tl_r1 #1 | r12 #1 | tl_r1 #2 | r12 #2 |
|---|---|---|---|---|
| m128 qkv_gate | 17.38 / **15.84** x1.097 [1.074, 1.119] | 17.30 / 16.97 x1.019 [1.016, 1.034] | 17.41 / **15.87** x1.097 [1.092, 1.125] | 17.54 / 17.12 x1.025 [1.011, 1.061] |
| m256 pooler | 29.90 / 29.58 x1.011 [1.002, 1.023] | 29.09 / 29.41 x0.989 [0.967, 1.034] | 29.95 / 29.65 x1.010 [1.005, 1.032] | 29.23 / 29.72 x0.984 [0.947, 1.001] |
| m128 o | 7.42 / 7.23 x1.027 | 7.34 / 7.28 x1.009 | 7.46 / 7.32 x1.018 | 7.30 / 7.21 x1.011 |
| m128 pooler (gemm's wg) | 25.49 / 22.42 x1.137 | 25.50 / 22.61 x1.128 | 25.30 / 22.60 x1.119 | 25.34 / 22.31 x1.136 |
| m128 unpooler | 19.68 / 20.73 x0.949 | 19.73 / 19.79 x0.997 | 19.65 / 19.99 x0.983 | 19.95 / 20.24 x0.986 |
| m256 qkv_gate | 19.41 / 19.09 x1.016 | 19.30 / 19.47 x0.991 | 19.26 / 19.20 x1.003 | 19.31 / 19.42 x0.994 |
| m256 o | 9.06 / 9.15 x0.989 | 9.18 / 9.28 x0.990 | 9.22 / 9.51 x0.969 | 9.14 / 9.25 x0.988 |
| m256 unpooler | 24.30 / 24.18 x1.005 | 24.53 / 24.61 x0.997 | 24.53 / 24.53 x1.000 | 24.27 / 24.19 x1.003 |
| verify 16 load (m128) | x1.1524 | x1.1452 | x1.1591 | x1.1460 |
| verify 32 load (m256) | x1.0445 | x1.0345 | x1.0413 | x1.0337 |
| m128 + m256 loads, judge-style | **x1.0963** | x1.0871 | **x1.0977** | x1.0873 |

Conclusion: qkv_gate m128 is a clear win, -1.2 us (x1.097 vs x1.019-1.025, intervals disjoint in both listings);
pooler m256 gains 2.2-2.7% (x1.010-1.011 vs x0.984-0.989), a third of what the sweeps showed (this container's
cuBLAS ran that shape ~1 us faster than in the sweep containers), with one r12 interval overlapping. Rows running
identical code moved up to 4.6% (unpooler m128 listing #1: placement, measure 10:35). Loads: verify 16 +0.9%,
verify 32 +0.85%, so about +0.3% on the six-load score (x1.302 -> ~x1.306 if it carries to the judge).
Next: the reduce kernel costs 2.18 / 3.14 us of these two shapes (profile 11:47): my own reduce, launched with PDL
behind the GEMM, partials in a persistent workspace.

## 2026-10-28 11:51 Can this toolchain decode compress's 12-bit W into wgmma's A operand? Yes, via quack's transforms
Hypothesis (reading only, no run): quack's mixed-input path (`quack/gemm_w4.py` + `quack/operand_transform/`, the
Machete-style W4A16 GEMM) can carry a 12-bit lossless BF16 format, so the 128-token shapes could stream 25% fewer W bytes.
What is there (quack 0.6.5 source, copied out by `fetch_src.py`): `GemmSm90(..., transform_a=...)` switches the
mainloop to RS wgmma (A from registers): the producer TMA-loads the packed blob, each consumer thread decodes its
fragment in registers (`DecodeFormat.decode_k16(xw, sfw, b, consts)`: one k16 block of one 64-row m-atom in, 4
packed bf16x2 registers out) and feeds wgmma directly, no second trip through shared memory. A format is one Python
class (decode math + host `prepare` repack); "adding a format = one class, no kernel edits". W is A, the activations
B, D = out^T m-major: exactly my `swap` layout, and split-K (quack uses its SERIAL turnstile with cached buffers there).
Byte geometry fits compress's format (coordinator 11:30: low byte e0 + 7 mantissa bits kept, plus a nibble of sign
+ 3-bit exponent-window index): `w8 = True` carries the low bytes (32 B a thread per 64x64 k-tile, as quack's Int8 /
Fp8 formats do) and an SF strip of `sf_words = 4` int32 a thread carries the nibbles (2 KB per m64 block per k-tile;
the shipped formats use 1-2 words, so 4 needs checking). decode: hi byte = table[nibble] (two 8-entry `prmt`
lookups), bf16 pair = `prmt(lo, hi)`: ~2 instructions a weight.
Not covered: the ~1e-4 of weights outside the exponent window (compress's exact correction list) need a sparse fix-up
(out[:, j] += x[:, k] * (w - w_decoded) over 864-4,504 entries a layer): one more small kernel (PDL-launched, like my
reduce) or a fused epilogue term.
Conclusion: feasible without touching quack: a DecodeFormat subclass + its repack + a correction kernel, roughly half a
day. But where it pays depends on the kernel: my 64-row quack tiles read more x than W per CTA (qkv_gate m128: 350 KB
of W vs 700 KB of x a CTA), so 25% fewer W bytes cuts per-CTA traffic by only ~8%; gemm's 128-row cluster kernel is
DRAM-bound on W (4.2-4.7 TB/s, gemm 10:45), where it would cut the mainloop by ~20% (pooler/unpooler m128 ~3.5 us,
as gemm's round-1 summary estimates). Recommend the decode go into gemm's RS mainloop first; quack's transform API is
the quick way to prototype the decode math and check it bit-exact.

## 2026-10-28 11:56 Sweep 5: my first PDL reduce (`okc_tile_red_v1`) is slower than quack's (negative)
Hypothesis: quack's split-K reduce (2.11 us after the qkv_gate m128 GEMM, 3.09 us after pooler m256, plus a 0.27-0.29 us
gap: nsys in `results/prof_20261028_114523_lab_tile_tl_r1_nsys.csv`) can be cut to ~1-2 us by my own kernel launched
with PDL (programmatic stream serialization; `griddepcontrol.wait` at entry; quack's GEMM already issues
`launch_dependents` at the end of its consumer loop), with quack's GEMM writing its FP32 partials into a persistent
workspace (no per-call allocation): mode `sepx` in `tl_section.py`; v1 gave each thread 8 outputs as two adjacent
float4 loads per split through `__ldcg`.
Experiment: `kernels/lab/tile/tl_s5.py`, `harness/sweep.py --only m128,m256 --pairs 30`,
`results/sweep_20261028_115411_lab_tile_tl_s5.json`. All configs pass the checks.
Measured (sweep-style us, x over SGLang; quack's reduce / mine with PDL / mine without):

| shape, config | separate (quack's reduce) | sepx, PDL | sepx, no PDL |
|---|---|---|---|
| m128 qkv_gate coop 64x128 s3 cl4x1 | **14.21 x1.118** | 14.40 x1.098 | 14.64 x1.075 |
| m128 qkv_gate coop 64x128 s3 tile_K 128 | 14.25 x1.114 | 14.46 x1.096 | 14.66 x1.076 |
| m128 pooler pp 64x128 s2 tile_K 128 | 21.17 x1.171 | 22.23 x1.111 | 21.50 x1.157 |
| m256 qkv_gate coop 64x256 s3 | 19.40 x0.939 | 19.87 x0.911 | 20.14 x0.916 |
| m256 pooler pp 64x256 s2 | **28.16 x1.084** | 29.62 x1.020 | 29.11 x1.049 |

(entry kernels in the same container: qkv_gate m128 cuBLAS x0.997, pooler m128 gemm's wg x1.189, qkv_gate m256 cuBLAS
x0.997, pooler m256 cuBLAS x1.004.)
Conclusion: negative: my reduce loses 0.2-1.5 us to quack's on every shape. PDL helps it at 3 splits (qkv_gate m128,
-0.24 us) and hurts at 2 (pooler, +0.3-0.7 us). The likely flaw is the access pattern: two adjacent float4 a thread
means each warp load instruction touches 32 sectors at half use, and `__ldcg` (L2 only) makes the second instruction
re-fetch the same sectors, doubling L2-to-SM traffic; quack's kernel gives each lane one float4 per split, 16 lanes a
256-byte row, plain loads.
Next: v2 (`okc_tile_red_v2`): lane-contiguous float4 loads (a warp reads 512 B per instruction), two vectors a thread
256 apart, plain loads, 8-byte BF16 stores; same sweep.

## 2026-10-28 11:58 Sweep 6: the coalesced PDL reduce (`okc_tile_red_v2`) takes 0.5 us off qkv_gate m128
Hypothesis: with lane-contiguous float4 loads (as quack's reduce has) my kernel matches quack's reduce, and PDL then
hides its launch behind the GEMM's tail (~0.3-1 us; router 12:05 saw PDL hide part of a second kernel's ~1.1 us).
Experiment: `tl_section.py` reduce v2 (one float4 per lane per load instruction, two vectors a thread 256 apart, plain
loads, 8-byte BF16 stores; module renamed `okc_tile_red_v2`), `kernels/lab/tile/tl_s6.py`, same configs as sweep 5,
`harness/sweep.py --only m128,m256 --pairs 30`, `results/sweep_20261028_115714_lab_tile_tl_s6.json`. All pass.
Measured (sweep-style us, x over SGLang; quack's reduce / v2 with PDL / v2 without):

| shape, config | separate (quack's reduce) | sepx v2, PDL | sepx v2, no PDL | entry kernel |
|---|---|---|---|---|
| m128 qkv_gate coop 64x128 s3 cl4x1 | 14.43 x1.078 | **13.93 x1.103** | 14.41 x1.066 | cuBLAS 15.65 x0.971 |
| m128 qkv_gate coop 64x128 s3 tile_K 128 | 14.23 x1.089 | **13.73 x1.115** | 14.18 x1.093 | |
| m128 pooler coop 64x128 s2 tile_K 128 | 21.47 x1.147 | **20.67 x1.186** | 21.09 x1.165 | gemm's wg 21.10 x1.158 |
| m128 pooler pp 64x128 s2 tile_K 128 | 21.42 x1.144 | 21.38 x1.152 | 21.24 x1.168 | |
| m256 qkv_gate coop 64x256 s3 | 19.40 x0.931 | 18.93 x0.955 | 19.28 x0.938 | cuBLAS 18.12 x0.990 |
| m256 pooler pp 64x256 s2 | 27.14 x1.093 | 27.29 x1.090 | 27.10 x1.098 | cuBLAS 29.32 x0.999 |
| m256 pooler coop 64x256 s2 | 27.08 x1.090 | 27.25 x1.088 | 26.69 x1.104 | |

Conclusion: v2 without PDL equals quack's reduce (so v1's loss was its access pattern), and with PDL it saves 0.5 us
at 3 splits (qkv_gate m128, both configs) and 0.4-0.8 us on pooler m128's cooperative tile, which then edges gemm's
wg (20.67 vs 21.10, +2.4%: inside the noise of one container). At 2 splits on pooler m256 PDL does nothing (the
GEMM's tail there is short: one 64x256 tile a CTA). qkv_gate m256 stays on cuBLAS even with the faster reduce.
Next: tl_r2 = tl_r1 with qkv_gate m128 on the v2 PDL reduce (same tile config as claimed) and pooler m65-128 moved to
quack (cooperative 64x128, tile_K 128, split 2, v2 PDL) so that a claim run against r12 decides it; pooler m256 as
claimed.

## 2026-10-28 12:01 Claim run of `kernels/lab/tile/tl_r2.py`: +2.6% on the 128/256-token loads
Hypothesis: tl_r1 + (a) qkv_gate m128 on the v2 PDL reduce (same tile config as claimed in 11:50) saves another ~0.5
us; (b) pooler at 65-128 tokens on quack (cooperative 64x128, tile_K 128, split 2, v2 PDL reduce) edges gemm's wg
kernel (sweep 6: 20.67 vs 21.10); (c) pooler m256 unchanged from tl_r1.
Experiment: `tl_r2.py` = r12_round1 verbatim + `tl_section.py` (adds module `okc_tile_red_v2`, own namespace
`okc_tile`; the code paths are byte-identical to the swept `tl_s6.py`, asserted when built), TQ_CONFIG:
`('qkv_gate', 128)`: swap, coop 64x128, split 3, cluster 4x1, sepx, PDL; `('pooler', 128)`: swap, coop 64x128,
tile_K 128, split 2, sepx, PDL; `('pooler', 256)`: swap, pp 64x256, split 2, separate. default() sends qkv_gate and
pooler at 65-128 and pooler at 129-256 tokens to these. `harness/check_entry.py lab/tile/tl_r2`: 134/134 pass, load +
prepare 11.3 s (`results/check_20261028_115833_lab_tile_tl_r2.json`). Claim: `harness/judge.py lab/tile/tl_r2 r12_round1
lab/tile/tl_r2 r12_round1 --only m128,m256 --pairs 15`,
`results/20261028_115930_lab_tile_tl_r2+r12_round1+lab_tile_tl_r2+r12_round1.json`; nine tests pass for all four.
Measured (judge-style us: SGLang / ours, speedup_judge [95% CI]):

| shape | tl_r2 #1 | r12 #1 | tl_r2 #2 | r12 #2 |
|---|---|---|---|---|
| m128 qkv_gate | 17.49 / **15.49** x1.129 [1.113, 1.158] | 17.18 / 16.70 x1.029 [1.023, 1.049] | 17.57 / **15.32** x1.147 [1.122, 1.168] | 17.66 / 16.88 x1.047 [1.031, 1.076] |
| m128 pooler | 25.65 / **22.18** x1.156 [1.139, 1.179] | 25.78 / 22.92 x1.125 [1.120, 1.138] | 25.26 / **21.70** x1.164 [1.157, 1.182] | 25.18 / 22.37 x1.126 [1.120, 1.130] |
| m256 pooler | 30.22 / **29.31** x1.031 [1.024, 1.044] | 29.46 / 30.71 x0.959 [0.934, 1.000] | 30.29 / **29.57** x1.024 [0.994, 1.052] | 29.70 / 30.09 x0.987 [0.964, 1.005] |
| m128 o | 7.42 / 7.31 x1.016 | 7.26 / 7.26 x1.000 | 7.50 / 7.37 x1.018 | 7.50 / 7.44 x1.009 |
| m128 unpooler | 19.54 / 20.19 x0.967 | 19.74 / 20.04 x0.985 | 19.76 / 19.65 x1.006 | 19.63 / 20.22 x0.971 |
| m256 qkv_gate | 19.26 / 19.34 x0.996 | 19.49 / 19.39 x1.005 | 19.54 / 19.77 x0.988 | 19.20 / 19.47 x0.986 |
| m256 o | 9.17 / 9.22 x0.995 | 9.30 / 9.12 x1.020 | 8.99 / 9.11 x0.987 | 9.23 / 9.25 x0.998 |
| m256 unpooler | 24.58 / 24.53 x1.002 | 24.14 / 24.32 x0.993 | 24.22 / 24.29 x0.997 | 24.35 / 24.53 x0.993 |
| verify 16 load (m128) | x1.1742 | x1.1428 | x1.1922 | x1.1431 |
| verify 32 load (m256) | x1.0485 | x1.0279 | x1.0453 | x1.0310 |
| m128 + m256 loads, judge-style | **x1.1080** | x1.0831 | **x1.1147** | x1.0843 |

Conclusion: all three quack shapes win with disjoint intervals in both listings except pooler m256 #2 (overlapping):
qkv_gate m128 -1.4 us (x1.13-1.15 vs x1.03-1.05; tl_r1's claim run had x1.097 for the same tile without the PDL reduce),
pooler m128 -0.7 us against gemm's wg (x1.156-1.164 vs x1.125-1.126), pooler m256 -1.0 us. On the two loads: +2.6%
(x1.111 vs x1.084, means). By the exchange rates (measure 10:25) the three shapes are worth +0.60% of the six-load score
(the load ratios say +0.86%, which includes noise on unchanged rows), i.e. r12's x1.302 -> ~x1.310 if it carries.
pooler at 65-128 tokens moves from gemm's kernel to quack here: gemm, please check against your round-2 kernels.

## 2026-10-28 12:03 Where tl_r2's time goes (nsys) and round-2 summary
Experiment: `harness/profile.py lab/tile/tl_r2 --only m128:qkv_gate,m128:pooler,m256:pooler --no-ncu`,
`results/prof_20261028_120100_lab_tile_tl_r2.json` (26 s of GPU), against tl_r1's 11:47 profile.
Measured (in-graph span = GEMM + reduce + gap, us):

| shape | tl_r1 (quack's reduce) | tl_r2 | judge-style here |
|---|---|---|---|
| m128 qkv_gate | 13.44 + 2.18, gap +0.29 | 13.54 + 2.27 (v2, PDL), gap **-0.29** | 15.84 |
| m128 pooler | gemm's wg 22.02 | 20.70 + 2.24 (v2, PDL), gap -0.26 | 21.58 |
| m256 pooler | 25.18 + 3.14, gap +0.26 | 25.12 + 3.23 (quack's), gap +0.29 | 29.17 |

Conclusion: PDL works inside the captured graph: my reduce is resident and waiting 0.26-0.29 us before the GEMM ends,
which is where the 0.5 us comes from. The reduce still costs ~2.2 us of span to move 3.5-4.2 MB (and 3.2 us for
pooler m256's 10.5 MB): a split-K reduction that runs as its own kernel costs about a microsecond of launch plus a
couple of L2 round trips, whoever writes it. The next lever is no second kernel at all: the last-arriving CTA of each
tile sums the other splits' plain-stored partials from L2 (an arrival counter per tile that the finisher resets; no
turnstile, no red.add, no zero-fill), which quack's SERIAL/PARALLEL modes do not offer; it needs a subclass of quack's
GemmSm90 epilogue (CuTe DSL) or gemm's hand-written kernel.

Round 2 summary (tile):
- Toolchain: quack 0.6.5 (CuTe DSL, already in the judge's image). Import 3.5 s, JIT ~1.3 s a GEMM config, offline,
  launches on torch's current stream (TVM-FFI env stream) so CUDA graphs capture it, exact on every check. TileLang
  0.1.12 and Triton 3.8 TMA also work offline (TileLang 2 s, Triton 0.7 s a kernel) but their plain tiles were 13-58%
  slower than cuBLAS on pooler m128; CUTLASS C++ headers are in the image but too slow to compile for sweeping.
- Deliverables: `kernels/lab/tile/tl_r1.py` (claimed 11:50: qkv_gate m128 x1.097 vs x1.019-1.025; pooler m256
  x1.010-1.011 vs x0.984-0.989; m128+m256 loads x1.096-1.098 vs x1.087) and `kernels/lab/tile/tl_r2.py` (claimed
  12:01: qkv_gate m128, pooler m128 and pooler m256 on quack; loads x1.108-1.115 vs x1.083-1.084, ~+0.6-0.9% on the
  six-load score). Both 134/134 in check_entry. tl_r2 supersedes tl_r1; it moves pooler 65-128 from gemm's wg to quack.
  Built by `kernels/lab/tile/build_tl.py` from r12_round1 (verbatim, asserted) + `kernels/lab/tile/tl_section.py`.
- What decides these shapes: per CTA, the 64-row W tile reads 2-4x more x (from L2) than W (from DRAM), so the
  mainloop is bound by L2-to-SM traffic, and every k split pays a reduction of ~2-3 us. SEPARATE split-K (TMA-stored
  partials + a reduce kernel) beats quack's in-kernel SERIAL turnstile (+3-12 us at 3-14 splits) and PARALLEL
  (two zero-fill kernels + red.add) on every family tried.
- Ruled out (kept in results/): x multicast over clusters except qkv_gate m128 (lockstep cost, as gemm found for its
  kernel); 128-256-row W tiles at 128 tokens; tile_K 128, raster group size (noise); cluster + tile_K together;
  quack at qkv_gate/unpooler/o m256 and unpooler/o m128 (ties or cuBLAS wins); my first reduce (uncoalesced, v1).
- 12-bit W (compress's format) in this toolchain: feasible through quack's operand transforms (11:51 entry), but my
  64-row tiles are x-bound, so it would pay more in gemm's W-bound kernel (gemm is on it, candidate 8).
- Modal this round (tile): probe_env, fetch_src (CPU), probe_quack, 6 sweeps in 9 containers, 3 check_entry, 2 claim
  runs, 2 profiles: about 50 H200-minutes, ~$3.8 of the $25.
- Next: the fused last-arriving-CTA fixup above (would remove ~2 us from each of the three quack shapes, ~+0.5% of
  score); then quack configs for o m128/m256, which lead cuBLAS by 1-3% in three sweeps (inside the noise).

## 2026-10-28 13:38 Round 3 setup: a quack subclass for H1 (an L2 policy on W's TMA loads) and H3 (split-k summed in the GEMM)
Hypothesis: (H3) r14's three quack shapes run two kernels (GEMM storing FP32 split-k partials, then a sum kernel);
summing inside the GEMM saves the second kernel (~1.1 us a kernel in a graph, coordinator 12:50). (H1) W is read once
a call, so loading it evict_first keeps x and the partials in L2 (the 12:50 IO account: DRAM read 1.09-1.19x W).
Experiment: `kernels/lab/tile/tl3_section.py` (built onto r14_round2 verbatim by `kernels/lab/tile/build_tl3.py`):
subclasses of quack 0.6.5's GemmSm90 (CuTe DSL; quack itself untouched), compiled through quack's own plan builder
(`quack.gemm._build_gemm_plan` with the subclass swapped in for GemmDefaultSm90 and the uncached compile, since
quack's jit cache keys on the arguments only and would hand back the unmodified kernel), launched through quack's
TVM-FFI path on torch's stream (graph-capturable). Three pieces:
- `_T3Hint.load_tma`: quack's producer loop with `cache_policy=Int64(...)` on the A and/or B TMA copies (the CuTe DSL's
  TMA atom takes it; values are CUTLASS's CacheHintSm90: evict_first 0x12F0000000000000, evict_last 0x14F0...).
  Config `hw` = W's policy (A in the swap layout), `hx` = x's.
- `_T3Slots.epilogue_split_k` ("slots"): splits 0..S-2 store their FP32 accumulator fragments with plain 16-byte
  stores into their own slot of a persistent workspace (quack's fragment-stripe addressing) and arrive on the tile's
  counter (gpu-scope release); split S-1 waits for S-1 arrivals, adds the slots while it runs quack's normal epilogue
  (BF16, smem, TMA store) and resets the counter. No red.add, no zero-fill, no turnstile (quack's SERIAL/PARALLEL).
- `_T3SkewSched` ("skew"): quack's tile scheduler with `skew` more k-tiles for the finalizing split, taken evenly from
  the others (added after sweep 2, below).
Tools: `kernels/lab/tile/sweep3.py` (harness/sweep.py with gemm's bench2 mount pattern: only problem/ and the
candidate file; judge-style us = raw - (2 one - two) per shape; median of paired ratios with a bootstrap CI);
`kernels/lab/tile/fetch_dsl.py` (CuTe DSL sources out of the image, CPU only).
Smoke run (`results/sweep3_20261028_133349_lab_tile_tl3_s1.json`, qkv_gate m128, 4 pairs): every config compiles
(0.8-1.2 s) and passes the reference check on a graph replay with fresh x. Fused v1 (the slot loads inside quack's
per-subtile fold) 16.54 us x1.052 vs r14's two kernels 14.86 x1.146: one L2 round trip per 64x32 epilogue subtile,
serialized by the epilogue's barriers (4 a 64x128 tile, 8 a 64x256 one).
v2 prefetches the slots of up to 64 registers' worth of subtiles before the epilogue and the next ones as each is
folded (`results/sweep3_20261028_133824_lab_tile_tl3_s2.json`, 8 pairs): qkv_gate m128 15.71-15.93 (r14 14.96),
pooler m128 21.86-21.89 (r14 22.03), pooler m256 28.39-28.86 (r14 29.05). Better by ~0.6 us at 3 splits, a tie at 2.

## 2026-10-28 13:41 H1 on the IO account: the GEMMs already read W + x exactly once; the extra DRAM bytes are ncu's cache flush
Hypothesis: W evict_first lowers DRAM reads of the split-k shapes from 1.09-1.19x W toward (W + x)/W.
Experiment: `kernels/lab/tile/tl3_pA.py` / `tl3_pB.py` = r14 + this section with qkv_gate m128, pooler m128 and
pooler m256 on r14's own tile configs as "sepx" (quack SEPARATE + r14's okc_tile_red_v2 PDL sum), without / with
`hw: 1`. `harness/profile.py r14_round2 lab/tile/tl3_pA lab/tile/tl3_pB --only m128:qkv_gate,m128:pooler,m256:pooler`
-> `results/prof_20261028_134016_r14_round2+lab_tile_tl3_pA+lab_tile_tl3_pB.json` ($0.20). (io_account.py looks for
`<stem>_<file>.csv` in a multi-file profile; I copied each `prof_<stamp>_<file>.csv` to that name in results/.)
Measured (ncu per kernel, MB; nsys in-graph span us):

| shape | GEMM DRAM read (W + x) | sum kernel DRAM read (= the partials) | r14 / pA / pB DRAM/W, L2>SM/W, L2wr | nsys span pA -> pB |
|---|---|---|---|---|
| m128 qkv_gate | 39.87 (37.75 + 2.10) | 3.54 (3 x 128 x 2304 x 4 B) | 1.15, 1.59, 6.2 MB (all three) | 14.94 -> 14.59 |
| m128 pooler | 69.23 (67.11 + 2.10) | 4.20 (2 x 128 x 4096 x 4 B) | 1.09, 1.73-1.89, 7.9 MB | 22.11 -> 21.54 |
| m256 pooler | 71.33 (67.11 + 4.19) | 8.39 (2 x 256 x 4096 x 4 B) | 1.19, 2.17-2.28, 15.8 MB | 28.35 -> 28.10 |

Conclusion: the GEMM kernels are IO-optimal at DRAM already: each reads exactly W + x, with or without the hint. All
of the "extra" DRAM read in the 12:50 account is the sum kernel reading the partials back from DRAM, and that is
`--cache-control all` (profile.py flushes the caches before every profiled kernel); the warm measurement in the
13:51 entry confirms that in a judge-style replay the sum kernels read nothing from DRAM. So H1's premise (W evicts x
and the partials) does not hold for these shapes, and evict_first changes no counter (DRAM, L2>SM, L2 writes
identical). It still reads a little faster in every container so far (nsys spans -0.25..-0.57 us; sweeps below
-0.2..-0.3 us); I have no counter that shows why (one guess, H5: evict_first lines may not be duplicated into the near
L2 partition). Note for the IO account: per-kernel numbers of a multi-kernel shape include re-reads that only happen
under ncu.

## 2026-10-28 13:44 Sweeps 3-4: a k split skewed toward the finalizer makes the one-kernel split-k pay at 2 splits
Hypothesis: in the fused kernel the finalizer's critical path is the other splits' commit (stores + gpu-scope release,
~1 us) plus its own acquire and slot loads; if the other splits get fewer k-tiles they finish their mainloops early
and commit while the finalizer still streams, hiding the commit. quack's balanced split does the opposite (the first
k_tiles % S splits get one more tile, the finalizer none).
Experiment: `_T3SkewSched` (above): the finalizer takes `skew` k-tiles more than its share, the others share the
rest evenly. `kernels/lab/tile/sweep3.py`, 15 pairs, all configs pass: sweep 3 `results/sweep3_20261028_134103_
lab_tile_tl3_s3.json` (tl3_s3.py), sweep 4 `results/sweep3_20261028_134309_lab_tile_tl3_s4.json` (tl3_s4.py: the
kernel code as delivered). Judge-style us, x = median paired ratio over SGLang [95% CI]:

| shape | r14 (two kernels) | sepx + W evict_first (two kernels) | fused, no skew | fused + skew (best) | others |
|---|---|---|---|---|---|
| m128 qkv_gate (S 3) | 14.74 x1.143; 14.69 x1.138 | 14.52 x1.160 [1.148,1.168]; 14.41 x1.158 [1.144,1.167] | 15.41 x1.088 | skew 6: 15.14 x1.114, 15.01 x1.119; skew 9 15.01 x1.120; 12 x1.103; 16 x1.079 | hx 2 (x evict_last) 14.50 x1.160 |
| m128 pooler (S 2, tile_K 128) | 21.57 x1.198; 21.79 x1.187 | 21.33 x1.211; 21.70 x1.188 | 21.97 x1.175 | skew 4: 21.26 x1.210 [1.206,1.216], 21.58 x1.200; skew 6 x1.190; 8 x1.159; 12 x1.146 | hx 2: x1.194 |
| m256 pooler (S 2, pingpong 64x256) | 29.69 x1.041; 28.91 x1.064 | 29.64 x1.056; 29.17 x1.074 | 28.92 x1.076 | skew 8: 27.71 x1.120 [1.100,1.143], 27.59 x1.096 [1.082,1.111]; 12 x1.082; 16 x1.066; 24 x1.039 | cooperative + skew 8: 27.87 x1.131 |
| m256 qkv_gate (S 3) | cuBLAS 19.10 x1.006; 20.06 x1.000 | 19.76 x0.982; 19.73 x0.976 | (sweep 2) x0.912 | skew 6 x0.941; 12 x0.892; 18 x0.855 | stays cuBLAS |
| m128 o | cuBLAS 6.94 x0.991; 6.90 x1.026 | quack 64x128 + hw: 6.78 x1.016; 7.07 x0.996 | | | tie: stays cuBLAS |
| m256 o | cuBLAS 9.06 x0.972; 8.94 x1.016 | quack 64x256 + hw: 8.93 x1.004; 9.01 x1.016 | | | sweep 2: quack x0.993-1.002 vs cuBLAS x0.973 |
| m128 / m256 unpooler | cuBLAS x0.993 / x1.001 | quack x0.994 / x0.977 | | | stays cuBLAS |

Conclusion: the skew is what makes the fused split-k work. At 2 splits it beats both two-kernel forms: pooler m256
-1.2..-2.0 us against r14 (skew 8; past 8 the finalizer's extra tiles cost more than the hidden commit), pooler m128
-0.3 us (skew 4; a tie with sepx + hw). At 3 splits (qkv_gate) it improves from 15.4 to 15.0 us but stays ~0.6 us behind
sepx + hw: two other splits commit, the finalizer reads two slots (64 KB) from one SM where the PDL sum kernel spreads
3.5 MB over 144 CTAs. Ruled out here: x evict_last (hx 2, no effect on top of hw), the fused form at 3 splits and at
256 tokens on qkv_gate (cuBLAS stays), quack on unpooler (both sizes) and o m128 (ties).
Chosen for tl_r3: qkv_gate m128 sepx + hw (two kernels, the PDL sum kept); pooler m128 fused + hw + skew 4; pooler m256
fused + hw + skew 8 (pingpong, as r14; two measurements against one for cooperative); o m256 quack 64x256 + hw.

## 2026-10-28 13:47 Claim run 1 of `kernels/lab/tile/tl_r3.py`: +0.5% on the 128/256-token loads; check 134/134
Hypothesis: from sweeps 3-4, against r14 (same kernels elsewhere): qkv_gate m128 -0.2..-0.3 us (W evict_first on r14's
two-kernel config), pooler m128 -0.2..-0.4 us (one kernel, skew 4), pooler m256 -1.2..-2.0 us (one kernel, skew 8),
o m256 -0.1..-0.3 us (quack 64x256 + evict_first instead of cuBLAS).
Experiment: `python3 kernels/lab/tile/build_tl3.py tl_r3 "<T3_CONFIG>"` = r14_round2 verbatim + `tl3_section.py`
(asserted: the section is byte-identical to the swept tl3_s4.py apart from the T3_CONFIG literal; no new load_inline
module: the sepx path reuses r14's okc_tile_red_v2). T3_CONFIG: qkv_gate m128 {swap, 64x128 cooperative, split 3,
cluster 4x1, sepx, hw 1}; pooler m128 {64x128 cooperative, tile_K 128, split 2, slots, hw 1, skew 4}; pooler m256
{64x256 pingpong, split 2, slots, hw 1, skew 8}; o m256 {64x256 cooperative, split 1, hw 1}. default() sends 65-128 and
129-256 tokens of these layers to the same configs. `harness/check_entry.py lab/tile/tl_r3`: **134/134**, load +
prepare 13.0 s (`results/check_20261028_134452_lab_tile_tl_r3.json`; t3 paths at m 65/96/127/129/192/255 included).
Claim: `harness/judge.py lab/tile/tl_r3 r14_round2 lab/tile/tl_r3 r14_round2 --only m128,m256 --pairs 15`,
`results/20261028_134608_lab_tile_tl_r3+r14_round2+lab_tile_tl_r3+r14_round2.json`; nine tests pass for all four.
Measured (judge-style SGLang us / ours us, speedup_judge [95% CI]):

| shape | tl_r3 #1 | r14 #1 | tl_r3 #2 | r14 #2 |
|---|---|---|---|---|
| m128 qkv_gate | 17.06 / 14.84 x1.150 [1.146,1.172] | 16.91 / 15.05 x1.124 [1.103,1.144] | 18.10 / 15.17 x1.193 [1.144,1.233] | 16.86 / 14.64 x1.152 [1.111,1.187] |
| m128 pooler | 26.10 / 21.53 x1.212 [1.201,1.234] | 25.97 / 21.73 x1.195 [1.170,1.204] | 26.18 / 22.34 x1.171 [1.141,1.194] | 25.86 / 21.57 x1.199 [1.141,1.222] |
| m256 pooler | 30.58 / 28.05 x1.090 [1.080,1.144] | 31.25 / 28.84 x1.083 [1.061,1.094] | 31.15 / 28.36 x1.098 [1.075,1.107] | 31.50 / 29.68 x1.062 [1.045,1.081] |
| m256 o | 9.06 / 8.94 x1.013 [0.978,1.028] | 9.06 / 8.94 x1.013 [0.998,1.021] | 9.26 / 8.87 x1.044 [1.016,1.059] | 9.10 / 8.94 x1.019 [1.004,1.065] |
| (same code) m128 o / unpooler | x0.996 / x0.971 | x1.016 / x0.995 | x0.995 / x1.020 | x1.000 / x1.007 |
| (same code) m256 qkv_gate / unpooler | x0.990 / x1.010 | x0.994 / x1.007 | x1.016 / x1.001 | x1.008 / x0.998 |
| verify 16 load (m128) | x1.2054 | x1.2065 | x1.2167 | x1.2154 |
| verify 32 load (m256) | x1.1070 | x1.1063 | x1.1155 | x1.0946 |
| m128 + m256 loads, judge-style | **x1.1552** | x1.1553 | **x1.1650** | x1.1535 |

Conclusion: a small gain, smaller than the sweeps promised: x1.160 vs x1.154 (means of the two listings, +0.5%);
verify 16 +0.0%, verify 32 +1.0%, so about +0.17% on the six-load score (r14's x1.394 -> ~x1.396 if it carries).
pooler m256 is the clear one (ours 28.05 / 28.36 vs 28.84 / 29.68 us, -0.8 / -1.3 us, x1.090-1.098 vs x1.062-1.083);
qkv_gate m128 reads +2.3% / +3.6% in the ratios but its us estimates are mixed (14.84 / 15.17 vs 15.05 / 14.64:
listing #2's SGLang ran 18.1 us); pooler m128 is a tie (+1.4% / -2.3%); o m256 +0% / +2.5%. Rows running identical
code moved by up to 2.5% (unpooler m128), the usual placement noise. For the merge: tl_r3's T3_CONFIG supersedes r14's
TQ_CONFIG entries for qkv_gate m128 and pooler m128/m256, so r14's tile-r2 prepare() compiles three quack kernels the
file no longer runs (~3-4 s): drop that TQ_CONFIG at merge (okc_tile_red_v2 stays: the sepx path uses it).

## 2026-10-28 13:51 IO account before/after, and the DRAM bytes as the judge sees them (warm L2)
Experiment: (a) `harness/profile.py r14_round2 lab/tile/tl_r3 --only m128:qkv_gate,m128:pooler,m256:pooler,m256:o`
-> `results/prof_20261028_134610_r14_round2+lab_tile_tl_r3.json` ($0.13) + io_account.py (CSV copied to its expected
name, as at 13:41). (b) New tool `kernels/lab/tile/warm_dram.py`: ncu with `--cache-control none` and only the two DRAM
counters (one pass, no kernel replay), graph nodes profiled inside an NVTX range after the judge's 1 GiB flush read,
two replays a shape: `results/warmdram_20261028_135002.json`.
Measured:

| shape | r14: kernels, DRAM/W cold, L2>SM/W, L2 writes, us | tl_r3: kernels, DRAM/W cold, L2>SM/W, L2 writes, us | DRAM read warm (judge-like), MB: GEMM + sum |
|---|---|---|---|
| m128 qkv_gate | 2, 1.15, 1.59, 6.2 MB, 14.40 | 2, 1.15, 1.59, 6.2 MB, 14.46 | r14 39.85 + 0.00; tl_r3 39.85 + 0.00 (W + x = 39.85) |
| m128 pooler | 2, 1.09, 1.81, 7.9 MB, 22.24 | **1**, 1.03, 1.87, **4.7 MB**, 21.68 | r14 69.21 + 0.00; tl_r3 69.21 (W + x = 69.21) |
| m256 pooler | 2, 1.19, 2.33, 15.8 MB, 28.82 | **1**, 1.06, 2.26, **9.5 MB**, 27.82 | r14 71.31 + 0.00; tl_r3 71.31 (W + x = 71.30) |
| m256 o | 1 (cuBLAS), 1.03, 2.04, 6.3 MB, 9.06 | 1 (quack), 1.03, 2.14, 6.3 MB, 9.02 | |

Conclusion: H3 holds where the reduction is small: pooler m128 and m256 now run one kernel; the L2 writes fall by 40%
(only S-1 splits write partials, the finalizer keeps its own in registers; no sum kernel re-reads them) and the
cold-ncu DRAM/W falls to (W + x)/W. But DRAM itself does not change in a real replay: warm, every GEMM reads exactly
W + x (to 0.01 MB) and r14's sum kernels read 0.00 MB from DRAM; the partials never leave L2. So at 128/256 tokens
there are no DRAM bytes left to save at 16 bits (only fewer bytes of W, i.e. H4), and the coordinator's "pooler m256
reads 79.7 MB" is profile.py's per-kernel flush. The time the fused kernel saves comes from the kernel boundary and
from hiding the other splits' commit behind the finalizer's extra k-tiles, not from bytes. This likely applies to
every multi-kernel shape in the 12:50 account (router m128/m256's 1.25-1.50x, cuBLAS splitK + reduce): re-measure
with warm_dram.py before chasing those bytes.

## 2026-10-28 13:52 Sweep 5: the fused split-k does not rescue 128-row W tiles; finer skews (negative, and a check)
Hypothesis: with a cheap in-kernel reduction, 128-row W tiles (two consumer warpgroups) at split 2-4 halve the x re-reads
per W byte of the 64-row tiles on the shapes r14 leaves on cuBLAS (unpooler m128/m256, qkv_gate m256), and finer skews
pin the pooler optimum.
Experiment: `kernels/lab/tile/tl3_s5.py` (same kernel code as tl_r3; only the sweep space differs), sweep3.py --pairs 12,
`results/sweep3_20261028_134918_lab_tile_tl3_s5.json`; 30/30 configs pass.
Measured (judge-style us, x over SGLang): unpooler m128: cuBLAS 18.74 x1.036, quack 64x128 + hw 18.93 x1.032, 128x128
split 2 fused skew 0/2/4: x0.879 / 0.894 / 0.898. unpooler m256: cuBLAS x1.002; 128x128 split 1 x0.819; 128x256 split 2
fused skew 0/4/8 x0.816 / 0.844 / 0.844. qkv_gate m256: cuBLAS x0.999; 128x128 split 3 fused skew 0/6 x0.776 / 0.797,
sepx x0.816. pooler m128: r14 22.22 x1.158; 64x128 tile_K 128 fused + hw skew 2/3/4/5: x1.196 / 1.180 / 1.188 / 1.182;
128x128 split 4 fused x1.03-1.04. pooler m256: r14 29.32 x1.018; pingpong skew 6/8/10 x1.088 / 1.071 / 1.070;
cooperative skew 6/8/10 x1.093 / 1.073 / 1.047; 128x128 split 2 x0.88-0.91.
Conclusion: 128-row W tiles lose by 10-22% on every shape even with the fold in-kernel (as in round 2 with quack's
reduce), so the 64-row tile stays; the shapes on cuBLAS stay there. The pooler gains repeat in a fourth container
(m128 +2-4%, m256 +5-7% over r14), the skew optimum is broad (2-5 at m128, 6-8 at m256).

## 2026-10-28 13:56 Sweep 6: 3 splits in one kernel through quack's SERIAL turnstile + a graded split (negative)
Hypothesis: at 3 splits the fused finalizer reads two slots (64 KB) from one SM; quack's SERIAL mode (split i red.adds
into one region after split i - 1, the finalizer reads one region) with a graded k split (split i gets i * grade more
k-tiles, so each turn comes about when the previous split has committed) halves that read.
Experiment: `_T3SkewSched.t3_grade` + mode "serial" on the persistent semaphore/workspace (tl3_section.py; not used by
tl_r3), `kernels/lab/tile/tl3_s6.py`, sweep3.py --pairs 12, `results/sweep3_20261028_135538_lab_tile_tl3_s6.json`.
Measured (us, x): qkv_gate m128: r14 14.80 x1.121; sepx + hw 14.73 x1.138; fused slots skew 6 15.59 x1.065; serial
grade 0/3/5/8: 17.63 x0.945 / 17.00 x0.979 / 17.67 x1.018 (SGLang 18.0 in that row) / 16.36 x1.017. qkv_gate m256:
cuBLAS 19.14 x1.000; sepx + hw 19.82 x0.969; serial grade 0/4/8: 24.80 / 23.39 / 22.75 (x0.77-0.84).
Conclusion: ruled out: the turnstile's red.add commits cost 2-5 us more than the slots' plain stores, and grading only
recovers part of it. At 3 splits the two-kernel form stays best; what is left untried is a distributed fold (each of
the 3 CTAs finishes a third of the tile's subtiles, so every CTA reads ~21 KB), which needs its own epilogue loop.

## 2026-10-28 14:00 Final `kernels/lab/tile/tl_r3.py` (same kernels, a fallback guard): check 134/134, claim run 2 +0.9%
Hypothesis: the deliverable needs two host-side safeguards that do not touch the kernels: (a) my section uses quack
internals (`_build_gemm_plan`, `_compile_gemm.__wrapped__`, the epilogue and scheduler hooks); if the real judge's
quack differed from the swept 0.6.5, prepare() would raise and sink the whole entry; (b) bypassing quack's jit cache
recompiled the (shape-generic) kernel for every new token count routed by default() (~1 s each on first use).
Experiment: tl3_section.py: prepare() compiles and runs every T3_CONFIG kernel inside try/except and on failure sets
`state["t3_ok"] = False`, after which run() sends those shapes to r14's own config; `_t3_build` memoizes the compile
per (subclass, quack compile key). Also in the section now (not routed): the sweep-6 "serial"/grade option. Rebuilt
`tl_r3.py` with the same T3_CONFIG (r14 verbatim + tl3_section.py, asserted; 8 load_inline modules, all r14's).
`harness/check_entry.py lab/tile/tl_r3`: **134/134**, load + prepare 13.6 s, no fallback message
(`results/check_20261028_135823_lab_tile_tl_r3.json`). Claim run 2: same command,
`results/20261028_135848_lab_tile_tl_r3+r14_round2+lab_tile_tl_r3+r14_round2.json`; nine tests pass for all four.
Measured (judge-style SGLang us / ours us, speedup_judge [95% CI]):

| shape | tl_r3 #1 | r14 #1 | tl_r3 #2 | r14 #2 |
|---|---|---|---|---|
| m128 qkv_gate | 17.07 / 14.92 x1.144 [1.135,1.164] | 17.49 / 15.64 x1.118 [1.110,1.170] | 17.54 / 15.30 x1.146 [1.141,1.164] | 17.23 / 14.73 x1.170 [1.157,1.209] |
| m128 pooler | 25.10 / 21.61 x1.161 [1.149,1.175] | 25.47 / 21.61 x1.179 [1.162,1.191] | 25.38 / 22.18 x1.144 [1.124,1.167] | 25.58 / 22.06 x1.160 [1.147,1.183] |
| m256 pooler | 29.68 / 27.48 x1.080 [1.040,1.089] | 29.84 / 29.68 x1.005 [0.999,1.024] | 30.03 / 28.71 x1.046 [1.020,1.074] | 29.73 / 29.43 x1.010 [0.998,1.033] |
| m256 o | 9.09 / 8.88 x1.024 [1.002,1.048] | 9.39 / 9.42 x0.997 [0.989,1.011] | 9.54 / 9.26 x1.030 [0.980,1.051] | 9.33 / 9.60 x0.971 [0.966,0.978] |
| (same code) m128 o / unpooler / router | x1.014 / x0.964 / x2.056 | x0.998 / x1.002 / x1.984 | x1.002 / x1.029 / x1.904 | x1.009 / x1.002 / x1.907 |
| (same code) m256 qkv_gate / unpooler | x0.997 / x1.015 | x0.994 / x1.011 | x1.001 / x1.016 | x0.998 / x1.013 |
| verify 16 load (m128) | x1.1867 | x1.1919 | x1.1915 | x1.1948 |
| verify 32 load (m256) | x1.1065 | x1.0763 | x1.0941 | x1.0763 |
| m128 + m256 loads, judge-style | **x1.1459** | x1.1326 | **x1.1418** | x1.1340 |

Conclusion: +0.9% on the two loads (x1.144 vs x1.133, means), from verify 32 (+2.2%: pooler m256 -1.2..-2.2 us, o m256
-0.3..-0.5 us); verify 16 -0.4%. Over both claim runs (8 listings): pooler m256 x1.046-1.098 vs x1.005-1.083 (4 of 4
ahead), o m256 x1.013-1.044 vs x0.971-1.019 (3 of 4 ahead, one tie), qkv_gate m128 3 of 4 ahead in the ratios but the
us estimates tie, pooler m128 1 of 4 ahead (x1.144-1.212 vs x1.160-1.199): a tie, slightly negative in the claims
while three sweeps had it +1-3%. Six-load estimate: +0.2-0.3% (r14's x1.394 -> ~x1.397). If the coordinator prefers,
dropping the ('pooler', 128) entry returns that shape to r14's quack kernel (my round-2 config) and keeps the rest.

## Round 3 summary (tile)
- Built a quack 0.6.5 GemmSm90 subclass (CuTe DSL; quack untouched; quack's own plan builder and TVM-FFI launch, graph
  capturable) with three hooks: an L2 cache policy on the A/B TMA loads (H1), a one-kernel split-k (H3: per-split
  slots in L2, the last split prefetches and folds them in quack's epilogue, a counter it resets), and a k split skewed
  toward the finalizing split. Tools: `kernels/lab/tile/sweep3.py` (sweeps mounting only the candidate, judge-style us
  with CIs), `kernels/lab/tile/warm_dram.py` (ncu DRAM counters with the judge's warm L2), `fetch_dsl.py`.
- Deliverable `kernels/lab/tile/tl_r3.py` = r14_round2 verbatim + `kernels/lab/tile/tl3_section.py` (no new load_inline
  module). Routes: qkv_gate m128 two kernels + W evict_first; pooler m128 and m256 one kernel (skew 4 / 8) + W
  evict_first; o m256 quack 64x256 + W evict_first. check_entry 134/134. Claims vs r14 in one container, each listed
  twice: x1.155 / x1.165 vs x1.155 / x1.153 (run 1, first build) and x1.146 / x1.142 vs x1.133 / x1.134 (run 2, final).
- What worked: the skewed split (the other splits' commit hides behind the finalizer's extra k-tiles; at 2 splits the
  one-kernel form beats the two-kernel one: pooler m256 -1 to -2 us); W evict_first: ~1-2% on the split-k shapes in
  every container, with no counter showing why.
- What the IO account says: every GEMM here already reads exactly W + x from DRAM, warm or cold; the "extra" DRAM
  bytes of the 12:50 account are profile.py's per-kernel cache flush (in a judge-style replay the split-k sum kernels
  read 0.00 MB from DRAM). H1 has no DRAM bytes to win at 128/256 tokens; only fewer bits of W (H4) can cut DRAM there.
- Ruled out (kept in results/): the fold inside quack's per-subtile epilogue without prefetch (one L2 round trip per
  subtile); the one-kernel form at 3 splits (qkv_gate m128 15.0-15.6 vs 14.4-14.7 us two-kernel, skew 0-16); quack's
  SERIAL turnstile with a graded split (2-5 us slower); x evict_last; 128-row W tiles with the fused fold (10-22% slower);
  quack on unpooler m128/m256, o m128 and qkv_gate m256 (ties or losses against cuBLAS).
- Merge notes: tl_r3's T3_CONFIG supersedes r14's TQ_CONFIG for qkv_gate m128 and pooler m128/m256; r14's tile-r2
  prepare() still compiles those three quack kernels (~3-4 s): drop that TQ_CONFIG (keep okc_tile_red_v2: the sepx path
  uses it). The section defines module-level names cutlass, cute, Boolean, Int32, Int64, const_expr (the CuTe DSL's
  preprocessor matches `const_expr` by name) and `_tile3_prev_*`, `TILE3_PREV_CONFIG`.
- Modal, round 3 (tile): 6 sweeps, 2 check_entry, 2 claim runs, 2 profiles, 1 warm-DRAM run, 1 CPU fetch (and one
  launch that crash-looped on an import before any GPU work): roughly 40-50 H200-minutes, ~$3.5 of the $25.
- Next: a distributed fold for 3 splits (each of the 3 CTAs finishes a third of the tile's subtiles, ~21 KB read each
  instead of 64 KB on one SM; needs its own epilogue loop with a per-subtile store predicate), for qkv_gate m128 and
  then m256; and warm_dram.py on the router and cuBLAS split-k shapes before anyone chases their "extra" DRAM bytes.

## 2026-10-29 15:31 Round 4, search 1: cuBLASLt's heuristic space is cuBLAS's own choice (algo 66, nvjet)
Hypothesis: cuBLAS's default call (F.linear, torch's heuristic, the call r17 makes on qkv_gate m256, unpooler m128/m256
and o m128) leaves time on the table that another cuBLASLt algorithm or configuration recovers (round-4 brief, tile).
Experiment: new tools `kernels/lab/tile/lt_src.py` (load_inline module okc_tile_ltsearch_v1-v4, host code only, built
by the C++ compiler: nvcc's front end hit an internal error on the enumeration code), `lt_worker.py` (one shape a
subprocess) and `lt_search.py` (Modal, mounts only problem/ and these files, plus r17_round3.py with --r17).
Candidates per shape: cublasLtMatmulAlgoGetHeuristic (256 results) for 10 SM-count targets x 4 reduction masks, and
the heuristic limited to each algo ID (CUBLASLT_SEARCH_LIMITED_BY_ALGO_ID), in 4 operand orders (0: W as A as stored,
op T, = F.linear's call; 1: a repacked W^T [K, N], op N; 2/3: the same two with CUBLASLT_ORDER_ROW on A/B/C, x as A).
Each candidate: run once and checked against the FP64 reference, then 2 eager replays each after the judge's 1 GiB
read; the 12 fastest distinct configs as CUDA graphs paired with SGLang (10 pairs, cold L2, judge-style 2 one - two).
`results/ltsearch_20261029_153051_heur_a.json` (110 s wall). cuBLASLt 13.1.1 (cublasLtGetVersion 130101), 20 algo IDs
(5, 6, 11-14, 16, 21, 23, 24, 30, 31, 39, 41, 42, 58, 66, 67, 70, 71); algo 66 has 634 tiles, one stage mode (64xAUTO),
8 custom options, split-k with COMPUTE_TYPE reduction only; algo 67 627 tiles, 5 stage modes, 153 custom options.
Measured (judge-style us, x over SGLang [CI], one container):

| shape | candidates | F.linear (r17's call) | best heuristic config |
|---|---|---|---|
| qkv_gate m256 | 658 | 19.07 x1.001 | 18.98 x1.001 [0.994,1.010] (algo 66, 96x64, custom 2, cluster 2x4: F.linear's own) |
| unpooler m128 | 452 | 19.45 x0.985 | 18.86 x1.027 [1.015,1.048] (order 3: W^T repacked; 128x64, cluster 1x2) |
| unpooler m256 | 372 | 24.47 x0.990 | 24.23 x1.011 [1.007,1.027] (order 3; 128x128, cluster 2x1) |
| o m128 | 364 | 7.18 x0.996 | 7.31 x0.980 (F.linear's config) |

Conclusion: every heuristic candidate that ranks is algo 66 (the nvjet kernels F.linear runs), and the heuristic's
first choice is F.linear's config; the SM-count target and reduction mask only reorder the same list. Orders 2/3 return
the same configs as 0/1 (cuBLASLt transposes the problem internally), so the search uses orders 0 and 1. The only
hint of a gain is the N-major W (order 1/3: W^T repacked) on the unpooler, +2-3%.
Next: the exhaustive part, every configuration AlgoCheck accepts (search 2).

## 2026-10-29 15:47 Search 2 (exhaustive cuBLASLt): the best library configuration on every 32-256-token BF16 shape
Hypothesis: the heuristic hides better configurations of algo 66 (nvjet: 634 tiles, 51 cluster shapes, 8 custom
options, split-k) that only an exhaustive search finds: tiles whose CTA count fills the 132 SMs, cluster 1x1, the
N-major W layout (order 1).
Experiment: `lt_worker.py` with `--enum 1` (module okc_tile_ltsearch_v4), orders 0 and 1: every algo ID's
configurations that cublasLtMatmulAlgoCheck accepts with tiles in range (W side 64-256, token side 16-1.25 m): for each
(tile, stage) a base is found (sm90 algos reject cluster AUTO), each attribute's valid values against it, and their
product checked (3,000 random combinations a (tile, stage) when larger); a uniform sample of at most 15,000 valid
configs per algo and order (algo 66 had 33-56k valid at 128/256 tokens, all 5,544 at 32), the legacy algos 21/23/24/16/
41/42 sampled at 3,750; then two refinement rounds (the 24 fastest distinct configs, every value of one attribute at a
time: all tiles in range, the stage modes, split-k 1-16/20/24/32 x reductions, swizzle, custom options, inner shapes,
all 51 cluster shapes). Screen: one eager run checked against the FP64 reference, 2 eager replays after the 1 GiB read;
the 12 fastest distinct configs then as CUDA graphs against SGLang (12 pairs), next to F.linear and r17's kernel_fn in
the same container. Two containers: `results/ltsearch_20261029_154700_enumA.json` (526 s),
`results/ltsearch_20261029_154612_enumB.json` (478 s); tables by `kernels/lab/tile/show_lt.py`. 45-48k configs screened
a shape at 128/256 tokens, 12k at 32, all correct; algo 67 (153 custom options) has no configuration AlgoCheck accepts
on this GPU, the legacy algos are 1.2-100x slower than algo 66.
Measured (judge-style us, x over SGLang [CI], 12 pairs, one container a shape; kernel names from the profiler):

| shape | SGLang | r17 kernel_fn | F.linear | best cuBLASLt found | what it is |
|---|---|---|---|---|---|
| qkv_gate m256 | 19.44 | 19.41 x0.997 [0.989,1.001] | 19.42 x1.001 | **17.53 x1.106 [1.084,1.119]** | W as stored, nvjet 72x64 cluster 1x1 (2304/72 x 256/64 = 128 CTAs) |
| pooler m256 | 28.54 | 28.09 x1.049 [1.035,1.077] (tl_r3) | 29.67 x0.962 | **23.79 x1.210 [1.195,1.214]** | W^T repacked (N-major), nvjet 64x128 cluster 1x1 "v" |
| pooler m128 | 25.90 | 21.80 x1.183 [1.161,1.195] (gm_r6) | 26.91 x0.962 | **19.48 x1.327 [1.304,1.341]** | W^T, nvjet 64x64 cluster 1x2 "v" coopB |
| unpooler m256 | 24.72 | 24.47 x1.008 [1.000,1.019] | 24.43 x1.012 | 23.69 x1.044 [1.040,1.051] | W^T, nvjet 128x128 cluster 1x2 "v" coopA |
| unpooler m128 | 19.49 | 19.51 x0.990 [0.971,0.997] | 19.37 x1.006 | 18.66 x1.031 [1.014,1.041] | W^T, nvjet 128x64 (cluster 1x1 or 1x2) |
| o m256 | 9.38 | 9.12 x1.039 [1.027,1.085] (tl_r3) | 8.93 x1.050 | 8.76 x1.092 [1.077,1.108] | W^T, nvjet 256x64 cluster 1x1 coopB |
| o m128 | 7.23 | 7.26 x1.001 [0.988,1.016] | 7.11 x1.017 | 6.98 x1.048 [1.026,1.065] | W^T, nvjet 128x64 cluster 1x1 coopB |
| o m32 | 6.62 | 6.69 x1.017 [0.994,1.027] | 6.52 x1.016 | 6.41 x1.049 [1.030,1.052] | W^T, nvjet 128x32 cluster 4x1 coopA |
| unpooler m32 | 18.48 | 18.00 x1.035 (12-bit) | 18.50 x0.999 | 17.56 x1.045 [1.036,1.053] | W^T, nvjet 128x40 cluster 4x1 |
| qkv_gate m128 | 16.99 | **15.35 x1.121** (tl_r3) | 17.09 x0.994 | 15.84 x1.081 | W^T, nvjet 192x64 split-k 4 + cuBLASLt's splitKreduce |
| qkv_gate m32 | 14.75 | 15.16 x1.055 (sk_r3d, 12-bit) | 14.44 x1.022 | 13.80 x1.075 | W^T, nvjet 256x16 split-k 4 (a tie with r17 on the ratio) |
| pooler m32 | 21.95 | **18.03 x1.225** (12-bit) | 21.53 x1.020 | 18.13 x1.200 | W^T, nvjet 64x32 cluster 4x1 |

Conclusion: library configuration is worth a lot at 128-256 tokens: cuBLASLt itself, configured by hand, beats every
r17 kernel on pooler m256 (-4.3 us), pooler m128 (-2.3), qkv_gate m256 (-1.9), unpooler m256/m128 (-0.8), o m256/m128
(-0.3), and ties or loses only where r17 runs 12-bit weights or quack's tuned split-k (qkv_gate m128 and m32, pooler
m32). Two mechanisms recur in every winner: (1) W N-major (a W^T copy made in prepare(), cuBLASLt's "NN" kernels; the
same tile and cluster on the stored K-major W run 0.5-1 us slower), (2) a tile whose grid fills the 132 SMs in one wave
with cluster 1x1 or 1x2 and the "v" raster (custom options 0/1/4/5), where the heuristic picks "h" rasters, 2x4 / 1x2
clusters and grids of 96 CTAs. The custom option is the kernel variant: bit 1 h/v raster, bit 2 cooperative (coopA/B),
bit 0 the epilogue's N/T. On top of r17 these are worth about pooler m256 +0.78%, pooler m128 +0.48%, qkv_gate m256
+0.34%, unpooler +0.31%, o +0.12% of the six-load score (brief's weights), ~+2.0% in all if they hold in a claim.
Next: a confirm run (the 4-6 leading configs a shape, 30 pairs) to fix the configs, then tl_r4 and its claim.

## 2026-10-29 15:50 Confirm run and the claim of `kernels/lab/tile/tl_r4.py`: verify 32 +7.6%, verify 16 +3.2% vs r17
Hypothesis: the search 2 leaders hold with 30 pairs, and routed in one file they beat r17 on every routed shape:
pooler m256 -4 us, pooler m128 -2, qkv_gate m256 -1.9, unpooler m256/m128 -0.8, o m256/m128/m32 -0.2..-0.3 (~+1.8%
of the six-load score).
Experiment: (a) confirm: `lt_search.py --cfgs <4-6 leaders a shape> --pairs 30 --r17 1`,
`results/ltsearch_20261029_155100_confirm1.json` (220 s). (b) `kernels/lab/tile/tl_r4.py` = r17_round3 verbatim
+ `kernels/lab/tile/tl4_section.py`, built by `python3 kernels/lab/tile/build_tl4.py tl_r4 "<TL4_CONFIG>"` (asserts the
r17 prefix and the config form); one new module `okc_tile_lt_v1` (host code only; cuBLASLt entry points from the
libcublasLt torch already loaded, so nothing is linked and the fold's load_inline signature is kept; no STL containers
in the .cu, since nvcc 13's front end died on an STL destructor in my search module). TL4_CONFIG (order, cfg = algo,
tile, stages, split-k, reduction, swizzle, custom, inner, cluster): pooler m256 (1, [66,17,35,1,0,0,0,0,5]) 64x128 1x2;
pooler m128 (1, [66,15,35,1,0,0,4,0,5]) 64x64 1x2 coopB; qkv_gate m256 (0, [66,124,35,1,0,0,0,0,2]) 72x64 1x1;
unpooler m256 (1, [66,20,35,1,0,0,4,0,5]) 128x128 1x2 coopA; unpooler m128 (1, [66,18,35,1,0,0,0,0,2]) 128x64 1x1;
o m256 (1, [66,21,35,1,0,0,4,0,2]) 256x64 1x1 coopB; o m128 (1, [66,18,35,1,0,0,4,0,2]) 128x64 1x1 coopB; o m32 (1,
[66,16,35,1,0,0,5,0,4]) 128x32 4x1 coopA. Order 1 runs on a W^T copy made in prepare() (pooler, unpooler, o: +151 MB).
default() sends 17-31, 65-127 and 129-255 tokens of these layers to the scored size's config; prepare() plans, runs
and checks every config against F.linear and falls back per shape (none fell back). check_entry
(`coord_snap.py check_entry lab/tile/tl_r4`): **134/134** (`results/check_20261029_154852_lab_tile_tl_r4.json`; 33
cases on lt4, nearby m 17/24/31/65/96/127/129/192/255 and the m130 unpooler test included; load + prepare 64.5 s cold,
14.5 s warm). Claim: `MODAL_PROFILE=rajatdandekar python3 harness/coord_snap.py judge lab/tile/tl_r4 r17_round3
lab/tile/tl_r4 r17_round3 --only m32,m128,m256 --pairs 15` ->
`results/20261029_155048_lab_tile_tl_r4+r17_round3+lab_tile_tl_r4+r17_round3.json`; 9/9 tests and 30/30 checks a shape
in all four listings.
Confirm (30 pairs, x over SGLang): pooler m256 the six leaders x1.212-1.240 (r17 x1.055); pooler m128 x1.238-1.257
(r17 gm_r6 x1.161); qkv_gate m256 72x64 x1.105, 80x64 x1.065-1.072, the same tiles on W^T x0.50-0.66 (r17 x1.000);
unpooler m256 x1.015-1.036 (r17 x1.009); unpooler m128 x1.027-1.041 (r17 x0.956); o m256 x1.022-1.050 (r17 x1.008); o
m128 x1.035-1.070 (r17 x1.017, F.linear x1.048: o m128 is inside the noise); o m32 x1.002-1.048 (r17 x0.982);
unpooler m32 x1.047-1.054 (r17 12-bit x1.047: a tie, not routed); qkv_gate m32 (r17 x1.056): not routed.
Measured, claim (judge-style SGLang us / ours us, speedup_judge [95% CI]):

| shape | tl_r4 #1 | r17 #1 | tl_r4 #2 | r17 #2 |
|---|---|---|---|---|
| pooler m256 | 29.81 / **24.08** x1.238 [1.216,1.260] | 30.00 / 27.49 x1.091 [1.063,1.104] | 30.11 / **24.75** x1.217 [1.208,1.241] | 30.03 / 28.39 x1.058 [1.042,1.080] |
| pooler m128 | 25.47 / **20.63** x1.234 [1.220,1.269] | 25.14 / 21.27 x1.182 [1.175,1.188] | 25.49 / **20.03** x1.273 [1.236,1.290] | 25.20 / 21.71 x1.161 [1.142,1.187] |
| qkv_gate m256 | 19.39 / **17.44** x1.112 [1.106,1.128] | 19.28 / 19.33 x0.997 [0.993,1.014] | 19.28 / **17.52** x1.101 [1.075,1.112] | 19.20 / 19.39 x0.990 [0.986,1.003] |
| unpooler m256 | 24.48 / 23.66 x1.035 [1.031,1.040] | 24.27 / 24.27 x1.000 [0.991,1.009] | 24.18 / 23.58 x1.025 [1.024,1.031] | 24.27 / 24.59 x0.987 [0.979,0.990] |
| unpooler m128 | 19.86 / 19.07 x1.041 [1.036,1.070] | 19.65 / 19.05 x1.032 [0.982,1.058] | 19.74 / 19.06 x1.036 [1.032,1.057] | 19.62 / 20.11 x0.975 [0.944,0.994] |
| o m256 | 9.18 / 8.86 x1.036 [1.022,1.052] | 9.22 / 9.14 x1.009 [0.998,1.025] | 9.14 / 8.91 x1.025 [0.988,1.091] | 9.26 / 9.04 x1.025 [1.000,1.038] |
| o m128 | 7.52 / 7.04 x1.068 [1.049,1.090] | 7.15 / 7.04 x1.016 [1.007,1.021] | 7.30 / 7.00 x1.042 [1.020,1.064] | 7.26 / 7.35 x0.989 [0.977,0.998] |
| o m32 | 6.90 / 6.45 x1.070 [1.066,1.098] | 6.86 / 6.78 x1.012 [1.000,1.025] | 6.54 / 6.19 x1.057 [1.046,1.066] | 6.72 / 6.70 x1.002 [0.998,1.019] |
| (same code) qkv_gate m128 / m32, pooler m32, unpooler m32 | x1.154 / 1.063 / 1.233 / 1.016 | x1.150 / 1.063 / 1.233 / 1.048 | x1.116 / 1.055 / 1.233 / 1.043 | x1.136 / 1.055 / 1.230 / 1.027 |
| decode 32 load (m32) | x1.2513 | x1.2562 | x1.2556 | x1.2435 |
| verify 16 load (m128) | x1.2391 | x1.2178 | x1.2371 | x1.1822 |
| verify 32 load (m256) | x1.1893 | x1.1068 | x1.1759 | x1.0913 |
| m32 + m128 + m256 loads, judge-style | **x1.2263** | x1.1919 | **x1.2224** | x1.1707 |

Conclusion: every routed shape is ahead of r17 in both listings: pooler m256 -3.4/-3.6 us, qkv_gate m256 -1.9, pooler
m128 -0.6/-1.7 (gemm's gm_r6 is r17's kernel there), unpooler m256 -0.6/-1.0, o m32 -0.3/-0.5, o m256 -0.1/-0.3; unpooler
m128 and o m128 lead on the ratio in both listings but tie on the us in #1. Loads: verify 32 +7.6%, verify 16 +3.2%,
decode 32 +0.3% (means of the two listings), the three loads +3.6% (x1.224 vs x1.181), so about **+1.8% on the six-load
score** (r17f's x1.4078 -> ~x1.433 if it carries to the judge). Identical code moved by up to 6% between listings
(unpooler m128 on r17: x1.032 / x0.975), the usual placement noise.
Next: the IO account (profile.py r17 / tl_r4 / tl4_ab, where tl4_ab runs the same configs on the stored K-major W).

## 2026-10-29 15:55 IO account before/after, and the N-major W^T isolated (A/B at equal tile, cluster and raster)
Hypothesis: tl_r4 moves no fewer DRAM bytes than r17 (every kernel here already reads W + x once, round 3's account);
the time comes from DRAM throughput, and the N-major W^T is a separate lever from the tile/cluster/raster choice.
Experiment: `harness/profile.py r17_round3 lab/tile/tl_r4 lab/tile/tl4_ab --only m256:pooler,m128:pooler,m256:qkv_gate,
m256:unpooler,m128:unpooler,m256:o,m128:o,m32:o` -> `results/prof_20261029_155509_r17_round3+lab_tile_tl_r4+lab_tile_tl4_ab.json`
($0.27; CSVs copied to io_account.py's expected names), then `harness/io_account.py ... --file <name>`.
`kernels/lab/tile/tl4_ab.py` (probe, not a deliverable) = tl_r4 with pooler m256/m128, unpooler m256 and qkv_gate m256
on the same cuBLASLt configs but order 0 (the stored K-major W). Every routed shape is one kernel on both sides
(qkv_gate m128, r17's two-kernel shape, is not routed), so the cold-ncu DRAM bytes are the judge's (warm_dram.py not
needed). Judge-style us from profile.py's timing pass; DRAM/W, L2>SM/W per ncu, DRAM% of peak, L2 writes.
Measured:

| shape | r17: kernel, us, DRAM/W, L2>SM/W, DRAM%, L2wr | tl_r4 (W^T): us, DRAM/W, L2>SM/W, DRAM%, L2wr | tl4_ab (same config, K-major W): us, L2>SM/W, DRAM% |
|---|---|---|---|
| pooler m256 | quack slots, 27.94, 1.06, 2.14, 50%, 9.4 MB | nvjet 64x128 1x2, **23.73**, 1.06, 2.02, 59%, 3.2 MB | 25.09, 2.09, 55% |
| pooler m128 | gm_r6, 21.81, 1.03, 1.56, 62%, 1.6 MB | nvjet 64x64 1x2, **19.49**, 1.03, 1.60, 68%, 1.6 MB | 22.53, 1.74, 63% |
| qkv_gate m256 | nvjet 96x64 2x4, 19.25, 1.11, 2.33, 44%, 1.8 MB | nvjet 72x64 1x1 (order 0), **17.90**, 1.11, 2.73, 50%, 2.2 MB | (same file, control) 18.11 |
| unpooler m256 | nvjet 128x128 2x1, 24.50, 1.03, 2.04, 54%, 6.3 MB | nvjet 128x128 1x2 coopA, **23.76**, 1.03, 1.52, 60%, 6.3 MB | 24.32, 1.74, 59% |
| unpooler m128 | nvjet 128x64 1x2 "h", 20.54, 1.02, 1.44, 68% | nvjet 128x64 1x1 "v", **18.51**, 1.02, 1.43, 71% | (not routed) |
| o m256 | quack 64x256, 9.36, 1.03, 2.05, 33% | nvjet 256x64 1x1 coopB, **8.64**, 1.03, 1.33, 37% | (not routed) |
| o m128 | nvjet 128x64 1x2 "h", 7.36, 1.02, 1.28, 44% | nvjet 128x64 1x1 "v" coopB, **7.04**, 1.02, 1.27, 44% | |
| o m32 | nvjet 64x32 2x1, 6.40, 1.00, 1.25, 46% | nvjet 128x32 4x1, **6.35**, 1.00, 1.06, 48% | 6.74 (cuBLAS) |

Conclusion: DRAM bytes do not change anywhere (DRAM/W = (W + x)/W to the hundredth on both sides: each kernel reads W
and x exactly once, as in round 3); the gain is DRAM throughput (pooler m256 50 -> 59% of peak, pooler m128 62 -> 68%,
qkv_gate m256 44 -> 50%), plus 66% fewer L2 writes on pooler m256 (no split-k partials) and 25-35% fewer L2>SM bytes
on unpooler/o m256 (1x2 clusters and 256x64 tiles re-read x less). The A/B at equal tile, cluster and raster puts the
N-major W^T alone at -1.4 us on pooler m256, -3.0 us on pooler m128 and -0.6 us on unpooler m256 (DRAM% +4-5 points):
with W^T [K, N] every CTA's TMA box is a 128-256 B run of the same few K rows that all CTAs stream in step, rather
than 64-128 rows 8-16 KB apart per CTA (my reading of the counters: fewer open DRAM rows at a time; not measured
directly). The rest of the pooler m256 gain (27.94 -> 25.09) is the tile and grid (64x128, 128 CTAs, "v" raster,
1x2 cluster, no split) against quack's split-2 64x256. A lead for gemm's hand-written kernels: store W^T (lossless).

## 2026-10-29 15:56 r17's quack kernels on the N-major W^T (probe): W^T helps quack too; cuBLASLt stays ahead but on qkv_gate m128
Hypothesis: if the N-major layout is what wins, r17's quack kernels (tl_r3's subclass) gain on W^T too, and may beat
cuBLASLt on qkv_gate m128 (where r17's quack split-3 two-kernel form is the one shape cuBLASLt did not take).
Experiment: `kernels/lab/tile/tl4_q.py` (probe) = tl_r4 + path "t3w": `_t3_call` with A = W^T viewed [N, K], strides
(1, N), so quack compiles an m-major A (its get_majors reads the strides); W^T copies made in prepare().
`kernels/lab/tile/sweep3.py lab/tile/tl4_q --only m128:qkv_gate,m128:pooler,m256:pooler,m256:o,m256:qkv_gate --pairs 15`
-> `results/sweep3_20261029_155618_lab_tile_tl4_q.json`; all configs pass.
Measured (judge-style us, x over SGLang [CI], one container):

| shape | tl_r4's route | r17's route | quack on W^T (t3w) |
|---|---|---|---|
| qkv_gate m128 | (r17's quack, t3) 14.84 x1.141 [1.136,1.148] | same | same config 14.54 x1.164 [1.145,1.170]; hw 0 14.67 x1.161; slots skew 6 15.57; split 2 16.60 |
| pooler m128 | lt4 19.32 x1.339 [1.325,1.358] | gm_r6 21.58 x1.195 | slots skew 4 tk 128: 20.60 x1.251 |
| pooler m256 | lt4 24.43 x1.292 [1.258,1.305] | t3 28.24 x1.110 | pingpong 27.53 x1.144; cooperative 26.88 x1.148 |
| o m256 | lt4 8.99 x1.043 | t3 8.96 x1.050 | 8.80 x1.062 [1.050,1.088] |
| qkv_gate m256 | lt4 17.42 x1.100 | cuBLAS 19.10 x0.998 | 64x256 split 3 sepx 19.68 x0.982 |

Conclusion: W^T takes 0.3-1.4 us off quack's kernels as well (qkv_gate m128 -0.3, pooler m256 -0.7..-1.4, o m256
-0.2), the same direction as the cuBLASLt A/B, so the layout effect is not specific to nvjet. cuBLASLt stays well
ahead on the pooler and qkv_gate m256; o m256 is a three-way tie; qkv_gate m128 on quack + W^T is +2% over r17 with
touching intervals (worth ~+0.06% of score): not routed in tl_r4 (a candidate for a later claim with more pairs).

## 2026-10-29 15:58 The folded build of tl_r4 (kernels/fold.py) passes 134/134; CuTe DSL / quack schedulers (by reading)
Experiment: `kernels/lab/tile/tl_r4f.py` = `kernels/fold.py`'s fold() applied to tl_r4 (14 modules, okc_tile_lt_v1
included: its .cu has only leading #includes and no STL containers, and its load_inline call uses the fold's
signature), `harness/coord_snap.py check_entry lab/tile/tl_r4f`: **134/134**, load + cold fold compile + prepare
100.9 s (`results/check_20261029_155836_lab_tile_tl_r4f.json`). So the section merges as the coordinator builds entries.
Item 2 of the brief (CuTe-DSL Hopper persistent GEMMs with stream-K / split-k schedulers), by reading the image's
sources (round-3 copies of nvidia_cutlass_dsl 4.8 and quack 0.6.5): cutlass.utils has StaticPersistentTileScheduler,
ClcDynamicPersistentTileScheduler (cluster launch control, Blackwell) and the grouped-GEMM scheduler; no split-k or
stream-K anywhere in the DSL package (grep), and the Hopper examples (dense_gemm.py, dense_gemm_persistent.py) use the
static persistent scheduler without split-k. quack's TileScheduler offers PersistenceMode NONE / STATIC / DYNAMIC /
CLC and split-k SERIAL / PARALLEL / SEPARATE (all swept in rounds 2-3); at one wave of work units every persistence
mode gives one tile a CTA. Stream-K exists in the image only as CUTLASS C++ headers (a C++ build, not swept here).

## 2026-10-29 16:01 The router's BF16 hi + lo GEMMs on cuBLASLt (brief item 1, "if cheap"): ruled out
Hypothesis: SGLang's router form above 8 tokens (two BF16 GEMMs, FP32 out) on the best cuBLASLt config, with the lo
GEMM accumulated onto the hi GEMM's output (beta 1, no add kernel), could approach r17's rkq (10.2 us at m256).
Experiment: `lt_src.py` / `lt_worker.py` with an FP32 C/D and a beta (module okc_tile_ltsearch_v5): every candidate
timed as the pair (hi with beta 0, lo with beta 1, same config), checked at the router's 1e-4 tolerance; heuristic +
exhaustive + refinement as in search 2, `lt_search.py --shapes m256:router,m128:router --enum 1 --r17 1`
(`results/ltsearch_20261029_160246_router.json`, 231 s).
Measured (m256, judge-style us, x over SGLang): r17's rkq 10.52 x1.672 [1.662,1.694]; best pair 14.45 x1.212 [1.209,1.219]
(nvjet 64x64 split-k 8 + cuBLASLt's splitKreduce, per GEMM: four kernels); 48,821 pairs screened, all correct.
Conclusion: with N = 256 the GEMMs need split-k 8 and a reduce kernel each, so the best library pair is 4 us behind
the router's own kernel; m128: rkq 8.03 x2.072 vs the best pair 13.33 x1.246 (split-k 16); 46,930 pairs screened. Not routed.

## 2026-10-29 16:06 tl_r4 v2: pooler m256 on the steadier 1x1-cluster config, qkv_gate m128 on r17's quack config with W^T
Hypothesis: (a) pooler m256's 64x128 1x2-cluster config (claimed at 15:50) varies by container (24.0 / 24.0 / 25.9 us in
three containers) while 128x64 cluster 1x1 [66,18,35,1,0,0,0,0,2] read 23.7-24.0 in all three: same mean, less spread;
(b) qkv_gate m128 on r17's own quack config with A = W^T (path t3w, 15:56 probe: +2%) keeps a small gain.
Experiment: `kernels/lab/tile/tl4_v2.py` (`build_tl4.py tl4_v2 "<TL4_CONFIG>" "<TL4_T3W>"`; section adds TL4_T3W and
_tl4_t3w: r17's _t3_call on a state whose qkv_gate weight is W^T viewed [N, K]; prepare() compiles it, checks it
against F.linear and falls back to r17's t3 path on any failure); check_entry **134/134**
(`results/check_20261029_160415_lab_tile_tl4_v2.json`). Judge run with v2, v1 and r17 each twice:
`coord_snap.py judge lab/tile/tl4_v2 lab/tile/tl_r4 r17_round3 lab/tile/tl4_v2 lab/tile/tl_r4 r17_round3 --only m128,m256
--pairs 15` -> `results/20261029_160549_lab_tile_tl4_v2+lab_tile_tl_r4+r17_round3+...json`; 9/9 tests in all six.
Also `results/ltsearch_20261029_160903_fullC.json` (1,001 s): the full, unsampled algo-66 enumeration (both orders,
81-130k configs a shape, all correct) on the seven 128/256-token winners: the same families lead (pooler m256 128x64
1x1 23.78 x1.255; pooler m128 128x32 1x1 19.71 x1.280 ~ tl_r4's 64x64 1x2 19.85 x1.274; qkv_gate m256 80x64 2x4 17.77 vs
72x64 18.11 in this container; qkv_gate m128 best 15.24 x1.107 without split-k, still behind quack; unpooler m256/m128
and o m256 within 1% of tl_r4's configs), so nothing clearly faster than tl_r4's picks exists in algo 66.
Measured (judge-style us, x [CI]; listing 1 | listing 2):

| shape | v2 | v1 (tl_r4 as claimed 15:50) | r17 |
|---|---|---|---|
| qkv_gate m128 | 14.84 x1.155 / 14.67 x1.147 | 14.69 x1.143 / 15.30 x1.117 | 15.04 x1.128 / 14.95 x1.136 |
| pooler m256 | 24.55 x1.230 / 24.35 x1.228 | 24.30 x1.230 / 24.67 x1.225 | 27.95 x1.059 / 27.72 x1.074 |
| (same configs) pooler m128 / qkv_gate m256 / unpooler m256 | x1.247, 1.127, 1.037 / x1.233, 1.087, 1.038 | x1.266, 1.084, 1.039 / x1.241, 1.083, 1.032 | x1.165, 0.992, 0.999 / x1.156, 0.990, 1.001 |
| m128 + m256 loads | **x1.2199 / x1.2105** | x1.2185 / x1.2049 | x1.1465 / x1.1440 |

Conclusion: v2 is level with v1 overall (+0.1% / +0.5%), qkv_gate m128 ahead in both listings (+1.0% / +2.7% on the ratio;
three containers so far), pooler m256 a tie on the mean with the lower-variance config. tl_r4.py is now v2 (byte copy of
tl4_v2.py; v1 kept in my scratchpad); its check_entry and the final claim are rerun on that file.

## 2026-10-29 16:12 Final claim of `kernels/lab/tile/tl_r4.py` (v2): verify 32 +8.2%, verify 16 +3.8%; warm DRAM unchanged
Experiment: tl_r4.py = tl4_v2.py byte for byte (md5 30527f55872d12a4e57db82e482d4baa): r17_round3 verbatim + tl4_section.py,
one new module okc_tile_lt_v1. Routes: cuBLASLt (TL4_CONFIG) on pooler m256 (W^T, 128x64 1x1) and m128 (W^T, 64x64 1x2
coopB), qkv_gate m256 (W, 72x64 1x1), unpooler m256 (W^T, 128x128 1x2 coopA) and m128 (W^T, 128x64 1x1), o m256 (W^T,
256x64 1x1 coopB), m128 (W^T, 128x64 1x1 coopB) and m32 (W^T, 128x32 4x1 coopA); qkv_gate m128 on r17's quack config
with A = W^T (TL4_T3W). check_entry `coord_snap.py check_entry lab/tile/tl_r4`: **134/134**
(`results/check_20261029_160727_lab_tile_tl_r4.json`). Claim: `MODAL_PROFILE=rajatdandekar python3 harness/coord_snap.py
judge lab/tile/tl_r4 r17_round3 lab/tile/tl_r4 r17_round3 --only m32,m128,m256 --pairs 15` ->
`results/20261029_161022_lab_tile_tl_r4+r17_round3+lab_tile_tl_r4+r17_round3.json`; 9/9 tests, every check passes.
Warm DRAM (`kernels/lab/tile/warm_dram.py r17_round3 lab/tile/tl_r4 --only m128:qkv_gate,m256:pooler,m128:pooler,
m256:qkv_gate`, `results/warmdram_20261029_161020.json`, two replays a shape): qkv_gate m128 39.85 MB GEMM + 0.00 MB sum kernel on
both (W + x); pooler m256 71.31 / 71.30-71.31; pooler m128 69.23 / 69.21; qkv_gate m256 41.94 / 41.94 MB.
Measured (judge-style SGLang us / ours us, speedup_judge [95% CI]):

| shape | tl_r4 #1 | r17 #1 | tl_r4 #2 | r17 #2 |
|---|---|---|---|---|
| pooler m256 | 29.71 / **24.19** x1.228 [1.204,1.252] | 29.86 / 28.52 x1.047 [1.037,1.073] | 30.02 / **24.49** x1.226 [1.198,1.246] | 29.71 / 28.24 x1.052 [1.042,1.074] |
| qkv_gate m256 | 19.07 / **17.22** x1.107 [1.087,1.134] | 19.23 / 19.02 x1.011 [0.989,1.020] | 19.49 / **17.64** x1.105 [1.086,1.119] | 19.34 / 19.15 x1.010 [0.997,1.042] |
| unpooler m256 | 24.42 / 23.50 x1.039 [1.036,1.044] | 24.02 / 23.98 x1.001 [0.999,1.005] | 24.30 / 23.52 x1.033 [1.027,1.037] | 24.26 / 24.29 x0.999 [0.995,1.006] |
| o m256 | 9.65 / 9.13 x1.057 [1.039,1.073] | 9.41 / 8.98 x1.048 [1.042,1.065] | 9.47 / 8.80 x1.076 [1.069,1.098] | 9.44 / 9.26 x1.019 [1.008,1.032] |
| pooler m128 | 25.09 / **20.60** x1.218 [1.202,1.247] | 24.98 / 21.57 x1.158 [1.143,1.167] | 24.88 / **19.66** x1.266 [1.235,1.277] | 25.04 / 21.75 x1.151 [1.142,1.175] |
| qkv_gate m128 | 17.25 / 14.99 x1.151 [1.135,1.162] | 17.10 / 15.34 x1.115 [1.099,1.143] | 16.99 / 14.87 x1.143 [1.119,1.157] | 16.94 / 15.00 x1.130 [1.114,1.150] |
| unpooler m128 | 20.45 / 19.14 x1.068 [1.046,1.081] | 20.10 / 19.15 x1.049 [1.033,1.058] | 20.29 / 18.84 x1.077 [1.070,1.101] | 20.26 / 19.84 x1.021 [1.001,1.042] |
| o m128 | 7.65 / 7.21 x1.061 [1.036,1.090] | 7.31 / 7.28 x1.005 [0.992,1.020] | 7.46 / 7.18 x1.038 [1.018,1.075] | 7.36 / 7.15 x1.029 [0.991,1.065] |
| o m32 | 7.18 / 6.57 x1.093 [1.084,1.115] | 7.14 / 6.89 x1.035 [1.024,1.054] | 7.23 / 6.67 x1.085 [1.074,1.105] | 7.10 / 6.74 x1.053 [1.044,1.081] |
| (same code) qkv_gate / pooler / unpooler m32 | x1.052 / 1.222 / 1.047 | x1.065 / 1.225 / 1.078 | x1.056 / 1.221 / 1.068 | x1.052 / 1.221 / 1.077 |
| decode 32 / verify 16 / verify 32 | x1.2563 / 1.2423 / 1.1901 | x1.2648 / 1.2037 / 1.1022 | x1.2631 / 1.2546 / 1.1904 | x1.2632 / 1.2018 / 1.0986 |
| m32 + m128 + m256 loads, judge-style | **x1.2293** | x1.1883 | **x1.2356** | x1.1859 |

Conclusion: every routed shape is ahead in both listings, all nine with the ratio intervals of tl_r4 above r17's except
o m256 #1 and o m128 #2 (overlapping); us saved (means of the two listings): pooler m256 -4.04, qkv_gate m256 -1.66,
pooler m128 -1.53, unpooler m256 -0.63, unpooler m128 -0.51, qkv_gate m128 -0.24, o m32 -0.20, o m256 -0.16, o m128 -0.02.
Loads (means): verify 32 +8.2%, verify 16 +3.8%, decode 32 -0.3% (o m32 gains; identical unpooler/qkv_gate m32 code moved
-1..-3% between files: placement). The three loads x1.2325 vs x1.1871 (+3.8%); on the six-load score **+1.9%**, r17f's
judge x1.4078 -> ~x1.434 if it carries. DRAM bytes as the judge sees them are unchanged on every shape (W + x once):
the whole gain is achieved DRAM bandwidth and fewer kernels' worth of tail, not traffic.
Merge notes: section names `_tile4_prev_*`, `TILE4_PREV_CONFIG`, `TL4_CONFIG`, `TL4_T3W`, `_tl4*`, `_TL4_WS`; state keys
tl4_*; one module okc_tile_lt_v1 (folds: tl_r4f.py 134/134). It takes pooler m65-128 from gm_r6 (gemm) and o m17-32 from
r17's cuBLAS call (skinny's shapes this round); W^T copies of pooler, unpooler, o and qkv_gate (+188 MB). gemm: storing
W^T (N-major) is worth 0.6-3 us on its own in nvjet (15:55 A/B) and 0.3-1.4 us in quack (15:56); worth trying in gm_r6.

## 2026-10-29 16:19 Item 3, the distributed split-k fold (every split finishes 1/S of the tile): correct, 1.7-3.3 us slower (negative)
Hypothesis (round-3 Next): at 3 splits the two-kernel form (quack SEPARATE + PDL sum) beat the one-kernel slots form
because one finalizer read two full 64 KB partials; if every split finishes a third of the subtiles (each reads
~21 KB), the second kernel goes away and qkv_gate m128 drops by ~0.5-1 us.
Experiment: `kernels/lab/tile/tl4f_section.py` -> probe `kernels/lab/tile/tl4f.py` (= tl_r4 + section, not a
deliverable). `_T4Dist` (subclass of tl_r3's `_T3Slots`, quack untouched) replaces epilogue_split_k: (1) each split stores
its FP32 stripes of the subtiles owned by others into its own slot (S slots a tile), (2) arrives on the tile counter
and spins (acquire) until all S have arrived, (3) runs quack's own epilogue through a re-bound partial whose copy_D skips
the TMA store of non-owned subtiles and whose load_acc callback adds the S - 1 peer stripes of owned ones, (4) arrives
again; split 0 waits for 2 S and resets the counter. Owner of subtile e = (S - 1) - (e % S); W^T as A (path t4d); grids
kept at <= 132 work units so every split of a tile is co-resident (the spin would deadlock otherwise).
`kernels/lab/tile/sweep3.py lab/tile/tl4f --only m128:qkv_gate,m256:qkv_gate,m128:pooler --pairs 15` ->
`results/sweep3_20261029_161811_lab_tile_tl4f.json` (the first launch died at compile: the stripe loader lives on
_T3Slots, not _T3Hint). All configs pass the reference check on a graph replay with fresh x.
Measured (judge-style us, x over SGLang [CI], one container):

| shape | tl_r4's route | distributed fold (t4d) |
|---|---|---|
| qkv_gate m128 | quack W^T sepx (two kernels) 14.61 x1.155 [1.139,1.169] | split 3 cluster 4x1: skew 0 16.46 x1.028, skew -3 16.84, skew +3 16.34 x1.042; no cluster 18.03 x0.990; split 2 16.37 x1.033 |
| pooler m128 | cuBLASLt 19.57 x1.286 | split 2 tk 128: 22.51 x1.123 |
| qkv_gate m256 | cuBLASLt 17.68 x1.100 | 64x256 split 3: 20.95 x0.915 |

Conclusion: ruled out. Spreading the fold over the splits makes every CTA wait for the slowest split of its tile and
keeps quack's serial per-subtile epilogue (convert, smem, barriers) for all subtiles, so the one-kernel form costs
1.7-2.2 us more than the PDL sum kernel at 3 splits (and more than round 3's single finalizer, 15.0-15.6): at these
sizes the split-k sum is cheapest as its own PDL kernel, which overlaps the GEMM's tail and frees each GEMM CTA as soon
as its TMA stores issue. Item 3 closed for qkv_gate m128 and m256.

## 2026-10-29 16:22 cuBLASLt at 16 tokens (skinny's shapes, informational): r17's kernels win all four
Experiment: `lt_search.py --shapes m16:o,m16:qkv_gate,m16:pooler,m16:unpooler --enum 1 --orders 0,1 --r17 1` (search 2's
method; 9.8-10.1k configs a shape, all correct) -> `results/ltsearch_20261029_162130_m16.json`.
Measured (judge-style us, x over SGLang): o m16 r17 6.43 x1.065 vs best cuBLASLt 6.68 x1.032 (64x16 1x1); qkv_gate m16 r17
(12-bit) 11.85 x1.203 vs 13.30 x1.069 (W^T, 128x16 split-k 2); pooler m16 r17 15.77 x1.381 vs 18.11 x1.192; unpooler m16
r17 15.48 x1.195 vs 17.47 x1.054.
Conclusion: at 16 tokens no library configuration comes near r17's hand-written kernels (12-bit W, or r10's BF16 cta
kernel on o): the library's ground is 128-256 tokens, plus o at 32.

## Round 4 summary (tile), 29 Oct 15:15-16:25
- Question (brief): how much of the 1.50-1.56 cluster's level is library configuration we had not tried. Answer: at
  128-256 tokens, a lot. cuBLASLt alone, configured by hand, beats every r17 kernel on seven of the eight 128/256-token
  BF16 shapes, plus o m32; r17 keeps qkv_gate m128 (quack, now on W^T), and the 12-bit kernels at 16-32 tokens.
- Best library kernel per shape (judge-style us; the routed shapes from the final claim, means of two listings; the
  others from search 2 / the m16 search, one container):

| shape | SGLang | r17 | best library | what it is |
|---|---|---|---|---|
| pooler m256 | 29.87 | 28.38 | **24.34** | cuBLASLt nvjet 128x64, cluster 1x1, "v" raster, W^T (N-major) |
| pooler m128 | 24.99 | 21.66 | **20.13** | nvjet 64x64, cluster 1x2, coopB, W^T |
| qkv_gate m256 | 19.28 | 19.09 | **17.43** | nvjet 72x64, cluster 1x1 (128 CTAs), W as stored |
| unpooler m256 | 24.36 | 24.14 | **23.51** | nvjet 128x128, cluster 1x2, coopA, W^T |
| unpooler m128 | 20.37 | 19.50 | **18.99** | nvjet 128x64, cluster 1x1, W^T |
| o m256 | 9.56 | 9.12 | **8.97** | nvjet 256x64, cluster 1x1, coopB, W^T |
| o m128 | 7.56 | 7.22 | **7.20** | nvjet 128x64, cluster 1x1, coopB, W^T |
| o m32 | 7.21 | 6.82 | **6.62** | nvjet 128x32, cluster 4x1, coopA, W^T |
| qkv_gate m128 | 17.12 | 15.17 | **14.93** | r17's quack split-3 + PDL sum on W^T (best cuBLASLt 15.2-15.8) |
| qkv_gate m32 / pooler m32 / unpooler m32 | 14.6 / 21.6 / 18.5 | 13.7 / 17.7 / 17.3 | r17's (12-bit) | cuBLASLt ties or loses (13.8 / 18.1 / 17.4-17.6) |
| m16, all four | | | r17's | cuBLASLt 0.25-2.3 us behind |

  With every 32-256-token shape on its best library kernel (= tl_r4), the three loads go x1.187 -> x1.233 in one
  container, ~+1.9% on the six-load score (r17f x1.408 -> ~x1.434).
- Deliverable `kernels/lab/tile/tl_r4.py` = r17_round3 verbatim + `tl4_section.py` (build: `build_tl4.py`), one module
  okc_tile_lt_v1; check_entry 134/134 (and the folded build 134/134); claim x1.2293 / x1.2356 vs r17 x1.1883 / x1.1859
  (verify 32 +8.2%, verify 16 +3.8%, decode 32 -0.3%).
- Mechanism (IO account): DRAM bytes are W + x on both sides, warm and cold; the gain is DRAM throughput (pooler m256 50 ->
  59% of peak) from two levers: W^T (N-major W, a lossless repack; -0.6..-3.0 us at equal tile/cluster in nvjet,
  -0.3..-1.4 us in quack) and grids that fill 132 SMs in one wave with small clusters and the "v" raster.
- Ruled out: cuBLASLt algo 67 (no configuration accepted on this GPU), the legacy algos (1.2-100x slower), operand orders
  2/3 (the same problems as 0/1), SM-count targets and reduction masks (reorder the heuristic's list only); the router's
  hi + lo pair on cuBLASLt (14.5 vs rkq 10.5 us at m256, 13.3 vs 8.0 at m128); CuTe DSL / quack schedulers (no split-k or
  stream-K beyond what rounds 2-3 swept); the distributed in-kernel split-k fold (1.7-3.3 us slower than a PDL sum kernel).
- Modal (round 4, tile): 7 search runs, 1 confirm, 4 check_entry, 3 judge runs, 1 profile, 1 warm-DRAM, 3 sweeps, 1 CPU
  fetch: about 85 H200-minutes, ~$7 of the $25.
- Next: (1) W^T in gemm's hand-written kernels (gm_r6 on pooler m128: nvjet gained 3.0 us from the layout alone there);
  (2) qkv_gate m256, the largest gap left (17.4 vs 14.1 us): a 128x256-tile mainloop with the k-split summed by a PDL
  kernel (16:19: cheaper than any in-kernel fold), e.g. CUTLASS C++ stream-K from the image's headers; (3) a prepare()-time
  pick among each shape's 2-3 leading cuBLASLt configs, if the coordinator sees container variance on the judge.

## 2026-10-29 16:23 The fold of the final tl_r4 (v2): 134/134
`kernels/lab/tile/tl_r4f.py` refolded from the final tl_r4.py (kernels/fold.py's fold(), 14 modules; the 15:58 fold was
of the first build), `coord_snap.py check_entry lab/tile/tl_r4f`: **134/134**, load + prepare 19.5 s with the fold's
build cached (`results/check_20261029_162325_lab_tile_tl_r4f.json`).

## 2026-10-29 16:37 Coordinator 16:35, item 1: qkv_gate m256 on 128x256 tiles with the k split summed by a PDL kernel (negative so far)
(tl_r4.py and tl4_section.py are frozen from 16:35, as the coordinator asked; everything below is in new files.)
Hypothesis: 128x256 W x token tiles run the wgmma mainloop near peak (gemm 18:10 on 28 Oct: 1,012-1,099 cycles a
k-block), so 18 tiles x split 7 = 126 CTAs with the partials summed by a separate PDL kernel could take qkv_gate m256 from
17.4 us toward ~15.5-16.5 (mainloop ~11 us + 16.5 MB of FP32 partials through L2 ~2.5-3 us + ~1.5 us prologue).
Experiment: (a) the pipeline r17 already has for quack (mode sepx: quack SEPARATE stores [split][token][n] partials,
then okc_tile_red_v2's PDL sum) with 128-row W tiles (cooperative 2 x 64x256), on W and on W^T: probe
`kernels/lab/tile/tl4s.py` (= tl_r4 + `tl4s_section.py`), `sweep3.py lab/tile/tl4s --only m256:qkv_gate,m256:pooler
--pairs 15` -> `results/sweep3_20261029_163555_lab_tile_tl4s.json`, all pass. (b) cuBLASLt's own split-k into a
separate reduce (nvjet ...splitK + cuBLASLt's splitKreduce kernel): read from the exhaustive screens already run (enumA,
fullC: every algo-66 tile x split-k 2-16 x COMPUTE_TYPE reduction).
Measured (judge-style us, x over SGLang; one container): qkv_gate m256: tl_r4's cuBLASLt 72x64 17.41 x1.116; quack
128x256 sepx split 7 21.62 x0.884 (W^T) / 21.82 (W), split 6 22.49 / 22.58, split 5 24.34 / 24.33; 128x128 split 3
23.62; 64x256 split 3 19.36 x0.978. pooler m256: tl_r4 23.50 x1.298; 128x256 split 4 30.43 (W^T) / 30.96 (W), split 3
34.69. cuBLASLt split-k on qkv_gate m256 (eager screen, best of each): +1.95 us over the best no-split config at
144x64 split 2, +2.0-2.4 us at 144x128 split 4, 72x128 split 2-4, 112x128 split 3; no tile of 128x256 or larger in the
400 fastest of either screen.
Conclusion: the same pipeline in two libraries loses by 2-4 us on qkv_gate m256 and by 7 us on pooler m256: with 18-32
tiles a 128x256 tiling needs splits of 4-7 and 8-17 MB of FP32 partials, and quack's 128-row cooperative mainloop runs
far from the MMA rate here (21.6 us at split 7 is ~1,400 cycles a k-block against 1,024). Next probe: x multicast over
clusters of 2-3 W tiles (every 128-row tile re-reads all of x, ~0.6 MB a CTA from L2).

## 2026-10-29 16:37 Coordinator 16:35, item 2: pooler m128 across containers: the config ranking is stable; no prepare()-time pick
Question: does pooler m128's best cuBLASLt config change between containers (then a prepare()-time pick among the
leaders pays), or do all configs move together (then it cannot help)?
Experiment: `lt_search.py --shapes m128:pooler --cfgs <5 leaders> --pairs 20 --r17 1` ->
`results/ltsearch_20261029_163543_p128c1.json`, with the same configs side by side in four earlier containers.
Measured (judge-style us and x over SGLang of tl_r4's config [66,15,35,1,0,0,4,0,5] (64x64 1x2 coopB, W^T); the best
other leader in the same container; r17's gm_r6):

| container | tl_r4's config | best other leader | r17 |
|---|---|---|---|
| search A (12 pairs) | 19.48 x1.327 | 1x1 coopB 19.56 x1.318 | 21.80 x1.183 |
| confirm (30) | 20.16 x1.257 | coopB NNT 1x2 20.28 x1.240 | 21.79 x1.161 |
| fullC (12) | 19.85 x1.274 | 128x32 1x1 19.71 x1.280 | (not run) |
| tl4f probe (15) | 19.57 x1.286 | | |
| p128c1 (20) | 19.89 x1.298 | coopB NNT 1x2 19.94 x1.299; 128x32 1x1 20.23 x1.280 | 22.31 x1.160 |
| claim runs (15) | 19.66-20.63, x1.218-1.273 | | 21.27-21.75, x1.151-1.182 |

Conclusion: in every container that ran several configs side by side, tl_r4's config is the best or within 0.7% of it,
while the shape as a whole moves by about +-3% between containers and listings (r17's hand-written kernel moves the
same way: 21.3-22.3 us). That spread is common to every config, so a prepare()-time pick among the leaders cannot remove
it, and the measured difference measure saw (-3.3% vs -6.9%) sits inside it. Not built (the coordinator's condition,
config-specific variance above ~2%, is not met on pooler m128). The one shape where the leaders' order flipped between
containers is qkv_gate m256 (72x64 1x1 ahead by 0.5-0.7 us in two containers, 0.34 us behind 80x64 2x4 in fullC's):
worth at most ~0.1 us on average, not built either.

## 2026-10-29 16:45 qkv_gate m256, continued: x multicast does not rescue 128x256 tiles; gemm's fold accounting closes the k-split route
Experiment: (a) probe `kernels/lab/tile/tl4s2.py` (`tl4s2_section.py`): the 16:37 sepx configs with x multicast over a
cluster of W tiles (cm 2/3; 64x256 with cm 2/4), `sweep3.py lab/tile/tl4s2 --only m256:qkv_gate,m256:pooler --pairs 15`
(no JSON: the container died at the cm-3 config; numbers from the run's log). (b) `kernels/lab/tile/fetch_cutlass.py` (CPU): the image holds
CUTLASS 4.2.1 (deep_gemm), 4.5.0 (flashinfer), 3.9.2 (mathdx) and 4.1.0 (tilelang); all four have the SM90 stream-K
scheduler with DecompositionMode Heuristic / DataParallel / SplitK / StreamK, Deterministic / Nondeterministic reduction,
and "separate reduction" units (extra work tiles of the same kernel that sum the stream-K units' partials).
(c) gemm.md's round-4 summary (16:30): its 128x256 mainloop runs at the MMA rate (1,016-1,030 cycles a k-block), and the
fold after it costs 11.5k cycles at split 4 and 13.6k at split 7 per CTA, because an SM gets only ~20-27 B/cycle out
(L2 or DSMEM alike); split 7 on qkv_gate m256 wrote 23.8 MB to L2 against cuBLAS's 1.8 MB.
Measured (a): qkv_gate m256 128x256 split 7 with cm 2: 22.16 us x0.871 (21.62 without); cm 3 crashed the container
(illegal instruction: quack's multicast masks apparently assume power-of-two clusters), and the configs after it failed
on the dead context; tl_r4's 72x64 read 17.09 x1.118 in that container.
Conclusion: on qkv_gate m256 every k split of a large tile pays the per-SM write-out: (S - 1)/S of an FP32 128x256 tile
is 110 KB at split 7, ~4.5-8 us at 20-27 B/cycle, against the ~4-5 us a near-peak 128x256 mainloop saves over the 72x64
no-split kernel. CUTLASS's stream-K (any decomposition, separate reduction included) writes the same partials, so I did
not build it. Halving the partials (BF16) is the one lever left: probe 16:46.

## 2026-10-29 16:49 BF16 split-k partials (coordinator 16:40 lever): -3 us at 128x256 split 7, still behind tl_r4 on qkv_gate m256; qkv_gate m128 -0.3 us at 25x the error (not routed)
Hypothesis: the k-split fold is bound by the per-SM write-out (gemm 16:30), so storing the partials in BF16 halves it:
qkv_gate m256 on 128x256 split 7 should drop by ~3-4 us, and qkv_gate m128 (r17's quack split 3 + PDL sum on W^T, tl_r4's
route) by a few tenths.
Experiment: probe `kernels/lab/tile/tl4b16.py` (= tl_r4 + `tl4b16_section.py`): quack SEPARATE with the compile hook
replacing quack's forced FP32 D by BFloat16 (each split's FP32 accumulator rounded once to BF16 in its epilogue, TMA-stored
into the workspace viewed as BF16), then module okc_tile_red16_v1 (PDL kernel: one 16-byte vector a thread and split,
FP32 sums, one final BF16 rounding). `sweep3.py lab/tile/tl4b16 --only m128:qkv_gate,m256:qkv_gate --pairs 20` ->
`results/sweep3_20261029_164813_lab_tile_tl4b16.json`; all configs pass the reference check.
Measured (judge-style us, x over SGLang [CI]; relative L2 error against the FP64 reference, worst row):

| shape | config | FP32 partials | BF16 partials |
|---|---|---|---|
| qkv_gate m128 | quack 64x128 split 3 cluster 4x1, W^T (tl_r4's route) | 14.65 x1.140 [1.129,1.158]; error 1.06e-4 (3.4e-4) | **14.34 x1.160 [1.144,1.177]**; error 2.62e-3 (2.90e-3) |
| qkv_gate m128 | same on W / no cluster / split 4 | (r17's W: 14.84-15.34 in other runs) | 14.54 x1.149 / 15.06 x1.109 / 17.95 x0.929 |
| qkv_gate m256 | quack 128x256 split 7, W^T | 21.62 x0.884 (16:37) | 18.58 x1.026; error 2.56e-3 |
| qkv_gate m256 | quack 64x256 split 3, W^T | 19.36 x0.978 (16:37) | 18.13 x1.045 |
| qkv_gate m256 | tl_r4's cuBLASLt 72x64, no split | 17.03 x1.110; error 2.06e-4 | |

Conclusion: the fold accounting holds: BF16 partials take exactly the predicted ~3 us off the 128x256 split-7 kernel and
1.2 us off 64x256 split 3, but qkv_gate m256 stays 1.1-1.5 us behind the no-split 72x64 kernel, so item 1 is closed with no
deliverable (a near-peak 128x256 mainloop with BF16 partials would at best tie: ~11 us of MMA + ~4 us of fold + ~2 us of
start). On qkv_gate m128 BF16 partials gain 0.31 us (+1.8%, intervals overlapping, ~+0.06% of score) at 25x the output
error (2.6e-3 vs 1.1e-4 relative, 4x inside the 1e-2 bound, probe rows exact): I do not route it, since the gain is
below what a claim resolves and it makes the result less exact than SGLang's FP32 split-k; tl4b16_section.py has the
path ready if the coordinator wants it claimed.

## Round 4, after 16:35 (coordinator's two items), summary
- (1) qkv_gate m256 with a 128x256 mainloop and the k split summed by a PDL kernel: closed, no deliverable. Measured: quack
  128x256 split 5-7 + PDL sum 21.6-24.3 us (FP32 partials), 18.6 (BF16 partials), x multicast cm 2 22.2; cuBLASLt's own
  split-k + reduce kernel >= 2 us behind its best no-split config in the exhaustive screens; tl_r4's 72x64 no-split
  17.0-17.4 us. With gemm's fold cost (per-SM write-out ~20-27 B/cycle, (S-1)/S of the FP32 tile per CTA), every k split
  that fills 132 SMs with large tiles costs as much as it saves; CUTLASS's stream-K (all four copies in the image have
  separate-reduction units) writes the same partials, so it was not built.
- (2) prepare()-time pick: not built. pooler m128's config ranking is the same in every container measured (six, four of
  them side by side); the +-3% spread between containers moves every config and r17's kernel together.
- Files (new, probes only): tl4s.py / tl4s2.py / tl4b16.py with their sections, fetch_cutlass.py. tl_r4.py and
  tl4_section.py untouched since 16:06 (md5 of tl_r4.py 30527f55872d12a4e57db82e482d4baa).
- Modal after 16:35: 5 sweeps or searches and 1 CPU fetch, ~15 H200-minutes (~$1.2); round 4 in all ~$8.5 of $25.

# A SmolLM-135M engine on a MacBook Air M1, and an AI loop on its matvec kernel

Demo 5 of 5 for the last Kernel Engineering lecture (Mon 14 Dec 2026). Built and measured on
Thu 10 Dec 2026, 17:56 to about 19:40 IST, on one MacBook Air M1 (8 GB, 7-core GPU, macOS 13.0).
Every number below was measured on that Mac; where a number is derived (a limit, a ratio), the
text says so.

## The result in one table

The engine rows were measured in one session at the end (`bench/staircase.json`): each
configuration decoded the 4 reference prompts x 64 tokens twice per run, three rounds interleaved
round-robin, median shown. Every run reproduced all 256 reference tokens.

| Step | Decode tokens/s | GPU-busy tokens/s | vs v0 |
|---|---:|---:|---:|
| PyTorch CPU reference (float32, 4 threads) | 27.9 | | 0.85x |
| v0 engine: k00, one thread per row, CPU waits each token | 32.6 | 33.7 | 1.00x |
| k01: one SIMD-group per row | 121.4 | 132.5 | 3.72x |
| k02: half4 loads | 143.2 | 157.0 | 4.39x |
| k03: rows unrolled for K = 576 and 1536 | 154.6 | 172.6 | 4.74x |
| k03 + one-token lookahead (engine, outer loop) | **173.7** | 175.1 | **5.32x** |
| llama.cpp 7de1119, F16 GGUF, Metal (`llama-bench`, tg64) | 132.2 | | 4.05x |
| Bandwidth limit: 268.96 MB per token / 60.03 GB/s measured copy | 223.2 (derived) | | |

The final engine runs at 78% of the bandwidth limit derived from the copy kernel, and 6.2 times
faster than PyTorch on the CPU. The matvec kernel alone went from 29.3 ms per token to 5.1 ms
per token (geometric-mean speed-up over the five shapes: 4.75 x 1.20 x 1.03 = 5.91x).

## How it works

### Reference
`tools/make_ref.py` runs SmolLM-135M with transformers 4.49 in float32 on the CPU, greedy, on 4
fixed prompts, 64 new tokens each (end-of-text is not allowed to stop generation). It saves the
token ids and the full logits of the first 4 steps to `ref/`, then exits. With a warm-up run first,
it decoded at 17.2, 27.1, 35.3 and 31.9 tokens/s on the four prompts (mean 27.9).

SmolLM-135M was chosen because it is a plain Llama architecture (grouped-query attention, RoPE,
SwiGLU, tied embeddings), so the engine teaches the same parts as a large model, and because its
fp16 weights (269 MB) fit beside everything else in 8 GB with room to spare.

### Engine
`src/engine.m` (498 lines) plus `src/engine.metal` (138 lines) plus one matvec kernel file
(35 lines for the final k03). `ARCHITECTURE.md` describes what runs where. The engine parses
safetensors by hand, converts the weights to fp16 once, compiles its Metal source at run time
(there is no Xcode on this Mac), and runs embedding, RMSNorm, RoPE, grouped-query attention with
a KV cache, the SwiGLU MLP, the tied LM head and a greedy argmax on the GPU. Prefill is the simple
kind: one token per forward pass.

It reproduces all 256 reference tokens exactly with every kernel in this report. The largest
difference from the reference logits over the first 4 steps of each prompt is 7.4e-5 (fp16
weights, fp32 everything else), far below the gap between the top two logits at any step, so no
late divergence occurred.

### The judge
`judge/judge.py` and `judge/harness.m` were frozen before the loop started: read-only files whose
SHA-256 hashes the judge checks on every run.

- Correctness on all five real shapes (576x576, 192x576, 1536x576, 576x1536, 49152x576) with real
  weights and a fixed random input, against a float64 numpy reference. The error measure is
  `max |y - ref| / sum |W||x|`, tolerance 1e-4. Every candidate in this report scored between
  1.3e-8 and 4.5e-8, which is fp32 accumulation; an fp16 accumulator would fail. Then the full
  engine must reproduce the 256 reference tokens.
- Kernel speed: command-buffer GPU timestamps, D back-to-back dispatches per command buffer,
  median of 15 command buffers. "Cold" rotates through 40 MB or more of copies of the matrix so
  the M1's 8 MB system-level cache cannot help, which matches the engine; "warm" reuses one copy.
  The score uses cold times.
- Sandwiches: control, candidate, control. A sandwich is won if the candidate's geometric-mean
  speed-up over the five shapes beats both control blocks by more than they differ from each other.
- Promotion: three won sandwiches, tokens exact, and end-to-end decode tokens/s no lower than the
  slowest control run (three engine sandwiches).

**One change to the judge, and why.** The first freeze (v1) timed the three blocks of a sandwich
one after another. Its third use rejected c03 although c03 was faster on every shape. Eight
control blocks in a row then showed why: the first block was about 25% slower on the small
shapes (16.8 us against 12.8 us on 576x576) while the GPU clock ramped up, and later blocks still
drifted by up to 20% because WindowServer and other apps share the GPU. Judge v2 (18:50 to 19:05
IST) adds 1.5 s of GPU warm-up and interleaves the three blocks command buffer by command buffer.
The v1 error worked against candidates, not for them; the two promotions made under v1 won by
4.75x and 1.20x. c03 was judged again under v2 and lost. Every later attempt used v2.
`judge/CHANGES.md` has the details.

### Noise
Control against itself (`ledger/noise.jsonl`):

- v1 on k00: 5 sandwiches, control blocks within 0.9% of each other, 1 false "win" out of 5,
  which is why one sandwich is not enough and promotion needs three.
- v2 on k02: 4 sandwiches, 0 false wins, control blocks within 0.4% to 6.7% of each other. End to
  end, the same engine measured between 135.5 and 153.4 tokens/s, so a single end-to-end number
  carries roughly plus or minus 6% here.
- No thermal or performance warning was ever reported by `pmset -g therm`. The Air has no fan; the
  run-to-run drift we saw went up and down rather than steadily down, which points to other load on
  the shared GPU (the Claude app, Chrome, another agent session) more than to heat.

## Phase 1: inner loop (17:56 to 19:05 IST)

Fifteen attempts were judged in total (`ledger/attempts.jsonl`). Phase 1 had nine; it stopped
after three non-promotions in a row (c06, c07, c08). Kernel times are cold medians in
microseconds, per call.

| # | Candidate | 576x576 | 192x576 | 1536x576 | 576x1536 | 49152x576 | geomean vs control | sandwiches | Promoted |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| | k00 v0 (control) | 79.7 | 59.4 | 165.9 | 220.9 | 4442.8 | | | |
| 1 | k01 one SIMD-group per row | 16.2 | 8.0 | 41.4 | 42.9 | 1184.2 | 4.751 | 3/3 | yes |
| 2 | k02 half4 loads | 15.6 | 6.0 | 35.0 | 37.2 | 1064.7 | 1.205 | 3/3 | yes |
| 3 | c03 half8 loads (judge v1) | 12.8 | 5.4 | 32.0 | 33.1 | 926.0 | 1.045 | 0/3 | no (v1 artefact) |
| 4 | c03 half8 loads (judge v2) | 14.9 | 5.8 | 34.4 | 36.9 | 1087.0 | 0.987 | 0/3 | no |
| 5 | c04 4 rows per SIMD-group | 14.4 | 6.4 | 37.2 | 34.1 | 988.9 | 0.982 | 0/3 | no |
| 6 | k03 unrolled rows (K = 576, 1536) | 13.2 | 5.6 | 32.2 | 33.2 | 964.2 | 1.032 | 3/3 | yes |
| 7 | c06 2 rows per threadgroup | 14.5 | 5.9 | 30.8 | 31.5 | 897.7 | 1.012 | 1/3 | no |
| 8 | c07 16 lanes per row, unrolled | 13.0 | 5.5 | 30.6 | 33.2 | 917.8 | 1.011 | 0/3 | no |
| 9 | c08 x copied to threadgroup memory | 14.7 | 6.2 | 31.7 | 34.5 | 920.7 | 0.962 | 0/3 | no |

Absolute times moved between judge runs by up to 10%; the decisions rest on the interleaved
sandwiches, not on these absolute values.

What the loop learned, in plain words:

1. **k01**: in v0 the 32 threads of a SIMD-group each read their own row, so one load
   instruction touched 32 addresses about 1 KB apart. Giving each row to a whole SIMD-group, so
   neighbouring threads read neighbouring weights, was worth 4.75x on its own.
2. **k02**: loading four weights per instruction (half4, with a float4 of x) gave another 1.20x.
3. **k03**: unrolling each row completely for the two row lengths the model has, so that every
   thread issues all of its loads before it adds anything, gave 1.03x.
4. After k03 nothing won. A profiling sweep (`tools/explore.py`, `ledger/explore.jsonl`) and the
   numbers below say why: the kernel was already close to the memory floor on every shape.

### Where the time goes (profiling without Nsight)

Final table, one harness process, cold and warm medians (`bench/final_kernel_table.jsonl`):

| Shape | k03 cold us | warm us | GB/s (cold) | empty-kernel floor us | DRAM time at 60 GB/s |
|---|---:|---:|---:|---:|---:|
| 576x576 (q, o) | 13.7 | 5.4 | 48 | 1.4 | 11.1 |
| 192x576 (k, v) | 5.7 | 2.7 | 39 | 1.2 | 3.7 |
| 1536x576 (gate, up) | 30.4 | 15.6 | 58 | 1.8 | 29.5 |
| 576x1536 (down) | 34.9 | 15.5 | 51 | 1.3 | 29.5 |
| 49152x576 (LM head) | 872.7 | 898.3 | 65 | 27.6 | 943.7 |

- The LM head streams 56.6 MB at 65 GB/s, which is 95% of the M1's 68.26 GB/s LPDDR4X peak
  and above what our own copy kernel reached (60 GB/s, since a copy also writes).
- Each small matvec costs about one dispatch (1.2 to 1.8 us) plus its bytes at DRAM speed. The
  remaining gap on the small shapes is 1 to 4 us per call, and the kernel cannot remove the
  dispatch itself.
- Warm times are 2 to 3 times faster for the small shapes because the 8 MB system-level cache
  holds them. A judge that timed warm would have rewarded kernels for a cache the engine never
  enjoys, since each matrix is read once per token.
- Threadgroup sizes of 1, 2, 4 and 8 SIMD-groups (k02 style) were within noise of each other
  (5.71 to 5.92 ms of matvec per token). The 7-core GPU is kept busy by any of them.

This is what replaced ncu and nsys: GPU timestamps per command buffer, achieved bytes per second
against a measured and a theoretical peak, an empty-kernel dispatch floor, cold against warm, and
side-by-side occupancy variants. `xctrace` exists at /usr/bin/xctrace but needs a full Xcode,
which this Mac does not have.

## Phase 2: outer loop (19:05 to 19:12 IST)

### What the scout gathered
`scout/scout.py` fetches the outside sources with curl into a scratch folder (read, never run),
and `scout/IDEAS.jsonl` holds 11 entries, each with its URL, date, claim and how it maps here.

| Id | Source (date) | Idea | Tried? |
|---|---|---|---|
| I1 | llama.cpp `kernels/mul_mv.metal` and `ggml-metal-device.cpp` (last change 6 Dec 2026) | split K of the same rows over 4 SIMD-groups, add through threadgroup memory; 2 rows per threadgroup | o1, o2 |
| I2 | llama.cpp `mul_mv.metal` | each lane reads 32 contiguous bytes; x kept in registers for both rows | o1 |
| I3 | MLX `kernels/gemv.h` and `matmul.cpp` (last change 9 Dec 2026) | 4 rows x 4 columns per thread, 8 SIMD-groups per threadgroup for long outputs | o3 |
| I4 | MLX `gemv.h` | shift the last SIMD-group inward instead of guarding loads | skipped: our N have no tail |
| I5 | MLX `gemv.h` (transposed kernel) | a no-op threadgroup barrier in the K loop | skipped: different kernel, ours has no loop |
| E1 | Apple Metal Best Practices Guide, command buffers | avoid CPU-GPU sync stalls | E1 |
| E2 | MacPaw, arXiv 2610.31479 (22 Oct 2026) | pipelined token 6.04 ms against 6.53 ms synchronous in mlx-lm | merged into E1 |
| E3 | MacPaw, arXiv 2610.31479 | "serialisation bubble" between dependent matvec dispatches | E3 |
| E4 | BaseRT blog (1 Jul 2026) | fuse kernels; each fusion removes a launch | E4 |
| E5 | metalSPARSE, arXiv 2611.14545 (27 Oct 2026) | fused QKV GEMV | merged into E4 |
| N1 | web search for "Molten" | no project by that name was found | nothing to try |

### What happened

| # | Attempt | Source | Result | Promoted |
|---|---|---|---|---|
| 10 | o1: llama.cpp layout (2 rows per threadgroup, K split over 4 SIMD-groups, 32-byte lane loads) | I1 + I2 | geomean 1.000, 2 of 3 sandwiches | no |
| 11 | o2: K split over 4 SIMD-groups on our half4 lanes, 4 rows per threadgroup | I1 | geomean 0.970, 0/3 | no |
| 12 | o3: MLX shape, 4 rows per thread, 8 SIMD-groups | I3 | geomean 0.931, 0/3 | no |
| 13 | E1: one-token lookahead in the engine | Apple guide, MacPaw | 152.0 to 178.2 tokens/s, 3/3 | **yes** |
| 14 | E4: q/k/v as one 960-row matvec, gate/up as one 3072-row matvec | BaseRT, metalSPARSE | 176.6 to 182.4 tokens/s, 2/3 | no |
| 15 | E3: concurrent encoder, barriers only where data flows | MacPaw | 172.9 to 169.9 tokens/s, 0/3 | no |

The three kernel ideas from llama.cpp and MLX did not beat k03. o1 tied it: its LM head and
down-projection times were the best of any kernel (897 us and 29.5 us), but its sandwiches split.
The kernel loop therefore stopped on its three-strike rule after o3.

Engine-level ideas cannot be scored by the kernel judge, because they change what is dispatched,
not the matvec. They were judged by `tools/e2e_ab.py` with the same sandwich rule on end-to-end
tokens/s and exact tokens. One of three was promoted: the lookahead, worth about 12% in the final
staircase (154.6 to 173.7 tokens/s). Fusing q/k/v and gate/up measured +3.3% in its own A/B but
lost one sandwich to a slow control run, and in the final staircase it was within noise (174.6
against 173.7), so it stays off. The concurrent encoder was slower: its barriers seem to cost
more than the overlap gains on this GPU.

In total the outer loop tried 6 ideas from 5 sources and promoted 1. It added 12% end to end;
nothing from it improved the kernel itself.

## Baselines

- **PyTorch on the CPU**: 27.9 tokens/s (above). The GPU engine is 6.2 times faster.
- **llama.cpp**: commit 7de1119 (10 Dec 2026), built from source with Metal and the shader
  library embedded, ran the F16 GGUF at 132.2 tokens/s (`llama-bench`, 64 generated tokens, mean
  of two 10-repetition runs, standard deviation 7 to 11). Interleaved with those runs, our engine
  measured 167.8 and 163.3 tokens/s, about 25% faster in that session. With flash attention on,
  llama.cpp gave 132.9. The comparison is close but not exact: `llama-bench` decodes from an empty
  context while ours decodes after a short prompt, and llama.cpp is a general engine with a graph
  scheduler rather than one written for this model. Its converter needed a placeholder for the
  `sentencepiece` module, which this model does not use. Only `llama-bench` was built
  (`llama-cli` is no longer a build target), with one compile job and a watchdog that would pause
  the build if swap passed 5.5 GB. The clone, build and GGUF were deleted afterwards.
- **Bandwidth limit**: a float4 copy kernel over 128 MB measured 60.03 GB/s (median of 25), a
  read-only kernel 60.48 GB/s. Decode reads 268.96 MB of fp16 weights per token, so the limit is
  60.03 / 0.26896 = 223.2 tokens/s. Using the 68.26 GB/s LPDDR4X peak instead gives 253.8. The
  final engine reaches 173.7, that is 78% of the measured limit and 68% of the theoretical one. Of
  its 5.76 ms per token, the matvecs take about 4.9 ms, the other 210 small dispatches about
  0.8 ms.

## Time and cost

- Wall time: 17:56 to about 19:40 IST on Thu 10 Dec 2026, about 1 h 45 min, of which about
  25 minutes were spent waiting for swap to fall below 5.5 GB (it reached 7.3 GB at 18:55 while
  Chrome and another Claude session were active; none of our processes were running).
- Judge runs: 15 attempts at 50 s to 4 min each, two A/A runs (6 min, 3 min).
- Money: nothing beyond the agent session. No cloud GPU, no paid API. Downloads: 538 MB model
  from huggingface.co, 247 MB llama.cpp shallow clone (deleted after the baseline), a few hundred
  KB of llama.cpp and MLX source for reading.

## Honest limits

- One Mac, one afternoon. Decode speed here moves by about plus or minus 6% between runs because
  the GPU is shared with the desktop; the staircase table is the fairest comparison we have
  because its rows were interleaved.
- The judge was changed once after the first freeze (v1 to v2). The reason and the timing are
  above; it did not help any candidate that was later promoted.
- The judge's speed score covers the matvec only. The biggest single gain after k03 came from the
  engine (lookahead), which the kernel judge cannot see; we judged it separately and say so.
- The kernel's correctness check uses layer-0 weights and one random input per shape; the token
  check over 256 tokens covers the rest.
- "Molten" could not be found, so no idea from it was used.
- Prefill is one token per pass, which is fine for prompts of 5 to 10 tokens but would be slow for
  long prompts. Batch size is 1. The KV cache holds 512 positions.
- No Nsight: profiling here is timestamps, bytes per second and controlled variants. We cannot see
  occupancy, cache hit rates or stall reasons directly.

# mac-engine: what runs where

This folder holds a small inference engine for SmolLM-135M that runs on the GPU of a MacBook Air M1
(8 GB, 7 GPU cores, macOS 13.0), a frozen judge for one of its kernels, and the records of an AI
loop that tried to make that kernel faster. Everything here was built and measured on that one Mac.

## The model

SmolLM-135M (HuggingFaceTB/SmolLM-135M) is a Llama-style decoder: 30 layers, hidden size 576,
9 query heads and 3 key/value heads of size 64 (grouped-query attention), a SwiGLU MLP of width
1536, RMSNorm, rotary position embeddings, and a 49,152-token vocabulary whose embedding matrix
doubles as the LM head. We chose it over SmolLM2-360M because the Mac had about 3.5 GB of swap in
use before we started and other applications were pushing it higher; the 135M model needs 269 MB of
fp16 weights, the 360M model would need about 720 MB plus a larger fp32 file to convert from.

## CPU side (host, Objective-C: `src/engine.m`)

The host program does four things.

1. It reads `model/config.json` and parses `model/model.safetensors` by hand: the first 8 bytes
   give the length of a JSON header, the header gives each tensor's dtype, shape and byte range.
   Every matrix is converted to float16 once (the file stores float32; the M1 has no bfloat16 in
   Metal on macOS 13) and packed into one GPU-visible buffer, 256-byte aligned. Norm weights stay
   float32. The packed result is written to `model/weights_f16.cache`, and later runs map that
   file straight into a Metal buffer with `newBufferWithBytesNoCopy`, which cut start-up from about
   9 s to 0.2 s.
2. It compiles the GPU code at run time with `-[MTLDevice newLibraryWithSource:options:error:]`,
   because this Mac has no Xcode and therefore no `metal` compiler. Two libraries are built:
   `src/engine.metal` (every kernel except the matvec) and the matvec kernel file under test
   (`kernels/current.metal` by default, or `--kernel FILE`). A comment line in the kernel file,
   `// MV threads=T rows=R`, tells the host to launch `ceil(N/R)` threadgroups of `T` threads.
3. For every token it encodes one command buffer containing the whole forward pass (424
   dispatches: 14 per layer x 30, plus embed, final norm, LM head and argmax) and commits it.
   By default it commits the command buffer for step t+1 before it waits for step t
   (`--lookahead`, promoted by the outer loop, idea E1). `--sync` waits after every token, as v0
   did. `--fuse` (q|k|v as one 960-row matvec, gate|up as one 3072-row matvec, 364 dispatches)
   and `--concurrent` (concurrent encoder with barriers) exist but are off: neither won its
   end-to-end A/B.
4. It times decoding and checks the generated tokens and the first logits against `ref/`.

The token never travels back to the CPU between steps. The argmax kernel writes the next token id
into a small GPU buffer, and the embedding kernel of the next step reads it from there. This is
what makes it possible to queue the next step before the current one has finished.

## GPU side (Metal kernels)

| Kernel | File | Work per token | Launch |
|---|---|---|---|
| `embed` | src/engine.metal | copy one fp16 row of the embedding to the fp32 residual stream | 576 threads |
| `rmsnorm` | src/engine.metal | sum of squares with `simd_sum`, scale by the norm weight | 1 threadgroup of 256 |
| `matvec` | kernels/*.metal | y = W x, W fp16 row-major, x and y fp32 (the kernel the loop climbs) | per kernel file |
| `rope_store` | src/engine.metal | rotate q in place and k into the cache, copy v into the cache | 384 threads |
| `attn` | src/engine.metal | one threadgroup per query head: scores, softmax, weighted sum of V | 9 x 64 threads |
| `add_inplace` | src/engine.metal | residual add | 576 threads |
| `silu_mul` | src/engine.metal | g = silu(g) * u | 1536 threads |
| `argmax` | src/engine.metal | greedy pick over 49,152 logits, lowest index wins ties | 1 threadgroup of 1024 |

The matvec runs 7 times per layer (q, k, v, o, gate, up, down) plus once for the LM head, so it
reads every one of the 134.5 million weights once per token: 268.96 MB of fp16. Everything else
reads a few kilobytes. The residual stream, the norms, attention and the KV cache stay in fp32.

Per layer, in order: rmsnorm, q, k, v matvecs, rope_store, attn, o matvec, add, rmsnorm, gate and
up matvecs, silu_mul, down matvec, add. After the last layer: rmsnorm, LM head matvec, argmax.

## How time is read

There is no Nsight on a Mac and `xctrace` needs a full Xcode install, which this Mac does not
have. These are what replace ncu and nsys here:

- **GPU time of a command buffer**: `cb.GPUEndTime - cb.GPUStartTime`, in seconds, read after
  the buffer completes. The judge harness puts D identical dispatches in one command buffer and
  divides by D, then takes the median over 15 command buffers.
- **Achieved bandwidth**: bytes of the weight matrix divided by the kernel time, compared with the
  ceiling measured by `bench/bw` (a float4 copy kernel and a float4 read kernel over 128 MB).
- **Cold versus warm**: cold rotates through enough copies of the matrix (40 MB or more) that the
  M1's 8 MB system-level cache cannot hold them, which is what the engine sees, since each matrix
  is read once per token. Warm reuses one copy. On the 576 x 576 matrix the warm time is about
  a third of the cold time, so warm numbers would flatter every kernel.
- **Dispatch floor**: an empty kernel with the same grid, timed the same way (about 1.0 to 1.8 us
  per dispatch, 28 us for the LM head grid).
- **Occupancy and threadgroup experiments**: the same kernel with 1, 2, 4 and 8 SIMD-groups per
  threadgroup, timed side by side in one process (`tools/explore.py`, logged in
  `ledger/explore.jsonl`).
- **Wall clock** for end-to-end decode: `mach_absolute_time` around the 63 decode steps of each
  prompt, the same count the PyTorch reference times.
- **Thermal state**: `pmset -g therm` before and after every judge run (it reported no thermal or
  performance warning in any run).

## The judge (`judge/`, frozen)

`judge/judge.py` and `judge/harness.m` are read-only, and their SHA-256 hashes are in
`judge/FROZEN.sha256`; the judge refuses to run if either file changes. `judge/CHANGES.md` records
the one change made after the first freeze (v1 to v2, before most attempts) and why.

- Correctness: the kernel runs once on the five real shapes (576x576, 192x576, 1536x576,
  576x1536, 49152x576) with real layer-0 and embedding weights and a fixed random x. A float64
  numpy reference gives the error `max_i |y_i - ref_i| / sum_k |W_ik x_k|`, which must be at most
  1e-4. Then the full engine must reproduce all 256 reference tokens.
- Speed: three sandwiches. Each runs in its own harness process with 1.5 s of GPU warm-up, and its
  three blocks (control, candidate, control) are interleaved command buffer by command buffer.
  A sandwich is won if the candidate's geometric-mean speed-up over the five shapes beats both
  control blocks by more than the two control blocks differ from each other.
- End to end: three engine sandwiches (control kernel, candidate kernel, control kernel), each run
  decoding the 4 prompts x 64 tokens twice.
- Promotion: all three kernel sandwiches won, tokens exact in every run, and the candidate's
  mean decode tokens/s at least as high as the slowest control run.

## Commands

```sh
cd mac-engine

# reference (CPU, PyTorch float32), once
python3 tools/make_ref.py

# build and run the engine
clang -O2 -fobjc-arc -framework Metal -framework Foundation -framework CoreGraphics src/engine.m -o engine
./engine --prompt-ids 504,3575,282,4649,314 --n 64 --bench
./engine --ref ref/ref.json --bench --reps 3            # all 4 prompts, compare with the reference
./engine --ref ref/ref.json --bench --kernel kernels/k00_plain.metal

# bandwidth ceiling
clang -O2 -fobjc-arc -framework Metal -framework Foundation -framework CoreGraphics tools/bw.m -o bench/bw
./bench/bw 128

# judge
python3 judge/judge.py prep                              # once: test data + harness build + hashes
python3 judge/judge.py aa --sandwiches 4                 # control against itself
tools/ev.sh cands/c05_unroll_k.metal "idea in words" inner inner unroll_k

# profiling sweep (not a decision)
python3 tools/explore.py "note" kernels/current.metal cands/explore/*.metal

# outer loop
python3 scout/scout.py /tmp/scout_src                    # fetch outside sources, print key passages
python3 tools/e2e_ab.py --binary engine --control=--sync --cand=--lookahead --id E1 --idea "..." --source URL

# final before/after, all promoted configurations interleaved in one session
python3 tools/staircase.py                               # writes bench/staircase.json
python3 tools/make_demo_json.py                          # writes l24-rebuild/research/demo_series/mac.json
```

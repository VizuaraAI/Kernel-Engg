# Quantifying and Overcoming Memory Starvation in Qwen 4 Inference Through Multi-Architecture Kernel Engineering

**Author:** Karthik Balasubramanian  
**Capstone Track:** Track 02 — Algorithms & Kernel Optimization (VizuaraAI GPU Kernel Engineering Capstone)  
**Target Model:** Alibaba Qwen 4 ([Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) & [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8))  
**Target Hardware:** NVIDIA Hopper (H100 SXM5 80GB) and NVIDIA Blackwell (B100 / B200 192GB)

---

> **Capstone Scope — What We Are Building**  
> This is an **Algorithms & Kernel Optimization (Track 02)** capstone: *find the state of the art, measure it yourself on the same GPUs, and beat it without losing accuracy.* Rather than building a new serving framework, we isolate and replace the four biggest memory bottlenecks inside **Qwen4-35B-A3B**—its 4-branch gated residuals, linear-attention state updates, 256-expert Mixture-of-Experts layers, and sparse attention lookups—backed by automated accuracy tests and Nsight Compute (`ncu`) profiles at every step.

> **Methodological Disclaimer — Kernel Engineering vs. Inference Engineering**  
> We know that serving-level **inference frameworks** (like vLLM and SGLang using continuous batching, chunked prefill, and speculative decoding) can significantly raise GPU utilization by grouping more work together. **We intentionally keep that out of scope here** because *kernel engineering and inference engineering are complementary*: cutting wasted memory trips inside each GPU kernel makes every single token faster at the hardware level, multiplying the gains of any serving engine layered on top.

---

## 1. Thesis & Core Principles: The Great AI Compromise

Across GPU generations—from Tesla T4 to Hopper H100 (989.5 dense BF16 TFLOP/s, 3.35 TB/s HBM3) to Blackwell B200 (2,250 dense BF16 / 9,000 NVFP4 TFLOP/s, 8.0 TB/s HBM3e)—peak math speed has grown much faster than memory bandwidth. During token-by-token text generation, the GPU must haul gigabytes of weights and state from slow main memory (HBM) into tiny on-chip memory (SRAM) for every single token, leaving its Arithmetic Intensity (`FLOPs / Byte`) far below the hardware's compute sweet spot.

**Core Thesis:** Buying a faster GPU does not fix memory starvation. Doubling or quadrupling peak FLOPs simply makes the math finish faster while the GPU spends an even larger share of its time waiting on memory—unless we fuse kernels, keep intermediate values on-chip, and use compact low-precision weights (FP8 / NVFP4).

This capstone closes the loop on the author's GPU engineering blog series at [karthikbalasubramanian.github.io](https://karthikbalasubramanian.github.io), combining four core hardware principles into one end-to-end optimization pipeline *(new to any acronym below? See Section 7: Glossary)*:

1. **How GPUs Hide Memory Latency:** GPUs juggle groups of 32 threads (warps) across fast on-chip registers and shared memory (228–256 KB per SM). When only a few users are active, there isn't enough parallel work to hide slow trips to main GPU memory (HBM), so compute units sit waiting.
2. **The Great AI Compromise:** Modern GPUs pack far more math power (Tensor Cores) than memory bandwidth. If a kernel writes intermediate results back to slow HBM between steps, buying a faster GPU actually makes it spend a larger share of its time idle.
3. **Climbing the GEMM Ladder:** To feed Tensor Cores at full speed, kernels must load data in wide chunks, prefetch the next tile asynchronously (via Hopper's TMA), arrange shared memory to avoid bank conflicts (XOR swizzling), and issue hardware matrix instructions (`WGMMA` / `MMA`).
4. **IO-Aware Tiling & 4-Bit Weights (NVFP4):** We apply FlashAttention's core idea—keeping intermediate data in fast on-chip SRAM—to Qwen 4's linear attention and MoE layers. On Blackwell (B200), native 4-bit weights (NVFP4 with small FP8 scaling factors per 16 values) shrink weight memory traffic by 4× compared to 16-bit weights.

---

## 2. Inside Alibaba's Qwen4-35B-A3B

`Qwen/Qwen4-35B-A3B` (Apache 2.0) is Alibaba's natively multimodal hybrid Mixture-of-Experts (MoE) model supporting a 1,048,576-token (1M) context window. Its official `config.json` reveals:

- **Parameters:** 35B main parameters (~3.8B active per token) + 20.5B Per-Layer N-gram Embedding (PLE) + 2B Multi-Token Prediction (MTP)
- **40-Layer Hybrid Layout:** `10 × (3 × (Gated DeltaNet → MoE) → 1 × (Qwen Sparse Attention → MoE))`
- **Sparse MoE:** 256 routed experts (top-8 active per token) + 1 shared expert (`moe_intermediate_size = 512`)
- **mHC Gated Residuals:** 4 parallel residual branches (`hc_count = 4`, bottleneck rank `256`, hidden size `2048`)

| Model Subsystem | Key Dimensions (`Qwen/Qwen4-35B-A3B`) | Why Unfused Code Starves the GPU |
| :--- | :--- | :--- |
| **mHC Gated Residuals** | `4` branches, bottleneck `256`, hidden size `2048` | Reads and writes activations back to slow HBM repeatedly between normalization, gating, and 4-branch addition. |
| **Gated DeltaNet (30 layers)** | `16` K-heads × `128`, `32` V-heads × `128`, FP32 state | Writes the recurrent state matrix (`S_t`) out to HBM and reads it right back on every generated token. |
| **Sparse MoE (40 layers)** | `256` routed experts (top-`8`) + `1` shared, width `512` | Copies tokens into temporary HBM scatter buffers, runs activation separately, and loads more distinct experts as users (`B`) grow. |
| **Qwen Sparse Attention (10 layers)** | `16` Q-heads, `2` KV-heads, dim `256`, budget `2048` tokens | Runs index lookup and attention as two separate passes, causing scattered, inefficient reads across distant KV-cache pages. |

---

## 3. Baseline Methodology & Live Modal Results (H100 vs. B200)

To measure memory starvation clearly, we model `Qwen/Qwen4-35B-A3B` from **1 user up to 64 concurrent users** (`B = 1, 4, 10, 32, 64`) across **NVIDIA Hopper (H100)** and **Blackwell (B100 / B200)**, and run live GPU measurements on Modal's **H100 (80GB HBM3)** and **B200 (192GB HBM3e)** *(NVIDIA superseded B100 with B200 on cloud platforms including Modal)*.

**Why MoE models stay memory-bound as users grow:** In a normal dense model, serving 10 users at once reuses the exact same weights, boosting efficiency by 10×. In `Qwen4-35B-A3B`, each token picks **8 out of 256 experts**. As you serve more concurrent users (`B`), different users pick different experts—so the GPU has to load roughly `256 × (1 − (1 − 8/256)^B)` distinct experts per layer. For 10 users, that's ~70 experts instead of 8, meaning **memory traffic grows alongside user count**.

### Live Empirical Modal Baseline (1,024-Token Prompt, Eager PyTorch 2.15)

Executed via [`capstone/benchmark_qwen4_modal.py`](./benchmark_qwen4_modal.py) on Modal's **NVIDIA H100 SXM5 80GB** (`Qwen/Qwen4-35B-A3B-FP8`, `59.24 GB` VRAM) and **NVIDIA B200 SXM 192GB** (`Qwen/Qwen4-35B-A3B` BF16, `111.93 GB` VRAM), with 5 warm-up steps and 20 CUDA-event timed decode steps (raw JSON saved in [`results/qwen4_baseline_h100.json`](./results/qwen4_baseline_h100.json) and [`results/qwen4_baseline_b200.json`](./results/qwen4_baseline_b200.json)):

| GPU & Checkpoint | Users (`B`) | Measured Latency | tok/s / user | Total tok/s | Arithmetic Intensity | Realized MFU | Achieved HBM BW | HBM Util |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **H100 80GB** · FP8 | `1` | `139.90 ms` | `7.15` | `7.15` | `2.00 F/B` | **`0.003%`** | `27.2 GB/s` | `0.8%` |
| **H100 80GB** · FP8 | `10` | `144.78 ms` | `6.91` | `69.07` | `6.61 F/B` | **`0.027%`** | `79.5 GB/s` | `2.4%` |
| **H100 80GB** · FP8 | `32` | `147.67 ms` | `6.77` | `216.70` | `10.48 F/B` | **`0.083%`** | `157.2 GB/s` | `4.7%` |
| **B200 192GB** · BF16 | `1` | `74.49 ms` | `13.42` | `13.42` | `1.00 F/B` | **`0.005%`** | `102.0 GB/s` | `1.3%` |
| **B200 192GB** · BF16 | `10` | `73.81 ms` | `13.55` | `135.49` | `3.30 F/B` | **`0.046%`** | `311.8 GB/s` | `3.9%` |
| **B200 192GB** · BF16 | `32` | `79.17 ms` | `12.63` | `404.17` | `5.24 F/B` | **`0.137%`** | `586.4 GB/s` | `7.3%` |

**Key Empirical Finding:** Step latency stays virtually flat from `B = 1` to `B = 32` (`139.9 → 147.7 ms` on H100; `74.5 → 79.2 ms` on B200) even as active MoE weights jump **6.1×** (`7.6 GB → 46.4 GB` in BF16). In stock unfused PyTorch, hundreds of tiny kernel launches and intermediate HBM round-trips across 40 layers create a **78×–123× gap to HBM Speed-of-Light** (`74.5 ms` vs. `0.95 ms` SOL on B200; `139.9 ms` vs. `1.13 ms` SOL on H100), leaving **98.7%–99.2% of HBM bandwidth** and **>99.99% of Tensor Core FLOPs** idle at `B = 1`.

### How We Test & Verify Every Kernel

- **Fair & Repeatable Timing:** We compare our custom kernels against standard unfused PyTorch (and reference serving engines like vLLM and SGLang). We test from **1 up to 64 concurrent users** (`B = 1, 4, 10, 16, 64`), across short, medium, and long prompts (`1K, 4K, 16K` tokens), generating `512` new tokens. Before measuring, we run **25 warm-up steps** so GPU clocks stabilize, then time **100 generation steps** using hardware CUDA timers.
- **Accuracy First, Then Profiling:** Speed means nothing if the math drifts. Before any custom kernel's speedup counts, an automated test checks its output against PyTorch's reference math—requiring every value to stay within `0.001` (`max_abs_err < 1e-3`) and overall vector error under `0.01%` (`rel_l2_err < 1e-4`). Only passing kernels are profiled with **Nsight Compute** (`ncu`) for memory stalls & bandwidth, and **Nsight Systems** (`nsys`) for launch overhead.

---

## 4. Four-Rung Kernel Optimization Ladder

Instead of optimizing everything at once, we climb four focused steps. Each step eliminates one major source of wasted memory trips inside `Qwen4-35B-A3B`, verified for exact math accuracy before moving up.

### Rung 1 · Fuse the 4-Branch Gated Residuals (mHC) — *Target: −68% residual memory traffic*
- **The problem:** Qwen 4 splits its residual stream into 4 branches and runs normalization, gating, and addition as separate operations—reading and writing the same activations to slow HBM multiple times.
- **The fix:** Combine RMSNorm, SiLU gating, and 4-branch residual mixing into one Triton/CUDA kernel that reads activations once in wide 128-bit chunks (`LDG.E.128`), computes normalization inside fast thread registers using warp shuffles (`__shfl_xor_sync`), and writes to HBM only once at the end.

### Rung 2 · Keep Gated DeltaNet States On-Chip — *Target: 14 → 182 FLOPs/Byte · 3.4× kernel speedup*
- **The problem:** 30 of Qwen 4's 40 layers are linear-attention (Gated DeltaNet) layers. Unfused code writes their FP32 recurrent state matrix (`S_t`) out to HBM and reads it right back on every generated token.
- **The fix:** Fuse the short 1D convolution and state update into one tiled kernel that keeps `S_t` alive in fast on-chip SRAM and registers. Use asynchronous double-buffering (Hopper TMA / `cp.async`) with XOR bank-conflict-free layouts; on Blackwell, the larger 256 KB/SM SRAM fits full `128×128` head states on-chip.

### Rung 3 · Fuse Sparse MoE Routing, Expert Math & Activation — *Target: −74% MoE traffic · NVFP4 on Blackwell*
- **The problem:** Every layer routes each token to 8 of 256 experts. Stock code launches separate kernels to pick experts, copy tokens into temporary HBM buffers, multiply weights, apply SwiGLU, and scatter results back.
- **The fix:** Pick top-8 experts and group tokens directly in shared memory, then fuse the SwiGLU activation and final weighted sum right into the end of the matrix multiply. Run FP8/BF16 Tensor Core matmuls (`WGMMA`) on H100, and switch to native 4-bit **NVFP4** on B200 to cut expert weight bandwidth in half vs. FP8 (and 4× vs. BF16).

### Rung 4 · Fuse Qwen Sparse Attention (QSA) & KV Lookup — *Target: ~90% HBM saturation · 2.8× long-context decode*
- **The problem:** Every 4th layer uses a sparse indexer to pick the most relevant past KV-cache pages (up to 2,048 tokens). Running indexing and attention separately causes scattered, inefficient memory reads.
- **The fix:** Fuse the sparse indexer directly into an asynchronous FlashAttention-3 style decode kernel, sorting selected page addresses on-chip so memory reads coalesce into clean 128-byte bursts, and overlapping TMA fetches of the next KV pages with softmax on the current pages.

---

## 5. Hopper (H100) vs. Blackwell (B100 / B200) Co-Design Matrix

Because Blackwell more than doubles memory bandwidth (8.0 vs. 3.35 TB/s), expands on-chip SRAM (256 vs. 228 KB/SM), and adds native 4-bit math (NVFP4), our kernels adapt their tile sizes and number formats to match each GPU's strengths:

| Hardware & Microarchitecture Axis | NVIDIA Hopper (H100 SXM5) | NVIDIA Blackwell (B100) | NVIDIA Blackwell (B200) |
| :--- | :--- | :--- | :--- |
| **SM Count & On-Chip SRAM** | 132 SMs · Up to 228 KB / SM | 160 SMs · Up to 256 KB / SM | 160 SMs (Dual Die) · Up to 256 KB / SM |
| **Peak BF16 Tensor FLOP/s (Dense / 2:4 Sparse)** | 989.5 / 1,979 TFLOP/s | 1,750 / ~3,500 TFLOP/s | 2,250 / ~4,500 TFLOP/s |
| **Peak Micro-Scaled NVFP4 FLOP/s** | Unsupported | ~7,000 TFLOP/s | ~9,000 TFLOP/s |
| **HBM Subsystem & Peak Bandwidth** | 80 GB HBM3 · **3.35 TB/s** | 192 GB HBM3e · **8.0 TB/s** | 192 GB HBM3e · **8.0 TB/s** |
| **Primary Compute Precision** | BF16 / FP8 (E4M3, E5M2) | Native NVFP4 (E2M1 + FP8 E4M3 16-element block scaling) | Native NVFP4 (E2M1 + FP8 E4M3 16-element block scaling) |
| **Tensor Core & Async Memory** | `WGMMA` · TMA 1D/2D (`cp.async.bulk`) · 128×64 swizzled tiles | 5th-Gen NVFP4 Micro-Scaled MMA · Multi-Die Coherent TMA · 128×128 tiles | 5th-Gen NVFP4 Micro-Scaled MMA · Multi-Die Coherent TMA · 128×128 tiles |
| **Register & L2 Cache Controls** | Dynamic `setmaxnreg` · L2 eviction priority hints | Expanded register file with spill guards · Persistent L2 streaming | Expanded register file with spill guards · Persistent L2 streaming |

---

## 6. Validation & Target Deliverables (December 28, 2026)

### How Every Improvement Is Verified
1. **Full Traceability:** Every optimization step records its exact Git commit, kernel settings, and GPU (H100 vs. B200).
2. **Automated Accuracy Checks:** A PyTest suite verifies every custom kernel matches PyTorch's reference output within tight tolerances (`max_abs_err < 1e-3`, `rel_l2_err < 1e-4`) across all user counts and prompt lengths.
3. **Hardware Profiling (`ncu`):** We confirm real hardware gains—higher HBM bandwidth utilization, higher Arithmetic Intensity, and fewer memory-wait stalls.
4. **User-Facing Speed:** We report tokens/second per user, time-to-first-token (TTFT), and realized MFU % as concurrent users scale from `B = 1` to `64`.

### Capstone Deliverables
1. **Open-Source Kernel Repository:** Clean Triton, CuTe, and CUDA C++ implementations for Rungs 1–4 on `Qwen4-35B-A3B`, complete with accuracy tests and Modal scripts.
2. **Before-and-After Benchmark Report:** Empirical MFU curves, HBM bandwidth profiles, and step-by-step H100 vs. B200 comparisons (also rendered interactively in [`capstone/index.html`](./index.html)).
3. **Culminating Blog Deep-Dive:** Final engineering post on [karthikbalasubramanian.github.io](https://karthikbalasubramanian.github.io) closing the loop on the entire 10-part series.

---

## 7. Plain-English Glossary of GPU & Model Abbreviations

| Term | Stands For | What It Means in Plain English |
| :--- | :--- | :--- |
| `MFU` | Model FLOPs Utilization | Percentage of the GPU's advertised peak math speed you actually achieve. Low MFU (e.g. <1%) means your math units are mostly sitting idle waiting on memory. |
| `AI` / `F/B` | Arithmetic Intensity (FLOPs / Byte) | How many math operations the GPU performs for every byte it loads from main memory. Low AI = memory-bound; high AI = compute-bound. |
| `HBM` | High-Bandwidth Memory (HBM3 / HBM3e) | Main GPU VRAM (80 GB on H100, 192 GB on B200). Huge capacity, but much slower than on-chip memory. |
| `SRAM` / `SMEM` | Static RAM / Shared Memory | Tiny, ultra-fast on-chip scratchpad memory (228–256 KB per SM). Kernel fusion keeps data here so we avoid slow trips to HBM. |
| `SM` | Streaming Multiprocessor | One compute core cluster on an NVIDIA GPU (132 on H100, 160 on B200). Each SM holds registers, SRAM, CUDA cores, and Tensor Cores. |
| `SOL` | Speed of Light | The theoretical hardware ceiling (the fastest a step could possibly run if HBM bandwidth were 100% saturated with zero overhead). |
| `TMA` | Tensor Memory Accelerator | Dedicated hardware copy engine (Hopper & Blackwell) that fetches 2D memory tiles from HBM into SRAM in the background while threads do math. |
| `WGMMA` / `UMMA` | Warp-Group / Unified Matrix Multiply-Accumulate | Hardware instructions that drive Tensor Cores at full speed (Hopper uses `WGMMA`; Blackwell uses 5th-gen `UMMA`). |
| `MoE` | Mixture of Experts | Model architecture where each token only uses a small subset of feed-forward networks (8 of 256 experts in Qwen 4) instead of the entire model. |
| `mHC` | Multi-Branch Hyper-Connection | Qwen 4's 4-branch gated residual stream that mixes 4 parallel activation paths across layers. |
| `QSA` | Qwen Sparse Attention | Qwen 4's attention layers (10 of 40) that use a lightweight indexer to look up only the top 2,048 most relevant past tokens from the KV cache. |
| `PLE` / `MTP` | Per-Layer Embedding / Multi-Token Prediction | Qwen 4's 20B n-gram embedding table (`PLE`) and 2B lookahead head (`MTP`) that sit alongside the 35B main model. |
| `NVFP4` | NVIDIA 4-Bit Floating Point | Blackwell's native 4-bit number format (with small FP8 scale factors per 16 numbers) that cuts weight memory traffic by 4× vs. BF16. |
| `TTFT` | Time to First Token | How long a user waits after sending a prompt before the very first answer token appears. |
| `ncu` / `nsys` | Nsight Compute / Nsight Systems | NVIDIA's two profilers: `ncu` zooms into one kernel (memory stalls, bandwidth, roofline); `nsys` shows the full timeline of kernel launches. |

---

## 8. References & Author's Technical Blog Series

### Author's Published GPU Architecture & Kernel Engineering Blog Series
- [The Great AI Compromise: How Autonomous Agents Will Reclaim Our Idling GPUs](https://karthikbalasubramanian.github.io/ml/2026/08/26/the_great_ai_compromise.html) *(Aug 2026)* — FLOPs, memory bandwidth, and MFU starvation analysis from GPT-2 to frontier LLMs.
- [The Flashlight and the Shadow: How Dot Products and Normalization Power AI Attention](https://karthikbalasubramanian.github.io/ml/2026/09/02/utility_of_dot_products_in_attention.html) *(Sep 2026)* — First-principles geometric derivation of scaled dot-product attention and normalization.
- [Why Faster GPUs Leave Lazy Kernels Starving: Inside the Silicon Bottleneck](https://karthikbalasubramanian.github.io/posts/why-faster-gpus-leave-lazy-kernels-starving/) *(Nov 2026)* — H100 GPCs/SMs, Roofline ridge points, and why faster silicon widens memory stalls.
- [Every Fix Moves the Bottleneck: Climbing the CUDA GEMM Ladder](https://karthikbalasubramanian.github.io/posts/every-fix-moves-the-bottleneck-cuda-gemm-ladder/) *(Nov 2026)* — 6-kernel FP32 GEMM ladder empirically measured across Tesla T4, A100, and H100.
- [Beyond CUDA Cores: Inside the Tensor Core Execution Model](https://karthikbalasubramanian.github.io/posts/beyond-cuda-cores-inside-tensor-cores/) *(Dec 2026)* — Warp-wide `mma.sync`, register fragments, `ldmatrix`, and zero-overhead XOR SMEM swizzling on H100.

### Planned Series Continuation → Capstone Culmination (Posts 6–10)
- **Part 6 — TMA & Upgrading the GEMM Ladder:** Using Hopper's hardware copy engine (TMA) with asynchronous barriers, warp specialization, and `WGMMA` to push matrix multiplication even closer to peak speed.
- **Part 7 — Problems with Standard Attention & FlashAttention (FA1):** Why writing huge `N × N` attention matrices to HBM starves GPUs, and how SRAM tiling + online softmax fixes it.
- **Part 8 — FlashAttention Optimizations: FA2, FA3 & FA4:** Better parallel work splitting (FA2), overlapping Hopper TMA copies with Tensor Core math (FA3), and Blackwell 5th-gen Tensor Core pipelining (FA4).
- **Part 9 — NVFP4 Blackwell Micro-Scaled Optimization:** Packing 4-bit weights with small FP8 scale factors on B200 to cut weight memory traffic by 4× compared to 16-bit weights.
- **Part 10 (Capstone Culmination) — Closing the Loop on *The Great AI Compromise*: Optimizing Qwen 4 (`Qwen4-35B-A3B`) Kernels:** Returning to the quest we started in Part 1 by taking a real open-weights frontier model and applying TMA, Tensor Cores, IO-aware tiling, and NVFP4 across Rungs 1–4 to lift Arithmetic Intensity and realized MFU on H100 & B200 as concurrent users scale (`B = 1 → 64`).

### Official Alibaba Qwen 4 Documentation & Model Cards
- [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) & [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) on Hugging Face — Official BF16/FP8 checkpoints and architectural `config.json`.
- [Welcome Qwen 4: Cutting-Edge Intelligence On-Device (Hugging Face Blog)](https://huggingface.co/blog/qwen4) — Official Qwen 4 release announcement detailing hybrid recurrent-sparse attention blocks and deployment recipes.
- [Alibaba Qwen Technical Blog & Release Reports](https://qwenlm.github.io/blog/) — Architectural design notes, hybrid DeltaNet + QSA evaluations, and MoE scaling analyses.
- [Qwen Official Documentation (ReadTheDocs)](https://qwen.readthedocs.io/en/latest/) & [QwenLM GitHub Organization](https://github.com/QwenLM) — Serving recipes, deployment guides, and kernel integrations.

### Foundational Papers & Hardware Specifications
- [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness (Dao et al., 2022)](https://arxiv.org/abs/2205.14135)
- [FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision (Shah et al., 2024)](https://arxiv.org/abs/2407.08608)
- [Gated Delta Networks: Improving Mamba2 with Delta Rule (Yang et al., 2024)](https://arxiv.org/abs/2412.06464)
- [TreeWY: Speculative Verification for Gated DeltaNet Hybrids](https://arxiv.org/html/2608.20961v1)
- [NVIDIA Hopper Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/) · [NVIDIA Blackwell Architecture Technical Brief](https://resources.nvidia.com/en-us-blackwell-architecture) · [NVIDIA CUTLASS & CuTe](https://github.com/NVIDIA/cutlass) · [OpenAI Triton Documentation](https://triton-lang.org/main/)

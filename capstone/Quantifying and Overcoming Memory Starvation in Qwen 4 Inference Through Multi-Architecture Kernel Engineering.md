# **Quantifying and Overcoming Memory Starvation in Qwen 4 Inference Through Multi-Architecture Kernel Engineering**

**Author:** Karthik Balasubramanian  
**Capstone Track:** Track 02 — Algorithms & Kernel Optimization (VizuaraAI GPU Kernel Engineering Capstone)  
**Target Model:** Qwen 4 ([Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) Mixture-of-Experts Open-Weights Architecture)  
**Target Hardware:** NVIDIA Hopper (GH100 / H100 SXM5 80GB) and NVIDIA Blackwell (GB100 / B100 192GB & B200 192GB)

# **1\. Abstract & Core Thesis**

Modern high-performance GPUs exhibit a stark divergence between peak theoretical computational throughput and realized execution efficiency during large language model (LLM) inference. While contemporary accelerators deliver multi-petaFLOP dense compute capacity—reaching nearly 2,000 TFLOPs of FP16/BF16 Tensor Core throughput on NVIDIA Hopper (H100) and up to 4,500 TFLOPs on Blackwell (B200)—autoregressive decoding routinely captures only a small fraction of this hardware capability. During single-user generation (batch size \= 1 decode), sustained Model FLOPs Utilization (MFU) persistently stalls between 3% and 11%.  
This efficiency collapse stems from compute lane starvation across the High-Bandwidth Memory (HBM) to on-chip SRAM boundary—a structural hardware tradeoff termed "The Great AI Compromise." Autoregressive decoding operates deep within the memory-bandwidth-bound regime (arithmetic intensity I ≪ I\_ridge). For every generated token, tens of gigabytes of model weights, recurrent linear-attention states, expert routing tables, and key-value (KV) cache pages must cross the interposer connecting off-chip HBM3/HBM3e stacks to Streaming Multiprocessors (SMs). Consequently, thousands of Tensor Core execution lanes sit stalled in memory-throttle warps, waiting on global load instructions.  
**Core Thesis:** Raw compute scaling across GPU generations does not resolve memory starvation; sustained inference efficiency requires targeted kernel engineering, operator fusion, and low-precision micro-scaling. Doubling or quadrupling peak FLOPs merely compresses arithmetic execution phases into narrower bursts, increasing the relative stall penalty unless the arithmetic intensity (I \= FLOPs / Byte) of each kernel is raised.  
By applying low-level kernel co-design to the [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) hybrid architecture—fusing multi-branch residual gating, keeping recurrent state updates resident in registers, pipelining sparse Mixture-of-Experts (MoE) dispatch and epilogue paths, and coalescing sparse KV indexing—we eliminate redundant intermediate round-trips to HBM. These kernel-level optimizations lower the fundamental memory-traffic floor of the model and act as an additive multiplier alongside system-level serving optimizations such as continuous batching and chunked prefill.

# **2\. Conceptual Foundation & Blog Series Synthesis**

This capstone operationalizes the architectural progression developed in the author's systems engineering series on [karthikbalasubramanian.github.io](https://karthikbalasubramanian.github.io). Starting from the silicon-level tradeoffs analyzed in *"The Great AI Compromise"* (August 2026\) and the empirical roofline bottlenecks explored in *"Why Faster GPUs Leave Lazy Kernels Starving"*, this project integrates five foundational concepts into a cohesive multi-architecture optimization pipeline:

1. **GPU Anatomy & Execution Hierarchy:** NVIDIA Streaming Multiprocessors (SMs) schedule warps of 32 threads to hide latency by switching to ready warps while others await memory operations. During low-batch decode, limited active parallelism leaves register files (64K 32-bit registers per SM) and on-chip SRAM (up to 228 KB per SM on Hopper; up to 256 KB per SM on Blackwell) underutilized while warps stall on global loads traversing L2 and HBM3/HBM3e interfaces.  
2. **The Great AI Compromise & Lazy Kernels:** Silicon area budgets prioritize dense matrix math units (Tensor Cores) over costly on-die SRAM expansion, while package pinouts and HBM bandwidth scale sub-linearly relative to compute FLOPs. Without kernel fusion to keep intermediate activations in registers and shared memory, faster GPUs spend a larger proportion of wall-clock time idle.  
3. **The GEMM Optimization Ladder:** Approaching the roofline ridge point (I\_ridge \= Peak FLOPs / Memory Bandwidth) requires structured hardware alignment: coalesced 128-bit vectorized global loads (`LDG.E.128`), multi-stage asynchronous shared-memory double buffering via the Tensor Memory Accelerator (TMA), XOR shared-memory swizzling to eliminate bank conflicts, and warp-group Tensor Core instructions (`WGMMA` / `MMA`).  
4. **FlashAttention & IO-Aware Tiling:** As demonstrated by [FlashAttention](https://arxiv.org/abs/2205.14135) and [FlashAttention-3](https://arxiv.org/abs/2407.08608), tiling computations to compute online reductions in SRAM avoids materializing quadratic intermediates to HBM. This capstone extends IO-aware tiling across linear recurrent layers, residual gating blocks, and sparse MoE routing.  
5. **Low-Precision Micro-Scaling (NVFP4):** NVIDIA Blackwell introduces native hardware support for NVFP4, packing two 4-bit floating-point values (E2M1) per byte in 16-element blocks governed by an FP8 (E4M3) scale factor. This reduces weight memory traffic by 4× compared to BF16 while preserving numerical fidelity, directly alleviating memory-bandwidth bottlenecks.

# **3\. Baseline Methodology & Multi-Architecture Benchmarking**

To adhere to the core capstone mandate—*find the state of the art, measure it yourself, and beat it*—we establish reproducible baselines across NVIDIA Hopper and Blackwell architectures using open-weights serving engines.

## **Target Model Architecture**

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (announced in the [Qwen 4 Release Blog](https://huggingface.co/blog/qwen4)) employs a hybrid layer layout structured as `10 × (3 × (Gated DeltaNet → MoE) → 1 × (Qwen Sparse Attention → MoE))` paired with four-branch gated residual streams and top-8 routed Mixture-of-Experts feed-forward layers.

## **Hardware Comparison Matrix**

| Hardware Specification | NVIDIA Hopper (H100 SXM5) | NVIDIA Blackwell (B100) | NVIDIA Blackwell (B200) |
| :---- | :---- | :---- | :---- |
| **SM Count** | 132 SMs | 160 SMs | 160 SMs (Dual Die) |
| **Peak FP16/BF16 Tensor FLOPs** | 1,979 TFLOPs | \~3,500 TFLOPs | \~4,500 TFLOPs |
| **Peak Micro-Scaled FP4 FLOPs** | Unsupported | \~7,000 TFLOPs | \~9,000 TFLOPs |
| **HBM Subsystem** | 80 GB HBM3 | 192 GB HBM3e | 192 GB HBM3e |
| **Peak Memory Bandwidth** | 3.35 TB/s | 8.0 TB/s | 8.0 TB/s |
| **On-Chip SRAM (Shared Memory)** | Up to 228 KB / SM | Up to 256 KB / SM | Up to 256 KB / SM |
| **Roofline Ridge Point (I\_ridge)** | \~590 FLOPs/Byte (BF16) | \~437 FLOPs/Byte (BF16) | \~562 FLOPs/Byte (BF16) |

## **Benchmarking Protocol & Numerical Parity Gates**

* **Reference Serving Baselines:** Un-fused PyTorch native execution, stock vLLM, and stock SGLang inference pipelines running Qwen4-35B-A3B.  
* **Workload Sweep:** Batch sizes B ∈ {1, 4, 16, 64}, prompt context lengths L\_ctx ∈ {1024, 4096, 16384}, and fixed decode length L\_gen \= 512 tokens.  
* **Timing Discipline:** 25 warm-up iterations to stabilize GPU boost clocks and thermal states, followed by 100 timed decode iterations measured with synchronized CUDA events.  
* **Numerical Equivalence Gate:** Every optimized kernel must pass automated verification against BF16/FP32 reference implementations—enforcing maximum absolute error \< 1e-3 and relative L₂ norm error \< 1e-4—before performance metrics are recorded.  
* **Profiling Suite:** NVIDIA Nsight Compute (`ncu`) for roofline positioning, warp stall breakdown, and achieved HBM throughput; NVIDIA Nsight Systems (`nsys`) for end-to-end kernel launch overhead and timeline traces.

## **Cross-Architecture Baseline Hypothesis**

On stock BF16 decode at batch size 1, Blackwell's 2.27× compute increase over H100 outpaces un-fused memory pipelines if intermediate tensors still round-trip to HBM:

* **NVIDIA H100 (3.35 TB/s, 1,979 TFLOPs):** Baseline Decode MFU ≈ 4.2% (strictly HBM-bandwidth throttled).  
* **NVIDIA B200 (8.00 TB/s, 4,500 TFLOPs):** Baseline Decode MFU ≈ 2.8% (un-fused launch and memory stall overhead expands relative to peak FLOPs).

# **4\. Four-Rung Kernel Optimization Ladder**

The engineering execution follows a four-rung hill-climbing ladder. Each rung targets one structural bottleneck of Qwen4-35B-A3B, eliminating intermediate HBM materialization and specializing low-level execution primitives for Hopper and Blackwell.

## **Rung 1: Fused Multi-Branch Gated Residual Streams**

* **Bottleneck:** Qwen 4 uses four-branch gated residual connections across sub-layers. Un-fused execution launches separate kernels for RMSNorm, elementwise SiLU gating (`x ⊙ SiLU(g)`), branch scaling, and residual addition, forcing repeated reads and writes to HBM.  
* **Kernel Design:** We build a single fused RMSNorm-Gate-Residual kernel in Triton and CuTe. Input activations are loaded once using 128-bit vectorized loads (`LDG.E.128`), variance reduction runs cooperatively via warp shuffle instructions (`__shfl_xor_sync`), and gating/residual accumulation execute entirely in registers before a single write back to global memory.  
* **Hardware Specialization:**  
  * **Hopper (H100):** 128-byte aligned vectorized loads (`float4` / `bfloat162`) tuned to saturate the HBM3 memory controller.  
  * **Blackwell (B100/B200):** Expanded per-thread register tiling and warp-level shuffle reductions to minimize shared-memory synchronization overhead.

## **Rung 2: In-Register Linear Gated DeltaNet Recurrent State Updates**

* **Bottleneck:** Three out of every four layers in Qwen4-35B-A3B use linear [Gated DeltaNet](https://arxiv.org/abs/2412.06464) blocks whose recurrent state update (`S_t = α_t S_{t-1} + β_t (v_t ⊗ k_t)`) materializes the state matrix `S_t` (dimensions `d_state × d_state` per head) to HBM on every decode token when executed as disjoint outer-product and scaling kernels.  
* **Kernel Design:** We fuse the 1D causal short convolution and delta-rule state transition into an on-chip, register-resident tiled kernel. Query, key, and value projections are prefetched asynchronously into double-buffered SRAM, while warp registers maintain and update `S_t` in-place across token chunks without intermediate HBM round-trips.  
* **Hardware Specialization:**  
  * **Hopper (H100):** Asynchronous TMA copy pipelines (`cuda::memcpy_async`) paired with XOR-swizzled shared memory layouts to prevent 32-bank conflicts.  
  * **Blackwell (B100/B200):** Larger shared memory tiles leveraging the 256 KB per-SM SRAM budget to keep full `d_state = 128` head blocks resident on-chip.

## **Rung 3: Sparse Mixture-of-Experts (MoE) Dispatch, Grouped GEMM & Epilogue Fusion**

* **Bottleneck:** Every layer routes tokens across top-8 selected experts. Stock MoE pipelines separate router softmax scoring, index sorting/token scatter to global memory, batched expert GEMMs, and weighted gather reduction—creating fragmented memory access and high kernel launch latency.  
* **Kernel Design:** We implement a unified fused MoE dispatch and grouped GEMM kernel. Gating logits and top-8 routing indices are computed in shared memory, permuting tokens on-chip without materializing global scatter buffers. SwiGLU activation (`gate_proj × SiLU(up_proj)`) and weighted output accumulation are fused directly into the GEMM epilogue in registers.  
* **Hardware Specialization:**  
  * **Hopper (H100):** Warp-Group Matrix Multiply-Accumulate (`WGMMA`) in BF16 and FP8 (E4M3) with TMA-pipelined expert weight tiles.  
  * **Blackwell (B100/B200):** Native micro-scaled NVFP4 Tensor Core grouped GEMMs with on-the-fly FP8 block-scale unpacking, cutting expert weight bandwidth demand by 50% relative to FP8 and 75% relative to BF16.

## **Rung 4: Sparse KV Indexer & Memory-Bound Attention Tuning**

* **Bottleneck:** Every fourth layer executes Qwen Sparse Attention (QSA), using a dynamic sparse KV indexer to select top-k relevant KV cache pages over long contexts (16K+ tokens). Running index selection and attention decode as two separate kernels causes uncoalesced, erratic HBM reads across non-contiguous cache pages.  
* **Kernel Design:** We fuse the dynamic sparse indexer with a Split-KV online-softmax decode kernel. While one warp group filters top-k KV page signatures in SRAM and sorts page addresses via an on-chip bitonic sort to coalesce adjacent 128-byte reads, asynchronous TMA engines prefetch the selected KV pages into circular shared memory buffers overlapped with attention scoring.  
* **Hardware Specialization:**  
  * **Hopper (H100):** 2D TMA descriptor gathers from paged KV tables directly into swizzled SRAM buffers using FlashAttention-3 warp specialization.  
  * **Blackwell (B100/B200):** L2 cache persistence controls pinning active sparse index metadata and block scales in shared L2 slices to avoid HBM eviction cycles.

# **5\. Architectural Specialization Matrix**

| Optimization Dimension | NVIDIA Hopper (H100 SXM5) | NVIDIA Blackwell (B100 / B200) |
| :---- | :---- | :---- |
| **Compute Precision** | BF16 / FP8 (E4M3, E5M2) | Native NVFP4 (E2M1 \+ FP8 Block Scales) |
| **Tensor Core Instruction** | WGMMA (Warp-Group MMA) | 5th-Gen NVFP4 Micro-Scaled MMA |
| **Asynchronous Memory Engine** | TMA 1D/2D Descriptors (`cp.async.bulk`) | Multi-Die Coherent Asynchronous TMA |
| **Shared Memory Tile Geometry** | 128 × 64 Tiles (XOR Bank-Swizzled) | 128 × 128 Expanded Tile Footprints |
| **Register & Occupancy Control** | Dynamic Register Reallocation (`setmaxnreg`) | Expanded Register File with Spill Guards |
| **L2 Cache Management** | L2 Eviction Priority Hints | Persistent L2 Cache Streaming Controls |
|  |  |  |

# **6\. Validation, Engineering Worklog & Deliverables**

## **Reproducible Validation Pipeline**

6. **Commit & Hardware Tagging:** Every optimization step is logged with its exact Git commit hash, kernel parameters, and target GPU configuration (H100 SXM5 vs. B100/B200).  
7. **Numerical Equivalence Gate:** Automated PyTest suite verifying strict error tolerances (`max_abs_err < 1e-3`, `rel_l2_err < 1e-4`) against reference PyTorch outputs across all batch sizes and sequence lengths.  
8. **Nsight Compute (`ncu`) Roofline Audit:** Recording achieved HBM bandwidth (GB/s), arithmetic intensity shift, and warp stall reductions (`Stall Long Scoreboard`, `Stall Memory Throttle`).  
9. **End-to-End Inference Metrics:** Measuring decode throughput (tokens/sec/user), time-to-first-token (TTFT), and realized Model FLOPs Utilization (MFU).

## **Target Capstone Deliverables (Completion Target: December 28, 2026\)**

10. **Open-Source Reproducible Kernel Repository:** Production-grade Triton, CuTe, and CUDA C++ implementations of all four optimization rungs for Qwen4-35B-A3B, packaged with build scripts, automated numerical verification tests, and reproducible benchmark harnesses.  
11. **Multi-Architecture MFU Benchmark Report:** Empirical before-and-after MFU curves, HBM bandwidth saturation profiles, and ablation studies comparing Hopper (H100) and Blackwell (B100/B200) across Rungs 1 through 4\.  
12. **Concluding Blog Series Deep-Dive:** A capstone engineering article published on [karthikbalasubramanian.github.io](https://karthikbalasubramanian.github.io), synthesizing how multi-architecture kernel engineering overcomes memory starvation across GPU generations.

# **7\. References & Official Documentation**

## **Official Qwen 4 & Qwen Architecture Resources**

* [Qwen/Qwen4-35B-A3B Model Card (Hugging Face)](https://huggingface.co/Qwen/Qwen4-35B-A3B): Official model weights, hybrid layer configuration (`Gated DeltaNet`, `Qwen Sparse Attention`, and `MoE`), and architectural specifications.  
* [Welcome Qwen 4: Cutting-Edge Intelligence On-Device (Hugging Face Blog)](https://huggingface.co/blog/qwen4): Official Qwen 4 release announcement detailing hybrid recurrent-sparse attention blocks and deployment recipes.  
* [Qwen Official Documentation (ReadTheDocs)](https://qwen.readthedocs.io/en/latest/): Official inference guides, serving framework configurations (vLLM, SGLang), and quantization workflows.  
* [QwenLM GitHub Organization](https://github.com/QwenLM): Official repositories containing model definitions, technical reports, and inference integrations.

## **Foundational Kernel Engineering & Linear Attention Research**

* [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness (Dao et al.)](https://arxiv.org/abs/2205.14135): Foundational IO-aware SRAM tiling and online softmax formulation.  
* [FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision (Shah et al.)](https://arxiv.org/abs/2407.08608): Asynchronous TMA warp specialization and low-precision Tensor Core scheduling on Hopper.  
* [Gated Delta Networks: Improving Mamba2 with Delta Rule (Yang et al.)](https://arxiv.org/abs/2412.06464): Algorithmic formulation of linear gated delta-rule sequence modeling used in Qwen 4's recurrent layers.  
* [TreeWY: Speculative Verification for Gated DeltaNet Hybrids](https://arxiv.org/html/2608.20961v1): Systems analysis of Gated DeltaNet hybrid model execution and memory behavior.

## **NVIDIA Hardware & Compiler Documentation**

* [NVIDIA Hopper Architecture In-Depth](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/): Technical architecture guide covering GH100 SMs, TMA, and WGMMA instructions.  
* [NVIDIA Blackwell Architecture Technical Brief](https://resources.nvidia.com/en-us-blackwell-architecture): Hardware specifications for GB100/B200 GPUs, 8 TB/s HBM3e subsystems, and native NVFP4 Tensor Cores.  
* [NVIDIA CUTLASS & CuTe Repository](https://github.com/NVIDIA/cutlass): Hierarchical tensor layout algebra and asynchronous pipeline abstractions for CUDA C++.  
* [OpenAI Triton Documentation](https://triton-lang.org/main/): Compiler and language specification for tile-based GPU kernel programming.

## **Author's Technical Blog Series**

* [Karthik Balasubramanian — GPU Architecture & Kernel Engineering Blog](https://karthikbalasubramanian.github.io): Technical articles covering GPU hardware anatomy, roofline arithmetic intensity, CUDA/Tensor Core GEMM optimization, and NVFP4 quantization.
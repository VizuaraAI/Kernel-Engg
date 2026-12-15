# Kernel Engineering

Code for the Kernel Engineering Workshop by [Vizuara](https://vizuara.ai). Each lecture has its own folder with the
programs we run in class, so you can repeat the measurements from the lecture on a GPU of your own.

The GPU work runs on [Modal](https://modal.com), a cloud service that rents you a GPU by the second. Your laptop only
sends the code and shows the results, so you need a Modal account and Python 3 on your laptop (we tested with Python
3.11), not a GPU. New Modal accounts get free monthly credits; see [modal.com/pricing](https://modal.com/pricing).

| Folder | Lecture | What you run |
|---|---|---|
| [`lecture1`](lecture1) | Lecture 1: How fast can this go? | Measure an H100's two speed limits, serve Qwen3-8B on it with vLLM, and chat with your model from a browser. |
| [`lecture3`](lecture3) | Lecture 3: How does a GPU run your code? | Time the lecture's CUDA kernels on a photo of a dog on one H100, and count the warps whose 32 threads disagree at an if. |
| [`assignment1`](assignment1) | Assignment 1: Rooflines, arithmetic intensity and the memory hierarchy | The handout and its four experiments on one H100: the GPU's two ceilings and its L2, the roofline traced with real matmuls, coalescing and bytes in flight, and RoPE four ways. |
| [`assignment2`](assignment2) | Assignment 2: Climbing the matmul ladder, and tuning it for three shapes | The handout, a harness that checks and times your own kernels 2 to 7 on one H100, the one-knob sweeps, and an autotuner for Qwen3-8B's up-projection at 128, 1,024 and 8,192 tokens. |
| [`assignment3`](assignment3) | Assignment 3: A kernel loop you can defend | The handout, a frozen judge that checks and races FlashAttention-3 3.0.1 on one H100, the noise and fool tools, and the starting files for an agent that climbs FA3 inside a spend cap you set. Due Sunday 10 January 2027. |

We add a folder here after each lecture is taught.

## AI Written Kernels

[`AI-Written-Kernels`](AI-Written-Kernels) holds the five kernel hill climbs behind chapter 15 of the course book and lecture 24: an AI agent improving FlashAttention-3 (H100), FlashAttention-4 (B200), a public contest's projection kernels (H200), our own decode megakernel (H100), and a Metal decode engine (MacBook M1). Each experiment ships the kernel at every kept step, the race ledgers of the inner loop (the model's own ideas) and the outer loop (ideas scouted from pull requests, papers, releases, compilers, and a contest's published winners), the scout cards, and the frozen judge that decided what survived. Start with [its README](AI-Written-Kernels/README.md) for the method and the scoreboard.

## Nvidia GPU Whitepapers

* Blackwell Architecture: https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf
* Hopper Architecture: https://resources.nvidia.com/en-us-hopper-architecture/nvidia-h100-tensor-c
* Ada Architecture: https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf
* Ampere Architecture: https://www.nvidia.com/content/PDF/nvidia-ampere-ga-102-gpu-architecture-whitepaper-v2.pdf
* Turing Architecture: https://images.nvidia.com/aem-dam/en-zz/Solutions/design-visualization/technologies/turing-architecture/NVIDIA-Turing-Architecture-Whitepaper.pdf
* Tesla Architecture: https://images.nvidia.com/content/volta-architecture/pdf/volta-architecture-whitepaper.pdf
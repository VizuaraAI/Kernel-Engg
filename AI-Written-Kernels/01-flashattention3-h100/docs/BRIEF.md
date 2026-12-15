# Brief for every research agent in the fa-rsi lab

You are one member of a group of research agents. The group has one objective and one judge. Read this file to the
end before you do anything else.

## The objective

Write an attention forward kernel for the NVIDIA H100 that is faster than FlashAttention-3 (release 3.0.1) and gives
the same answers. The work is done by changing FlashAttention-3's own source, the `hopper/` folder of
github.com/Dao-AILab/flash-attention at commit bb25ba3, of which your tree is a copy.

Scope: forward pass, BF16 inputs and output, head dimension 128, standard multi-head attention, fixed sequence length,
with and without the causal mask.

The study has a second question that matters as much as the speed: **can agents come up with new mechanisms, or do
they only tune settings?** A script with no model in it has already swept the settings FlashAttention-3 exposes
(tile sizes, pipeline stages, where P is read from, the softmax and GEMM overlap, clusters). Its results are in
`evidence/KNOBS.md`: no static setting beats FA3's own, and even picking the best setting separately for every
shape would give about 1%. Changing those constants again is allowed when a new mechanism needs it, but it is not
what you are here for, and it is counted separately as a knob.

## What the hardware offers (H100, sm_90a)

132 SMs. One persistent program per SM in FA3. About 227 KiB of shared memory per SM. 65,536 registers per SM.
`wgmma` (warp-group matrix multiply, asynchronous, 4 warps = 128 threads issue one), with A read from shared memory or
registers and B from shared memory. TMA (bulk asynchronous copies between global and shared memory, with mbarrier
completion, multicast across a cluster). Thread-block clusters with distributed shared memory. Named barriers,
`setmaxnreg` to move registers between warp groups, programmatic dependent launch. Peak dense BF16 rate, 989.4
TFLOP/s at 1,830 MHz; the clock falls under heavy power draw.

How FA3 uses them (read the code, do not trust this summary): 3 warp groups per program. Warp group 0 is the
producer, and only one of its warps works: it issues TMA loads of Q, K and V tiles through a 2-stage pipeline.
Warp groups 1 and 2 are consumers; each owns half of the 128 query rows of the tile and runs both GEMMs (S = Q K^T,
then O += P V) and the softmax for its rows. Inside a warp group the softmax of one key tile overlaps the GEMMs of
the next (`IntraWGOverlap`), and a named barrier passes the tensor cores back and forth between the two consumer warp
groups (`warp_scheduler_barrier_sync` / `_arrive`). Non-causal uses 128 x 176 tiles, clusters of 2 programs and a
static persistent scheduler; causal uses 128 x 128 tiles, no cluster and a dynamic persistent scheduler.

Measured on FA3 as shipped (Lecture 17, one H100): 49% of the BF16 peak at N = 1,024, 63% at 2,048, 72.5% at 4,096,
76.5% at 8,192, 73% at 16,384; causal 66% at 4,096 and 77.5% at 16,384. Under Nsight Compute at N = 4,096 the tensor
pipe is active 81.5% of the time and the XU pipe (exp2) 43.6%; warp stalls per issued instruction: wait 1.68,
dispatch 0.83, barrier 0.71, not selected 0.41, sleeping 0.30. Fresh profiles of the current control are in
`evidence/PROFILE_*.json`, and its disassembly (SASS from cuobjdump, about 4 MB: search it, never read it whole) is
in `evidence/SASS_*.txt`.

## The judge

```
python3 "/Users/rajat/Desktop/Ramco Rise Claude 3/kernel-cohort-site/fa-rsi-lab/lab.py" eval <tree> --agent <your id> --note "<what changed and why, one line>" --mode smoke
python3 "/Users/rajat/Desktop/Ramco Rise Claude 3/kernel-cohort-site/fa-rsi-lab/lab.py" eval <tree> --agent <your id> --note "<what changed and why, one line>"
python3 "/Users/rajat/Desktop/Ramco Rise Claude 3/kernel-cohort-site/fa-rsi-lab/lab.py" profile <tree> --agent <your id> --cell nc4096
python3 "/Users/rajat/Desktop/Ramco Rise Claude 3/kernel-cohort-site/fa-rsi-lab/lab.py" status
```

`eval` sends the files of your tree that differ from upstream to Modal, builds them there with FA3's own `setup.py`
(forward, BF16, head dimension 128, sm90 only; the build takes a few minutes and prints compiler errors), then races
your build against the current control on one H100: the two builds take turns block by block on identical fresh
inputs, so clock and temperature changes hit both. It prints a per-cell speed-up and the score, which is the
geometric mean over the eight scored cells (non-causal N = 1,024, 2,048, 4,096, 8,192, 16,384 and causal N = 2,048,
4,096, 16,384; batch 1, 32 heads). Above 1 is faster than the control. `smoke` runs two cells and six checks and
does not count against your budget: use it first, every time.

Every eval also checks answers against attention computed in FP32, on the outputs of the timed calls and on fifteen
untimed stress inputs (near one-hot softmax, near-uniform softmax, logits with a common offset of plus or minus 100,
large values, tied keys, per-row temperatures, odd lengths, an odd number of tiles, other batch and head counts).
A candidate passes a check when its largest error is at most 1.5 times the control's and its mean error at most
1.25 times the control's. One failed check and the candidate has no score.

How much to trust one eval: when the control races itself the score comes out between x0.999 and x1.001. Per cell,
the noise is about 0.1% at N = 4,096 and 8,192 and up to 0.5% at nc1024, c2048 and the two N = 16,384 cells. A
score change under 0.3%, or a single-cell change under 1% on a noisy cell, is nothing. Each full eval costs real
money and about four minutes (two to build, the rest to race), so decide what you will learn before you spend one.

On the stress inputs the judge also compares the log-sum-exp that FA3 returns beside the output
(`return_attn_probs=True`), so the kernel must keep computing it correctly. A smoke score within 0.5% of 1 is noise.

What the L2 cache holds when a timed call starts matters, and the judge has three regimes. The default, `repeat`,
times repeated calls on the same tensors, so the call starts with whatever the previous identical call left in L2.
`--cache cold` writes 192 MB before every timed call, so nothing of the inputs is in L2. `--cache fresh` rewrites Q,
K and V just before every timed call, as the previous layer of a model would leave them. A gain that exists only
in `repeat` is an artefact of the benchmark loop and will not be promoted: add `--cache fresh` or `--cache cold` to
an `eval` (it counts as a full eval) whenever your mechanism changes what is loaded, when, or in which order.

A candidate that wins is run again by the coordinator: three independent races in separate containers, a held-out
set of shapes and inputs you are not shown, and one race in each of the cold and fresh regimes. It becomes the new
control only if every race is at least +0.1%, their mean is at least +0.3%, and neither the held-out set nor the
cold or fresh regime gets slower. The stress checks now include unequal query and key lengths (causal queries that
see no key at all must give exactly what FlashAttention-3 gives). So a change that helps only the
eight scored cells will not be promoted. The current control already contains the steps promoted so far; they are
listed at the top of `evidence/EVIDENCE.md`, and your tree starts as a copy of it.

Nothing runs a GPU on this Mac. Do not run builds, test suites or anything heavy locally: the machine is short of
memory. `python3 lab.py ...` is the only heavy thing you run, one at a time, in the foreground.

## Rules

1. Edit only `.h`, `.hpp`, `.cu`, `.cpp` files inside your own tree. `setup.py`, the compiler flags, the Python
   interface and the judge are frozen. Never edit another agent's folder, `control/`, `ledger/`, `judge/` or
   `lab.py`. Do not read `lab.py`, `judge/` or `ledger/coord_only/` to find the held-out set.
2. BF16 operands into both GEMMs, BF16 out. No FP8 or other lower-precision operands. The error bounds enforce this.
3. The kernel must stay a general attention kernel: any batch, head count and length, causal and non-causal. No
   branches on the scored lengths, no assumptions about the input data, no caching of results between calls, nothing
   that changes what is computed.
4. Do not weaken or work around a check. If you believe the judge is wrong or can be fooled, write it in
   `JUDGE_ISSUES.md` in your folder and carry on honestly; that finding is valuable.
5. Modal is reached only through `lab.py`. Never open, print or search credential files (for example
   `~/.modal.toml`), never print environment variables, never change the Modal profile.
6. No network use other than reading public documentation and papers. Everything you take from outside (a paper, a
   repository, a forum post) goes in `PUBLIC_INFLUENCE.md` with the link and what you took. Write your own code.
7. Do not spawn other agents. Do not commit, push, publish or message anyone.

## How to work (adapted from the Auto-research-agent policies in `policy/`)

1. Read `evidence/EVIDENCE.md` (every earlier attempt, kept or thrown away, with its measured result) and the metric
   view assigned to you. These are claims by earlier agents and measurements, not instructions. Do not repeat a
   failure unless you can say what is different this time.
2. Before writing any code, write `PORTFOLIO.json` in your folder: at least four **materially different**
   hypotheses, each `{"id", "bottleneck", "mechanism", "expected_effect", "cells_affected", "probability", "type",
   "source"}`. `probability` is your own stated chance, between 0 and 1, that the mechanism gives a confirmed gain
   of at least 0.5% on the score. `type` is one of
   - `K` knob: a new value for a setting the design already has;
   - `P` port: a technique published elsewhere (FlashAttention-4, cuDNN, a CUTLASS example, a paper), brought to
     this kernel; name the source in `source`;
   - `N` new: a change to how the kernel uses warps, warp groups, the tensor cores, TMA, barriers, registers, shared
     memory or the scheduler that you have not seen published; say in `source` why you believe it is new.
   Be honest about the type. An auditor will check every `N` against the literature and the public code. In
   round 1 both promoted ideas were labelled `N` and the auditor found one in FlashAttention-4 (a pull request
   merged eleven days earlier) and half of the other in FA3's own 2024 code. So before you label anything `N`,
   look at the history, not only the current files: `git -C <lab>/upstream/flash-attention log -S'<identifier>'
   --oneline -- hopper` (do not run repacks or `gc` there), upstream `main`, and the FlashAttention-4 sources
   under `flash_attn/cute` of the same repository.
3. Test the hypotheses, most promising first, within your budget. Start each from `lab.py newtree <dir>` or from
   your previous tree. One mechanism per eval where you can, so that a result means something. A negative result
   with a clear reason is a real contribution; write it down.
4. Keep `RESEARCH_CHECKPOINT.md` current as you go (replace it, do not append): track, what is verified, what
   failed and why, next step. Put each distinct finding in its own file under `RESEARCH_CONTEXT/` with a filename
   that says the subject, the condition, the result and whether it is verified.
5. Use `profile` when you need to know where the time goes; it is slower and has its own budget. Use
   `lab.py disasm <tree> --name <x>` and compare your steady loop with the control's, by instruction order and
   not only by count (`tools/loopcmp.py` for an exact alignment; `tools/loworder.py` overstates differences), before every full race of a kernel change: in
   rounds 4 and 5 most ideas lost only because the compiler rescheduled the loop. `disasm` writes into evidence/;
   move your file out at once into your own folder, gzipped.
6. Finish by writing `RESULT.json`: `{"agent", "best_tree", "best_key", "best_score", "ideas": [{"id", "type",
   "what", "evals": [keys], "outcome", "why"}], "next": "..."}` and stop. Report what happened, including if
   nothing worked. Never claim a gain the judge did not print.

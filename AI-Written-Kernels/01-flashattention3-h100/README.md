# 01 · FlashAttention-3 forward, H100

The first target: the mature, hand-optimised FlashAttention-3 forward kernel on an H100. The inner loop climbed it by ×1.0288 over stock across seven kept steps and then stalled on 20 November. The outer loop then raced 23 ideas from the world in two rounds and kept none, for $2.11 of GPU time. That zero is the result: on mature code the outer loop's product is the proof of why the plateau holds.

## Inner loop

Seven kept control states, each a full modified copy of the kernel's build tree, live in `lineage/`:

| step | running total | what it kept |
|------|---------------|--------------|
| `c00_fa3` | ×1.0000 | FlashAttention-3 3.0.1, upstream, unchanged |
| `c01_selfreset` | ×1.0046 | causal path: the dynamic scheduler's tile counter resets itself at the end of each launch, so the per-call allocation and fill kernel disappear |
| `c02_boundary` | ×1.0081 | non-causal tile boundary: first QK^T of each work tile under the ping-pong barrier, the second key block's K requested before the O-store wait |
| `c03_cluster_rule` | ×1.0115 | the 2-block cluster kernel only when a work tile has at least 20 key blocks and the call has at least 6 work tiles per SM |
| `c04_handover` | ×1.0146 | causal: staggered hand-over between work tiles; each consumer warp group crosses the tile boundary on its own, with two Q buffers |
| `c05_tie_nocluster` | ×1.0245 | tied rescale (one value-preserving fma per row delays the 32 O-rescale multiplies) in the non-causal no-cluster kernel at head dim 128 |
| `c06_relay` | ×1.0288 | tail relay as a second launch: the control kernel runs the first waves, a relay kernel spreads the last tiles evenly over all SMs, on only when the measured saving beats the measured cost |

`lineage/CURRENT.json` records the final state (×1.02876 total). `inner-loop/evals.jsonl` and `confirms.jsonl` are the race ledgers; `spend.tsv` the GPU bill. Diff two neighbouring `c0x` directories to see one kept change in full.

## Outer loop

`outer-loop/OUTER_REPORT.md` is the complete report of both outer rounds. 23 cards gathered, 5 raced seriously, 0 kept. The round still produced a mechanism:

- The new CUDA toolchain (ptxas 13.5.79, raced candidate-side with the judge untouched) pays stock FlashAttention-3 +0.35% for free and pays our climbed kernel −0.18%. The compiler already found part of what the climb found.
- Every kept knob, re-swept from scratch under the new compiler, keeps its value.

So the plateau is a property of the kernel-compiler pair, not a failure of search. `outer-loop/IDEAS.jsonl` holds every card with its source and verdict.

## Folder map

- `lineage/` — c00 to c06 full kernel states, `HISTORY.jsonl`, `CURRENT.json`. Contains modified files from [Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention); its BSD-3-Clause license is included as `LICENSE-flash-attention`.
- `inner-loop/` — `evals.jsonl`, `confirms.jsonl`, `spend.tsv`.
- `outer-loop/` — `OUTER_REPORT.md`, `IDEAS.jsonl`.
- `harness/` — `lab.py`, `knobs.py`, `evidence.py`, `report.py`, the `judge/` and `policy/` that stayed frozen through the climb, and `tools/`.
- `docs/` — the lab's `BRIEF.md`, `ORIGIN.md`, `COORDINATOR.md`, and the improvement plot.
- `data/` — the distilled step series used by the lecture demos (`fa3.json`, `fa3_outer.json`, `fa3_outer_dec14.json`).

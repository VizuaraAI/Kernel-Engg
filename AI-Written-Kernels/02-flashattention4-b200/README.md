# 02 · FlashAttention-4 forward, B200

The headline experiment. The inner loop found one knob (×1.0173) and then stalled on 10 December: three more rounds added nothing. The outer loop, starting from that exact stalled kernel, gathered 33 cards from the world, ran 46 races for about $25, and kept four, worth ×1.0370 together. End to end the kernel finished ×1.0562 faster than stock in the final race (held-out shapes ×1.0648, fresh-cache regime ×1.0796, causal 4k ×1.117).

The sharpest card was not an idea. Upstream's own newest beta (4.0.0b43, released 9 December) was raced wholesale against our climbed kernel and lost by 0.6% (×0.9937). For a few days in December, a $38 loop on one rented B200 was ahead of the library it started from.

## The kept lineage

`lineage/HISTORY.jsonl` records each step with its measured scores, held-out confirmation, loop, source, and a diff excerpt. The six full kernel states are in `lineage/c00` to `c05`:

| step | loop | running total | what it kept |
|------|------|---------------|--------------|
| `c00_fa4` | — | ×1.0000 | FlashAttention-4 4.0.0b37, stock |
| `c01_emu_spread` | inner | ×1.0173 | the same 18.75% share of software exp2s, spread over the first three 32-score fragments instead of fragments 1 to 2 |
| `c02_causal_clc` | outer | ×1.0388 | port of upstream [PR #3062](https://github.com/Dao-AILab/flash-attention/pull/3062): causal attention on Blackwell's Cluster Launch Control scheduler, tiles in L2-friendly longest-first order, next tile claimed by the load warp |
| `c03_stats_drain_wg` | outer | ×1.0432 | three upstream ports together: PR #3017 (same-stage softmax stats release), PR #2909 option 3 (persistent epilogue skips the last tile's output drain), PR #3216 (one setmaxnreg per warpgroup) |
| `c04_causal_knobs` | outer | ×1.0471 | causal retunes prompted by FLAMIA ([arXiv 2611.03344](https://arxiv.org/abs/2611.03344)): polynomial exp2 every 14th score pair, LPT head groups sized for 100 MB of L2 |
| `c05_nc_clc_emu11` | outer | ×1.0549 | non-causal bf16 d128 dense joins the CLC scheduler past 2 cluster tiles per cluster, with the FLAMIA-prompted retune of exp2 emulation to every 11th score pair |

Note what the lineage shows: the inner loop's knob (c01) was banked first, and every later gain came from the world through the same frozen judge. The FLAMIA retunes are the pattern worth remembering: a paper's measurement said the emulation fraction should be retuned per schedule, so a knob the inner loop had already set was re-swept after each structural port, and it moved twice.

## Folder map

- `lineage/` — the six full kernel states plus `HISTORY.jsonl` and `CURRENT.json`. Contains modified files from [Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention); its BSD-3-Clause license is included as `LICENSE-flash-attention`.
- `inner-loop/` — `evals.jsonl`, `confirms.jsonl`, `profiles.jsonl`, `spend.tsv`: every race of the climb, inner and outer, in time order.
- `outer-loop/` — `IDEAS.jsonl`: the 33 cards with sources and verdicts, including the b43 wholesale race and the cards that lost.
- `harness/` — `lab.py`, the frozen `judge/`, `tools/`, `limits.json`.
- `docs/` — the lab's `ARCHITECTURE.md`, `REPORT.md`, `STATUS.md`.
- `data/` — `fa4.json` and `fa4_outer_dec14.json`, the distilled step series behind the lecture demo.

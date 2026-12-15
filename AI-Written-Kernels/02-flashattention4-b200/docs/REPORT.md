# Can an AI loop beat FlashAttention-4 on a B200?

10 December 2026. One NVIDIA B200 on Modal, FlashAttention-4 4.0.0b37 (`flash-attn-4` on PyPI), forward pass,
BF16, head dimension 128.

## The answer

Yes, by about 5%. In the final direct race, the loop's kernel ran x1.0515 faster than stock FA4 on the eight
scored shapes (three races: x1.0486, x1.0575, x1.0486). On the 12 held-out shapes it ran x1.0523. On 12 more
shapes written only after the loop had stopped, it ran x1.0657. Every race passed the same correctness checks
against an FP32 reference.

Most of the gain is in causal attention: x1.10 at 2k tokens and x1.12 at 4k. Non-causal shapes gained 2 to 4%.
Of the four changes that survived, one came from the inner loop, where the agent tunes on its own, and three came
from the outer loop, which reads what other people published after b37 and brings it in. In product, the inner
loop gave x1.0173 and the outer loop gave x1.0293.

## How the loop works

The agent proposes a change to FA4's Python sources. FA4 is written in CuTe-DSL, so a change is a few edited
`.py` files, and the kernel is compiled inside the Modal container on its first call. The judge, which the agent
cannot edit, races the change against the current best version (the control):

1. Correctness first. Both versions run the eight scored shapes and 20 stress checks (unusual value
   distributions, odd lengths such as 77 and 4097, other batch and head counts, cross-attention with short and
   long keys). The candidate's error against FP32 must stay within 1.5 times the control's maximum error and
   1.25 times its mean error. Six checks also compare the log-sum-exp output.
2. Timing. Fresh processes in swapped order, two epochs, CUDA events, an L2 flush between calls, and the mean of
   the middle 60% of calls. This is the protocol the FA3 study used.
3. Score. The geometric mean over the eight shapes of control time divided by candidate time.

Before any change, three stock-against-stock races scored x1.0002, x0.9999 and x0.9996, so the judge's noise is
about 0.05% on the score and 0.1 to 1% on single small shapes.

A change becomes the new control only if three more independent races each score at least x1.003 and a race on
12 held-out shapes scores at least x0.995. The held-out shapes (other lengths, batch 4 to 8, other head counts,
peaky and mixed inputs, up to 32k tokens) are never shown to the loop while it tunes.

Phase 1 was the inner loop: the agent read FA4 and its profile and proposed changes. It ran until three rounds in
a row produced nothing promotable. Phase 2 was the outer loop: before each round, a scout read the FA4 commits
and pull requests after b37, arXiv, a few blogs and X, and wrote the ideas to `scout/IDEAS.jsonl`. Each attempt
in the ledger is tagged with its source URL. Phase 2 also stopped after three rounds without a promotion.

## The scored shapes, stock FA4 against the final kernel

Batch 1, 32 heads, head dimension 128, BF16. Times are means over the three final races.

| Shape | Stock FA4 (µs) | Final (µs) | Speed-up | Stock TFLOP/s | Final TFLOP/s |
|---|---|---|---|---|---|
| non-causal 1k | 23.5 | 23.1 | x1.018 | 731 | 744 |
| non-causal 2k | 64.5 | 62.7 | x1.030 | 1065 | 1097 |
| non-causal 4k | 224.2 | 215.8 | x1.039 | 1226 | 1274 |
| non-causal 8k | 739.7 | 713.9 | x1.036 | 1487 | 1540 |
| non-causal 16k | 2879.4 | 2776.7 | x1.037 | 1528 | 1584 |
| causal 2k | 42.6 | 38.6 | x1.102 | 807 | 890 |
| causal 4k | 128.9 | 115.5 | x1.116 | 1066 | 1190 |
| causal 16k | 1508.8 | 1452.9 | x1.039 | 1458 | 1514 |

Held-out shapes ranged from x1.019 (non-causal 1k, batch 8, 12 heads) to x1.138 (causal 4k with mixed inputs).
On the fresh set, causal 1k with batch 8 gained the most (x1.244) and non-causal 1.5k with batch 4 the least
(x1.030). All per-shape numbers are in `ledger/coord_only/finals.jsonl`.

## The four steps

**c01, knob, inner loop (x1.0173).** On a B200 the tensor cores outrun the unit that computes exponentials, so FA4
computes a fixed share of the softmax exponentials with a polynomial on the ordinary FMA units instead. Stock FA4
starts this software path at the second block of 32 scores in each row. Starting at the first block, and using it
on one pair in 12 rather than one in 10, made non-causal shapes of 2k and longer 3.4 to 3.9% faster. The profile
had shown the exponential unit at 64.5% busy while the tensor pipe was active only 78.6% of the time.

```
-    (True, False, 128, False): {"ex2_emu_freq": 10, "ex2_emu_start_frg": 1, ...
+    (True, False, 128, False): {"ex2_emu_freq": 12, "ex2_emu_start_frg": 0, ...
```

**c02, port of FA4 PR #3062, outer loop (x1.0211).** Upstream merged this on 2 November, after b37. In causal
attention a tile near the end of the sequence does much more work than one near the start. b37 launches one CTA
per tile and lets the hardware run them in waves. The port moves causal attention onto Cluster Launch Control,
where each CTA asks the hardware for its next tile. It keeps FA4's longest-first, L2-friendly tile order, and the
load warp claims the next tile only after it has issued the loads for the current one. Causal 2k went from
x1.00 to x1.09. The late claim matters most: an ablation without it scored x0.9651, with causal 2k at x0.79.
Turning on b37's own CLC path (an environment flag) had scored x0.9291 in phase 1. Upstream's extra "global LPT"
rule lost at causal 2k here, so it was left out.

**c03, three upstream ports together, outer loop (x1.0043).**
- PR #3017 (merged 8 November): in causal attention, the correction warps free a softmax stage's statistics
  slot as soon as they have read its scale.
- Optimization 3 of open PR #2909: the non-causal persistent kernel skips draining the output buffer after a
  CTA's last tile, since nobody will reuse it.
- Open PR #3216: the warps that share warpgroup 3 (MMA, epilogue, load, scheduler) lower their register budget
  with one instruction per warpgroup, as PTX requires, instead of one per role.

Alone, PR #3017 and then #3017 with #2909 each fell just short of the promotion bar. With #3216 added, the three
confirmation races scored x1.0041, x1.0038 and x1.0049.

**c04, knob prompted by FLAMIA (arXiv 2611.03344), outer loop (x1.0037).** FLAMIA, a November paper that builds
on FA4, tunes the share of software exponentials for each kernel path and groups heads for L2 locality. Once
causal attention ran on CLC, the stock settings for the causal kernel were no longer the best. Using the software
path on one pair in 14 instead of one in 16, and sizing the head groups for 100 MB of L2 instead of 50 MB, gained
1 to 2% on causal shapes. The neighbours of 14 (8, 10, 12, 13, 15, 20) were all worse or flat.

Each step's diff excerpt and its confirmation scores are in `control/HISTORY.jsonl` and in the demo series.

## What did not work

Phase 1, 38 attempts, one promotion:
- Register splits between the softmax and correction warps: within ±0.1% or worse.
- Letting the software exponential reach the last 32-score block: x0.9974.
- Causal on the 2-CTA instructions FA4 uses for non-causal: x0.96 on a smoke race.
- Splitting P earlier for the P@V multiply (64, 32 or 0 columns instead of 96): x0.98 to x0.94.
- FA4's S0/S1 softmax barrier: one version failed a stress check with an IndexError at length 77; the fixed
  version scored x0.98.
- Half-precision paired hardware exponentials (`ex2.approx.f16x2`): slower, and they failed the log-sum-exp checks.
- A lazier rescale threshold (10 or 12 instead of 8): x0.999.
- L2 head groups for the old causal scheduler: up to +1.2% on causal 4k, but under +0.2% overall.

Phase 2, 38 attempts, three promotions:
- PR #3016 (192 softmax registers for non-causal): x0.977. Upstream tuned it for stock settings, and with c01's
  heavier use of the software exponential the softmax warps need the stock split.
- Optimization 4 of PR #2909 (pairing long and short causal tiles on a static grid): x0.9885, with causal 2k at
  x0.907. Upstream measured it with FP16 on a B300.
- PR #3017's early release in the non-causal kernel as well: x0.9878.
- Causal software exponential retuned alone (every 14th pair): x1.0065 in its race. The confirmation races scored
  x1.0059, x1.0025 and x1.0049, so one fell below x1.003. The same change passed later together with the L2 setting.
- Non-causal on CLC when there are more than two tiles per cluster (FLAMIA's CLC choice with #2909's guard): very
  consistent, but too small. The three confirmations scored x1.0028, x1.0027 and x1.0026, with held-out at x1.0078.
  It is the clearest near miss and would be the first thing to try next.

Sources the scout read that gave nothing usable: FP8 and MXFP8 kernels (#3019 to #3022, MpFA), which change
the precision; GB300-only tuning (#2738); varlen scheduling (#3086); refactors (#3056, #2733, #2976); blog posts
by Tri Dao, Together AI, PyTorch and NVIDIA, none newer than the FA4 paper on this topic; and X, where web search
found no post ids about FA4 forward changes in October to December. The arXiv export API returned HTTP 429
(rate limit) on every try, so arXiv was searched through the web instead. That search found FLAMIA.

## Where the remaining time goes

Profiles of the final kernel on the B200, taken with Nsight Compute inside the container:

- Non-causal 4k: the tensor pipe is busy 82.6% of the active cycles but only 68.9% of the elapsed time.
  The gap is the last wave. 256 two-CTA tiles over 74 CTA pairs is 3.46 waves, so in the fourth wave about half
  the SMs sit idle. Non-causal 2k has the same problem at 1.73 waves.
- Causal 4k: 74.8% of active cycles and 69.0% of elapsed time, up from 67% active for stock FA4.

Closing the non-causal tail needs finer work items only in the last wave, for example splitting those tiles
along the keys and combining the partial results. That is a larger kernel change than anything tried here, and
the loop did not attempt it.

## Cost

121 judge calls (12 to 99 s each, mean 74 s), a few profiles and the final race. The billing report for the
`fa4-rsi` app showed $28.96 for 10 December. The ledger's own estimate was $32.60: $13.09 for phase 1 and $19.51
for phase 2, which includes the final race. The cap was $220. Everything ran between 17:45 and 19:20 IST on
10 December.

## Failures and caveats

- Two of my own ports first crashed (an `AttributeError` for `q_dtype`, because the PR #3017 port read the input
  type before the kernel knew it). The judge caught both before timing. The fixed ports were raced again and
  are counted separately.
- The final race's second held-out and second fresh held-out runs were written to the same file name as the
  first, so `ledger/evals/` keeps only one of each pair. Both scores of each pair are in
  `ledger/coord_only/finals.jsonl`.
- At 18:37 the Mac showed 5.7 GB of swap in use, over the 4 GB guide, with 36% of memory free. It was old swap, not
  current pressure, and all local work was light Modal client calls, so the loop went on. Builds and GPU work
  never ran locally.
- All numbers are for one B200, batch 1 to 8, head dimension 128, BF16. They say nothing about FP8, other head
  dimensions, the backward pass, or a B300.

## Files

- `ledger/evals.jsonl`: every race. `ledger/spend.tsv`: every Modal call with its estimated cost.
- `control/HISTORY.jsonl`: the promotions with labels and diff excerpts. `control/c04_causal_knobs/cute`: the
  final kernel sources.
- `scout/IDEAS.jsonl`: the outer loop's sources and what came of each.
- `tools/patch_clc.py`, `tools/patch_drain.py`, `tools/patch_wg.py`: the ports, as scripts against b37.
- `ARCHITECTURE.md`: how the laptop, Modal and Nsight Compute fit together, with measured timings.
- `../l24-rebuild/research/demo_series/fa4.json`: the steps and all 100 attempts for the lecture animation.

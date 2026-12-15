# AI Written Kernels

This folder holds the raw material behind chapter 15 of the course book ("Kernels written by AI") and lecture 24: five GPU kernel hill climbs run by an AI agent, each with an **inner loop** (the model proposes changes from its own knowledge) and an **outer loop** (a scout brings in ideas from the world: pull requests, papers, releases, compilers, and the published winners of a finished contest). Everything here is the labs' own working material: the kernels at every kept step, the ledgers of every race, the scout cards, and the frozen judges that decided what survived.

## The two loops

The inner loop is a hill climb with a frozen judge: propose a change, build it, check correctness token for token, race it against the current control in paired X Y Y X order with fresh processes, and keep it only if it clears the promotion floor on repeated races plus a held-out shape. The model proposes from what it already knows.

The inner loop stalls on every target. The model runs out of ideas the judge will accept. The outer loop starts from that exact stalled kernel and asks one question: what can the world still buy? Its sources are not only ideas in prose. A newer compiler is raced candidate-side with the judge untouched. A library's own newest release is raced wholesale. A finished contest's published winners are read as source code and ported change by change, with paired-container attribution when the judge's noise is larger than the effect.

Both loops answer to the same frozen judge. Gains compound multiplicatively, so a ×1.017 inner climb followed by a ×1.037 outer round is ×1.056 end to end.

## The five experiments

| # | Target | Hardware | Inner loop (banked first) | Outer round, from the stalled kernel | End state |
|---|--------|----------|---------------------------|--------------------------------------|-----------|
| [01](01-flashattention3-h100/) | FlashAttention-3 forward | H100 | ×1.0288 over stock (7 kept steps, c00 to c06) | +0 twice, and the reason measured: the new ptxas pays stock +0.35% and ours −0.18%; every knob re-swept keeps its value | plateau proven structural: it is the kernel-compiler pair |
| [02](02-flashattention4-b200/) | FlashAttention-4 forward | B200 | ×1.0173 (one emulation knob) | ×1.0370 from four ports and retunes (upstream PRs, one paper); upstream's own newest beta raced wholesale and lost ×0.9937 | ×1.0562 vs stock; held-out ×1.0648; causal 4k ×1.117 |
| [03](03-okc-router-contest-h200/) | Muse Spark projection kernels (contest) | H200 | ×1.4801 vs SGLang in five rounds (r00 naive to r19) | contest ended and the top-100 was published as source; first port kept at ×1.4903 | winner's remaining ×1.7275 is now a readable port list, not a mystery |
| [04](04-megakernel-h100/) | Our decode megakernel (built in ch14) | H100 | the chapter 14 build; idea list spent 1 Dec | ×1.098 from one barrier trick in a published write-up, reproduced in four sessions for $6 | 505.3 µs per token, 1,979 tok/s, ×1.387 vs same-session MegaBake |
| [05](05-mac-metal-m1/) | Our Metal decode engine | MacBook M1 | the k00 to k03 kernel ladder and the engine around it; stalled at 154.6 tok/s | ×1.144 engine-wide: speculative lookahead (×1.124), then a fused Q K V dispatch (×1.0177, promoted 3 of 3 overnight) | ≈177 tok/s on the 10 Dec scale, 79% of the bandwidth ceiling |

Across the five targets the outer round gathered 104 cards from the world. The judges kept 8. The rented GPU time for all outer rounds together came to about 35 dollars. The two losses with mechanisms (FlashAttention-3's compiler proof, the megakernel's structurally inert PDL) are results too: the loop can now say why a card died, not only that it died.

## How each experiment folder is laid out

The folders share one shape, with small variations noted in their own READMEs:

- `lineage/` or `kernels/` — the kernel at every kept step. Diff two neighbours to see exactly what one kept change was.
- `inner-loop/` — the ledgers of the climb: every candidate raced, every ratio, every promotion or rejection.
- `outer-loop/` — the scout's cards (`IDEAS.jsonl`), the outer ledgers, and the outer reports.
- `harness/` — the frozen judge and the lab tooling. The judge is the part that never changes mid-climb.
- `docs/` — the lab's own briefs, status files, and reports, as written while the work ran.
- `data/` — the distilled step series that drive the lecture 24 demos and the chapter 15 figures.

Ledger entries are JSON lines. Each kept step records its measured ratio per race, its held-out confirmation, the loop that produced it (`inner` or `outer`), and for outer steps the source it was ported from, down to the pull request number or arXiv id.

## What is not here

The labs' full working trees also hold upstream checkouts, profiler captures, model weights, and hundreds of losing candidate builds. Those are omitted for size. Every omission is reproducible from what is here: the harness scripts rebuild candidates from the lineage, and the ledgers record every losing race with its numbers.

## Sources and licenses

- Folders 01 and 02 contain modified files from [Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention) (BSD-3-Clause; the license is included in each `lineage/` folder). The outer-loop ports there credit the exact upstream pull requests in `lineage/HISTORY.jsonl`.
- Folder 02's retunes follow FLAMIA ([arXiv 2611.03344](https://arxiv.org/abs/2611.03344)).
- Folder 03 ports code from the contest organisers' published top-100 submissions ([paradigmxyz/muse-spark-open-kernel-challenge](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/tree/kernels), Apache-2.0).
- Folder 04's kept barrier change reproduces a published [LMSYS write-up](https://lmsys.org/blog/2026-11-05-muse-spark-open-ultrafast/); the kernel code is ours.
- Folder 05's losing candidate ports derive from llama.cpp and MLX (both MIT) and are kept as evidence of races that lost.

The full story, with figures, is chapter 15 of the course book; the method is chapters 13 to 15.

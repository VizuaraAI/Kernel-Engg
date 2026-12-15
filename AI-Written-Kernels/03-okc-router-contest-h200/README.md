# 03 · Muse Spark projection kernels (open kernel challenge), H200

A public contest: replace SGLang's projection and router kernels for the Muse Spark model on an H200, scored as a geometric-mean speedup over the SGLang baseline across 25 shape-and-load cells. The inner loop climbed from a naive starter to ×1.4801 across five rounds and stalled; our entry had not moved since 5 November. Then the contest ended, the organisers published the top-100 submissions as source ([paradigmxyz/muse-spark-open-kernel-challenge](https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/tree/kernels), Apache-2.0), and the outer loop got something better than an idea: the winners' actual code.

The first port kept was the winner's 24-bit router pack (BF16 high half plus 8 extra mantissa bits), worth −0.26 µs on the router shapes. The effect is smaller than the judge's noise on single races, so it was attributed with paired null-versus-adopted containers and kept in 4 of 4 pairs: ×1.4903 from ×1.4801. Small, but the real prize is legibility. The final leaderboard number one, sodabeta7 at ×1.7275, is no longer a mystery score. It is a readable port list, and the winner's main remaining door (12-bit weight units unpacked by two dedicated correction warps) is named, read, and queued in the ledger.

## The kept lineage

`kernels/lineage/` holds the entry at every kept step, r00 to r23, each a self-contained contest submission file:

- `r00_starter.py` to `r10_cluster.py` — round 1: naive, coalesced, split-K, column layout, vectorised 16-byte loads, tensor cores, one-kernel fusion, block tuning, cluster launch.
- `r11_router.py` to `r19f_1aaab07ea889_round5.py` — rounds 2 to 5: the router family, per-shape dispatch, and the merged family entries. The `build_r*.py` files are the generators that assemble an entry from parts.
- `r20_outer1.py` to `r23_outer3.py` — the outer round: ports from the published winners, including the kept `r21_router_port.py`.
- `r18df_round4.py` — the round-4 entry as submitted to the board.

`kernels/lab/` keeps each family's notes and one representative kernel (compress, gemm, measure, router, skinny, tile); `kernels/experiments/` the early standalone experiments.

## How the climb was organised

This target ran as a multi-agent lab: family workers owned shape groups (compress owned decode, skinny the 16-to-32 token loads, gemm the 128-token loads, router the router shapes), a measure worker owned the floor model (what a bare read of the bytes would cost at the clock the H200 holds under load), and a coordinator merged family wins into numbered entries. `inner-loop/SCOREBOARD.md` is the per-shape state of that work: measured time per cell against the floor and the target, so every family always knew where the remaining money was. The notebooks in `inner-loop/notebook/` are the families' own lab notes.

## Folder map

- `problem/` — `TASK.md`, the contest brief as the agents received it; `baseline.py`, `benchmarks.json`.
- `kernels/` — the lineage (see above).
- `inner-loop/` — `SCOREBOARD.md`, `scoreboard.json`, the round briefs, `eval_history.tsv`, and the family notebooks.
- `outer-loop/` — `outer_ledger.jsonl` (35 rows: every port raced, with per-load numbers and the paired-container attribution) and `IDEAS.jsonl` (the scout cards, with sources).
- `harness/` — `judge.py`, `judge2.py`, `board.py`, `okc_cmp.py` and the rest of the lab's judging tools.
- `docs/` — the lab READMEs and the round hand-off notes.
- `data/` — `okc.json` and `okc_outer_dec14.json`, the distilled series behind the lecture demo.

Ported code in `r20` to `r23` derives from the contest's published submissions (Apache-2.0); each port's source entry is named in `outer_ledger.jsonl`.

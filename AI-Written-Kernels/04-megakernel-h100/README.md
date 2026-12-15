# 04 · Our decode megakernel, H100

This is the megakernel built from scratch in chapter 14: the whole decode step of a small transformer as one persistent kernel, instructions interpreted from a plan, every synchronisation a grid barrier. The inner loop's idea list was spent by 1 December and the kernel sat untouched. The outer round on 14 December gathered 12 cards, raced 7, and kept 1, for $6 of GPU time.

The kept card came from a published [LMSYS write-up](https://lmsys.org/blog/2026-11-05-muse-spark-open-ultrafast/): replace the two `__threadfence` calls in the grid barrier with release and acquire semantics on the barrier counter. The megakernel crosses about 150 grid barriers per token, so a per-barrier saving multiplies. Reproduced in four separate sessions (ratios 0.9125, 0.9098, 0.9031, 0.9170 of the control's time), median gain ×1.098: 554.6 µs per token became 505.3 µs, 1,979 tokens per second, ×1.387 against the same-session MegaBake baseline.

The losses carried mechanisms too. Programmatic Dependent Launch died structurally: at full occupancy there is nothing for the next kernel to overlap into. The new compiler card lost after the barrier card had landed; a loop that had not kept the barrier card first would have promoted the compiler card and mis-attributed the gain. Order of adoption matters, and the ledger shows it.

## Folder map

- `src/` — `tinymega.cu` (the chapter's teaching ladder kernel), `ladder.py`, and `byo/` with the real thing: `byo_kernel.cu`, the `byo.py` driver, `race.py` and `pick.py` (the paired-race judge), and `cands/` including `outer.cu`, the kept release/acquire barrier candidate.
- `inner-loop/` — `notes.json` and `launchlogs/`, the race and final logs per model target from the chapter 14 build.
- `outer-loop/` — `OUTER_STATUS.md`, `ledger_outer.jsonl` (every outer race with its numbers), and `scout_IDEAS.jsonl` (the 12 cards: LMSYS, HazyResearch's megakernel write-ups, PDL, nanosleep polling, the new toolchain, and the rest, each with source and verdict).
- `results/` — stdout of the ladder and smoke runs, plus `vol/` with the per-session race outputs, including `outer_r1` to `outer_r5`, the four-session reproduction of the barrier card.
- `data/` — `megakernel.json` and `mega_outer_dec14.json`, the distilled series behind the lecture demo.

The barrier change itself is ours; the write-up supplied the mechanism. Diff `src/byo/cands/outer.cu` against `src/byo/byo_kernel.cu` to see it.

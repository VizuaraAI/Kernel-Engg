# 05 · Our Metal decode engine, MacBook M1

The only target that runs on the machine the course was written on: a from-scratch Metal decode engine for a small transformer, judged by token-exact output (256 of 256 tokens must match the reference) and paired races on the laptop itself. The inner loop climbed the matmul kernel ladder (`kernels/k00_plain.metal` to `k03_unroll_k.metal`, with the losing candidates in `cands/`) and rebuilt the engine around it, reaching 154.6 tokens per second on the 10 December scale. Then three strikes in a row and a stall.

The outer round kept two cards, both in places the kernel judge could not look:

- **Speculative lookahead** (×1.124): the engine drafts ahead and verifies, an engine-level card no kernel race would ever have surfaced.
- **Fused Q K V dispatch** (×1.0177): one dispatch computes Q, K and V instead of three. This had been a near-miss on 10 December; a published measurement said to retry it, and overnight on 14 December the judge promoted it 3 of 3 sandwiches at load average 1.9. The ratio is the claim, because the laptop's absolute speed drifts between sessions; the in-session controls sat at 168 to 170 tokens per second.

Outer total ×1.144 engine-wide: about 177 tokens per second on the 10 December scale, 79% of the measured bandwidth ceiling. The honest losses are here too: the three-day-old llama.cpp fusion cards (`cands/o1_llama_ksplit_32B.metal` and friends, ported from llama.cpp and MLX, both MIT) raced and lost on this engine's shapes.

## Folder map

- `src/` — `engine.m` and `engine.metal`, the engine itself, with the two earlier backups kept for diffing.
- `kernels/` — the kept matmul ladder k00 to k03, plus `CURRENT_NAME` and `ENGINE_FLAGS`, the frozen pointers the judge builds from.
- `cands/` — every candidate kernel raced, kept or not, including the outer-loop ports o1 to o3 and the `explore/` probes.
- `inner-loop/` — `attempts.jsonl` (every race), `noise.jsonl` (the A/A noise floor measured before any climb), `explore.jsonl`, `sessions.jsonl`.
- `outer-loop/` — `IDEAS.jsonl` and `scout.py` (19 cards gathered, 9 raced, 2 kept), and `o2_run.log`, the raw overnight run.
- `harness/` — `judge.py` and `harness.m`, with `FROZEN.sha256` pinning the judge that every number in the ledgers came from, and `CHANGES.md` recording the one audited change in its history.
- `bench/` — `staircase.json` and `staircase_dec10.json` (the 10 December ladder that defines the scale), `bw.json` (the bandwidth ceiling), `llamacpp.json`, `refs.json`, `final_kernel_table.jsonl`.
- `docs/` — `ARCHITECTURE.md`, `REPORT.md`, `STATUS.md`, `llama_runs.txt`.
- `data/` — `mac.json` and `mac_outer_dec14.json`, the distilled series behind the lecture demo.

No rented GPU time: this experiment's entire bill was the laptop staying awake overnight.

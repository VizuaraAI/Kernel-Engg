# Outer loop, round one — 14 Dec 2026 (campaign complete, five H100 sessions)

The inner climb (29 Nov – 1 Dec) ended at **554.6 µs/token** (SmolLM-135M, one `k_decode` launch per token,
H100, `OPT=15 UNROLL=2 DOT=1 G=132 T=1024`). This outer round raced ideas from the published world through
the lab's own frozen method. The judge and the stopwatch were not touched — `race.py` imports
`byo.build / reference / judge / timeit` unchanged and only interleaves them (blocks `X Y Y X Y X X Y`,
median of 4 blocks per arm, `pipelined_call_us` as always). Every candidate passed the token-exact judge
(53/53 positions, short and wide attention paths) **before** any timing and was judged again after; all 31
races over five sessions (tags `outer_r1` … `outer_r5`) rejudged clean.

## Method facts measured first

- **A/A noise**: control-vs-control interleaved, same session: 0.16%, 0.42%, 0.63%, 0.47% across sessions.
  The promotion bar (≥1% in ≥3 blocks) clears the worst of them.
- **Sessions move**: the same control binary that timed 554.6 µs on 29 Nov timed 601–611 µs across today's
  five H100s; MegaBake moved 760.7–813.1 µs. Only in-session interleaved ratios are quoted.
- The old complete-vs-pipelined gap (~50 µs) reproduces in A/A and is **not** launch overhead (see PDL).

## The one kept step

**Release/acquire grid barrier** (sourced from the LMSYS Muse Spark megakernel post, 11 Nov 2026, and the
CUDA/PTX memory model): the barrier's arrival becomes `cuda::atomic_ref::fetch_add(memory_order_release)`
and the poll `load(memory_order_acquire)`, deleting the two full `__threadfence()`s that bracketed the old
spin — same ordering guarantee at device scope, 150 barriers per token.

Endgame (ctrl vs champion, interleaved, fresh per session): **0.9125, 0.9098, 0.9031, 0.9170** —
median **0.9112 → outer ×1.098**. On the inner climb's scale: 554.6 → **505.3 µs/token ≈ 1,979 tok/s**.
Champion kernel = `cands/relacq.cu` with `-DCFG_RELACQ=1` (plus the inner flags).

## Everything else lost, and the ledger says why (ledger_outer.jsonl, 31 rows: candidates, A/A and consistency)

| idea (source) | best ratio vs champion | verdict |
|---|---|---|
| PDL wait-at-top / +prologue+early trigger (NVIDIA docs; Together AI 16 Nov 2026; LMSYS) | 1.0004 / 1.0028 vs ctrl | structurally inert: one 1024-thread block per SM fills the register file, the next launch has nowhere to land early |
| L2 weight prefetch, 3 variants (Hazy 27 May 2025; LMSYS) | 0.9931 vs ctrl (under bar); 1.007–1.027 on champion | the relacq step removed the latency it was hiding |
| nvcc 13.2.86 rebuild, champion source (CUDA 13.1/13.2 notes) | 1.0045 | **real on stock** (0.9877 vs old-barrier control, −1.23%) but fully overlapped by relacq — the compiler card was eaten by our kept step |
| Cluster-pair attention over DSMEM (LMSYS; Hazy attention+reduction) | 1.0534 | correct (53/53 both paths) but 60 cluster syncs/launch outprice the halved walk at ≤213 saved tokens |
| Wide attention from position 0 (Hazy partitioning) | 1.0167 | gather pass costs more than 123 idle blocks save at short contexts |
| `__nanosleep(32)` poll backoff (CUDA; LMSYS polling costs) | 1.0169 | wake-latency tax × 150 barriers |
| OPT=31 re-tune at champion (lab-native, final2.sh-style) | 1.0100 | OPT=15 survives the structural change |

Scouted, not raced (scout_IDEAS.jsonl, 12 cards total): Hazy fine-grained MLP chunk counters and
cluster/DSMEM split-K matvec (structural, queued for a calmer session); MegaBake-upstream re-time (9 commits
past our pin, to d3323fd of 7 Dec). Rejected as method-breaking: megakernel-zoo's persistent multi-token
kernel (voids one-launch-per-token). Unverifiable, skipped: "VibeSys", any concrete Nov–Dec 2026 tweet.

## Final numbers for the lecture (final endgame session = outer_r5; ranges across four endgame sessions)

| | pipelined µs | ratio |
|---|---|---|
| inner-loop control (554.6-µs binary) | 601.1 | 1.000 |
| **champion (+ relacq barrier)** | **551.2** | **0.9170 (sessions: 0.9031–0.9170, median 0.9112)** |
| MegaBake @ 85a196b, its own benchmark | 764.2 | champion **×1.387** (sessions: ×1.373–×1.475) |
| torch.compile + CUDA graphs (inductor), r2 session | 1305.9 | champion ×2.354 |

- Stack: inner ×1.18 (654 → 554.6) · **outer ×1.098** (→ 505.3 equiv., 1,979 tok/s) · ×1.39 vs MegaBake ·
  ×2.35 vs torch.compile+graphs. Bandwidth floor ≈ 81 µs → ~6.2× headroom remains.
- **Target**: the round aimed for ≥×1.25 and landed **×1.098 — target NOT reached; said plainly.** One real,
  reproduced, compounding step was kept; seven sourced ideas lost honestly, each with its mechanism named.

## Upkeep

- `cands/outer.cu` — master with all guarded switches (`CFG_PDL`, `CFG_PF` 1/2/3, `CFG_RELACQ`,
  `CFG_DSMEM`, `CFG_NSLEEP`); `pdl.cu`, `pf.cu`, `relacq.cu`, `pdl_pf.cu` (round-1 vintage) and `dsmem.cu`,
  `pf2.cu`, `nsleep.cu` (round-2 vintage) are the per-idea copies actually raced, with flags in
  `races_r{1..5}.json`. All flags off = byte-for-byte the inner champion.
- `race.py` — the interleave driver (byo.py untouched); per-arm `path_prepend` for toolchain arms,
  per-arm `wide_at`.
- Results on the volume and mirrored to `lab/results/vol/outer_r{1..5}/` (races.json, log.txt,
  megabake/report.json).

## Spend

5 detached H100 jobs ≈ 13+18+14+20+14 ≈ **79 H100-minutes ≈ $6** at Modal's ~$4.56/h list (exact figure
belongs to the monthly Modal billing report). Cap was $50.

## Queue for outer round two

1. Hazy fine-grained dependency counters (per-chunk MLP handoff; removes grid barriers outright) — the
   biggest remaining sync cost is ~140 µs/launch of wait-for-slowest.
2. Cluster/DSMEM split-K matvec for the row jobs (LMSYS) — structural.
3. Re-time MegaBake at upstream d3323fd as the moved baseline.
4. Keep the nvcc card on file: it is real on fence-heavy code; future structural steps may re-expose it.

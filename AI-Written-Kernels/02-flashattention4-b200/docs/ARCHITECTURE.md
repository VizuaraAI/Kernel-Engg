# fa4-rsi-lab: how the loop is wired

The laptop holds the ideas, the candidate source trees and the ledger. Every GPU second runs on one B200 in a
Modal container (app `fa4-rsi`, profile `rajatdandekar`). Nothing is compiled on the laptop. FA4 is CuTe-DSL
Python, so a "candidate" is a set of edited `.py` files, and compilation happens inside the container the first
time the kernel is called.

## The pieces

| Piece | File | What it does |
|---|---|---|
| Control | `control/c00_fa4/cute` ... `control/c04_causal_knobs/cute` | Stock FA4 4.0.0b37 `flash_attn/cute`, then each promoted version. `control/CURRENT.json` names the live one. |
| Candidate | `cands/<round>/<name>/cute` | A copy of the control with one change, made by `tools/mk.py` (exact text replacement) or a patch script in `tools/`. |
| Driver | `lab.py` | Packs a tree, calls the Modal functions, writes the ledger, applies the promotion rule. |
| Judge | `judge/fa4_app.py` (version f1) | Modal app: `judge`, `profile`, `sh`, `gsh`, `fetch_source`. Image `nvidia/cuda:13.0.0-devel-ubuntu24.04`, Python 3.12, torch 2.13.0, flash-attn-4[cu13]==4.0.0b37, nvidia-cutlass-dsl 4.8.1 (the Lecture 22 pins). |
| Worker | `judge/worker.py` | One fresh Python process per arm. Puts the arm's tree first on `sys.path`, checks that `flash_attn.cute` really comes from it, builds inputs, runs the FP32 reference and times calls. |
| Ledger | `ledger/evals.jsonl`, `ledger/spend.tsv`, `ledger/evals/*.json`, `ledger/profiles/*.json` | One row per race, one line per Modal call with its seconds and estimated dollars. Held-out results go to `ledger/coord_only/`. |
| Scout | `scout/IDEAS.jsonl` | Outer-loop ideas with source URL, date, claim, how it applies and what happened. |

## One race (`python3 lab.py sweep --pair cands/o6/k_emu14_l2100=...`)

1. `lab.py` reads the `.py` files under the candidate's `cute/` folder and hashes them into a 12-character key
   (for example `6afa09aae573`). It does the same for the control.
2. It spawns `judge` on Modal with both file sets. Several pairs in one sweep run as parallel containers.
3. In the container, `_pkg(key, files)` writes `/tmp/pk/<key>/flash_attn/cute/*.py` over a copy of the installed
   package. `flash_attn` is a namespace package, so putting `/tmp/pk/<key>` first on `sys.path` is enough; the
   worker asserts the import origin.
4. `_jit_restore(key)` unpacks `/vol/jit/<key>.tgz` (FA4's own persistent CuTe-DSL cache, enabled with
   `FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED=1` and `FLASH_ATTENTION_CUTE_DSL_CACHE_DIR`). A new candidate compiles
   on its first call: 6 to 14 s measured today. The cache is saved back per key, so a second race of the same
   tree pays nothing.
5. Correctness first. Each arm runs every scored cell plus 20 stress checks (peaky, flat, big-V, shifted,
   mixed and duplicated inputs; odd lengths 77, 200, 1000, 1100, 1500, 4097; batch 3 and 4; cross-attention with
   short and long K; LSE checked on six of them). Each output is compared with an FP32 reference: the candidate
   passes if its max error is at most 1.5 times the control's (or a floor) and its mean error at most 1.25 times.
6. Timing, the FA3 j6 protocol. Two epochs, each with fresh worker processes started in swapped order. Blocks
   run in X Y Y X order, a 256 MB L2 flush and a 4M-cycle spin separate calls, CUDA events time each call, and
   the per-block mean keeps the middle 60% of calls.
7. The score is the geometric mean over the eight scored cells of control time / candidate time.
8. `lab.py` writes the row to `ledger/evals.jsonl` and the estimated cost to `ledger/spend.tsv`.

Measured: 121 judge calls today, 12 to 99 s of function time each (mean 74 s). A full race is about
$0.25 billed. Before any change, three stock-versus-stock A/A races gave x1.0002, x0.9999 and x0.9996.

## Promotion (`python3 lab.py confirm <tree> --promote cNN_name`)

Three more independent full races with new seeds, plus one race on the 12 held-out shapes the loop never
optimises against. Promote only if every race is at least x1.003 and held-out is at least x0.995. A promotion
copies the tree to `control/`, updates `CURRENT.json`, and appends a `control/HISTORY.jsonl` line with the
three scores, the held-out score, a label (knob / port of a named idea / new) and a short diff excerpt.

## The profile chain (`python3 lab.py profile control/c04_causal_knobs --cell nc4096`)

```
laptop                      Modal (one B200 container)                         back on the laptop
------                      --------------------------                         ------------------
lab.py profile  ──remote──▶ profile(spec)                                      ledger/profiles/<ts>_<key>_<cell>.json
 packs the tree               _pkg(): /tmp/pk/<key>/flash_attn/cute            ledger/profiles.jsonl (one line)
                              _jit_restore(): /vol/jit/<key>.tgz               short summary printed
                              subprocess: ncu ... python worker.py --profile
                              ncu --import ... --page raw --csv
                              ncu --import ... --page details
                              keeps the longest kernel's metrics  ──JSON──▶
```

The real command inside the container:

```
/usr/local/cuda/bin/ncu --profile-from-start off --clock-control none --cache-control all --set full \
    -f -o /tmp/prof_6afa09aae573 /usr/local/bin/python /opt/judge/worker.py /tmp/pk/6afa09aae573 --profile '{"cell": {...}, "seed": 1}'
/usr/local/cuda/bin/ncu --import /tmp/prof_6afa09aae573.ncu-rep --page raw --csv --print-units base
/usr/local/cuda/bin/ncu --import /tmp/prof_6afa09aae573.ncu-rep --page details --print-rule-details
```

The worker does three warm-up calls (which also compile the kernel if it is not cached), then wraps one call in
`cudaProfilerStart` / `cudaProfilerStop`, so ncu replays only that one launch.

Measured timings (from `ledger/profiles.jsonl`):

| Run | ncu subprocess | Modal function | Laptop wall |
|---|---|---|---|
| stock, c4096 (18:03) | 14.6 s | 15.8 s | not logged |
| stock, nc1024 (18:04) | 12.4 s | 13.5 s | not logged |
| c04, c4096 (19:03) | 14.2 s | 15.2 s | 23.0 s |
| c04, nc4096 (19:04) | 10.8 s | 11.7 s | 19.5 s |

Earlier profiles in the session took 20 to 49 s of laptop wall time; the extra over the function time is
container start. A profile costs a few cents.

## Costs and limits

- B200 with its CPU and memory: about $6.70 an hour. `lab.py` estimates each call as
  (function seconds + 60 s start-up) at that rate; the 60 s was calibrated against the billing report.
- `modal billing report --for today --json` (profile rajatdandekar), filtered to `fa4-rsi`: $28.96 at 19:18 IST
  on 10 Dec, against an estimate of $32.60 in `ledger/spend.tsv`.
- Caps in `lab.py`: $220 total, $120 for phase 1. `scaledown_window=2` on the GPU functions stops idle
  containers from billing between races.

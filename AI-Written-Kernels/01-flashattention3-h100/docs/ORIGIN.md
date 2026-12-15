# What comes from the Auto-research-agent repository, and what is ours

Repository: github.com/rohanarun/Auto-research-agent, commit bdd59df, read on 19 November 2026 as data. The four
policy files and the racing optimizer's README are copied unchanged into `policy/`, with their SHA-256 in
`policy/REPO_PINS.json`. None of the repository's code ran on this Mac.

## Taken from the repository

| The repository's | How it appears here |
|---|---|
| A frozen evaluator that the agents cannot edit and that replays every claim (ResearchMethodsPolicy, "Before running experiments") | `judge/` on Modal; agents reach it only through `lab.py eval` |
| Fork and flush: fresh-context parallel probes, selection by the evaluator, the leader carried forward, losing branches kept | Every round is a new cohort of agents with empty contexts, started from the current control; every evaluated tree is kept in `ledger/trees/` |
| RSI-top: a different view of the dashboard per branch, and a portfolio of materially different bottleneck, mechanism, expected-effect hypotheses with stated probabilities, written before testing | `swarm.py` assigns the views; `PORTFOLIO.json` is required by `BRIEF.md` |
| Shared context without a synthesis model: agents keep `RESEARCH_CHECKPOINT.md` and topic files, and the harness joins them verbatim for the next sessions (SharedAgentPolicy, SharedContextPolicy) | `evidence.py` builds `evidence/EVIDENCE.md` from the ledger and quotes the agents' checkpoints verbatim; no model rewrites them |
| The racing loop behind the "control file over time" chart: candidates race a shared control in paired blocks, and a control is replaced only by a confirmed improvement on fresh inputs, so the recorded gain never falls (benchmarks/ga/README) | `lab.py eval` (paired blocks, alternating order, fresh inputs per block) and `lab.py confirm` (three independent races and a held-out set before promotion; the total is the product of confirmed steps) |
| One coordinator owns promotion and publication; workers never promote (ResearchPolicy, "Official-judge projects") | Only the coordinator runs `confirm` |

## Replaced, and why

| The repository's | Here | Why |
|---|---|---|
| The macOS app and its owned runner (`ResearchMethods.py`) | The lead session starts the agents and runs each round | The app needs macOS 14; this Mac runs macOS 13 |
| Codex or Claude CLI processes as workers, in Daytona or Agent37 sandboxes | Claude subagents of the lead session, each in its own folder under `swarm/` | No API key is used; the house rule is no outside sandbox services |
| The repository's shared H200 queue (app.getsupers.com) | Not used and not contacted. One H100 per race on Modal | The study is about the H100, and compute stays in our own account |
| The genetic optimizer's engine (`benchmarks/ga/engine.py`), which proposes mutants of genes with no model | Its decision rules are followed, but candidates come from two sources kept apart: `knobs.py` (settings only, no model) and the agents (mechanisms) | The question of the study is exactly the difference between the two |
| The papers' selection algorithms behind RSI-top and fork and flush | Not claimed. This is the repository's time-budgeted adaptation, adapted once more | The repository's own policy says the same of itself |

## Ours

`judge/fa_app.py`, `judge/worker.py`, `lab.py`, `knobs.py`, `swarm.py`, `evidence.py`, `BRIEF.md`, the scored,
stress and held-out sets, the promotion thresholds, and the idea rubric (knob, port, new).

## FlashAttention-3

github.com/Dao-AILab/flash-attention at commit bb25ba3 (release 3.0.1, 12 October 2026), BSD 3-Clause. Built from
source on Modal with its own `setup.py`. Candidates are edits to its `hopper/` sources.

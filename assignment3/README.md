# Assignment 3: a kernel loop you can defend

This folder holds the GPU part of Assignment 3. The handout, `A3_A_Kernel_Loop_You_Can_Defend.pdf`, has the
problems. The programs here build FlashAttention-3 with your changes on Modal, race each build against the current
best one (the control) on an H100 that you rent from Modal, check every answer against attention computed in FP32,
and keep a ledger of everything you ran and what it cost.

The harness is the one we used for the FlashAttention-3 study in Lecture 24, with three changes for you: it runs on
your own Modal account, it stops at a spend cap you set, and it has a naive timer for Problem 6.

| File | What it does |
|---|---|
| `a3.py` | The only way to the GPU: `setup`, `newtree`, `eval`, `naive`, `aa`, `confirm`, `profile`, `final`, `status`. |
| `judge/a3_app.py`, `judge/worker.py` | The judge that runs on Modal. Frozen: read them, never edit them. |
| `limits.json` | Your spend cap, `cap_usd` (default 20 dollars). Optional caps on evals and profiles per agent. |
| `rule.template.json` | The shape of your promotion rule. Problem 7 asks you to write `rule.json` and commit it. |
| `my_numbers.py` | Your own numbers for Part A, from your email. Runs on your laptop. |
| `fool/make_fool.py` | Makes the two trees for Problem 6, with the places to edit marked. |
| `scout/IDEAS.jsonl` | The format of an idea card for Part D. |
| `AGENT.md` | A starter prompt for your coding agent, with the rules it must keep. |
| `requirements.txt` | The Modal client, for your laptop. |

## 1. Get the code and log in

```bash
cd Kernel-Engg
git pull
cd assignment3
pip install -r requirements.txt
```

If you have not used Modal on this computer, run `modal setup` once. Modal keeps your key in `~/.modal.toml`;
never paste it into code, a chat, your report or your video, and never let your agent read it. `a3.py` uses your
default Modal profile. To use another one, set `A3_MODAL_PROFILE=<name>` in front of the command.

Make this folder a git repository of its own if it is not one already (`git init`, then commit). Problem 7 uses
the commit history as evidence.

## 2. Set up once

```bash
python my_numbers.py you@example.com   # Part A, on your laptop
python a3.py setup
```

`setup` does three things. It fetches FlashAttention's `hopper/` folder at the pinned commit (`bb25ba3`, release
3.0.1) into `upstream/`, a shallow and sparse download of a few megabytes. It deploys the judge to your Modal
workspace as the app `a3-fa3`; the first time, Modal builds the image (CUDA 13.0, PyTorch and FlashAttention's
sources), which takes about ten minutes on Modal's CPUs. Then it makes the first control, `control/c00_fa3`, which
is FlashAttention-3 unchanged, and builds it (two to four minutes, CPU only).

## 3. The commands

```bash
python a3.py aa --n 10                                  # Problem 5: the control against itself, 10 races
python fool/make_fool.py first_call                     # Problem 6: a tree to turn into a fool
python a3.py naive fool/first_call --note "fool 1"      # Problem 6: the naive timer
python a3.py newtree cands/t1                           # a copy of the control to change
python a3.py eval cands/t1 --note "what and why" --mode smoke
python a3.py eval cands/t1 --note "what and why"        # add --cache fresh or --cache cold when it matters
python a3.py profile cands/t1 --cell nc4096             # Nsight Compute, one call
python a3.py confirm cands/t1 --note "..." --promote c01_name --type K   # your rule.json decides
python a3.py final                                      # the control against FlashAttention-3, at the end
python a3.py status                                     # the ledger and the spend so far
```

A full `eval` races the two builds on six scored cells (batch 1, 32 heads, non-causal at 1,024, 2,048, 4,096 and
8,192 tokens, causal at 2,048 and 4,096) and checks 20 untimed stress inputs. Every run adds a row to
`ledger/ledger.jsonl` and writes the full result to `ledger/runs/`. Every Modal call adds its estimated cost to
`ledger/spend.tsv`.

## What it costs

An H100 costs about $3.95 an hour on Modal, billed by the second. A build takes one to three minutes of a CPU
container, a few cents. A full race takes about half a minute to a minute of H100 time, about 6 to 12 cents; a
`confirm` with three races, the held-out race and two cache regimes is about 50 cents. Problems 5 and 6 together
cost about $2. Keep $15 for the climb in Part C. `a3.py` stops when its estimate reaches `cap_usd`; the estimate is
not your bill, so look at `modal billing report` from time to time.

## If something goes wrong

- **`no FlashAttention-3 sources`**: run `python a3.py setup`. It needs `git` 2.25 or newer.
- **`BUILD FAILED`**: the compiler's message is printed, and the full log is in the run file under `ledger/runs/`.
- **`INVALID: wrong answers on ...`**: the candidate gave a different answer from FlashAttention-3 on those inputs.
  The timing it printed means nothing.
- **A command hangs or you stop it with Ctrl+C**: check [modal.com/apps](https://modal.com/apps) and stop anything
  of `a3-fa3` that is still running.

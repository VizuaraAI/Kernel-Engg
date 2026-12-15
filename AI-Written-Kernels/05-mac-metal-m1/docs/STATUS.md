# mac-engine STATUS (resume here)

Demo 5 of 5 for the 14 Dec 2026 Kernel lecture: SmolLM-135M inference engine on the M1 GPU
plus an AI loop on the decode matvec kernel.

## State at Sun 14 Dec ~21:00 IST: outer-loop round 2 built and queued; judging gated on a quiet machine
- Scout round 2 (scout/IDEAS.jsonl I6-I8, N2-N3, E6-E8; every URL fetched and verified today):
  - I6/E6: llama.cpp Metal MUL_MAT_ADD fusion ("residual added in the few-row MMA store",
    ggml-metal-fusion.h, last change 8 Dec) -> ported as matvec_add for the o and down
    projections (-60 dispatches/token).
  - I7/E7: llama.cpp OpenCL fused gate/up GLU on the decode GEMV path ("byte-identical to the
    per-op path"; commit 5e2a182 of 13 Dec, 3 days AFTER our pinned 7de1119 - raced) -> ported
    as matvec_glu: gate+up+silu_mul in ONE dispatch (-60/token).
  - E8: E4's qkv half (one 960-row matvec, metalSPARSE arXiv 2611.14545) retried alone.
  - I8: MLX gemv_wide (29 Nov) verified NOT applicable by its own gates (M3+, M>1; we are M1,
    batch 1). N2: MTLResidencySet needs macOS >= 15 (llama.cpp guards it); this Mac is 13.0.
    N3: no verifiable Nov-Dec 2026 X-sourced idea found (mirrors rate-limited); recorded.
- Code: src/engine.m + src/engine.metal extended with matvec_add / matvec_glu (k03's EXACT
  rowdot copied, bit-identical outputs) behind --fuse-add / --fuse-glu / --fuse-qkv flags;
  optional kernels/ENGINE_FLAGS file holds the promoted default config (like CURRENT_NAME).
  Backups: src/engine_v2_backup.m, src/engine_v2_backup.metal, bench/staircase_dec10.json.
  Built as bench/engine_next; 256/256 tokens exact with EVERY flag combination,
  max |logit diff| 7.39e-5 (same as 10 Dec). ./engine (default build) untouched until judging.
- Incidents, both recovered: (1) a ~3.5 h network/DNS outage killed the session mid-scout
  (17:10-20:27 IST); (2) model/model.safetensors and weights_f16.cache had been DELETED from
  disk this morning (14 Dec 08:20, disk-space cleanup by other work) - re-downloaded 538 MB
  from huggingface.co, verified by reproducing all 256 reference tokens at the same 7.39e-5.
- Judging: the machine ran other heavy work all evening (loadavg 5-9, swap 9-11 GB); the frozen
  tooling waits for swap < 5.5 GB and this round also waits for loadavg < 4 before any timing
  block, so NO sandwich had run by the 21:00 box - no performance claims are made yet
  (informal, non-judged sizing under load showed the three fusions well worth judging).
  tools/o2_run.py (nohup, ledger/o2_run.log, session notes in ledger/sessions.jsonl) waits for
  a quiet machine, then judges E7 -> E6 -> E8 with the UNMODIFIED tools/e2e_ab.py 3-sandwich
  rule (256/256 exact required), chains promotions, re-runs the full staircase interleaved in
  one session (tools/staircase.py now reads bench/staircase_configs.json), writes
  kernels/ENGINE_FLAGS, rebuilds ./engine, appends judged results here, and regenerates
  l24-rebuild/research/demo_series/mac_outer_dec14.json (already written, honestly pending;
  tools/make_o2_json.py derives it from ledger+staircase only). Deadline 05:00, lecture 07:00.
- NOTE for future kernel rounds: if fusion flags are promoted into ENGINE_FLAGS, the judged
  matvec runs on fewer engine paths (qkv/head); revisit before resuming the kernel loop.

## State at Thu 10 Dec 19:40 IST: done, both phases stopped on the three-strike rule
- Engine: 256/256 reference tokens exact with every kernel, max |logit diff| 7.4e-5.
  Default is now k03 + one-token lookahead; ./engine rebuilt from src/engine.m.
- Final staircase (bench/staircase.json, one session, interleaved, median of 3):
  v0 32.6 -> k01 121.4 -> k02 143.2 -> k03 154.6 -> + lookahead 173.7 tokens/s (5.32x).
  Matvec kernel geomean 5.91x over v0 (4.75 x 1.20 x 1.03).
- Phase 1 (inner): 9 attempts, 3 promoted (k01, k02, k03); stopped after c06, c07, c08.
- Phase 2 (outer): o1 llama.cpp layout (tie, 2/3), o2 K-split (0/3), o3 MLX shape (0/3);
  engine E1 lookahead promoted (3/3, +17% in its A/B), E4 fusion 2/3 (not promoted),
  E3 concurrent encoder 0/3.
- Baselines (bench/refs.json): PyTorch CPU 27.9, llama.cpp 7de1119 Metal F16 tg64 132.2
  (ours 165.6 in the same session), bandwidth limit 223.2 tokens/s from 60.03 GB/s copy.
- mac.json written: l24-rebuild/research/demo_series/mac.json (4 steps, 15 attempts).
- REPORT.md: the harness refused to let the build agent write it; the text was handed to the
  parent session to save.
- llama.cpp clone, build and GGUF deleted from scratch. No Python of ours left running.

## Overnight judged results (written by tools/o2_run.py, Mon 14 Dec 21:04 IST)
- o2-E7: not promoted
- o2-E6: not promoted
- o2-E8: promoted
- Promoted default flags: --fuse-qkv (kernels/ENGINE_FLAGS); ./engine rebuilt, 256/256 exact: True.
- Judged by the unmodified sandwich rule; losses recorded in the ledger. Final staircase in bench/staircase.json; deliverable JSON regenerated.

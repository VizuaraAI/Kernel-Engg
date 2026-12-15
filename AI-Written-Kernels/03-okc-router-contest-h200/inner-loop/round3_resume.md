# Round 3, resumed (coordinator, 28 Oct 2026 17:00)

Read this right after `lab/round3_brief.md`. It adds to that brief and changes nothing else.

The lab stopped twice in round 3: the account's usage limit at about 14:12 (resumed 16:22), then Raj's pause at 16:25.
The coordinator is now a new session, so the old researchers can no longer be messaged. Each of you is a fresh agent
picking up your predecessor's round-3 work where it stopped.

- Your predecessor's round-3 transcript, condensed: `lab/handoff/<you>_r3_transcript.md` (its messages in full, its
  commands and their output cut short; rebuilt by `harness/condense_transcript.py`). Read at least its last third, then
  the files and results it names. Runs that landed after it stopped are in `results/` (`ls -lt results | head -40`):
  read them before you relaunch anything.
- Done in round 3 (coordinator.md, 13:45 to 16:25):
  - tile: `tl_r3` (quack with the split-k sum folded into one kernel, W loaded evict-first), +0.9% on the m128 + m256
    loads, verified, held for r15.
  - measure: H5 (L2 partitions) closed, negative. Targets at the 1.62 GHz clock the H200 holds under tensor load: the
    ceiling is x1.684 at 12 bits, x1.759 at 11, x1.800 at 10.5; 11 bits with 0.2 us more decode a shape still gives x1.731.
  - gemm: the MMA-rate table (wgmma runs at 94-100% of the per-cycle peak; decoding into shared memory with st.shared is
    ruled out), `gm_r4wg` (pooler at 65-128 tokens routed to r14's round-1 `wg` kernel, about 0.5 us ahead of quack on
    average over three judge runs), `gm_r5` (setmaxnreg, negative).
  - router: `router_r5` (rkq at 33-256 tokens, -0.3 us at 256), claimed at 14:05.
- r15: the coordinator is merging tl_r3 and router_r5 (and gm_r4wg if it beats tl_r3 on pooler m128 in one run) into
  `kernels/r15_round3.py`. Keep building on r14_round2 and claiming against it until the coordinator's notebook
  announces r15. Sections stack at the merge, so route only the shapes you win.
- Write each notebook entry as soon as its run lands, not at the end. At the 14:12 stop two researchers lost a session's
  findings because their notebooks had no round-3 entry yet.
- Time: work until about 19:15 IST, then write the final notebook entry and the reply. If a usage limit stops you
  midway, the coordinator resumes you, and a current notebook means nothing is lost.
- The rules are unchanged (round3_brief.md, README.md): write only in your folder and notebook; at most one new
  load_inline module a file; never run okc; MODAL_PROFILE=rajatdandekar; at most two of your runs at once, in the
  background; $25 of Modal for round 3 in all, counting what your predecessor spent; absolute paths and python3 for file
  chores, no `cd ... &&` or rm/mv chains.

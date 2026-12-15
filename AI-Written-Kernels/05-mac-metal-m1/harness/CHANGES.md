# Judge changes (the loop never edits the judge; these are builder fixes, logged)

- v1, 10 Dec 2026 18:08 IST: first freeze.
- v2, 10 Dec 2026 18:50 IST: harness bench now keeps the GPU busy for 1.5 s before block 0.
  Found when c03 (half8) failed all three sandwiches although it was faster on every shape:
  eight back-to-back control blocks showed block 0 about 25% slower on the small shapes
  (qo 16.8 us vs 12.8 us) while the GPU clock ramped up; blocks 1..7 agreed within ~2%.
  Under v1 this inflated c1-vs-c2 in sandwich 1, so the bias was against candidates.
  Attempts 1-2 (both promoted under v1 by a wide margin) are unaffected; c03 is re-run under v2.
  Same fix, second part (19:05 IST): the warm-up alone was not enough (blocks 1-2 still drifted
  ~20% on qo because WindowServer and the Claude app share the GPU). Blocks of a sandwich are
  now interleaved at command-buffer level (for each shape and rep: c1, x, c2 back to back), and
  each sandwich runs in its own harness process with its own warm-up. Four control blocks then
  agreed within ~4% on qo and ~2% on head. A/A rerun under v2 before any v2 eval.

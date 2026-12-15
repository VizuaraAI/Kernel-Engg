STOP POINT: 11:12 IST: batch 3 done (best 1aaab07ea889, real judge +1.60% over r18df). Rohan Arun workflow started, steps 5, 1-2, 3, 4 in rohan_workflow/ with 4 workers. Report to coordinator by 12:15; final by 18:54 IST at the latest.

# Auto-research loop on muse_bf16_proj
Started 06:54 IST. Usage (weekly, all models): 64% at 06:54, 65% at 07:14, 66% at 07:28, 67% at 09:00, 69% at 09:28, 71% at 10:02, 73% at 10:42, 74% at 11:10. Stop 90%. Modal: tool/tools/lab_calls.tsv (meter in infra/next_req.py), cap $300. okc checks: see okc_checks.tsv; keep 10 in hand.

Batches: batch 1 07:05-07:27, 3 branches, composition read +0.59% by the frozen evaluator (evals/61406f4225d4.json), stopped by the lead when the coordinator raised the target. Batch 2 07:27-08:52, 5 branches, killed by a Mac DNS outage from about 07:41 to 08:59; no result, files in batch2/ and from_batch2 in the seed. Batch 3 from 09:01; first epoch's best: evals/27847d866a18.json +1.65% against r18_round4 (decode 32 load +7.2%), branch 1's 12-bit wgmma at m32 on top of the composition. Workers resumed with SendMessage from epoch 2.

Evaluator bests so far: 1.76% (e7705d61549d, w32 + rq8, guarded), 1.08% router line (10261f4ab409). Epoch 2 caught w32 inexact on split-escape weights (peer verifier, exact_sweep3); fixed by a per-layer fallback. Tracks closed so far: 12-bit wgmma at m128/m256 (branch 2), TMA ring at pooler m1/m8, 11-bit register route at 16-32 tokens and fixed-rate below 11 bits (branch 4).

Best so far 1aaab07ea889 (folded r19f_1aaab07ea889_round5, verify/1aaab07ea889/): judge2 against r18f +2.21% +/- 0.23 and +2.40% +/- 0.27 (judge's copies rule), check_entry 134/134, exact_sweep3 1456 rows no mismatch outside the controls. But okc check read 1.4599 (f909f6312aba4e8a), against r18df's 1.4535 and board 1.4415; unchanged shapes moved -1.04% in that run. 10:58: real-judge repeats running, 3 r18df + 3 candidate with a comment line, infra/real_pairs.py.

Real-judge repeats (verify/real_compare.json, okc_checks.tsv): r18df 5 runs mean 1.4466, candidate 4 runs mean 1.4699, +1.60% se 0.36.

Coordinator submitted 1aaab07ea889 on Raj's approval: job 1070fd993a594d22, x1.4856, #421 (a high draw; checks 1.4599-1.4791). This file is the base from now on. The lead did not submit.

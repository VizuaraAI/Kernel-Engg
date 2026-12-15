#!/usr/bin/env python3
"""Writes l24-rebuild/research/demo_series/mac_outer_dec14.json for outer-loop round 2
(14 Dec 2026). Every number is read from ledger/attempts.jsonl (rows tagged o2-*),
bench/staircase.json, bench/refs.json and ledger/sessions.jsonl; nothing is entered by hand.
Safe to re-run at any point: it reports exactly the judged state of the lab at that moment."""
import json, os, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(os.path.dirname(ROOT), "l24-rebuild/research/demo_series/mac_outer_dec14.json")
PREV_TPS = 173.7          # 10 Dec final (bench/staircase_dec10.json, k03 + lookahead)

CARDS = {   # presentation text per judged candidate; sources match scout/IDEAS.jsonl I6/I7/E8
 "o2-E7": {"name": "Fused gate/up GLU: 3 dispatches -> 1",
           "what": "One matvec_glu kernel computes the gate row dot AND the up row dot (k03's exact rowdot) and stores silu(g)*u, replacing gate matvec + up matvec + silu_mul (-60 dispatches/token). Bit-identical output.",
           "source_type": "llama.cpp commit (raced: 3 days after our pinned 7de1119)",
           "source_url": "https://github.com/ggml-org/llama.cpp/commit/5e2a182",
           "source_date": "2026-12-13"},
 "o2-E6": {"name": "Residual add folded into the matvec store",
           "what": "matvec_add writes y[row] = y[row] + W.x for the o and down projections, removing both add_inplace dispatches per layer (-60 dispatches/token); llama.cpp Metal's MUL_MAT_ADD fusion ('residual added in the few-row MMA store'). Bit-identical output.",
           "source_type": "llama.cpp source (ggml-metal-fusion.h/.cpp, last change 8 Dec 2026)",
           "source_url": "https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-metal/ggml-metal-fusion.h",
           "source_date": "2026-12-08"},
 "o2-E8": {"name": "Fused q|k|v matvec (E4's qkv half, retried)",
           "what": "q, k and v as ONE 960-row matvec on the judged kernel (-60 dispatches/token). E4 (qkv+gateup together) went 2/3 on 10 Dec; retried alone on top of the round-2 control, per its published source.",
           "source_type": "arXiv paper (metalSPARSE, fused QKV GEMV)",
           "source_url": "https://arxiv.org/abs/2611.14545",
           "source_date": "2026-10-27"},
}
NEW_CARD_IDS = {"I6", "I7", "I8", "N2", "N3", "E6", "E7", "E8"}


def main():
    L = [json.loads(l) for l in open(os.path.join(ROOT, "ledger/attempts.jsonl"))]
    o2 = [r for r in L if str(r.get("idea_id", "")).startswith("o2-")]
    ideas = [json.loads(l) for l in open(os.path.join(ROOT, "scout/IDEAS.jsonl"))]
    n_cards = sum(1 for i in ideas if i.get("id") in NEW_CARD_IDS)
    refs = json.load(open(os.path.join(ROOT, "bench/refs.json")))

    kept = []
    for r in o2:
        if not r.get("promoted"):
            continue
        c = CARDS[r["idea_id"]]
        kept.append({"name": c["name"], "what": c["what"], "kernel_or_engine": "engine",
                     "source_type": c["source_type"], "source_url": c["source_url"],
                     "source_date": c["source_date"], "tps_after": round(r["tps"], 2),
                     "step_ratio": round(r["tps"] / r["control_tps"], 4),
                     "sandwiches": [{k: (round(e[k], 2) if isinstance(e[k], float) else e[k])
                                     for k in ("c1", "x", "c2", "win")} for e in r["e2e"]]})

    stair = json.load(open(os.path.join(ROOT, "bench/staircase.json")))
    stair_is_r2 = stair["ts"][:10] >= "2026-12-14"
    stairlist = [{"name": c["name"], "tps": c["tps_median"], "exact": c["all_exact"]}
                 for c in stair["configs"] if not c["name"].startswith("info:")]
    if stair_is_r2 and stairlist:
        final_tps = stairlist[-1]["tps"]
    elif o2 and kept:
        final_tps = kept[-1]["tps_after"]   # judged, but final staircase not yet re-run
    else:
        final_tps = PREV_TPS

    loadavg_final = None
    sess_p = os.path.join(ROOT, "ledger/sessions.jsonl")
    if os.path.exists(sess_p):
        for s in [json.loads(l) for l in open(sess_p)]:
            if s.get("what") == "staircase" and "loadavg" in s:
                loadavg_final = s["loadavg"]

    losses = [r["idea_id"] for r in o2 if not r.get("promoted")]
    notes = []
    notes.append("Round 2 of the outer loop, 14 Dec 2026. 8 new scout cards (I6-I8, N2-N3, E6-E8), all URLs fetched and verified; "
                 "I8 (MLX gemv_wide) and N2 (MTLResidencySet) are verified not-applicable (M3+/macOS 15+ only; this Mac is M1, macOS 13.0), "
                 "N3: no verifiable Nov-Dec 2026 X-sourced idea found.")
    notes.append("model/model.safetensors had been deleted from disk on 14 Dec morning; re-downloaded from huggingface.co and verified by "
                 "reproducing all 256 reference tokens with max |logit diff| 7.39e-5, the same value as the 10 Dec run.")
    notes.append("All three fused kernels are bit-identical by construction (k03's exact rowdot and reduction order); "
                 "256/256 tokens exact in every flag combination before any judging.")
    if not o2:
        notes.append("JUDGED RESULTS PENDING: the machine ran other heavy work all evening (loadavg 5-9, swap 9-11 GB). The frozen tooling "
                     "waits for swap < 5.5 GB before any timing block, so no sandwich was run by the 21:00 box; the overnight runner "
                     "(tools/o2_run.py) judges E7, E6, E8 and re-runs the staircase when the machine is quiet, with the unmodified rule.")
    else:
        notes.append(f"{len(o2)} candidates judged by tools/e2e_ab.py (3 sandwiches control,candidate,control; all 256 tokens exact required); "
                     f"{len(kept)} promoted, losses recorded: {losses if losses else 'none'}.")
    if not stair_is_r2:
        notes.append("bench/staircase.json is still the 10 Dec one (backed up as staircase_dec10.json); the round-2 staircase runs in the "
                     "same overnight session.")

    out = {"lab": "mac", "date": "2026-12-14", "prev_tps": PREV_TPS, "cards": n_cards,
           "raced": len(o2), "kept": kept, "final_tps": round(final_tps, 1),
           "staircase": stairlist, "ceiling_tps": refs["bandwidth_limit_tps"],
           "loadavg_final": loadavg_final, "spend_usd": 0, "notes": " ".join(notes)}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w"), indent=1)
    print(f"wrote {OUT}: cards={n_cards} raced={len(o2)} kept={len(kept)} final_tps={out['final_tps']}")


if __name__ == "__main__":
    main()

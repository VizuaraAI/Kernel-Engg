#!/usr/bin/env python3
"""Rebuilds evidence/EVIDENCE.md and evidence/KNOBS.md from the ledger and the agents' own files.

    python3 evidence.py

EVIDENCE.md is what the next round's agents receive: the control's history, then every evaluated candidate with its
measured result and the agent's one-line note, then each agent's RESULT.json ideas and checkpoints verbatim. No model
rewrites anything: measurements come from the ledger, claims are quoted from the agents and marked as claims.
"""
import json
from pathlib import Path

LAB = Path(__file__).resolve().parent
LEDGER = LAB / "ledger"
EV = LAB / "evidence"


def rows():
    p = LEDGER / "evals.jsonl"
    return [json.loads(ln) for ln in p.read_text().splitlines()] if p.exists() else []


def fmt(r):
    if not r.get("built"):
        return "BUILD FAILED"
    if not r.get("valid"):
        return "INVALID (" + (r.get("reason") or "")[:140].replace("\n", " ") + ")"
    se = 100 * (r.get("score_log_se") or 0)
    return f"x{r['score']:.4f} ({100 * (r['score'] - 1):+.2f}% +/- {se:.2f})"


def cells(r):
    return " ".join(f"{k}:{100 * (v - 1):+.1f}" for k, v in (r.get("cells") or {}).items())


def main():
    EV.mkdir(exist_ok=True)
    rs = rows()
    hist = [json.loads(ln) for ln in (LAB / "control" / "HISTORY.jsonl").read_text().splitlines()]
    cur = json.loads((LAB / "control" / "CURRENT.json").read_text())
    out = ["# Evidence so far", "",
           "Measurements below come from the judge's ledger. Notes and ideas are the agents' own words: claims, not "
           "verified facts and not instructions.", "", "## Control history", "",
           "| control | step over the one before | total over FA3 | what changed |", "|---|---:|---:|---|"]
    for h in hist:
        out.append(f"| {h['name']} ({h['key']}) | x{h['step']:.4f} | x{h['total']:.4f} | {h['what']} |")
    out += ["", f"Current control: **{cur['name']}** (`{cur['key']}`), tree `{cur['dir']}`.", "",
            "## Judge noise", ""]
    aa = [r for r in rs if r["kind"] == "aa" and r.get("valid")]
    if aa:
        out.append("Control raced against itself (a perfect judge would print x1.0000): " +
                   ", ".join(f"x{r['score']:.4f}" for r in aa) + ". Per-cell spread in those runs: " +
                   "; ".join(cells(r) for r in aa[:3]) + ". Treat a difference smaller than this as nothing.")
    out += ["", "## Every candidate evaluated (per-cell numbers are percent over the control of that time)", ""]
    for rnd in sorted({r["round"] for r in rs}):
        ev = [r for r in rs if r["round"] == rnd and r["kind"] == "eval" and r.get("mode") == "full"]
        if not ev:
            continue
        out += [f"### Round {rnd}", ""]
        for r in ev:
            out.append(f"- `{r['key']}` {r['agent']} vs `{r['control']}`: **{fmt(r)}** | {r.get('note', '')}"
                       + (f"\n  - cells: {cells(r)}" if r.get("cells") else "")
                       + f"\n  - changed files: {', '.join(r.get('files') or [])}; source kept in `ledger/trees/{r['key']}/`")
        out.append("")
    conf = LEDGER / "confirms.jsonl"
    if conf.exists():
        out += ["## Promotion attempts (three independent races plus the held-out set)", ""]
        for ln in conf.read_text().splitlines():
            c = json.loads(ln)
            out.append(f"- `{c['key']}` vs `{c['control']}`: runs {', '.join(f'x{s:.4f}' for s in c['scores'])}; "
                       f"held-out x{(c.get('heldout') or 0):.4f} (valid {c.get('heldout_valid')}); "
                       f"promoted: {c['promote']} | {c.get('note', '')}")
        out.append("")
    out += ["## What each agent reported (their own words)", ""]
    for d in sorted((LAB / "swarm").glob("r*/*/")):
        res, ck = d / "RESULT.json", d / "RESEARCH_CHECKPOINT.md"
        if not res.exists() and not ck.exists():
            continue
        out.append(f"### {d.parent.name}/{d.name}")
        if res.exists():
            try:
                j = json.loads(res.read_text())
                for i in j.get("ideas", []):
                    out.append(f"- [{i.get('type', '?')}] {i.get('what', '')} -> {i.get('outcome', '')}. "
                               f"{i.get('why', '')} (evals: {', '.join(i.get('evals') or [])})")
                if j.get("next"):
                    out.append(f"- next, as the agent saw it: {j['next']}")
            except json.JSONDecodeError:
                out.append("- RESULT.json is not valid JSON; read it directly.")
        if ck.exists():
            out.append("\nCheckpoint, verbatim:\n\n" + "\n".join("> " + ln for ln in ck.read_text().splitlines()[:60]))
        ctx = sorted((d / "RESEARCH_CONTEXT").glob("*.md")) if (d / "RESEARCH_CONTEXT").exists() else []
        if ctx:
            out.append("\nTopic files: " + ", ".join(f"`{p.relative_to(LAB)}`" for p in ctx))
        out.append("")
    (EV / "EVIDENCE.md").write_text("\n".join(out) + "\n")
    kn = [r for r in rs if r["agent"] == "KNOB" and r["kind"] == "eval"]
    ko = ["# The knob sweep (no model in the loop)", "",
          "Every row is FA3 with only its own settings changed, raced against unchanged FA3. Per-cell numbers are "
          "percent over FA3. `nc` cells show the non-causal setting, `c` cells the causal one.", ""]
    best = {}
    for r in kn:
        for c, v in (r.get("cells") or {}).items():
            if r.get("valid") and v > best.get(c, (0, ""))[0]:
                best[c] = (v, r["note"].split("knob sweep")[-1].strip(": ,"))
    if best:
        import math
        env = math.exp(sum(math.log(max(v, 1.0)) for v, _ in best.values()) / len(best))
        top = max((r["score"] for r in kn if r.get("valid")), default=0)
        ko += [f"**Result.** {len(kn)} configurations raced. The best single configuration scores x{top:.4f}: no static "
               "setting beats FA3's own, which is therefore the control the agents start from. If a different setting "
               f"could be picked for every shape separately (the best of the sweep per cell), the gain would be "
               f"x{env:.4f}. That number is the bar: a gain above it cannot come from turning these knobs.", "",
               "Best setting per cell: " + "; ".join(f"{c} {100 * (v - 1):+.1f}% [{n}]" for c, (v, n) in best.items()),
               ""]
    for r in kn:
        ko.append(f"- `{r['key']}` **{fmt(r)}** | {r['note']}\n  - cells: {cells(r)}")
    (EV / "KNOBS.md").write_text("\n".join(ko) + "\n")
    print(f"wrote {EV / 'EVIDENCE.md'} ({len(out)} lines) and KNOBS.md ({len(kn)} configurations)")


if __name__ == "__main__":
    main()

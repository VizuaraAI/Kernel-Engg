#!/usr/bin/env python3
"""Draws the improvement graph: how much faster the current control is than FlashAttention-3, over time.

    python3 report.py            writes reports/improvement.png and prints its sha256 and a one-line status

Each step is a tree that beat the control of that moment in three independent races and did not lose on the held-out
set, and so became the new control. Grey dots are candidates that were raced once and not (or not yet) promoted,
placed at control-total x their score. Every step is labelled with what changed and who found it.
"""
import datetime as dt
import hashlib
import json
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

LAB = Path(__file__).resolve().parent
OUT = LAB / "reports"
KIND = {"K": ("knob", "#8a8f98"), "P": ("published elsewhere", "#c98a2b"), "N": ("new mechanism", "#2f6fbf"),
        "PN": ("part published, part new refinement", "#3f8f7a"), "": ("", "#2f6fbf")}
INK, MUTED, GRID, BG, LINE = "#1f2328", "#6b7280", "#e5e2d9", "#fbfaf6", "#3b6fc4"


def t(s):
    return dt.datetime.strptime(s, "%Y-%m-%d %H:%M:%S")


def main():
    OUT.mkdir(exist_ok=True)
    hist = [json.loads(ln) for ln in (LAB / "control" / "HISTORY.jsonl").read_text().splitlines()]
    evp = LAB / "ledger" / "evals.jsonl"
    rows = [json.loads(ln) for ln in evp.read_text().splitlines()] if evp.exists() else []
    now = dt.datetime.now()
    xs, ys = [], []
    for h in hist:
        xs.append(t(h["ts"]))
        ys.append(100 * (h["total"] - 1))
    xs.append(now)
    ys.append(ys[-1])
    total_at = {h["key"]: h["total"] for h in hist}

    nsteps = len(hist) - 1
    ROW = 0.56                                               # inches per step: the label, and under it the audit line
    LEG = ROW * nsteps + (0.35 if nsteps else 0.0)           # inches for the numbered list of steps under the plot
    H = 6.4 + LEG
    fig, ax = plt.subplots(figsize=(12.5, H), dpi=150)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    # candidates raced once: grey dots at control-total x score
    cx, cy = [], []
    for r in rows:
        if r["kind"] == "eval" and r.get("mode") == "full" and r.get("valid") and r.get("score") and r["control"] in total_at:
            cx.append(t(r["ts"]))
            cy.append(100 * (total_at[r["control"]] * r["score"] - 1))
    lo = min([0.0] + ys) - 1.0
    if cx:
        shown = [(a, max(b, lo)) for a, b in zip(cx, cy)]
        ax.scatter([a for a, _ in shown], [b for _, b in shown], s=16, color="#b9bcc2", alpha=0.75, zorder=2,
                   linewidths=0, label="a candidate raced once (not promoted)")
    kn = [r for r in rows if r["agent"] == "KNOB" and r["kind"] == "eval" and r.get("valid") and r.get("score")]
    if kn:
        kt = sorted(t(r["ts"]) for r in kn)
        best = max(r["score"] for r in kn)
        ax.annotate(f"knob sweep, no model: {len(kn)} FA3 settings,\nbest {100 * (best - 1):+.2f}% (none promoted;\n"
                    "dots on the bottom edge are slower still)", (kt[len(kt) // 2], lo), xytext=(0, 34),
                    textcoords="offset points", fontsize=8.6, color=INK, ha="center", va="bottom", linespacing=1.25,
                    bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#8a8f98", lw=0.9),
                    arrowprops=dict(arrowstyle="-", color="#8a8f98", lw=0.8), zorder=6)
    ax.step(xs, ys, where="post", color=LINE, linewidth=2.2, zorder=3)
    ax.scatter([xs[-1]], [ys[-1]], s=46, color=LINE, zorder=4)
    ax.annotate(f"{ys[-1]:.2f}%", (xs[-1], ys[-1]), xytext=(10, -4), textcoords="offset points", fontsize=13,
                fontweight="bold", color=INK)
    top = max(ys + cy + [1.0])
    span = max(top - lo, 2.0)
    lines = []
    for i, h in enumerate(hist):
        if i == 0:
            continue
        kind, col = KIND.get(h.get("type", ""), KIND[""])
        if kind and not h.get("audited"):
            kind += ", audit pending"
        who = h.get("agent") or ""
        y = 100 * (h["total"] - 1)
        ax.scatter([t(h["ts"])], [y], s=34, color=col, zorder=5)
        ax.annotate(str(i), (t(h["ts"]), y), xytext=(-13, 7), textcoords="offset points", fontsize=9.5,
                    fontweight="bold", color="white", ha="center", va="center",
                    bbox=dict(boxstyle="circle,pad=0.25", fc=col, ec="none"), zorder=7)
        lines.append((i, col, f"+{100 * (h['step'] - 1):.2f}%", kind, who, h.get("label") or h.get("what", ""),
                      h.get("audit", "")))
    for j, (i, col, gain, kind, who, text, audit) in enumerate(lines):
        yy = (LEG - 0.30 - ROW * j) / H
        fig.text(0.052, yy, str(i), fontsize=9.5, fontweight="bold", color="white", ha="center", va="center",
                 bbox=dict(boxstyle="circle,pad=0.25", fc=col, ec="none"))
        fig.text(0.072, yy, gain, fontsize=10, fontweight="bold", color=INK, ha="left", va="center")
        fig.text(0.125, yy, textwrap.shorten(text, 110, placeholder="..."), fontsize=10, color=INK, ha="left", va="center")
        fig.text(0.962, yy, who, fontsize=9, color=MUTED, ha="right", va="center")
        sub = (kind + (": " + audit if audit else "")) if kind else audit
        fig.text(0.125, yy - 0.22 / H, textwrap.shorten(sub, 150, placeholder="..."), fontsize=8.8, color=col,
                 ha="left", va="center")
    ax.set_ylim(lo, top + 0.18 * span)
    pad = max((xs[-1] - xs[0]) * 0.12, dt.timedelta(minutes=6))
    ax.set_xlim(xs[0] - pad * 0.3, xs[-1] + pad)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.1f}%")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M"))
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.axhline(0, color="#c9c5b8", linewidth=1)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#c9c5b8")
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    n_eval = sum(1 for r in rows if r["kind"] == "eval" and r.get("mode") == "full")
    fig.text(0.045, 1 - 0.29 / H, "Control file over time: attention forward on one H100, against FlashAttention-3",
             fontsize=14.5, fontweight="bold", color=INK, ha="left")
    fig.text(0.045, 1 - 0.61 / H,
             "How much faster the current control is than FlashAttention-3 3.0.1 (BF16, d = 128; geometric mean of 8 "
             "shapes, causal and non-causal).\nEach step beat the control in three independent races and did not lose on "
             f"a held-out set. {len(hist) - 1} step(s), {n_eval} candidates raced, as of {now:%d %b %H:%M} IST.",
             fontsize=9.6, color=MUTED, ha="left", va="top", linespacing=1.4)
    if cx:
        ax.legend(loc="lower right", frameon=False, fontsize=8.5, labelcolor=MUTED)
    fig.subplots_adjust(left=0.07, right=0.965, top=1 - 1.28 / H, bottom=(0.70 + LEG) / H)
    png = OUT / "improvement.png"
    fig.savefig(png, facecolor=BG)
    keep = OUT / f"improvement_{now:%Y%m%d_%H%M}.png"
    keep.write_bytes(png.read_bytes())
    sha = hashlib.sha256(png.read_bytes()).hexdigest()
    cur = json.loads((LAB / "control" / "CURRENT.json").read_text())
    print(json.dumps(dict(png=str(png), sha256=sha, ref=f"sha256:{sha}:{png}", control=cur["name"],
                          total_pct=round(100 * (cur.get("total", 1.0) - 1), 3), steps=len(hist) - 1,
                          candidates=n_eval, time=f"{now:%d %b %H:%M} IST")))


if __name__ == "__main__":
    main()

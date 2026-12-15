import sys, json
for l in sys.stdin:
    if l.startswith("PROFILE "):
        j = json.loads(l[8:])
        print("   profile:", "  ".join(f"{n} {u:.0f} ({pl:.2f}/layer)" for n, u, pl in zip(j["jobs"], j["us"], j["per_layer_us"] + [0])), "| total", round(j["total_us"]), flush=True)
        continue
    if l.startswith("CONTEXTS "):
        print("   contexts (pipelined us):", l[9:].strip(), flush=True)
        continue
    if not l.startswith("RUN "):
        continue
    j = json.loads(l[4:])
    d = j["defs"]
    print("OPT", d.get("OPT", "31"), "UNROLL" + str(d.get("UNROLL")) if d.get("UNROLL") else "", "DOT" + str(d.get("DOT")) if d.get("DOT") else "", "G", j["G"], "T", j["T"], "wpr", j.get("wpr"), "fit", j.get("fit"), "| same", j["same_next_token"], "/", j["positions"], "err %.1e" % j["worst_rel_error"], "wide", j.get("wide_same"), "%.1e" % j.get("wide_err", 0),
          "| complete", round(j.get("complete_call_us", 0)), "pipelined", round(j.get("pipelined_call_us", 0)), "event", round(j.get("kernel_event_us", 0)), "pct", round(j.get("pct_of_limit", 0), 1), flush=True)

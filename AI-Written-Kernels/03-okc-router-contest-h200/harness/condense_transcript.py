"""Condense a subagent transcript (jsonl) into a readable markdown handoff: assistant text in full,
tool calls and tool results truncated. Usage: python3 condense.py <agent.jsonl> <out.md>"""
import json, sys
src, out = sys.argv[1], sys.argv[2]
lines = []
for l in open(src):
    r = json.loads(l)
    t = r.get("type"); ts = r.get("timestamp", "")[11:19]
    c = r.get("message", {}).get("content")
    if t not in ("user", "assistant") or c is None:
        continue
    if isinstance(c, str):
        lines.append(f"\n### [{ts} UTC] {t}\n{c[:3000]}")
        continue
    for b in c:
        k = b.get("type")
        if k == "text" and b["text"].strip():
            lines.append(f"\n### [{ts} UTC] {t} says\n{b['text']}")
        elif k == "tool_use":
            inp = b.get("input", {})
            s = inp.get("command") or inp.get("file_path") or json.dumps(inp)
            if b["name"] in ("Write", "Edit"):
                s = f"{b['name']} {inp.get('file_path')} ({len(json.dumps(inp))} chars)"
            lines.append(f"\n[{ts}] CALL {b['name']}: {str(s)[:700]}")
        elif k == "tool_result":
            cc = b.get("content")
            if isinstance(cc, list):
                cc = "\n".join(x.get("text", "") for x in cc if isinstance(x, dict))
            cc = str(cc)
            if len(cc) > 1500:
                cc = cc[:700] + "\n ...[cut]... \n" + cc[-700:]
            lines.append(f"[{ts}] RESULT: {cc}")
open(out, "w").write("\n".join(lines))
print(out, len("\n".join(lines)), "chars")

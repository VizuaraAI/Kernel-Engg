# Reference run: SmolLM-135M on CPU, float32, greedy, 4 prompts x 64 new tokens.
# Writes ref/ref.json (prompt ids, generated ids, CPU tokens/s) and ref/logits_p{i}.bin
# (float32 logits for the first NSTEP decode steps, vocab-major per step).
import json, time, os, sys
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
mdir, rdir = os.path.join(root, "model"), os.path.join(root, "ref")
PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):",
    "Once upon a time, in a small village,",
    "A GPU is fast at matrix multiplication because",
]
N, NSTEP = 64, 4
torch.manual_seed(0)
tok = AutoTokenizer.from_pretrained(mdir)
model = AutoModelForCausalLM.from_pretrained(mdir, torch_dtype=torch.float32).eval()
out = {"model": "HuggingFaceTB/SmolLM-135M", "dtype": "float32", "device": "cpu",
       "torch_threads": torch.get_num_threads(), "n_new": N, "prompts": []}
with torch.no_grad():  # warm-up so the first prompt's timing is not a cold start
    o = model(torch.tensor([tok(PROMPTS[0]).input_ids]), use_cache=True); pk = o.past_key_values
    for _ in range(16): o = model(torch.tensor([[1]]), past_key_values=pk, use_cache=True); pk = o.past_key_values
for pi, p in enumerate(PROMPTS):
    ids = tok(p).input_ids
    gen, logs = [], []
    with torch.no_grad():
        t0 = time.time()
        o = model(torch.tensor([ids]), use_cache=True)
        t1 = time.time()
        past, lg = o.past_key_values, o.logits[0, -1]
        td = 0.0
        for s in range(N):
            if s < NSTEP: logs.append(lg.float().numpy().copy())
            nxt = int(torch.argmax(lg))
            gen.append(nxt)
            if s == N - 1: break
            ta = time.time()
            o = model(torch.tensor([[nxt]]), past_key_values=past, use_cache=True)
            td += time.time() - ta
            past, lg = o.past_key_values, o.logits[0, -1]
    np.stack(logs).astype(np.float32).tofile(os.path.join(rdir, f"logits_p{pi}.bin"))
    out["prompts"].append({"text": p, "prompt_ids": ids, "gen_ids": gen,
                           "gen_text": tok.decode(gen), "prefill_s": t1 - t0,
                           "decode_tps": (N - 1) / td})
    print(pi, len(ids), f"{(N-1)/td:.1f} tok/s", repr(tok.decode(gen))[:90], flush=True)
tps = [x["decode_tps"] for x in out["prompts"]]
out["decode_tps_mean"] = float(np.mean(tps))
json.dump(out, open(os.path.join(rdir, "ref.json"), "w"), indent=1)
print("mean decode tok/s", out["decode_tps_mean"])

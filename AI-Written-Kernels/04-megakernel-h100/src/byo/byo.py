"""Bring your own megakernel: build one for a Hugging Face model, judge it, then time it.

    python /lab/byo/byo.py --model HuggingFaceTB/SmolLM-135M --out $OUT/byo_smol135.json [--G 132 --T 1024]

1. Build   pack the model's bf16 weights in the order the kernel reads them, compile byo_kernel.cu with the
           model's sizes written in as constants.
2. Judge   run plain PyTorch in float32 on the same weights, greedy, for a prompt plus 48 new tokens. The
           megakernel is fed the same tokens and must pick the same next token at every position.
3. Time    only if the judge passed. Same protocol as MegaBake's benchmark (benchmarks/full_model.py): one
           token per call from an empty cache, token 504, 5 warm-up calls, then the median of `samples` calls
           with a wait after each ("complete") and the mean of `samples` calls back to back ("pipelined").
"""
import argparse
import ctypes
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
PROMPT = "The capital of France is"
NEW_TOKENS = 48


def sh(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.stderr.write(r.stdout + r.stderr)
        raise SystemExit(f"failed: {' '.join(cmd)}")
    return r.stdout


def build(model, cfg, args, cap):
    H, I = cfg.hidden_size, cfg.intermediate_size
    NH, NKV = cfg.num_attention_heads, cfg.num_key_value_heads
    HD = getattr(cfg, "head_dim", None) or H // NH
    NL, V = cfg.num_hidden_layers, cfg.vocab_size
    assert cfg.model_type in ("llama", "qwen2"), cfg.model_type
    assert cfg.hidden_act == "silu" and HD * NH == H and NH % NKV == 0
    assert H % 8 == 0 and I % 8 == 0 and HD == 64 and args.T % HD == 0 and H <= 2 * args.T, (H, I, HD, args.T)
    layers = model.model.layers
    qkv_bias = layers[0].self_attn.q_proj.bias is not None
    assert layers[0].self_attn.o_proj.bias is None and layers[0].mlp.gate_proj.bias is None
    dev = "cuda"
    with torch.no_grad():
        packed, g1, g2, bq = [], [], [], []
        for L in layers:
            a, m = L.self_attn, L.mlp
            packed += [torch.cat([a.q_proj.weight, a.k_proj.weight, a.v_proj.weight]).reshape(-1), a.o_proj.weight.reshape(-1),
                       torch.stack([m.gate_proj.weight, m.up_proj.weight], dim=1).reshape(-1), m.down_proj.weight.reshape(-1)]
            g1.append(L.input_layernorm.weight.float())
            g2.append(L.post_attention_layernorm.weight.float())
            bq.append(torch.cat([a.q_proj.bias, a.k_proj.bias, a.v_proj.bias]).float() if qkv_bias else torch.zeros(H + 2 * NKV * HD, device=dev))
        W = torch.cat([t.to(torch.bfloat16) for t in packed]).contiguous()
        # clones: the model is turned into float32 later for the judge, which frees its bf16 tensors
        tied = model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr() or bool(torch.equal(model.lm_head.weight, model.model.embed_tokens.weight))
        E = model.model.embed_tokens.weight.detach().to(torch.bfloat16).clone().contiguous()
        LM = E if tied else model.lm_head.weight.detach().to(torch.bfloat16).clone().contiguous()
        inv = model.model.rotary_emb.inv_freq.detach().float().to(dev)   # the model's own rotation speeds
        assert inv.numel() == HD // 2, inv.shape
        ang = torch.arange(cap, dtype=torch.float32, device=dev)[:, None] * inv[None, :]
        rope = torch.stack([ang.cos(), ang.sin()], dim=-1).contiguous()
        KVD, RQ = NKV * HD, H + 2 * NKV * HD
        f32 = lambda *shape: torch.zeros(*shape, dtype=torch.float32, device=dev)
        bufs = dict(W=W, E=E, LM=LM, g1=torch.stack(g1).contiguous(), g2=torch.stack(g2).contiguous(), gf=model.model.norm.weight.float().contiguous(),
                    bqkv=torch.stack(bq).contiguous(), rope=rope, x=f32(H), qkv=f32(RQ), att=f32(H), m=f32(I), Kc=f32(NL * cap * KVD), Vc=f32(NL * cap * KVD),
                    logits=f32(V), ctr=torch.zeros(1, dtype=torch.int64, device=dev), basecell=torch.zeros(1, dtype=torch.int64, device=dev),
                    err=torch.zeros(1, dtype=torch.int32, device=dev), stamps=torch.zeros(5 * NL + 2, dtype=torch.int64, device=dev), patt=f32(args.G * 68))
    layer_sz = RQ * H + H * H + 2 * I * H + H * I
    assert W.numel() == NL * layer_sz, (W.numel(), NL * layer_sz)
    defs = dict(H=H, I=I, NH=NH, NKV=NKV, HD=HD, NL=NL, V=V, CAP=cap, G=args.G, T=args.T, QKV_BIAS=int(qkv_bias),
                EPS=f"{float(cfg.rms_norm_eps)!r}f", ATT_SCALE=f"{1.0 / math.sqrt(HD)!r}f")
    defs.update(dict(kv.split("=") for kv in args.define))
    src = (HERE / args.kernel).read_text()
    key = hashlib.sha1((src + json.dumps(defs, sort_keys=True) + str(args.per_sm)).encode()).hexdigest()[:12]
    so = f"/tmp/byo_{key}.so"
    if not os.path.exists(so):
        started = time.perf_counter()
        # a thread may use at most 65536 / T registers, or the block does not fit on an SM
        sh(["nvcc", "-O3", "-arch=sm_90", f"-maxrregcount={min(255, 65536 // (args.T * args.per_sm))}", "-shared", "-Xcompiler", "-fPIC", *[f"-DCFG_{k}={v}" for k, v in defs.items()], "-o", so, str(HERE / args.kernel)])
        compile_s = time.perf_counter() - started
    else:
        compile_s = 0.0
    lib = ctypes.CDLL(so)
    order = ["W", "E", "LM", "g1", "g2", "gf", "bqkv", "rope", "x", "qkv", "att", "m", "Kc", "Vc", "logits", "ctr", "basecell", "err", "stamps", "patt"]
    ptrs = (ctypes.c_ulonglong * len(order))(*[bufs[k].data_ptr() for k in order])
    assert lib.mk_const(2) == 8 * len(order)
    fit = lib.mk_init(ptrs)
    sms = 132
    info = dict(defs=defs, tied=tied, qkv_bias=qkv_bias, compile_s=compile_s, blocks_per_sm=fit, weight_bytes=int(W.numel() * 2 + E.numel() * 2 + (0 if tied else LM.numel() * 2)),
                param_bytes=sum(p.numel() * p.element_size() for p in model.parameters()), barriers=5 * NL, jobs=5 * NL + 1, kernel_lines=len(src.splitlines()))
    info["wpr"] = {k: lib.mk_const(i) for i, k in enumerate(["qkv", "o", "gu", "d", "lm"], start=5)}
    if fit * sms < args.G:
        raise SystemExit(f"only {fit} blocks fit per SM: a grid of {args.G} would never all be running, and the barrier would wait for ever")
    return lib, bufs, info


def reset(bufs):
    for k in ("Kc", "Vc", "x", "qkv", "att", "m", "logits"):
        bufs[k].zero_()


def reference(model, tok, device="cuda"):
    """Plain PyTorch in float32 on the same (bf16) weights: greedy tokens and the scores at every position."""
    ref = model.float()
    ids = tok(PROMPT, return_tensors="pt").input_ids.to(device)
    seq, scores = ids[0].tolist(), []
    with torch.no_grad():
        out = ref(input_ids=ids, use_cache=True)
        past = out.past_key_values
        for i in range(ids.shape[1]):
            scores.append(out.logits[0, i].float())
        for _ in range(NEW_TOKENS):
            nxt = int(scores[-1].argmax())
            seq.append(nxt)
            out = ref(input_ids=torch.tensor([[nxt]], device=device), past_key_values=past, use_cache=True)
            past = out.past_key_values
            scores.append(out.logits[0, -1].float())
    return seq, scores   # scores[i] = scores after reading seq[i]


def judge(lib, bufs, seq, scores):
    reset(bufs)
    worst, same, margins = 0.0, 0, []
    for pos, t in enumerate(seq):
        rc = lib.mk_step(int(t), pos)
        torch.cuda.synchronize()
        assert rc == 0 and int(bufs["err"].item()) == 0, (rc, bufs["err"].item())
        mine, ref = bufs["logits"], scores[pos]
        rel = float((mine - ref).norm() / ref.norm())
        worst = max(worst, rel)
        same += int(mine.argmax() == ref.argmax())
        top2 = ref.topk(2).values
        margins.append(float(top2[0] - top2[1]))
        if not math.isfinite(rel):
            break
    n = len(seq)
    return dict(positions=n, same_next_token=same, worst_rel_error=worst, smallest_ref_margin=min(margins), passed=bool(same == n and worst < 2e-3))


def timeit(lib, bufs, samples, warmup=5, token=504, context=0):
    """context: tokens already in the cache when timing starts (their saved keys and values are zeros; the time
    does not depend on what the numbers are)."""
    reset(bufs)
    pos = iter(range(context, context + warmup + 2 * samples + 8))
    for _ in range(warmup):
        lib.mk_step(token, next(pos))
    torch.cuda.synchronize()
    synced = []
    for _ in range(samples):
        torch.cuda.synchronize()
        t = time.perf_counter()
        lib.mk_step(token, next(pos))
        torch.cuda.synchronize()
        synced.append((time.perf_counter() - t) * 1e6)
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(samples):
        lib.mk_step(token, next(pos))
    torch.cuda.synchronize()
    pipelined = (time.perf_counter() - t) * 1e6 / samples
    # GPU time of the kernel alone, from CUDA events around one call
    ev = []
    for _ in range(20):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        p = context + warmup + 2 * samples
        a.record(); lib.mk_step(token, p); b.record(); b.synchronize()
        ev.append(a.elapsed_time(b) * 1e3)
    assert int(bufs["err"].item()) == 0
    return dict(complete_call_us=statistics.median(synced), pipelined_call_us=pipelined, kernel_event_us=statistics.median(ev), launch_count=1, samples=samples)


def profile(lib, bufs, NL, calls=30, token=504, pos0=20):
    """Where one launch spends its time, from the kernel's own clock (needs --define TIMER=1)."""
    names = ["q, k, v rows", "attention", "output rows", "gate and up rows", "down rows"]
    rows = []
    for c in range(calls):
        lib.mk_step(token, pos0 + c)
        torch.cuda.synchronize()
        st = bufs["stamps"].cpu().tolist()
        d = [(st[i + 1] - st[i]) / 1000.0 for i in range(len(st) - 1)]
        per = [sum(d[5 * l + j] for l in range(NL)) for j in range(5)] + [d[5 * NL]]
        rows.append(per)
    med = [statistics.median(r[j] for r in rows) for j in range(6)]
    return {"jobs": names + ["final scores"], "us": med, "total_us": sum(med), "per_layer_us": [m / NL for m in med[:5]]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--kernel", default="byo_kernel.cu")
    ap.add_argument("--G", type=int, default=132)
    ap.add_argument("--T", type=int, default=1024)
    ap.add_argument("--samples", type=int, default=100)
    ap.add_argument("--cap", type=int, default=512)
    ap.add_argument("--define", nargs="*", default=[], help="extra -D settings for the kernel, as NAME=VALUE")
    ap.add_argument("--sweep", nargs="*", default=[], help="extra G,T pairs to time after the first, e.g. 132,512 264,512")
    ap.add_argument("--label", default="")
    ap.add_argument("--wide-at", type=int, default=192)
    ap.add_argument("--repeats", type=int, default=0)
    ap.add_argument("--contexts", type=int, nargs="*", default=[])
    ap.add_argument("--per-sm", type=int, default=1, help="blocks that must fit on one SM at once (2 for a grid of 264)")
    ap.add_argument("--force-time", action="store_true", help="profiling only: time even when the judge fails")
    args = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to("cuda").eval()
    cfg = model.config
    report = {"model": args.model, "gpu": torch.cuda.get_device_name(), "kernel": args.kernel, "label": args.label, "runs": []}
    configs = [(args.G, args.T)] + [tuple(int(v) for v in s.split(",")) for s in args.sweep]
    built = []
    for G, T in configs:
        args.G, args.T = G, T
        lib, bufs, info = build(model, cfg, args, args.cap)
        built.append((lib, bufs, info))
    seq, scores = reference(model, tok)
    report["reference"] = {"prompt": PROMPT, "tokens": len(seq), "text": tok.decode(seq)}
    del model
    torch.cuda.empty_cache()
    for lib, bufs, info in built:
        run = {"info": info}
        lib.mk_set_wide(1 << 30)            # judge the short-conversation path ...
        run["judge"] = judge(lib, bufs, seq, scores)
        lib.mk_set_wide(0)                  # ... and the long-conversation path, on the same tokens
        run["judge_wide"] = judge(lib, bufs, seq, scores)
        run["judge"]["passed"] = run["judge"]["passed"] and run["judge_wide"]["passed"]
        run["judge"]["wide_same"] = run["judge_wide"]["same_next_token"]
        run["judge"]["wide_err"] = run["judge_wide"]["worst_rel_error"]
        lib.mk_set_wide(args.wide_at)
        if run["judge"]["passed"] or args.force_time:
            run["time"] = timeit(lib, bufs, args.samples)
            run["repeats"] = [timeit(lib, bufs, args.samples)["pipelined_call_us"] for _ in range(args.repeats)]
            run["contexts"] = {c: timeit(lib, bufs, 40, context=c) for c in args.contexts if c + 100 < args.cap}
            floor = info["param_bytes"] / 3.35e12 * 1e6
            run["time"]["floor_us"] = floor
            run["time"]["pct_of_limit"] = 100 * floor / run["time"]["pipelined_call_us"]
        if str(info["defs"].get("TIMER", "0")) == "1":
            reset(bufs)
            for q in range(20):
                lib.mk_step(504, q)
            run["profile"] = profile(lib, bufs, info["defs"]["NL"])
            print("PROFILE", json.dumps(run["profile"]), flush=True)
        report["runs"].append(run)
        if run.get("contexts"):
            print("CONTEXTS", json.dumps({c: round(v["pipelined_call_us"]) for c, v in run["contexts"].items()}), flush=True)
        print("RUN", json.dumps({"G": info["defs"]["G"], "T": info["defs"]["T"], "wpr": info.get("wpr"), "fit": info["blocks_per_sm"], "defs": {k: v for k, v in info["defs"].items() if k not in ("G", "T")}, **run["judge"], **run.get("time", {})}), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    print("wrote", args.out)


if __name__ == "__main__":
    main()

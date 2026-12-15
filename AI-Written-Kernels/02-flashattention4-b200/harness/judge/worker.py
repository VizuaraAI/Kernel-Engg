"""Frozen judge worker for fa4-rsi (copied from fa-rsi-lab's j6 worker and adapted to FA4's CuTe-DSL Python).

One process per arm (control or candidate), so the two arms never share a Python import or a JIT cache entry.

    python worker.py <pkg>                 serve: JSON lines on stdin, one reply line on stdout starting with '@@ '
    python worker.py <pkg> --profile JSON  warm-ups (and FA4's JIT compile), then one call between
                                           cudaProfilerStart and Stop (for ncu)

<pkg> is a folder holding flash_attn/ (the installed FA4 4.0.0b37 package with the arm's own flash_attn/cute/*.py laid
over it). The worker puts <pkg> first on sys.path and checks that flash_attn.cute really comes from there.

The judge imports this file too, for make_inputs() and reference(), so both sides build identical tensors.
Timing: a GPU spin of about 2 ms is queued (hides FA4's Python launch path), then CUDA event, the call, CUDA event.
"""
import json
import os
import sys
import time

SPIN_CYCLES = 4_000_000
_CACHE = {}


def make_inputs(torch, cell, seed):
    """Q, K, V in BF16, shape (B, N, H, D), from a seeded CUDA generator. `kind` shapes the logits."""
    B, N, H, D = cell["B"], cell["N"], cell["H"], cell["D"]
    g = torch.Generator(device="cuda")
    g.manual_seed(int(seed))
    NK = cell.get("NK", N)
    q = torch.randn(B, N, H, D, generator=g, device="cuda", dtype=torch.float32)
    k = torch.randn(B, NK, H, D, generator=g, device="cuda", dtype=torch.float32)
    v = torch.randn(B, NK, H, D, generator=g, device="cuda", dtype=torch.float32)
    kind = cell.get("kind", "randn")
    if kind == "randn":
        pass
    elif kind == "peaky":            # logits with standard deviation 6: softmax close to one-hot
        q *= 6.0
    elif kind == "flat":             # logits near zero: attention close to uniform
        q *= 0.05
    elif kind == "bigv":
        v *= 30.0
    elif kind == "shift_pos":        # common logit offset of about +100: exp overflows unless the max is subtracted
        q += 3.0
        k += 3.0
    elif kind == "shift_neg":        # about -100: exp underflows unless the max is subtracted
        q += 3.0
        k -= 3.0
    elif kind == "mixed":            # per-row temperature 0.1 to 8 and a key ramp: the running max keeps moving
        s = torch.rand(B, N, H, 1, generator=g, device="cuda") * 7.9 + 0.1
        q *= s
        ramp = torch.linspace(-2.0, 2.0, NK, device="cuda").view(1, NK, 1, 1)
        k += ramp * torch.sign(q.mean(dim=1, keepdim=True))
    elif kind == "dup":
        k[:, NK // 2:] = k[:, : NK - NK // 2]
    else:
        raise ValueError(kind)
    bf = torch.bfloat16
    return q.to(bf), k.to(bf), v.to(bf)


def reference(torch, q, k, v, causal, want_lse=False):
    """Attention in FP32 (TF32 off), head by head, rows in chunks. (B, N, H, D) float32; with want_lse also the
    log-sum-exp (natural log) of every row's scaled logits, (B, H, N) float32."""
    torch.backends.cuda.matmul.allow_tf32 = False
    B, N, H, D = q.shape
    NK = k.shape[1]
    out = torch.empty(B, N, H, D, dtype=torch.float32, device=q.device)
    lse = torch.empty(B, H, N, dtype=torch.float32, device=q.device) if want_lse else None
    scale = D ** -0.5
    ch = max(256, min(N, (1 << 26) // max(N, NK)))
    for b in range(B):
        for h in range(H):
            qf, kf, vf = q[b, :, h].float(), k[b, :, h].float(), v[b, :, h].float()
            for r0 in range(0, N, ch):
                s = (qf[r0:r0 + ch] @ kf.T) * scale
                if causal:
                    rows = torch.arange(r0, min(N, r0 + ch), device=q.device).view(-1, 1)
                    cols = torch.arange(NK, device=q.device).view(1, -1)
                    # bottom-right aligned causal mask (FlashAttention's convention): query i sees keys <= i + NK - N
                    s = s.masked_fill(cols > rows + (NK - N), float("-inf"))
                out[b, r0:r0 + ch, h] = torch.nan_to_num(torch.softmax(s, dim=-1), nan=0.0) @ vf
                if want_lse:
                    lse[b, h, r0:r0 + ch] = torch.logsumexp(s, dim=-1)
                del s
    return (out, lse) if want_lse else out


def load(pkg):
    sys.path.insert(0, pkg)
    import flash_attn.cute as fc
    from flash_attn.cute import flash_attn_func
    src = os.path.realpath(fc.__file__)
    if not src.startswith(os.path.realpath(pkg)):
        raise RuntimeError(f"flash_attn.cute imported from {src}, not from {pkg}")

    def fn(q, k, v, causal, want_lse=False):
        o, lse = flash_attn_func(q, k, v, causal=causal, return_lse=want_lse)
        return (o, lse) if want_lse else o
    return fn


def reply(obj):
    sys.stdout.write("@@ " + json.dumps(obj) + "\n")
    sys.stdout.flush()


def block(torch, fn, m):
    cell = m["cell"]
    tag = (json.dumps(cell, sort_keys=True), m["seed"])
    if _CACHE.get("tag") != tag:
        _CACHE.pop("qkv", None)
        _CACHE.update(tag=tag, qkv=make_inputs(torch, cell, m["seed"]))
    q, k, v = _CACHE["qkv"]
    causal = bool(cell["causal"])
    o = None
    t_first = None
    for i in range(m.get("warm", 2)):
        t0 = time.time()
        o = fn(q, k, v, causal)
        if i == 0:
            torch.cuda.synchronize()
            t_first = time.time() - t0           # includes FA4's JIT compile the first time a kernel is needed
        del o
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = []
    o = None
    cache = m.get("cache", "repeat")
    qq, kk, vv = q, k, v
    for _ in range(m["reps"]):
        del o
        if cache in ("cold", "fresh"):
            if "flush" not in _CACHE:
                _CACHE["flush"] = torch.zeros(256 << 20, dtype=torch.uint8, device="cuda")   # > B200's 126 MB L2
            if cache == "fresh":
                qq, kk, vv = None, None, None
                _CACHE["flush"].add_(1)
                qq, kk, vv = q.clone(), k.clone(), v.clone()
            else:
                _CACHE["flush"].add_(1)
        torch.cuda._sleep(SPIN_CYCLES)
        e0.record()
        o = fn(qq, kk, vv, causal)
        e1.record()
        e1.synchronize()
        ts.append(e0.elapsed_time(e1))
    out = dict(times_ms=ts, dtype=str(o.dtype), shape=list(o.shape), first_call_s=t_first)
    if m.get("save"):
        if o.dtype == torch.bfloat16 and list(o.shape) == [cell["B"], cell["N"], cell["H"], cell["D"]]:
            o.contiguous().view(torch.int16).cpu().numpy().tofile(m["save"])
            out["saved"] = True
        else:
            out["saved"] = False
    if m.get("save_lse"):                    # untimed: one more call that also asks for the log-sum-exp
        t0 = time.time()
        r = fn(q, k, v, causal, want_lse=True)
        torch.cuda.synchronize()
        out["lse_call_s"] = time.time() - t0
        lse = r[1]
        if lse is not None and list(lse.shape) == [cell["B"], cell["H"], cell["N"]]:
            lse.float().contiguous().cpu().numpy().tofile(m["save_lse"])
            out["saved_lse"] = True
        else:
            out["saved_lse"] = False
            out["lse_shape"] = list(lse.shape) if lse is not None else None
    return out


def main():
    pkg = sys.argv[1]
    import torch
    torch.set_grad_enabled(False)
    t0 = time.time()
    fn = load(pkg)
    t_import = time.time() - t0
    if len(sys.argv) > 3 and sys.argv[2] == "--profile":
        m = json.loads(sys.argv[3])
        q, k, v = make_inputs(torch, m["cell"], m.get("seed", 1))
        causal = bool(m["cell"]["causal"])
        for _ in range(3):
            fn(q, k, v, causal)
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        fn(q, k, v, causal)
        torch.cuda.synchronize()
        torch.cuda.profiler.stop()
        return
    reply(dict(ok=True, gpu=torch.cuda.get_device_name(0), torch=torch.__version__, cuda=torch.version.cuda,
               import_s=round(t_import, 2)))
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        m = json.loads(line)
        if m["op"] == "quit":
            break
        try:
            reply(dict(ok=True, **block(torch, fn, m)))
        except Exception as e:                                       # noqa: BLE001
            reply(dict(ok=False, error=f"{type(e).__name__}: {e}"[:2000]))


if __name__ == "__main__":
    main()

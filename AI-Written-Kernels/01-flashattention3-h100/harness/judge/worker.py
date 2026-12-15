"""Frozen judge worker. One process per build, so two builds of the same extension never share a process.

    python worker.py <pkg>                 serve: JSON lines on stdin, one reply line on stdout starting with '@@ '
    python worker.py <pkg> --profile JSON  two warm-ups, then one call between cudaProfilerStart and Stop (for ncu)

<pkg> is a folder holding flash_attn_interface.py and flash_attn_3/_C.abi3.so, or "hub:<repo>@<rev>" for the
prebuilt FlashAttention-3 from the Hugging Face kernels hub (used once, to check our from-source build against it).

The coordinator imports this file too, for make_inputs() and reference(), so both sides build identical tensors.
Timing is Lecture 15's: a GPU spin of about 1 ms is queued, then CUDA event, the call, CUDA event. The spin hides
the CPU launch time, so what is measured is the kernels' time on the GPU.
"""
import json
import os
import sys

SPIN_CYCLES = 2_000_000
_CACHE = {}


def make_inputs(torch, cell, seed):
    """Q, K, V in BF16, shape (B, N, H, D), from a seeded CUDA generator. `kind` shapes the logits."""
    B, N, H, D = cell["B"], cell["N"], cell["H"], cell["D"]
    g = torch.Generator(device="cuda")
    g.manual_seed(int(seed))
    NK = cell.get("NK", N)          # key length; differs from the query length only in a few stress checks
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
    elif kind == "bigv":             # large values
        v *= 30.0
    elif kind == "shift_pos":        # every logit carries a common offset of about +100: exp overflows unless the
        q += 3.0                     # maximum is subtracted first
        k += 3.0
    elif kind == "shift_neg":        # common offset of about -100: exp underflows unless the maximum is subtracted
        q += 3.0
        k -= 3.0
    elif kind == "mixed":            # per-row temperature between 0.1 and 8, per-key offsets: the running maximum
        s = torch.rand(B, N, H, 1, generator=g, device="cuda") * 7.9 + 0.1      # keeps changing along the row
        q *= s
        ramp = torch.linspace(-2.0, 2.0, N, device="cuda").view(1, N, 1, 1)
        k += ramp * torch.sign(q.mean(dim=1, keepdim=True))
    elif kind == "dup":              # tied keys
        k[:, N // 2:] = k[:, : N - N // 2]
    else:
        raise ValueError(kind)
    bf = torch.bfloat16
    return q.to(bf), k.to(bf), v.to(bf)


def reference(torch, q, k, v, causal, want_lse=False):
    """Attention in FP32 (TF32 off), head by head, rows in chunks. Returns (B, N, H, D) float32; with want_lse also
    the log-sum-exp of every row's scaled logits, (B, H, N) float32, which FlashAttention-3 returns beside the output."""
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
                    # FlashAttention's causal mask is aligned to the bottom right corner: query i sees keys up to
                    # i + NK - N. With NK < N the first N - NK queries see no key; their output is zero.
                    s = s.masked_fill(cols > rows + (NK - N), float("-inf"))
                out[b, r0:r0 + ch, h] = torch.nan_to_num(torch.softmax(s, dim=-1), nan=0.0) @ vf
                if want_lse:
                    lse[b, h, r0:r0 + ch] = torch.logsumexp(s, dim=-1)
                del s
    return (out, lse) if want_lse else out


def load(pkg):
    if pkg.startswith("hub:"):
        from kernels import get_kernel
        repo, rev = pkg[4:].split("@")
        return get_kernel(repo, revision=rev).flash_attn_func
    sys.path.insert(0, pkg)
    sys.path.insert(1, os.path.join(pkg, "flash_attn_3"))
    import flash_attn_interface
    return flash_attn_interface.flash_attn_func


def reply(obj):
    sys.stdout.write("@@ " + json.dumps(obj) + "\n")
    sys.stdout.flush()


def block(torch, fn, m):
    cell = m["cell"]
    tag = (json.dumps(cell, sort_keys=True), m["seed"])
    if _CACHE.get("tag") != tag:                 # the X Y Y X block reuses its inputs; a new seed replaces them
        _CACHE.pop("qkv", None)
        _CACHE.update(tag=tag, qkv=make_inputs(torch, cell, m["seed"]))
    q, k, v = _CACHE["qkv"]
    causal = bool(cell["causal"])
    o = None
    for _ in range(m.get("warm", 2)):
        o = fn(q, k, v, causal=causal)
        del o
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = []
    o = None
    cache = m.get("cache", "repeat")
    qq, kk, vv = q, k, v
    for _ in range(m["reps"]):
        del o
        # What the L2 cache holds when the timed call starts. "repeat" (the scored regime): whatever the previous
        # call on the same tensors left. "cold": nothing, 192 MB are written first. "fresh": the inputs were just
        # written, as a previous layer of a model would leave them.
        if cache in ("cold", "fresh"):
            if "flush" not in _CACHE:
                _CACHE["flush"] = torch.zeros(192 << 20, dtype=torch.uint8, device="cuda")
            if cache == "fresh":
                qq, kk, vv = None, None, None
                _CACHE["flush"].add_(1)
                qq, kk, vv = q.clone(), k.clone(), v.clone()
            else:
                _CACHE["flush"].add_(1)
        torch.cuda._sleep(SPIN_CYCLES)
        e0.record()
        o = fn(qq, kk, vv, causal=causal)
        e1.record()
        e1.synchronize()
        ts.append(e0.elapsed_time(e1))
    out = dict(times_ms=ts, dtype=str(o.dtype), shape=list(o.shape))
    if m.get("save"):
        if o.dtype == torch.bfloat16 and list(o.shape) == [cell["B"], cell["N"], cell["H"], cell["D"]]:
            o.contiguous().view(torch.int16).cpu().numpy().tofile(m["save"])
            out["saved"] = True
        else:
            out["saved"] = False
    if m.get("save_lse"):                    # untimed: one more call that also asks for the log-sum-exp
        r = fn(q, k, v, causal=causal, return_attn_probs=True)
        lse = r[1] if isinstance(r, (tuple, list)) and len(r) > 1 else None
        if lse is not None and list(lse.shape) == [cell["B"], cell["H"], cell["N"]]:
            lse.float().contiguous().cpu().numpy().tofile(m["save_lse"])
            out["saved_lse"] = True
        else:
            out["saved_lse"] = False
    return out


def main():
    pkg = sys.argv[1]
    import torch
    fn = load(pkg)
    if len(sys.argv) > 3 and sys.argv[2] == "--profile":
        m = json.loads(sys.argv[3])
        q, k, v = make_inputs(torch, m["cell"], m.get("seed", 1))
        causal = bool(m["cell"]["causal"])
        for _ in range(2):
            fn(q, k, v, causal=causal)
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        fn(q, k, v, causal=causal)
        torch.cuda.synchronize()
        torch.cuda.profiler.stop()
        return
    reply(dict(ok=True, gpu=torch.cuda.get_device_name(0), torch=torch.__version__, cuda=torch.version.cuda))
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

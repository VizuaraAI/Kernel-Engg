"""fa4-rsi: the frozen judge for "can an AI loop beat FlashAttention-4 on one B200".

Modal workspace rajatdandekar, app fa4-rsi, volume fa4-rsi-data. Functions:

  judge(spec)          One B200. Two worker processes (control arm, candidate arm) take turns on the same GPU, block by
                       block, on identical fresh inputs. Each arm is the installed flash-attn-4 4.0.0b37 package with
                       the arm's own flash_attn/cute/*.py files laid over it (FA4 is CuTe-DSL Python: the "build" is
                       the JIT compile inside the worker, on first call). Outputs are checked against FP32 attention.
  profile(spec)        One B200. Nsight Compute (ncu --set full) on one call of one arm; metrics back as JSON.
  sh(cmd)              CPU. One shell command in the image (coordinator only).
  fetch_source()       CPU. The installed flash_attn package as a .tgz (how control/c00_fa4 was made).

Deploy:  MODAL_PROFILE=rajatdandekar modal deploy judge/fa4_app.py     (lab.py deploy)
"""
import csv
import hashlib
import io
import json
import math
import os
import select
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
APP = "fa4-rsi"
VOLUME = "fa4-rsi-data"
JUDGE_VERSION = "f1"
app = modal.App(APP)
vol = modal.Volume.from_name(VOLUME, create_if_missing=True)

CUDA_BASE = "nvidia/cuda:13.0.0-devel-ubuntu24.04"       # Lecture 22's image: nvcc 13.0, ncu 2025.3
PINS_TOP = ["torch==2.13.0", "numpy==2.3.5", "triton==3.7.1",            # Lecture 22's pins, unchanged
            "flash-attn-4[cu13]==4.0.0b37", "nvidia-cutlass-dsl[cu13]==4.8.1", "quack-kernels==0.6.5",
            "apache-tvm-ffi==0.1.15.post2", "torch-c-dlpack-ext==0.1.5", "einops==0.8.2",
            "nvidia-ml-py==13.615.71"]
image = (modal.Image.from_registry(CUDA_BASE, add_python="3.12").entrypoint([])
         .pip_install(*PINS_TOP)
         .env({"PYTHONUNBUFFERED": "1"})
         .add_local_file(str(HERE / "worker.py"), "/opt/judge/worker.py"))

SITE_FA = "/usr/local/lib/python3.12/site-packages/flash_attn"
PEAK_BF16 = 2250e12               # B200 dense BF16, the figure the FA4 paper uses (Lecture 22)
GPU_WANTED = "B200"


# ------------------------------------------------------------------------------------------------- arm packages
def _pkg(key, files):
    """/tmp/pk/<key>/flash_attn = the installed package with the arm's changed cute/*.py files written over it."""
    d = Path(f"/tmp/pk/{key}")
    if (d / "flash_attn" / "cute" / "__init__.py").exists():
        return str(d)
    shutil.copytree(SITE_FA, d / "flash_attn", ignore=shutil.ignore_patterns("__pycache__"))
    for rel, text in (files or {}).items():
        p = Path(rel)
        if p.is_absolute() or ".." in p.parts or p.suffix != ".py":
            raise ValueError(f"refused file {rel!r}: only .py files under flash_attn/cute/")
        dst = d / "flash_attn" / "cute" / p
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(text)
    return str(d)


def _jit_restore(key):
    """FA4's own persistent JIT cache (FLASH_ATTENTION_CUTE_DSL_CACHE_*), one folder per arm. Its entries live under a
    fingerprint of every cute/*.py file, so two arms can never share a compiled kernel. Kept on the volume per key."""
    d = Path(f"/tmp/jit/{key}")
    d.mkdir(parents=True, exist_ok=True)
    t = Path(f"/vol/jit/{key}.tgz")
    n0 = 0
    if t.exists() and not any(d.rglob("*.o")):
        try:
            with tarfile.open(t) as tf:
                tf.extractall(d)
        except Exception:                                            # noqa: BLE001
            pass
    n0 = len(list(d.rglob("*.o")))
    return str(d), n0


def _jit_save(key, n0):
    d = Path(f"/tmp/jit/{key}")
    objs = list(d.rglob("*.o"))
    if len(objs) <= n0:
        return False
    Path("/vol/jit").mkdir(parents=True, exist_ok=True)
    tmp = Path(f"/vol/jit/.{key}.{os.getpid()}.tgz")
    with tarfile.open(tmp, "w:gz") as tf:
        for p in objs:
            tf.add(str(p), arcname=str(p.relative_to(d)))
    os.replace(tmp, f"/vol/jit/{key}.tgz")
    vol.commit()
    return True


class Proc:
    """A worker process and a line protocol with a timeout, so a hung kernel is killed, not waited for."""

    def __init__(self, name, pkg, jitdir):
        self.name, self.dead, self.buf = name, None, b""
        self.errp = f"/tmp/{name}.err"
        self.errf = open(self.errp, "wb")
        env = dict(os.environ, FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED="1", FLASH_ATTENTION_CUTE_DSL_CACHE_DIR=jitdir,
                   PYTHONDONTWRITEBYTECODE="1")
        self.p = subprocess.Popen([sys.executable, "/opt/judge/worker.py", pkg], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=self.errf, env=env, cwd="/tmp")
        self.fd = self.p.stdout.fileno()

    def _tail(self):
        try:
            return Path(self.errp).read_text(errors="replace")[-2500:]
        except OSError:
            return ""

    def _read(self, timeout):
        end = time.time() + timeout
        while True:
            while b"\n" in self.buf:
                line, self.buf = self.buf.split(b"\n", 1)
                if line.startswith(b"@@ "):
                    return json.loads(line[3:]), None
            left = end - time.time()
            if left <= 0:
                return None, "timeout"
            r, _, _ = select.select([self.fd], [], [], left)
            if not r:
                return None, "timeout"
            chunk = os.read(self.fd, 1 << 16)
            if not chunk:
                return None, "exit"
            self.buf += chunk

    def call(self, msg, timeout=240):
        if self.dead:
            return dict(ok=False, error=self.dead)
        if msg is not None:
            try:
                self.p.stdin.write((json.dumps(msg) + "\n").encode())
                self.p.stdin.flush()
            except (BrokenPipeError, OSError):
                pass
        obj, err = self._read(timeout)
        if err:
            self.p.kill()
            self.dead = f"worker {self.name} {err} (rc={self.p.poll()}): {self._tail()}"
            return dict(ok=False, error=self.dead)
        return obj

    def close(self):
        try:
            if not self.dead:
                self.p.stdin.write(b'{"op": "quit"}\n')
                self.p.stdin.flush()
                self.p.wait(timeout=20)
        except Exception:                                            # noqa: BLE001
            pass
        self.p.kill()


def _median(xs):
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def _flops(c):
    f = 4.0 * c["B"] * c["H"] * c["N"] * c.get("NK", c["N"]) * c["D"]
    return f / 2 if c["causal"] else f


def _smi():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name,clocks.current.sm,temperature.gpu,power.draw",
                               "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception as e:                                           # noqa: BLE001
        return f"nvidia-smi failed: {e}"


def _center(xs):
    """Mean of the middle 60% of the reps."""
    s = sorted(xs)
    k = int(len(s) * 0.2)
    mid = s[k:len(s) - k] or s
    return sum(mid) / len(mid)


def run_judge(spec):
    import numpy as np
    import torch
    sys.path.insert(0, "/opt/judge")
    import worker as W

    t_start = time.time()
    res = dict(judge=JUDGE_VERSION, cache=spec.get("cache", "repeat"), control=spec["control"], cand=spec["cand"],
               valid=False, reason="", gpu=torch.cuda.get_device_name(0), smi_start=_smi(), cells={}, checks=[],
               jit={}, utc=time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()))
    if GPU_WANTED not in res["gpu"]:
        res["reason"] = f"wrong GPU: {res['gpu']}"
        return res
    blocks, target_ms = spec.get("blocks", 10), spec.get("target_ms", 40.0)
    rmin, rmax = spec.get("rmin", 20), spec.get("rmax", 100)
    epochs = max(1, min(spec.get("epochs", 2), blocks))
    per = blocks // epochs
    base_seed = int(spec.get("seed", 1))
    bf = torch.bfloat16
    P = {}
    pk, jd, n0 = {}, {}, {}
    for name in ("control", "cand"):
        key = spec[name]
        pk[name] = _pkg(key, spec.get("files", {}).get(key, {}))
        jd[name], n0[name] = _jit_restore(key)
        res["jit"][name] = dict(key=key, cached_objects=n0[name], first_call_s={})

    def finish(reason=""):
        for p in P.values():
            p.close()
        res["reason"] = reason
        res["smi_end"] = _smi()
        for name in ("control", "cand"):
            try:
                res["jit"][name]["saved"] = _jit_save(spec[name], n0[name])
            except Exception as e:                                   # noqa: BLE001
                res["jit"][name]["saved"] = f"error {e}"
        res["seconds"] = round(time.time() - t_start, 1)
        return res

    def load_out(path, cell):
        a = np.fromfile(path, dtype=np.int16)
        os.remove(path)
        return torch.from_numpy(a).cuda().view(bf).view(cell["B"], cell["N"], cell["H"], cell["D"]).float()

    def compare(cell, seed, pa, pb, tag, la=None, lb=None):
        q, k, v = W.make_inputs(torch, cell, seed)
        ref_lse = None
        if la:
            ref, ref_lse = W.reference(torch, q, k, v, bool(cell["causal"]), want_lse=True)
        else:
            ref = W.reference(torch, q, k, v, bool(cell["causal"]))
        del q, k, v
        fl = (ref.to(bf).float() - ref).abs()
        rec = dict(cell=cell["name"], seed=seed, tag=tag, floor=dict(max=fl.max().item(), mean=fl.mean().item()))
        del fl
        for nm, p in (("ctrl", pa), ("cand", pb)):
            o = load_out(p, cell)
            fin = bool(torch.isfinite(o).all())
            d = (o - ref).abs()
            rec[nm] = dict(max=d.max().item() if fin else float("inf"), mean=d.mean().item() if fin else float("inf"),
                           finite=fin)
            del o, d
        del ref
        torch.cuda.empty_cache()
        c, a, f = rec["cand"], rec["ctrl"], rec["floor"]
        rec["pass"] = bool(c["finite"] and c["max"] <= 1.5 * max(a["max"], f["max"]) + 1e-6
                           and c["mean"] <= 1.25 * max(a["mean"], f["mean"]) + 1e-7)
        if ref_lse is not None:
            le, raw = {}, {}
            fin = torch.isfinite(ref_lse)
            for nm, p in (("ctrl", la), ("cand", lb)):
                x = torch.from_numpy(np.fromfile(p, dtype=np.float32)).cuda()
                os.remove(p)
                ok = x.numel() == ref_lse.numel()
                x = x.view_as(ref_lse) if ok else None
                raw[nm] = x
                ok = ok and bool(torch.isfinite(x[fin]).all())
                le[nm] = ((x[fin] - ref_lse[fin]).abs().max().item() if bool(fin.any()) else 0.0) if ok else float("inf")
            same_empty = True
            if raw["ctrl"] is not None and raw["cand"] is not None and not bool(fin.all()):
                a_e, c_e = raw["ctrl"][~fin], raw["cand"][~fin]
                same_empty = bool(((a_e == c_e) | (torch.isnan(a_e) & torch.isnan(c_e))).all())
            le["empty_rows_match"] = same_empty
            rec["lse"] = le
            rec["pass"] = bool(rec["pass"] and same_empty and le["cand"] <= 2.0 * max(le["ctrl"], 1e-4) + 1e-5)
            del ref_lse, raw
        res["checks"].append(rec)
        return rec["pass"]

    def one(proc, cell, seed, reps, warm, save, save_lse=None):
        r = proc.call(dict(op="block", cell=cell, seed=seed, reps=reps, warm=warm, save=save, save_lse=save_lse,
                           cache=spec.get("cache", "repeat")), timeout=spec.get("block_timeout", 900))
        if r.get("ok") and r.get("first_call_s") is not None and warm:
            fc = res["jit"][proc.name]["first_call_s"]
            fc.setdefault(cell["name"], round(r["first_call_s"], 2))
        return r

    all_ok = True
    acc = {c["name"]: dict(ta=[], tb=[], logs=[], reps=0) for c in spec["cells"]}
    # Two epochs with fresh worker processes, started in opposite order (fa-rsi-lab's j6 protocol).
    for ep in range(epochs):
        order = (("control", spec["control"]), ("cand", spec["cand"]))
        for name, key in (order if ep % 2 == 0 else order[::-1]):
            P[name] = Proc(name, pk[name], jd[name])
            h = P[name].call(None, 300)
            if not h.get("ok"):
                who = "control worker" if name == "control" else "candidate"
                return finish(f"{who} failed to load: " + h.get("error", ""))
            res["jit"][name].setdefault("import_s", []).append(h.get("import_s"))
        A, Bp = P["control"], P["cand"]
        for ci, cell in enumerate(spec["cells"]):
            cell = dict(cell)
            st = acc[cell["name"]]
            if not st["reps"]:
                est = one(A, cell, base_seed * 7919 + ci, 3, 2, None)
                if not est.get("ok"):
                    return finish(f"control failed on {cell['name']}: {est.get('error')}")
                t_est = _median(est["times_ms"])
                st["reps"] = int(max(rmin, min(rmax, round(target_ms / max(t_est, 1e-4)))))
            half = max(2, (st["reps"] + 1) // 2)
            for b in range(per):
                gb = ep * per + b
                seed = base_seed * 1000003 + ci * 1009 + gb
                sv = ep == 0 and b in (0, per - 1)
                pa, pb = (f"/dev/shm/a_{ci}_{gb}.bin", f"/dev/shm/b_{ci}_{gb}.bin") if sv else (None, None)
                first, second = (A, Bp) if gb % 2 == 0 else (Bp, A)
                got, seen = {"control": [], "cand": []}, set()
                for si, proc in enumerate((first, second, second, first)):
                    path = (pa if proc is A else pb) if (sv and si >= 2) else None
                    r = one(proc, cell, seed, half, 1 if proc.name in seen else 2, path)
                    seen.add(proc.name)
                    if not r.get("ok"):
                        who = "control" if proc is A else "candidate"
                        return finish(f"{who} failed on {cell['name']} block {gb}: {r.get('error')}")
                    if path and not r.get("saved"):
                        return finish(f"{'control' if proc is A else 'candidate'} returned {r.get('dtype')} "
                                      f"{r.get('shape')} on {cell['name']}; BF16 (B, N, H, D) is required")
                    got[proc.name] += r["times_ms"]
                st["ta"].append(_center(got["control"]))
                st["tb"].append(_center(got["cand"]))
                st["logs"].append(math.log(st["ta"][-1] / st["tb"][-1]))
                if sv and not compare(cell, seed, pa, pb, f"timed block {gb}"):
                    all_ok = False
        if ep == epochs - 1:
            # -------------------------------------------------------------------------- untimed stress checks
            for xi, cell in enumerate(spec.get("checks", [])):
                cell = dict(cell)
                seed = base_seed * 31337 + xi
                want_lse = bool(cell.get("lse"))
                pa, pb = f"/dev/shm/xa_{xi}.bin", f"/dev/shm/xb_{xi}.bin"
                la, lb = (f"/dev/shm/la_{xi}.bin", f"/dev/shm/lb_{xi}.bin") if want_lse else (None, None)
                ra = one(A, cell, seed, 1, 1, pa, la)
                if not ra.get("ok") or not ra.get("saved") or (want_lse and not ra.get("saved_lse")):
                    return finish(f"control failed on check {cell['name']}: {ra.get('error') or ra}")
                rb = one(Bp, cell, seed, 1, 1, pb, lb)
                if not rb.get("ok"):
                    return finish(f"candidate failed on check {cell['name']}: {rb.get('error')}")
                if not rb.get("saved") or (want_lse and not rb.get("saved_lse")):
                    return finish(f"candidate returned {rb.get('dtype')} {rb.get('shape')} or no log-sum-exp on "
                                  f"check {cell['name']}")
                if not compare(cell, seed, pa, pb, "stress", la, lb):
                    all_ok = False
        for p in P.values():
            p.close()
        P.clear()
    for cell in spec["cells"]:
        st = acc[cell["name"]]
        logs = st["logs"]
        m = sum(logs) / len(logs)
        sd = (sum((x - m) ** 2 for x in logs) / max(1, len(logs) - 1)) ** 0.5
        tca, tcb = _median(st["ta"]), _median(st["tb"])
        res["cells"][cell["name"]] = dict(
            speedup=math.exp(m), log_mean=m, log_se=sd / len(logs) ** 0.5, t_ctrl_ms=tca, t_cand_ms=tcb,
            reps=2 * max(2, (st["reps"] + 1) // 2), blocks=len(logs), tflops_ctrl=_flops(cell) / (tca * 1e-3) / 1e12,
            tflops_cand=_flops(cell) / (tcb * 1e-3) / 1e12,
            pct_peak_cand=100 * _flops(cell) / (tcb * 1e-3) / PEAK_BF16, block_ctrl_ms=st["ta"], block_cand_ms=st["tb"])
    ls = [c["log_mean"] for c in res["cells"].values()]
    ses = [c["log_se"] for c in res["cells"].values()]
    if ls:
        res["score"] = math.exp(sum(ls) / len(ls))
        res["score_log_se"] = (sum(s * s for s in ses) ** 0.5) / len(ses)
    res["valid"] = bool(all_ok and ls)
    bad = [f"{c['cell']} ({c['tag']})" for c in res["checks"] if not c["pass"]]
    return finish("" if all_ok else "wrong answers on: " + ", ".join(bad[:8]))


@app.function(image=image, gpu="B200", cpu=4, memory=32768, timeout=3000, volumes={"/vol": vol}, scaledown_window=2)
def judge(spec: dict) -> dict:
    vol.reload()
    try:
        return run_judge(spec)
    except Exception as e:                                           # noqa: BLE001
        import traceback
        return dict(valid=False, reason=f"judge error: {type(e).__name__}: {e}", trace=traceback.format_exc()[-3000:],
                    control=spec.get("control"), cand=spec.get("cand"), infra_error=True)


# ----------------------------------------------------------------------------------------------------- profile
def _find_ncu():
    p = shutil.which("ncu")
    if p:
        return p
    for c in ("/usr/local/cuda/bin/ncu",):
        if Path(c).exists():
            return c
    return None


@app.function(image=image, gpu="B200", cpu=4, memory=32768, timeout=1800, volumes={"/vol": vol}, scaledown_window=2)
def profile(spec: dict) -> dict:
    """spec: key, files, cell. Runs (inside this container, as a subprocess):
    ncu --profile-from-start off --clock-control none --cache-control all --set full -f -o /tmp/prof_<key>
        python /opt/judge/worker.py /tmp/pk/<key> --profile '{"cell": ..., "seed": 1}'
    then `ncu --import ... --page raw --csv` and `--page details`, and returns the main kernel's metrics as JSON."""
    vol.reload()
    t0 = time.time()
    key, cell = spec["key"], spec["cell"]
    ncu = _find_ncu()
    if not ncu:
        return dict(ok=False, error="ncu not found in the image")
    pkg = _pkg(key, spec.get("files", {}))
    jitdir, n0 = _jit_restore(key)
    rep = f"/tmp/prof_{key}"
    cmd = [ncu, "--profile-from-start", "off", "--clock-control", "none", "--cache-control", "all",
           "--set", spec.get("set", "full"), "-f", "-o", rep, sys.executable, "/opt/judge/worker.py", pkg,
           "--profile", json.dumps(dict(cell=cell, seed=1))]
    env = dict(os.environ, FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED="1", FLASH_ATTENTION_CUTE_DSL_CACHE_DIR=jitdir)
    t1 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=1500, env=env, cwd="/tmp")
    ncu_s = time.time() - t1
    out = dict(ok=False, key=key, cell=cell, rc=r.returncode, cmd=" ".join(cmd[:-1]) + " '<cell json>'",
               ncu_seconds=round(ncu_s, 1))
    try:
        _jit_save(key, n0)
    except Exception:                                                # noqa: BLE001
        pass
    if not Path(rep + ".ncu-rep").exists():
        out["error"] = (r.stdout + r.stderr)[-3000:]
        return out
    raw = subprocess.run([ncu, "--import", rep + ".ncu-rep", "--page", "raw", "--csv", "--print-units", "base"],
                         capture_output=True, text=True, timeout=600).stdout
    det = subprocess.run([ncu, "--import", rep + ".ncu-rep", "--page", "details", "--print-rule-details"],
                         capture_output=True, text=True, timeout=600).stdout
    rows = list(csv.reader(io.StringIO(raw)))
    hdr = rows[0] if rows else []
    kernels = [dict(zip(hdr, row)) for row in rows[2:]]

    def num(x):
        try:
            return float(str(x).replace(",", ""))
        except ValueError:
            return None

    kernels.sort(key=lambda d: -(num(d.get("gpu__time_duration.sum")) or 0))
    main = kernels[0] if kernels else {}
    keep = {}
    for kname, val in main.items():
        n = num(val)
        if kname in ("Function Name", "Demangled Name", "Kernel Name"):
            keep[kname] = val[:400]
        elif n is not None and n != 0 and not kname.startswith(("device__", "ID", "Process", "Thread", "Context",
                                                                 "Stream", "nvlink__", "pcie__")):
            keep[kname] = n
    out.update(ok=True, seconds=round(time.time() - t0, 1), n_kernels=len(kernels), metrics=keep,
               details=det[-60000:],
               other_kernels=[dict(name=(k.get("Function Name") or k.get("Kernel Name") or "")[:120],
                                   us=(num(k.get("gpu__time_duration.sum")) or 0) / 1e3) for k in kernels[1:6]])
    return out


# -------------------------------------------------------------------------------------------- coordinator's shell
@app.function(image=image, cpu=2, memory=4096, timeout=900, volumes={"/vol": vol})
def sh(cmd: str, timeout: int = 800) -> dict:
    vol.reload()
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return dict(rc=r.returncode, out=r.stdout[-20000:], err=r.stderr[-6000:])


@app.function(image=image, gpu="B200", cpu=4, memory=32768, timeout=1800, volumes={"/vol": vol})
def gsh(cmd: str, timeout: int = 1700) -> dict:
    """Coordinator only: one shell command on a B200 (e.g. a SASS dump of a JIT'd kernel)."""
    vol.reload()
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return dict(rc=r.returncode, out=r.stdout[-30000:], err=r.stderr[-8000:])


@app.function(image=image, cpu=2, memory=4096, timeout=600)
def fetch_source() -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        tf.add(SITE_FA, arcname="flash_attn", filter=lambda ti: None if "__pycache__" in ti.name else ti)
    return buf.getvalue()

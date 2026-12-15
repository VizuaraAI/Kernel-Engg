"""fa-rsi: the frozen judge for the "can agents invent a better FlashAttention on H100" study.

Three Modal functions (workspace rajatdandekar, app fa-rsi, volume fa-rsi-data):

  build(files, key)    CPU. Lays the candidate's C++/CUDA files over FlashAttention-3's hopper/ folder at the pinned
                       commit and builds it with FA3's own setup.py, with FA3's own feature switches set so that only
                       the forward pass for BF16, head dimension 128, on sm90 is compiled. The .so goes to the volume.
  judge(spec)          One H100. Two worker processes (control build, candidate build) take turns on the same GPU,
                       block by block, on identical fresh inputs; outputs of the timed calls are checked against
                       attention computed in FP32.
  profile(key, cell)   One H100. Nsight Compute on one call of a build.

Deploy:  MODAL_PROFILE=rajatdandekar modal deploy judge/fa_app.py     (lab.py does this and calls the functions)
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
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
APP = "fa-rsi"
VOLUME = "fa-rsi-data"
JUDGE_VERSION = "j6"
app = modal.App(APP)
vol = modal.Volume.from_name(VOLUME, create_if_missing=True)

CUDA_BASE = "nvidia/cuda:13.0.0-devel-ubuntu24.04"       # the Kernel lectures' image: nvcc 13.0, ncu 2025.3
PINS_ALL = [                                              # the lectures' pins, unchanged
    "torch==2.13.0", "numpy==2.3.5", "triton==3.7.1",
    "filelock==4.1.1", "typing_extensions==4.16.0", "sympy==1.14.0", "mpmath==1.3.0", "networkx==3.7",
    "Jinja2==3.1.6", "MarkupSafe==3.0.4", "fsspec==2026.9.0", "setuptools==84.0.0",
    "cuda-bindings==13.4.4", "cuda-pathfinder==1.8.3", "cuda-toolkit==13.0.3.0",
    "nvidia-cublas==13.1.1.3", "nvidia-cuda-cupti==13.0.85", "nvidia-cuda-nvrtc==13.0.88",
    "nvidia-cuda-runtime==13.0.96", "nvidia-cudnn-cu13==9.20.0.48", "nvidia-cufft==12.0.0.61",
    "nvidia-cufile==1.15.1.6", "nvidia-curand==10.4.0.35", "nvidia-cusolver==12.0.4.66",
    "nvidia-cusparse==12.6.3.3", "nvidia-cusparselt-cu13==0.8.1", "nvidia-nccl-cu13==2.29.7",
    "nvidia-nvjitlink==13.4.92", "nvidia-nvshmem-cu13==3.4.5", "nvidia-nvtx==13.0.85",
]
KERNELS_PIN = "kernels==0.17.2"
UV_CUTOFF = "2026-10-20T00:00:00Z"
HUB_FA3 = "hub:kernels-community/flash-attn3@5c1595fb99d468080bf9a18e760b0e6e5e26dc08"   # Lecture 17's FA3
FA_REPO = "https://github.com/Dao-AILab/flash-attention"
FA_COMMIT = "bb25ba3ce4b1c8df5d4ef6a94807f0d3910599ca"     # "bump version to 3.0.1", 12 Oct 2026
BUILD_TOOLS = ["ninja==1.13.0", "packaging==25.0", "wheel==0.45.1"]

# FA3's own switches (hopper/setup.py). What stays on: forward, BF16, head dimension 128, sm90, clusters.
_OFF = ["BACKWARD", "SPLIT", "PAGEDKV", "APPENDKV", "LOCAL", "SOFTCAP", "PACKGQA", "FP16", "FP8", "VARLEN",
        "HDIM64", "HDIM96", "HDIM192", "HDIM256", "SM80", "HDIMDIFF64", "HDIMDIFF192"]
BUILD_ENV = {"FLASH_ATTENTION_FORCE_BUILD": "TRUE", "NVCC_THREADS": "4", "CC": "gcc", "CXX": "g++",
             **{f"FLASH_ATTENTION_DISABLE_{n}": "TRUE" for n in _OFF}}
ALLOWED_EXT = (".h", ".hpp", ".cu", ".cpp")

image = (modal.Image.from_registry(CUDA_BASE, add_python="3.12").entrypoint([])
         .apt_install("git")
         .pip_install(*PINS_ALL)
         .uv_pip_install(KERNELS_PIN, extra_options=f"--exclude-newer {UV_CUTOFF}")
         .pip_install(*BUILD_TOOLS)
         .run_commands(f"git clone {FA_REPO} /opt/fa && cd /opt/fa && git checkout {FA_COMMIT} "
                       f"&& git submodule update --init csrc/cutlass && git -C /opt/fa rev-parse HEAD")
         .env({"HF_HUB_DISABLE_PROGRESS_BARS": "1"})
         .add_local_file(str(HERE / "worker.py"), "/opt/judge/worker.py"))

PEAK_BF16 = 989.4e12              # NVIDIA's dense BF16 rate for the H100 SXM at 1,830 MHz
GPU_WANTED = "H100"


# ------------------------------------------------------------------------------------------------------- build
@app.function(image=image, cpu=8, memory=24576, timeout=2700, volumes={"/vol": vol})
def build(files: dict, key: str, force: bool = False) -> dict:
    vol.reload()
    bdir = Path("/vol/builds") / key
    meta_p = bdir / "meta.json"
    if meta_p.exists() and not force:
        return {**json.loads(meta_p.read_text()), "cached": True}
    work = Path(f"/tmp/b/{key}")
    shutil.rmtree(work, ignore_errors=True)
    shutil.copytree("/opt/fa/hopper", work / "hopper",
                    ignore=shutil.ignore_patterns("test_*", "benchmark_*", "__pycache__", "build", "*.so"))
    shutil.copy("/opt/fa/README.md", work / "README.md")
    os.symlink("/opt/fa/csrc", work / "csrc")
    for rel, text in files.items():
        p = Path(rel)
        if p.is_absolute() or ".." in p.parts or p.suffix not in ALLOWED_EXT:
            return dict(key=key, ok=False, error_tail=f"refused file {rel!r}: only {ALLOWED_EXT} under hopper/")
        dst = work / "hopper" / p
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(text)
    t0 = time.time()
    try:
        r = subprocess.run([sys.executable, "setup.py", "build_ext", "--inplace"], cwd=work / "hopper",
                           env=dict(os.environ, **BUILD_ENV), capture_output=True, text=True, timeout=2400)
        rc, log = r.returncode, r.stdout + "\n----- stderr -----\n" + r.stderr
    except subprocess.TimeoutExpired as e:
        rc, log = -9, f"build timed out after 2400 s\n{e.stdout or ''}\n{e.stderr or ''}"
    secs = time.time() - t0
    so = sorted((work / "hopper" / "flash_attn_3").glob("_C*.so"))
    ok = rc == 0 and len(so) == 1
    bdir.mkdir(parents=True, exist_ok=True)
    (bdir / "build.log").write_text(log)
    (bdir / "files.json").write_text(json.dumps(files))
    meta = dict(key=key, ok=ok, rc=rc, seconds=round(secs, 1), files=sorted(files), commit=FA_COMMIT,
                judge=JUDGE_VERSION, utc=time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()))
    lines = log.splitlines()
    if ok:
        shutil.copy(so[0], bdir / "_C.abi3.so")
        b = (bdir / "_C.abi3.so").read_bytes()
        meta.update(so_bytes=len(b), so_sha256=hashlib.sha256(b).hexdigest(),
                    resource_usage=[ln.strip()[:300] for ln in lines if "ptxas info" in ln][-24:])
    else:
        errs = [ln[:400] for ln in lines if "error" in ln.lower() and "Werror" not in ln]
        meta["error_tail"] = "\n".join(errs[:40] + ["..."] + [ln[:400] for ln in lines[-25:]])
    meta_p.write_text(json.dumps(meta))
    vol.commit()
    shutil.rmtree(work, ignore_errors=True)
    return meta


# ------------------------------------------------------------------------------------------------------- judge
class Proc:
    """A worker process and a line protocol with a timeout, so a hung kernel is killed, not waited for."""

    def __init__(self, name, pkg):
        self.name, self.dead, self.buf = name, None, b""
        self.errp = f"/tmp/{name}.err"
        self.errf = open(self.errp, "wb")
        self.p = subprocess.Popen([sys.executable, "/opt/judge/worker.py", pkg], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=self.errf)
        self.fd = self.p.stdout.fileno()

    def _tail(self):
        try:
            return Path(self.errp).read_text(errors="replace")[-1500:]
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


def _pkg(key):
    if key.startswith("hub:"):
        return key
    d = Path(f"/tmp/pk/{key}")
    if not (d / "flash_attn_3" / "_C.abi3.so").exists():
        (d / "flash_attn_3").mkdir(parents=True, exist_ok=True)
        shutil.copy("/opt/fa/hopper/flash_attn_interface.py", d / "flash_attn_interface.py")
        for f in Path("/opt/fa/hopper/flash_attn_3").glob("*.py"):
            shutil.copy(f, d / "flash_attn_3" / f.name)
        src = Path("/vol/builds") / key / "_C.abi3.so"
        if not src.exists():
            raise FileNotFoundError(f"no build {key} on the volume")
        shutil.copy(src, d / "flash_attn_3" / "_C.abi3.so")
    return str(d)


def _median(xs):
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def _flops(c):
    f = 4.0 * c["B"] * c["H"] * c["N"] * c["N"] * c["D"]
    return f / 2 if c["causal"] else f


def _smi():
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=name,clocks.current.sm,temperature.gpu,power.draw",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout.strip()
        return o
    except Exception as e:                                           # noqa: BLE001
        return f"nvidia-smi failed: {e}"


def _center(xs):
    """Mean of the middle 60% of the reps: steadier than the median when the clock flips between two levels."""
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
               valid=False, reason="",
               gpu=torch.cuda.get_device_name(0), smi_start=_smi(), cells={}, checks=[],
               utc=time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()))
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

    def finish(reason=""):
        for p in P.values():
            p.close()
        res["reason"] = reason
        res["smi_end"] = _smi()
        res["seconds"] = round(time.time() - t_start, 1)
        return res

    def load_out(path, cell):
        a = np.fromfile(path, dtype=np.int16)
        os.remove(path)
        return torch.from_numpy(a).cuda().view(bf).view(cell["B"], cell["N"], cell["H"], cell["D"]).float()

    def compare(cell, seed, pa, pb, tag, la=None, lb=None):
        """Errors of both arms against FP32, on the outputs the workers just saved. With la and lb (stress checks)
        the log-sum-exp that FlashAttention-3 returns beside the output is compared too."""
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
            fin = torch.isfinite(ref_lse)                 # false only for queries that see no key at all
            for nm, p in (("ctrl", la), ("cand", lb)):
                x = torch.from_numpy(np.fromfile(p, dtype=np.float32)).cuda()
                os.remove(p)
                ok = x.numel() == ref_lse.numel()
                x = x.view_as(ref_lse) if ok else None
                raw[nm] = x
                ok = ok and bool(torch.isfinite(x[fin]).all())
                le[nm] = ((x[fin] - ref_lse[fin]).abs().max().item() if bool(fin.any()) else 0.0) if ok else float("inf")
            same_empty = True                              # on queries with no key the candidate must say what FA3 says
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
        return proc.call(dict(op="block", cell=cell, seed=seed, reps=reps, warm=warm, save=save, save_lse=save_lse,
                              cache=spec.get("cache", "repeat")), timeout=spec.get("block_timeout", 240))

    all_ok = True
    acc = {c["name"]: dict(ta=[], tb=[], logs=[], reps=0) for c in spec["cells"]}
    # Two epochs with fresh worker processes, started in opposite order: whatever a process inherits from being
    # started first or second (it moved the N = 1,024 cell by 1% in A/A runs) is given to each build once.
    for ep in range(epochs):
        order = (("control", spec["control"]), ("cand", spec["cand"]))
        for name, key in (order if ep % 2 == 0 else order[::-1]):
            P[name] = Proc(name, _pkg(key))
            h = P[name].call(None, 300)
            if not h.get("ok"):
                who = "control worker" if name == "control" else "candidate"
                return finish(f"{who} failed to load: " + h.get("error", ""))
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
                # One block: both builds on the same fresh inputs, in the order X Y Y X, so that a clock or
                # temperature drift that is roughly linear over the block cancels. X alternates block by block.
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
            # ------------------------------------------------------------------------ untimed stress checks
            for xi, cell in enumerate(spec.get("checks", [])):
                cell = dict(cell)
                seed = base_seed * 31337 + xi
                pa, pb = f"/dev/shm/xa_{xi}.bin", f"/dev/shm/xb_{xi}.bin"
                la, lb = f"/dev/shm/la_{xi}.bin", f"/dev/shm/lb_{xi}.bin"
                ra = one(A, cell, seed, 1, 0, pa, la)
                if not ra.get("ok") or not ra.get("saved") or not ra.get("saved_lse"):
                    return finish(f"control failed on check {cell['name']}: {ra.get('error')}")
                rb = one(Bp, cell, seed, 1, 0, pb, lb)
                if not rb.get("ok"):
                    return finish(f"candidate failed on check {cell['name']}: {rb.get('error')}")
                if not rb.get("saved") or not rb.get("saved_lse"):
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


@app.function(image=image, gpu="H100!", cpu=4, memory=32768, timeout=2400, volumes={"/vol": vol})
def judge(spec: dict) -> dict:
    vol.reload()
    try:
        return run_judge(spec)
    except Exception as e:                                           # noqa: BLE001
        import traceback
        return dict(valid=False, reason=f"judge error: {type(e).__name__}: {e}", trace=traceback.format_exc()[-3000:],
                    control=spec.get("control"), cand=spec.get("cand"), infra_error=True)


# ----------------------------------------------------------------------------------------------------- profile
NCU_SECTIONS = ["LaunchStats", "Occupancy", "SpeedOfLight", "MemoryWorkloadAnalysis", "ComputeWorkloadAnalysis",
                "WarpStateStats", "SchedulerStats"]
NCU_METRICS = [
    "gpu__time_duration.sum", "dram__bytes_read.sum", "dram__bytes_write.sum", "lts__t_bytes.sum",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed", "sm__cycles_elapsed.avg.per_second",
    "sm__ops_path_tensor_src_bf16_dst_fp32.sum", "sm__inst_executed_pipe_tensor_op_gmma.sum",
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
    "sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active",
    "sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active",
    "sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active",
    "smsp__sass_inst_executed_op_local_st.sum", "smsp__sass_inst_executed_op_local_ld.sum",
    "smsp__sass_inst_executed_op_shared_ld.sum", "smsp__sass_inst_executed_op_shared_st.sum",
    "smsp__inst_executed.sum", "smsp__cycles_active.avg",
    "launch__grid_size", "launch__block_size", "launch__registers_per_thread",
    "launch__shared_mem_per_block_dynamic", "launch__cluster_size",
]


def _find_ncu():
    p = shutil.which("ncu")
    if p:
        return p
    for root in ("/usr/local", "/opt/nvidia"):
        for c in Path(root).glob("**/ncu"):
            if c.is_file() and os.access(c, os.X_OK):
                return str(c)
    return None


@app.function(image=image, gpu="H100!", cpu=4, memory=32768, timeout=1500, volumes={"/vol": vol})
def profile(key: str, cell: dict) -> dict:
    vol.reload()
    t0 = time.time()
    ncu = _find_ncu()
    if not ncu:
        return dict(ok=False, error="ncu not found in the image")
    pkg = _pkg(key)
    rep = f"/tmp/prof_{key}"
    cmd = [ncu, "--profile-from-start", "off", "--clock-control", "none", "--cache-control", "all"]
    for s in NCU_SECTIONS:
        cmd += ["--section", s]
    cmd += ["--metrics", ",".join(NCU_METRICS), "-f", "-o", rep, sys.executable, "/opt/judge/worker.py", pkg,
            "--profile", json.dumps(dict(cell=cell, seed=1))]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=1200)
    out = dict(ok=False, key=key, cell=cell, rc=r.returncode, seconds=None)
    if not Path(rep + ".ncu-rep").exists():
        out["error"] = (r.stdout + r.stderr)[-3000:]
        return out
    raw = subprocess.run([ncu, "--import", rep + ".ncu-rep", "--page", "raw", "--csv", "--print-units", "base"],
                         capture_output=True, text=True, timeout=600).stdout
    rows = list(csv.reader(io.StringIO(raw)))
    hdr = rows[0] if rows else []
    kernels = []
    for row in rows[2:]:
        d = dict(zip(hdr, row))
        kernels.append(d)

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
        if kname in ("Function Name", "Demangled Name"):
            keep[kname] = val[:400]
        elif n is not None and n != 0 and not kname.startswith(("device__", "ID", "Process", "Thread", "Context",
                                                                 "Stream", "nvlink__", "pcie__")):
            keep[kname] = n
    out.update(ok=True, seconds=round(time.time() - t0, 1), n_kernels=len(kernels), metrics=keep,
               other_kernels=[dict(name=(k.get("Function Name") or "")[:120],
                                   us=(num(k.get("gpu__time_duration.sum")) or 0) / 1e3) for k in kernels[1:6]])
    return out


# -------------------------------------------------------------------------------------------- coordinator's shell
@app.function(image=image, cpu=8, memory=24576, timeout=2700, volumes={"/vol": vol})
def sh(cmd: str, timeout: int = 2400) -> dict:
    """Coordinator only: one shell command in the build image, for debugging the judge itself."""
    vol.reload()
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return dict(rc=r.returncode, out=r.stdout[-12000:], err=r.stderr[-6000:])


@app.function(image=image, cpu=4, memory=16384, timeout=900, volumes={"/vol": vol})
def disasm(key: str) -> dict:
    """SASS of a build's kernels (cuobjdump), gzip-compressed, for the evidence folder."""
    import gzip
    vol.reload()
    so = Path("/vol/builds") / key / "_C.abi3.so"
    tool = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
    if not so.exists() or not Path(tool).exists():
        return dict(ok=False, error=f"missing {so if not so.exists() else tool}")
    r = subprocess.run([tool, "-sass", str(so)], capture_output=True, text=True, timeout=800)
    return dict(ok=r.returncode == 0, bytes=len(r.stdout), gz=gzip.compress(r.stdout.encode()), err=r.stderr[-800:])

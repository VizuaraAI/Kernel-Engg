"""fa-rsi-tc: the outer loop's parallel build function (round o2, 14 Dec 2026).

The judge app `fa-rsi` is FROZEN and is not touched by this file. Its judge() races two builds by KEY: it loads
`/vol/builds/<key>/_C.abi3.so` and nothing else about the build. So the build recipe is part of the CANDIDATE, and
this app builds the same pinned FA3 sources with a NEWER CUDA toolchain, writing the result to the same volume under
a key that cannot collide with lab.py's 12-hex keys. The race protocol (judge/fa_app.py judge(), worker.py, specs in
lab.py) stays byte-identical.

What differs from judge/fa_app.py build(), exactly:
  1. the base image: nvidia/cuda:13.5.1-devel-ubuntu24.04 (nvcc/ptxas 13.5, Dec 2026) instead of
     nvidia/cuda:13.0.0-devel-ubuntu24.04 (nvcc/ptxas 13.0, Aug 2025);
  2. the function records nvcc/ptxas --version in meta["toolchain"].
Everything else is copied verbatim: the pip pins (torch 2.13.0 and the lecture pins), the FA3 clone at the pinned
commit bb25ba3 with its cutlass submodule, FA3's own setup.py with the same FLASH_ATTENTION_DISABLE_* switches, the
same CC/CXX, the same meta/build.log/files.json layout on the volume.

Deploy:  MODAL_PROFILE=rajatdandekar modal deploy tools/tc_build.py
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import modal

APP = "fa-rsi-tc"
VOLUME = "fa-rsi-data"
app = modal.App(APP)
vol = modal.Volume.from_name(VOLUME, create_if_missing=True)

TC_BASE = "nvidia/cuda:13.5.1-devel-ubuntu24.04"          # the new toolchain: pushed to Docker Hub 9 Dec 2026
PINS_ALL = [                                              # identical to judge/fa_app.py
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
FA_REPO = "https://github.com/Dao-AILab/flash-attention"
FA_COMMIT = "bb25ba3ce4b1c8df5d4ef6a94807f0d3910599ca"     # the lab's pin, unchanged
BUILD_TOOLS = ["ninja==1.13.0", "packaging==25.0", "wheel==0.45.1"]

_OFF = ["BACKWARD", "SPLIT", "PAGEDKV", "APPENDKV", "LOCAL", "SOFTCAP", "PACKGQA", "FP16", "FP8", "VARLEN",
        "HDIM64", "HDIM96", "HDIM192", "HDIM256", "SM80", "HDIMDIFF64", "HDIMDIFF192"]
BUILD_ENV = {"FLASH_ATTENTION_FORCE_BUILD": "TRUE", "NVCC_THREADS": "4", "CC": "gcc", "CXX": "g++",
             **{f"FLASH_ATTENTION_DISABLE_{n}": "TRUE" for n in _OFF}}
ALLOWED_EXT = (".h", ".hpp", ".cu", ".cpp")

image = (modal.Image.from_registry(TC_BASE, add_python="3.12").entrypoint([])
         .apt_install("git")
         .pip_install(*PINS_ALL)
         .uv_pip_install(KERNELS_PIN, extra_options=f"--exclude-newer {UV_CUTOFF}")
         .pip_install(*BUILD_TOOLS)
         .run_commands(f"git clone {FA_REPO} /opt/fa && cd /opt/fa && git checkout {FA_COMMIT} "
                       f"&& git submodule update --init csrc/cutlass && git -C /opt/fa rev-parse HEAD")
         .env({"HF_HUB_DISABLE_PROGRESS_BARS": "1"}))


def _ver(exe):
    try:
        return subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=30).stdout.strip()[-200:]
    except Exception as e:                                           # noqa: BLE001
        return f"{exe} --version failed: {e}"


@app.function(image=image, cpu=8, memory=24576, timeout=2700, volumes={"/vol": vol})
def build_tc(files: dict, key: str, force: bool = False) -> dict:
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
                judge="j6", utc=time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()),
                toolchain=dict(base=TC_BASE, nvcc=_ver("/usr/local/cuda/bin/nvcc"),
                               ptxas=_ver("/usr/local/cuda/bin/ptxas")))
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

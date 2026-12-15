#!/usr/bin/env python3
"""Compile a candidate tree on Modal with more of FA3's variants switched on than the judge builds
(FP16, FP8, head dims 64 and 256), to catch build breaks outside the judged configuration.

    python3 tools/compile_check.py <tree>
"""
import base64
import json
import os
import sys

os.environ["MODAL_PROFILE"] = "rajatdandekar"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import lab  # noqa: E402
import modal  # noqa: E402

OFF = ["BACKWARD", "SPLIT", "PAGEDKV", "APPENDKV", "LOCAL", "SOFTCAP", "PACKGQA", "VARLEN", "HDIM96", "HDIM192",
       "SM80", "HDIMDIFF64", "HDIMDIFF192"]

REMOTE = r'''
import json, os, shutil, subprocess, time
work = "/tmp/compile_check"
shutil.rmtree(work, ignore_errors=True)
os.makedirs(work)
shutil.copytree("/opt/fa/hopper", work + "/hopper")
shutil.copy("/opt/fa/README.md", work + "/README.md")
os.symlink("/opt/fa/csrc", work + "/csrc")
for rel, text in json.load(open("/vol/builds/" + KEY + "/files.json")).items():
    p = os.path.join(work, "hopper", rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    open(p, "w").write(text)
env = dict(os.environ, FLASH_ATTENTION_FORCE_BUILD="TRUE", NVCC_THREADS="8", CC="gcc", CXX="g++",
           **{"FLASH_ATTENTION_DISABLE_" + n: "TRUE" for n in OFF})
t0 = time.time()
r = subprocess.run(["python", "setup.py", "build_ext", "--inplace"], cwd=work + "/hopper", env=env,
                   capture_output=True, text=True)
log = r.stdout + r.stderr
errs = [l for l in log.splitlines() if "error" in l.lower() and "Werror" not in l][:30]
print("rc", r.returncode, "seconds", round(time.time() - t0))
print("\n".join(errs))
print([f for f in os.listdir(work + "/hopper/flash_attn_3") if f.endswith(".so")])
'''


def main():
    files, key = lab.pack(sys.argv[1])
    code = "KEY = %r\nOFF = %r\n" % (key, OFF) + REMOTE    # the build step saved files.json on the volume
    sh = modal.Function.from_name("fa-rsi", "sh")
    r = sh.remote("python - <<'PY'\n" + code + "\nPY", 2600)
    print(key)
    print(r["out"][-6000:])
    print(r["err"][-2000:])


if __name__ == "__main__":
    main()

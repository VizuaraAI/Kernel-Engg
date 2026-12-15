"""Cold compile time of an entry file, the way the judge pays it (coordinator's tool).

The judge's run has 10 minutes in all, compiling included, and it starts with no compile cache. This imports the file
in the judge's image with empty extension, Triton and home caches (not the shared /cache volume), times every
load_inline call, then times prepare() (quack's CuTe-DSL JIT happens there) and one call of every scored shape.

    MODAL_PROFILE=rajatdandekar python3 harness/compile_time.py r15_round3

Writes results/compile_<stamp>_<name>.json.
"""

import json
import os
import sys
import time

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from judge import IMAGE, ROOT  # noqa: E402

image = (
    modal.Image.from_registry(IMAGE)
    .env({"TORCH_CUDA_ARCH_LIST": "9.0"})
    .add_local_dir(os.path.join(ROOT, "problem"), "/okc/problem")
    .add_local_dir(os.path.join(ROOT, "kernels"), "/okc/kernels")
    .add_local_python_source("judge")
)
app = modal.App("okc-bf16-proj-compile-time", image=image)


@app.function(gpu="H200", timeout=1800)
def cold(name):
    import importlib.util
    import tempfile

    tmp = tempfile.mkdtemp()
    for var, sub in (("TORCH_EXTENSIONS_DIR", "ext"), ("TRITON_CACHE_DIR", "triton"), ("HOME", "home"),
                     ("XDG_CACHE_HOME", "xdg"), ("CUTE_DSL_CACHE_DIR", "cute")):
        os.environ[var] = os.path.join(tmp, sub)
        os.makedirs(os.environ[var], exist_ok=True)
    import torch
    import torch.utils.cpp_extension as ce

    sys.path.insert(0, "/okc/problem")
    import reference

    rec = {"name": name, "cpus": os.cpu_count(), "modules": []}
    orig = ce.load_inline

    def timed(*a, **k):
        t = time.time()
        mod = orig(*a, **k)
        rec["modules"].append({"name": k.get("name", a[0] if a else "?"), "s": round(time.time() - t, 1)})
        print(f"  load_inline {rec['modules'][-1]['name']}: {rec['modules'][-1]['s']} s", flush=True)
        return mod

    ce.load_inline = timed
    weights = reference.generate_weights(reference.WEIGHTS_SEED)
    t0 = time.time()
    spec = importlib.util.spec_from_file_location("entry", f"/okc/kernels/{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rec["import_s"] = round(time.time() - t0, 1)
    print(f"import (all module-level compiles): {rec['import_s']} s", flush=True)
    t1 = time.time()
    state = mod.prepare({k: v.clone() for k, v in weights.items()})
    torch.cuda.synchronize()
    rec["prepare_s"] = round(time.time() - t1, 1)
    print(f"prepare(): {rec['prepare_s']} s", flush=True)
    t2 = time.time()
    bench = json.load(open("/okc/problem/benchmarks.json"))["benchmarks"]
    for s in bench:            # first call of every scored shape (any lazy JIT a path does on first use)
        data = reference.generate_input(s["m"], s["layer"], s["seed"])
        mod.kernel_fn(data, state)
    torch.cuda.synchronize()
    rec["first_calls_s"] = round(time.time() - t2, 1)
    rec["total_s"] = round(time.time() - t0, 1)
    print(f"first call of {len(bench)} shapes: {rec['first_calls_s']} s; total {rec['total_s']} s on {rec['cpus']} CPUs",
          flush=True)
    return rec


def main(argv):
    name = argv[0]
    with modal.enable_output(), app.run():
        rec = cold.remote(name)
    out = os.path.join(ROOT, "results", f"compile_{time.strftime('%Y%m%d_%H%M%S')}_{name.replace('/', '_')}.json")
    json.dump(rec, open(out, "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1:])

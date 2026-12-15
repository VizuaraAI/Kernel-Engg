"""Fold an entry's load_inline modules into one parallel build per flag set (coordinator's tool).

    python3 kernels/fold.py r15_round3            # writes kernels/r15f_round3.py

Why: a judge run has 10 minutes in all, compiling included, and every load_inline module compiles on its own, one
after another (r15: 9 modules, 50-80 s each cold on Modal's 17 CPUs; its real job took 442 s). In the folded file every
`x = load_inline(...)` statement registers its module instead, and the last line of the file compiles all of them with
one torch.utils.cpp_extension.load() per set of CUDA flags: each module's CUDA in its own .cu file, so ninja compiles
them in parallel, and inside its own C++ namespace, so two modules can define the same name. Each module variable
becomes a proxy whose attribute f is that module's function f. Nothing else in the entry changes (asserted).
"""

import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

HELPER = '''
# ---- coordinator (kernels/fold.py): each load_inline module below is registered here, and the last line of the file
# compiles all of them with one torch.utils.cpp_extension.load() per set of CUDA flags, each module's CUDA in its own
# .cu file (ninja compiles them in parallel; a run's 10 minutes include compiling) and its own C++ namespace. A module
# variable is a proxy: its attribute f is that module's function f in the folded build.
import hashlib as _okc_hashlib

import torch.utils.cpp_extension as _okc_ce

_OKC_FOLD = []


class _OkcFoldModule:
    def __init__(self, i):
        self._okc_i = i

    def __getattr__(self, attr):
        if attr.startswith("__") or attr == "_okc_i":
            raise AttributeError(attr)
        rec = _OKC_FOLD[self._okc_i]
        if rec["built"] is None:
            _okc_fold_build()
        fn = getattr(rec["built"], rec["prefix"] + attr)
        setattr(self, attr, fn)
        return fn


def _okc_fold_add(name, cpp_sources, cuda_sources=None, functions=None, extra_cuda_cflags=None, verbose=False):
    assert isinstance(cpp_sources, str) and isinstance(cuda_sources, str) and functions, name
    lines = cuda_sources.split("\\n")
    k = 0
    while k < len(lines) and (not lines[k].strip() or lines[k].lstrip().startswith(("#", "//"))):
        k += 1
    assert not any(ln.lstrip().startswith("#include") for ln in lines[k:]), f"{name}: an #include after code"
    _OKC_FOLD.append({"name": name, "cpp": cpp_sources, "pre": "\\n".join(lines[:k]), "body": "\\n".join(lines[k:]),
                      "functions": list(functions), "flags": tuple(extra_cuda_cflags or ()), "built": None})
    return _OkcFoldModule(len(_OKC_FOLD) - 1)


def _okc_write(path, text):
    w = getattr(_okc_ce, "_maybe_write", None)     # torch's own writer (rewrites only on change), as load_inline uses
    if w is not None:
        return w(path, text)
    with open(path, "w") as f:
        f.write(text)


def _okc_fold_build():
    groups = {}
    for i, rec in enumerate(_OKC_FOLD):
        if rec["built"] is None:
            groups.setdefault(rec["flags"], []).append(i)
    for flags, idx in groups.items():
        key = _okc_hashlib.sha1(repr([(flags, _OKC_FOLD[i]["name"], _OKC_FOLD[i]["cpp"], _OKC_FOLD[i]["pre"],
                                       _OKC_FOLD[i]["body"], _OKC_FOLD[i]["functions"]) for i in idx]).encode())
        key = key.hexdigest()[:10]
        name = f"okc_fold_{key}"
        bdir = _okc_ce._get_build_directory(name, False)
        main, binds, srcs = ["#include <torch/extension.h>"], [], []
        for i in idx:
            rec, ns = _OKC_FOLD[i], f"okcf_{key}_{i}"
            rec["prefix"] = f"m{i}_"
            main.append(f"namespace {ns} {{\\n{rec['cpp']}\\n}}")
            binds += [f'    m.def("m{i}_{f}", torch::wrap_pybind_function({ns}::{f}), "{f}");' for f in rec["functions"]]
            cu = os.path.join(bdir, f"m{i}_{rec['name']}.cu")
            _okc_write(cu, "#include <torch/types.h>\\n#include <cuda.h>\\n#include <cuda_runtime.h>\\n"
                                 + rec["pre"] + f"\\nnamespace {ns} {{\\n" + rec["body"] + f"\\n}}  // namespace {ns}\\n")
            srcs.append(cu)
        main.append("PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\\n" + "\\n".join(binds) + "\\n}")
        cpp = os.path.join(bdir, "main.cpp")
        _okc_write(cpp, "\\n".join(main) + "\\n")
        mod = _okc_ce.load(name, [cpp] + srcs, extra_cuda_cflags=list(flags), build_directory=bdir, verbose=False)
        for i in idx:
            _OKC_FOLD[i]["built"] = mod
'''

ANCHOR = "from torch.utils.cpp_extension import load_inline\n"
FOOTER = "\n\n_okc_fold_build()   # coordinator (kernels/fold.py): compile every registered module now, in parallel\n"


def fold(src):
    assert src.startswith("# okc: problem=muse_bf16_proj\n")
    assert src.count(ANCHOR) == 1, "the import of load_inline must appear exactly once"
    calls = len(re.findall(r"\bload_inline\(", src))
    out, n = re.subn(r"^(\w+)(\s*=\s*)load_inline\(", r"\1\2_okc_fold_add(", src, flags=re.M)
    assert n == calls, f"{calls - n} load_inline calls are not module-level `x = load_inline(` statements"
    p = out.index('"""')
    q = out.index('"""', p + 3)
    note = ("Folded by kernels/fold.py: every load_inline module compiles in one parallel build per set of CUDA flags at\n"
            "the end of the file, each in its own .cu file and C++ namespace; the code is otherwise the entry's.\n")
    out = out[:q] + note + out[q:]
    out = out.replace(ANCHOR, ANCHOR + HELPER, 1)
    return out.rstrip("\n") + "\n" + FOOTER, n


def main(argv):
    name = argv[0]
    src = open(os.path.join(HERE, name + ".py")).read()
    out, n = fold(src)
    stem = re.sub(r"^(r\d+)", r"\1f", name)
    assert stem != name, "entry names start with r<N>"
    path = os.path.join(HERE, stem + ".py")
    compile(out, path, "exec")
    open(path, "w").write(out)
    print(f"wrote {path}: {n} load_inline modules folded")


if __name__ == "__main__":
    main(sys.argv[1:])

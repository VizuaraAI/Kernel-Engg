"""Run a harness tool against a snapshot of the named entry files (coordinator's tool).

    MODAL_PROFILE=rajatdandekar python3 harness/coord_snap.py judge r15f_round3 r15_round3 --pairs 15
    MODAL_PROFILE=rajatdandekar python3 harness/coord_snap.py check_entry r15f_round3
    MODAL_PROFILE=rajatdandekar python3 harness/coord_snap.py compile_time r15f_round3

The harness mounts all of kernels/ into each run, and a launch dies at the mount when a researcher saves a file under
kernels/lab/ meanwhile ("... was modified during build process"). Entry files are self-contained, so this copies only
the named kernels/<name>.py files (top-level entries or lab/<you>/<file>) into a temporary folder and mounts that
folder as /okc/kernels instead. Researchers can use it for their own runs too. Names not under kernels/ are looked up
in staging/ (the coordinator's trial merges, kept outside kernels/ so writing them cannot kill anyone's mount).
"""

import importlib
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)


def src_of(name):
    """kernels/<name>.py, else staging/<name>.py, else None."""
    return next((p for p in (os.path.join(ROOT, d, name + ".py") for d in ("kernels", "staging")) if os.path.exists(p)), None)


def main(argv):
    tool, args = argv[0], argv[1:]
    assert tool in ("judge", "check_entry", "compile_time"), tool
    snap = tempfile.mkdtemp(prefix="okc_snap_")
    names = [a for a in args if not a.startswith("-") and src_of(a)]
    assert names, "no entry file named"
    for n in names:              # lab/<you>/<file> names keep their folders inside the snapshot
        dst = os.path.join(snap, n + ".py")
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy(src_of(n), dst)
    print(f"snapshot {snap}: {', '.join(names)}", flush=True)

    import modal
    orig = modal.Image.add_local_dir

    def add_local_dir(self, local_path, remote_path, *a, **k):
        if remote_path == "/okc/kernels":
            local_path = snap
        return orig(self, local_path, remote_path, *a, **k)

    modal.Image.add_local_dir = add_local_dir
    importlib.import_module(tool).main(args)


if __name__ == "__main__":
    main(sys.argv[1:])

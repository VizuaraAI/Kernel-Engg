"""The ladder below the megakernel: the same decode step run by plain PyTorch, by torch.compile, and by
torch.compile with CUDA graphs. Same model, same StaticCache, same call as MegaBake's benchmark
(benchmarks/full_model.py decode_setup), so the rows can sit beside its inductor and megabake rows.

    python /lab/ladder.py --model HuggingFaceTB/SmolLM-135M --out $OUT/ladder.json
"""
import argparse
import gc
import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, "/opt/megabake")
sys.path.insert(0, "/opt/megabake/src")
from benchmarks.full_model import decode_capacity, decode_setup  # noqa: E402
from benchmarks.measure import kernel_trace  # noqa: E402

WARMUP, SAMPLES = 8, 40
CALLS = WARMUP + 2 * SAMPLES + 2


def measure(name, call, trace_dir):
    it = iter(range(CALLS))
    for _ in range(WARMUP):
        call(next(it))
    torch.cuda.synchronize()
    synced = []
    for _ in range(SAMPLES):
        torch.cuda.synchronize()
        t = time.perf_counter()
        call(next(it))
        torch.cuda.synchronize()
        synced.append((time.perf_counter() - t) * 1e6)
    gc.collect()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(SAMPLES):
        call(next(it))
    torch.cuda.synchronize()
    pipelined = (time.perf_counter() - t) * 1e6 / SAMPLES
    trace = kernel_trace(lambda: call(next(it)), trace_dir / f"{name}.json")
    names = {}
    for k in trace["kernel_names"]:
        names[k] = names.get(k, 0) + 1
    top = sorted(names.items(), key=lambda kv: -kv[1])[:25]
    return {
        "complete_call_us": statistics.median(synced),
        "pipelined_call_us": pipelined,
        "launch_count": trace["launch_count"],
        "kernel_duration_us": trace["kernel_duration_us"],
        "kernel_span_us": trace["kernel_span_us"],
        "distinct_kernels": len(names),
        "top_kernels": top,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--attention", default="sdpa")
    ap.add_argument("--context", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    trace_dir = args.out.parent / "ladder_traces" / args.model.replace("/", "--")
    rows = {}
    for rung, mode in (("eager", None), ("compile", "default"), ("compile_cudagraph", "reduce-overhead")):
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()
        setup = decode_setup(args.model, None, args.attention, args.context, decode_capacity(args.context, CALLS), 1, CALLS)
        model = setup.model
        fn = model if mode is None else torch.compile(model, fullgraph=True, mode=mode)

        def call(i, fn=fn, setup=setup, graph=(mode == "reduce-overhead")):
            if graph:
                torch.compiler.cudagraph_mark_step_begin()
            out = fn(**setup.call_kwargs(i))
            return out.logits

        try:
            with torch.no_grad():
                started = time.perf_counter()
                setup.reset()
                call(0)
                call(0)
                torch.cuda.synchronize()
                compile_s = time.perf_counter() - started
                setup.reset()
                row = measure(rung, call, trace_dir)
            row["first_two_calls_s"] = compile_s
        except Exception as error:  # noqa: BLE001
            import traceback

            traceback.print_exc()
            row = {"error": f"{type(error).__name__}: {str(error)[:400]}"}
        rows[rung] = row
        print(rung, json.dumps({k: v for k, v in row.items() if k != "top_kernels"}), flush=True)
        del setup, model, fn
    report = {"model": args.model, "attention": args.attention, "context": args.context, "gpu": torch.cuda.get_device_name(),
              "torch": torch.__version__, "samples": SAMPLES, "rungs": rows}
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    print("wrote", args.out)


if __name__ == "__main__":
    main()

"""
Modal Baseline Benchmark for Qwen/Qwen4-35B-A3B on NVIDIA H100 (80GB) & B200 (192GB).

Measures single-user (B=1) and multi-user (B=10, B=32) autoregressive decode baselines:
  - Latency (ms/token), Throughput (tok/s total & per user)
  - Analytical & Empirical Arithmetic Intensity (FLOPs / Byte)
  - Realized Model FLOPs Utilization (MFU %) vs. GPU dense BF16/FP8 peak
  - Achieved HBM Bandwidth (GB/s) & % of peak HBM3/HBM3e bandwidth

Disclaimer:
  This baseline intentionally isolates raw model/kernel execution (stock PyTorch / vLLM
  single-step decode) without serving-level scheduling tricks (continuous batching,
  speculative decoding, chunked prefill). Inference engineering and kernel engineering
  are complementary — lowering the per-token kernel memory floor multiplies every
  serving-level optimization stacked on top.

Usage:
  modal run capstone/benchmark_qwen4_modal.py::benchmark --gpu H100
  modal run capstone/benchmark_qwen4_modal.py::benchmark --gpu B200
  modal run capstone/benchmark_qwen4_modal.py::benchmark --gpu H100 --batches 1,10,32 --model Qwen/Qwen4-35B-A3B-FP8
"""

import json
import math
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"

app = modal.App("capstone-qwen4-baseline")

# Persistent volume to cache Hugging Face weights across H100 & B200 runs
hf_cache = modal.Volume.from_name("qwen4-hf-cache", create_if_missing=True)

image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.0-devel-ubuntu22.04",
        add_python="3.12",
    )
    .entrypoint([])
    .pip_install(
        "torch",
        "transformers>=5.20.0",
        "accelerate",
        "huggingface_hub",
        "hf_xet",
        "tiktoken",
        "pillow",
        "numpy",
    )
    .env({
        "HF_HOME": "/hf_cache",
        "HF_HUB_ENABLE_HF_TRANSFER": "0",
    })
)

# -----------------------------------------------------------------------------
# Hardware Specs (Dense Tensor Core Peak & HBM Bandwidth)
# Note: NVIDIA's datacenter Blackwell SKU available on Modal is B200 (192 GB HBM3e).
# -----------------------------------------------------------------------------
GPU_SPECS = {
    "H100": {
        "name": "NVIDIA H100 SXM5 80GB",
        "bf16_tflops_dense": 989.5,      # Dense BF16 Tensor Core peak (1,979 TFLOPs with 2:4 sparsity)
        "fp8_tflops_dense": 1979.0,      # Dense FP8 Tensor Core peak
        "hbm_bw_gbps": 3350.0,           # 3.35 TB/s HBM3
        "hbm_gb": 80,
        "sram_kb_per_sm": 228,
        "sms": 132,
    },
    "B200": {
        "name": "NVIDIA B200 SXM 192GB",
        "bf16_tflops_dense": 2250.0,     # Dense BF16 Tensor Core peak (4,500 TFLOPs with 2:4 sparsity)
        "fp8_tflops_dense": 4500.0,      # Dense FP8 Tensor Core peak
        "fp4_tflops_dense": 9000.0,      # Dense NVFP4 Tensor Core peak
        "hbm_bw_gbps": 8000.0,           # 8.0 TB/s HBM3e
        "hbm_gb": 192,
        "sram_kb_per_sm": 256,
        "sms": 160,
    },
}

# -----------------------------------------------------------------------------
# Qwen/Qwen4-35B-A3B Architectural Parameters (from official HF config.json)
#   - 40 layers: 30 Gated DeltaNet (linear_attention) + 10 Qwen Sparse Attention (full_attention)
#   - hidden_size=2048, vocab_size=248320, hc_count=4 (mHC 4-branch residual mixing)
#   - Sparse MoE: 256 routed experts (top-8) + 1 shared expert, intermediate_size=512
#   - Active parameters per token: ~3.8B
# -----------------------------------------------------------------------------
QWEN4_ACTIVE_PARAMS_B = 3.8
QWEN4_NUM_EXPERTS = 256
QWEN4_TOP_K = 8
QWEN4_SHARED_AND_ATTN_PARAMS_B = 2.80  # Non-routed active params (DeltaNet, QSA, shared expert, mHC, lm_head)
QWEN4_ROUTED_PER_TOKEN_B = 1.00        # 8 routed experts (~0.125B/expert -> 256 experts = 32.0B; 32.0 + 2.8 = 34.8B ~ 35B)


def estimate_step_metrics(batch_size: int, bytes_per_param: float, gpu_key: str, step_ms: float | None = None):
    """
    Compute exact decode-step FLOPs, expected MoE weight bytes moved, Arithmetic Intensity,
    and (if step_ms is provided) realized MFU % and achieved HBM bandwidth (GB/s).

    For a 256-expert top-8 MoE serving B concurrent users, the expected number of distinct
    routed experts activated per layer is:
        E_unique(B) = 256 * (1 - (1 - 8/256)^B)
    This captures why MoE decode stays memory-bound even as batch size grows from B=1 to B=10!
    """
    spec = GPU_SPECS[gpu_key]
    flops_per_step = 2.0 * (QWEN4_ACTIVE_PARAMS_B * 1e9) * batch_size

    # Expected unique experts activated across B users (coupon-collector formula)
    p_not_picked = (1.0 - QWEN4_TOP_K / QWEN4_NUM_EXPERTS) ** batch_size
    expected_unique_experts = QWEN4_NUM_EXPERTS * (1.0 - p_not_picked)
    params_per_expert_b = QWEN4_ROUTED_PER_TOKEN_B / QWEN4_TOP_K

    active_weight_params_b = QWEN4_SHARED_AND_ATTN_PARAMS_B + expected_unique_experts * params_per_expert_b
    weight_bytes = active_weight_params_b * 1e9 * bytes_per_param

    arithmetic_intensity = flops_per_step / weight_bytes  # FLOPs / Byte
    peak_tflops = spec["fp8_tflops_dense"] if bytes_per_param <= 1.0 else spec["bf16_tflops_dense"]
    ridge_point = (peak_tflops * 1e12) / (spec["hbm_bw_gbps"] * 1e9)
    theoretical_roofline_mfu_pct = min(100.0, 100.0 * arithmetic_intensity / ridge_point)
    theoretical_sol_ms = (weight_bytes / (spec["hbm_bw_gbps"] * 1e9)) * 1e3

    out = {
        "batch_size": batch_size,
        "expected_unique_experts": round(expected_unique_experts, 1),
        "flops_per_step_gflops": round(flops_per_step / 1e9, 2),
        "weight_traffic_gb": round(weight_bytes / 1e9, 3),
        "arithmetic_intensity_flops_per_byte": round(arithmetic_intensity, 2),
        "ridge_point_flops_per_byte": round(ridge_point, 1),
        "theoretical_roofline_mfu_pct": round(theoretical_roofline_mfu_pct, 3),
        "theoretical_sol_step_ms": round(theoretical_sol_ms, 3),
        "theoretical_sol_tok_s_per_user": round(1000.0 / theoretical_sol_ms, 1),
    }

    if step_ms is not None and step_ms > 0:
        achieved_tflops = (flops_per_step / (step_ms * 1e-3)) / 1e12
        realized_mfu_pct = 100.0 * achieved_tflops / peak_tflops
        achieved_bw_gbps = (weight_bytes / (step_ms * 1e-3)) / 1e9
        bw_util_pct = 100.0 * achieved_bw_gbps / spec["hbm_bw_gbps"]
        out.update({
            "measured_step_ms": round(step_ms, 3),
            "tok_s_per_user": round(1000.0 / step_ms, 2),
            "tok_s_total": round(1000.0 * batch_size / step_ms, 2),
            "achieved_tflops": round(achieved_tflops, 2),
            "realized_mfu_pct": round(realized_mfu_pct, 3),
            "achieved_hbm_bw_gbps": round(achieved_bw_gbps, 1),
            "hbm_bw_util_pct": round(bw_util_pct, 1),
        })
    return out


def _run_benchmark_impl(
    gpu_key: str,
    model_id: str,
    batch_sizes: list[int],
    ctx_len: int,
    warmup_steps: int,
    timed_steps: int,
) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    spec = GPU_SPECS[gpu_key]
    is_fp8 = "fp8" in model_id.lower()
    bytes_per_param = 1.0 if is_fp8 else 2.0

    print(f"=== Qwen4 Baseline on {spec['name']} | Model: {model_id} ===", flush=True)
    print(f"CUDA device: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB", flush=True)

    t0 = time.time()
    load_kwargs = dict(
        dtype="auto" if is_fp8 else torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    try:
        model = AutoModelForImageTextToText.from_pretrained(model_id, **load_kwargs)
    except Exception as e:
        print(f"AutoModelForImageTextToText fallback ({e}); trying AutoModelForCausalLM...", flush=True)
        model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    model.eval()
    vram_gb = torch.cuda.memory_allocated() / 1e9
    print(f"Model loaded in {time.time() - t0:.1f}s | Allocated VRAM: {vram_gb:.2f} GB", flush=True)

    rows = []
    with torch.inference_mode():
        for B in batch_sizes:
            # Prefill a synthetic prompt of length `ctx_len` to populate KV & DeltaNet states
            input_ids = torch.randint(100, 10000, (B, ctx_len), device="cuda", dtype=torch.long)
            out = model(input_ids=input_ids, use_cache=True)
            past_key_values = out.past_key_values
            next_token = out.logits[:, -1:, :].argmax(dim=-1)
            torch.cuda.synchronize()

            # Warmup decode steps
            for _ in range(warmup_steps):
                out = model(input_ids=next_token, past_key_values=past_key_values, use_cache=True)
                past_key_values = out.past_key_values
                next_token = out.logits[:, -1:, :].argmax(dim=-1)
            torch.cuda.synchronize()

            # Timed decode steps via CUDA events
            step_times_ms = []
            for _ in range(timed_steps):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                out = model(input_ids=next_token, past_key_values=past_key_values, use_cache=True)
                past_key_values = out.past_key_values
                next_token = out.logits[:, -1:, :].argmax(dim=-1)
                end.record()
                end.synchronize()
                step_times_ms.append(start.elapsed_time(end))

            step_times_ms.sort()
            median_ms = step_times_ms[len(step_times_ms) // 2]
            metrics = estimate_step_metrics(B, bytes_per_param, gpu_key, step_ms=median_ms)
            rows.append(metrics)

            print(
                f"  B={B:>2} | {metrics['measured_step_ms']:>7.2f} ms/tok | "
                f"{metrics['tok_s_per_user']:>6.1f} tok/s/user ({metrics['tok_s_total']:>7.1f} total) | "
                f"AI={metrics['arithmetic_intensity_flops_per_byte']:>5.2f} F/B | "
                f"MFU={metrics['realized_mfu_pct']:>6.3f}% | "
                f"HBM={metrics['achieved_hbm_bw_gbps']:>6.1f} GB/s ({metrics['hbm_bw_util_pct']:>4.1f}%)",
                flush=True,
            )

            del past_key_values, out, input_ids
            torch.cuda.empty_cache()

    return {
        "gpu_key": gpu_key,
        "gpu_spec": spec,
        "model_id": model_id,
        "precision": "FP8" if is_fp8 else "BF16",
        "ctx_len": ctx_len,
        "warmup_steps": warmup_steps,
        "timed_steps": timed_steps,
        "results": rows,
    }


@app.function(image=image, gpu="H100", volumes={"/hf_cache": hf_cache}, timeout=1800)
def _bench_h100(model_id: str, batch_sizes: list[int], ctx_len: int, warmup_steps: int, timed_steps: int):
    res = _run_benchmark_impl("H100", model_id, batch_sizes, ctx_len, warmup_steps, timed_steps)
    hf_cache.commit()
    return res


@app.function(image=image, gpu="B200", volumes={"/hf_cache": hf_cache}, timeout=1800)
def _bench_b200(model_id: str, batch_sizes: list[int], ctx_len: int, warmup_steps: int, timed_steps: int):
    res = _run_benchmark_impl("B200", model_id, batch_sizes, ctx_len, warmup_steps, timed_steps)
    hf_cache.commit()
    return res


@app.local_entrypoint()
def benchmark(
    gpu: str = "H100",
    model: str = "",
    batches: str = "1,10,32",
    ctx_len: int = 1024,
    warmup: int = 10,
    steps: int = 30,
):
    """Run Qwen4-35B-A3B baseline on Modal H100 or B200 and save JSON results locally."""
    gpu_key = gpu.upper()
    if gpu_key not in ("H100", "B200"):
        raise SystemExit("Choose --gpu H100 or --gpu B200")

    # Default to FP8 on H100 (80GB VRAM) and native BF16 on B200 (192GB VRAM)
    model_id = model or ("Qwen/Qwen4-35B-A3B-FP8" if gpu_key == "H100" else "Qwen/Qwen4-35B-A3B")
    batch_list = [int(x.strip()) for x in batches.split(",") if x.strip()]

    worker = _bench_h100 if gpu_key == "H100" else _bench_b200
    payload = worker.remote(model_id, batch_list, ctx_len, warmup, steps)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"qwen4_baseline_{gpu_key.lower()}.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nSaved baseline metrics to {out_path}")

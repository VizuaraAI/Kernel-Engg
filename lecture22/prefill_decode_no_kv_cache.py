"""
Demonstrates autoregressive LLM inference WITHOUT a KV cache (`use_cache=False`).

Without a KV cache, there is no separate lightweight decode phase:
at every generation step, the entire sequence (prompt + all previously generated
tokens) must be fed back into the model from scratch, recomputing K and V for
all prior tokens over and over.

Compare this with `prefill_decode.py` (which uses `past_key_values` so each
decode step only processes a single token of shape `(1, 1)`).
"""

import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


@torch.inference_mode()
def generate_without_kv_cache(
    model_name: str = "gpt2",
    prompt: str = "In GPU kernel engineering, prefill and decode are",
    max_new_tokens: int = 20,
) -> None:
    device = get_device()
    print(f"Loading model '{model_name}' on {device}...")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
    model.eval()

    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    input_ids = inputs["input_ids"]           # shape: (1, prompt_len)
    attention_mask = inputs["attention_mask"] # shape: (1, prompt_len)
    prompt_len = input_ids.shape[1]

    print(f"\nPrompt: {prompt!r}")
    print(f"Prompt tokens ({prompt_len}): {tokenizer.convert_ids_to_tokens(input_ids[0])}")

    # =========================================================================
    # Autoregressive Generation WITHOUT KV Cache
    # Every step passes the full sequence `input_ids` with `use_cache=False`,
    # so the input length and logits length grow by 1 on every iteration.
    # =========================================================================
    print("\n--- Generation (No KV Cache) ---")
    step_times_ms = []

    for step in range(max_new_tokens):
        sync_device(device)
        t_step = time.perf_counter()

        outputs = model(
            input_ids=input_ids,           # shape: (1, prompt_len + step) — full sequence!
            attention_mask=attention_mask, # shape: (1, prompt_len + step)
            use_cache=False,
        )

        sync_device(device)
        step_ms = (time.perf_counter() - t_step) * 1000.0
        step_times_ms.append(step_ms)

        # Only the logits at the last position are needed to pick the next token,
        # even though the model just computed logits for every earlier token too.
        next_token_logits = outputs.logits[:, -1, :]  # shape: (1, vocab_size)
        next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)

        print(
            f"Step {step:2d} | input={tuple(input_ids.shape)} | "
            f"logits={tuple(outputs.logits.shape)} | {step_ms:6.2f} ms | "
            f"id={next_token.item():<6} text={tokenizer.decode(next_token[0])!r}"
        )

        # Append the new token so the next iteration re-processes the entire sequence
        input_ids = torch.cat([input_ids, next_token], dim=-1)
        attention_mask = torch.cat(
            [attention_mask, torch.ones((1, 1), dtype=attention_mask.dtype, device=device)],
            dim=-1,
        )

        if next_token.item() == tokenizer.eos_token_id:
            print("Reached EOS token; stopping generation.")
            break

    print("\n--- Result ---")
    print(tokenizer.decode(input_ids[0], skip_special_tokens=True))
    if step_times_ms:
        total_ms = sum(step_times_ms)
        avg_ms = total_ms / len(step_times_ms)
        print(
            f"\nTiming summary: total={total_ms:.2f} ms "
            f"({len(step_times_ms)} tokens), avg={avg_ms:.2f} ms/token"
        )


if __name__ == "__main__":
    generate_without_kv_cache()

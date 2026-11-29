"""
Demonstrates the two phases of autoregressive LLM inference using HuggingFace:

1. Prefill phase:
   Processes the entire input prompt in a single forward pass to compute the
   initial KV cache (`past_key_values`) and predict the first output token.

2. Decode phase:
   Generates tokens one by one. At each step, only the single newly generated
   token is fed into the model along with the accumulated KV cache, avoiding
   recomputation of keys and values for all previous tokens.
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


def get_kv_cache_shape(past_key_values) -> tuple[int, tuple[int, ...]]:
    """Return (num_layers, key_tensor_shape) across transformers versions."""
    if hasattr(past_key_values, "layers") and len(past_key_values.layers) > 0:
        num_layers = len(past_key_values.layers)
        key_shape = tuple(past_key_values.layers[0].keys.shape)
        return num_layers, key_shape
    if hasattr(past_key_values, "key_cache") and len(past_key_values.key_cache) > 0:
        num_layers = len(past_key_values.key_cache)
        key_shape = tuple(past_key_values.key_cache[0].shape)
        return num_layers, key_shape
    num_layers = len(past_key_values)
    key_shape = tuple(past_key_values[0][0].shape)
    return num_layers, key_shape


@torch.inference_mode()
def prefill_and_decode(
    model_name: str = "gpt2",
    prompt: str = "In GPU kernel engineering, prefill and decode are",
    max_new_tokens: int = 20,
) -> None:
    device = get_device()
    print(f"Loading model '{model_name}' on {device}...")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
    model.eval()

    # Tokenize the input prompt
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    input_ids = inputs["input_ids"]           # shape: (1, prompt_len)
    attention_mask = inputs["attention_mask"] # shape: (1, prompt_len)
    prompt_len = input_ids.shape[1]

    print(f"\nPrompt: {prompt!r}")
    print(f"Prompt tokens ({prompt_len}): {tokenizer.convert_ids_to_tokens(input_ids[0])}")

    # =========================================================================
    # Phase 1: PREFILL
    # Process all prompt tokens in parallel in a single forward pass to
    # populate the KV cache and obtain the logits for the next token.
    # =========================================================================
    print("\n--- Phase 1: Prefill ---")
    sync_device(device)
    t0 = time.perf_counter()

    prefill_outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=True,
    )

    sync_device(device)
    prefill_ms = (time.perf_counter() - t0) * 1000.0

    # `past_key_values` now holds K and V tensors for all `prompt_len` tokens
    past_key_values = prefill_outputs.past_key_values
    num_layers, kv_shape = get_kv_cache_shape(past_key_values)

    # Take the logits at the last prompt position to predict the first new token
    next_token_logits = prefill_outputs.logits[:, -1, :]  # shape: (1, vocab_size)
    next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)  # shape: (1, 1)

    generated_ids = [next_token.item()]

    print(f"Input shape:      {tuple(input_ids.shape)}")
    print(f"Logits shape:     {tuple(prefill_outputs.logits.shape)}")
    print(f"KV cache:         {num_layers} layers, each K/V shape {kv_shape}")
    print(f"Prefill time:     {prefill_ms:.2f} ms")
    print(f"First token:      id={next_token.item():<6} text={tokenizer.decode(next_token[0])!r}")

    # =========================================================================
    # Phase 2: DECODE
    # Feed only the single newly generated token along with `past_key_values`.
    # Each step appends 1 new K/V entry to the cache and predicts the next token.
    # =========================================================================
    print("\n--- Phase 2: Decode ---")
    decode_times_ms = []

    for step in range(1, max_new_tokens):
        if next_token.item() == tokenizer.eos_token_id:
            print("Reached EOS token; stopping decode.")
            break

        # Extend attention mask by 1 for the new token
        attention_mask = torch.cat(
            [attention_mask, torch.ones((1, 1), dtype=attention_mask.dtype, device=device)],
            dim=-1,
        )

        sync_device(device)
        t_step = time.perf_counter()

        decode_outputs = model(
            input_ids=next_token,            # shape: (1, 1) — only the latest token!
            attention_mask=attention_mask,   # shape: (1, prompt_len + step)
            past_key_values=past_key_values, # cached K/V from prefill + prior steps
            use_cache=True,
        )

        sync_device(device)
        step_ms = (time.perf_counter() - t_step) * 1000.0
        decode_times_ms.append(step_ms)

        past_key_values = decode_outputs.past_key_values
        _, kv_shape = get_kv_cache_shape(past_key_values)

        next_token_logits = decode_outputs.logits[:, -1, :]  # shape: (1, vocab_size)
        next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
        generated_ids.append(next_token.item())

        print(
            f"Step {step:2d} | input={tuple(next_token.shape)} | "
            f"KV={kv_shape} | {step_ms:6.2f} ms | "
            f"id={next_token.item():<6} text={tokenizer.decode(next_token[0])!r}"
        )

    # Summary
    full_ids = torch.cat(
        [input_ids[0], torch.tensor(generated_ids, device=device)], dim=0
    )
    print("\n--- Result ---")
    print(tokenizer.decode(full_ids, skip_special_tokens=True))
    if decode_times_ms:
        avg_decode_ms = sum(decode_times_ms) / len(decode_times_ms)
        print(
            f"\nTiming summary: prefill={prefill_ms:.2f} ms "
            f"({prompt_len} tokens), avg decode={avg_decode_ms:.2f} ms/token"
        )


if __name__ == "__main__":
    prefill_and_decode()

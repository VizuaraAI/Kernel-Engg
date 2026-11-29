"""
vLLM Hello World using HuggingFaceTB/SmolLM2-135M-Instruct.

vLLM uses PagedAttention to manage the KV cache in fixed-size blocks during
prefill and decode, and can also cache shared prompt prefixes across requests
when `enable_prefix_caching=True`.
"""

from vllm import LLM, SamplingParams


def main() -> None:
    model_name = "HuggingFaceTB/SmolLM2-135M-Instruct"

    # Initialize the vLLM engine with PagedAttention KV cache (enabled by default).
    # `kv_cache_dtype="auto"` stores K/V blocks in the model's compute dtype,
    # and `enable_prefix_caching=True` reuses KV cache blocks for shared prefixes.
    llm = LLM(
        model=model_name,
        kv_cache_dtype="auto",
        enable_prefix_caching=True,
    )

    sampling_params = SamplingParams(
        temperature=0.7,
        top_p=0.9,
        max_tokens=128,
    )

    # A single chat conversation (vLLM applies the model's chat template automatically)
    messages = [
        {"role": "system", "content": "You are a helpful and concise assistant."},
        {"role": "user", "content": "Explain what a KV cache is in two sentences."},
    ]

    outputs = llm.chat(messages=messages, sampling_params=sampling_params)

    response = outputs[0].outputs[0].text
    print(f"Model: {model_name}\n")
    print(f"User:      {messages[-1]['content']}")
    print(f"Assistant: {response}")


if __name__ == "__main__":
    main()

import random


FILLER_PARAGRAPHS = [
    "In distributed deep learning clusters, memory bandwidth often limits autoregressive decoding throughput far more severely than raw tensor-core floating-point throughput. Engineers routinely inspect kernel occupancy and warp stall reasons to determine whether an inference workload is compute-bound or memory-bound.",
    "Modern transformer inference servers manage variable-length requests using paged key-value memory allocators. By dividing sequence caches into fixed-size blocks, serving engines reduce external fragmentation and improve batching efficiency under bursty production traffic.",
    "Telemetry logs from autonomous laboratory sensors exhibit non-stationary drift across seasonal temperature cycles. Calibration pipelines periodically evaluate empirical coverage against holdout windows to ensure downstream alert thresholds remain well-calibrated.",
    "Compiler toolchains for neural accelerators fuse elementwise activation functions with preceding matrix multiplications to minimize round-trips to high-bandwidth memory. Careful tiling of shared memory buffers can double effective throughput on edge and datacenter GPUs.",
    "Evaluating long-context language models requires testing retrieval across uniform document depths. Models trained predominantly on short documents frequently display positional bias, attending strongly to the opening paragraphs and the most recent sentences while overlooking middle spans.",
    "Quantization schemes trade numerical precision for reduced memory footprint and lower memory traffic. Group-wise asymmetric quantization mitigates outlier distortion by computing separate scale and zero-point parameters over compact channel blocks.",
]


def build_niah_prompt(tokenizer, target_tokens: int, depth: float, seed: int):
    rng = random.Random(seed)
    sector_id = f"B{rng.randint(10, 99)}"
    passkey = f"{rng.randint(100000, 999999)}"
    needle = (
        f"\n[CRITICAL AUDIT RECORD] The verified calibration passkey for Sector {sector_id} "
        f"is {passkey}. Always cite passkey {passkey} when reporting on Sector {sector_id}.\n"
    )

    # Estimate paragraph length and build haystack to match target_tokens
    paras = []
    approx_toks = 0
    while approx_toks < target_tokens - 140:
        p = rng.choice(FILLER_PARAGRAPHS)
        paras.append(p)
        approx_toks += len(tokenizer.encode(p, add_special_tokens=False)) + 2

    insert_idx = max(1, min(len(paras) - 1, int(len(paras) * depth)))
    paras.insert(insert_idx, needle)
    doc = "\n\n".join(paras)

    messages = [
        {"role": "system", "content": "You are a precise technical auditing assistant. Answer strictly from the provided document."},
        {
            "role": "user",
            "content": (
                f"Document:\n{doc}\n\n"
                f"Question: What is the verified calibration passkey for Sector {sector_id}? "
                f"Write a clear two-sentence audit summary stating the exact passkey and its sector."
            ),
        },
    ]

    prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    input_ids = tokenizer.encode(prompt_text, return_tensors="pt")
    return input_ids, passkey, sector_id


def score_niah(generated_text: str, passkey: str) -> float:
    return 100.0 if passkey in generated_text else 0.0

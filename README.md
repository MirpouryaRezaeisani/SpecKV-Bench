# SpecKV-Bench: Long-Context LLM Inference via Joint Speculative Decoding & KV-Cache Compression

A reproducible CUDA-profiled benchmark auditing the interaction between **Speculative Decoding** (`Qwen2.5-3B-Instruct` target + `Qwen2.5-0.5B-Instruct` draft, $\gamma = 4$) and **KV-Cache Compression** across `1024`–`4096` token contexts on an NVIDIA Tesla T4 GPU.

## Research Question
> How does target KV-cache eviction or INT4 quantization alter **draft-token acceptance rate**, **Needle-in-a-Haystack (NIAH) recall**, and **wall-clock decoding latency (TPOT)** when paired with speculative decoding?

## Evaluated KV-Cache Policies
- **`Full_FP16`**: Uncompressed FP16 KV-cache baseline (both Autoregressive `AR` and Speculative `SpecDec`).
- **`SinkWin` (StreamingLLM-style)**: Retains initial attention sinks (`16` tokens) + sliding recent window at `50%` and `25%` KV budgets.
- **`SnapKV` (Attention-Guided Eviction)**: Scores middle tokens via observation-window attention (`32` tokens) + 1D max-pooling clustering at `50%` and `25%` budgets.
- **`INT4_KV`**: Per-group (`g = 32`) asymmetric INT4 quantization with 2-in-1 `uint8` packing (~69% KV memory reduction).

## Benchmark Results (Tesla T4, 3 Needle Depths: 20% / 50% / 80%)

### Context = 4096 Tokens
| Policy | Mode | TTFT (ms) | TPOT (ms) ↓ | Throughput (tok/s) ↑ | KV Mem (MB) ↓ | Acceptance (%) ↑ | NIAH Acc (%) ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **AR_Full_FP16** | `ar` | 2378.06 | **56.91** | **17.99** | 136.90 | — | **100.00** |
| **SpecDec_Full_FP16** | `spec` | 3092.67 | 58.48 | 17.79 | 136.90 | **82.45** | **100.00** |
| **SpecDec_SinkWin_50** | `spec` | 3084.03 | 74.86 | 13.73 | 68.44 | 59.29 | 33.33 |
| **SpecDec_SinkWin_25** | `spec` | 3100.20 | 85.85 | 12.04 | **34.21** | 45.41 | 33.33 |
| **SpecDec_SnapKV_50** | `spec` | 3192.16 | 66.32 | 15.55 | 68.44 | 75.55 | **100.00** |
| **SpecDec_SnapKV_25** | `spec` | 3187.11 | 71.29 | 15.29 | **34.21** | 64.37 | 66.67 |
| **SpecDec_INT4_KV** | `spec` | 3136.93 | 75.61 | 13.64 | 42.78 | 57.96 | 66.67 |

### Context Scaling Summary (1024 → 2048 → 4096)
| Context | Policy | TPOT (ms) ↓ | KV Mem (MB) ↓ | Acceptance (%) ↑ | NIAH Acc (%) ↑ |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 1024 | `SpecDec_Full_FP16` | 86.42 | 34.56 | 58.56 | 100.00 |
| 1024 | `SpecDec_SnapKV_50` | 76.12 | 17.27 | 63.34 | 100.00 |
| 1024 | `SpecDec_SinkWin_25` | 89.62 | 8.62 | 42.43 | 0.00 |
| 2048 | `SpecDec_Full_FP16` | 72.59 | 68.30 | 65.47 | 100.00 |
| 2048 | `SpecDec_SnapKV_50` | 67.82 | 34.14 | 68.50 | 100.00 |
| 2048 | `SpecDec_SinkWin_25` | 88.54 | 17.05 | 44.26 | 33.33 |
| 4096 | `SpecDec_Full_FP16` | 58.48 | 136.90 | 82.45 | 100.00 |
| 4096 | `SpecDec_SnapKV_50` | 66.32 | 68.44 | 75.55 | 100.00 |
| 4096 | `SpecDec_SinkWin_25` | 85.85 | 34.21 | 45.41 | 33.33 |

## Key Findings
1. **Naive KV eviction breaks speculative decoding:** Dropping middle tokens with `SinkWin` creates a draft-target distribution mismatch, slashing 4K acceptance rate from `82.45%` to `45.41%` and making decoding **47% slower** (`85.85` vs `58.48 ms/tok`) despite a 4× smaller KV-cache.
2. **Attention-guided compression (`SnapKV`) preserves alignment:** At 50% KV budget (`68.44 MB`), `SnapKV` retains **100% NIAH accuracy** across all tested contexts (1K–4K) and keeps acceptance at `75.55%`.
3. **INT4 KV quantization noise also hurts draft agreement:** While group-wise INT4 cuts KV storage by **~69%** (`136.90 → 42.78 MB`), quantization noise lowers 4K acceptance to `57.96%` and NIAH recall to `66.67%`.
4. **Speculative break-even scales with context length:** Under eager PyTorch on a 3B target, draft launch overhead dominates at 1K (`86.4` vs `59.9 ms`), but shrinks steadily to reach break-even by 4K (`58.5` vs `56.9 ms`) as memory-bandwidth cost grows.

## Visuals
![Pareto Frontier](outputs/pareto_frontier.png)
![Acceptance vs Compression](outputs/acceptance_vs_compression.png)
![NIAH Depth Heatmap](outputs/niah_depth_heatmap.png)

## Quickstart
```bash
pip install -r requirements.txt
python run_sweep.py

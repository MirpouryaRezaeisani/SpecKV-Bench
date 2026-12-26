import os
import json
import yaml
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

from src.eval_longctx import build_niah_prompt, score_niah
from src.spec_decoder import run_generation


def save_pareto_plot(summary_df, max_ctx, path):
    sub = summary_df[summary_df["Context"] == max_ctx]
    plt.figure(figsize=(8.8, 5.0))
    sc = plt.scatter(
        sub["Throughput_tps"],
        sub["NIAH_Acc"],
        s=sub["KV_Mem_MB"] * 2.2 + 90,
        c=sub["KV_Mem_MB"],
        cmap="viridis_r",
        edgecolors="#111827",
        linewidths=1.2,
        alpha=0.9,
    )
    for r in sub.itertuples():
        plt.annotate(
            r.Policy,
            (r.Throughput_tps, r.NIAH_Acc),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=8.5,
            fontweight="bold",
        )
    cbar = plt.colorbar(sc)
    cbar.set_label("Target KV-Cache Size (MB)")
    plt.xlabel("Decoding Throughput (tokens / sec) ↑")
    plt.ylabel("Needle-in-a-Haystack Accuracy (%) ↑")
    plt.ylim(-5, 112)
    plt.title(f"SpecKV-Bench Pareto Frontier (Context = {max_ctx} tokens)")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def save_acceptance_plot(summary_df, path):
    spec_df = summary_df[summary_df["Mode"] == "spec"]
    ctxs = sorted(spec_df["Context"].unique())
    policies = list(dict.fromkeys(spec_df["Policy"].tolist()))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    x = np.arange(len(policies))
    w = 0.24

    for idx, c in enumerate(ctxs):
        sub = spec_df[spec_df["Context"] == c].set_index("Policy").reindex(policies)
        offset = (idx - (len(ctxs) - 1) / 2) * w
        axes[0].bar(x + offset, sub["Acceptance_Pct"], width=w, label=f"{c} ctx")
        axes[1].bar(x + offset, sub["TPOT_ms"], width=w, label=f"{c} ctx")

    axes[0].set_title("Draft Acceptance Rate vs. KV Compression")
    axes[0].set_ylabel("Acceptance Rate (%) ↑")
    axes[0].set_ylim(0, 105)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(policies, rotation=28, ha="right", fontsize=8.5)
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].set_title("Time Per Output Token (TPOT) Across Contexts")
    axes[1].set_ylabel("TPOT (ms / token) ↓")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(policies, rotation=28, ha="right", fontsize=8.5)
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def save_depth_plot(raw_df, max_ctx, path):
    sub = raw_df[raw_df["Context"] == max_ctx]
    piv = sub.pivot_table(index="Policy", columns="Depth", values="NIAH_Acc", aggfunc="mean")
    order = [p for p in dict.fromkeys(raw_df["Policy"].tolist()) if p in piv.index]
    piv = piv.reindex(order)

    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    im = ax.imshow(piv.values, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(np.arange(len(piv.columns)))
    ax.set_xticklabels([f"Depth {int(d*100)}%" for d in piv.columns])
    ax.set_yticks(np.arange(len(piv.index)))
    ax.set_yticklabels(piv.index)

    for i in range(len(piv.index)):
        for j in range(len(piv.columns)):
            val = piv.values[i, j]
            ax.text(j, i, f"{val:.0f}%", ha="center", va="center", color="#111827", fontweight="bold")

    plt.colorbar(im, ax=ax, label="NIAH Exact Match (%)")
    ax.set_title(f"Long-Context Recall by Needle Depth (Context = {max_ctx} tokens)")
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def main():
    os.makedirs("outputs", exist_ok=True)
    with open("configs/sweep_t4.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda")
    print(f"Loading tokenizer & models on {torch.cuda.get_device_name(0)}...")

    tokenizer = AutoTokenizer.from_pretrained(cfg["target_model"])
    target_model = AutoModelForCausalLM.from_pretrained(
        cfg["target_model"],
        torch_dtype=torch.float16,
        attn_implementation="eager",
    ).to(device).eval()

    draft_model = AutoModelForCausalLM.from_pretrained(
        cfg["draft_model"],
        torch_dtype=torch.float16,
        attn_implementation="eager",
    ).to(device).eval()

    # Warmup pass
    w_ids = tokenizer("Warmup prompt for CUDA kernels.", return_tensors="pt").input_ids.to(device)
    _ = run_generation(target_model, draft_model, tokenizer, w_ids, mode="spec", kv_policy="full_fp16", gamma=cfg["gamma"], max_new_tokens=8)

    raw_rows = []
    total_jobs = len(cfg["context_lengths"]) * len(cfg["needle_depths"]) * len(cfg["policies"])
    pbar = tqdm(total=total_jobs, desc="Running SpecKV-Bench Sweep")

    for ctx_len in cfg["context_lengths"]:
        for d_idx, depth in enumerate(cfg["needle_depths"]):
            input_ids, passkey, _ = build_niah_prompt(
                tokenizer, target_tokens=ctx_len, depth=depth, seed=cfg["seed"] + ctx_len + d_idx
            )
            input_ids = input_ids.to(device)
            ar_text_ref = None

            for pol in cfg["policies"]:
                res = run_generation(
                    target_model=target_model,
                    draft_model=draft_model,
                    tokenizer=tokenizer,
                    input_ids=input_ids,
                    mode=pol["mode"],
                    kv_policy=pol["kv_policy"],
                    keep_ratio=pol["keep_ratio"],
                    gamma=cfg["gamma"],
                    max_new_tokens=cfg["max_new_tokens"],
                    n_sinks=cfg["n_sinks"],
                    obs_window=cfg["obs_window"],
                    int4_group_size=cfg["int4_group_size"],
                    prefill_chunk_size=cfg["prefill_chunk_size"],
                )
                acc = score_niah(res["text"], passkey)
                if pol["name"] == "AR_Full_FP16":
                    ar_text_ref = res["text"]
                exact_match_ar = 100.0 if (ar_text_ref is not None and res["text"] == ar_text_ref) else 0.0

                raw_rows.append({
                    "Context": ctx_len,
                    "Actual_Prompt_Toks": int(input_ids.shape[1]),
                    "Depth": depth,
                    "Policy": pol["name"],
                    "Mode": pol["mode"],
                    "KV_Policy": pol["kv_policy"],
                    "TTFT_ms": round(res["ttft_ms"], 2),
                    "TPOT_ms": round(res["tpot_ms"], 2),
                    "Throughput_tps": round(res["throughput_tps"], 2),
                    "KV_Mem_MB": round(res["kv_mem_mb"], 2),
                    "Peak_VRAM_MB": round(res["peak_vram_mb"], 1),
                    "Acceptance_Pct": round(res["acceptance_rate"] * 100.0, 2) if not np.isnan(res["acceptance_rate"]) else np.nan,
                    "NIAH_Acc": acc,
                    "AR_BitMatch": exact_match_ar,
                })
                pbar.update(1)
    pbar.close()

    raw_df = pd.DataFrame(raw_rows)
    raw_df.to_csv("outputs/raw_runs.csv", index=False)

    summary_df = (
        raw_df.groupby(["Context", "Policy", "Mode"], sort=False)
        .agg({
            "TTFT_ms": "mean",
            "TPOT_ms": "mean",
            "Throughput_tps": "mean",
            "KV_Mem_MB": "mean",
            "Peak_VRAM_MB": "max",
            "Acceptance_Pct": "mean",
            "NIAH_Acc": "mean",
            "AR_BitMatch": "mean",
        })
        .reset_index()
        .round(2)
    )
    summary_df.to_csv("outputs/summary_table.csv", index=False)
    with open("outputs/results.json", "w", encoding="utf-8") as f:
        json.dump(summary_df.to_dict(orient="records"), f, indent=2)

    max_ctx = max(cfg["context_lengths"])
    save_pareto_plot(summary_df, max_ctx, "outputs/pareto_frontier.png")
    save_acceptance_plot(summary_df, "outputs/acceptance_vs_compression.png")
    save_depth_plot(raw_df, max_ctx, "outputs/niah_depth_heatmap.png")

    print("\n================ SPECKV-BENCH FINAL SUMMARY ================")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()

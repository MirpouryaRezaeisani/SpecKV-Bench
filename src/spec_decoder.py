import torch
from src.kv_compressor import compress_kv_cache, crop_kv


def _chunked_prefill(model, input_ids: torch.Tensor, chunk_size: int = 512, obs_window: int = 32, need_attn: bool = False):
    seq_len = input_ids.shape[1]
    split_pos = max(0, seq_len - obs_window) if need_attn else seq_len
    past = None

    pos = 0
    while pos < split_pos:
        end = min(pos + chunk_size, split_pos)
        out = model(
            input_ids=input_ids[:, pos:end],
            past_key_values=past,
            use_cache=True,
            output_attentions=False,
        )
        past = out.past_key_values
        pos = end

    attentions = None
    if split_pos < seq_len:
        out = model(
            input_ids=input_ids[:, split_pos:seq_len],
            past_key_values=past,
            use_cache=True,
            output_attentions=True,
        )
        past = out.past_key_values
        attentions = out.attentions

    first_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    return past, first_tok, attentions


@torch.no_grad()
def run_generation(
    target_model,
    draft_model,
    tokenizer,
    input_ids: torch.Tensor,
    mode: str = "spec",
    kv_policy: str = "full_fp16",
    keep_ratio: float = 1.0,
    gamma: int = 4,
    max_new_tokens: int = 48,
    n_sinks: int = 16,
    obs_window: int = 32,
    int4_group_size: int = 32,
    prefill_chunk_size: int = 512,
):
    device = input_ids.device
    eos_id = tokenizer.eos_token_id
    prompt_len = input_ids.shape[1]
    need_attn = (kv_policy == "snapkv")

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    ev_start = torch.cuda.Event(enable_timing=True)
    ev_prefill = torch.cuda.Event(enable_timing=True)
    ev_end = torch.cuda.Event(enable_timing=True)

    torch.cuda.synchronize(device)
    ev_start.record()

    # 1. Target prefill + KV compression
    t_past, first_tok, attentions = _chunked_prefill(
        target_model, input_ids, chunk_size=prefill_chunk_size, obs_window=obs_window, need_attn=need_attn
    )
    t_past, kv_mem_mb, kept_len = compress_kv_cache(
        t_past,
        policy=kv_policy,
        keep_ratio=keep_ratio,
        n_sinks=n_sinks,
        obs_window=obs_window,
        attentions=attentions,
        int4_group_size=int4_group_size,
    )
    del attentions

    # 2. Draft prefill (only in speculative mode)
    d_past = None
    if mode == "spec":
        d_past, _, _ = _chunked_prefill(
            draft_model, input_ids, chunk_size=prefill_chunk_size, obs_window=obs_window, need_attn=False
        )

    ev_prefill.record()

    generated = [first_tok.item()]
    pending_tok = first_tok
    logical_pos = prompt_len

    total_drafted = 0
    total_accepted = 0

    if mode == "ar":
        for _ in range(max_new_tokens - 1):
            if pending_tok.item() == eos_id:
                break
            pos_ids = torch.tensor([[logical_pos]], device=device, dtype=torch.long)
            out = target_model(
                input_ids=pending_tok,
                position_ids=pos_ids,
                past_key_values=t_past,
                use_cache=True,
                output_attentions=False,
            )
            t_past = out.past_key_values
            logical_pos += 1
            pending_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated.append(pending_tok.item())
    else:
        while len(generated) < max_new_tokens:
            if pending_tok.item() == eos_id:
                break

            rem = max_new_tokens - len(generated)
            cur_gamma = min(gamma, rem)
            d_cache_base = d_past.get_seq_length()
            t_cache_base = t_past.get_seq_length()

            # Draft proposes cur_gamma tokens
            draft_tokens = []
            d_in = pending_tok
            for step in range(cur_gamma):
                pos_ids = torch.tensor([[logical_pos + step]], device=device, dtype=torch.long)
                d_out = draft_model(
                    input_ids=d_in,
                    position_ids=pos_ids,
                    past_key_values=d_past,
                    use_cache=True,
                    output_attentions=False,
                )
                d_past = d_out.past_key_values
                d_next = d_out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                draft_tokens.append(d_next)
                d_in = d_next

            # Target verifies [pending_tok, d_1, ..., d_cur_gamma] in ONE forward pass
            verify_ids = torch.cat([pending_tok] + draft_tokens, dim=1)  # [1, cur_gamma + 1]
            verify_pos = torch.arange(logical_pos, logical_pos + cur_gamma + 1, device=device, dtype=torch.long).unsqueeze(0)
            t_out = target_model(
                input_ids=verify_ids,
                position_ids=verify_pos,
                past_key_values=t_past,
                use_cache=True,
                output_attentions=False,
            )
            t_past = t_out.past_key_values
            t_preds = t_out.logits[0].argmax(dim=-1)  # [cur_gamma + 1]

            # Count accepted draft tokens
            n_acc = 0
            for i in range(cur_gamma):
                if t_preds[i].item() == draft_tokens[i].item():
                    n_acc += 1
                else:
                    break

            total_drafted += cur_gamma
            total_accepted += n_acc

            # Append accepted tokens + target's next/corrected token
            for i in range(n_acc):
                tok_id = draft_tokens[i].item()
                generated.append(tok_id)
                if tok_id == eos_id or len(generated) >= max_new_tokens:
                    break

            next_tok_id = t_preds[n_acc].item()
            if (len(generated) < max_new_tokens) and (generated[-1] != eos_id):
                generated.append(next_tok_id)

            # Synchronize both KV caches so both end at logical_pos + n_acc + 1
            t_past = crop_kv(t_past, t_cache_base + n_acc + 1)
            if n_acc < cur_gamma:
                d_past = crop_kv(d_past, d_cache_base + n_acc + 1)
            else:
                # All cur_gamma accepted: feed last draft token to draft cache to keep exact sync
                last_d_pos = torch.tensor([[logical_pos + cur_gamma]], device=device, dtype=torch.long)
                d_sync = draft_model(
                    input_ids=draft_tokens[-1],
                    position_ids=last_d_pos,
                    past_key_values=d_past,
                    use_cache=True,
                    output_attentions=False,
                )
                d_past = d_sync.past_key_values

            logical_pos += n_acc + 1
            pending_tok = torch.tensor([[next_tok_id]], device=device, dtype=torch.long)

    ev_end.record()
    torch.cuda.synchronize(device)

    ttft_ms = ev_start.elapsed_time(ev_prefill)
    decode_ms = ev_prefill.elapsed_time(ev_end)
    n_gen = max(1, len(generated))
    tpot_ms = decode_ms / max(1, n_gen - 1)
    throughput = (n_gen * 1000.0) / max(1e-3, decode_ms)
    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    acc_rate = (total_accepted / total_drafted) if total_drafted > 0 else float("nan")

    text = tokenizer.decode(generated, skip_special_tokens=True)
    return {
        "text": text,
        "n_gen": n_gen,
        "ttft_ms": ttft_ms,
        "tpot_ms": tpot_ms,
        "throughput_tps": throughput,
        "peak_vram_mb": peak_vram_mb,
        "kv_mem_mb": kv_mem_mb,
        "kept_kv_len": kept_len,
        "acceptance_rate": acc_rate,
    }

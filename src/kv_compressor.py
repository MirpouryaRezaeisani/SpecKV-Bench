import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache


def extract_kv(past_key_values):
    if isinstance(past_key_values, (tuple, list)):
        return [(k, v) for k, v in past_key_values]
    if hasattr(past_key_values, "layers") and len(past_key_values.layers) > 0:
        return [(layer.keys, layer.values) for layer in past_key_values.layers]
    if hasattr(past_key_values, "key_cache"):
        return list(zip(past_key_values.key_cache, past_key_values.value_cache))
    if hasattr(past_key_values, "to_legacy_cache"):
        return list(past_key_values.to_legacy_cache())
    raise TypeError(f"Unsupported KV cache type: {type(past_key_values)}")


def pack_kv(kv_list):
    cache = DynamicCache()
    for layer_idx, (k, v) in enumerate(kv_list):
        cache.update(k.contiguous(), v.contiguous(), layer_idx)
    return cache


def crop_kv(past_key_values, target_len: int):
    cur_len = past_key_values.get_seq_length()
    if cur_len <= target_len:
        return past_key_values
    n_remove = cur_len - target_len
    if hasattr(past_key_values, "crop"):
        past_key_values.crop(-n_remove)
        return past_key_values
    kv = extract_kv(past_key_values)
    return pack_kv([(k[:, :, :target_len, :], v[:, :, :target_len, :]) for k, v in kv])


def kv_bytes_fp16(kv_list) -> int:
    return sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in kv_list)


def quantize_pack_dequant_int4(tensor: torch.Tensor, group_size: int = 32):
    """Per-group asymmetric INT4 quantization with real 2-in-1 uint8 packing."""
    orig_shape = tensor.shape
    orig_dtype = tensor.dtype
    x = tensor.float().reshape(-1, group_size)

    xmin = x.amin(dim=-1, keepdim=True)
    xmax = x.amax(dim=-1, keepdim=True)
    scale = (xmax - xmin).clamp(min=1e-6) / 15.0

    q = torch.round((x - xmin) / scale).clamp(0, 15).to(torch.uint8)
    packed = (q[:, 0::2] << 4) | q[:, 1::2]

    packed_bytes = packed.numel() * 1 + scale.numel() * 2 + xmin.numel() * 2

    hi = ((packed >> 4) & 0x0F).to(torch.float32)
    lo = (packed & 0x0F).to(torch.float32)
    q_rec = torch.stack([hi, lo], dim=-1).reshape_as(x)
    x_rec = (q_rec * scale + xmin).to(orig_dtype).reshape(orig_shape)
    return x_rec, packed_bytes


def compress_kv_cache(
    past_key_values,
    policy: str,
    keep_ratio: float = 1.0,
    n_sinks: int = 16,
    obs_window: int = 32,
    attentions=None,
    int4_group_size: int = 32,
):
    """Applies the selected KV-cache compression policy and returns (new_cache, kv_mem_mb, kept_len)."""
    kv_list = extract_kv(past_key_values)
    seq_len = kv_list[0][0].shape[2]

    if policy == "full_fp16":
        mem_mb = kv_bytes_fp16(kv_list) / (1024 ** 2)
        return pack_kv(kv_list), mem_mb, seq_len

    if policy == "int4_kv":
        new_kv = []
        total_bytes = 0
        for k, v in kv_list:
            k_rec, kb = quantize_pack_dequant_int4(k, group_size=int4_group_size)
            v_rec, vb = quantize_pack_dequant_int4(v, group_size=int4_group_size)
            new_kv.append((k_rec, v_rec))
            total_bytes += kb + vb
        return pack_kv(new_kv), total_bytes / (1024 ** 2), seq_len

    budget = max(n_sinks + obs_window + 16, int(seq_len * keep_ratio))
    if budget >= seq_len:
        mem_mb = kv_bytes_fp16(kv_list) / (1024 ** 2)
        return pack_kv(kv_list), mem_mb, seq_len

    if policy == "sink_window":
        n_recent = budget - n_sinks
        new_kv = []
        for k, v in kv_list:
            k_new = torch.cat([k[:, :, :n_sinks, :], k[:, :, -n_recent:, :]], dim=2)
            v_new = torch.cat([v[:, :, :n_sinks, :], v[:, :, -n_recent:, :]], dim=2)
            new_kv.append((k_new, v_new))
        mem_mb = kv_bytes_fp16(new_kv) / (1024 ** 2)
        return pack_kv(new_kv), mem_mb, budget

    if policy == "snapkv":
        assert attentions is not None, "SnapKV requires observation-window attention weights."
        mid_end = seq_len - obs_window
        k_mid = max(1, budget - n_sinks - obs_window)
        new_kv = []

        for layer_idx, (k, v) in enumerate(kv_list):
            attn = attentions[layer_idx][0]
            scores = attn[:, :, n_sinks:mid_end].float().mean(dim=(0, 1))
            if scores.numel() >= 5:
                scores = F.max_pool1d(scores.view(1, 1, -1), kernel_size=5, stride=1, padding=2).view(-1)

            top_idx = torch.topk(scores, k=min(k_mid, scores.numel()), dim=-1).indices
            top_idx = torch.sort(top_idx).values + n_sinks

            sink_idx = torch.arange(0, n_sinks, device=k.device)
            recent_idx = torch.arange(mid_end, seq_len, device=k.device)
            keep_idx = torch.cat([sink_idx, top_idx, recent_idx], dim=0)

            k_new = k.index_select(dim=2, index=keep_idx)
            v_new = v.index_select(dim=2, index=keep_idx)
            new_kv.append((k_new, v_new))

        mem_mb = kv_bytes_fp16(new_kv) / (1024 ** 2)
        return pack_kv(new_kv), mem_mb, new_kv[0][0].shape[2]

    raise ValueError(f"Unknown KV policy: {policy}")

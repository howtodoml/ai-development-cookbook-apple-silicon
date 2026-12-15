"""Can this Hugging Face model run on this Mac?

Checks, in order: architecture support in mlx-lm, licence, memory fit
and a decode-speed ceiling. Quality on your own data is the last check,
and only you can run it.

Usage: python can_it_run.py <repo id> [--context 8192] [--users 1] [--bandwidth 153]
"""
import argparse
import json

from huggingface_hub import HfApi, hf_hub_download

BITS = {"4-bit": 4.5, "8-bit": 8.5, "16-bit": 16}


def text_config(config):
    """Multimodal models keep the language model's settings under text_config."""
    return config.get("text_config", config)


def mlx_support(config):
    try:
        from mlx_lm.utils import _get_classes  # internal helper, mlx-lm 0.32.2
    except ImportError:
        return "mlx-lm not installed, skipped"
    try:
        model_class, _ = _get_classes(config)
        return f"yes ({model_class.__module__})"
    except Exception as e:
        return f"no: {e}"


def full_attention_layers(tc):
    layers = tc["num_hidden_layers"]
    if "layer_types" in tc:
        return sum(t == "full_attention" for t in tc["layer_types"]), layers
    if "full_attention_interval" in tc:
        return layers // tc["full_attention_interval"], layers
    return layers, layers


def kv_bytes_per_token(tc):
    full, _ = full_attention_layers(tc)
    heads = tc["num_attention_heads"]
    kv_heads = tc.get("num_key_value_heads", heads)
    head_dim = tc.get("head_dim") or tc["hidden_size"] // heads
    return 2 * full * kv_heads * head_dim * 2


def is_moe(tc):
    """Config files name the expert count differently."""
    keys = ("num_experts", "num_local_experts", "n_routed_experts")
    return any((tc.get(k) or 0) > 1 for k in keys)


def gpu_budget():
    try:
        import mlx.core as mx
        return mx.device_info()["max_recommended_working_set_size"]
    except Exception:
        return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("repo")
    p.add_argument("--context", type=int, default=8192)
    p.add_argument("--users", type=int, default=1)
    p.add_argument("--bandwidth", type=float, default=153, help="GB/s")
    a = p.parse_args()

    config = json.load(open(hf_hub_download(a.repo, "config.json")))
    tc = text_config(config)
    info = HfApi().model_info(a.repo)
    card = info.card_data or {}
    params = info.safetensors.total if info.safetensors else None

    print(f"Model:         {a.repo}")
    print(f"model_type:    {config.get('model_type')}")
    print(f"1. MLX support: {mlx_support(config)}")
    licence = card.get("license")
    if licence == "other":
        licence = f"other ({card.get('license_name')}), read it"
    print(f"2. Licence:     {licence}")

    full, layers = full_attention_layers(tc)
    kv = kv_bytes_per_token(tc)
    cache = kv * a.context * a.users
    print(f"3. Fit:         {full} of {layers} layers keep a KV cache, "
          f"{kv:,} bytes per token")
    print(f"               cache for {a.users} x {a.context:,} tokens: {cache / 1e9:.2f} GB")
    if params is None:
        print("               parameter count not published, can't size the weights")
        return
    budget = gpu_budget()
    print(f"               parameters: {params / 1e9:.2f}B")
    if budget:
        print(f"               GPU budget on this Mac: {budget / 1e9:.1f} GB")
    for name, bits in BITS.items():
        weights = params * bits / 8
        total = weights + cache
        fits = "" if budget is None else ("  fits" if total < budget else "  doesn't fit")
        speed = a.bandwidth * 1e9 / total
        print(f"   {name:>6}: weights {weights / 1e9:6.1f} GB, with cache {total / 1e9:6.1f} GB,"
              f" decode ceiling {speed:5.1f} tok/s per user{fits}")
    if is_moe(tc):
        print("   Note: this is a mixture-of-experts model. Decode reads only some of the")
        print("   experts per token, so the real ceiling for one user is higher than shown.")
    print("4. Quality:     run it on your own examples before you rely on it.")


if __name__ == "__main__":
    main()

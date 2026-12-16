"""Can this Hugging Face model run on this Mac?

Checks, in order: architecture support in mlx-lm, licence, an estimate of the
memory it needs, and a decode-speed ceiling. The estimate covers the weights and
the KV cache. It leaves out working memory, so it can't promise that a model
runs. Testing that, and the quality on your own data, is up to you.

Usage: python can_it_run.py <repo id> [--context 8192] [--users 1] [--bandwidth 153]
"""
import argparse
import copy
import json

from huggingface_hub import HfApi, hf_hub_download

BITS = {"4-bit": 4.5, "8-bit": 8.5, "16-bit": 16}

# Layer types in config files, by what they keep. Anything else is reported as unknown.
FULL = {"full_attention", "attention"}
SLIDING = {"sliding_attention", "window_attention"}
FIXED = {"linear_attention", "mamba", "recurrent", "conv"}  # a small state, not counted

# Settings that some configs leave out, for mlx-lm to fill in.
DEFAULTS = ("num_attention_heads", "num_key_value_heads", "head_dim",
            "layer_types", "sliding_window", "sliding_window_pattern")

# Any of these means the layers share a cache, differ in size or compress it, as in
# Gemma 4, Gemma 3n and DeepSeek-V3. The sums here don't cover that.
UNEVEN = ("num_kv_shared_layers", "global_head_dim", "num_global_key_value_heads",
          "kv_lora_rank")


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


def fill_in(config, tc):
    """Add the settings that the config leaves out but mlx-lm assumes."""
    window = tc.get("sliding_window") if tc.get("use_sliding_window", True) else None
    args = None
    try:
        from mlx_lm.utils import _get_classes
        if tc is not config:
            # A wrapper, such as gemma3, sets some of its language model's defaults.
            outer = _get_classes(config)[1].from_dict(copy.deepcopy(config)).text_config
            tc = outer if isinstance(outer, dict) else tc
        args = _get_classes(tc)[1].from_dict(tc)
        tc = tc | {k: getattr(args, k) for k in DEFAULTS
                   if tc.get(k) is None and getattr(args, k, None)}
        window = getattr(args, "sliding_window", None) or getattr(args, "sliding_window_size", None)
    except Exception:
        pass  # no mlx-lm, or it doesn't know the model: use the config as it is
    if any(tc.get(k) or getattr(args, k, None) for k in UNEVEN):
        return tc | {"layer_types": ["layers with uneven caches"] * tc["num_hidden_layers"]}
    named = ("layer_types", "full_attention_interval", "sliding_window_pattern")
    if window and not any(tc.get(k) for k in named):
        return tc | {"layer_types": ["sliding window, layers not named"] * tc["num_hidden_layers"]}
    return tc


def layer_kinds(tc):
    """The attention type of every layer, as the config names it."""
    layers = tc["num_hidden_layers"]
    if tc.get("layer_types"):
        return tc["layer_types"]
    if "full_attention_interval" in tc:
        full = layers // tc["full_attention_interval"]
        return ["full_attention"] * full + ["linear_attention"] * (layers - full)
    pattern = tc.get("sliding_window_pattern")
    if tc.get("sliding_window") and pattern:
        if isinstance(pattern, int):  # every pattern-th layer is full, as in Gemma 3
            pattern = "L" * (pattern - 1) + "G"
        names = {"L": "sliding_attention", "G": "full_attention"}
        return [names.get(pattern[i % len(pattern)], "unknown") for i in range(layers)]
    return ["full_attention"] * layers


def tokens_kept(tc, context):
    """How many tokens' keys and values each layer keeps. None if it can't tell."""
    window = tc.get("sliding_window")
    kept = []
    for kind in layer_kinds(tc):
        if kind in FULL:
            kept.append(context)
        elif kind in SLIDING and window:
            kept.append(min(context, window))
        elif kind in FIXED:
            kept.append(0)
        else:
            kept.append(None)
    return kept


def kv_bytes(tc):
    """Bytes one layer needs to keep one token, at 16 bits."""
    heads = tc["num_attention_heads"]
    kv_heads = tc.get("num_key_value_heads") or heads
    head_dim = tc.get("head_dim") or tc["hidden_size"] // heads
    return 2 * kv_heads * head_dim * 2


def cache_bytes(tc, context, users=1):
    """KV cache in bytes, and how many layers had to be left out."""
    kept = tokens_kept(tc, context)
    return kv_bytes(tc) * sum(k or 0 for k in kept) * users, kept.count(None)


def weight_sizes(info, config):
    """(label, bytes) for each precision, or for the one a quantized copy has."""
    if any(c.get(k) for c in (config, text_config(config))
           for k in ("quantization", "quantization_config")):
        # Packed weights: the tensors hold fewer numbers than the model has, so
        # the parameter count is no use here. The size of the files is.
        files = [f.size or 0 for f in info.siblings
                 if f.rfilename.endswith(".safetensors") and "/" not in f.rfilename]
        return [("stored", sum(files))] if sum(files) else []
    if not info.safetensors:
        return []
    return [(name, info.safetensors.total * bits / 8) for name, bits in BITS.items()]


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
    tc = fill_in(config, text_config(config))
    info = HfApi().model_info(a.repo, files_metadata=True)
    card = info.card_data or {}

    print(f"Model:         {a.repo}")
    print(f"model_type:    {config.get('model_type')}")
    print(f"1. MLX support: {mlx_support(config)}")
    licence = card.get("license")
    if licence == "other":
        licence = f"other ({card.get('license_name')}), read it"
    print(f"2. Licence:     {licence}")

    if not tc.get("num_attention_heads"):
        print("3. Memory:      the config leaves out the number of attention heads, and mlx-lm "
              "didn't fill it in, can't go further")
        return
    kinds = layer_kinds(tc)
    cache, unknown = cache_bytes(tc, a.context, a.users)
    print(f"3. Memory:      {sum(k in FULL for k in kinds)} of {len(kinds)} layers keep "
          f"every token, {kv_bytes(tc):,} bytes per token in each")
    sliding = sum(k in SLIDING for k in kinds)
    if sliding and tc.get("sliding_window"):
        print(f"               {sliding} layers keep the last {tc['sliding_window']:,} tokens")
    print(f"               cache for {a.users} x {a.context:,} tokens: {cache / 1e9:.2f} GB")
    if unknown:
        names = sorted({k for k, n in zip(kinds, tokens_kept(tc, a.context)) if n is None})
        print(f"               PARTIAL ESTIMATE: {unknown} layers not counted ({', '.join(names)})")
    sizes = weight_sizes(info, config)
    if not sizes:
        print("               weight size not published, can't go further")
        return
    if sizes[0][0] == "stored":
        print("               already quantized, so only the stored size is shown")
    else:
        print(f"               parameters: {info.safetensors.total / 1e9:.2f}B")
    budget = gpu_budget()
    if budget:
        print(f"               GPU budget on this Mac: {budget / 1e9:.1f} GB, a recommendation")
    for name, weights in sizes:
        total = weights + cache
        speed = a.bandwidth * 1e9 / total
        left = ""
        if budget and not unknown:
            left = f", {(budget - total) / 1e9:+6.1f} GB left"
        print(f"   {name:>6}: weights {weights / 1e9:6.1f} GB, with cache {total / 1e9:6.1f} GB"
              f"{left}, decode ceiling {speed:5.1f} tok/s per user")
    if budget and not unknown:
        print("   What's left has to cover working memory, which isn't counted. Test a long")
        print("   prompt with every user active before you rely on it.")
    if is_moe(tc):
        print("   Note: this is a mixture-of-experts model. Decode reads only some of the")
        print("   experts per token, so the real ceiling for one user is higher than shown.")
    print("4. Quality:     run it on your own examples before you rely on it.")


if __name__ == "__main__":
    main()

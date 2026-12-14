"""The same model in PyTorch (MPS) and MLX on one Mac: the code for Chapter 04.

Usage:
  python compare.py torch     run PyTorch on MPS, write results_torch.json
  python compare.py mlx       run MLX, write results_mlx.json
  python compare.py compare   print both side by side

Same model (Qwen2.5-0.5B-Instruct, bf16), same prompt token ids (one HF tokenizer),
greedy decoding, a fixed number of new tokens, and one .item() per step in both
frameworks, as a real chat loop would need to detokenize and stop.
"""
import json
import statistics
import sys
import time

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
PARA = ("Rivers carry water from the hills down to the sea. Along the way they cut "
        "valleys, feed farms and fill the lakes that towns rely on through the dry "
        "summer months. ")
PROMPT_LENGTHS = [32, 1024]
GEN = 256
REPEATS = 3


def prompt_ids(n):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    ids = tok(PARA * 300, add_special_tokens=False)["input_ids"]
    assert len(ids) >= n, (len(ids), n)
    return ids[:n]


def setup_torch():
    import torch
    from transformers import AutoModelForCausalLM, DynamicCache
    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("mps").eval()
    load_s = time.perf_counter() - t0

    def once(ids):
        with torch.inference_mode():
            x = torch.tensor([ids], device="mps")
            cache = DynamicCache(config=model.config)
            torch.mps.synchronize()
            t0 = time.perf_counter()
            out = model(x, cache=cache, use_cache=True)
            nxt = int(out.logits[0, -1].argmax().item())
            t1 = time.perf_counter()
            toks = [nxt]
            for _ in range(GEN - 1):
                out = model(torch.tensor([[nxt]], device="mps"), cache=cache, use_cache=True)
                nxt = int(out.logits[0, -1].argmax().item())
                toks.append(nxt)
            t2 = time.perf_counter()
        return t1 - t0, t2 - t1, toks

    def mem_gb():
        return torch.mps.driver_allocated_memory() / 1e9

    info = {"framework": "pytorch-mps", "version": torch.__version__,
            "memory_note": "max of torch.mps.driver_allocated_memory() after each run"}
    return once, mem_gb, (lambda: None), load_s, info


def setup_mlx():
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache
    t0 = time.perf_counter()
    model, _ = load(MODEL)
    load_s = time.perf_counter() - t0

    def once(ids):
        cache = make_prompt_cache(model)
        x = mx.array([ids])
        t0 = time.perf_counter()
        logits = model(x, cache=cache)
        nxt = int(mx.argmax(logits[0, -1]).item())
        t1 = time.perf_counter()
        toks = [nxt]
        for _ in range(GEN - 1):
            logits = model(mx.array([[nxt]]), cache=cache)
            nxt = int(mx.argmax(logits[0, -1]).item())
            toks.append(nxt)
        t2 = time.perf_counter()
        return t1 - t0, t2 - t1, toks

    def mem_gb():
        return mx.get_peak_memory() / 1e9

    info = {"framework": "mlx", "version": mx.__version__,
            "memory_note": "mx.get_peak_memory() over the whole run"}
    return once, mem_gb, mx.reset_peak_memory, load_s, info


def run(fw):
    once, mem_gb, reset, load_s, info = setup_torch() if fw == "torch" else setup_mlx()
    reset()
    once(prompt_ids(32))
    info["model"] = MODEL
    info["load_s"] = round(load_s, 2)
    info["new_tokens"] = GEN
    info["repeats"] = REPEATS
    info["runs"] = {}
    peak = 0.0
    for n in PROMPT_LENGTHS:
        ids = prompt_ids(n)
        pre, dec, toks = [], [], None
        for _ in range(REPEATS):
            p_s, d_s, toks = once(ids)
            pre.append(n / p_s)
            dec.append((GEN - 1) / d_s)
            peak = max(peak, mem_gb())
        info["runs"][str(n)] = {
            "prefill_tok_s_median": round(statistics.median(pre), 1),
            "decode_tok_s_median": round(statistics.median(dec), 1),
            "prefill_all": [round(v, 1) for v in pre],
            "decode_all": [round(v, 1) for v in dec],
            "first_64_tokens": toks[:64],
        }
        print(fw, "prompt", n, "prefill", info["runs"][str(n)]["prefill_tok_s_median"],
              "tok/s, decode", info["runs"][str(n)]["decode_tok_s_median"], "tok/s", flush=True)
    info["peak_memory_gb"] = round(peak, 2)
    out = f"results_{fw}.json"
    with open(out, "w") as f:
        json.dump(info, f, indent=2)
    print("peak memory", info["peak_memory_gb"], "GB, load", info["load_s"], "s, wrote", out)


def leading_match(a, b):
    k = 0
    for x, y in zip(a, b):
        if x != y:
            break
        k += 1
    return k


def compare():
    t = json.load(open("results_torch.json"))
    m = json.load(open("results_mlx.json"))
    print(f"PyTorch {t['version']} on MPS  vs  MLX {m['version']}   model {t['model']} bf16, {t['new_tokens']} new tokens, median of {t['repeats']}")
    print(f"{'':28}{'PyTorch MPS':>14}{'MLX':>12}{'MLX / PyTorch':>16}")
    for n in t["runs"]:
        for key, label in (("prefill_tok_s_median", "prefill tok/s"), ("decode_tok_s_median", "decode tok/s")):
            a, b = t["runs"][n][key], m["runs"][n][key]
            print(f"{label + ', prompt ' + n:28}{a:>14}{b:>12}{b / a:>15.2f}x")
        k = leading_match(t["runs"][n]["first_64_tokens"], m["runs"][n]["first_64_tokens"])
        print(f"{'same greedy tokens, prompt ' + n:28}{k:>14} of 64")
    print(f"{'peak memory GB':28}{t['peak_memory_gb']:>14}{m['peak_memory_gb']:>12}")
    print(f"{'load s':28}{t['load_s']:>14}{m['load_s']:>12}")
    print("memory is measured differently:", t["memory_note"], "/", m["memory_note"])


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else ""
    if arg in ("torch", "mlx"):
        run(arg)
    elif arg == "compare":
        compare()
    else:
        sys.exit(__doc__)

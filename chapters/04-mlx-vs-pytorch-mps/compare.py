"""The same model in PyTorch (MPS) and MLX on one Mac: the code for Chapter 04.

Usage:
  python compare.py torch     run PyTorch on MPS, write results_torch.json
  python compare.py mlx       run MLX, write results_mlx.json
  python compare.py compare   print both side by side

Another model, or another precision of it in MLX:
  python compare.py torch --model Qwen/Qwen3-8B --out torch_8b.json
  python compare.py mlx --model mlx-community/Qwen3-8B-4bit --out mlx_8b_4bit.json
  python compare.py compare torch_8b.json mlx_8b_4bit.json

Same prompt token ids (one HF tokenizer), greedy decoding, a fixed number of new
tokens, and one .item() per step in both frameworks, as a real chat loop would need
to detokenize and stop. PyTorch runs at bf16. MLX runs at the precision the weights
are stored in. The default model is Qwen2.5-0.5B-Instruct, stored in bf16.
"""
import argparse
import hashlib
import json
import statistics
import time

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
PARA = ("Rivers carry water from the hills down to the sea. Along the way they cut "
        "valleys, feed farms and fill the lakes that towns rely on through the dry "
        "summer months. ")
PROMPT_LENGTHS = [32, 1024]
GEN = 256
REPEATS = 3


def prompt_ids(name, n):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    ids = tok(PARA * 300, add_special_tokens=False)["input_ids"]
    assert len(ids) >= n, (len(ids), n)
    return ids[:n]


def setup_torch(name):
    import torch
    from transformers import AutoModelForCausalLM, DynamicCache
    t0 = time.perf_counter()
    # device_map reads each weight straight into GPU memory (it needs accelerate).
    # .to("mps") would build the model on the CPU first, then copy it.
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, device_map="mps").eval()
    load_s = time.perf_counter() - t0
    weights = sum(p.numel() * p.element_size() for p in model.parameters())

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
            "weights_gb": round(weights / 1e9, 3),
            "memory_key": "driver_memory_after_runs_gb",
            "memory_note": "largest torch.mps.driver_allocated_memory() read after each timed run "
                           "returned; includes memory the allocator keeps in reserve"}
    return once, mem_gb, (lambda: None), load_s, info


def setup_mlx(name):
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache
    t0 = time.perf_counter()
    model, _ = load(name)
    load_s = time.perf_counter() - t0
    weights = sum(v.nbytes for _, v in tree_flatten(model.parameters()))
    if mx.metal.is_available():  # keep the weights resident, as mlx_lm generate does
        mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])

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
            "weights_gb": round(weights / 1e9, 3),
            "memory_key": "peak_active_memory_gb",
            "memory_note": "mx.get_peak_memory(), reset after loading, so it covers the warm-up "
                           "and every timed run"}
    return once, mem_gb, mx.reset_peak_memory, load_s, info


def run(fw, name, out):
    once, mem_gb, reset, load_s, info = setup_torch(name) if fw == "torch" else setup_mlx(name)
    reset()
    once(prompt_ids(name, 32))
    info["model"] = name
    info["load_s"] = round(load_s, 2)
    info["new_tokens"] = GEN
    info["repeats"] = REPEATS
    info["runs"] = {}
    peak = 0.0
    for n in PROMPT_LENGTHS:
        ids = prompt_ids(name, n)
        pre, dec, toks = [], [], None
        for _ in range(REPEATS):
            p_s, d_s, toks = once(ids)
            pre.append(n / p_s)
            dec.append((GEN - 1) / d_s)
            peak = max(peak, mem_gb())
        info["runs"][str(n)] = {
            "prefill_tok_s_median": round(statistics.median(pre), 1),
            "decode_tok_s_median": round(statistics.median(dec), 2),
            "prefill_all": [round(v, 1) for v in pre],
            "decode_all": [round(v, 2) for v in dec],
            "prompt_sha": hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:12],
            "first_64_tokens": toks[:64],
        }
        print(fw, "prompt", n, "prefill", info["runs"][str(n)]["prefill_tok_s_median"],
              "tok/s, decode", info["runs"][str(n)]["decode_tok_s_median"], "tok/s", flush=True)
    key = info.pop("memory_key")  # the two frameworks measure different things
    info[key] = round(peak, 2)
    with open(out, "w") as f:
        json.dump(info, f, indent=2)
    print(key, info[key], "load", info["load_s"], "s, wrote", out)


def leading_match(a, b):
    k = 0
    for x, y in zip(a, b):
        if x != y:
            break
        k += 1
    return k


def compare(torch_file, mlx_file):
    t = json.load(open(torch_file))
    m = json.load(open(mlx_file))
    print(f"PyTorch {t['version']} on MPS  vs  MLX {m['version']}   {t['new_tokens']} new tokens, median of {t['repeats']}")
    print(f"PyTorch: {t['model']}   MLX: {m['model']}")
    print(f"{'':28}{'PyTorch MPS':>14}{'MLX':>12}{'MLX / PyTorch':>16}")
    for n in t["runs"]:
        if t["runs"][n].get("prompt_sha") != m["runs"][n].get("prompt_sha"):
            raise SystemExit(f"the two files used different prompts at length {n}")
        for key, label in (("prefill_tok_s_median", "prefill tok/s"), ("decode_tok_s_median", "decode tok/s")):
            a, b = t["runs"][n][key], m["runs"][n][key]
            print(f"{label + ', prompt ' + n:28}{a:>14}{b:>12}{b / a:>15.2f}x")
        k = leading_match(t["runs"][n]["first_64_tokens"], m["runs"][n]["first_64_tokens"])
        print(f"{'same greedy tokens, prompt ' + n:28}{k:>14} of 64")
    print(f"{'driver memory after runs GB':28}{t['driver_memory_after_runs_gb']:>14}{'-':>12}")
    print(f"{'peak active memory GB':28}{'-':>14}{m['peak_active_memory_gb']:>12}")
    print(f"{'load s':28}{t['load_s']:>14}{m['load_s']:>12}")
    print("PyTorch memory:", t["memory_note"])
    print("MLX memory:", m["memory_note"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["torch", "mlx", "compare"])
    ap.add_argument("files", nargs="*", help="for compare: the PyTorch file, then the MLX file")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--out", help="default: results_<framework>.json")
    args = ap.parse_args()
    if args.action == "compare":
        if len(args.files) not in (0, 2):
            ap.error("compare takes no files, or two: the PyTorch file, then the MLX file")
        compare(*(args.files or ["results_torch.json", "results_mlx.json"]))
    else:
        if args.files:
            ap.error("files are only for compare")
        run(args.action, args.model, args.out or f"results_{args.action}.json")

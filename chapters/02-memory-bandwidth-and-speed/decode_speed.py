"""Measure decode speed for one configuration of an MLX model.

Runs greedy generation (temperature 0) so that two runs can be compared
token for token. Reports decode tokens per second, how many output tokens
came from a draft model, and peak memory. Optionally saves the token ids
and compares them with a saved reference run. For the long prompt it also
checks the answers against the table, which is generated from a fixed seed.

Examples:
  python decode_speed.py --model mlx-community/Qwen3-8B-4bit --prompt code --save base_code.json
  python decode_speed.py --model mlx-community/Qwen3-8B-4bit --prompt code \
      --draft-model mlx-community/Qwen3-0.6B-4bit --num-draft-tokens 3 --reference base_code.json
  python decode_speed.py --model mlx-community/Qwen3-8B-4bit --prompt long \
      --kv-bits 8

Written against mlx-lm 0.32.2.
"""

import argparse
import json
import random
import re

import mlx.core as mx
from mlx_lm import load, stream_generate

PROMPTS = {
    "code": (
        "Write a Python function that reads a CSV file and returns the sum of "
        "a numeric column given by name. Include type hints and a docstring. "
        "Reply with code only."
    ),
    "prose": (
        "Write a short story about a lighthouse keeper who finds an unexpected "
        "visitor on the rocks one winter morning."
    ),
}

COLOURS = ["red", "blue", "green", "black", "white", "grey", "orange", "yellow"]
PARTS = ["bracket", "hinge", "spring", "washer", "bolt", "gasket", "pulley", "clamp"]


def table_rows(rows):
    """The inventory table, generated from a fixed seed."""
    rng = random.Random(0)
    out = []
    for i in range(1, rows + 1):
        out.append(
            (
                f"P{i:04d}",
                rng.choice(PARTS),
                rng.choice(COLOURS),
                f"W{rng.randint(1, 9)}",
                rng.randint(1, 5000),
                rng.randint(100, 9999) / 100,
            )
        )
    return out


def lookups(rows):
    """Three rows spread through the table, and the field asked about in each."""
    table = table_rows(rows)
    picks = [
        (table[int(rows * 0.18)], "quantity", 4),
        (table[int(rows * 0.66)], "warehouse", 3),
        (table[int(rows * 0.90)], "colour", 2),
    ]
    return [(r[0], field, str(r[i])) for r, field, i in picks]


def long_prompt(rows):
    """A repeatable long prompt: an inventory table plus three lookups in it."""
    lines = ["id, part, colour, warehouse, quantity, unit price"]
    for r in table_rows(rows):
        lines.append(f"{r[0]}, {r[1]}, {r[2]}, {r[3]}, {r[4]}, {r[5]:.2f}")
    table = "\n".join(lines)
    questions = "\n".join(
        f"{n}. What is the {field} of {rid}?"
        for n, (rid, field, _) in enumerate(lookups(rows), 1)
    )
    return (
        "Here is an inventory table.\n\n" + table + "\n\n"
        "Answer these questions on three numbered lines, one short answer per line.\n"
        + questions
    )


def check_long_answer(text, rows):
    """Score each numbered answer line against the seeded table."""
    lines = text.splitlines()
    results = []
    for n, (rid, field, truth) in enumerate(lookups(rows), 1):
        line = next((l for l in lines if re.match(rf"\s*\**{n}[.)]", l)), "")
        ok = re.search(rf"(?<![\w.]){re.escape(truth)}(?!\w|\.\d)", line, re.IGNORECASE)
        results.append(f"{rid} {field} {'right' if ok else 'wrong'} (true {truth})")
    return "; ".join(results)


def build_prompt(tokenizer, name, rows):
    text = long_prompt(rows) if name == "long" else PROMPTS[name]
    messages = [{"role": "user", "content": text}]
    try:
        return tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, add_generation_prompt=True)


def compare(tokens, reference_path, tokenizer):
    with open(reference_path) as f:
        saved = json.load(f)
    ref = saved["tokens"]
    margins = saved.get("margins")
    n = min(len(tokens), len(ref))
    for i in range(n):
        if tokens[i] != ref[i]:
            msg = (
                f"differs from reference at token {i} of {n}: "
                f"{tokenizer.decode([tokens[i]])!r} here, {tokenizer.decode([ref[i]])!r} in reference"
            )
            if margins:
                msg += f"; reference top-1 vs top-2 log-prob margin there {margins[i]:.3f}"
            return msg
    if len(tokens) != len(ref):
        return f"same for the first {n} tokens, then lengths differ ({len(tokens)} vs {len(ref)})"
    return f"identical to reference ({n} tokens)"


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", required=True)
    p.add_argument("--prompt", choices=["code", "prose", "long"], default="code")
    p.add_argument("--rows", type=int, default=320, help="table rows for --prompt long")
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--draft-model", default=None)
    p.add_argument("--num-draft-tokens", type=int, default=3)
    p.add_argument("--kv-bits", type=int, default=None)
    p.add_argument("--kv-group-size", type=int, default=64)
    p.add_argument("--quantized-kv-start", type=int, default=5000)
    p.add_argument("--prefill-step-size", type=int, default=None)
    p.add_argument("--save", default=None, help="save token ids and text to this JSON file")
    p.add_argument("--reference", default=None, help="compare token ids with this saved run")
    p.add_argument("--show-text", action="store_true")
    args = p.parse_args()

    model, tokenizer = load(args.model)
    draft = None
    if args.draft_model:
        draft, draft_tok = load(args.draft_model)
        if draft_tok.vocab_size != tokenizer.vocab_size:
            raise SystemExit("Draft tokenizer does not match the main model's tokenizer.")

    prompt = build_prompt(tokenizer, args.prompt, args.rows)

    kwargs = dict(
        kv_bits=args.kv_bits,
        kv_group_size=args.kv_group_size,
        quantized_kv_start=args.quantized_kv_start,
    )
    if draft is not None:
        kwargs["num_draft_tokens"] = args.num_draft_tokens
    if args.prefill_step_size:
        kwargs["prefill_step_size"] = args.prefill_step_size

    # Warm up so the timed run doesn't include first-call setup. Use the same settings,
    # and quantize the cache from the start so that path is warm too.
    warm = kwargs | ({"quantized_kv_start": 0} if args.kv_bits else {})
    for _ in stream_generate(model, tokenizer, "Hello", max_tokens=8, draft_model=draft, **warm):
        pass
    mx.reset_peak_memory()

    # The first response arrives once the prompt is processed, so the peak
    # at that point is the prefill peak. Reset it to see the decode peak.
    tokens, margins, from_draft, text, last = [], [], 0, [], None
    prefill_peak = None
    for r in stream_generate(
        model, tokenizer, prompt, max_tokens=args.max_tokens, draft_model=draft, **kwargs
    ):
        if prefill_peak is None:
            prefill_peak = mx.get_peak_memory() / 1e9
            mx.reset_peak_memory()
        tokens.append(r.token)
        from_draft += int(r.from_draft)
        text.append(r.text)
        if args.save:
            top2 = mx.sort(mx.topk(r.logprobs, 2))
            margins.append((top2[1] - top2[0]).item())
        last = r
    decode_peak = mx.get_peak_memory() / 1e9
    answer = "".join(text)

    print(f"model              {args.model}")
    if draft is not None:
        print(f"draft model        {args.draft_model} ({args.num_draft_tokens} draft tokens)")
    if args.kv_bits:
        print(f"kv cache           {args.kv_bits}-bit, group {args.kv_group_size}, from token {args.quantized_kv_start}")
    print(f"prompt             {args.prompt}, {last.prompt_tokens} tokens, {last.prompt_tps:.1f} tok/s")
    print(f"generated          {last.generation_tokens} tokens ({last.finish_reason})")
    print(f"decode             {last.generation_tps:.1f} tok/s")
    if draft is not None:
        share = from_draft / max(len(tokens), 1)
        print(f"from draft         {from_draft} of {len(tokens)} tokens ({share:.0%})")
    print(f"peak memory        prefill {prefill_peak:.3f} GB, decode {decode_peak:.3f} GB")
    if args.prompt == "long":
        print(f"answer             {check_long_answer(answer, args.rows)}")
    if args.reference:
        print(f"output             {compare(tokens, args.reference, tokenizer)}")
    if args.show_text:
        print("-" * 40)
        print(answer)
    if args.save:
        with open(args.save, "w") as f:
            json.dump({"tokens": tokens, "margins": margins, "text": answer}, f)


if __name__ == "__main__":
    main()

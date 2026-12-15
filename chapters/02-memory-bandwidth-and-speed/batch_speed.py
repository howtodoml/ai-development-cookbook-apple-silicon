"""Measure decode speed when an MLX model serves several requests at once.

Runs greedy generation on a batch of short requests for a fixed number of
tokens. Reports tokens per second for the whole batch and for each request,
the median over the repeats. Timing starts at the first decoded token, so the
prompts aren't counted. The first batch size is run once more beforehand as a
warm-up.

--same gives every request the same prompt, so in a mixture-of-experts model
they all pick the same experts. --count-experts adds an untimed run that
counts how many different experts each layer uses per step.

Examples:
  python batch_speed.py --model mlx-community/Qwen3-30B-A3B-4bit --count-experts
  python batch_speed.py --model mlx-community/Qwen3-30B-A3B-4bit --same
  python batch_speed.py --model mlx-community/Qwen3-8B-4bit --batch 1 8 32

Written against mlx-lm 0.32.2.
"""

import argparse
import json
import statistics
import time

import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import BatchGenerator
from mlx_lm.models import switch_layers

TOPICS = """how tides work|why bread rises|the rules of chess|how a bicycle stays upright
the water cycle|how vaccines work|what inflation is|the causes of the First World War
how to read a map|why leaves change colour|how a refrigerator works|the life of a star
binary search|how coffee is roasted|the history of paper|what a black hole is
how bridges carry loads|the basics of sailing|why we dream|how volcanoes form
public key cryptography|how to grow tomatoes|the Silk Road|what makes glass transparent
how a piano makes sound|plate tectonics|the French Revolution|how bees make honey
what a haiku is|how GPS finds a position|the rules of cricket|why the sky is blue
how compilers work|the migration of birds|what DNA does|how cheese is made
the Great Wall of China|how to sharpen a knife|what causes earthquakes|how airplanes fly
supply and demand|the invention of printing|how memory works|what a fugue is
how solar panels work|the Roman aqueducts|why ice floats|how to bake a pie crust
the theory of evolution|how elections are counted|what a sonnet is|how batteries store energy
the moons of Jupiter|how rivers shape valleys|what a hash table is|how silk is made
the Ottoman Empire|how the heart pumps blood|why metals conduct heat|how to tie a bowline
the discovery of penicillin|how clouds form|what jazz is|how locks and keys work"""
TOPICS = [t for line in TOPICS.splitlines() for t in line.split("|")]


def build_prompts(tokenizer, batch, same):
    topics = TOPICS[:1] * batch if same else TOPICS[:batch]
    return [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": f"Explain {t} in four paragraphs."}],
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for t in topics
    ]


def decode(model, prompts, tokens):
    """Decode a full batch. Returns tokens/s for the batch, after the first token."""
    batch = len(prompts)
    gen = BatchGenerator(
        model,
        max_tokens=tokens,  # no stop tokens, so every request runs to the end
        prefill_batch_size=batch,
        completion_batch_size=batch,
    )
    gen.insert(prompts)
    times = []
    while responses := gen.next_generated():
        assert len(responses) == batch, "the batch wasn't full"
        times.append(time.perf_counter())
    gen.close()
    assert len(times) == tokens
    return batch * (tokens - 1) / (times[-1] - times[0])


def count_experts(model, prompts, tokens):
    """Average number of different experts per layer in one decode step."""
    picked = []
    original = switch_layers.SwitchGLU.__call__

    def record(self, x, indices):
        if x.shape[1] == 1:  # a decode step, not the prompt
            picked.append(indices)
        return original(self, x, indices)

    switch_layers.SwitchGLU.__call__ = record
    try:
        decode(model, prompts, tokens)
    finally:
        switch_layers.SwitchGLU.__call__ = original
    if not picked:
        return None
    mx.eval(picked)
    return statistics.mean(len(set(p.flatten().tolist())) for p in picked)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model", required=True)
    ap.add_argument("--batch", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    ap.add_argument("--tokens", type=int, default=128)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--same", action="store_true")
    ap.add_argument("--count-experts", action="store_true")
    ap.add_argument("--out", help="write the results to this JSON file")
    args = ap.parse_args()
    if max(args.batch) > len(TOPICS):
        ap.error(f"the largest batch is {len(TOPICS)}")

    model, tokenizer = load(args.model)
    decode(model, build_prompts(tokenizer, args.batch[0], args.same), args.tokens)

    rows = []
    print(f"{args.model}, {'same prompt' if args.same else 'different prompts'}")
    print(f"{'batch':>5}{'tok/s':>9}{'per request':>13}{'ms/step':>9}{'peak GB':>9}{'experts':>9}")
    for batch in args.batch:
        prompts = build_prompts(tokenizer, batch, args.same)
        mx.clear_cache()
        mx.reset_peak_memory()
        runs = [decode(model, prompts, args.tokens) for _ in range(args.repeats)]
        peak = mx.get_peak_memory() / 1e9
        tps = statistics.median(runs)
        experts = count_experts(model, prompts, args.tokens) if args.count_experts else None
        rows.append(
            {
                "batch": batch,
                "tok_s": round(tps, 2),
                "tok_s_all": [round(r, 2) for r in runs],
                "ms_per_step": round(1000 * batch / tps, 2),
                "peak_gb": round(peak, 2),
                "experts_per_layer": None if experts is None else round(experts, 2),
            }
        )
        shown = "" if experts is None else f"{experts:.1f}"
        print(
            f"{batch:>5}{tps:>9.1f}{tps / batch:>13.1f}{1000 * batch / tps:>9.1f}{peak:>9.2f}{shown:>9}",
            flush=True,
        )
    if args.out:
        with open(args.out, "w") as f:
            json.dump(
                {"model": args.model, "same_prompt": args.same, "tokens": args.tokens, "rows": rows},
                f,
                indent=2,
            )


if __name__ == "__main__":
    main()

"""Exact-match accuracy on the mlx-community/wikisql test set.

Generates greedily from each test prompt, takes the first line of the
answer, and compares it with the reference SQL two ways:
  exact       - identical after trimming spaces at both ends
  normalised  - identical after also lower-casing, collapsing runs of
                spaces and dropping a trailing semicolon
It also counts the answers that match as a whole, with nothing after the
first line. Both comparisons are on the text, not the meaning: lower-casing
treats the values 'US' and 'us' as the same, and SQL doesn't. --out keeps
each complete answer.

Usage:
    python score_wikisql.py --model <path or repo> [--adapter-path <path>]
                            --name <label> [--limit 100] [--out answers.jsonl]
    python score_wikisql.py --llama-server http://127.0.0.1:8091 --name <label>
                            [--limit 100] [--out answers.jsonl]
    python score_wikisql.py --dump-prompts <folder> [--limit 100]

    python score_wikisql.py --score-dir <outputs> --prompts <folder> --name <label>

--dump-prompts writes each prompt to <folder>/NNN.txt, byte for byte,
plus the references to <folder>/refs.jsonl, for engines run outside Python.
--score-dir scores the NNN.out files that Core AI's llm-runner printed for
those prompts.
--llama-server sends each prompt, unchanged, to a running llama-server's
/completion endpoint, greedily, so a GGUF file is scored the same way.
"""

import argparse
import json
import re
import time
import urllib.request
from pathlib import Path

from datasets import load_dataset
from mlx_lm import load, stream_generate


def split_example(text):
    prompt, sep, answer = text.partition("\nA:")
    if not sep:
        raise ValueError(f"no '\\nA:' in example: {text[:80]!r}")
    return prompt + sep, answer.strip()


def parse_llm_runner(text):
    """Answer text and generated-token count from llm-runner's stdout."""
    _, sep, rest = text.partition("Generating...\n")
    if not sep:
        raise ValueError("no 'Generating...' line")
    # The summary's heading starts with a clock symbol, which isn't part of the answer.
    answer = re.split(r"\n[^\n]*Performance Summary", rest)[0]
    m = re.search(r"^Generation:\s+[\d.]+ms, (\d+) tokens", rest, re.M)
    return answer, int(m.group(1)) if m else None


def server_generate(url, prompt, max_tokens):
    """Greedy completion of a raw prompt from llama.cpp's llama-server.

    A GGUF file can carry the model's own sampling defaults, copied from
    generation_config.json, and llama.cpp applies them to any setting the
    request leaves out. Qwen's include a repetition penalty of 1.1, so it
    is turned off here along with everything else that isn't greedy.
    """
    body = json.dumps({"prompt": prompt, "n_predict": max_tokens,
                       "temperature": 0, "top_k": 1,
                       "repeat_penalty": 1.0,
                       "cache_prompt": False}).encode()
    req = urllib.request.Request(url.rstrip("/") + "/completion", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        out = json.load(r)
    finish = "stop" if out["stop_type"] in ("eos", "word") else "length"
    return out["content"], finish


def normalise(sql):
    sql = re.sub(r"\s+", " ", sql.strip().lower())
    return sql.rstrip(";").strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--adapter-path")
    ap.add_argument("--name")
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--out")
    ap.add_argument("--dump-prompts")
    ap.add_argument("--score-dir")
    ap.add_argument("--prompts")
    ap.add_argument("--llama-server")
    args = ap.parse_args()

    if args.score_dir:
        score_files(args)
        return

    test = load_dataset("mlx-community/wikisql", split="test")
    rows = [split_example(r["text"]) for r in test.select(range(min(args.limit, len(test))))]

    if args.dump_prompts:
        folder = Path(args.dump_prompts).expanduser()
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / "refs.jsonl", "w") as f:
            for i, (prompt, ref) in enumerate(rows):
                (folder / f"{i:03d}.txt").write_bytes(prompt.encode())
                f.write(json.dumps({"i": i, "ref": ref}) + "\n")
        print(f"wrote {len(rows)} prompts to {folder}")
        return
    if not ((args.model or args.llama_server) and args.name):
        ap.error("--model or --llama-server, and --name, are needed "
                 "unless --dump-prompts is given")

    if args.llama_server:
        def generate(prompt):
            return server_generate(args.llama_server, prompt, args.max_tokens)
    else:
        model, tok = load(args.model, adapter_path=args.adapter_path)

        def generate(prompt):
            text, finish = "", None
            for r in stream_generate(model, tok, prompt, max_tokens=args.max_tokens):
                text += r.text
                finish = r.finish_reason
            return text, finish

    exact = norm = full = stopped = 0
    records = []
    t0 = time.perf_counter()
    for i, (prompt, ref) in enumerate(rows):
        text, finish = generate(prompt)
        got = text.strip().split("\n")[0].strip()
        e = got == ref
        n = normalise(got) == normalise(ref)
        f = text.strip() == ref
        exact += e
        norm += n
        full += f
        stopped += finish == "stop"
        records.append({"i": i, "ref": ref, "got": got, "exact": e,
                        "normalised": n, "full": f, "finish": finish, "text": text})
    secs = time.perf_counter() - t0

    total = len(rows)
    print(f"{args.name}: exact {exact}/{total}, normalised {norm}/{total}, "
          f"whole answer exact {full}/{total}, stopped by itself {stopped}/{total}, {secs:.0f} s")
    if args.out:
        with open(args.out, "a") as f:
            for rec in records:
                f.write(json.dumps({"name": args.name, **rec}) + "\n")


def score_files(args):
    refs = [json.loads(l) for l in open(Path(args.prompts).expanduser() / "refs.jsonl")]
    out_dir = Path(args.score_dir).expanduser()
    exact = norm = full = stopped = 0
    records = []
    for r in refs:
        text = (out_dir / f"{r['i']:03d}.out").read_text()
        answer, tokens = parse_llm_runner(text)
        got = answer.strip().split("\n")[0].strip()
        e = got == r["ref"]
        n = normalise(got) == normalise(r["ref"])
        f = answer.strip() == r["ref"]
        stop = tokens is not None and tokens < args.max_tokens
        exact += e
        norm += n
        full += f
        stopped += stop
        records.append({"i": r["i"], "ref": r["ref"], "got": got, "exact": e,
                        "normalised": n, "full": f, "finish": "stop" if stop else "length",
                        "text": answer})
    total = len(refs)
    print(f"{args.name}: exact {exact}/{total}, normalised {norm}/{total}, "
          f"whole answer exact {full}/{total}, stopped by itself {stopped}/{total}")
    if args.out:
        with open(args.out, "a") as f:
            for rec in records:
                f.write(json.dumps({"name": args.name, **rec}) + "\n")


if __name__ == "__main__":
    main()

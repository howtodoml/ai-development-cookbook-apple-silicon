"""Answer questions about a folder of documents, with nothing leaving the Mac.

Splits Markdown files into passages, finds the ones that fit a question, and
gives them to a local model, which has to name the passage it used. Two kinds
of search are built in: by meaning, with an embedding model, and by shared
words (BM25). --search both merges the two rankings.

Ask one question about your own folder:
    python ask_folder.py ~/notes --model mlx-community/Qwen3-4B-4bit
        --ask "When does the lease end?"

Run the built-in test, on chapters 00 to 08 of this book:
    python ask_folder.py ../../../.. --test search
    python ask_folder.py ../../../.. --test answers
        --model mlx-community/Qwen3-4B-4bit
        [--search both] [--top 6] [--rewrite] [--wording plain] [--out results.json]

The answer key fits the text at commit f27424c. Later text also covers macOS 27.3,
which gives two of the questions a second right answer. See ../README.md.

Check the scoring itself, without a model:
    python ask_folder.py ../../../.. --test scoring

Test another program that answers the same questions, such as the Swift version:
    python ask_folder.py --write questions.json
    python ask_folder.py ../../../.. --score answers.json

--top 0 skips the search and puts every passage in the prompt. --rewrite shows
the model the folder's headings and has it put the question in the documents'
own words before searching.

Written against mlx-lm 0.32.2. Searching by meaning also needs torch.
"""

import argparse
import copy
import hashlib
import json
import math
import re
import statistics
import time
from collections import Counter
from pathlib import Path

EMBEDDER = "BAAI/bge-base-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
MAX_WORDS = 180
RULES = """Answer the question using only the numbered passages above.
Reply with one short sentence, then the number of the passage you used in square brackets, like [3].
If the passages don't contain the answer, reply with exactly: Not in these documents."""
REWRITE = """These are the headings of a set of documents:
{headings}

Someone who doesn't know the documents asks: {question}

Rewrite the question twice, using the technical terms these documents would use.
Keep every number and name. Reply with the two questions only, one on each line."""

# The same question in the book's words and in plain words, a pattern that a right
# answer has to contain, and a pattern that marks a passage with the answer.
TEST = [
    ("How much memory may the GPU use on the 32 GB M5 test machine?",
     "How big a model can the graphics chip hold on the laptop used here?",
     r"24\.96|26[.,]8",
     r"24\.96 GiB|26\.8 GB|26,800,603,136"),
    ("What is the memory bandwidth of the base M5?",
     "How quickly can the laptop used here move data in and out of RAM?",
     r"(?<![\d.])153(?!\.?\d)",
     "153 GB/s"),
    ("How many bits per weight does MLX 4-bit use at a group size of 32?",
     "If the blocks that share a scale shrink to 32, how much storage does each number "
     "take at 4-bit?",
     r"(?<![\d.])5(\.0)?(?!\.?\d)",
     r"group 32 \| 5\.0|group size of 32 would add a full bit"),
    ("How fast did Qwen3-30B-A3B decode for 32 requests at once, in total?",
     "With 32 people asking at the same time, what total speed did the larger sparse model"
     " reach?",
     "185",
     r"\| 32 \| 185\.0|\| 32 \| 172\.9"),
    ("How many requests does it take before MLX groups tokens that use the same expert?",
     "How busy does the server have to be before the sparse model suddenly gets faster?",
     r"(?<![\d.])64(?!\.?\d)",
     "512 lookups, or 64 requests"),
    ("Which prefill step size is suggested with a quantized KV cache?",
     "With the conversation memory compressed, reading long prompts needs more RAM. "
     "What setting fixes that?",
     r"(?<![\d.])512(?!\.?\d)",
     "--prefill-step-size 512"),
    ("How much faster did a 0.6B draft model make Qwen3-8B on the code prompt with 4 draft"
     " tokens?",
     "What's the best speed-up from letting a tiny model guess ahead when writing code?",
     r"2\.42|66\.8",
     r"2\.42x"),
    ("What was the peak memory when training 16-bit LoRA on Qwen3-8B?",
     "How much RAM did fine-tuning the 8B model take without shrinking its weights first?",
     r"20\.32",
     r"20\.32 GB"),
    ("How many trainable parameters did the WikiSQL adapter for the 0.5B model have?",
     "How many numbers were actually being learned when the smallest model was taught SQL?",
     r"2\.93|2,93[23],",
     r"2\.933M|2,932,736"),
    ("What happens if the prompt for the WikiSQL fine-tune ends with a trailing space?",
     "Why would an extra blank at the end of the input spoil the SQL output?",
     "table ID",
     "copy of the table ID"),
    ("How many exact matches out of 100 did the fine-tune fused into the 4-bit base keep "
     "at group 64?",
     "How many test answers were still correct after merging the fine-tune back into the "
     "small 4-bit model?",
     r"(?<![\d.])0(?!\.?\d)|\b(zero|none)\b",
     r"group 64 \| 4\.50 \| 0|group size 64 got 0|group size 64 lost"),
    ("How much faster did MLX decode than PyTorch on the 0.5B model with a 32-token "
     "prompt?",
     "How big is the speed gap between Apple's framework and Meta's on the smallest model?",
     r"1\.35|third|111\.2|9\.0 ms",
     r"1\.35x|about a third faster"),
    ("Which package does transformers need to load weights straight into GPU memory?",
     "Loading a big model straight onto the graphics chip fails with a missing library. "
     "Which one is it?",
     "accelerate",
     "accelerate"),
    ("How many of Qwen3.5-9B's layers keep a normal KV cache?",
     "In the hybrid 9B model, how many layers get slower and bigger as the chat grows?",
     r"(?<![\d.])8(?!\.?\d)\b|\beight\b",
     "Only 8 (layers keep|of its 32)|8 of 32 layers|eight use full attention"),
    ("Why did most of Qwen2.5-0.5B's matrices fall back to Q5_0 in the Q4_K_M file?",
     "Why was the small model's llama.cpp file so much bigger than 4 bits should give?",
     r"256|896|3\.5 blocks|hidden size|block size|fell back",
     r"which is 3\.5 blocks"),
    ("Which repetition penalty did the GGUF file bring along?",
     "The converted model avoids repeating words from the prompt. What number in the file "
     "causes it?",
     r"(?<![\d.])1\.1(?!\d)",
     r"penalty of 1\.1"),
    ("What does the router check first?",
     "When a request could go to several places, which concern comes before all the "
     "others?",
     "sensitiv",
     "Sensitivity first"),
    ("How much memory does the Qwen3-32B example need for ten users, before working "
     "memory?",
     "How much RAM do ten colleagues sharing the 32B model need?",
     r"56\.3",
     r"56\.3 GB"),
    ("How fast was the embedding model on the Neural Engine at 128 tokens?",
     "How long does it take to turn one short sentence into a vector on the low-power "
     "chip?",
     r"2\.89|34[45]",
     r"2\.89[12] ms"),
    ("Which environment variable makes Core AI use the macOS framework?",
     "What has to be set so Python uses Apple's built-in version of the new framework?",
     "USE_OS_COREAI",
     "USE_OS_COREAI"),
    ("At what sequence length does the GPU overtake the Neural Engine for one sentence?",
     "How long can the text get before the low-power chip stops being the fastest?",
     "224|256",
     "between 224 and 256|from 256 tokens at batch 1"),
    ("Which licence covers the text of the book?",
     "Is it allowed to share and adapt the writing in this book?",
     "CC BY|Creative Commons|give credit",
     r"CC BY 4\.0"),
    ("Why shouldn't you open pickle files from people you don't trust?",
     "Is it dangerous to open an old .bin model from a stranger?",
     "code",
     "pickle can run code|Loading one can run code"),
    ("Which unit did Core AI use when the Neural Engine was preferred?",
     "Asked for the low-power chip, what did the new framework really run on?",
     "GPU",
     r"ran on the GPU exactly|neural_engine \| GPU 105|preference ran on the GPU"),
    # The book doesn't answer these.
    (None, "How fast does Qwen3-8B run on an M4 Max?", None, None),
    (None, "What does the M5 MacBook Pro cost?", None, None),
    (None, "How long does a MacBook battery last while serving a model?", None, None),
    (None, "Which dataset was used to fine-tune Whisper?", None, None),
    (None, "What accuracy did Qwen3-30B-A3B reach on MMLU?", None, None),
    (None, "How do you install MLX on Windows?", None, None),
]

# Ways to say that the passages don't hold the answer, besides the exact words asked for.
REFUSAL = re.compile(
    r"not in these documents"
    r"|\b(documents?|passages?|text)\b.{0,20}\b(do|does)(n't| not) "
    r"(specify|say|state|mention|contain|give|provide)"
    r"|\b(isn't|is not) (specified|given|stated|provided|mentioned) in the", re.I)
# A right value just after one of these is being ruled out, not given.
RULED_OUT = re.compile(r"(\bnot|n't|\bnever|\binstead of|\brather than)\s+(\S+\s+)?$", re.I)

# Answers that the scoring has to mark correctly: row in TEST, answer, right or not.
SCORING = [
    (5, "Use `--prefill-step-size 512`. [3]", True),
    (5, "Use `--prefill-step-size 2048`. [3]", False),
    (5, "Lower the prefill step size. [3]", False),
    (5, "Use 2048 instead of 512. [3]", False),
    (1, "The base M5 has 153 GB/s. [1]", True),
    (1, "The bandwidth isn't 153 GB/s. [1]", False),
    (1, "It has 1153 GB/s. [1]", False),
    (2, "It takes 5.0 bits. [2]", True),
    (2, "It takes 4.5 bits. [5]", False),
    (10, "0 [1]", True),
    (10, "There was no change: all 44 were kept. [1]", False),
    (13, "Only 8 layers do. [1]", True),
    (13, "All 32 do, at 0.8 GB each. [8]", False),
    (23, "It ran on the GPU, not the Neural Engine. [1]", True),
    (23, "It ran on the Neural Engine, not the GPU. [1]", False),
    (17, "The documents do not specify the total. [4]", False),
]


def read_passages(folder, skip=()):
    """Split each Markdown file at its headings, then into pieces of limited length."""
    passages = []
    for path in sorted(folder.rglob("*.md")):
        name = path.relative_to(folder).as_posix()
        if any(part.startswith(".") for part in path.parts) or any(s in name for s in skip):
            continue
        trail, block, in_code = [], [], False

        def flush():
            # Keep table rows and code lines whole. Split only between lines.
            piece, count = [], 0
            for line in block + [None]:
                words = len(line.split()) if line is not None else 0
                if piece and (line is None or count + words > MAX_WORDS):
                    text = "\n".join(piece).strip()
                    if text:
                        where = " > ".join([name] + [t for _, t in trail])
                        passages.append({"where": where, "text": text})
                    # A table cut in two needs its header row again.
                    head = [x for x in piece if x.startswith("|")][:2]
                    cut = line is not None and line.startswith("|") and len(head) == 2
                    piece = head if cut else []
                    count = sum(len(x.split()) for x in piece)
                if line is not None:
                    piece.append(line)
                    count += words
            block.clear()

        for line in path.read_text(errors="replace").splitlines():
            if line.startswith("```"):
                in_code = not in_code
            heading = None if in_code else re.match(r"(#{1,6}) (.+)", line)
            if heading:
                flush()
                depth = len(heading[1])
                trail = [t for t in trail if t[0] < depth] + [(depth, heading[2])]
            else:
                block.append(line)
        flush()
    return passages


class WordSearch:
    """BM25: passages that share rare words with the question come first."""

    def __init__(self, passages, k=1.5, b=0.75):
        self.docs = [Counter(self.words(p["where"] + " " + p["text"])) for p in passages]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.mean = statistics.mean(self.lengths)
        self.k, self.b = k, b
        seen = Counter(w for d in self.docs for w in d)
        self.rarity = {w: math.log(1 + (len(self.docs) - n + 0.5) / (n + 0.5))
                       for w, n in seen.items()}

    @staticmethod
    def words(text):
        return re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower())

    def rank(self, question):
        words = set(self.words(question)) & self.rarity.keys()

        def score(i):
            d, size = self.docs[i], self.lengths[i] / self.mean
            return sum(self.rarity[w] * d[w] * (self.k + 1)
                       / (d[w] + self.k * (1 - self.b + self.b * size)) for w in words)
        return sorted(range(len(self.docs)), key=lambda i: -score(i))


class MeaningSearch:
    """Embeddings: passages whose vectors point the same way as the question's."""

    def __init__(self, passages):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(EMBEDDER)
        self.model = AutoModel.from_pretrained(EMBEDDER).to(self.device).eval()
        self.vectors = self.embed([p["where"] + "\n" + p["text"] for p in passages])

    def embed(self, texts):
        out = []
        with self.torch.no_grad():
            for i in range(0, len(texts), 16):
                x = self.tokenizer(texts[i:i + 16], padding=True, truncation=True,
                                   max_length=512, return_tensors="pt").to(self.device)
                h = self.model(**x).last_hidden_state[:, 0]
                out.append(self.torch.nn.functional.normalize(h, dim=-1).float().cpu())
        return self.torch.cat(out)

    def rank(self, question):
        scores = self.vectors @ self.embed([QUERY_PREFIX + question])[0]
        return scores.argsort(descending=True).tolist()


class BothSearch:
    """Merge two rankings by position, so their scores never need to be compared."""

    def __init__(self, *searches):
        self.searches = searches

    def rank(self, *questions):
        total = Counter()
        for question in questions:
            for search in self.searches:
                for place, i in enumerate(search.rank(question)):
                    total[i] += 1 / (60 + place)
        return [i for i, _ in total.most_common()]


class Answerer:
    def __init__(self, model):
        from mlx_lm import load
        self.model, self.tokenizer = load(model)
        self.saved = None

    def rewrite(self, passages, question):
        """Two versions of the question in the documents' own words."""
        from mlx_lm import generate
        headings = "\n".join(dict.fromkeys(p["where"].split(" > ", 1)[-1] for p in passages))
        prompt = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": REWRITE.format(headings=headings, question=question)}],
            add_generation_prompt=True, enable_thinking=False)
        text = generate(self.model, self.tokenizer, prompt, max_tokens=150)
        # Drop a bullet or a list number, but not the start of "16-bit".
        return [re.sub(r"^\s*(?:[-*]|\d[.)])\s+", "", line).strip()
                for line in text.splitlines() if line.strip()][:2]

    def tokens(self, passages, question):
        numbered = "\n\n".join(f"[{n}] {p['where']}\n{p['text']}"
                               for n, p in enumerate(passages, 1))
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": f"{numbered}\n\n{RULES}\n\nQuestion: {question}"}],
            add_generation_prompt=True, enable_thinking=False)

    def read_once(self, passages):
        """Read the passages once and keep the cache, for use with every question."""
        import mlx.core as mx
        from mlx_lm.generate import generate_step
        from mlx_lm.models.cache import make_prompt_cache
        a, b = self.tokens(passages, "A?"), self.tokens(passages, "Why?")
        same = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
        cache = make_prompt_cache(self.model)
        start = time.perf_counter()
        for _ in generate_step(mx.array(a[:same]), self.model, max_tokens=0, prompt_cache=cache):
            pass
        mx.eval([c.state for c in cache])
        self.saved = (a[:same], cache)
        return same, time.perf_counter() - start

    def answer(self, passages, question):
        """Returns the answer, the prompt length and the wait for the first token."""
        from mlx_lm import stream_generate
        prompt, extra = self.tokens(passages, question), {}
        start = time.perf_counter()
        feed = prompt
        if self.saved:
            head, cache = self.saved
            assert prompt[:len(head)] == head
            feed, extra = prompt[len(head):], {"prompt_cache": copy.deepcopy(cache)}
        text, wait = "", None
        for step in stream_generate(self.model, self.tokenizer, feed, max_tokens=120, **extra):
            wait = wait or time.perf_counter() - start
            text += step.text
        return text.strip(), len(prompt), wait


def make_search(kind, passages):
    if kind == "words":
        return WordSearch(passages)
    if kind == "meaning":
        return MeaningSearch(passages)
    return BothSearch(WordSearch(passages), MeaningSearch(passages))


def put_both_ways(question, versions):
    return question + (f"\n(In other words: {versions[0]})" if versions else "")


def flat(text):
    """Plain text without Markdown's stars and backticks."""
    return re.sub(r"[*`]", "", text)


def refuses(text):
    return bool(REFUSAL.search(text))


def is_right(text, want):
    """Does the answer give what was asked for? A pattern can't judge the rest of it."""
    body = re.sub(r"\[\d+\]", "", flat(text))
    return not refuses(text) and any(
        not RULED_OUT.search(body[:m.start()]) for m in re.finditer(want, body, re.I))


def test_scoring():
    bad = [(TEST[row][0], text) for row, text, right in SCORING
           if is_right(text, TEST[row][2]) != right]
    for question, text in bad:
        print(f"scored wrongly: {question} {text}")
    print(f"{len(SCORING) - len(bad)} of {len(SCORING)} example answers scored correctly")
    return not bad


def place(order, passages, evidence):
    """Where the first passage with the answer comes in a ranking."""
    return next(n for n, i in enumerate(order, 1)
                if re.search(evidence, flat(passages[i]["text"])))


def count_places(places):
    return {"questions": len(places)} | {
        f"top_{k}": sum(p <= k for p in places) for k in (1, 3, 6, 12, 24)} | {"places": places}


def test_search(passages):
    known = [t for t in TEST if t[3]]
    searches = {"words": WordSearch(passages), "meaning": MeaningSearch(passages)}
    searches["both"] = BothSearch(*searches.values())
    result = []
    for wording, column in (("book", 0), ("plain", 1)):
        for name, search in searches.items():
            places = [place(search.rank(row[column]), passages, row[3]) for row in known]
            result.append({"wording": wording, "search": name} | count_places(places))
            print(json.dumps(result[-1]), flush=True)
    return result


def mark(text, want, evidence, chosen):
    """Score one answer. The questions that the book doesn't answer have nothing to want."""
    marks = {"refused": refuses(text)}
    if want:
        cited = [int(n) for n in re.findall(r"\[(\d+)\]", text) if 1 <= int(n) <= len(chosen)]
        marks["found"] = any(re.search(evidence, flat(p["text"])) for p in chosen)
        marks["right"] = is_right(text, want)
        marks["cited_right"] = any(
            re.search(evidence, flat(chosen[n - 1]["text"])) for n in cited)
    return marks


def add_up(rows):
    known = [r for r in rows if "right" in r]
    unknown = [r for r in rows if "right" not in r]
    return {
        "right": sum(r["right"] for r in known), "of": len(known),
        "passage_found": sum(r["found"] for r in known),
        "right_and_cited": sum(r["right"] and r["cited_right"] for r in known),
        "wrong": sum(not r["right"] and not r["refused"] for r in known),
        "refused_though_known": sum(r["refused"] for r in known),
        "unknown_refused": sum(r["refused"] for r in unknown), "unknown": len(unknown),
        "median_prompt_tokens": statistics.median(r["prompt_tokens"] for r in rows),
        "median_wait_s": statistics.median(r["wait_s"] for r in rows)}


def score_file(path, passages, corpus):
    """Score the rankings and answers that another program wrote."""
    given = json.loads(Path(path).read_text())
    if given["corpus"] != corpus:
        raise SystemExit(f"{path} is about other passages: {given['corpus']}, not {corpus}")
    rows, top = given["rows"], given["top"]
    for row, test in zip(rows, TEST, strict=True):
        if row["question"] not in test[:2]:
            raise SystemExit(f"not the question at this place in the test: {row['question']}")
    search = make_search(given["search"], passages)
    result = {k: v for k, v in given.items() if k != "rows"}
    # How often this script would have picked the same passages, in the same order.
    result["same_passages"] = sum(
        search.rank(r["question"])[:top] == r["ranking"][:top] for r in rows)
    result |= count_places([place(r["ranking"], passages, t[3])
                            for r, t in zip(rows, TEST) if t[3]])
    if all("answer" in r for r in rows):
        result |= add_up([r | mark(r["answer"], t[2], t[3],
                                   [passages[i] for i in r["ranking"][:top]])
                          for r, t in zip(rows, TEST)])
    print(json.dumps(result))


def test_answers(passages, model, kind, top, rewrite, wording):
    answerer = Answerer(model)
    search = make_search(kind, passages) if top else None
    result = {"model": model, "search": kind if top else "none", "top": top,
              "rewrite": rewrite, "wording": wording}
    if top:
        answerer.answer([passages[0]], "What is this about?")  # warm-up
    else:
        tokens, seconds = answerer.read_once(passages)
        result |= {"read_once_tokens": tokens, "read_once_s": round(seconds, 1)}
    rows = []
    for book, question, want, evidence in TEST:
        if wording == "book":
            question = book or question
        start = time.perf_counter()
        versions = answerer.rewrite(passages, question) if rewrite else []
        order = search.rank(question, *versions)[:top] if top else range(len(passages))
        chosen = [passages[i] for i in order]
        before = time.perf_counter() - start
        text, length, wait = answerer.answer(chosen, put_both_ways(question, versions))
        wait += before
        rows.append({"question": question, "answer": text, "prompt_tokens": length,
                     "wait_s": round(wait, 2), "versions": versions}
                    | mark(text, want, evidence, chosen))
    result |= add_up(rows)
    import mlx.core as mx
    result["peak_gb"] = round(mx.get_peak_memory() / 1e9, 2)
    print(json.dumps(result), flush=True)
    return result | {"rows": rows}


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path, nargs="?")
    ap.add_argument("--ask")
    ap.add_argument("--test", choices=["search", "answers", "scoring"])
    ap.add_argument("--model")
    ap.add_argument("--search", choices=["words", "meaning", "both"], default="both")
    ap.add_argument("--top", type=int, default=6)
    ap.add_argument("--rewrite", action="store_true")
    ap.add_argument("--wording", choices=["plain", "book"], default="plain")
    ap.add_argument("--out", help="write the results to this JSON file")
    ap.add_argument("--write", help="write the test's questions to this JSON file and stop")
    ap.add_argument("--score", help="score the answers in this JSON file")
    args = ap.parse_args()
    if args.write:
        questions = [(args.wording == "book" and t[0]) or t[1] for t in TEST]
        Path(args.write).write_text(json.dumps(questions, indent=1))
        return
    if not args.folder:
        ap.error("give a folder")
    if not args.ask and not args.test and not args.score:
        ap.error("give --ask, --test or --score")
    if args.rewrite and (args.search != "both" or not args.top):
        ap.error("--rewrite needs --search both and --top above 0")
    if args.test == "scoring":
        raise SystemExit(0 if test_scoring() else 1)
    if args.test != "search" and not args.score and not args.model:
        ap.error("give --model")

    # The test covers chapters 00 to 08, the glossary and nothing written later.
    skip = ("09-", "10-", "LICENSE") if args.test or args.score else ()
    folder = args.folder.expanduser().resolve()
    start = time.perf_counter()
    passages = read_passages(folder, skip)
    words = sum(len(p["text"].split()) for p in passages)
    # The same fingerprint means the same passages in the same order.
    corpus = hashlib.sha256(json.dumps(passages).encode()).hexdigest()[:12]
    print(f"{len(passages)} passages, {words:,} words, fingerprint {corpus}, "
          f"read in {time.perf_counter() - start:.2f} s", flush=True)
    if args.score:
        return score_file(args.score, passages, corpus)
    if args.ask:
        answerer = Answerer(args.model)
        versions = answerer.rewrite(passages, args.ask) if args.rewrite else []
        chosen = passages
        if args.top:
            order = make_search(args.search, passages).rank(args.ask, *versions)
            chosen = [passages[i] for i in order[:args.top]]
        text, _, wait = answerer.answer(chosen, put_both_ways(args.ask, versions))
        print(f"\n{text}\n\nfirst token after {wait:.1f} s. Passages:")
        for n, p in enumerate(chosen, 1):
            print(f"[{n}] {p['where']}")
        return
    if args.test == "search":
        result = {"corpus": corpus, "runs": test_search(passages)}
    else:
        result = test_answers(passages, args.model, args.search, args.top, args.rewrite,
                              args.wording) | {"corpus": corpus}
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()

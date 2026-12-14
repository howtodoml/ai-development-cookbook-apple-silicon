"""Export bge-base-en-v1.5 to a Core AI asset with a fixed input shape.

Also writes, for each compute-unit preference, the placement plan that
Core AI's specializer reports for every operation, and a reference
embedding from the original float32 PyTorch model.

Usage:
    python export_embedder.py --out <folder> [--seq 128] [--batch 1] [--long]

A batch is filled by cycling through the test sentences, so with four
sentences a batch of 8 holds each one twice.

With --long, the four rows are the prose of four chapters of this book
instead, cut at --seq tokens, so every position holds real text.
"""

import os

# The coreai-core wheel only uses the macOS Core AI framework, which is the
# one that supports compute-unit preferences, when this is set before import.
os.environ.setdefault("USE_OS_COREAI", "1")

import argparse
import asyncio
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

import coreai_torch
from coreai.runtime import ComputeUnitKind, SpecializationOptions
from coreai_torch.debugging.compute_plan import ComputePlan

MODEL_ID = "BAAI/bge-base-en-v1.5"
SENTENCES = [
    "Unified memory lets the CPU and GPU read the same buffers.",
    "Decode speed is limited by how fast the weights can be read.",
    "A fixed input shape helps the Neural Engine.",
    "The cat sat on the mat.",
]
LONG_CHAPTERS = ["01-concepts", "02-memory-bandwidth-and-speed",
                 "03-mlx-and-fine-tuning", "05-model-formats"]


def chapter_prose(name):
    """A chapter README's plain paragraphs, without headings, lists,
    tables or code, and with link and emphasis markup removed."""
    path = Path(__file__).resolve().parent.parent / name / "README.md"
    keep, fenced = [], False
    for line in path.read_text().splitlines():
        if line.startswith("```"):
            fenced = not fenced
            continue
        if fenced or not line.strip():
            continue
        if re.match(r"\s*([#|>*<!-]|\d+\. )", line):
            continue
        line = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", line)
        keep.append(line.replace("**", "").replace("`", "").strip())
    return " ".join(keep)


class Embedder(torch.nn.Module):
    """bge pooling: the [CLS] hidden state, L2-normalised.

    Used for the float32 reference. Hugging Face builds a boolean mask
    inside this path, which the Neural Engine rejects.
    """

    def __init__(self, bert):
        super().__init__()
        self.bert = bert

    def forward(self, input_ids, attention_mask):
        out = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=torch.zeros_like(input_ids),
        )
        cls = out.last_hidden_state[:, 0]
        return torch.nn.functional.normalize(cls, dim=-1)


class FloatMaskEmbedder(torch.nn.Module):
    """Same model, but the mask comes in as a float additive mask,
    shape [1, 1, 1, seq]: 0 to keep a token, -10000 to drop it.
    Calling the embeddings and encoder directly keeps booleans out
    of the graph.
    """

    def __init__(self, bert):
        super().__init__()
        self.bert = bert

    def forward(self, input_ids, attention_mask):
        h = self.bert.embeddings(input_ids=input_ids,
                                 token_type_ids=torch.zeros_like(input_ids))
        h = self.bert.encoder(h, attention_mask=attention_mask)[0]
        return torch.nn.functional.normalize(h[:, 0], dim=-1)


def additive(mask, dtype):
    m = torch.from_numpy(mask).to(dtype)[:, None, None, :]
    return (1.0 - m) * -10000.0


def tokenize(tok, texts, seq):
    enc = tok(texts, padding="max_length", truncation=True,
              max_length=seq, return_tensors="np")
    return (enc["input_ids"].astype(np.int32),
            enc["attention_mask"].astype(np.int32))


def rows(start, batch, n):
    """Sentence indices for one batch: the n sentences, taken in turn."""
    return [(start + j) % n for j in range(batch)]


def asset_stem(batch, seq):
    if batch == 1:
        return f"bge_base_fp16_s{seq}"
    return f"bge_base_fp16_b{batch}_s{seq}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--long", action="store_true",
                    help="use four chapters of prose instead of the short sentences")
    args = ap.parse_args()
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    if not SpecializationOptions.is_supported():
        raise SystemExit("Compute-unit preferences unavailable: "
                         "needs macOS 27 and USE_OS_COREAI=1.")

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    bert = AutoModel.from_pretrained(MODEL_ID, attn_implementation="eager")
    bert.eval()
    texts = [chapter_prose(c) for c in LONG_CHAPTERS] if args.long else SENTENCES
    ids, mask = tokenize(tok, texts, args.seq)
    print("real tokens per row:", mask.sum(1).tolist(), "of", args.seq)

    # Reference: float32 PyTorch, one sentence at a time, so every row of
    # every batch has its own reference.
    ref32 = Embedder(bert)
    with torch.no_grad():
        ref = np.stack([
            ref32(torch.from_numpy(ids[i:i + 1]),
                  torch.from_numpy(mask[i:i + 1]))[0].numpy()
            for i in range(len(texts))
        ])
    np.save(out / "reference_fp32.npy", ref)
    np.save(out / "input_ids.npy", ids)

    # Check the float-mask path gives the same embeddings in float32.
    fm32 = FloatMaskEmbedder(bert)
    add32 = additive(mask, torch.float32)
    with torch.no_grad():
        alt = np.stack([
            fm32(torch.from_numpy(ids[i:i + 1]), add32[i:i + 1])[0].numpy()
            for i in range(len(texts))
        ])
    print(f"float-mask path max abs diff vs reference: {np.abs(alt - ref).max():.2e}")

    add16 = additive(mask, torch.float16)
    np.save(out / "attention_mask.npy", add16.numpy())

    model = FloatMaskEmbedder(bert.to(torch.float16)).eval()
    first = rows(0, args.batch, len(texts))
    sample = (torch.from_numpy(ids[first]), add16[first])

    t0 = time.perf_counter()
    conv = coreai_torch.TorchConverter()
    conv.add_pytorch_module(
        model,
        export_fn=lambda m: torch.export.export(m, args=sample).run_decompositions(
            coreai_torch.get_decomp_table()),
        input_names=["input_ids", "attention_mask"],
        output_names=["embedding"],
    )
    program = conv.to_coreai()
    asset_path = out / f"{asset_stem(args.batch, args.seq)}.aimodel"
    program.save_asset(asset_path)
    print(f"export_s {time.perf_counter() - t0:.1f}")
    size = sum(f.stat().st_size for f in asset_path.rglob("*") if f.is_file())
    print(f"asset {asset_path.name} {size:,} bytes")

    prefs = {
        "default": SpecializationOptions.default(),
        "cpu": SpecializationOptions.from_preferred_compute_unit_kind(
            ComputeUnitKind.cpu()),
        "gpu": SpecializationOptions.from_preferred_compute_unit_kind(
            ComputeUnitKind.gpu()),
        "neural_engine": SpecializationOptions.from_preferred_compute_unit_kind(
            ComputeUnitKind.neural_engine()),
    }
    plans = {}
    for name, opts in prefs.items():
        print(f"\n== plan: prefer {name}")
        print("allowed:", [str(k) for k in opts.allowed_compute_unit_kinds])
        plan = asyncio.run(ComputePlan.from_program(program, opts))
        plan.write_summary(program)
        d = plan.to_dict(program)
        plans[name] = {
            "allowed": [str(k) for k in opts.allowed_compute_unit_kinds],
            "device_histogram": d["device_histogram"],
            "entry_count": d["entry_count"],
            "operations_without_entry": len(d["operations_without_entry"]),
            "validation": sorted({m for e in d["entries"] for m in e["validation"]}),
        }
        print("histogram:", d["device_histogram"])
    (out / "plans.json").write_text(json.dumps(plans, indent=2))
    print(f"\nwrote {out / 'plans.json'}")


if __name__ == "__main__":
    main()

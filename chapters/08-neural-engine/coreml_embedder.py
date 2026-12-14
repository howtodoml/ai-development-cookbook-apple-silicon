"""Core ML control: the same bge-base embedder through coremltools.

Uses the inputs and float32 reference that export_embedder.py saved,
so the two frameworks see identical tokens and the same additive mask.

Usage:
    python coreml_embedder.py --out <folder> --convert
    python coreml_embedder.py --out <folder> --units CPU_AND_NE [--seconds 30]
    --units is one of: ALL, CPU_ONLY, CPU_AND_GPU, CPU_AND_NE
"""

import argparse
import json
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

MODEL_ID = "BAAI/bge-base-en-v1.5"
UNITS = ["ALL", "CPU_ONLY", "CPU_AND_GPU", "CPU_AND_NE"]


def stamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def inputs(out):
    ids = np.load(out / "input_ids.npy").astype(np.int32)
    mask = np.load(out / "attention_mask.npy").astype(np.float32)
    return [{"input_ids": ids[i:i + 1], "attention_mask": mask[i:i + 1]}
            for i in range(len(ids))]


def convert(out, seq):
    import coremltools as ct
    import torch
    from transformers import AutoModel

    class FloatMaskEmbedder(torch.nn.Module):
        def __init__(self, bert):
            super().__init__()
            self.bert = bert

        def forward(self, input_ids, attention_mask):
            # BertEmbeddings spelled out with a fixed length, so the traced
            # graph has no int() on a tensor for the converter to trip on.
            e = self.bert.embeddings
            h = (e.word_embeddings(input_ids)
                 + e.position_embeddings.weight[:seq]
                 + e.token_type_embeddings.weight[0])
            h = e.LayerNorm(h)
            h = self.bert.encoder(h, attention_mask=attention_mask)[0]
            return torch.nn.functional.normalize(h[:, 0], dim=-1)

    bert = AutoModel.from_pretrained(MODEL_ID, attn_implementation="eager").eval()
    model = FloatMaskEmbedder(bert).eval()
    x = inputs(out)[0]
    sample = (torch.from_numpy(x["input_ids"]), torch.from_numpy(x["attention_mask"]))
    ref = np.load(out / "reference_fp32.npy")
    with torch.no_grad():
        alt = np.stack([model(torch.from_numpy(x["input_ids"]),
                              torch.from_numpy(x["attention_mask"]))[0].numpy()
                        for x in inputs(out)])
        print(f"rewritten path max abs diff vs reference: {np.abs(alt - ref).max():.2e}")
        traced = torch.jit.trace(model, sample)

    t0 = time.perf_counter()
    ml = ct.convert(
        traced,
        convert_to="mlprogram",
        inputs=[ct.TensorType(name="input_ids", shape=(1, seq), dtype=np.int32),
                ct.TensorType(name="attention_mask", shape=(1, 1, 1, seq),
                              dtype=np.float32)],
        outputs=[ct.TensorType(name="embedding")],
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.macOS15,
    )
    path = out / f"bge_base_fp16_s{seq}.mlpackage"
    ml.save(str(path))
    print(f"convert_s {time.perf_counter() - t0:.1f}")
    size = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    print(f"package {path.name} {size:,} bytes")

    from coremltools.models.compute_plan import MLComputePlan
    plans = {}
    for name in UNITS:
        unit = getattr(ct.ComputeUnit, name)
        m = ct.models.MLModel(str(path), compute_units=unit)
        plan = MLComputePlan.load_from_path(m.get_compiled_model_path(),
                                            compute_units=unit)
        ops = plan.model_structure.program.functions["main"].block.operations
        devices, weight = Counter(), Counter()
        for op in ops:
            usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
            if usage is None:
                continue
            dev = type(usage.preferred_compute_device).__name__
            devices[dev] += 1
            cost = plan.get_estimated_cost_for_mlprogram_operation(op)
            if cost is not None:
                weight[dev] += cost.weight
        plans[name] = {"ops": dict(devices),
                       "cost_share": {k: round(v, 3) for k, v in weight.items()}}
        print(f"plan {name:<12} ops {dict(devices)} cost share {plans[name]['cost_share']}")
    (out / "coreml_plans.json").write_text(json.dumps(plans, indent=2))


def run(out, seq, units, seconds, warmup):
    import coremltools as ct

    path = out / f"bge_base_fp16_s{seq}.mlpackage"
    ref = np.load(out / "reference_fp32.npy")
    xs = inputs(out)

    t0 = time.perf_counter()
    m = ct.models.MLModel(str(path), compute_units=getattr(ct.ComputeUnit, units))
    load_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    m.predict(xs[0])
    first_ms = (time.perf_counter() - t0) * 1000

    embs = np.stack([np.asarray(m.predict(x)["embedding"], dtype=np.float32)[0]
                     for x in xs])
    cos = (embs * ref).sum(1) / (np.linalg.norm(embs, axis=1)
                                 * np.linalg.norm(ref, axis=1))

    for i in range(warmup):
        m.predict(xs[i % len(xs)])

    lat = []
    print(f"window_start {stamp()} prefer=coreml_{units}", flush=True)
    end = time.perf_counter() + seconds
    i = 0
    while time.perf_counter() < end:
        t = time.perf_counter()
        m.predict(xs[i % len(xs)])
        lat.append((time.perf_counter() - t) * 1000)
        i += 1
    print(f"window_end {stamp()} prefer=coreml_{units}", flush=True)

    lat = np.array(lat)
    print(json.dumps({
        "units": units,
        "load_s": round(load_s, 2),
        "first_call_ms": round(first_ms, 2),
        "calls": int(lat.size),
        "median_ms": round(float(np.median(lat)), 3),
        "p90_ms": round(float(np.percentile(lat, 90)), 3),
        "per_s": round(lat.size / (lat.sum() / 1000), 1),
        "cosine_vs_fp32_min": round(float(cos.min()), 5),
    }, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--convert", action="store_true")
    ap.add_argument("--units", choices=UNITS)
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--warmup", type=int, default=20)
    args = ap.parse_args()
    out = Path(args.out).expanduser()
    if args.convert:
        convert(out, args.seq)
    elif args.units:
        run(out, args.seq, args.units, args.seconds, args.warmup)
    else:
        ap.error("give --convert or --units")


if __name__ == "__main__":
    main()

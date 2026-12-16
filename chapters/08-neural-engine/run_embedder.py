"""Time the exported embedder under one compute-unit preference.

Prints the wall-clock start and end of the timed window so a power log
taken at the same time can be lined up with it.

Usage:
    python run_embedder.py --out <folder> --prefer neural_engine [--seconds 30]
        [--seq 128] [--batch 1]
    --prefer is one of: default, cpu, gpu, neural_engine
"""

import os

os.environ.setdefault("USE_OS_COREAI", "1")

import argparse
import asyncio
import json
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

from coreai.runtime import (AIModel, ComputeUnitKind, NDArray, Profiler,
                            SpecializationOptions)


def options(name):
    if name == "default":
        return SpecializationOptions.default()
    kind = {"cpu": ComputeUnitKind.cpu, "gpu": ComputeUnitKind.gpu,
            "neural_engine": ComputeUnitKind.neural_engine}[name]()
    return SpecializationOptions.from_preferred_compute_unit_kind(kind)


def rows(start, batch, n):
    """Sentence indices for one batch: the n sentences, taken in turn."""
    return [(start + j) % n for j in range(batch)]


def asset_stem(batch, seq):
    if batch == 1:
        return f"bge_base_fp16_s{seq}"
    return f"bge_base_fp16_b{batch}_s{seq}"


def stamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--prefer", required=True,
                    choices=["default", "cpu", "gpu", "neural_engine"])
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--warmup", type=int, default=20)
    args = ap.parse_args()
    out = Path(args.out).expanduser()

    if not SpecializationOptions.is_supported():
        raise SystemExit("Compute-unit preferences unavailable: "
                         "needs macOS 27 and USE_OS_COREAI=1.")

    ids = np.load(out / "input_ids.npy")
    mask = np.load(out / "attention_mask.npy")
    ref = np.load(out / "reference_fp32.npy")
    asset = out / f"{asset_stem(args.batch, args.seq)}.aimodel"
    label = f"{args.prefer}_b{args.batch}_s{args.seq}"

    opts = options(args.prefer)
    t0 = time.perf_counter()
    model = await AIModel.load(asset, opts)
    load_s = time.perf_counter() - t0

    events = Counter()

    def on_event(e):
        keys = ",".join(sorted(e.metadata.keys()))
        events[(e.event_id, e.phase, keys)] += 1

    # One profiled call, kept apart from the timed loop.
    pfn = model.load_function("main", profiler=Profiler(on_log_event=on_event))
    groups = [rows(i, args.batch, len(ids)) for i in range(len(ids))]
    inputs = [{"input_ids": NDArray(ids[r]),
               "attention_mask": NDArray(mask[r])} for r in groups]
    await pfn(inputs[0])

    fn = model.load_function("main")
    t0 = time.perf_counter()
    first = await fn(inputs[0])
    first_ms = (time.perf_counter() - t0) * 1000

    cos = []
    for r, x in zip(groups, inputs):
        e = np.asarray((await fn(x))["embedding"].numpy(), dtype=np.float32)
        cos.extend((e * ref[r]).sum(1) / (np.linalg.norm(e, axis=1)
                                          * np.linalg.norm(ref[r], axis=1)))
    cos = np.array(cos)

    for i in range(args.warmup):
        await fn(inputs[i % len(inputs)])

    lat = []
    print(f"window_start {stamp()} prefer={label}", flush=True)
    end = time.perf_counter() + args.seconds
    i = 0
    while time.perf_counter() < end:
        t = time.perf_counter()
        await fn(inputs[i % len(inputs)])
        lat.append((time.perf_counter() - t) * 1000)
        i += 1
    print(f"window_end {stamp()} prefer={label}", flush=True)

    lat = np.array(lat)
    result = {
        "prefer": args.prefer,
        "batch": args.batch,
        "seq": args.seq,
        "allowed": [str(k) for k in opts.allowed_compute_unit_kinds],
        "load_s": round(load_s, 2),
        "first_unprofiled_call_ms": round(first_ms, 2),  # after the profiled call above
        "calls": int(lat.size),
        "median_ms": round(float(np.median(lat)), 3),
        "p90_ms": round(float(np.percentile(lat, 90)), 3),
        "per_s": round(lat.size / (lat.sum() / 1000), 1),
        "embeddings_per_s": round(lat.size * args.batch / (lat.sum() / 1000), 1),
        "ms_per_embedding": round(float(np.median(lat)) / args.batch, 3),
        "cosine_vs_fp32_min": round(float(cos.min()), 5),
        "profiler_events": [
            {"event_id": k[0], "phase": k[1], "metadata_keys": k[2], "count": n}
            for k, n in sorted(events.items())
        ],
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    asyncio.run(main())

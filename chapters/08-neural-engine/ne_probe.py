"""Which part of bge-base slows down on the Neural Engine, and at which shape?

Builds three 12-layer probes from bge-base's own layer weights and times each
through Core ML at several shapes:

  full       the real encoder layer: Q, K, V, attention, output, FFN, 2 LayerNorms
  tokenwise  the same linears, GELU and LayerNorms, with no attention core:
             the output projection takes V(x) + Q(x) + K(x)
  attn       the attention core only (scores, softmax, weighted sum), with the
             input split into 12 heads as Q, K and V, then a LayerNorm

Usage:
    python ne_probe.py --dir <folder> [--seconds 3]
Prints one JSON line per probe, shape and compute unit.
"""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

MODEL_ID = "BAAI/bge-base-en-v1.5"
SHAPES = ([(1, s) for s in (128, 160, 192, 224, 240, 256, 288, 320, 384, 512)]
          + [(b, 128) for b in (2, 3, 4, 6, 8)])
PROBES = ("full", "tokenwise", "attn")
UNITS = ("CPU_AND_NE", "CPU_AND_GPU")


def build(part, batch, seq):
    import torch
    from transformers import AutoModel

    bert = AutoModel.from_pretrained(MODEL_ID, attn_implementation="eager").eval()

    class Layer(torch.nn.Module):
        def __init__(self, L):
            super().__init__()
            a = L.attention
            self.q, self.k, self.v = a.self.query, a.self.key, a.self.value
            self.o, self.ln1 = a.output.dense, a.output.LayerNorm
            self.i, self.out, self.ln2 = L.intermediate.dense, L.output.dense, L.output.LayerNorm

        def heads(self, t):
            return t.reshape(batch, seq, 12, 64).transpose(1, 2)

        def core(self, q, k, v):
            p = torch.softmax(self.heads(q) @ self.heads(k).transpose(-1, -2) * 0.125, -1)
            return (p @ self.heads(v)).transpose(1, 2).reshape(batch, seq, 768)

        def forward(self, x):
            if part == "attn":
                return self.ln1(x + self.core(x, x, x))
            if part == "full":
                h = self.ln1(x + self.o(self.core(self.q(x), self.k(x), self.v(x))))
            else:
                h = self.ln1(x + self.o(self.v(x) + self.q(x) + self.k(x)))
            return self.ln2(h + self.out(torch.nn.functional.gelu(self.i(h))))

    class Stack(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList(Layer(L) for L in bert.encoder.layer)

        def forward(self, x):
            for layer in self.layers:
                x = layer(x)
            return x

    return Stack().eval()


def convert(path, part, batch, seq):
    import coremltools as ct
    import torch

    model = build(part, batch, seq)
    x = torch.randn(batch, seq, 768)
    with torch.no_grad():
        traced = torch.jit.trace(model, x)
    ml = ct.convert(
        traced,
        convert_to="mlprogram",
        inputs=[ct.TensorType(name="x", shape=(batch, seq, 768), dtype=np.float32)],
        outputs=[ct.TensorType(name="y")],
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.macOS15,
    )
    ml.save(str(path))


def plan_ops(m, unit):
    from coremltools.models.compute_plan import MLComputePlan

    plan = MLComputePlan.load_from_path(m.get_compiled_model_path(), compute_units=unit)
    ops = plan.model_structure.program.functions["main"].block.operations
    devices = Counter()
    for op in ops:
        usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
        if usage is not None:
            devices[type(usage.preferred_compute_device).__name__] += 1
    return dict(devices)


def time_it(m, x, seconds, warmup=10):
    for _ in range(warmup):
        m.predict(x)
    lat = []
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        t = time.perf_counter()
        m.predict(x)
        lat.append((time.perf_counter() - t) * 1000)
    return float(np.median(lat)), len(lat)


def main():
    import coremltools as ct

    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--seconds", type=float, default=3.0)
    args = ap.parse_args()
    folder = Path(args.dir).expanduser()
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for part in PROBES:
        for batch, seq in SHAPES:
            path = folder / f"{part}_b{batch}_s{seq}.mlpackage"
            if not path.exists():
                convert(path, part, batch, seq)
            x = {"x": rng.standard_normal((batch, seq, 768)).astype(np.float32)}
            for name in UNITS:
                unit = getattr(ct.ComputeUnit, name)
                m = ct.models.MLModel(str(path), compute_units=unit)
                ops = plan_ops(m, unit)
                med, calls = time_it(m, x, args.seconds)
                print(json.dumps({
                    "probe": part, "batch": batch, "seq": seq, "units": name,
                    "median_ms": round(med, 3), "calls": calls,
                    "us_per_token": round(1000 * med / (batch * seq), 2),
                    "ops": ops,
                }), flush=True)


if __name__ == "__main__":
    main()

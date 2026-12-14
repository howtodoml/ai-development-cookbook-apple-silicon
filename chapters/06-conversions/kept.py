# Copyright (c) 2026 Sumit Bhattacharyya. MIT License.
"""Measure how much of a LoRA fine-tune's weight change survives quantization.

Usage: python kept.py ADAPTER_DIR FUSED_DIR QUANTIZED_DIR [QUANTIZED_DIR ...]

ADAPTER_DIR    the adapter folder from mlx_lm lora (adapters.safetensors and
               adapter_config.json)
FUSED_DIR      that adapter fused into a 16-bit model (mlx_lm fuse, with
               --dequantize if the base was quantized)
QUANTIZED_DIR  FUSED_DIR quantized with mlx_lm convert -q

For every adapted layer the script rebuilds the change the adapter makes,
    change = scale * (lora_a @ lora_b).T
and takes it out of the fused weight to get the base weight it was added to.
Then, for each quantized copy, it reports:

  change / step     rms of the change, in units of the quantization step
                    (the per-group scale), median over tensors
  base off-grid     how far the base weight lies from a grid at this group
                    size and bit width, rms in steps, median over tensors;
                    about 0.3 for weights spread evenly between grid points,
                    lower for weights taken from a model quantized this way
  change kept       the part of the change the quantized copy still carries:
                    the projection of (quantized - base) onto the change,
                    divided by the change's own size; 1.0 is all of it,
                    0 is none
  noise / change    the squared rounding error of the quantized copy against
                    the fused weight, divided by the change's squared size
"""

import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np


def load(d):
    w = {}
    for f in sorted(Path(d).glob("model*.safetensors")):
        w.update(mx.load(str(f)))
    return w


def quant_config(d):
    cfg = json.loads((Path(d) / "config.json").read_text())
    return cfg.get("quantization") or cfg.get("quantization_config")


def changes(adapter_dir):
    cfg = json.loads((Path(adapter_dir) / "adapter_config.json").read_text())
    scale = cfg["lora_parameters"]["scale"]
    ad = mx.load(str(Path(adapter_dir) / "adapters.safetensors"))
    out = {}
    for k in sorted(ad):
        if k.endswith(".lora_a"):
            prefix = k[: -len("lora_a")]
            a = ad[k].astype(mx.float32)
            b = ad[prefix + "lora_b"].astype(mx.float32)
            out[prefix] = scale * (a @ b).T
    return out


def summary(values):
    v = np.array(values)
    return "median %.3f, min %.3f, max %.3f" % (np.median(v), v.min(), v.max())


def measure(delta, fused, quant_dir):
    q = load(quant_dir)
    qc = quant_config(quant_dir)
    gs, bits = qc["group_size"], qc["bits"]
    print("=" * 70)
    print("model:", quant_dir)
    print("quantization:", qc)
    ratio, offgrid, kept = [], [], []
    dd_all = proj_all = noise_all = 0.0
    for prefix, d in delta.items():
        f = fused[prefix + "weight"].astype(mx.float32)
        base = f - d
        s = q[prefix + "scales"]
        qd = mx.dequantize(q[prefix + "weight"], s, q[prefix + "biases"],
                           group_size=gs, bits=bits).astype(mx.float32)
        step = mx.abs(s.astype(mx.float32)).mean()
        rw, rs, rb = mx.quantize(base, group_size=gs, bits=bits)
        rq = mx.dequantize(rw, rs, rb, group_size=gs, bits=bits).astype(mx.float32)
        rq_step = mx.abs(rs).mean()
        dd = (d * d).sum()
        proj = ((qd - base) * d).sum()
        noise = ((qd - f) ** 2).sum()
        ratio.append((mx.sqrt((d * d).mean()) / step).item())
        offgrid.append((mx.sqrt(((base - rq) ** 2).mean()) / rq_step).item())
        kept.append((proj / dd).item())
        dd_all += dd.item()
        proj_all += proj.item()
        noise_all += noise.item()
    print("adapted tensors:", len(delta))
    print("change / step:    median %.3f" % np.median(ratio))
    print("base off-grid:    median %.3f steps" % np.median(offgrid))
    print("change kept:      %.1f%% overall; per tensor %s"
          % (100 * proj_all / dd_all, summary(kept)))
    print("noise / change:   %.2f" % (noise_all / dd_all))


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    delta = changes(sys.argv[1])
    fused = load(sys.argv[2])
    missing = [p for p in delta if p + "weight" not in fused]
    if missing:
        sys.exit("not in the fused model: " + missing[0] + "weight")
    print("adapter:", sys.argv[1])
    print("fused:", sys.argv[2])
    for d in sys.argv[3:]:
        measure(delta, fused, d)


if __name__ == "__main__":
    main()

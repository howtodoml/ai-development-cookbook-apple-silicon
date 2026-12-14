# Copyright (c) 2026 Sumit Bhattacharyya. MIT License.
"""Compare the 4-bit codes of re-quantized fine-tunes against the original 4-bit base.

Usage: python snapback.py MODEL_DIR [MODEL_DIR ...]

The base model (mlx-community/Qwen2.5-0.5B-Instruct-4bit) must already be in
your Hugging Face cache.

For every quantized weight it unpacks the 4-bit codes (8 per uint32) and
counts how many are identical to the base model's, and whether the per-group
scales and biases are identical too. If re-quantizing a fused fine-tune puts
almost every code back where the base had it, the fine-tune has snapped back
onto the base's grid.
"""

import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from huggingface_hub import try_to_load_from_cache

BASE_ID = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"


def load(d):
    w = {}
    for f in sorted(Path(d).glob("model*.safetensors")):
        w.update(mx.load(str(f)))
    return w


def quant_config(d):
    cfg = json.loads((Path(d) / "config.json").read_text())
    return cfg.get("quantization") or cfg.get("quantization_config")


def codes(a):
    u = np.array(a).view(np.uint8)
    return np.stack([u & 15, u >> 4], -1)


def same_array(x, y, key):
    if key not in x or key not in y:
        return None
    if x[key].shape != y[key].shape:
        return False
    return bool(mx.array_equal(x[key], y[key]).item())


def compare(base, base_dir, other_dir):
    other = load(other_dir)
    print("=" * 70)
    print("model:", other_dir)
    print("quantization:", quant_config(other_dir))
    total = same = 0
    rows = []
    for k in sorted(base):
        if not k.endswith(".weight") or base[k].dtype != mx.uint32:
            continue
        if k not in other or other[k].shape != base[k].shape:
            print("missing or different shape:", k)
            continue
        cb, co = codes(base[k]), codes(other[k])
        eq = int((cb == co).sum())
        prefix = k[: -len("weight")]
        sc = same_array(base, other, prefix + "scales")
        bi = same_array(base, other, prefix + "biases")
        total += cb.size
        same += eq
        rows.append((k, eq / cb.size, sc, bi))
    print("quantized tensors compared:", len(rows))
    print("4-bit codes identical to base: %d of %d (%.4f%%)" % (same, total, 100 * same / total))
    full = [r for r in rows if r[1] == 1.0 and r[2] and r[3]]
    print("tensors fully identical to base (codes, scales, biases):", len(full))
    changed = [r for r in rows if r not in full]
    print("tensors with any difference:", len(changed))
    for k, f, sc, bi in changed[:40]:
        print("  %-52s codes same %8.4f%%  scales same %-5s  biases same %s" % (k, 100 * f, sc, bi))
    if len(changed) > 40:
        print("  ... %d more" % (len(changed) - 40))


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    cfg = try_to_load_from_cache(BASE_ID, "config.json")
    if not isinstance(cfg, str):
        sys.exit("base model not found in the HF cache: " + BASE_ID)
    base_dir = Path(cfg).parent
    if not list(base_dir.glob("model*.safetensors")):
        sys.exit("no model*.safetensors in " + str(base_dir))
    print("base:", base_dir)
    print("base quantization:", quant_config(base_dir))
    base = load(base_dir)
    for d in sys.argv[1:]:
        compare(base, base_dir, d)


if __name__ == "__main__":
    main()

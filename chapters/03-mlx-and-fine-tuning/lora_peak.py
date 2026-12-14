"""Run mlx_lm lora and print MLX's peak memory when it finishes.

mlx-lm 0.32.2 doesn't show peak memory while training, so this wraps it.
The figure covers the whole run: loading, training and validation.

Usage: python lora_peak.py <the same arguments as python -m mlx_lm lora>
"""
import sys

import mlx.core as mx
from mlx_lm import lora

if __name__ == "__main__":
    sys.argv[0] = "mlx_lm.lora"
    try:
        lora.main()
    finally:
        print(f"Peak memory: {mx.get_peak_memory() / 1e9:.2f} GB")

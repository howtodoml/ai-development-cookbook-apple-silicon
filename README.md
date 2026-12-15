# AI Development Cookbook on Apple Silicon

**Hands-on Recipes for M-series Macs**

This is an open-source book of short, practical recipes for running, measuring, fine-tuning and converting language models on an M-series Mac. Each recipe uses tools you can install today. It gives the exact commands, the numbers measured on a real machine, and what those numbers mean.

The recipes were tested on a base M5 MacBook Pro with 32 GB of memory. Chapter 00 lists the full software setup.

> This book is an independent project. It isn't affiliated with, sponsored by or endorsed by Apple Inc. Apple, Apple Silicon, Mac, MacBook Pro, macOS and Xcode are trademarks of Apple Inc., registered in the U.S. and other countries.

## Contents

| Chapter | What you'll do |
|---|---|
| [00 About this book](chapters/00-about-this-book/) | Who it's for, the test machine, how to run the code |
| [01 Concepts](chapters/01-concepts/) | Apple Silicon, LLM architecture and quantization basics |
| [02 Memory bandwidth and speed](chapters/02-memory-bandwidth-and-speed/) | Measure decode speed against the bandwidth ceiling, then make it faster |
| [03 MLX and fine-tuning](chapters/03-mlx-and-fine-tuning/) | Learn MLX, then fine-tune with QLoRA and serve the result |
| [04 MLX vs PyTorch MPS](chapters/04-mlx-vs-pytorch-mps/) | Run the same model both ways, find where the time goes, and move a LoRA run between them |
| [05 Model formats](chapters/05-model-formats/) | Read safetensors, MLX 4-bit and GGUF files byte by byte |
| [06 Conversions](chapters/06-conversions/) | Convert one model to MLX 4-bit, GGUF and Core AI, and compare them |
| [07 Choosing where a model runs](chapters/07-choosing-where-a-model-runs/) | Decide where a workload runs, and size the hardware for it |
| [08 The Neural Engine](chapters/08-neural-engine/) | Ask Core AI and Core ML for the Neural Engine, and check whether you got it |
| [09 Worked problems](chapters/09-worked-problems/) | Build and measure four real tasks, then pick a set-up for your own |
| [Glossary](appendix/glossary.md) | Terms used across the book |

To start, follow the setup in [Chapter 00](chapters/00-about-this-book/#get-the-tools-and-the-code). It covers the tools, the clone and the Python environments.

## Large files

Model weights, adapters and converted models are never stored in this repository. Each recipe shows how to download or build them yourself.

## Licence

The book text is licensed under [Creative Commons Attribution 4.0 International](LICENSE-TEXT) (CC BY 4.0). The code is licensed under the [MIT License](LICENSE). Each licence applies to the files described in the licence section of [Chapter 00](chapters/00-about-this-book/#licence).

Copyright © 2026 Sumit Bhattacharyya.

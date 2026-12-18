# 00 About this book

## Who this book is for

This book is for developers who own an M-series Mac and want to do real AI work on it. You might be a Python developer who has called a cloud model API and now wants to run a model locally. You might be an ML engineer who knows PyTorch on NVIDIA GPUs and wants to know what changes on a Mac. Or you might be an app developer who needs a model inside a Mac or iOS app.

You should be comfortable in the terminal and able to read Python. You don't need to know MLX, Metal or Core AI yet. Chapter 01 covers the background the later chapters rely on.

Every recipe follows the same shape. It explains the idea, gives you something to run, shows the numbers from a real machine, and then explains what those numbers tell you. When a result is surprising, the recipe says so and explains why. Chapter 07 is the exception: it's about planning, so its sizing figures are calculated, and it says so.

## Disclaimer

This book is an independent project. It isn't affiliated with, sponsored by or endorsed by Apple Inc. Apple, Apple Silicon, Mac, MacBook Pro, macOS and Xcode are trademarks of Apple Inc., registered in the U.S. and other countries. Other product names belong to their owners.

Numbers in this book were measured on the machine listed below. Yours will differ with the chip, the memory, the macOS version, the library versions and what else is running. Treat every figure as one measurement on one machine, not a guarantee.

The code is provided as is, without warranty. See [LICENSE](../../LICENSE).

## Test machine

| Machine | Chip | Memory | Memory bandwidth |
|---|---|---|---|
| MacBook Pro | M5 | 32 GB | 153 GB/s |

This is the base M5. Every measurement in the book comes from it. Figures for other chips are calculated from published specifications, or quoted from a named source.

## Software used

macOS 27.2.1 and Xcode 27.2. Sessions 8 to 10 in Chapter 08 ran on macOS 27.3 with Xcode 27.3, and so did "Moving an adapter without fusing it" in Chapter 06 and the detection example in Chapter 09. A few scripts from Chapter 04 were also rerun on that version. Their answers were the same and their speeds were close. The Core AI figures in Chapter 06 weren't rerun.

| Environment | Contents |
|---|---|
| MLX | Python 3.14.7, mlx 0.32.5, mlx-lm 0.32.2, transformers 5.27.1, torch 2.15.0, accelerate 1.16.0, peft 0.22.0 |
| llama.cpp | Homebrew llama.cpp 1.1.1 (build 12977); GGUF converter from llama.cpp source |
| Core AI | coreai-torch 0.4.4, coreai-core 1.0.0, coreai-opt 0.5.0, torch 2.13.0 |
| Core ML | coremltools 9.0, torch 2.7.0 |

Each chapter gives the setup steps it needs.

### Get the tools and the code

| Tool | Needed for | How to get it |
|---|---|---|
| Git | Everything | `xcode-select --install`, or it comes with Xcode |
| [uv](https://docs.astral.sh/uv/) | Everything. It makes the Python environments, and downloads a Python version if you don't have it. | `brew install uv` |
| [Homebrew](https://brew.sh/) | The two `brew` commands in this table | See its site |
| llama.cpp | Chapter 06 | `brew install llama.cpp` |
| Xcode 27 | The Swift tools in Chapters 06, 08 and 09 | The App Store |
| Metal Toolchain | The Swift tools in Chapter 09 that use MLX | `xcodebuild -downloadComponent MetalToolchain`, after Xcode |

Then clone the book, and work from its top folder:

```
git clone https://github.com/howtodoml/ai-development-cookbook-apple-silicon.git
cd ai-development-cookbook-apple-silicon
```

### Set up the environments

The tools need different versions of torch and transformers, so each group gets its own environment. The [`requirements`](../../requirements/) folder lists the packages for each one. With uv, from the top of this repository:

```
uv venv ~/.venvs/mlx --python 3.14
uv pip install --python ~/.venvs/mlx/bin/python -r requirements/mlx.txt
uv venv ~/.venvs/coreai --python 3.12
uv pip install --python ~/.venvs/coreai/bin/python -r requirements/coreai.txt
uv venv ~/.venvs/coreml --python 3.12
uv pip install --python ~/.venvs/coreml/bin/python -r requirements/coreml.txt
uv venv ~/.venvs/gguf --python 3.12
uv pip install --python ~/.venvs/gguf/bin/python -r requirements/gguf.txt
```

You only need the one a chapter asks for. Most chapters use `mlx`. Chapter 06 adds `gguf` and `coreai`, Chapter 08 uses `coreai` and `coreml`, and Chapter 09 uses `mlx` and `coreml`. The detector comparison in Chapter 09 makes three more of its own. The four above together download about 700 MB and take roughly 3 GB of disk.

These steps were checked on the test machine in December 2026. A fresh clone and four new environments, built with an empty package cache, ran a small job from each chapter that has code. A second fresh clone then ran two longer recipes, including their model downloads: the YOLOX-S detector in Chapter 09, and the Core AI export of Qwen2.5-0.5B in Chapter 06. Two things weren't checked: a Mac without the tools above, and downloading the other models, which were already there.

Some of the packages print warnings, and these can be ignored: `FutureWarning` and `SyntaxWarning` lines from torch, transformers, torchao and coremltools, "Failed to import MPS module" from the Core AI export, and the note about setting `HF_TOKEN`.

### On an older Mac or an older macOS

Nothing here was run on an M1 to M4, or on a macOS before 27. This is what to expect:

- The method carries over: the sizing sums, the bandwidth ceiling, the formats, the conversions and the fine-tuning recipes. Your numbers will differ. MLX 0.32.5 has builds for macOS 14 and later.
- Prefill will probably be slower on a chip of the same class. The M5 has Neural Accelerators in its GPU cores, and earlier chips don't. A Pro, Max or Ultra has more GPU cores, which can make up for some or all of that. Decode follows your chip's memory bandwidth.
- Core AI needs macOS 27, and its behaviour has already changed once. On 27.3 it started using the Neural Engine when asked, which it didn't do on 27.2.1. [Chapter 08](../08-neural-engine/#macos-273-core-ai-reaches-the-neural-engine) has both sets of results. The Core ML models in Chapters 08 and 09 are built for macOS 15 and later, but where each operation runs, and so the speed and power, can change with the chip and the macOS version.
- The Foundation Models features in Chapter 07 are described as of WWDC26. Check which macOS version each one needs.

## How to run the code

Each chapter folder holds its text in `README.md` and its scripts beside it. `cd` into a chapter, activate the environment it names, and follow the commands in order. Chapter 09 has a folder for each example, and its scripts are one level further down, in `python` or `swift`.

Models, adapters and converted files are large, so they aren't in the repository. A recipe that needs one shows you how to download or build it first.

## Licence

The text of this book (the Markdown files) is licensed under [CC BY 4.0](../../LICENSE-TEXT). You can share and adapt it, including commercially, as long as you give credit.

The code (Python, Swift and shell scripts, and the commands in code blocks) is licensed under the [MIT License](../../LICENSE).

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

macOS 27.2.1 and Xcode 27.2.

| Environment | Contents |
|---|---|
| MLX | Python 3.14.7, mlx 0.32.5, mlx-lm 0.32.2, transformers 5.27.1, torch 2.15.0, accelerate 1.16.0 |
| llama.cpp | Homebrew llama.cpp 1.1.1 (build 12977); GGUF converter from llama.cpp source |
| Core AI | coreai-torch 0.4.4, coreai-core 1.0.0, coreai-opt 0.5.0, torch 2.13.0 |
| Core ML | coremltools 9.0, torch 2.7.0 |

Each chapter gives the setup steps it needs.

## How to run the code

Each chapter folder holds its text in `README.md` and its scripts beside it. Clone the repository, `cd` into a chapter, and follow the commands in order.

Models, adapters and converted files are large, so they aren't in the repository. A recipe that needs one shows you how to download or build it first.

## Licence

The text of this book (the Markdown files) is licensed under [CC BY 4.0](../../LICENSE-TEXT). You can share and adapt it, including commercially, as long as you give credit.

The code (Python, Swift and shell scripts, and the commands in code blocks) is licensed under the [MIT License](../../LICENSE).

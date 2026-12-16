# 01 Concepts

This chapter covers the background the rest of the book relies on. It has three parts: how Apple Silicon is built, how a language model is put together, and what quantization does to it. Each idea comes back in a later recipe, with numbers measured on a real machine.

Terms in bold are also in the [glossary](../../appendix/glossary.md).

## Apple Silicon

### Unified memory

On a PC, the CPU uses system RAM and the GPU has its own VRAM. Data crosses a PCIe bus between them, and a model has to fit in VRAM to run fast.

On Apple Silicon, the CPU, GPU and Neural Engine share one pool of **unified memory**. They can all read the same memory, so a model doesn't have to cross a bus to reach the GPU. Software can still make copies of its own, for example when a framework changes a tensor's layout or precision, or loads a model on the CPU first. The GPU can use most of the machine's RAM.

That's why a Mac can run models that a gaming GPU can't hold. A 24 GB graphics card can't load a 40 GB model. A Mac with 64 GB of unified memory can.

### What each unit is for

The CPU handles control flow, tokenization, and small or irregular work.

The GPU does the big matrix work, programmed through **Metal**. MLX, llama.cpp and PyTorch's **MPS** backend all run here. Most local LLM inference happens on the GPU.

The **Neural Engine** is fixed-function and very power-efficient. You reach it only through Core ML or Core AI, and MLX doesn't use it. It suits vision, speech, embeddings and small models.

On the M5, each GPU core also has a Neural Accelerator for matrix multiplication. MLX reaches them through the Metal 4 tensor APIs. They speed up the compute-heavy parts of inference, which you'll meet below as prefill.

### Prefill and decode

Running a language model has two phases.

**Prefill** reads the prompt. The prompt tokens go through the model together, or in large chunks if the prompt is long, so many tokens share each pass over the weights. There's a lot of math for each byte read, so prefill is limited by compute.

**Decode** makes the answer one token at a time. Each new token needs a full pass over every weight. Each weight only gets a multiply and an add, so the GPU cores spend most of their time waiting for memory. Decode is limited by **memory bandwidth**.

That gives a rough ceiling for decode speed:

```
tokens per second ≈ memory bandwidth ÷ bytes of weights
```

Real numbers come in below the ceiling. [Chapter 02](../02-memory-bandwidth-and-speed/) measures how far below. It also covers mixture-of-experts models, which read only part of their weights for each token.

Two practical rules follow. To decode faster, either move more bytes per second (a chip with more bandwidth) or move fewer bytes per token (a smaller or more heavily quantized model). And for decode, the chip tier (base, Pro, Max, Ultra) matters more than the generation number, because the tier sets the bandwidth. A base M5 has less bandwidth than an older M1 Pro.

### How much memory a model needs

```
memory = weights + KV cache + working memory
```

Weights are the number of parameters times the bytes per parameter. The next section covers the bytes per parameter.

The **KV cache** holds the attention keys and values for every token so far, so the model doesn't recompute them. Its size per token is:

```
2 × layers × KV heads × head dimension × bytes per value
```

Llama 3.1 8B has 32 layers, 8 KV heads and a head dimension of 128. At 16 bits that's 2 × 32 × 8 × 128 × 2 = 131,072 bytes, or 128 KiB per token. So 8,192 tokens of context take 1 GiB. Every new token also reads the whole cache, so decode gets a little slower as the context grows.

The formula counts layers that keep a full KV cache. Some newer models mix in layers that don't. Layers with linear attention keep a small fixed-size state, so leave them out. Layers with sliding-window attention keep only the most recent tokens, so count them up to the size of the window. [Chapter 05](../05-model-formats/#reading-the-architecture-qwen35-9b) reads a model of the first kind.

### How much of it the GPU can use

macOS recommends a limit for how much memory the GPU uses. Apple describes it as [an approximation](https://developer.apple.com/documentation/metal/mtldevice/recommendedmaxworkingsetsize): stay under it, and the GPU keeps its speed. MLX reports it as `max_recommended_working_set_size`, and this book calls it the GPU budget. On a 32 GB M5 running macOS 27.2.1 it's 24.96 GiB, or 78% of RAM. The default changes between macOS versions, so measure it on each machine. Chapter 02 shows how.

The budget is a planning figure, not a pass mark. A model whose weights and cache come in just under it can still run short, because working memory comes on top. One that goes over it may still load, since MLX's own memory limit is set higher by default, but expect it to slow down.

You can raise it with `sudo sysctl iogpu.wired_limit_mb=<MB>`, but be careful. The setting covers the whole system, and wired memory can't be swapped out. Set it close to the size of RAM, and macOS and your other apps can run short, which can freeze the Mac. Leave several GB free. Nothing in this book needs it changed.

MLX has a separate setting, `mx.set_wired_limit()`. It covers one process, and it can't go above the system limit. It tells MLX how much of its own memory to keep resident, so it doesn't make room for a bigger model. mlx-lm sets it for you when it generates text.

## How a language model is put together

The models in this book are decoder-only transformers, the design behind Llama, Qwen, Mistral and most open models today. You don't need the maths to follow the recipes, but a few names keep coming up.

Text first goes through a **tokenizer**, which turns it into token IDs. Each ID picks a row from the **embedding** matrix, giving one vector per token. The length of that vector is the **hidden size**.

The vectors then pass through a stack of identical **layers**. Each layer has two parts.

**Attention** lets each token look at the tokens before it. It projects each token into a query, a key and a value, using the `q_proj`, `k_proj` and `v_proj` matrices. It compares the query with earlier keys, mixes the matching values, and projects the result back with `o_proj`. Attention is split into several heads, each with its own slice of the vector. Many models give fewer heads to keys and values than to queries. This is called grouped-query attention, and it's why "KV heads" appear in the KV cache formula.

The **MLP** (also called the feed-forward block) works on each token on its own. It widens the vector with `gate_proj` and `up_proj`, applies a nonlinearity, and narrows it again with `down_proj`. In GGUF files the same matrices are called `ffn_gate`, `ffn_up` and `ffn_down`.

Each part has a **norm** before it and a residual connection around it. After the last layer, a final norm and an output matrix turn the vector into a score for every token in the vocabulary. Some models reuse the embedding matrix as that output matrix. That's called **tied embeddings**, and it saves a large matrix.

Here's the smallest model in this book, Qwen2.5-0.5B-Instruct:

| Setting | Value |
|---|---:|
| Layers | 24 |
| Hidden size | 896 |
| Query heads / KV heads | 14 / 2 |
| Head dimension | 64 |
| MLP width | 4,864 |
| Vocabulary | 151,936 |
| Tied embeddings | yes |

Its KV cache is 2 × 24 × 2 × 64 × 2 = 12,288 bytes per token at 16 bits. That's tiny next to the 8B models, which is one reason small models handle long contexts cheaply.

Almost all the weights sit in seven matrices per layer (the four attention projections and the three MLP projections) plus the embedding. Those are the matrices that quantization shrinks and LoRA adapts.

## Quantization

**Quantization** stores weights in fewer bits. Fewer bytes per token means faster decode and a smaller download, at some cost in quality.

MLX uses group-wise quantization. It splits each row of a weight matrix into groups, 64 weights by default. Each group stores a 16-bit scale and a 16-bit bias, and each weight is stored as a small integer code. To read a weight back, MLX multiplies its code by the scale and adds the bias.

The scale and bias add 32 bits per group. At a group size of 64 that's half a bit per weight, so:

| Format | Bits per weight | Bytes per parameter |
|---|---:|---:|
| 16-bit (fp16 or bf16) | 16 | 2 |
| MLX 8-bit, group 64 | 8.5 | 1.0625 |
| MLX 4-bit, group 64 | 4.5 | 0.5625 |
| MLX 4-bit, group 32 | 5.0 | 0.625 |

So an 8-billion-parameter model is about 16 GB at 16 bits, 8.5 GB at 8-bit and 4.5 GB at 4-bit.

A 4-bit code has only 16 levels. A smaller group gives each group its own scale over fewer weights, so the step between levels fits those weights more closely. That costs extra bits for the extra scales. [Chapter 06](../06-conversions/) shows a case where group size decided whether a fine-tune survived quantization, though for another reason: the base model was already on a 4-bit grid.

Other formats work differently. GGUF's K-quants use blocks of 256 weights with nested scales, and a GGUF "Q4_K_M" file mixes several types. [Chapter 05](../05-model-formats/) reads these formats byte by byte.

## Sources

- Apple Machine Learning Research, [Exploring LLMs with MLX and the Neural Accelerators in the M5 GPU](https://machinelearning.apple.com/research/exploring-llms-mlx-m5).
- Apple Newsroom, [M5 announcement](https://www.apple.com/newsroom/2025/10/apple-unleashes-m5-the-next-big-leap-in-ai-performance-for-apple-silicon/), 15 October 2025.

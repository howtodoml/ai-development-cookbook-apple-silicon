# 05 Model formats

This chapter opens the model files on a Mac and reads what's inside. It reads headers only and never loads the weights. The script works on safetensors, MLX quantized folders and GGUF files.

All files were read on the M5 MacBook Pro described in [Chapter 00](../00-about-this-book/).

## The formats at a glance

| Format | What it is | Who uses it | Holds |
|---|---|---|---|
| PyTorch `.bin` / `.pt` | A Python pickle | Older Hugging Face models | Tensors. Loading a pickle can run code, so an untrusted file isn't safe. |
| safetensors | An 8-byte header length, a JSON header, then raw tensor bytes | Hugging Face, MLX | Tensors only. No code runs on load, and the file can be memory-mapped. |
| Hugging Face model folder | safetensors plus `config.json` and tokenizer files | transformers, MLX, most converters | The architecture settings in `config.json`, the weights in safetensors |
| MLX model folder | The same layout, with quantized tensors and a `quantization` entry in `config.json` | mlx-lm, mlx-community | Packed integer weights, plus a scale and bias per group |
| GGUF | One self-contained file: metadata, tokenizer, then tensors | llama.cpp, Ollama, LM Studio | Weights, tokenizer, chat template and architecture settings together |
| Core ML `.mlpackage` / `.mlmodelc` | A model package, and its compiled form | Core ML apps | A program (the graph) plus weights. Can use the Neural Engine. |
| Core AI `.aimodel` | Core AI's model asset | Core AI apps | A converted, optimized program plus weights. [Chapter 06](../06-conversions/) makes one. |
| ONNX `.onnx` | A portable graph format | ONNX Runtime, many converters | A graph plus weights. Common as a step between frameworks. |

Two ideas run through all of them.

Some formats store only tensors, such as safetensors and GGUF. The runtime must already have code for the architecture. Others store a program as well, such as Core ML, Core AI and ONNX, so the file describes the computation itself.

A format is a container. Whether a runtime can read the file is one question. Whether it implements the architecture inside is another. [Chapter 03](../03-mlx-and-fine-tuning/#what-tool-support-means) explains how mlx-lm decides.

## The script

[`inspect_models.py`](inspect_models.py) reads headers only. It needs nothing beyond Python's standard library.

```
python inspect_models.py
python inspect_models.py ~/mlx-work/wikisql/fused ~/mlx-work/wikisql/fused_fp16
python inspect_models.py path/to/model.gguf
```

With no arguments it walks every model in the Hugging Face cache (`~/.cache/huggingface/hub`). Then it reads up to three GGUF files that it finds under `~/.lmstudio` and `~/.ollama`. Give it folders or GGUF files to read those as well.

For each safetensors model it prints the tensors by dtype, the main settings in `config.json`, and the tensors behind the first layer's `q_proj`. For each GGUF file it prints the version, the main metadata keys and a count of tensor types.

## safetensors, from the inside

The header is plain JSON. Each tensor has a name, a dtype, a shape and a byte range. That's all you need to report what a model contains without loading it.

| Model | Files | Tensor data | Stored as |
|---|---|---|---|
| Qwen2.5-0.5B-Instruct | 1 | 0.988 GB | BF16 |
| Qwen3.5-9B | 4 | 19.306 GB | BF16 (727 tensors), F32 (48 small tensors) |
| bge-base-en-v1.5, BERT base, ModernBERT base | 1 each | 0.438, 0.440, 0.599 GB | F32 |
| granite-embedding-english-r2 | 1 | 0.298 GB | BF16 |

Encoder and embedding models often still ship in F32, at 4 bytes per parameter. Converting them to 16-bit halves their size.

Large models are split across several files, called shards. An index file maps each tensor to its shard.

A safetensors file can hold any set of tensors. Three items in the cache had no `config.json`. Without it, you can't tell whether a file is a full model, an adapter or a classifier head.

## MLX quantization, decoded

Here's the same attention projection, `layers.0.self_attn.q_proj`, in three copies of Qwen2.5-0.5B. The 8-bit copy is `fused_q8` from [Chapter 03](../03-mlx-and-fine-tuning/).

| | bf16 original | MLX 4-bit (mlx-community) | MLX 8-bit (`fused_q8`) |
|---|---|---|---|
| `weight` | BF16 [896, 896], 1,605,632 bytes | U32 [896, 112], 401,408 bytes | U32 [896, 224], 802,816 bytes |
| `scales` | none | F16 [896, 14] | BF16 [896, 14] |
| `biases` | none | F16 [896, 14] | BF16 [896, 14] |

At 4-bit, each 32-bit integer packs eight weights, so a row of 896 weights takes 112 columns. At 8-bit it packs four, so 224.

That also means you can't count a quantized model's parameters by adding up its tensor shapes. This 4-bit matrix holds 802,816 weights but stores 100,352 integers. To size a quantized copy, add up the bytes. To work out what another precision would take, start from the parameter count of the original model. [`can_it_run.py`](../07-choosing-where-a-model-runs/#recipe-3-can-a-new-model-run-on-my-mac) in Chapter 07 does it that way.

Each row of 896 weights splits into 14 groups of 64. That's the `group_size` in `config.json`. Each group has one scale and one bias, which is an offset. A weight is rebuilt as `scale × q + bias`.

`bias`, in the singular, is something else. It's Qwen2's own attention bias, part of the model, and it stays in 16-bit.

### Bits per weight

Measured from whole files:

- Qwen2.5-0.5B at 4-bit: 0.278 GB × 8 ÷ 494M parameters = 4.50 bits.
- Qwen3-8B at 4-bit: 4.608 GB × 8 ÷ 8.19B parameters = 4.50 bits.

The extra half bit is the 16-bit scale and 16-bit bias shared by 64 weights: 32 ÷ 64 = 0.5. A group size of 32 would add a full bit (5.0 in total) and usually be more accurate. A group size of 128 would add a quarter bit and usually be less accurate. Test it on your own task.

Qwen3-8B's 4.608 GB is the figure that sets its decode ceiling on the M5. Divide 153 GB/s by 4.608 GB and you get about 33 tok/s, the ceiling [Chapter 02](../02-memory-bandwidth-and-speed/) works out.

### Three details that catch people out

The fine-tune that Chapter 03 fused back into 4-bit (`fused`) has exactly the same tensor layout and size as the original 4-bit model. The header can't tell you whether a fine-tune survived. Only testing can.

`fused_fp16` stores F16 tensors, but its `config.json` says `torch_dtype: bfloat16`. Dequantizing produced the dtype of the 4-bit model's scales, which were F16. The config line was carried over. When the config and the header disagree, believe the header.

The 8-bit folder's `config.json` has `"mode": "affine"` in its quantization entry, which the older 4-bit folders lack. A newer mlx-lm wrote it. The format is still changing, so pin your versions for anything you ship.

## GGUF, from the inside

| File | Size | Metadata keys | Tensor types |
|---|---:|---:|---|
| Gemma 4 26B A4B, Q4_K_M (LM Studio) | 16.796 GB | 46 | Q4_K ×192, Q5_0 ×32, Q8_0 ×28, Q6_K ×14, F32 ×392 |
| Gemma 4 vision encoder, `mmproj` (LM Studio) | 1.195 GB | 22 | BF16 ×190, F32 ×166 |
| Granite 4.0 Micro (Ollama) | 2.100 GB | 42 | Q4_K ×240, Q6_K ×41, F32 ×81 |

One file carries everything. The Gemma file records its architecture (`gemma4`), its tokenizer and a context length of 262,144.

"Q4_K_M" names a recipe, not a single type. Most weights get Q4_K, but some get more precision (Q5_0, Q6_K, Q8_0), and the small norm vectors stay F32. MLX's default is uniform: every quantized weight gets the same bits and group size. [Chapter 06](../06-conversions/#recipe-2-gguf-q4_k_m) shows how far a recipe can drift from 4 bits on a small model.

`general.file_type` is a numeric code. 15 means Q4_K_M and 32 means BF16.

A vision model's image encoder comes as a separate `mmproj` GGUF. Here it's a CLIP-type model in BF16.

Ollama stores GGUF files under their sha256 hash, with no file extension. They're still ordinary GGUF files.

## Core ML and Core AI packages, from the inside

Both look like one file in Finder, but they're folders. These are the two copies of the embedding model that [Chapter 08](../08-neural-engine/) makes:

```
bge_base_fp16_s128.mlpackage/
  Manifest.json                              lists the parts and names the model file
  Data/com.apple.CoreML/model.mlmodel        the program: operations, inputs and outputs
  Data/com.apple.CoreML/weights/weight.bin   the weights

bge_base_fp16_s128.aimodel/
  metadata.json                              asset version, creation date and producer
  main.mlirb                                 the program and its weights, in one file
  main.hash                                  32 bytes
```

Core ML keeps the program and the weights apart. Core AI puts them together: `main.mlirb` is 217,336,773 bytes, almost the whole asset. The extension suggests MLIR bytecode, the format of a widely used compiler toolkit, but the file wasn't decoded here.

When an app is built, Xcode compiles an `.mlpackage` into an `.mlmodelc` folder. A language model exported by coreai-models comes with one more layer: an outer folder with its own `metadata.json` and the tokenizer next to the `.aimodel`.

`inspect_models.py` doesn't read either format. To see which operations a package holds and where they would run, use the placement plans in Chapter 08.

## Reading the architecture: Qwen3.5-9B

The header and `config.json` together show how a model is built.

Its text settings sit under `text_config`, because the full model has other parts too. The weights are named `model.language_model.layers...`.

It has 32 layers. Twenty-four use linear attention and eight use full attention, in a repeating pattern of three linear, then one full.

Linear-attention layers keep a small, fixed-size state instead of a KV cache that grows with every token. Only 8 layers keep a normal KV cache, so a long context costs much less memory than in a model where every layer does.

There are extra tensors whose names start with `mtp.`. This is likely a multi-token-prediction head, which can draft tokens ahead the way speculative decoding does. [Chapter 02](../02-memory-bandwidth-and-speed/#speculative-decoding) measures speculative decoding with a separate draft model.

The full-attention `q_proj` is [8192, 4096], twice the hidden size. The header alone can't say why, but the runtime code can. In mlx-lm 0.32.2, `qwen3_5.py` reuses the attention code from `qwen3_next.py`. It gives each head two outputs from `q_proj`: a query and a gate. At run time it splits each head's slice in half. After attention, it multiplies the result by the sigmoid of the gate, then applies `o_proj`. So the queries are 4,096 wide, the same as the hidden size, and the other 4,096 rows are the gate. The gate lets the model turn down each head's output, value by value, for every token.

A runtime needs code for linear attention to run this model at all. Check support in MLX, llama.cpp or Core AI before you plan around it.

## Choosing a format

| If you're | Use |
|---|---|
| Running on a Mac from Python or Swift, or fine-tuning | An MLX folder, from mlx-community or made with `mlx_lm convert` |
| Running in Ollama, LM Studio or llama.cpp | GGUF |
| Shipping inside an app | Core AI, or Core ML for existing apps |
| Using the Neural Engine | Core ML, or Core AI on macOS 27.3 or later. On 27.2.1, Core AI ran on the GPU instead. [Chapter 08](../08-neural-engine/) compares them. |
| Moving between frameworks | Hugging Face safetensors as the starting point |

Avoid pickle files from sources you don't trust.

[Chapter 06](../06-conversions/) converts one model into the main formats by hand.

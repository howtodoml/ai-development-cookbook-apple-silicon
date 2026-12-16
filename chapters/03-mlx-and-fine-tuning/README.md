# 03 MLX and fine-tuning

This chapter has two halves. The first explains how MLX works: arrays in unified memory, lazy evaluation, and function transforms such as `mx.grad` and `mx.compile`. A small script shows each idea on a real machine. The second half fine-tunes a small model with QLoRA, fuses the result in three ways and serves it. It also shows two ways a fine-tune can quietly go wrong. Last, it measures how much memory LoRA and QLoRA need on an 8B model.

All numbers come from the M5 MacBook Pro described in [Chapter 00](../00-about-this-book/) (base M5, 32 GB, 153 GB/s). The software was mlx 0.32.5 and mlx-lm 0.32.2.

## What you need

- The MLX environment from [Chapter 00](../00-about-this-book/).
- About 2 GB of free disk for the model, adapters and fused copies. Recipe 6 uses two 8B models, about 21 GB more.
- A work folder outside this repository, for example `~/mlx-work/wikisql`. Models and adapters must never land in the repo.

```
source ~/.venvs/mlx/bin/activate
```

## What MLX is

MLX is Apple's open-source array framework for Apple Silicon. Its Python API looks like NumPy, and its neural-network layer looks like PyTorch. There are also Swift, C++ and C APIs.

It runs on the CPU and on the GPU through Metal. It doesn't use the Neural Engine. For that you need Core ML or Core AI.

## Unified memory, in MLX terms

An MLX array lives in memory that the CPU and GPU share. There's no `.to(device)`. You choose where an operation runs, not where the data lives:

```
mx.add(a, b, stream=mx.cpu)
mx.add(a, b, stream=mx.gpu)
```

Both lines work on the same arrays, with no copy. The GPU is the default.

## Lazy evaluation

MLX doesn't compute anything when you write `c = a @ b`. It records the operation in a graph. The work runs only when a result is needed:

- an explicit `mx.eval(...)`
- printing an array, or calling `.item()` or `np.array(...)` on it
- saving it

This has four consequences.

MLX sees the whole graph before it runs. So it can skip work you never use, and `mx.compile` can fuse steps together.

Creating a model costs nothing until you evaluate its parameters.

In a training loop, you call `mx.eval` on the loss, the parameters and the optimizer state once per step. Forget it, and the graph grows step after step.

Timing code has to time the `mx.eval`, not the line that builds the graph. That's the most common benchmarking mistake with MLX.

## Function transforms

A transform takes a function and returns a new function. Transforms can be nested.

| Transform | What it returns |
|---|---|
| `mx.grad(f)` | The gradient of `f` with respect to its first argument |
| `mx.value_and_grad(f)` | The value and the gradient together |
| `nn.value_and_grad(model, loss_fn)` | The same, with respect to the model's trainable parameters |
| `mx.vmap(f)` | A batched version of a function written for one example |
| `mx.compile(f)` | A version traced once into a fused graph, then reused |

`mx.compile` helps most when a function has many small elementwise operations. It helps least when a few big matrix multiplies dominate. A compiled function that changes state, such as a model and its optimizer, must declare that state as `inputs` and `outputs`.

A compiled function is traced again when its inputs change shape or type, so varying lengths cost time. Pad to a few fixed sizes, or try `shapeless=True` if the function allows it. Python code inside the function runs only during tracing. An `if` on an ordinary Python value is fixed at that point.

## MLX next to PyTorch and JAX

MLX has PyTorch's shape on the outside and something closer to JAX on the inside.

| | PyTorch | JAX | MLX |
|---|---|---|---|
| Array API | NumPy-like | NumPy-like | NumPy-like |
| Models | stateful `nn.Module` | functions plus parameter trees (Flax and Equinox add modules) | stateful `nn.Module`, parameters as nested dicts |
| Gradients | `loss.backward()` fills `.grad` | `jax.grad(f)` returns a function | `mx.grad(f)` or `nn.value_and_grad(model, f)` return a function |
| Optimizer | `optimizer.step()` reads `.grad` | optax, which is functional | `optimizer.update(model, grads)` |
| Execution | eager | eager dispatch, `jit` for speed | lazy, runs at `mx.eval` |
| Batching | manual, or `torch.func.vmap` | `vmap` | `mx.vmap` |
| Compiling | `torch.compile`, optional | `jit` through XLA, central to speed | `mx.compile`, optional |
| Arrays | mutable | immutable | in-place updates such as `a[0] = 1` allowed |
| Hardware | CUDA, ROCm, MPS, CPU | TPU, GPU, CPU through XLA | Apple GPU through Metal, CPU, and CUDA in newer builds |

If you know PyTorch, you can read MLX model code straight away. If you know JAX, the training step will look familiar, because gradients come from functions and there's no `.backward()`.

## Where each framework fits

All four frameworks do the same core job. They define a network, train it with gradients and run it. They differ in where they're strongest.

| Framework | Main home | Typical use |
|---|---|---|
| PyTorch | Research and industry, on NVIDIA GPUs | The default. Most Hugging Face models are released in it. Large training runs, fine-tuning, serving through vLLM and others. On-device through ExecuTorch. |
| JAX | Google, DeepMind, TPUs, some research labs | Very large training runs, where `jit`, XLA and sharding pay off. Scientific computing. |
| TensorFlow | Older production systems | Models already in production. Mobile and edge through LiteRT, the browser through TF.js. Little new research. |
| MLX | Apple Silicon Macs | Local inference, LoRA fine-tuning, prototyping and research on a Mac. Small clusters of Macs. Not built for frontier-scale training. |

In practice a model almost always starts life in PyTorch, as Hugging Face safetensors. On Apple hardware there are then two paths. To run or fine-tune it on a Mac, convert it to MLX with `mlx_lm convert`. To ship it inside an app, or to use the Neural Engine, convert it with Apple's Core ML or Core AI tools. [Chapter 05](../05-model-formats/) and [Chapter 06](../06-conversions/) cover both.

## mlx.nn and mlx.optimizers

`nn.Module` holds its parameters as nested dictionaries. `model.parameters()` and `model.trainable_parameters()` return them.

The usual layers are there: `nn.Linear`, `nn.Embedding`, `nn.RMSNorm`, attention and so on. Losses are in `nn.losses`. Optimizers include `optim.SGD`, `optim.Adam` and `optim.AdamW`, with learning-rate schedules.

A training step has three parts. Get the loss and gradients from `nn.value_and_grad`. Apply them with `optimizer.update(model, grads)`. Then call `mx.eval(...)`.

## Recipe 1: MLX from scratch

[`tiny_train.py`](tiny_train.py) shows four ideas in one run. It times a lazy matrix multiply, checks `mx.grad` and `mx.vmap` against known answers, and trains a small MLP twice, eager and then compiled.

```
python tiny_train.py
```

The script warms up the matrix multiply before timing it. It also runs 20 training steps first and reports them separately, then times the next 1,000.

| Measure | Result |
|---|---|
| Building the graph for a 4096 × 4096 matmul | 0.006 ms |
| `mx.eval` of that matmul, warm | 16.3 ms, about 8.4 TFLOPS fp32 |
| `grad` and `vmap` checks | both correct |
| Eager training: first 20 steps, then steady state | 0.01 s, then 2,409 steps/s |
| Compiled training: first 20 steps, then steady state | 0.01 s, then 3,036 steps/s |
| Speed-up from `mx.compile`, steady state | 1.26x |
| Loss on all 8,192 points | 0.0002, both runs |

Building the graph took a few microseconds. All the work happened in `mx.eval`. That's lazy evaluation, measured.

`mx.compile` gave 1.26x on this small MLP. Matrix multiplies dominate it, so there's little for compile to fuse. Expect more on graphs with many small elementwise steps.

### The first run on a Mac is slow

The first run of an earlier version, without the warm-up, looked very different. The matmul took 61.6 ms, eager training ran at 1,171 steps/s and compiled training at 756 steps/s. Compile came out 0.65x, slower than eager.

The tracing cost doesn't explain that, because the warm run's first 20 steps took only 0.01 s even with compile. The warm run was faster across the board: eager by about 2.1x, compiled by about 4.0x and the matmul by about 3.8x. The likely cause is one-time GPU start-up in the first process: Metal compiling its shaders, which are then cached for later runs. The compiled run had new fused kernels to build, so it was hit hardest. The GPU raising its clock speed under load may add to it. These are likely causes, not tested ones.

Two rules follow:

- Never time the first run. Warm up, then measure in steady state.
- A cold first process can be several times slower than a warm one, even with a warm-up inside the script.

## mlx-lm

mlx-lm is a package on top of MLX for language models. Most Hugging Face LLMs run with it.

| Command | What it does |
|---|---|
| `mlx_lm generate` | Generate text ([Chapter 02](../02-memory-bandwidth-and-speed/) used it) |
| `mlx_lm chat` | An interactive chat |
| `mlx_lm convert` | Hugging Face to MLX format. `-q` quantizes. |
| `mlx_lm lora` | LoRA or QLoRA fine-tuning, which writes adapters |
| `mlx_lm fuse` | Merges adapters into the base model |
| `mlx_lm server` | An OpenAI-compatible HTTP server |

`mlx-vlm` is the companion package for vision-language models.

## Quantization in MLX

MLX quantizes weights in groups. Each group of weights (64 by default) shares one scale and one bias. [Chapter 01](../01-concepts/) explains the idea.

Four-bit and 8-bit are the usual choices. Smaller groups (32) are usually more accurate but store more scales. Larger groups (128) take less space but are usually less accurate. Four-bit at group size 64 works out to 4.5 bits per weight once the scales and biases are counted.

`mx.quantize(w, group_size=64, bits=4)` returns the packed weights, scales and biases. `nn.quantize(model)` swaps a model's layers for quantized ones.

The trade-off is size and speed against quality. Check quality on your own task, not just on perplexity. The recipes below show why.

## Fine-tuning concepts

### LoRA

LoRA freezes the base weights W. For chosen layers it learns a low-rank update ΔW = B × A. The rank r is much smaller than the layer's width, often 8 to 64. The update is multiplied by a scale before it's added. The LoRA paper writes that scale as alpha ÷ r. mlx-lm sets it directly, with `scale`, and its default is 20.

Usually well under 1% of the parameters train, so the gradients and optimizer state are tiny. The adapter file is megabytes, not gigabytes. You can fuse it into the base, or keep it separate and swap adapters on one base model. Memory goes mostly on the frozen base weights and the activations.

### QLoRA

QLoRA is LoRA with the frozen base stored in 4-bit. The adapter stays in higher precision. In the forward pass the base weights are dequantized on the fly, and gradients flow only into the adapter.

The original QLoRA paper (Dettmers and others, 2023) used NF4 quantization, double quantization and paged optimizers. That's the bitsandbytes route on CUDA.

In MLX there's no separate switch. Run `mlx_lm lora` on a quantized model and you get QLoRA, with MLX's own group quantization instead of NF4.

QLoRA cuts the base weights' memory to about a quarter. It can be a little slower, though [Recipe 6](#recipe-6-lora-or-qlora-on-a-32-gb-mac) found no difference at 8B. Quality is usually close to 16-bit LoRA.

### Other fine-tuning methods

There are two separate choices: which weights change, and what signal trains them.

The method decides which weights change:

- Full fine-tuning trains every weight. It has the most room for quality and needs the most memory. In mlx-lm, `--fine-tune-type full` trains only the last 16 layers unless you add `--num-layers -1` for all of them. The embeddings and the final norm stay frozen either way.
- DoRA splits each weight into a magnitude and a direction and applies LoRA to the direction. It's often a little better than LoRA at the same rank. In mlx-lm it's `--fine-tune-type dora`.
- There are many LoRA variants, such as rsLoRA, LoRA+, PiSSA and VeRA.
- Other parameter-efficient methods include adapter layers, prefix tuning, prompt tuning and IA3.
- Partial tuning freezes most layers. `--num-layers` in mlx-lm limits how many layers are trained.

The objective decides what trains them:

- Continued pretraining on raw domain text.
- Supervised fine-tuning (SFT) on prompt and answer pairs. That's what `mlx_lm lora` does by default.
- Preference tuning, such as RLHF with PPO, DPO, ORPO, KTO and SimPO.
- Reinforcement learning with verifiable rewards, such as GRPO.
- Distillation from a larger teacher model.

Any method can pair with any objective. DPO with LoRA is a common pairing.

### Beyond plain transformers

LoRA isn't tied to transformers. It works on any linear layer, and on convolutions too. That's how image-generation models get LoRA styles.

- In dense transformers, LoRA usually goes on the attention projections (q, k, v, o), and often on the MLP too.
- In mixture-of-experts models, attention is the usual place to start. Adapters on every expert multiply the adapter's size by the number of experts. Most recipes leave the router frozen, because training it can upset load balancing.
- In Mamba and other state-space models, the large input and output projections are linear, so LoRA fits there. The SSM's own small parameters are often left frozen or trained directly.
- QLoRA carries over the same way, since it only changes how the frozen base is stored. SSM parameters can be more sensitive to quantization, so check quality.

In practice the limit is tool support, not the maths.

### What tool support means

A Hugging Face model folder holds weights (safetensors), a `config.json` and a tokenizer. It doesn't hold runnable MLX code. The weights are just named tensors. The code that connects them, such as the attention, norms, routing or SSM scan, has to come from the framework.

mlx-lm has one Python file per architecture in `mlx_lm/models/`, such as `llama.py`, `qwen3.py`, `mixtral.py` and `mamba.py`. Each one re-implements that model's forward pass in MLX. On load, mlx-lm reads `model_type` from `config.json` and picks the matching file. A few types share another model's file: `mistral`, for example, loads `llama.py`. Those are listed in `MODEL_REMAPPING` in `mlx_lm/utils.py`. If a type has neither, mlx-lm stops with an error saying it isn't supported.

LoRA then needs three things:

1. The architecture has a file in mlx-lm.
2. Its layers are types the LoRA code knows how to wrap. mlx-lm swaps `Linear` and `QuantizedLinear` for LoRA versions, and has its own handling for MoE expert layers. A layer type it doesn't know just stays frozen.
3. The training path works. A model ported for inference first can still hit an operation with no gradient.

PyTorch works the same way. Hugging Face transformers has per-architecture code too, and PEFT wraps linear layers by name. The difference is the size of the catalogue and the timing. New architectures usually land in transformers on release day, often written by the lab itself. mlx-lm support follows days or weeks later, mostly from the community. Models that ship their own code (`trust_remote_code`) bring PyTorch code, which MLX can't run.

If a model isn't supported, you can wait for mlx-lm to add it. You can port it yourself, since a model file is usually a few hundred lines modelled on a similar architecture. Or you can fine-tune in PyTorch and convert the result to MLX afterwards.

So before you plan a fine-tune on a Mac, check the model's `model_type` against `mlx_lm/models/` and `MODEL_REMAPPING`. [`can_it_run.py`](../07-choosing-where-a-model-runs/#recipe-3-can-a-new-model-run-on-my-mac) in Chapter 07 does both.

## Recipe 2: QLoRA on WikiSQL

This recipe fine-tunes Qwen2.5-0.5B-Instruct, already quantized to 4-bit, to turn questions about a table into SQL. The `mlx-community/wikisql` dataset has 1,000 training, 100 validation and 100 test examples.

Train:

```
python -m mlx_lm lora --model mlx-community/Qwen2.5-0.5B-Instruct-4bit --train --data mlx-community/wikisql --iters 300 --num-layers 16 --batch-size 4 --learning-rate 1e-5 --steps-per-eval 100 --adapter-path adapters
```

That's rank 8 and scale 20 (mlx-lm's defaults), adapters on the top 16 of the model's 24 layers, and Adam. Three hundred steps of 4 examples is 1,200 examples, about 1.2 passes over the training set. The run writes its full settings to `adapters/adapter_config.json`. MLX's Adam leaves out a correction that PyTorch's always applies, so the same settings in PyTorch train differently. [Chapter 04](../04-mlx-vs-pytorch-mps/#adam-isnt-the-same-adam) shows how to match them.

Test:

```
python -m mlx_lm lora --model mlx-community/Qwen2.5-0.5B-Instruct-4bit --adapter-path adapters --data mlx-community/wikisql --test
```

| Measure | Result |
|---|---|
| Trainable parameters | 2.933M of 494.033M, 0.594% |
| Validation loss | 2.939 at the start, 1.300 at step 100, 1.216 at 200, 1.179 at 300 |
| Training speed | about 2,700 to 2,900 tokens/s, 108.4k tokens in about 40 s |
| Test loss and perplexity | 1.550 and 4.711 |
| Adapter file | 11.75 MB, float32 |

The parameter count checks out by hand. Adapters went on all seven projections in each layer. With rank 8, each one adds 8 × (inputs + outputs) weights. Qwen2.5-0.5B has a hidden size of 896, 2 KV heads of 64 (so k and v output 128), and an MLP width of 4,864:

```
q, o:            2 × 8 × (896 + 896)  =  28,672
k, v:            2 × 8 × (896 + 128)  =  16,384
gate, up, down:  3 × 8 × (896 + 4864) = 138,240
per layer                              = 183,296
× 16 layers                            = 2,932,736
```

At 4 bytes each that's 11.73 MB, which is the adapter file less its header.

The test loss is higher than the final validation loss. Both sets have only 100 examples. The gap could be chance, harder examples in the test set, or both, and this run can't tell which. The learning rate of 1e-5 is mlx-lm's default and conservative. A higher rate or more steps would probably lower the loss further.

### Before and after, on one question

Make a prompt file in the dataset's format. Use `printf` so the file ends exactly at `A:`, with no space and no newline. [A trailing space changes the answer](#a-trailing-space-changes-the-answer) explains why that matters.

```
printf 'table: 1-10015132-16\ncolumns: Player, No., Nationality, Position, Years in Toronto, School/Club Team\nQ: What is the nationality of Terrence Ross?\nA:' > prompt.txt
```

Run it on the base model, then with the adapter. `--ignore-chat-template` sends the prompt raw, the way the model saw it in training:

```
python -m mlx_lm generate --model mlx-community/Qwen2.5-0.5B-Instruct-4bit --prompt "$(cat prompt.txt)" --ignore-chat-template --max-tokens 64
python -m mlx_lm generate --model mlx-community/Qwen2.5-0.5B-Instruct-4bit --adapter-path adapters --prompt "$(cat prompt.txt)" --ignore-chat-template --max-tokens 64
```

The base model invented an answer in prose. It called Terrence Ross a Canadian football player with Toronto FC, then repeated itself. Both the format and the facts were wrong.

With the adapter, it answered:

```
SELECT Nationality FROM 1-10015132-16 WHERE Player = 'Terrence Ross'
```

That's correct, and it stopped by itself after 27 tokens.

| | Generation tokens/s | Peak memory |
|---|---:|---:|
| Base model | 330.6 | 0.339 GB |
| Base plus separate adapter | 263.6 | 0.371 GB |

So under 1% of the weights, trained for about 40 seconds on a laptop, changed the behaviour completely. A separate adapter adds extra matrix multiplies to every adapted layer, which costs about 20% of decode speed here. Fusing removes that cost.

## Recipe 3: fuse into the 4-bit base

```
python -m mlx_lm fuse --model mlx-community/Qwen2.5-0.5B-Instruct-4bit --adapter-path adapters --save-path fused
```

This merges the adapter into the base and quantizes the result back to 4-bit, at group size 64. The fused model ran at base speed, 325.8 tokens/s with a peak of 0.339 GB. But it had lost the fine-tune. Its answer was the base model's made-up prose again, almost word for word.

The reason is rounding. At 4-bit each group has only 16 levels, and the fine-tune's change is about a tenth of the step between two levels. The base's weights already sit on those levels. Add a tenth of a step, round at the same group size, and most weights go straight back to their old value.

[Chapter 06](../06-conversions/#why-the-base-decides-it) measures this and scores the copies on 100 test examples. Three results matter here:

- The separate adapter got 44 exact matches. Both copies quantized at group size 64 got 0: this one, and one made from a 16-bit fuse of the same model. In the second, only about a fifth of the change got through.
- Group size 32 puts the weights on a different grid. About two thirds of the change got through, and that copy got 22.
- The same adapter, fused into the original 16-bit model and then quantized at group size 64, got 33. Those weights don't start on a 4-bit grid, so the change came through in full on average. The lost matches come from ordinary rounding noise.

So the base decides it, not the bit count alone. If you trained on a quantized base, don't fuse and quantize again at the same group size. Keep the adapter separate, or fuse it into the 16-bit original and quantize that. Always re-test after fusing.

## Recipe 4: fuse into 16-bit, then make an 8-bit copy

`--dequantize` fuses without re-quantizing, so the result is saved in 16-bit. The header says float16, though `config.json` says bfloat16. [Chapter 05](../05-model-formats/) explains why.

```
python -m mlx_lm fuse --model mlx-community/Qwen2.5-0.5B-Instruct-4bit --adapter-path adapters --save-path fused_fp16 --dequantize
python -m mlx_lm convert --hf-path fused_fp16 --mlx-path fused_q8 -q --q-bits 8
```

Run each one with the same `generate` command as before, pointing `--model` at the folder.

| Model | Answer | Generation tokens/s | Peak memory |
|---|---|---:|---:|
| `fused_fp16` | correct SQL | 116.8 | 1.027 GB |
| `fused_q8` (8.501 bits per weight) | correct SQL | 204.8 | 0.586 GB |

Both kept the fine-tune on this prompt. On the 100 test examples, both matched the separate adapter's 44 exact answers, and `fused_fp16` gave the adapter's answer every time. The 8-bit copy runs about 1.75 times faster than 16-bit in about 57% of the memory.

Decode speed follows the bytes read per token, as [Chapter 02](../02-memory-bandwidth-and-speed/) predicts. The model has 494M parameters:

| Precision | Weights | Tokens/s | Effective bandwidth |
|---|---:|---:|---:|
| 16-bit | about 0.99 GB | 116.8 | about 115 GB/s |
| 8.5 bits | about 0.53 GB | 204.8 | about 108 GB/s |
| 4.5 bits (the base) | about 0.28 GB | 330.6 | about 92 GB/s |

At 4-bit a model this small doesn't reach the bandwidth limit. Fixed costs per token start to dominate.

## Recipe 5: serve it

`mlx_lm server` gives the fused model an OpenAI-compatible endpoint:

```
python -m mlx_lm server --model fused_fp16 --port 8090
```

In a second terminal, build the request from the prompt file and send it to `/v1/completions`, which takes a raw prompt with no chat template:

```
python -c "import json; print(json.dumps({'prompt': open('prompt.txt').read().rstrip(), 'max_tokens': 64, 'temperature': 0}))" > request.json
curl -s localhost:8090/v1/completions -H "Content-Type: application/json" -d @request.json
```

It returned the same clean SQL and stopped by itself. The server log showed a 50-token prompt.

The server prints a warning that it isn't recommended for production, since it only does basic security checks. It's for local use.

## A trailing space changes the answer

The first version of `prompt.txt` ended with `A: `, with a trailing space. With that file, the command-line runs of `fused_fp16` and `fused_q8` put a copy of the table ID in front of the SQL. The server didn't.

The command line's prompt was 51 tokens and the server's was 50. `$(cat prompt.txt)` strips trailing newlines but keeps trailing spaces. In training, the space before `SELECT` belongs to the ` SELECT` token. A prompt that already ends in a space puts the model slightly off its training pattern, and it filled the gap with the table ID.

With the space removed, the prompt was 50 tokens on both paths, and every model that kept the fine-tune gave clean SQL. The 4-bit fuse in Recipe 3 still gave prose with the fixed prompt, so the space wasn't why it failed.

The lesson: match the training format exactly, down to the whitespace.

## Recipe 6: LoRA or QLoRA on a 32 GB Mac?

The WikiSQL model is tiny, so memory never mattered. At 8B it does. This recipe trains the same adapter on Qwen3-8B twice. The only difference is the frozen base: 4-bit for QLoRA, 16-bit for LoRA.

mlx-lm 0.32.2 doesn't show peak memory while it trains. [`lora_peak.py`](lora_peak.py) runs `mlx_lm lora` with the same arguments and prints MLX's peak memory for the whole run when it finishes:

```
python lora_peak.py --model mlx-community/Qwen3-8B-4bit --train --data mlx-community/wikisql --iters 50 --num-layers 16 --batch-size 4 --learning-rate 1e-5 --steps-per-report 10 --steps-per-eval 1000 --val-batches 5 --adapter-path adapters_qlora
python lora_peak.py --model Qwen/Qwen3-8B --train --data mlx-community/wikisql --iters 50 --num-layers 16 --batch-size 4 --learning-rate 1e-5 --steps-per-report 10 --steps-per-eval 1000 --val-batches 5 --adapter-path adapters_lora
```

These are Recipe 2's settings, cut to 50 steps, since only memory and speed matter here. The second command downloads about 16 GB the first time.

| | QLoRA (4-bit base) | LoRA (16-bit base) |
|---|---:|---:|
| Trainable parameters | 9.699M of 8,190.7M, 0.118% | the same |
| Frozen weights, calculated | about 4.6 GB | about 16.4 GB |
| Peak memory | 8.18 GB | 20.32 GB |
| Peak minus weights | about 3.6 GB | about 3.9 GB |
| Training speed | 341 to 374 tok/s | 322 to 369 tok/s |
| Validation loss, start and step 50 | 2.930, 1.147 | 2.806, 1.116 |

The trainable count checks out by hand, the same way as in Recipe 2. Qwen3-8B has a hidden size of 4,096, 8 KV heads of 128 (so k and v output 1,024) and an MLP width of 12,288. With rank 8 on all seven projections, that's 606,208 per layer, or 9,699,328 across 16 layers.

What the runs show:

- Peak memory is the frozen weights plus a few GB. The adapter itself is small. Its weights, gradients and Adam's two state values, at 4 bytes each, come to about 0.16 GB. The rest of the extra is activations and working buffers. These examples are short, about 92 tokens each. Longer examples or a bigger batch will need more.
- LoRA on an 8B model fits a 32 GB Mac. Its 20.32 GB peak leaves about 6.5 GB of the 26.8 GB GPU budget from [Chapter 02](../02-memory-bandwidth-and-speed/#recipe-1-find-your-machines-numbers). With much longer sequences, that headroom goes, as [the next part](#longer-examples) shows.
- QLoRA wasn't slower here. Both ran at about 350 tok/s. Dequantizing the base on the fly didn't show up at this size.
- The 16-bit base started at a lower validation loss, 2.806 against 2.930, and stayed slightly ahead. That's the cost of the 4-bit base. Five validation batches and 50 steps are too few to say how big the gap is after a full run.

### Longer examples

WikiSQL examples are short. Real ones often run to thousands of tokens, and the activations grow with them. `--grad-checkpoint` trades time for memory: it throws away each layer's activations in the forward pass and computes them again in the backward pass.

To see the effect, join WikiSQL examples into long ones, then train on one at a time, cut to 1,024 or 2,048 tokens:

```
python -c "import json, os; from datasets import load_dataset as l; os.makedirs('long_wikisql', exist_ok=True); t = l('mlx-community/wikisql', split='train')['text']; [open(f'long_wikisql/{n}.jsonl', 'w').writelines(json.dumps({'text': '\n\n'.join(t[i:i+40])}) + '\n' for i in range(a, b, 40)) for n, a, b in (('train', 0, 800), ('valid', 800, 1000))]"
python lora_peak.py --model mlx-community/Qwen3-8B-4bit --train --data long_wikisql --iters 10 --num-layers 16 --batch-size 1 --max-seq-length 2048 --steps-per-report 5 --steps-per-eval 1000 --val-batches 1 --adapter-path adapters_tmp --grad-checkpoint
```

mlx-lm warns that the examples are being truncated. That's the point here, because it makes them all the same length.

| Base | Tokens per example | Checkpointing | Peak memory | Training speed |
|---|---:|---|---:|---:|
| 4-bit (QLoRA) | 1,024 | off | 10.22 GB | 400 tok/s |
| 4-bit (QLoRA) | 1,024 | on | 6.19 GB | 333 tok/s |
| 4-bit (QLoRA) | 2,048 | off | 14.54 GB | 386 tok/s |
| 4-bit (QLoRA) | 2,048 | on | 7.10 GB | 334 tok/s |
| 16-bit (LoRA) | 2,048 | on | 20.16 GB | 324 tok/s |

- If long examples don't fit, try checkpointing before you shorten them. At 2,048 tokens it cut QLoRA's peak from 14.54 to 7.10 GB, about half, and training slowed from 386 to 334 tok/s, about 13%. At 1,024 tokens the cost was 17%.
- It also flattens the growth. Going from 1,024 to 2,048 tokens added 4.3 GB without checkpointing and 0.9 GB with it.
- 16-bit LoRA at 2,048 tokens fits a 32 GB Mac with checkpointing on. Without it, the sums give about 26 GB for a single example: 16.4 GB of weights plus the 9.9 GB that the 4-bit run used on top of its own. That's just inside the 26.8 GB GPU budget, too close to call from sums, and the run wasn't tried.
- These runs used one example per step. A batch of 4 needs far more, so lower `--batch-size` first. `--grad-accumulation-steps` gives you the effect of a bigger batch without the memory.

If your data has separate prompts and answers, look at `--mask-prompt` too. It trains on the answers only, which matters when the prompts are much longer. It doesn't work on plain text data like WikiSQL's, and it wasn't tested here.

### Which one to pick

On a 32 GB Mac with short training examples:

- Up to about 8B, LoRA fits, and its base is full quality.
- At about 14B, LoRA doesn't fit. The 16-bit weights alone are about 28 GB. QLoRA's 4-bit weights are about 8 GB, which leaves plenty of room. That's an estimate, not a measurement.
- If you'll serve the model at 4-bit, plan how the adapter gets there. On the 0.5B WikiSQL model, QLoRA's adapter scored 44 of 100 kept separate on its 4-bit base, and 0 once fused into that base and re-quantized at group 64. Fused into the 16-bit original first, it scored 33. LoRA's adapter went from 50 on its 16-bit base to 24, both when it was fused and quantized at group 64 and when it was kept separate on the 4-bit base. [Chapter 06](../06-conversions/#why-the-base-decides-it) has the scores and the reason.

## Distributed MLX

MLX can split work across several Macs. A program calls `mx.distributed.init()` and uses collective operations such as `all_sum`. `mlx.launch` starts it on every machine from a hostfile, and `mlx.distributed_config` can write that hostfile.

There are several communication backends:

- ring uses plain TCP over Ethernet or Thunderbolt. It has no outside dependencies, so it's always available.
- JACCL uses RDMA over Thunderbolt 5 for much lower latency. It's needed for tensor parallelism. RDMA over Thunderbolt 5 is supported from macOS 26.2, and it has to be enabled on each Mac.
- MPI, and NCCL for CUDA machines.

mlx-lm can run one large model across a cluster, and fine-tune across one. Apple's WWDC26 session "Explore distributed inference and training with MLX" builds a cluster of four M3 Ultras and walks through the hostfile, enabling RDMA and launching jobs.

## Sources

- MLX documentation: https://ml-explore.github.io/mlx/
- MLX distributed guide: https://ml-explore.github.io/mlx/build/html/usage/launching_distributed.html
- Apple, WWDC26 session 233, [Explore distributed inference and training with MLX](https://developer.apple.com/videos/play/wwdc2026/233/).
- Dettmers and others, QLoRA: Efficient Finetuning of Quantized LLMs, 2023. https://arxiv.org/abs/2305.14314

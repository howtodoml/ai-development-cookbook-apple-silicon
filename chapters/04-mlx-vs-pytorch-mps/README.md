# 04 MLX vs PyTorch MPS

This chapter runs one model on one Mac twice: once in PyTorch on the MPS backend, once in MLX. Both read the same weights from the same memory, yet MLX decodes about a third faster. The chapter finds where the extra time goes, and what changes on a bigger model. The last recipe trains one LoRA adapter across both frameworks.

All numbers come from the M5 MacBook Pro described in [Chapter 00](../00-about-this-book/) (base M5, 32 GB, 153 GB/s).

## How each one reaches the GPU

Both frameworks end up in Metal, Apple's GPU interface. They get there in different ways.

PyTorch's MPS backend maps PyTorch's existing operations onto Metal Performance Shaders and Metal kernels. The programming model stays PyTorch's. Tensors belong to a device (`.to("mps")`), and execution is eager, one operation at a time.

An operation with no MPS version either raises an error or, with `PYTORCH_ENABLE_MPS_FALLBACK=1`, runs on the CPU. That fallback is slow and easy to miss: PyTorch warns only once.

MLX was built for Apple Silicon. Arrays live in unified memory, with no device to move them to. Execution is lazy, as [Chapter 03](../03-mlx-and-fine-tuning/) explains. MLX builds the computation and runs it when a value is needed, which lets it use fused kernels and launch fewer GPU jobs.

Neither one uses the Neural Engine. Only Core ML and Core AI reach it.

## How this compares with CUDA

On an NVIDIA machine, PyTorch talks to CUDA, and the GPU has its own memory. Data is copied over PCIe between CPU and GPU memory, and the model has to fit in the GPU's memory.

On a Mac there's one memory pool. The CPU and GPU can read the same memory, so nothing has to cross a bus, and a model can use most of the machine's RAM. Frameworks can still make copies within that pool. Building a PyTorch model on the CPU and then calling `.to("mps")` makes one, which is why [`compare.py`](compare.py) loads the weights straight into GPU memory. The trade-off is bandwidth. An H100 has about 3.35 TB/s. The base M5 has 153 GB/s, and the M5 Ultra in the current Mac Studio about 1.2 TB/s.

CUDA's ecosystem is far larger, with custom kernels, FlashAttention, vLLM, DeepSpeed and multi-GPU training. MLX has `mx.fast.metal_kernel` for custom kernels and its own distributed support, but a much smaller library of ready-made pieces.

The model code and the weights carry across. A Hugging Face model trained in PyTorch on CUDA converts to MLX with one `mlx_lm convert` command. CUDA-specific kernels don't carry across.

## What you need

- The MLX environment from [Chapter 00](../00-about-this-book/), with PyTorch and transformers installed in the same venv. This run used PyTorch 2.15.0, transformers 5.27.1, MLX 0.32.5 and Python 3.14.7.
- `accelerate` in the same venv (1.16.0 here). transformers needs it to load weights straight into GPU memory.
- `peft` in the same venv (0.22.0 here), for the LoRA recipe. If your environment is older than that recipe, add it with `uv pip install --python ~/.venvs/mlx/bin/python peft==0.22.0`.
- About 1 GB of disk for Qwen2.5-0.5B-Instruct. The 8B recipe needs about 21 GB more, and a Mac with 32 GB of memory.

## Recipe: the same model in both frameworks

[`compare.py`](compare.py) runs one framework per process and writes its results to JSON. The setup is the same for both:

- Qwen/Qwen2.5-0.5B-Instruct at bf16.
- The same prompt token IDs, from one Hugging Face tokenizer. The prompt is one short paragraph repeated and cut to length.
- Prompts of 32 and 1,024 tokens.
- Greedy decoding, exactly 256 new tokens, and one `.item()` per step in both, as a real chat loop needs to detokenize and stop.
- One warm-up at 32 tokens, then three runs at each length. The table shows the median.

```
source ~/.venvs/mlx/bin/activate
python compare.py torch
python compare.py mlx
python compare.py compare
```

The PyTorch side creates a `DynamicCache` and passes it as `cache=` on every call. Older code passed `past_key_values=`, which transformers 5.27 marks as deprecated and plans to remove in 5.40.

The results from this run are in [`results_torch.json`](results_torch.json) and [`results_mlx.json`](results_mlx.json).

| | PyTorch MPS | MLX | MLX ÷ PyTorch |
|---|---:|---:|---:|
| Prefill, 32-token prompt | 1,839.2 tok/s | 2,959.8 tok/s | 1.61x |
| Decode, 32-token prompt | 82.5 tok/s | 111.2 tok/s | 1.35x |
| Prefill, 1,024-token prompt | 9,138.8 tok/s | 11,188.7 tok/s | 1.22x |
| Decode, 1,024-token prompt | 80.1 tok/s | 107.7 tok/s | 1.34x |
| Same greedy tokens, 32-token prompt | first 9 of 64 | | |
| Same greedy tokens, 1,024-token prompt | all 64 of 64 | | |
| Driver memory, largest reading after a run | 2.2 GB | | |
| Peak active memory | | 1.75 GB | |
| Load time | 0.76 s | 0.38 s | |

Two earlier runs, with a different paragraph as the prompt, also gave decode ratios of 1.34x to 1.35x. A later run with the current script gave decode speeds within 2% of the table. Another, from newly built environments, was 4% to 6% slower in both frameworks, with ratios of 1.35x and 1.37x. The speeds move from day to day more than the ratio does.

## Decode: same weights, different speed

The model has 494M parameters. At bf16 that's about 0.99 GB of weights, and every decoded token reads all of them. At 153 GB/s that takes about 6.5 ms, so the ceiling is about 155 tok/s. That ceiling is the same for both frameworks.

On the 32-token prompt, PyTorch took 12.1 ms per token, 53% of the ceiling. MLX took 9.0 ms, 72% of the ceiling.

Both read the same weights, but PyTorch took about 3.1 ms longer per token. The likely cause is dispatch. PyTorch is eager, so every operation in all 24 layers is launched separately from Python, through general-purpose transformers code, along with the cache bookkeeping. MLX evaluates lazily, so it can fuse steps such as RMSNorm, RoPE and attention into fewer GPU launches. Different kernels may also read memory at different speeds. This run doesn't break the 3 ms down, so it can't say how much each part costs.

A longer context barely changed decode in either framework: 82.5 to 80.1 tok/s for PyTorch and 111.2 to 107.7 for MLX. For this small model the KV cache is small next to the weights.

## Recipe: the same comparison at 8B

`compare.py` takes any model with `--model`. This recipe runs Qwen3-8B three ways: PyTorch at bf16, MLX at bf16, and MLX at 4-bit, the precision you'd normally pick for it in MLX. The bf16 model is about 16 GB on disk and needs about 17.6 GB of memory to run, so it won't fit on a 16 GB Mac. The 4-bit model is about 4.6 GB.

```
python compare.py torch --model Qwen/Qwen3-8B --out results_8b_torch.json
python compare.py mlx --model Qwen/Qwen3-8B --out results_8b_mlx.json
python compare.py mlx --model mlx-community/Qwen3-8B-4bit --out results_8b_mlx_4bit.json
python compare.py compare results_8b_torch.json results_8b_mlx.json
python compare.py compare results_8b_torch.json results_8b_mlx_4bit.json
```

A long run warms the machine, which can slow whatever comes next. So the three were run in two sessions, in opposite orders. Session 1 ran PyTorch first and session 2 ran it last.

| | Session | PyTorch, bf16 | MLX, bf16 | MLX, 4-bit |
|---|---|---:|---:|---:|
| Decode, 32-token prompt | 1 | 7.6 tok/s | 8.1 tok/s | 27.7 tok/s |
| | 2 | 7.19 tok/s | 8.06 tok/s | 27.54 tok/s |
| Decode, 1,024-token prompt | 1 | 7.3 tok/s | 8.0 tok/s | 25.8 tok/s |
| | 2 | 7.20 tok/s | 7.94 tok/s | 26.51 tok/s |
| Prefill, 1,024-token prompt | 1 | 757.8 tok/s | 730.4 tok/s | 901.0 tok/s |
| | 2 | 750.2 tok/s | 722.7 tok/s | 883.5 tok/s |
| Driver memory, largest reading after a run | 2 | 17.58 GB | | |
| Peak active memory | 2 | | 17.22 GB | 5.58 GB |

The result files in this folder are from session 2. Session 1 saved decode speeds to one decimal place only.

### At the same precision, the decode gap shrinks

At bf16, MLX's lead in decode fell from about a third on the 0.5B model to between 7% and 12% on the 8B model.

The likely reason is the size of the weight read. At bf16 the 8B model has 16.4 GB of weights. Reading them takes at least 107 ms per token at 153 GB/s, so the ceiling is about 9.3 tok/s. In session 2, MLX reached 86% of that and PyTorch 77%. The framework's extra time is now a small part of a long token.

That extra time isn't a fixed cost, though. It was about 3 ms per token on the 0.5B model, and between 8 and 15 ms on this one. Some growth is expected: Qwen3-8B has 36 layers against 24, and two more normalisation steps in each layer. These runs don't break it down any further. PyTorch's short-prompt speed also moved the most between sessions, from 7.6 to 7.19 tok/s, so treat the gap as a range.

### Precision matters more than the framework

MLX at 4-bit decoded 3.5 to 3.8 times faster than PyTorch at bf16. Almost all of that comes from precision. The 4-bit weights are 4.6 GB against 16.4 GB, so each token reads about 3.6 times fewer bytes. [Chapter 02](../02-memory-bandwidth-and-speed/) explains why decode speed follows the bytes.

So if a comparison shows MLX several times faster than PyTorch on a large model, check the precision of each side first. Two cautions about this one: speed says nothing about quality, and a 4-bit model isn't the same model. PyTorch can run quantized models too, and it has `torch.compile`. Neither was tried here.

## Prefill: overhead at short prompts, compute at long ones

At 32 tokens, MLX prefilled 1.61x faster. There's little maths per GPU launch, so overhead probably dominates.

At 1,024 tokens the gap was 1.22x. Prefill is compute-bound there, and both frameworks use the same GPU maths units, so the gap narrows.

On the 8B model at bf16 it closed. PyTorch prefilled the 1,024-token prompt about 4% faster than MLX, in both sessions. MLX's 4-bit copy was only about 1.2 times faster than its own bf16 copy there, though it reads 3.6 times fewer bytes. That's what compute-bound means: fewer bytes don't help much.

The first run at each prompt length was slower than the rest, in both frameworks. How much slower varied between runs. In this run, the first 32-token prefill was 1,188 tok/s in PyTorch and 1,921 in MLX, against medians of 1,839 and 2,960. In an earlier run the first 1,024-token prefill was four to five times slower than the median in both. In this run it was only 10% to 20% slower. The likely cause is one-time preparation of kernels for each new shape, which Metal can cache between processes. [Chapter 03](../03-mlx-and-fine-tuning/#the-first-run-on-a-mac-is-slow) found the same kind of effect.

So warm up at the shapes you'll serve before you measure. Also expect the first real request at a new length to be slow.

## Different tokens, neither one wrong

At the 32-token prompt only the first 9 of 64 greedy tokens matched. At 1,024 tokens all 64 matched.

The two frameworks' bf16 kernels add numbers in different orders, so the logits differ in the last bits. When two tokens are nearly tied, greedy decoding picks differently, and the rest of the output goes its own way from there.

The 1,024-token prompt repeats one paragraph many times. The model is very confident about what comes next, so no near-ties come up.

The 8B model at bf16 did the same: 45 of 64 tokens matched at the short prompt, and all 64 at the long one.

To check a port or a conversion, compare logits within a tolerance. Don't expect the output text to match exactly.

## Two numbers not to compare

Memory is measured differently on each side, so the tables and the result files give the two figures different names.

- PyTorch's is `torch.mps.driver_allocated_memory()`, read after each timed run has returned. The table shows the largest reading. It includes memory the allocator keeps in reserve, and it can miss a short peak inside a run. (`torch.mps.current_allocated_memory()` counts only live tensors, but it's also a reading at one moment.)
- MLX's is `mx.get_peak_memory()`, reset after the model loads. It's a true peak of the memory in use, over the warm-up and every timed run.

So these figures don't show that MLX uses 20% less memory.

Load time isn't like for like either. MLX's 0.38 s includes reading the weights: MLX is lazy, but `mlx_lm.load` evaluates every weight before it returns. PyTorch's 0.76 s is from an earlier version of the script, which built the model on the CPU and then copied it to the GPU. The current one reads the weights straight into GPU memory, and took 1.47 s. It avoids the risk of holding a large model in memory twice.

## Recipe: one LoRA run, two frameworks

This recipe starts a LoRA run in one framework and finishes it in the other. LoRA itself is explained in [Chapter 03](../03-mlx-and-fine-tuning/#lora). The base weights are the easy part, because both frameworks read the same Hugging Face folder. The settings, the optimizer and the adapter files all need translating.

[`portable_lora.py`](portable_lora.py) keeps everything that belongs to neither framework in one place:

- [`lora_settings.json`](lora_settings.json) describes the run once.
- `setup` writes the token batches and the starting adapter, so neither framework's random numbers matter.
- A checkpoint holds the adapter, Adam's state, the step count and the settings. Either framework can load it.

```
python portable_lora.py setup
python portable_lora.py check
python portable_lora.py train torch --load start --until 300 --save torch300
python portable_lora.py train torch --load start --until 150 --save torch150
python portable_lora.py train mlx --load torch150 --until 300 --save torch_then_mlx
python portable_lora.py compare torch300 torch_then_mlx
```

The job is the one from [Chapter 03](../03-mlx-and-fine-tuning/#recipe-2-qlora-on-wikisql): Qwen2.5-0.5B-Instruct on WikiSQL, rank 8, the last 16 layers, 300 steps of 4 examples. The base is the 16-bit model here, and the batches are in a different order, so the losses aren't comparable with that chapter's. Files go in `~/mlx-work/portable` unless you pass `--work`. Each checkpoint is 35 MB.

### What has to be translated

| | PyTorch with PEFT 0.22.0 | MLX with mlx-lm 0.32.2 |
|---|---|---|
| Strength of the update | `lora_alpha`, divided by the rank | `scale`, used as it is |
| Which layers | `layers_to_transform`, a list | `num_layers`, counted from the end |
| Which projections, if you don't say | `q_proj` and `v_proj` for Qwen2 | all seven |
| Adapter tensors | `lora_A.weight` (rank × in), `lora_B.weight` (out × rank) | `lora_a` (in × rank), `lora_b` (rank × out) |
| Adam's averages | `exp_avg`, `exp_avg_sq` | `m`, `v` |
| Adam's step count | one for each tensor | one for the whole optimizer |
| Adam's bias correction | always on | off unless you ask for it |

So mlx-lm's scale of 20 at rank 8 is a `lora_alpha` of 160. Every tensor is transposed on the way across, and Adam's averages are transposed with it. Both libraries draw the starting values of A from the same range and start B at zero.

PyTorch's optimizer state also numbers the tensors by position, not by name. The script stores it by name, so the order doesn't matter.

### Results

The percentage is the distance between two sets of adapter weights, divided by how far training moved the all-PyTorch weights. Zero means identical.

| Run, 16-bit base | Apart from all-PyTorch | Validation loss |
|---|---:|---:|
| All PyTorch | | 1.158 |
| All MLX | 6.9% | 1.156 |
| PyTorch to step 150, then MLX | 3.1% | 1.159 |
| MLX to step 150, then PyTorch | 6.4% | 1.160 |

Run twice, each framework saved exactly the same checkpoint. So the gaps come from the change of framework, but they aren't translation errors. They're rounding. PyTorch with a 16-bit base is 7.8% away from PyTorch with a 32-bit base, about as far as it is from MLX.

With the base at 32-bit (`--dtype float32`), the gaps almost close:

| Run, 32-bit base | Apart from all-PyTorch | Time for 300 steps |
|---|---:|---:|
| All PyTorch | | 122 s |
| All MLX | 0.77% | 72 s |
| All MLX, `MLX_ENABLE_TF32=0` | 0.14% | 120 s |
| PyTorch to step 150, then MLX, `MLX_ENABLE_TF32=0` | 0.04% | |

These times aren't a fair race. The script was written to be easy to compare, and it doesn't use `mx.compile`.

### MLX's 32-bit isn't always 32-bit

The M5's GPU has matrix-multiplication units. On chips that have them, MLX may run 32-bit matrix operations at reduced precision, because it's faster. Its [precision page](https://github.com/ml-explore/mlx/blob/v0.32.5/docs/src/usage/precision.rst) says so. `MLX_ENABLE_TF32=0` in front of the command turns that off:

```
MLX_ENABLE_TF32=0 python portable_lora.py check
```

`check` compares the two base models' logits at 32-bit, before any training. The largest gap was 0.12 by default and 0.00024 with the variable set. The top token was the same at all 328 positions both times.

The default is fine for ordinary training. Set the variable when you're checking a port, or you can spend a day looking for a bug that isn't there.

### Adam isn't the same Adam

Adam's running averages start at zero, so they're too small at first. Bias correction makes up for that. PyTorch always applies it. MLX's `Adam` and `AdamW` have it off by default, and `mlx_lm lora` uses that default.

Without it the early steps are larger, not smaller, because the average in the denominator is further from its true size. For the same gradients, the step is 3.2 times as large at step 1, 6.6 times at step 12, and still twice as large at step 300.

`--mlx-default-adam` shows the effect. After 300 steps the weights had moved 1.9 times as far as in the PyTorch run, and the validation loss was 1.128 against 1.158. That isn't a worse result. The learning rate is low and the run is short, so bigger steps probably helped. But it's a different experiment from the same settings file, with no error to tell you.

To match PyTorch in `mlx_lm lora`, put this in a file such as `adam.yaml` and add `-c adam.yaml` to the command:

```
optimizer_config:
  adam:
    bias_correction: true
```

### What a checkpoint needs

`mlx_lm lora` saves the adapter and nothing else. With `--resume-adapter-file` the weights carry on, but Adam starts again from zero, and so do the step count and the order of the data.

`--drop-optimizer` measures part of that. It repeats the second half with Adam restarted, but keeps the data in its original order. The weights ended about 10% away from the same run with its optimizer state, in both directions. The validation loss hardly changed: 1.158 against 1.159 when MLX finished, and 1.159 against 1.160 when PyTorch did. So for a short run like this one, losing the state costs little. It still means the run can't be repeated exactly, and a new data order would add its own change. A learning rate schedule would also start again, because it depends on the step count.

### Give the adapter to other tools

`export` writes the adapter in either library's own format, and `loss` loads it back with that library's own loader:

```
python portable_lora.py export torch_then_mlx --to mlx
python portable_lora.py export torch_then_mlx --to peft
python portable_lora.py loss mlx torch_then_mlx_mlx
python portable_lora.py loss torch torch_then_mlx_peft
```

The same adapter scored 1.1585 in MLX and 1.1592 in PyTorch. Exported files hold no optimizer state, so keep the checkpoint if you want to train further.

### What doesn't carry across

- **Random seeds.** The same seed gives different numbers in each framework. Save the starting adapter and the batches instead.
- **The loss, if each library uses its own.** mlx-lm counts one padding token after each short example. This script has one rule for both: real tokens only.
- **A 4-bit base.** MLX's 4-bit weights aren't the same numbers as another library's, so an adapter trained on one sits on a slightly different model in the other. If both ends will run the 16-bit base, train on that. If one end will run 4-bit weights, test the adapter there first. In [Chapter 06](../06-conversions/#moving-an-adapter-without-fusing-it), an adapter trained on the 16-bit base went from 50 matches to 24 on MLX's 4-bit base, while one trained on the 4-bit base went from 44 to 42 on the 16-bit one.
- **The position setting, sometimes.** transformers 5 writes `rope_theta` inside `rope_parameters`. mlx-lm 0.32.2's Qwen2 code looks for it at the top level and otherwise uses 1,000,000. A small Qwen2 model with a value of 10,000, saved by transformers 5.27.1, loaded without an error and gave different logits. Run `check` on any model you've saved yourself.

Not tested here: PyTorch on CUDA, QLoRA, DoRA, dropout, weight decay, and learning rate schedules.

## Which one to use

| Use | When |
|---|---|
| MLX | Inference and fine-tuning on Macs, quick experiments on the hardware developers already have, private deployments on Mac hardware |
| PyTorch on CUDA | Large-scale training, anything that relies on the CUDA ecosystem, serving many users at once |
| PyTorch on MPS | Running existing PyTorch code on a Mac without porting it, when the speed it gets is enough |
| Core ML or Core AI | Shipping a model inside an iPhone, iPad or Mac app, or using the Neural Engine |

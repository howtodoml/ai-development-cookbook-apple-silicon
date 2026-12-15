# 04 MLX vs PyTorch MPS

This chapter runs one model on one Mac twice: once in PyTorch on the MPS backend, once in MLX. Both read the same weights from the same memory, yet MLX decodes about a third faster. The chapter finds where the extra time goes, and what changes on a bigger model.

All numbers come from the M5 MacBook Pro described in [Chapter 00](../00-about-this-book/) (base M5, 32 GB, 153 GB/s).

## How each one reaches the GPU

Both frameworks end up in Metal, Apple's GPU interface. They get there in different ways.

PyTorch's MPS backend maps PyTorch's existing operations onto Metal Performance Shaders and Metal kernels. The programming model stays PyTorch's. Tensors belong to a device (`.to("mps")`), and execution is eager, one operation at a time.

An operation with no MPS version either raises an error or, with `PYTORCH_ENABLE_MPS_FALLBACK=1`, runs on the CPU. That fallback is silent and slow.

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

## Decode: the gap is overhead, not bandwidth

The model has 494M parameters. At bf16 that's about 0.99 GB of weights, and every decoded token reads all of them. At 153 GB/s that takes about 6.5 ms, so the ceiling is about 155 tok/s. That ceiling is the same for both frameworks.

On the 32-token prompt, PyTorch took 12.1 ms per token, 53% of the ceiling. MLX took 9.0 ms, 72% of the ceiling.

Both read the same gigabyte. So PyTorch spends about 3.1 ms more per token on something other than reading weights. The likely cause is dispatch. PyTorch is eager, so every operation in all 24 layers is launched separately from Python, through general-purpose transformers code, along with the cache bookkeeping. MLX evaluates lazily, so it can fuse steps such as RMSNorm, RoPE and attention into fewer GPU launches. This run doesn't break the 3 ms down any further.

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

The reason is the size of the weight read. At bf16 the 8B model has 16.4 GB of weights. Reading them takes at least 107 ms per token at 153 GB/s, so the ceiling is about 9.3 tok/s. In session 2, MLX reached 86% of that and PyTorch 77%. The framework's extra time is now a small part of a long token.

That extra time isn't a fixed cost, though. It was about 3 ms per token on the 0.5B model, and between 8 and 15 ms on this one. Some growth is expected: Qwen3-8B has 36 layers against 24, and two more normalisation steps in each layer. These runs don't break it down any further. PyTorch's short-prompt speed also moved the most between sessions, from 7.6 to 7.19 tok/s, so treat the gap as a range.

### Precision matters more than the framework

MLX at 4-bit decoded 3.5 to 3.8 times faster than PyTorch at bf16. Almost all of that comes from precision. The 4-bit weights are 4.6 GB against 16.4 GB, so each token reads about 3.6 times fewer bytes. [Chapter 02](../02-memory-bandwidth-and-speed/) explains why decode speed follows the bytes.

So if a comparison shows MLX several times faster than PyTorch on a large model, check the precision of each side first. Two cautions about this one: speed says nothing about quality, and a 4-bit model isn't the same model. PyTorch can run quantized models too, and it has `torch.compile`. Neither was tried here.

## Prefill: overhead at short prompts, compute at long ones

At 32 tokens, MLX prefilled 1.61x faster. There's little maths per GPU launch, so overhead dominates.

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

Load time isn't like for like either. MLX memory-maps the weights and loads them lazily, so part of its load cost moves into the first forward pass. PyTorch's 0.76 s is also from an earlier version of the script, which built the model on the CPU and then copied it to the GPU. The current one reads the weights straight into GPU memory, and took 1.47 s. It avoids the risk of holding a large model in memory twice.

## Which one to use

| Use | When |
|---|---|
| MLX | Inference and fine-tuning on Macs, quick experiments on the hardware developers already have, private deployments on Mac hardware |
| PyTorch on CUDA | Large-scale training, anything that relies on the CUDA ecosystem, serving many users at once |
| PyTorch on MPS | Running existing PyTorch code on a Mac without porting it, when the speed it gets is enough |
| Core ML or Core AI | Shipping a model inside an iPhone, iPad or Mac app, or using the Neural Engine |

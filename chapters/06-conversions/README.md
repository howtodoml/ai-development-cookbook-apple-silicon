# 06 Conversions: one model, three formats

This chapter takes one small model, Qwen2.5-0.5B-Instruct, and turns it into the three formats people actually ship on a Mac: MLX 4-bit, GGUF for llama.cpp, and Core AI's `.aimodel`. Then it compares size, speed and answers. Last, it does the same with a model fine-tuned in MLX, since that's the route a real project takes.

All numbers come from the M5 MacBook Pro described in [Chapter 00](../00-about-this-book/) (base M5, 32 GB, 153 GB/s, macOS 27.2.1, Xcode 27.2).

## Tools and versions

Each converter gets its own Python environment. They pin different versions of torch and transformers, and mixing them breaks the MLX setup.

| Tool | Where | Versions |
|---|---|---|
| MLX | `~/.venvs/mlx` | mlx 0.32.5, mlx-lm 0.32.2, Python 3.14.7 |
| llama.cpp | Homebrew | llama.cpp 1.1.1 (build 12977), for `llama-quantize` and `llama-bench` |
| GGUF converter | `~/src/llama.cpp` (commit e0c4891), venv `~/.venvs/gguf` | gguf 0.19.0, torch 2.11.0, transformers 4.57.6, Python 3.12 |
| Core AI, by hand | `~/.venvs/coreai` | coreai-torch 0.4.4, coreai-core 1.0.0, coreai-opt 0.5.0, torch 2.13.0, Python 3.12 |
| Core AI, Apple's recipes | `~/src/coreai-models` (commit 505a54a), its own uv venv | coreai-core 1.0.0b3, torch 2.9.0, Python 3.11 |

Activate the matching environment before each recipe, for example `source ~/.venvs/mlx/bin/activate` for the MLX commands. Otherwise `python` may be the system or Homebrew Python, and you'll get `No module named mlx_lm`.

The exact package versions are in the [`requirements`](../../requirements/) folder. [Chapter 00](../00-about-this-book/#set-up-the-environments) shows how to install them. Apple's coreai-models repository manages its own environment.

Two tools come from source. Get them at the commits used here:

```
mkdir -p ~/src
git clone https://github.com/ggml-org/llama.cpp.git ~/src/llama.cpp
git -C ~/src/llama.cpp checkout e0c4891
git clone https://github.com/apple/coreai-models.git ~/src/coreai-models
git -C ~/src/coreai-models checkout 505a54a
```

The first `uv run` in coreai-models builds its environment, which takes about 1 GB. If another environment is active, uv warns that `VIRTUAL_ENV` doesn't match and ignores it. That's fine.

Setup notes:

- The Homebrew llama.cpp has `llama-quantize` but not `convert_hf_to_gguf.py`. The converter comes from the source repo.
- Homebrew keeps llama.cpp's compute library, ggml, in its own package. It can be upgraded while llama.cpp still reports the same version and build, so note both: `brew list --versions llama.cpp ggml`. Going from ggml 1.2.0 to 1.3.0 made little difference here. A Q4_K_M file of this size decoded at 252 tok/s before and about 247 after. With 1.3.0, the Q4_K_M files in this chapter also come out 5,600 bytes bigger than the sizes given here. Only the header grew. The weights are the same, byte for byte.
- A venv made by uv has no pip, so `python -m pip show` fails silently. Use `uv pip show --python <venv>/bin/python` instead.
- uv installed torch 2.15.0 next to coreai-torch at first, and coreai-torch warned it's only validated up to 2.13.0. Pinning `torch==2.13.0` in that venv cleared the warning.
- The coreai-models venv prints "Skipping import of cpp extensions due to incompatible torch version... found 2.9.0". The warning comes from torchao, not from coreai-models. The quantizer in coreai-opt is built on torchao. torchao 0.17.0 loads its compiled extensions only with torch 2.11 or later, and coreai-models pins torch 2.9.0. On a Mac that changes nothing. The macOS torchao wheel is pure Python and has no compiled extensions to load. And nothing in coreai-models, coreai-opt or coreai-torch calls torchao's own operators. You can ignore the warning.

## Recipe 1: MLX 4-bit

```
python -m mlx_lm convert --hf-path Qwen/Qwen2.5-0.5B-Instruct --mlx-path qwen05_mlx_q4 -q
```

It reported 4.502 bits per weight. The weights file is 278,065,747 bytes. That's 4 bits per weight plus a 16-bit scale and a 16-bit bias for each group of 64 weights: 4 + 32/64 = 4.5.

## Recipe 2: GGUF Q4_K_M

This takes two steps: convert to an F16 GGUF, then quantize. The converter reads a folder, not a model name, so the second line downloads the model if needed and finds its folder in the Hugging Face cache:

```
source ~/.venvs/gguf/bin/activate
MODEL=$(python -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen2.5-0.5B-Instruct'))")
python ~/src/llama.cpp/convert_hf_to_gguf.py "$MODEL" --outtype f16 --outfile qwen05_f16.gguf
llama-quantize qwen05_f16.gguf qwen05_q4_k_m.gguf Q4_K_M
```

The Q4_K_M file came out at 397,808,224 bytes. That's 43% bigger than the MLX 4-bit file, and works out to 6.44 bits per weight.

The tensor types explain why:

| Type | Tensors | MiB |
|---|---:|---:|
| Q5_0 | 132 | 165.1 |
| Q8_0 | 13 | 139.3 |
| Q6_K | 12 | 40.9 |
| Q4_K | 12 | 28.1 |
| F32 | 121 | 0.3 |

K-quants work on blocks of 256 values along a row. This model's hidden size is 896, which is 3.5 blocks, so most matrices can't use them and fall back to Q5_0. Only the 24 `ffn_down` matrices, whose rows are 4,864 wide (19 blocks), got real K-quants. The token embedding (151,936 × 896) went to Q8_0 and makes up most of that row's 139 MiB. There's no separate output layer, because this model reuses the embedding.

So "Q4_K_M" is the name of a recipe, not a promise of 4 bits. On small models with odd widths, check the file size before you assume anything.

## Recipe 3: Core AI with Apple's coreai-models

Apple's catalog (`uv run coreai.model.registry --list-models`) lists Qwen2.5-1.5B-Instruct but not the 0.5B. The qwen2 architecture code is there, though, and the export tool takes models without a preset if you say so:

```
cd ~/src/coreai-models
uv run coreai.llm.export Qwen/Qwen2.5-0.5B-Instruct --experimental --compute-precision float16 --compression 4bit --max-context-length 4096 --output-dir <out> --output-name qwen05_coreai_q4
```

Run it with `--dry-run` first to see the resolved settings. The export took about a minute.

The output is a folder with `metadata.json`, the tokenizer and an `.aimodel` bundle. The weights are in `main.mlirb`: 278,288,460 bytes, or 4.51 bits per weight. The macOS `4bit` preset is INT4 weight-only with a block size of 32. Its size is within 0.1% of the MLX file.

To benchmark and run it, use the Swift tools in the same repo. Put any text you like in `prompt.txt`:

```
swift run -c release llm-benchmark --model <out>/qwen05_coreai_q4 -p 512 -g 128 -n 5
swift build -c release --product llm-runner
printf 'The capital of France is' > prompt.txt
.build/release/llm-runner --model <out>/qwen05_coreai_q4 --prompt-file prompt.txt --apply-chat-template false --sampling-strategy greedy --max-tokens 64
```

The first `swift run` builds the package (52 s here), but only the tool you named. That's why `llm-runner` gets its own build step. Once a tool is built, call it directly from `.build/release/`, or every run pays for a rebuild check.

To check which unit a Core AI model actually runs on, see [Chapter 08](../08-neural-engine/).

## Speed

Same machine, a 512-token prompt, 128 generated tokens and 5 trials each. MLX used `mlx_lm benchmark`, llama.cpp used `llama-bench` and Core AI used `llm-benchmark` (its command is in Recipe 3). If you're still in `~/src/coreai-models`, go back to the folder with your converted models first (`cd -`), and activate the MLX environment:

```
python -m mlx_lm benchmark --model qwen05_mlx_q4 -p 512 -g 128 -n 5
llama-bench -m qwen05_q4_k_m.gguf -p 512 -n 128 -r 5
```

For the 16-bit rows, point the same commands at `qwen05_f16.gguf` and at a 16-bit MLX copy of the model.

| Engine and format | Weights on disk | Prefill tok/s | Decode tok/s | ms per token |
|---|---:|---:|---:|---:|
| MLX 4-bit | 278.1 MB | 14,250 | 317.4 | 3.15 |
| Core AI 4bit | 278.3 MB | 12,822 | 255.6 | 3.91 |
| llama.cpp Q4_K_M | 397.8 MB | 10,174 | 249.1 | 4.01 |
| llama.cpp F16 | 994.2 MB | 10,383 | 122.7 | 8.15 |
| MLX bf16 | 988 MB | 10,280 | 117.5 | 8.51 |

Here's what the table shows.

At 16 bits the two engines are level. Both read about 0.99 GB per token, and llama.cpp decodes about 4% faster.

At 4 bits MLX leads llama.cpp by 1.27x, but mostly because its file is smaller. Q4_K_M reads 398 MB per token and MLX reads 278 MB. [Chapter 02](../02-memory-bandwidth-and-speed/) explains why bytes read per token set decode speed.

MLX and Core AI read almost exactly the same bytes, yet Core AI takes about 0.76 ms longer per token. [Chapter 04](../04-mlx-vs-pytorch-mps/#decode-same-weights-different-speed) finds the same kind of gap between MLX and PyTorch. Neither test shows where the time goes.

A few things to keep in mind when you read these numbers:

- Core AI's prefill was noisy, from 10,568 to 14,446 tok/s across trials. Quote the average with its range.
- MLX 4-bit prefills faster than MLX bf16 (14,250 against 10,280 tok/s). That's measured, but the reason hasn't been worked out.
- `llama-bench` times decode from an empty context. `mlx_lm` times it after the 512-token prompt. That handicap falls on MLX.
- Core AI took 2.84 s to prepare the asset and 2.11 s to warm up before its first token.

## Answers on a free-text question

All five got the same 46-token prompt, written out in Qwen's chat format with each tool's own chat template switched off. The question asked why generation speed on a laptop depends on memory bandwidth. Decoding was greedy, up to 64 tokens. llama.cpp's repetition penalty was set to 1.0, because a GGUF file brings its own (see [As GGUF](#as-gguf)).

The two 16-bit answers were identical, word for word: MLX on the original model and llama.cpp on the F16 file. The three 4-bit answers all differed, from the 16-bit one and from each other. None of the five gave the real reason, which is that every token has to read all the weights. Most put it down to how much memory there is. The 16-bit original was as wrong as the 4-bit copies.

So this question was beyond a 0.5B model, and it says nothing about what quantization cost. To judge a conversion, use a task you can score.

## Recipe 4: an MLX fine-tune into Core AI

The model here is the WikiSQL QLoRA from [Chapter 03](../03-mlx-and-fine-tuning/), fused into 16-bit (`fused_fp16`). Its job is to turn a question about a table into SQL, so the right answer is one exact string:

```
SELECT Nationality FROM 1-10015132-16 WHERE Player = 'Terrence Ross'
```

There's no MLX-to-Core AI converter. But the export tool hands its model argument to Hugging Face `from_pretrained`, and MLX's fused folder is a standard Hugging Face Qwen2 layout. So the folder path goes straight in. Run these from `~/src/coreai-models` with full paths, then use `cd -` to come back:

```
uv run coreai.llm.export <path>/fused_fp16 --experimental --compute-precision float16 --compression none --max-context-length 4096 --output-dir <out> --output-name wikisql_coreai_fp16
uv run coreai.llm.export <path>/fused_fp16 --experimental --compute-precision float16 --compression 4bit --max-context-length 4096 --output-dir <out> --output-name wikisql_coreai_q4
```

Both exports printed "No call sites found for externalized submodule" warnings (layer 23's attention, the norm after it, and the final norm), and a notice that the asset has no author or license metadata. Neither changed the answer.

All three runs got the same raw 50-token prompt, with no chat template:

| Model | Answer | Weights on disk | Load | Decode tok/s |
|---|---|---:|---:|---:|
| MLX fused_fp16 | correct SQL, stopped by itself | 988.1 MB | | 121.7 |
| Core AI fp16 | correct SQL, stopped by itself | 988.3 MB | 3.87 s | 105.8 |
| Core AI 4bit | correct SQL, stopped by itself | 278.3 MB | 2.77 s | 342.2 |

The decode figures are single 27-token runs, not benchmarks.

On all 100 WikiSQL test examples (scored in the next section), Core AI fp16 gave the same answer as MLX `fused_fp16` every time, word for word. The 4-bit copy is a different story.

So the route works. Fine-tune in MLX, fuse into 16-bit, then export the folder to Core AI. You don't need any PyTorch code of your own in between.

## Why some 4-bit copies keep the fine-tune

> **Status: answered.** The scores on the WikiSQL test set below replace the single-prompt results. [Why the base decides it](#why-the-base-decides-it) explains them.

On the one Terrence Ross prompt, Core AI's 4-bit copy kept the fine-tune. The 4-bit fuse in MLX from [Chapter 03](../03-mlx-and-fine-tuning/) lost it. Both are about 4.5 bits per weight.

Three more MLX runs on the same 50-token prompt:

| Model | Bits per weight | Answer |
|---|---:|---|
| Fused into the 4-bit base (Chapter 03's `fused`) | 4.50 | the base model's made-up prose |
| `fused_fp16` re-quantized, group size 64 | 4.50 | the same prose |
| `fused_fp16` re-quantized, group size 32 | 5.00 | correct SQL |
| Core AI 4bit, block size 32 | 4.51 | correct SQL |

The trailing-space fix from Chapter 03 wasn't the cause: the old fuse still gives prose with the fixed prompt.

The first guess was that the fine-tuned weights snap back onto the base's 4-bit grid. The base was itself 4-bit, so a small change added to grid values might round straight back. [`snapback.py`](snapback.py) tests this by unpacking every 4-bit code and comparing it with the base's:

```
python snapback.py <fused> <requantized_g64> <requantized_g32>
```

| Compared with the 4-bit base | Codes identical | Tensors identical in full |
|---|---:|---:|
| Chapter 03's 4-bit fuse | 94.14% | 57 of 169 |
| `fused_fp16` re-quantized, group 64 | 86.67% | 0 of 169 |
| `fused_fp16` re-quantized, group 32 | 43.63% | 0 of 169 |

On this evidence the guess looked wrong, or at least too simple. [Why the base decides it](#why-the-base-decides-it) comes back to it with a better measurement.

In Chapter 03's fuse, the 57 identical tensors are the embedding and all seven projections in layers 0 to 7, which had no adapter. The 112 adapted tensors (layers 8 to 23) have only 85% to 89% of their codes unchanged. That's a lot of movement for a model that behaves like the base.

Re-quantizing at group 64 moved about 14% of the codes, even in layers 0 to 7, which the adapter never touched. That's rounding noise from the round trip through 16-bit. So in this run, the codes the fine-tune changed can't be told apart from noise.

Group 32 moves more than half the codes, as you'd expect on a different grid. Codes on different grids can't be compared one for one.

### Scored on the test set

One prompt can't show how much of a fine-tune survived. [`score_wikisql.py`](score_wikisql.py) scores a model on the 100 examples in the `mlx-community/wikisql` test set. It generates greedily from each prompt, up to 64 tokens, and compares the first line of the answer with the reference SQL:

```
python score_wikisql.py --model <model folder or repo> [--adapter-path adapters] --name <label>
```

Core AI models run in Swift, so the script can also write the prompts out for `llm-runner` and score what it printed. Its usage text shows how.

| Model | Bits per weight | Exact match | Stopped by itself |
|---|---:|---:|---:|
| Base model, no fine-tune | 4.50 | 0 | 0 |
| Separate adapter | 4.50 + adapter | 44 | 100 |
| `fused_fp16` | 16 | 44 | 100 |
| Core AI fp16 | 16 | 44 | 100 |
| `fused_q8` | 8.50 | 44 | 100 |
| `fused_fp16` re-quantized, group 32 | 5.00 | 22 | 71 |
| Core AI 4bit, block size 32 | 4.51 | 19 | 81 |
| Fused into the 4-bit base, group 64 | 4.50 | 0 | 0 |
| `fused_fp16` re-quantized, group 64 | 4.50 | 0 | 0 |

Exact match means identical after trimming spaces at the ends. The script also reports a looser match, ignoring case and spacing. It's 3 to 5 higher on the rows that scored, but it also forgives a wrong value such as `'G9'` for `'g9'`, so exact match is the figure to quote. Both compare text, not meaning. Two queries that would return the same rows can still count as different.

Only the first line is compared, so a right line followed by something else would still pass. The script now counts whole answers that match too, and `--out` keeps the complete text. That was added after these runs, which kept only the first line, except for Core AI's. Both of Core AI's copies score the same either way, 44 and 19. So do two MLX models from the next part that were run again to check, `fused16` (49) and `fused16_q4g64` (24). The other rows weren't rerun, but none of their exact matches ran on to the 64-token limit.

Here's what the table shows:

- Fusing into 16-bit costs nothing. `fused_fp16` gave the adapter's answer on all 100 examples. So did Core AI fp16.
- The 8-bit copy scored the same 44, though 9 of its answers differed. It got 2 right that the 16-bit model missed and missed 2 that it got right.
- Group size 64 lost the fine-tune completely, in both 4-bit fuses. At least 96 of each copy's 100 answers were prose, as from the base model, and none matched.
- Group or block size 32 scored about half as many: 22 in MLX and 19 in Core AI, against 44. The single prompt made it look fully kept. The copies that failed to stop ran on with extra `AND` conditions or a repeated `A:` line.
- 44 out of 100 is the fine-tune's own ceiling, not a conversion loss. Its misses are wrong columns or an aggregate the reference doesn't have, such as `MIN Pick` for `Pick`.

What holds now: at 8 or 16 bits the fine-tune survives in full. At about 4.5 to 5 bits, for the fine-tune trained on the 4-bit base, a group or block size of 32 keeps about half of it and a group size of 64 keeps none. Core AI's 4bit copy and MLX's group-64 copy have the same bits per weight, so bit count alone doesn't decide it. The reason is in [Why the base decides it](#why-the-base-decides-it) below.

### Trained on the 16-bit base

Every fine-tune above was trained against the 4-bit base. This one is the same adapter, with Chapter 03's settings, trained against `Qwen/Qwen2.5-0.5B-Instruct` in 16-bit. It's then fused into the 16-bit base, and the fused model is quantized:

```
python -m mlx_lm lora --model Qwen/Qwen2.5-0.5B-Instruct --train --data mlx-community/wikisql --iters 300 --num-layers 16 --batch-size 4 --learning-rate 1e-5 --steps-per-eval 100 --adapter-path adapters16
python -m mlx_lm fuse --model Qwen/Qwen2.5-0.5B-Instruct --adapter-path adapters16 --save-path fused16
python -m mlx_lm convert --hf-path fused16 --mlx-path fused16_q4g64 -q --q-bits 4 --q-group-size 64
```

The 8-bit and group-32 copies change only `--q-bits` or `--q-group-size`. The base is already 16-bit, so the fuse needs no `--dequantize`.

Training had the same 2.933M trainable parameters. Validation loss went from 2.767 at the start to 1.227 at step 100, 1.145 at 200 and 1.112 at 300, against 2.939, 1.300, 1.216 and 1.179 on the 4-bit base. Test loss was 1.486 and perplexity 4.420, against 1.550 and 4.711.

| Model | Bits per weight | Exact match | Stopped by itself | Same answer as the adapter |
|---|---:|---:|---:|---:|
| 16-bit base, no fine-tune | 16 | 0 | 26 | 0 |
| Separate adapter | 16 + adapter | 50 | 100 | 100 |
| `fused16` | 16 | 49 | 100 | 98 |
| `fused16_q8` | 8.50 | 52 | 100 | 91 |
| `fused16_q4g32` | 5.00 | 33 | 99 | 42 |
| `fused16_q4g64` | 4.50 | 24 | 98 | 32 |

- This adapter's ceiling is 50, against 44 for the one trained on the 4-bit base. That's one run of each on 100 examples, so it's a hint, not a measured gap.
- Fusing into 16-bit kept it: 98 of 100 answers were identical, and one fewer matched.
- The 8-bit copy scored 52. It gained 3 matches and lost 1.
- Group 64 scored 24, about half of the adapter's 50. All 100 of its answers were SQL, and 98 stopped by themselves. Its misses were wrong columns, values or aggregates, not prose.
- Group 32 scored 33, about two thirds.

At the same 4.50 bits and the same group size of 64, the fine-tune trained on the 4-bit base went from 44 to 0, and this one went from 50 to 24. So group size isn't the whole story. [Why the base decides it](#why-the-base-decides-it) shows what is.

### A few layers at 6 bits

Not every layer has to use the same number of bits. `--quant-predicate` in `mlx_lm convert` picks a ready-made mix. `mixed_4_6` keeps most weights at 4 bits and gives 6 bits to the `v_proj` and `down_proj` matrices in about half the layers: the first eighth, the last eighth and every third one between. That's close to what llama.cpp does for Q4_K_M.

```
python -m mlx_lm convert --hf-path fused16 --mlx-path fused16_mixed46 -q --quant-predicate mixed_4_6
```

| Copy of `fused16` | Bits per weight | Exact match | Stopped by itself |
|---|---:|---:|---:|
| 4-bit, group 64 | 4.50 | 24 | 98 |
| Mixed 4 and 6 bits, group 64 | 4.72 | 29 | 100 |
| 4-bit, group 32 | 5.00 | 33 | 99 |
| 8-bit, group 64 | 8.50 | 52 | 100 |

The extra bits bought back some of the matches, but not most of them. The three 4-bit copies line up by size, so on this model the mix was no better than a smaller group. With 100 examples, a gap of 4 or 5 is small. If 8-bit fits, it's the safer choice.

### Why the base decides it

The adapter trained on the 4-bit base can be fused into the 16-bit base too. Then that fused model is quantized at group 64:

```
python -m mlx_lm fuse --model Qwen/Qwen2.5-0.5B-Instruct --adapter-path adapters --save-path fused4on16
python -m mlx_lm convert --hf-path fused4on16 --mlx-path fused4on16_q4g64 -q --q-bits 4 --q-group-size 64
```

| Adapter trained on the 4-bit base | Bits per weight | Exact match | Stopped by itself | Same answer as the adapter |
|---|---:|---:|---:|---:|
| Separate adapter, on the 16-bit base | 16 + adapter | 42 | 99 | 100 |
| Fused into the 16-bit base | 16 | 41 | 99 | 92 |
| That fuse re-quantized, group 64 | 4.50 | 33 | 100 | 50 |

- The adapter works on a base it wasn't trained on. It scored 42 there, against 44 on its own base. [The other direction](#moving-an-adapter-without-fusing-it) costs much more.
- At group 64 it now scores 33. Fused into the 4-bit base, it scored 0. Against the separate adapter it gained 3 matches and lost 12, and all 100 answers were SQL.

So the 0 wasn't the adapter's fault. It came from the weights the change was added to.

[`kept.py`](kept.py) shows why. It rebuilds each adapted layer's change from the adapter. It takes that change out of the fused weight to get the base weight underneath. Then it measures how much of the change a quantized copy still carries:

```
python kept.py <adapter folder> <16-bit fused folder> <quantized folder> [<quantized folder> ...]
```

The figures are medians over the 112 adapted tensors, except the last column, which is over all of them together. A step is a group's quantization scale.

| Fused into | Quantized copy | Change, in steps | Base off the grid, in steps | Change kept |
|---|---|---:|---:|---:|
| 4-bit base (`fused_fp16`) | group 64 | 0.111 | 0.112 | 18.5% |
| 4-bit base (`fused_fp16`) | group 32 | 0.128 | 0.240 | 66.8% |
| 16-bit base (`fused16`) | group 64 | 0.111 | 0.303 | 100.1% |
| 16-bit base (`fused16`) | group 32 | 0.128 | 0.305 | 100.0% |
| 16-bit base (`fused4on16`) | group 64 | 0.110 | 0.303 | 100.1% |

"Change kept" projects the quantized copy's difference from the base onto the change. Rounding noise can push it a little over 100%. It's a total over a whole tensor: 100% means the change is all there on average, not that every weight moved by the right amount.

- Both changes are the same size: about a tenth of a step. Training on the 16-bit base didn't make it bigger.
- A weight from the 4-bit base already sits on a 4-bit grid with group size 64. Add a tenth of a step, round to that grid again, and most weights go straight back to their old value. Re-quantizing finds a grid close to the old one but not the same. That's why 14% of the codes moved in the snapback test, and why about a fifth of the change still gets through. So the snapback guess was right. Comparing codes one for one just couldn't show it.
- A weight from the 16-bit base can lie anywhere between grid points. That's what 0.30 steps off means: about what evenly spread values give. A tenth of a step pushes some of those weights over a rounding boundary and leaves the rest alone. Across a whole tensor, the change comes through in full on average.
- Group 32 puts the 4-bit base on a different grid, about halfway to evenly spread. Two thirds of the change gets through, which fits 22 of 44. Core AI's 4-bit copy uses a block size of 32, so it probably gets its 19 for the same reason. `kept.py` can't read that format, so this wasn't measured.
- The 16-bit-base copies still lose matches: 24 against 50 at group 64. That's ordinary rounding noise. `kept.py` also prints it: at group 64 it's about 8 times the change's own squared size. So the change is there on average, under a lot of noise.

So a fine-tune trained against a quantized base shouldn't be quantized again at the same group size. Fuse it into the 16-bit original and quantize that, or keep it as a separate adapter.

### Moving an adapter without fusing it

A separate adapter can also be loaded on a base it wasn't trained on. This test ran both adapters on both bases, in one session on macOS 27.3. Test loss comes from the same 100 examples:

```
python score_wikisql.py --model mlx-community/Qwen2.5-0.5B-Instruct-4bit --adapter-path adapters16 --name adapter16_on_4bit
python -m mlx_lm lora --model mlx-community/Qwen2.5-0.5B-Instruct-4bit --adapter-path adapters16 --data mlx-community/wikisql --test --batch-size 4
```

| Adapter trained on | Run on | Exact match | Stopped by itself | Test loss |
|---|---|---:|---:|---:|
| 4-bit base | 4-bit base | 44 | 100 | 1.550 |
| 4-bit base | 16-bit base | 42 | 99 | 1.546 |
| 16-bit base | 16-bit base | 50 | 100 | 1.486 |
| 16-bit base | 4-bit base | 24 | 94 | 1.615 |

The three combinations scored earlier gave the same 100 answers again.

- Going from 4-bit to 16-bit cost almost nothing. The score fell by 2 and the test loss hardly moved.
- Going from 16-bit to 4-bit cost about half the matches. It gained 3 and lost 29. All 100 answers were still SQL.
- Keeping the adapter separate didn't help there. Fusing it and quantizing at group 64 also scored 24. A separate adapter isn't rounded at all, so rounding the base was enough to lose the matches. This adapter was trained on weights that hadn't been rounded.
- On the 4-bit base, the adapter trained there scored 44 and the other one 24. Training on the rounded weights probably let it make up for some of the rounding.

So train on the base you'll run. If one adapter has to serve both, the one trained on the 4-bit base was the safer choice here. This is one training run of each, on a 0.5B model and 100 examples, so test your own.

### As GGUF

The fine-tune trained on the 16-bit base also goes through Recipe 2. The converter needs one change first. `mlx_lm fuse` saved the tokenizer settings in the transformers 5 layout, with a list under `extra_special_tokens`. The converter's environment has transformers 4.57.6, which expects that list under `additional_special_tokens` and fails on it. A side folder fixes this without touching `fused16`. It links to `fused16`'s files and holds a copy of `tokenizer_config.json` with the key renamed. The first block needs the `gguf` environment:

```
mkdir -p fused16_hf
ln -sf ../fused16/model.safetensors ../fused16/model.safetensors.index.json ../fused16/config.json ../fused16/generation_config.json ../fused16/tokenizer.json ../fused16/chat_template.jinja fused16_hf/
python3 -c "import json; c = json.load(open('fused16/tokenizer_config.json')); c['additional_special_tokens'] = c.pop('extra_special_tokens'); json.dump(c, open('fused16_hf/tokenizer_config.json', 'w'), indent=2)"
python ~/src/llama.cpp/convert_hf_to_gguf.py fused16_hf --outtype f16 --outfile fused16_f16.gguf
llama-quantize fused16_f16.gguf fused16_q4_k_m.gguf Q4_K_M
```

The F16 file holds `fused16`'s weights cast to float16, bit for bit the same as MLX's own float16 cast. The Q4_K_M file is 397,807,584 bytes, or 6.44 bits per weight, with the same fallbacks as in Recipe 2.

`score_wikisql.py` scores a GGUF file through `llama-server`. It sends each prompt unchanged to the server's `/completion` endpoint and decodes greedily. The server keeps its terminal busy, so run the script in a second one, with the `mlx` environment active:

```
llama-server -m fused16_q4_k_m.gguf --port 8091 -np 1 -c 4096
python score_wikisql.py --llama-server http://127.0.0.1:8091 --name gguf16_q4_k_m
```

| Model | Bits per weight | Exact match | Stopped by itself | Same answer as the adapter |
|---|---:|---:|---:|---:|
| GGUF F16 | 16 | 51 | 100 | 92 |
| GGUF Q4_K_M | 6.44 | 48 | 100 | 81 |

- The F16 file gave the same 100 answers as `fused16` cast to float16 in MLX. That cast alone changes 10 answers from the bfloat16 `fused16`, and scores 51 against 49. So llama.cpp added no change of its own at 16 bits.
- Q4_K_M scored 48, against the adapter's 50. It lost 4 of those matches and gained 2 new ones. That's the best of the 4-bit copies here, but it also has the most bits: 6.44, against 5.00 for group 32 and 4.50 for group 64. So it doesn't show that K-quants beat MLX's groups at the same size.

The first run scored 44 at F16 and 42 at Q4_K_M, and 28 of the F16 answers differed from `fused16`. The weights and the prompt tokens matched. Along the same tokens, the two engines' probabilities agreed to within 0.004 on the prompts checked. The difference was in sampling. The converter copies `generation_config.json` into the GGUF file as `general.sampling.*` settings. For this model they are temperature 0.7, top-p 0.8, top-k 20 and a repetition penalty of 1.1. llama.cpp applies them to any setting a request leaves out. That first request set temperature and top-k, but not the penalty, so every token already in the prompt was marked down. The answers copy column names from the prompt, so `SELECT Pick` became `SELECT MIN Pick` and `Format` became `Formats`. The MLX runs don't apply these settings. The script now sends `repeat_penalty` as 1.0. On the command line, `--repeat-penalty 1.0` does the same.

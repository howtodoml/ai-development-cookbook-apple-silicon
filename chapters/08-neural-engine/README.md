# 08 The Neural Engine

The Neural Engine is the Mac's power-efficient inference accelerator. It suits fixed-shape work: vision, speech, embeddings and small always-on models. MLX doesn't use it. Only Core ML and Core AI can send work to it, and neither one promises to. You state a preference, and the framework decides.

This chapter exports one embedding model, bge-base-en-v1.5, to both Core AI and Core ML. It asks each one to prefer the Neural Engine, then checks what happened in three ways: the framework's own placement plan, speed, and power drawn by each unit.

All numbers come from the M5 MacBook Pro described in [Chapter 00](../00-about-this-book/) (base M5, 32 GB, macOS 27.2.1).

## What you need

| Tool | Where | Versions |
|---|---|---|
| Core AI | `~/.venvs/coreai` | coreai-core 1.0.0, coreai-torch 0.4.4, torch 2.13.0, transformers 5.27.1, numpy 2.5.5, Python 3.12 |
| Core ML | `~/.venvs/coreml`, made by uv | coremltools 9.0, torch 2.7.0, Python 3.12 |

coremltools 9.0 is tested up to torch 2.7.0, so it gets its own environment:

```
uv venv ~/.venvs/coreml --python 3.12
uv pip install --python ~/.venvs/coreml/bin/python coremltools==9.0 torch==2.7.0 transformers
```

The model is [BAAI/bge-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5): a BERT-base encoder with 12 layers and a hidden size of 768. Its embedding is the first token's hidden state, L2-normalised. The scripts download it on first use.

Power readings need `sudo powermetrics`, run in a second terminal.

The scripts in this folder:

| Script | What it does |
|---|---|
| `export_embedder.py` | Exports the model to a Core AI `.aimodel` and prints Core AI's placement plan for each preference |
| `run_embedder.py` | Times the Core AI model under one preference and prints the timed window |
| `plan_control.py` | Plans two tiny models under each preference, as a control |
| `coreml_embedder.py` | Converts the same model to Core ML, prints Core ML's placement plan, and times it |
| `power_windows.py` | Averages a powermetrics log over the timed windows |
| `swift-runner/` | A Swift package that times the Core AI model from Swift, like `run_embedder.py` |

## Recipe 1: export to Core AI

```
source ~/.venvs/coreai/bin/activate
python export_embedder.py --out ~/ne
```

By default, the export fixes the shape at one sentence of 128 tokens. Recipe 6 tries other shapes. A fixed shape is what the Neural Engine handles best. The asset is float16 and 217.3 MB. The export took 1.2 s.

The script also saves the tokenized test sentences and a float32 PyTorch reference embedding for each one. The other scripts check their output against that reference.

### Set USE_OS_COREAI=1

The pip package is named `coreai-core`. At import, its runtime looks for a package named `apple-coreai`, doesn't find one, and treats the install as a development build. A development build uses the runtime bundled in the wheel, and that runtime doesn't support compute-unit preferences. `SpecializationOptions.is_supported()` returns `False`.

Setting `USE_OS_COREAI=1` before `coreai` is imported switches it to the macOS Core AI framework. The import then prints "Dev installation detected but USE_OS_COREAI environment variable is set. Using OS Core AI Framework." The scripts set the variable themselves.

### Keep booleans out of the graph

The first export used the Hugging Face model as it comes. Hugging Face builds a boolean attention mask inside BERT. One of Core AI's plans (Recipe 2) logged a Neural Engine rejection for it: `'anec.reshape' op result #0 must be 4D/5D memref of 16-bit float ... but got 'memref<1x1x1x1x128xi1>'`. The `i1` is a 1-bit boolean, and the Neural Engine doesn't take it.

So the exported model takes the mask as a float16 additive mask of shape [1, 1, 1, 128]: 0 keeps a token and −10000 drops it. It calls BERT's embedding and encoder layers directly, so no boolean is ever built. In float32 this path matched the stock model exactly, with a largest difference of 0. The rejection disappeared from the plans. As Recipe 2 shows, that alone didn't move anything onto the Neural Engine.

## Recipe 2: read Core AI's placement plan

coreai-torch 0.4.4 has `ComputePlan` in `coreai_torch.debugging.compute_plan`. It loads a program under a set of specialization options and reports the device planned for each operation. It also records why the Neural Engine declined an operation. `export_embedder.py` prints one plan per preference:

| Preference | Operations planned on | Neural Engine |
|---|---|---:|
| default | GPU 105 | 0 |
| cpu | CPU 65 | 0 |
| gpu | GPU 105 | 0 |
| neural_engine | GPU 105 | 0 |

The CPU preference changed the plan. The Neural Engine preference didn't: its plan matched the GPU plan exactly, and it logged no reason. `allowed_compute_unit_kinds` listed all three units every time, in no fixed order.

### A control

The Neural Engine is usually given 4D tensors in a [batch, channels, 1, sequence] layout. BERT's activations are 3D, [1, 128, 768]. That raised a question: was the layout the reason, or does the preference never reach the Neural Engine at all?

`plan_control.py` answers it with two tiny float16 models. Each has six 768-to-768 layers with ReLU. `conv4d` uses 1x1 convolutions on [1, 768, 1, 128]. `linear3d` uses `nn.Linear` on [1, 128, 768].

| Model | default | cpu | gpu | neural_engine |
|---|---|---|---|---|
| conv4d | GPU 9 | CPU 18 | GPU 9 | GPU 19 |
| linear3d | GPU 7 | CPU 6 | GPU 7 | GPU 7 |

Neither model was planned onto the Neural Engine. For conv4d, the Neural Engine preference did produce a different plan, with 19 GPU entries against 9. It still named no Neural Engine operation. The layout wasn't the reason.

## Recipe 3: the same model through Core ML

```
source ~/.venvs/coreml/bin/activate
python coreml_embedder.py --out ~/ne --convert
```

It uses the same tokens, the same float mask and the same float32 reference as the Core AI recipes. The model is traced and converted to an fp16 ML program for macOS 15 and later. The package is 217.3 MB.

One change was needed. In the transformers version installed alongside torch 2.7.0, BERT's embedding layer calls `int()` on a tensor, and the converter fails with "only 0-dimensional arrays can be converted to Python scalars". The script writes the embedding step out instead: word embedding, plus position embedding for positions 0 to 127, plus the first token-type embedding, then LayerNorm. That's what BERT's embedding layer computes. It differs from the reference by at most 1.86e-07.

Core ML has its own placement plan, `MLComputePlan` in coremltools. It reports the preferred device and an estimated cost for each operation:

| Compute units | Operations planned on | Share of estimated cost |
|---|---|---|
| `ALL` | Neural Engine 297, CPU 7 | Neural Engine 81.1%, CPU 18.9% |
| `CPU_ONLY` | CPU 304 | CPU 100% |
| `CPU_AND_GPU` | GPU 304 | GPU 100% |
| `CPU_AND_NE` | Neural Engine 297, CPU 7 | Neural Engine 81.1%, CPU 18.9% |

Core ML plans the same 3D model onto the Neural Engine. It does that for `CPU_AND_NE`, and also for `ALL`, which leaves the choice to Core ML.

## Recipe 4: measure speed and power

Start powermetrics in a second terminal and leave it running:

```
sudo powermetrics --samplers cpu_power,gpu_power,ane_power -i 500 | tee power.txt
```

Then run each setting for 30 seconds with 10 seconds of idle in between:

```
for U in ALL CPU_ONLY CPU_AND_GPU CPU_AND_NE; do ~/.venvs/coreml/bin/python coreml_embedder.py --out ~/ne --units "$U" | tee -a runs.txt; sleep 10; done
for P in gpu neural_engine; do ~/.venvs/coreai/bin/python run_embedder.py --out ~/ne --prefer "$P" | tee -a runs.txt; sleep 10; done
```

Stop powermetrics with Ctrl-C, then line the two logs up:

```
python power_windows.py runs.txt power.txt
```

Each run prints the clock time at the start and end of its timed window. `power_windows.py` averages the 500 ms samples inside each window, skipping its first and last second. Each window held 57 or 58 samples.

## Results on the M5

Session 2, all six settings in one powermetrics log. One sentence of 128 tokens per call, batch 1.

| Framework and setting | Median latency | Embeddings/s | CPU mW | GPU mW | ANE mW | GPU active | Energy per embedding | Cosine vs fp32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Core ML `ALL` | 2.892 ms | 344.7 | 357 | 35 | 6,245 | 5.3% | 19.3 mJ | 0.99999 |
| Core ML `CPU_AND_NE` | 2.892 ms | 344.7 | 382 | 42 | 6,280 | 5.5% | 19.4 mJ | 0.99999 |
| Core ML `CPU_AND_GPU` | 3.930 ms | 253.1 | 2,839 | 11,583 | 0 | 100% | 57.0 mJ | 1.0 |
| Core ML `CPU_ONLY` | 8.215 ms | 121.5 | 13,638 | 34 | 0 | 4.5% | 112.5 mJ | 0.99993 |
| Core AI, prefer gpu | 3.726 ms | 267.0 | 2,907 | 12,151 | 0 | 100% | 56.4 mJ | 1.0 |
| Core AI, prefer neural_engine | 3.696 ms | 269.1 | 2,606 | 12,396 | 0 | 100% | 55.7 mJ | 1.0 |

Energy per embedding is CPU, GPU and ANE power added together, divided by the rate. It includes whatever else the machine was doing. Before the first run, the idle median for CPU and GPU together was 134 mW.

Session 1 ran Core AI alone, under all four preferences. It agreed with session 2: about 3.7 ms on the GPU for default, gpu and neural_engine; 8.3 ms on the CPU for cpu; and 0 mW of ANE power in all 446 samples of that log.

## Recipe 5: the same preference from Swift

The Python runtime might have been the problem, so `swift-runner/` asks for the Neural Engine through the Swift API that an app would use:

```swift
let options = SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
let model = try await AIModel(contentsOf: assetURL, options: options)
let main = try model.loadFunction(named: "main")
```

It reads the same `.aimodel` and the same saved inputs, and prints its timed window in the same format. Build it once, then run it:

```
cd swift-runner
swift build -c release
.build/release/RunEmbedder ~/ne neural_engine 30
```

Session 3 ran it under the GPU and Neural Engine preferences, with Core ML `CPU_AND_NE` as a control, in one powermetrics log:

| Framework and setting | Median latency | Embeddings/s | CPU mW | GPU mW | ANE mW | GPU active | Energy per embedding |
|---|---:|---:|---:|---:|---:|---:|---:|
| Core AI from Swift, prefer gpu | 3.686 ms | 270.1 | 2,999 | 11,423 | 0 | 99.2% | 53.4 mJ |
| Core AI from Swift, prefer neural_engine | 3.631 ms | 274.0 | 2,680 | 12,437 | 0 | 100% | 55.2 mJ |
| Core ML `CPU_AND_NE` | 2.892 ms | 344.8 | 397 | 48 | 6,284 | 6.5% | 19.5 mJ |

From Swift, the result is the same as from Python. The Neural Engine preference ran on the GPU, with 0 mW of ANE power. Core ML put the same model on the Neural Engine again, at the same 2.892 ms as in session 2. Cosine against the float32 reference was 1.00000 in both Swift runs.

## Recipe 6: longer sequences and bigger batches

Every recipe so far used one shape, [1, 128]. The scripts take `--seq` and `--batch`, so the same steps work at other shapes. Give each shape its own folder, because the saved inputs and reference depend on the sequence length:

```
source ~/.venvs/coreai/bin/activate
python export_embedder.py --out ~/ne_b1_s512 --seq 512
python export_embedder.py --out ~/ne_b8_s128 --batch 8
```

Then run `coreml_embedder.py --convert` on the same folder with the same options, from the Core ML environment. `run_embedder.py` and `coreml_embedder.py --units` take the same options too.

A batch is filled by cycling through the four test sentences, so a batch of 8 holds each one twice. Every row is checked against its own float32 reference. The timed window is labelled with the shape, such as `gpu_b8_s128`, so one powermetrics log can hold every shape. The Swift runner stays at [1, 128].

### The plans

Core AI's plans didn't change. At every shape, the Neural Engine preference gave the same plan as the GPU preference, with nothing on the Neural Engine. The CPU preference was still honoured.

Core ML planned 297 operations on the Neural Engine and 7 on the CPU at every shape, under both `CPU_AND_NE` and `ALL`. The Neural Engine's share of the estimated cost grew with the shape:

| Shape | Neural Engine share of estimated cost |
|---|---:|
| [1, 128] | 81.1% |
| [1, 160] | 84.5% |
| [1, 192] | 86.8% |
| [1, 224] | 88.6% |
| [1, 256] | 90.0% |
| [1, 512] | 92.1% |
| [2, 128] | 89.6% |
| [4, 128] | 90.1% |
| [8, 128] | 94.8% |
| [16, 128] | 97.3% |

### Speed and power

Session 4 ran all five shapes in one powermetrics log, with four settings each. `CPU_ONLY` and `ALL` were left out; `ALL` planned the same as `CPU_AND_NE` at every shape. Total power is CPU, GPU and ANE added together.

| Shape | Setting | Median per call | Embeddings/s | ANE mW | Total power | Energy per embedding |
|---|---|---:|---:|---:|---:|---:|
| [1, 128] | Core ML `CPU_AND_NE` | 2.892 ms | 344.6 | 6,248 | 6.6 W | 19.3 mJ |
| [1, 128] | Core ML `CPU_AND_GPU` | 3.938 ms | 252.6 | 0 | 14.3 W | 56.5 mJ |
| [1, 128] | Core AI, prefer gpu | 3.743 ms | 265.7 | 0 | 15.1 W | 56.8 mJ |
| [1, 128] | Core AI, prefer neural_engine | 3.725 ms | 267.1 | 0 | 14.9 W | 55.9 mJ |
| [1, 256] | Core ML `CPU_AND_NE` | 5.442 ms | 183.4 | 6,938 | 7.3 W | 39.6 mJ |
| [1, 256] | Core ML `CPU_AND_GPU` | 4.621 ms | 215.1 | 0 | 21.9 W | 102.0 mJ |
| [1, 256] | Core AI, prefer gpu | 4.547 ms | 217.8 | 0 | 23.0 W | 105.4 mJ |
| [1, 256] | Core AI, prefer neural_engine | 4.543 ms | 219.1 | 0 | 23.1 W | 105.5 mJ |
| [1, 512] | Core ML `CPU_AND_NE` | 17.243 ms | 58.0 | 5,122 | 5.5 W | 94.6 mJ |
| [1, 512] | Core ML `CPU_AND_GPU` | 8.138 ms | 122.1 | 0 | 25.6 W | 209.5 mJ |
| [1, 512] | Core AI, prefer gpu | 8.148 ms | 122.8 | 0 | 25.4 W | 206.7 mJ |
| [1, 512] | Core AI, prefer neural_engine | 8.087 ms | 123.7 | 0 | 25.3 W | 204.2 mJ |
| [4, 128] | Core ML `CPU_AND_NE` | 10.470 ms | 381.7 | 7,036 | 7.7 W | 20.2 mJ |
| [4, 128] | Core ML `CPU_AND_GPU` | 7.691 ms | 515.8 | 0 | 25.2 W | 48.8 mJ |
| [4, 128] | Core AI, prefer gpu | 7.794 ms | 514.1 | 0 | 24.5 W | 47.6 mJ |
| [4, 128] | Core AI, prefer neural_engine | 7.703 ms | 519.8 | 0 | 24.6 W | 47.4 mJ |
| [8, 128] | Core ML `CPU_AND_NE` | 20.688 ms | 386.4 | 7,155 | 7.4 W | 19.2 mJ |
| [8, 128] | Core ML `CPU_AND_GPU` | 14.478 ms | 549.7 | 0 | 25.2 W | 45.8 mJ |
| [8, 128] | Core AI, prefer gpu | 14.895 ms | 538.2 | 0 | 24.2 W | 45.0 mJ |
| [8, 128] | Core AI, prefer neural_engine | 14.797 ms | 541.7 | 0 | 24.6 W | 45.4 mJ |

Cosine against the float32 reference was 0.99999 or better in every run. The idle median for CPU and GPU together, over the 15 seconds before the first run, was 107 mW.

The [1, 128] rows repeat session 2: 2.892 ms and 19.3 mJ on the Neural Engine again.

Longer sequences slowed the Neural Engine more than the GPU. From 128 to 512 tokens, the Neural Engine's time per call grew 6.0x and Core ML's GPU time grew 2.1x. At 256 tokens the GPU was already faster. At 512 it was 2.1x faster.

Batching helped the GPU much more than the Neural Engine. At a batch of 8, the Neural Engine gave 12% more embeddings per second than at batch 1. Core ML on the GPU gave 2.2x more, and 1.42x the Neural Engine's rate.

The Neural Engine stayed the most efficient at every shape. It drew 5.5 to 7.7 W while the GPU paths drew 14 to 26 W. Its energy per embedding was 2.2x to 2.9x lower than Core ML on the GPU.

Core AI's Neural Engine preference still wasn't honoured. ANE power was 0 mW in every Core AI window, at every shape.

The test sentences are short, so at 512 tokens most of each row is padding. [Real text at 512 tokens](#real-text-at-512-tokens), below, fills every position.

### Where the GPU overtakes

Session 5 looked for the crossover. It timed nine shapes in one powermetrics log, with Core ML only, under `CPU_AND_NE` and `CPU_AND_GPU`. Core AI ran on the GPU at every shape in session 4, so it was left out. Its plans for the five new shapes again put nothing on the Neural Engine.

| Shape | Setting | Median per call | Embeddings/s | ANE mW | Total power | Energy per embedding |
|---|---|---:|---:|---:|---:|---:|
| [1, 128] | Core ML `CPU_AND_NE` | 2.891 ms | 345.2 | 6,278 | 6.7 W | 19.5 mJ |
| [1, 128] | Core ML `CPU_AND_GPU` | 3.953 ms | 251.7 | 0 | 14.4 W | 57.2 mJ |
| [1, 160] | Core ML `CPU_AND_NE` | 3.320 ms | 299.8 | 7,220 | 7.7 W | 25.6 mJ |
| [1, 160] | Core ML `CPU_AND_GPU` | 4.542 ms | 216.0 | 0 | 20.3 W | 94.0 mJ |
| [1, 192] | Core ML `CPU_AND_NE` | 3.592 ms | 277.7 | 7,793 | 8.2 W | 29.5 mJ |
| [1, 192] | Core ML `CPU_AND_GPU` | 4.487 ms | 221.2 | 0 | 21.2 W | 96.0 mJ |
| [1, 224] | Core ML `CPU_AND_NE` | 4.133 ms | 241.4 | 7,875 | 8.3 W | 34.3 mJ |
| [1, 224] | Core ML `CPU_AND_GPU` | 4.675 ms | 214.0 | 0 | 21.4 W | 99.8 mJ |
| [1, 256] | Core ML `CPU_AND_NE` | 5.446 ms | 183.3 | 6,944 | 7.4 W | 40.2 mJ |
| [1, 256] | Core ML `CPU_AND_GPU` | 4.626 ms | 215.0 | 0 | 22.2 W | 103.3 mJ |
| [2, 128] | Core ML `CPU_AND_NE` | 4.328 ms | 462.1 | 8,258 | 9.4 W | 20.3 mJ |
| [2, 128] | Core ML `CPU_AND_GPU` | 4.578 ms | 434.0 | 2 | 22.0 W | 50.7 mJ |
| [4, 128] | Core ML `CPU_AND_NE` | 10.481 ms | 381.3 | 7,031 | 7.3 W | 19.2 mJ |
| [4, 128] | Core ML `CPU_AND_GPU` | 7.681 ms | 517.2 | 0 | 24.9 W | 48.1 mJ |
| [8, 128] | Core ML `CPU_AND_NE` | 20.695 ms | 386.2 | 7,156 | 7.4 W | 19.2 mJ |
| [8, 128] | Core ML `CPU_AND_GPU` | 14.475 ms | 549.8 | 0 | 25.2 W | 45.8 mJ |
| [16, 128] | Core ML `CPU_AND_NE` | 41.501 ms | 385.2 | 7,189 | 7.4 W | 19.3 mJ |
| [16, 128] | Core ML `CPU_AND_GPU` | 27.864 ms | 569.7 | 0 | 25.2 W | 44.2 mJ |

The four shapes that session 4 also ran came out within 0.2% of it. The idle median for CPU and GPU together, over the 15 seconds before the first run, was 95 mW.

By length, the crossover sits between 224 and 256 tokens. Up to 224 tokens, the Neural Engine was faster than the GPU. From 224 to 256 its time per call jumped 32%, while the GPU's barely moved. At 256 the GPU was ahead.

By batch, it sits between 2 and 4. A batch of 2 gave the Neural Engine its best rate of any shape: 462.1 embeddings per second, 34% more than batch 1 and still ahead of the GPU. At a batch of 4 its rate fell to 381.3, and it stayed near 385 at 8 and 16. The GPU's rate kept rising, to 569.7 at 16.

The Neural Engine used 2.3x to 3.7x less energy per embedding than the GPU at every shape in this session.

### Real text at 512 tokens

The test sentences fill only a few of the 512 positions. With `--long`, `export_embedder.py` fills every position with real text. Each of the four rows is the prose of one chapter of this book (01, 02, 03 and 05), with headings, lists, tables and code removed, cut at 512 tokens:

```
python export_embedder.py --out ~/ne_b1_s512_long --seq 512 --long
```

Session 6 timed the padded folder and the long one at [1, 512], under the same four settings as session 4. All four long rows held 512 real tokens. The plans matched the padded ones: 297 operations on the Neural Engine and 7 on the CPU under Core ML `CPU_AND_NE`, and nothing on the Neural Engine under either Core AI preference. Power wasn't logged, so this session has no energy figures.

| Setting | Padded, per call | Real text, per call | Change |
|---|---:|---:|---:|
| Core ML `CPU_AND_NE` | 17.235 ms | 17.236 ms | 0.0% |
| Core ML `CPU_AND_GPU` | 8.083 ms | 8.271 ms | +2.3% |
| Core AI, prefer gpu | 8.061 ms | 7.966 ms | -1.2% |
| Core AI, prefer neural_engine | 7.874 ms | 7.876 ms | 0.0% |

Real text didn't change the Neural Engine's time. The GPU paths moved by 2.3% or less, in both directions. Each row was checked against a float32 reference of the same text. Cosine was 0.99999 or better in every run, and 1.00000 in all four real-text runs.

## What the numbers show

When Core ML used the Neural Engine, the embedding was 1.29x faster than Core AI on the GPU. It drew 6.6 W against 15.1 W, and it used 2.9x less energy per embedding. The answer didn't change: cosine against the float32 reference was 0.99999.

The Neural Engine is not a slow, low-power option here. For this model at this shape, it was the fastest unit as well as the most efficient. The GPU paths sat at 100% busy. The Neural Engine left the GPU almost idle.

That holds beyond one sentence of 128 tokens, but not far. The GPU was faster from 256 tokens at batch 1, and from a batch of 4 at 128 tokens (Recipe 6). The Neural Engine was still the most efficient at every shape tried.

Core AI's Neural Engine preference wasn't honoured. With coreai-core 1.0.0 on macOS 27.2.1, the plan put nothing on the Neural Engine, and powermetrics read 0 mW of ANE power in every Core AI window. The model ran on the GPU exactly as it did with the GPU preferred. The CPU preference was honoured. Its profiler events name BNNS kernels, one of them `arithmetic_vadd_fp16_sme2_1`, which points to the M5's SME2 matrix unit.

Core ML and Core AI were given the same model, at the same shape and precision. So the difference is in Core AI's handling of the preference, not in the model or the machine. It held from both Python and Swift. This was measured on one model and one control.

## Which one to use today

For an embedding model, or other fixed-shape work you want on the Neural Engine, use Core ML. `CPU_AND_NE` and `ALL` gave the same placement and the same speed here.

Pick the unit by what matters more. Up to 224 tokens one at a time, or 128 tokens two at a time, the Neural Engine was both faster and more efficient. For longer inputs or batches of 4 or more, the GPU gave more embeddings per second, and the Neural Engine used less than half the energy for each one. A batch of 2 gave the Neural Engine its best rate.

If you use Core AI, don't assume a preference was honoured. Read `ComputePlan` for each preference you care about. Then confirm with powermetrics: ANE power above zero during the run is the only direct evidence. Check again after each macOS or coreai-core update.

A few things to keep in mind when you read these numbers:

- Core ML took 1.03 to 1.10 s to load for the Neural Engine and 0.22 to 0.24 s otherwise. That's the one-time compile for the Neural Engine.
- Core ML's first GPU call took 591 ms, against 7 to 27 ms for the other Core ML settings. That's shader compilation.
- Core AI's load took 0.3 s in session 1 and under 0.01 s in session 2. It reused the specialization it had already built.
- Core AI's profiler shows kernel names for the CPU path only. On the GPU and Neural Engine preferences it reports only two kinds of generic event, so it can't tell you where a function ran.

## Still to do

- Why the Neural Engine's rate drops between a batch of 2 and a batch of 4, and its time per call jumps between 224 and 256 tokens.
- Run the same recipes on the M1 Pro.

## Sources

- Apple Machine Learning Research, [Deploying Transformers on the Apple Neural Engine](https://machinelearning.apple.com/research/neural-engine-transformers).
- BAAI, [bge-base-en-v1.5 model card](https://huggingface.co/BAAI/bge-base-en-v1.5).
- coreai-core 1.0.0, `coreai/runtime/__init__.py` and `coreai/runtime/_specialization_options.py`.
- coreai-torch 0.4.4, `coreai_torch/debugging/compute_plan.py`.
- coremltools 9.0, `coremltools/models/compute_plan.py` and `coremltools/_deps/__init__.py`.

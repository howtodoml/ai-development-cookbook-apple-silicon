# 08 The Neural Engine

The Neural Engine is the Mac's power-efficient inference accelerator. It suits fixed-shape work: vision, speech, embeddings and small always-on models. MLX doesn't use it. Only Core ML and Core AI can send work to it, and neither one promises to. You state a preference, and the framework decides.

This chapter exports one embedding model, bge-base-en-v1.5, to both Core AI and Core ML. It asks each one to prefer the Neural Engine, then checks what happened in three ways: the framework's own placement plan, speed, and power drawn by each unit.

All numbers come from the M5 MacBook Pro described in [Chapter 00](../00-about-this-book/) (base M5, 32 GB). Sessions 1 to 7 ran on macOS 27.2.1, and sessions 8 to 10 on macOS 27.3.

The version matters. On 27.2.1, Core AI ran on the GPU even when asked to prefer the Neural Engine. On 27.3 it uses the Neural Engine. Recipes 1 to 6 show the 27.2.1 results, and [a later section](#macos-273-core-ai-reaches-the-neural-engine) shows what changed.

## What you need

| Tool | Where | Versions |
|---|---|---|
| Core AI | `~/.venvs/coreai` | coreai-core 1.0.0, coreai-torch 0.4.4, torch 2.13.0, transformers 5.27.1, numpy 2.5.5, Python 3.12 |
| Core ML | `~/.venvs/coreml`, made by uv | coremltools 9.0, torch 2.7.0, Python 3.12 |

coremltools 9.0 is tested up to torch 2.7.0, so it gets its own environment. [Chapter 00](../00-about-this-book/#set-up-the-environments) installs the exact set of packages used here. If you did that, skip this. To install only the main packages instead:

```
uv venv ~/.venvs/coreml --python 3.12
uv pip install --python ~/.venvs/coreml/bin/python coremltools==9.0 torch==2.7.0 transformers
```

The model is [BAAI/bge-base-en-v1.5](https://huggingface.co/BAAI/bge-base-en-v1.5): a BERT-base encoder with 12 layers and a hidden size of 768. Its embedding is the first token's hidden state, L2-normalised. The scripts download it on first use.

Power readings need `sudo powermetrics`, run in a second terminal. Recipe 5 needs Xcode 27 to build a small Swift program.

The scripts in this folder:

| Script | What it does |
|---|---|
| `export_embedder.py` | Exports the model to a Core AI `.aimodel` and prints Core AI's placement plan for each preference |
| `run_embedder.py` | Times the Core AI model under one preference and prints the timed window |
| `plan_control.py` | Plans two tiny models under each preference, as a control |
| `coreml_embedder.py` | Converts the same model to Core ML, prints Core ML's placement plan, and times it |
| `power_windows.py` | Averages a powermetrics log over the timed windows |
| `ne_probe.py` | Times three probes built from the model's own layers (the full layer, its linear layers only, its attention core only) at many shapes |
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

coreai-torch 0.4.4 has `ComputePlan` in `coreai_torch.debugging.compute_plan`. It loads a program under a set of specialization options and reports the device planned for each operation. It also records why the Neural Engine declined an operation. `export_embedder.py` prints one plan per preference. These are from macOS 27.2.1:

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

The 7 operations left on the CPU are all in the first step, where each token ID picks its row from the embedding matrix. Six of them only prepare the IDs. The seventh is the lookup itself, and it carries nearly all of the CPU's 18.9% share of the estimated cost. The 12 encoder layers were planned entirely on the Neural Engine. Apple's guide to transformers on the Neural Engine recommends a 4D layout with 1x1 convolutions in place of linear layers. That might make the layers faster. It wasn't tried here, and it wouldn't change the lookup.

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
swift build -c release --package-path swift-runner
swift-runner/.build/release/RunEmbedder ~/ne neural_engine 30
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

On macOS 27.2.1, Core AI's plans didn't change with the shape. At every one, the Neural Engine preference gave the same plan as the GPU preference, with nothing on the Neural Engine. The CPU preference was still honoured.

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

Core AI's Neural Engine preference still wasn't honoured on macOS 27.2.1. ANE power was 0 mW in every Core AI window, at every shape.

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

The four shapes that session 4 also ran came out within 0.2% of it on the Neural Engine and 0.4% on the GPU. The idle median for CPU and GPU together, over the 15 seconds before the first run, was 95 mW.

By length, the crossover sits between 224 and 256 tokens. Up to 224 tokens, the Neural Engine was faster than the GPU. From 224 to 256 its time per call jumped 32%, while the GPU's barely moved. At 256 the GPU was ahead.

By batch, it sits between 2 and 4. A batch of 2 gave the Neural Engine its best rate of any shape: 462.1 embeddings per second, 34% more than batch 1 and still ahead of the GPU. At a batch of 4 its rate fell to 381.3, and it stayed near 385 at 8 and 16. The GPU's rate kept rising, to 569.7 at 16.

The Neural Engine used 2.3x to 3.7x less energy per embedding than the GPU at every shape in this session.

These are Core ML's crossovers. [Core AI's come earlier](#where-the-gpu-overtakes-core-ai), and [session 10](#why-core-ais-crossover-comes-earlier) shows why. It also narrows Core ML's down to about 240 tokens, and a batch of 2 to 3.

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

### Where the time goes

Session 7 split the model to find the cause of both changes. [`ne_probe.py`](ne_probe.py) builds three probes from bge-base's own 12 layers:

- `full`: the complete encoder layer, as in the model.
- `tokenwise`: the same linear layers, GELU and LayerNorms, with no attention core. The output projection takes the sum of the Q, K and V projections instead. Its cost depends only on how many tokens a call holds.
- `attn`: the attention core alone. That's the scores, the softmax and the weighted sum, with the input split into 12 heads, then a LayerNorm.

It converts each probe at 15 shapes, with the same Core ML settings as Recipe 3. Then it times each one for 3 seconds under `CPU_AND_NE` and `CPU_AND_GPU`:

```
source ~/.venvs/coreml/bin/activate
python ne_probe.py --dir ~/ne_probe
```

Every probe was planned entirely on the Neural Engine under `CPU_AND_NE`, and entirely on the GPU under `CPU_AND_GPU`, at every shape. The `full` probe leaves out the embedding step, the padding mask and the pooling. Even so, it came within 5% of the whole model under `CPU_AND_NE`: 3.935 ms against 4.133 at [1, 224], 5.397 against 5.446 at [1, 256], and 4.326 against 4.328 at [2, 128].

On the Neural Engine, the token-wise part's time per token depends on the total tokens in a call. It doesn't matter whether they come from a longer sequence or a bigger batch:

| Tokens per call | Shape | Token-wise, per call | Per token |
|---:|---|---:|---:|
| 224 | [1, 224] | 2.985 ms | 13.33 µs |
| 256 | [1, 256] | 3.244 ms | 12.67 µs |
| 256 | [2, 128] | 3.269 ms | 12.77 µs |
| 288 | [1, 288] | 4.435 ms | 15.40 µs |
| 384 | [1, 384] | 6.111 ms | 15.92 µs |
| 384 | [3, 128] | 6.284 ms | 16.37 µs |
| 512 | [1, 512] | 8.204 ms | 16.02 µs |
| 512 | [4, 128] | 8.189 ms | 15.99 µs |

- Up to 256 tokens per call, the linear layers took 12.7 to 13.3 µs a token. From 288 on, they took 15.4 to 16.4 µs, 21% to 29% more than at 256.
- A batch of 2 at 128 tokens is 256 tokens, so it still got the faster rate. A batch of 3 or 4 didn't. That's the drop between a batch of 2 and a batch of 4.
- The attention core took 5.9 to 6.5 µs a token at 128 tokens, at every batch size. Batching doesn't change its cost per row, so it plays no part in the drop.

The jump in length is in the attention core:

| Part, on the Neural Engine | [1, 224] | [1, 240] | [1, 256] | 224 to 256 |
|---|---:|---:|---:|---:|
| Token-wise | 2.985 ms | 3.252 ms | 3.244 ms | +8.7% |
| Attention core | 1.506 ms | 1.777 ms | 2.264 ms | +50.3% |
| Full layer | 3.935 ms | 4.556 ms | 5.397 ms | +37.2% |

- The attention core's work grows with the square of the length, so it does 31% more from 224 to 256 tokens. Its time grew 50%.
- From 128 to 512 tokens, the attention core's time per token on the Neural Engine grew 2.9x, from 5.87 to 16.83 µs. On the GPU it fell, from 6.08 to 2.78 µs. Attention is where the Neural Engine falls behind at long inputs.
- Up to 224 tokens, the full layer took less time than its two parts timed apart: 3.935 ms against 4.491 at 224. From 256 on, it took close to their sum: 5.397 ms against 5.508. The parts don't add up exactly, because the attention probe has a LayerNorm of its own and each graph is compiled separately. So the sum is only a rough guide, and these runs don't show why the gap closes at 256.

The probes don't show why 256 tokens is the limit. A fixed amount of on-chip memory in the Neural Engine would explain it. Apple doesn't publish how the Neural Engine is built, though, so that's a guess.

## macOS 27.3: Core AI reaches the Neural Engine

Everything above was measured on macOS 27.2.1. The macOS 27.3 update changed one result: when Core AI is asked to prefer the Neural Engine, it now uses it.

The operating system made the difference. The day before the update, a fresh install with the same Core AI packages still planned every operation on the GPU. After it, with no change to the scripts, the plans were:

| Model, prefer neural_engine | macOS 27.2.1 | macOS 27.3 |
|---|---|---|
| bge-base at [1, 128] | GPU 105 | Neural Engine 162, GPU 3 |
| conv4d | GPU 19 | Neural Engine 18, GPU 1 |
| linear3d | GPU 7 | Neural Engine 6, GPU 1 |

bge-base also got a Neural Engine plan at the other four shapes below, with 3 operations left on the GPU each time. The token lookup is one of them. The default preference still picks the GPU, so you have to ask for the Neural Engine.

Core ML didn't change. It planned 297 operations on the Neural Engine and 7 on the CPU, as before.

### Speed and power on 27.3

Session 8 repeated session 4 on macOS 27.3: the same five shapes and four settings, in one powermetrics log.

| Shape | Setting | Median per call | Embeddings/s | ANE mW | Total power | Energy per embedding |
|---|---|---:|---:|---:|---:|---:|
| [1, 128] | Core ML `CPU_AND_NE` | 2.896 ms | 344.4 | 6,238 | 6.8 W | 19.6 mJ |
| [1, 128] | Core AI, prefer neural_engine | 3.385 ms | 294.1 | 5,481 | 7.3 W | 24.9 mJ |
| [1, 128] | Core ML `CPU_AND_GPU` | 3.969 ms | 249.1 | 1 | 14.3 W | 57.5 mJ |
| [1, 128] | Core AI, prefer gpu | 3.827 ms | 260.7 | 8 | 14.8 W | 56.8 mJ |
| [1, 256] | Core ML `CPU_AND_NE` | 5.441 ms | 183.6 | 6,924 | 7.1 W | 38.9 mJ |
| [1, 256] | Core AI, prefer neural_engine | 6.160 ms | 162.1 | 6,202 | 7.4 W | 45.9 mJ |
| [1, 256] | Core ML `CPU_AND_GPU` | 4.601 ms | 217.1 | 1 | 21.9 W | 101.0 mJ |
| [1, 256] | Core AI, prefer gpu | 4.509 ms | 221.5 | 1 | 23.1 W | 104.3 mJ |
| [1, 512] | Core ML `CPU_AND_NE` | 17.225 ms | 58.0 | 5,121 | 5.3 W | 90.7 mJ |
| [1, 512] | Core AI, prefer neural_engine | 16.935 ms | 58.9 | 5,082 | 6.4 W | 109.1 mJ |
| [1, 512] | Core ML `CPU_AND_GPU` | 8.067 ms | 123.7 | 8 | 25.6 W | 207.3 mJ |
| [1, 512] | Core AI, prefer gpu | 8.053 ms | 123.0 | 8 | 25.8 W | 210.0 mJ |
| [4, 128] | Core ML `CPU_AND_NE` | 10.513 ms | 380.4 | 6,998 | 7.2 W | 18.9 mJ |
| [4, 128] | Core AI, prefer neural_engine | 9.521 ms | 418.9 | 7,645 | 8.8 W | 21.1 mJ |
| [4, 128] | Core ML `CPU_AND_GPU` | 7.653 ms | 522.0 | 1 | 24.9 W | 47.7 mJ |
| [4, 128] | Core AI, prefer gpu | 7.674 ms | 520.3 | 1 | 25.0 W | 48.1 mJ |
| [8, 128] | Core ML `CPU_AND_NE` | 20.680 ms | 386.7 | 7,160 | 7.3 W | 18.9 mJ |
| [8, 128] | Core AI, prefer neural_engine | 19.811 ms | 403.5 | 7,432 | 8.4 W | 20.8 mJ |
| [8, 128] | Core ML `CPU_AND_GPU` | 14.277 ms | 557.6 | 1 | 26.0 W | 46.6 mJ |
| [8, 128] | Core AI, prefer gpu | 14.956 ms | 526.5 | 1 | 24.5 W | 46.5 mJ |

Cosine against the float32 reference was 0.99999 or better in all of these runs. The idle median for CPU and GPU together, over the 15 seconds before the first run, was 72 mW.

- **The preference now saves power.** On the Neural Engine, Core AI used 1.9x to 2.3x less energy per embedding than it did on the GPU.
- **Core ML still uses the least energy.** Core AI needed 10% to 27% more at the same shape.
- **Speed depends on the shape.** Core ML was 17% faster at [1, 128] and 13% faster at [1, 256]. Core AI was 10% faster at [4, 128] and 4% faster at [8, 128]. At [1, 512] they were within 2%.
- **The GPU is still faster** at 256 tokens and above, and at batches of 4 and 8, whichever framework you use.

The same log held three more runs at [1, 128]. From Swift, the Neural Engine preference took 3.342 ms and 25.2 mJ, with 5,570 mW of ANE power, so the change isn't limited to Python. Core AI on the CPU took 8.218 ms. That window averaged 131 mW of ANE power, probably from something else on the Mac, which shows why one small reading isn't proof.

### Where the GPU overtakes Core AI

Session 9 looked for Core AI's crossover on macOS 27.3. It timed session 5's nine shapes and three more, [1, 208], [1, 240] and [3, 128], in one powermetrics log. Core ML was left out, so this table compares Core AI only with itself. The plans put 3 operations on the GPU and the rest on the Neural Engine at every shape.

| Shape | Setting | Median per call | Embeddings/s | ANE mW | Total power | Energy per embedding |
|---|---|---:|---:|---:|---:|---:|
| [1, 128] | Core AI, prefer neural_engine | 3.393 ms | 293.1 | 5,434 | 6.7 W | 23.0 mJ |
| [1, 128] | Core AI, prefer gpu | 3.715 ms | 268.7 | 0 | 14.8 W | 55.2 mJ |
| [1, 160] | Core AI, prefer neural_engine | 3.957 ms | 251.7 | 6,169 | 7.6 W | 30.0 mJ |
| [1, 160] | Core AI, prefer gpu | 4.421 ms | 225.3 | 480 | 22.4 W | 99.5 mJ |
| [1, 192] | Core AI, prefer neural_engine | 4.233 ms | 233.1 | 6,716 | 8.1 W | 34.9 mJ |
| [1, 192] | Core AI, prefer gpu | 4.389 ms | 227.3 | 0 | 21.6 W | 95.1 mJ |
| [1, 208] | Core AI, prefer neural_engine | 4.476 ms | 222.6 | 6,770 | 8.2 W | 37.0 mJ |
| [1, 208] | Core AI, prefer gpu | 4.495 ms | 221.9 | 0 | 21.7 W | 97.7 mJ |
| [1, 224] | Core AI, prefer neural_engine | 4.713 ms | 211.0 | 6,913 | 8.3 W | 39.2 mJ |
| [1, 224] | Core AI, prefer gpu | 4.485 ms | 221.5 | 0 | 21.9 W | 98.9 mJ |
| [1, 240] | Core AI, prefer neural_engine | 5.323 ms | 187.3 | 6,609 | 8.0 W | 42.7 mJ |
| [1, 240] | Core AI, prefer gpu | 4.640 ms | 216.2 | 0 | 21.8 W | 100.9 mJ |
| [1, 256] | Core AI, prefer neural_engine | 6.169 ms | 161.5 | 6,175 | 7.4 W | 46.1 mJ |
| [1, 256] | Core AI, prefer gpu | 4.529 ms | 219.5 | 0 | 22.8 W | 103.9 mJ |
| [2, 128] | Core AI, prefer neural_engine | 4.757 ms | 419.2 | 7,591 | 9.0 W | 21.4 mJ |
| [2, 128] | Core AI, prefer gpu | 4.512 ms | 440.5 | 0 | 22.8 W | 51.7 mJ |
| [3, 128] | Core AI, prefer neural_engine | 7.645 ms | 391.2 | 7,164 | 8.4 W | 21.6 mJ |
| [3, 128] | Core AI, prefer gpu | 7.280 ms | 410.7 | 0 | 20.8 W | 50.5 mJ |
| [4, 128] | Core AI, prefer neural_engine | 9.532 ms | 418.4 | 7,631 | 8.8 W | 21.0 mJ |
| [4, 128] | Core AI, prefer gpu | 7.552 ms | 525.6 | 0 | 25.5 W | 48.4 mJ |
| [8, 128] | Core AI, prefer neural_engine | 19.824 ms | 403.4 | 7,430 | 8.4 W | 20.9 mJ |
| [8, 128] | Core AI, prefer gpu | 14.466 ms | 550.0 | 0 | 25.3 W | 46.1 mJ |
| [16, 128] | Core AI, prefer neural_engine | 43.941 ms | 364.2 | 6,849 | 7.9 W | 21.8 mJ |
| [16, 128] | Core AI, prefer gpu | 27.393 ms | 578.7 | 0 | 25.6 W | 44.3 mJ |

Cosine was 0.99999 or better in every run. The idle median for CPU and GPU together, over the 15 seconds before the first run, was 39 mW. In the [1, 160] GPU window, ANE power stayed near zero at first, then read 1.2 to 2.0 W for about 8 seconds near the end. The plan had nothing on the Neural Engine, and every other GPU window read 0, so it was probably another process. That row's power and energy are probably a little high.

By length, the crossover is at about 208 tokens, where the two medians were 0.4% apart. The Neural Engine was 3.7% faster than the GPU at 192 tokens, and the GPU was 5% faster at 224. Treat 208 as a tie: in the four shapes that session 8 also ran, the GPU's times moved by up to 3.3% between sessions. The Neural Engine's moved by 0.2% or less.

By batch, it sits between 1 and 2. At a batch of 2 the GPU was already 5% ahead, and at 16 it gave 1.6x the Neural Engine's rate. The Neural Engine's own rate was best at batches of 2 and 4, at about 419 embeddings per second.

Both points come earlier than they did for Core ML in session 5, which were 224 to 256 tokens and a batch of 2 to 4. On energy there was no crossover. The Neural Engine used less than half the energy per embedding at every shape.

Sessions 6 and 7 weren't repeated on 27.3, so [Where the time goes](#where-the-time-goes) explains Core ML's jumps, not Core AI's. The next section explains the gap between the two.

### Why Core AI's crossover comes earlier

Session 10 timed both frameworks side by side on macOS 27.3, at nine shapes. It ran everything twice, the second time in reverse order. The medians below are from the first round. The second came within 1% of them on the Neural Engine and 2.3% on the GPU.

| Shape | Core ML `CPU_AND_NE` | Core AI, prefer neural_engine | Core ML `CPU_AND_GPU` | Core AI, prefer gpu |
|---|---:|---:|---:|---:|
| [1, 128] | 2.895 ms | 3.393 ms | 3.936 ms | 3.798 ms |
| [1, 192] | 3.595 ms | 4.237 ms | 4.476 ms | 4.397 ms |
| [1, 208] | 3.795 ms | 4.473 ms | 4.554 ms | 4.513 ms |
| [1, 224] | 4.136 ms | 4.708 ms | 4.592 ms | 4.506 ms |
| [1, 240] | 4.707 ms | 5.331 ms | 4.735 ms | 4.648 ms |
| [1, 256] | 5.444 ms | 6.169 ms | 4.619 ms | 4.526 ms |
| [2, 128] | 4.338 ms | 4.752 ms | 4.578 ms | 4.533 ms |
| [3, 128] | 7.886 ms | 7.656 ms | 7.394 ms | 7.286 ms |
| [4, 128] | 10.502 ms | 9.537 ms | 7.662 ms | 7.548 ms |

Both crossovers held, in both rounds. Core AI's is a tie at 208 tokens again, and its GPU is already ahead at a batch of 2. Core ML's is now pinned down more closely: a tie at about 240 tokens, and between a batch of 2 and 3.

The GPU times hardly depend on the framework. They're within 4% of each other at every shape. The Neural Engine times differ more. Up to 256 tokens in a call, Core AI took 0.41 to 0.73 ms longer than Core ML. That's what moves the crossover.

The plans suggest a cause. Core ML looks up the token embeddings on the CPU. Core AI plans the lookup on the GPU, even when the rest of the model is on the Neural Engine. So the model was exported again for both frameworks with the lookup taken out. NumPy picks the rows of the embedding matrix, and the model takes them as a float input. These times leave out building that input, for both frameworks:

| Shape | Core AI, whole model | Core AI, no lookup | Saved | Core ML, whole model | Core ML, no lookup |
|---|---:|---:|---:|---:|---:|
| [1, 128] | 3.393 ms | 2.950 ms | 0.44 ms | 2.895 ms | 2.905 ms |
| [1, 192] | 4.237 ms | 3.810 ms | 0.43 ms | 3.595 ms | 3.609 ms |
| [1, 224] | 4.708 ms | 4.314 ms | 0.39 ms | 4.136 ms | 4.154 ms |
| [1, 256] | 6.169 ms | 5.749 ms | 0.42 ms | 5.444 ms | 5.460 ms |
| [2, 128] | 4.752 ms | 4.334 ms | 0.42 ms | 4.338 ms | 4.367 ms |
| [4, 128] | 9.537 ms | 9.147 ms | 0.39 ms | 10.502 ms | 10.522 ms |

- Having the lookup in the model cost Core AI about 0.4 ms per call on the Neural Engine, at every shape. It cost Core ML nothing that shows, and it made no difference to Core AI on the GPU.
- The power log agrees. In session 9, the GPU was busy for 0.46 to 0.49 ms of each Core AI Neural Engine call from 128 to 256 tokens.
- Without the lookup, Core AI's crossovers match Core ML's: the Neural Engine is ahead at 224 tokens and at a batch of 2, and behind at 256 tokens and at a batch of 4.
- The lookup explains 60% to 91% of the gap for one sentence at a time, and all of it at a batch of 2. What's left grows from 0.05 ms at 128 tokens to 0.29 ms at 256. These runs don't show where that comes from.

The times can't separate the lookup itself from the handover between the GPU and the Neural Engine. The export without the lookup still had one operation planned on the GPU, and the log doesn't say which.

Taking the lookup out isn't a ready-made speedup. From Python, building Core AI's float input took 0.3 to 0.6 ms at batches of 1 and 2, and 1.0 ms at a batch of 4. With that counted, the split model was 4% faster at 128 tokens, level at 192, and 1% to 7% slower at the other shapes. An app that fills the input more cheaply might keep the saving. That wasn't tested.

## What the numbers show

When Core ML used the Neural Engine, the embedding was 1.29x faster than Core AI on the GPU. It drew 6.6 W against 15.1 W, and it used 2.9x less energy per embedding. The answer didn't change: cosine against the float32 reference was 0.99999.

The Neural Engine is not a slow, low-power option here. For this model at this shape, it was the fastest unit as well as the most efficient. The GPU paths sat at 100% busy. The Neural Engine left the GPU almost idle.

That holds beyond one sentence of 128 tokens, but not far. The GPU was faster from 256 tokens at batch 1, and from a batch of 3 at 128 tokens. With Core AI on 27.3, it was faster from 224 tokens and from a batch of 2, mostly because Core AI looks up the tokens on the GPU. The Neural Engine was still the most efficient at every shape tried.

Whether Core AI honours the Neural Engine preference depends on the macOS version. On 27.3 it did, at all 13 shapes tried. On 27.2.1 it didn't: with the same coreai-core 1.0.0, the plan put nothing on the Neural Engine, and powermetrics read 0 mW of ANE power in every Core AI window. The model ran on the GPU exactly as it did with the GPU preferred. The CPU preference was honoured. Its profiler events name BNNS kernels, one of them `arithmetic_vadd_fp16_sme2_1`, which points to the M5's SME2 matrix unit.

Core ML and Core AI were given the same model, at the same shape and precision. So the difference was in Core AI's handling of the preference, not in the model or the machine. It held from both Python and Swift, on one model and one control.

These tests don't show why it changed. Core AI gave no reason in its 27.2.1 plans, and the change came with the operating system, not with the Python packages. An app that has to run on both versions can't count on the preference.

## Which one to use today

For an embedding model, or other fixed-shape work you want on the Neural Engine, Core ML is still the safer choice. It reached the Neural Engine on both macOS versions and used the least energy at every shape. `CPU_AND_NE` and `ALL` gave the same placement here.

Core AI is now a real option if your users are on macOS 27.3 or later. It was faster than Core ML for batches of 4 and 8, for 10% to 12% more energy. Ask for the Neural Engine, because the default is the GPU.

Pick the unit by what matters more. With Core ML, up to 224 tokens one at a time, or 128 tokens two at a time, the Neural Engine was both faster and more efficient. For 256 tokens or more, or batches of 3 or more, the GPU gave more embeddings per second, and the Neural Engine used less than half the energy for each one. With Core AI, the Neural Engine's speed lead ends sooner: at about 200 tokens, one at a time.

With Core ML, a batch of 2 gave the Neural Engine its best rate. [Where the time goes](#where-the-time-goes) explains why: keep each call at 256 tokens or fewer in total, counting every row of the batch.

If you use Core AI, don't assume a preference was honoured. Read `ComputePlan` for each preference you care about. Then confirm with powermetrics. Run the model over and over for 30 seconds or so, and check that ANE power rises above its idle level and agrees with the plan. Run it on the CPU only as well, for comparison, because powermetrics covers the whole Mac and other apps can use the Neural Engine too. In session 2 the CPU-only and GPU runs averaged 0 mW of ANE power, over windows of 57 or 58 samples, so the 6.2 W in the Neural Engine runs came from the model. Check again after each macOS or coreai-core update. One update was enough to reverse one of this chapter's main results.

A few things to keep in mind when you read these numbers:

- Core ML took 1.03 to 1.10 s to load for the Neural Engine and 0.22 to 0.24 s otherwise. That's the one-time compile for the Neural Engine.
- Core ML's first GPU call took 591 ms, against 7 to 27 ms for the other Core ML settings. That's shader compilation.
- Core AI's load took 0.3 s in session 1 and under 0.01 s in session 2. It reused the specialization it had already built.
- Core AI's profiler shows kernel names for the CPU path only. On the GPU and Neural Engine preferences it reports only two kinds of generic event, so it can't tell you where a function ran.

## Sources

- Apple Machine Learning Research, [Deploying Transformers on the Apple Neural Engine](https://machinelearning.apple.com/research/neural-engine-transformers).
- BAAI, [bge-base-en-v1.5 model card](https://huggingface.co/BAAI/bge-base-en-v1.5).
- coreai-core 1.0.0, `coreai/runtime/__init__.py` and `coreai/runtime/_specialization_options.py`.
- coreai-torch 0.4.4, `coreai_torch/debugging/compute_plan.py`.
- coremltools 9.0, `coremltools/models/compute_plan.py` and `coremltools/_deps/__init__.py`.

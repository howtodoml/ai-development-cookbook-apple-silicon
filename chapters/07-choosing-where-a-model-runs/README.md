# 07 Choosing where a model runs

The earlier chapters measured what one Mac can do. This one steps back. You have a task you want a model to do. Should the model run on the user's device, on a Mac in your own building, on Apple's servers, or in someone else's cloud?

There's rarely one right answer for every request. So this chapter gives you a set of questions, a way to turn the answers into a choice, two sizing recipes, a checklist for any new model, and a pattern for combining several places behind a router.

The sizing figures here are calculated, not measured. They use the method from [Chapter 02](../02-memory-bandwidth-and-speed/), which measured an 8B model's decode at 76% to 86% of its bandwidth ceiling on the M5. Measure on the real hardware, with real prompts, before you promise anyone a number.

## The places a model can run

| Where | What runs there | Good at | Watch out for |
|---|---|---|---|
| On the device, Apple's model | The on-device model behind Apple Intelligence, through the Foundation Models framework | Nothing to ship or host. Works offline. No cost per request. | You can't change its base model or see its weights. The device has to support Apple Intelligence. |
| On the device, your own model | A small model you chose or fine-tuned, through Core AI or MLX Swift | Same privacy and offline benefits, with a model you control | It has to fit the device's memory, and you ship and update it yourself. |
| Private Cloud Compute | A larger Apple server model, through the Foundation Models framework | Harder requests, with Apple's privacy design | Needs a connection. Access is limited by Apple's terms. |
| A Mac in your own building | An open model served from a Mac Studio or similar, on your network | Data stays on your premises. Quiet, low power, no data centre. | Serves a team, not thousands of users. You run it. |
| Third-party cloud | Hosted frontier models | The largest models and the most volume | Data leaves your control. Cost per request. |
| GPU servers | Any model, in PyTorch or a serving engine | Thousands of concurrent users, large training runs | Cost, power and the people to run them |

A few notes on the Apple rows, as of WWDC26:

- Core AI is Apple's new framework for running your own models on the device. It's the inference framework that powers on-device Apple Intelligence. New neural-network work should go to Core AI. Core ML stays, focused on classic machine learning such as decision trees.
- If the work has to run on the Neural Engine, check that it does. In [Chapter 08](../08-neural-engine/), Core ML put an embedding model on the Neural Engine on both macOS versions tried. Core AI did so on 27.3 but not on 27.2.1. There the Neural Engine always used the least energy, but the GPU was faster for long inputs and large batches.
- The Foundation Models framework now takes other models too. Any model that conforms to its `LanguageModel` protocol can sit behind the same Swift API: the system model, Private Cloud Compute, Core AI, MLX, and cloud providers that ship a package for it.
- Apps can now call the Apple model on Private Cloud Compute. Apple's guide ties no-cost access to apps with fewer than 2 million first-time App Store downloads in the Small Business Program. Check the current terms before you plan around it.
- Apple's adapter training toolkit for its on-device model stopped at version 26.0.0. Apple says that version doesn't work with the OS 27 releases. So on OS 27, you can't train a custom adapter for Apple's model. If you need a fine-tuned model on the device, bring your own (see "Do you need to fine-tune?" below).

## Questions to ask first

Ask these before choosing anything. Each one changes the answer.

The outcome:

1. What task does this speed up, and how is success measured today? This sets the quality bar.
2. What happens when the model is wrong, and who checks its output? This sets how much human review and checking you build in.

Users and devices:

3. Who uses it, how many people, and on what devices? Phones, tablets and Macs point towards on-device. Many users on old devices point towards a server.
4. How many use it at the same time, at peak? Concurrency sizes a shared server far more than the total number of users does.
5. Does it have to work offline? If yes, the model has to run on the device.

Data:

6. What data goes in, and how sensitive is it? Which laws, contracts or internal policies apply?
7. Where must the data stay: on the device, in your building, in a given country, or in a named cloud? The answer maps almost directly to the rows in the table above.
8. Do you have examples of good outputs? How many, and are you allowed to train on them? This decides whether fine-tuning is possible.

The workload:

9. How long are the inputs and outputs? Context length drives the KV cache, and the KV cache drives memory.
10. How fast must it answer? Live while someone waits points to the device or a nearby server. An overnight batch can use slower, cheaper options.
11. How many requests a day, and how spiky?
12. Text only, or images, audio and scanned documents too?

Models and running it:

13. Are there models or vendors you must use or avoid? What do their licences allow?
14. Which languages? Small models vary a lot here.
15. Who runs and updates it after launch? A small team points towards Apple's built-in model or a managed service.
16. What systems must it connect to? Integration is often most of the work.
17. What's the budget and the deadline for a pilot?

## From answers to a choice

| If the answers say | Lean towards |
|---|---|
| Must work offline, and the data is sensitive | On the device: Apple's model with structured output, or your own small model through Core AI or MLX Swift |
| Data can't leave the building, and a team of 10 to 50 shares the model | An open model served from a Mac in the building |
| Hard reasoning, and the data may go to Apple's servers under its privacy design | Private Cloud Compute |
| The largest models, high volume, and the data is allowed in a named cloud | Third-party cloud, behind a router |
| Thousands of concurrent users on one model | GPU servers, not Macs |

Most real workloads land in more than one row. That's what the router at the end of this chapter is for.

## Do you need to fine-tune?

Start with the cheapest step that could work, and move up only when it falls short:

1. Prompting. Clear instructions and a few examples. Free, and instant to change.
2. Structured output. Make the model fill a fixed schema. In the Foundation Models framework that's guided generation with `@Generable`. It fixes missing fields without any training.
3. Retrieval (RAG). Look up the right document and put it in the prompt. This is how a model gets facts, especially facts that change. [Chapter 09](../09-worked-problems/#problem-ask-questions-about-a-private-folder) builds one.
4. Fine-tuning. Train on examples of the exact behaviour you want. [Chapter 03](../03-mlx-and-fine-tuning/) does this with QLoRA in MLX.
5. Pretraining. Almost never the answer.

Fine-tuning earns its cost when the problem is behaviour, not knowledge:

- A format or house style that prompting can't hold steady.
- Field-specific shorthand the base model misreads.
- Making a small model as good as a big one on one narrow task. That's often what makes running on the device possible.
- Reliable tool calls, or classification into a fixed set of labels.

Don't fine-tune:

- To teach facts that change. Use retrieval. A fine-tune goes stale and can't cite its source.
- Without an evaluation set. Nobody can tell whether the fine-tune helped.
- With only a handful of good examples. Fix the prompt first.

The ongoing cost is real. You collect and clean examples, retrain when the base model changes, and test again after every change, including after quantizing. [Chapter 06](../06-conversions/#why-some-4-bit-copies-keep-the-fine-tune) shows a 4-bit copy that silently lost a fine-tune, while a slightly different 4-bit copy kept about half of it.

## Recipe 1: size a shared Mac for a team

Say ten people need to use one model at once, with up to 8,192 tokens of context each, and the data has to stay in the building. Take Qwen3-32B at MLX 8-bit as the example.

### Step 1: read the model's shape

Qwen's model card gives 32.8B parameters, 64 layers, 64 query heads and 8 KV heads. The config adds a head dimension of 128. You can read all of these from `config.json`, as [Chapter 05](../05-model-formats/) shows.

### Step 2: weights

MLX 8-bit with a group size of 64 is 8 + 32/64 = 8.5 bits per weight:

```
32.76 × 10⁹ × 8.5 ÷ 8 ≈ 34.8 GB
```

### Step 3: KV cache

Keys and values, for every layer and KV head, at 2 bytes each:

```
2 × 64 layers × 8 KV heads × 128 × 2 bytes = 262,144 bytes (256 KiB) per token
256 KiB × 8,192 tokens ≈ 2.1 GB per user
2.1 GB × 10 users ≈ 21.5 GB
```

That's the worst case, with all ten users at the full 8,192 tokens at once. Plan for it anyway. The server also keeps the caches of recent prompts, up to 10 by default, so that follow-up questions are quick. Those come on top. Set `--prompt-cache-bytes` to limit them.

### Step 4: total, and which Mac to look at

```
34.8 GB + 21.5 GB ≈ 56.3 GB, plus working memory
```

Compare that with the GPU budget, the amount of memory macOS recommends the GPU stay under. On the 32 GB test machine it was 78% of RAM (see Chapter 02, Recipe 1).

Watch the units here. A Mac sold with 32 GB has 32 GiB, which is 34.4 GB in the decimal units used for model sizes. Its budget is 24.96 GiB, or 26.8 GB. If larger Macs keep the 78%:

| Mac | Memory | GPU budget, if it's 78% |
|---|---:|---:|
| 32 GB, measured | 34.4 GB | 26.8 GB |
| 96 GB | 103.1 GB | about 80 GB |
| 128 GB | 137.4 GB | about 107 GB |

That ratio hasn't been checked on a larger machine, so run `mx.device_info()` on the real one.

The current Mac Studio comes with an M5 Max (up to 128 GB, 460 or 614 GB/s) or an M5 Ultra (96 GB and up, 1.2 TB/s). At 78%, this workload would leave about 24 GB of the budget on a 96 GB M5 Ultra and about 51 GB on a 128 GB M5 Max, before working memory.

That makes both worth testing. It doesn't prove that either one works, so do a trial run before you buy or promise anything. Send prompts of the full 8,192 tokens from ten clients at once, and record four things: peak memory, memory pressure in Activity Monitor, swap before and after (`sysctl vm.swapusage`), and the time to the first token.

### Step 5: speed

For one user alone, each new token reads all the weights plus that user's cache:

```
614 GB/s ÷ (34.8 + 2.1) GB ≈ 17 tokens per second ceiling (M5 Max, 40-core GPU)
1,200 GB/s ÷ (34.8 + 2.1) GB ≈ 32 tokens per second ceiling (M5 Ultra)
```

With ten users, the server can batch them. `mlx_lm server` decodes up to 32 batchable requests together by default (`--decode-concurrency 32`). One pass over the weights then serves every active request, but each still reads its own cache:

```
614 GB/s ÷ (34.8 + 21.5) GB ≈ 11 tokens per second per user, about 109 in total
1,200 GB/s ÷ (34.8 + 21.5) GB ≈ 21 tokens per second per user, about 213 in total
```

These are ceilings. Chapter 02 measured 76% to 86% of the ceiling on one stream, and batching adds overhead of its own. Expect less. They're also for a dense model. A mixture-of-experts model gains much less from batching, as [Chapter 02](../02-memory-bandwidth-and-speed/#the-same-two-models-under-load) shows.

Two levers if it doesn't fit or isn't fast enough:

- Use 4-bit weights. That's about 18.4 GB instead of 34.8 GB, at some cost in quality you'd need to measure.
- Quantize the KV cache with `--kv-bits 8`. In mlx-lm 0.32.2 this turns off batching, so requests are served one at a time. It helps long contexts for a single user more than it helps a team. It saves memory during decode but barely changes speed. On its own it raises the memory peak while the prompt is read, so add `--prefill-step-size 512` to the server command as well. [Chapter 02](../02-memory-bandwidth-and-speed/#a-smaller-kv-cache) measures it.

### Step 6: serve it

Make the 8-bit copy yourself, then serve it. The download is about 65.5 GB of 16-bit weights, so check your free disk first.

```
python -m mlx_lm convert --hf-path Qwen/Qwen3-32B --mlx-path qwen3_32b_q8 -q --q-bits 8
python -m mlx_lm server --model qwen3_32b_q8 --port 8090
```

The server binds to 127.0.0.1 by default, and it prints a warning that it isn't recommended for production because it only does basic security checks. For a team, put it behind something that handles sign-in and access control. [Chapter 03](../03-mlx-and-fine-tuning/#recipe-5-serve-it) shows how to send it a request.

If use grows past one machine, add a second Mac, or split one model across several with distributed MLX (see [Chapter 03](../03-mlx-and-fine-tuning/#distributed-mlx)).

## Recipe 2: size a model for a device

The same method works for a model that ships inside an app.

A 3B model such as Qwen2.5-3B (3.09B parameters) at MLX 4-bit:

```
3.09 × 10⁹ × 4.5 ÷ 8 ≈ 1.7 GB of weights
```

Add the KV cache for the context you'll allow, using Step 3 above with that model's shape. Then check what an app may actually use on the target device. An app gets only part of the device's memory, and the operating system decides how much. Test on the oldest device you plan to support, not the newest. On iPhone and iPad, `os_proc_available_memory()` tells your app how much it has left. Go past the limit, and the system ends the app.

After quantizing, run your evaluation set again. A fine-tune that's correct at 16 bits can be wrong at 4 bits, as Chapter 06 found.

## Bringing a PyTorch model into Core AI

Apple's WWDC26 sessions "Meet Core AI" and "Dive into Core AI model authoring and optimization" show this route:

1. Capture the graph with standard PyTorch: `torch.export.export(model, example_input)`. Declare dynamic shapes for inputs whose length varies.
2. Convert with the coreai-torch package. Its `TorchConverter` takes the exported program and the input and output names, and `to_coreai()` returns a Core AI program.
3. Compress with coreai-opt. It's config-driven: you describe what to compress and what to leave alone. It supports int4, int8, FP4 and FP8 weight compression. Apple's example took SAM3, an 850M-parameter model, from over 3 GB to about 430 MB with 4-bit per-channel symmetric quantization.
4. Save it as an `.aimodel` asset.
5. Check from Python that the outputs match the PyTorch original. When they don't, the Core AI Debugger traces tensor values back to the Python source line.
6. In the app, load it in Swift with `AIModel.load`. Xcode can compile it ahead of time for the target device.

You often don't need steps 1 to 3 by hand. Apple's coreai-models repository has export recipes for popular open model families. [Chapter 06](../06-conversions/#recipe-3-core-ai-with-apples-coreai-models) uses it on Qwen2.5-0.5B. It also exports a model fine-tuned in MLX: fuse into 16-bit with `--dequantize`, then pass the fused folder to the export tool. No PyTorch code of your own is needed.

When plain conversion isn't enough:

- If Core AI lacks an operation, or runs one slowly, you can write a custom Metal kernel and bundle it in the asset.
- On iPhone and iPad, a model may need re-authoring for power efficiency. Apple's SAM3 example split one model into three separate functions and changed the tensor layout.

## Recipe 3: can a new model run on my Mac?

You've found a model on Hugging Face. Before you plan around it, check four things, in this order:

1. Architecture support. Does your runtime have code for this model's architecture? A ready-made MLX or GGUF copy is a good sign, but the real test is the `model_type` in `config.json`.
2. Licence. Some open models restrict commercial use.
3. Memory and speed. Weights plus the KV cache for your context, against the GPU budget. Then bandwidth divided by the bytes read per token.
4. Quality on your own data. Running isn't the same as being good at your task.

[`can_it_run.py`](can_it_run.py) does the first three. It reads the config and the model card from Hugging Face, asks mlx-lm whether it can build the model, and does the sums from Recipe 1 at 4, 8 and 16 bits. It counts each layer by what it keeps: every token for full attention, the window for sliding-window attention, and nothing for linear attention. Some configs, such as Gemma 3's, leave out which layers use the window, so the script fills that in the way mlx-lm does. If it still can't tell what a layer keeps, or the layers share or compress their caches, as in Gemma 4 and DeepSeek-V3, it says the estimate is partial and doesn't compare it with the budget. For a mixture-of-experts model the memory figures hold, but the speed ceiling is too low, because it counts every expert as read for every token. The script prints a note when it sees one, and [Chapter 02](../02-memory-bandwidth-and-speed/#recipe-4-a-mixture-of-experts-model) shows the right sum.

```
python can_it_run.py Qwen/Qwen3-32B --bandwidth 153
python can_it_run.py Qwen/Qwen3.5-9B --bandwidth 153
```

Give it the original model, not a quantized copy. From the original's parameter count it can work out each precision. For a copy that's already quantized, it shows only the size of the stored files, because [packed weights can't be counted](../05-model-formats/#mlx-quantization-decoded).

`--context` sets the tokens per user (default 8,192), `--users` sets how many share the machine, and `--bandwidth` is your chip's GB/s. For the support check it calls `_get_classes`, the internal helper mlx-lm 0.32.2 uses when it loads a model, so it may need a change in a later version.

On the M5 test machine:

```
Model:         Qwen/Qwen3-32B
model_type:    qwen3
1. MLX support: yes (mlx_lm.models.qwen3)
2. Licence:     apache-2.0
3. Memory:      64 of 64 layers keep every token, 4,096 bytes per token in each
               cache for 1 x 8,192 tokens: 2.15 GB
               parameters: 32.76B
               GPU budget on this Mac: 26.8 GB, a recommendation
    4-bit: weights   18.4 GB, with cache   20.6 GB,   +6.2 GB left, decode ceiling   7.4 tok/s per user
    8-bit: weights   34.8 GB, with cache   37.0 GB,  -10.2 GB left, decode ceiling   4.1 tok/s per user
   16-bit: weights   65.5 GB, with cache   67.7 GB,  -40.9 GB left, decode ceiling   2.3 tok/s per user
   What's left has to cover working memory, which isn't counted. Test a long
   prompt with every user active before you rely on it.
4. Quality:     run it on your own examples before you rely on it.
```

```
Model:         Qwen/Qwen3.5-9B
model_type:    qwen3_5
1. MLX support: yes (mlx_lm.models.qwen3_5)
2. Licence:     apache-2.0
3. Memory:      8 of 32 layers keep every token, 4,096 bytes per token in each
               cache for 1 x 8,192 tokens: 0.27 GB
               parameters: 9.65B
               GPU budget on this Mac: 26.8 GB, a recommendation
    4-bit: weights    5.4 GB, with cache    5.7 GB,  +21.1 GB left, decode ceiling  26.9 tok/s per user
    8-bit: weights   10.3 GB, with cache   10.5 GB,  +16.3 GB left, decode ceiling  14.5 tok/s per user
   16-bit: weights   19.3 GB, with cache   19.6 GB,   +7.2 GB left, decode ceiling   7.8 tok/s per user
   What's left has to cover working memory, which isn't counted. Test a long
   prompt with every user active before you rely on it.
4. Quality:     run it on your own examples before you rely on it.
```

What the two runs show:

- Qwen3-32B stays inside a 32 GB Mac's budget only at 4-bit, with about 6 GB left for working memory. At 8-bit it's about 10 GB over. That matches the "fits but tight" in [Chapter 02](../02-memory-bandwidth-and-speed/#what-fits). Its 7.4 tok/s ceiling is slow for chat on this machine. The larger Macs in Recipe 1 have room for it at 8-bit.
- Qwen3.5-9B's cache is an eighth of Qwen3-32B's per token. Only 8 of its 32 layers keep a KV cache. The other 24 use linear attention, which keeps a small fixed-size state that the script doesn't count. [Chapter 05](../05-model-formats/#reading-the-architecture-qwen35-9b) reads this layout from the file.
- Its 16-bit weights, 19.3 GB, match the 19.306 GB Chapter 05 summed from the file headers.
- The parameter count is the whole repository. Qwen3.5-9B's config keeps the language model's settings under `text_config`, because the model has other parts too. If you only use the text part, the real weights are a little smaller.

A "yes" for support means mlx-lm has code for that `model_type`. It doesn't promise that every part of the model is used, or that the output is right. Step 4 is still yours: run it on a few dozen of your own examples, at the precision you plan to ship.

## When a runtime doesn't support the model yet

The weights are only numbers. Each runtime needs code that says how they connect.

In MLX:

1. Check the model's `model_type` in `config.json` against the files in `mlx_lm/models/` and the aliases in `MODEL_REMAPPING` in `mlx_lm/utils.py`.
2. If it's missing, copy the closest existing architecture file and change what differs: attention type, norms, rotary settings, MoE routing. It's usually a few hundred lines.
3. Run the same prompt through the Hugging Face PyTorch version and compare the logits for the first tokens.
4. For a missing or slow operation, write a custom Metal kernel with `mx.fast.metal_kernel`.
5. Send the port upstream, so it stays maintained.

[Chapter 03](../03-mlx-and-fine-tuning/#what-tool-support-means) explains what "supported" means in more detail.

Other routes:

- GGUF with llama.cpp often supports new models quickly. [Chapter 06](../06-conversions/#recipe-2-gguf-q4_k_m) converts to it.
- When nothing on the Mac supports a model yet, run it in PyTorch on a GPU server and route to it.

## Putting the places together with a router

No single place is best for every request. A router sends each one to the right place.

```
  Request from the app (phone, tablet, Mac)
        |
        v
  Router: sensitivity, connectivity, difficulty, cost
        |
        +--> On the device
        |      private, offline, no cost per request, fastest first token
        |
        +--> Private Cloud Compute
        |      larger Apple model, needs a connection
        |
        +--> A Mac in your building
        |      your own open model, data stays on site, shared by a team
        |
        +--> Third-party cloud
               largest models, data leaves, only for data allowed to go there
```

The order the router checks things matters:

1. Sensitivity first. Data never goes further out than your policy allows, however hard the question is.
2. Then connectivity. Offline means the device, and the app should say when a better answer will need a connection.
3. Then difficulty and confidence. Start on the device. Go further out when the task needs a bigger model, or when the small model fails a check.
4. Then cost and latency. Use the cheapest place that meets the quality bar.

Because every model behind the Foundation Models framework uses the same `LanguageModel` protocol, an app can put this router in front of one API and swap what's behind it.

For a working example, see [apple-ai-router](https://github.com/howtodoml/apple-ai-router). It sends the same questions to Apple's on-device model, to Private Cloud Compute and, optionally, to a cloud model and a local MLX server. It records accuracy, latency and token use for each, then uses the results in a Swift router that picks a target per request and logs why.

Make it safe to run:

- Give each place a fallback.
- Keep a log of where each request went and why.
- Score every place with one shared test set, so the routing rules rest on measurements.
- Keep the rules in configuration, not code, so the people who own the policy can read them.
- When the model drafts something a person acts on, have the person review it. The model drafts and flags. The person decides.

## Measure before you scale

- Build a test set of 100 to 200 real cases with known right answers, with anything identifying removed.
- Compare the base model, your fine-tune, and a large cloud model as a reference.
- Track accuracy on the fields that matter, how much people edit the output, time saved, and cost per request.
- Run a small pilot before buying hardware at scale.

## Sources

- Apple, WWDC26 [Meet Core AI](https://developer.apple.com/videos/play/wwdc2026/324/) (session 324).
- Apple, WWDC26 [Dive into Core AI model authoring and optimization](https://developer.apple.com/videos/play/wwdc2026/325/) (session 325).
- Apple, WWDC26 [Integrate on-device AI models into your app using Core AI](https://developer.apple.com/videos/play/wwdc2026/326/) (session 326).
- Apple, WWDC26 [What's new in the Foundation Models framework](https://developer.apple.com/videos/play/wwdc2026/241/) (session 241).
- Apple, WWDC26 [Bring an LLM provider to the Foundation Models framework](https://developer.apple.com/videos/play/wwdc2026/339/) (session 339).
- Apple, WWDC26 [Build with the new Apple Foundation Model on Private Cloud Compute](https://developer.apple.com/videos/play/wwdc2026/319/) (session 319).
- Apple, [What's new in Apple Intelligence](https://developer.apple.com/wwdc26/guides/apple-intelligence/), WWDC26 guide.
- Apple, [Foundation Models adapter training](https://developer.apple.com/apple-intelligence/foundation-models-adapter).
- Apple, [Mac Studio technical specifications](https://www.apple.com/mac-studio/specs/).
- Qwen, [Qwen3-32B model card](https://huggingface.co/Qwen/Qwen3-32B).
- mlx-lm 0.32.2, `mlx_lm/server.py` and `SERVER.md`.
- [apple-ai-router](https://github.com/howtodoml/apple-ai-router), a measured router between on-device, Private Cloud Compute and cloud models.

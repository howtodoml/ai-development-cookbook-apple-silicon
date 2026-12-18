# 09 Worked examples

The earlier chapters measure one thing at a time. This one starts from a problem, builds something small that handles it on one Mac, measures it, and ends with a recommendation.

Four examples are worked in full. Each has a folder of its own, with the text in `README.md` and the scripts in `python`. Each also has a Swift version of its main job, in `swift`:

| Example | What limits it | Scripts |
|---|---|---|
| [Ask questions about a private folder](ask-a-folder/) | Finding the right passage | `ask_folder.py`, `AskFolder` (Swift) |
| [A coding assistant that runs on your Mac](coding-assistant/) | The wait on large files | `code_assistant.py`, `CodeChat` (Swift) |
| [Turn messy messages into clean records](clean-records/) | Knowing which records to trust | `extract_records.py`, `ExtractRecords` (Swift) |
| [Detect objects at 150 frames per second](object-detection/) | 6.67 ms for each frame | `detect_stream.py`, `compare_detectors.py`, `DetectStream` (Swift) |

The examples don't depend on each other, so start with whichever is closest to your own problem.

[Seven shorter answers](#short-answers-to-other-problems) follow on this page, based on measurements from the rest of the book.

## Short answers to other problems

These seven don't need a new build. Each one rests on measurements in the earlier chapters or on the four examples above.

### A private chat assistant for one person

Use a mixture-of-experts model of about 30B at 4-bit, if you have 32 GB. For one request at a time, Qwen3-30B-A3B decoded at 61.8 tok/s against 28.4 for the dense Qwen3-8B ([Chapter 02](../02-memory-bandwidth-and-speed/#the-same-two-models-under-load)). It reads only part of its weights for each token, so a bigger model is also the faster one. It needs about 17 GB for the weights alone, so on a 16 GB Mac it won't fit. There, use a dense model of 8B or smaller.

### One Mac for a small team

The choice can flip. With 8 requests at once, the dense 8B gave 186.9 tok/s in total and the 30B mixture-of-experts model 133.5. With 32, it was 495.0 against 185.0. But the 8B model above failed far more of the [coding tasks](coding-assistant/#does-the-code-work) than the larger ones did. So pick by the task first. If a small model does it well, as the 4B model did with [invoices](clean-records/), batching makes one Mac go a long way. If it doesn't, plan for a bigger Mac, and size it with [Chapter 07](../07-choosing-where-a-model-runs/#recipe-1-size-a-shared-mac-for-a-team). Either way, put sign-in and access control in front of `mlx_lm server`.

### Fine-tuning on your own data

Try the prompt first. In the [invoice example](clean-records/#let-the-model-copy-and-the-code-calculate), a better prompt took one model from 62 right to 198 out of 200, with no training. Fine-tune when the problem is a format or a habit that prompting can't hold. It's cheap to try: in [Chapter 03](../03-mlx-and-fine-tuning/#recipe-2-qlora-on-wikisql), about 40 seconds of training took a 0.5B model from 0 to 44 exact answers out of 100.

Then keep the adapter separate, on the base it was trained on, or fuse it into the 16-bit original. Fused back into its 4-bit base, the same fine-tune scored 0. Test again after every conversion.

### A model inside a Mac app

Start with Apple's on-device model through the Foundation Models framework. There's nothing to ship, and it may be enough. If you need your own language model, fine-tune it in MLX, fuse it into 16-bit, and export that folder to Core AI. [Chapter 06](../06-conversions/#recipe-4-an-mlx-fine-tune-into-core-ai) does this without any PyTorch code. At 4-bit, Core AI decoded a 0.5B model at 255.6 tok/s, against 317.4 in MLX, from files of nearly the same size. It also needed a few seconds to get ready the first time, so load the model before the user asks for something.

### A model that runs all day on battery

For small, fixed-shape work, use Core ML and the Neural Engine. In [Chapter 08](../08-neural-engine/#results-on-the-m5), one embedding took 19.4 mJ there and 57.0 mJ on the GPU, and the Neural Engine was faster too. Keep each call at 256 tokens or fewer in total. Core AI can use the Neural Engine too, but only from macOS 27.3 in those tests, and it used more energy than Core ML.

Then measure the whole chip. In the [detection example](object-detection/#what-the-numbers-show), two operations that Core ML had moved to the CPU raised the total from about 1 W to 8 W. Battery life itself wasn't measured.

### Building on a Mac, deploying to NVIDIA servers

Stay in PyTorch, and use its MPS backend on the Mac. The same code then runs on both. MLX's lead in decode was about a third on a 0.5B model but only 7% to 12% on an 8B model at the same precision ([Chapter 04](../04-mlx-vs-pytorch-mps/#recipe-the-same-comparison-at-8b)), so a second codebase rarely pays for itself. Two things to watch: operations that fall back to the CPU, which PyTorch warns about only once, and outputs that differ in the last digits. Compare logits within a tolerance, not text. And do the speed tests on the server's own hardware, because a Mac can't predict them.

### When a Mac is the wrong tool

Choose something else when:

- Hundreds or thousands of people use the model at once. The base M5 has 153 GB/s of memory bandwidth, and an H100 about 3.35 TB/s.
- You're training a large model, not adapting a small one. On a 32 GB Mac, LoRA on an 8B model peaked at 20.3 GB. At about 14B, the 16-bit weights alone don't fit.
- The model doesn't fit. A 70B model at 4-bit is about 39 GB, so it needs a 64 GB Mac or larger. Check with [`can_it_run.py`](../07-choosing-where-a-model-runs/#recipe-3-can-a-new-model-run-on-my-mac) before you download.
- The task needs the best model there is, and your data is allowed to leave. Then use a hosted one. A router can keep the sensitive part on the Mac and send the rest ([Chapter 07](../07-choosing-where-a-model-runs/#putting-the-places-together-with-a-router)).

## What the examples have in common

- In three of the four, the first attempt looked fine and wasn't. A square input, a model with two steps on the wrong unit, a prompt that asked for too much, a test with questions in the documents' own words: each one seemed reasonable until it was measured.
- How the work was set up mattered as much as the model. The input shape, the prompt, the order of the text and the wording of a question changed the results more than a step up in model size often did.
- Let plain code do what plain code can: sums, dates, checks and tests. Let the model do the reading and the writing.
- Measure the failures that nobody would notice. Those are wrong records that pass, late frames, and confident answers without a source.

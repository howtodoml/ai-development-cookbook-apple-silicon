# A coding assistant that runs on your Mac

An example from [Chapter 09](../).

You want help with code that can't go to a cloud service. An editor plug-in can talk to a model served on the same Mac. Two things decide whether you'll keep using it: how long you wait, and whether the code works.

The Python script is in the [`python`](python/) folder. Run the commands on this page from there, unless the text says otherwise. [The same job in Swift](#the-same-job-in-swift) is in [`swift`](swift/).

All numbers come from the M5 MacBook Pro described in [Chapter 00](../../00-about-this-book/) (base M5, 32 GB, 153 GB/s, macOS 27.2.1). The Swift section was run on macOS 27.3.

## The set-up

[`code_assistant.py`](python/code_assistant.py) starts `mlx_lm server` with a model and measures both.

For the wait, it sends three files from Python's standard library, each with a question. It times the first token of four requests: a file the server hasn't seen, a follow-up question, the same question after a small edit near the end of the file, and the same question after an edit on its first line.

For the code, it asks for ten small functions and runs each answer against tests. It runs code a model wrote, with a time limit but no sandbox, so read the tasks first. `--only wait` skips them.

```
source ~/.venvs/mlx/bin/activate
python code_assistant.py --model mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit
python code_assistant.py --model mlx-community/Qwen3.6-35B-A3B-4bit
```

The first model is a download of about 17 GB and the second about 20 GB. Decoding is greedy, and thinking is switched off, so every answer starts at once.

## How long you wait

The wait for the first token, the median of three runs:

| Model, 4-bit | File | New file | Follow-up | Edit near the end | Edit on line 1 |
|---|---|---:|---:|---:|---:|
| Qwen3-8B | 475 lines | 5.3 s | 0.3 s | 0.3 s | 5.3 s |
| | 2,789 lines | 36.3 s | 0.7 s | 0.8 s | 36.2 s |
| Qwen3-Coder-30B-A3B | 475 lines | 3.7 s | 0.2 s | 0.3 s | 3.6 s |
| | 2,789 lines | 31.2 s | 0.5 s | 0.7 s | 30.8 s |
| Qwen3.6-35B-A3B | 475 lines | 3.7 s | 0.2 s | 3.2 s | 3.2 s |
| | 2,789 lines | 20.6 s | 0.3 s | 18.5 s | 18.9 s |

The small file is `textwrap.py`, about 4,400 tokens. The large one is `argparse.py`, 21,000 to 23,000 tokens depending on the model. A third file of 527 lines gave times close to the first.

- The first question about a large file is slow with every model. Reading the prompt is limited by compute, and 20,000 tokens is a lot of it.
- After that, the server remembers. It keeps the KV cache of recent chats and reads only what's new, so a follow-up took under a second everywhere.
- An edit throws away everything after it. The server can reuse a prompt only up to the first difference. Change the first line, and the whole file is read again.
- Qwen3.6 can't reuse part of a file at all. Most of its layers keep a small running state instead of a full KV cache, like Qwen3.5-9B in [Chapter 05](../../05-model-formats/#reading-the-architecture-qwen35-9b). A running state can't be wound back to an earlier point, so mlx-lm starts again after any edit. A follow-up only adds to the end, so that still works. The [Swift version](#going-back-with-a-hybrid-model) gets around this.

## Does the code work?

| Model, 4-bit | Tasks passed, of 10 | Decode, 475-line file | Decode, 2,789-line file |
|---|---:|---:|---:|
| Qwen3-8B | 2 | 25.7 tok/s | 16.9 tok/s |
| Qwen3-Coder-30B-A3B | 6 | 48.2 tok/s | 27.5 tok/s |
| Qwen3.6-35B-A3B | 9 | 57.3 tok/s | 44.5 tok/s |

Ten tasks, run once, is a check and not a benchmark. The gap between 2 and 9 is still hard to miss. The tasks are strict about edge cases, which is where the 8B model failed: its answers looked right and broke on the details. Qwen3.6's one failure was a small slip, converting `1h` to a number without removing the `h`. Let the model think first and the scores may rise, but so will the wait. That wasn't tested.

## The same job in Swift

A coding tool written in Swift can run the model itself, with no server. The package in [`swift`](swift/) is a chat about one code file, using [MLX Swift LM](https://github.com/ml-explore/mlx-swift-lm). It does the main job only: the ten coding tasks stay in Python.

It needs Xcode and the Metal Toolchain, as in [the records example](../clean-records/#the-same-job-in-swift), which also explains the options below. Build it from the `swift` folder:

```
xcodebuild build -scheme CodeChat -configuration Release -destination 'platform=macOS' -derivedDataPath .build/xcode -skipMacroValidation -skipPackagePluginValidation
```

Then chat about a file, still from the `swift` folder:

```
.build/xcode/Build/Products/Release/CodeChat ~/project/parser.py --model mlx-community/Qwen3.6-35B-A3B-4bit
```

Type a question and press Return. You can edit the file in your editor between questions, and the next question uses the new text. After each answer, the tool prints the wait and how many tokens it had to read.

### Going back with a hybrid model

The package has a class for chats, `ChatSession`, that keeps the KV cache between questions. Its `fork` method starts a new chat on the same cache, which suits an edited file. With Qwen3-Coder that's all you need.

With Qwen3.6 it reread the whole file for every question, even a follow-up. The prompt ends with a few tokens that switch thinking off, and the next turn leaves them out. So the new prompt differs from the old one just before the answer, and the model's running state can't be wound back even that far.

[`PromptReader.swift`](swift/Sources/CodeChat/PromptReader.swift) gets around this. It reads the prompt 2,048 tokens at a time, and after each step it saves a copy of the layers that can't be wound back. It saves one more copy 16 tokens from the end. After an edit, it goes back to the nearest copy before the change and reads on from there. The layers with a normal KV cache need no copies, because dropping their newest tokens is enough.

### The wait in Swift

These runs are from one session on macOS 27.3, with the 2,789-line file. Each figure is the median of three. Python and the tool's own way were each run twice:

| Model, 4-bit | How it reuses the file | New file | Follow-up | Edit near the end | Edit on line 1 |
|---|---|---:|---:|---:|---:|
| Qwen3.6-35B-A3B | Swift, saved copies | 20.6, 20.4 s | 0.3, 0.3 s | 0.6, 0.6 s | 20.7, 20.3 s |
| | Swift, `ChatSession` | 18.5 s | 18.5 s | 18.5 s | 18.5 s |
| | Python, `mlx_lm server` | 22.6, 22.7 s | 0.3, 0.3 s | 20.3, 19.6 s | 20.8, 19.8 s |
| Qwen3-Coder-30B-A3B | Swift, saved copies | 26.5, 26.5 s | 0.3, 0.3 s | 0.6, 0.6 s | 26.6, 26.5 s |
| | Swift, `ChatSession` | 26.8 s | 0.3 s | 0.5 s | 27.0 s |
| | Python, `mlx_lm server` | 32.5, 32.3 s | 0.5, 0.5 s | 0.7, 0.7 s | 32.1, 31.9 s |

To repeat them, write the requests from the `python` folder, time them in Swift, and add up the results:

```
python code_assistant.py --write requests.json
../swift/.build/xcode/Build/Products/Release/CodeChat --requests requests.json --model mlx-community/Qwen3.6-35B-A3B-4bit --out results.json
python code_assistant.py --score results.json
```

Add `--reuse session` to the second command to use `ChatSession`. For the Python rows, run `code_assistant.py` with `--only wait`.

- Saved copies remove the long wait after an edit. With Qwen3.6, an edit near the end went from about 20 seconds to 0.6. Only 261 of the 22,789 tokens were read again.
- The wait depends on where the edit is. A copy can be up to 2,048 tokens before the change, and everything after the change is read again as well. An edit on line 1 still means the whole file.
- The copies cost a little time and almost no memory. Reading the large file took about 10% longer than with `ChatSession`. Why it's that much wasn't traced. Peak memory was 22.3 GB both ways.
- Going back didn't make the answers worse here. After each of the nine edits near the end, in all three files, Qwen3.6 named the same method as `ChatSession`, which had read the whole file again. Seven of the nine answers were word for word the same.
- With Qwen3-Coder, the two ways in Swift were close, so use `ChatSession`. It's less code.
- Swift read a new file faster than the Python server did: by about a tenth with Qwen3.6 and a fifth with Qwen3-Coder. The cause wasn't traced. The server also does more, such as keeping several chats at once. This tool keeps one.

## Recommendation

- On a 32 GB Mac, start with Qwen3.6-35B-A3B. It wrote the best code here and decoded fastest. With files of about 500 lines, rereading after an edit costs 3 to 4 seconds.
- If you work in files of thousands of lines and ask between small edits, Qwen3-Coder-30B-A3B will feel much quicker with `mlx_lm server`: 0.7 s against 18.5 s.
- If you're building your own tool, save copies of the running state as the Swift version does. Then Qwen3.6 is quick after an edit near the end too. Editing near the top is slow with every model.
- Don't count on Qwen3-8B for careful code. With thinking off, it passed 2 of the 10 tasks. Keep it for questions and small edits.
- Send the function you're working on, not the whole file, when that's enough. It's the largest saving with any model.
- Put what changes last. If your plug-in lets you choose the order, keep instructions and reference files first and the file you're editing at the end.
- Limit what the server remembers. By default it keeps up to 10 saved prompts, whatever their size. For the Coder model, one chat about the large file takes about 2 GB. The script sets `--prompt-cache-bytes 6GB`, which leaves room on a 32 GB Mac.
- Run the code before you trust it. Every failure above was code that looked finished.

## Sources

- mlx-swift-lm 3.33.0, package source, on `ChatSession` and what its caches can undo.
- mlx-lm 0.32.2, `mlx_lm/server.py` and `mlx_lm/models/cache.py` (`LRUPromptCache`).
- mlx-community, [Qwen3-Coder-30B-A3B-Instruct-4bit](https://huggingface.co/mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit) and [Qwen3.6-35B-A3B-4bit](https://huggingface.co/mlx-community/Qwen3.6-35B-A3B-4bit).

# 09 Worked problems

The earlier chapters measure one thing at a time. This one starts from a problem, builds something small that handles it on one Mac, measures it, and ends with a recommendation.

Four problems are worked in full:

| Problem | What limits it | Script |
|---|---|---|
| [Ask questions about a private folder](#problem-ask-questions-about-a-private-folder) | Finding the right passage | `ask_folder.py` |
| [A coding assistant that runs on your Mac](#problem-a-coding-assistant-that-runs-on-your-mac) | The wait on large files | `code_assistant.py` |
| [Turn messy messages into clean records](#problem-turn-messy-messages-into-clean-records) | Knowing which records to trust | `extract_records.py` |
| [Detect objects at 150 frames per second](#problem-detect-objects-at-150-frames-per-second) | 6.67 ms for each frame | `detect_stream.py` |

[Seven shorter answers](#short-answers-to-other-problems) follow, based on measurements from the rest of the book.

All numbers come from the M5 MacBook Pro described in [Chapter 00](../00-about-this-book/) (base M5, 32 GB, 153 GB/s, macOS 27.2.1).

## Problem: ask questions about a private folder

Contracts, manuals, meeting notes: you have a folder of documents that shouldn't be uploaded anywhere, and you want to ask it questions. The usual answer is retrieval-augmented generation (RAG). Split the documents into passages, find the few that fit the question, and give only those to a model.

Two choices matter: how to search, and how much to hand over. A model with a long context raises a third option. Skip the search, and put the whole folder in the prompt.

### The set-up

[`ask_folder.py`](ask_folder.py) does the whole job for a folder of Markdown files. It splits each file at its headings, into passages of up to 180 words. It searches in two ways: by shared words (BM25), and by meaning, with the bge-base embedding model from [Chapter 08](../08-neural-engine/). By default it merges the two rankings. The model has to name the passage it used, or say that the answer isn't there.

```
source ~/.venvs/mlx/bin/activate
python ask_folder.py ~/notes --model mlx-community/Qwen3.6-35B-A3B-4bit --top 12 --ask "When does the lease end?"
```

The built-in test uses this book as the folder: chapters 00 to 08, the glossary and the front page. These runs used the text as it stood at commit `f27424c`: 28,867 words in 232 passages. It asks 24 questions the book answers and 6 it doesn't.

```
python ask_folder.py ../.. --test search
python ask_folder.py ../.. --test answers --model mlx-community/Qwen3.6-35B-A3B-4bit --top 12
```

The book has grown since, and that moves the results. Two questions now have a second right answer, because Chapter 08 also covers Core AI on macOS 27.3: which unit Core AI used, and where the GPU overtakes. The answer key fits only the old text. On a later version, with 245 passages, word search on the plain wording found 14 in the first 12 instead of 16, and no code had changed. To repeat the runs here, check out the old text beside the new and test on that:

```
git worktree add ../../../cookbook-f27424c f27424c
python ask_folder.py ../../../cookbook-f27424c --test search
```

The first line it prints should give the fingerprint `cba40d68a783`, which means the same passages in the same order.

Each of the 24 questions comes in two wordings. One uses the book's own terms: "At what sequence length does the GPU overtake the Neural Engine for one sentence?" The other is how someone might ask without knowing them: "How long can the text get before the low-power chip stops being the fastest?"

### Finding the right passage

How often a passage with the answer was among the first 6 or 12, out of 24 questions:

| Search | Book's wording, first 6 | first 12 | Plain wording, first 6 | first 12 |
|---|---:|---:|---:|---:|
| By shared words | 23 | 23 | 11 | 16 |
| By meaning | 22 | 22 | 18 | 21 |
| Both, merged | 22 | 23 | 17 | 20 |

With the right terms, plain word search is as good as anything and needs no model. Without them, it falls apart, and searching by meaning holds up much better. Merging the two is a safe default when you can't tell how people will ask.

The test nearly missed this. The first version had only the book's wording, because its questions were written with the chapters open. Word search scored 23 out of 24, and looked like all anyone would need.

### Answering

These runs used the plain wording and merged search. "Right" means the answer contains the value or term asked for. "Wrong" means it gave something else, or left the value out. "Refused" means it said the answer wasn't in the documents, though it was.

| Model, 4-bit | Given | Passage found | Right | Wrong | Refused | Median wait |
|---|---|---:|---:|---:|---:|---:|
| Qwen3-4B | 6 passages | 17 | 13 | 8 | 3 | 0.9 s |
| Qwen3-4B | 12 passages | 20 | 15 | 7 | 2 | 2.0 s |
| Qwen3-8B | 12 passages | 20 | 11 | 9 | 4 | 3.6 s |
| Qwen3.6-35B-A3B | 6 passages | 17 | 17 | 2 | 5 | 1.1 s |
| Qwen3.6-35B-A3B | 12 passages | 20 | 18 | 2 | 4 | 2.2 s |
| Qwen3.6-35B-A3B | the whole folder | 24 | 17 | 2 | 5 | 0.2 s, after 62 s once |

Then two things were changed, one at a time, with 12 passages:

| Model, 4-bit | Change | Passage found | Right | Wrong | Refused |
|---|---|---:|---:|---:|---:|
| Qwen3-4B | The model rewrites the question first | 21 | 14 | 8 | 2 |
| Qwen3-4B | The question uses the book's wording | 23 | 19 | 5 | 0 |
| Qwen3.6-35B-A3B | The model rewrites the question first | 22 | 20 | 1 | 3 |
| Qwen3.6-35B-A3B | The question uses the book's wording | 23 | 23 | 1 | 0 |

### What the numbers show

- The wording of the question mattered most. Given the book's terms, Qwen3.6 answered 23 of 24, and named a passage that holds the answer every time. In plain words it answered 18.
- Giving the model everything didn't help. With the whole folder in the prompt, the right passage was always there, and Qwen3.6 still answered 17. It was wrong twice, the same as with 12 passages, and it said the answer wasn't there five times when it was.
- The whole folder is quick after the first read. Those 60,000 tokens took 62 seconds once, and then each question took 0.2 s, because the script keeps the KV cache.
- Rewriting the question is no cure. With `--rewrite`, the model sees the folder's headings and puts the question in their terms. It helped Qwen3.6 by two questions and cost another 2.4 s. The 4B model got one fewer right, and started answering questions the book doesn't cover.
- Saying "not here" worked. Without rewriting, every run refused all 6 questions that the book doesn't answer. Wrong answers came on questions it does cover, when the model picked up the wrong passage or the wrong number.
- Qwen3-8B did worse than the 4B model, and took longer.

This is a small test. A difference of one or two questions means little. The answers are scored by pattern, and the patterns were changed twice after the runs. First a few were loosened, because correct answers had been marked wrong. Then they were tightened, because an answer could pass by naming a setting without its value, and a refusal in the model's own words counted as a wrong answer. Each time, every saved answer was scored again. The second change moved Qwen3-8B from 13 right to 11, and no other model's count of right answers changed. `--test scoring` checks the patterns against made-up right and wrong answers.

A pattern still can't judge a whole sentence. One of the 23 answers counted as right in the last row gives the right time for the Neural Engine, then adds a rate that belongs to a different test. So read the answers as well as the score. `--out` saves them all.

### Recommendation

- Use Qwen3.6-35B-A3B with 12 passages and merged search. Peak memory was 21.3 GB. It gave the most right answers in every comparison here, though this is still a small test on one set of documents. On a 16 GB Mac, use Qwen3-4B, which peaked at 3.5 GB, and check its answers more carefully.
- Show the passage next to the answer. It's how people catch the wrong ones, and it teaches them the terms that make the next question work.
- Add the words people really use to the documents. A short glossary or a list of synonyms in the folder gives the search something to match.
- If the right passage often isn't found, two common next steps are to let neighbouring passages overlap, and to have a second model re-rank the first 20 or 30. Neither was tested here.
- Put the whole folder in the prompt only if it's small and you have many questions about it in one sitting.
- Write your test questions without looking at the documents. Better still, collect them from the people who'll use it.

## Problem: a coding assistant that runs on your Mac

You want help with code that can't go to a cloud service. An editor plug-in can talk to a model served on the same Mac. Two things decide whether you'll keep using it: how long you wait, and whether the code works.

### The set-up

[`code_assistant.py`](code_assistant.py) starts `mlx_lm server` with a model and measures both.

For the wait, it sends three files from Python's standard library, each with a question. It times the first token of four requests: a file the server hasn't seen, a follow-up question, the same question after a small edit near the end of the file, and the same question after an edit on its first line.

For the code, it asks for ten small functions and runs each answer against tests. It runs code a model wrote, with a time limit but no sandbox, so read the tasks first. `--only wait` skips them.

```
source ~/.venvs/mlx/bin/activate
python code_assistant.py --model mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit
python code_assistant.py --model mlx-community/Qwen3.6-35B-A3B-4bit
```

The first model is a download of about 17 GB and the second about 20 GB. Decoding is greedy, and thinking is switched off, so every answer starts at once.

### How long you wait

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
- Qwen3.6 can't reuse part of a file at all. Most of its layers keep a small running state instead of a full KV cache, like Qwen3.5-9B in [Chapter 05](../05-model-formats/#reading-the-architecture-qwen35-9b). A running state can't be wound back to an earlier point, so mlx-lm starts again after any edit. A follow-up only adds to the end, so that still works.

### Does the code work?

| Model, 4-bit | Tasks passed, of 10 | Decode, 475-line file | Decode, 2,789-line file |
|---|---:|---:|---:|
| Qwen3-8B | 2 | 25.7 tok/s | 16.9 tok/s |
| Qwen3-Coder-30B-A3B | 6 | 48.2 tok/s | 27.5 tok/s |
| Qwen3.6-35B-A3B | 9 | 57.3 tok/s | 44.5 tok/s |

Ten tasks, run once, is a check and not a benchmark. The gap between 2 and 9 is still hard to miss. The tasks are strict about edge cases, which is where the 8B model failed: its answers looked right and broke on the details. Qwen3.6's one failure was a small slip, converting `1h` to a number without removing the `h`. Let the model think first and the scores may rise, but so will the wait. That wasn't tested.

### Recommendation

- On a 32 GB Mac, start with Qwen3.6-35B-A3B. It wrote the best code here and decoded fastest. With files of about 500 lines, rereading after an edit costs 3 to 4 seconds.
- If you work in files of thousands of lines and ask between small edits, Qwen3-Coder-30B-A3B will feel much quicker: 0.7 s against 18.5 s.
- Don't count on Qwen3-8B for careful code. With thinking off, it passed 2 of the 10 tasks. Keep it for questions and small edits.
- Send the function you're working on, not the whole file, when that's enough. It's the largest saving with any model.
- Put what changes last. If your plug-in lets you choose the order, keep instructions and reference files first and the file you're editing at the end.
- Limit what the server remembers. By default it keeps up to 10 saved prompts, whatever their size. For the Coder model, one chat about the large file takes about 2 GB. The script sets `--prompt-cache-bytes 6GB`, which leaves room on a 32 GB Mac.
- Run the code before you trust it. Every failure above was code that looked finished.

## Problem: turn messy messages into clean records

Invoices arrive as emails, forwarded threads, scans and quick notes. Someone has to type the supplier, the numbers, the dates and the amounts into a system. The messages can't leave the building, and nobody needs the answer within a second. A Mac can work through them overnight.

Speed is the easy part. The hard part is knowing which records to trust.

### The set-up

[`extract_records.py`](extract_records.py) makes up 200 invoice messages in four styles, from a fixed seed. So the right answer to every field is known, and no real data is involved. About half mention an older invoice as well, as a trap. Look at a few first:

```
python extract_records.py --show 3
```

Each message goes to a local model, which answers in JSON. Then plain code checks the record against its own message:

- Do the subtotal and the tax add up to the total?
- Does every name, number, amount and date appear in the message, as a whole?
- Is there a payment term, and is the due date after the invoice date?

A record that fails any check goes to a person. The checks never see the right answers, so they'd work the same on real messages.

That gives three numbers to watch: how many records were right, how many went to a person, and how many were wrong but passed. The last one matters most, because nobody will look at those.

Run it from the MLX environment in [Chapter 00](../00-about-this-book/):

```
source ~/.venvs/mlx/bin/activate
python extract_records.py --model mlx-community/Qwen3-4B-4bit --seed 8 --ask fill
python extract_records.py --model mlx-community/Qwen3-4B-4bit --seed 8 --ask copy
```

### Let the model copy and the code calculate

The first prompt (`--ask fill`) asked the model to write each date as YYYY-MM-DD, and to sort the payment terms into either a due date or a number of days. The models read the messages well and broke that rule often. Given "payment within 30 days", they filled in the days and then worked out a due date too, sometimes the wrong one.

The second prompt (`--ask copy`) asks for less. The model copies the invoice date and the payment terms as they're written. A few lines of Python turn those words into dates.

The second prompt and the final checks were written after looking at mistakes on one set of messages (`--seed 7`). The results below are from a new set (`--seed 8`), with 200 messages and 32 at a time:

| Model, 4-bit | Prompt | Fully right | Sent to a person | Wrong but passed | Records per hour |
|---|---|---:|---:|---:|---:|
| Qwen3-0.6B | fill | 29 | 167 | 4 | 17,758 |
| Qwen3-0.6B | copy | 94 | 95 | 11 | 18,767 |
| Qwen3-4B | fill | 62 | 138 | 0 | 6,961 |
| Qwen3-4B | copy | 198 | 2 | 0 | 7,727 |
| Qwen3-8B | fill | 121 | 79 | 0 | 4,573 |
| Qwen3-8B | copy | 189 | 11 | 0 | 5,032 |
| Qwen3-30B-A3B | fill | 83 | 117 | 0 | 3,509 |
| Qwen3-30B-A3B | copy | 198 | 0 | 2 | 3,757 |

### What the numbers show

- The prompt mattered more than the model. Changing the prompt took the 4B model from 62 right to 198. With the first prompt, no model got past 121.
- Bigger wasn't better here. The 4B model matched the 30B one on accuracy at twice the speed. The 8B model's misses were nearly all one habit: it wrote `1211` where the message said `PO-1211`.
- The checks caught nearly everything from the three larger models. With the second prompt, 2 wrong records out of 600 got through. Both put a person's name in front of the supplier, as in "Rosa (Juniper Logistics Co.)", which is in the message word for word. A check against your own supplier list would catch that kind of error.
- No right record was ever sent to a person. These messages use only a few date and number formats, though. Real ones will have forms the checks don't know.
- The 0.6B model is too small for this job. It was the fastest, but half its records needed a person, and 11 wrong ones got through.
- Batching is what makes it an overnight job. In an earlier session with the first prompt, the 8B model did 767 records an hour one at a time and 4,709 an hour at 32 at a time, 6.1 times more. The 30B mixture-of-experts model was slower than the dense 8B in a batch, as in [Chapter 02](../02-memory-bandwidth-and-speed/#the-same-two-models-under-load).

### Recommendation

- Start with a 4B model at 4-bit and 32 messages at a time. At 7,727 an hour, eight hours is about 60,000 short messages. Peak memory was 10.9 GB.
- Ask the model to find and copy. Do sums, dates and lookups in code.
- Forcing the output to fit a schema is worth having if your tools offer it, such as guided generation in Apple's Foundation Models framework. It prevents broken JSON and missing fields. It can't tell you that a value is wrong, so keep the checks. With the second prompt, the three larger models returned usable JSON all 600 times anyway.
- Write the checks before you tune the prompt. They tell you which records to trust, and they go on working after you change the model.
- Count the wrong records that passed, on messages you've labelled by hand. Use a fresh set after every change, or you'll be measuring how well you fixed the old one.
- These messages are tidier than real ones. Expect lower scores, and more records sent to a person, on your own.

## Problem: detect objects at 150 frames per second

A fast camera watches something that doesn't wait, such as parts on a belt or a ball in flight. It sends 150 Full HD frames a second. Each one needs boxes around the objects in it, and no frame should be skipped.

That's a deadline, not a speed target. A new frame arrives every 6.67 ms. If the work takes longer than that on average, frames pile up and some have to be thrown away. If it's fast enough on average but sometimes stalls, the results come late.

### The model

The detector is [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX), in two sizes. Its code and weights are under the Apache 2.0 licence. Check the licence before you pick a detector: some popular ones use the AGPL, which can put conditions on the product you build around them.

| Model | Parameters | Input it's scored at | COCO accuracy (mAP) |
|---|---:|---|---:|
| YOLOX-Tiny | 5.06M | 416 × 416 | 32.8 |
| YOLOX-S | 9.0M | 640 × 640 | 40.5 |

The accuracy figures are the authors' own. Both models know the 80 everyday classes in the COCO dataset, such as person, car, dog and sports ball.

### Don't send the model padding

YOLOX is scored on a square input. A Full HD frame is 16:9, so fitting it into a square leaves grey bars over 44% of the input. The model spends as much work on a grey bar as on the picture.

YOLOX is built from convolutions, so it takes any size whose sides are multiples of 32. A 640 × 384 input shows the same picture at the same scale as 640 × 640, with 40% less area. For Tiny, 416 × 256 replaces 416 × 416.

### Run it

[`detect_stream.py`](detect_stream.py) converts the model to Core ML and then plays a camera. Frames come due on a clock, whether or not the last one is finished. Up to three can wait. After that, the oldest is dropped.

It uses the Core ML environment from [Chapter 08](../08-neural-engine/#what-you-need), with a few more packages. If you made that environment from `requirements/coreml.txt`, they're already there:

```
uv pip install --python ~/.venvs/coreml/bin/python torch==2.7.0 torchvision==0.22.0 opencv-python-headless pillow loguru tabulate psutil pycocotools
git clone https://github.com/Megvii-BaseDetection/YOLOX.git ~/detect/YOLOX
git -C ~/detect/YOLOX checkout 6ddff4824372906469a7fae2dc3206c7aa4bbaee
source ~/.venvs/coreml/bin/activate
```

Git may warn that two paths in YOLOX have collided. They're two Android demo files whose names differ only in capital letters, and nothing here uses them.

Convert a model once, then run it on each unit:

```
python detect_stream.py --dir ~/detect --yolox ~/detect/YOLOX --convert --model yolox_s --size 640x384
python detect_stream.py --dir ~/detect --yolox ~/detect/YOLOX --model yolox_s --size 640x384 --units CPU_AND_GPU
python detect_stream.py --dir ~/detect --yolox ~/detect/YOLOX --model yolox_s --size 640x384 --units CPU_AND_GPU --fps 0 --seconds 10
```

The last command has no clock. It finds the top speed.

The frames are Full HD views that pan across one photo from the YOLOX repository. They're already in memory, as raw frames from a camera would be, so there's no video decoding in these times. Each step covers shrinking the frame, running the model and turning its output into boxes. Drawing the boxes isn't included.

### Top speed

| Model and input | Neural Engine | GPU |
|---|---:|---:|
| Tiny, 416 × 256 | 408 frames/s | 492 frames/s |
| Tiny, 416 × 416 | 216 | 396 |
| S, 640 × 384 | 153 | 296 |
| S, 640 × 640 | 81 | 198 |

Every figure includes the CPU work, which was about 0.3 ms a frame.

Removing the padding made the Neural Engine 1.9 times faster with both models. The GPU gained 1.2 times with Tiny and 1.5 times with S.

It didn't cost any detections in this test. Over 12 test frames, the PyTorch original found 36 objects with Tiny at both shapes, and 44 with S at both shapes. Core ML's 16-bit copy matched every one of them, with the same class and at least 90% overlap, on both units. One photo isn't an accuracy test, so check the wide shape on your own pictures.

### Holding 150 frames per second

Each row is 30 seconds, or 4,500 frames. The delay runs from the moment a frame is due to the moment its boxes are ready. Power is CPU, GPU and Neural Engine together, from `powermetrics`, as in [Chapter 08](../08-neural-engine/#recipe-4-measure-speed-and-power).

| Model and input | Unit | Dropped | Median delay | 99% within | Worst | Power |
|---|---|---:|---:|---:|---:|---:|
| Tiny, 416 × 256 | Neural Engine | 0 | 5.3 ms | 6.0 ms | 15.5 ms | 1.4 W |
| Tiny, 416 × 256 | GPU | 0 | 5.7 ms | 7.6 ms | 16.7 ms | 1.9 W |
| Tiny, 416 × 416 | Neural Engine | 0 | 5.9 ms | 6.6 ms | 25.6 ms | 3.1 W |
| Tiny, 416 × 416 | GPU | 4 | 6.0 ms | 8.9 ms | 27.4 ms | 2.6 W |
| S, 640 × 384 | Neural Engine | 1 | 6.6 ms | 24.8 ms | 27.4 ms | 8.0 W |
| S, 640 × 384 | GPU | 0 | 5.9 ms | 7.2 ms | 11.5 ms | 4.8 W |
| S, 640 × 640 | Neural Engine | 2,053 | 28.9 ms | 32.2 ms | 45.5 ms | 7.6 W |
| S, 640 × 640 | GPU | 0 | 6.1 ms | 7.0 ms | 18.4 ms | 11.8 W |

Three of these settings then ran for five minutes, 45,000 frames each:

| Model and input | Unit | Dropped | 99% within | Worst | Power |
|---|---|---:|---:|---:|---:|
| Tiny, 416 × 256 | Neural Engine | 4 | 6.0 ms | 34.9 ms | 2.4 W |
| S, 640 × 384 | GPU | 0 | 6.9 ms | 9.1 ms | 5.7 W |
| S, 640 × 640 | GPU | 0 | 7.1 ms | 17.3 ms | 11.9 W |

### What the numbers show

- A base M5 can keep up with this camera. Seven of the eight settings dropped 4 frames or fewer out of 4,500.
- A top speed just above the target isn't enough. S at 640 × 384 reaches 153 frames/s on the Neural Engine, 2% more than it needs. After any stall it catches up by only 3 frames a second, so 1% of its results took about 25 ms or more. The GPU has twice the speed it needs, so it recovers quickly.
- Faster hardware doesn't mean a shorter delay at a fixed rate. The GPU took about 3.1 ms for S at 640 × 384 when it ran flat out, and about 5.2 ms when it had to wait for each frame. It was probably running at a lower clock between frames. That wasn't checked.
- The Neural Engine didn't always use the least energy. It did for Tiny at 416 × 256. With Tiny at 416 × 416 and S at 640 × 384, the GPU used less. In the S run, the Neural Engine itself drew only 1.9 W, but the CPU drew 6.0 W. Count the whole chip, not one unit.
- Shrinking the frame isn't what keeps the CPU busy. S at 640 × 640 on the GPU does the same work on each frame, and its CPU drew 1.5 W. Having no pause between frames is part of it. In a later session, the same Neural Engine setting drew 6.0 W of CPU power at 150 frames/s, 4.3 W at 120 and 3.2 W at 100. That's still more than the GPU runs, and the rest wasn't traced.
- Heat wasn't a problem over five minutes. The delays stayed the same. Power varied more than speed: Tiny on the Neural Engine drew 1.4 W in the short run and 2.4 W in the long one, and the difference was in the CPU.
- A few stalls come from the rest of the system. The worst delay in the long Tiny run was 35 ms. A buffer of three frames covers 20 ms, so a few frames were lost.

The top speeds come from session 1 and everything at 150 frames/s from session 2. Session 1 ran all eight settings at 150 frames/s too, in the opposite order, with the same pattern: only S at 640 × 640 on the Neural Engine fell behind. Its delays and power aren't shown, because that version of the script kept a CPU core busy while it waited for frames.

### Recommendation

- Start with S at 640 × 384 on the GPU. It has twice the speed it needs, and it dropped no frames in five minutes. S also has the better published accuracy, but that was measured on square images, so check the wide shape on your own.
- If the GPU is busy with something else, or the Mac runs on battery, use Tiny at 416 × 256 on the Neural Engine. It has 2.7 times the speed it needs and drew the least power. Give it a buffer longer than three frames if none may be lost.
- Match the model's input to the shape of your camera before you try a smaller model. It's free speed.
- Leave room. In these runs, every setting with a top speed of at least 1.4 times the camera's rate kept 99% of its delays under 9 ms. Measure the slowest 1% of delays, not the average.
- In an app, write this part in Swift. The camera gives you a `CVPixelBuffer`, and Core ML can take one directly, so you skip the copies that Python makes. That should help the delay and the CPU power. It wasn't measured here.
- macOS isn't a real-time system. If a late result could hurt someone or break a machine, this isn't the right tool for that part of the job.

### Your own objects

COCO's 80 classes won't include your parts or your defects. For those, fine-tune the same model on your own labelled pictures. The YOLOX repository has a guide to [training on custom data](https://github.com/Megvii-BaseDetection/YOLOX/blob/main/docs/train_custom_data.md).

Changing the classes only changes the size of one small output layer at each scale, so the speeds above should hold. Accuracy is a separate question, and it depends on your pictures. Take them with the real camera, the real light and the real motion blur. That step wasn't tested for this book.

## Short answers to other problems

These seven don't need a new build. Each one rests on measurements in the earlier chapters or on the four problems above.

### A private chat assistant for one person

Use a mixture-of-experts model of about 30B at 4-bit, if you have 32 GB. For one request at a time, Qwen3-30B-A3B decoded at 61.8 tok/s against 28.4 for the dense Qwen3-8B ([Chapter 02](../02-memory-bandwidth-and-speed/#the-same-two-models-under-load)). It reads only part of its weights for each token, so a bigger model is also the faster one. It needs about 17 GB for the weights alone, so on a 16 GB Mac it won't fit. There, use a dense model of 8B or smaller.

### One Mac for a small team

The choice can flip. With 8 requests at once, the dense 8B gave 186.9 tok/s in total and the 30B mixture-of-experts model 133.5. With 32, it was 495.0 against 185.0. But the 8B model above failed far more of the coding tasks than the larger ones did. So pick by the task first. If a small model does it well, as the 4B model did with invoices, batching makes one Mac go a long way. If it doesn't, plan for a bigger Mac, and size it with [Chapter 07](../07-choosing-where-a-model-runs/#recipe-1-size-a-shared-mac-for-a-team). Either way, put sign-in and access control in front of `mlx_lm server`.

### Fine-tuning on your own data

Try the prompt first. On the invoices above, a better prompt took one model from 62 right to 198 out of 200, with no training. Fine-tune when the problem is a format or a habit that prompting can't hold. It's cheap to try: in [Chapter 03](../03-mlx-and-fine-tuning/#recipe-2-qlora-on-wikisql), about 40 seconds of training took a 0.5B model from 0 to 44 exact answers out of 100.

Then keep the adapter separate, on the base it was trained on, or fuse it into the 16-bit original. Fused back into its 4-bit base, the same fine-tune scored 0. Test again after every conversion.

### A model inside a Mac app

Start with Apple's on-device model through the Foundation Models framework. There's nothing to ship, and it may be enough. If you need your own language model, fine-tune it in MLX, fuse it into 16-bit, and export that folder to Core AI. [Chapter 06](../06-conversions/#recipe-4-an-mlx-fine-tune-into-core-ai) does this without any PyTorch code. At 4-bit, Core AI decoded a 0.5B model at 255.6 tok/s, against 317.4 in MLX, from files of nearly the same size. It also needed a few seconds to get ready the first time, so load the model before the user asks for something.

### A model that runs all day on battery

For small, fixed-shape work, use Core ML and the Neural Engine. In [Chapter 08](../08-neural-engine/#results-on-the-m5), one embedding took 19.4 mJ there and 57.0 mJ on the GPU, and the Neural Engine was faster too. Keep each call at 256 tokens or fewer in total. Core AI can use the Neural Engine too, but only from macOS 27.3 in those tests, and it used more energy than Core ML.

Then measure the whole chip. In the detection problem above, the Neural Engine drew little power itself, but a busy CPU could outweigh the saving. Battery life itself wasn't measured.

### Building on a Mac, deploying to NVIDIA servers

Stay in PyTorch, and use its MPS backend on the Mac. The same code then runs on both. MLX's lead in decode was about a third on a 0.5B model but only 7% to 12% on an 8B model at the same precision ([Chapter 04](../04-mlx-vs-pytorch-mps/#recipe-the-same-comparison-at-8b)), so a second codebase rarely pays for itself. Two things to watch: operations that fall back to the CPU, which PyTorch warns about only once, and outputs that differ in the last digits. Compare logits within a tolerance, not text. And do the speed tests on the server's own hardware, because a Mac can't predict them.

### When a Mac is the wrong tool

Choose something else when:

- Hundreds or thousands of people use the model at once. The base M5 has 153 GB/s of memory bandwidth, and an H100 about 3.35 TB/s.
- You're training a large model, not adapting a small one. On a 32 GB Mac, LoRA on an 8B model peaked at 20.3 GB. At about 14B, the 16-bit weights alone don't fit.
- The model doesn't fit. A 70B model at 4-bit is about 39 GB, so it needs a 64 GB Mac or larger. Check with [`can_it_run.py`](../07-choosing-where-a-model-runs/#recipe-3-can-a-new-model-run-on-my-mac) before you download.
- The task needs the best model there is, and your data is allowed to leave. Then use a hosted one. A router can keep the sensitive part on the Mac and send the rest ([Chapter 07](../07-choosing-where-a-model-runs/#putting-the-places-together-with-a-router)).

## What the problems have in common

- In three of the four, the first attempt looked fine and wasn't. A square input, a prompt that asked for too much, a test with questions in the documents' own words: each one seemed reasonable until it was measured.
- How the work was set up mattered as much as the model. The input shape, the prompt, the order of the text and the wording of a question changed the results more than a step up in model size often did.
- Let plain code do what plain code can: sums, dates, checks and tests. Let the model do the reading and the writing.
- Measure the failures that nobody would notice. Those are wrong records that pass, late frames, and confident answers without a source.

## Sources

- Ge and others, [YOLOX: Exceeding YOLO Series in 2021](https://arxiv.org/abs/2107.08430), and the [YOLOX repository](https://github.com/Megvii-BaseDetection/YOLOX).
- BAAI, [bge-base-en-v1.5 model card](https://huggingface.co/BAAI/bge-base-en-v1.5).
- mlx-lm 0.32.2, `mlx_lm/server.py` and `mlx_lm/models/cache.py` (`LRUPromptCache`).
- mlx-community, [Qwen3-Coder-30B-A3B-Instruct-4bit](https://huggingface.co/mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit) and [Qwen3.6-35B-A3B-4bit](https://huggingface.co/mlx-community/Qwen3.6-35B-A3B-4bit).

# Ask questions about a private folder

An example from [Chapter 09](../).

Contracts, manuals, meeting notes: you have a folder of documents that shouldn't be uploaded anywhere, and you want to ask it questions. The usual answer is retrieval-augmented generation (RAG). Split the documents into passages, find the few that fit the question, and give only those to a model.

Two choices matter: how to search, and how much to hand over. A model with a long context raises a third option. Skip the search, and put the whole folder in the prompt.

The Python script is in the [`python`](python/) folder. Run the commands on this page from there, unless the text says otherwise. [The same job in Swift](#the-same-job-in-swift) is in [`swift`](swift/).

All numbers come from the M5 MacBook Pro described in [Chapter 00](../../00-about-this-book/) (base M5, 32 GB, 153 GB/s, macOS 27.2.1). The Swift section was run on macOS 27.3.

## The set-up

[`ask_folder.py`](python/ask_folder.py) does the whole job for a folder of Markdown files. It splits each file at its headings, into passages of up to 180 words. It searches in two ways: by shared words (BM25), and by meaning, with the bge-base embedding model from [Chapter 08](../../08-neural-engine/). By default it merges the two rankings. The model has to name the passage it used, or say that the answer isn't there.

```
source ~/.venvs/mlx/bin/activate
python ask_folder.py ~/notes --model mlx-community/Qwen3.6-35B-A3B-4bit --top 12 --ask "When does the lease end?"
```

The built-in test uses this book as the folder: chapters 00 to 08, the glossary and the front page. These runs used the text as it stood at commit `f27424c`: 28,867 words in 232 passages. It asks 24 questions the book answers and 6 it doesn't.

```
python ask_folder.py ../../../.. --test search
python ask_folder.py ../../../.. --test answers --model mlx-community/Qwen3.6-35B-A3B-4bit --top 12
```

The book has grown since, and that moves the results. Two questions now have a second right answer, because Chapter 08 also covers Core AI on macOS 27.3: which unit Core AI used, and where the GPU overtakes. The answer key fits only the old text. On a later version, with 245 passages, word search on the plain wording found 14 in the first 12 instead of 16, and no code had changed. To repeat the runs here, check out the old text beside the new and test on that:

```
git worktree add ../../../../../cookbook-f27424c f27424c
python ask_folder.py ../../../../../cookbook-f27424c --test search
```

The first line it prints should give the fingerprint `cba40d68a783`, which means the same passages in the same order.

Each of the 24 questions comes in two wordings. One uses the book's own terms: "At what sequence length does the GPU overtake the Neural Engine for one sentence?" The other is how someone might ask without knowing them: "How long can the text get before the low-power chip stops being the fastest?"

## Finding the right passage

How often a passage with the answer was among the first 6 or 12, out of 24 questions:

| Search | Book's wording, first 6 | first 12 | Plain wording, first 6 | first 12 |
|---|---:|---:|---:|---:|
| By shared words | 23 | 23 | 11 | 16 |
| By meaning | 22 | 22 | 18 | 21 |
| Both, merged | 22 | 23 | 17 | 20 |

With the right terms, plain word search is as good as anything and needs no model. Without them, it falls apart, and searching by meaning holds up much better. Merging the two is a safe default when you can't tell how people will ask.

The test nearly missed this. The first version had only the book's wording, because its questions were written with the chapters open. Word search scored 23 out of 24, and looked like all anyone would need.

## Answering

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

## What the numbers show

- The wording of the question mattered most. Given the book's terms, Qwen3.6 answered 23 of 24, and named a passage that holds the answer every time. In plain words it answered 18.
- Giving the model everything didn't help. With the whole folder in the prompt, the right passage was always there, and Qwen3.6 still answered 17. It was wrong twice, the same as with 12 passages, and it said the answer wasn't there five times when it was.
- The whole folder is quick after the first read. Those 60,000 tokens took 62 seconds once, and then each question took 0.2 s, because the script keeps the KV cache.
- Rewriting the question is no cure. With `--rewrite`, the model sees the folder's headings and puts the question in their terms. It helped Qwen3.6 by two questions and cost another 2.4 s. The 4B model got one fewer right, and started answering questions the book doesn't cover.
- Saying "not here" worked. Without rewriting, every run refused all 6 questions that the book doesn't answer. Wrong answers came on questions it does cover, when the model picked up the wrong passage or the wrong number.
- Qwen3-8B did worse than the 4B model, and took longer.

This is a small test. A difference of one or two questions means little. The answers are scored by pattern, and the patterns were changed twice after the runs. First a few were loosened, because correct answers had been marked wrong. Then they were tightened, because an answer could pass by naming a setting without its value, and a refusal in the model's own words counted as a wrong answer. Each time, every saved answer was scored again. The second change moved Qwen3-8B from 13 right to 11, and no other model's count of right answers changed. `--test scoring` checks the patterns against made-up right and wrong answers.

A pattern still can't judge a whole sentence. One of the 23 answers counted as right in the last row gives the right time for the Neural Engine, then adds a rate that belongs to a different test. So read the answers as well as the score. `--out` saves them all.

## The same job in Swift

A Mac app that answers questions about its own documents would do this in Swift. The package in [`swift`](swift/) does the main job: it splits the folder, searches both ways, merges the rankings, and answers with the passage named. [MLX Swift LM](https://github.com/ml-explore/mlx-swift-lm) runs both the embedding model and the language model. Rewriting the question, and putting the whole folder in the prompt, are only in the Python script.

It needs Xcode and the Metal Toolchain, as in [the records example](../clean-records/#the-same-job-in-swift), which also explains the options below. Build it from the `swift` folder:

```
xcodebuild build -scheme AskFolder -configuration Release -destination 'platform=macOS' -derivedDataPath .build/xcode -skipMacroValidation -skipPackagePluginValidation
```

Then ask a question, still from the `swift` folder:

```
.build/xcode/Build/Products/Release/AskFolder ~/notes --model mlx-community/Qwen3.6-35B-A3B-4bit --top 12 --ask "When does the lease end?"
```

To run the test above, write out its questions from the `python` folder, answer them in Swift, and score the answers in Python:

```
python ask_folder.py --write questions.json
../swift/.build/xcode/Build/Products/Release/AskFolder ../../../../../cookbook-f27424c --questions questions.json --model mlx-community/Qwen3-4B-4bit --top 12 --out answers.json
python ask_folder.py ../../../../../cookbook-f27424c --score answers.json
```

Without `--model`, the Swift tool only searches, and `--score` reports where the right passages came.

These runs are from one session on macOS 27.3, on the same old text, with the plain wording, merged search and 12 passages. Each was run twice:

| Model, 4-bit | Language | Right | Wrong | Refused | Median wait | Peak memory |
|---|---|---:|---:|---:|---:|---:|
| Qwen3-4B | Swift | 15, 15 | 7, 7 | 2, 2 | 2.2 s, 2.2 s | 3.9 GB |
| Qwen3-4B | Python | 15, 15 | 7, 7 | 2, 2 | 2.0 s, 2.1 s | 3.5 GB |
| Qwen3.6-35B-A3B | Swift | 18, 18 | 3, 3 | 3, 3 | 2.3 s, 2.3 s | 21.8 GB |
| Qwen3.6-35B-A3B | Python | 18, 18 | 2, 2 | 4, 4 | 2.4 s, 2.3 s | 21.3 GB |

- The two do the same job equally well. They got the same number right with each model, and both refused all 6 questions that the book doesn't answer.
- The search matches. Both tools print the fingerprint `cba40d68a783`. Word search gave the same 12 passages in the same order for every question. Merged search did for 28 of the 30. Whichever way it searched, the first passage with the answer came at the same place in both languages.
- The few differences come from precision. On the M5, MLX runs 32-bit matrix operations at reduced precision by default ([Chapter 04](../../04-mlx-vs-pytorch-mps/#mlxs-32-bit-isnt-always-32-bit)). That moves the scores by a few parts in ten thousand, enough to swap passages that are almost tied. With `MLX_ENABLE_TF32=0` in front of the command, search by meaning gave the same 12 passages in the same order for all 60 questions, 30 in each wording. Getting the folder ready then took over 6 s instead of 2.9 s. The default is fine for this job.
- The answers aren't word for word the same. Each language repeated itself exactly on its second run, but only about two thirds of the answers had the same text in both. So compare scores between the two, not text.
- The Swift figure for memory includes the embedding model. The Python one doesn't, because there it runs in PyTorch, which MLX doesn't count.
- The folder was ready to search after about 2.9 s in Swift and 7.7 s in Python, which first has to load PyTorch. Both work out every vector again each time they start. An app would save the vectors and redo only the files that change.
- How much of the prompt is read at a time matters. MLX Swift LM reads 512 tokens at a time unless told otherwise, and mlx-lm reads 2,048. The Swift tool asks for 2,048. At 512, the median wait went from 2.3 to 2.9 s with Qwen3.6, and from 2.2 to 2.3 s with the 4B model. Peak memory with Qwen3.6 fell by about 1 GB.

## Recommendation

- Use Qwen3.6-35B-A3B with 12 passages and merged search. Peak memory was 21.3 GB. It gave the most right answers in every comparison here, though this is still a small test on one set of documents. On a 16 GB Mac, use Qwen3-4B, which peaked at 3.5 GB, and check its answers more carefully.
- Show the passage next to the answer. It's how people catch the wrong ones, and it teaches them the terms that make the next question work.
- Add the words people really use to the documents. A short glossary or a list of synonyms in the folder gives the search something to match.
- If the right passage often isn't found, two common next steps are to let neighbouring passages overlap, and to have a second model re-rank the first 20 or 30. Neither was tested here.
- In an app, use the Swift version. Questions come one at a time, so nothing is lost against Python.
- Put the whole folder in the prompt only if it's small and you have many questions about it in one sitting.
- Write your test questions without looking at the documents. Better still, collect them from the people who'll use it.

## Sources

- BAAI, [bge-base-en-v1.5 model card](https://huggingface.co/BAAI/bge-base-en-v1.5).
- mlx-swift-lm 3.33.0, package source, on how much of a prompt is read at a time.

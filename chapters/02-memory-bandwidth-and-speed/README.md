# 02 Memory bandwidth and speed

[Chapter 01](../01-concepts/) said decode speed is capped by memory bandwidth divided by the bytes of weights. This chapter checks that on a real machine. It runs Qwen3-8B at 4-bit on a base M5, measures prefill and decode, and compares the result with the ceiling. Then it does the same for a mixture-of-experts model, which reads only part of its weights per token, and serves both models to many requests at once. Last, it tries three ways to make decode faster.

## What you need

- The MLX environment from [Chapter 00](../00-about-this-book/). Homebrew's Python may have `mlx` without `mlx-lm`, so use a dedicated venv.
- About 5 GB of free disk for Recipes 1 to 3. Recipe 4 downloads about 17 GB more, and Recipe 5 about 6.5 GB.

```
source ~/.venvs/mlx/bin/activate
```

## Recipe 1: find your machine's numbers

Check the MLX version. It lives in `mlx.core`, not `mlx`:

```
python -c "import mlx.core as mx; print(mx.__version__)"
```

See how much memory macOS recommends for the GPU (its budget, as [Chapter 01](../01-concepts/#how-much-of-it-the-gpu-can-use) explains):

```
python -c "import mlx.core as mx; print(mx.device_info())"
sysctl iogpu.wired_limit_mb
```

On the M5 test machine:

| Setting | Value |
|---|---|
| `max_recommended_working_set_size` | 26,800,603,136 bytes (24.96 GiB, 78% of 32 GiB) |
| `iogpu.wired_limit_mb` | 0, which means the macOS default |
| GPU architecture | applegpu_g17g |

Then look up your chip's memory bandwidth in Apple's specifications. The base M5 has 153 GB/s.

## Recipe 2: work out the ceiling

Qwen3-8B has 8.19 billion parameters. At MLX 4-bit with a group size of 64, that's 4.5 bits per weight:

```
8.19 × 10⁹ × 4.5 ÷ 8 ≈ 4.6 GB of weights
```

On the M5:

```
153 GB/s ÷ 4.6 GB ≈ 33 tokens per second
```

That's the most decode can do, however fast the GPU cores are.

The chip tier matters more than the generation. Here's the same sum for an older chip with more bandwidth, next to the M5:

| | M1 Pro | M5 |
|---|---:|---:|
| Bandwidth | 200 GB/s | 153 GB/s |
| Decode ceiling, Qwen3-8B at 4-bit | about 43 tok/s | about 33 tok/s |

By this sum, the older M1 Pro should decode faster, because it has more bandwidth. The M5 should prefill faster, because of its GPU Neural Accelerators. The M1 Pro column is calculated only. Everything measured in this chapter comes from the M5.

## Recipe 3: measure it

A short prompt measures decode with almost no KV cache:

```
python -m mlx_lm generate --model mlx-community/Qwen3-8B-4bit --prompt "Explain unified memory in one paragraph." --max-tokens 250
```

A long prompt measures prefill properly and shows what a big KV cache does to decode. Put about 2,400 tokens of text in a file, then:

```
python -m mlx_lm generate --model mlx-community/Qwen3-8B-4bit --prompt "$(cat long_prompt.txt)" --max-tokens 128
```

`mlx_lm generate` prints the prompt speed, the generation speed and the peak memory at the end.

## Results on the M5

| Run | Prompt tokens/s | Generation tokens/s | Peak memory |
|---|---:|---:|---:|
| Short prompt (16 tokens), 250 generated | 16.1 | 27.5 | 4.72 GB |
| Long prompt (2,418 tokens), 128 generated | 912.6 | 24.8 | 5.48 GB |

## What the numbers show

Decode came close to the ceiling. The short run reached 27.5 tok/s, about 83% of the 33 tok/s ceiling. That's about 127 GB/s of effective bandwidth (27.5 × 4.6 GB).

Prefill ran about 37 times faster than decode in the long run: 912.6 against 24.8 tok/s. That's compute-bound against bandwidth-bound, side by side in one run.

Decode slowed by about 10% after the long prompt, from 27.5 to 24.8 tok/s. Every new token also reads the whole KV cache. Qwen3-8B has 36 layers, 8 KV heads and a head dimension of 128, so its cache is 2 × 36 × 8 × 128 × 2 = 147,456 bytes (144 KiB) per token. Across about 2,546 tokens that's about 0.38 GB. So each token read about 4.98 GB, not 4.6. At 24.8 tok/s that's about 123 GB/s of effective bandwidth, or 81% of the 153 GB/s. The extra bytes explain most of the slowdown: at the short run's 127 GB/s, 4.98 GB per token gives about 25.4 tok/s.

Peak memory matches the sizing rule. The long run's 5.48 GB is about 4.6 GB of weights, plus 0.38 GB of KV cache, plus working memory. The short run's 4.72 GB is close to the weights alone, because its cache is tiny.

Ignore the short run's prompt speed. At 16.1 tok/s on 16 tokens, it's mostly fixed start-up cost. Measure prefill with a long prompt.

Apple's own tests with MLX show the same split. On a 4,096-token prompt, Apple reports the M5's time to first token for Qwen3-8B at 4-bit as 3.97x faster than the M4's, while generation was only 1.24x faster. The M5 has 28% more bandwidth than the M4 (153 against 120 GB/s), so generation can only gain about that much. Prefill gains more, from the Neural Accelerators.

## Recipe 4: a mixture-of-experts model

In a mixture-of-experts (MoE) model, each layer has many small MLPs, called experts, and a router that picks a few of them for each token. The rest sit idle for that token. So decode reads only part of the weights, even though all of them have to be in memory.

Qwen3-30B-A3B is the example. It has 48 layers, each with 128 experts, and it uses 8 of them per token. Qwen gives 30.5B parameters in total and 3.3B active per token. Counting from the config gives the same: 30.53B in total, and 3.35B active, including both embedding matrices.

The sums at MLX 4-bit, 4.5 bits per weight:

```
Memory:          30.53 × 10⁹ × 4.5 ÷ 8 ≈ 17.2 GB, all of it
Read per token:  3.04 × 10⁹ × 4.5 ÷ 8 ≈ 1.71 GB
Ceiling:         153 GB/s ÷ 1.71 GB ≈ 89 tokens per second
```

The 3.04B read per token leaves out the input embedding. Each token looks up only one row of it.

Run it next to the dense 8B model, with the same prompt, in the same session:

```
python -m mlx_lm generate --model mlx-community/Qwen3-30B-A3B-4bit --prompt "Explain unified memory in one paragraph." --max-tokens 250
python -m mlx_lm generate --model mlx-community/Qwen3-8B-4bit --prompt "Explain unified memory in one paragraph." --max-tokens 250
```

The first download is about 17 GB.

| Model | Parameters, total and active | Peak memory | Generation tok/s | Ceiling | Share of ceiling |
|---|---|---:|---:|---:|---:|
| Qwen3-30B-A3B, 4-bit | 30.5B, 3.3B | 17.24 GB | 61.3 | about 89 | 69% |
| Qwen3-8B, 4-bit | 8.2B, 8.2B | 4.72 GB | 25.2 | about 33 | 76% |

What the run shows:

- The MoE model has about 3.7 times the parameters and decodes 2.4 times faster. Speed follows the bytes read per token, not the size of the model.
- Memory follows the size of the model. The 17.24 GB peak is the 17.2 GB of weights plus a little. Every expert has to be in memory, because you don't know which ones the next token will pick.
- The MoE model gets less of its ceiling: about 105 GB/s of effective bandwidth, against about 116 GB/s for the dense model. It reads many small expert matrices in scattered places, and routing adds work of its own.
- The dense model ran at 25.2 tok/s here, against 27.5 in Recipe 3. That's run-to-run variation, about 8%, and it came straight after the MoE run. Compare models in the same session.
- Ignore the prompt speeds of a 16-token prompt. As in Recipe 3, they're mostly start-up cost.

Two cautions. Speed says nothing about quality, so compare the two on your own task. And this was one user. When many requests are batched, different tokens pick different experts, so each step reads more of the weights. The next section measures that.

The trade suits a Mac. A MoE model needs a lot of memory but little bandwidth per token, and unified memory is the part a Mac has plenty of.

### The same two models under load

[`batch_speed.py`](batch_speed.py) decodes a batch of short requests together and times the whole batch. Each request asks about a different topic and runs for 128 tokens. With `--count-experts`, it also counts how many different experts each layer uses per step. Run it from this folder:

```
python batch_speed.py --model mlx-community/Qwen3-30B-A3B-4bit --count-experts
python batch_speed.py --model mlx-community/Qwen3-8B-4bit
```

This is a new session, so its one-request speeds differ a little from the table above. Speeds are tokens per second for the whole batch, the median of three runs:

| Requests | MoE 30B-A3B | Dense 8B | MoE ÷ dense | Experts used per layer, of 128 |
|---:|---:|---:|---:|---:|
| 1 | 61.8 | 28.4 | 2.18x | 8.0 |
| 2 | 82.5 | 57.4 | 1.44x | 14.0 |
| 4 | 96.5 | 102.1 | 0.95x | 24.3 |
| 8 | 133.5 | 186.9 | 0.71x | 38.1 |
| 16 | 164.2 | 345.0 | 0.48x | 52.9 |
| 32 | 185.0 | 495.0 | 0.37x | 66.0 |
| 64 | 401.0 | 655.3 | 0.61x | 77.9 |

The MoE model's advantage doesn't only shrink, it reverses. It's about twice as fast for one request, level at 4, and slower from 8 up. At 32 requests each user gets 5.8 tok/s from the MoE model and 15.5 from the dense one.

The dense model reads all its weights once per step, however many requests share that step. So its total speed grew 17 times from 1 request to 32. The MoE model's grew 3 times. Of the 3.04B parameters it reads per token, 1.81B are in the experts. The other 1.23B are read once per step for everyone. If each request reads its own 8 experts, the sum for 32 requests is:

```
Read per step:  (1.23 + 32 × 1.81) × 10⁹ × 4.5 ÷ 8 ≈ 33 GB
Ceiling:        153 GB/s ÷ 33 GB × 32 requests ≈ 147 tokens per second
```

The requests don't pick 32 × 8 = 256 different experts, though. They share 66 between them. If MLX read each of those once, a step would take about 9 GB and the ceiling would be about 540 tok/s. The measured 185 is much nearer to no sharing than to full sharing.

A control run shows the same thing. With `--same`, every request gets the same prompt, so all of them use the same 8 experts. Up to 4 requests, that was only 3% to 5% faster than different prompts. Overlap alone saves very little.

### Why 64 requests run faster than 63

A step for 64 requests took less time than a step for 32. A second run narrowed it down:

| Requests | Time per step | Whole batch |
|---:|---:|---:|
| 32 | 172.9 ms | 185.1 tok/s |
| 48 | 243.6 ms | 197.0 tok/s |
| 63 | 310.8 ms | 202.7 tok/s |
| 64 | 159.9 ms | 400.4 tok/s |

One more request cut the step time almost in half. The reason is a threshold in MLX 0.32.5. Its GPU code for quantized expert layers has a path that groups the tokens that use the same expert, so they share one read of it. It takes that path only when there are at least 4 lookups per expert in the layer. This model has 128 experts and picks 8 per token, so that means 512 lookups, or 64 requests.

The jump from 4 to 8 requests probably has a related cause. From 64 lookups up, which is 8 requests here, mlx-lm sorts them by expert. Neighbouring lookups can then use weights that were just read. That wasn't tested separately.

What to do with this:

- For one user, or two at once, the MoE model is the faster choice.
- For a shared server with 4 or more requests active at once, a dense model of about 8B gives more tokens per second on this machine. It also leaves far more memory for the KV caches.
- `mlx_lm server` decodes at most 32 requests together by default, which is below this threshold. `--decode-concurrency 64` raises the limit, but it only helps while 64 requests really are active. At 63 the gain is gone. That setting wasn't tested on the server here.
- The threshold is a tuning choice in one version of MLX. Run `batch_speed.py` again after an upgrade.

These requests were short. Long contexts add a KV cache read for each request, in both models.

## Recipe 5: make decode faster

Decode reads every weight once per token, and the KV cache too. So there are three ways to speed it up. Read fewer bytes per token. Check several tokens in one read. Or make the KV cache smaller. This recipe tries all three on Qwen3-8B at 4-bit and measures each one against the plain model, on the M5, in one session. This session's plain run is one more measurement of Qwen3-8B at 4-bit. Recipe 3 got 27.5 tok/s, and Recipe 4 got 25.2 and then 28.4, each in its own session. Compare settings only within one session.

[`decode_speed.py`](decode_speed.py) runs one setting at a time. It decodes greedily, so two runs can be compared token for token. It prints decode speed, how many tokens came from a draft model, and peak memory, split into prefill and decode. `--save` keeps the tokens of a run, and `--reference` compares a later run with it. Run it from this folder:

```
python decode_speed.py --model mlx-community/Qwen3-8B-4bit --prompt code --save base_code.json
```

The script has three built-in prompts. `code` asks for a short Python function. `prose` asks for a short story. `long` is an inventory table of about 8,400 tokens, or about 16,700 with `--rows 640`, followed by three lookup questions. The table comes from a fixed seed, so the script knows the true answers and scores each one.

This recipe downloads three more models, about 6.5 GB in all: Qwen3-8B at 3-bit, Qwen3-4B at 4-bit and Qwen3-0.6B at 4-bit.

### Fewer bytes per token

This is the ceiling from Recipe 2 again. Fewer bytes per token means a higher ceiling. There are two ways to get there: fewer bits per weight, or fewer weights.

```
python decode_speed.py --model mlx-community/Qwen3-8B-3bit --prompt code
python decode_speed.py --model mlx-community/Qwen3-4B-4bit --prompt code
```

| Model | Peak memory | Decode tok/s | Speed-up |
|---|---:|---:|---:|
| Qwen3-8B, 4-bit | 4.78 GB | 27.6 | 1.00x |
| Qwen3-8B, 3-bit | 3.78 GB | 35.4 | 1.28x |
| Qwen3-4B, 4-bit | 2.45 GB | 51.5 | 1.87x |

At 3-bit, MLX stores 3.5 bits per weight against 4.5, so the ceiling rises by 4.5 ÷ 3.5, or about 1.29x. The measured gain was 1.28x. Both runs reached 83% of their ceiling: 27.6 of about 33 tok/s, and 35.4 of about 43. The 4B model has about half the weights and ran 1.87x faster.

This is the most dependable of the three, but it changes the model. Both outputs differed from the 8B 4-bit output from the fourth token on, and neither stopped by itself within 256 tokens. Measure quality on your own task before you switch.

### Speculative decoding

A small draft model guesses the next few tokens. The big model then checks all of them in one pass. That pass costs about the same as one normal decode step, because decode waits on reading the weights, not on arithmetic. The big model keeps the guesses that match what it would have picked, and adds one token of its own. So a run can gain several tokens for the price of one read of the big model.

mlx-lm does this with `--draft-model`, and `--num-draft-tokens` sets how many tokens the draft guesses each time. The default is 3. The draft has to use the same tokenizer as the big model. Qwen3-0.6B shares Qwen3-8B's.

```
python -m mlx_lm generate --model mlx-community/Qwen3-8B-4bit --draft-model mlx-community/Qwen3-0.6B-4bit --num-draft-tokens 3 --prompt "Write a Python function that sums a CSV column."
```

`mlx_lm generate` doesn't report how many guesses were kept. `decode_speed.py` counts them:

```
python decode_speed.py --model mlx-community/Qwen3-8B-4bit --prompt code --draft-model mlx-community/Qwen3-0.6B-4bit --num-draft-tokens 3 --reference base_code.json
```

Both prompts were run at 2, 3 and 4 draft tokens. The plain model ran at 27.6 tok/s on the code prompt and 27.8 on the story prompt.

| Prompt | Draft tokens | Decode tok/s | Tokens from the draft | Speed-up |
|---|---:|---:|---:|---:|
| Code | 2 | 58.9 | 61% | 2.13x |
| Code | 3 | 61.5 | 68% | 2.23x |
| Code | 4 | 66.8 | 73% | 2.42x |
| Story | 2 | 40.4 | 43% | 1.45x |
| Story | 3 | 37.4 | 46% | 1.35x |
| Story | 4 | 35.5 | 48% | 1.28x |

What the runs show:

- The gain depends on the text. Code is predictable, so the draft guessed most tokens and the speed more than doubled. A story is less predictable, and the gain was much smaller.
- More draft tokens helped code and hurt the story. Each extra guess costs a step of the draft model. When most guesses are thrown away, that cost isn't paid back.
- The draft cost about 0.37 GB of extra memory: 5.14 GB peak against 4.78 GB.
- The story came out identical to the plain run, all 256 tokens. The code didn't. With 2 draft tokens it changed at token 17, `(filename` instead of `(file`. With 3 or 4 it changed at token 54, the indent width. At both points the plain run's top two choices were nearly tied: their log-probabilities were 0.000 and 0.250 apart. Checking several tokens at once uses different matrix shapes, so the rounding differs a little, and a near-tie can go the other way. Each token is still the big model's own pick, but the output isn't guaranteed to match a plain run exactly.

Use speculative decoding when the output is predictable: code, structured data, text copied or reshaped from the prompt. Measure how many tokens come from the draft on your own prompts, and tune `--num-draft-tokens` to them.

It's a tool for one user at a time. In mlx-lm 0.32.2, `mlx_lm server` turns batching off when it's started with a draft model, just as it does with `--kv-bits`. For several users at once, [batching](#the-same-two-models-under-load) gains far more.

### A smaller KV cache

Every new token reads the whole KV cache. For Qwen3-8B that's 144 KiB per token at 16 bits (Recipe 3), so about 1.2 GB at 8,400 tokens and 2.5 GB at 16,700. `--kv-bits` stores the cache at 8 or 4 bits. Like the weights, it keeps one scale and bias per group of 64, so 4-bit costs 4.5 bits per value and 8-bit costs 8.5.

`--quantized-kv-start` sets the token at which the cache is converted. Its default is 5,000. A shorter context isn't touched, so a short test with `--kv-bits` alone shows no change.

```
python decode_speed.py --model mlx-community/Qwen3-8B-4bit --prompt long --save base_long.json --show-text
python decode_speed.py --model mlx-community/Qwen3-8B-4bit --prompt long --kv-bits 4 --reference base_long.json --show-text
python decode_speed.py --model mlx-community/Qwen3-8B-4bit --prompt long --kv-bits 4 --quantized-kv-start 0 --reference base_long.json --show-text
```

| Context | KV cache | Prefill tok/s | Prefill peak | Decode peak | Answers right | Same as 16-bit |
|---|---|---:|---:|---:|---:|---|
| 8,394 | 16-bit | 866.1 | 6.35 GB | 5.86 GB | 3 of 3 | |
| 8,394 | 8-bit | 713.5 | 7.81 GB | 5.29 GB | 3 of 3 | yes |
| 8,394 | 4-bit | 715.6 | 7.49 GB | 4.97 GB | 3 of 3 | yes |
| 8,394 | 4-bit from token 0 | 605.1 | 7.49 GB | 4.97 GB | 2 of 3 | no, from token 12 |
| 16,693 | 16-bit | 714.7 | 7.63 GB | 7.11 GB | 2 of 3 | |
| 16,693 | 8-bit | 462.8 | 10.58 GB | 5.95 GB | 2 of 3 | yes |
| 16,693 | 4-bit | 467.9 | 9.96 GB | 5.33 GB | 1 of 3 | no, from token 2 |
| 16,693 | 4-bit from token 0 | 442.6 | 9.96 GB | 5.33 GB | 1 of 3 | no, from token 2 |

The answers were short, 47 tokens or fewer, so decode speed comes from separate 256-token runs on the same tables, with an earlier set of questions.

What the runs show:

- Decode memory fell exactly as the sums say. At 8,394 tokens, 8-bit should save 0.58 GB and 4-bit 0.90 GB. They saved 0.58 and 0.89. At 16,693 tokens the sums give 1.16 and 1.77 GB, and the runs saved 1.16 and 1.78.
- Prefill got slower and used more memory, not less. mlx-lm uses MLX's fused attention kernel only when the cache is 16-bit. Once the cache is quantized, attention builds the full table of scores for each 2,048-token chunk of the prompt against the whole cache. At 16,693 tokens the prefill peak rose from 7.63 to about 10 GB, and prefill speed fell by about a third. A smaller chunk shrinks that table. The next part measures it.
- Decode got only a little faster. At 8,394 tokens, 22.0 tok/s became 21.6 at 8-bit and 23.0 at 4-bit, which is within run-to-run variation. At 16,700 tokens, 4-bit went from 17.9 to 19.9 tok/s, 11% faster. The bytes read per token fell by about a quarter, from about 7.1 GB to 5.3 GB, but quantized attention is slower than the fused kernel, and that eats most of the gain.
- 8-bit didn't change a single token in either run. 4-bit did. At 16,693 tokens it got two lookups wrong where the 16-bit run got one wrong. At 8,394 tokens the default start kept every answer, but starting at token 0 changed a quantity from 1,343 to 2,543.

#### With a smaller prefill step

`--prefill-step-size` sets how many prompt tokens go through the model at a time. The default is 2,048. A smaller step makes the table of scores smaller. These runs repeat the 16,693-token test in a new session, at three step sizes:

```
python decode_speed.py --model mlx-community/Qwen3-8B-4bit --prompt long --rows 640 --save base_long16.json
python decode_speed.py --model mlx-community/Qwen3-8B-4bit --prompt long --rows 640 --kv-bits 4 --prefill-step-size 512 --reference base_long16.json
```

| KV cache | Prefill step | Prefill tok/s | Prefill peak | Decode peak | Answers right |
|---|---:|---:|---:|---:|---:|
| 16-bit | 2,048 | 758.3 | 7.63 GB | 7.11 GB | 2 of 3 |
| 16-bit | 512 | 734.6 | 7.51 GB | 7.10 GB | 2 of 3 |
| 8-bit | 2,048 | 463.1 | 10.58 GB | 5.95 GB | 2 of 3 |
| 8-bit | 512 | 497.2 | 7.72 GB | 5.95 GB | 2 of 3 |
| 4-bit | 2,048 | 469.6 | 9.96 GB | 5.33 GB | 1 of 3 |
| 4-bit | 1,024 | 484.9 | 7.77 GB | 5.33 GB | 1 of 3 |
| 4-bit | 512 | 504.5 | 7.13 GB | 5.33 GB | 1 of 3 |

What the runs show:

- The extra prefill memory almost went away. At a step of 512, the 8-bit cache's prefill peak fell from 10.58 to 7.72 GB, and the 4-bit cache's from 9.96 to 7.13 GB. Both are now close to the 16-bit run's 7.63 GB.
- Prefill got a little faster, not slower: about 7% for both 8-bit and 4-bit. A smaller table of scores is less to write and read. Prefill is still about a third slower than with a 16-bit cache.
- The 16-bit cache barely changed. The fused kernel never builds the full table, so the step matters little there.
- The step didn't change the decode peak or the scores. Every 8-bit run matched the 16-bit run token for token. Every 4-bit run differed from it at token 2 and got the same extra lookup wrong.
- At the default step, the prefill peaks match the earlier table exactly. Prefill speeds differ by a few percent between the two sessions, so compare within one table.

So a quantized KV cache saves memory during decode, and on this model it does little for speed. It helps most when the decode-time cache is what doesn't fit. Set `--prefill-step-size 512` with it. In these runs that brought the prefill peak down to 7.72 GB at 8-bit, just above the 16-bit cache's 7.63, and to 7.13 GB at 4-bit. Start with 8-bit and the default start. Try 4-bit only after checking answers on your own long inputs. Qwen3-8B has only 8 KV heads, so its cache is small for its size. A model with more KV bytes per token, such as Qwen3-32B at 256 KiB, has more to gain.

### Which one to try first

1. Fewer bytes, if you can accept a smaller or lower-bit model. It's the most dependable gain, but it's a different model, so check quality first.
2. Speculative decoding, if the output is predictable. It doesn't change the model, and it can double the speed on code.
3. A quantized KV cache, if memory at long context is the problem. It's a memory tool more than a speed tool. Lower `--prefill-step-size` with it.

## What fits

These tables apply the sizing rule from Chapter 01. They show weights only, so leave room for the KV cache, working memory and the rest of the system. "Fits" here means the weights leave room inside the GPU budget. It's an estimate, not a test, so try your longest prompt before you rely on it.

On a 16 GB Mac:

| Model | 16-bit | 8-bit | 4-bit |
|---|---|---|---|
| 3B | 6 GB, fits | 3.2 GB, fits | 1.7 GB, fits |
| 8B | 16 GB, no | 8.5 GB, tight, short context only | 4.5 GB, fits |
| 14B | 28 GB, no | 14.9 GB, no | 7.9 GB, fits with modest context |
| 32B | no | no | 18 GB, no |
| 70B | no | no | 39 GB, no. Needs a 64 GB Mac or larger |

On a 32 GB Mac:

| Model | 16-bit | 8-bit | 4-bit |
|---|---|---|---|
| 8B | 16 GB, fits with room for context | 8.5 GB, fits | 4.5 GB, fits |
| 14B | 28 GB, no | 14.9 GB, fits | 7.9 GB, fits with long context |
| 32B | no | 34 GB, no | 18 GB, fits but tight |
| 70B | no | no | 39 GB, no |

The GPU budget of a 16 GB Mac is an estimate here, not a measurement. These tables assume about 10.5 GB, which is why the 8B model at 8-bit is marked tight. Recipe 1 shows how to check it on your own Mac.

## Sources

- Apple Machine Learning Research, [Exploring LLMs with MLX and the Neural Accelerators in the M5 GPU](https://machinelearning.apple.com/research/exploring-llms-mlx-m5).
- Hugging Face Transformers, [Qwen3MoE model documentation](https://huggingface.co/docs/transformers/en/model_doc/qwen3_moe).
- MLX 0.32.5, `mlx/backend/metal/quantized.cpp` (`GatherQMM::eval_gpu`).
- mlx-lm 0.32.2, `mlx_lm/models/switch_layers.py` (`SwitchGLU`).

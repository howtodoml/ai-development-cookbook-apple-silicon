# 02 Memory bandwidth and speed

[Chapter 01](../01-concepts/) said decode speed is capped by memory bandwidth divided by the bytes of weights. This chapter checks that on a real machine. It runs Qwen3-8B at 4-bit on a base M5, measures prefill and decode, and compares the result with the ceiling. Then it does the same for a mixture-of-experts model, which reads only part of its weights per token.

## What you need

- The MLX environment from [Chapter 00](../00-about-this-book/). Homebrew's Python may have `mlx` without `mlx-lm`, so use a dedicated venv.
- About 5 GB of free disk for the model.

```
source ~/.venvs/mlx/bin/activate
```

## Recipe 1: find your machine's numbers

Check the MLX version. It lives in `mlx.core`, not `mlx`:

```
python -c "import mlx.core as mx; print(mx.__version__)"
```

See how much memory the GPU may use:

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

Then look up your chip's memory bandwidth in Apple's specifications. The base M5 has 153 GB/s. The M1 Pro has 200 GB/s.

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

The same sum for an 8B model (4.5 GB at 4-bit) on the two test machines:

| | M1 Pro | M5 |
|---|---:|---:|
| Memory | 16 GB | 32 GB |
| Bandwidth | 200 GB/s | 153 GB/s |
| Decode ceiling, 8B at 4-bit | about 44 tok/s | about 34 tok/s |

The older M1 Pro should decode faster, because it has more bandwidth. The M5 should prefill faster, because of its GPU Neural Accelerators.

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
| Short prompt (19 tokens), 250 generated | 16.1 | 27.5 | 4.72 GB |
| Long prompt (2,418 tokens), 128 generated | 912.6 | 24.8 | 5.48 GB |

## What the numbers show

Decode came close to the ceiling. The short run reached 27.5 tok/s, about 83% of the 33 tok/s ceiling. That's about 127 GB/s of effective bandwidth (27.5 × 4.6 GB).

Prefill ran about 37 times faster than decode in the long run: 912.6 against 24.8 tok/s. That's compute-bound against bandwidth-bound, side by side in one run.

Decode slowed by about 10% after the long prompt, from 27.5 to 24.8 tok/s. Every new token also reads the whole KV cache. Qwen3-8B has 36 layers, 8 KV heads and a head dimension of 128, so its cache is 2 × 36 × 8 × 128 × 2 = 147,456 bytes (144 KiB) per token. Across about 2,546 tokens that's about 0.38 GB. At 24.8 tok/s, the effective bandwidth was about 114 GB/s, or 75% of the ceiling.

Peak memory matches the sizing rule. The long run's 5.48 GB is about 4.6 GB of weights, plus 0.38 GB of KV cache, plus working memory. The short run's 4.72 GB is close to the weights alone, because its cache is tiny.

Ignore the short run's prompt speed. At 16.1 tok/s on 19 tokens, it's mostly fixed start-up cost. Measure prefill with a long prompt.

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

Two cautions. Speed says nothing about quality, so compare the two on your own task. And this was one user. When many requests are batched, different tokens pick different experts, so each step reads more of the weights. Expect the advantage to shrink under load. That hasn't been measured here.

The trade suits a Mac. A MoE model needs a lot of memory but little bandwidth per token, and unified memory is the part a Mac has plenty of.

## What fits

These tables apply the sizing rule from Chapter 01. They show weights only, so leave room for the KV cache and the rest of the system.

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

The 16 GB GPU budget hasn't been measured yet. These tables assume about 10.5 GB, which is why the 8B model at 8-bit is marked tight. Recipe 1 shows how to check it on your own Mac.

## Still to do

- Run the same measurements on the M1 Pro. The prediction is that the M1 Pro decodes faster and the M5 prefills faster.
- Measure the M1 Pro's GPU budget.

## Sources

- Apple Machine Learning Research, [Exploring LLMs with MLX and the Neural Accelerators in the M5 GPU](https://machinelearning.apple.com/research/exploring-llms-mlx-m5).
- Hugging Face Transformers, [Qwen3MoE model documentation](https://huggingface.co/docs/transformers/en/model_doc/qwen3_moe).

# Glossary

Terms used across the book, in alphabetical order.

**Adapter.** The small set of trained weights that LoRA adds to a frozen model. It can be kept as a separate file or fused into the base. See [Chapter 03](../chapters/03-mlx-and-fine-tuning/).

**Attention.** The part of each layer that lets a token look at earlier tokens, using query, key and value projections. See [Chapter 01](../chapters/01-concepts/#how-a-language-model-is-put-together).

**Batching.** Serving several requests in one decode step. One pass over the weights serves every request in the batch, but each still reads its own KV cache. See [Chapter 07](../chapters/07-choosing-where-a-model-runs/#step-5-speed). Mixture-of-experts models gain less from it.

**Bits per weight.** The average storage per weight, including quantization scales and biases. MLX 4-bit at group size 64 is 4.5.

**BM25.** A way to rank documents by the words they share with a question. Rare words count for more. See [Chapter 09](../chapters/09-worked-problems/#problem-ask-questions-about-a-private-folder).

**COCO.** Common Objects in Context, a public set of labelled photos with 80 everyday kinds of object. Most object detectors are trained and scored on it.

**Core AI.** Apple's framework, new in 2026, for running your own neural networks on the device. It takes PyTorch models through `torch.export` and saves them as `.aimodel` assets. See [Chapter 06](../chapters/06-conversions/) and [Chapter 07](../chapters/07-choosing-where-a-model-runs/#bringing-a-pytorch-model-into-core-ai).

**Decode.** The phase that generates the answer one token at a time. Limited by memory bandwidth.

**Draft model.** The small model that guesses tokens ahead in speculative decoding. It has to use the same tokenizer as the model it drafts for.

**Eager execution.** Running each operation as soon as the code reaches it, one at a time. PyTorch works this way by default.

**Embedding.** The matrix that turns each token ID into a vector.

**Foundation Models framework.** Apple's Swift API for language models. It gives apps the on-device model behind Apple Intelligence, and any other model that conforms to its `LanguageModel` protocol.

**Fuse.** Merging a LoRA adapter into the base weights, so the model runs without the extra matrix multiplies. Fusing into a quantized base can lose the fine-tune.

**GGUF.** The single-file model format used by llama.cpp.

**Greedy decoding.** Always picking the most likely next token. Deterministic, but tiny numeric differences can change the pick when two tokens are nearly tied.

**Group size.** How many weights share one scale and bias in group-wise quantization. MLX's default is 64.

**Guided generation.** Making a model fill a fixed structure. In the Foundation Models framework you mark a Swift type `@Generable`.

**Hidden size.** The length of the vector that represents each token inside the model.

**Kernel.** A small program that runs one operation, or several fused operations, on the GPU.

**K-quant.** llama.cpp quantization types such as Q4_K and Q6_K, which work on blocks of 256 values. "Q4_K_M" names a recipe that mixes several types.

**KV cache.** Stored attention keys and values for every token so far. It grows with the context and is read on every new token.

**KV heads.** The number of key and value heads. Often smaller than the number of query heads (grouped-query attention).

**Layer.** One block of attention plus MLP. Models stack dozens of identical layers.

**Lazy evaluation.** MLX records operations in a graph and computes them only when a result is needed, such as at `mx.eval`.

**Linear attention.** An attention layer that keeps a small fixed-size state instead of a KV cache that grows with every token. Hybrid models such as Qwen3.5 mix it with full attention. See [Chapter 05](../chapters/05-model-formats/#reading-the-architecture-qwen35-9b).

**Logits.** The raw scores a model gives every token in its vocabulary before picking the next one.

**LoRA.** Low-rank adaptation. The base weights stay frozen and a small update B × A of rank r is trained for chosen layers.

**mAP.** Mean average precision, the usual accuracy score for object detectors. It combines finding the right objects with placing the boxes well. Higher is better, up to 100.

**Memory bandwidth.** How many bytes per second the chip can read from memory. It sets the decode ceiling.

**Metal.** Apple's GPU programming interface. MLX, llama.cpp and PyTorch MPS all run on it.

**Mixture of experts (MoE).** A model whose layers hold many small MLPs, called experts, and a router that picks a few of them for each token. Decode reads only the chosen experts, but all of them have to be in memory. See [Chapter 02](../chapters/02-memory-bandwidth-and-speed/#recipe-4-a-mixture-of-experts-model).

**MLP.** The feed-forward part of each layer, with gate, up and down projections.

**mlx-lm.** The package on top of MLX for language models: generate, chat, convert, lora, fuse and server.

**MPS.** Metal Performance Shaders, the PyTorch backend that runs on the Mac GPU.

**Neural Engine.** A fixed-function, power-efficient accelerator, reached through Core ML or Core AI. MLX doesn't use it. Neither framework guarantees it: you state a preference and the framework decides. [Chapter 08](../chapters/08-neural-engine/) shows how to check.

**Norm.** A normalisation step before attention and before the MLP in each layer.

**Pickle.** Python's object format, used by older PyTorch `.bin` and `.pt` files. Loading one can run code.

**Prefill.** The phase that reads the prompt. Many prompt tokens share each pass over the weights, so it's mostly limited by compute. Long prompts go through in chunks.

**Private Cloud Compute.** Apple's servers for larger Apple models, built so request data isn't stored. Apps reach it through the Foundation Models framework.

**QLoRA.** LoRA on a base model stored in 4-bit. In MLX, running `mlx_lm lora` on a quantized model is QLoRA.

**Quantization.** Storing weights in fewer bits, with scales to map the small codes back to real values.

**Quantization step.** The gap between two neighbouring levels in a group of quantized weights. It's the group's scale. A change much smaller than a step can be lost in rounding. See [Chapter 06](../chapters/06-conversions/#why-the-base-decides-it).

**Rank.** In LoRA, the inner size r of the update B × A. Usually 8 to 64, much smaller than the layer width.

**Retrieval-augmented generation (RAG).** Looking up relevant documents and putting them in the prompt. The usual way to give a model facts that change. See [Chapter 09](../chapters/09-worked-problems/#problem-ask-questions-about-a-private-folder).

**Router.** The part of a system that decides where each request runs: on the device, on a nearby server or in the cloud. See [Chapter 07](../chapters/07-choosing-where-a-model-runs/#putting-the-places-together-with-a-router).

**Safetensors.** A file of named tensors: an 8-byte length, a JSON header, then raw bytes. No code runs on load.

**Shard.** One file of a model split across several. An index file maps each tensor to its shard.

**Speculative decoding.** A draft model guesses the next few tokens and the main model checks them all in one pass, keeping the ones it would have picked. Faster on predictable text. See [Chapter 02](../chapters/02-memory-bandwidth-and-speed/#speculative-decoding).

**Tied embeddings.** Reusing the embedding matrix as the output matrix.

**Tokenizer.** Turns text into token IDs and back.

**Unified memory.** One pool of memory shared by the CPU, GPU and Neural Engine on Apple Silicon.

# Glossary

Terms used across the book, in alphabetical order. Entries are added as chapters are written.

**Adapter.** The small set of trained weights that LoRA adds to a frozen model. It can be kept as a separate file or fused into the base. See [Chapter 03](../chapters/03-mlx-and-fine-tuning/).

**Attention.** The part of each layer that lets a token look at earlier tokens, using query, key and value projections. See [Chapter 01](../chapters/01-concepts/#how-a-language-model-is-put-together).

**Bits per weight.** The average storage per weight, including quantization scales and biases. MLX 4-bit at group size 64 is 4.5.

**Decode.** The phase that generates the answer one token at a time. Limited by memory bandwidth.

**Eager execution.** Running each operation as soon as the code reaches it, one at a time. PyTorch works this way by default.

**Embedding.** The matrix that turns each token ID into a vector.

**Fuse.** Merging a LoRA adapter into the base weights, so the model runs without the extra matrix multiplies. Fusing into a quantized base can lose the fine-tune.

**GGUF.** The single-file model format used by llama.cpp.

**Greedy decoding.** Always picking the most likely next token. Deterministic, but tiny numeric differences can change the pick when two tokens are nearly tied.

**Group size.** How many weights share one scale and bias in group-wise quantization. MLX's default is 64.

**Hidden size.** The length of the vector that represents each token inside the model.

**Kernel.** A small program that runs one operation, or several fused operations, on the GPU.

**K-quant.** llama.cpp quantization types such as Q4_K and Q6_K, which work on blocks of 256 values. "Q4_K_M" names a recipe that mixes several types.

**KV cache.** Stored attention keys and values for every token so far. It grows with the context and is read on every new token.

**KV heads.** The number of key and value heads. Often smaller than the number of query heads (grouped-query attention).

**Layer.** One block of attention plus MLP. Models stack dozens of identical layers.

**Lazy evaluation.** MLX records operations in a graph and computes them only when a result is needed, such as at `mx.eval`.

**Logits.** The raw scores a model gives every token in its vocabulary before picking the next one.

**LoRA.** Low-rank adaptation. The base weights stay frozen and a small update B × A of rank r is trained for chosen layers.

**Memory bandwidth.** How many bytes per second the chip can read from memory. It sets the decode ceiling.

**Metal.** Apple's GPU programming interface. MLX, llama.cpp and PyTorch MPS all run on it.

**MLP.** The feed-forward part of each layer, with gate, up and down projections.

**mlx-lm.** The package on top of MLX for language models: generate, chat, convert, lora, fuse and server.

**MPS.** Metal Performance Shaders, the PyTorch backend that runs on the Mac GPU.

**Neural Engine.** A fixed-function, power-efficient accelerator, reached through Core ML and Apple's frameworks. MLX doesn't use it.

**Norm.** A normalisation step before attention and before the MLP in each layer.

**Pickle.** Python's object format, used by older PyTorch `.bin` and `.pt` files. Loading one can run code.

**Prefill.** The phase that reads the prompt. All prompt tokens share one pass over the weights, so it's limited by compute.

**QLoRA.** LoRA on a base model stored in 4-bit. In MLX, running `mlx_lm lora` on a quantized model is QLoRA.

**Quantization.** Storing weights in fewer bits, with scales to map the small codes back to real values.

**Rank.** In LoRA, the inner size r of the update B × A. Usually 8 to 64, much smaller than the layer width.

**Safetensors.** A file of named tensors: an 8-byte length, a JSON header, then raw bytes. No code runs on load.

**Shard.** One file of a model split across several. An index file maps each tensor to its shard.

**Tied embeddings.** Reusing the embedding matrix as the output matrix.

**Tokenizer.** Turns text into token IDs and back.

**Unified memory.** One pool of memory shared by the CPU, GPU and Neural Engine on Apple Silicon.

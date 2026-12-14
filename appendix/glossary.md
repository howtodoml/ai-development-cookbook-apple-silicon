# Glossary

Terms used across the book, in alphabetical order. Entries are added as chapters are written.

**Attention.** The part of each layer that lets a token look at earlier tokens, using query, key and value projections. See [Chapter 01](../chapters/01-concepts/#how-a-language-model-is-put-together).

**Bits per weight.** The average storage per weight, including quantization scales and biases. MLX 4-bit at group size 64 is 4.5.

**Decode.** The phase that generates the answer one token at a time. Limited by memory bandwidth.

**Embedding.** The matrix that turns each token ID into a vector.

**GGUF.** The single-file model format used by llama.cpp.

**Group size.** How many weights share one scale and bias in group-wise quantization. MLX's default is 64.

**Hidden size.** The length of the vector that represents each token inside the model.

**KV cache.** Stored attention keys and values for every token so far. It grows with the context and is read on every new token.

**KV heads.** The number of key and value heads. Often smaller than the number of query heads (grouped-query attention).

**Layer.** One block of attention plus MLP. Models stack dozens of identical layers.

**Memory bandwidth.** How many bytes per second the chip can read from memory. It sets the decode ceiling.

**Metal.** Apple's GPU programming interface. MLX, llama.cpp and PyTorch MPS all run on it.

**MLP.** The feed-forward part of each layer, with gate, up and down projections.

**MPS.** Metal Performance Shaders, the PyTorch backend that runs on the Mac GPU.

**Neural Engine.** A fixed-function, power-efficient accelerator, reached through Core ML and Apple's frameworks. MLX doesn't use it.

**Norm.** A normalisation step before attention and before the MLP in each layer.

**Prefill.** The phase that reads the prompt. All prompt tokens share one pass over the weights, so it's limited by compute.

**Quantization.** Storing weights in fewer bits, with scales to map the small codes back to real values.

**Tied embeddings.** Reusing the embedding matrix as the output matrix.

**Tokenizer.** Turns text into token IDs and back.

**Unified memory.** One pool of memory shared by the CPU, GPU and Neural Engine on Apple Silicon.

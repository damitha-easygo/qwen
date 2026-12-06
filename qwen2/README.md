# qwen2

Qwen2 and Qwen2.5 on the CPU, fast. [`qwen2.c`](qwen2.c) is the same model as
[`../scalar/qwen.c`](../scalar/qwen.c), with these changes:

- The weights stay f16 and are memory-mapped from the file instead of copied into memory.
- `dot_f16` uses NEON (ARM) or AVX2 + F16C (x86).
- `matmul` and attention split their rows and heads across a thread pool (`parallel`).
- In a chat, the KV cache keeps the whole conversation, so each turn only feeds its new tokens.

Qwen2 adds a bias to the query, key and value projections (`add_bias`).

## Export

Download a model folder from Hugging Face (config, tokenizer and `*.safetensors`), then:

```sh
../.venv/bin/python export.py path/to/Qwen2.5-0.5B-Instruct ../qwen2.5-0.5b.bin
```

## Run

```sh
cc -O3 -march=native -o qwen2 qwen2.c -lm -pthread
./qwen2 ../qwen2.5-0.5b.bin                       # chat
./qwen2 ../qwen2.5-0.5b.bin "Name three colors."  # one reply
./qwen2 ../qwen2.5-0.5b.bin -h                    # all options
```

## File format (version 3)

```
u32 magic 0x716B656E, u32 version 3
i32 dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, max_seq, head_dim
i32 flags (1 = Q/K/V bias, 2 = Q/K norm), f32 rope_theta, f32 rms_eps
f16 weights, in the order of load_model
tokenizer: i32 vocab_size, (i32 length, bytes) per token, i32 n_merges, (i32 left, i32 right) per merge, i32 bos, i32 eos
```

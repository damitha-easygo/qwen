# qwen3

Qwen3 dense models (Qwen3-0.6B to Qwen3-32B) on the CPU. [`qwen3.c`](qwen3.c) is
[`../qwen2/qwen2.c`](../qwen2/qwen2.c) with three changes. To see all of them:

```sh
diff ../qwen2/qwen2.c qwen3.c
```

1. No bias on the query, key and value projections.
2. Each query and key head goes through RMSNorm before RoPE (`q_norm`, `k_norm`). This keeps
   the attention scores in a stable range.
3. The model can think first: it writes its reasoning in a `<think>` block, then the answer.
   `--no-think` puts an empty `<think></think>` block at the start of the reply, and the model
   answers at once.

## Export

```sh
../.venv/bin/python export.py path/to/Qwen3-8B ../qwen3-8b.bin
```

The file format is the same as in [`../qwen2`](../qwen2/README.md#file-format-version-3).

## Run

```sh
cc -O3 -march=native -o qwen3 qwen3.c -lm -pthread
./qwen3 ../qwen3-8b.bin                         # chat
./qwen3 ../qwen3-8b.bin "What is 17 * 23?" --no-think
./qwen3 ../qwen3-8b.bin --stats                 # speed after each reply
```

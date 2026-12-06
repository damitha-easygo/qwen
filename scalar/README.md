# scalar

The smallest complete Qwen: [`qwen.c`](qwen.c), plain loops, no SIMD, no threads. It runs the
Qwen2 and Qwen3 dense models exported by [`../qwen2/export.py`](../qwen2/export.py) and
[`../qwen3/export.py`](../qwen3/export.py).

The weights are converted to float32 when they load, so use a small model: Qwen2.5-0.5B or
Qwen3-0.6B need about 3 GB of memory.

```sh
cc -O3 -o qwen qwen.c -lm
./qwen ../qwen3-0.6b.bin "Why is the sky blue?"
./qwen ../qwen2.5-0.5b.bin "Once upon a time" --raw -n 100
```

| Option | Effect |
|---|---|
| `-n <tokens>` | longest reply (default 256) |
| `-t <temp>` | sampling temperature; 0 (default) always takes the most likely token |
| `--raw` | continue the text instead of answering it as a chat message |

## Reading order

1. `forward`: one token through every layer, then the logits.
2. `attention` and `feed_forward`: the two halves of a layer.
3. `rmsnorm`, `rope`, `softmax`, `matmul`: the math they use.
4. `encode`: text to tokens (pre-tokenizer, then BPE merges).
5. `main`: the generation loop. The prompt tokens fill the KV cache, then each new token is
   sampled from the logits and fed back in.

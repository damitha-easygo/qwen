# qwen4

Qwen4-35B-A3B on the CPU. [`qwen4.c`](qwen4.c) follows the reference
`modeling_qwen4_moe.py` in Hugging Face transformers. Each part of the model is one section of
the file:

| Section | Idea |
|---|---|
| hyper-connections (`mix_streams`) | The residual is 4 parallel streams. A learned gate mixes them into a block's input; the block's output is added back to each stream with its own weight. |
| Gated DeltaNet (`gated_deltanet`) | 30 of the 40 layers use linear attention: a fixed-size state per head, updated with the delta rule, instead of a KV cache that grows. |
| indexed attention (`full_attention`) | The other 10 layers use full attention. After 2048 tokens, an indexer picks the 512 most relevant groups of 4 tokens, and attention sees only those. |
| mixture of experts (`mixture_of_experts`) | 256 small MLPs per layer. A router picks 8 for each token, and a shared expert always runs. Only about 3B of the 35B weights are used for each token. |
| n-gram embeddings (`add_ngram_embeddings`) | In layer 2, hashes of the last 2 and 3 tokens look up extra embeddings in a 22 GB table. Only the rows that are used are read from disk. |
| int8 (`quantize`, `dot_q8`) | Large weights are int8 with an f16 scale per 32 values. The input vector is quantized in the same way, so each dot product uses integer instructions. |

## Export

The checkpoint is 114 GB and the output file is 59 GB. With `--stream`, the exporter
downloads one shard, converts it and then deletes it, so it needs only about 3.5 GB of
temporary disk space. If it stops, run the same command again to continue.

```sh
mkdir -p ../hf/qwen4-35b-a3b && cd ../hf/qwen4-35b-a3b
R=https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main
curl -fLO $R/config.json
curl -fLO $R/model.safetensors.index.json
curl -fLO $R/tokenizer_config.json
curl -fL -o tokenizer.json $R/tokenizer-compat/tokenizer.json
cd ../../qwen4
../.venv/bin/python export.py ../hf/qwen4-35b-a3b ../qwen4-35b-a3b.q4 --repo Qwen/Qwen4-35B-A3B --stream
```

The exporter keeps only the text model: it drops the vision encoder and the MTP layer.

## Run

```sh
cc -O3 -march=native -o qwen4 qwen4.c -lm -pthread
./qwen4 ../qwen4-35b-a3b.q4                  # chat
./qwen4 ../qwen4-35b-a3b.q4 --effort low     # xhigh, high (default), low or off
./qwen4 ../qwen4-35b-a3b.q4 "Explain entropy in one paragraph." --stats
```

## Memory

The 59 GB file is memory-mapped. It needs about 37 GB of free memory, because most of the
n-gram table is never read. With less free memory, the OS reads the weights from disk again and
again, and the speed falls to about 5 tokens/s. Close other large programs: for example, the
Docker Desktop VM uses about 12 GB.

# qwen.c

qwen.c runs Qwen language models on the CPU. It is written in C. It uses only libc, libm and
pthreads. On ARM CPUs, it uses NEON instructions for the matrix calculations.

qwen.c has three modes:

- A single prompt from the command line.
- An interactive chat.
- An agent mode. In this mode, the model writes files and runs commands in a Docker container.

## Supported models

| Model family | Example | File type | Exporter |
|---|---|---|---|
| Qwen2, Qwen2.5 | Qwen2.5-0.5B-Instruct | `.bin` (f16) | `export_hf.py` |
| Qwen3 (dense) | Qwen3-0.6B, Qwen3-8B | `.bin` (f16) | `export_hf.py` |
| Qwen4 MoE | Qwen4-35B-A3B | `.q4` (int8) | `export_qwen4.py` |

## Build

1. Build the program:

   ```sh
   make
   ```

2. For agent mode, build the Docker image:

   ```sh
   make sandbox
   ```

## Export a model

The exporters need Python 3 and numpy. They do not need PyTorch.

1. Install numpy in a virtual environment:

   ```sh
   python3 -m venv .venv
   .venv/bin/pip install numpy
   ```

### Qwen2.5 and Qwen3

1. Download the Hugging Face model folder. The folder must contain the config, the tokenizer and
   the `*.safetensors` files.
2. Convert the model:

   ```sh
   .venv/bin/python export_hf.py path/to/Qwen3-8B qwen3-8b.bin
   ```

### Qwen4-35B-A3B

The Qwen4 checkpoint is 114 GB. The output file is 59 GB. With `--stream`, the exporter downloads
one shard, converts it and then deletes it. Thus, the exporter needs only approximately 3.5 GB of
temporary disk space. If the export stops, run the same command again. The exporter continues
from the last shard that it completed.

1. Download the configuration and tokenizer files:

   ```sh
   mkdir -p hf/qwen4-35b-a3b
   cd hf/qwen4-35b-a3b
   R=https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main
   curl -fLO $R/config.json
   curl -fLO $R/model.safetensors.index.json
   curl -fLO $R/tokenizer_config.json
   curl -fL -o tokenizer.json $R/tokenizer-compat/tokenizer.json
   cd ../..
   ```

2. Download and convert the weights:

   ```sh
   .venv/bin/python export_qwen4.py hf/qwen4-35b-a3b qwen4-35b-a3b.q4 \
       --repo Qwen/Qwen4-35B-A3B --stream
   ```

The exporter keeps only the text model. It does not keep the vision encoder or the MTP layer.
It stores large weights as int8, with one f16 scale for each group of 32 values. It stores small
tensors, for example norms and gates, as float32.

## Run

Start a chat:

```sh
./qwen qwen3-8b.bin
```

Send one prompt and stop after 200 tokens:

```sh
./qwen qwen3-8b.bin "Once upon a time" -n 200
```

Set the reasoning effort for Qwen4. The values are `xhigh`, `high`, `low` and `off`:

```sh
./qwen qwen4-35b-a3b.q4 --effort low
```

Show the speed after each reply:

```sh
./qwen qwen4-35b-a3b.q4 --stats
```

Show all options:

```sh
./qwen -h
```

### Chat keys

| Key | Action |
|---|---|
| Enter | Send the message |
| Ctrl+J or Alt+Enter | Add a new line |
| Up, Down | Show the previous or next message |
| Ctrl+U | Clear the line |
| Ctrl+D | Quit |

## Agent mode

In agent mode, the model has four tools:

| Tool | Action |
|---|---|
| `write_file` | Make or replace a file |
| `edit_file` | Replace one part of a file |
| `read_file` | Show a file with line numbers |
| `run_shell` | Run a shell command |

The tools operate in a Docker container from the `qwen-sandbox` image. The container has no
network access. The container can only access the workspace folder (default `./workspace`).
In the container, the workspace folder is `/work`.

Start agent mode. The program asks for your approval before each command and each file change:

```sh
./qwen qwen4-35b-a3b.q4 --tools
```

Start agent mode without approval prompts:

```sh
./qwen qwen4-35b-a3b.q4 --tools --auto
```

> **Caution:** With `--auto`, the model runs all commands without your approval. The commands
> stay in the container, but they can change or delete all files in the workspace folder.

### Internet access

With `--web`, the model also has the `fetch_url` tool. This tool sends HTTP and HTTPS GET requests
from the host computer. It does not connect to private or local addresses. The program asks for
your approval before each request.

```sh
./qwen qwen4-35b-a3b.q4 --tools --web
```

To approve all requests to one domain, use `--allow-domain <domain>`. To approve all requests,
use `--auto-fetch`.

> **Caution:** Web pages can contain text that tries to control the model. The program marks
> fetched content as untrusted data, but this does not give full protection. Do not use
> `--auto-fetch` with `--auto`.

### Tool call formats

Each model family uses its own tool call format:

- Qwen2.5 and Qwen3 write JSON in `<tool_call>` tags. The results go back in a user message.
- Qwen4 writes `<function=…>` and `<parameter=…>` tags. The results go back in `tool` messages.

## Performance

The speed of text generation depends on memory bandwidth. For each token, the program reads all
the weights that the token uses.

These values are from an Apple M4 Pro with 10 performance cores and 48 GB of memory:

| Model | Data read for each token | Speed |
|---|---|---|
| Qwen4-35B-A3B (int8, 8 of 256 experts for each token) | 3.5 GB | 24 to 38 tokens/s |
| Qwen3-8B (f16, dense) | 16 GB | 12.5 tokens/s |

Qwen4 has more weights than Qwen3-8B, but each token uses only approximately 10% of them. Thus,
Qwen4 reads less data for each token and is faster.

### Memory for Qwen4

Qwen4 needs approximately 37 GB of free memory. The program maps the 59 GB file into memory, but
it reads only a small part of the n-gram table.

If the free memory is less than 37 GB, macOS reads the weights from the disk again and again.
The speed then decreases to approximately 5 tokens/s. To prevent this, close other large programs.
For example, the Docker Desktop virtual machine uses approximately 12 GB.

## Files

| File | Contents |
|---|---|
| `qwen.c` | Tokenizer, Qwen2 and Qwen3 model, thread pool, chat, agent mode and sandbox |
| `qwen4.h` | Qwen4 model and `.q4` loader |
| `export_hf.py` | Converts Qwen2, Qwen2.5 and Qwen3 checkpoints to `.bin` |
| `export_qwen4.py` | Downloads and converts Qwen4 checkpoints to `.q4` |
| `export.py` | Older exporter for Qwen2.5-0.5B. It needs PyTorch. |
| `validate.py` | Compares the output of the C model with PyTorch (Qwen2.5-0.5B) |
| `sandbox/Dockerfile` | Docker image for agent mode |

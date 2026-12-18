# tinyllama.py

A lightweight and fast LLM inference engine **inspired by** [vLLM](https://github.com/vllm-project/vllm), exposing an OpenAI-compatible RESTful API. 

## Features

- Lightweight, easy-to-run inference server
- OpenAI-compatible `/v1/models`, `/v1/completions`, and `/v1/chat/completions` endpoints
- Pluggable model backends (Qwen2.5, Qwen3.5)
- Load models from Hugging Face or a local directory
- Configurable dtype with automatic selection from the model config
- Paged KV cache with configurable block size and CPU swap space
- Optional LoRA adapter support

## Requirements

- Python 3.12+
- A CUDA-capable GPU (recommended for inference)

## Installation

```bash
python -m venv .venv
source .venv/bin/activate

pip install .
```

## Usage

`--model` is required. Load a model from Hugging Face:

```bash
python -m src.api --model Qwen/Qwen2.5-3B-Instruct --host 0.0.0.0 --port 8080
```

Or load an already-downloaded model from a local directory:

```bash
python -m src.api --model Qwen/Qwen2.5-3B-Instruct --local-dir /path/to/model --host 0.0.0.0 --port 8080
```

Options:

| Flag                          | Default     | Description                                                                                   |
| ----------------------------- | ----------- | --------------------------------------------------------------------------------------------- |
| `--model`                     | required    | Hugging Face model name or local path                                                         |
| `--tokenizer`                 | `--model`   | Hugging Face tokenizer name or path                                                           |
| `--tokenizer-mode`            | `auto`      | `auto` uses the fast tokenizer when available; `slow` always uses the slow tokenizer          |
| `--trust-remote-code`         | `false`     | Allow custom model code from Hugging Face                                                     |
| `--host`                      | `localhost` | Host to bind                                                                                  |
| `--port`                      | `8080`      | Port to listen on                                                                             |
| `--dtype`                     | `auto`      | Weight/activation dtype: `auto`, `half`, `bfloat16`, `float`                                  |
| `--max-model-len`             | auto        | Model context length; derived from the model config when unset                                |
| `--download-dir`              | –           | Hugging Face cache directory to download weights into                                         |
| `--local-dir`                 | –           | Local model directory; enables offline loading                                                |
| `--use-np-weights`            | `false`     | Save a numpy copy of weights for faster loading (up to 2x disk usage)                         |
| `--block-size`                | `16`        | KV-cache token block size: `8`, `16`, `32`                                                    |
| `--swap_space`                | `4`         | CPU swap space (GB) per GPU                                                                   |
| `--gpu-memory-utilization`    | `0.90`      | Fraction of GPU memory to use for the model executor (must be less than `1.0`)                |
| `--max-num-batched-tokens`    | derived     | Maximum number of tokens processed in a single iteration                                      |
| `--max-num-seqs`              | `256`       | Maximum number of sequences processed in a single iteration                                   |
| `--max-paddings`              | `256`       | Maximum number of paddings in a batch                                                         |
| `--enable-lora`               | `false`     | Enable LoRA adapter handling                                                                  |
| `--max-loras`                 | `1`         | Maximum number of LoRAs in a single batch                                                     |
| `--max-lora-rank`             | `16`        | Maximum LoRA rank                                                                             |
| `--max-cpu-loras`             | `--max-loras` | Maximum number of LoRAs to keep in CPU memory                                               |
| `--chat-template`             | –           | Chat template file path or single-line template string (defaults to the tokenizer template)  |
| `--response-role`             | `assistant` | Role name used for generated chat completion messages                                         |

`--local-dir` and `--download-dir` are mutually exclusive. When `--local-dir` is set, weights are loaded from that directory and no download is performed.

## API

### List models

```bash
curl http://localhost:8080/v1/models
```

Returns the list of model names, e.g. `["qwen2.5", "qwen3.5"]`.

### Create a completion

```bash
curl http://localhost:8080/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen2.5-3B-Instruct",
    "prompt": "Hello, my name is",
    "max_tokens": 32
  }'
```

> **Note:** The `model` field must match the value passed to `--model`; otherwise the request is rejected with a `404`.
>
> **Note:** Streaming responses are not supported yet. Set `"stream": false` (the default) to receive a single JSON response.

### Create a chat completion

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen2.5-3B-Instruct",
    "messages": [
      {"role": "system", "content": "You are a helpful assistant."},
      {"role": "user", "content": "Hello, my name is"}
    ],
    "max_tokens": 32
  }'
```

> **Note:** The `model` field must match the value passed to `--model`; otherwise the request is rejected with a `404`.
>
> **Note:** Chat completions require a tokenizer and a chat template. A custom template can be supplied with `--chat-template` (a file path or a single-line template string); otherwise the tokenizer's default chat template is used.
>
> **Note:** Streaming responses are not supported yet. Set `"stream": false` (the default) to receive a single JSON response.

## Project Structure

```
.
├── src/
│   ├── api.py              # FastAPI application and CLI entrypoint
│   ├── args.py             # CLI arguments and engine config construction
│   ├── config.py           # Model, cache, scheduler, and LoRA configuration
│   ├── defs.py             # OpenAI-compatible request/response schemas
│   ├── logger.py           # Loguru logging setup and uvicorn interception
│   ├── platform.py         # Platform detection helpers
│   ├── sampler_params.py   # Sampling parameters
│   ├── sequence.py         # Sequence and sequence group state
│   ├── sequence_data.py    # Per-sequence runtime data
│   ├── tokenizer.py        # Tokenizer loading and management
│   ├── utils.py            # Shared utilities
│   ├── attention/
│   │   ├── layer.py        # Attention layer abstraction
│   │   ├── paged_attn.py   # Paged attention implementation
│   │   ├── selector.py     # Attention backend selection
│   │   └── backends/
│   │       ├── abstract.py # Attention backend interface
│   │       ├── flash_attn.py
│   │       └── xformers.py
│   ├── core/
│   │   ├── block.py        # KV-cache block representation
│   │   ├── block_manager.py # Block allocation and swapping
│   │   ├── cache_engine.py # KV-cache engine
│   │   ├── policy.py       # Scheduling policies
│   │   └── scheduler.py    # Request scheduling
│   ├── engine/
│   │   └── engine.py       # Request handling and worker orchestration
│   ├── lora/
│   │   └── request.py      # LoRA adapter request definitions
│   ├── model_executor/
│   │   ├── model_loader.py # Model architecture resolution and loading
│   │   ├── layers/
│   │   │   ├── norm.py     # Normalization layers
│   │   │   ├── rotary_embedding.py
│   │   │   └── sampler.py  # Token sampling
│   │   └── models/
│   │       ├── qwen2.py    # Qwen2.5 backend
│   │       └── qwen35.py   # Qwen3.5 backend
│   ├── service/
│   │   ├── serving_chat.py       # Chat completion handling
│   │   ├── serving_completion.py # Text completion handling
│   │   └── serving_engine.py     # Shared serving logic
│   └── worker/
│       └── worker.py       # Model execution worker
└── pyproject.toml
```

## Roadmap

- [x] Implement `/v1/completions` inference
- [x] Implement `/v1/chat/completions` inference
- [ ] Streaming responses
- [ ] Complete weight loading for all supported model backends
- [ ] OpenAI-compatible error handling

## License

No license specified.

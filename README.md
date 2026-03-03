# AMD Mac GPU Embeddings (MPS)

Run text embeddings on your AMD Mac GPU. Yes, it works.

## The Short Version

If you have an Intel Mac with an AMD GPU (iMac Pro, iMac 2017-2020, Mac Pro, some MacBook Pros), PyTorch's MPS backend works on it. Metal Performance Shaders supports AMD GPUs, not just Apple Silicon. Most people don't know this — every guide says "NVIDIA or Apple Silicon only" and everyone believes it.

It's not fast. On a Radeon Pro Vega 48 you'll get ~11 embeds/sec with `nomic-embed-text-v2-moe`. The CPU on the same machine does ~58/sec when it's idle.

**But your CPU isn't always idle.** When it's busy — running other workloads, compiling, processing data — offloading embeddings to the AMD GPU means they don't compete for CPU. It's free parallel compute on hardware that's otherwise doing nothing.

## The Point, Visualized

![CPU under load, GPU idle](benchmark_cpu_under_load.png)

All 16 CPU threads pegged (green). GPU sitting idle on the left. That GPU could be running your embeddings instead of doing nothing.

### Benchmark: CPU Under Load vs MPS

Tested with `nomic-embed-text-v2-moe` (768d) while the CPU was running a heavy data processing job:

| Batch Size | MPS (AMD Vega 48) | CPU (Intel i9, under load) |
|-----------|-------------------|---------------------------|
| 100 texts | 12.05s (8.3/sec) | 1.75s (57.0/sec) |
| 500 texts | 21.50s (23.3/sec) | 8.11s (61.6/sec) |
| 1000 texts | 25.42s (39.3/sec) | 16.60s (60.2/sec) |

CPU is faster in raw throughput — but it's also fighting your other workloads for cycles. MPS runs independently on the GPU. At 1000 texts, MPS hits **39.3 embeds/sec** without touching the CPU.

## Tested On

| Machine | GPU | VRAM | macOS | PyTorch | Works |
|---------|-----|------|-------|---------|-------|
| iMac 2019 | Radeon Pro Vega 48 | 8 GB | 14.6 (Sonoma) | 2.2.2 | Yes |

If you test on other AMD Mac hardware, open an issue or PR with your results.

## Quick Check

Before anything, verify MPS is available on your machine:

```python
import torch
print(torch.backends.mps.is_available())  # True = you're good
print(torch.backends.mps.is_built())      # True = PyTorch was built with MPS
```

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Usage

### 1. Start the embedding service

```bash
python embed_service.py
```

This loads `nomic-embed-text-v2-moe` (768d) onto MPS and serves it over HTTP:

```bash
# Single text
curl -X POST http://localhost:8021/embed \
  -H "Content-Type: application/json" \
  -d '{"text": "search_query: how does retrieval augmented generation work"}'

# Batch
curl -X POST http://localhost:8021/embed/batch \
  -H "Content-Type: application/json" \
  -d '{"texts": ["first text", "second text", "third text"]}'

# Health check
curl http://localhost:8021/health
```

### 2. Use the async client (optional)

For bulk embedding with parallel workers:

```python
from embed_client import embed_many
import asyncio

texts = ["your texts here"] * 1000
embeddings = asyncio.run(embed_many(texts))
```

The client supports multiple endpoints — point it at several machines to fan out:

```python
embeddings = await embed_many(
    texts,
    endpoints=["http://mac1:8021", "http://mac2:8021"],
    workers_per_endpoint=2,
)
```

### 3. Benchmark your hardware

```bash
python benchmark.py
```

Compares MPS vs CPU on your machine so you know what you're working with.

## Using a Different Model

Any `sentence-transformers` model works. Change `MODEL_NAME` in `embed_service.py`:

```python
MODEL_NAME = "BAAI/bge-large-en-v1.5"       # 1024d
MODEL_NAME = "all-MiniLM-L6-v2"              # 384d, lighter
MODEL_NAME = "nomic-ai/nomic-embed-text-v2-moe"  # 768d, default
```

## Running as a Background Service (macOS)

Save this as `~/Library/LaunchAgents/com.embed-service.plist`:

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>com.embed-service</string>
    <key>ProgramArguments</key>
    <array>
        <string>/path/to/venv/bin/uvicorn</string>
        <string>embed_service:app</string>
        <string>--host</string>
        <string>0.0.0.0</string>
        <string>--port</string>
        <string>8021</string>
        <string>--workers</string>
        <string>4</string>
    </array>
    <key>WorkingDirectory</key>
    <string>/path/to/this/repo</string>
    <key>KeepAlive</key>
    <true/>
    <key>StandardOutPath</key>
    <string>/tmp/embed-service.log</string>
    <key>StandardErrorPath</key>
    <string>/tmp/embed-service.log</string>
</dict>
</plist>
```

```bash
launchctl load ~/Library/LaunchAgents/com.embed-service.plist
```

## Workers

With 4 uvicorn workers you can push the GPU to ~33% utilization. 8 workers is possible but diminishing returns — test on your hardware.

## Why Not Just Use Ollama?

You can. Ollama also uses Metal and works on AMD Macs. This is for when you want:
- Direct control over the model and encoding
- Batch endpoints with normalized embeddings
- To integrate with `sentence-transformers` ecosystem
- To fan out across multiple machines with the async client

## License

MIT

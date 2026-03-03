#!/usr/bin/env python3
"""
Benchmark MPS (AMD GPU) vs CPU embedding speed on the same machine.

Run this on your AMD Mac to see what you get:
    python benchmark.py
"""

import time
import torch
from sentence_transformers import SentenceTransformer

MODEL = "nomic-ai/nomic-embed-text-v2-moe"
N_TEXTS = 100
BATCH_SIZE = 32

TEXTS = [
    "search_query: how does attention mechanism work in transformers",
    "search_document: distributed systems and consensus algorithms for cloud computing",
    "clustering: natural language processing text classification sentiment analysis",
    "search_query: what is the difference between RAG and fine-tuning",
    "search_document: metal performance shaders GPU acceleration on macOS",
] * (N_TEXTS // 5)


def bench_device(device: str) -> float:
    print(f"\nLoading model on {device}...")
    model = SentenceTransformer(MODEL, trust_remote_code=True, device=device)

    # warmup
    model.encode(TEXTS[:5], normalize_embeddings=True)
    if device == "mps":
        torch.mps.synchronize()

    t = time.time()
    embs = model.encode(TEXTS, normalize_embeddings=True, batch_size=BATCH_SIZE)
    if device == "mps":
        torch.mps.synchronize()
    elapsed = time.time() - t

    print(f"  {device.upper()}: {len(embs)} embeddings in {elapsed:.2f}s ({len(embs)/elapsed:.1f}/sec)")

    del model
    if device == "mps":
        torch.mps.empty_cache()
    return elapsed


def main():
    print(f"Model: {MODEL}")
    print(f"Texts: {N_TEXTS}")
    print(f"Batch size: {BATCH_SIZE}")

    has_mps = torch.backends.mps.is_available()
    print(f"MPS available: {has_mps}")

    if not has_mps:
        print("\nNo MPS device found. This benchmark is for Macs with AMD or Apple Silicon GPUs.")
        return

    mps_time = bench_device("mps")
    cpu_time = bench_device("cpu")

    print(f"\n{'='*50}")
    print(f"MPS: {mps_time:.2f}s  |  CPU: {cpu_time:.2f}s")

    if mps_time < cpu_time:
        print(f"MPS is {cpu_time/mps_time:.1f}x faster")
    else:
        print(f"CPU is {mps_time/cpu_time:.1f}x faster on this workload")

    print(f"\nNote: MPS shines when your CPU is busy with other work.")
    print(f"It's free parallel compute — not competing for CPU cycles.")


if __name__ == "__main__":
    main()

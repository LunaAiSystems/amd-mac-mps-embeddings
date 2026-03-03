#!/usr/bin/env python3
"""
Async parallel embedding client — dispatches batches across one or more
embedding endpoints with concurrent workers per endpoint.

Usage:
    from embed_client import embed_many
    embeddings = await embed_many(texts)

Or run directly to benchmark:
    python embed_client.py
"""

import asyncio
import time
import httpx
from itertools import islice

# Point these at your running embed_service.py instances.
# Can be the same machine, different machines, mixed hardware — doesn't matter.
ENDPOINTS = [
    "http://localhost:8021",
]

BATCH_SIZE = 32
TIMEOUT = 60.0
WORKERS_PER_ENDPOINT = 2


def _chunks(lst, n):
    it = iter(lst)
    while chunk := list(islice(it, n)):
        yield chunk


async def _worker(endpoint: str, queue: asyncio.Queue, results: dict, client: httpx.AsyncClient):
    while True:
        item = await queue.get()
        if item is None:
            queue.task_done()
            break
        idx, chunk = item
        try:
            r = await client.post(
                f"{endpoint}/embed/batch",
                json={"texts": chunk},
                timeout=TIMEOUT,
            )
            r.raise_for_status()
            results[idx] = r.json()["embeddings"]
        except Exception as e:
            print(f"Error from {endpoint}: {e}")
            results[idx] = {"error": str(e)}
        queue.task_done()


async def embed_many(
    texts: list[str],
    endpoints: list[str] | None = None,
    batch_size: int = BATCH_SIZE,
    workers_per_endpoint: int = WORKERS_PER_ENDPOINT,
) -> list:
    """Embed a list of texts across multiple endpoints. Returns list of embedding vectors."""
    endpoints = endpoints or ENDPOINTS
    chunks = list(_chunks(texts, batch_size))
    queue: asyncio.Queue = asyncio.Queue()
    results: dict = {}

    for i, chunk in enumerate(chunks):
        await queue.put((i, chunk))

    total_workers = len(endpoints) * workers_per_endpoint
    for _ in range(total_workers):
        await queue.put(None)  # poison pills

    async with httpx.AsyncClient() as client:
        workers = [
            asyncio.create_task(_worker(ep, queue, results, client))
            for ep in endpoints
            for _ in range(workers_per_endpoint)
        ]
        await asyncio.gather(*workers)

    flat = []
    for i in range(len(chunks)):
        r = results.get(i)
        if isinstance(r, dict) and "error" in r:
            raise RuntimeError(f"Batch {i} failed: {r['error']}")
        flat.extend(r)
    return flat


async def benchmark():
    sample = [
        "search_query: how does attention mechanism work in transformers",
        "search_document: the quick brown fox jumps over the lazy dog",
        "clustering: machine learning deep learning neural networks",
        "search_query: what is retrieval augmented generation",
        "search_document: python asyncio concurrent programming",
    ] * 40  # 200 texts

    print(f"Endpoints: {ENDPOINTS}")
    print(f"Workers per endpoint: {WORKERS_PER_ENDPOINT}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Embedding {len(sample)} texts...\n")

    t = time.time()
    embs = await embed_many(sample)
    elapsed = time.time() - t

    print(f"Done: {len(embs)} embeddings in {elapsed:.2f}s")
    print(f"Throughput: {len(embs)/elapsed:.1f} embeds/sec")
    print(f"Dimensions: {len(embs[0])}d")


if __name__ == "__main__":
    asyncio.run(benchmark())

#!/usr/bin/env python3
"""
MPS embedding service — runs on AMD Mac GPUs via Metal Performance Shaders.

Tested on:
  - iMac Pro / iMac 2017-2020 with Radeon Pro Vega 48 (8GB VRAM)
  - macOS 14+ (Sonoma), PyTorch 2.2+

POST /embed        {"text": "..."}           → {"embedding": [...768 floats...]}
POST /embed/batch  {"texts": ["...", "..."]}  → {"embeddings": [[...], [...]]}
GET  /health                                  → {"status": "ok", "device": "mps", ...}
"""

from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import uvicorn
import torch

# Any sentence-transformers model works. This one is 768d, MoE, good quality.
MODEL_NAME = "nomic-ai/nomic-embed-text-v2-moe"

# MPS = Metal Performance Shaders. Works on AMD and Apple Silicon GPUs.
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Using device: {DEVICE}")

app = FastAPI(title="MPS Embedding Service")
model = SentenceTransformer(MODEL_NAME, trust_remote_code=True, device=DEVICE)


class EmbedRequest(BaseModel):
    text: str


class BatchEmbedRequest(BaseModel):
    texts: list[str]


@app.post("/embed")
def embed(req: EmbedRequest):
    emb = model.encode([req.text], normalize_embeddings=True)[0]
    return {"embedding": emb.tolist()}


@app.post("/embed/batch")
def embed_batch(req: BatchEmbedRequest):
    embs = model.encode(req.texts, normalize_embeddings=True, batch_size=64)
    return {"embeddings": [e.tolist() for e in embs]}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "device": DEVICE,
        "dim": model.get_sentence_embedding_dimension(),
        "gpu": torch.backends.mps.is_available(),
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8021)

"""bge-m3 embeddings and bge-reranker-v2-m3 reranking (Hugging Face).

On a ZeroGPU Space the heavy calls run inside @spaces.GPU; elsewhere they run on CPU.
"""
from __future__ import annotations

import os
import threading

import numpy as np

from . import config

try:  # Available on Hugging Face Spaces.
    import spaces

    _gpu = spaces.GPU(duration=60) if os.environ.get("SPACES_ZERO_GPU") else (lambda f: f)
except ImportError:  # Local runs.
    def _gpu(f):
        return f

_lock = threading.Lock()
_embedder = None
_reranker = None


def _device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def get_embedder():
    global _embedder
    with _lock:
        if _embedder is None:
            from sentence_transformers import SentenceTransformer

            _embedder = SentenceTransformer(config.EMBED_MODEL, device="cpu")
            _embedder.max_seq_length = 1024
    return _embedder


def get_reranker():
    global _reranker
    with _lock:
        if _reranker is None:
            from sentence_transformers import CrossEncoder

            _reranker = CrossEncoder(config.RERANK_MODEL, device="cpu", max_length=1024)
    return _reranker


def count_tokens(text: str) -> int:
    """bge-m3 token count when the tokenizer is loaded; otherwise a word-based estimate."""
    if _embedder is not None:
        return len(_embedder.tokenizer.encode(text, add_special_tokens=False))
    return int(len(text.split()) * 1.33) + 1


@_gpu
def _encode(texts: list[str], batch_size: int) -> np.ndarray:
    model = get_embedder()
    model.to(_device())
    return model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                        convert_to_numpy=True, show_progress_bar=False)


def embed(texts: list[str], batch_size: int = 16) -> np.ndarray:
    if not texts:
        return np.zeros((0, config.EMBED_DIM), dtype=np.float32)
    return _encode(texts, batch_size).astype(np.float32)


@_gpu
def _rerank(pairs: list[list[str]]) -> np.ndarray:
    model = get_reranker()
    model.to(_device())
    import torch

    # Sigmoid so scores are 0..1 and comparable to RERANK_MIN_SCORE.
    return model.predict(pairs, batch_size=16, activation_fn=torch.nn.Sigmoid(),
                         show_progress_bar=False)


def rerank(query: str, passages: list[str]) -> list[float]:
    if not passages:
        return []
    return [float(s) for s in _rerank([[query, p] for p in passages])]


def warmup() -> None:
    get_embedder()
    get_reranker()

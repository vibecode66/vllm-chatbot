"""bge-m3 embeddings and bge-reranker-v2-m3 reranking (Hugging Face).

Device policy (see AGENT.md):
- Chat questions (one query embedding + reranking) run on the Space's CPU by default.
  Free ZeroGPU quota is small and GPU tasks get aborted; CPU takes a few seconds and never runs out.
  Set CHAT_DEVICE=gpu to try ZeroGPU first for chat, with CPU as the fallback.
- Lecture indexing (embedding ~80 chunks) tries ZeroGPU first and falls back to CPU if the
  GPU task fails or the quota is used up.
"""
from __future__ import annotations

import logging
import os
import threading

import numpy as np

from . import config

log = logging.getLogger(__name__)

ZERO_GPU = bool(os.environ.get("SPACES_ZERO_GPU"))
try:  # Available on Hugging Face Spaces.
    import spaces

    _gpu = spaces.GPU(duration=60) if ZERO_GPU else (lambda f: f)
except ImportError:  # Local runs.
    ZERO_GPU = False

    def _gpu(f):
        return f

_lock = threading.Lock()
LAST_DEVICE = "cpu"  # where the most recent embed()/rerank() actually ran
_embedder = None
_reranker = None


def _setup_torch() -> None:
    import torch

    torch.set_num_threads(max(1, os.cpu_count() or 1))


def get_embedder():
    global _embedder
    with _lock:
        if _embedder is None:
            from sentence_transformers import SentenceTransformer

            _setup_torch()
            _embedder = SentenceTransformer(config.EMBED_MODEL, device="cpu")
            _embedder.max_seq_length = 1024
    return _embedder


def get_reranker():
    global _reranker
    with _lock:
        if _reranker is None:
            from sentence_transformers import CrossEncoder

            _setup_torch()
            _reranker = CrossEncoder(config.RERANK_MODEL, device="cpu", max_length=config.RERANK_MAX_LENGTH)
    return _reranker


def count_tokens(text: str) -> int:
    """bge-m3 token count when the tokenizer is loaded; otherwise a word-based estimate."""
    if _embedder is not None:
        return len(_embedder.tokenizer.encode(text, add_special_tokens=False))
    return int(len(text.split()) * 1.33) + 1


# --- raw implementations -------------------------------------------------------------------------

def _encode_on(device: str, texts: list[str], batch_size: int) -> np.ndarray:
    model = get_embedder()
    model.to(device)
    return model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                        convert_to_numpy=True, show_progress_bar=False, device=device)


def _rerank_on(device: str, pairs: list[list[str]]) -> np.ndarray:
    import torch

    model = get_reranker()
    model.to(device)
    # Sigmoid so scores are 0..1 and comparable to RERANK_MIN_SCORE.
    return model.predict(pairs, batch_size=16, activation_fn=torch.nn.Sigmoid(),
                         show_progress_bar=False)


@_gpu
def _encode_gpu(texts: list[str], batch_size: int) -> np.ndarray:
    return _encode_on("cuda", texts, batch_size)


@_gpu
def _rerank_gpu(pairs: list[list[str]]) -> np.ndarray:
    return _rerank_on("cuda", pairs)


def _gpu_then_cpu(gpu_fn, cpu_fn, *args):
    """Try ZeroGPU; on any failure (quota, abort, timeout) run the same work on CPU."""
    global LAST_DEVICE
    if ZERO_GPU:
        try:
            out = gpu_fn(*args)
            LAST_DEVICE = "ZeroGPU"
            return out
        except Exception as e:  # noqa: BLE001
            log.warning("ZeroGPU failed (%s: %s); falling back to CPU.", type(e).__name__, e)
            LAST_DEVICE = f"CPU (ZeroGPU failed: {type(e).__name__})"
    else:
        LAST_DEVICE = "CPU"
    return cpu_fn(*args)


# --- public API ----------------------------------------------------------------------------------

def embed(texts: list[str], batch_size: int = 16, prefer_gpu: bool = False) -> np.ndarray:
    """Embed texts. prefer_gpu=True (indexing) tries ZeroGPU first; otherwise CPU per CHAT_DEVICE."""
    if not texts:
        return np.zeros((0, config.EMBED_DIM), dtype=np.float32)
    cpu = lambda t, b: _encode_on("cpu", t, b)  # noqa: E731
    if prefer_gpu or config.CHAT_DEVICE == "gpu":
        out = _gpu_then_cpu(_encode_gpu, cpu, texts, batch_size)
    else:
        out = cpu(texts, batch_size)
        globals()["LAST_DEVICE"] = "CPU"
    return np.asarray(out, dtype=np.float32)


def embed_for_indexing(texts: list[str], batch_size: int = 16) -> np.ndarray:
    return embed(texts, batch_size, prefer_gpu=True)


def rerank(query: str, passages: list[str]) -> list[float]:
    if not passages:
        return []
    pairs = [[query, p] for p in passages]
    cpu = lambda p: _rerank_on("cpu", p)  # noqa: E731
    if config.CHAT_DEVICE == "gpu":
        scores = _gpu_then_cpu(_rerank_gpu, cpu, pairs)
    else:
        scores = cpu(pairs)
    return [float(s) for s in scores]


def warmup() -> None:
    get_embedder()
    get_reranker()

"""Semantic, time-aware chunking of transcript units.

Breakpoints go where the embedding distance between neighbouring windows of units spikes
(a topic shift), subject to token-size limits. Each chunk carries its start/end timestamps.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

import numpy as np

from . import config
from .parsing import Unit, sec_to_ts

# Inline "[HH:MM:SS]" markers let the LLM cite the exact moment, not just the chunk start.
MARKER_GAP_SEC = 45
MARKER_RE = re.compile(r"\[\d{2}:\d{2}:\d{2}\]\s*")


def strip_markers(text: str) -> str:
    """Text without inline timestamps (used for embeddings, BM25 and reranking)."""
    return MARKER_RE.sub("", text)


def with_markers(units: list[Unit]) -> str:
    parts, last = [], None
    for u in units:
        if last is None or u.start_sec - last >= MARKER_GAP_SEC:
            parts.append(f"[{sec_to_ts(u.start_sec)}] {u.text}")
            last = u.start_sec
        else:
            parts.append(u.text)
    return " ".join(parts)


@dataclass
class Chunk:
    chunk_no: int
    text: str
    start_sec: int
    end_sec: int
    token_count: int
    header: str = ""
    section_no: int = 0

    @property
    def start_ts(self) -> str:
        return sec_to_ts(self.start_sec)

    @property
    def end_ts(self) -> str:
        return sec_to_ts(self.end_sec)


def _window_distances(emb: np.ndarray, window: int = 2) -> np.ndarray:
    """distance[i] = 1 - cos(mean(emb[i-w+1..i]), mean(emb[i+1..i+w])) -> gap after unit i."""
    n = len(emb)
    d = np.zeros(max(n - 1, 0), dtype=np.float32)
    for i in range(n - 1):
        left = emb[max(0, i - window + 1): i + 1].mean(axis=0)
        right = emb[i + 1: min(n, i + 1 + window)].mean(axis=0)
        cos = float(np.dot(left, right) / (np.linalg.norm(left) * np.linalg.norm(right) + 1e-9))
        d[i] = 1.0 - cos
    return d


def semantic_chunks(
    units: list[Unit],
    embed_fn: Callable[[list[str]], np.ndarray],
    count_tokens: Callable[[str], int],
) -> list[Chunk]:
    if not units:
        return []
    tok = [count_tokens(u.text) for u in units]
    emb = embed_fn([u.text for u in units])
    dist = _window_distances(emb)
    threshold = float(np.percentile(dist, config.BREAKPOINT_PERCENTILE)) if len(dist) else 1.0

    # 1) Group units into chunk spans.
    spans: list[tuple[int, int]] = []  # inclusive unit index ranges
    start, size = 0, 0
    for i in range(len(units)):
        size += tok[i]
        is_last = i == len(units) - 1
        if is_last:
            spans.append((start, i))
            break
        next_size = size + tok[i + 1]
        topic_break = dist[i] >= threshold and size >= config.CHUNK_TARGET_MIN
        too_big = next_size > config.CHUNK_TARGET_MAX and size >= config.CHUNK_MIN
        hard_cap = next_size > config.CHUNK_HARD_MAX
        if topic_break or too_big or hard_cap:
            spans.append((start, i))
            start, size = i + 1, 0

    # Merge a tiny trailing span into its predecessor.
    if len(spans) > 1:
        s, e = spans[-1]
        if sum(tok[s: e + 1]) < config.CHUNK_MIN:
            ps, _ = spans[-2]
            spans[-2:] = [(ps, e)]

    # 2) Build chunks with ~15% overlap taken from the tail of the previous span.
    chunks: list[Chunk] = []
    for n, (s, e) in enumerate(spans):
        body_tokens = sum(tok[s: e + 1])
        overlap_budget = int(body_tokens * config.CHUNK_OVERLAP_RATIO)
        o = s
        taken = 0
        while n > 0 and o - 1 >= 0 and taken + tok[o - 1] <= overlap_budget:
            o -= 1
            taken += tok[o]
        text = with_markers(units[o: e + 1])
        chunks.append(Chunk(
            chunk_no=n,
            text=text,
            start_sec=units[s].start_sec,  # cite the start of the new material, not the overlap
            end_sec=units[e].end_sec,
            token_count=taken + body_tokens,
        ))
    return chunks

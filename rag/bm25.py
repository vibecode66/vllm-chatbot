"""In-memory BM25 (Okapi) keyword index over all chunks."""
from __future__ import annotations

import re
import threading

from rank_bm25 import BM25Okapi

# Normalise common transcription variants before tokenising.
SYNONYMS = [
    (r"\bv\s?llm\b", "vllm"),
    (r"\bsg\s?lang\b", "sglang"),
    (r"\bkv[\s-]?cache\b", "kv_cache"),
    (r"\bpaged\s?attention\b", "pagedattention"),
    (r"\bflash\s?attention\b", "flashattention"),
    (r"\btime to first token\b", "ttft"),
    (r"\bdeep\s?sheek\b", "deepseek"),
    (r"\bdeep\s?seek\b", "deepseek"),
]
STOPWORDS = set("""a an the and or but if then so of to in on at for from by with as is are was were be been
being it its this that these those i you he she we they me my your our their what which who whom how why when
where do does did doing have has had will would can could should may might must not no yes okay ok just like
um uh yeah right also very really there here about into over than too some any all each more most other such
only own same both few up down out off again further once let lets get got going go""".split())
TOKEN_RE = re.compile(r"[a-z0-9_]+(?:\.[0-9]+)?")


MARKER_RE = re.compile(r"\[\d{2}:\d{2}:\d{2}\]")


def tokenize(text: str) -> list[str]:
    t = MARKER_RE.sub(" ", text).lower()
    for pat, rep in SYNONYMS:
        t = re.sub(pat, rep, t)
    return [w for w in TOKEN_RE.findall(t) if w not in STOPWORDS and (len(w) > 1 or w.isdigit())]


class BM25Index:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.chunks: list[dict] = []
        self._bm25: BM25Okapi | None = None
        self.by_id: dict[int, dict] = {}
        self.by_pos: dict[tuple[int, int], dict] = {}

    def build(self, chunks: list[dict]) -> None:
        bm25 = BM25Okapi([tokenize(f"{c['header']} {c['text']}") for c in chunks]) if chunks else None
        with self._lock:
            self.chunks = chunks
            self._bm25 = bm25
            self.by_id = {c["id"]: c for c in chunks}
            self.by_pos = {(c["lecture_no"], c["chunk_no"]): c for c in chunks}

    def search(self, query: str, k: int, lecture_no: int | None = None) -> list[tuple[int, float]]:
        with self._lock:
            bm25, chunks = self._bm25, self.chunks
        q = tokenize(query)
        if bm25 is None or not q:
            return []
        scores = bm25.get_scores(q)
        order = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)
        out = []
        for i in order:
            if scores[i] <= 0:
                break
            if lecture_no is not None and chunks[i]["lecture_no"] != lecture_no:
                continue
            out.append((chunks[i]["id"], float(scores[i])))
            if len(out) >= k:
                break
        return out

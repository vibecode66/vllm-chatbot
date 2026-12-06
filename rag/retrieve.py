"""Hybrid retrieval: HNSW vector + BM25 -> RRF -> cross-encoder rerank -> neighbour expansion."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from . import config, db, models
from .bm25 import BM25Index
from .chunking import strip_markers
from .parsing import sec_to_ts

INDEX = BM25Index()
LECTURE_TITLES: dict[int, str] = {}


def refresh_index() -> int:
    INDEX.build(db.all_chunks())
    try:
        LECTURE_TITLES.clear()
        LECTURE_TITLES.update({l["lecture_no"]: l["title"] for l in db.list_lectures()})
    except Exception:  # noqa: BLE001 - titles are optional context
        pass
    return len(INDEX.chunks)


@dataclass
class ContextBlock:
    lecture_no: int
    start_sec: int
    end_sec: int
    text: str
    chunk_ids: list[int] = field(default_factory=list)
    score: float = 0.0

    @property
    def label(self) -> str:
        return f"Lecture {self.lecture_no} @ {sec_to_ts(self.start_sec)}"

    @property
    def span(self) -> str:
        return f"Lecture {self.lecture_no} @ {sec_to_ts(self.start_sec)} – {sec_to_ts(self.end_sec)}"


@dataclass
class Retrieval:
    query: str
    blocks: list[ContextBlock]
    sections: list[dict]
    top_score: float
    ranked: list[dict]  # reranked chunks (for eval/debug)
    timings: dict = field(default_factory=dict)  # seconds per stage


def rrf(rank_lists: list[list[int]], k: int = config.RRF_K) -> list[int]:
    scores: dict[int, float] = {}
    for ranks in rank_lists:
        for r, cid in enumerate(ranks):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + r + 1)
    return sorted(scores, key=scores.get, reverse=True)


def _expand(top: list[dict], budget: int = config.CONTEXT_TOKEN_BUDGET) -> list[ContextBlock]:
    """Add ±N neighbours, merge adjacent chunks of the same lecture, keep within token budget."""
    wanted: dict[tuple[int, int], float] = {}
    for c in top:
        for d in range(-config.NEIGHBOR_WINDOW, config.NEIGHBOR_WINDOW + 1):
            key = (c["lecture_no"], c["chunk_no"] + d)
            if key in INDEX.by_pos:
                score = c["_score"] if d == 0 else c["_score"] * 0.5
                wanted[key] = max(wanted.get(key, 0.0), score)

    # Respect budget: keep highest-scoring chunks first.
    kept = []
    for key in sorted(wanted, key=wanted.get, reverse=True):
        t = INDEX.by_pos[key]["token_count"]
        if budget - t < 0 and kept:
            continue
        budget -= t
        kept.append(key)

    blocks: list[ContextBlock] = []
    for key in sorted(kept):
        c = INDEX.by_pos[key]
        prev = blocks[-1] if blocks else None
        if prev and prev.lecture_no == key[0] and prev.chunk_ids and \
                INDEX.by_id[prev.chunk_ids[-1]]["chunk_no"] == key[1] - 1:
            prev.text += "\n" + c["text"]
            prev.end_sec = c["end_sec"]
            prev.chunk_ids.append(c["id"])
            prev.score = max(prev.score, wanted[key])
        else:
            blocks.append(ContextBlock(c["lecture_no"], c["start_sec"], c["end_sec"], c["text"],
                                       [c["id"]], wanted[key]))
    return blocks


def retrieve(query: str, lecture_no: int | None = None, top_n: int = config.RERANK_TOP_N,
             budget: int = config.CONTEXT_TOKEN_BUDGET) -> Retrieval:
    if not INDEX.chunks:
        refresh_index()
    if not INDEX.chunks:
        return Retrieval(query, [], [], 0.0, [])

    import time
    t = {}
    t0 = time.perf_counter()
    qvec = models.embed([query])[0]
    t["embed"] = time.perf_counter() - t0
    with ThreadPoolExecutor(max_workers=3) as ex:
        f_vec = ex.submit(db.match_chunks, qvec, config.VECTOR_TOP_K, lecture_no)
        f_sec = ex.submit(db.match_sections, qvec, config.SECTION_TOP_K)
        bm25_hits = INDEX.search(query, config.BM25_TOP_K, lecture_no)
        vec_hits = f_vec.result()
        sections = f_sec.result()
    t["search"] = time.perf_counter() - t0 - t["embed"]

    fused = rrf([[h["id"] for h in vec_hits], [cid for cid, _ in bm25_hits]])
    candidates = [INDEX.by_id[cid] for cid in fused[: config.RERANK_CANDIDATES] if cid in INDEX.by_id]
    if not candidates:
        return Retrieval(query, [], sections, 0.0, [])

    t1 = time.perf_counter()
    scores = models.rerank(query, [f"{c['header']}\n{strip_markers(c['text'])}" for c in candidates])
    t["rerank"] = time.perf_counter() - t1
    ranked = sorted(({**c, "_score": s} for c, s in zip(candidates, scores)),
                    key=lambda c: c["_score"], reverse=True)
    top = ranked[:top_n]
    top_score = top[0]["_score"] if top else 0.0
    return Retrieval(query, _expand(top, budget), sections, top_score, ranked, t)

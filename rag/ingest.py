"""Lecture ingestion: parse -> semantic chunks -> sections/headers (LLM) -> embed -> Supabase."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

from . import config, llm, models
from .chunking import Chunk, semantic_chunks, strip_markers
from .db import db, get_lecture_by_no, vec
from .parsing import file_hash, parse_transcript_full, sec_to_ts
from .prompts import get_prompt_set

Log = Callable[[str], None]


def build_sections(chunks: list[Chunk], lecture_no: int, log: Log,
                   section_prompt: str | None = None) -> tuple[str, list[dict]]:
    """One LLM call groups chunks into titled, summarised sections. Falls back to fixed groups."""
    n = len(chunks)
    min_s, max_s = max(1, min(8, n // 4)), max(1, min(15, n // 2))
    body = "\n\n".join(f"[chunk {c.chunk_no} | {c.start_ts}]\n{c.text}" for c in chunks)
    try:
        data = llm.complete_json([{"role": "user", "content": (section_prompt or get_prompt_set(None)["section"]).format(
            lecture_no=lecture_no, min_s=min_s, max_s=max_s, chunks=body)}],
            model=config.LLM_BATCH_MODEL, max_tokens=8000)
        sections = sorted(data["sections"], key=lambda s: int(s["start_chunk"]))
        # Repair coverage: make sections contiguous and cover 0..n-1.
        fixed = []
        for i, s in enumerate(sections):
            start = 0 if i == 0 else fixed[-1]["end_chunk"] + 1
            end = n - 1 if i == len(sections) - 1 else max(start, min(int(s["end_chunk"]), n - 1))
            if start > n - 1:
                break
            fixed.append({"title": str(s["title"]).strip()[:120], "summary": str(s.get("summary", "")).strip(),
                          "start_chunk": start, "end_chunk": end})
        if not fixed:
            raise ValueError("no sections")
        log(f"LLM grouped {n} chunks into {len(fixed)} sections.")
        return str(data.get("lecture_title") or f"Lecture {lecture_no}").strip(), fixed
    except Exception as e:  # noqa: BLE001 - any LLM/parse failure -> fallback
        log(f"Section LLM call failed ({type(e).__name__}: {e}); using fixed sections. "
            "Search still works; re-index later for topic titles.")
        size = 6
        fixed = [{"title": f"Part {i // size + 1} ({chunks[i].start_ts})", "summary": "",
                  "start_chunk": i, "end_chunk": min(i + size - 1, n - 1)} for i in range(0, n, size)]
        return f"Lecture {lecture_no}", fixed


def ingest_file(path: str | Path, lecture_no: int, title: str | None = None,
                log: Log = print, prompt_set: str | None = None, force: bool = False) -> dict:
    path = Path(path)
    data = path.read_bytes()
    digest = file_hash(data)
    t0 = time.time()

    def step(msg: str) -> None:
        log(f"[{time.time() - t0:5.0f}s] {msg}")

    existing = get_lecture_by_no(lecture_no)
    if existing and existing["file_hash"] == digest and not force:
        step(f"Lecture {lecture_no} is already indexed with this exact file. Nothing to do "
             "(tick 'Re-index even if unchanged' to redo it).")
        return existing

    step(f"Parsing {path.name} ...")
    tr = parse_transcript_full(path)
    units = tr.units
    step(f"{len(units)} sentence units ({tr.layout} timestamps), "
         f"{sec_to_ts(units[0].start_sec)} → {sec_to_ts(units[-1].end_sec)}.")
    if tr.title or tr.date:
        step(f"Header: {tr.title or '-'} | {tr.date or '-'}")
    if len({u.start_sec for u in units}) < max(2, len(units) // 10):
        raise ValueError("Timestamps look wrong (almost all lines share one time). Check the file format.")

    step("Loading the embedding model ...")
    models.get_embedder()
    step(f"Chunking by topic shifts (embedding {len(units)} units; may take a few minutes on CPU) ...")
    chunks = semantic_chunks(units, models.embed_for_indexing, models.count_tokens)
    step(f"{len(chunks)} chunks (avg {sum(c.token_count for c in chunks) // len(chunks)} tokens) "
         f"— embeddings ran on {models.LAST_DEVICE}.")

    ps = get_prompt_set(prompt_set)
    step(f"Asking the LLM ({config.LLM_BATCH_MODEL}) to group chunks into sections using {prompt_set or 'Prompt-1'} ...")
    auto_title, sections = build_sections(chunks, lecture_no, step, ps["section"])
    title = (title or "").strip() or tr.title or auto_title
    if tr.date and tr.date not in title:
        title = f"{title} ({tr.date})"
    for s_no, s in enumerate(sections):
        for c in chunks[s["start_chunk"]: s["end_chunk"] + 1]:
            c.section_no = s_no
            c.header = f"Lecture {lecture_no} · {s['title']}"

    step("Embedding chunks and section summaries ...")
    chunk_vecs = models.embed_for_indexing([f"{c.header}\n{strip_markers(c.text)}" for c in chunks])
    sec_texts = [f"Lecture {lecture_no} · {s['title']}\n{s['summary']}" for s in sections]
    sec_vecs = models.embed_for_indexing(sec_texts)
    step(f"Embeddings ran on {models.LAST_DEVICE}.")

    step("Writing to Supabase ...")
    if existing:
        db().table("lectures").delete().eq("id", existing["id"]).execute()  # cascades
        step(f"Replaced the previous version of Lecture {lecture_no}.")
    lec = db().table("lectures").insert({
        "lecture_no": lecture_no, "title": title, "source_file": path.name,
        "file_hash": digest, "num_chunks": len(chunks),
    }).execute().data[0]

    sec_rows = []
    for s, v in zip(sections, sec_vecs):
        first, last = chunks[s["start_chunk"]], chunks[s["end_chunk"]]
        sec_rows.append({
            "lecture_id": lec["id"], "section_no": len(sec_rows), "title": s["title"],
            "summary": s["summary"], "start_ts": first.start_ts, "end_ts": last.end_ts,
            "embedding": vec(v),
        })
    sec_ids = [r["id"] for r in db().table("sections").insert(sec_rows).execute().data]

    rows = [{
        "lecture_id": lec["id"], "section_id": sec_ids[c.section_no], "lecture_no": lecture_no,
        "chunk_no": c.chunk_no, "header": c.header, "text": c.text,
        "start_ts": c.start_ts, "end_ts": c.end_ts, "start_sec": c.start_sec, "end_sec": c.end_sec,
        "token_count": c.token_count, "embed_model": config.EMBED_MODEL, "embedding": vec(v),
    } for c, v in zip(chunks, chunk_vecs)]
    for i in range(0, len(rows), 50):
        db().table("chunks").insert(rows[i: i + 50]).execute()

    step(f"Done: Lecture {lecture_no} \"{title}\" — {len(chunks)} chunks, {len(sections)} sections.")
    return lec

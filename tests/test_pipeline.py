"""Offline checks: parsing, chunking (with a stand-in embedder), BM25, RRF. No network needed."""
import re, sys, zlib
import numpy as np
from rag.parsing import parse_transcript, sec_to_ts
from rag.chunking import semantic_chunks
from rag.bm25 import BM25Index, tokenize
from rag.retrieve import rrf

def fake_embed(texts):  # hashed bag-of-words, normalised
    out = np.zeros((len(texts), 512), dtype=np.float32)
    for i, t in enumerate(texts):
        for w in tokenize(t):
            out[i, zlib.crc32(w.encode()) % 512] += 1
    return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-9)

def count(t): return int(len(t.split()) * 1.33) + 1

from rag.parsing import parse_transcript_full
from rag.chunking import strip_markers
for extra in sys.argv[2:]:  # other transcript layouts: timestamps must parse and increase
    t = parse_transcript_full(extra)
    assert len({u.start_sec for u in t.units}) > len(t.units) // 2, extra
    assert all(t.units[i].start_sec <= t.units[i + 1].start_sec for i in range(len(t.units) - 1)), extra
    print(f"{extra.split('/')[-1]}: {t.layout}, {len(t.units)} units, title={t.title!r}")

path = sys.argv[1]
units = parse_transcript(path)
assert units and all(u.start_sec <= u.end_sec for u in units)
assert all(units[i].start_sec <= units[i+1].start_sec for i in range(len(units)-1))
chunks = semantic_chunks(units, fake_embed, count)
sizes = [c.token_count for c in chunks]
print(f"units={len(units)} chunks={len(chunks)} tokens min/avg/max={min(sizes)}/{sum(sizes)//len(sizes)}/{max(sizes)}")
print("span", chunks[0].start_ts, "->", chunks[-1].end_ts)
assert max(sizes) <= 600 * 1.2, "chunk too large"
assert all(c.text.startswith("[") for c in chunks), "each chunk should start with a [HH:MM:SS] marker"
assert "[" not in strip_markers(chunks[5].text)[:1]
words_in = sum(len(u.text.split()) for u in units)
print("words kept", words_in)
idx = BM25Index()
idx.build([{"id": c.chunk_no, "lecture_no": 0, "chunk_no": c.chunk_no, "header": "", "text": c.text,
            "token_count": c.token_count, "start_sec": c.start_sec, "end_sec": c.end_sec} for c in chunks])
for q in ["KV cache memory", "Discord server link", "token throughput batch size", "SG Lang vs VLLM"]:
    hits = idx.search(q, 3)
    print(q, "->", [(cid, sec_to_ts(chunks[cid].start_sec)) for cid, _ in hits])
assert rrf([[1,2,3],[3,1,4]])[:2] == [1,3]
print("OK")
